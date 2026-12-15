//! PC hooks: host code run just before the instruction at a given address executes.
//!
//! A hook sees the whole core ([`Core`]) and may read or change registers and memory
//! (for example replace a computed result or a data word), then either lets the
//! instruction execute ([`HookAction::Continue`]) or skips it ([`HookAction::Skip`]:
//! the instruction does nothing, but costs its usual cycles and sequencing — the
//! loop-end test included — continues past it as after a NOP of the same length).
//!
//! Hooks fire identically in the cycle-exact engine ([`Core::step`]), the fast
//! interpreter ([`Core::run_fast`]) and compiled code: compiled code runs a hooked
//! address through the interpreter's own per-instruction path, which calls the hook.
//! Registering or removing a hook discards the compiled code around its address. With no hook
//! registered the check is a single flag test per instruction in the interpreters and
//! nothing at all in compiled code.
//!
//! The hook runs in the instruction's execute cycle, after interlock stalls and before
//! any of its effects. Register writes through [`Core::regs_mut`] or [`Core::dag_mut`]
//! are immediate and leave timing state alone; [`Core::set_reg`] also settles pending
//! register effects, as a debugger write does.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::{Core, INTERNAL_WORDS};
use crate::decode::Instr;

/// What the instruction at a hooked address does after the hook ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookAction {
    /// Execute the instruction normally.
    Continue,
    /// Do not execute it (it still takes its cycles and words).
    Skip,
    /// Skip the instruction and jump directly to `pc`, advancing the core cycle counter
    /// by `cycles` (used by verified lean-mode native routine accelerators).
    Jump {
        /// Target PC to resume execution at.
        pc: u32,
        /// Core cycles consumed by the accelerated routine.
        cycles: u64,
    },
}

/// A PC hook.
pub type HookFn = dyn FnMut(&mut Core) -> HookAction + Send;

type Shared = Arc<Mutex<Box<HookFn>>>;

/// Registered hooks. Cloning a core shares its hooks with the clone.
#[derive(Clone, Default)]
pub(super) struct Hooks {
    /// Fallback map when `> 255` hooks are registered.
    map: HashMap<u32, Shared>,
    /// One bit per internal address: hooked.
    bits: Option<Box<[u64]>>,
    /// Direct slot index (`0` = none, `k + 1` = `slots[k]`) for up to 255 hooks.
    /// When active, `slots` is the sole owner of each `Arc` so uncloned cores run
    /// hooks with zero atomic ops and zero `Mutex::lock`.
    index: Option<Box<[u8]>>,
    /// `(pc, hook)` entries owned directly by the fast table.
    slots: Vec<(u32, Option<Shared>)>,
}

impl std::fmt::Debug for Hooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut pcs: Vec<_> = self
            .map
            .keys()
            .copied()
            .chain(
                self.slots
                    .iter()
                    .filter(|(_, h)| h.is_some())
                    .map(|(p, _)| *p),
            )
            .collect();
        pcs.sort_unstable();
        f.debug_struct("Hooks")
            .field("pcs", &pcs)
            .finish_non_exhaustive()
    }
}

impl Hooks {
    /// Whether a hook is registered at `pc`.
    #[inline]
    pub(super) fn has(&self, pc: u32) -> bool {
        match &self.bits {
            None => false,
            Some(b) => (pc as usize) < INTERNAL_WORDS && b[pc as usize >> 6] >> (pc & 63) & 1 != 0,
        }
    }

    fn insert(&mut self, pc: u32, hook: Shared) {
        if let Some(table) = self.index.as_deref_mut() {
            let cur = table[pc as usize];
            if cur != 0 {
                self.slots[usize::from(cur - 1)].1 = Some(hook);
                return;
            }
            if self.slots.len() < 255 {
                self.slots.push((pc, Some(hook)));
                #[allow(clippy::cast_possible_truncation)]
                {
                    table[pc as usize] = self.slots.len() as u8;
                }
                self.set_bit(pc, true);
                return;
            }
            // Spill to fallback HashMap if > 255 hooks.
            for (p, h) in self.slots.drain(..) {
                if let Some(h) = h {
                    self.map.insert(p, h);
                }
            }
            self.index = None;
        } else if self.map.is_empty() {
            let mut table = vec![0u8; INTERNAL_WORDS].into_boxed_slice();
            self.slots.push((pc, Some(hook)));
            table[pc as usize] = 1;
            self.index = Some(table);
            self.set_bit(pc, true);
            return;
        }
        self.map.insert(pc, hook);
        self.set_bit(pc, true);
    }

    fn remove(&mut self, pc: u32) -> bool {
        if let Some(table) = self.index.as_deref_mut() {
            let cur = table[pc as usize];
            if cur == 0 {
                return false;
            }
            table[pc as usize] = 0;
            self.slots[usize::from(cur - 1)].1 = None;
            self.set_bit(pc, false);
            if self.slots.iter().all(|(_, h)| h.is_none()) {
                self.slots.clear();
                self.index = None;
                self.bits = None;
            }
            return true;
        }
        let had = self.map.remove(&pc).is_some();
        if had {
            self.set_bit(pc, false);
            if self.map.is_empty() {
                self.bits = None;
            }
        }
        had
    }

    fn set_bit(&mut self, pc: u32, on: bool) {
        if (pc as usize) >= INTERNAL_WORDS {
            return;
        }
        let b = self
            .bits
            .get_or_insert_with(|| vec![0u64; INTERNAL_WORDS / 64].into_boxed_slice());
        if on {
            b[pc as usize >> 6] |= 1 << (pc & 63);
        } else {
            b[pc as usize >> 6] &= !(1 << (pc & 63));
        }
    }

    fn all_pcs(&self) -> Vec<u32> {
        self.map
            .keys()
            .copied()
            .chain(
                self.slots
                    .iter()
                    .filter(|(_, h)| h.is_some())
                    .map(|(p, _)| *p),
            )
            .collect()
    }
}

impl Core {
    /// Registers `hook` to run before every execution of the instruction at internal
    /// address `pc` (replacing any hook already there). See the `core::hooks` module documentation.
    ///
    /// # Panics
    /// If `pc` is not an internal memory address.
    pub fn add_hook(&mut self, pc: u32, hook: Box<HookFn>) {
        assert!(
            (pc as usize) < INTERNAL_WORDS,
            "hook address {pc:#x} outside internal memory"
        );
        self.hooks.insert(pc, Arc::new(Mutex::new(hook)));
        self.jit_invalidate(pc as usize);
    }

    /// Removes the hook at `pc`; returns whether there was one.
    pub fn remove_hook(&mut self, pc: u32) -> bool {
        let had = self.hooks.remove(pc);
        if had {
            self.jit_invalidate(pc as usize);
        }
        had
    }

    /// Removes every hook.
    pub fn clear_hooks(&mut self) {
        for pc in self.hooks.all_pcs() {
            self.remove_hook(pc);
        }
    }

    /// Whether a hook is registered at `pc`.
    #[must_use]
    pub fn has_hook(&self, pc: u32) -> bool {
        self.hooks.has(pc)
    }

    /// Runs the hook at `pc`, if any, and returns its [`HookAction`].
    #[inline]
    /// Invokes any hooks registered at `pc`.
    pub fn run_hook(&mut self, pc: u32) -> HookAction {
        if self.hooks.bits.is_none() || !self.hooks.has(pc) {
            return HookAction::Continue;
        }
        if let Some(slot_idx) = self
            .hooks
            .index
            .as_deref()
            .and_then(|t| t.get(pc as usize).copied())
            .filter(|&k| k != 0)
        {
            let i = usize::from(slot_idx - 1);
            if let Some(mut h) = self.hooks.slots.get_mut(i).and_then(|(_, s)| s.take()) {
                let action = if let Some(m) = Arc::get_mut(&mut h) {
                    m.get_mut()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)(self)
                } else {
                    let mut f = h.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    f(self)
                };
                if let Some((p, slot)) = self.hooks.slots.get_mut(i)
                    && *p == pc
                    && slot.is_none()
                    && self
                        .hooks
                        .index
                        .as_deref()
                        .is_some_and(|t| t[pc as usize] == slot_idx)
                {
                    *slot = Some(h);
                }
                return action;
            }
        }
        let Some(h) = self.hooks.map.get(&pc).cloned() else {
            return HookAction::Continue;
        };
        let mut f = h.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        f(self)
    }

    /// Runs the hook at `pc`, if any, and returns the instruction to execute in place of
    /// `instr` (a NOP if the hook skips it; the caller keeps `instr`'s length).
    #[inline]
    pub(super) fn hooked(&mut self, pc: u32, instr: Instr) -> Instr {
        match self.run_hook(pc) {
            HookAction::Continue => instr,
            HookAction::Skip | HookAction::Jump { .. } => Instr::Nop,
        }
    }
}
