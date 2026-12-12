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
}

/// A PC hook.
pub type HookFn = dyn FnMut(&mut Core) -> HookAction + Send;

type Shared = Arc<Mutex<Box<HookFn>>>;

/// Registered hooks. Cloning a core shares its hooks with the clone.
#[derive(Clone, Default)]
pub(super) struct Hooks {
    map: HashMap<u32, Shared>,
    /// One bit per internal address: hooked.
    bits: Option<Box<[u64]>>,
}

impl std::fmt::Debug for Hooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut pcs: Vec<_> = self.map.keys().copied().collect();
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

    fn rebuild(&mut self) {
        if self.map.is_empty() {
            self.bits = None;
            return;
        }
        let mut b = vec![0u64; INTERNAL_WORDS / 64].into_boxed_slice();
        for &pc in self.map.keys() {
            if (pc as usize) < INTERNAL_WORDS {
                b[pc as usize >> 6] |= 1 << (pc & 63);
            }
        }
        self.bits = Some(b);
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
        self.hooks.map.insert(pc, Arc::new(Mutex::new(hook)));
        self.hooks.rebuild();
        self.jit_invalidate(pc as usize);
    }

    /// Removes the hook at `pc`; returns whether there was one.
    pub fn remove_hook(&mut self, pc: u32) -> bool {
        let had = self.hooks.map.remove(&pc).is_some();
        if had {
            self.hooks.rebuild();
            self.jit_invalidate(pc as usize);
        }
        had
    }

    /// Removes every hook.
    pub fn clear_hooks(&mut self) {
        let pcs: Vec<u32> = self.hooks.map.keys().copied().collect();
        for pc in pcs {
            self.remove_hook(pc);
        }
    }

    /// Whether a hook is registered at `pc`.
    #[must_use]
    pub fn has_hook(&self, pc: u32) -> bool {
        self.hooks.has(pc)
    }

    /// Runs the hook at `pc`, if any, and returns the instruction to execute in place of
    /// `instr` (a NOP if the hook skips it; the caller keeps `instr`'s length).
    #[inline]
    pub(super) fn hooked(&mut self, pc: u32, instr: Instr) -> Instr {
        if self.hooks.bits.is_none() || !self.hooks.has(pc) {
            return instr;
        }
        let Some(h) = self.hooks.map.get(&pc).cloned() else {
            return instr;
        };
        let mut f = h.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match f(self) {
            HookAction::Continue => instr,
            HookAction::Skip => Instr::Nop,
        }
    }
}
