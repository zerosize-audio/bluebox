//! Recursive-descent code discovery over a 24-bit program memory image.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::decode::{Instr, decode};

/// Words per interrupt vector on the ADSP-219x.
pub const VECTOR_WORDS: u32 = 32;
/// Number of core interrupt vectors (IMASK/IRPTL bits 0–15).
pub const VECTORS: u32 = 16;

/// Everything learned by walking the code from a set of entry points.
#[derive(Debug, Default, Clone)]
pub struct CodeMap {
    /// Every reachable instruction, keyed by address.
    pub insns: BTreeMap<u32, Instr>,
    /// Targets of CALL/LCALL (function entry points).
    pub calls: BTreeSet<u32>,
    /// Targets of JUMP/LJUMP and DO-loop ends.
    pub labels: BTreeSet<u32>,
    /// Addresses of indirect jumps/calls (targets unknown statically).
    pub indirect: Vec<u32>,
    /// Reachable addresses holding no defined instruction.
    pub undefined: Vec<u32>,
    /// Branch targets outside the supplied memory.
    pub wild: Vec<(u32, u32)>,
}

/// What happens after an instruction executes.
fn successors(pc: u32, ins: &Instr) -> (bool, Option<(u32, bool)>) {
    // (falls through, Some((target, is_call)))
    let at = |off: i32| pc.wrapping_add_signed(off) & 0xFF_FFFF;
    match *ins {
        Instr::BranchRel {
            offset, cond, call, ..
        } => (!cond.is_always() || call, Some((at(offset), call))),
        Instr::LongBranch { addr, cond, call } => (!cond.is_always() || call, Some((addr, call))),
        Instr::BranchInd { cond, call, .. } => (!cond.is_always() || call, None),
        Instr::Return { cond, .. } => (!cond.is_always(), None),
        Instr::Do { offset, .. } => (true, Some((at(i32::from(offset)), false))),
        Instr::Undefined(_) => (false, None),
        _ => (true, None),
    }
}

const fn is_delayed(ins: &Instr) -> bool {
    matches!(
        ins,
        Instr::BranchRel { delayed: true, .. }
            | Instr::BranchInd { delayed: true, .. }
            | Instr::Return { delayed: true, .. }
    )
}

impl CodeMap {
    /// Walks `pm` (24-bit words, index = address) from `entries`.
    #[must_use]
    pub fn explore(pm: &[u32], entries: impl IntoIterator<Item = u32>) -> Self {
        let mut map = Self::default();
        let mut work: Vec<u32> = entries.into_iter().collect();
        let fetch = |a: u32| pm.get(a as usize).copied();

        while let Some(start) = work.pop() {
            let mut pc = start;
            // Extra words to decode after an unconditional delayed branch.
            let mut tail: Option<u32> = None;
            loop {
                if map.insns.contains_key(&pc) {
                    break;
                }
                let Some(w) = fetch(pc) else {
                    map.wild.push((start, pc));
                    break;
                };
                let ins = decode(w, fetch(pc + 1).unwrap_or(0));
                map.insns.insert(pc, ins);
                if matches!(ins, Instr::Undefined(_)) {
                    map.undefined.push(pc);
                }
                if matches!(ins, Instr::BranchInd { .. }) {
                    map.indirect.push(pc);
                }
                let (falls, target) = successors(pc, &ins);
                if let Some((t, call)) = target {
                    if fetch(t).is_none() {
                        map.wild.push((pc, t));
                    } else {
                        if call {
                            &mut map.calls
                        } else {
                            &mut map.labels
                        }
                        .insert(t);
                        work.push(t);
                    }
                }
                pc += ins.words();
                match tail.as_mut() {
                    Some(0) => break,
                    Some(n) => *n -= 1,
                    None if !falls && is_delayed(&ins) => tail = Some(1),
                    None if !falls => break,
                    None => {}
                }
            }
        }
        map
    }

    /// Like [`explore`](Self::explore), but also follows state-machine dispatch: a DM
    /// variable loaded into an I register and used by `JUMP (I)` is a *dispatch variable*,
    /// and every immediate stored into one (`R = imm; DM(var) = R`) is a code address.
    /// Iterates to a fixpoint because newly found handlers set further states.
    #[must_use]
    pub fn explore_with_dispatch(
        pm: &[u32],
        entries: impl IntoIterator<Item = u32>,
    ) -> (Self, BTreeSet<u16>) {
        let mut seeds: BTreeSet<u32> = entries.into_iter().collect();
        loop {
            let map = Self::explore(pm, seeds.iter().copied());
            let vars = map.dispatch_vars();
            let found: BTreeSet<u32> = map
                .stored_immediates(&vars)
                .into_iter()
                .filter(|&a| (a as usize) < pm.len())
                .collect();
            if found.is_subset(&seeds) {
                return (map, vars);
            }
            seeds.extend(found);
        }
    }

    /// DM addresses that are loaded into an I register shortly before a `JUMP/CALL (I)`.
    fn dispatch_vars(&self) -> BTreeSet<u16> {
        let window: Vec<(&u32, &Instr)> = self.insns.iter().collect();
        let mut vars = BTreeSet::new();
        for (k, (_, ins)) in window.iter().enumerate() {
            let Instr::BranchInd { i, .. } = **ins else {
                continue;
            };
            for (_, prev) in window[k.saturating_sub(6)..k].iter().rev() {
                if let Instr::DirectDm {
                    reg,
                    addr,
                    write: false,
                } = **prev
                    && reg.group == 1 + i / 4
                    && reg.code == i % 4
                {
                    vars.insert(addr);
                    break;
                }
            }
        }
        vars
    }

    /// Immediates stored into any of `vars` via `R = imm; ...; DM(var) = R`.
    fn stored_immediates(&self, vars: &BTreeSet<u16>) -> Vec<u32> {
        let seq: Vec<&Instr> = self.insns.values().collect();
        let mut out = Vec::new();
        for (k, ins) in seq.iter().enumerate() {
            let Instr::DirectDm {
                reg,
                addr,
                write: true,
            } = **ins
            else {
                continue;
            };
            if !vars.contains(&addr) {
                continue;
            }
            for prev in seq[k.saturating_sub(8)..k].iter().rev() {
                match **prev {
                    Instr::LoadImm { reg: r, value } if r == reg => {
                        out.push(u32::from(value));
                        break;
                    }
                    Instr::Move { dst, .. } if dst == reg => break,
                    _ => {}
                }
            }
        }
        out
    }

    /// Renders a listing of the reachable code.
    #[must_use]
    pub fn listing(&self, pm: &[u32]) -> String {
        let mut out = String::new();
        let mut prev: Option<u32> = None;
        for (&a, ins) in &self.insns {
            if prev.is_some_and(|p| p != a) {
                out.push('\n');
            }
            if self.calls.contains(&a) {
                let _ = writeln!(out, "\nsub_{a:05x}:");
            } else if self.labels.contains(&a) {
                let _ = writeln!(out, "loc_{a:05x}:");
            }
            let raw = pm.get(a as usize).copied().unwrap_or(0);
            let _ = writeln!(out, "  {a:05x}: {raw:06x}  {ins}");
            prev = Some(a + ins.words());
        }
        out
    }
}
