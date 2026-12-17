//! Lowering of DSP instructions to Cranelift IR, mirroring [`Core::run_fast`] and
//! [`Core::execute`] statement by statement.

// Generated code mirrors the interpreter's register names (SE/SB, `core`/`code`),
// keeps one match arm per instruction kind for side-by-side reading, and computes
// IR immediates from cycle counts and offsets far below `i64::MAX`.
#![allow(
    clippy::similar_names,
    clippy::match_same_arms,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::mem::{offset_of, size_of};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I8, I32, I64};
use cranelift_codegen::ir::{
    self, AbiParam, Block, InstBuilder, MemFlagsData, SigRef, Signature, StackSlotData,
    StackSlotKind, Value,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::super::effects::{EffReg, Effects};
use super::super::fast::{NO_WATCH, POLL_NO};
use super::super::regs::{DagRegs, DataRegs};
use super::super::{BRANCH_BUBBLES, Core, DB_BUBBLES, ICache, LoopEntry, cactl, icntl, term};
use super::{
    BUS_LEAVE, Ctx, EXIT_AFTER, EXIT_STOP, GSlot, HOOK_DONE_SHIFT, HOOK_LEAVE, HOOK_SKIP, IcAlloc,
    IcSlot, JIT_WORDS, Key, MAX_NODES, MAX_NODES_LEAN, STEP_GONE, h_rti,
};
use crate::decode::{Compute, Cond, Dag, Instr, Reg, Shift, ShiftSrc, XOperand, YOperand};
use crate::units::{Acc40, Astat, Mstat, ShifterState, shift};

/// Longest backward transfer the polling check looks at (as in `fast.rs`).
const POLL_SPAN: u32 = 16;

// ---- state layout ----

fn d_off(bank: usize, field: usize) -> usize {
    offset_of!(Core, d) + bank * size_of::<DataRegs>() + field
}

fn dag_off(bank: usize, field: usize, n: usize) -> usize {
    offset_of!(Core, dag) + bank * size_of::<DagRegs>() + field + 2 * n
}

fn eff_off(r: EffReg) -> usize {
    offset_of!(Core, eff) + Effects::now_offset(r)
}

const CYCLE: usize = offset_of!(Core, cycle);
const INSTRUCTIONS: usize = offset_of!(Core, stats.instructions);
const TWO_CYCLE: usize = offset_of!(Core, stats.two_cycle_stalls);
const INTERLOCK: usize = offset_of!(Core, stats.interlock_stalls);
const READY_MAX: usize = offset_of!(Core, ready_max);
const ASTAT: usize = offset_of!(Core, astat);
const MSTAT: usize = offset_of!(Core, mstat);
const CNTR: usize = offset_of!(Core, cntr);
const PX: usize = offset_of!(Core, px);
const PC: usize = offset_of!(Core, pc);
const MEM_WRITES: usize = offset_of!(Core, mem_writes);
const WATCH: usize = offset_of!(Core, fast.watch_head);
const CONFLICT: usize = offset_of!(Core, stats.conflict_stalls);
const CACHE: usize = offset_of!(Core, cache);
const CACHE_HITS: usize = offset_of!(Core, cache) + ICache::HITS;
const PC_STACK: usize = offset_of!(Core, pc_stack);
const PC_SP: usize = offset_of!(Core, pc_sp);
const STACKA: usize = offset_of!(Core, stacka);
const STACKP: usize = offset_of!(Core, stackp);
const LOOPS: usize = offset_of!(Core, loops);
const LOOP_SP: usize = offset_of!(Core, loop_sp);

fn ready_i(n: usize) -> usize {
    offset_of!(Core, ready_i) + 8 * n
}
fn ready_m(n: usize) -> usize {
    offset_of!(Core, ready_m) + 8 * n
}
fn ready_pg(n: usize) -> usize {
    offset_of!(Core, ready_pg) + 8 * n
}

/// Slots stored at the exits rather than on every write. `ASTAT` stands for its
/// effective value too: compiled code runs only while the two are equal (see
/// `Core::jit_ready`), and writes both.
const DEFERRED: [usize; 4] = [CYCLE, INSTRUCTIONS, ASTAT, READY_MAX];
/// Deferred slots in real-time lean mode (no per-instruction count or interlocks).
const DEFERRED_LEAN: [usize; 2] = [CYCLE, ASTAT];
const EFF_ASTAT: usize = offset_of!(Core, eff) + Effects::now_offset(EffReg::Astat);

#[inline]
fn no_var() -> Variable {
    Variable::from_u32(u32::MAX - 1)
}

/// Pre-scans a region's static CFG in lean mode and promotes the hottest
/// `DataRegs`/`DagRegs` slots into Cranelift SSA variables so loops and audio blocks
/// keep them in host registers.
fn prescan_hot_slots(
    core: &mut Core,
    key: &Key,
    elsewhere: &dyn Fn(Key) -> bool,
    max_nodes: usize,
) -> Vec<usize> {
    let ms = key.mstat;
    let b = bank(ms);
    let db = dbank(ms);
    let mut visited = std::collections::HashSet::with_capacity(max_nodes);
    let mut queue = VecDeque::with_capacity(max_nodes);
    let mut counts: HashMap<usize, u32> = HashMap::new();
    let mut has_loop = false;
    let mut has_calls = 0u32;

    let mut add = |off: usize, w: u32| {
        *counts.entry(off).or_insert(0) += w;
    };
    let mut do_end: Option<u32> = None;
    let dreg_off = |code: u8| -> usize {
        match Em::data_field(code) {
            Some(f) => d_off(b, f),
            None => match code & 0xF {
                8 | 12 | 14 => d_off(b, offset_of!(DataRegs, mr)),
                _ => d_off(b, offset_of!(DataRegs, sr)),
            },
        }
    };
    let dag_i = |i: u8| dag_off(db, offset_of!(DagRegs, i), usize::from(i & 7));
    let dag_m = |m: u8| dag_off(db, offset_of!(DagRegs, m), usize::from(m & 7));
    let dag_l = |i: u8| dag_off(db, offset_of!(DagRegs, l), usize::from(i & 7));

    visited.insert(key.pc);
    queue.push_back(key.pc);

    while let Some(addr) = queue.pop_front() {
        if addr as usize >= JIT_WORDS {
            continue;
        }
        if core.hooks.has(addr) {
            has_calls += 1;
        }
        let instr = core.instr_at(addr as usize);
        let words = instr.words();
        if let Instr::Do { offset, term } = instr
            && term.0 == term::CE
            && (1..=64).contains(&offset)
        {
            has_loop = true;
            let end = (addr + u32::from(offset)) & 0xFF_FFFF;
            do_end = Some(do_end.map_or(end, |cur| cur.max(end)));
        }
        let mult: u32 = if do_end.is_some_and(|e| addr <= e) {
            4
        } else {
            1
        };
        if do_end.is_some_and(|e| addr >= e) {
            do_end = None;
        }
        let is_loop_end = key.loop_end.wrapping_sub(addr) < words;
        if is_loop_end {
            has_loop = true;
        }
        let mut add_w = |off: usize, w: u32| add(off, w * mult);
        let tally_compute = |c: Compute, add: &mut dyn FnMut(usize, u32)| {
            if c.is_mac() {
                add(d_off(b, offset_of!(DataRegs, mr)), 3);
            } else {
                let dst = if c.z {
                    offset_of!(DataRegs, af)
                } else {
                    offset_of!(DataRegs, ar)
                };
                add(d_off(b, dst), 3);
            }
            match c.x {
                XOperand::Reg(r) => add(dreg_off(r), 1),
                XOperand::Xop(x) => {
                    let off = if c.is_mac() {
                        match x & 7 {
                            0 => d_off(b, offset_of!(DataRegs, mx0)),
                            1 => d_off(b, offset_of!(DataRegs, mx1)),
                            2 => d_off(b, offset_of!(DataRegs, ar)),
                            3 | 5 => d_off(b, offset_of!(DataRegs, mr)),
                            4 | 6 => d_off(b, offset_of!(DataRegs, sr)),
                            _ => d_off(b, offset_of!(DataRegs, ax0)),
                        }
                    } else {
                        match x & 7 {
                            0 => d_off(b, offset_of!(DataRegs, ax0)),
                            1 => d_off(b, offset_of!(DataRegs, ax1)),
                            2 => d_off(b, offset_of!(DataRegs, ar)),
                            3 | 5 => d_off(b, offset_of!(DataRegs, mr)),
                            4 | 6 => d_off(b, offset_of!(DataRegs, sr)),
                            _ => d_off(b, offset_of!(DataRegs, ax0)),
                        }
                    };
                    add(off, 1);
                }
            }
            match c.y {
                YOperand::Reg(r) => add(dreg_off(r), 1),
                YOperand::Yop(y) => {
                    let off = if c.is_mac() {
                        match y & 3 {
                            0 => d_off(b, offset_of!(DataRegs, my0)),
                            1 => d_off(b, offset_of!(DataRegs, my1)),
                            _ => d_off(b, offset_of!(DataRegs, mr)),
                        }
                    } else {
                        match y & 3 {
                            0 => d_off(b, offset_of!(DataRegs, ay0)),
                            1 => d_off(b, offset_of!(DataRegs, ay1)),
                            _ => d_off(b, offset_of!(DataRegs, af)),
                        }
                    };
                    add(off, 1);
                }
                YOperand::Const(_) | YOperand::Zero | YOperand::Square => {}
            }
        };
        let tally_dag = |d: Dag, add: &mut dyn FnMut(usize, u32)| {
            add(dag_i(d.i), 3);
            add(dag_m(d.m), 2);
            if (key.l_mask & (1u16 << (db * 8 + usize::from(d.i & 7)))) != 0 {
                add(dag_l(d.i), 2);
            }
        };

        match instr {
            Instr::DualRead {
                compute,
                dm_dst,
                pm_dst,
                dm,
                pm,
            } => {
                if let Some(c) = compute {
                    tally_compute(c, &mut add_w);
                }
                add_w(dreg_off(dm_dst), 2);
                add_w(dreg_off(pm_dst), 2);
                add_w(PX, 2);
                tally_dag(dm, &mut add_w);
                tally_dag(pm, &mut add_w);
            }
            Instr::ComputeDm {
                compute, dreg, dag, ..
            } => {
                if let Some(c) = compute {
                    tally_compute(c, &mut add_w);
                }
                add_w(dreg_off(dreg), 2);
                tally_dag(dag, &mut add_w);
            }
            Instr::ComputeMove { compute, dst, src } => {
                if let Some(c) = compute {
                    tally_compute(c, &mut add_w);
                }
                add_w(dreg_off(dst), 2);
                add_w(dreg_off(src), 1);
            }
            Instr::AluStatus(c) | Instr::CondCompute { compute: c, .. } => {
                tally_compute(c, &mut add_w);
            }
            Instr::ShiftDm { dreg, dag, .. } => {
                add_w(d_off(b, offset_of!(DataRegs, sr)), 2);
                add_w(dreg_off(dreg), 2);
                tally_dag(dag, &mut add_w);
            }
            Instr::ShiftMove { dst, src, .. } => {
                add_w(d_off(b, offset_of!(DataRegs, sr)), 2);
                add_w(dreg_off(dst), 2);
                add_w(dreg_off(src), 1);
            }
            Instr::ShiftImm { .. } | Instr::CondShift { .. } => {
                add_w(d_off(b, offset_of!(DataRegs, sr)), 2);
            }
            Instr::DirectDm { reg, .. } | Instr::LoadImm { reg, .. } => {
                if reg.group == 0 {
                    add_w(dreg_off(reg.code), 2);
                }
            }
            Instr::Move { dst, src } => {
                if dst.group == 0 {
                    add_w(dreg_off(dst.code), 2);
                }
                if src.group == 0 {
                    add_w(dreg_off(src.code), 1);
                }
            }
            Instr::DmImmOffset {
                dreg, i, update, ..
            } => {
                add_w(dreg_off(dreg), 2);
                add_w(dag_i(i), if update { 3 } else { 1 });
                if update && (key.l_mask & (1u16 << (db * 8 + usize::from(i & 7)))) != 0 {
                    add_w(dag_l(i), 2);
                }
            }
            Instr::RegMem {
                reg,
                dag,
                pm,
                write,
                update,
            } => {
                if reg.group == 0 {
                    add_w(dreg_off(reg.code), 2);
                }
                if pm && !write {
                    add_w(PX, 2);
                }
                if update {
                    tally_dag(dag, &mut add_w);
                } else {
                    add_w(dag_i(dag.i), 1);
                    add_w(dag_m(dag.m), 1);
                }
            }
            Instr::Modify { dag }
            | Instr::StoreDm16 { dag, .. }
            | Instr::StorePm24 { dag, .. }
            | Instr::DagStore { dag, .. } => {
                tally_dag(dag, &mut add_w);
            }
            Instr::ModifyImm { i, .. } => {
                add_w(dag_i(i), 3);
                if (key.l_mask & (1u16 << (db * 8 + usize::from(i & 7)))) != 0 {
                    add_w(dag_l(i), 2);
                }
            }
            Instr::Sat { sr } => {
                let f = if sr {
                    offset_of!(DataRegs, sr)
                } else {
                    offset_of!(DataRegs, mr)
                };
                add_w(d_off(b, f), 2);
            }
            Instr::Io { .. } | Instr::SysReg { .. } => {
                has_calls += 1;
            }
            _ => {}
        }

        let mut push_next = |target: u32| {
            if visited.contains(&target) {
                if target <= addr {
                    has_loop = true;
                }
                return;
            }
            if visited.len() >= max_nodes || target as usize >= JIT_WORDS {
                return;
            }
            if elsewhere(Key {
                pc: target,
                mstat: ms,
                ..*key
            }) {
                return;
            }
            visited.insert(target);
            queue.push_back(target);
        };

        let seq = (addr + words) & 0xFF_FFFF;
        match instr {
            Instr::BranchRel {
                offset,
                cond,
                call,
                delayed: false,
            } => {
                let target = addr.wrapping_add_signed(offset) & 0xFF_FFFF;
                push_next(target);
                if !cond.is_always() || call {
                    push_next(seq);
                }
            }
            Instr::LongBranch {
                addr: target,
                cond,
                call,
            } => {
                push_next(target);
                if !cond.is_always() || call {
                    push_next(seq);
                }
            }
            Instr::Return { cond, .. } | Instr::BranchInd { cond, .. } => {
                if !cond.is_always() {
                    push_next(seq);
                }
            }
            _ => {
                if is_loop_end {
                    push_next(key.loop_begin);
                }
                push_next(seq);
            }
        }
    }

    if !has_loop {
        return DEFERRED_LEAN.to_vec();
    }
    let min_uses = 2;
    let cap = if has_calls > 0 { 8 } else { 10 };
    let mut ranked: Vec<(usize, u32)> = counts
        .into_iter()
        .filter(|&(off, c)| c >= min_uses && !DEFERRED_LEAN.contains(&off))
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(cap);
    let mut out = Vec::with_capacity(DEFERRED_LEAN.len() + ranked.len());
    out.extend_from_slice(&DEFERRED_LEAN);
    out.extend(ranked.into_iter().map(|(off, _)| off));
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotTy {
    U16,
    I64,
}

/// Fields kept in Cranelift variables while a region runs. Everything else is read and
/// written in memory where used (the helpers touch only such fields).
fn slots() -> Vec<(usize, SlotTy)> {
    let mut v = Vec::new();
    for bank in 0..2 {
        for f in [
            offset_of!(DataRegs, ax0),
            offset_of!(DataRegs, ax1),
            offset_of!(DataRegs, ay0),
            offset_of!(DataRegs, ay1),
            offset_of!(DataRegs, ar),
            offset_of!(DataRegs, af),
            offset_of!(DataRegs, mx0),
            offset_of!(DataRegs, mx1),
            offset_of!(DataRegs, my0),
            offset_of!(DataRegs, my1),
            offset_of!(DataRegs, si),
            offset_of!(DataRegs, se),
            offset_of!(DataRegs, sb),
        ] {
            v.push((d_off(bank, f), SlotTy::U16));
        }
        v.push((d_off(bank, offset_of!(DataRegs, mr)), SlotTy::I64));
        v.push((d_off(bank, offset_of!(DataRegs, sr)), SlotTy::I64));
        for f in [
            offset_of!(DagRegs, i),
            offset_of!(DagRegs, m),
            offset_of!(DagRegs, l),
            offset_of!(DagRegs, b),
        ] {
            for n in 0..8 {
                v.push((dag_off(bank, f, n), SlotTy::U16));
            }
        }
    }
    for o in [
        PX,
        ASTAT,
        MSTAT,
        CNTR,
        eff_off(EffReg::Astat),
        eff_off(EffReg::Mstat),
        eff_off(EffReg::Cntr),
    ] {
        v.push((o, SlotTy::U16));
    }
    for o in [
        CYCLE,
        INSTRUCTIONS,
        TWO_CYCLE,
        INTERLOCK,
        READY_MAX,
        CONFLICT,
        CACHE_HITS,
    ] {
        v.push((o, SlotTy::I64));
    }
    for n in 0..8 {
        v.push((ready_i(n), SlotTy::I64));
        v.push((ready_m(n), SlotTy::I64));
    }
    for n in 0..4 {
        v.push((ready_pg(n), SlotTy::I64));
    }
    v
}

// ---- static compile context ----

/// A delayed-branch target as known at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Tgt {
    None,
    Static(u32),
    /// In the `dst` variable.
    Dyn,
}

/// Delay-slot state reached before an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Ds {
    None,
    Slot { left: u8, target: Tgt },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Node {
    addr: u32,
    mstat: u16,
    /// Known non-zero DAG `L0..L7` mask (`0` in exact mode).
    l_mask: u16,
    /// Bits of `l_mask` whose exact zero/non-zero state is unknown (e.g. dynamic write
    /// to `L[n]`); those bits are also set in `l_mask` so `modify()` stays circular.
    l_uncertain: u16,
    ds: Ds,
    /// Return addresses of the subroutine calls followed into this region.
    ret: Ret,
}

/// Static prediction of the top of the PC stack (an RTS whose popped address matches
/// continues in the region, any other leaves it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
struct Ret {
    a: [u32; RET_DEPTH],
    n: u8,
}

/// Nested calls followed within a region.
const RET_DEPTH: usize = 1;

impl Ret {
    fn push(self, r: u32) -> Option<Self> {
        let n = usize::from(self.n);
        (n < RET_DEPTH).then(|| {
            let mut a = self.a;
            a[n] = r;
            Self { a, n: self.n + 1 }
        })
    }

    fn pop(self) -> Option<(u32, Self)> {
        let n = usize::from(self.n.checked_sub(1)?);
        let mut a = self.a;
        let r = std::mem::take(&mut a[n]);
        Some((r, Self { a, n: self.n - 1 }))
    }
}

#[derive(Clone, Copy)]
enum Pc {
    S(u32),
    D(Value),
}

/// A packed `(mstat, l_mask)` tag: static, or computed (I32).
#[derive(Clone, Copy)]
enum Tag {
    S(u32),
    D(Value),
}

#[inline]
const fn pack_tag(ms: u16, l_mask: u16) -> u32 {
    (ms as u32) | ((l_mask as u32) << 16)
}

#[inline]
const fn dag_l_bit(ms: u16, r: Reg) -> Option<u16> {
    match r.group & 3 {
        g @ (1 | 2) if r.code >= 8 && r.code <= 11 => {
            let base = if g == 2 { 4 } else { 0 };
            let n = base + (r.code & 3) as usize;
            Some(1u16 << (dbank(ms) * 8 + n))
        }
        _ => None,
    }
}

/// Updates static `(l_mask, l_uncertain)` after executing `instr` under `ms`.
fn update_l_state(lean: bool, ms: u16, l_mask: u16, l_uncertain: u16, instr: &Instr) -> (u16, u16) {
    if !lean {
        return (0, 0);
    }
    match *instr {
        Instr::LoadImm { reg, value } => {
            if let Some(bit) = dag_l_bit(ms, reg) {
                if value == 0 {
                    (l_mask & !bit, l_uncertain & !bit)
                } else {
                    (l_mask | bit, l_uncertain & !bit)
                }
            } else {
                (l_mask, l_uncertain)
            }
        }
        Instr::DirectDm {
            reg, write: false, ..
        }
        | Instr::Move { dst: reg, .. }
        | Instr::RegMem {
            reg, write: false, ..
        }
        | Instr::DagStore { reg, .. } => {
            if let Some(bit) = dag_l_bit(ms, reg) {
                (l_mask | bit, l_uncertain | bit)
            } else {
                (l_mask, l_uncertain)
            }
        }
        _ => (l_mask, l_uncertain),
    }
}

fn is_px_reg(r: Reg) -> bool {
    (r.group & 3) == 3 && r.code == 7
}

fn instr_reads_px(instr: &Instr) -> bool {
    match *instr {
        Instr::Move { src, .. } => is_px_reg(src),
        Instr::DirectDm {
            reg, write: true, ..
        } => is_px_reg(reg),
        Instr::RegMem {
            reg,
            pm,
            write: true,
            ..
        } => pm || is_px_reg(reg),
        Instr::DagStore { reg, .. } => is_px_reg(reg),
        _ => false,
    }
}

fn instr_writes_px(instr: &Instr) -> bool {
    match *instr {
        Instr::DualRead { .. }
        | Instr::RegMem {
            pm: true,
            write: false,
            ..
        } => true,
        Instr::LoadImm { reg, .. }
        | Instr::DirectDm {
            reg, write: false, ..
        }
        | Instr::RegMem {
            reg, write: false, ..
        }
        | Instr::DagStore { reg, .. } => is_px_reg(reg),
        Instr::Move { dst, .. } => is_px_reg(dst),
        _ => false,
    }
}

fn instr_may_force_exit(instr: &Instr) -> bool {
    match *instr {
        Instr::DirectDm {
            addr, write: true, ..
        } => addr < 0x8000,
        Instr::ComputeDm { write: true, .. }
        | Instr::ShiftDm { write: true, .. }
        | Instr::StoreDm16 { .. }
        | Instr::StorePm24 { .. }
        | Instr::DmImmOffset { write: true, .. }
        | Instr::RegMem { write: true, .. }
        | Instr::DagStore { .. } => true,
        _ => false,
    }
}

/// Internal block of a data access (`4` never occurs: all accesses are internal).
#[derive(Clone, Copy)]
enum Blk {
    S(u8),
    D(Value),
}

#[derive(Clone, Copy)]
struct Access {
    pm: bool,
    block: Blk,
}

/// A data address in page 0.
#[derive(Clone, Copy)]
enum Addr {
    S(u32),
    D(Value),
}

/// How the sequencer continues (the interpreter's `Flow`, with compile-time targets).
#[derive(Clone, Copy)]
enum Fl {
    Next,
    Jump(Pc, bool),
    Slots,
}

const fn bank(ms: u16) -> usize {
    (ms & Mstat::SEC_REG) as usize
}
const fn dbank(ms: u16) -> usize {
    (ms & Mstat::SEC_DAG != 0) as usize
}

fn trusted() -> MemFlagsData {
    MemFlagsData::trusted()
}

/// Each field of the core accessed by compiled code gets an alias region of its own
/// (fields never overlap and each is always accessed with the same width), so a store
/// to one field doesn't hide the known values of the others.
#[derive(Default)]
struct Fields(HashMap<usize, ir::AliasRegion>);

impl Fields {
    fn flags(&mut self, func: &mut ir::Function, off: usize) -> MemFlagsData {
        let r = *self.0.entry(off).or_insert_with(|| {
            func.dfg.alias_regions.insert(ir::AliasRegionData {
                user_id: 16 + u32::try_from(off).expect("offset"),
                description: "core field".into(),
            })
        });
        trusted().with_alias_region(Some(r))
    }
}
/// Accesses to internal memory (and its stale map) and to the run context: alias
/// regions disjoint from each other and from the core's fields.
fn fm() -> MemFlagsData {
    trusted().with_alias_region(Some(ir::AliasRegion::from_u32(1)))
}
fn fx() -> MemFlagsData {
    trusted().with_alias_region(Some(ir::AliasRegion::from_u32(2)))
}

/// Whether `instr` at `addr` can be compiled in context `ds`.
fn compilable(core: &Core, key: &Key, addr: u32, instr: &Instr, ds: Ds, lean: bool) -> bool {
    // Hooks run through `h_hook` (never in delay slots).
    if addr as usize >= JIT_WORDS || (ds != Ds::None && core.hooks.has(addr)) {
        return false;
    }
    let words = instr.words();
    let loop_end = key.loop_end.wrapping_sub(addr) < words;
    let control = matches!(
        instr,
        Instr::BranchRel { .. }
            | Instr::BranchInd { .. }
            | Instr::Return { .. }
            | Instr::LongBranch { .. }
            | Instr::Do { .. }
    );
    if ds != Ds::None && (control || loop_end) {
        return false;
    }
    let cond_ok = |c: Cond| !matches!(c.0 & 0xF, 0xA | 0xB);
    let reg_w = |r: Reg| match (r.group & 3, r.code) {
        (0, _) => true,
        (2, 14) => lean,
        (1, 12..=14) => false,
        (1 | 2, _) => true,
        (_, 0 | 1 | 4 | 8 | 9) => false,
        _ => true,
    };
    // IRPTL reads go through the interpreter (`Core::fast_step` brings it up to date
    // first, see `Bus::fast_mask`).
    let reg_r = |r: Reg| !(r.group & 3 == 1 && r.code == 13);
    match *instr {
        Instr::Nop
        | Instr::Undefined(_)
        | Instr::DualRead { .. }
        | Instr::ComputeDm { .. }
        | Instr::ComputeMove { .. }
        | Instr::AluStatus(_)
        | Instr::ShiftDm { .. }
        | Instr::ShiftMove { .. }
        | Instr::ShiftImm { .. }
        | Instr::Modify { .. }
        | Instr::ModifyImm { .. }
        | Instr::StoreDm16 { .. }
        | Instr::StorePm24 { .. }
        | Instr::Divq { .. }
        | Instr::Divs { .. }
        | Instr::Sat { .. }
        | Instr::DmImmOffset { .. } => true,
        Instr::CondCompute { cond, .. } | Instr::CondShift { cond, .. } => cond_ok(cond),
        Instr::DirectDm { reg, write, .. } => (write && reg_r(reg)) || reg_w(reg),
        Instr::LoadImm { reg, .. } => reg_w(reg),
        Instr::Move { dst, src } => reg_w(dst) && reg_r(src),
        Instr::RegMem { reg, write, .. } => (write && reg_r(reg)) || reg_w(reg),
        Instr::DagStore { reg, .. } => reg_w(reg),
        Instr::Mode(t) => t[7].is_none(),
        Instr::SysReg { .. } | Instr::Io { .. } => true,
        Instr::BranchRel {
            cond,
            call,
            delayed,
            ..
        } => cond_ok(cond) && !(call && !delayed && loop_end),
        Instr::BranchInd {
            cond,
            call,
            delayed,
            ..
        } => cond_ok(cond) && !(call && !delayed && loop_end),
        Instr::LongBranch { cond, call, .. } => cond_ok(cond) && !(call && loop_end),
        // A not-taken RTI goes on without the loop-end test (`Flow::Bubble`).
        Instr::Return {
            rti, cond, delayed, ..
        } => cond_ok(cond) && !(rti && (delayed || loop_end)),
        Instr::Do { .. } => lean && !loop_end && ds == Ds::None,
        Instr::Idle(_) | Instr::Stack { .. } | Instr::IntCtl { .. } => false,
    }
}

/// Whether `instr` waits for DAG or page register loads (`Core::interlock_ready`).
fn interlocked(instr: &Instr) -> bool {
    matches!(
        instr,
        Instr::DualRead { .. }
            | Instr::DirectDm { .. }
            | Instr::ComputeDm { .. }
            | Instr::ShiftDm { .. }
            | Instr::RegMem { .. }
            | Instr::DagStore { .. }
            | Instr::StoreDm16 { .. }
            | Instr::StorePm24 { .. }
            | Instr::Modify { .. }
            | Instr::ModifyImm { .. }
            | Instr::DmImmOffset { .. }
            | Instr::BranchInd { .. }
            | Instr::Io { .. }
    )
}

/// Whether `instr` goes through the bus (`h_bus`).
fn on_bus(instr: &Instr) -> bool {
    match *instr {
        Instr::Io { .. } => true,
        Instr::SysReg { addr, write, .. } => !(addr < 8 || (addr == 0x0F && !write)),
        _ => false,
    }
}

// ---- helpers called from compiled code ----

/// Store into internal memory below 0x8000. Returns 1 if compiled code was discarded.
unsafe extern "C" fn h_store(core: *mut Core, addr: u32, w: u32) -> u32 {
    // SAFETY: called by compiled code with the core it runs on; no other reference to
    // it is live while compiled code runs.
    let c = unsafe { &mut *core };
    let before = c.jit.stats.invalidated;
    c.store_internal(addr, w);
    u32::from(c.jit.stats.invalidated != before)
}

/// Fetch conflict: cache lookup and fill (`Core::conflicts`). Returns the extra cycles.
unsafe extern "C" fn h_conflict(core: *mut Core, fetch: u32, pm: u32, dm: u32, same: u32) -> u32 {
    // SAFETY: as for `h_store`.
    let c = unsafe { &mut *core };
    let mut extra = same;
    if (pm | dm) != 0 && !c.cache.lookup(fetch) {
        extra += 1;
        let cc = c.eff.get(EffReg::Cactl);
        if cc & cactl::CFZ == 0
            && ((pm != 0 && cc & cactl::CPE != 0) || (dm != 0 && cc & cactl::CDE != 0))
        {
            c.cache.fill(fetch);
        }
    }
    c.stats.conflict_stalls += u64::from(extra);
    extra
}

/// PC stack push. Returns 1 if IRPTL changed (the stack interrupt was requested).
unsafe extern "C" fn h_push(core: *mut Core, v: u32) -> u32 {
    // SAFETY: as for `h_store`.
    let c = unsafe { &mut *core };
    let before = c.irptl;
    c.pc_push(v);
    u32::from(c.irptl != before)
}

/// PC stack pop: the value in the low 32 bits, bit 32 set if IRPTL changed.
unsafe extern "C" fn h_pop(core: *mut Core) -> u64 {
    // SAFETY: as for `h_store`.
    let c = unsafe { &mut *core };
    let before = c.irptl;
    let v = c.pc_pop();
    u64::from(v) | u64::from(c.irptl != before) << 32
}

/// The loop-end test of `Core::sequential_next` for the innermost loop, with `astat`
/// the effective flags. 0: the loop ended (popped); 1: loop back; 2: loop back with
/// the short-loop refill.
unsafe extern "C" fn h_loop_end(core: *mut Core, astat: u32, now: u64) -> u32 {
    // SAFETY: as for `h_store`.
    let c = unsafe { &mut *core };
    let k = c.loop_sp - 1;
    let top = c.loops[k];
    let again = match top.term {
        term::FOREVER => true,
        term::CE => {
            if top.count == 1 {
                false
            } else {
                c.loops[k].count = top.count.wrapping_sub(1);
                true
            }
        }
        t => {
            let saved = c.eff.get(EffReg::Astat);
            c.eff.force(EffReg::Astat, astat as u16);
            let r = !c.cond_no_bus(Cond(t));
            c.eff.force(EffReg::Astat, saved);
            r
        }
    };
    if again {
        if top.short_setup {
            c.loops[k].short_setup = false;
            c.irq_ok_at = now + 2 + u64::from(super::super::SHORT_LOOP_BUBBLES);
            2
        } else {
            1
        }
    } else {
        c.loop_pop();
        0
    }
}

/// Leaves a delayed branch in progress for the interpreter.
unsafe extern "C" fn h_set_ds(core: *mut Core, left: u32, target: u32, has: u32) {
    // SAFETY: as for `h_store`.
    let c = unsafe { &mut *core };
    c.ds_left = left as u8;
    c.ds_target = (has != 0).then_some(target);
}

/// `SSTAT`.
unsafe extern "C" fn h_sstat(core: *mut Core) -> u32 {
    // SAFETY: as for `h_store`.
    let c = unsafe { &*core };
    u32::from(c.sstat())
}

#[repr(C)]
struct ShOut {
    sr: i64,
    se: u32,
    sb: u32,
    astat: u32,
}

/// The shifter with the code from SE (or an immediate if `imm` is not `i32::MIN`).
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn h_shift(
    sf: u32,
    x: u32,
    imm: i32,
    sr: i64,
    se: u32,
    sb: u32,
    astat: u32,
    out: *mut ShOut,
) {
    let st = ShifterState {
        sr: Acc40::new(sr),
        se: se as u16,
        sb: sb as u16,
        astat: Astat(astat as u16),
    };
    let imm = (imm != i32::MIN).then_some(imm as i8);
    let r = shift(sf as u8, x as u16, imm, st);
    // SAFETY: `out` points at a stack slot of the calling region.
    unsafe {
        out.write(ShOut {
            sr: r.sr.value(),
            se: u32::from(r.se),
            sb: u32::from(r.sb),
            astat: u32::from(r.astat.0),
        });
    }
}

struct Sigs {
    store: SigRef,
    conflict: SigRef,
    push: SigRef,
    pop: SigRef,
    loop_end: SigRef,
    set_ds: SigRef,
    sstat: SigRef,
    shift: SigRef,
    step: SigRef,
    bus: SigRef,
    rti: SigRef,
    region: SigRef,
}

// ---- the emitter ----

struct Em<'a, 'c> {
    b: FunctionBuilder<'a>,
    core: &'c mut Core,
    key: Key,
    ptr: ir::Type,
    p_core: Value,
    p_ctx: Value,
    /// The cycle limit (a bus sync inside a stepped instruction can lower it).
    v_lim: Variable,
    mem: Value,
    dm16: Value,
    stale: Value,
    vars: HashMap<usize, (Variable, SlotTy)>,
    fields: Fields,
    dirty: BTreeSet<usize>,
    nodes: HashMap<Node, Block>,
    queue: VecDeque<(Node, Instr)>,
    v_dst: Variable,
    sigs: Sigs,
    shout: ir::StackSlot,
    covered: Vec<u32>,
    exit_blk: Block,
    chain_blk: Option<Block>,
    /// Whether another region already starts at a key (the walk stops there).
    elsewhere: &'c dyn Fn(Key) -> bool,
    entries: Vec<(u32, u16, u16)>,
    entry_blocks: Vec<Block>,
    entry_seen: std::collections::HashSet<(u32, u16, u16)>,
    /// The return prediction of the node being translated.
    cur_ret: Ret,
    /// Blocks that stop in front of an instruction, filled after the nodes.
    stops: Vec<(Block, u32, Ds)>,
    /// The stall cycles of the bus access just emitted (I64).
    bus_extra: Option<Value>,
    /// The address of the node being translated.
    cur_addr: u32,
    /// Inline-cache slots for the exits.
    ic: &'c mut IcAlloc,
    /// The "leave after it" flag of the hook run by the node being translated (I32).
    hook_force: Option<Value>,
    /// Real-time lean codegen (skips interlocks, conflicts, DM16 stale tracking, and
    /// straight-line cycle-limit checks).
    lean: bool,
    /// Maximum nodes compiled into this region.
    max_nodes: usize,
    /// Slots held in Cranelift SSA variables for the lifetime of this region.
    deferred: Vec<usize>,
    /// Split `ASTAT` SSA variables so Cranelift dead-code-eliminates unused ALU/MAC/SHIFT
    /// flag computations across consecutive arithmetic instructions:
    /// - `v_af_alu`: `AZ | AN | AV | AC` (bits 0..=3)
    /// - `v_af_mv`: `MV` (bit 6)
    /// - `v_af_sv`: `SV` (bit 8)
    /// - `v_af_rest`: all other bits (`AS | AQ | SS | ...`)
    v_af_alu: Variable,
    v_af_mv: Variable,
    v_af_sv: Variable,
    v_af_rest: Variable,
    /// Per-instruction dead-`PX` hint (lean mode only).
    skip_px: bool,
    /// Static `l_mask` of the instruction currently being lowered (`0` in exact mode).
    cur_l_mask: u16,
}

/// Builds the region for `key` into `func` (whose signature has the right calling
/// convention and no parameters yet). Returns the addresses it was built from, or
/// `None` if the entry instruction can't be compiled.
#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    core: &mut Core,
    func: &mut ir::Function,
    fctx: &mut FunctionBuilderContext,
    key: Key,
    cfg: cranelift_codegen::isa::TargetFrontendConfig,
    elsewhere: &dyn Fn(Key) -> bool,
    ic: &mut IcAlloc,
    lean: bool,
) -> Option<Built> {
    let ptr = cfg.pointer_type();
    let entry_instr = core.instr_at(key.pc as usize);
    if !compilable(core, &key, key.pc, &entry_instr, Ds::None, lean) {
        return None;
    }
    let cc = cfg.default_call_conv;
    let region_cc = func.signature.call_conv;
    for (id, what) in [(0, "core"), (1, "memory"), (2, "context")] {
        let r = func.dfg.alias_regions.insert(ir::AliasRegionData {
            user_id: id,
            description: what.into(),
        });
        debug_assert_eq!(r, ir::AliasRegion::from_u32(id));
    }
    let mut b = FunctionBuilder::new(func, fctx);
    let sig = |call_conv: cranelift_codegen::isa::CallConv,
               params: &[ir::Type],
               ret: Option<ir::Type>| {
        let mut s = Signature::new(call_conv);
        s.params = params.iter().map(|&t| AbiParam::new(t)).collect();
        s.returns = ret.into_iter().map(AbiParam::new).collect();
        s
    };
    let sigs = Sigs {
        store: b.import_signature(sig(cc, &[ptr, I32, I32], Some(I32))),
        conflict: b.import_signature(sig(cc, &[ptr, I32, I32, I32, I32], Some(I32))),
        push: b.import_signature(sig(cc, &[ptr, I32], Some(I32))),
        pop: b.import_signature(sig(cc, &[ptr], Some(I64))),
        loop_end: b.import_signature(sig(cc, &[ptr, I32, I64], Some(I32))),
        set_ds: b.import_signature(sig(cc, &[ptr, I32, I32, I32], None)),
        sstat: b.import_signature(sig(cc, &[ptr], Some(I32))),
        shift: b.import_signature(sig(cc, &[I32, I32, I32, I64, I32, I32, I32, ptr], None)),
        step: b.import_signature(sig(cc, &[ptr, ptr, I32, I32], Some(I32))),
        bus: b.import_signature(sig(cc, &[ptr, ptr, I32, I64], Some(I32))),
        rti: b.import_signature(sig(cc, &[ptr, ptr, I64, I64], Some(I64))),
        region: b.import_signature(sig(
            region_cc,
            &[ptr, ptr, I64, I32, I64, I32, ptr, ptr],
            Some(I64),
        )),
    };
    let shout = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        u32::try_from(size_of::<ShOut>()).expect("small"),
        3,
    ));
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let p_core = b.block_params(entry)[0];
    let p_ctx = b.block_params(entry)[1];
    let p_lim = b.block_params(entry)[2];
    let p_idx = b.block_params(entry)[3];
    let p_cyc = b.block_params(entry)[4];
    let p_ast = b.block_params(entry)[5];
    let dm16 = b.block_params(entry)[6];
    let mem = b.block_params(entry)[7];
    let v_lim = b.declare_var(I64);
    b.def_var(v_lim, p_lim);
    let stale = if lean {
        b.ins().iconst(ptr, 0)
    } else {
        b.ins().load(
            ptr,
            fx(),
            p_ctx,
            i32::try_from(offset_of!(Ctx, stale)).expect("offset"),
        )
    };
    let max_nodes = if lean { MAX_NODES_LEAN } else { MAX_NODES };
    let deferred: Vec<usize> = if lean {
        prescan_hot_slots(core, &key, elsewhere, max_nodes)
    } else {
        DEFERRED.to_vec()
    };
    let mut vars = HashMap::new();
    let mut fields = Fields::default();
    let v_af_alu = b.declare_var(I32);
    let v_af_mv = b.declare_var(I32);
    let v_af_sv = b.declare_var(I32);
    let v_af_rest = b.declare_var(I32);
    for (off, ty) in slots() {
        if !deferred.contains(&off) {
            // Never used as a variable: slots outside deferred live in memory.
            vars.insert(off, (no_var(), ty));
            continue;
        }
        let o = i32::try_from(off).expect("offset");
        if off == ASTAT {
            let alu = b.ins().band_imm_s(p_ast, 0xF);
            let mv = b.ins().band_imm_s(p_ast, i64::from(Astat::MV));
            let sv = b.ins().band_imm_s(p_ast, i64::from(Astat::SV));
            let rest = b
                .ins()
                .band_imm_s(p_ast, !i64::from(0xF | Astat::MV | Astat::SV) & 0xFFFF);
            b.def_var(v_af_alu, alu);
            b.def_var(v_af_mv, mv);
            b.def_var(v_af_sv, sv);
            b.def_var(v_af_rest, rest);
            vars.insert(off, (v_af_alu, ty));
            continue;
        }
        if off == CYCLE {
            let var = b.declare_var(I64);
            b.def_var(var, p_cyc);
            vars.insert(off, (var, ty));
            continue;
        }
        let (var, val) = match ty {
            SlotTy::U16 => {
                let f = fields.flags(b.func, off);
                (b.declare_var(I32), b.ins().uload16(I32, f, p_core, o))
            }
            SlotTy::I64 => {
                let f = fields.flags(b.func, off);
                (b.declare_var(I64), b.ins().load(I64, f, p_core, o))
            }
        };
        b.def_var(var, val);
        vars.insert(off, (var, ty));
    }
    let v_dst = b.declare_var(I32);
    let zero = b.ins().iconst(I32, 0);
    b.def_var(v_dst, zero);
    let exit_blk = b.create_block();
    b.append_block_param(exit_blk, I32);
    b.append_block_param(exit_blk, I64);
    let mut em = Em {
        b,
        core,
        key,
        ptr,
        p_core,
        p_ctx,
        v_lim,
        mem,
        dm16,
        stale,
        vars,
        fields,
        dirty: BTreeSet::new(),
        nodes: HashMap::new(),
        queue: VecDeque::new(),
        v_dst,
        sigs,
        shout,
        covered: Vec::new(),
        exit_blk,
        chain_blk: None,
        elsewhere,
        entries: Vec::new(),
        entry_blocks: Vec::new(),
        entry_seen: std::collections::HashSet::new(),
        cur_ret: Ret::default(),
        stops: Vec::new(),
        bus_extra: None,
        cur_addr: key.pc,
        ic,
        hook_force: None,
        lean,
        max_nodes,
        deferred,
        v_af_alu,
        v_af_mv,
        v_af_sv,
        v_af_rest,
        skip_px: false,
        cur_l_mask: key.l_mask,
    };
    let dispatch = em.b.create_block();
    em.b.ins().jump(dispatch, &[]);
    em.goto(key.pc, key.mstat, key.l_mask, 0, Ds::None)
        .expect("entry is compilable");
    while let Some((node, instr)) = em.queue.pop_front() {
        let blk = em.nodes[&node];
        em.b.switch_to_block(blk);
        em.node(node, instr);
    }
    for (blk, addr, ds) in std::mem::take(&mut em.stops) {
        em.b.switch_to_block(blk);
        em.exit(EXIT_STOP, Pc::S(addr), ds);
    }
    // Every node outside delay slots is an entry point, selected by the index argument.
    em.b.switch_to_block(dispatch);
    let blocks = std::mem::take(&mut em.entry_blocks);
    let calls: Vec<ir::BlockCall> = blocks
        .iter()
        .map(|&blk| em.b.func.dfg.block_call(blk, &[]))
        .collect();
    let default = em.b.func.dfg.block_call(blocks[0], &[]);
    let jt =
        em.b.create_jump_table(ir::JumpTableData::new(default, &calls));
    em.b.ins().br_table(p_idx, jt);
    em.emit_exit();
    em.b.seal_all_blocks();
    let built = Built {
        covered: std::mem::take(&mut em.covered),
        entries: std::mem::take(&mut em.entries),
    };
    em.b.finalize(cfg);
    Some(built)
}

/// What a region was built from.
pub(super) struct Built {
    /// The instruction words it was translated from.
    pub covered: Vec<u32>,
    /// Its entry points `(address, effective MSTAT, l_mask)`, by entry index; the first
    /// is the region's own key.
    pub entries: Vec<(u32, u16, u16)>,
}

impl Em<'_, '_> {
    // ---- small IR helpers ----

    fn fco(&mut self, off: usize) -> MemFlagsData {
        self.fields.flags(self.b.func, off)
    }

    fn c32(&mut self, v: i64) -> Value {
        self.b.ins().iconst(I32, v)
    }

    fn c64(&mut self, v: i64) -> Value {
        self.b.ins().iconst(I64, v)
    }

    fn assemble_astat(&mut self) -> Value {
        let a = self.b.use_var(self.v_af_alu);
        let m = self.b.use_var(self.v_af_mv);
        let s = self.b.use_var(self.v_af_sv);
        let r = self.b.use_var(self.v_af_rest);
        let t0 = self.b.ins().bor(a, m);
        let t1 = self.b.ins().bor(s, r);
        self.b.ins().bor(t0, t1)
    }

    fn split_astat(&mut self, v: Value) {
        let alu = self.b.ins().band_imm_s(v, 0xF);
        let mv = self.b.ins().band_imm_s(v, i64::from(Astat::MV));
        let sv = self.b.ins().band_imm_s(v, i64::from(Astat::SV));
        let rest = self
            .b
            .ins()
            .band_imm_s(v, !i64::from(0xF | Astat::MV | Astat::SV) & 0xFFFF);
        self.b.def_var(self.v_af_alu, alu);
        self.b.def_var(self.v_af_mv, mv);
        self.b.def_var(self.v_af_sv, sv);
        self.b.def_var(self.v_af_rest, rest);
        self.dirty.insert(ASTAT);
    }

    fn get(&mut self, off: usize) -> Value {
        let off = if off == EFF_ASTAT { ASTAT } else { off };
        if off == ASTAT {
            return self.assemble_astat();
        }
        let (var, ty) = self.vars[&off];
        if var != no_var() {
            return self.b.use_var(var);
        }
        let o = i32::try_from(off).expect("offset");
        match ty {
            SlotTy::U16 => {
                let f = self.fco(off);
                self.b.ins().uload16(I32, f, self.p_core, o)
            }
            SlotTy::I64 => {
                let f = self.fco(off);
                self.b.ins().load(I64, f, self.p_core, o)
            }
        }
    }

    /// Writes a slot. Most are written through to memory at once (so exits and
    /// helpers need no write-back); deferred slots are stored at exits and helper calls.
    fn set(&mut self, off: usize, v: Value) {
        let off = if off == EFF_ASTAT { ASTAT } else { off };
        if off == ASTAT {
            self.split_astat(v);
            return;
        }
        let (var, ty) = self.vars[&off];
        if var != no_var() {
            self.b.def_var(var, v);
            self.dirty.insert(off);
            return;
        }
        let o = i32::try_from(off).expect("offset");
        match ty {
            SlotTy::U16 => {
                let f = self.fco(off);
                self.b.ins().istore16(f, v, self.p_core, o)
            }
            SlotTy::I64 => {
                let f = self.fco(off);
                self.b.ins().store(f, v, self.p_core, o)
            }
        };
    }

    fn ld32(&mut self, off: usize) -> Value {
        let o = i32::try_from(off).expect("offset");
        let fl = self.fco(off);
        self.b.ins().load(I32, fl, self.p_core, o)
    }

    fn ld16(&mut self, off: usize) -> Value {
        let o = i32::try_from(off).expect("offset");
        let fl = self.fco(off);
        self.b.ins().uload16(I32, fl, self.p_core, o)
    }

    fn st16(&mut self, off: usize, v: Value) {
        let o = i32::try_from(off).expect("offset");
        let fl = self.fco(off);
        self.b.ins().istore16(fl, v, self.p_core, o);
    }

    /// Bitwise NOT within 16 bits.
    fn not16(&mut self, v: Value) -> Value {
        self.b.ins().bxor_imm_s(v, 0xFFFF)
    }

    fn mask16(&mut self, v: Value) -> Value {
        self.b.ins().band_imm_s(v, 0xFFFF)
    }

    /// `b ? 1 : 0` as I32.
    fn b32(&mut self, b: Value) -> Value {
        self.b.ins().uextend(I32, b)
    }

    /// The 16-bit value `v` sign-extended to I64.
    fn sext16_64(&mut self, v: Value) -> Value {
        let t = self.b.ins().ishl_imm_s(v, 16);
        let t = self.b.ins().sshr_imm_s(t, 16);
        self.b.ins().sextend(I64, t)
    }

    /// `Acc40::new`: wraps to 40 bits, sign-extended.
    fn wrap40(&mut self, v: Value) -> Value {
        let t = self.b.ins().ishl_imm_s(v, 24);
        self.b.ins().sshr_imm_s(t, 24)
    }

    fn r0(&mut self, acc: Value) -> Value {
        let t = self.b.ins().ireduce(I32, acc);
        self.mask16(t)
    }

    fn r1(&mut self, acc: Value) -> Value {
        let t = self.b.ins().sshr_imm_s(acc, 16);
        let t = self.b.ins().ireduce(I32, t);
        self.mask16(t)
    }

    fn r2(&mut self, acc: Value) -> Value {
        let t = self.b.ins().sshr_imm_s(acc, 32);
        let t = self.b.ins().ireduce(I32, t);
        self.mask16(t)
    }

    /// `Acc40::overflows` as an I8 boolean.
    fn overflows(&mut self, acc: Value) -> Value {
        let lo = self.b.ins().ireduce(I32, acc);
        let s = self.b.ins().sextend(I64, lo);
        self.b.ins().icmp(IntCC::NotEqual, s, acc)
    }

    fn call(&mut self, sig: SigRef, f: usize, args: &[Value]) -> Option<Value> {
        let callee = self.b.ins().iconst(self.ptr, f as i64);
        let inst = self.b.ins().call_indirect(sig, callee, args);
        self.b.inst_results(inst).first().copied()
    }

    // ---- registers ----

    fn data_field(code: u8) -> Option<usize> {
        Some(match code & 0xF {
            0 => offset_of!(DataRegs, ax0),
            1 => offset_of!(DataRegs, ax1),
            2 => offset_of!(DataRegs, mx0),
            3 => offset_of!(DataRegs, mx1),
            4 => offset_of!(DataRegs, ay0),
            5 => offset_of!(DataRegs, ay1),
            6 => offset_of!(DataRegs, my0),
            7 => offset_of!(DataRegs, my1),
            10 => offset_of!(DataRegs, ar),
            11 => offset_of!(DataRegs, si),
            _ => return None,
        })
    }

    fn mr(ms: u16) -> usize {
        d_off(bank(ms), offset_of!(DataRegs, mr))
    }
    fn sr(ms: u16) -> usize {
        d_off(bank(ms), offset_of!(DataRegs, sr))
    }
    fn dfield(ms: u16, f: usize) -> usize {
        d_off(bank(ms), f)
    }

    fn dreg(&mut self, ms: u16, code: u8) -> Value {
        if let Some(f) = Self::data_field(code) {
            return self.get(Self::dfield(ms, f));
        }
        let (acc, part) = match code & 0xF {
            8 => (Self::mr(ms), 2),
            9 => (Self::sr(ms), 2),
            12 => (Self::mr(ms), 1),
            13 => (Self::sr(ms), 1),
            14 => (Self::mr(ms), 0),
            _ => (Self::sr(ms), 0),
        };
        let a = self.get(acc);
        match part {
            0 => self.r0(a),
            1 => self.r1(a),
            _ => self.r2(a),
        }
    }

    fn set_dreg(&mut self, ms: u16, code: u8, v: Value) {
        if let Some(f) = Self::data_field(code) {
            self.set(Self::dfield(ms, f), v);
            return;
        }
        let (acc, part) = match code & 0xF {
            8 => (Self::mr(ms), 2),
            9 => (Self::sr(ms), 2),
            12 => (Self::mr(ms), 1),
            13 => (Self::sr(ms), 1),
            14 => (Self::mr(ms), 0),
            _ => (Self::sr(ms), 0),
        };
        let a = self.get(acc);
        let n = match part {
            0 => {
                let hi = self.b.ins().band_imm_s(a, !0xFFFF);
                let lo = self.b.ins().uextend(I64, v);
                self.b.ins().bor(hi, lo)
            }
            1 => {
                let s = self.sext16_64(v);
                let s = self.b.ins().ishl_imm_s(s, 16);
                let lo = self.b.ins().band_imm_s(a, 0xFFFF);
                self.b.ins().bor(s, lo)
            }
            _ => {
                let hi = self.b.ins().uextend(I64, v);
                let hi = self.b.ins().ishl_imm_s(hi, 32);
                let lo = self.b.ins().band_imm_s(a, 0xFFFF_FFFF);
                let t = self.b.ins().bor(hi, lo);
                self.wrap40(t)
            }
        };
        self.set(acc, n);
    }

    fn dag_reg(ms: u16, kind: usize, n: usize) -> usize {
        let f = match kind {
            0 => offset_of!(DagRegs, i),
            1 => offset_of!(DagRegs, m),
            2 => offset_of!(DagRegs, l),
            _ => offset_of!(DagRegs, b),
        };
        dag_off(dbank(ms), f, n)
    }

    /// `Core::read_reg`.
    fn read_reg(&mut self, ms: u16, r: Reg) -> Value {
        match r.group & 3 {
            0 => self.dreg(ms, r.code),
            g @ (1 | 2) => {
                let base = if g == 2 { 4 } else { 0 };
                let n = base + usize::from(r.code & 3);
                match r.code {
                    0..=3 => self.get(Self::dag_reg(ms, 0, n)),
                    4..=7 => self.get(Self::dag_reg(ms, 1, n)),
                    8..=11 => self.get(Self::dag_reg(ms, 2, n)),
                    c => match (g, c) {
                        (1, 12) => self.ld16(offset_of!(Core, imask)),
                        (1, 13) => self.ld16(offset_of!(Core, irptl)),
                        (1, 14) => self.ld16(offset_of!(Core, icntl)),
                        (1, _) => self.ld16(offset_of!(Core, stacka)),
                        (_, 14) => self.get(CNTR),
                        (_, 15) => self.ld16(offset_of!(Core, lpstacka)),
                        _ => self.c32(0),
                    },
                }
            }
            _ => match r.code {
                0 => self.get(ASTAT),
                1 => self.get(MSTAT),
                2 => {
                    let core = self.p_core;
                    self.call(self.sigs.sstat, h_sstat as *const () as usize, &[core])
                        .expect("result")
                }
                3 => self.ld16(offset_of!(Core, lpstackp)),
                4 => self.ld16(offset_of!(Core, ccode)),
                5 => self.get(Self::dfield(ms, offset_of!(DataRegs, se))),
                6 => self.get(Self::dfield(ms, offset_of!(DataRegs, sb))),
                7 => self.get(PX),
                8 => self.ld16(offset_of!(Core, dmpg1)),
                9 => self.ld16(offset_of!(Core, dmpg2)),
                10 => self.ld16(offset_of!(Core, iopg)),
                11 => self.ld16(offset_of!(Core, ijpg)),
                15 => self.ld16(offset_of!(Core, stackp)),
                _ => self.c32(0),
            },
        }
    }

    /// `Core::write_reg` for the registers [`compilable`] allows.
    fn write_reg(&mut self, ms: u16, r: Reg, v: Value, now: Value) {
        match r.group & 3 {
            0 => self.set_dreg(ms, r.code, v),
            g @ (1 | 2) => {
                let base = if g == 2 { 4 } else { 0 };
                let n = base + usize::from(r.code & 3);
                match r.code {
                    0..=3 | 8..=11 => {
                        let kind = if r.code < 4 { 0 } else { 2 };
                        self.set(Self::dag_reg(ms, kind, n), v);
                        if !self.lean {
                            let ready =
                                self.b.ins().iadd_imm_s(now, super::super::INTERLOCK as i64);
                            self.set(ready_i(n), ready);
                            self.set(READY_MAX, ready);
                        }
                    }
                    4..=7 => {
                        self.set(Self::dag_reg(ms, 1, n), v);
                        if !self.lean {
                            let ready =
                                self.b.ins().iadd_imm_s(now, super::super::INTERLOCK as i64);
                            self.set(ready_m(n), ready);
                            self.set(READY_MAX, ready);
                        }
                    }
                    c => match (g, c) {
                        (1, 15) => self.st16(offset_of!(Core, stacka), v),
                        (2, 14) => {
                            self.set(CNTR, v);
                            self.set(eff_off(EffReg::Cntr), v);
                        }
                        (2, 15) => self.st16(offset_of!(Core, lpstacka), v),
                        (1, _) => unreachable!("not compilable"),
                        _ => {}
                    },
                }
            }
            _ => match r.code {
                3 => {
                    let m = self.b.ins().band_imm_s(v, 0x80FF);
                    self.st16(offset_of!(Core, lpstackp), m);
                }
                5 => self.set(Self::dfield(ms, offset_of!(DataRegs, se)), v),
                6 => self.set(Self::dfield(ms, offset_of!(DataRegs, sb)), v),
                7 => {
                    let m = self.b.ins().band_imm_s(v, 0xFF);
                    self.set(PX, m);
                }
                c @ (10 | 11) => {
                    let m = self.b.ins().band_imm_s(v, 0xFF);
                    let f = if c == 10 {
                        offset_of!(Core, iopg)
                    } else {
                        offset_of!(Core, ijpg)
                    };
                    self.st16(f, m);
                    if !self.lean {
                        let ready = self.b.ins().iadd_imm_s(now, super::super::INTERLOCK as i64);
                        self.set(ready_pg(usize::from(c - 8)), ready);
                        self.set(READY_MAX, ready);
                    }
                }
                15 => {
                    let m = self.b.ins().band_imm_s(v, 0xFF);
                    self.st16(offset_of!(Core, stackp), m);
                }
                0 | 1 | 4 | 8 | 9 => unreachable!("not compilable"),
                _ => {}
            },
        }
    }

    fn set_astat(&mut self, v: Value) {
        self.set(ASTAT, v);
    }

    // ---- DAGs and memory ----

    /// Signed value of M`m`.
    fn mreg(&mut self, ms: u16, m: u8) -> Value {
        let v = self.get(Self::dag_reg(ms, 1, usize::from(m)));
        let t = self.b.ins().ishl_imm_s(v, 16);
        self.b.ins().sshr_imm_s(t, 16)
    }

    /// `Core::modify` with modify value `m` (I32, signed; `ms` static sign if known).
    fn modify(&mut self, ms: u16, i: usize, m: Value, msign: Option<bool>) {
        let iv = self.get(Self::dag_reg(ms, 0, i));
        let t = self.b.ins().iadd(iv, m);
        if self.lean && (self.cur_l_mask & (1u16 << (dbank(ms) * 8 + i))) == 0 {
            let r = self.mask16(t);
            self.set(Self::dag_reg(ms, 0, i), r);
            return;
        }
        let l = self.get(Self::dag_reg(ms, 2, i));
        // Linear addressing (L = 0) skips the wrap-around.
        let circ = self.b.create_block();
        let join = self.b.create_block();
        let r = self.b.append_block_param(join, I32);
        self.b.set_cold_block(circ);
        self.b.ins().brif(l, circ, &[], join, &[t.into()]);
        self.b.switch_to_block(circ);
        let bv = self.get(Self::dag_reg(ms, 3, i));
        let t_minus = self.b.ins().isub(t, l);
        let t_plus = self.b.ins().iadd(t, l);
        let bl = self.b.ins().iadd(bv, l);
        let ge = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, t, bl);
        let lt = self.b.ins().icmp(IntCC::SignedLessThan, t, bv);
        let wrapped = match msign {
            Some(true) => self.b.ins().select(ge, t_minus, t),
            Some(false) => self.b.ins().select(lt, t_plus, t),
            None => {
                let mpos = self
                    .b
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, m, 0);
                let over = self.b.ins().band(mpos, ge);
                let mneg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, m, 0);
                let under = self.b.ins().band(mneg, lt);
                let u = self.b.ins().select(under, t_plus, t);
                self.b.ins().select(over, t_minus, u)
            }
        };
        self.b.ins().jump(join, &[wrapped.into()]);
        self.b.switch_to_block(join);
        let r = self.mask16(r);
        self.set(Self::dag_reg(ms, 0, i), r);
    }

    /// `Core::dag_addr` (page 0).
    fn dag_addr(&mut self, ms: u16, i: usize, m: Value, msign: Option<bool>, update: bool) -> Addr {
        let iv = self.get(Self::dag_reg(ms, 0, i));
        let out = if update {
            self.modify(ms, i, m, msign);
            iv
        } else {
            let t = self.b.ins().iadd(iv, m);
            self.mask16(t)
        };
        let out = if i < 4 && ms & Mstat::BIT_REV != 0 {
            let r = self.b.ins().bitrev(out);
            self.b.ins().ushr_imm_s(r, 16)
        } else {
            out
        };
        Addr::D(out)
    }

    fn dag_m(&mut self, ms: u16, d: Dag, update: bool) -> Addr {
        let m = self.mreg(ms, d.m);
        self.dag_addr(ms, usize::from(d.i), m, None, update)
    }

    fn block(&mut self, a: Addr) -> Blk {
        match a {
            Addr::S(a) => Blk::S(((a >> 14) & 3) as u8),
            Addr::D(v) => {
                let t = self.b.ins().ushr_imm_s(v, 14);
                Blk::D(self.b.ins().band_imm_s(t, 3))
            }
        }
    }

    /// Address of `mem[a]`.
    fn mem_ptr(&mut self, a: Addr) -> (Value, i32) {
        match a {
            Addr::S(a) => (self.mem, i32::try_from(a * 4).expect("offset")),
            Addr::D(v) => {
                let w = self.b.ins().uextend(self.ptr, v);
                let o = self.b.ins().ishl_imm_s(w, 2);
                (self.b.ins().iadd(self.mem, o), 0)
            }
        }
    }

    fn below_16k_blocks(&mut self, a: Addr) -> Option<Value> {
        match a {
            Addr::S(_) => None,
            Addr::D(v) => Some(self.b.ins().icmp_imm_s(IntCC::UnsignedLessThan, v, 0x8000)),
        }
    }

    /// Address of `dm16[a]`.
    fn dm16_ptr(&mut self, a: Addr) -> (Value, i32) {
        match a {
            Addr::S(a) => (self.dm16, i32::try_from(a * 2).expect("offset")),
            Addr::D(v) => {
                let w = self.b.ins().uextend(self.ptr, v);
                let o = self.b.ins().ishl_imm_s(w, 1);
                (self.b.ins().iadd(self.dm16, o), 0)
            }
        }
    }

    fn dm_read(&mut self, a: Addr, acc: &mut Vec<Access>) -> Value {
        if self.lean {
            let (p, o) = self.dm16_ptr(a);
            return self.b.ins().uload16(I32, fm(), p, o);
        }
        let block = self.block(a);
        acc.push(Access { pm: false, block });
        let (p, o) = self.mem_ptr(a);
        let w = self.b.ins().load(I32, fm(), p, o);
        match a {
            Addr::S(s) if s < 0x8000 => self.b.ins().ushr_imm_s(w, 8),
            Addr::S(_) => w,
            Addr::D(_) => {
                let lo = self.below_16k_blocks(a).expect("dynamic");
                let sh = self.b.ins().ushr_imm_s(w, 8);
                let v = self.b.ins().select(lo, sh, w);
                self.mask16(v)
            }
        }
    }

    fn pm_read(&mut self, a: Addr, acc: &mut Vec<Access>) -> Value {
        if self.lean && self.skip_px {
            let (p, o) = self.dm16_ptr(a);
            return self.b.ins().uload16(I32, fm(), p, o);
        }
        let block = self.block(a);
        acc.push(Access { pm: true, block });
        let (p, o) = self.mem_ptr(a);
        let w = self.b.ins().load(I32, fm(), p, o);
        let px24 = self.b.ins().band_imm_s(w, 0xFF);
        let v24 = self.b.ins().ushr_imm_s(w, 8);
        let v16 = self.mask16(w);
        match a {
            Addr::S(s) if s < 0x8000 => {
                self.set(PX, px24);
                v24
            }
            Addr::S(_) => {
                let z = self.c32(0);
                self.set(PX, z);
                v16
            }
            Addr::D(_) => {
                let lo = self.below_16k_blocks(a).expect("dynamic");
                let z = self.c32(0);
                let px = self.b.ins().select(lo, px24, z);
                self.set(PX, px);
                self.b.ins().select(lo, v24, v16)
            }
        }
    }

    /// `Core::store_internal` of the word `w` (already in memory format). Returns the
    /// "code discarded" flag (I32) if the store can reach the 24-bit blocks.
    fn store(&mut self, a: Addr, w: Value) -> Option<Value> {
        match a {
            Addr::S(s) if s >= 0x8000 => {
                self.store16(a, w);
                None
            }
            Addr::S(s) => {
                let core = self.p_core;
                let av = self.c32(i64::from(s));
                self.call(
                    self.sigs.store,
                    h_store as *const () as usize,
                    &[core, av, w],
                )
            }
            Addr::D(v) => {
                let lo = self.below_16k_blocks(a).expect("dynamic");
                let slow = self.b.create_block();
                let fast = self.b.create_block();
                let join = self.b.create_block();
                let flag = self.b.append_block_param(join, I32);
                self.b.set_cold_block(slow);
                self.b.ins().brif(lo, slow, &[], fast, &[]);
                self.b.switch_to_block(slow);
                let core = self.p_core;
                let r = self
                    .call(
                        self.sigs.store,
                        h_store as *const () as usize,
                        &[core, v, w],
                    )
                    .expect("result");
                self.b.ins().jump(join, &[r.into()]);
                self.b.switch_to_block(fast);
                self.store16(a, w);
                let z = self.c32(0);
                self.b.ins().jump(join, &[z.into()]);
                self.b.switch_to_block(join);
                Some(flag)
            }
        }
    }

    /// The part of `store_internal` for addresses in the 16-bit blocks.
    fn store16(&mut self, a: Addr, w: Value) {
        let (p, o) = self.mem_ptr(a);
        if self.lean {
            self.b.ins().store(fm(), w, p, o);
            let (p16, o16) = self.dm16_ptr(a);
            self.b.ins().istore16(fm(), w, p16, o16);
            return;
        }
        let old = self.b.ins().load(I32, fm(), p, o);
        let ne = self.b.ins().icmp(IntCC::NotEqual, old, w);
        let wr = self.b.create_block();
        let done = self.b.create_block();
        self.b.ins().brif(ne, wr, &[], done, &[]);
        self.b.switch_to_block(wr);
        self.b.ins().store(fm(), w, p, o);
        let fl = self.fco(MEM_WRITES);
        let mw = self
            .b
            .ins()
            .load(I64, fl, self.p_core, i32::try_from(MEM_WRITES).expect("o"));
        let mw = self.b.ins().iadd_imm_s(mw, 1);
        let fl = self.fco(MEM_WRITES);
        self.b
            .ins()
            .store(fl, mw, self.p_core, i32::try_from(MEM_WRITES).expect("o"));
        let one = self.b.ins().iconst(I8, 1);
        match a {
            Addr::S(s) => {
                self.b
                    .ins()
                    .store(fm(), one, self.stale, i32::try_from(s).expect("o"));
                self.b
                    .ins()
                    .store(fm(), one, self.stale, i32::try_from(s - 1).expect("o"));
            }
            Addr::D(v) => {
                let w = self.b.ins().uextend(self.ptr, v);
                let p = self.b.ins().iadd(self.stale, w);
                self.b.ins().store(fm(), one, p, 0);
                self.b.ins().store(fm(), one, p, -1);
            }
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
    }

    fn dm_write(&mut self, a: Addr, v: Value, acc: &mut Vec<Access>) -> Option<Value> {
        if self.lean {
            match a {
                Addr::S(s) if s >= 0x8000 => {
                    self.store16(a, v);
                    return None;
                }
                Addr::S(s) => {
                    let w = self.b.ins().ishl_imm_s(v, 8);
                    let core = self.p_core;
                    let av = self.c32(i64::from(s));
                    return self.call(
                        self.sigs.store,
                        h_store as *const () as usize,
                        &[core, av, w],
                    );
                }
                Addr::D(addr_v) => {
                    let lo = self.below_16k_blocks(a).expect("dynamic");
                    let slow = self.b.create_block();
                    let fast = self.b.create_block();
                    let join = self.b.create_block();
                    let flag = self.b.append_block_param(join, I32);
                    self.b.set_cold_block(slow);
                    self.b.ins().brif(lo, slow, &[], fast, &[]);
                    self.b.switch_to_block(slow);
                    let w = self.b.ins().ishl_imm_s(v, 8);
                    let core = self.p_core;
                    let r = self
                        .call(
                            self.sigs.store,
                            h_store as *const () as usize,
                            &[core, addr_v, w],
                        )
                        .expect("result");
                    self.b.ins().jump(join, &[r.into()]);
                    self.b.switch_to_block(fast);
                    self.store16(a, v);
                    let z = self.c32(0);
                    self.b.ins().jump(join, &[z.into()]);
                    self.b.switch_to_block(join);
                    return Some(flag);
                }
            }
        }
        let block = self.block(a);
        acc.push(Access { pm: false, block });
        let w = match a {
            Addr::S(s) if s < 0x8000 => self.b.ins().ishl_imm_s(v, 8),
            Addr::S(_) => v,
            Addr::D(_) => {
                let lo = self.below_16k_blocks(a).expect("dynamic");
                let sh = self.b.ins().ishl_imm_s(v, 8);
                self.b.ins().select(lo, sh, v)
            }
        };
        self.store(a, w)
    }

    fn pm_write24(&mut self, a: Addr, w: Value, acc: &mut Vec<Access>) -> Option<Value> {
        let block = self.block(a);
        acc.push(Access { pm: true, block });
        let w = match a {
            Addr::S(s) if s < 0x8000 => w,
            Addr::S(_) => self.b.ins().ushr_imm_s(w, 8),
            Addr::D(_) => {
                let lo = self.below_16k_blocks(a).expect("dynamic");
                let sh = self.b.ins().ushr_imm_s(w, 8);
                self.b.ins().select(lo, w, sh)
            }
        };
        self.store(a, w)
    }

    fn pm_write(&mut self, a: Addr, v: Value, acc: &mut Vec<Access>) -> Option<Value> {
        let hi = self.b.ins().ishl_imm_s(v, 8);
        let px = self.get(PX);
        let w = self.b.ins().bor(hi, px);
        self.pm_write24(a, w, acc)
    }

    // ---- computational units ----

    fn xop_common(&mut self, ms: u16, k: u8) -> Value {
        match k {
            2 => self.get(Self::dfield(ms, offset_of!(DataRegs, ar))),
            3 => self.dreg(ms, 14),
            4 => self.dreg(ms, 12),
            5 => self.dreg(ms, 8),
            6 => self.dreg(ms, 15),
            _ => self.dreg(ms, 13),
        }
    }

    fn xop(&mut self, ms: u16, c: Compute) -> Value {
        match c.x {
            XOperand::Reg(k) => self.dreg(ms, k),
            XOperand::Xop(k) => match k & 7 {
                0 => self.dreg(ms, if c.is_mac() { 2 } else { 0 }),
                1 => self.dreg(ms, if c.is_mac() { 3 } else { 1 }),
                k => self.xop_common(ms, k),
            },
        }
    }

    fn yop(&mut self, ms: u16, c: Compute, x: Value) -> Value {
        match c.y {
            YOperand::Yop(k) => match (k & 3, c.is_mac()) {
                (0, false) => self.dreg(ms, 4),
                (1, false) => self.dreg(ms, 5),
                (2, false) => self.get(Self::dfield(ms, offset_of!(DataRegs, af))),
                (0, true) => self.dreg(ms, 6),
                (1, true) => self.dreg(ms, 7),
                (2, true) => self.dreg(ms, 13),
                _ => self.c32(0),
            },
            YOperand::Const(k) => self.c32(i64::from(k)),
            YOperand::Reg(k) => self.dreg(ms, k),
            YOperand::Zero => self.c32(0),
            YOperand::Square => x,
        }
    }

    /// 16-bit adder: `(r, ac, av)` with `ac`, `av` as I32 0/1.
    fn add(&mut self, a: Value, b: Value, cin: Value) -> (Value, Value, Value) {
        let s = self.b.ins().iadd(a, b);
        let full = self.b.ins().iadd(s, cin);
        let a7 = self.b.ins().band_imm_s(a, 0x7FFF);
        let b7 = self.b.ins().band_imm_s(b, 0x7FFF);
        let s7 = self.b.ins().iadd(a7, b7);
        let s7 = self.b.ins().iadd(s7, cin);
        let into15 = self.b.ins().ushr_imm_s(s7, 15);
        let ac = self.b.ins().ushr_imm_s(full, 16);
        let ac = self.b.ins().band_imm_s(ac, 1);
        let av = self.b.ins().bxor(into15, ac);
        let r = self.mask16(full);
        (r, ac, av)
    }

    /// `units::alu`; `sat_ar` = destination AR with `AR_SAT`. Updates split `ASTAT`
    /// variables (`v_af_alu`, and `v_af_rest` for `ABS`) directly so Cranelift can
    /// dead-code-eliminate unused flag computations.
    fn alu(&mut self, amf: u8, x: Value, y: Value, ms: u16, sat_ar: bool) -> Value {
        let zero = self.c32(0);
        let one = self.c32(1);
        let need_c = matches!(amf, 0x12 | 0x16 | 0x1A);
        let c = if need_c {
            let a = self.b.use_var(self.v_af_alu);
            let t = self.b.ins().ushr_imm_s(a, 3);
            self.b.ins().band_imm_s(t, 1)
        } else {
            zero
        };
        let (r, ac, av) = match amf {
            0x10 => (y, zero, zero),
            0x11 => self.add(y, one, zero),
            0x12 => self.add(x, y, c),
            0x13 => self.add(x, y, zero),
            0x14 => (self.not16(y), zero, zero),
            0x15 => {
                let ny = self.not16(y);
                self.add(zero, ny, one)
            }
            0x16 => {
                let ny = self.not16(y);
                self.add(x, ny, c)
            }
            0x17 => {
                let ny = self.not16(y);
                self.add(x, ny, one)
            }
            0x18 => {
                let ff = self.c32(0xFFFF);
                self.add(y, ff, zero)
            }
            0x19 => {
                let nx = self.not16(x);
                self.add(y, nx, one)
            }
            0x1A => {
                let nx = self.not16(x);
                self.add(y, nx, c)
            }
            0x1B => (self.not16(x), zero, zero),
            0x1C => (self.b.ins().band(x, y), zero, zero),
            0x1D => (self.b.ins().bor(x, y), zero, zero),
            0x1E => (self.b.ins().bxor(x, y), zero, zero),
            0x1F => {
                let neg = self
                    .b
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, x, 0x8000);
                let n = self.b.ins().ineg(x);
                let n = self.mask16(n);
                let r = self.b.ins().select(neg, n, x);
                let is8 = self.b.ins().icmp_imm_s(IntCC::Equal, x, 0x8000);
                let av = self.b32(is8);
                (r, zero, av)
            }
            _ => unreachable!("ALU function"),
        };
        let av_out = if ms & Mstat::AV_LATCH != 0 {
            let a = self.b.use_var(self.v_af_alu);
            let t = self.b.ins().ushr_imm_s(a, 2);
            let latched = self.b.ins().band_imm_s(t, 1);
            self.b.ins().bor(av, latched)
        } else {
            av
        };
        let az = self.b.ins().icmp_imm_s(IntCC::Equal, r, 0);
        let az = self.b32(az);
        let an = self.b.ins().ushr_imm_s(r, 15);
        let t1 = self.b.ins().ishl_imm_s(an, 1);
        let mut out = self.b.ins().bor(az, t1);
        let t2 = self.b.ins().ishl_imm_s(av_out, 2);
        out = self.b.ins().bor(out, t2);
        let t3 = self.b.ins().ishl_imm_s(ac, 3);
        out = self.b.ins().bor(out, t3);
        self.b.def_var(self.v_af_alu, out);
        if amf == 0x1F {
            let rest = self.b.use_var(self.v_af_rest);
            let cleared = self
                .b
                .ins()
                .band_imm_s(rest, !i64::from(Astat::AS) & 0xFFFF);
            let s = self.b.ins().ushr_imm_s(x, 15);
            let s = self.b.ins().ishl_imm_s(s, 4);
            let next_rest = self.b.ins().bor(cleared, s);
            self.b.def_var(self.v_af_rest, next_rest);
        }
        self.dirty.insert(ASTAT);
        if sat_ar && ms & Mstat::AR_SAT != 0 {
            let lim_neg = self.c32(0x8000);
            let lim_pos = self.c32(0x7FFF);
            let acb = self.b.ins().icmp_imm_s(IntCC::NotEqual, ac, 0);
            let s = self.b.ins().select(acb, lim_neg, lim_pos);
            let avb = self.b.ins().icmp_imm_s(IntCC::NotEqual, av, 0);
            self.b.ins().select(avb, s, r)
        } else {
            r
        }
    }

    /// `units::mac`: the new 40-bit value and the overflow flag (I8).
    fn mac(&mut self, amf: u8, x: Value, y: Value, acc: Value, ms: u16) -> (Value, Value) {
        let rnd = amf <= 0x03;
        let (xu, yu) = if rnd {
            (false, false)
        } else {
            (amf & 2 != 0, amf & 1 != 0)
        };
        let xv = if xu {
            self.b.ins().uextend(I64, x)
        } else {
            self.sext16_64(x)
        };
        let yv = if yu {
            self.b.ins().uextend(I64, y)
        } else {
            self.sext16_64(y)
        };
        let mut p = self.b.ins().imul(xv, yv);
        if ms & Mstat::M_MODE == 0 {
            p = self.b.ins().ishl_imm_s(p, 1);
        }
        let op = if rnd { amf } else { amf >> 2 };
        let raw = match op {
            1 => p,
            2 => self.b.ins().iadd(acc, p),
            _ => self.b.ins().isub(acc, p),
        };
        let mut res = self.wrap40(raw);
        if rnd && (crate::units::mac::RND_IN_INTEGER_MODE || ms & Mstat::M_MODE == 0) {
            let ic = self.ld16(eff_off(EffReg::Icntl));
            let biased = self.b.ins().band_imm_s(ic, i64::from(icntl::BIASRND));
            let unbiased = self.b.ins().icmp_imm_s(IntCC::Equal, biased, 0);
            let sum = self.b.ins().iadd_imm_s(res, 0x8000);
            let sum = self.wrap40(sum);
            let lo = self.b.ins().band_imm_s(res, 0xFFFF);
            let mid = self.b.ins().icmp_imm_s(IntCC::Equal, lo, 0x8000);
            let even = self.b.ins().band(unbiased, mid);
            let cleared = self.b.ins().band_imm_s(sum, !0x1_0000);
            let cleared = self.wrap40(cleared);
            res = self.b.ins().select(even, cleared, sum);
        }
        let ov = self.overflows(res);
        (res, ov)
    }

    fn with_flag(&mut self, astat: Value, flag: u16, on: Value) -> Value {
        let cleared = self.b.ins().band_imm_s(astat, !i64::from(flag) & 0xFFFF);
        let bit = self.b32(on);
        let bit = self
            .b
            .ins()
            .ishl_imm_s(bit, i64::from(flag.trailing_zeros()));
        self.b.ins().bor(cleared, bit)
    }

    fn set_mv(&mut self, ov: Value) {
        let bit = self.b32(ov);
        let v = self
            .b
            .ins()
            .ishl_imm_s(bit, i64::from(Astat::MV.trailing_zeros()));
        self.b.def_var(self.v_af_mv, v);
        self.dirty.insert(ASTAT);
    }

    fn set_sv(&mut self, ov: Value) {
        let bit = self.b32(ov);
        let v = self
            .b
            .ins()
            .ishl_imm_s(bit, i64::from(Astat::SV.trailing_zeros()));
        self.b.def_var(self.v_af_sv, v);
        self.dirty.insert(ASTAT);
    }

    /// `Core::compute`.
    fn compute(&mut self, ms: u16, c: Compute) {
        if c.amf == 0 {
            return;
        }
        let x = self.xop(ms, c);
        let y = self.yop(ms, c, x);
        if c.is_mac() {
            let dst = if c.z { Self::sr(ms) } else { Self::mr(ms) };
            let acc = self.get(dst);
            let (res, ov) = self.mac(c.amf, x, y, acc, ms);
            self.set(dst, res);
            if c.z {
                self.set_sv(ov);
            } else {
                self.set_mv(ov);
            }
        } else {
            let r = self.alu(c.amf, x, y, ms, !c.z);
            let f = if c.z {
                offset_of!(DataRegs, af)
            } else {
                offset_of!(DataRegs, ar)
            };
            self.set(Self::dfield(ms, f), r);
        }
    }

    /// `Core::compute_status`.
    fn compute_status(&mut self, ms: u16, c: Compute) {
        let x = self.xop(ms, c);
        let y = self.yop(ms, c, x);
        if c.is_mac() {
            if c.amf != 0 {
                let acc = if c.z { Self::sr(ms) } else { Self::mr(ms) };
                let acc = self.get(acc);
                let (_, ov) = self.mac(c.amf, x, y, acc, ms);
                if c.z {
                    self.set_sv(ov);
                } else {
                    self.set_mv(ov);
                }
            }
        } else {
            let _ = self.alu(c.amf, x, y, ms, false);
        }
    }

    /// `Core::shift_op`.
    fn shift_op(&mut self, ms: u16, s: Shift, imm: Option<i8>) {
        let x = match s.x {
            ShiftSrc::Reg(k) => self.dreg(ms, k),
            ShiftSrc::Xop(k) => match k & 7 {
                0 => self.dreg(ms, 11),
                1 => self.dreg(ms, 9),
                k => self.xop_common(ms, k),
            },
        };
        let sr_off = Self::sr(ms);
        let se_off = Self::dfield(ms, offset_of!(DataRegs, se));
        let sb_off = Self::dfield(ms, offset_of!(DataRegs, sb));
        let sr = self.get(sr_off);
        if s.sf < 8 {
            // LSHIFT/ASHIFT by an immediate or by SE (inlined without calling `h_shift`).
            let hi = s.sf & 2 == 0;
            let or = s.sf & 1 != 0;
            let xv = self.b.ins().uextend(I64, x);
            let v = if s.sf >> 2 == 1 {
                let t = self.b.ins().ishl_imm_s(xv, 48);
                self.b.ins().sshr_imm_s(t, 48)
            } else {
                xv
            };
            let placed = if let Some(code) = imm {
                let pos = i32::from(code) + if hi { 16 } else { 0 };
                match pos {
                    40.. => self.c64(0),
                    0.. => {
                        let t = self.b.ins().ishl_imm_s(v, i64::from(pos));
                        self.wrap40(t)
                    }
                    _ => {
                        let t = self.b.ins().sshr_imm_s(v, i64::from((-pos).min(63)));
                        self.wrap40(t)
                    }
                }
            } else {
                let se = self.get(se_off);
                let se_hi = self.b.ins().ishl_imm_s(se, 24);
                let se8 = self.b.ins().sshr_imm_s(se_hi, 24);
                let pos = if hi {
                    self.b.ins().iadd_imm_s(se8, 16)
                } else {
                    se8
                };
                let ge40 = self
                    .b
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, pos, 40);
                let ge0 = self
                    .b
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, pos, 0);
                let shl_v = self.b.ins().ishl(v, pos);
                let neg_pos = self.b.ins().ineg(pos);
                let c63 = self.c32(63);
                let clamp_r = self.b.ins().umin(neg_pos, c63);
                let shr_v = self.b.ins().sshr(v, clamp_r);
                let shifted = self.b.ins().select(ge0, shl_v, shr_v);
                let zero = self.c64(0);
                let raw = self.b.ins().select(ge40, zero, shifted);
                self.wrap40(raw)
            };
            let res = if or {
                let mask = (1i64 << 40) - 1;
                let a = self.b.ins().band_imm_s(placed, mask);
                let b = self.b.ins().band_imm_s(sr, mask);
                let t = self.b.ins().bor(a, b);
                self.wrap40(t)
            } else {
                placed
            };
            let ov = self.overflows(res);
            self.set(sr_off, res);
            self.set_sv(ov);
            return;
        }
        let se = self.get(se_off);
        let sb = self.get(sb_off);
        let astat = self.get(eff_off(EffReg::Astat));
        let slot = self.shout;
        let out = self.b.ins().stack_addr(self.ptr, slot, 0);
        let sf = self.c32(i64::from(s.sf));
        let im = self.c32(imm.map_or(i64::from(i32::MIN), i64::from));
        self.call(
            self.sigs.shift,
            h_shift as *const () as usize,
            &[sf, x, im, sr, se, sb, astat, out],
        );
        let f = trusted();
        let sr_n = self.b.ins().load(
            I64,
            f,
            out,
            i32::try_from(offset_of!(ShOut, sr)).expect("o"),
        );
        let se_n = self.b.ins().load(
            I32,
            f,
            out,
            i32::try_from(offset_of!(ShOut, se)).expect("o"),
        );
        let sb_n = self.b.ins().load(
            I32,
            f,
            out,
            i32::try_from(offset_of!(ShOut, sb)).expect("o"),
        );
        let st = self.b.ins().load(
            I32,
            f,
            out,
            i32::try_from(offset_of!(ShOut, astat)).expect("o"),
        );
        self.set(sr_off, sr_n);
        self.set(se_off, se_n);
        self.set(sb_off, sb_n);
        self.set_astat(st);
    }

    /// `Core::cond` (codes 0xA/0xB are never compiled). An I8 boolean.
    fn cond(&mut self, c: Cond) -> Value {
        let code = c.0 & 0xF;
        if code == 0xF {
            return self.b.ins().iconst(I8, 1);
        }
        if code == 0xE {
            let v = self.get(eff_off(EffReg::Cntr));
            let next = self.b.ins().iadd_imm_s(v, -1);
            let next = self.mask16(next);
            self.set(CNTR, next);
            self.set(eff_off(EffReg::Cntr), next);
            return self.b.ins().icmp_imm_s(IntCC::NotEqual, v, 1);
        }
        if code == 0xC || code == 0xD {
            let mv = self.b.use_var(self.v_af_mv);
            let cc = if code == 0xC {
                IntCC::NotEqual
            } else {
                IntCC::Equal
            };
            return self.b.ins().icmp_imm_s(cc, mv, 0);
        }
        let a = self.b.use_var(self.v_af_alu);
        let mut bit = |n: i64| {
            let t = self.b.ins().ushr_imm_s(a, n);
            self.b.ins().band_imm_s(t, 1)
        };
        let az = bit(0);
        let an = bit(1);
        let av = bit(2);
        let ac = bit(3);
        let lt = self.b.ins().bxor(an, av);
        let le = self.b.ins().bor(lt, az);
        let (v, neg) = match code {
            0x0 => (az, false),
            0x1 => (az, true),
            0x2 => (le, true),
            0x3 => (le, false),
            0x4 => (lt, false),
            0x5 => (lt, true),
            0x6 => (av, false),
            0x7 => (av, true),
            0x8 => (ac, false),
            _ => (ac, true),
        };
        let cc = if neg { IntCC::Equal } else { IntCC::NotEqual };
        self.b.ins().icmp_imm_s(cc, v, 0)
    }

    // ---- control ----

    /// The node for `addr` in context `(mstat, l_mask, l_uncertain, ds)`: existing,
    /// newly queued, or `None` if it can't be compiled or the region is full.
    fn goto(
        &mut self,
        addr: u32,
        mstat: u16,
        l_mask: u16,
        l_uncertain: u16,
        ds: Ds,
    ) -> Option<Block> {
        let (l_mask, l_uncertain) = if self.lean {
            (l_mask, l_uncertain)
        } else {
            (0, 0)
        };
        let node = Node {
            addr,
            mstat,
            l_mask,
            l_uncertain,
            ds,
            ret: self.cur_ret,
        };
        if let Some(&b) = self.nodes.get(&node) {
            return Some(b);
        }
        if self.nodes.len() >= self.max_nodes || addr as usize >= JIT_WORDS {
            return None;
        }
        if ds == Ds::None
            && l_uncertain == 0
            && !self.nodes.is_empty()
            && (self.elsewhere)(Key {
                pc: addr,
                mstat,
                l_mask,
                ..self.key
            })
        {
            return None;
        }
        let instr = self.core.instr_at(addr as usize);
        if !compilable(self.core, &self.key, addr, &instr, ds, self.lean) && ds != Ds::None {
            return None;
        }
        let b = self.b.create_block();
        self.nodes.insert(node, b);
        self.queue.push_back((node, instr));
        self.covered.push(addr);
        if ds == Ds::None && l_uncertain == 0 && self.entry_seen.insert((addr, mstat, l_mask)) {
            self.entries.push((addr, mstat, l_mask));
            self.entry_blocks.push(b);
        }
        if instr.words() == 2 {
            self.covered.push(addr + 1);
        }
        Some(b)
    }

    /// Leaves the region from the current block: `pc` next, delay-slot state `ds`.
    fn exit(&mut self, code: u64, pc: Pc, ds: Ds) {
        if let Ds::Slot { left, target } = ds {
            let core = self.p_core;
            let l = self.c32(i64::from(left));
            let (t, has) = match target {
                Tgt::None => (self.c32(0), self.c32(0)),
                Tgt::Static(t) => (self.c32(i64::from(t)), self.c32(1)),
                Tgt::Dyn => (self.b.use_var(self.v_dst), self.c32(1)),
            };
            self.call(
                self.sigs.set_ds,
                h_set_ds as *const () as usize,
                &[core, l, t, has],
            );
        }
        let pcv = match pc {
            Pc::S(a) => self.c32(i64::from(a)),
            Pc::D(v) => v,
        };
        let c = self.c64(code as i64);
        self.b.ins().jump(self.exit_blk, &[pcv.into(), c.into()]);
    }

    fn store_slot(&mut self, off: usize) {
        let (var, ty) = self.vars[&off];
        if var == no_var() {
            return;
        }
        let v = if off == ASTAT {
            self.assemble_astat()
        } else {
            self.b.use_var(var)
        };
        let to = [off, if off == ASTAT { EFF_ASTAT } else { off }];
        for o in &to[..if off == ASTAT { 2 } else { 1 }] {
            let f = self.fco(*o);
            let o = i32::try_from(*o).expect("offset");
            match ty {
                SlotTy::U16 => self.b.ins().istore16(f, v, self.p_core, o),
                SlotTy::I64 => self.b.ins().store(f, v, self.p_core, o),
            };
        }
    }

    fn reload_slot(&mut self, off: usize) {
        let (var, ty) = self.vars[&off];
        if var == no_var() {
            return;
        }
        let o = i32::try_from(off).expect("offset");
        let f = self.fco(off);
        let v = match ty {
            SlotTy::U16 => self.b.ins().uload16(I32, f, self.p_core, o),
            SlotTy::I64 => self.b.ins().load(I64, f, self.p_core, o),
        };
        if off == ASTAT {
            self.split_astat(v);
        } else {
            self.b.def_var(var, v);
        }
    }

    fn dreg_slot(ms: u16, code: u8) -> usize {
        match Self::data_field(code) {
            Some(f) => Self::dfield(ms, f),
            None => match code & 0xF {
                8 | 12 | 14 => Self::mr(ms),
                _ => Self::sr(ms),
            },
        }
    }

    /// Leaves the region with a computed exit code and PC.
    /// Stores the slots kept in variables ([`DEFERRED`]) to the core (`ASTAT` to its
    /// effective value too).
    fn store_deferred(&mut self) {
        for i in 0..self.deferred.len() {
            let off = self.deferred[i];
            self.store_slot(off);
        }
    }

    /// An instruction compiled code doesn't implement: the interpreter executes it
    /// through `h_step` (with the bus), then the region continues if the dispatch
    /// conditions still hold and it went on sequentially.
    fn step_node(&mut self, node: Node, instr: Instr) {
        let Node {
            addr,
            mstat,
            l_mask,
            l_uncertain,
            ..
        } = node;
        let words = instr.words();
        let now0 = self.get(CYCLE);
        let lim = self.b.use_var(self.v_lim);
        let stop = self.stop_block(addr, Ds::None);
        let body = self.b.create_block();
        let over = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, now0, lim);
        self.b.ins().brif(over, stop, &[], body, &[]);
        self.b.switch_to_block(body);
        // The interpreter sees the whole state.
        self.store_deferred();
        let pcv = self.c32(i64::from(addr));
        let fl = self.fco(PC);
        self.b
            .ins()
            .store(fl, pcv, self.p_core, i32::try_from(PC).expect("offset"));
        let seq = (addr + words) & 0xFF_FFFF;
        let expect = if self.key.loop_end.wrapping_sub(addr) < words {
            u32::MAX
        } else {
            seq
        };
        let f = self.b.ins().load(
            self.ptr,
            fx(),
            self.p_ctx,
            i32::try_from(offset_of!(Ctx, step)).expect("offset"),
        );
        let core = self.p_core;
        let ctx = self.p_ctx;
        let e = self.c32(i64::from(expect));
        let expect_tag = if l_uncertain == 0 {
            pack_tag(mstat, l_mask)
        } else {
            u32::MAX
        };
        let m = self.c32(i64::from(expect_tag));
        let call = self
            .b
            .ins()
            .call_indirect(self.sigs.step, f, &[core, ctx, e, m]);
        let r = self.b.inst_results(call)[0];
        self.reload_deferred();
        let other = self.b.create_block();
        let leave = self.b.create_block();
        let gone = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(r, other, &[], cont, &[]);
        self.b.switch_to_block(other);
        let is_gone = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, r, i64::from(STEP_GONE));
        self.b.ins().brif(is_gone, gone, &[], leave, &[]);
        self.b.switch_to_block(gone);
        // Elsewhere, with everything the dispatcher checks done (`Core::step_gone`):
        // straight on to the region it would enter.
        let fl = self.fco(PC);
        let pc = self
            .b
            .ins()
            .load(I32, fl, self.p_core, i32::try_from(PC).expect("offset"));
        let tag = self.b.ins().load(
            I32,
            fx(),
            self.p_ctx,
            i32::try_from(offset_of!(Ctx, tag)).expect("offset"),
        );
        self.chain(EXIT_STOP, Pc::D(pc), Tag::D(tag), None);
        self.b.switch_to_block(leave);
        // The core holds the whole state (with an `ASTAT` write pending, the two
        // values of `ASTAT` differ: nothing may be stored over them).
        let r64 = self.b.ins().uextend(I64, r);
        let shifted = self.b.ins().ishl_imm_s(r64, 32);
        let one = self.b.ins().icmp_imm_s(IntCC::Equal, r, 1);
        let z = self.c64(0);
        let code = self.b.ins().select(one, z, shifted);
        self.b.ins().return_(&[code]);
        self.b.switch_to_block(cont);
        if expect == u32::MAX {
            self.exit(EXIT_STOP, Pc::S(seq), Ds::None);
        } else if let Some(blk) = self.goto(seq, mstat, l_mask, l_uncertain, Ds::None) {
            self.b.ins().jump(blk, &[]);
        } else if l_uncertain == 0 {
            // `h_step` made the polling check and every dispatch check.
            self.chain(EXIT_STOP, Pc::S(seq), Tag::S(pack_tag(mstat, l_mask)), None);
        } else {
            self.exit(EXIT_STOP, Pc::S(seq), Ds::None);
        }
    }

    /// Leaves for `pc` from a state the dispatcher could enter compiled code from
    /// (no delay slot, nothing forcing an exit, effective MSTAT `ms`), going on in the
    /// region the dispatcher would call next if this exit's inline cache holds it (the
    /// slot is per exit, whose loop is static, and so is its MSTAT unless `ms` is
    /// computed), or else the entry the dispatcher last used at `pc` ([`GSlot`]: what
    /// its lookup finds first).
    /// `code` is the exit code otherwise; `after` is the address of the instruction
    /// that completed when the dispatcher's polling check follows the exit.
    ///
    /// The dispatcher, after such an exit, finds: no effect pending, no interrupt that
    /// could be taken (compiled code leaves through a forced exit when one may have
    /// appeared), the same loop, and, outside the polling check's reach, nothing for
    /// `poll_after` to do; what remains is the cycle limit and the lookup, made here.
    fn chain(&mut self, code: u64, pc: Pc, tag: Tag, after: Option<u32>) {
        if let Pc::S(t) = pc
            && t as usize >= JIT_WORDS
        {
            self.exit(code, pc, Ds::None);
            return;
        }
        let Some(site) = self.ic.take() else {
            self.exit(code, pc, Ds::None);
            return;
        };
        let leave = self.b.create_block();
        self.b.set_cold_block(leave);
        match (pc, after) {
            (Pc::S(t), Some(a)) if a.wrapping_sub(t) < POLL_SPAN => {
                if self.lean && self.core.is_pure_mem_poll(t, a) {
                    let lim = self.b.use_var(self.v_lim);
                    let bounded = self.b.ins().icmp_imm_s(IntCC::NotEqual, lim, -1);
                    let skip = self.b.create_block();
                    let cont = self.b.create_block();
                    self.b.ins().brif(bounded, skip, &[], cont, &[]);
                    self.b.switch_to_block(skip);
                    self.set(CYCLE, lim);
                    self.exit(3u64 << 32, Pc::S(t), Ds::None);
                    self.b.switch_to_block(cont);
                } else {
                    // A loop head known not to poll only clears the watch (as in `finish`).
                    let poll = self.b.ins().load(
                        self.ptr,
                        fx(),
                        self.p_ctx,
                        i32::try_from(offset_of!(Ctx, poll)).expect("offset"),
                    );
                    let p = self
                        .b
                        .ins()
                        .uload8(I32, trusted(), poll, i32::try_from(t).expect("o"));
                    let no = self.b.ins().icmp_imm_s(IntCC::Equal, p, i64::from(POLL_NO));
                    let cont = self.b.create_block();
                    self.b.ins().brif(no, cont, &[], leave, &[]);
                    self.b.switch_to_block(cont);
                    let w = self.c32(i64::from(NO_WATCH));
                    let fl = self.fco(WATCH);
                    self.b
                        .ins()
                        .store(fl, w, self.p_core, i32::try_from(WATCH).expect("o"));
                }
            }
            (Pc::D(v), Some(a)) => {
                let ac = self.c32(i64::from(a));
                let d = self.b.ins().isub(ac, v);
                let near =
                    self.b
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedLessThan, d, i64::from(POLL_SPAN));
                let cont = self.b.create_block();
                self.b.ins().brif(near, leave, &[], cont, &[]);
                self.b.switch_to_block(cont);
            }
            _ => {}
        }
        let now = self.get(CYCLE);
        let lim = self.b.use_var(self.v_lim);
        let over = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, now, lim);
        let look = self.b.create_block();
        self.b.ins().brif(over, leave, &[], look, &[]);
        self.b.switch_to_block(look);
        let off = |o: usize| i32::try_from(o).expect("offset");
        let ic_base = self
            .b
            .ins()
            .load(self.ptr, fx(), self.p_ctx, off(offset_of!(Ctx, ic_base)));
        let base = self.b.ins().iadd_imm_s(
            ic_base,
            i64::try_from(site as usize * size_of::<IcSlot>()).expect("small"),
        );
        let spc = self
            .b
            .ins()
            .load(I32, fx(), base, off(offset_of!(IcSlot, pc)));
        let tv = match pc {
            Pc::S(t) => self.c32(i64::from(t)),
            Pc::D(v) => v,
        };
        let mut hit = self.b.ins().icmp(IntCC::Equal, spc, tv);
        if let Tag::D(m) = tag {
            let sms = self
                .b
                .ins()
                .load(I32, fx(), base, off(offset_of!(IcSlot, mstat)));
            let same = self.b.ins().icmp(IntCC::Equal, sms, m);
            hit = self.b.ins().band(hit, same);
        }
        let hit_b = self.b.create_block();
        let miss = self.b.create_block();
        let go = self.b.create_block();
        self.b.set_cold_block(miss);
        let fv = self.b.append_block_param(go, self.ptr);
        let iv = self.b.append_block_param(go, I32);
        self.b.ins().brif(hit, hit_b, &[], miss, &[]);
        self.b.switch_to_block(hit_b);
        let f = self
            .b
            .ins()
            .load(self.ptr, fx(), base, off(offset_of!(IcSlot, f)));
        let idx = self
            .b
            .ins()
            .load(I32, fx(), base, off(offset_of!(IcSlot, idx)));
        self.b.ins().jump(go, &[f.into(), idx.into()]);
        // The exit's own slot missed: for a computed target (returns and computed jumps
        // reach many places), the dispatcher's last entry at `pc`.
        self.b.switch_to_block(miss);
        let other = self.b.create_block();
        self.b.set_cold_block(other);
        let g = match pc {
            Pc::S(_) => {
                self.b.ins().jump(other, &[]);
                None
            }
            Pc::D(v) => {
                let inside = self.b.ins().icmp_imm_s(
                    IntCC::UnsignedLessThan,
                    v,
                    i64::try_from(JIT_WORDS).expect("small"),
                );
                let ok = self.b.create_block();
                self.b.ins().brif(inside, ok, &[], other, &[]);
                self.b.switch_to_block(ok);
                let w = self.b.ins().uextend(self.ptr, v);
                let o = self
                    .b
                    .ins()
                    .imul_imm_s(w, i64::try_from(size_of::<GSlot>()).expect("small"));
                let gb =
                    self.b
                        .ins()
                        .load(self.ptr, fx(), self.p_ctx, off(offset_of!(Ctx, gent_base)));
                Some(self.b.ins().iadd(gb, o))
            }
        };
        if let Some(g) = g {
            self.global_entry(g, tag, go, other);
        }
        self.b.switch_to_block(go);
        let cb = *self.chain_blk.get_or_insert_with(|| {
            let blk = self.b.create_block();
            self.b.append_block_param(blk, I32);
            self.b.append_block_param(blk, self.ptr);
            self.b.append_block_param(blk, I32);
            blk
        });
        self.b.ins().jump(cb, &[tv.into(), fv.into(), iv.into()]);
        self.b.switch_to_block(other);
        let sv = self.c32(i64::from(site));
        self.b
            .ins()
            .store(fx(), sv, self.p_ctx, off(offset_of!(Ctx, ic)));
        self.exit(code, pc, Ds::None);
        self.b.switch_to_block(leave);
        self.exit(code, pc, Ds::None);
    }

    /// The entry in [`GSlot`] `g` if it is for loop `(expect_le, expect_lb)` and packed
    /// `(mstat, l_mask)` tag `tag`: on to `go` with it (region, entry index), else to `other`.
    fn global_entry_for(
        &mut self,
        g: Value,
        tag: Tag,
        expect_le: u32,
        expect_lb: u32,
        go: Block,
        other: Block,
    ) {
        let off = |o: usize| i32::try_from(o).expect("offset");
        let gf = self
            .b
            .ins()
            .load(self.ptr, fx(), g, off(offset_of!(GSlot, f)));
        let gms = self
            .b
            .ins()
            .load(I32, fx(), g, off(offset_of!(GSlot, mstat)));
        let gle = self
            .b
            .ins()
            .load(I32, fx(), g, off(offset_of!(GSlot, loop_end)));
        let glb = self
            .b
            .ins()
            .load(I32, fx(), g, off(offset_of!(GSlot, loop_begin)));
        let msv = match tag {
            Tag::S(m) => self.c32(i64::from(m)),
            Tag::D(v) => v,
        };
        let h1 = self.b.ins().icmp(IntCC::Equal, gms, msv);
        let h2 = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, gle, i64::from(expect_le));
        let h3 = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, glb, i64::from(expect_lb));
        let h4 = self.b.ins().icmp_imm_s(IntCC::NotEqual, gf, 0);
        let h = self.b.ins().band(h1, h2);
        let h = self.b.ins().band(h, h3);
        let h = self.b.ins().band(h, h4);
        let ghit = self.b.create_block();
        self.b.ins().brif(h, ghit, &[], other, &[]);
        self.b.switch_to_block(ghit);
        let gidx = self.b.ins().load(I32, fx(), g, off(offset_of!(GSlot, idx)));
        self.b.ins().jump(go, &[gf.into(), gidx.into()]);
    }

    fn global_entry(&mut self, g: Value, tag: Tag, go: Block, other: Block) {
        self.global_entry_for(g, tag, self.key.loop_end, self.key.loop_begin, go, other);
    }

    /// Tail-chains directly via `GSlot[target]` for a new loop context `(le, lb)` if
    /// below `v_lim` and `GSlot[target]` matches; otherwise exits with `EXIT_STOP`.
    fn chain_loop_ctx(
        &mut self,
        target: u32,
        ms: u16,
        l_mask: u16,
        l_uncertain: u16,
        le: u32,
        lb: u32,
    ) {
        if target as usize >= JIT_WORDS || l_uncertain != 0 {
            self.exit(EXIT_STOP, Pc::S(target), Ds::None);
            return;
        }
        let now = self.get(CYCLE);
        let lim = self.b.use_var(self.v_lim);
        let over = self
            .b
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, now, lim);
        let leave = self.b.create_block();
        let look = self.b.create_block();
        self.b.set_cold_block(leave);
        self.b.ins().brif(over, leave, &[], look, &[]);
        self.b.switch_to_block(look);
        let gb = self.b.ins().load(
            self.ptr,
            fx(),
            self.p_ctx,
            i32::try_from(offset_of!(Ctx, gent_base)).expect("offset"),
        );
        let g = self.b.ins().iadd_imm_s(
            gb,
            i64::try_from(target as usize * size_of::<GSlot>()).expect("small"),
        );
        let go = self.b.create_block();
        let fv = self.b.append_block_param(go, self.ptr);
        let iv = self.b.append_block_param(go, I32);
        self.global_entry_for(g, Tag::S(pack_tag(ms, l_mask)), le, lb, go, leave);
        self.b.switch_to_block(go);
        let off = |o: usize| i32::try_from(o).expect("offset");
        let lev = self.c32(i64::from(le));
        let lbv = self.c32(i64::from(lb));
        self.b
            .ins()
            .store(fx(), lev, self.p_ctx, off(offset_of!(Ctx, loop_end)));
        self.b
            .ins()
            .store(fx(), lbv, self.p_ctx, off(offset_of!(Ctx, loop_begin)));
        let cb = *self.chain_blk.get_or_insert_with(|| {
            let blk = self.b.create_block();
            self.b.append_block_param(blk, I32);
            self.b.append_block_param(blk, self.ptr);
            self.b.append_block_param(blk, I32);
            blk
        });
        let tv = self.c32(i64::from(target));
        self.b.ins().jump(cb, &[tv.into(), fv.into(), iv.into()]);
        self.b.switch_to_block(leave);
        self.exit(EXIT_STOP, Pc::S(target), Ds::None);
    }

    /// The shared exit: stores the dirty deferred slots and the PC, returns the code.
    fn emit_exit(&mut self) {
        self.b.switch_to_block(self.exit_blk);
        let pcv = self.b.block_params(self.exit_blk)[0];
        let c = self.b.block_params(self.exit_blk)[1];
        for i in 0..self.deferred.len() {
            let off = self.deferred[i];
            if off != CYCLE && off != ASTAT && !self.dirty.contains(&off) {
                continue;
            }
            self.store_slot(off);
        }
        let fl = self.fco(PC);
        self.b
            .ins()
            .store(fl, pcv, self.p_core, i32::try_from(PC).expect("offset"));
        self.b.ins().return_(&[c]);
        if let Some(cb) = self.chain_blk {
            self.b.switch_to_block(cb);
            let _pcv = self.b.block_params(cb)[0];
            let fv = self.b.block_params(cb)[1];
            let iv = self.b.block_params(cb)[2];
            for i in 0..self.deferred.len() {
                let off = self.deferred[i];
                if off == CYCLE || off == ASTAT || !self.dirty.contains(&off) {
                    continue;
                }
                self.store_slot(off);
            }
            if !self.lean {
                let cho = i32::try_from(offset_of!(Ctx, chained)).expect("offset");
                let ch = self.b.ins().load(I64, fx(), self.p_ctx, cho);
                let ch1 = self.b.ins().iadd_imm_s(ch, 1);
                self.b.ins().store(fx(), ch1, self.p_ctx, cho);
            }
            let lim = self.b.use_var(self.v_lim);
            let cyc = self.get(CYCLE);
            let ast = self.assemble_astat();
            self.b.ins().return_call_indirect(
                self.sigs.region,
                fv,
                &[
                    self.p_core,
                    self.p_ctx,
                    lim,
                    iv,
                    cyc,
                    ast,
                    self.dm16,
                    self.mem,
                ],
            );
        }
    }

    /// A block that stops in front of the instruction at `addr`.
    fn stop_block(&mut self, addr: u32, ds: Ds) -> Block {
        let blk = self.b.create_block();
        self.stops.push((blk, addr, ds));
        blk
    }

    fn interlock_ready(&mut self, ms: u16, instr: &Instr) -> Option<Value> {
        let _ = ms;
        let ri = |em: &mut Self, i: u8| em.get(ready_i(usize::from(i)));
        let rm = |em: &mut Self, m: u8| em.get(ready_m(usize::from(m)));
        let pg = |em: &mut Self, i: u8| em.get(ready_pg(usize::from(i >= 4)));
        let dag = |em: &mut Self, d: Dag| {
            let a = em.get(ready_i(usize::from(d.i)));
            let b = em.get(ready_m(usize::from(d.m)));
            let c = em.get(ready_pg(usize::from(d.i >= 4)));
            let t = em.b.ins().umax(a, b);
            em.b.ins().umax(t, c)
        };
        Some(match *instr {
            Instr::DualRead { dm, pm, .. } => {
                let a = dag(self, dm);
                let b = dag(self, pm);
                self.b.ins().umax(a, b)
            }
            Instr::DirectDm { .. } => self.get(ready_pg(0)),
            Instr::ComputeDm { dag: d, .. }
            | Instr::ShiftDm { dag: d, .. }
            | Instr::RegMem { dag: d, .. }
            | Instr::DagStore { dag: d, .. }
            | Instr::StoreDm16 { dag: d, .. }
            | Instr::StorePm24 { dag: d, .. } => dag(self, d),
            Instr::Modify { dag: d } => {
                let a = ri(self, d.i);
                let b = rm(self, d.m);
                self.b.ins().umax(a, b)
            }
            Instr::ModifyImm { i, .. } => ri(self, i),
            Instr::DmImmOffset { i, .. } => {
                let a = ri(self, i);
                let b = pg(self, i);
                self.b.ins().umax(a, b)
            }
            Instr::BranchInd { i, .. } => {
                let a = ri(self, i);
                let b = self.get(ready_pg(3));
                self.b.ins().umax(a, b)
            }
            Instr::Io { .. } => self.get(ready_pg(2)),
            _ => return None,
        })
    }

    /// Returns true if in lean mode, `PX` written by the instruction at `addr` (length
    /// `words`) is guaranteed to be overwritten before any read or possible region exit.
    fn px_dead_ahead(&mut self, addr: u32, words: u32) -> bool {
        if !self.lean || self.key.loop_end.wrapping_sub(addr) < words {
            return false;
        }
        let mut p = (addr + words) & 0xFF_FFFF;
        for _ in 0..8 {
            if p as usize >= JIT_WORDS || self.core.hooks.has(p) {
                return false;
            }
            let ins = self.core.instr_at(p as usize);
            let w = ins.words();
            if self.key.loop_end.wrapping_sub(p) < w
                || on_bus(&ins)
                || !compilable(self.core, &self.key, p, &ins, Ds::None, true)
            {
                return false;
            }
            if matches!(
                ins,
                Instr::BranchRel { .. }
                    | Instr::BranchInd { .. }
                    | Instr::LongBranch { .. }
                    | Instr::Return { .. }
                    | Instr::Do { .. }
                    | Instr::Idle(_)
                    | Instr::Stack { .. }
                    | Instr::IntCtl { .. }
            ) {
                return false;
            }
            if instr_reads_px(&ins) {
                return false;
            }
            if instr_writes_px(&ins) {
                return true;
            }
            if instr_may_force_exit(&ins) {
                return false;
            }
            p = (p + w) & 0xFF_FFFF;
        }
        false
    }

    /// One instruction: limit check, interlock, effects, conflicts, sequencing.
    #[allow(clippy::too_many_lines)]
    fn node(&mut self, node: Node, instr: Instr) {
        let Node {
            addr,
            mstat: ms,
            l_mask,
            l_uncertain,
            ds,
            ret,
        } = node;
        self.cur_ret = ret;
        self.cur_addr = addr;
        self.cur_l_mask = l_mask;
        if !compilable(self.core, &self.key, addr, &instr, ds, self.lean) {
            self.step_node(node, instr);
            return;
        }
        let words = instr.words();
        let now0 = self.get(CYCLE);
        let lim = self.b.use_var(self.v_lim);
        let needs_lim = !self.lean
            || on_bus(&instr)
            || self.core.hooks.has(addr)
            || self.key.loop_end.wrapping_sub(addr) < words
            || match instr {
                Instr::BranchRel { offset, call, .. } => call || offset <= 0,
                Instr::LongBranch {
                    addr: tgt, call, ..
                } => call || tgt <= addr,
                Instr::BranchInd { .. } | Instr::Return { .. } => true,
                _ => false,
            };
        let stop = if needs_lim {
            let stop = self.stop_block(addr, ds);
            self.b.set_cold_block(stop);
            let body = self.b.create_block();
            let over = self
                .b
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, now0, lim);
            self.b.ins().brif(over, stop, &[], body, &[]);
            self.b.switch_to_block(body);
            Some(stop)
        } else {
            None
        };
        if !self.lean && interlocked(&instr) {
            let stop = stop.expect("exact mode always builds stop block");
            // Most of the time no register load is in flight (READY_MAX is behind):
            // one compare, the rest out of line.
            let rm = self.get(READY_MAX);
            let c1 = self.b.ins().icmp(IntCC::UnsignedGreaterThan, rm, now0);
            let check = self.b.create_block();
            let stall = self.b.create_block();
            let go = self.b.create_block();
            self.b.set_cold_block(check);
            self.b.set_cold_block(stall);
            self.b.ins().brif(c1, check, &[], go, &[]);
            self.b.switch_to_block(check);
            let r = self.interlock_ready(ms, &instr).expect("interlocked");
            let c2 = self.b.ins().icmp(IntCC::UnsignedGreaterThan, r, now0);
            self.b.ins().brif(c2, stall, &[], go, &[]);
            self.b.switch_to_block(stall);
            let d = self.b.ins().isub(r, now0);
            let s = self.get(INTERLOCK);
            let s = self.b.ins().iadd(s, d);
            self.set(INTERLOCK, s);
            self.set(CYCLE, r);
            let over = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, r, lim);
            self.b.ins().brif(over, stop, &[], go, &[]);
            self.b.switch_to_block(go);
        }
        let now = self.get(CYCLE);
        if !self.lean {
            let n = self.get(INSTRUCTIONS);
            let n = self.b.ins().iadd_imm_s(n, 1);
            self.set(INSTRUCTIONS, n);
            if words == 2 {
                let t = self.get(TWO_CYCLE);
                let t = self.b.ins().iadd_imm_s(t, 1);
                self.set(TWO_CYCLE, t);
            }
        }
        self.hook_force = None;
        if self.core.hooks.has(addr) {
            let r = self.hook(addr, ms, l_mask, l_uncertain);
            let leave = self.b.ins().band_imm_s(r, i64::from(HOOK_LEAVE));
            self.hook_force = Some(leave);
            let skip = self.b.ins().band_imm_s(r, i64::from(HOOK_SKIP));
            let skipped = self.b.create_block();
            let go = self.b.create_block();
            self.b.ins().brif(skip, skipped, &[], go, &[]);
            self.b.switch_to_block(skipped);
            // Skipped: a NOP of the same length.
            self.sequence(
                node,
                now,
                words,
                Fl::Next,
                None,
                ms,
                l_mask,
                l_uncertain,
                None,
            );
            self.b.switch_to_block(go);
        }
        match instr {
            Instr::Do { offset, term } => {
                // Lean-mode inline `DO`: push `LoopEntry` and chain straight to the loop
                // region via `GSlot` (cold fallback to `h_step` if the loop stack is full).
                let begin = (addr + 1) & 0xFF_FFFF;
                let end = (addr + u32::from(offset)) & 0xFF_FFFF;
                let short_setup =
                    end.wrapping_sub(begin).wrapping_add(1) < super::super::SHORT_LOOP_LEN;
                let o = |off: usize| i32::try_from(off).expect("offset");
                let f_sp = self.fco(LOOP_SP);
                let sp = self.b.ins().load(I64, f_sp, self.p_core, o(LOOP_SP));
                let room = self.b.ins().icmp_imm_s(
                    IntCC::UnsignedLessThan,
                    sp,
                    i64::try_from(super::super::LOOP_STACK_DEPTH).expect("small"),
                );
                let fast = self.b.create_block();
                let slow = self.b.create_block();
                self.b.set_cold_block(slow);
                self.b.ins().brif(room, fast, &[], slow, &[]);
                self.b.switch_to_block(slow);
                self.exit(EXIT_STOP, Pc::S(addr), Ds::None);
                self.b.switch_to_block(fast);
                let off_e = self
                    .b
                    .ins()
                    .imul_imm_s(sp, i64::try_from(size_of::<LoopEntry>()).expect("small"));
                let e = self.b.ins().iadd(self.p_core, off_e);
                let f_l = self.fco(LOOPS);
                let at = |f: usize| o(LOOPS + f);
                let bv = self.c32(i64::from(begin));
                let ev = self.c32(i64::from(end));
                let cnt = self.get(CNTR);
                let tv = self.b.ins().iconst(I8, i64::from(term.0 & 0xF));
                let sv = self.b.ins().iconst(I8, i64::from(short_setup));
                self.b
                    .ins()
                    .store(f_l, bv, e, at(offset_of!(LoopEntry, begin)));
                self.b
                    .ins()
                    .store(f_l, ev, e, at(offset_of!(LoopEntry, end)));
                self.b
                    .ins()
                    .istore16(f_l, cnt, e, at(offset_of!(LoopEntry, count)));
                self.b
                    .ins()
                    .istore8(f_l, tv, e, at(offset_of!(LoopEntry, term)));
                self.b
                    .ins()
                    .istore8(f_l, sv, e, at(offset_of!(LoopEntry, short_setup)));
                let sp1 = self.b.ins().iadd_imm_s(sp, 1);
                let f_sp2 = self.fco(LOOP_SP);
                self.b.ins().store(f_sp2, sp1, self.p_core, o(LOOP_SP));
                let le_off = offset_of!(Core, loop_end);
                let f_le = self.fco(le_off);
                self.b.ins().store(f_le, ev, self.p_core, o(le_off));
                let c1 = self.b.ins().iadd_imm_s(now, 1);
                self.set(CYCLE, c1);
                self.chain_loop_ctx(begin, ms, l_mask, l_uncertain, end, begin);
            }
            Instr::Return {
                rti: true, cond, ..
            } => self.rti(node, now, cond, words),
            Instr::BranchRel {
                offset,
                cond,
                call,
                delayed,
            } => {
                let target = addr.wrapping_add_signed(offset) & 0xFF_FFFF;
                let ret = if delayed { addr + 3 } else { addr + 1 } & 0xFF_FFFF;
                self.branch(
                    node,
                    now,
                    cond,
                    call.then_some(ret),
                    Pc::S(target),
                    delayed,
                    words,
                );
            }
            Instr::LongBranch {
                addr: t,
                cond,
                call,
            } => {
                let ret = (addr + 2) & 0xFF_FFFF;
                self.branch(node, now, cond, call.then_some(ret), Pc::S(t), false, words);
            }
            Instr::BranchInd {
                i,
                cond,
                call,
                delayed,
            } => {
                let ij = self.ld16(offset_of!(Core, ijpg));
                let hi = self.b.ins().ishl_imm_s(ij, 16);
                let iv = self.get(Self::dag_reg(ms, 0, usize::from(i)));
                let t = self.b.ins().bor(hi, iv);
                let ret = if delayed { addr + 3 } else { addr + 1 } & 0xFF_FFFF;
                self.branch(
                    node,
                    now,
                    cond,
                    call.then_some(ret),
                    Pc::D(t),
                    delayed,
                    words,
                );
            }
            Instr::Return { cond, delayed, .. } => {
                let c = self.cond(cond);
                let taken = self.b.create_block();
                let not = self.b.create_block();
                self.b.ins().brif(c, taken, &[], not, &[]);
                self.b.switch_to_block(not);
                let fl = if delayed { Fl::Slots } else { Fl::Next };
                self.sequence(node, now, words, fl, None, ms, l_mask, l_uncertain, None);
                self.b.switch_to_block(taken);
                let r = self.pc_pop();
                let t = self.b.ins().ireduce(I32, r);
                let raised = self.b.ins().ushr_imm_s(r, 32);
                let raised = self.b.ins().ireduce(I32, raised);
                if !delayed && let Some((expect, popped)) = self.cur_ret.pop() {
                    // The predicted return: continue in the region.
                    let hit = self.b.ins().icmp_imm_s(IntCC::Equal, t, i64::from(expect));
                    let ok = self.b.ins().icmp_imm_s(IntCC::Equal, raised, 0);
                    let ok = self.b.ins().band(hit, ok);
                    let cont = self.b.create_block();
                    let other = self.b.create_block();
                    self.b.ins().brif(ok, cont, &[], other, &[]);
                    self.b.switch_to_block(cont);
                    let saved = self.cur_ret;
                    self.cur_ret = popped;
                    self.sequence(
                        node,
                        now,
                        words,
                        Fl::Jump(Pc::S(expect), false),
                        None,
                        ms,
                        l_mask,
                        l_uncertain,
                        None,
                    );
                    self.cur_ret = saved;
                    self.b.switch_to_block(other);
                }
                self.sequence(
                    node,
                    now,
                    words,
                    Fl::Jump(Pc::D(t), delayed),
                    None,
                    ms,
                    l_mask,
                    l_uncertain,
                    Some(raised),
                );
            }
            _ => {
                let mut acc = Vec::new();
                self.skip_px = self.lean
                    && ds == Ds::None
                    && self.hook_force.is_none()
                    && matches!(
                        instr,
                        Instr::DualRead { .. }
                            | Instr::RegMem {
                                pm: true,
                                write: false,
                                ..
                            }
                    )
                    && self.px_dead_ahead(addr, words);
                let (ms2, force) = self.exec(ms, instr, now, &mut acc);
                self.skip_px = false;
                let (l_mask2, l_uncertain2) =
                    update_l_state(self.lean, ms, l_mask, l_uncertain, &instr);
                let extra = self.conflicts(addr, &acc);
                let extra = match (extra, self.bus_extra.take()) {
                    (Some(a), Some(b)) => Some(self.b.ins().iadd(a, b)),
                    (a, b) => a.or(b),
                };
                self.sequence(
                    node,
                    now,
                    words,
                    Fl::Next,
                    extra,
                    ms2,
                    l_mask2,
                    l_uncertain2,
                    force,
                );
            }
        }
    }

    /// The hook at `addr` through `h_hook` (the instruction is counted, its cycle is
    /// `CYCLE`): the [`HOOK_SKIP`]/[`HOOK_LEAVE`] bits (I32). If the interpreter had to
    /// finish the instruction, the region returns from here.
    fn hook(&mut self, addr: u32, ms: u16, l_mask: u16, l_uncertain: u16) -> Value {
        // The hook and the interpreter see the whole state.
        self.store_deferred();
        let pcv = self.c32(i64::from(addr));
        let fl = self.fco(PC);
        let o = |off: usize| i32::try_from(off).expect("offset");
        self.b.ins().store(fl, pcv, self.p_core, o(PC));
        let f = self
            .b
            .ins()
            .load(self.ptr, fx(), self.p_ctx, o(offset_of!(Ctx, hook)));
        let core = self.p_core;
        let ctx = self.p_ctx;
        let expect_tag = if l_uncertain == 0 {
            pack_tag(ms, l_mask)
        } else {
            u32::MAX
        };
        let m = self.c32(i64::from(expect_tag));
        let call = self
            .b
            .ins()
            .call_indirect(self.sigs.step, f, &[core, ctx, pcv, m]);
        let r = self.b.inst_results(call)[0];
        self.reload_deferred();
        let done =
            self.b
                .ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, r, 1 << HOOK_DONE_SHIFT);
        let bail = self.b.create_block();
        let ok = self.b.create_block();
        self.b.set_cold_block(bail);
        self.b.ins().brif(done, bail, &[], ok, &[]);
        self.b.switch_to_block(bail);
        // The core holds the whole state. If the hook jumped to a new PC and
        // `Core::step_gone` passed (`STEP_GONE`), chain directly without returning to Rust.
        let code = self.b.ins().ushr_imm_s(r, i64::from(HOOK_DONE_SHIFT));
        let is_gone = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, code, i64::from(STEP_GONE));
        let gone_blk = self.b.create_block();
        let ret_blk = self.b.create_block();
        self.b.ins().brif(is_gone, gone_blk, &[], ret_blk, &[]);
        self.b.switch_to_block(gone_blk);
        self.reload_deferred();
        let fl_pc = self.fco(PC);
        let new_pc = self.b.ins().load(I32, fl_pc, self.p_core, o(PC));
        let new_tag = self
            .b
            .ins()
            .load(I32, fx(), self.p_ctx, o(offset_of!(Ctx, tag)));
        self.chain(EXIT_STOP, Pc::D(new_pc), Tag::D(new_tag), None);
        self.b.switch_to_block(ret_blk);
        let r64 = self.b.ins().uextend(I64, code);
        let shifted = self.b.ins().ishl_imm_s(r64, 32);
        let one = self.b.ins().icmp_imm_s(IntCC::Equal, code, 1);
        let z = self.c64(0);
        let ret = self.b.ins().select(one, z, shifted);
        self.b.ins().return_(&[ret]);
        self.b.switch_to_block(ok);
        r
    }

    /// Reloads the slots kept in variables and the cycle limit from
    /// the core and the context after a call into the interpreter.
    fn reload_deferred(&mut self) {
        for i in 0..self.deferred.len() {
            let off = self.deferred[i];
            self.reload_slot(off);
        }
        let l = self.b.ins().load(
            I64,
            fx(),
            self.p_ctx,
            i32::try_from(offset_of!(Ctx, lim)).expect("offset"),
        );
        self.b.def_var(self.v_lim, l);
    }

    /// RTI (never delayed, never the last instruction of the innermost loop): inlined in
    /// lean mode when `sts_sp > 0 && irptl == 0 && next < lim`, otherwise through `h_rti`;
    /// not taken, it costs one more cycle and goes on sequentially.
    fn rti(&mut self, node: Node, now: Value, cond: Cond, words: u32) {
        let addr = node.addr;
        let after = EXIT_AFTER | u64::from(addr);
        let c = self.cond(cond);
        let taken = self.b.create_block();
        let not = self.b.create_block();
        self.b.ins().brif(c, taken, &[], not, &[]);
        self.b.switch_to_block(not);
        let n = self.b.ins().iadd_imm_s(now, i64::from(words) + 1);
        self.set(CYCLE, n);
        let seq = (addr + words) & 0xFF_FFFF;
        self.finish(
            addr,
            Pc::S(seq),
            Ds::None,
            node.mstat,
            node.l_mask,
            node.l_uncertain,
            None,
        );
        self.b.switch_to_block(taken);
        let next = self
            .b
            .ins()
            .iadd_imm_s(now, i64::from(words) + i64::from(BRANCH_BUBBLES));
        // `ASTAT` stays as it is if the status stack is empty.
        self.store_deferred();
        let core = self.p_core;
        let ctx = self.p_ctx;
        let r = self
            .call(
                self.sigs.rti,
                h_rti as *const () as usize,
                &[core, ctx, now, next],
            )
            .expect("result");
        self.set(CYCLE, next);
        // The status stack gave ASTAT (and its effective value) a new value.
        let a = self.ld16(ASTAT);
        self.set(ASTAT, a);
        let t = self.b.ins().ireduce(I32, r);
        let ok = self.b.ins().ushr_imm_s(r, 32);
        let go = self.b.create_block();
        let leave = self.b.create_block();
        let force = self.hook_force.take();
        let stay = match force {
            Some(f) => {
                let z = self.b.ins().icmp_imm_s(IntCC::Equal, f, 0);
                let z = self.b.ins().uextend(I64, z);
                self.b.ins().band(ok, z)
            }
            None => ok,
        };
        self.b.ins().brif(stay, go, &[], leave, &[]);
        self.b.switch_to_block(leave);
        self.exit(after, Pc::D(t), Ds::None);
        self.b.switch_to_block(go);
        let tag = self.b.ins().load(
            I32,
            fx(),
            self.p_ctx,
            i32::try_from(offset_of!(Ctx, tag)).expect("offset"),
        );
        self.chain(after, Pc::D(t), Tag::D(tag), Some(addr));
        self.hook_force = force;
    }

    /// JUMP/CALL through `Core::branch` (the target is computed by the caller).
    #[allow(clippy::too_many_arguments)]
    fn branch(
        &mut self,
        node: Node,
        now: Value,
        cond: Cond,
        call_ret: Option<u32>,
        target: Pc,
        delayed: bool,
        words: u32,
    ) {
        let c = self.cond(cond);
        let taken = self.b.create_block();
        let not = self.b.create_block();
        self.b.ins().brif(c, taken, &[], not, &[]);
        self.b.switch_to_block(not);
        let fl = if delayed { Fl::Slots } else { Fl::Next };
        self.sequence(
            node,
            now,
            words,
            fl,
            None,
            node.mstat,
            node.l_mask,
            node.l_uncertain,
            None,
        );
        self.b.switch_to_block(taken);
        let force = call_ret.map(|ret| {
            let r = self.c32(i64::from(ret));
            self.pc_push(r)
        });
        // A subroutine is followed with its return address predicted (nested up to
        // `RET_DEPTH`); deeper ones chain directly to their own region instead of
        // bouncing back through `jit_dispatch`.
        let saved = self.cur_ret;
        let pushed = match call_ret {
            Some(r) if !delayed => self.cur_ret.push(r),
            _ => Some(self.cur_ret),
        };
        if let Some(p) = pushed {
            self.cur_ret = p;
            self.sequence(
                node,
                now,
                words,
                Fl::Jump(target, delayed),
                None,
                node.mstat,
                node.l_mask,
                node.l_uncertain,
                force,
            );
            self.cur_ret = saved;
        } else {
            self.sequence_no_inline(
                node,
                now,
                words,
                Fl::Jump(target, delayed),
                node.mstat,
                node.l_mask,
                node.l_uncertain,
                force,
            );
        }
    }

    /// `Core::pc_push` of `v` (I32): the `h_push` result (I32, IRPTL changed). Pushes
    /// that neither overflow nor cross a stack-level watermark are made here.
    fn pc_push(&mut self, v: Value) -> Value {
        let o = |off: usize| i32::try_from(off).expect("offset");
        let f_sp = self.fco(PC_SP);
        let sp = self.b.ins().load(I64, f_sp, self.p_core, o(PC_SP));
        // `Core::pc_level` stays the same (and there is room) for these depths.
        let room = self.b.ins().icmp_imm_s(IntCC::UnsignedLessThan, sp, 27);
        let not3 = self.b.ins().icmp_imm_s(IntCC::NotEqual, sp, 3);
        let fast = self.b.ins().band(room, not3);
        let fb = self.b.create_block();
        let slow = self.b.create_block();
        let join = self.b.create_block();
        let r = self.b.append_block_param(join, I32);
        self.b.set_cold_block(slow);
        self.b.ins().brif(fast, fb, &[], slow, &[]);
        self.b.switch_to_block(fb);
        let off = self.b.ins().ishl_imm_s(sp, 2);
        let a = self.b.ins().iadd(self.p_core, off);
        let f_st = self.fco(PC_STACK);
        self.b.ins().store(f_st, v, a, o(PC_STACK));
        let sp1 = self.b.ins().iadd_imm_s(sp, 1);
        self.b.ins().store(f_sp, sp1, self.p_core, o(PC_SP));
        self.st16(STACKA, v);
        let hi = self.b.ins().ushr_imm_s(v, 16);
        let hi = self.b.ins().band_imm_s(hi, 0xFF);
        self.st16(STACKP, hi);
        let z = self.c32(0);
        self.b.ins().jump(join, &[z.into()]);
        self.b.switch_to_block(slow);
        let core = self.p_core;
        let rs = self
            .call(self.sigs.push, h_push as *const () as usize, &[core, v])
            .expect("result");
        self.b.ins().jump(join, &[rs.into()]);
        self.b.switch_to_block(join);
        r
    }

    /// `Core::pc_pop`: the `h_pop` result (I64). Pops that neither underflow nor
    /// cross the watermark that requests the stack interrupt are made here.
    fn pc_pop(&mut self) -> Value {
        let o = |off: usize| i32::try_from(off).expect("offset");
        let f_sp = self.fco(PC_SP);
        let sp = self.b.ins().load(I64, f_sp, self.p_core, o(PC_SP));
        let not0 = self.b.ins().icmp_imm_s(IntCC::NotEqual, sp, 0);
        let not4 = self.b.ins().icmp_imm_s(IntCC::NotEqual, sp, 4);
        let fast = self.b.ins().band(not0, not4);
        let fb = self.b.create_block();
        let top = self.b.create_block();
        let slow = self.b.create_block();
        let join = self.b.create_block();
        let r = self.b.append_block_param(join, I64);
        self.b.set_cold_block(slow);
        self.b.ins().brif(fast, fb, &[], slow, &[]);
        self.b.switch_to_block(fb);
        let sp1 = self.b.ins().iadd_imm_s(sp, -1);
        self.b.ins().store(f_sp, sp1, self.p_core, o(PC_SP));
        let off = self.b.ins().ishl_imm_s(sp1, 2);
        let a = self.b.ins().iadd(self.p_core, off);
        let f_st = self.fco(PC_STACK);
        let v = self.b.ins().load(I32, f_st, a, o(PC_STACK));
        let v64 = self.b.ins().uextend(I64, v);
        // STACKA/STACKP show the new top, if any.
        self.b.ins().brif(sp1, top, &[], join, &[v64.into()]);
        self.b.switch_to_block(top);
        let t = self.b.ins().load(I32, f_st, a, o(PC_STACK) - 4);
        self.st16(STACKA, t);
        let hi = self.b.ins().ushr_imm_s(t, 16);
        let hi = self.b.ins().band_imm_s(hi, 0xFF);
        self.st16(STACKP, hi);
        self.b.ins().jump(join, &[v64.into()]);
        self.b.switch_to_block(slow);
        let core = self.p_core;
        let rs = self
            .call(self.sigs.pop, h_pop as *const () as usize, &[core])
            .expect("result");
        self.b.ins().jump(join, &[rs.into()]);
        self.b.switch_to_block(join);
        r
    }

    /// The loop-end test: the `h_loop_end` result (I32). Counted and endless loops
    /// past their first loop-back go on here.
    fn loop_test(&mut self, now: Value) -> Value {
        let o = |off: usize| i32::try_from(off).expect("offset");
        let f_sp = self.fco(LOOP_SP);
        let sp = self.b.ins().load(I64, f_sp, self.p_core, o(LOOP_SP));
        let k = self.b.ins().iadd_imm_s(sp, -1);
        let off = self
            .b
            .ins()
            .imul_imm_s(k, i64::try_from(size_of::<LoopEntry>()).expect("small"));
        let e = self.b.ins().iadd(self.p_core, off);
        let f_l = self.fco(LOOPS);
        let at = |f: usize| o(LOOPS + f);
        let tm = self
            .b
            .ins()
            .uload8(I32, f_l, e, at(offset_of!(LoopEntry, term)));
        let ss = self
            .b
            .ins()
            .uload8(I32, f_l, e, at(offset_of!(LoopEntry, short_setup)));
        let n = self
            .b
            .ins()
            .uload16(I32, f_l, e, at(offset_of!(LoopEntry, count)));
        let ce = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, tm, i64::from(term::CE));
        let more = self.b.ins().icmp_imm_s(IntCC::NotEqual, n, 1);
        let counted = self.b.ins().band(ce, more);
        let ever = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, tm, i64::from(term::FOREVER));
        let again = self.b.ins().bor(counted, ever);
        let long = self.b.ins().icmp_imm_s(IntCC::Equal, ss, 0);
        let fast = self.b.ins().band(again, long);
        let fb = self.b.create_block();
        let slow = self.b.create_block();
        let join = self.b.create_block();
        let r = self.b.append_block_param(join, I32);
        self.b.set_cold_block(slow);
        self.b.ins().brif(fast, fb, &[], slow, &[]);
        self.b.switch_to_block(fb);
        let dec = self.b.ins().iadd_imm_s(n, -1);
        let n2 = self.b.ins().select(ce, dec, n);
        self.b
            .ins()
            .istore16(f_l, n2, e, at(offset_of!(LoopEntry, count)));
        let one = self.c32(1);
        self.b.ins().jump(join, &[one.into()]);
        self.b.switch_to_block(slow);
        let core = self.p_core;
        let astat = self.get(eff_off(EffReg::Astat));
        let rs = self
            .call(
                self.sigs.loop_end,
                h_loop_end as *const () as usize,
                &[core, astat, now],
            )
            .expect("result");
        self.b.ins().jump(join, &[rs.into()]);
        self.b.switch_to_block(join);
        r
    }

    /// Memory-block and fetch conflicts (`Core::conflicts`): the extra cycles (I64).
    fn conflicts(&mut self, addr: u32, acc: &[Access]) -> Option<Value> {
        if self.lean || acc.is_empty() {
            return None;
        }
        let mut a = addr;
        for _ in 0..3 {
            a = if a == self.key.loop_end {
                self.key.loop_begin
            } else {
                (a + 1) & 0xFF_FFFF
            };
        }
        let fetch = a;
        let fb = if fetch >> 16 == 0 {
            ((fetch >> 14) & 3) as u8
        } else {
            4
        };
        // Each term: a static boolean or a dynamic I8.
        let same: Result<bool, Value> = match acc {
            [x, y] => match (x.block, y.block) {
                (Blk::S(p), Blk::S(q)) => Ok(p == q && p < 4),
                (p, q) => {
                    let pv = self.blk_val(p);
                    let qv = self.blk_val(q);
                    Err(self.b.ins().icmp(IntCC::Equal, pv, qv))
                }
            },
            _ => Ok(false),
        };
        let pm = acc.iter().any(|a| a.pm);
        let mut dm: Result<bool, Value> = Ok(false);
        for a in acc.iter().filter(|a| !a.pm) {
            let hit: Result<bool, Value> = match a.block {
                Blk::S(p) => Ok(p == fb),
                Blk::D(v) => Err(self.b.ins().icmp_imm_s(IntCC::Equal, v, i64::from(fb))),
            };
            dm = match (dm, hit) {
                (Ok(x), Ok(y)) => Ok(x || y),
                (Ok(true), _) | (_, Ok(true)) => Ok(true),
                (Ok(false), Err(v)) | (Err(v), Ok(false)) => Err(v),
                (Err(x), Err(y)) => Err(self.b.ins().bor(x, y)),
            };
        }
        if same == Ok(false) && !pm && dm == Ok(false) {
            return None;
        }
        let to_i8 = |em: &mut Self, r: Result<bool, Value>| match r {
            Ok(b) => em.b.ins().iconst(I8, i64::from(b)),
            Err(v) => v,
        };
        let join = self.b.create_block();
        let extra = self.b.append_block_param(join, I64);
        let same64 = match same {
            Ok(b) => self.c64(i64::from(b)),
            Err(v) => self.b.ins().uextend(I64, v),
        };
        // The conflict stall counter, unless `same` is known to be 0.
        let count = |em: &mut Self, by: Value| {
            if same != Ok(false) {
                let s = em.get(CONFLICT);
                let s = em.b.ins().iadd(s, by);
                em.set(CONFLICT, s);
            }
        };
        let look = self.b.create_block();
        match (pm, dm) {
            (true, _) | (false, Ok(true)) => {
                self.b.ins().jump(look, &[]);
            }
            (false, Ok(false)) => {
                count(self, same64);
                self.b.ins().jump(join, &[same64.into()]);
            }
            (false, Err(d)) => {
                let no = self.b.create_block();
                self.b.ins().brif(d, look, &[], no, &[]);
                self.b.switch_to_block(no);
                count(self, same64);
                self.b.ins().jump(join, &[same64.into()]);
            }
        }
        // The cache lookup (`ICache::lookup`); a miss is left to `h_conflict`, which
        // looks up again (the same miss) and fills.
        self.b.switch_to_block(look);
        let set = (fetch & 0x1F) as usize;
        let tags = CACHE + ICache::TAGS + 8 * set;
        let t0 = self.ld32(tags);
        let t1 = self.ld32(tags + 4);
        let h0 = self.b.ins().icmp_imm_s(IntCC::Equal, t0, i64::from(fetch));
        let h1 = self.b.ins().icmp_imm_s(IntCC::Equal, t1, i64::from(fetch));
        let hit = self.b.ins().bor(h0, h1);
        let hb = self.b.create_block();
        let miss = self.b.create_block();
        self.b.set_cold_block(miss);
        self.b.ins().brif(hit, hb, &[], miss, &[]);
        self.b.switch_to_block(hb);
        let fl = self.fco(CACHE + ICache::LRU + set);
        let o = i32::try_from(CACHE + ICache::LRU + set).expect("offset");
        self.b.ins().store(fl, h0, self.p_core, o);
        let hits = self.get(CACHE_HITS);
        let hits = self.b.ins().iadd_imm_s(hits, 1);
        self.set(CACHE_HITS, hits);
        count(self, same64);
        self.b.ins().jump(join, &[same64.into()]);
        self.b.switch_to_block(miss);
        let same_v = to_i8(self, same);
        let dm_v = to_i8(self, dm);
        let core = self.p_core;
        let f = self.c32(i64::from(fetch));
        let pmi = self.c32(i64::from(pm));
        let dmi = self.b32(dm_v);
        let samei = self.b32(same_v);
        let r = self
            .call(
                self.sigs.conflict,
                h_conflict as *const () as usize,
                &[core, f, pmi, dmi, samei],
            )
            .expect("result");
        let r = self.b.ins().uextend(I64, r);
        self.b.ins().jump(join, &[r.into()]);
        self.b.switch_to_block(join);
        Some(extra)
    }

    fn blk_val(&mut self, b: Blk) -> Value {
        match b {
            Blk::S(s) => self.c32(i64::from(s)),
            Blk::D(v) => v,
        }
    }

    /// The end of `run_fast`'s loop body after an instruction: next PC, cycle cost,
    /// delay slots, the polling check, and the transfer to the next node or the exit.
    #[allow(clippy::too_many_arguments)]
    fn sequence(
        &mut self,
        node: Node,
        now: Value,
        words: u32,
        flow: Fl,
        extra: Option<Value>,
        ms2: u16,
        l_mask2: u16,
        l_uncertain2: u16,
        force: Option<Value>,
    ) {
        let addr = node.addr;
        let seq = (addr + words) & 0xFF_FFFF;
        let mut cost = i64::from(words);
        let (mut next, mut ds2) = match flow {
            Fl::Jump(t, false) => {
                cost += i64::from(BRANCH_BUBBLES);
                (t, Ds::None)
            }
            Fl::Jump(t, true) => {
                let target = match t {
                    Pc::S(a) => Tgt::Static(a & 0xFF_FFFF),
                    Pc::D(v) => {
                        let m = self.b.ins().band_imm_s(v, 0xFF_FFFF);
                        self.b.def_var(self.v_dst, m);
                        Tgt::Dyn
                    }
                };
                (Pc::S(seq), Ds::Slot { left: 2, target })
            }
            Fl::Slots => (
                Pc::S(seq),
                Ds::Slot {
                    left: 2,
                    target: Tgt::None,
                },
            ),
            Fl::Next => {
                if self.key.loop_end.wrapping_sub(addr) < words {
                    // The innermost loop's last instruction (never in a delay slot).
                    self.loop_end(node, now, cost, extra, ms2, l_mask2, l_uncertain2, force);
                    return;
                }
                (Pc::S(seq), Ds::None)
            }
        };
        if let Ds::Slot { left, target } = node.ds {
            if left == 1 {
                ds2 = Ds::None;
                match target {
                    Tgt::None => {}
                    Tgt::Static(t) => {
                        next = Pc::S(t);
                        cost += i64::from(DB_BUBBLES);
                    }
                    Tgt::Dyn => {
                        next = Pc::D(self.b.use_var(self.v_dst));
                        cost += i64::from(DB_BUBBLES);
                    }
                }
            } else {
                ds2 = Ds::Slot {
                    left: left - 1,
                    target,
                };
            }
        }
        let next = match next {
            Pc::S(a) => Pc::S(a & 0xFF_FFFF),
            Pc::D(v) => Pc::D(self.b.ins().band_imm_s(v, 0xFF_FFFF)),
        };
        let mut c = self.b.ins().iadd_imm_s(now, cost);
        if let Some(e) = extra {
            c = self.b.ins().iadd(c, e);
        }
        self.set(CYCLE, c);
        self.finish(addr, next, ds2, ms2, l_mask2, l_uncertain2, force);
    }

    /// Like [`Self::sequence`] for a nested non-delayed `CALL` past `RET_DEPTH`:
    /// chains directly to the callee's region instead of inlining it or exiting to Rust.
    #[allow(clippy::too_many_arguments)]
    fn sequence_no_inline(
        &mut self,
        node: Node,
        now: Value,
        words: u32,
        flow: Fl,
        ms2: u16,
        l_mask2: u16,
        l_uncertain2: u16,
        force: Option<Value>,
    ) {
        let addr = node.addr;
        let Fl::Jump(next, false) = flow else {
            self.sequence(
                node,
                now,
                words,
                flow,
                None,
                ms2,
                l_mask2,
                l_uncertain2,
                force,
            );
            return;
        };
        let next = match next {
            Pc::S(a) => Pc::S(a & 0xFF_FFFF),
            Pc::D(v) => Pc::D(self.b.ins().band_imm_s(v, 0xFF_FFFF)),
        };
        let cost = i64::from(words) + i64::from(BRANCH_BUBBLES);
        let c = self.b.ins().iadd_imm_s(now, cost);
        self.set(CYCLE, c);
        self.finish_inner(
            addr,
            next,
            Ds::None,
            ms2,
            l_mask2,
            l_uncertain2,
            force,
            false,
        );
    }

    /// The loop-end test (`Core::sequential_next`) through `h_loop_end`.
    #[allow(clippy::too_many_arguments)]
    fn loop_end(
        &mut self,
        node: Node,
        now: Value,
        cost: i64,
        extra: Option<Value>,
        ms2: u16,
        l_mask2: u16,
        l_uncertain2: u16,
        force: Option<Value>,
    ) {
        let r = self.loop_test(now);
        let mut c = self.b.ins().iadd_imm_s(now, cost);
        if let Some(e) = extra {
            c = self.b.ins().iadd(c, e);
        }
        let again = self.b.create_block();
        let out = self.b.create_block();
        self.b.ins().brif(r, again, &[], out, &[]);
        self.b.switch_to_block(out);
        self.set(CYCLE, c);
        // `cost` is the instruction's length here.
        let seq = (node.addr + u32::try_from(cost).expect("words")) & 0xFF_FFFF;
        if self.lean {
            // Fast-path outer loop exit (`loop_sp == 0`): chain straight to `GSlot[seq]`
            // without returning to `jit_dispatch`.
            let f_sp = self.fco(LOOP_SP);
            let sp = self.b.ins().load(
                I64,
                f_sp,
                self.p_core,
                i32::try_from(LOOP_SP).expect("offset"),
            );
            let empty = self.b.ins().icmp_imm_s(IntCC::Equal, sp, 0);
            let fast_out = self.b.create_block();
            let slow_out = self.b.create_block();
            self.b.set_cold_block(slow_out);
            self.b.ins().brif(empty, fast_out, &[], slow_out, &[]);
            self.b.switch_to_block(fast_out);
            self.chain_loop_ctx(seq, ms2, l_mask2, l_uncertain2, u32::MAX, 0);
            self.b.switch_to_block(slow_out);
        }
        self.exit(EXIT_AFTER | u64::from(node.addr), Pc::S(seq), Ds::None);
        self.b.switch_to_block(again);
        let short = self.b.ins().icmp_imm_s(IntCC::Equal, r, 2);
        let bub = self.c64(i64::from(super::super::SHORT_LOOP_BUBBLES));
        let z = self.c64(0);
        let bub = self.b.ins().select(short, bub, z);
        let c2 = self.b.ins().iadd(c, bub);
        self.set(CYCLE, c2);
        self.finish(
            node.addr,
            Pc::S(self.key.loop_begin),
            Ds::None,
            ms2,
            l_mask2,
            l_uncertain2,
            force,
        );
    }

    /// Continue at `next` (a node of this region) or leave.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        addr: u32,
        next: Pc,
        ds2: Ds,
        ms2: u16,
        l_mask2: u16,
        l_uncertain2: u16,
        force: Option<Value>,
    ) {
        self.finish_inner(addr, next, ds2, ms2, l_mask2, l_uncertain2, force, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_inner(
        &mut self,
        addr: u32,
        next: Pc,
        ds2: Ds,
        ms2: u16,
        l_mask2: u16,
        l_uncertain2: u16,
        force: Option<Value>,
        allow_inline: bool,
    ) {
        let after = EXIT_AFTER | u64::from(addr);
        let force = match (force, self.hook_force) {
            (Some(a), Some(b)) => Some(self.b.ins().bor(a, b)),
            (a, b) => a.or(b),
        };
        if let Some(f) = force {
            let leave = self.b.create_block();
            let stay = self.b.create_block();
            self.b.set_cold_block(leave);
            self.b.ins().brif(f, leave, &[], stay, &[]);
            self.b.switch_to_block(leave);
            self.exit(after, next, ds2);
            self.b.switch_to_block(stay);
        }
        let Pc::S(t) = next else {
            if ds2 == Ds::None && l_uncertain2 == 0 {
                self.chain(after, next, Tag::S(pack_tag(ms2, l_mask2)), Some(addr));
            } else {
                self.exit(after, next, ds2);
            }
            return;
        };
        let blk = if allow_inline {
            self.goto(t, ms2, l_mask2, l_uncertain2, ds2)
        } else {
            None
        };
        let Some(blk) = blk else {
            if ds2 == Ds::None && l_uncertain2 == 0 {
                self.chain(after, next, Tag::S(pack_tag(ms2, l_mask2)), Some(addr));
            } else {
                self.exit(after, next, ds2);
            }
            return;
        };
        if t <= addr && addr - t < POLL_SPAN && ds2 == Ds::None {
            if self.lean && self.core.is_pure_mem_poll(t, addr) {
                let lim = self.b.use_var(self.v_lim);
                let bounded = self.b.ins().icmp_imm_s(IntCC::NotEqual, lim, -1);
                let skip = self.b.create_block();
                let cont = self.b.create_block();
                self.b.set_cold_block(cont);
                self.b.ins().brif(bounded, skip, &[], cont, &[]);
                self.b.switch_to_block(skip);
                self.set(CYCLE, lim);
                self.exit(3u64 << 32, Pc::S(t), Ds::None);
                self.b.switch_to_block(cont);
                self.b.ins().jump(blk, &[]);
                return;
            }
            // The polling check: a loop head known not to poll only clears the watch;
            // anything else is left to the interpreter's check.
            let poll = self.b.ins().load(
                self.ptr,
                fx(),
                self.p_ctx,
                i32::try_from(offset_of!(Ctx, poll)).expect("offset"),
            );
            let p = self
                .b
                .ins()
                .uload8(I32, trusted(), poll, i32::try_from(t).expect("o"));
            let no = self.b.ins().icmp_imm_s(IntCC::Equal, p, i64::from(POLL_NO));
            let cont = self.b.create_block();
            let leave = self.b.create_block();
            self.b.set_cold_block(leave);
            self.b.ins().brif(no, cont, &[], leave, &[]);
            self.b.switch_to_block(leave);
            self.exit(after, next, ds2);
            self.b.switch_to_block(cont);
            let w = self.c32(i64::from(NO_WATCH));
            let fl = self.fco(WATCH);
            self.b
                .ins()
                .store(fl, w, self.p_core, i32::try_from(WATCH).expect("o"));
        }
        self.b.ins().jump(blk, &[]);
    }

    /// The effects of a non-control instruction (`Core::execute`). Returns the
    /// effective MSTAT afterwards and the "code discarded" flag of a PM store.
    #[allow(clippy::too_many_lines)]
    fn exec(
        &mut self,
        ms: u16,
        instr: Instr,
        now: Value,
        acc: &mut Vec<Access>,
    ) -> (u16, Option<Value>) {
        let mut force = None;
        let mut ms2 = ms;
        if on_bus(&instr) {
            return (ms2, Some(self.bus_access(ms, instr, now)));
        }
        match instr {
            Instr::Nop | Instr::Undefined(_) => {}
            Instr::DualRead {
                compute,
                dm_dst,
                pm_dst,
                dm,
                pm,
            } => {
                let a = self.dag_m(ms, dm, true);
                let dv = self.dm_read(a, acc);
                let a = self.dag_m(ms, pm, true);
                let pv = self.pm_read(a, acc);
                if let Some(c) = compute {
                    self.compute(ms, c);
                }
                self.set_dreg(ms, dm_dst, dv);
                self.set_dreg(ms, pm_dst + 4, pv);
            }
            Instr::DirectDm { reg, addr, write } => {
                let a = Addr::S(u32::from(addr));
                if write {
                    let v = self.read_reg(ms, reg);
                    force = self.dm_write(a, v, acc);
                } else {
                    let v = self.dm_read(a, acc);
                    self.write_reg(ms, reg, v, now);
                }
            }
            Instr::ComputeDm {
                compute,
                dreg,
                write,
                dag,
            } => {
                let a = self.dag_m(ms, dag, true);
                if write {
                    let v = self.dreg(ms, dreg);
                    if let Some(c) = compute {
                        self.compute(ms, c);
                    }
                    force = self.dm_write(a, v, acc);
                } else {
                    let v = self.dm_read(a, acc);
                    if let Some(c) = compute {
                        self.compute(ms, c);
                    }
                    self.set_dreg(ms, dreg, v);
                }
            }
            Instr::LoadImm { reg, value } => {
                let v = self.c32(i64::from(value));
                self.write_reg(ms, reg, v, now);
            }
            Instr::ComputeMove { compute, dst, src } => {
                let v = self.dreg(ms, src);
                if let Some(c) = compute {
                    self.compute(ms, c);
                }
                self.set_dreg(ms, dst, v);
            }
            Instr::AluStatus(c) => self.compute_status(ms, c),
            Instr::CondCompute { compute, cond } => {
                if cond.is_always() {
                    self.compute(ms, compute);
                } else {
                    let c = self.cond(cond);
                    let then = self.b.create_block();
                    let join = self.b.create_block();
                    self.b.ins().brif(c, then, &[], join, &[]);
                    self.b.switch_to_block(then);
                    self.compute(ms, compute);
                    self.b.ins().jump(join, &[]);
                    self.b.switch_to_block(join);
                }
            }
            Instr::ShiftDm {
                shift,
                dreg,
                write,
                dag,
            } => {
                let a = self.dag_m(ms, dag, true);
                if write {
                    let v = self.dreg(ms, dreg);
                    self.shift_op(ms, shift, None);
                    force = self.dm_write(a, v, acc);
                } else {
                    let v = self.dm_read(a, acc);
                    self.shift_op(ms, shift, None);
                    self.set_dreg(ms, dreg, v);
                }
            }
            Instr::ShiftMove { shift, dst, src } => {
                let v = self.dreg(ms, src);
                self.shift_op(ms, shift, None);
                self.set_dreg(ms, dst, v);
            }
            Instr::ShiftImm { shift, exp } => self.shift_op(ms, shift, Some(exp)),
            Instr::CondShift { shift, cond } => {
                if cond.is_always() {
                    self.shift_op(ms, shift, None);
                } else {
                    let c = self.cond(cond);
                    let then = self.b.create_block();
                    let join = self.b.create_block();
                    self.b.ins().brif(c, then, &[], join, &[]);
                    self.b.switch_to_block(then);
                    self.shift_op(ms, shift, None);
                    self.b.ins().jump(join, &[]);
                    self.b.switch_to_block(join);
                }
            }
            Instr::Move { dst, src } => {
                let v = self.read_reg(ms, src);
                self.write_reg(ms, dst, v, now);
            }
            Instr::Mode(t) => {
                for (&bit, &on) in MODE_BITS.iter().zip(&t) {
                    if let Some(on) = on {
                        let m = self.get(MSTAT);
                        let m = if on {
                            self.b.ins().bor_imm_s(m, i64::from(bit))
                        } else {
                            self.b.ins().band_imm_s(m, !i64::from(bit) & 0xFFFF)
                        };
                        self.set(MSTAT, m);
                        ms2 = if on { ms2 | bit } else { ms2 & !bit };
                    }
                }
                let e = self.c32(i64::from(ms2));
                self.set(eff_off(EffReg::Mstat), e);
            }
            Instr::Modify { dag } => {
                let m = self.mreg(ms, dag.m);
                self.modify(ms, usize::from(dag.i), m, None);
            }
            Instr::ModifyImm { i, imm } => {
                let m = self.c32(i64::from(imm));
                self.modify(ms, usize::from(i), m, Some(imm >= 0));
            }
            Instr::StoreDm16 { dag, value } => {
                let a = self.dag_m(ms, dag, true);
                let v = self.c32(i64::from(value));
                force = self.dm_write(a, v, acc);
            }
            Instr::StorePm24 { dag, value } => {
                let a = self.dag_m(ms, dag, true);
                let v = self.c32(i64::from(value));
                force = self.pm_write24(a, v, acc);
            }
            Instr::Divq { xop } => {
                let x = self.div_x(ms, xop);
                let af = self.get(Self::dfield(ms, offset_of!(DataRegs, af)));
                let ay0 = self.dreg(ms, 4);
                let astat = self.get(eff_off(EffReg::Astat));
                let aq = self.b.ins().band_imm_s(astat, i64::from(Astat::AQ));
                let aq = self.b.ins().icmp_imm_s(IntCC::NotEqual, aq, 0);
                let sum = self.b.ins().iadd(af, x);
                let dif = self.b.ins().isub(af, x);
                let r = self.b.ins().select(aq, sum, dif);
                let r = self.mask16(r);
                let t = self.b.ins().bxor(x, r);
                let t = self.b.ins().ushr_imm_s(t, 15);
                let nq = self.b.ins().bxor_imm_s(t, 1);
                self.div_result(ms, r, ay0, nq, t, astat);
            }
            Instr::Divs { xop, yop } => {
                let x = self.div_x(ms, xop);
                let y = match yop & 3 {
                    0 => self.dreg(ms, 4),
                    1 => self.dreg(ms, 5),
                    2 => self.get(Self::dfield(ms, offset_of!(DataRegs, af))),
                    _ => self.c32(0),
                };
                let ay0 = self.dreg(ms, 4);
                let astat = self.get(eff_off(EffReg::Astat));
                let t = self.b.ins().bxor(y, x);
                let aq = self.b.ins().ushr_imm_s(t, 15);
                self.div_result(ms, y, ay0, aq, aq, astat);
            }
            Instr::Sat { sr } => {
                let off = if sr { Self::sr(ms) } else { Self::mr(ms) };
                let a = self.get(off);
                let ov = self.overflows(a);
                let neg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, a, 0);
                let lo = self.c64(-0x8000_0000);
                let hi = self.c64(0x7FFF_FFFF);
                let s = self.b.ins().select(neg, lo, hi);
                let r = self.b.ins().select(ov, s, a);
                self.set(off, r);
            }
            Instr::DmImmOffset {
                dreg,
                i,
                imm,
                update,
                write,
            } => {
                let m = self.c32(i64::from(imm));
                let a = self.dag_addr(ms, usize::from(i), m, Some(imm >= 0), update);
                if write {
                    let v = self.dreg(ms, dreg);
                    force = self.dm_write(a, v, acc);
                } else {
                    let v = self.dm_read(a, acc);
                    self.set_dreg(ms, dreg, v);
                }
            }
            Instr::RegMem {
                reg,
                dag,
                pm,
                update,
                write,
            } => {
                let a = self.dag_m(ms, dag, update);
                match (write, pm) {
                    (true, false) => {
                        let v = self.read_reg(ms, reg);
                        force = self.dm_write(a, v, acc);
                    }
                    (true, true) => {
                        let v = self.read_reg(ms, reg);
                        force = self.pm_write(a, v, acc);
                    }
                    (false, false) => {
                        let v = self.dm_read(a, acc);
                        self.write_reg(ms, reg, v, now);
                    }
                    (false, true) => {
                        let v = self.pm_read(a, acc);
                        self.write_reg(ms, reg, v, now);
                    }
                }
            }
            Instr::DagStore { reg, dag, update } => {
                let v = self.read_reg(ms, reg);
                let iv = self.get(Self::dag_reg(ms, 0, usize::from(dag.i)));
                let a = self.dag_m(ms, dag, update);
                force = self.dm_write(a, v, acc);
                self.write_reg(ms, reg, iv, now);
            }
            Instr::SysReg { dreg, addr, write } => {
                let n = usize::from(addr);
                if write {
                    let v = self.dreg(ms, dreg);
                    self.set(Self::dag_reg(ms, 3, n), v);
                    if !self.lean {
                        let ready = self.b.ins().iadd_imm_s(now, super::super::INTERLOCK as i64);
                        self.set(ready_i(n), ready);
                        self.set(READY_MAX, ready);
                    }
                } else {
                    let v = if addr < 8 {
                        self.get(Self::dag_reg(ms, 3, n))
                    } else {
                        self.ld16(offset_of!(Core, cactl))
                    };
                    self.set_dreg(ms, dreg, v);
                }
            }
            _ => unreachable!("not compilable: {instr:?}"),
        }
        (ms2, force)
    }

    /// An I/O or system-register access through `h_bus` (the interpreter's code and
    /// bus path; the stall cycles it reports go into `bus_extra`). Returns the "leave
    /// after it" flag.
    fn bus_access(&mut self, ms: u16, instr: Instr, now: Value) -> Value {
        if let Instr::Io { dreg, write, .. } = instr {
            // `Core::fast_bus_access` for `Instr::Io` only touches `dreg` (and `lim`/IRQs).
            // Flush/reload only `dreg`'s slot if it is held in a deferred SSA variable.
            let slot = Self::dreg_slot(ms, dreg);
            let (_, ty) = self.vars[&slot];
            if write || ty == SlotTy::I64 {
                self.store_slot(slot);
            }
            let f = self.b.ins().load(
                self.ptr,
                fx(),
                self.p_ctx,
                i32::try_from(offset_of!(Ctx, bus)).expect("offset"),
            );
            let core = self.p_core;
            let ctx = self.p_ctx;
            let pc = self.c32(i64::from(self.cur_addr));
            let call = self
                .b
                .ins()
                .call_indirect(self.sigs.bus, f, &[core, ctx, pc, now]);
            let r = self.b.inst_results(call)[0];
            if !write {
                self.reload_slot(slot);
            }
            let l = self.b.ins().load(
                I64,
                fx(),
                self.p_ctx,
                i32::try_from(offset_of!(Ctx, lim)).expect("offset"),
            );
            self.b.def_var(self.v_lim, l);
            let stall = self.b.ins().band_imm_s(r, i64::from(!BUS_LEAVE));
            self.bus_extra = Some(self.b.ins().uextend(I64, stall));
            return self.b.ins().ushr_imm_s(r, 31);
        }
        // System-register bus access: flush and reload all deferred slots.
        self.store_deferred();
        let f = self.b.ins().load(
            self.ptr,
            fx(),
            self.p_ctx,
            i32::try_from(offset_of!(Ctx, bus)).expect("offset"),
        );
        let core = self.p_core;
        let ctx = self.p_ctx;
        let pc = self.c32(i64::from(self.cur_addr));
        let call = self
            .b
            .ins()
            .call_indirect(self.sigs.bus, f, &[core, ctx, pc, now]);
        let r = self.b.inst_results(call)[0];
        self.reload_deferred();
        let stall = self.b.ins().band_imm_s(r, i64::from(!BUS_LEAVE));
        self.bus_extra = Some(self.b.ins().uextend(I64, stall));
        self.b.ins().ushr_imm_s(r, 31)
    }

    fn div_x(&mut self, ms: u16, xop: u8) -> Value {
        match xop & 7 {
            0 => self.dreg(ms, 0),
            1 => self.dreg(ms, 1),
            k => self.xop_common(ms, k),
        }
    }

    /// `shift_in` and `Core::div_result`: AF = R << 1 | AY0 >> 15, AY0 = AY0 << 1 | q,
    /// AQ = `aq` (q and aq as I32 0/1).
    fn div_result(&mut self, ms: u16, r: Value, ay0: Value, q: Value, aq: Value, astat: Value) {
        let t = self.b.ins().ishl_imm_s(r, 1);
        let top = self.b.ins().ushr_imm_s(ay0, 15);
        let af = self.b.ins().bor(t, top);
        let af = self.mask16(af);
        let t = self.b.ins().ishl_imm_s(ay0, 1);
        let y = self.b.ins().bor(t, q);
        let y = self.mask16(y);
        self.set(Self::dfield(ms, offset_of!(DataRegs, af)), af);
        self.set(Self::dfield(ms, offset_of!(DataRegs, ay0)), y);
        let on = self.b.ins().icmp_imm_s(IntCC::NotEqual, aq, 0);
        let st = self.with_flag(astat, Astat::AQ, on);
        self.set_astat(st);
    }
}

/// Bits of MSTAT controlled by ENA/DIS, in `Instr::Mode` order (as in `exec.rs`).
const MODE_BITS: [u16; 7] = [
    Mstat::TIMER,
    Mstat::M_MODE,
    Mstat::AR_SAT,
    Mstat::AV_LATCH,
    Mstat::BIT_REV,
    Mstat::SEC_REG,
    Mstat::SEC_DAG,
];
