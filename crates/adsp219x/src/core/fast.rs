//! Fast execution: the same instruction semantics as [`Core::step`], without the
//! cycle-by-cycle pipeline model.
//!
//! [`Core::run_fast`] executes whole instructions back to back. Every instruction's
//! effect on registers and memory is computed by the same code as in the exact model
//! (effect latencies included, measured in the cycles charged below), but nothing outside
//! the core is clocked per cycle: the bus sees only the accesses themselves (preceded by
//! [`Bus::fast_at`] with the instruction's cycle) and reports interrupt requests and
//! the next cycle it needs control back after each one ([`Bus::fast_sync`]). It also
//! tells the bus which interrupt requests it could recognise ([`Bus::fast_mask`]), at
//! the start of each run and whenever `IMASK` or `ICNTL.GIE` take a new value, so a bus
//! need not stop the core for requests it would only latch.
//!
//! Each instruction is charged an approximate cost instead of the exact cycle count:
//!
//! | Event | Cycles |
//! |---|---|
//! | Instruction | 1 (2 for two-word instructions) |
//! | Taken immediate branch, RTS, RTI | + 4 |
//! | Taken delayed branch | + 2 after its slots |
//! | Not-taken conditional RTI | + 1 |
//! | Interrupt entry | + 5 (recognition and refill) |
//! | Short loop, first loop-back | + 4 |
//! | External-memory waits | as reported by the bus |
//! | DAG/page register use interlock | until the register is ready |
//! | Memory-block and instruction-fetch conflicts | as in the exact model |
//!
//! Interrupts are recognised at instruction boundaries
//! outside delayed-branch slots and outside the first instruction of a service routine.
//!
//! Loops that only poll memory are skipped: when a short backward transfer reaches a
//! loop head whose body has no side effects, and a whole pass left the core state and
//! internal memory as they were, every further pass would repeat it until something
//! outside the core acts; the run then ends at its limit.

use super::effects::EffReg;
use super::exec::Flow;
use super::regs::{DagRegs, DataRegs};
use super::{
    Access, BRANCH_BUBBLES, Bus, Core, DB_BUBBLES, ExtRead, IDLE_WAKE_BUBBLES, INTERNAL_WORDS,
    LoopEntry, icntl,
};
use crate::decode::{Instr, Reg, XOperand, YOperand};

/// Why [`Core::run_fast`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastExit {
    /// The cycle counter reached the limit (or the bus lowered it).
    Limit,
    /// The core executed IDLE and waits for an interrupt.
    Idle,
    /// A polling loop was found that will spin until something outside the core acts;
    /// the cycle counter was moved to the limit.
    Polling,
}

/// Longest backward transfer considered a polling loop (instructions).
const POLL_SPAN: u32 = 16;

/// Per-address classification of polling-loop heads.
const POLL_UNKNOWN: u8 = 0;
pub(super) const POLL_NO: u8 = 1;
const POLL_YES: u8 = 2;
/// [`FastState::watch_head`] when no pass is watched.
pub(super) const NO_WATCH: u32 = u32::MAX;

/// What [`Core::jit_dispatch`] did.
#[cfg_attr(not(feature = "jit"), allow(dead_code))]
pub(super) enum JitRun {
    /// Nothing: interpret the next instruction.
    No,
    /// Ran compiled code; nothing left to do.
    Done,
    /// Ran compiled code, then made the loop's checks up to the dispatch (limit,
    /// effects, interrupts) at the current cycle: interpret the next instruction.
    Interpret,
    /// Ran compiled code, which ended the run.
    Exit(FastExit),
}

/// Fast-execution state kept in the core (not part of the architectural state).
#[derive(Debug, Clone)]
pub(super) struct FastState {
    /// Polling-loop classification of each loop head, keyed by address.
    pub(super) poll: Box<[u8]>,
    /// The loop head of the pass being watched ([`NO_WATCH`] if none); compiled code
    /// clears it directly.
    pub(super) watch_head: u32,
    /// The state at the start of the watched pass (meaningful while `watch_head` is set).
    watch_snap: Option<PollSnap>,
    /// The recognisable-interrupt mask last reported to the bus ([`Bus::fast_mask`]).
    mask_seen: u16,
}

impl Default for FastState {
    fn default() -> Self {
        Self {
            poll: vec![POLL_UNKNOWN; INTERNAL_WORDS].into_boxed_slice(),
            watch_head: NO_WATCH,
            watch_snap: None,
            mask_seen: u16::MAX,
        }
    }
}

impl FastState {
    /// Forgets the classification of the loop heads whose body covers `addr`.
    pub(super) fn invalidate(&mut self, addr: usize) {
        let lo = addr.saturating_sub(POLL_SPAN as usize);
        for p in &mut self.poll[lo..=addr] {
            *p = POLL_UNKNOWN;
        }
    }
}

/// Everything a polling pass could change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PollSnap {
    d: [DataRegs; 2],
    dag: [DagRegs; 2],
    sys: [u16; 13],
    eff: [u16; 7],
    loops: (usize, Option<LoopEntry>),
    stacks: (usize, usize),
    writes: u64,
}

/// The bus as seen by fast execution: forwards everything, noting the accesses.
pub(super) struct Tap<'a, B> {
    bus: &'a mut B,
    pub(super) cycle: u64,
    touched: bool,
}

impl<B: Bus> Tap<'_, B> {
    #[inline]
    fn touch(&mut self) {
        if !self.touched {
            self.touched = true;
            self.bus.fast_at(self.cycle);
        }
    }
}

impl<B: Bus> Bus for Tap<'_, B> {
    fn ext_read(&mut self, addr: u32, access: Access) -> ExtRead {
        self.touch();
        self.bus.ext_read(addr, access)
    }

    fn ext_write(&mut self, addr: u32, value: u32, access: Access) -> u32 {
        self.touch();
        self.bus.ext_write(addr, value, access)
    }

    fn io_read(&mut self, page: u8, addr: u16) -> u16 {
        self.touch();
        self.bus.io_read(page, addr)
    }

    fn io_write(&mut self, page: u8, addr: u16, value: u16) {
        self.touch();
        self.bus.io_write(page, addr, value);
    }

    fn sysreg_read(&mut self, addr: u8) -> u16 {
        self.touch();
        self.bus.sysreg_read(addr)
    }

    fn sysreg_write(&mut self, addr: u8, value: u16) {
        self.touch();
        self.bus.sysreg_write(addr, value);
    }

    fn pf_inputs(&mut self) -> u16 {
        self.touch();
        self.bus.pf_inputs()
    }

    fn rmode(&mut self) -> bool {
        self.bus.rmode()
    }
}

/// Whether an instruction may sit in a polling loop: no stores, no I/O, no stack, loop
/// or mode changes. (Register writes and DAG updates are allowed; the state comparison
/// after a pass catches any that change something.)
fn pollable(i: &Instr) -> bool {
    match *i {
        Instr::Nop
        | Instr::DualRead { .. }
        | Instr::ComputeMove { .. }
        | Instr::AluStatus(_)
        | Instr::CondCompute { .. }
        | Instr::ShiftMove { .. }
        | Instr::ShiftImm { .. }
        | Instr::CondShift { .. }
        | Instr::Modify { .. }
        | Instr::ModifyImm { .. }
        | Instr::Sat { .. }
        | Instr::Divq { .. }
        | Instr::Divs { .. } => true,
        Instr::DirectDm { reg, write, .. } | Instr::RegMem { reg, write, .. } => {
            !write && reg.group != 3
        }
        Instr::ComputeDm { write, .. }
        | Instr::ShiftDm { write, .. }
        | Instr::DmImmOffset { write, .. } => !write,
        Instr::LoadImm { reg, .. } | Instr::Move { dst: reg, .. } => {
            reg.group == 0 || (reg.group != 3 && reg.code < 12)
        }
        Instr::BranchRel { call, .. }
        | Instr::BranchInd { call, .. }
        | Instr::LongBranch { call, .. } => !call,
        Instr::Return { rti, .. } => !rti,
        _ => false,
    }
}

/// Whether `instr` reads or writes IRPTL.
fn touches_irptl(instr: &Instr) -> bool {
    let irptl = |r: Reg| r.group & 3 == 1 && r.code == 13;
    match *instr {
        Instr::IntCtl { .. } => true,
        Instr::Move { dst, src } => irptl(dst) || irptl(src),
        Instr::LoadImm { reg, .. }
        | Instr::DirectDm { reg, .. }
        | Instr::RegMem { reg, .. }
        | Instr::DagStore { reg, .. } => irptl(reg),
        _ => false,
    }
}

impl Core {
    /// The IRPTL bits that would be recognised if latched now, nesting aside (see
    /// [`Self::irq_candidate`]): what [`Bus::fast_mask`] reports.
    pub(super) fn irq_mask(&self) -> u16 {
        let ok = self.eff.get(EffReg::Imask) | 0b11;
        if self.eff.get(EffReg::Icntl) & icntl::GIE == 0 {
            ok & 1
        } else {
            ok
        }
    }

    /// Whether the mask changed since it was last reported.
    pub(super) fn mask_changed(&self) -> bool {
        self.irq_mask() != self.fast.mask_seen
    }

    /// Reports a changed mask to the bus at the boundary at cycle `now`.
    pub(super) fn report_mask<B: Bus>(&mut self, tap: &mut Tap<'_, B>, now: u64, lim: &mut u64) {
        let mask = self.irq_mask();
        self.fast.mask_seen = mask;
        let (bits, l) = tap.bus.fast_mask(now, mask);
        self.raise_irq(bits);
        *lim = (*lim).min(l);
        self.fast.watch_head = NO_WATCH;
    }

    /// Latches interrupt requests (IRPTL bits 4–15) from outside the core, as a
    /// [`Bus::tick`] would.
    pub fn raise_irq(&mut self, bits: u16) {
        self.latch(super::IrqLines {
            raise: bits,
            clear: 0,
        });
    }

    /// Moves the cycle counter forward to `cycle` without executing anything (time
    /// spent in IDLE or in a skipped polling loop). Pending register effects due by
    /// then take effect.
    pub fn idle_until(&mut self, cycle: u64) {
        if cycle > self.cycle {
            self.stats.idle += cycle - self.cycle;
            self.cycle = cycle;
            self.eff.tick(cycle);
        }
    }

    /// Whether an interrupt request is waiting that the core would service now.
    #[must_use]
    pub fn irq_ready(&self) -> bool {
        self.irq_candidate().is_some()
    }

    fn poll_matches(&self, s: &PollSnap) -> bool {
        self.mem_writes == s.writes
            && self.d == s.d
            && self.dag == s.dag
            && self.px == s.sys[0]
            && self.dmpg1 == s.sys[1]
            && self.dmpg2 == s.sys[2]
            && self.iopg == s.sys[3]
            && self.ijpg == s.sys[4]
            && self.astat == s.sys[5]
            && self.mstat == s.sys[6]
            && self.ccode == s.sys[7]
            && self.cntr == s.sys[8]
            && self.icntl == s.sys[9]
            && self.imask == s.sys[10]
            && self.irptl == s.sys[11]
            && self.in_service == s.sys[12]
            && self.eff.current() == s.eff
            && self.loop_sp == s.loops.0
            && self.loop_sp.checked_sub(1).map(|k| self.loops[k]) == s.loops.1
            && (self.pc_sp, self.sts_sp) == s.stacks
    }

    fn poll_snap(&self) -> Option<PollSnap> {
        if !self.eff.is_empty() || self.ds_left != 0 {
            return None;
        }
        Some(PollSnap {
            d: self.d,
            dag: self.dag,
            sys: [
                self.px,
                self.dmpg1,
                self.dmpg2,
                self.iopg,
                self.ijpg,
                self.astat,
                self.mstat,
                self.ccode,
                self.cntr,
                self.icntl,
                self.imask,
                self.irptl,
                self.in_service,
            ],
            eff: self.eff.current(),
            loops: (
                self.loop_sp,
                self.loop_sp.checked_sub(1).map(|k| self.loops[k]),
            ),
            stacks: (self.pc_sp, self.sts_sp),
            writes: self.mem_writes,
        })
    }

    /// Classifies the loop from `head` to `tail` (inclusive) as pollable or not.
    fn classify_poll(&mut self, head: u32, tail: u32) -> bool {
        let h = head as usize;
        match self.fast.poll[h] {
            POLL_YES => true,
            POLL_NO => false,
            _ => {
                let ok = (head..=tail).all(|a| pollable(&self.instr_at(a as usize)));
                self.fast.poll[h] = if ok { POLL_YES } else { POLL_NO };
                ok
            }
        }
    }

    /// Whether `head..=tail` is a stateless memory-polling loop whose body writes every
    /// register and status flag it reads on every pass, reads only constant internal DM
    /// addresses, has no side effects or hooks, and branches back to `head` at `tail`.
    /// When the backward jump at `tail` is taken, every subsequent iteration is guaranteed
    /// to repeat identically until an external event (interrupt/deadline) arrives.
    pub(super) fn is_pure_mem_poll(&mut self, head: u32, tail: u32) -> bool {
        if head > tail || tail - head >= POLL_SPAN || (tail as usize) >= INTERNAL_WORDS {
            return false;
        }
        let mut written_dreg = 0u16;
        let mut written_astat = false;
        let mut a = head;
        while a <= tail {
            if self.hooks.has(a) {
                return false;
            }
            let instr = self.instr_at(a as usize);
            if instr.words() != 1 {
                return false;
            }
            match instr {
                Instr::Nop => {}
                Instr::DirectDm {
                    reg, write: false, ..
                } if reg.group == 0 => {
                    written_dreg |= 1u16 << (reg.code & 15);
                }
                Instr::AluStatus(c) => {
                    if c.is_mac() || matches!(c.amf, 0x12 | 0x16 | 0x19 | 0x1A) {
                        return false;
                    }
                    let x_ok = match c.x {
                        XOperand::Reg(r) => written_dreg & (1u16 << (r & 15)) != 0,
                        XOperand::Xop(k) => match k & 7 {
                            0 => written_dreg & (1u16 << 0) != 0,  // AX0
                            1 => written_dreg & (1u16 << 1) != 0,  // AX1
                            2 => written_dreg & (1u16 << 10) != 0, // AR
                            _ => false,
                        },
                    };
                    let y_ok = match c.y {
                        YOperand::Zero | YOperand::Const(_) => true,
                        YOperand::Reg(r) => written_dreg & (1u16 << (r & 15)) != 0,
                        YOperand::Yop(k) => match k & 3 {
                            0 => written_dreg & (1u16 << 4) != 0, // AY0
                            1 => written_dreg & (1u16 << 5) != 0, // AY1
                            _ => false,
                        },
                        YOperand::Square => false,
                    };
                    if !x_ok || !y_ok {
                        return false;
                    }
                    written_astat = true;
                }
                Instr::Return {
                    rti: false,
                    delayed: false,
                    single_step: false,
                    cond,
                } if a < tail && written_astat && (cond.0 & 0xF) <= 9 => {}
                Instr::BranchRel {
                    call: false,
                    delayed: false,
                    offset,
                    cond,
                } => {
                    let tgt = a.wrapping_add_signed(offset) & 0xFF_FFFF;
                    if a < tail {
                        if (head..=tail).contains(&tgt) || !written_astat || (cond.0 & 0xF) > 9 {
                            return false;
                        }
                    } else if tgt != head
                        || (!cond.is_always() && (!written_astat || (cond.0 & 0xF) > 9))
                    {
                        return false;
                    }
                }
                _ => return false,
            }
            a += 1;
        }
        true
    }

    /// Executes instructions until the cycle counter reaches `limit` (or a lower limit
    /// the bus sets through [`Bus::fast_sync`]), the core enters IDLE, or a polling loop
    /// is skipped. See the module documentation for the timing model.
    ///
    /// Interrupt requests latched with [`Self::raise_irq`] or returned by the bus are
    /// serviced at the next instruction boundary that allows it.
    ///
    /// When the run reaches its limit (directly, through a skipped polling loop or in
    /// IDLE), the bus may move the limit on in place ([`Bus::fast_deadline`]) instead of
    /// ending the run.
    pub fn run_fast<B: Bus>(&mut self, bus: &mut B, limit: u64) -> FastExit {
        let mut lim = limit;
        let mask = self.irq_mask();
        if mask != self.fast.mask_seen {
            self.fast.mask_seen = mask;
            let (bits, l) = bus.fast_mask(self.cycle, mask);
            self.raise_irq(bits);
            lim = lim.min(l);
        }
        loop {
            let exit = self.run_fast_pass(bus, lim);
            if exit == FastExit::Idle {
                if self.irq_ready() {
                    // The wake-up happens at the start of the next pass.
                    continue;
                }
                self.idle_until(lim);
                if self.mask_changed() {
                    // IDLE ended by the limit with a new mask: the bus catches up to
                    // the limit with it first (a request it may now latch wakes the
                    // core at the next pass).
                    let mask = self.irq_mask();
                    self.fast.mask_seen = mask;
                    let (bits, _) = bus.fast_mask(self.cycle, mask);
                    self.raise_irq(bits);
                }
            }
            match bus.fast_deadline_core(self) {
                Some((bits, l)) => {
                    if bits != 0 {
                        self.raise_irq(bits);
                    }
                    lim = l.max(self.cycle + 1);
                }
                None => return exit,
            }
        }
    }

    #[allow(clippy::too_many_lines)] // one loop: the per-instruction path stays together
    fn run_fast_pass<B: Bus>(&mut self, bus: &mut B, limit: u64) -> FastExit {
        let mut tap = Tap {
            bus,
            cycle: self.cycle,
            touched: false,
        };
        let mut lim = limit;
        // Pending pipeline work of the exact model becomes plain cycles.
        let pending = u64::from(self.stall) + u64::from(self.bubbles);
        self.stall = 0;
        self.bubbles = 0;
        self.cycle += pending;
        if self.idle {
            let Some(n) = self.irq_candidate() else {
                return FastExit::Idle;
            };
            // The wake-up: recognition, then the first instruction of the service
            // routine is fetched and decoded.
            self.idle = false;
            let ret = self.pc;
            tap.cycle = self.cycle;
            self.enter_interrupt(n, ret, &mut tap);
            self.bubbles = 0;
            self.cycle += 1 + u64::from(IDLE_WAKE_BUBBLES);
            self.irq_ok_at = self.cycle + 1;
            self.fast.watch_head = NO_WATCH;
        }
        while self.cycle < lim {
            let now = self.cycle;
            self.eff.tick(now);
            if self.mask_changed() {
                // A delayed IMASK/ICNTL write took effect.
                self.report_mask(&mut tap, now, &mut lim);
                if self.cycle >= lim {
                    break;
                }
            }
            // Interrupts: not inside delayed-branch slots, nor before the first
            // instruction of a service routine has executed.
            if self.irptl != 0
                && self.ds_left == 0
                && now >= self.irq_ok_at
                && let Some(n) = self.irq_candidate()
            {
                let ret = self.pc;
                tap.cycle = now;
                self.enter_interrupt(n, ret, &mut tap);
                self.bubbles = 0;
                self.cycle = now + 1 + u64::from(BRANCH_BUBBLES);
                self.irq_ok_at = self.cycle + 1;
                self.fast.watch_head = NO_WATCH;
                continue;
            }
            // Compiled code, where it applies (it stops wherever the interpreter has to
            // take over, with the same state the interpreter would have reached).
            let now = match self.jit_dispatch(&mut tap, &mut lim) {
                JitRun::No => now,
                JitRun::Done => continue,
                JitRun::Interpret => self.cycle,
                JitRun::Exit(e) => return e,
            };
            if let Some(e) = self.fast_step(&mut tap, now, &mut lim) {
                return e;
            }
        }
        FastExit::Limit
    }

    /// One instruction of [`Self::run_fast`] at the current PC, starting at cycle `now`
    /// (interrupts and compiled code already considered): an interlock stall, an
    /// external fetch, or an internal instruction with its sequencing, bus sync and
    /// polling check. `Some` ends the run.
    #[allow(clippy::too_many_lines)] // the per-instruction path stays together
    #[inline]
    pub(super) fn fast_step<B: Bus>(
        &mut self,
        tap: &mut Tap<'_, B>,
        now: u64,
        lim: &mut u64,
    ) -> Option<FastExit> {
        let pc = self.pc;
        let instr = if (pc as usize) < INTERNAL_WORDS {
            self.instr_at(pc as usize)
        } else {
            // External fetch: one instruction through the exact path.
            tap.cycle = now;
            let mut irq = None;
            let _ = self.exec_cycle(tap, now, &mut irq);
            self.cycle = now + 1 + u64::from(self.stall) + u64::from(self.bubbles);
            self.stall = 0;
            self.bubbles = 0;
            if self.mask_changed() {
                self.report_mask(tap, now, lim);
            }
            if tap.touched {
                tap.touched = false;
                let (bits, l) = tap.bus.fast_sync();
                self.raise_irq(bits);
                *lim = (*lim).min(l);
            }
            return None;
        };
        // DAG and page register load → use interlock, as in the exact model.
        if self.ready_max > now {
            let ready = self.interlock_ready(&instr);
            if ready > now {
                self.stats.interlock_stalls += ready - now;
                self.cycle = ready;
                return None;
            }
        }
        let in_slot = self.ds_left > 0;
        let words = instr.words();
        self.acc_n = 0;
        self.stats.instructions += 1;
        tap.cycle = now;
        let instr = match self.run_hook(pc) {
            super::HookAction::Continue => instr,
            super::HookAction::Skip => Instr::Nop,
            super::HookAction::Jump {
                pc: target,
                cycles,
            } => {
                self.pc = target & 0xFF_FFFF;
                self.cycle = now + cycles.max(1);
                self.irq_ok_at = self.cycle;
                self.fast.watch_head = NO_WATCH;
                return None;
            }
        };
        self.fast_finish(tap, now, lim, pc, instr, in_slot, words)
    }

    /// The rest of [`Self::fast_step`] once the hook at `pc` (if any) has run: `instr`
    /// is what executes (a NOP if the hook skipped it), `in_slot` and `words` are as
    /// before the hook.
    // Inlined into `fast_step` as the body it was split from.
    #[allow(clippy::too_many_arguments, clippy::inline_always)]
    #[inline(always)]
    pub(super) fn fast_finish<B: Bus>(
        &mut self,
        tap: &mut Tap<'_, B>,
        now: u64,
        lim: &mut u64,
        pc: u32,
        instr: Instr,
        in_slot: bool,
        words: u32,
    ) -> Option<FastExit> {
        if touches_irptl(&instr) {
            // Everything requested so far must be in IRPTL before it is read or written.
            self.fast.mask_seen = u16::MAX;
            let (bits, l) = tap.bus.fast_mask(now, u16::MAX);
            self.raise_irq(bits);
            *lim = (*lim).min(l);
        }
        let flow = self.execute(instr, pc, tap);
        if self.mask_changed() {
            // ENA/DIS INT takes effect at once.
            self.report_mask(tap, now, lim);
        }
        if words == 2 {
            self.stats.two_cycle_stalls += 1;
        }
        if self.acc_n > 0 {
            // Memory-block and fetch conflicts (they also fill the cache).
            self.conflicts(pc);
        }
        let mut cost = u64::from(words) + u64::from(self.stall);
        self.stall = 0;
        match flow {
            Flow::Jump {
                target,
                delayed: false,
            } => {
                self.pc = target & 0xFF_FFFF;
                cost += u64::from(BRANCH_BUBBLES);
            }
            Flow::Jump {
                target,
                delayed: true,
            } => {
                self.pc = (pc + words) & 0xFF_FFFF;
                self.ds_left = 2;
                self.ds_target = Some(target & 0xFF_FFFF);
            }
            Flow::Slots => {
                self.pc = (pc + words) & 0xFF_FFFF;
                self.ds_left = 2;
                self.ds_target = None;
            }
            Flow::Bubble => {
                self.pc = (pc + words) & 0xFF_FFFF;
                cost += 1;
            }
            Flow::Next | Flow::Idle => {
                self.pc = self.sequential_next(pc, words, now);
                cost += u64::from(std::mem::take(&mut self.bubbles));
            }
        }
        if in_slot {
            self.ds_left -= 1;
            if self.ds_left == 0
                && let Some(t) = self.ds_target.take()
            {
                self.pc = t;
                cost += u64::from(DB_BUBBLES);
            }
        }
        self.cycle = now + cost;
        if tap.touched {
            tap.touched = false;
            let (bits, l) = tap.bus.fast_sync();
            self.raise_irq(bits);
            *lim = (*lim).min(l);
            self.fast.watch_head = NO_WATCH;
        }
        if matches!(flow, Flow::Idle) {
            self.idle = true;
            return Some(FastExit::Idle);
        }
        if self.poll_after(pc, *lim) {
            return Some(FastExit::Polling);
        }
        None
    }

    /// For compiled code: the effects of the I/O or system-register access `instr` at
    /// `pc`, executed in cycle `now` exactly as [`Self::fast_step`] executes it (the
    /// same bus path, the same synchronisation with the bus afterwards), without the
    /// sequencing. Returns the stall cycles the access cost (wait states included).
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(super) fn fast_bus_access<B: Bus>(
        &mut self,
        tap: &mut Tap<'_, B>,
        instr: Instr,
        pc: u32,
        now: u64,
        lim: &mut u64,
    ) -> u32 {
        if let Instr::Io { dreg, addr, write } = instr {
            let page = self.iopg as u8;
            let (bits, l) = if write {
                let v = self.dreg(dreg);
                tap.bus.fast_io_write(now, page, addr, v)
            } else {
                let (v, bits, l) = tap.bus.fast_io_read(now, page, addr);
                self.set_dreg(dreg, v);
                (bits, l)
            };
            if bits != 0 {
                self.raise_irq(bits);
            }
            if l < *lim {
                *lim = l;
            }
            self.fast.watch_head = NO_WATCH;
            return 0;
        }
        self.acc_n = 0;
        tap.cycle = now;
        let _ = self.execute(instr, pc, tap);
        let stall = std::mem::take(&mut self.stall);
        if tap.touched {
            tap.touched = false;
            let (bits, l) = tap.bus.fast_sync();
            if bits != 0 {
                self.raise_irq(bits);
            }
            *lim = (*lim).min(l);
            self.fast.watch_head = NO_WATCH;
        }
        stall
    }

    /// Polling loops, after the instruction at `pc` completed: a short backward transfer
    /// to a side-effect-free body, arriving at its head twice with nothing changed.
    /// Returns whether the run ends here (the cycle counter then is at `lim`).
    pub(super) fn poll_after(&mut self, pc: u32, lim: u64) -> bool {
        let next = self.pc;
        if next <= pc
            && pc - next < POLL_SPAN
            && self.ds_left == 0
            && (pc as usize) < INTERNAL_WORDS
        {
            let prev = std::mem::replace(&mut self.fast.watch_head, NO_WATCH);
            if !self.classify_poll(next, pc) || !self.eff.is_empty() {
                return false;
            }
            if prev == next
                && let Some(snap) = self.fast.watch_snap.as_ref()
                && self.poll_matches(snap)
            {
                if lim != u64::MAX {
                    self.idle_until(lim);
                    return true;
                }
                self.fast.watch_head = next;
                return false;
            }
            self.fast.watch_head = next;
            if let Some(dst) = self.fast.watch_snap.as_mut() {
                dst.d = self.d;
                dst.dag = self.dag;
                dst.sys = [
                    self.px,
                    self.dmpg1,
                    self.dmpg2,
                    self.iopg,
                    self.ijpg,
                    self.astat,
                    self.mstat,
                    self.ccode,
                    self.cntr,
                    self.icntl,
                    self.imask,
                    self.irptl,
                    self.in_service,
                ];
                dst.eff = self.eff.current();
                dst.loops = (
                    self.loop_sp,
                    self.loop_sp.checked_sub(1).map(|k| self.loops[k]),
                );
                dst.stacks = (self.pc_sp, self.sts_sp);
                dst.writes = self.mem_writes;
            } else {
                self.fast.watch_snap = self.poll_snap();
            }
        }
        false
    }

    /// The effective `MSTAT` bits that select register banks and modes (for callers that
    /// specialise on them).
    #[must_use]
    pub fn mode_bits(&self) -> u16 {
        self.eff.get(EffReg::Mstat)
    }
}
