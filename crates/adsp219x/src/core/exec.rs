//! One instruction cycle: fetch, interlock, execute, sequencing.

use super::effects::EffReg;
use super::mem::block_of;
use super::{
    Access, BRANCH_BUBBLES, Bus, Core, DB_BUBBLES, Event, INTERNAL_WORDS, LoopEntry,
    SHORT_LOOP_BUBBLES, SHORT_LOOP_LEN, cactl, icntl, term,
};
use crate::decode::{Compute, Cond, Dag, Instr, Shift, ShiftSrc, XOperand, YOperand, decode};
use crate::units::{
    AluDest, Astat, MacMode, Mstat, ShifterState, alu, divq, divs, mac, sat, shift,
};

/// How the sequencer continues after an instruction.
pub(super) enum Flow {
    /// Next sequential address (with the loop-end test).
    Next,
    /// Taken branch to `target`.
    Jump { target: u32, delayed: bool },
    /// Not-taken delayed branch: its two slots still execute, uninterruptible.
    Slots,
    /// Not-taken conditional RTI: one extra cycle (ISR Table 7-3).
    Bubble,
    /// IDLE.
    Idle,
}

/// Bits of MSTAT controlled by ENA/DIS, in [`Instr::Mode`] order (ISR p7-77).
const MODE_BITS: [u16; 7] = [
    Mstat::TIMER,
    Mstat::M_MODE,
    Mstat::AR_SAT,
    Mstat::AV_LATCH,
    Mstat::BIT_REV,
    Mstat::SEC_REG,
    Mstat::SEC_DAG,
];

impl Core {
    /// An execute cycle (not a stall, bubble or IDLE cycle).
    pub(super) fn exec_cycle<B: Bus>(
        &mut self,
        bus: &mut B,
        now: u64,
        interrupt: &mut Option<u8>,
    ) -> Event {
        let pc = self.pc;
        let instr = if (pc as usize) < INTERNAL_WORDS {
            self.instr_at(pc as usize)
        } else {
            match self.fetch_external(pc, bus) {
                Some(i) => i,
                None => return Event::Stall,
            }
        };

        // DAG and page register load → use interlock (HWR p4-21).
        if self.ready_max > now && self.interlock_ready(&instr) > now {
            self.stats.interlock_stalls += 1;
            return Event::Stall;
        }

        // Interrupts latched before this cycle (open question 11).
        let irq = if self.irptl != 0 && now >= self.irq_ok_at && self.ds_left == 0 {
            self.irq_candidate()
        } else {
            None
        };
        let in_slot = self.ds_left > 0;
        let words = instr.words();
        self.acc_n = 0;
        self.ext_fetch = None;
        self.stats.instructions += 1;

        let exec = self.hooked(pc, instr);
        let flow = self.execute(exec, pc, bus);

        if words == 2 {
            self.stall += 1;
            self.stats.two_cycle_stalls += 1;
        }
        if self.acc_n > 0 {
            self.conflicts(pc);
        }

        let branch = !matches!(flow, Flow::Next | Flow::Idle);
        match flow {
            Flow::Jump {
                target,
                delayed: false,
            } => {
                self.pc = target & 0xFF_FFFF;
                self.bubbles += BRANCH_BUBBLES;
                self.irq_ok_at = now + 2;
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
                self.bubbles += 1;
                self.irq_ok_at = now + 2;
            }
            Flow::Next | Flow::Idle => self.advance(pc, words, now),
        }

        if in_slot {
            self.ds_left -= 1;
            if self.ds_left == 0
                && let Some(t) = self.ds_target.take()
            {
                self.pc = t;
                self.bubbles += DB_BUBBLES;
            }
        }

        if matches!(flow, Flow::Idle) {
            self.idle = true;
        } else if let Some(n) = irq
            && !branch
            && !in_slot
            && self.stall == 0
            && self.bubbles == 0
        {
            let ret = self.pc;
            self.enter_interrupt(n, ret, bus);
            *interrupt = Some(n);
        }

        Event::Exec { pc, instr }
    }

    /// Sequential flow with the loop-end test (ISR p7-10, HWR p3-20).
    fn advance(&mut self, pc: u32, words: u32, now: u64) {
        self.pc = self.sequential_next(pc, words, now);
    }

    /// The address sequential flow reaches after the instruction at `pc`, running the
    /// loop-end test (count decrement, loop pop) when `pc` ends the innermost loop.
    pub(super) fn sequential_next(&mut self, pc: u32, words: u32, now: u64) -> u32 {
        let seq = (pc + words) & 0xFF_FFFF;
        if self.loop_end.wrapping_sub(pc) >= words {
            return seq;
        }
        let k = self.loop_sp - 1;
        let top = self.loops[k];
        let again = match top.term {
            term::FOREVER => true,
            term::CE => {
                if top.count == 1 {
                    false
                } else {
                    self.loops[k].count = top.count.wrapping_sub(1);
                    true
                }
            }
            // ASSUMPTION(HWR Table 3-15): other terminators are evaluated like IF
            // conditions (open question 7). Codes 0xA/0xB would need the bus for PF
            // pins; they read the effective flags only.
            t => !self.cond_no_bus(Cond(t)),
        };
        if again {
            if top.short_setup {
                // ASSUMPTION(HWR Table 3-9 note 3): a loop shorter than the pipeline
                // pays 4 refill cycles once, uninterruptible (open question 9).
                self.loops[k].short_setup = false;
                self.bubbles += SHORT_LOOP_BUBBLES;
                self.irq_ok_at = now + 2 + u64::from(SHORT_LOOP_BUBBLES);
            }
            top.begin
        } else {
            self.loop_pop();
            seq
        }
    }

    /// Condition evaluation for loop terminators, where no bus is at hand.
    pub(super) fn cond_no_bus(&mut self, c: Cond) -> bool {
        self.cond(c, &mut super::NullBus)
    }

    /// Fetches from outside internal memory, charging the bus's waits as stalls.
    fn fetch_external<B: Bus>(&mut self, pc: u32, bus: &mut B) -> Option<Instr> {
        match self.ext_fetch {
            Some((a, i, w)) if a == pc => {
                if w == 0 {
                    Some(i)
                } else {
                    self.ext_fetch = Some((a, i, w - 1));
                    self.stats.wait_stalls += 1;
                    None
                }
            }
            _ => {
                let r = bus.ext_read(pc, Access::Fetch);
                let first = decode(r.value, 0);
                let (next, w2) = if first.words() == 2 {
                    let r2 = bus.ext_read((pc + 1) & 0xFF_FFFF, Access::Fetch);
                    (r2.value, r2.waits)
                } else {
                    (0, 0)
                };
                let i = decode(r.value, next);
                let waits = r.waits + w2;
                if waits == 0 {
                    Some(i)
                } else {
                    self.ext_fetch = Some((pc, i, waits - 1));
                    self.stats.wait_stalls += 1;
                    None
                }
            }
        }
    }

    /// Earliest cycle at which `instr`'s address registers are usable (HWR p4-21/22:
    /// a load followed by a use in the next instruction costs 2 stalls, one later 1).
    pub(super) fn interlock_ready(&self, instr: &Instr) -> u64 {
        let ri = |i: u8| self.ready_i[usize::from(i)];
        let rm = |m: u8| self.ready_m[usize::from(m)];
        let pg = |i: u8| self.ready_pg[usize::from(i >= 4)];
        let dag = |d: Dag| ri(d.i).max(rm(d.m)).max(pg(d.i));
        match *instr {
            Instr::DualRead { dm, pm, .. } => dag(dm).max(dag(pm)),
            Instr::DirectDm { .. } => self.ready_pg[0],
            Instr::ComputeDm { dag: d, .. }
            | Instr::ShiftDm { dag: d, .. }
            | Instr::RegMem { dag: d, .. }
            | Instr::DagStore { dag: d, .. }
            | Instr::StoreDm16 { dag: d, .. }
            | Instr::StorePm24 { dag: d, .. } => dag(d),
            Instr::Modify { dag: d } => ri(d.i).max(rm(d.m)),
            Instr::ModifyImm { i, .. } => ri(i),
            Instr::DmImmOffset { i, .. } => ri(i).max(pg(i)),
            Instr::Io { .. } => self.ready_pg[2],
            // ASSUMPTION(HWR Table 3-1): IJPG and I are interlocked for indirect
            // branches (open question 17).
            Instr::BranchInd { i, .. } => ri(i).max(self.ready_pg[3]),
            _ => 0,
        }
    }

    /// Memory-block and instruction-fetch conflicts of this cycle's data accesses
    /// (HWR p3-10..3-12, p5-3/5-4; open question 15).
    pub(super) fn conflicts(&mut self, pc: u32) {
        let mut extra = 0;
        let acc = &self.acc[..self.acc_n];
        if let [a, b] = acc
            && a.block == b.block
            && a.block < super::EXTERNAL_BLOCK
        {
            extra += 1;
        }
        let fetch = self.fetch_ahead(pc);
        let fb = block_of(fetch);
        let pm = acc.iter().any(|a| a.pm);
        let dm = acc.iter().any(|a| !a.pm && a.block == fb);
        if (pm || dm) && !self.cache.lookup(fetch) {
            extra += 1;
            let c = self.eff.get(EffReg::Cactl);
            if c & cactl::CFZ == 0 && ((pm && c & cactl::CPE != 0) || (dm && c & cactl::CDE != 0)) {
                self.cache.fill(fetch);
            }
        }
        self.stall += extra;
        self.stats.conflict_stalls += u64::from(extra);
    }

    /// Address fetched while the instruction at `pc` executes: three sequential slots
    /// ahead, following the innermost loop back to its start.
    fn fetch_ahead(&self, pc: u32) -> u32 {
        let mut a = pc;
        for _ in 0..3 {
            a = if a == self.loop_end {
                self.loops[self.loop_sp - 1].begin
            } else {
                (a + 1) & 0xFF_FFFF
            };
        }
        a
    }

    // ---- operand selection (ISR Table 8-10) ----

    fn xop(&self, c: Compute) -> u16 {
        match c.x {
            XOperand::Reg(k) => self.r().dreg(k),
            XOperand::Xop(k) => {
                let r = self.r();
                match k & 7 {
                    0 => {
                        if c.is_mac() {
                            r.mx0
                        } else {
                            r.ax0
                        }
                    }
                    1 => {
                        if c.is_mac() {
                            r.mx1
                        } else {
                            r.ax1
                        }
                    }
                    k => Self::xop_common(r, k),
                }
            }
        }
    }

    /// XOP codes 2–7, common to ALU, MAC and shifter: AR, MR0, MR1, MR2, SR0, SR1.
    const fn xop_common(r: &super::DataRegs, k: u8) -> u16 {
        match k {
            2 => r.ar,
            3 => r.mr.r0(),
            4 => r.mr.r1(),
            5 => r.mr.r2(),
            6 => r.sr.r0(),
            _ => r.sr.r1(),
        }
    }

    fn yop(&self, c: Compute, x: u16) -> u16 {
        let r = self.r();
        match c.y {
            YOperand::Yop(k) => match (k & 3, c.is_mac()) {
                (0, false) => r.ay0,
                (1, false) => r.ay1,
                (2, false) => r.af,
                (0, true) => r.my0,
                (1, true) => r.my1,
                (2, true) => r.sr.r1(),
                _ => 0,
            },
            YOperand::Const(k) => k,
            YOperand::Reg(k) => r.dreg(k),
            YOperand::Zero => 0,
            YOperand::Square => x,
        }
    }

    /// ALU or multiplier operation (ISR ch. 2–3). AMF 0 is a no-op.
    fn compute(&mut self, c: Compute) {
        if c.amf == 0 {
            return;
        }
        let x = self.xop(c);
        let y = self.yop(c, x);
        let astat = self.eff.get(EffReg::Astat);
        let mstat = Mstat(self.eff.get(EffReg::Mstat));
        if c.is_mac() {
            let mode = MacMode::from_regs(mstat, self.eff.get(EffReg::Icntl));
            let acc = if c.z { self.r().sr } else { self.r().mr };
            let (res, ov) = mac(c.amf, x, y, acc, mode);
            let flag = if c.z {
                self.r_mut().sr = res;
                Astat::SV
            } else {
                self.r_mut().mr = res;
                Astat::MV
            };
            self.set_astat(Astat(astat).with(flag, ov).0);
        } else {
            let dest = if c.z { AluDest::Af } else { AluDest::Ar };
            let (res, st) = alu(c.amf, x, y, Astat(astat), mstat, dest);
            if c.z {
                self.r_mut().af = res;
            } else {
                self.r_mut().ar = res;
            }
            self.set_astat(st.0);
        }
    }

    /// `NONE = <op>`: flags only (ISR p2-46; open question 23 for MAC ops).
    fn compute_status(&mut self, c: Compute) {
        let x = self.xop(c);
        let y = self.yop(c, x);
        let astat = self.eff.get(EffReg::Astat);
        let mstat = Mstat(self.eff.get(EffReg::Mstat));
        if c.is_mac() {
            if c.amf != 0 {
                let mode = MacMode::from_regs(mstat, self.eff.get(EffReg::Icntl));
                let acc = if c.z { self.r().sr } else { self.r().mr };
                let (_, ov) = mac(c.amf, x, y, acc, mode);
                let flag = if c.z { Astat::SV } else { Astat::MV };
                self.set_astat(Astat(astat).with(flag, ov).0);
            }
        } else {
            let (_, st) = alu(c.amf, x, y, Astat(astat), mstat, AluDest::None);
            self.set_astat(st.0);
        }
    }

    /// Shifter operation (ISR ch. 4).
    fn shift_op(&mut self, s: Shift, imm: Option<i8>) {
        let r = self.r();
        let x = match s.x {
            ShiftSrc::Reg(k) => r.dreg(k),
            ShiftSrc::Xop(k) => match k & 7 {
                0 => r.si,
                1 => r.sr.r2(),
                k => Self::xop_common(r, k),
            },
        };
        let st = ShifterState {
            sr: r.sr,
            se: r.se,
            sb: r.sb,
            astat: Astat(self.eff.get(EffReg::Astat)),
        };
        let out = shift(s.sf, x, imm, st);
        let r = self.r_mut();
        r.sr = out.sr;
        r.se = out.se;
        r.sb = out.sb;
        self.set_astat(out.astat.0);
    }

    pub(super) fn dreg(&self, code: u8) -> u16 {
        self.r().dreg(code)
    }

    #[inline]
    pub(super) fn set_dreg(&mut self, code: u8, v: u16) {
        // (What `write_reg` does for a REG0 register.)
        self.r_mut().set_dreg(code, v);
    }

    /// Executes one instruction's effects.
    #[allow(clippy::too_many_lines)]
    pub(super) fn execute<B: Bus>(&mut self, instr: Instr, pc: u32, bus: &mut B) -> Flow {
        match instr {
            Instr::Nop | Instr::Undefined(_) => {}
            Instr::Idle(_) => return Flow::Idle,
            Instr::DualRead {
                compute,
                dm_dst,
                pm_dst,
                dm,
                pm,
            } => {
                // ISR ch. 5: all register reads happen before any write.
                let a = self.dag_addr(usize::from(dm.i), self.mreg(dm.m), true);
                let dv = self.dm_read(a, bus);
                let a = self.dag_addr(usize::from(pm.i), self.mreg(pm.m), true);
                let pv = self.pm_read(a, bus);
                if let Some(c) = compute {
                    self.compute(c);
                }
                // Table 8-11: DM destinations AX0, AX1, MX0, MX1; PM: AY0, AY1, MY0, MY1.
                self.set_dreg(dm_dst, dv);
                self.set_dreg(pm_dst + 4, pv);
            }
            Instr::DirectDm { reg, addr, write } => {
                let a = u32::from(self.dmpg1) << 16 | u32::from(addr);
                if write {
                    let v = self.read_reg(reg);
                    self.dm_write(a, v, bus);
                } else {
                    let v = self.dm_read(a, bus);
                    self.write_reg(reg, v);
                }
            }
            Instr::ComputeDm {
                compute,
                dreg,
                write,
                dag,
            } => {
                let a = self.dag_addr(usize::from(dag.i), self.mreg(dag.m), true);
                if write {
                    let v = self.dreg(dreg);
                    if let Some(c) = compute {
                        self.compute(c);
                    }
                    self.dm_write(a, v, bus);
                } else {
                    let v = self.dm_read(a, bus);
                    if let Some(c) = compute {
                        self.compute(c);
                    }
                    self.set_dreg(dreg, v);
                }
            }
            Instr::LoadImm { reg, value } => self.write_reg(reg, value),
            Instr::ComputeMove { compute, dst, src } => {
                let v = self.dreg(src);
                if let Some(c) = compute {
                    self.compute(c);
                }
                self.set_dreg(dst, v);
            }
            Instr::AluStatus(c) => self.compute_status(c),
            Instr::CondCompute { compute, cond } => {
                if self.cond(cond, bus) {
                    self.compute(compute);
                }
            }
            Instr::BranchRel {
                offset,
                cond,
                call,
                delayed,
            } => {
                return self.branch(pc, pc.wrapping_add_signed(offset), cond, call, delayed, bus);
            }
            Instr::Do { offset, term } => {
                let begin = (pc + 1) & 0xFF_FFFF;
                let end = (pc + u32::from(offset)) & 0xFF_FFFF;
                self.loop_push(LoopEntry {
                    begin,
                    end,
                    count: self.cntr,
                    term: term.0 & 0xF,
                    short_setup: end.wrapping_sub(begin).wrapping_add(1) < SHORT_LOOP_LEN,
                });
            }
            Instr::ShiftDm {
                shift,
                dreg,
                write,
                dag,
            } => {
                let a = self.dag_addr(usize::from(dag.i), self.mreg(dag.m), true);
                if write {
                    let v = self.dreg(dreg);
                    self.shift_op(shift, None);
                    self.dm_write(a, v, bus);
                } else {
                    let v = self.dm_read(a, bus);
                    self.shift_op(shift, None);
                    self.set_dreg(dreg, v);
                }
            }
            Instr::ShiftMove { shift, dst, src } => {
                let v = self.dreg(src);
                self.shift_op(shift, None);
                self.set_dreg(dst, v);
            }
            Instr::ShiftImm { shift, exp } => self.shift_op(shift, Some(exp)),
            Instr::CondShift { shift, cond } => {
                if self.cond(cond, bus) {
                    self.shift_op(shift, None);
                }
            }
            Instr::Move { dst, src } => {
                let v = self.read_reg(src);
                self.write_reg(dst, v);
            }
            Instr::Mode(t) => self.mode(t),
            Instr::BranchInd {
                i,
                cond,
                call,
                delayed,
            } => {
                let target = u32::from(self.ijpg) << 16 | u32::from(self.g().i[usize::from(i)]);
                return self.branch(pc, target, cond, call, delayed, bus);
            }
            Instr::Return {
                rti,
                cond,
                delayed,
                single_step: _,
            } => {
                if !self.cond(cond, bus) {
                    return match (delayed, rti) {
                        (true, _) => Flow::Slots,
                        (false, true) => Flow::Bubble,
                        (false, false) => Flow::Next,
                    };
                }
                let target = self.pc_pop();
                if rti {
                    self.sts_pop();
                    self.leave_interrupt();
                }
                return Flow::Jump { target, delayed };
            }
            Instr::Modify { dag } => self.modify(usize::from(dag.i), self.mreg(dag.m)),
            Instr::ModifyImm { i, imm } => self.modify(usize::from(i), i32::from(imm)),
            Instr::StoreDm16 { dag, value } => {
                let a = self.dag_addr(usize::from(dag.i), self.mreg(dag.m), true);
                self.dm_write(a, value, bus);
            }
            Instr::StorePm24 { dag, value } => {
                let a = self.dag_addr(usize::from(dag.i), self.mreg(dag.m), true);
                self.pm_write24(a, value, bus);
            }
            Instr::Divq { xop } => {
                let r = self.r();
                let x = match xop & 7 {
                    0 => r.ax0,
                    1 => r.ax1,
                    k => Self::xop_common(r, k),
                };
                let st = divq(x, r.af, r.ay0, Astat(self.eff.get(EffReg::Astat)));
                self.div_result(st);
            }
            Instr::Divs { xop, yop } => {
                let r = self.r();
                let x = match xop & 7 {
                    0 => r.ax0,
                    1 => r.ax1,
                    k => Self::xop_common(r, k),
                };
                let y = match yop & 3 {
                    0 => r.ay0,
                    1 => r.ay1,
                    2 => r.af,
                    _ => 0,
                };
                let st = divs(y, x, r.ay0, Astat(self.eff.get(EffReg::Astat)));
                self.div_result(st);
            }
            Instr::Sat { sr } => {
                let r = self.r_mut();
                if sr {
                    r.sr = sat(r.sr);
                } else {
                    r.mr = sat(r.mr);
                }
            }
            Instr::Stack {
                flush_cache,
                pc: pcs,
                lp,
                sts,
            } => self.stack_op(flush_cache, pcs, lp, sts),
            Instr::DmImmOffset {
                dreg,
                i,
                imm,
                update,
                write,
            } => {
                let a = self.dag_addr(usize::from(i), i32::from(imm), update);
                if write {
                    let v = self.dreg(dreg);
                    self.dm_write(a, v, bus);
                } else {
                    let v = self.dm_read(a, bus);
                    self.set_dreg(dreg, v);
                }
            }
            Instr::RegMem {
                reg,
                dag,
                pm,
                update,
                write,
            } => {
                let a = self.dag_addr(usize::from(dag.i), self.mreg(dag.m), update);
                match (write, pm) {
                    (true, false) => {
                        let v = self.read_reg(reg);
                        self.dm_write(a, v, bus);
                    }
                    (true, true) => {
                        let v = self.read_reg(reg);
                        self.pm_write(a, v, bus);
                    }
                    (false, false) => {
                        let v = self.dm_read(a, bus);
                        self.write_reg(reg, v);
                    }
                    (false, true) => {
                        let v = self.pm_read(a, bus);
                        self.write_reg(reg, v);
                    }
                }
            }
            Instr::DagStore { reg, dag, update } => {
                // ASSUMPTION(ISR p6-55): the register receives Ia before the post-modify
                // (open question 22).
                let v = self.read_reg(reg);
                let iv = self.g().i[usize::from(dag.i)];
                let a = self.dag_addr(usize::from(dag.i), self.mreg(dag.m), update);
                self.dm_write(a, v, bus);
                self.write_reg(reg, iv);
            }
            Instr::Io { dreg, addr, write } => {
                let page = self.iopg as u8;
                if write {
                    let v = self.dreg(dreg);
                    bus.io_write(page, addr, v);
                } else {
                    let v = bus.io_read(page, addr);
                    self.set_dreg(dreg, v);
                }
            }
            Instr::SysReg { dreg, addr, write } => {
                if write {
                    let v = self.dreg(dreg);
                    self.sysreg_write(addr, v, bus);
                } else {
                    let v = self.sysreg_read(addr, bus);
                    self.set_dreg(dreg, v);
                }
            }
            Instr::LongBranch { addr, cond, call } => {
                if self.cond(cond, bus) {
                    if call {
                        let ret = self.sequential_next(pc, 2, self.cycle);
                        self.pc_push(ret);
                    }
                    return Flow::Jump {
                        target: addr,
                        delayed: false,
                    };
                }
            }
            Instr::IntCtl { clear, bit } => {
                let m = 1u16 << (bit & 0xF);
                if clear {
                    self.irptl &= !m;
                } else {
                    self.irptl |= m;
                }
            }
        }
        Flow::Next
    }

    /// JUMP/CALL: CALL pushes n+1, or n+3 when delayed (HWR Tables 3-5..3-8).
    fn branch<B: Bus>(
        &mut self,
        pc: u32,
        target: u32,
        cond: Cond,
        call: bool,
        delayed: bool,
        bus: &mut B,
    ) -> Flow {
        if !self.cond(cond, bus) {
            return if delayed { Flow::Slots } else { Flow::Next };
        }
        if call {
            // ASSUMPTION(open question 8): a non-delayed CALL in the loop-end slot runs
            // the loop test and pushes its outcome (the loop begin while the loop repeats,
            // n+1 once it ends), so the RTS continues the loop. The manuals forbid this
            // placement, but the DSP OS relies on it: its table setup loops are a
            // lone CALL, and a branch overriding the loop test leaves them one pass long
            // with stale loop-stack entries.
            let ret = if delayed {
                (pc + 3) & 0xFF_FFFF
            } else {
                self.sequential_next(pc, 1, self.cycle)
            };
            self.pc_push(ret);
        }
        Flow::Jump { target, delayed }
    }

    fn div_result(&mut self, st: crate::units::DivState) {
        let r = self.r_mut();
        r.af = st.af;
        r.ay0 = st.ay0;
        self.set_astat(st.astat.0);
    }

    /// ENA/DIS: MSTAT bits and `ICNTL.GIE`, all with effect latency 0 (ISR Table 6-2).
    fn mode(&mut self, t: [Option<bool>; 8]) {
        let now = self.cycle;
        for (&bit, &on) in MODE_BITS.iter().zip(&t) {
            if let Some(on) = on {
                self.mstat = if on {
                    self.mstat | bit
                } else {
                    self.mstat & !bit
                };
                self.eff
                    .write(EffReg::Mstat, now, 0, bit, if on { bit } else { 0 });
            }
        }
        if let Some(on) = t[7] {
            self.icntl = if on {
                self.icntl | icntl::GIE
            } else {
                self.icntl & !icntl::GIE
            };
            let v = if on { icntl::GIE } else { 0 };
            self.eff.write(EffReg::Icntl, now, 0, icntl::GIE, v);
        }
    }

    /// PUSH/POP PC, LOOP, STS and FLUSH CACHE (ISR p7-61..7-67).
    fn stack_op(&mut self, flush: bool, pc: Option<bool>, lp: Option<bool>, sts: Option<bool>) {
        match pc {
            Some(true) => {
                let v = u32::from(self.stackp) << 16 | u32::from(self.stacka);
                self.pc_push(v);
            }
            Some(false) => {
                let v = self.pc_pop();
                self.stacka = v as u16;
                self.stackp = (v >> 16) as u16 & 0xFF;
            }
            None => {}
        }
        match lp {
            Some(true) => {
                let begin = u32::from(self.stackp) << 16 | u32::from(self.stacka);
                let end = u32::from(self.lpstackp & 0xFF) << 16 | u32::from(self.lpstacka);
                let forever = self.lpstackp & 0x8000 != 0;
                self.loop_push(LoopEntry {
                    begin,
                    end,
                    count: self.cntr,
                    term: if forever { term::FOREVER } else { term::CE },
                    short_setup: false,
                });
            }
            Some(false) => {
                if let Some(e) = self.loop_pop() {
                    self.stacka = e.begin as u16;
                    self.stackp = (e.begin >> 16) as u16 & 0xFF;
                    self.lpstacka = e.end as u16;
                    self.lpstackp = ((e.end >> 16) & 0xFF) as u16
                        | if e.term == term::FOREVER { 0x8000 } else { 0 };
                    // Open question 25: CNTR load latency as for `CNTR = x`.
                    self.cntr = e.count;
                    self.eff.write(EffReg::Cntr, self.cycle, 1, 0xFFFF, e.count);
                }
            }
            None => {}
        }
        match sts {
            Some(true) => self.sts_push(),
            Some(false) => self.sts_pop(),
            None => {}
        }
        if flush {
            self.cache.flush();
        }
    }
}
