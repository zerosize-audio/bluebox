//! Program sequencer state: stacks, conditions and interrupts (ISR ch. 7, HWR ch. 3).

use super::effects::EffReg;
use super::{
    BRANCH_BUBBLES, Bus, Core, IrqLines, LOOP_STACK_DEPTH, LoopEntry, PC_STACK_DEPTH,
    STATUS_STACK_DEPTH, icntl, term,
};
use crate::decode::Cond;
use crate::units::Astat;

/// IRPTL bit of the stack interrupt (HWR Table 3-14).
const IRQ_STACK: u16 = 1 << 3;
/// Interrupts the bus may drive (HWR Table 3-14: DSPIRQ0–11 → IRPTL 4–15).
const IRQ_BUS: u16 = 0xFFF0;
/// Interrupt vector spacing in words (HWR p3-33).
const VECTOR_STRIDE: u32 = 0x20;

impl Core {
    /// Evaluates a condition code (ISR Table 1-3 / 8-3) against the effective flags.
    ///
    /// Code 0xE is `NOT CE` here (in IF context): true while the effective CNTR is not 1,
    /// and CNTR is decremented by the test (ISR p7-2; open question 6).
    pub(super) fn cond<B: Bus>(&mut self, c: Cond, bus: &mut B) -> bool {
        let a = self.eff.get(EffReg::Astat);
        let has = |m: u16| a & m != 0;
        let (az, an, av) = (has(Astat::AZ), has(Astat::AN), has(Astat::AV));
        match c.0 & 0xF {
            0x0 => az,
            0x1 => !az,
            0x2 => !((an ^ av) | az),
            0x3 => (an ^ av) | az,
            0x4 => an ^ av,
            0x5 => !(an ^ av),
            0x6 => av,
            0x7 => !av,
            0x8 => has(Astat::AC),
            0x9 => !has(Astat::AC),
            0xA => self.swcond(bus),
            0xB => !self.swcond(bus),
            0xC => has(Astat::MV),
            0xD => !has(Astat::MV),
            0xE => {
                let v = self.eff.get(EffReg::Cntr);
                let next = v.wrapping_sub(1);
                self.cntr = next;
                self.eff.force(EffReg::Cntr, next);
                v != 1
            }
            _ => true,
        }
    }

    /// `SWCOND` per the effective CCODE (HWR Table A-7 / ISR Table 1-3): 0–7 test PF0–7,
    /// 8 = AS, 9 = SV, 0xA–0xF test PF8–13.
    fn swcond<B: Bus>(&mut self, bus: &mut B) -> bool {
        let cc = self.eff.get(EffReg::Ccode) & 0xF;
        let a = self.eff.get(EffReg::Astat);
        match cc {
            8 => a & Astat::AS != 0,
            9 => a & Astat::SV != 0,
            n => {
                let pin = if n < 8 { n } else { n - 2 };
                bus.pf_inputs() >> pin & 1 != 0
            }
        }
    }

    /// PCSTKLVL: at or past a watermark (HWR Figure A-3, open question 14).
    pub(super) const fn pc_level(sp: usize) -> bool {
        sp <= 3 || sp >= 28
    }

    /// Stack overflow/underflow: sticky STKOVERFLOW plus the stack interrupt.
    fn stack_error(&mut self) {
        self.stk_overflow = true;
        self.raise(IRQ_STACK);
    }

    /// Latches IRPTL bits, except those whose service routine is running (HWR p3-32).
    pub(super) const fn raise(&mut self, bits: u16) {
        self.irptl |= bits & !self.in_service;
    }

    fn pc_level_changed(&mut self, before: usize) {
        if Self::pc_level(self.pc_sp) != Self::pc_level(before)
            && Self::pc_level(self.pc_sp)
            && self.eff.get(EffReg::Icntl) & icntl::PCSTKE != 0
        {
            self.raise(IRQ_STACK);
        }
    }

    /// Pushes the PC stack (implicit pushes mirror the value into STACKA/STACKP).
    pub(super) fn pc_push(&mut self, v: u32) {
        if self.pc_sp == PC_STACK_DEPTH {
            self.stack_error();
            return;
        }
        let before = self.pc_sp;
        self.pc_stack[self.pc_sp] = v;
        self.pc_sp += 1;
        self.stacka = v as u16;
        self.stackp = (v >> 16) as u16 & 0xFF;
        self.pc_level_changed(before);
    }

    /// Pops the PC stack (STACKA/STACKP then show the new top; open question 13).
    pub(super) fn pc_pop(&mut self) -> u32 {
        if self.pc_sp == 0 {
            self.stack_error();
            return u32::from(self.stackp) << 16 | u32::from(self.stacka);
        }
        let before = self.pc_sp;
        self.pc_sp -= 1;
        let v = self.pc_stack[self.pc_sp];
        if let Some(&top) = self.pc_stack[..self.pc_sp].last() {
            self.stacka = top as u16;
            self.stackp = (top >> 16) as u16 & 0xFF;
        }
        self.pc_level_changed(before);
        v
    }

    pub(super) fn sts_push(&mut self) {
        if self.sts_sp == STATUS_STACK_DEPTH {
            self.stack_error();
            return;
        }
        self.sts[self.sts_sp] = (self.astat, self.mstat);
        self.sts_sp += 1;
    }

    /// `POP STS` / RTI: ASTAT with latency 0, MSTAT bits as for `MSTAT = x`
    /// (ISR Table 6-2 "POP STS" column).
    pub(super) fn sts_pop(&mut self) {
        if self.sts_sp == 0 {
            self.stack_error();
            return;
        }
        self.sts_sp -= 1;
        let (a, m) = self.sts[self.sts_sp];
        self.astat = a;
        self.eff.write(EffReg::Astat, self.cycle, 0, 0xFFFF, a);
        self.write_mstat(m);
    }

    /// Pushes the three loop stacks; LPSTACKA/LPSTACKP mirror the end address.
    pub(super) fn loop_push(&mut self, e: LoopEntry) {
        if self.loop_sp == LOOP_STACK_DEPTH {
            self.stack_error();
            return;
        }
        self.loops[self.loop_sp] = e;
        self.loop_sp += 1;
        self.loop_end = e.end;
        self.mirror_loop_top();
    }

    /// Pops the three loop stacks.
    pub(super) fn loop_pop(&mut self) -> Option<LoopEntry> {
        if self.loop_sp == 0 {
            return None;
        }
        self.loop_sp -= 1;
        let e = self.loops[self.loop_sp];
        self.loop_end = self
            .loop_sp
            .checked_sub(1)
            .map_or(u32::MAX, |k| self.loops[k].end);
        self.mirror_loop_top();
        Some(e)
    }

    fn mirror_loop_top(&mut self) {
        if let Some(k) = self.loop_sp.checked_sub(1) {
            let e = self.loops[k];
            self.lpstacka = e.end as u16;
            self.lpstackp =
                ((e.end >> 16) & 0xFF) as u16 | if e.term == term::FOREVER { 0x8000 } else { 0 };
        }
    }

    /// Bus interrupt lines for one cycle (bits 4–15 only).
    pub(super) const fn latch(&mut self, lines: IrqLines) {
        self.raise(lines.raise & IRQ_BUS);
        self.irptl &= !(lines.clear & IRQ_BUS);
    }

    /// The interrupt that would be serviced now, if any (HWR p3-25..3-33).
    ///
    /// Bit 0 ignores IMASK and GIE, bit 1 ignores IMASK (open question 20). Lower bit =
    /// higher priority. While a service routine runs only higher-priority interrupts are
    /// taken, and only with `ICNTL.INE` set (HWR p3-32).
    pub(super) fn irq_candidate(&self) -> Option<u8> {
        if self.irptl == 0 {
            return None;
        }
        let ic = self.eff.get(EffReg::Icntl);
        let mut ok = self.irptl & (self.eff.get(EffReg::Imask) | 0b11);
        if ic & icntl::GIE == 0 {
            ok &= 1;
        }
        if self.in_service != 0 {
            let current = self.in_service & self.in_service.wrapping_neg();
            ok &= if ic & icntl::INE != 0 {
                current - 1
            } else {
                1 & !self.in_service
            };
        }
        (ok != 0).then(|| ok.trailing_zeros() as u8)
    }

    /// Interrupt entry (HWR p3-26, Table 3-11): push the return address and ASTAT/MSTAT,
    /// clear the IRPTL bit, branch to the vector with 4 refill cycles.
    ///
    /// The vector base follows RMODE (open question 1).
    pub(super) fn enter_interrupt<B: Bus>(&mut self, n: u8, ret: u32, bus: &mut B) {
        self.pc_push(ret);
        self.sts_push();
        let bit = 1u16 << n;
        self.irptl &= !bit;
        self.in_service |= bit;
        let base = if bus.rmode() { 0 } else { 0x1_0000 };
        self.pc = base + VECTOR_STRIDE * u32::from(n);
        self.bubbles = BRANCH_BUBBLES;
        self.ds_left = 0;
        self.ds_target = None;
        self.ext_fetch = None;
        // Recognition resumes once the first vector instruction has executed.
        self.irq_ok_at = self.cycle + 2 + u64::from(BRANCH_BUBBLES);
        self.stats.interrupts += 1;
        self.irq_taken[usize::from(n & 15)] += 1;
    }

    /// RTI: leaves the highest-priority (most recently entered) service routine.
    pub(super) const fn leave_interrupt(&mut self) {
        self.in_service &= self.in_service.wrapping_sub(1);
    }
}
