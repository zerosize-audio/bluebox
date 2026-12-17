//! Timer0, Timer1, Timer2 and Timer3.
//!
//! Timers are evaluated lazily. A counter driven by the instruction clock receives one
//! tick per instruction cycle; the tick of cycle `k` becomes visible to instructions that
//! execute in cycle `k + 1` or later, i.e. at Fosc time `4(k + 1)`. Overflows are
//! scheduled as events at exactly that time so that flags (and interrupts) appear in the
//! right instruction cycle.

use crate::board::Board;
use crate::chip::{Ev, Pic18};
use crate::sfr::*;

/// A prescaled up-counter (Timer0, Timer1, Timer3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Counter {
    /// Counter value (8 or 16 bits).
    pub value: u16,
    /// Prescaler count.
    pub pre: u32,
    /// Prescale ratio (≥ 1).
    pub presc: u32,
    /// Ticks of instruction cycles `< synced` have been applied.
    pub synced: u64,
    /// Ticks of instruction cycles `< hold` are ignored (write inhibit).
    pub hold: u64,
    /// Counting instruction cycles.
    pub on: bool,
    /// 16-bit mode (else 8-bit).
    pub wide: bool,
}

impl Default for Counter {
    fn default() -> Self {
        Self {
            value: 0,
            pre: 0,
            presc: 1,
            synced: 0,
            hold: 0,
            on: false,
            wide: true,
        }
    }
}

impl Counter {
    const fn modulus(&self) -> u64 {
        if self.wide { 0x1_0000 } else { 0x100 }
    }

    /// Applies the ticks of instruction cycles `< c`; returns the number of overflows.
    pub(crate) fn sync(&mut self, c: u64) -> u64 {
        let start = self.synced.max(self.hold);
        let ovf = if self.on && c > start {
            self.add_ticks(c - start)
        } else {
            0
        };
        self.synced = self.synced.max(c);
        ovf
    }

    /// Feeds `n` clock ticks through the prescaler; returns the number of overflows.
    #[inline]
    pub(crate) fn add_ticks(&mut self, n: u64) -> u64 {
        let p = u64::from(self.presc.max(1));
        let total = u64::from(self.pre) + n;
        let incs = if p.is_power_of_two() {
            self.pre = (total & (p - 1)) as u32;
            total >> p.trailing_zeros()
        } else {
            self.pre = (total % p) as u32;
            total / p
        };
        let m_shift = if self.wide { 16u32 } else { 8u32 };
        let m_mask = (1u64 << m_shift) - 1;
        let v = (u64::from(self.value) & m_mask) + incs;
        let hi = if self.wide { 0 } else { self.value & 0xFF00 };
        self.value = hi | (v & m_mask) as u16;
        v >> m_shift
    }

    /// Fosc time of the next overflow when counting instruction cycles.
    pub(crate) fn next_overflow(&self) -> Option<u64> {
        if !self.on {
            return None;
        }
        let start = self.synced.max(self.hold);
        let m = self.modulus();
        let remaining = m - (u64::from(self.value) & (m - 1));
        let ticks = remaining * u64::from(self.presc.max(1)) - u64::from(self.pre);
        Some(4 * (start + ticks))
    }
}

/// Timer2 with its pre- and postscaler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Timer2 {
    pub tmr: u8,
    pub pre: u32,
    pub post: u8,
    pub synced: u64,
    pub on: bool,
}

const fn t2_prescale_shift(t2con: u8) -> u32 {
    match t2con & 3 {
        0 => 0,
        1 => 2,
        _ => 4,
    }
}

const fn t2_prescale(t2con: u8) -> u32 {
    1 << t2_prescale_shift(t2con)
}

impl Timer2 {
    /// Applies ticks of cycles `< c`; returns the number of PR2 matches.
    #[inline]
    fn sync(&mut self, c: u64, pr2: u8, presc_shift: u32) -> u64 {
        let mut matches = 0;
        if self.on && c > self.synced {
            let p_mask = (1u64 << presc_shift) - 1;
            let total = u64::from(self.pre) + (c - self.synced);
            self.pre = (total & p_mask) as u32;
            let incs = total >> presc_shift;
            let d = u64::from(pr2.wrapping_sub(self.tmr)) + 1;
            match incs.cmp(&d) {
                std::cmp::Ordering::Less => {
                    self.tmr = self.tmr.wrapping_add(incs as u8);
                }
                std::cmp::Ordering::Equal => {
                    matches = 1;
                    self.tmr = 0;
                }
                std::cmp::Ordering::Greater => {
                    let period = u64::from(pr2) + 1;
                    matches = 1 + (incs - d) / period;
                    self.tmr = ((incs - d) % period) as u8;
                }
            }
        }
        self.synced = self.synced.max(c);
        matches
    }

    #[inline]
    fn next_match(&self, pr2: u8, presc_shift: u32) -> Option<u64> {
        if !self.on {
            return None;
        }
        let d = u64::from(pr2.wrapping_sub(self.tmr)) + 1;
        let ticks = (d << presc_shift) - u64::from(self.pre);
        Some(4 * (self.synced + ticks))
    }
}

impl<B: Board> Pic18<B> {
    fn t0_presc(&self) -> u32 {
        let t0con = self.ram[T0CON as usize];
        if t0con & T0CON_PSA != 0 {
            1
        } else {
            2 << (t0con & 7)
        }
    }

    fn timer_n(&mut self, n: u8) -> &mut Counter {
        if n == 1 {
            &mut self.tmr1
        } else {
            &mut self.tmr3
        }
    }

    /// Re-derives every timer's clocking from its control register at cycle `c`.
    pub(crate) fn apply_timer_config(&mut self, c: u64) {
        self.sync_all(c);
        let run = !self.osc_off;
        let t0con = self.ram[T0CON as usize];
        self.tmr0.on = run && t0con & T0CON_TMR0ON != 0 && t0con & T0CON_T0CS == 0;
        self.tmr0.wide = t0con & T0CON_T08BIT == 0;
        self.tmr0.presc = self.t0_presc();
        for n in [1u8, 3] {
            let con = self.ram[if n == 1 { T1CON } else { T3CON } as usize];
            let t = self.timer_n(n);
            t.on = run && con & TXCON_TMRON != 0 && con & TXCON_TMRCS == 0;
            t.presc = 1 << ((con >> 4) & 3);
        }
        self.tmr2.on = run && self.ram[T2CON as usize] & T2CON_TMR2ON != 0;
        self.resched_timers();
    }

    fn sync_all(&mut self, c: u64) {
        self.sync_tmr0(c);
        self.sync_tmr13(1, c);
        self.sync_tmr13(3, c);
        self.sync_tmr2(c);
    }

    /// Starts or stops the instruction clock (SLEEP) at cycle `c`.
    pub(crate) fn set_clock_running(&mut self, c: u64, run: bool) {
        self.sync_all(c);
        self.osc_off = !run;
        self.apply_timer_config(c);
    }

    fn resched_timers(&mut self) {
        self.resched(Ev::Tmr0, self.tmr0.next_overflow());
        self.resched(Ev::Tmr1, self.tmr1.next_overflow());
        self.resched(Ev::Tmr3, self.tmr3.next_overflow());
        self.resched_tmr2();
    }

    #[inline]
    fn resched_tmr2(&mut self) {
        let pr2 = self.ram[PR2 as usize];
        let shift = t2_prescale_shift(self.ram[T2CON as usize]);
        self.resched(Ev::Tmr2, self.tmr2.next_match(pr2, shift));
    }

    fn resched(&mut self, ev: Ev, t: Option<u64>) {
        match t {
            Some(t) => self.schedule(ev, t),
            None => self.cancel(ev),
        }
    }

    // ------------------------------------------------------------------ Timer0

    fn sync_tmr0(&mut self, c: u64) {
        if self.tmr0.sync(c) > 0 {
            self.set_flag(INTCON, INTCON_TMR0IF);
        }
    }

    pub(crate) fn peek_tmr0(&self, c: u64) -> u16 {
        let mut t = self.tmr0;
        t.sync(c);
        t.value
    }

    pub(crate) fn read_tmr0l(&mut self, c: u64) -> u8 {
        self.sync_tmr0(c);
        if self.tmr0.wide {
            self.tmr0h_buf = (self.tmr0.value >> 8) as u8;
        }
        self.tmr0.value as u8
    }

    pub(crate) fn write_tmr0l(&mut self, c: u64, v: u8) {
        self.sync_tmr0(c);
        self.tmr0.value = if self.tmr0.wide {
            u16::from(self.tmr0h_buf) << 8 | u16::from(v)
        } else {
            (self.tmr0.value & 0xFF00) | u16::from(v)
        };
        // ASSUMPTION(DS39564C §10.3): "inhibited for the next two instruction cycles" is
        // read as: the ticks of the two cycles after the write cycle are dropped.
        self.tmr0.hold = c + 3;
        self.tmr0.pre = 0;
        self.resched(Ev::Tmr0, self.tmr0.next_overflow());
    }

    pub(crate) fn write_t0con(&mut self, c: u64, v: u8) {
        self.sync_all(c);
        let old = self.ram[T0CON as usize];
        self.ram[T0CON as usize] = v;
        if (old ^ v) & T0CON_PSA != 0 {
            self.tmr0.pre = 0;
        }
        self.apply_timer_config(c);
    }

    pub(crate) fn tmr0_event(&mut self, t: u64) {
        self.sync_tmr0(t / 4);
        self.resched(Ev::Tmr0, self.tmr0.next_overflow());
    }

    /// One external clock edge on T0CKI.
    pub(crate) fn tmr0_ext_tick(&mut self) {
        let t0con = self.ram[T0CON as usize];
        if t0con & (T0CON_TMR0ON | T0CON_T0CS) == T0CON_TMR0ON | T0CON_T0CS
            && self.tmr0.add_ticks(1) > 0
        {
            self.set_flag(INTCON, INTCON_TMR0IF);
        }
    }

    // ------------------------------------------------------------------ Timer1/3

    fn tmr13_regs(n: u8) -> (u16, u16, u8) {
        if n == 1 {
            (T1CON, PIR1, PIR1_TMR1IF)
        } else {
            (T3CON, PIR2, PIR2_TMR3IF)
        }
    }

    fn sync_tmr13(&mut self, n: u8, c: u64) {
        let (_, reg, mask) = Self::tmr13_regs(n);
        if self.timer_n(n).sync(c) > 0 {
            self.set_flag(reg, mask);
        }
    }

    pub(crate) fn peek_tmr13(&self, n: u8, c: u64) -> u16 {
        let mut t = if n == 1 { self.tmr1 } else { self.tmr3 };
        t.sync(c);
        t.value
    }

    fn rd16(&self, n: u8) -> bool {
        self.ram[Self::tmr13_regs(n).0 as usize] & TXCON_RD16 != 0
    }

    fn hbuf(&mut self, n: u8) -> &mut u8 {
        if n == 1 {
            &mut self.tmr1h_buf
        } else {
            &mut self.tmr3h_buf
        }
    }

    pub(crate) fn read_tmr13l(&mut self, n: u8, c: u64) -> u8 {
        self.sync_tmr13(n, c);
        let v = self.timer_n(n).value;
        if self.rd16(n) {
            *self.hbuf(n) = (v >> 8) as u8;
        }
        v as u8
    }

    pub(crate) fn read_tmr13h(&mut self, n: u8, c: u64) -> u8 {
        if self.rd16(n) {
            *self.hbuf(n)
        } else {
            self.sync_tmr13(n, c);
            (self.timer_n(n).value >> 8) as u8
        }
    }

    pub(crate) fn peek_tmr13h(&self, n: u8, c: u64) -> u8 {
        if self.rd16(n) {
            if n == 1 {
                self.tmr1h_buf
            } else {
                self.tmr3h_buf
            }
        } else {
            (self.peek_tmr13(n, c) >> 8) as u8
        }
    }

    pub(crate) fn write_tmr13l(&mut self, n: u8, c: u64, v: u8) {
        self.sync_tmr13(n, c);
        let rd16 = self.rd16(n);
        let hb = *self.hbuf(n);
        let t = self.timer_n(n);
        t.value = if rd16 {
            u16::from(hb) << 8 | u16::from(v)
        } else {
            (t.value & 0xFF00) | u16::from(v)
        };
        t.pre = 0;
        self.resched_tmr13(n);
    }

    pub(crate) fn write_tmr13h(&mut self, n: u8, c: u64, v: u8) {
        if self.rd16(n) {
            *self.hbuf(n) = v;
            return;
        }
        self.sync_tmr13(n, c);
        let t = self.timer_n(n);
        t.value = (t.value & 0x00FF) | u16::from(v) << 8;
        self.resched_tmr13(n);
    }

    pub(crate) fn write_txcon(&mut self, n: u8, c: u64, v: u8) {
        self.sync_all(c);
        self.ram[Self::tmr13_regs(n).0 as usize] = v;
        self.apply_timer_config(c);
        self.update_all_ports();
    }

    fn resched_tmr13(&mut self, n: u8) {
        let ev = if n == 1 { Ev::Tmr1 } else { Ev::Tmr3 };
        let t = self.timer_n(n).next_overflow();
        self.resched(ev, t);
    }

    pub(crate) fn tmr13_event(&mut self, n: u8, t: u64) {
        self.sync_tmr13(n, t / 4);
        self.resched_tmr13(n);
    }

    /// One rising edge on T13CKI (RC0).
    pub(crate) fn tmr13_ext_tick(&mut self) {
        for n in [1u8, 3] {
            let (con_reg, reg, mask) = Self::tmr13_regs(n);
            let con = self.ram[con_reg as usize];
            // ASSUMPTION(ref): the external clock synchroniser delay is not modelled.
            if con & (TXCON_TMRON | TXCON_TMRCS) == TXCON_TMRON | TXCON_TMRCS
                && self.ram[T1CON as usize] & T1CON_T1OSCEN == 0
                && self.timer_n(n).add_ticks(1) > 0
            {
                self.set_flag(reg, mask);
            }
        }
    }

    // ------------------------------------------------------------------ Timer2

    #[inline]
    fn sync_tmr2(&mut self, c: u64) {
        let pr2 = self.ram[PR2 as usize];
        let t2con = self.ram[T2CON as usize];
        let matches = self.tmr2.sync(c, pr2, t2_prescale_shift(t2con));
        if matches > 0 {
            let postscale = u64::from((t2con >> 3) & 0x0F) + 1;
            if matches == 1 {
                let post = u64::from(self.tmr2.post) + 1;
                if post >= postscale {
                    self.tmr2.post = 0;
                    self.set_flag(PIR1, PIR1_TMR2IF);
                } else {
                    self.tmr2.post = post as u8;
                }
            } else {
                let total = u64::from(self.tmr2.post) + matches;
                self.tmr2.post = (total % postscale) as u8;
                if total >= postscale {
                    self.set_flag(PIR1, PIR1_TMR2IF);
                }
            }
        }
    }

    pub(crate) fn peek_tmr2(&self, c: u64) -> u8 {
        let mut t = self.tmr2;
        t.sync(
            c,
            self.ram[PR2 as usize],
            t2_prescale_shift(self.ram[T2CON as usize]),
        );
        t.tmr
    }

    pub(crate) fn read_tmr2(&mut self, c: u64) -> u8 {
        self.sync_tmr2(c);
        self.tmr2.tmr
    }

    pub(crate) fn write_tmr2(&mut self, c: u64, v: u8) {
        self.sync_tmr2(c);
        self.tmr2.tmr = v;
        self.tmr2.pre = 0;
        self.tmr2.post = 0;
        self.resched_tmr2();
    }

    pub(crate) fn write_pr2(&mut self, c: u64, v: u8) {
        self.sync_tmr2(c);
        self.ram[PR2 as usize] = v;
        self.resched_tmr2();
    }

    pub(crate) fn write_t2con(&mut self, c: u64, v: u8) {
        self.sync_tmr2(c);
        self.ram[T2CON as usize] = v;
        self.tmr2.pre = 0;
        self.tmr2.post = 0;
        self.apply_timer_config(c);
    }

    #[inline]
    pub(crate) fn tmr2_event(&mut self, t: u64) {
        self.sync_tmr2(t / 4);
        self.resched_tmr2();
    }

    /// TMR2 match period in Fosc cycles (MSSP clock source).
    pub(crate) fn tmr2_period(&self) -> u64 {
        4 * (u64::from(self.ram[PR2 as usize]) + 1)
            * u64::from(t2_prescale(self.ram[T2CON as usize]))
    }
}
