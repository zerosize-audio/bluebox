//! Fast-forwarding of busy loops.
//!
//! [`Pic18::run_until`] skips whole iterations of a few loop shapes at once instead of
//! interpreting them, with exactly the state, time and instruction count that the
//! interpreted iterations would have produced:
//!
//! * **poll**: `BTFSx f,b` / `BRA` back to it: waits for a bit to change;
//! * **poll with timeout**: `BTFSx f,b` / one-word exit / `DECFSZ c,F` / `BRA` back;
//! * **count up**: `MOVF a,W` / `SUBWF c,W` / `BTFSC STATUS,C` / one-word exit /
//!   `INCF c,F` / `BRA` back: runs until `c ≥ a`;
//! * **16-bit count up**: `INFSNZ lo,F` / `INCF hi,F` / `MOVF hi,W` / `XORLW 0x80` /
//!   `ADDLW k1` / `MOVLW k2` / `BTFSC STATUS,Z` / `SUBWF lo,W` / `BTFSS STATUS,C` / `BRA`
//!   back: runs while the signed 16-bit `hi:lo` stays below a constant.
//!
//! Every operand is in the access bank, and is a general-purpose register or one of a
//! few SFRs whose value only changes when an instruction writes it or at a scheduled
//! event (the flags the polls test), or that the loop alone writes (FSR*n*, PROD). The
//! iterations skipped all end before the next scheduled event and the end of the run
//! (no event can then change what the loop reads, and no interrupt can become pending),
//! and none of them leaves the loop.
//!
//! A loop is recognised at its head when a backward `BRA` arrives there; the shapes are
//! decoded once per head and forgotten when the flash changes.

use crate::board::Board;
use crate::chip::Pic18;
use crate::exec::is_two_word;
use crate::hex::FLASH_SIZE;
use crate::sfr::*;

/// A recognised loop at a head address (operands are effective addresses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loop {
    /// Not decoded yet.
    Unknown,
    /// Not a loop shape that is fast-forwarded.
    None,
    /// `BTFSx f,b; BRA head`: loops while bit `mask` of `f` is `level`.
    Poll { f: u16, mask: u8, level: bool },
    /// `BTFSx f,b; exit; DECFSZ c,F; BRA head`: loops while the bit is `level` and the
    /// decremented `c` is not zero.
    PollCount {
        f: u16,
        mask: u8,
        level: bool,
        c: u16,
    },
    /// `MOVF a,W; SUBWF c,W; BTFSC STATUS,C; exit; INCF c,F; BRA head`: loops while
    /// `c < a`.
    CountUp { a: u16, c: u16 },
    /// The 16-bit signed count-up: loops while `(hi:lo + 1) ^ 0x8000 < limit`, with
    /// `k1`, `k2` the literals of the comparison.
    CountUp16 { lo: u16, hi: u16, k1: u8, k2: u8 },
}

/// Effective address of an access-bank file operand.
const fn access(f: u8) -> u16 {
    if f < 0x80 { f as u16 } else { 0xF00 | f as u16 }
}

/// A register a loop may count in: a GPR, or an SFR without side effects that only the
/// loop writes.
const fn counter_reg(ea: u16) -> bool {
    ea < 0x80
        || matches!(
            ea,
            FSR0L | FSR0H | FSR1L | FSR1H | FSR2L | FSR2H | PRODL | PRODH
        )
}

/// A register a loop may poll: its value changes only through instructions and
/// scheduled events, and reading it has no side effect.
const fn poll_reg(ea: u16) -> bool {
    counter_reg(ea)
        || matches!(
            ea,
            SSPSTAT | SSPCON1 | PIR1 | PIR2 | INTCON | INTCON3 | EECON1 | TXSTA | RCSTA
        )
}

/// `BTFSC`/`BTFSS` in the access bank: `(ea, mask, level at which it skips)`; the test
/// skips the next instruction when the bit is clear (`BTFSC`) or set (`BTFSS`).
fn bit_test(op: u16) -> Option<(u16, u8, bool)> {
    let a = op & 0x100 != 0;
    let mask = 1u8 << (op >> 9 & 7);
    let ea = access(op as u8);
    match op >> 12 {
        0xA if !a => Some((ea, mask, true)),
        0xB if !a => Some((ea, mask, false)),
        _ => None,
    }
}

/// `BRA` with the given word offset.
const fn bra(op: u16, words: i16) -> bool {
    op >> 11 == 0x1A && ((op << 5) as i16) >> 5 == words
}

/// A file-register instruction with opcode bits `op6` (`op >> 10`), destination `d`, in
/// the access bank: its effective address.
fn file_op(op: u16, op6: u16, d: bool) -> Option<u16> {
    (op >> 10 == op6 && (op & 0x200 != 0) == d && op & 0x100 == 0).then(|| access(op as u8))
}

pub(crate) fn decode_loop_words(words: &[u16], head: u32) -> Loop {
    let w = |i: u32| -> u16 {
        let idx = ((head.wrapping_add(2 * i)) >> 1) as usize;
        if idx < words.len() { words[idx] } else { 0 }
    };
    // Poll: BTFSx f,b; BRA -2.
    if let Some((f, mask, skip)) = bit_test(w(0))
        && poll_reg(f)
    {
        // The loop continues when the test does not skip (Poll) or skips (others).
        if bra(w(1), -2) {
            return Loop::Poll {
                f,
                mask,
                level: !skip,
            };
        }
        if !is_two_word(w(1))
            && let Some(c) = file_op(w(2), 0x0B, true)
            && counter_reg(c)
            && c != f
            && bra(w(3), -4)
        {
            return Loop::PollCount {
                f,
                mask,
                level: skip,
                c,
            };
        }
    }
    // Count up: MOVF a,W; SUBWF c,W; BTFSC STATUS,C; exit; INCF c,F; BRA -6.
    if let Some(a) = file_op(w(0), 0x14, false)
        && let Some(c) = file_op(w(1), 0x17, false)
        && w(2) == 0xB0D8
        && !is_two_word(w(3))
        && file_op(w(4), 0x0A, true) == Some(c)
        && bra(w(5), -6)
        && counter_reg(a)
        && counter_reg(c)
        && a != c
    {
        return Loop::CountUp { a, c };
    }
    // 16-bit count up.
    if let Some(lo) = file_op(w(0), 0x12, true)
        && let Some(hi) = file_op(w(1), 0x0A, true)
        && file_op(w(2), 0x14, false) == Some(hi)
        && w(3) == 0x0A80
        && w(4) >> 8 == 0x0F
        && w(4) & 0xFF != 0
        && w(5) >> 8 == 0x0E
        && w(6) == 0xB4D8
        && file_op(w(7), 0x17, false) == Some(lo)
        && w(8) == 0xA0D8
        && bra(w(9), -10)
        && counter_reg(lo)
        && counter_reg(hi)
        && lo != hi
    {
        return Loop::CountUp16 {
            lo,
            hi,
            k1: w(4) as u8,
            k2: w(5) as u8,
        };
    }
    Loop::None
}

impl<B: Board> Pic18<B> {
    fn decode_loop(&self, head: u32) -> Loop {
        decode_loop_words(&self.flash_words, head)
    }

    /// Forgets the decoded loops and refreshes the word cache (the flash changed).
    pub(crate) fn forget_loops(&mut self) {
        self.sync_flash_words();
        self.loops.fill(Loop::Unknown);
        #[cfg(feature = "jit")]
        self.invalidate_jit();
    }

    #[inline(always)]
    fn ff_peek(&self, ea: u16) -> u8 {
        if ea < 0xF80 {
            return self.ram[ea as usize];
        }
        match ea {
            SSPSTAT | SSPCON1 | PIR1 | PIR2 | INTCON | INTCON3 | EECON1 | PRODL | PRODH => {
                self.ram[ea as usize]
            }
            FSR0L => self.fsr[0] as u8,
            FSR0H => (self.fsr[0] >> 8) as u8,
            FSR1L => self.fsr[1] as u8,
            FSR1H => (self.fsr[1] >> 8) as u8,
            FSR2L => self.fsr[2] as u8,
            FSR2H => (self.fsr[2] >> 8) as u8,
            _ => self.peek_sfr(ea),
        }
    }

    /// Writes a counter register as an instruction would (FSR halves, statistics).
    #[inline]
    fn ff_write(&mut self, ea: u16, v: u8, times: u64) {
        if ea < 0x80 {
            self.ram[ea as usize] = v;
            return;
        }
        if ea >= 0xF80 {
            self.stats.sfr_writes[(ea - 0xF80) as usize] += times;
            match ea {
                FSR0L => {
                    self.fsr[0] = (self.fsr[0] & 0xF00) | u16::from(v);
                    return;
                }
                FSR0H => {
                    self.fsr[0] = (self.fsr[0] & 0xFF) | u16::from(v & 0x0F) << 8;
                    return;
                }
                FSR1L => {
                    self.fsr[1] = (self.fsr[1] & 0xF00) | u16::from(v);
                    return;
                }
                FSR1H => {
                    self.fsr[1] = (self.fsr[1] & 0xFF) | u16::from(v & 0x0F) << 8;
                    return;
                }
                FSR2L => {
                    self.fsr[2] = (self.fsr[2] & 0xF00) | u16::from(v);
                    return;
                }
                FSR2H => {
                    self.fsr[2] = (self.fsr[2] & 0xFF) | u16::from(v & 0x0F) << 8;
                    return;
                }
                PRODL | PRODH => {
                    self.ram[ea as usize] = v;
                    return;
                }
                _ => {}
            }
            self.stats.sfr_writes[(ea - 0xF80) as usize] -= 1;
        }
        self.write(ea, v);
    }

    /// Like [`Self::fast_forward`], plus for `Poll` / `PollCount` loops that land within
    /// one iteration of `next_event < jit_end` (e.g. `Ev::Spi`), executes the final
    /// bridging iteration in pure arithmetic and services `next_event` inline so `PicJit`
    /// never exits to `run_until`.
    #[cfg(feature = "jit")]
    pub(crate) fn fast_forward_and_service(&mut self) {
        let i = (self.pc >> 1) as usize;
        if i < FLASH_SIZE / 2
            && !self.irq_pending
            && !self.jit_dirty
            && self.state == crate::chip::CpuState::Running
            && let Loop::Poll { f, mask, level } = self.loops[i]
        {
            if (self.ff_peek(f) & mask != 0) == level {
                let limit = self.next_event.min(self.ff_end);
                if limit > self.now {
                    let k = (limit - self.now) / 12;
                    self.now += 12 * k;
                    self.stats.instructions += 2 * k;
                }
                if self.next_event < self.jit_end {
                    if self.next_event <= self.now {
                        self.service(self.now);
                        return;
                    }
                    if self.next_event - self.now <= 12 {
                        self.now += 4;
                        self.stats.instructions += 1;
                        if self.next_event <= self.now {
                            self.service(self.now);
                            if self.irq_pending
                                || self.jit_dirty
                                || self.state != crate::chip::CpuState::Running
                            {
                                self.pc = self.pc.wrapping_add(2) & crate::chip::PC_MASK;
                                return;
                            }
                        }
                        self.now += 8;
                        self.stats.instructions += 1;
                        if self.next_event <= self.now && self.now < self.jit_end {
                            self.service(self.now);
                        }
                    }
                }
            }
            return;
        }
        self.fast_forward();
        if self.irq_pending
            || self.jit_dirty
            || self.state != crate::chip::CpuState::Running
            || self.next_event >= self.jit_end
        {
            return;
        }
        if self.next_event <= self.now {
            self.service(self.now);
            return;
        }
        if i >= FLASH_SIZE / 2 {
            return;
        }
        match self.loops[i] {
            Loop::Poll { f, mask, level } => {
                if self.next_event - self.now <= 12 && (self.ff_peek(f) & mask != 0) == level {
                    self.now += 4;
                    self.stats.instructions += 1;
                    if self.next_event <= self.now {
                        self.service(self.now);
                        if self.irq_pending
                            || self.jit_dirty
                            || self.state != crate::chip::CpuState::Running
                        {
                            self.pc = self.pc.wrapping_add(2) & crate::chip::PC_MASK;
                            return;
                        }
                    }
                    self.now += 8;
                    self.stats.instructions += 1;
                    if self.next_event <= self.now && self.now < self.jit_end {
                        self.service(self.now);
                    }
                }
            }
            Loop::PollCount { f, mask, level, c } => {
                if self.next_event - self.now <= 20 && (self.ff_peek(f) & mask != 0) == level {
                    let c0 = self.ff_peek(c);
                    if c0 > 1 {
                        // BTFSx skips exit (+8 Fosc, 1 instr)
                        self.now += 8;
                        self.stats.instructions += 1;
                        if self.next_event <= self.now {
                            self.service(self.now);
                            if self.irq_pending
                                || self.jit_dirty
                                || self.state != crate::chip::CpuState::Running
                            {
                                self.pc = self.pc.wrapping_add(4) & crate::chip::PC_MASK;
                                return;
                            }
                        }
                        // DECFSZ c, F (c0 > 1 -> non-zero, +4 Fosc, 1 instr)
                        self.ff_write(c, c0.wrapping_sub(1), 1);
                        self.now += 4;
                        self.stats.instructions += 1;
                        if self.next_event <= self.now {
                            self.service(self.now);
                            if self.irq_pending
                                || self.jit_dirty
                                || self.state != crate::chip::CpuState::Running
                            {
                                self.pc = self.pc.wrapping_add(6) & crate::chip::PC_MASK;
                                return;
                            }
                        }
                        // BRA head (+8 Fosc, 1 instr)
                        self.now += 8;
                        self.stats.instructions += 1;
                        if self.next_event <= self.now && self.now < self.jit_end {
                            self.service(self.now);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// At a loop head reached by a backward branch: skips every iteration that ends by
    /// the next event and the end of the run without leaving the loop.
    #[inline]
    pub(crate) fn fast_forward(&mut self) {
        let head = self.pc;
        let i = (head >> 1) as usize;
        if i >= FLASH_SIZE / 2 || self.irq_pending {
            return;
        }
        let kind = match self.loops[i] {
            Loop::Unknown => {
                let k = self.decode_loop(head);
                self.loops[i] = k;
                k
            }
            k => k,
        };
        let limit = self.next_event.min(self.ff_end);
        if limit <= self.now {
            return;
        }
        let room = limit - self.now;
        match kind {
            Loop::Unknown | Loop::None => {}
            Loop::Poll { f, mask, level } => {
                if (self.ff_peek(f) & mask != 0) == level {
                    let k = room / 12;
                    self.now += 12 * k;
                    self.stats.instructions += 2 * k;
                }
            }
            Loop::PollCount { f, mask, level, c } => {
                if (self.ff_peek(f) & mask != 0) != level {
                    return;
                }
                let c0 = self.ff_peek(c);
                let k = u64::from(c0.wrapping_sub(1)).min(room / 20);
                if k > 0 {
                    self.ff_write(c, c0.wrapping_sub(k as u8), k);
                    self.now += 20 * k;
                    self.stats.instructions += 3 * k;
                }
            }
            Loop::CountUp { a, c } => {
                let (av, c0) = (self.ff_peek(a), self.ff_peek(c));
                let k = u64::from(av.saturating_sub(c0)).min(room / 28);
                if k > 0 {
                    // The last iteration's W and flags, as it computed them.
                    let last = c0 + (k - 1) as u8;
                    self.w = self.sub(last, av, false);
                    let r = self.add(last, 1, false);
                    self.ff_write(c, r, k);
                    self.now += 28 * k;
                    self.stats.instructions += 5 * k;
                }
            }
            Loop::CountUp16 { lo, hi, k1, k2 } => {
                let x0 = u16::from_le_bytes([self.peek_sfr(lo), self.peek_sfr(hi)]);
                let hb = u32::from(0x100 - u16::from(k1));
                let limit16 = hb << 8 | u32::from(k2);
                let b1 = u32::from(x0.wrapping_add(1) ^ 0x8000);
                let k = u64::from(limit16.saturating_sub(b1)).min(room / 44);
                if k == 0 {
                    return;
                }
                let x = x0.wrapping_add(k as u16);
                let wraps = (u64::from(x0 & 0xFF) + k) >> 8;
                // Iterations whose high byte compares equal (they run the SUBWF).
                let end = b1 + k as u32;
                let equal = u64::from(end.saturating_sub(b1.max(hb << 8)));
                let [xl, xh] = x.to_le_bytes();
                // The last iteration's W and flags.
                self.w = self.add(xh ^ 0x80, k1, false);
                self.w = k2;
                if self.status & STATUS_Z != 0 {
                    self.w = self.sub(xl, k2, false);
                }
                self.ff_write(lo, xl, k);
                if wraps > 0 {
                    self.ff_write(hi, xh, wraps);
                }
                self.now += 44 * k;
                self.stats.instructions += 8 * k + wraps + equal;
            }
        }
    }
}
