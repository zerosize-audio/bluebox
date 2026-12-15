//! Instruction decode and execution (DS39564C Chapter 20, Table 20-2).

use crate::board::Board;
use crate::chip::{PC_MASK, Pic18, ResetKind};
use crate::sfr::*;

const ALL: u8 = STATUS_C | STATUS_DC | STATUS_Z | STATUS_OV | STATUS_N;
const ZN: u8 = STATUS_Z | STATUS_N;
const CZN: u8 = STATUS_C | STATUS_Z | STATUS_N;

/// True if `op` is the first word of a two-word instruction.
#[must_use]
pub const fn is_two_word(op: u16) -> bool {
    matches!(op >> 8, 0xC0..=0xCF | 0xEC..=0xEF)
}

/// True if `op` is not a PIC18FXX2 instruction (the emulator executes it as NOP).
#[must_use]
pub const fn is_invalid(op: u16) -> bool {
    match op >> 8 {
        0x00 => matches!(op, 0x0001 | 0x0002 | 0x0014..=0x00FE),
        0x01 => op & 0xF0 != 0,
        0xE8..=0xEB => true,
        0xEE => op & 0xC0 != 0 || op & 0x30 == 0x30,
        _ => false,
    }
}

impl<B: Board> Pic18<B> {
    /// Executes the instruction at PC (the CPU must be running).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn execute(&mut self) {
        let pc = self.pc;
        let op = self.fetch(pc);
        self.pc = (pc + 2) & PC_MASK;
        self.stats.instructions += 1;
        let mut cycles = self.exec(op, pc);
        if self.pc_written {
            self.pc_written = false;
            cycles = cycles.max(2);
        }
        self.now += 4 * cycles;
    }

    #[inline]
    fn set_status_bits(&mut self, mask: u8, bits: u8) {
        self.status = (self.status & !mask) | (bits & mask);
    }

    /// `a + b + cin` with C, DC, Z, OV, N.
    // Out of line (as the second caller in `loops` would leave it), every arithmetic
    // instruction pays a call.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn add(&mut self, lhs: u8, rhs: u8, cin: bool) -> u8 {
        let carry_in = u8::from(cin);
        let sum = u16::from(lhs) + u16::from(rhs) + u16::from(carry_in);
        let res = sum as u8;
        let flags = u8::from(sum > 0xFF)
            | (u8::from((lhs & 0xF) + (rhs & 0xF) + carry_in > 0xF) << 1)
            | (u8::from(res == 0) << 2)
            | (u8::from(!(lhs ^ rhs) & (lhs ^ res) & 0x80 != 0) << 3)
            | ((res >> 3) & STATUS_N);
        self.set_status_bits(ALL, flags);
        res
    }

    /// `a − b − borrow` (C and DC are "no borrow").
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn sub(&mut self, a: u8, b: u8, borrow: bool) -> u8 {
        self.add(a, !b, !borrow)
    }

    #[inline]
    fn zn(&mut self, r: u8) -> u8 {
        let z = if r == 0 { STATUS_Z } else { 0 };
        self.set_status_bits(ZN, z | (r >> 3 & STATUS_N));
        r
    }

    #[inline]
    fn carry(&self) -> bool {
        self.status & STATUS_C != 0
    }

    /// Resolves and reads the file operand; returns `(effective address, value)`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn fetch_f(&mut self, op: u16) -> (u16, u8) {
        let f = op as u8;
        if op & 0x100 == 0 {
            if f < 0x80 {
                let ea = u16::from(f);
                return (ea, self.ram[ea as usize]);
            }
            // Direct access-bank SFR (not indirect 0xDB..=0xEF and not PCL 0xF9).
            if !(0xDB..=0xEF).contains(&f) && f != 0xF9 {
                let ea = 0xF00 | u16::from(f);
                return (ea, self.read_sfr(ea));
            }
        } else if self.bsr < 6 {
            let ea = u16::from(self.bsr) << 8 | u16::from(f);
            return (ea, self.ram[ea as usize]);
        }
        let ea = self.ea(f, op & 0x100 != 0);
        self.pcl_latch_inhibit = op & 0x200 != 0 && ea == PCL;
        let v = self.read(ea);
        self.pcl_latch_inhibit = false;
        self.commit_fsr();
        (ea, v)
    }

    /// Resolves the file operand of a write-only instruction.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn dest_f(&mut self, op: u16) -> u16 {
        let f = op as u8;
        if op & 0x100 == 0 {
            if f < 0x80 {
                return u16::from(f);
            }
            if !(0xDB..=0xEF).contains(&f) {
                return 0xF00 | u16::from(f);
            }
        } else if self.bsr < 6 {
            return u16::from(self.bsr) << 8 | u16::from(f);
        }
        let ea = self.ea(f, op & 0x100 != 0);
        self.commit_fsr();
        ea
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn write_fast(&mut self, ea: u16, v: u8) {
        if ea < 0x600 {
            self.ram[ea as usize] = v;
        } else {
            self.write(ea, v);
        }
    }

    /// Stores an ALU result to W (d = 0) or f (d = 1). A flag-affecting result written to
    /// STATUS only updates the flags (§4.11).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn store(&mut self, op: u16, ea: u16, v: u8, flags: u8) {
        if op & 0x200 == 0 {
            self.w = v;
        } else if ea < 0x600 {
            self.ram[ea as usize] = v;
        } else if !(ea == STATUS && flags != 0) {
            self.write(ea, v);
        }
    }

    /// Skips the next instruction; returns the total cycle count (2, or 3 over a
    /// two-word instruction).
    #[inline]
    fn skip(&mut self) -> u64 {
        if is_two_word(self.fetch(self.pc)) {
            self.pc = (self.pc + 4) & PC_MASK;
            3
        } else {
            self.pc = (self.pc + 2) & PC_MASK;
            2
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn skip_if(&mut self, cond: bool) -> u64 {
        if cond { self.skip() } else { 1 }
    }

    /// Second word of a two-word instruction (advances PC).
    #[inline]
    fn word2(&mut self) -> u16 {
        let w = self.fetch(self.pc);
        self.pc = (self.pc + 2) & PC_MASK;
        w
    }

    #[inline]
    fn branch(&mut self, offset: i32) {
        self.pc = (self.pc.wrapping_add_signed(offset * 2)) & PC_MASK;
    }

    fn invalid(&mut self, op: u16, pc: u32) -> u64 {
        self.stats.invalid_opcodes += 1;
        self.stats.first_invalid.get_or_insert((pc, op));
        1
    }

    #[allow(clippy::too_many_lines, clippy::inline_always)]
    #[inline(always)]
    fn exec(&mut self, op: u16, pc: u32) -> u64 {
        let k = op as u8;
        match op >> 8 {
            0x00 => self.exec_misc(op, pc),
            0x01 if op & 0xF0 == 0 => {
                self.bsr = k & 0x0F;
                1
            }
            0x02 | 0x03 => {
                let (_, v) = self.fetch_f(op);
                self.set_prod(u16::from(v) * u16::from(self.w));
                1
            }
            0x04..=0x07 => {
                let (ea, v) = self.fetch_f(op);
                let r = self.sub(v, 1, false);
                self.store(op, ea, r, ALL);
                1
            }
            0x08 => {
                self.w = self.sub(k, self.w, false);
                1
            }
            0x09 => {
                self.w = self.zn(self.w | k);
                1
            }
            0x0A => {
                self.w = self.zn(self.w ^ k);
                1
            }
            0x0B => {
                self.w = self.zn(self.w & k);
                1
            }
            0x0C => {
                self.w = k;
                self.ret();
                2
            }
            0x0D => {
                self.set_prod(u16::from(k) * u16::from(self.w));
                1
            }
            0x0E => {
                self.w = k;
                1
            }
            0x0F => {
                self.w = self.add(self.w, k, false);
                1
            }
            0x10..=0x13 => self.logic(op, |a, b| a | b),
            0x14..=0x17 => self.logic(op, |a, b| a & b),
            0x18..=0x1B => self.logic(op, |a, b| a ^ b),
            0x1C..=0x1F => {
                let (ea, v) = self.fetch_f(op);
                let r = self.zn(!v);
                self.store(op, ea, r, ZN);
                1
            }
            0x20..=0x23 => {
                let (ea, v) = self.fetch_f(op);
                let r = self.add(v, self.w, self.carry());
                self.store(op, ea, r, ALL);
                1
            }
            0x24..=0x27 => {
                let (ea, v) = self.fetch_f(op);
                let r = self.add(v, self.w, false);
                self.store(op, ea, r, ALL);
                1
            }
            0x28..=0x2B => {
                let (ea, v) = self.fetch_f(op);
                let r = self.add(v, 1, false);
                self.store(op, ea, r, ALL);
                1
            }
            0x2C..=0x2F => {
                let (ea, v) = self.fetch_f(op);
                let r = v.wrapping_sub(1);
                self.store(op, ea, r, 0);
                self.skip_if(r == 0)
            }
            0x30..=0x33 => {
                let (ea, v) = self.fetch_f(op);
                let r = v >> 1 | u8::from(self.carry()) << 7;
                self.set_status_bits(STATUS_C, v & 1);
                self.zn(r);
                self.store(op, ea, r, CZN);
                1
            }
            0x34..=0x37 => {
                let (ea, v) = self.fetch_f(op);
                let r = v << 1 | u8::from(self.carry());
                self.set_status_bits(STATUS_C, v >> 7);
                self.zn(r);
                self.store(op, ea, r, CZN);
                1
            }
            0x38..=0x3B => {
                let (ea, v) = self.fetch_f(op);
                self.store(op, ea, v.rotate_left(4), 0);
                1
            }
            0x3C..=0x3F => {
                let (ea, v) = self.fetch_f(op);
                let r = v.wrapping_add(1);
                self.store(op, ea, r, 0);
                self.skip_if(r == 0)
            }
            0x40..=0x43 => {
                let (ea, v) = self.fetch_f(op);
                let r = self.zn(v.rotate_right(1));
                self.store(op, ea, r, ZN);
                1
            }
            0x44..=0x47 => {
                let (ea, v) = self.fetch_f(op);
                let r = self.zn(v.rotate_left(1));
                self.store(op, ea, r, ZN);
                1
            }
            0x48..=0x4B => {
                let (ea, v) = self.fetch_f(op);
                let r = v.wrapping_add(1);
                self.store(op, ea, r, 0);
                self.skip_if(r != 0)
            }
            0x4C..=0x4F => {
                let (ea, v) = self.fetch_f(op);
                let r = v.wrapping_sub(1);
                self.store(op, ea, r, 0);
                self.skip_if(r != 0)
            }
            0x50..=0x53 => {
                let (ea, v) = self.fetch_f(op);
                let r = self.zn(v);
                self.store(op, ea, r, ZN);
                1
            }
            0x54..=0x57 => {
                let (ea, v) = self.fetch_f(op);
                let r = self.sub(self.w, v, !self.carry());
                self.store(op, ea, r, ALL);
                1
            }
            0x58..=0x5B => {
                let (ea, v) = self.fetch_f(op);
                let r = self.sub(v, self.w, !self.carry());
                self.store(op, ea, r, ALL);
                1
            }
            0x5C..=0x5F => {
                let (ea, v) = self.fetch_f(op);
                let r = self.sub(v, self.w, false);
                self.store(op, ea, r, ALL);
                1
            }
            0x60 | 0x61 => {
                let (_, v) = self.fetch_f(op);
                self.skip_if(v < self.w)
            }
            0x62 | 0x63 => {
                let (_, v) = self.fetch_f(op);
                self.skip_if(v == self.w)
            }
            0x64 | 0x65 => {
                let (_, v) = self.fetch_f(op);
                self.skip_if(v > self.w)
            }
            0x66 | 0x67 => {
                let (_, v) = self.fetch_f(op);
                self.skip_if(v == 0)
            }
            0x68 | 0x69 => {
                // ASSUMPTION(ref): write-only instructions (SETF, CLRF, MOVWF) do not
                // perform the Q2 read, so they have no read side effects (RCREG, SSPBUF).
                let ea = self.dest_f(op);
                self.write_fast(ea, 0xFF);
                1
            }
            0x6A | 0x6B => {
                let ea = self.dest_f(op);
                self.set_status_bits(STATUS_Z, STATUS_Z);
                if ea != STATUS {
                    self.write_fast(ea, 0);
                }
                1
            }
            0x6C | 0x6D => {
                let (ea, v) = self.fetch_f(op | 0x200);
                let r = self.sub(0, v, false);
                if ea != STATUS {
                    self.write_fast(ea, r);
                }
                1
            }
            0x6E | 0x6F => {
                let ea = self.dest_f(op);
                self.write_fast(ea, self.w);
                1
            }
            0x70..=0x7F => self.bit_op(op, |v, m| v ^ m),
            0x80..=0x8F => self.bit_op(op, |v, m| v | m),
            0x90..=0x9F => self.bit_op(op, |v, m| v & !m),
            0xA0..=0xAF => {
                let (_, v) = self.fetch_f(op);
                self.skip_if(v & 1 << (op >> 9 & 7) != 0)
            }
            0xB0..=0xBF => {
                let (_, v) = self.fetch_f(op);
                self.skip_if(v & 1 << (op >> 9 & 7) == 0)
            }
            0xC0..=0xCF => {
                let raw_src = op & 0xFFF;
                if raw_src < 0xF80 {
                    let w2 = self.word2();
                    let raw_dst = w2 & 0xFFF;
                    let v = self.ram[raw_src as usize];
                    if raw_dst < 0x600 {
                        self.ram[raw_dst as usize] = v;
                    } else {
                        let dst = self.resolve(raw_dst);
                        self.commit_fsr();
                        self.write(dst, v);
                    }
                    return 2;
                }
                let src = self.resolve(raw_src);
                let v = self.read(src);
                self.commit_fsr();
                let w2 = self.word2();
                let dst = self.resolve(w2 & 0xFFF);
                self.commit_fsr();
                self.write(dst, v);
                2
            }
            0xD0..=0xD7 => {
                let offset = i32::from(((op << 5) as i16) >> 5);
                self.branch(offset);
                // A loop head: fast-forward directly without checking a flag on every op.
                if offset < 0 && self.ff_end != 0 {
                    self.now += 8;
                    let i = (self.pc >> 1) as usize;
                    if i < crate::hex::FLASH_SIZE / 2 && self.loops[i] != crate::loops::Loop::None {
                        self.fast_forward();
                    }
                    return 0;
                }
                2
            }
            0xD8..=0xDF => {
                let ret = self.pc;
                if self.push(ret) {
                    self.branch(i32::from(((op << 5) as i16) >> 5));
                }
                2
            }
            0xE0..=0xE7 => {
                let s = self.status;
                let cond = match op >> 8 & 7 {
                    0 => s & STATUS_Z != 0,
                    1 => s & STATUS_Z == 0,
                    2 => s & STATUS_C != 0,
                    3 => s & STATUS_C == 0,
                    4 => s & STATUS_OV != 0,
                    5 => s & STATUS_OV == 0,
                    6 => s & STATUS_N != 0,
                    _ => s & STATUS_N == 0,
                };
                if cond {
                    self.branch(i32::from(k as i8));
                    2
                } else {
                    1
                }
            }
            0xEC | 0xED => {
                let w2 = self.word2();
                let target = (u32::from(w2 & 0xFFF) << 8 | u32::from(k)) << 1;
                if op & 0x100 != 0 {
                    self.shadow = [self.w, self.status, self.bsr];
                }
                if self.push(self.pc) {
                    self.pc = target & PC_MASK;
                }
                2
            }
            0xEE if op & 0xC0 == 0 && op & 0x30 != 0x30 => {
                let w2 = self.word2();
                let n = usize::from(op >> 4 & 3);
                self.fsr[n] = (op & 0x0F) << 8 | (w2 & 0xFF);
                2
            }
            0xEF => {
                let w2 = self.word2();
                self.pc = ((u32::from(w2 & 0xFFF) << 8 | u32::from(k)) << 1) & PC_MASK;
                2
            }
            0xF0..=0xFF => 1,
            _ => self.invalid(op, pc),
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn logic(&mut self, op: u16, f: impl FnOnce(u8, u8) -> u8) -> u64 {
        let (ea, v) = self.fetch_f(op);
        let r = self.zn(f(v, self.w));
        self.store(op, ea, r, ZN);
        1
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn bit_op(&mut self, op: u16, f: impl FnOnce(u8, u8) -> u8) -> u64 {
        let mask = 1 << (op >> 9 & 7);
        // Bit operations always write f back (d is part of the bit number).
        let (ea, v) = self.fetch_f(op | 0x200);
        self.write_fast(ea, f(v, mask));
        1
    }

    fn set_prod(&mut self, p: u16) {
        self.ram[PRODH as usize] = (p >> 8) as u8;
        self.ram[PRODL as usize] = p as u8;
    }

    fn ret(&mut self) {
        if let Some(a) = self.pop() {
            self.pc = a & PC_MASK;
        }
    }

    fn exec_misc(&mut self, op: u16, pc: u32) -> u64 {
        match op {
            0x0000 => 1,
            0x0003 => {
                if self.any_enabled_flag() {
                    // An enabled interrupt condition already holds: SLEEP is a NOP.
                    return 1;
                }
                self.ram[RCON as usize] = (self.ram[RCON as usize] | RCON_TO) & !RCON_PD;
                self.clear_wdt();
                self.enter_sleep();
                1
            }
            0x0004 => {
                self.ram[RCON as usize] |= RCON_TO | RCON_PD;
                self.clear_wdt();
                1
            }
            0x0005 => {
                self.push(self.pc);
                1
            }
            0x0006 => {
                self.pop();
                1
            }
            0x0007 => {
                let mut w = u16::from(self.w);
                if w & 0x0F > 9 || self.status & STATUS_DC != 0 {
                    w += 6;
                }
                if (w >> 4) > 9 || self.carry() {
                    w += 0x60;
                }
                // ASSUMPTION(DS39564C DAW): C is set on a decimal carry and otherwise left
                // unchanged.
                if w > 0xFF {
                    self.status |= STATUS_C;
                }
                self.w = w as u8;
                1
            }
            0x0008..=0x000B => {
                if op == 0x000B {
                    self.tblptr = (self.tblptr + 1) & 0x3F_FFFF;
                }
                self.tablat = self.read_program_byte(self.tblptr);
                self.table_post(op);
                2
            }
            0x000C..=0x000F => {
                if op == 0x000F {
                    self.tblptr = (self.tblptr + 1) & 0x3F_FFFF;
                }
                self.table_write(self.tblptr, self.tablat);
                self.table_post(op);
                2
            }
            0x0010 | 0x0011 => {
                self.ret();
                if op & 1 != 0 {
                    self.restore_shadows();
                }
                let ic = self.ram[INTCON as usize];
                // ASSUMPTION(ref): with IPEN = 1, RETFIE re-enables GIEH if it is clear
                // (returning from a high-priority ISR), otherwise GIEL.
                let bit = if self.ram[RCON as usize] & RCON_IPEN == 0 || ic & INTCON_GIEH == 0 {
                    INTCON_GIEH
                } else {
                    INTCON_GIEL
                };
                self.ram[INTCON as usize] = ic | bit;
                self.update_irq();
                2
            }
            0x0012 | 0x0013 => {
                self.ret();
                if op & 1 != 0 {
                    self.restore_shadows();
                }
                2
            }
            0x00FF => {
                self.reset(ResetKind::Instruction);
                1
            }
            _ => self.invalid(op, pc),
        }
    }

    fn restore_shadows(&mut self) {
        let [w, s, b] = self.shadow;
        self.w = w;
        self.status = s;
        self.bsr = b;
    }

    fn table_post(&mut self, op: u16) {
        self.tblptr = match op & 3 {
            1 => self.tblptr + 1,
            2 => self.tblptr.wrapping_sub(1),
            _ => self.tblptr,
        } & 0x3F_FFFF;
    }
}
