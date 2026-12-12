//! A minimal PIC18 instruction encoder, for tests and hand-written programs.
//!
//! File-register instructions take `f` (8-bit file address), `d` ([`W`] or [`F`]) and `a`
//! ([`ACCESS`] or [`BANKED`]). Two-word instructions return `[u16; 2]`. Branch offsets
//! are in instruction words relative to the next instruction (`bra(-1)` loops forever).
//!
//! # Examples
//!
//! ```
//! use pic18::asm::*;
//!
//! assert_eq!(movlw(0x55), 0x0E55);
//! assert_eq!(addwf(0x20, F, ACCESS), 0x2620);
//! assert_eq!(goto(0x5C5A), [0xEF2D, 0xF02E]);
//! ```

#![allow(missing_docs, clippy::must_use_candidate)]

/// Destination W.
pub const W: bool = false;
/// Destination f.
pub const F: bool = true;
/// Access bank.
pub const ACCESS: bool = false;
/// BSR-selected bank.
pub const BANKED: bool = true;

const fn fda(base: u16, f: u8, d: bool, a: bool) -> u16 {
    base | (d as u16) << 9 | (a as u16) << 8 | f as u16
}

const fn fa(base: u16, f: u8, a: bool) -> u16 {
    base | (a as u16) << 8 | f as u16
}

const fn fba(base: u16, f: u8, b: u8, a: bool) -> u16 {
    base | ((b & 7) as u16) << 9 | (a as u16) << 8 | f as u16
}

pub const fn addwf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x2400, f, d, a)
}
pub const fn addwfc(f: u8, d: bool, a: bool) -> u16 {
    fda(0x2000, f, d, a)
}
pub const fn andwf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x1400, f, d, a)
}
pub const fn clrf(f: u8, a: bool) -> u16 {
    fa(0x6A00, f, a)
}
pub const fn comf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x1C00, f, d, a)
}
pub const fn cpfseq(f: u8, a: bool) -> u16 {
    fa(0x6200, f, a)
}
pub const fn cpfsgt(f: u8, a: bool) -> u16 {
    fa(0x6400, f, a)
}
pub const fn cpfslt(f: u8, a: bool) -> u16 {
    fa(0x6000, f, a)
}
pub const fn decf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x0400, f, d, a)
}
pub const fn decfsz(f: u8, d: bool, a: bool) -> u16 {
    fda(0x2C00, f, d, a)
}
pub const fn dcfsnz(f: u8, d: bool, a: bool) -> u16 {
    fda(0x4C00, f, d, a)
}
pub const fn incf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x2800, f, d, a)
}
pub const fn incfsz(f: u8, d: bool, a: bool) -> u16 {
    fda(0x3C00, f, d, a)
}
pub const fn infsnz(f: u8, d: bool, a: bool) -> u16 {
    fda(0x4800, f, d, a)
}
pub const fn iorwf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x1000, f, d, a)
}
pub const fn movf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x5000, f, d, a)
}
pub const fn movwf(f: u8, a: bool) -> u16 {
    fa(0x6E00, f, a)
}
pub const fn mulwf(f: u8, a: bool) -> u16 {
    fa(0x0200, f, a)
}
pub const fn negf(f: u8, a: bool) -> u16 {
    fa(0x6C00, f, a)
}
pub const fn rlcf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x3400, f, d, a)
}
pub const fn rlncf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x4400, f, d, a)
}
pub const fn rrcf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x3000, f, d, a)
}
pub const fn rrncf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x4000, f, d, a)
}
pub const fn setf(f: u8, a: bool) -> u16 {
    fa(0x6800, f, a)
}
pub const fn subfwb(f: u8, d: bool, a: bool) -> u16 {
    fda(0x5400, f, d, a)
}
pub const fn subwf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x5C00, f, d, a)
}
pub const fn subwfb(f: u8, d: bool, a: bool) -> u16 {
    fda(0x5800, f, d, a)
}
pub const fn swapf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x3800, f, d, a)
}
pub const fn tstfsz(f: u8, a: bool) -> u16 {
    fa(0x6600, f, a)
}
pub const fn xorwf(f: u8, d: bool, a: bool) -> u16 {
    fda(0x1800, f, d, a)
}

pub const fn bcf(f: u8, b: u8, a: bool) -> u16 {
    fba(0x9000, f, b, a)
}
pub const fn bsf(f: u8, b: u8, a: bool) -> u16 {
    fba(0x8000, f, b, a)
}
pub const fn btfsc(f: u8, b: u8, a: bool) -> u16 {
    fba(0xB000, f, b, a)
}
pub const fn btfss(f: u8, b: u8, a: bool) -> u16 {
    fba(0xA000, f, b, a)
}
pub const fn btg(f: u8, b: u8, a: bool) -> u16 {
    fba(0x7000, f, b, a)
}

/// MOVFF with 12-bit source and destination addresses.
pub const fn movff(src: u16, dst: u16) -> [u16; 2] {
    [0xC000 | (src & 0xFFF), 0xF000 | (dst & 0xFFF)]
}

const fn bcc(cc: u16, n: i8) -> u16 {
    0xE000 | cc << 8 | (n as u8) as u16
}

pub const fn bz(n: i8) -> u16 {
    bcc(0, n)
}
pub const fn bnz(n: i8) -> u16 {
    bcc(1, n)
}
pub const fn bc(n: i8) -> u16 {
    bcc(2, n)
}
pub const fn bnc(n: i8) -> u16 {
    bcc(3, n)
}
pub const fn bov(n: i8) -> u16 {
    bcc(4, n)
}
pub const fn bnov(n: i8) -> u16 {
    bcc(5, n)
}
pub const fn bn(n: i8) -> u16 {
    bcc(6, n)
}
pub const fn bnn(n: i8) -> u16 {
    bcc(7, n)
}

/// BRA with an 11-bit signed word offset.
pub const fn bra(n: i16) -> u16 {
    0xD000 | (n as u16 & 0x7FF)
}

/// RCALL with an 11-bit signed word offset.
pub const fn rcall(n: i16) -> u16 {
    0xD800 | (n as u16 & 0x7FF)
}

/// CALL to byte address `addr`; `fast` saves W, STATUS, BSR in the shadow registers.
pub const fn call(addr: u32, fast: bool) -> [u16; 2] {
    let k = addr >> 1;
    [
        0xEC00 | (fast as u16) << 8 | (k & 0xFF) as u16,
        0xF000 | ((k >> 8) & 0xFFF) as u16,
    ]
}

/// GOTO byte address `addr`.
pub const fn goto(addr: u32) -> [u16; 2] {
    let k = addr >> 1;
    [
        0xEF00 | (k & 0xFF) as u16,
        0xF000 | ((k >> 8) & 0xFFF) as u16,
    ]
}

/// LFSR `n` (0..=2) with a 12-bit literal.
pub const fn lfsr(n: u8, k: u16) -> [u16; 2] {
    [
        0xEE00 | ((n & 3) as u16) << 4 | (k >> 8 & 0xF),
        0xF000 | (k & 0xFF),
    ]
}

pub const NOP: u16 = 0x0000;
pub const SLEEP: u16 = 0x0003;
pub const CLRWDT: u16 = 0x0004;
pub const PUSH: u16 = 0x0005;
pub const POP: u16 = 0x0006;
pub const DAW: u16 = 0x0007;
pub const TBLRD: u16 = 0x0008;
pub const TBLRD_POSTINC: u16 = 0x0009;
pub const TBLRD_POSTDEC: u16 = 0x000A;
pub const TBLRD_PREINC: u16 = 0x000B;
pub const TBLWT: u16 = 0x000C;
pub const TBLWT_POSTINC: u16 = 0x000D;
pub const TBLWT_POSTDEC: u16 = 0x000E;
pub const TBLWT_PREINC: u16 = 0x000F;
pub const RESET: u16 = 0x00FF;

pub const fn retfie(fast: bool) -> u16 {
    0x0010 | fast as u16
}
pub const fn ret(fast: bool) -> u16 {
    0x0012 | fast as u16
}
pub const fn movlb(k: u8) -> u16 {
    0x0100 | (k & 0xF) as u16
}
pub const fn addlw(k: u8) -> u16 {
    0x0F00 | k as u16
}
pub const fn andlw(k: u8) -> u16 {
    0x0B00 | k as u16
}
pub const fn iorlw(k: u8) -> u16 {
    0x0900 | k as u16
}
pub const fn movlw(k: u8) -> u16 {
    0x0E00 | k as u16
}
pub const fn mullw(k: u8) -> u16 {
    0x0D00 | k as u16
}
pub const fn retlw(k: u8) -> u16 {
    0x0C00 | k as u16
}
pub const fn sublw(k: u8) -> u16 {
    0x0800 | k as u16
}
pub const fn xorlw(k: u8) -> u16 {
    0x0A00 | k as u16
}

/// Flattens a program made of one- and two-word instructions.
///
/// # Examples
///
/// ```
/// use pic18::asm::{self, program};
///
/// let p = program([asm::movlw(1).into(), asm::goto(0).into()]);
/// assert_eq!(p.len(), 3);
/// ```
pub fn program<const N: usize>(items: [Insn; N]) -> Vec<u16> {
    items.iter().flat_map(|i| i.words()).collect()
}

/// A one- or two-word instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Insn {
    /// Single word.
    One(u16),
    /// Two words.
    Two([u16; 2]),
}

impl Insn {
    fn words(self) -> impl Iterator<Item = u16> {
        let (a, b) = match self {
            Self::One(w) => (w, None),
            Self::Two([w1, w2]) => (w1, Some(w2)),
        };
        std::iter::once(a).chain(b)
    }
}

impl From<u16> for Insn {
    fn from(w: u16) -> Self {
        Self::One(w)
    }
}

impl From<[u16; 2]> for Insn {
    fn from(w: [u16; 2]) -> Self {
        Self::Two(w)
    }
}
