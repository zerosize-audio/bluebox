//! ALU: 16-bit arithmetic/logic (AMF `0x10`–`0x1F`) and the DIVS/DIVQ divide primitives.
//!
//! Flag definitions (HWR Table 2-5, p2-20; ISR Table 1-2, p1-4):
//! - AZ = result is zero; AN = result bit 15.
//! - AC = carry out of the most significant adder stage.
//! - AV = XOR of the carry outputs of the two most significant adder stages.
//! - AS = sign of the X input, ABS only; AQ = quotient bit, DIVS/DIVQ only.
//!
//! Per-instruction flag effects follow HWR Table 2-6 (p2-21/22) and the "Status Flags"
//! boxes of ISR chapter 2. MV, SS and SV are never touched by the ALU.

use super::{Astat, Mstat};

/// Where an ALU result goes. Only AR is subject to `AR_SAT` (HWR p2-13 note).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AluDest {
    Ar,
    Af,
    /// `NONE = <ALU op>`: status only (ISR p2-46).
    None,
}

/// Adder output: 16-bit result with carry-out and overflow.
struct Sum {
    r: u16,
    ac: bool,
    av: bool,
}

/// One pass through the 16-bit adder: `a + b + cin`, with AC = carry out of bit 15 and
/// AV = carry into bit 15 XOR carry out of bit 15 (HWR Table 2-5).
fn add(a: u16, b: u16, cin: bool) -> Sum {
    let c = u32::from(cin);
    let full = u32::from(a) + u32::from(b) + c;
    let into15 = ((u32::from(a & 0x7FFF) + u32::from(b & 0x7FFF) + c) >> 15) != 0;
    let ac = full >> 16 != 0;
    #[allow(clippy::cast_possible_truncation)]
    Sum {
        r: full as u16,
        ac,
        av: into15 != ac,
    }
}

/// A logic result: AV and AC cleared ("**" in HWR Table 2-6).
const fn logic(r: u16) -> Sum {
    Sum {
        r,
        ac: false,
        av: false,
    }
}

/// Executes ALU function `amf` (`0x10`–`0x1F`, ISR Table 8-2) on X = `x`, Y = `y`.
///
/// The carry-in for the `+C` / `+C-1` forms is `astat`'s AC. Returns the value written
/// to `dest` (after saturation when `dest` is AR) and the updated ASTAT.
///
/// Rules applied:
/// - `X+Y(+C)`, `X-Y(+C-1)`, `Y-X(+C-1)`, `-Y`, `Y+1`, `Y-1`: binary addition through
///   the adder, subtraction as `a + !b + 1` (or `+ C` for the borrow forms), ISR p2-10,
///   p2-14. AZ, AN, AV, AC updated (ISR p2-6, p2-10, p2-14, p2-32, p2-35).
/// - `PASS Y`, `NOT X/Y`, `AND/OR/XOR` (incl. TSTBIT/SETBIT/CLRBIT/TGLBIT, which are
///   AND/OR/XOR with a Type 9 constant, ISR p2-19): AZ, AN updated; AV, AC cleared
///   (ISR p2-17, p2-23, p2-26).
/// - `ABS X`: result `|x|` (0x8000 stays 0x8000); AZ; AN = AV = (x == 0x8000);
///   AC cleared; AS = sign of X (ISR p2-29).
/// - `AV_LATCH` (MSTAT bit 2): AV is sticky — once set it stays set until written
///   explicitly (HWR p2-12, ISR Table 1-6).
/// - `AR_SAT` (MSTAT bit 3): when `dest` is AR and this operation overflowed, the
///   result becomes 0x7FFF (AC = 0) or 0x8000 (AC = 1) (HWR Table 2-4, p2-13). AF and
///   `NONE` wrap. See the module-level open questions 3 and 4.
///
/// # Panics
/// If `amf` is not an ALU function (`0x10..=0x1F`).
///
/// # Examples
/// ```
/// use adsp219x::units::{alu, AluDest, Astat, Mstat};
/// let (r, st) = alu(0x13, 0x7FFF, 0x0001, Astat(0), Mstat(Mstat::AR_SAT), AluDest::Ar);
/// assert_eq!(r, 0x7FFF); // saturated
/// assert!(st.has(Astat::AV) && !st.has(Astat::AC));
/// ```
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn alu(amf: u8, x: u16, y: u16, astat: Astat, mstat: Mstat, dest: AluDest) -> (u16, Astat) {
    let c = astat.has(Astat::AC);
    let s = match amf {
        0x10 => logic(y),
        0x11 => add(y, 1, false),
        0x12 => add(x, y, c),
        0x13 => add(x, y, false),
        0x14 => logic(!y),
        0x15 => add(0, !y, true),
        0x16 => add(x, !y, c),
        0x17 => add(x, !y, true),
        0x18 => add(y, 0xFFFF, false),
        0x19 => add(y, !x, true),
        0x1A => add(y, !x, c),
        0x1B => logic(!x),
        0x1C => logic(x & y),
        0x1D => logic(x | y),
        0x1E => logic(x ^ y),
        0x1F => {
            let r = if x & 0x8000 != 0 { x.wrapping_neg() } else { x };
            Sum {
                r,
                ac: false,
                av: x == 0x8000,
            }
        }
        _ => panic!("AMF {amf:#04x} is not an ALU function"),
    };

    let latched = mstat.has(Mstat::AV_LATCH) && astat.has(Astat::AV);
    let mut out = astat
        .with(Astat::AZ, s.r == 0)
        .with(Astat::AN, s.r & 0x8000 != 0)
        .with(Astat::AV, s.av || latched)
        .with(Astat::AC, s.ac);
    if amf == 0x1F {
        out = out.with(Astat::AS, x & 0x8000 != 0);
    }

    let r = if dest == AluDest::Ar && mstat.has(Mstat::AR_SAT) && s.av {
        if s.ac { 0x8000 } else { 0x7FFF }
    } else {
        s.r
    };
    (r, out)
}

/// State touched by the divide primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DivState {
    /// Partial remainder (upper dividend half).
    pub af: u16,
    /// Lower dividend half, shifting into the quotient.
    pub ay0: u16,
    /// Input ASTAT with only AQ changed (ISR p2-39: AQ is the sole affected flag).
    pub astat: Astat,
}

/// Shifts `AF:AY0` left by one with `r` as the new upper half and `q` into the LSB of
/// AY0: "the upper 15 bits of AF are loaded with the lower 15 R bits … the MSB of AY0
/// shifts into the LSB of AF" (HWR p2-26).
const fn shift_in(r: u16, ay0: u16, q: bool, astat: Astat, aq: bool) -> DivState {
    DivState {
        af: (r << 1) | (ay0 >> 15),
        ay0: (ay0 << 1) | q as u16,
        astat: astat.with(Astat::AQ, aq),
    }
}

/// `DIVS Y, X`: computes the quotient sign (HWR p2-26, Figure 2-9; ISR p2-41).
///
/// `y` is the upper dividend half (AY1 or AF), `x` the divisor, `ay0` the lower
/// dividend half. AQ = sign(Y) XOR sign(X); the ALU passes Y (R = Y), and `AF:AY0` is
/// shifted left one bit with AQ entering the LSB of AY0.
#[must_use]
pub const fn divs(y: u16, x: u16, ay0: u16, astat: Astat) -> DivState {
    let aq = (y ^ x) & 0x8000 != 0;
    shift_in(y, ay0, aq, astat, aq)
}

/// `DIVQ X`: one non-restoring quotient step (HWR p2-27, Figure 2-10; ISR p2-41).
///
/// R = AF + X if AQ = 1, else AF − X. New AQ = MSB(X) XOR MSB(R); the quotient bit
/// shifted into AY0 is NOT AQ; `AF:AY0` is shifted left with R as the upper half.
///
/// # Examples
/// Unsigned `0x0002_0000 / 3` (16 × DIVQ from AQ = 0); the quotient format is
/// `(NL−DL+1).(NR−DR−1)`, i.e. `N / (2·D)` for integers (ISR p2-42):
/// ```
/// use adsp219x::units::{divq, Astat, DivState};
/// let mut s = DivState { af: 0x0002, ay0: 0x0000, astat: Astat(0) };
/// for _ in 0..16 { s = divq(3, s.af, s.ay0, s.astat); }
/// assert_eq!(s.ay0, (0x0002_0000u32 / 6) as u16);
/// ```
#[must_use]
pub const fn divq(x: u16, af: u16, ay0: u16, astat: Astat) -> DivState {
    let r = if astat.has(Astat::AQ) {
        af.wrapping_add(x)
    } else {
        af.wrapping_sub(x)
    };
    let aq = (x ^ r) & 0x8000 != 0;
    shift_in(r, ay0, !aq, astat, aq)
}
