//! Multiplier/accumulator: AMF `0x01`–`0x0F`, rounding, and `SAT MR/SR`.
//!
//! The 40-bit result goes to MR or SR (Z bit of the instruction); the returned
//! overflow bit is MV for an MR destination and SV for an SR destination
//! (ISR p3-7, HWR p2-34). Which register and which flag is the caller's business.

use super::{Acc40, ICNTL_BIASRND, Mstat};

/// Whether `(RND)` rounds in integer mode (`M_MODE = 1`). See module open question 1
/// in [`crate::units`]: ISR p3-3 implies yes, HWR p2-33 says no.
pub const RND_IN_INTEGER_MODE: bool = true;

/// Multiplier mode bits gathered from MSTAT and ICNTL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MacMode {
    /// `MSTAT.M_MODE`: integer 16.0 (true) vs fractional 1.15 (false).
    pub integer: bool,
    /// `ICNTL.BIASRND`: biased (true) vs unbiased (false) rounding.
    pub biased: bool,
}

impl MacMode {
    /// Extracts the mode from raw MSTAT and ICNTL values.
    #[must_use]
    pub const fn from_regs(mstat: Mstat, icntl: u16) -> Self {
        Self {
            integer: mstat.has(Mstat::M_MODE),
            biased: icntl & ICNTL_BIASRND != 0,
        }
    }
}

/// Rounds a 40-bit value at the bit 15/16 boundary (ISR p3-4/3-5, HWR p2-15–2-17).
///
/// Adds 1 at bit 15. In unbiased mode, when the low 16 bits were exactly 0x8000
/// (the midpoint), bit 16 of the result is forced to 0, so the upper part rounds to
/// even. In biased mode the midpoint always rounds up. Bits 15:0 of the result are
/// the raw adder output (ISR Table 3-1).
///
/// # Examples
/// ```
/// use adsp219x::units::{Acc40, round};
/// let mr = Acc40::from_parts(0, 0x0000, 0x8000);
/// assert_eq!(round(mr, false), Acc40::from_parts(0, 0x0000, 0x0000)); // unbiased
/// assert_eq!(round(mr, true), Acc40::from_parts(0, 0x0001, 0x0000)); // biased
/// ```
#[must_use]
pub const fn round(acc: Acc40, biased: bool) -> Acc40 {
    let sum = Acc40::new(acc.value() + 0x8000);
    if !biased && acc.r0() == 0x8000 {
        Acc40::new(sum.value() & !0x1_0000)
    } else {
        sum
    }
}

/// `SAT MR` / `SAT SR` (ISR p3-21, HWR p2-35).
///
/// If bits 39:31 are not all equal, saturates to `00:7FFF:FFFF` (bit 39 = 0) or
/// `FF:8000:0000` (bit 39 = 1); otherwise the value is unchanged (R2 re-sign-extended,
/// which [`Acc40`] does implicitly). No status flags are affected.
#[must_use]
pub const fn sat(acc: Acc40) -> Acc40 {
    match (acc.overflows(), acc.value() < 0) {
        (false, _) => acc,
        (true, false) => Acc40::new(0x7FFF_FFFF),
        (true, true) => Acc40::new(-0x8000_0000),
    }
}

/// Executes MAC function `amf` (`0x01`–`0x0F`, ISR Table 8-2) with X = `x`, Y = `y`.
///
/// `acc` is the current value of the destination register (MR or SR), used by the
/// accumulate forms. Returns the new 40-bit value and the overflow flag (MV or SV).
///
/// Rules applied:
/// - Operand formats SS/SU/US/UU: S = two's complement, U = unsigned (ISR p3-4).
///   `(RND)` forms (AMF 1–3) treat both operands as signed (ISR p3-3).
/// - Fractional mode (`M_MODE = 0`): the product is shifted left one bit before
///   accumulation, for every format (ISR p3-6, HWR p2-13, p2-32). Integer mode: no
///   shift (HWR p2-14).
/// - The product (or `acc ± product`) is formed in a 40-bit adder and wraps at 40 bits
///   (HWR p2-14).
/// - `(RND)`: the 40-bit adder result is rounded by [`round`] (ISR p3-4). Also applies
///   in integer mode unless [`RND_IN_INTEGER_MODE`] is false.
/// - Overflow: bits 39:31 of the result not all equal (ISR p3-22, HWR p2-35).
/// - `MR = 0` and `MR = MR (RND)` are just `X*0` and `MR + X*0 (RND)` (ISR p3-17,
///   p3-19), so they need no special case.
///
/// # Panics
/// If `amf` is not a MAC function (`0x01..=0x0F`).
///
/// # Examples
/// `-1.0 * -1.0` in 1.15 overflows to `+1.0` (`00:8000:0000`):
/// ```
/// use adsp219x::units::{mac, Acc40, MacMode};
/// let (mr, mv) = mac(0x04, 0x8000, 0x8000, Acc40::ZERO, MacMode::default());
/// assert_eq!(mr, Acc40::from_parts(0, 0x8000, 0));
/// assert!(mv);
/// ```
#[must_use]
#[allow(clippy::cast_possible_wrap)]
pub fn mac(amf: u8, x: u16, y: u16, acc: Acc40, mode: MacMode) -> (Acc40, bool) {
    assert!(
        (0x01..=0x0F).contains(&amf),
        "AMF {amf:#04x} is not a MAC function"
    );
    let rnd = amf <= 0x03;
    // Format bits (AMF 4–15): bit 1 = X unsigned, bit 0 = Y unsigned (SS, SU, US, UU).
    let (x_unsigned, y_unsigned) = if rnd {
        (false, false)
    } else {
        (amf & 2 != 0, amf & 1 != 0)
    };
    let xv = if x_unsigned {
        i64::from(x)
    } else {
        i64::from(x as i16)
    };
    let yv = if y_unsigned {
        i64::from(y)
    } else {
        i64::from(y as i16)
    };
    let product = (xv * yv) << u8::from(!mode.integer);

    let op = if rnd { amf } else { amf >> 2 };
    let result = Acc40::new(match op {
        1 => product,
        2 => acc.value() + product,
        _ => acc.value() - product,
    });
    let result = if rnd && (RND_IN_INTEGER_MODE || !mode.integer) {
        round(result, mode.biased)
    } else {
        result
    };
    (result, result.overflows())
}
