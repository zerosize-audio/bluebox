//! Barrel shifter: LSHIFT, ASHIFT, NORM, EXP, EXPADJ (SF codes, ISR Table 8-6).
//!
//! The shifter array is a 16×40 barrel shifter (HWR p2-56). The 16-bit input is placed
//! in the 40-bit output field according to a signed shift code C and a HI/LO reference
//! (HWR Figure 2-15, p2-59): with HI the input LSB lands at bit `16 + C`, with LO at bit
//! `C`. Bits to the right are zero-filled, bits to the left take the *extension bit* X;
//! bits pushed past bit 39 or bit 0 are dropped.

use super::{Acc40, Astat};

/// Shifter-visible machine state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShifterState {
    /// 40-bit shifter result register.
    pub sr: Acc40,
    /// Shift exponent; shifter ops use the low 8 bits (ISR Table 4-1).
    pub se: u16,
    /// Block exponent; EXPADJ uses the low 5 bits (ISR Table 4-1, HWR p2-57).
    pub sb: u16,
    /// Only SS and SV are ever changed.
    pub astat: Astat,
}

/// Places `x` in the 40-bit field with its LSB at bit `pos`, extension bit `ext` to the
/// left and zeros to the right (HWR Figure 2-15).
fn place(x: u16, ext: bool, pos: i32) -> Acc40 {
    let v = i64::from(x) | if ext { !0xFFFF } else { 0 };
    match pos {
        40.. => Acc40::ZERO,
        0.. => Acc40::new(v << pos),
        _ => Acc40::new(v >> (-pos).min(63)),
    }
}

/// HI-mode exponent: minus the number of redundant sign bits, `0..=-15`
/// (HWR Figure 2-16, ISR p4-4).
#[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
const fn exp_hi(x: u16) -> i16 {
    let lead = if x & 0x8000 != 0 {
        (!x).leading_zeros()
    } else {
        x.leading_zeros()
    };
    1 - lead as i16
}

/// LO-mode exponent with `sign` (= SS) as the sign of the full number:
/// `-15 - (number of leading bits equal to sign)`, `-15..=-31` (HWR Figure 2-16).
#[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
const fn exp_lo(x: u16, sign: bool) -> i16 {
    let lead = if sign {
        (!x).leading_zeros()
    } else {
        x.leading_zeros()
    };
    -15 - lead as i16
}

/// Sign-extends the low `bits` of `v`.
#[allow(clippy::cast_possible_wrap)]
const fn sext(v: u16, bits: u32) -> i16 {
    ((v << (16 - bits)) as i16) >> (16 - bits)
}

/// Executes shifter function `sf` (`0x0`–`0xF`, ISR Table 8-6) on input `x`.
///
/// `imm` is the Type 15 immediate shift code; when `None` the code comes from SE.
/// Rules applied (all citations ISR ch. 4 / HWR pp2-40–2-62):
/// - **LSHIFT** (SF 0–3): code C = SE (or imm), X = 0 (ISR p4-11).
/// - **ASHIFT** (SF 4–7): C = SE (or imm), X = MSB of input (ISR p4-7).
/// - **NORM** (SF 8–B): C = −SE (HWR p2-58); with an immediate, C = imm (ISR p4-17).
///   X = AC when SE = +1 under HI (HWR p2-49 note), else the input MSB under HI and 0
///   under LO (see open question 7 in [`crate::units`]).
/// - `(HI)` references SR1 (LSB at bit 16 + C), `(LO)` references SR0 (HWR p2-58).
/// - `SR OR`: the array output is OR-ed with the old SR (HWR p2-58/59).
/// - SV = bits 39:31 of the new SR not all equal ("MSB of SR1 does not match the eight
///   LSBs of SR2", HWR p2-54). SS unaffected.
/// - **EXP** (SF C/D/E): HI → SE = −(redundant sign bits), SS = input MSB. HIX → as HI
///   if AV = 0; if AV = 1, SE = +1 and SS = inverted MSB. LO → only if SE = −15, SE =
///   LO exponent using SS as the sign; SS unchanged (HWR p2-60, Figure 2-16, Table 2-8).
///   SE is written sign-extended to 16 bits (HWR p2-57). SV unaffected.
/// - **EXPADJ** (SF F): HI-mode exponent; SB is replaced only if the new exponent is
///   greater than the 5-bit SB value (ISR p4-23/24, HWR p2-42). No flags.
///
/// # Panics
/// If `sf > 0xF`.
///
/// # Examples
/// HWR p2-44: `SR = ASHIFT SI BY -5 (HI)` with SI = 0xB6A3.
/// ```
/// use adsp219x::units::{shift, Acc40, ShifterState};
/// let out = shift(0x4, 0xB6A3, Some(-5), ShifterState::default());
/// assert_eq!(out.sr.bits(), 0xFF_FDB5_1800);
/// ```
#[must_use]
#[allow(clippy::cast_sign_loss)]
pub fn shift(sf: u8, x: u16, imm: Option<i8>, st: ShifterState) -> ShifterState {
    assert!(sf <= 0xF, "SF {sf:#x} out of range");
    let se8 = sext(st.se, 8);
    let msb = x & 0x8000 != 0;
    let astat = st.astat;
    match sf {
        0x0..=0xB => {
            let hi = sf & 2 == 0;
            let or = sf & 1 != 0;
            let (code, ext) = match sf >> 2 {
                0 => (imm.map_or(se8, i16::from), false),
                1 => (imm.map_or(se8, i16::from), msb),
                _ => {
                    let ext = hi
                        && if se8 == 1 && imm.is_none() {
                            astat.has(Astat::AC)
                        } else {
                            msb
                        };
                    (imm.map_or(-se8, i16::from), ext)
                }
            };
            let placed = place(x, ext, i32::from(code) + if hi { 16 } else { 0 });
            let sr = if or {
                Acc40::new((placed.bits() | st.sr.bits()).cast_signed())
            } else {
                placed
            };
            ShifterState {
                sr,
                astat: astat.with(Astat::SV, sr.overflows()),
                ..st
            }
        }
        0xC | 0xD => {
            let (e, ss) = if sf == 0xD && astat.has(Astat::AV) {
                (1, !msb)
            } else {
                (exp_hi(x), msb)
            };
            ShifterState {
                se: e as u16,
                astat: astat.with(Astat::SS, ss),
                ..st
            }
        }
        0xE if se8 == -15 => ShifterState {
            se: exp_lo(x, astat.has(Astat::SS)) as u16,
            ..st
        },
        0xE => st,
        _ => {
            let e = exp_hi(x);
            if e > sext(st.sb, 5) {
                ShifterState { sb: e as u16, ..st }
            } else {
                st
            }
        }
    }
}
