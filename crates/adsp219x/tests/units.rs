//! Computational-unit tests: worked examples from the ISR/HWR plus exhaustive-ish
//! property checks against plain integer models.

// Bit-level test vectors: reinterpreting casts between widths are the point.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use adsp219x::units::{
    Acc40, AluDest, Astat, DivState, MacMode, Mstat, ShifterState, alu, divq, divs, mac, round,
    sat, shift,
};

/// Deterministic xorshift64 stream of 16-bit values, biased towards edge cases.
fn samples(n: usize) -> impl Iterator<Item = u16> {
    const EDGES: [u16; 10] = [
        0, 1, 2, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF, 0x4000,
    ];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    EDGES.into_iter().chain((0..n).map(move |_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 24) as u16
    }))
}

fn pairs() -> impl Iterator<Item = (u16, u16)> {
    samples(60).flat_map(|x| samples(60).map(move |y| (x, y)))
}

const fn s16(v: u16) -> i32 {
    v as i16 as i32
}

/// Flags outside the ALU's reach, set to make sure they survive.
const FOREIGN: u16 = Astat::MV | Astat::SS | Astat::SV | Astat::AQ | Astat::AS;

fn run(amf: u8, x: u16, y: u16, astat: u16) -> (u16, Astat) {
    alu(amf, x, y, Astat(astat), Mstat(0), AluDest::Af)
}

fn assert_arith(amf: u8, x: u16, y: u16, c: bool, math: i32, carry: bool) {
    let (r, st) = run(amf, x, y, FOREIGN | if c { Astat::AC } else { 0 });
    let what = format!("amf {amf:#x} x {x:#06x} y {y:#06x} c {c}");
    assert_eq!(r, math as u16, "{what}");
    assert_eq!(st.has(Astat::AZ), r == 0, "{what}");
    assert_eq!(st.has(Astat::AN), r & 0x8000 != 0, "{what}");
    assert_eq!(
        st.has(Astat::AV),
        !(-0x8000..=0x7FFF).contains(&math),
        "{what}"
    );
    assert_eq!(st.has(Astat::AC), carry, "{what}");
    assert!(st.has(FOREIGN), "{what}");
}

// ---------------------------------------------------------------- ALU

#[test]
fn alu_add_matches_integer_model() {
    for (x, y) in pairs() {
        for c in [false, true] {
            let u = u32::from(x) + u32::from(y) + u32::from(c);
            assert_arith(0x12, x, y, c, s16(x) + s16(y) + i32::from(c), u > 0xFFFF);
            assert_arith(
                0x13,
                x,
                y,
                c,
                s16(x) + s16(y),
                u32::from(x) + u32::from(y) > 0xFFFF,
            );
        }
    }
}

#[test]
fn alu_subtract_matches_integer_model() {
    for (x, y) in pairs() {
        for c in [false, true] {
            let ci = i32::from(c);
            // Carry = no borrow: the unsigned subtraction did not go below zero.
            let (ux, uy) = (i32::from(x), i32::from(y));
            assert_arith(0x17, x, y, c, s16(x) - s16(y), ux - uy >= 0);
            assert_arith(0x16, x, y, c, s16(x) - s16(y) + ci - 1, ux - uy + ci > 0);
            assert_arith(0x19, x, y, c, s16(y) - s16(x), uy - ux >= 0);
            assert_arith(0x1A, x, y, c, s16(y) - s16(x) + ci - 1, uy - ux + ci > 0);
        }
    }
}

#[test]
fn alu_unary_arithmetic() {
    for y in samples(2000) {
        assert_arith(0x15, 0x1234, y, true, -s16(y), y == 0);
        assert_arith(0x11, 0x1234, y, false, s16(y) + 1, y == 0xFFFF);
        assert_arith(0x18, 0x1234, y, true, s16(y) - 1, y != 0);
    }
}

#[test]
fn alu_logic_clears_av_ac() {
    for (x, y) in pairs() {
        for (amf, want) in [
            (0x10, y),
            (0x14, !y),
            (0x1B, !x),
            (0x1C, x & y),
            (0x1D, x | y),
            (0x1E, x ^ y),
        ] {
            let (r, st) = run(amf, x, y, FOREIGN | Astat::AV | Astat::AC);
            assert_eq!(r, want);
            assert_eq!(st.has(Astat::AZ), r == 0);
            assert_eq!(st.has(Astat::AN), r & 0x8000 != 0);
            assert!(!st.has(Astat::AV) && !st.has(Astat::AC));
            assert!(st.has(FOREIGN));
        }
    }
}

/// ISR p2-18: bitwise logic examples.
#[test]
fn isr_bitwise_examples() {
    let (ax0, ax1, ay0, ay1) = (0xAAAA, 0x5555, 0xAAAA, 0x5555);
    assert_eq!(run(0x1C, ax0, ax1, 0).0, 0x0000);
    assert_eq!(run(0x1D, ay0, ay1, 0).0, 0xFFFF);
    assert_eq!(run(0x1E, ax0, ay0, 0).0, 0x0000);
    assert_eq!(run(0x1C, ax0, ay0, 0).0, 0xAAAA);
    assert_eq!(run(0x1D, ax1, ay0, 0).0, 0xFFFF);
    assert_eq!(run(0x1E, ax0, 0x1000, 0).0, 0xBAAA);
}

/// ISR p2-20: TSTBIT/SETBIT/CLRBIT/TGLBIT are AND/OR/AND/XOR with Type 9 constants
/// (`1 << n` for BO=01, `!(1 << n)` for BO=11, ISR Table 8-4).
#[test]
fn isr_bit_manipulation_examples() {
    let ax0 = 0xAAAA;
    assert_eq!(run(0x1C, ax0, 1 << 5, 0).0, 0x0020); // TSTBIT 5
    assert_eq!(run(0x1D, ax0, 1 << 4, 0).0, 0xAABA); // SETBIT 4
    assert_eq!(run(0x1C, ax0, !(1 << 0xB), 0).0, 0xA2AA); // CLRBIT 11
    assert_eq!(run(0x1E, ax0, 1 << 0xF, 0).0, 0x2AAA); // TGLBIT 15
}

/// HWR Table 2-6: `PASS 0` produces a zero result (AZ set — see open question 5).
#[test]
fn pass_zero() {
    let (r, st) = run(0x10, 0x1234, 0, Astat::AV | Astat::AC | Astat::AN);
    assert_eq!(r, 0);
    assert_eq!(st, Astat(Astat::AZ));
}

/// ISR p2-29: ABS flags.
#[test]
fn abs_flags() {
    for x in samples(3000) {
        let (r, st) = run(0x1F, x, 0, Astat::AC | Astat::AQ);
        assert_eq!(r, s16(x).unsigned_abs() as u16);
        assert_eq!(st.has(Astat::AS), x & 0x8000 != 0, "AS = sign of X");
        assert_eq!(st.has(Astat::AV), x == 0x8000);
        assert_eq!(st.has(Astat::AN), x == 0x8000);
        assert_eq!(st.has(Astat::AZ), x == 0);
        assert!(!st.has(Astat::AC));
        assert!(st.has(Astat::AQ));
    }
    // AS is left alone by every other op.
    assert!(run(0x13, 1, 2, Astat::AS).1.has(Astat::AS));
    // ABS 0x8000 into AR with saturation gives the largest positive value.
    let (r, _) = alu(0x1F, 0x8000, 0, Astat(0), Mstat(Mstat::AR_SAT), AluDest::Ar);
    assert_eq!(r, 0x7FFF);
}

/// HWR Table 2-4: AR saturation by AV/AC; AF wraps; NONE returns flags only.
#[test]
fn ar_saturation() {
    let sat = Mstat(Mstat::AR_SAT);
    let pos = alu(0x13, 0x7FFF, 0x0001, Astat(0), sat, AluDest::Ar);
    assert_eq!(pos.0, 0x7FFF);
    assert!(pos.1.has(Astat::AV) && !pos.1.has(Astat::AC));
    let neg = alu(0x17, 0x8000, 0x0001, Astat(0), sat, AluDest::Ar);
    assert_eq!(neg.0, 0x8000);
    assert!(neg.1.has(Astat::AV) && neg.1.has(Astat::AC));
    let neg2 = alu(0x13, 0x8000, 0xFFFF, Astat(0), sat, AluDest::Ar);
    assert_eq!(neg2.0, 0x8000);
    // AF wraps, flags identical.
    let af = alu(0x13, 0x7FFF, 0x0001, Astat(0), sat, AluDest::Af);
    assert_eq!(af, (0x8000, pos.1));
    // No overflow: unchanged, carry alone does not saturate.
    assert_eq!(
        alu(0x13, 0xFFFF, 0x0002, Astat(0), sat, AluDest::Ar).0,
        0x0001
    );
    // Saturation off: wraps.
    assert_eq!(
        alu(0x13, 0x7FFF, 1, Astat(0), Mstat(0), AluDest::Ar).0,
        0x8000
    );
    // NONE = ...: same status as the AR form.
    assert_eq!(alu(0x13, 0x7FFF, 1, Astat(0), sat, AluDest::None).1, pos.1);
}

/// HWR p2-12: `AV_LATCH` makes AV sticky, even across logic ops that clear it.
#[test]
fn av_latch() {
    let ov = run(0x13, 0x7FFF, 1, 0).1;
    assert!(ov.has(Astat::AV));
    let latch = Mstat(Mstat::AV_LATCH);
    for amf in [0x13, 0x1C, 0x10, 0x1F] {
        assert!(
            alu(amf, 1, 1, ov, latch, AluDest::Ar).1.has(Astat::AV),
            "amf {amf:#x}"
        );
        assert!(
            !alu(amf, 1, 1, ov, Mstat(0), AluDest::Ar).1.has(Astat::AV),
            "amf {amf:#x}"
        );
    }
}

#[test]
#[should_panic(expected = "not an ALU function")]
fn alu_rejects_mac_amf() {
    let _ = run(0x04, 0, 0, 0);
}

// ---------------------------------------------------------------- DIVS / DIVQ

fn unsigned_div(n: u32, d: u16) -> u16 {
    let mut s = DivState {
        af: (n >> 16) as u16,
        ay0: n as u16,
        astat: Astat(FOREIGN & !Astat::AQ),
    };
    for _ in 0..16 {
        s = divq(d, s.af, s.ay0, s.astat);
    }
    assert!(s.astat.has(FOREIGN & !Astat::AQ), "only AQ may change");
    s.ay0
}

fn signed_div(n: i32, d: u16) -> u16 {
    let mut s = divs((n >> 16) as u16, d, n as u16, Astat(0));
    for _ in 0..15 {
        s = divq(d, s.af, s.ay0, s.astat);
    }
    s.ay0
}

/// ISR p2-42 / HWR Figure 2-11: quotient format (NL−DL+1).(NR−DR−1), so for integer
/// operands Q = N / (2·D). Valid when the upper half is below the divisor and the
/// divisor < 0x8000 (ISR p2-44 "Unsigned Division Error").
#[test]
fn divq_unsigned_matches_integer_division() {
    for d in samples(150).filter(|&d| d != 0 && d < 0x8000) {
        for n in
            samples(150).flat_map(|h| samples(20).map(move |l| u32::from(h) << 16 | u32::from(l)))
        {
            if n >> 16 < u32::from(d) {
                assert_eq!(
                    u32::from(unsigned_div(n, d)),
                    n / (2 * u32::from(d)),
                    "{n:#x} / {d:#x}"
                );
            }
        }
    }
}

/// Signed DIVS + 15×DIVQ is exact for a positive divisor and positive dividend.
#[test]
fn divs_signed_positive_operands() {
    for d in samples(150).filter(|&d| d != 0 && d < 0x8000) {
        for n in samples(150)
            .flat_map(|h| samples(20).map(move |l| i32::from(h & 0x7FFF) << 16 | i32::from(l)))
        {
            if n >> 16 < i32::from(d) {
                assert_eq!(
                    i32::from(signed_div(n, d)),
                    n / (2 * i32::from(d)),
                    "{n:#x} / {d:#x}"
                );
            }
        }
    }
}

/// HWR p2-26 / Figure 2-9: DIVS computes AQ = sign(Y) ^ sign(X) and shifts AF:AY0.
#[test]
fn divs_step() {
    let s = divs(0x8001, 0x1234, 0xC000, Astat(Astat::AZ));
    assert_eq!(s.astat, Astat(Astat::AZ | Astat::AQ));
    assert_eq!(s.af, 0x0003);
    assert_eq!(s.ay0, 0x8001);
    let s = divs(0x0001, 0x1234, 0x4000, Astat(Astat::AQ));
    assert_eq!(s.astat, Astat(0));
    assert_eq!((s.af, s.ay0), (0x0002, 0x8000));
}

/// ISR Listing 2-1 (p2-45): signed division with the negative-divisor fix
/// (divide by |D|, then negate if D < 0). Fractional 1.31 / 1.15 → 1.15.
#[test]
fn isr_listing_2_1_signed_division() {
    let listing = |ay1: u16, ay0: u16, ar: u16| {
        let mr0 = ar;
        let (ar, st) = alu(0x1F, ar, 0, Astat(0), Mstat(0), AluDest::Ar);
        let mut s = divs(ay1, ar, ay0, st);
        for _ in 0..15 {
            s = divq(ar, s.af, s.ay0, s.astat);
        }
        let (_, st) = alu(0x10, 0, mr0, s.astat, Mstat(0), AluDest::Af); // AF = PASS MR0
        if st.has(Astat::AN) {
            s.ay0.wrapping_neg()
        } else {
            s.ay0
        }
    };
    // 0.25 / 0.5 = 0.5; 0.25 / -0.5 = -0.5; 0.125 / 0.25 = 0.5.
    assert_eq!(listing(0x2000, 0x0000, 0x4000), 0x4000);
    assert_eq!(listing(0x2000, 0x0000, 0xC000), 0xC000);
    assert_eq!(listing(0x1000, 0x0000, 0x2000), 0x4000);
    // 0.1 / 0.3 ≈ 0.3333 → 0x2AAA (truncated).
    let n = (0.1f64 * 2f64.powi(31)) as u32;
    let d = (0.3f64 * 32768.0) as u16; // 0x2666
    let q = listing((n >> 16) as u16, n as u16, d);
    assert_eq!(q, ((u64::from(n) << 15) / (u64::from(d) << 16)) as u16);
    assert_eq!(
        listing((n >> 16) as u16, n as u16, d.wrapping_neg()),
        q.wrapping_neg()
    );
}

// ---------------------------------------------------------------- MAC

const FRAC: MacMode = MacMode {
    integer: false,
    biased: false,
};
const INT: MacMode = MacMode {
    integer: true,
    biased: false,
};

/// ISR Table 3-1 / HWR Figure 2-7: rounding at the bit 15/16 boundary.
#[test]
fn isr_table_3_1_rounding() {
    let rows = [
        (0x00_0000_8000, 0x00_0001_0000, 0x00_0000_0000),
        (0x00_0001_8000, 0x00_0002_0000, 0x00_0002_0000),
        (0x00_0000_8001, 0x00_0001_0001, 0x00_0001_0001),
        (0x00_0001_8001, 0x00_0002_0001, 0x00_0002_0001),
        (0x00_0000_7FFF, 0x00_0000_FFFF, 0x00_0000_FFFF),
        (0x00_0001_7FFF, 0x00_0001_FFFF, 0x00_0001_FFFF),
    ];
    for (before, biased, unbiased) in rows {
        let mr = Acc40::new(before);
        assert_eq!(round(mr, true).value(), biased, "{before:#x} biased");
        assert_eq!(round(mr, false).value(), unbiased, "{before:#x} unbiased");
        // MR = MR (RND) is MR + X*0 (RND), AMF 0x02 (ISR p3-19).
        for integer in [false, true] {
            let biased_mode = MacMode {
                integer,
                biased: true,
            };
            assert_eq!(mac(0x02, 0x1234, 0, mr, biased_mode).0.value(), biased);
            assert_eq!(
                mac(
                    0x02,
                    0x1234,
                    0,
                    mr,
                    MacMode {
                        integer,
                        biased: false
                    }
                )
                .0
                .value(),
                unbiased
            );
        }
    }
}

/// HWR Figures 2-5/2-6: generic rounding and the midpoint compensation.
#[test]
fn hwr_unbiased_rounding_figures() {
    let fig25 = Acc40::from_parts(0x12, 0x3425, 0xC123);
    assert_eq!(round(fig25, false).r1(), 0x3426);
    let fig26 = Acc40::from_parts(0x12, 0x3466, 0x8000);
    assert_eq!(round(fig26, false), Acc40::from_parts(0x12, 0x3466, 0x0000));
    assert_eq!(round(fig26, true), Acc40::from_parts(0x12, 0x3467, 0x0000));
    // Negative midpoint rounds to even as well.
    let neg = Acc40::new(-0x1_8000); // FF:FFFE:8000
    assert_eq!(round(neg, false), Acc40::new(-0x2_0000));
}

/// HWR p2-13: fractional mode shifts the product left one bit.
#[test]
fn fractional_products() {
    let (mr, mv) = mac(0x04, 0x4000, 0x4000, Acc40::ZERO, FRAC); // 0.5 * 0.5
    assert_eq!((mr.r2(), mr.r1(), mr.r0(), mv), (0, 0x2000, 0, false));
    let (mr, _) = mac(0x04, 0xC000, 0x4000, Acc40::ZERO, FRAC); // -0.5 * 0.5
    assert_eq!((mr.r2(), mr.r1(), mr.r0()), (0xFFFF, 0xE000, 0));
    // -1 * -1 = +1 does not fit 1.31: MV set, MR = 00:8000:0000.
    let (mr, mv) = mac(0x04, 0x8000, 0x8000, Acc40::ZERO, FRAC);
    assert_eq!((mr.r2(), mr.r1(), mr.r0(), mv), (0, 0x8000, 0, true));
    // SAT MR then clamps to the largest 1.31 value.
    assert_eq!(sat(mr), Acc40::from_parts(0, 0x7FFF, 0xFFFF));
    // Fractional product rounded: 0.5 * 2^-15 = 2^-16 sits exactly at the midpoint.
    assert_eq!(mac(0x01, 0x4000, 0x0001, Acc40::ZERO, FRAC).0, Acc40::ZERO);
    let biased = MacMode {
        integer: false,
        biased: true,
    };
    assert_eq!(
        mac(0x01, 0x4000, 0x0001, Acc40::ZERO, biased).0,
        Acc40::from_parts(0, 1, 0)
    );
}

/// HWR p2-14: integer mode aligns the product LSB with MR0.
#[test]
fn integer_products_and_formats() {
    assert_eq!(
        mac(0x04, 3, (-4i16) as u16, Acc40::ZERO, INT).0,
        Acc40::new(-12)
    );
    assert_eq!(
        mac(0x04, 3, (-4i16) as u16, Acc40::ZERO, INT).0.r2(),
        0xFFFF
    );
    // UU: 65535^2, exact (open question 2).
    let (mr, mv) = mac(0x07, 0xFFFF, 0xFFFF, Acc40::ZERO, INT);
    assert_eq!((mr.r2(), mr.r1(), mr.r0(), mv), (0, 0xFFFE, 0x0001, true));
    // SU: X signed (-1), Y unsigned (65535).
    assert_eq!(
        mac(0x05, 0xFFFF, 0xFFFF, Acc40::ZERO, INT).0,
        Acc40::new(-65535)
    );
    // US: X unsigned (65535), Y signed (-1).
    assert_eq!(
        mac(0x06, 0xFFFF, 0xFFFF, Acc40::ZERO, INT).0,
        Acc40::new(-65535)
    );
    // SS: (-1)(-1).
    assert_eq!(mac(0x04, 0xFFFF, 0xFFFF, Acc40::ZERO, INT).0, Acc40::new(1));
    // RND forms are signed.
    assert_eq!(
        mac(0x01, 0xFFFF, 0xFFFF, Acc40::ZERO, INT).0,
        Acc40::new(0x8001)
    ); // 1, rounded (low bits kept)
}

/// Integer-mode SS/SU/US/UU and MR± match i64 arithmetic modulo 2^40.
#[test]
fn mac_matches_integer_model() {
    let acc0 = Acc40::from_parts(0x7F, 0xFFFF, 0xFFF0);
    for (x, y) in pairs() {
        for amf in 0x04..=0x0Fu8 {
            let xv = if amf & 2 != 0 {
                i64::from(x)
            } else {
                i64::from(x as i16)
            };
            let yv = if amf & 1 != 0 {
                i64::from(y)
            } else {
                i64::from(y as i16)
            };
            for (mode, shift) in [(INT, 0), (FRAC, 1)] {
                let p = (xv * yv) << shift;
                let want = match amf >> 2 {
                    1 => p,
                    2 => acc0.value() + p,
                    _ => acc0.value() - p,
                };
                let want = Acc40::new(want);
                let (got, ov) = mac(amf, x, y, acc0, mode);
                assert_eq!(got, want, "amf {amf:#x} {x:#x}*{y:#x}");
                assert_eq!(ov, !(-(1i64 << 31)..(1i64 << 31)).contains(&want.value()));
            }
        }
    }
}

/// The 40-bit accumulator wraps (ISR p3-22: "more than 255 overflows" loses the sign).
#[test]
fn accumulator_wraps_at_40_bits() {
    let top = Acc40::new((1 << 39) - 1);
    let (r, mv) = mac(0x08, 1, 1, top, INT);
    assert_eq!(r.value(), -(1 << 39));
    assert!(mv);
    let (r, _) = mac(0x0C, 1, 1, r, INT);
    assert_eq!(r, top);
}

/// ISR p3-17: MR = 0 clears MR and MV.
#[test]
fn mac_clear() {
    let (r, mv) = mac(0x04, 0x1234, 0, Acc40::new(0x12_3456_7890), FRAC);
    assert_eq!((r, mv), (Acc40::ZERO, false));
}

/// ISR p3-21 / HWR p2-35: SAT MR.
#[test]
fn sat_mr() {
    assert_eq!(
        sat(Acc40::from_parts(0x01, 0x0000, 0x0000)),
        Acc40::from_parts(0, 0x7FFF, 0xFFFF)
    );
    assert_eq!(
        sat(Acc40::from_parts(0x7F, 0xFFFF, 0xFFFF)),
        Acc40::from_parts(0, 0x7FFF, 0xFFFF)
    );
    assert_eq!(
        sat(Acc40::from_parts(0xFE, 0x1234, 0x5678)),
        Acc40::from_parts(0xFF, 0x8000, 0x0000)
    );
    assert_eq!(
        sat(Acc40::from_parts(0x80, 0x0000, 0x0000)),
        Acc40::from_parts(0xFF, 0x8000, 0x0000)
    );
    // Not overflowed: unchanged.
    for v in [0, 1, -1, 0x7FFF_FFFF, -0x8000_0000] {
        assert_eq!(sat(Acc40::new(v)), Acc40::new(v));
    }
    // Overflow test looks at the nine MSBs: 00:8000:0000 is an overflow.
    assert!(Acc40::from_parts(0, 0x8000, 0).overflows());
    assert!(!Acc40::from_parts(0xFF, 0x8000, 0).overflows());
}

/// HWR p2-33: register loads; MR1 sign-extends into MR2, MR0 does not touch MR1/MR2.
#[test]
fn acc40_register_loads() {
    let mr = Acc40::from_parts(0x12, 0x3456, 0x789A);
    assert_eq!(mr.r2(), 0x0012);
    assert_eq!(mr.with_r0(0xFFFF), Acc40::from_parts(0x12, 0x3456, 0xFFFF));
    assert_eq!(mr.with_r1(0x8000), Acc40::from_parts(0xFF, 0x8000, 0x789A));
    assert_eq!(mr.with_r1(0x7FFF).r2(), 0x0000);
    assert_eq!(
        mr.with_r1(0x8000).with_r2(0x0001),
        Acc40::from_parts(0x01, 0x8000, 0x789A)
    );
    // R2 is eight bits read back sign-extended (open question 10).
    assert_eq!(mr.with_r2(0x1280).r2(), 0xFF80);
    assert_eq!(Acc40::new(1 << 40), Acc40::ZERO);
}

#[test]
fn mac_mode_from_regs() {
    assert_eq!(
        MacMode::from_regs(Mstat(Mstat::M_MODE), 0x80),
        MacMode {
            integer: true,
            biased: true
        }
    );
    assert_eq!(
        MacMode::from_regs(Mstat(0xFFEF), 0xFF7F),
        MacMode {
            integer: false,
            biased: false
        }
    );
}

// ---------------------------------------------------------------- Shifter

const LSHIFT_HI: u8 = 0x0;
const LSHIFT_LO: u8 = 0x2;
const LSHIFT_LO_OR: u8 = 0x3;
const ASHIFT_HI: u8 = 0x4;
const ASHIFT_HI_OR: u8 = 0x5;
const NORM_HI: u8 = 0x8;
const NORM_LO_OR: u8 = 0xB;
const EXP_HI: u8 = 0xC;
const EXP_HIX: u8 = 0xD;
const EXP_LO: u8 = 0xE;
const EXPADJ: u8 = 0xF;

fn st_se(se: i16) -> ShifterState {
    ShifterState {
        se: se as u16,
        ..ShifterState::default()
    }
}

/// HWR p2-43/44: immediate shift examples with SI = 0xB6A3.
#[test]
fn hwr_immediate_shift_examples() {
    let si = 0xB6A3;
    let base = ShifterState::default();
    let r = shift(LSHIFT_HI, si, Some(-5), base);
    assert_eq!(r.sr.bits(), 0x00_05B5_1800);
    assert!(!r.astat.has(Astat::SV));
    assert_eq!(
        shift(LSHIFT_LO, si, Some(5), base).sr.bits(),
        0x00_0016_D460
    );
    let r = shift(LSHIFT_LO, si, Some(17), base);
    assert_eq!(r.sr.bits(), 0x01_6D46_0000);
    assert!(r.astat.has(Astat::SV), "MSB of SR1 does not match SR2");
    assert_eq!(
        shift(ASHIFT_HI, si, Some(-5), base).sr.bits(),
        0xFF_FDB5_1800
    );
    // Immediate shifts leave SE alone.
    assert_eq!(shift(ASHIFT_HI, si, Some(-5), st_se(7)).se, 7);
}

/// HWR p2-46/47 (and ISR p4-26): denormalizing a double-precision value in both orders.
#[test]
fn hwr_denormalize_examples() {
    let s = st_se(-3);
    let hi = shift(ASHIFT_HI, 0xB6A3, None, s);
    assert_eq!(hi.sr.bits(), 0xFF_F6D4_6000);
    let both = shift(LSHIFT_LO_OR, 0x765D, None, hi);
    assert_eq!(both.sr.bits(), 0xFF_F6D4_6ECB);
    let lo = shift(LSHIFT_LO, 0x765D, None, s);
    assert_eq!(lo.sr.bits(), 0x00_0000_0ECB);
    let both = shift(ASHIFT_HI_OR, 0xB6A3, None, lo);
    assert_eq!(both.sr.bits(), 0xFF_F6D4_6ECB);
    assert!(!both.astat.has(Astat::SV));
}

/// HWR p2-48: single-precision normalize; also ISR p4-15 EXP + NORM.
#[test]
fn hwr_normalize_single() {
    let s = shift(EXP_HI, 0xF6D4, None, ShifterState::default());
    assert_eq!(s.se as i16, -3);
    assert!(s.astat.has(Astat::SS));
    let s = shift(NORM_HI, 0xF6D4, None, s);
    assert_eq!(s.sr.bits(), 0xFF_B6A0_0000);
    assert!(!s.astat.has(Astat::SV));
}

/// HWR p2-49/50: normalizing an overflowed ALU result with EXP (HIX).
#[test]
fn hwr_normalize_alu_overflow() {
    let ovf = ShifterState {
        astat: Astat(Astat::AV),
        ..ShifterState::default()
    };
    let s = shift(EXP_HIX, 0xFA32, None, ovf);
    assert_eq!(s.se, 1);
    assert!(!s.astat.has(Astat::SS), "SS = inverted MSB when AV = 1");
    let s = shift(NORM_HI, 0xFA32, None, s); // AC = 0 is the true sign
    assert_eq!(s.sr.bits(), 0x00_7D19_0000);
    let with_ac = ShifterState {
        astat: Astat(Astat::AV | Astat::AC),
        ..s
    };
    assert_eq!(
        shift(NORM_HI, 0xFA32, None, with_ac).sr.bits(),
        0xFF_FD19_0000
    );

    // No overflow: HIX behaves like HI. (The manual's SR picture for this case has a
    // dropped bit; 0xE35B << 2 = 0x8D6C.)
    let s = shift(EXP_HIX, 0xE35B, None, ShifterState::default());
    assert_eq!(s.se as i16, -2);
    assert!(s.astat.has(Astat::SS));
    assert_eq!(shift(NORM_HI, 0xE35B, None, s).sr.bits(), 0xFF_8D6C_0000);
}

/// HWR p2-52: double-precision normalize; EXP (LO) leaves SE unless it is −15.
#[test]
fn hwr_normalize_double() {
    let s = shift(EXP_HI, 0xF6D4, None, ShifterState::default());
    let s = shift(EXP_LO, 0x6ECB, None, s);
    assert_eq!(s.se as i16, -3);
    let s = shift(NORM_HI, 0xF6D4, None, s);
    assert_eq!(s.sr.bits(), 0xFF_B6A0_0000);
    let s = shift(NORM_LO_OR, 0x6ECB, None, s);
    assert_eq!(s.sr.bits(), 0xFF_B6A3_7658);

    // Upper half all sign bits: EXP (LO) counts on with SS as the sign.
    let s = shift(EXP_HI, 0xFFFF, None, ShifterState::default());
    assert_eq!(s.se as i16, -15);
    let s = shift(EXP_LO, 0xF6D4, None, s);
    assert_eq!(s.se as i16, -19);
    assert_eq!(s.se, 0xFFED, "SE written sign-extended");
    // NORM (LO) by +19: the low word lands in SR1 (Figure 2-15, open question 7).
    let s = shift(NORM_LO_OR - 1, 0xF6D4, None, s);
    assert_eq!(s.sr.bits(), 0x07_B6A0_0000);
}

/// HWR Figure 2-16: exponent detector characteristics, all modes.
#[test]
fn exponent_detector_table() {
    for n in 0..16u32 {
        // n redundant sign bits, positive and negative.
        let pos = 0x4000u16 >> n; // n = 15 gives 0, all sign bits
        let neg = !pos;
        for x in [pos, neg] {
            let s = shift(EXP_HI, x, None, ShifterState::default());
            assert_eq!(s.se as i16, -(n as i16), "{x:#06x}");
            assert_eq!(s.astat.has(Astat::SS), x & 0x8000 != 0);
            assert!(!s.astat.has(Astat::SV));
        }
    }
    // LO mode: SS is the sign; output −15 − (leading bits equal to SS).
    for (ss, x, want) in [
        (false, 0x8000, -15),
        (false, 0x4000, -16),
        (false, 0x0001, -30),
        (false, 0, -31),
        (true, 0x0000, -15),
        (true, 0xBFFF, -16),
        (true, 0xFFFF, -31),
    ] {
        let s = ShifterState {
            se: (-15i16) as u16,
            astat: Astat(if ss { Astat::SS } else { 0 }),
            ..ShifterState::default()
        };
        let out = shift(EXP_LO, x, None, s);
        assert_eq!(out.se as i16, want, "SS {ss} x {x:#06x}");
        assert_eq!(out.astat, s.astat, "LO does not touch SS");
    }
    // HIX with AV = 1 always gives +1, regardless of input.
    for x in samples(100) {
        let s = ShifterState {
            astat: Astat(Astat::AV),
            ..ShifterState::default()
        };
        let out = shift(EXP_HIX, x, None, s);
        assert_eq!(out.se, 1);
        assert_eq!(out.astat.has(Astat::SS), x & 0x8000 == 0);
        // HI ignores AV.
        assert_eq!(
            shift(EXP_HI, x, None, s).se,
            shift(EXP_HI, x, None, ShifterState::default()).se
        );
    }
}

/// HWR p2-42 and ISR p4-24: block exponent.
#[test]
fn expadj_block_exponent() {
    let mut s = ShifterState {
        sb: (-16i16) as u16,
        ..ShifterState::default()
    };
    s = shift(EXPADJ, 0b1111_0101_1011_0001, None, s);
    assert_eq!(s.sb as i16, -3);
    s = shift(EXPADJ, 0b0000_0001_0111_0110, None, s);
    assert_eq!(s.sb as i16, -3, "-6 < -3, unchanged");
    assert_eq!(s.astat, Astat(0), "no flags");
    s = shift(EXPADJ, 0x4000, None, s);
    assert_eq!(s.sb, 0);

    // ISR p4-24 example.
    let mut s = ShifterState {
        sb: (-16i16) as u16,
        ..ShifterState::default()
    };
    s = shift(EXPADJ, 0xF6D4, None, s);
    s = shift(EXPADJ, 0x04A2, None, s);
    assert_eq!(s.sb as i16, -3);
}

/// HWR Figure 2-15: placement for every shift code, HI and LO, logical and arithmetic.
#[test]
fn shifter_array_placement() {
    for x in samples(200) {
        for code in i8::MIN..=i8::MAX {
            for (lo, sf_l, sf_a) in [(false, LSHIFT_HI, ASHIFT_HI), (true, LSHIFT_LO, 0x6)] {
                let pos = i32::from(code) + if lo { 0 } else { 16 };
                let model = |ext: bool| -> u64 {
                    let v = i128::from(x) | if ext { !0xFFFF } else { 0 };
                    let v = if pos >= 0 {
                        v << pos.min(80)
                    } else {
                        v >> (-pos).min(80)
                    };
                    (v & 0xFF_FFFF_FFFF) as u64
                };
                let l = shift(sf_l, x, Some(code), ShifterState::default());
                assert_eq!(l.sr.bits(), model(false), "LSHIFT {x:#x} by {code} lo={lo}");
                let a = shift(sf_a, x, None, st_se(i16::from(code)));
                assert_eq!(
                    a.sr.bits(),
                    model(x & 0x8000 != 0),
                    "ASHIFT {x:#x} by {code} lo={lo}"
                );
                let sv = |b: u64| (b >> 31) != 0 && (b >> 31) != 0x1FF;
                assert_eq!(a.astat.has(Astat::SV), sv(a.sr.bits()));
            }
        }
    }
}

/// SR OR combines with the old SR; without OR the old SR is replaced.
#[test]
fn sr_or_option() {
    let old = ShifterState {
        sr: Acc40::from_parts(0x00, 0x0F00, 0x00F0),
        ..ShifterState::default()
    };
    assert_eq!(shift(LSHIFT_LO, 0x0001, Some(0), old).sr.bits(), 1);
    assert_eq!(
        shift(LSHIFT_LO_OR, 0x0001, Some(0), old).sr.bits(),
        0x00_0F00_00F1
    );
    // SV reflects the combined result.
    let neg = ShifterState {
        sr: Acc40::from_parts(0xFF, 0x0000, 0),
        ..ShifterState::default()
    };
    assert!(
        shift(LSHIFT_LO_OR, 0x0001, Some(0), neg)
            .astat
            .has(Astat::SV)
    );
}

/// Immediate NORM (ISR p4-17) uses the immediate directly as a left shift.
#[test]
fn norm_immediate() {
    let s = shift(NORM_HI, 0xF6D4, Some(2), ShifterState::default());
    assert_eq!(s.sr.bits(), 0xFF_DB50_0000);
}

/// Shifts never touch SS or the ALU/MAC flags; EXP never touches SV.
#[test]
fn shifter_flag_isolation() {
    let all = Astat(0x1FF & !Astat::SV);
    for sf in 0..=0xBu8 {
        let s = ShifterState {
            astat: all,
            ..ShifterState::default()
        };
        let out = shift(sf, 0x0001, Some(0), s);
        assert_eq!(out.astat.0 & !Astat::SV, all.0, "sf {sf:#x}");
    }
    let s = ShifterState {
        astat: Astat(Astat::SV),
        ..ShifterState::default()
    };
    assert!(shift(EXP_HI, 0x1234, None, s).astat.has(Astat::SV));
}
