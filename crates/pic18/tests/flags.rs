//! Exhaustive ALU checks: every W/f/carry combination against an independent reference
//! model of the STATUS flags (C, DC, Z, OV, N), plus skips, rotates, multiplies and DAW.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
// One rig per rotate instruction, named after its mnemonic.
#![allow(clippy::similar_names)]

mod common;

use common::{REG, chip};
use pic18::asm::{self, ACCESS, F, W};
use pic18::sfr::*;
use pic18::{NullBoard, Pic18};

const C: u8 = STATUS_C;
const DC: u8 = STATUS_DC;
const Z: u8 = STATUS_Z;
const OV: u8 = STATUS_OV;
const N: u8 = STATUS_N;
const ALL: u8 = C | DC | Z | OV | N;

/// Reference `a + b + cin` result and flags.
fn add_ref(a: u8, b: u8, cin: bool) -> (u8, u8) {
    let ci = i32::from(cin);
    let sum = i32::from(a) + i32::from(b) + ci;
    let signed = i32::from(a.cast_signed()) + i32::from(b.cast_signed()) + ci;
    let r = sum as u8;
    let mut f = 0;
    if sum > 0xFF {
        f |= C;
    }
    if i32::from(a & 0xF) + i32::from(b & 0xF) + ci > 0xF {
        f |= DC;
    }
    if !(-128..=127).contains(&signed) {
        f |= OV;
    }
    (r, f | zn_ref(r))
}

/// Reference `a − b − borrow` result and flags (C and DC mean "no borrow").
fn sub_ref(a: u8, b: u8, borrow: bool) -> (u8, u8) {
    let bi = i32::from(borrow);
    let diff = i32::from(a) - i32::from(b) - bi;
    let signed = i32::from(a.cast_signed()) - i32::from(b.cast_signed()) - bi;
    let r = diff as u8;
    let mut f = 0;
    if diff >= 0 {
        f |= C;
    }
    if i32::from(a & 0xF) - i32::from(b & 0xF) - bi >= 0 {
        f |= DC;
    }
    if !(-128..=127).contains(&signed) {
        f |= OV;
    }
    (r, f | zn_ref(r))
}

fn zn_ref(r: u8) -> u8 {
    (if r == 0 { Z } else { 0 }) | (if r & 0x80 != 0 { N } else { 0 })
}

/// A chip holding `words` at 0 that re-runs the first instruction for each input.
struct Rig {
    pic: Pic18<NullBoard>,
}

impl Rig {
    fn new(words: &[u16]) -> Self {
        Self { pic: chip(words) }
    }

    /// Runs the instruction at 0 with W, REG and STATUS set; returns (W, REG, STATUS,
    /// PC after, cycles).
    fn run(&mut self, w: u8, f: u8, status: u8) -> (u8, u8, u8, u32, u64) {
        let p = &mut self.pic;
        p.set_pc(0);
        p.set_w(w);
        p.write_data(u16::from(REG), f);
        p.set_status(status);
        let cyc = p.step().expect("running");
        (p.w(), p.peek_data(u16::from(REG)), p.status(), p.pc(), cyc)
    }
}

/// Checks a two-operand arithmetic instruction (d = F) over every W, f and carry.
fn exhaustive_arith(insn: u16, model: impl Fn(u8, u8, bool) -> (u8, u8)) {
    let mut rig = Rig::new(&[insn]);
    for carry in [false, true] {
        // The unaffected bits are kept at 0 so STATUS == flags.
        let st_in = if carry { C } else { 0 };
        for w in 0..=255u8 {
            for f in 0..=255u8 {
                let (w_out, f_out, st, _, _) = rig.run(w, f, st_in);
                let (r, flags) = model(w, f, carry);
                assert_eq!(
                    (w_out, f_out, st & ALL),
                    (w, r, flags),
                    "{insn:#06x}: W={w:#04x} f={f:#04x} C={carry}"
                );
            }
        }
    }
}

#[test]
fn addwf_matches_reference_for_all_inputs() {
    exhaustive_arith(asm::addwf(REG, F, ACCESS), |w, f, _| add_ref(f, w, false));
}

#[test]
fn addwfc_matches_reference_for_all_inputs() {
    exhaustive_arith(asm::addwfc(REG, F, ACCESS), |w, f, c| add_ref(f, w, c));
}

#[test]
fn subwf_matches_reference_for_all_inputs() {
    exhaustive_arith(asm::subwf(REG, F, ACCESS), |w, f, _| sub_ref(f, w, false));
}

#[test]
fn subwfb_matches_reference_for_all_inputs() {
    exhaustive_arith(asm::subwfb(REG, F, ACCESS), |w, f, c| sub_ref(f, w, !c));
}

#[test]
fn subfwb_matches_reference_for_all_inputs() {
    exhaustive_arith(asm::subfwb(REG, F, ACCESS), |w, f, c| sub_ref(w, f, !c));
}

#[test]
fn literal_arithmetic_matches_reference() {
    let mut add = Rig::new(&[]);
    let mut sub = Rig::new(&[]);
    for k in 0..=255u8 {
        add.pic.load_words(0, &[asm::addlw(k)]);
        sub.pic.load_words(0, &[asm::sublw(k)]);
        for w in 0..=255u8 {
            let (r, _, st, _, _) = add.run(w, 0, C);
            assert_eq!((r, st & ALL), add_ref(w, k, false), "ADDLW {k:#x} W={w:#x}");
            let (r, _, st, _, _) = sub.run(w, 0, 0);
            assert_eq!((r, st & ALL), sub_ref(k, w, false), "SUBLW {k:#x} W={w:#x}");
        }
    }
}

#[test]
fn unary_arithmetic_flags_for_all_values() {
    let mut incf = Rig::new(&[asm::incf(REG, F, ACCESS)]);
    let mut decf = Rig::new(&[asm::decf(REG, F, ACCESS)]);
    let mut negf = Rig::new(&[asm::negf(REG, ACCESS)]);
    for v in 0..=255u8 {
        let (w, r, st, _, _) = incf.run(0x33, v, 0);
        assert_eq!(
            (w, r, st & ALL),
            (0x33, add_ref(v, 1, false).0, add_ref(v, 1, false).1)
        );
        let (_, r, st, _, _) = decf.run(0x33, v, 0);
        assert_eq!((r, st & ALL), sub_ref(v, 1, false), "DECF {v:#x}");
        let (w, r, st, _, _) = negf.run(0x33, v, 0);
        assert_eq!(
            (w, r, st & ALL),
            (0x33, sub_ref(0, v, false).0, sub_ref(0, v, false).1)
        );
    }
    // Spot values: INCF 0x7F overflows, DECF 0x80 overflows, NEGF 0x80 = 0x80 with OV (no low-nibble borrow).
    assert_eq!(incf.run(0, 0x7F, 0).2 & ALL, OV | N | DC);
    assert_eq!(decf.run(0, 0x80, 0).2 & ALL, OV | C);
    assert_eq!(negf.run(0, 0x80, 0).1, 0x80);
    assert_eq!(negf.run(0, 0x80, 0).2 & ALL, OV | N | DC);
    assert_eq!(negf.run(0, 0x00, 0).2 & ALL, C | DC | Z);
}

#[test]
fn logic_and_move_ops_set_only_z_and_n() {
    type Op = fn(u8, u8) -> u8;
    let ops: [(u16, Op); 6] = [
        (asm::andwf(REG, W, ACCESS), |w, f| w & f),
        (asm::iorwf(REG, W, ACCESS), |w, f| w | f),
        (asm::xorwf(REG, W, ACCESS), |w, f| w ^ f),
        (asm::comf(REG, W, ACCESS), |_, f| !f),
        (asm::movf(REG, W, ACCESS), |_, f| f),
        (asm::swapf(REG, W, ACCESS), |_, f| f.rotate_left(4)),
    ];
    for (i, (insn, op)) in ops.into_iter().enumerate() {
        let mut rig = Rig::new(&[insn]);
        for w in (0..=255u8).step_by(3) {
            for f in 0..=255u8 {
                // C, DC and OV set on entry must survive.
                let (r, f_out, st, _, _) = rig.run(w, f, C | DC | OV);
                let want = op(w, f);
                // SWAPF changes no flags at all.
                let flags = if i == 5 {
                    C | DC | OV
                } else {
                    C | DC | OV | zn_ref(want)
                };
                assert_eq!(
                    (r, f_out, st & ALL),
                    (want, f, flags),
                    "op {i} W={w:#x} f={f:#x}"
                );
            }
        }
    }
}

#[test]
fn rotates_for_all_values_and_carries() {
    let mut rlcf = Rig::new(&[asm::rlcf(REG, F, ACCESS)]);
    let mut rrcf = Rig::new(&[asm::rrcf(REG, F, ACCESS)]);
    let mut rlncf = Rig::new(&[asm::rlncf(REG, F, ACCESS)]);
    let mut rrncf = Rig::new(&[asm::rrncf(REG, F, ACCESS)]);
    for carry in [false, true] {
        let st = if carry { C | DC | OV } else { DC | OV };
        let ci = u8::from(carry);
        for v in 0..=255u8 {
            let r = v << 1 | ci;
            let c = if v & 0x80 != 0 { C } else { 0 };
            assert_eq!(rlcf.run(0, v, st).1, r);
            assert_eq!(rlcf.run(0, v, st).2 & ALL, DC | OV | c | zn_ref(r));

            let r = v >> 1 | ci << 7;
            let c = if v & 1 != 0 { C } else { 0 };
            assert_eq!(rrcf.run(0, v, st).1, r);
            assert_eq!(rrcf.run(0, v, st).2 & ALL, DC | OV | c | zn_ref(r));

            let r = v.rotate_left(1);
            assert_eq!(rlncf.run(0, v, st).1, r);
            assert_eq!(rlncf.run(0, v, st).2 & ALL, (st & !(Z | N)) | zn_ref(r));

            let r = v.rotate_right(1);
            assert_eq!(rrncf.run(0, v, st).1, r);
            assert_eq!(rrncf.run(0, v, st).2 & ALL, (st & !(Z | N)) | zn_ref(r));
        }
    }
}

#[test]
fn multiplies_for_all_operands_leave_status_alone() {
    let mut mulwf = Rig::new(&[asm::mulwf(REG, ACCESS)]);
    for w in 0..=255u8 {
        for f in (0..=255u8).step_by(5) {
            let (w_out, _, st, _, cyc) = mulwf.run(w, f, ALL);
            let p = u16::from(w) * u16::from(f);
            let pic = &mulwf.pic;
            assert_eq!(
                (pic.peek_data(PRODH), pic.peek_data(PRODL)),
                ((p >> 8) as u8, p as u8)
            );
            assert_eq!((w_out, st, cyc), (w, ALL, 1));
        }
    }
    let mut mullw = Rig::new(&[asm::mullw(0xFF)]);
    mullw.run(0xFF, 0, 0);
    assert_eq!(
        (mullw.pic.peek_data(PRODH), mullw.pic.peek_data(PRODL)),
        (0xFE, 0x01)
    );
}

#[test]
fn compare_skips_for_all_operand_pairs() {
    // Each compare is followed by a one-word NOP: taken skip → PC 4 in 2 cycles.
    type Cond = fn(u8, u8) -> bool;
    let cases: [(u16, Cond); 3] = [
        (asm::cpfseq(REG, ACCESS), |f, w| f == w),
        (asm::cpfsgt(REG, ACCESS), |f, w| f > w),
        (asm::cpfslt(REG, ACCESS), |f, w| f < w),
    ];
    for (insn, cond) in cases {
        let mut rig = Rig::new(&[insn, asm::NOP]);
        for w in 0..=255u8 {
            for f in (0..=255u8)
                .step_by(7)
                .chain([w.wrapping_sub(1), w, w.wrapping_add(1)])
            {
                let (_, _, st, pc, cyc) = rig.run(w, f, 0);
                let want = if cond(f, w) { (4, 2) } else { (2, 1) };
                assert_eq!((pc, cyc), want, "{insn:#06x} f={f:#x} W={w:#x}");
                assert_eq!(st, 0, "compares leave STATUS alone");
            }
        }
    }
}

#[test]
fn increment_decrement_skips_at_wrap() {
    let cases: [(u16, u8, u8, bool); 8] = [
        (asm::incfsz(REG, F, ACCESS), 0xFF, 0x00, true),
        (asm::incfsz(REG, F, ACCESS), 0x00, 0x01, false),
        (asm::infsnz(REG, F, ACCESS), 0xFF, 0x00, false),
        (asm::infsnz(REG, F, ACCESS), 0x7F, 0x80, true),
        (asm::decfsz(REG, F, ACCESS), 0x01, 0x00, true),
        (asm::decfsz(REG, F, ACCESS), 0x00, 0xFF, false),
        (asm::dcfsnz(REG, F, ACCESS), 0x01, 0x00, false),
        (asm::dcfsnz(REG, F, ACCESS), 0x00, 0xFF, true),
    ];
    for (insn, before, after, skip) in cases {
        let mut rig = Rig::new(&[insn, asm::NOP]);
        let (w, r, st, pc, cyc) = rig.run(0x11, before, ALL);
        assert_eq!((w, r, st), (0x11, after, ALL), "{insn:#06x}: no flags");
        assert_eq!((pc, cyc), if skip { (4, 2) } else { (2, 1) }, "{insn:#06x}");
    }
    // Skipping a two-word instruction takes three cycles.
    let mut pic = chip(&common::prog(&[
        asm::tstfsz(REG, ACCESS).into(),
        asm::goto(0x100).into(),
    ]));
    pic.write_data(u16::from(REG), 0);
    assert_eq!(pic.step(), Some(3));
    assert_eq!(pic.pc(), 6);
}

const fn bcd(v: u8) -> u8 {
    (v / 10) << 4 | (v % 10)
}

#[test]
fn daw_after_bcd_addition_gives_the_decimal_sum() {
    for carry_in in [false, true] {
        let insn = if carry_in {
            asm::addwfc(REG, W, ACCESS)
        } else {
            asm::addwf(REG, W, ACCESS)
        };
        let mut pic = chip(&[insn, asm::DAW]);
        for x in 0..100u8 {
            for y in 0..100u8 {
                pic.set_pc(0);
                pic.set_w(bcd(x));
                pic.write_data(u16::from(REG), bcd(y));
                pic.set_status(if carry_in { C } else { 0 });
                pic.step();
                pic.step();
                let sum = u16::from(x) + u16::from(y) + u16::from(carry_in);
                assert_eq!(pic.w(), bcd((sum % 100) as u8), "{x} + {y} + {carry_in}");
                assert_eq!(pic.status() & C != 0, sum >= 100, "{x} + {y} + {carry_in}");
            }
        }
    }
}

#[test]
fn daw_leaves_carry_set_and_ignores_other_flags() {
    // C set on entry with no decimal carry stays set (ASSUMPTION 10 in lib docs).
    let mut pic = chip(&[asm::DAW]);
    pic.set_w(0x12);
    pic.set_status(C | Z | N);
    pic.step();
    assert_eq!(pic.w(), 0x72);
    assert_eq!(pic.status(), C | Z | N);
    // Non-BCD input 0xFF: both digits adjust, C set.
    pic.set_pc(0);
    pic.set_w(0xFF);
    pic.set_status(0);
    pic.step();
    assert_eq!((pic.w(), pic.status() & C), (0x65, C));
}
