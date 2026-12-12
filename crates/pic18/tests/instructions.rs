//! Instruction semantics, flags and cycle counts, mostly the DS39564C §20.1 examples.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{REG, chip, one, prog};
use pic18::asm::{self, ACCESS, BANKED, F, W};
use pic18::sfr::*;

const C: u8 = STATUS_C;
const DC: u8 = STATUS_DC;
const Z: u8 = STATUS_Z;
const OV: u8 = STATUS_OV;
const N: u8 = STATUS_N;

fn reg(pic: &pic18::Pic18<pic18::NullBoard>) -> u8 {
    pic.peek_data(u16::from(REG))
}

/// Sets W, REG and STATUS, runs `insn`, returns (W, REG, STATUS, cycles).
fn alu(insn: u16, w: u8, f: u8, status: u8) -> (u8, u8, u8, u64) {
    let (pic, cyc) = one(insn, |p| {
        p.set_w(w);
        p.write_data(u16::from(REG), f);
        p.set_status(status);
    });
    (pic.w(), reg(&pic), pic.status(), cyc)
}

#[test]
fn literal_ops() {
    let (p, c) = one(asm::addlw(0x15), |p| p.set_w(0x10));
    assert_eq!((p.w(), c), (0x25, 1));
    assert_eq!(one(asm::andlw(0x5F), |p| p.set_w(0xA3)).0.w(), 0x03);
    assert_eq!(one(asm::iorlw(0x35), |p| p.set_w(0x9A)).0.w(), 0xBF);
    assert_eq!(one(asm::xorlw(0xAF), |p| p.set_w(0xB5)).0.w(), 0x1A);
    assert_eq!(one(asm::movlw(0x5A), |_| {}).0.w(), 0x5A);
    let (p, _) = one(asm::movlb(5), |p| p.write_data(BSR, 2));
    assert_eq!(p.bsr(), 5);
}

#[test]
fn sublw_examples() {
    for (w, res, flags) in [(1, 1, C), (2, 0, C | Z | DC), (3, 0xFF, N)] {
        let (p, _) = one(asm::sublw(0x02), |p| p.set_w(w));
        assert_eq!(p.w(), res, "W={w}");
        assert_eq!(p.status() & (C | Z | N), flags & (C | Z | N), "W={w}");
    }
}

#[test]
fn addwf_addwfc_andwf_iorwf_xorwf() {
    assert_eq!(alu(asm::addwf(REG, W, ACCESS), 0x17, 0xC2, 0).0, 0xD9);
    let (w, _, st, _) = alu(asm::addwfc(REG, W, BANKED), 0x4D, 0x02, C);
    assert_eq!((w, st & C), (0x50, 0));
    assert_eq!(alu(asm::andwf(REG, W, ACCESS), 0x17, 0xC2, 0).0, 0x02);
    assert_eq!(alu(asm::iorwf(REG, W, ACCESS), 0x91, 0x13, 0).0, 0x93);
    let (_, f, _, _) = alu(asm::xorwf(REG, F, ACCESS), 0xB5, 0xAF, 0);
    assert_eq!(f, 0x1A);
}

#[test]
fn add_flags() {
    // 0x7F + 1 = 0x80: OV, N, DC.
    let (r, _, st, _) = alu(asm::addwf(REG, W, ACCESS), 0x7F, 0x01, 0);
    assert_eq!((r, st), (0x80, OV | N | DC));
    // 0xFF + 1 = 0: C, DC, Z.
    let (r, _, st, _) = alu(asm::addwf(REG, W, ACCESS), 0xFF, 0x01, 0);
    assert_eq!((r, st), (0, C | DC | Z));
    // 0x80 + 0x80 = 0: C, OV, Z.
    let (_, _, st, _) = alu(asm::addwf(REG, W, ACCESS), 0x80, 0x80, 0);
    assert_eq!(st, C | OV | Z);
}

#[test]
fn clrf_comf_setf_swapf_movf_movwf_negf() {
    let (_, f, st, _) = alu(asm::clrf(REG, ACCESS), 0, 0x5A, 0);
    assert_eq!((f, st & Z), (0, Z));
    assert_eq!(alu(asm::comf(REG, W, ACCESS), 0, 0x13, 0).0, 0xEC);
    assert_eq!(alu(asm::setf(REG, BANKED), 0, 0x5A, 0).1, 0xFF);
    assert_eq!(alu(asm::swapf(REG, F, ACCESS), 0, 0x53, 0).1, 0x35);
    let (w, _, st, _) = alu(asm::movf(REG, W, ACCESS), 0xFF, 0x22, Z | N);
    assert_eq!((w, st & (Z | N)), (0x22, 0));
    assert_eq!(alu(asm::movf(REG, W, ACCESS), 0xFF, 0, 0).2 & Z, Z);
    assert_eq!(alu(asm::movwf(REG, ACCESS), 0x4F, 0xFF, 0).1, 0x4F);
    let (_, f, st, _) = alu(asm::negf(REG, BANKED), 0, 0x3A, 0);
    assert_eq!((f, st & (N | C | Z)), (0xC6, N));
    assert_eq!(alu(asm::negf(REG, ACCESS), 0, 0, 0).2 & (C | Z), C | Z);
}

#[test]
fn incf_decf() {
    let (_, f, st, _) = alu(asm::decf(REG, F, ACCESS), 0, 0x01, 0);
    assert_eq!((f, st & (Z | C)), (0, Z | C));
    let (_, f, st, _) = alu(asm::decf(REG, F, ACCESS), 0, 0x00, 0);
    assert_eq!((f, st & (Z | C | N)), (0xFF, N));
    let (_, f, st, _) = alu(asm::incf(REG, F, ACCESS), 0, 0xFF, 0);
    assert_eq!((f, st & (Z | C | DC)), (0, Z | C | DC));
}

#[test]
fn rotates() {
    let (w, _, st, _) = alu(asm::rlcf(REG, W, ACCESS), 0, 0b1110_0110, 0);
    assert_eq!((w, st & C), (0b1100_1100, C));
    assert_eq!(
        alu(asm::rlncf(REG, F, ACCESS), 0, 0b1010_1011, 0).1,
        0b0101_0111
    );
    let (w, _, st, _) = alu(asm::rrcf(REG, W, ACCESS), 0, 0b1110_0110, 0);
    assert_eq!((w, st & C), (0b0111_0011, 0));
    assert_eq!(
        alu(asm::rrncf(REG, F, ACCESS), 0, 0b1101_0111, 0).1,
        0b1110_1011
    );
    // Carry rotates in.
    assert_eq!(alu(asm::rrcf(REG, W, ACCESS), 0, 0x00, C).0, 0x80);
    assert_eq!(alu(asm::rlcf(REG, W, ACCESS), 0, 0x00, C).0, 0x01);
}

#[test]
fn subtract_examples() {
    // SUBFWB: W − f − !C.
    let (_, f, st, _) = alu(asm::subfwb(REG, F, ACCESS), 2, 3, C);
    assert_eq!((f, st & (C | N | Z)), (0xFF, N));
    let (w, _, st, _) = alu(asm::subfwb(REG, W, ACCESS), 5, 2, C);
    assert_eq!((w, st & (C | Z)), (3, C));
    let (_, f, st, _) = alu(asm::subfwb(REG, F, ACCESS), 2, 1, 0);
    assert_eq!((f, st & (C | Z)), (0, C | Z));
    // SUBWF: f − W.
    let (_, f, st, _) = alu(asm::subwf(REG, F, ACCESS), 2, 3, 0);
    assert_eq!((f, st & (C | Z | N)), (1, C));
    let (w, _, st, _) = alu(asm::subwf(REG, W, ACCESS), 2, 2, 0);
    assert_eq!((w, st & (C | Z)), (0, C | Z));
    let (_, f, st, _) = alu(asm::subwf(REG, F, ACCESS), 2, 1, 0);
    assert_eq!((f, st & (C | N)), (0xFF, N));
    // SUBWFB: f − W − !C.
    let (_, f, st, _) = alu(asm::subwfb(REG, F, ACCESS), 0x0D, 0x19, C);
    assert_eq!((f, st & (C | Z)), (0x0C, C));
    let (w, _, st, _) = alu(asm::subwfb(REG, W, ACCESS), 0x1A, 0x1B, 0);
    assert_eq!((w, st & (C | Z)), (0, C | Z));
    let (_, f, st, _) = alu(asm::subwfb(REG, F, ACCESS), 0x0E, 0x03, C);
    assert_eq!((f, st & (C | N)), (0xF5, N));
}

#[test]
fn daw_examples() {
    let (p, _) = one(asm::DAW, |p| p.set_w(0xA5));
    assert_eq!((p.w(), p.status() & C), (0x05, C));
    let (p, _) = one(asm::DAW, |p| p.set_w(0xCE));
    assert_eq!((p.w(), p.status() & C), (0x34, C));
    // 0x09 + 0x08 = 0x11 with DC → 0x17.
    let (p, _) = one(asm::DAW, |p| {
        p.set_w(0x11);
        p.set_status(DC);
    });
    assert_eq!((p.w(), p.status() & C), (0x17, 0));
}

#[test]
fn multiply() {
    let (p, c) = one(asm::mullw(0xC4), |p| p.set_w(0xE2));
    assert_eq!((p.peek_data(PRODH), p.peek_data(PRODL), c), (0xAD, 0x08, 1));
    let (p, _) = one(asm::mulwf(REG, ACCESS), |p| {
        p.set_w(0xC4);
        p.write_data(u16::from(REG), 0xB5);
    });
    assert_eq!((p.peek_data(PRODH), p.peek_data(PRODL)), (0x8A, 0x94));
}

#[test]
fn bit_ops() {
    assert_eq!(alu(asm::bcf(REG, 7, ACCESS), 0, 0xC7, 0).1, 0x47);
    assert_eq!(alu(asm::bsf(REG, 7, BANKED), 0, 0x0A, 0).1, 0x8A);
    // BTG PORTC,4 with PORTC driven 0x75 (all outputs).
    let (p, _) = one(asm::btg(0x82, 4, ACCESS), |p| {
        p.write_data(TRISC, 0);
        p.write_data(LATC, 0x75);
    });
    assert_eq!(p.peek_data(LATC), 0x65);
    // Every bit position.
    for b in 0..8 {
        assert_eq!(alu(asm::bsf(REG, b, ACCESS), 0, 0, 0).1, 1 << b);
        assert_eq!(alu(asm::bcf(REG, b, ACCESS), 0, 0xFF, 0).1, !(1 << b));
    }
}

#[test]
fn skips_and_cycles() {
    // Not skipped: 1 cycle; skipped over a 1-word instruction: 2; over 2 words: 3.
    let mut pic = chip(&prog(&[
        asm::btfsc(REG, 0, ACCESS).into(),
        asm::NOP.into(),
        asm::btfss(REG, 0, ACCESS).into(),
        asm::NOP.into(),
        asm::btfss(REG, 0, ACCESS).into(),
        asm::goto(0x100).into(),
        asm::NOP.into(),
    ]));
    pic.write_data(u16::from(REG), 1);
    assert_eq!(pic.step(), Some(1));
    assert_eq!(pic.pc(), 2);
    pic.step();
    assert_eq!(pic.step(), Some(2));
    assert_eq!(pic.pc(), 8);
    assert_eq!(pic.step(), Some(3));
    assert_eq!(pic.pc(), 14);

    for (insn, w, f, skip) in [
        (asm::cpfseq(REG, ACCESS), 5, 5, true),
        (asm::cpfseq(REG, ACCESS), 5, 6, false),
        (asm::cpfsgt(REG, ACCESS), 5, 6, true),
        (asm::cpfsgt(REG, ACCESS), 5, 5, false),
        (asm::cpfslt(REG, ACCESS), 0x80, 0x7F, true),
        (asm::cpfslt(REG, ACCESS), 5, 5, false),
        (asm::tstfsz(REG, ACCESS), 0, 0, true),
        (asm::tstfsz(REG, ACCESS), 0, 1, false),
        (asm::decfsz(REG, F, ACCESS), 0, 1, true),
        (asm::decfsz(REG, F, ACCESS), 0, 2, false),
        (asm::dcfsnz(REG, F, ACCESS), 0, 2, true),
        (asm::dcfsnz(REG, F, ACCESS), 0, 1, false),
        (asm::incfsz(REG, F, ACCESS), 0, 0xFF, true),
        (asm::incfsz(REG, F, ACCESS), 0, 0, false),
        (asm::infsnz(REG, F, ACCESS), 0, 0, true),
        (asm::infsnz(REG, F, ACCESS), 0, 0xFF, false),
    ] {
        let (p, c) = one(insn, |p| {
            p.set_w(w);
            p.write_data(u16::from(REG), f);
        });
        assert_eq!(
            (p.pc(), c),
            if skip { (4, 2) } else { (2, 1) },
            "{insn:#06x} W={w} f={f}"
        );
    }
    // DECFSZ/INCFSZ do not touch STATUS.
    let (_, f, st, _) = alu(asm::decfsz(REG, F, ACCESS), 0, 1, N | OV);
    assert_eq!((f, st), (0, N | OV));
}

#[test]
fn branches() {
    // BC 5 taken from HERE=0x100 → 0x10C in 2 cycles; not taken: 1 cycle.
    let mut pic = chip(&[]);
    pic.load_words(0x100, &[asm::bc(5)]);
    pic.set_pc(0x100);
    pic.set_status(C);
    assert_eq!(pic.step(), Some(2));
    assert_eq!(pic.pc(), 0x10C);
    pic.set_pc(0x100);
    pic.set_status(0);
    assert_eq!(pic.step(), Some(1));
    assert_eq!(pic.pc(), 0x102);

    for (insn, status, taken) in [
        (asm::bz(-3), Z, true),
        (asm::bnz(-3), Z, false),
        (asm::bnc(-3), 0, true),
        (asm::bov(-3), OV, true),
        (asm::bnov(-3), OV, false),
        (asm::bn(-3), N, true),
        (asm::bnn(-3), 0, true),
    ] {
        let mut pic = chip(&[]);
        pic.load_words(0x100, &[insn]);
        pic.set_pc(0x100);
        pic.set_status(status);
        let c = pic.step().unwrap();
        assert_eq!((pic.pc(), c), if taken { (0xFC, 2) } else { (0x102, 1) });
    }

    // BRA: ±1023 words.
    let mut pic = chip(&[]);
    pic.load_words(0x1000, &[asm::bra(-1024)]);
    pic.set_pc(0x1000);
    assert_eq!(pic.step(), Some(2));
    assert_eq!(pic.pc(), 0x1002 - 2048);

    // GOTO: 2 words, 2 cycles.
    let (p, c) = one(asm::goto(0x5C5A), |_| {});
    assert_eq!((p.pc(), c), (0x5C5A, 2));
}

#[test]
fn call_return_rcall_retlw() {
    // CALL THERE,1 at HERE=0x200: TOS = 0x204, shadows loaded.
    let mut pic = chip(&[]);
    pic.load_words(0x200, &prog(&[asm::call(0x3000, true).into()]));
    pic.load_words(0x3000, &[asm::movlw(0x99), asm::ret(true)]);
    pic.set_pc(0x200);
    pic.set_w(0x12);
    pic.set_status(N | C);
    pic.write_data(BSR, 3);
    assert_eq!(pic.step(), Some(2));
    assert_eq!(
        (pic.pc(), pic.tos(), pic.stack_pointer()),
        (0x3000, 0x204, 1)
    );
    assert_eq!(pic.shadows(), [0x12, N | C, 3]);
    pic.step();
    pic.set_status(0);
    pic.write_data(BSR, 7);
    assert_eq!(pic.step(), Some(2));
    assert_eq!(
        (pic.pc(), pic.w(), pic.status(), pic.bsr()),
        (0x204, 0x12, N | C, 3)
    );

    // RCALL: TOS = HERE + 2.
    let mut pic = chip(&[]);
    pic.load_words(0x400, &[asm::rcall(0x10)]);
    pic.set_pc(0x400);
    assert_eq!(pic.step(), Some(2));
    assert_eq!((pic.pc(), pic.tos()), (0x422, 0x402));

    // RETLW from a table.
    let mut pic = chip(&prog(&[
        asm::call(0x100, false).into(),
        asm::bra(-1).into(),
    ]));
    pic.load_words(0x100, &[asm::retlw(0x42)]);
    pic.step();
    assert_eq!(pic.step(), Some(2));
    assert_eq!((pic.pc(), pic.w(), pic.stack_pointer()), (4, 0x42, 0));
}

#[test]
fn push_pop_examples() {
    // PUSH at 0x124 with TOS 0x345A → TOS 0x126, next 0x345A.
    let mut pic = chip(&[]);
    pic.load_words(0x124, &[asm::PUSH, asm::POP]);
    pic.set_pc(0x124);
    pic.write_data(STKPTR, 1);
    pic.write_data(TOSU, 0x00);
    pic.write_data(TOSH, 0x34);
    pic.write_data(TOSL, 0x5A);
    assert_eq!(pic.step(), Some(1));
    assert_eq!(
        (pic.tos(), pic.stack_entry(1), pic.stack_pointer()),
        (0x126, 0x345A, 2)
    );
    // POP: TOS 0x0031A2 over 0x014332 → TOS 0x014332.
    pic.write_data(TOSU, 0x00);
    pic.write_data(TOSH, 0x31);
    pic.write_data(TOSL, 0xA2);
    pic.write_data(STKPTR, 1);
    pic.write_data(TOSU, 0x01);
    pic.write_data(TOSH, 0x43);
    pic.write_data(TOSL, 0x32);
    pic.write_data(STKPTR, 2);
    pic.write_data(TOSU, 0x00);
    pic.write_data(TOSH, 0x31);
    pic.write_data(TOSL, 0xA2);
    pic.step();
    assert_eq!((pic.tos(), pic.stack_pointer()), (0x01_4332, 1));
    assert_eq!(pic.peek_data(TOSU), 0x01);
}

#[test]
fn lfsr_movff_and_indirect_modes() {
    let (p, c) = one(asm::lfsr(2, 0x3AB), |_| {});
    assert_eq!((p.peek_data(FSR2H), p.peek_data(FSR2L), c), (0x03, 0xAB, 2));

    let (p, c) = one(asm::movff(0x123, 0x456), |p| p.write_data(0x123, 0x33));
    assert_eq!((p.peek_data(0x456), c), (0x33, 2));

    let mut pic = chip(&prog(&[
        asm::lfsr(0, 0x100).into(),
        asm::movlw(0x11).into(),
        asm::movwf(POSTINC0 as u8, ACCESS).into(),
        asm::movwf(POSTINC0 as u8, ACCESS).into(),
        asm::movwf(POSTDEC0 as u8, ACCESS).into(),
        asm::movf(PREINC0 as u8, W, ACCESS).into(),
        asm::movlw(0xFE).into(),
        asm::movwf(PLUSW0 as u8, ACCESS).into(),
        asm::movff(POSTINC0, POSTDEC1).into(),
    ]));
    pic.run_instructions(5);
    assert_eq!(pic.peek_data(0x100), 0x11);
    assert_eq!(pic.peek_data(0x101), 0x11);
    assert_eq!(pic.peek_data(0x102), 0x11);
    assert_eq!(pic.fsr(0), 0x101);
    pic.write_data(0x102, 0x5C);
    pic.run_instructions(1);
    assert_eq!((pic.w(), pic.fsr(0)), (0x5C, 0x102));
    pic.run_instructions(2);
    // PLUSW0: FSR0 + (−2) = 0x100, FSR0 unchanged.
    assert_eq!((pic.peek_data(0x100), pic.fsr(0)), (0xFE, 0x102));
    // MOVFF POSTINC0 → POSTDEC1 with FSR1 = 0x200.
    pic.write_data(FSR1H, 0x02);
    pic.write_data(FSR1L, 0x00);
    pic.run_instructions(1);
    assert_eq!(
        (pic.peek_data(0x200), pic.fsr(0), pic.fsr(1)),
        (0x5C, 0x103, 0x1FF)
    );
}

#[test]
fn indirect_edge_cases() {
    // An FSR pointing at an INDF register reads 0 (Z set) and ignores writes.
    let (p, _) = one(asm::movf(INDF0 as u8, W, ACCESS), |p| {
        p.write_data(FSR0H, 0x0F);
        p.write_data(FSR0L, 0xEF);
        p.set_w(0x55);
    });
    assert_eq!((p.w(), p.status() & Z), (0, Z));
    // 12-bit wrap.
    let (p, _) = one(asm::movwf(POSTINC0 as u8, ACCESS), |p| {
        p.write_data(FSR0H, 0x0F);
        p.write_data(FSR0L, 0x7F);
        p.set_w(9);
    });
    assert_eq!(p.fsr(0), 0xF80);
    // Unimplemented RAM (0x600–0xF7F) reads 0 and ignores writes.
    let (p, _) = one(asm::movwf(0x00, BANKED), |p| {
        p.write_data(BSR, 7);
        p.set_w(0xAA);
    });
    assert_eq!(p.peek_data(0x700), 0);
}

#[test]
fn banked_and_access_addressing() {
    let (p, _) = one(asm::movwf(0x45, BANKED), |p| {
        p.write_data(BSR, 3);
        p.set_w(0x99);
    });
    assert_eq!(p.peek_data(0x345), 0x99);
    // Access bank: 0x00–0x7F GPR bank 0, 0x80–0xFF SFRs.
    let (p, _) = one(asm::movwf(0x45, ACCESS), |p| {
        p.write_data(BSR, 3);
        p.set_w(0x99);
    });
    assert_eq!((p.peek_data(0x045), p.peek_data(0x345)), (0x99, 0));
    let (p, _) = one(asm::movwf(0x89, ACCESS), |p| p.set_w(0x5A));
    assert_eq!(p.peek_data(LATA), 0x5A & 0x3F);
}

#[test]
fn status_as_destination() {
    // Flag-affecting result into STATUS: only the ALU flags land (0 + 1 = 1 would set C
    // if written; the ALU flags are all clear).
    let (p, _) = one(asm::addwf(STATUS as u8, F, ACCESS), |p| {
        p.set_w(1);
        p.set_status(0);
    });
    assert_eq!(p.status(), 0);
    let (p, _) = one(asm::addwf(STATUS as u8, F, ACCESS), |p| {
        p.set_w(0);
        p.set_status(0);
    });
    assert_eq!(p.status(), Z);
    // MOVWF and SWAPF (no flags) write STATUS.
    assert_eq!(
        one(asm::movwf(STATUS as u8, ACCESS), |p| p.set_w(0x1B))
            .0
            .status(),
        0x1B
    );
    let (p, _) = one(asm::swapf(STATUS as u8, F, ACCESS), |p| p.set_status(0x10));
    assert_eq!(p.status(), 0x01);
    // CLRF STATUS → 000u u1uu.
    let (p, _) = one(asm::clrf(STATUS as u8, ACCESS), |p| {
        p.set_status(N | OV | C);
    });
    assert_eq!(p.status(), N | OV | C | Z);
}

#[test]
fn pcl_computed_goto_and_latches() {
    let mut pic = chip(&[
        asm::movlw(0x01),
        asm::movwf(PCLATH as u8, ACCESS),
        asm::movlw(0x20),
        asm::addwf(PCL as u8, F, ACCESS),
    ]);
    pic.run_instructions(3);
    assert_eq!(pic.step(), Some(2));
    assert_eq!((pic.pc(), pic.peek_data(PCLATH)), (0x0128, 0x01));

    // A read of PCL latches PCH/PCU.
    let mut pic = chip(&[]);
    pic.load_words(0x0204, &[asm::movf(PCL as u8, W, ACCESS)]);
    pic.set_pc(0x0204);
    pic.step();
    assert_eq!((pic.w(), pic.peek_data(PCLATH)), (0x06, 0x02));

    // MOVWF PCL jumps (2 cycles).
    let (p, c) = one(asm::movwf(PCL as u8, ACCESS), |p| {
        p.write_data(PCLATH, 0x12);
        p.set_w(0x35);
    });
    assert_eq!((p.pc(), c), (0x1234, 2));
}

#[test]
fn table_reads_and_writes() {
    let mut pic = chip(&[
        asm::TBLRD_POSTINC,
        asm::TBLRD_PREINC,
        asm::TBLWT_POSTINC,
        asm::TBLRD,
    ]);
    pic.load_program(0x2356, &[0x34, 0x56]);
    pic.write_data(TBLPTRH, 0x23);
    pic.write_data(TBLPTRL, 0x56);
    assert_eq!(pic.step(), Some(2));
    assert_eq!((pic.tablat(), pic.tblptr()), (0x34, 0x2357));
    pic.write_data(TBLPTRL, 0x55);
    pic.step();
    assert_eq!((pic.tablat(), pic.tblptr()), (0x34, 0x2356));
    // TBLWT only loads a holding register.
    pic.write_data(TABLAT, 0x55);
    assert_eq!(pic.step(), Some(2));
    assert_eq!((pic.tblptr(), pic.flash()[0x2356]), (0x2357, 0x34));
    // Device ID and configuration space.
    pic.write_data(TBLPTRU, 0x3F);
    pic.write_data(TBLPTRH, 0xFF);
    pic.write_data(TBLPTRL, 0xFF);
    pic.step();
    assert_eq!(pic.tablat(), 0x04);
    assert_eq!(pic.read_program_byte(0x3F_FFFE) >> 5, 0b001);
    assert_eq!(pic.read_program_byte(0x30_0001) & 7, 0b110);
    // TBLRD*- decrements.
    let (p, _) = one(asm::TBLRD_POSTDEC, |p| p.write_data(TBLPTRL, 0x10));
    assert_eq!(p.tblptr(), 0x0F);
}

#[test]
fn invalid_opcodes_are_counted_nops() {
    let (p, c) = one(0x0001, |_| {});
    assert_eq!((p.pc(), c, p.stats().invalid_opcodes), (2, 1, 1));
    assert_eq!(p.stats().first_invalid, Some((0, 0x0001)));
    for op in [
        0x0002, 0x0014, 0x00FE, 0x0110, 0xE800, 0xEB12, 0xEE40, 0xEE30,
    ] {
        assert!(pic18::is_invalid(op), "{op:#06x}");
    }
    for op in [0x0000, 0x0003, 0x0013, 0x00FF, 0x010F, 0xEE2F, 0xF123] {
        assert!(!pic18::is_invalid(op), "{op:#06x}");
    }
    // A lone second word is a NOP.
    let (p, c) = one(0xF123, |_| {});
    assert_eq!((p.pc(), c, p.stats().invalid_opcodes), (2, 1, 0));
}

#[test]
fn reset_instruction() {
    let mut pic = chip(&[asm::movlw(1), asm::RESET]);
    pic.write_data(BSR, 4);
    pic.run_instructions(2);
    assert_eq!((pic.pc(), pic.bsr()), (0, 0));
    assert_eq!(pic.peek_data(RCON) & RCON_RI, 0);
    assert_eq!(pic.stats().resets, 1);
}
