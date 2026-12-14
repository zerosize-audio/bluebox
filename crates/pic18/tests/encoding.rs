//! Encodings of every `asm` helper against DS39564C Table 20-2, the two-word and invalid
//! opcode classifiers, and branch-offset edges executed on the chip.

mod common;

use common::chip;
use pic18::asm::{self, ACCESS, BANKED, F, Insn, W};
use pic18::{is_invalid, is_two_word};

#[test]
fn byte_oriented_file_register_encodings() {
    // (encoder output, expected opcode) with f = 0x5A, d = F, a = BANKED unless noted.
    let cases: [(u16, u16); 31] = [
        (asm::addwf(0x5A, F, BANKED), 0x275A),
        (asm::addwfc(0x5A, F, BANKED), 0x235A),
        (asm::andwf(0x5A, F, BANKED), 0x175A),
        (asm::clrf(0x5A, BANKED), 0x6B5A),
        (asm::comf(0x5A, F, BANKED), 0x1F5A),
        (asm::cpfseq(0x5A, BANKED), 0x635A),
        (asm::cpfsgt(0x5A, BANKED), 0x655A),
        (asm::cpfslt(0x5A, BANKED), 0x615A),
        (asm::decf(0x5A, F, BANKED), 0x075A),
        (asm::decfsz(0x5A, F, BANKED), 0x2F5A),
        (asm::dcfsnz(0x5A, F, BANKED), 0x4F5A),
        (asm::incf(0x5A, F, BANKED), 0x2B5A),
        (asm::incfsz(0x5A, F, BANKED), 0x3F5A),
        (asm::infsnz(0x5A, F, BANKED), 0x4B5A),
        (asm::iorwf(0x5A, F, BANKED), 0x135A),
        (asm::movf(0x5A, F, BANKED), 0x535A),
        (asm::movwf(0x5A, BANKED), 0x6F5A),
        (asm::mulwf(0x5A, BANKED), 0x035A),
        (asm::negf(0x5A, BANKED), 0x6D5A),
        (asm::rlcf(0x5A, F, BANKED), 0x375A),
        (asm::rlncf(0x5A, F, BANKED), 0x475A),
        (asm::rrcf(0x5A, F, BANKED), 0x335A),
        (asm::rrncf(0x5A, F, BANKED), 0x435A),
        (asm::setf(0x5A, BANKED), 0x695A),
        (asm::subfwb(0x5A, F, BANKED), 0x575A),
        (asm::subwf(0x5A, F, BANKED), 0x5F5A),
        (asm::subwfb(0x5A, F, BANKED), 0x5B5A),
        (asm::swapf(0x5A, F, BANKED), 0x3B5A),
        (asm::tstfsz(0x5A, BANKED), 0x675A),
        (asm::xorwf(0x5A, F, BANKED), 0x1B5A),
        // d = W, a = ACCESS clears both bits.
        (asm::addwf(0xFF, W, ACCESS), 0x24FF),
    ];
    for (i, (got, want)) in cases.into_iter().enumerate() {
        assert_eq!(got, want, "case {i}: {got:#06x} != {want:#06x}");
        assert!(!is_invalid(got) && !is_two_word(got), "case {i}");
    }
}

#[test]
fn bit_oriented_encodings_mask_the_bit_number() {
    assert_eq!(asm::bcf(0x12, 3, ACCESS), 0x9612);
    assert_eq!(asm::bsf(0x12, 7, BANKED), 0x8F12);
    assert_eq!(asm::btfsc(0x12, 0, ACCESS), 0xB012);
    assert_eq!(asm::btfss(0x12, 5, BANKED), 0xAB12);
    assert_eq!(asm::btg(0x12, 1, ACCESS), 0x7212);
    // Only three bits of `b` are used.
    assert_eq!(asm::bsf(0x12, 9, ACCESS), asm::bsf(0x12, 1, ACCESS));
}

#[test]
fn literal_and_control_encodings() {
    let cases: [(u16, u16); 31] = [
        (asm::addlw(0xA5), 0x0FA5),
        (asm::andlw(0xA5), 0x0BA5),
        (asm::iorlw(0xA5), 0x09A5),
        (asm::movlw(0xA5), 0x0EA5),
        (asm::mullw(0xA5), 0x0DA5),
        (asm::retlw(0xA5), 0x0CA5),
        (asm::sublw(0xA5), 0x08A5),
        (asm::xorlw(0xA5), 0x0AA5),
        (asm::movlb(0x0F), 0x010F),
        (asm::movlb(0x1F), 0x010F),
        (asm::retfie(false), 0x0010),
        (asm::retfie(true), 0x0011),
        (asm::ret(false), 0x0012),
        (asm::ret(true), 0x0013),
        (asm::NOP, 0x0000),
        (asm::SLEEP, 0x0003),
        (asm::CLRWDT, 0x0004),
        (asm::PUSH, 0x0005),
        (asm::POP, 0x0006),
        (asm::DAW, 0x0007),
        (asm::TBLRD, 0x0008),
        (asm::TBLRD_POSTINC, 0x0009),
        (asm::TBLRD_POSTDEC, 0x000A),
        (asm::TBLRD_PREINC, 0x000B),
        (asm::TBLWT, 0x000C),
        (asm::TBLWT_POSTINC, 0x000D),
        (asm::TBLWT_POSTDEC, 0x000E),
        (asm::TBLWT_PREINC, 0x000F),
        (asm::RESET, 0x00FF),
        (asm::bz(0), 0xE000),
        (asm::bnn(-1), 0xE7FF),
    ];
    for (i, (got, want)) in cases.into_iter().enumerate() {
        assert_eq!(got, want, "case {i}: {got:#06x} != {want:#06x}");
        assert!(!is_invalid(got) && !is_two_word(got), "case {i}");
    }
}

#[test]
fn conditional_branch_condition_codes() {
    let enc = [
        asm::bz(5),
        asm::bnz(5),
        asm::bc(5),
        asm::bnc(5),
        asm::bov(5),
        asm::bnov(5),
        asm::bn(5),
        asm::bnn(5),
    ];
    for (cc, op) in (0u16..).zip(enc) {
        assert_eq!(op, 0xE005 | cc << 8);
    }
    assert_eq!(asm::bc(-128), 0xE280);
    assert_eq!(asm::bc(127), 0xE27F);
}

#[test]
fn bra_and_rcall_take_eleven_bit_offsets() {
    assert_eq!(asm::bra(-1), 0xD7FF);
    assert_eq!(asm::bra(1023), 0xD3FF);
    assert_eq!(asm::bra(-1024), 0xD400);
    assert_eq!(asm::rcall(-1), 0xDFFF);
    assert_eq!(asm::rcall(1023), 0xDBFF);
    assert_eq!(asm::rcall(-1024), 0xDC00);
    // Bits above the 11-bit field are dropped.
    assert_eq!(asm::bra(1024), asm::bra(-1024));
}

#[test]
fn two_word_encodings() {
    assert_eq!(asm::goto(0), [0xEF00, 0xF000]);
    assert_eq!(asm::goto(0x1F_FFFE), [0xEFFF, 0xFFFF]);
    assert_eq!(asm::goto(0x1235), asm::goto(0x1234), "bit 0 is dropped");
    assert_eq!(asm::call(0x0246, false), [0xEC23, 0xF001]);
    assert_eq!(asm::call(0x0246, true), [0xED23, 0xF001]);
    assert_eq!(asm::lfsr(0, 0x123), [0xEE01, 0xF023]);
    assert_eq!(asm::lfsr(2, 0xABC), [0xEE2A, 0xF0BC]);
    assert_eq!(asm::movff(0x123, 0xFFF), [0xC123, 0xFFFF]);
    assert_eq!(asm::movff(0x1123, 0x2456), [0xC123, 0xF456]);
    for [w1, w2] in [
        asm::goto(0x4000),
        asm::call(0x4000, true),
        asm::lfsr(1, 0x300),
        asm::movff(0x20, 0x30),
    ] {
        assert!(is_two_word(w1), "{w1:#06x}");
        assert!(!is_invalid(w1), "{w1:#06x}");
        // The second word executes as NOP on its own.
        assert_eq!(w2 >> 12, 0xF);
        assert!(!is_invalid(w2) && !is_two_word(w2));
    }
}

#[test]
fn program_flattens_mixed_instructions() {
    let p = asm::program([
        asm::movlw(1).into(),
        asm::goto(0x10).into(),
        asm::NOP.into(),
        asm::movff(1, 2).into(),
    ]);
    assert_eq!(p, [0x0E01, 0xEF08, 0xF000, 0x0000, 0xC001, 0xF002]);
    assert_eq!(Insn::from(0x1234), Insn::One(0x1234));
    assert_eq!(Insn::from([1, 2]), Insn::Two([1, 2]));
}

#[test]
fn opcode_space_classification_counts() {
    let two = (0..=u16::MAX).filter(|&op| is_two_word(op)).count();
    // MOVFF (0xC000..=0xCFFF) and CALL/LFSR/GOTO plus the reserved 0xEE patterns.
    assert_eq!(two, 16 * 256 + 4 * 256);
    let invalid: Vec<u16> = (0..=u16::MAX).filter(|&op| is_invalid(op)).collect();
    // 0x0001/2, 0x0014..=0x00FE, MOVLB with a non-zero high nibble, 0xE8xx–0xEBxx and
    // the LFSR patterns with bits 7:6 set or FSR number 3.
    assert_eq!(invalid.len(), 2 + 235 + 240 + 4 * 256 + 208);
    for op in [
        0x0001, 0x0002, 0x0014, 0x00FE, 0x0110, 0xE800, 0xEBFF, 0xEE40, 0xEE30,
    ] {
        assert!(invalid.contains(&op), "{op:#06x}");
    }
    for op in [
        0x0000, 0x0003, 0x0013, 0x00FF, 0x010F, 0xEE00, 0xEE2F, 0xF000, 0xFFFF,
    ] {
        assert!(!is_invalid(op), "{op:#06x}");
    }
}

#[test]
fn bra_extremes_reach_their_targets() {
    // bra(+1023) from 0: next PC 2 + 2·1023.
    let mut pic = chip(&[asm::bra(1023)]);
    assert_eq!(pic.step(), Some(2));
    assert_eq!(pic.pc(), 2 + 2 * 1023);

    let mut pic = chip(&[]);
    pic.load_words(0x1000, &[asm::bra(-1024)]);
    pic.set_pc(0x1000);
    pic.step();
    assert_eq!(pic.pc(), 0x1002 - 2048);

    // A backward branch below 0 wraps within the 21-bit PC.
    let mut pic = chip(&[asm::bra(-2)]);
    pic.step();
    assert_eq!(pic.pc(), 0x1F_FFFE);
    // Above the flash the fetch reads 0 (NOP).
    assert_eq!(pic.step(), Some(1));
    assert_eq!(pic.pc(), 0);
}

#[test]
fn rcall_extremes_push_the_return_address() {
    let mut pic = chip(&[]);
    pic.load_words(0x1000, &[asm::rcall(-1024)]);
    pic.set_pc(0x1000);
    assert_eq!(pic.step(), Some(2));
    assert_eq!(pic.pc(), 0x1002 - 2048);
    assert_eq!((pic.stack_pointer(), pic.tos()), (1, 0x1002));
}

#[test]
fn conditional_branch_extremes() {
    // BNZ -128 taken from 0x400 (Z clear after reset).
    let mut pic = chip(&[]);
    pic.load_words(0x400, &[asm::bnz(-128), asm::bz(127)]);
    pic.set_pc(0x400);
    assert_eq!(pic.step(), Some(2));
    assert_eq!(pic.pc(), 0x402 - 256);
    // BZ +127 not taken: one cycle, falls through.
    pic.set_pc(0x402);
    assert_eq!(pic.step(), Some(1));
    assert_eq!(pic.pc(), 0x404);
}
