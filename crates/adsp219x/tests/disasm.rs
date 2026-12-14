//! Disassembler text: one pinned string per instruction form, decoded from hand-built
//! words so the decoder and the formatter are checked together.

use adsp219x::decode::{Shift, ShiftSrc, XOperand, YOperand};
use adsp219x::{Compute, Cond, Instr, Reg, decode};

fn dis(w: u32) -> String {
    decode(w, 0).to_string()
}

fn dis2(w: u32, next: u32) -> String {
    decode(w, next).to_string()
}

#[track_caller]
fn check(cases: &[(u32, &str)]) {
    for &(w, want) in cases {
        assert_eq!(dis(w), want, "word {w:#08x}");
    }
}

#[test]
fn register_names_cover_all_four_groups_without_duplicates() {
    let names: Vec<String> = (0..4)
        .flat_map(|g| (0..16).map(move |c| Reg::new(g, c).to_string()))
        .collect();
    assert_eq!(names.len(), 64);
    let mut sorted = names.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), 64, "duplicate register names: {names:?}");
    assert_eq!(&names[..4], ["AX0", "AX1", "MX0", "MX1"]);
    assert_eq!(names[15], "SR0");
    assert_eq!(names[16 + 12], "IMASK");
    assert_eq!(names[16 + 15], "STACKA");
    assert_eq!(names[32 + 14], "CNTR");
    assert_eq!(names[48], "ASTAT");
    assert_eq!(names[48 + 7], "PX");
    assert_eq!(names[48 + 11], "IJPG");
    assert_eq!(names[63], "STACKP");
    // Reg::new masks out-of-range group and code.
    assert_eq!(Reg::new(4, 0x10).to_string(), "AX0");
}

#[test]
fn condition_names_follow_the_isr_table() {
    let names: Vec<String> = (0..16).map(|c| Cond(c).to_string()).collect();
    assert_eq!(
        names,
        [
            "EQ",
            "NE",
            "GT",
            "LE",
            "LT",
            "GE",
            "AV",
            "NOT AV",
            "AC",
            "NOT AC",
            "SWCOND",
            "NOT SWCOND",
            "MV",
            "NOT MV",
            "NOT CE",
            "TRUE"
        ]
    );
    // Only the low nibble counts.
    assert_eq!(Cond(0x10).to_string(), "EQ");
}

fn alu(amf: u8, z: bool) -> String {
    Compute {
        amf,
        z,
        x: XOperand::Xop(0),
        y: YOperand::Yop(0),
    }
    .to_string()
}

#[test]
fn every_alu_and_mac_function_has_its_own_text() {
    let mac = [
        (0x01, "MR = MX0 * MY0 (RND)"),
        (0x02, "MR = MR + MX0 * MY0 (RND)"),
        (0x03, "MR = MR - MX0 * MY0 (RND)"),
        (0x04, "MR = MX0 * MY0 (SS)"),
        (0x05, "MR = MX0 * MY0 (SU)"),
        (0x06, "MR = MX0 * MY0 (US)"),
        (0x07, "MR = MX0 * MY0 (UU)"),
        (0x08, "MR = MR + MX0 * MY0 (SS)"),
        (0x09, "MR = MR + MX0 * MY0 (SU)"),
        (0x0A, "MR = MR + MX0 * MY0 (US)"),
        (0x0B, "MR = MR + MX0 * MY0 (UU)"),
        (0x0C, "MR = MR - MX0 * MY0 (SS)"),
        (0x0D, "MR = MR - MX0 * MY0 (SU)"),
        (0x0E, "MR = MR - MX0 * MY0 (US)"),
        (0x0F, "MR = MR - MX0 * MY0 (UU)"),
    ];
    for (amf, want) in mac {
        assert_eq!(alu(amf, false), want, "amf {amf:#x}");
        assert_eq!(alu(amf, true), want.replace("MR", "SR"), "amf {amf:#x} z");
    }
    let alus = [
        (0x10, "AR = AY0"),
        (0x11, "AR = AY0 + 1"),
        (0x12, "AR = AX0 + AY0 + C"),
        (0x13, "AR = AX0 + AY0"),
        (0x14, "AR = NOT AY0"),
        (0x15, "AR = -AY0"),
        (0x16, "AR = AX0 - AY0 + C - 1"),
        (0x17, "AR = AX0 - AY0"),
        (0x18, "AR = AY0 - 1"),
        (0x19, "AR = AY0 - AX0"),
        (0x1A, "AR = AY0 - AX0 + C - 1"),
        (0x1B, "AR = NOT AX0"),
        (0x1C, "AR = AX0 AND AY0"),
        (0x1D, "AR = AX0 OR AY0"),
        (0x1E, "AR = AX0 XOR AY0"),
        (0x1F, "AR = ABS AX0"),
    ];
    for (amf, want) in alus {
        assert_eq!(alu(amf, false), want, "amf {amf:#x}");
        assert_eq!(
            alu(amf, true),
            want.replacen("AR", "AF", 1),
            "amf {amf:#x} z"
        );
    }
    assert_eq!(alu(0, false), "MR = ?amf0x0");
    assert_eq!(alu(0x20, false), "AR = ?amf0x20");
}

#[test]
fn operand_tables_differ_between_alu_and_mac() {
    let op = |amf, x, y| {
        Compute {
            amf,
            z: false,
            x,
            y,
        }
        .to_string()
    };
    let alu_x: Vec<String> = (0..8)
        .map(|c| op(0x13, XOperand::Xop(c), YOperand::Zero))
        .collect();
    assert_eq!(
        alu_x,
        [
            "AR = AX0 + 0",
            "AR = AX1 + 0",
            "AR = AR + 0",
            "AR = MR0 + 0",
            "AR = MR1 + 0",
            "AR = MR2 + 0",
            "AR = SR0 + 0",
            "AR = SR1 + 0"
        ]
    );
    let mac_x: Vec<String> = (0..8)
        .map(|c| op(0x04, XOperand::Xop(c), YOperand::Zero))
        .collect();
    assert_eq!(mac_x[0], "MR = MX0 * 0 (SS)");
    assert_eq!(mac_x[1], "MR = MX1 * 0 (SS)");
    assert_eq!(mac_x[7], "MR = SR1 * 0 (SS)");
    let alu_y: Vec<String> = (0..4)
        .map(|c| op(0x13, XOperand::Xop(0), YOperand::Yop(c)))
        .collect();
    assert_eq!(
        alu_y,
        [
            "AR = AX0 + AY0",
            "AR = AX0 + AY1",
            "AR = AX0 + AF",
            "AR = AX0 + 0"
        ]
    );
    let mac_y: Vec<String> = (0..4)
        .map(|c| op(0x04, XOperand::Xop(0), YOperand::Yop(c)))
        .collect();
    assert_eq!(
        mac_y,
        [
            "MR = MX0 * MY0 (SS)",
            "MR = MX0 * MY1 (SS)",
            "MR = MX0 * SR1 (SS)",
            "MR = MX0 * 0 (SS)"
        ]
    );
    assert_eq!(
        op(0x13, XOperand::Reg(0xB), YOperand::Reg(0x8)),
        "AR = SI + MR2"
    );
    assert_eq!(
        op(0x13, XOperand::Xop(1), YOperand::Const(0x8000)),
        "AR = AX1 + 0x8000"
    );
    assert_eq!(
        op(0x04, XOperand::Xop(1), YOperand::Square),
        "MR = MX1 * MX1 (SS)"
    );
}

#[test]
fn every_shift_function_has_its_own_text() {
    let want = [
        "SR = LSHIFT SI (HI)",
        "SR = SR OR LSHIFT SI (HI)",
        "SR = LSHIFT SI (LO)",
        "SR = SR OR LSHIFT SI (LO)",
        "SR = ASHIFT SI (HI)",
        "SR = SR OR ASHIFT SI (HI)",
        "SR = ASHIFT SI (LO)",
        "SR = SR OR ASHIFT SI (LO)",
        "SR = NORM SI (HI)",
        "SR = SR OR NORM SI (HI)",
        "SR = NORM SI (LO)",
        "SR = SR OR NORM SI (LO)",
        "SE = EXP SI (HI)",
        "SE = EXP SI (HIX)",
        "SE = EXP SI (LO)",
        "SB = EXPADJ SI",
    ];
    for (sf, want) in (0u8..).zip(want) {
        let s = Shift {
            sf,
            x: ShiftSrc::Xop(0),
        };
        assert_eq!(s.to_string(), want, "sf {sf:#x}");
    }
    let xs: Vec<String> = (0..8)
        .map(|c| {
            Shift {
                sf: 0,
                x: ShiftSrc::Xop(c),
            }
            .to_string()
        })
        .collect();
    assert_eq!(xs[1], "SR = LSHIFT SR2 (HI)");
    assert_eq!(xs[2], "SR = LSHIFT AR (HI)");
    assert_eq!(xs[7], "SR = LSHIFT SR1 (HI)");
    let r = Shift {
        sf: 4,
        x: ShiftSrc::Reg(0x5),
    };
    assert_eq!(r.to_string(), "SR = ASHIFT AY1 (HI)");
}

#[test]
fn control_flow_instructions() {
    check(&[
        (0x00_0000, "NOP"),
        (0x02_0000, "IDLE 0"),
        (0x02_0003, "IDLE 3"),
        (0x19_FFD0, "IF EQ JUMP -3"),
        (0x1A_005F, "JUMP +5 (DB)"),
        (0x1C_1004, "CALL +256"),
        (0x1F_FFF7, "CALL -1"),
        (0x1C_100C, "CALL +256 (DB)"),
        (0x16_012E, "DO +18 UNTIL CE"),
        (0x16_012F, "DO +18 UNTIL FOREVER"),
        (0x16_0120, "DO +18 UNTIL EQ"),
        (0x0B_2008, "IF EQ JUMP (I6)"),
        (0x0B_C0F4, "CALL (I1) (DB)"),
        (0x0A_00F0, "RTS"),
        (0x0A_E020, "IF GT RTI (SS) (DB)"),
        (0x0A_40F0, "RTI"),
        (0x07_0023, "CLRINT 3"),
        (0x07_000A, "SETINT 10"),
    ]);
    assert_eq!(dis2(0x05_001F, 0x2_3450), "LJUMP 0x012345");
    assert_eq!(dis2(0x05_1010, 0x2_3450), "IF EQ LCALL 0x012345");
}

#[test]
fn memory_and_register_transfers() {
    check(&[
        (0xC0_0000, "AX0 = DM(I0 += M0), AY0 = PM(I4 += M4)"),
        (
            0xC2_6000,
            "AR = AX0 + AY0, AX0 = DM(I0 += M0), AY0 = PM(I4 += M4)",
        ),
        (0xFC_009E, "MX1 = DM(I3 += M2), MY1 = PM(I6 += M5)"),
        (0x81_234A, "AR = DM(0x1234)"),
        (0x91_234A, "DM(0x1234) = AR"),
        (0xA0_0F0D, "M5 = DM(0x00f0)"),
        (0xA0_0F02, "I2 = DM(0x00f0)"),
        (0xB0_0F0F, "DM(0x00f0) = M7"),
        (0x60_00F7, "SR0 = DM(I1 += M3)"),
        (0x78_0026, "DM(I5 += M6) = MX0"),
        (0x64_8100, "SR = MX1 * MY0 (SS), AX0 = DM(I0 += M0)"),
        (0x41_2340, "AX0 = 0x1234"),
        (0x5F_FFF3, "I3 = 0xffff"),
        (0x30_000B, "L7 = 0x0"),
        (0x10_ABC8, "DMPG1 = 0xabc"),
        (0x28_00AB, "AR = SI"),
        (0x2A_60AB, "AR = AX0 + AY0, AR = SI"),
        (0x2A_60AA, "NONE = AR = AX0 + AY0"),
        (0x0D_0C01, "ASTAT = AX1"),
        (0x09_BFE6, "DM(I5 += -2) = AR"),
        (0x08_AFE6, "AR = DM(I5 + -2)"),
        (0x06_FFFA, "IO(0x3ff) = AR"),
        (0x06_8120, "AX0 = IO(0x012)"),
        (0x06_1FFA, "REG(0xff) = AR"),
        (0x06_0050, "AX0 = REG(0x05)"),
        (0x15_F370, "PM(I4 += M4) = PX"),
        (0x15_0006, "AX0 = DM(I1 + M2)"),
        (0x15_5949, "DM(I2 += M1) = M0, M0 = I2"),
        (0x01_A006, "MODIFY(I5 += M6)"),
        (0x01_0FF4, "MODIFY(I1 += -1)"),
    ]);
    assert_eq!(dis2(0x07_CCD0, 0xA_B0EF), "PM(I0 += M0) = 0xabcdef");
    assert_eq!(dis2(0x07_A341, 0x1_2000), "DM(I4 += M5) = 0x1234");
}

#[test]
fn conditional_compute_operand_forms() {
    check(&[
        (0x22_6000, "IF EQ AR = AX0 + AY0"),
        (0x22_780F, "AR = AX0 + 0"),
        (0x22_6B20, "AR = SI + AX0"),
        (0x22_7B20, "AR = SI + 0"),
        (0x22_689F, "AR = AX0 + 0x40"),
        (0x22_68BF, "AR = AX0 + 0xffbf"),
        (0x20_801F, "MR = MX0 * MX0 (SS)"),
        (0x26_600F, "AF = AX0 + AY0"),
        // A type 9 word with AMF 0 has no named function.
        (0x20_000F, "MR = ?amf0x0"),
    ]);
}

#[test]
fn shifter_instructions() {
    check(&[
        (0x12_0000, "SR = LSHIFT SI (HI), AX0 = DM(I0 += M0)"),
        (0x12_1000, "SR = SR OR LSHIFT SI (HI), AX0 = DM(I0 += M0)"),
        (0x13_18A4, "SR = SR OR LSHIFT SI (HI), DM(I5 += M4) = AR"),
        (0x14_4BFA, "SR = ASHIFT SI (HI), SR0 = AR"),
        (0x0F_4BFD, "SR = ASHIFT SI BY -3 (HI)"),
        (0x0F_2A07, "SR = LSHIFT AR BY 7 (LO)"),
        (0x0E_FA01, "IF NE SB = EXPADJ AR"),
        (0x0E_CB0F, "SE = EXP SI (HI)"),
    ]);
}

#[test]
fn mode_stack_and_misc_instructions() {
    check(&[
        (0x0C_0003, "ENA INT"),
        (0x0C_8C00, "DIS TI, ENA AR_SAT"),
        (
            0x0C_FFFF,
            "ENA TI, ENA M_MODE, ENA AR_SAT, ENA AV_LATCH, ENA BIT_REV, ENA SEC_REG, \
             ENA SEC_DAG, ENA INT",
        ),
        (0x0C_0000, "NOP /* empty mode/stack op */"),
        (0x04_0080, "FLUSH CACHE"),
        (0x04_00E0, "FLUSH CACHE, PUSH PC"),
        (0x04_0012, "POP LOOP, POP STS"),
        (0x04_007B, "PUSH PC, PUSH LOOP, PUSH STS"),
        (0x04_0000, "NOP /* empty mode/stack op */"),
        (0x03_D100, "DIVQ AX1"),
        (0x03_8A00, "DIVS AY1, AR"),
        (0x03_0000, "SAT MR"),
        (0x03_4000, "SAT SR"),
    ]);
}

#[test]
fn undefined_words_print_as_data() {
    check(&[
        (0x02_8000, ".word 0x028000  /* undefined */"),
        (0x0F_8000, ".word 0x0f8000  /* undefined */"),
        (0x03_A000, ".word 0x03a000  /* undefined */"),
        (0x15_0800, ".word 0x150800  /* undefined */"),
        (0x11_0000, ".word 0x110000  /* undefined */"),
        (0x17_0000, ".word 0x170000  /* undefined */"),
    ]);
    // Bits above 24 are ignored.
    assert_eq!(dis(0xFF00_0000), "NOP");
}

#[test]
fn instruction_lengths() {
    assert_eq!(decode(0x07_CCD0, 0).words(), 2);
    assert_eq!(decode(0x07_A341, 0).words(), 2);
    assert_eq!(decode(0x05_001F, 0).words(), 2);
    assert_eq!(decode(0x07_0023, 0).words(), 1);
    assert_eq!(Instr::Nop.words(), 1);
}

/// FNV-1a, so the fingerprint does not depend on the standard library's hasher.
fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01B3);
    }
}

#[test]
fn sampled_opcode_space_disassembles_to_a_pinned_listing() {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    let mut undefined = 0u32;
    let mut count = 0u32;
    for w in (0..1u32 << 24).step_by(97) {
        let i = decode(w, w.rotate_left(7));
        let text = i.to_string();
        assert!(!text.is_empty());
        assert_eq!(
            matches!(i, Instr::Undefined(_)),
            text.starts_with(".word"),
            "{w:#08x}: {text}"
        );
        undefined += u32::from(matches!(i, Instr::Undefined(_)));
        count += 1;
        fnv(&mut h, text.as_bytes());
        fnv(&mut h, b"\n");
    }
    assert_eq!(count, 172_961);
    assert_eq!(undefined, 2553);
    assert_eq!(h, 0x8C13_5F14_5F90_8D52, "listing changed");
}
