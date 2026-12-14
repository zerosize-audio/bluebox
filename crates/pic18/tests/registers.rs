//! SFR power-on values, write masks and read-only bits, the data-memory map, the return
//! stack registers and the non-power-on resets.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::chip;
use pic18::asm;
use pic18::sfr::*;
use pic18::{ConfigWords, CpuState, NullBoard, Pic18, ResetKind};

/// Values of 0xF80..=0xFFF right after power-on with the default configuration (HS-PLL,
/// so RA6 is not a port pin; ADCON1 = 0, so PORTA's analog pins read 0).
const POR: [u8; 128] = [
    0x10, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, //
    0x00, 0x00, 0x3F, 0xFF, 0xFF, 0xFF, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xFF, //
    0x00, 0x00, 0x1F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00,
    0x00, //
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, //
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00,
    0x00, //
    0x1C, 0x00, 0x05, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, //
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, //
    0xC0, 0xF5, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, //
];

fn fresh() -> Pic18<NullBoard> {
    Pic18::new(NullBoard, ConfigWords::default())
}

#[test]
fn power_on_sfr_values() {
    let pic = fresh();
    for (i, &want) in POR.iter().enumerate() {
        let addr = 0xF80 + i as u16;
        assert_eq!(pic.peek_data(addr), want, "{addr:#05x} {:?}", name(addr));
    }
    // Named spot checks of the table.
    assert_eq!(pic.peek_data(INTCON2), 0xF5);
    assert_eq!(pic.peek_data(INTCON3), 0xC0);
    assert_eq!(pic.peek_data(T0CON), 0xFF);
    assert_eq!(pic.peek_data(PR2), 0xFF);
    assert_eq!(pic.peek_data(IPR1), 0xFF);
    assert_eq!(pic.peek_data(IPR2), 0x1F);
    assert_eq!(pic.peek_data(TXSTA), TXSTA_TRMT);
    assert_eq!(pic.peek_data(RCON), RCON_RI | RCON_TO | RCON_PD);
    assert_eq!(pic.peek_data(LVDCON), 0x05);
    assert_eq!(pic.peek_data(TRISE), 0x07);
    assert_eq!(
        (pic.pc(), pic.w(), pic.bsr(), pic.stack_pointer()),
        (0, 0, 0, 0)
    );
    assert_eq!(pic.state(), CpuState::Running);
}

#[test]
fn sfr_write_masks() {
    // (register, value read back after writing 0xFF, after then writing 0x00)
    let cases: [(u16, u8, u8); 30] = [
        (LATA, 0x3F, 0x00),
        (LATE, 0x07, 0x00),
        (TRISA, 0x3F, 0x00),
        (TRISE, 0x37, 0x00),
        (PIE1, 0xFF, 0x00),
        (PIR1, 0xCF, 0x00), // TXIF and RCIF are read-only
        (IPR2, 0x1F, 0x00),
        (PIR2, 0x1F, 0x00),
        (PIE2, 0x1F, 0x00),
        (CCP2CON, 0x3F, 0x00),
        (CCP1CON, 0x3F, 0x00),
        (ADCON1, 0xCF, 0x00),
        (SSPSTAT, 0xC0, 0x00), // only SMP and CKE are writable
        (T2CON, 0x7F, 0x00),
        (RCON, 0x9F, 0x0C), // TO and PD are read-only
        (WDTCON, 0x01, 0x00),
        (LVDCON, 0x3F, 0x00),
        (OSCCON, 0x01, 0x00),
        (STATUS, 0x1F, 0x00),
        (FSR2H, 0x0F, 0x00),
        (BSR, 0x0F, 0x00),
        (FSR1H, 0x0F, 0x00),
        (FSR0H, 0x0F, 0x00),
        (INTCON3, 0xDB, 0x00),
        (INTCON2, 0xF5, 0x00),
        (TBLPTRU, 0x3F, 0x00),
        (PCLATU, 0x1F, 0x00),
        (EECON2, 0x00, 0x00), // write-only
        (PRODH, 0xFF, 0x00),
        (SSPADD, 0xFF, 0x00),
    ];
    for (reg, ones, zeros) in cases {
        let mut pic = fresh();
        pic.write_data(reg, 0xFF);
        assert_eq!(pic.peek_data(reg), ones, "{:?} after 0xFF", name(reg));
        pic.write_data(reg, 0x00);
        assert_eq!(pic.peek_data(reg), zeros, "{:?} after 0x00", name(reg));
    }
}

#[test]
fn unimplemented_sfr_addresses_read_zero_and_ignore_writes() {
    let unimplemented: Vec<u16> = (0xF80..=0xFFF).filter(|&a| name(a).is_none()).collect();
    assert_eq!(
        unimplemented,
        [
            0xF85, 0xF86, 0xF87, 0xF88, 0xF8E, 0xF8F, 0xF90, 0xF91, 0xF97, 0xF98, 0xF99, 0xF9A,
            0xF9B, 0xF9C, 0xFA3, 0xFA4, 0xFA5, 0xFAA, 0xFB0, 0xFB4, 0xFB5, 0xFB6, 0xFB7, 0xFB8,
            0xFB9, 0xFC0, 0xFD4
        ]
    );
    let mut pic = fresh();
    for &a in &unimplemented {
        pic.write_data(a, 0xA5);
        assert_eq!(pic.read_data(a), 0, "{a:#05x}");
    }
}

#[test]
fn sfr_names_are_unique_and_cover_the_sfr_space_only() {
    let named: Vec<(u16, &str)> = (0..=0xFFFu16)
        .filter_map(|a| name(a).map(|n| (a, n)))
        .collect();
    assert_eq!(named.len(), 101);
    assert!(named.iter().all(|&(a, _)| a >= 0xF80));
    let mut unique: Vec<&str> = named.iter().map(|&(_, n)| n).collect();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), 101);
    for (addr, n) in [
        (TOSU, "TOSU"),
        (PLUSW0, "PLUSW0"),
        (PREINC1, "PREINC1"),
        (POSTDEC2, "POSTDEC2"),
        (TMR0L, "TMR0L"),
        (SSPCON2, "SSPCON2"),
        (CCPR2L, "CCPR2L"),
        (RCREG, "RCREG"),
        (LATB, "LATB"),
        (PORTA, "PORTA"),
    ] {
        assert_eq!(name(addr), Some(n));
    }
    assert_eq!(name(0x1000), None);
    assert_eq!(name(0x0020), None);
}

#[test]
fn gpr_space_ends_at_bank_five() {
    let mut pic = fresh();
    pic.write_data(0x5FF, 0x11);
    pic.write_data(0x600, 0x22);
    pic.write_data(0xF7F, 0x33);
    assert_eq!(pic.peek_data(0x5FF), 0x11);
    assert_eq!(pic.peek_data(0x600), 0);
    assert_eq!(pic.peek_data(0xF7F), 0);
    // Addresses wrap at 12 bits.
    pic.write_data(0x1020, 0x44);
    assert_eq!(pic.peek_data(0x020), 0x44);
}

#[test]
fn rcon_and_pir1_read_only_bits_keep_their_hardware_value() {
    let mut pic = fresh();
    pic.write_data(RCON, 0);
    assert_eq!(pic.peek_data(RCON), RCON_TO | RCON_PD);
    // TXIF set by enabling the transmitter survives a PIR1 clear.
    pic.write_data(RCSTA, RCSTA_SPEN);
    pic.write_data(TXSTA, TXSTA_TXEN);
    assert_ne!(pic.peek_data(PIR1) & PIR1_TXIF, 0);
    pic.write_data(PIR1, 0);
    assert_eq!(pic.peek_data(PIR1), PIR1_TXIF);
}

#[test]
fn sfr_writes_are_counted_per_register() {
    let mut pic = chip(&[
        asm::movwf(PRODL as u8, asm::ACCESS),
        asm::movwf(0x20, asm::ACCESS),
    ]);
    pic.write_data(PRODL, 1);
    pic.write_data(PRODL, 2);
    pic.run_instructions(2);
    let s = pic.stats();
    assert_eq!(s.sfr_writes[usize::from(PRODL - 0xF80)], 3);
    assert_eq!(
        s.sfr_writes.iter().sum::<u64>(),
        3,
        "GPR writes are not counted"
    );
    assert_eq!(s.instructions, 2);
}

#[test]
fn stkptr_writes_set_the_pointer_and_only_clear_flags() {
    // Underflow with STVREN off sets STKUNF.
    let mut pic = Pic18::new(NullBoard, ConfigWords::default().with_stvren(false));
    pic.load_words(0, &[asm::POP]);
    pic.step();
    assert_eq!(pic.peek_data(STKPTR), STKPTR_STKUNF);
    assert_eq!(pic.stats().stack_underflows, 1);
    // Writing 1s to the flags leaves them; the pointer takes bits 4:0.
    pic.write_data(STKPTR, 0xFF);
    assert_eq!(pic.peek_data(STKPTR), STKPTR_STKUNF | 0x1F);
    pic.write_data(STKPTR, 0x03);
    assert_eq!(pic.peek_data(STKPTR), 0x03);
    assert_eq!(pic.stack_pointer(), 3);
}

#[test]
fn tos_writes_change_the_top_entry_but_not_an_empty_stack() {
    let mut pic = chip(&[asm::PUSH]);
    pic.write_data(TOSL, 0x12);
    pic.write_data(TOSU, 0xFF);
    assert_eq!(pic.tos(), 0, "SP = 0: TOS writes are ignored");
    pic.step();
    assert_eq!((pic.stack_pointer(), pic.tos()), (1, 2));
    pic.write_data(TOSU, 0xFF);
    pic.write_data(TOSH, 0x34);
    pic.write_data(TOSL, 0x56);
    assert_eq!(pic.tos(), 0x1F_3456);
    assert_eq!(pic.stack_entry(1), 0x1F_3456);
    assert_eq!(
        (
            pic.peek_data(TOSU),
            pic.peek_data(TOSH),
            pic.peek_data(TOSL)
        ),
        (0x1F, 0x34, 0x56)
    );
}

#[test]
fn push_onto_a_full_stack() {
    // STVREN off: the 31st push sets STKFUL, a 32nd keeps SP at 31 and entry 31 intact.
    let mut pic = Pic18::new(NullBoard, ConfigWords::default().with_stvren(false));
    pic.load_words(0, &[asm::PUSH]);
    pic.write_data(STKPTR, 30);
    pic.step();
    assert_eq!(pic.stack_pointer(), 31);
    assert_eq!(pic.peek_data(STKPTR) & STKPTR_STKFUL, STKPTR_STKFUL);
    let top = pic.stack_entry(31);
    pic.set_pc(0);
    pic.step();
    assert_eq!((pic.stack_pointer(), pic.stack_entry(31)), (31, top));
    assert_eq!(pic.stats().stack_overflows, 2);

    // STVREN on, pointer forced to 31: the push resets the chip.
    let mut pic = chip(&[]);
    pic.load_words(0x100, &[asm::PUSH]);
    pic.set_pc(0x100);
    pic.write_data(STKPTR, 31);
    pic.step();
    assert_eq!(pic.pc(), 0);
    assert_eq!(pic.stack_pointer(), 0);
    assert_eq!(pic.peek_data(STKPTR), STKPTR_STKFUL);
    assert_eq!(pic.stats().resets, 1);
}

#[test]
fn mclr_reset_keeps_ram_timer1_and_rcon_flags() {
    let mut pic = fresh();
    pic.write_data(0x20, 0x5A);
    pic.write_data(T1CON, 0x80);
    pic.write_data(INTCON2, 0);
    pic.write_data(RCON, 0x80); // IPEN; RI cleared
    pic.set_w(0x77);
    pic.set_pc(0x200);
    pic.reset(ResetKind::Mclr);
    assert_eq!(pic.peek_data(0x20), 0x5A);
    assert_eq!(pic.peek_data(T1CON), 0x80);
    assert_eq!(pic.peek_data(INTCON2), 0xF5);
    assert_eq!(pic.peek_data(RCON), RCON_TO | RCON_PD);
    assert_eq!((pic.pc(), pic.w()), (0, 0x77), "W is unchanged by a reset");
    assert_eq!(pic.stats().resets, 1);
}

#[test]
fn reset_kinds_set_rcon() {
    let mut pic = fresh();
    pic.reset(ResetKind::Instruction);
    assert_eq!(pic.peek_data(RCON), RCON_TO | RCON_PD, "RI cleared");
    let mut pic = fresh();
    pic.reset(ResetKind::Watchdog);
    assert_eq!(pic.peek_data(RCON), RCON_RI | RCON_PD, "TO cleared");
    let mut pic = fresh();
    pic.reset(ResetKind::StackUnderflow);
    assert_eq!(pic.peek_data(STKPTR), STKPTR_STKUNF);
    assert_eq!(pic.peek_data(RCON), RCON_RI | RCON_TO | RCON_PD);
    pic.reset(ResetKind::PowerOn);
    assert_eq!(pic.peek_data(STKPTR), 0, "power-on clears the stack flags");
    assert_eq!(pic.stats().resets, 1, "power-on is not counted");
}

#[test]
fn accessors_expose_board_config_and_timing() {
    let cfg = ConfigWords::default().with_stvren(false);
    let mut pic = Pic18::new(NullBoard, cfg);
    assert_eq!(*pic.config(), cfg);
    assert_eq!(pic.timing().fosc_hz, 40_000_000);
    pic.refresh_board();
    let _: &mut NullBoard = pic.board_mut();
    let board: NullBoard = pic.into_board();
    assert_eq!(board, NullBoard);
}
