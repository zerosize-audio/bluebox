//! Program-space reads (flash, ID, configuration, device ID), ID and configuration
//! self-programming, data EEPROM reads and interrupted EEPROM writes.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::chip;
use pic18::asm;
use pic18::sfr::*;
use pic18::{ConfigWords, CpuState, FirmwareImage, NullBoard, Pic18, ResetKind};

fn set_tblptr(pic: &mut Pic18<NullBoard>, addr: u32) {
    pic.write_data(TBLPTRU, (addr >> 16) as u8);
    pic.write_data(TBLPTRH, (addr >> 8) as u8);
    pic.write_data(TBLPTRL, addr as u8);
}

/// Sets `con | WREN`, unlocks and sets WR (all through data writes at the current time).
fn unlock_write(pic: &mut Pic18<NullBoard>, con: u8) {
    pic.write_data(EECON1, con | EECON1_WREN);
    pic.write_data(EECON2, 0x55);
    pic.write_data(EECON2, 0xAA);
    pic.write_data(EECON1, con | EECON1_WREN | EECON1_WR);
}

#[test]
fn program_space_regions_as_seen_by_table_reads() {
    let mut img = FirmwareImage::from_bin(&[0x11, 0x22]).unwrap();
    img.id = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut pic = Pic18::new(NullBoard, ConfigWords::default());
    pic.load_image(&img);
    let cfg = ConfigWords::default();
    for (addr, want) in [
        (0x0000, 0x11),
        (0x0001, 0x22),
        (0x7FFF, 0xFF),
        (0x8000, 0x00),
        (0x1F_FFFF, 0x00),
        (0x20_0000, 1),
        (0x20_0007, 8),
        (0x20_0008, 0x00),
        (0x30_0001, cfg.bytes[1]),
        (0x30_000D, cfg.bytes[13]),
        (0x30_000E, 0x00),
        (0x3F_FFFD, 0x00),
        (0x3F_FFFE, 0x20), // DEVID1: PIC18F452, revision 0
        (0x3F_FFFF, 0x04), // DEVID2
    ] {
        assert_eq!(pic.read_program_byte(addr), want, "{addr:#08x}");
    }
}

#[test]
fn tblrd_pre_increment_wraps_the_22_bit_pointer() {
    let mut pic = chip(&[asm::TBLRD_POSTINC, asm::TBLRD_PREINC, asm::TBLRD_POSTDEC]);
    set_tblptr(&mut pic, 0x3F_FFFF);
    assert_eq!(pic.step(), Some(2));
    assert_eq!((pic.tablat(), pic.tblptr()), (0x04, 0));
    // TBLRD+* from 0: reads address 1 (the second byte of TBLRD*+ = 0x00).
    pic.step();
    assert_eq!((pic.tablat(), pic.tblptr()), (0x00, 1));
    // TBLRD*- at 1, then 0 → 0x3FFFFF on the next post-decrement.
    pic.step();
    assert_eq!(pic.tblptr(), 0);
    pic.set_pc(4);
    pic.step();
    assert_eq!((pic.tablat(), pic.tblptr()), (0x09, 0x3F_FFFF));
}

#[test]
fn tblptr_upper_byte_is_six_bits() {
    let mut pic = chip(&[]);
    set_tblptr(&mut pic, 0xFF_1234);
    assert_eq!(pic.tblptr(), 0x3F_1234);
    assert_eq!(pic.peek_data(TBLPTRU), 0x3F);
}

#[test]
fn configuration_write_takes_the_matching_holding_register() {
    // Load holding register 6 with 0x84 (STVREN off) and register 1 with a mode.
    let mut pic = chip(&[asm::TBLWT, asm::TBLWT]);
    set_tblptr(&mut pic, 0x30_0006);
    pic.write_data(TABLAT, 0x84);
    pic.step();
    unlock_write(&mut pic, EECON1_EEPGD | EECON1_CFGS);
    assert!(!pic.config().stvren());
    assert_eq!(pic.config().bytes[6], 0x84);
    // The CPU stalls for TIW (2 ms = 80 000 Fosc) after the WR cycle.
    let CpuState::Stalled { until } = pic.state() else {
        panic!("not stalled: {:?}", pic.state());
    };
    assert_eq!(until, pic.now() + 4 + 80_000);
    pic.run_until(until - 4);
    assert_ne!(pic.peek_data(EECON1) & EECON1_WR, 0);
    assert_eq!(pic.pc(), 2, "nothing executes while stalled");
    pic.run_until(until);
    assert_eq!(pic.peek_data(EECON1) & EECON1_WR, 0);
    assert_ne!(pic.peek_data(PIR2) & PIR2_EEIF, 0);

    // Unimplemented configuration bits cannot be set.
    set_tblptr(&mut pic, 0x30_0001);
    pic.write_data(TABLAT, 0xFF);
    pic.set_pc(2);
    pic.step();
    unlock_write(&mut pic, EECON1_EEPGD | EECON1_CFGS);
    assert_eq!(pic.config().bytes[1], 0x27);
    assert_eq!(pic.read_program_byte(0x30_0001), 0x27);
}

#[test]
fn configuration_write_outside_the_config_bytes_changes_nothing() {
    let mut pic = chip(&[asm::TBLWT]);
    set_tblptr(&mut pic, 0x30_000E);
    pic.write_data(TABLAT, 0x00);
    pic.step();
    let before = *pic.config();
    unlock_write(&mut pic, EECON1_EEPGD | EECON1_CFGS);
    assert_eq!(*pic.config(), before);
    assert!(matches!(pic.state(), CpuState::Stalled { .. }));
}

#[test]
fn id_locations_are_programmed_by_anding_the_holding_registers() {
    // TBLWT*+ ×7 then TBLWT* leaves TBLPTR on 0x200007 (inside the ID block).
    let mut words = vec![asm::TBLWT_POSTINC; 7];
    words.push(asm::TBLWT);
    let mut pic = chip(&words);
    set_tblptr(&mut pic, 0x20_0000);
    pic.write_data(TABLAT, 0x3C);
    pic.run_instructions(8);
    assert_eq!(pic.tblptr(), 0x20_0007);
    unlock_write(&mut pic, EECON1_EEPGD);
    for i in 0..8 {
        assert_eq!(pic.read_program_byte(0x20_0000 + i), 0x3C);
    }
    // A second write can only clear more bits.
    pic.run_until(pic.now() + 100_000);
    pic.set_pc(0);
    pic.write_data(TABLAT, 0xF0);
    set_tblptr(&mut pic, 0x20_0000);
    pic.run_instructions(8);
    unlock_write(&mut pic, EECON1_EEPGD);
    assert_eq!(pic.read_program_byte(0x20_0003), 0x30);
}

#[test]
fn eeprom_read_with_rd() {
    let mut pic = chip(&[]);
    pic.eeprom_mut()[0x42] = 0x99;
    pic.write_data(EEADR, 0x42);
    pic.write_data(EECON1, EECON1_RD);
    assert_eq!(pic.peek_data(EEDATA), 0x99);
    assert_eq!(pic.peek_data(EECON1) & EECON1_RD, 0, "RD reads back as 0");
    // With EEPGD set, RD does not touch EEDATA.
    pic.eeprom_mut()[0x42] = 0x11;
    pic.write_data(EECON1, EECON1_EEPGD | EECON1_RD);
    assert_eq!(pic.peek_data(EEDATA), 0x99);
}

#[test]
fn eeprom_registers_are_locked_during_a_write() {
    let mut pic = chip(&[]);
    pic.write_data(EEADR, 0x05);
    pic.write_data(EEDATA, 0xC3);
    unlock_write(&mut pic, 0);
    assert_ne!(pic.peek_data(EECON1) & EECON1_WR, 0);
    assert_eq!(pic.state(), CpuState::Running, "EEPROM writes do not stall");
    pic.write_data(EEADR, 0x06);
    pic.write_data(EEDATA, 0x00);
    pic.write_data(EECON1, 0);
    assert_eq!((pic.peek_data(EEADR), pic.peek_data(EEDATA)), (0x05, 0xC3));
    assert_eq!(pic.peek_data(EECON1), EECON1_WREN | EECON1_WR);
    // TDEW = 4 ms = 160 000 Fosc after the next instruction cycle.
    pic.run_until(4 + 160_000 - 4);
    assert_eq!(pic.eeprom()[5], 0xFF);
    pic.run_until(4 + 160_000);
    assert_eq!(pic.eeprom()[5], 0xC3);
    assert_eq!(pic.peek_data(EECON1), EECON1_WREN);
    assert_ne!(pic.peek_data(PIR2) & PIR2_EEIF, 0);
}

#[test]
fn unlock_sequence_must_be_55_then_aa() {
    for seq in [
        &[0x55, 0x12, 0xAA][..],
        &[0xAA, 0x55][..],
        &[0x55, 0xAA, 0x55][..],
        &[][..],
    ] {
        let mut pic = chip(&[]);
        pic.write_data(EECON1, EECON1_WREN);
        for &v in seq {
            pic.write_data(EECON2, v);
        }
        pic.write_data(EECON1, EECON1_WREN | EECON1_WR);
        assert_eq!(pic.peek_data(EECON1) & EECON1_WR, 0, "{seq:x?}");
    }
    // A lone 0x55 restarts the sequence: 55 55 AA unlocks.
    let mut pic = chip(&[]);
    pic.write_data(EECON1, EECON1_WREN);
    for v in [0x55, 0x55, 0xAA] {
        pic.write_data(EECON2, v);
    }
    pic.write_data(EECON1, EECON1_WREN | EECON1_WR);
    assert_ne!(pic.peek_data(EECON1) & EECON1_WR, 0);
}

#[test]
fn wr_needs_wren_set_before_the_write() {
    let mut pic = chip(&[]);
    pic.write_data(EECON2, 0x55);
    pic.write_data(EECON2, 0xAA);
    // WREN and WR in the same write: WREN was not set before.
    pic.write_data(EECON1, EECON1_WREN | EECON1_WR);
    assert_eq!(pic.peek_data(EECON1), EECON1_WREN);
}

#[test]
fn reset_during_an_eeprom_write_sets_wrerr() {
    let mut pic = chip(&[]);
    pic.write_data(EEADR, 0x07);
    pic.write_data(EEDATA, 0x00);
    unlock_write(&mut pic, 0);
    pic.run_until(1000);
    pic.reset(ResetKind::Mclr);
    assert_eq!(pic.peek_data(EECON1), EECON1_WRERR);
    pic.run_until(400_000);
    assert_eq!(pic.eeprom()[7], 0xFF, "the interrupted write never lands");
    // A power-on reset clears EECON1 completely.
    pic.reset(ResetKind::PowerOn);
    assert_eq!(pic.peek_data(EECON1), 0);
}

#[test]
fn flash_write_with_pointer_outside_flash_and_ids_only_resets_holding_registers() {
    let mut pic = chip(&[asm::TBLWT]);
    set_tblptr(&mut pic, 0x10_0000);
    pic.write_data(TABLAT, 0x00);
    pic.step();
    unlock_write(&mut pic, EECON1_EEPGD);
    assert!(matches!(pic.state(), CpuState::Stalled { .. }));
    pic.run_until(pic.now() + 100_000);
    // The holding registers were reset to 0xFF: a write at 0 changes nothing.
    set_tblptr(&mut pic, 0);
    let before = pic.flash()[..8].to_vec();
    unlock_write(&mut pic, EECON1_EEPGD);
    assert_eq!(&pic.flash()[..8], &before[..]);
}
