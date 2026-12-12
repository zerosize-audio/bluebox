//! Data EEPROM and flash self-programming sequences, and the HEX/BIN loaders.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{chip, prog};
use pic18::asm::{self, ACCESS, Insn};
use pic18::sfr::*;
use pic18::{ConfigWords, FirmwareImage, HexError, NullBoard, Pic18};

const fn a(reg: u16) -> u8 {
    reg as u8
}

fn unlock_and_write() -> Vec<Insn> {
    vec![
        asm::movlw(0x55).into(),
        asm::movwf(a(EECON2), ACCESS).into(),
        asm::movlw(0xAA).into(),
        asm::movwf(a(EECON2), ACCESS).into(),
        asm::bsf(a(EECON1), 1, ACCESS).into(),
    ]
}

fn eeprom_write_program(unlock: bool) -> Pic18<NullBoard> {
    let mut p: Vec<Insn> = vec![
        asm::movlw(0x10).into(),
        asm::movwf(a(EEADR), ACCESS).into(),
        asm::movlw(0xAB).into(),
        asm::movwf(a(EEDATA), ACCESS).into(),
        asm::bcf(a(EECON1), 7, ACCESS).into(),
        asm::bcf(a(EECON1), 6, ACCESS).into(),
        asm::bsf(a(EECON1), 2, ACCESS).into(),
    ];
    if unlock {
        p.extend(unlock_and_write());
    } else {
        p.push(asm::bsf(a(EECON1), 1, ACCESS).into());
    }
    chip(&prog(&p))
}

#[test]
fn eeprom_write_sequence_and_timing() {
    let mut pic = eeprom_write_program(true);
    pic.run_instructions(12);
    // WR set in cycle 11; the write completes TDEW (4 ms) after the next cycle.
    assert_ne!(pic.peek_data(EECON1) & EECON1_WR, 0);
    let done = 4 * 12 + pic.timing().eeprom_write;
    pic.run_until(done - 4);
    assert_eq!(pic.eeprom()[0x10], 0xFF);
    // EEDATA/EEADR are locked during the write.
    pic.write_data(EEDATA, 0x00);
    assert_eq!(pic.peek_data(EEDATA), 0xAB);
    pic.run_until(done);
    assert_eq!(pic.eeprom()[0x10], 0xAB);
    assert_eq!(pic.peek_data(EECON1) & EECON1_WR, 0);
    assert_ne!(pic.peek_data(PIR2) & PIR2_EEIF, 0);

    // Read back through RD.
    pic.write_data(EEDATA, 0);
    pic.write_data(EECON1, EECON1_RD);
    assert_eq!(pic.peek_data(EEDATA), 0xAB);
    assert_eq!(pic.peek_data(EECON1) & EECON1_RD, 0);
}

#[test]
fn eeprom_write_needs_unlock_and_wren() {
    let mut pic = eeprom_write_program(false);
    pic.run_until(4 * 200_000);
    assert_eq!(pic.eeprom()[0x10], 0xFF);
    assert_eq!(pic.peek_data(EECON1) & EECON1_WR, 0);

    // Unlocked but WREN set in the same write as WR: ignored.
    let mut pic = chip(&[]);
    pic.write_data(EECON2, 0x55);
    pic.write_data(EECON2, 0xAA);
    pic.write_data(EECON1, EECON1_WREN | EECON1_WR);
    assert_eq!(pic.peek_data(EECON1) & EECON1_WR, 0);
}

#[test]
fn flash_row_erase_and_block_write_stall_the_cpu() {
    let mut p: Vec<Insn> = vec![
        asm::movlw(0x10).into(),
        asm::movwf(a(TBLPTRH), ACCESS).into(),
        asm::clrf(a(TBLPTRL), ACCESS).into(),
        asm::clrf(a(TBLPTRU), ACCESS).into(),
        asm::movlw(EECON1_EEPGD | EECON1_FREE | EECON1_WREN).into(),
        asm::movwf(a(EECON1), ACCESS).into(),
    ];
    p.extend(unlock_and_write()); // WR in cycle 10
    p.push(asm::movlw(EECON1_EEPGD | EECON1_WREN).into());
    p.push(asm::movwf(a(EECON1), ACCESS).into());
    for i in 0..8u8 {
        p.push(asm::movlw(0x30 + i).into());
        p.push(asm::movwf(a(TABLAT), ACCESS).into());
        p.push(
            if i < 7 {
                asm::TBLWT_POSTINC
            } else {
                asm::TBLWT
            }
            .into(),
        );
    }
    p.extend(unlock_and_write());
    p.push(asm::bra(-1).into());

    let mut pic = chip(&prog(&p));
    pic.load_program(0x1000, &[0x00; 64]);
    pic.load_program(0x1040, &[0x00; 2]);
    let stall = pic.timing().flash_write;
    pic.run_instructions(11);
    // Erase done immediately (bytes read 0xFF), CPU stalled until 4·11 + TIW.
    assert!(pic.flash()[0x1000..0x1040].iter().all(|&b| b == 0xFF));
    assert_eq!(pic.flash()[0x1040], 0x00);
    pic.step();
    assert_eq!(pic.now(), 4 * 11 + stall + 4);
    assert_ne!(pic.peek_data(PIR2) & PIR2_EEIF, 0);
    assert_eq!(pic.peek_data(EECON1) & (EECON1_WR | EECON1_FREE), 0);

    pic.write_data(PIR2, 0);
    pic.run_instructions(2 + 24 + 5);
    assert_eq!(
        &pic.flash()[0x1000..0x1008],
        &[0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37]
    );
    assert_eq!(pic.flash()[0x1008], 0xFF);
    assert_eq!(pic.read_program_byte(0x1003), 0x33);
}

#[test]
fn hex_parser() {
    let text = ":020000040000FA\n\
                :040000000CEF00F011\n\
                :020000040030CA\n\
                :020000000006F8\n\
                :0200000400F00A\n\
                :01000000A55A\n\
                :00000001FF\n";
    let img = FirmwareImage::from_hex(text).unwrap();
    assert_eq!(&img.flash[..4], &[0x0C, 0xEF, 0x00, 0xF0]);
    let cfg = img.config.unwrap();
    assert_eq!(cfg.bytes[0..2], [0x00, 0x06]);
    assert_eq!(img.eeprom.as_ref().unwrap()[0], 0xA5);

    let mut pic = Pic18::new(NullBoard, ConfigWords::default());
    pic.load_image(&img);
    assert_eq!(pic.eeprom()[0], 0xA5);
    assert_eq!(pic.step(), Some(2));
    assert_eq!(pic.pc(), 0x18);

    assert_eq!(
        FirmwareImage::from_hex(":040000000CEF00F012\n"),
        Err(HexError::Checksum { line: 1 })
    );
    assert_eq!(
        FirmwareImage::from_hex("040000"),
        Err(HexError::Syntax { line: 1 })
    );
    assert_eq!(
        FirmwareImage::from_hex(":0100000400FB\n"),
        Err(HexError::Syntax { line: 1 })
    );
    assert_eq!(
        FirmwareImage::from_hex(":020000040001F9\n:0100000000FF\n"),
        Err(HexError::Address {
            line: 2,
            addr: 0x1_0000
        })
    );
    assert!(FirmwareImage::from_bin(&vec![0; 0x8001]).is_err());
    assert_eq!(FirmwareImage::from_bin(&[1, 2]).unwrap().flash_end, 2);
}
