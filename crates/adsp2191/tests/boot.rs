//! Boot ROM model: EPROM stream parsing (8- and 16-bit devices), block kinds, errors,
//! and the no-boot modes.

#![allow(clippy::cast_possible_truncation)]

use adsp2191::clock::{Straps, syscr};
use adsp2191::{Board, BootError, BootReport, Chip, ChipConfig, Space};

/// A boot EPROM holding `bytes`; 16-bit devices return little-endian byte pairs.
struct Eprom {
    bytes: Vec<u8>,
    bus16: bool,
}

impl Board for Eprom {
    fn ext_read(&mut self, space: Space, phys: u32) -> u16 {
        assert_eq!(space, Space::Boot);
        let b = |i: u32| u16::from(self.bytes.get(i as usize).copied().unwrap_or(0));
        if self.bus16 {
            b(2 * phys) | b(2 * phys + 1) << 8
        } else {
            b(phys)
        }
    }
}

fn header(out: &mut Vec<u8>, flag: u16, addr: u32, count: u16) {
    for w in [flag, addr as u16, (addr >> 16) as u16, count] {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

fn chip(bytes: Vec<u8>, bus16: bool, boot_mode: u8) -> Chip<Eprom> {
    Chip::new(
        Eprom { bytes, bus16 },
        ChipConfig {
            clkin_hz: 16e6,
            straps: Straps {
                boot_mode,
                ..Straps::default()
            },
        },
    )
}

/// An 8-bit stream exercising every block kind.
fn stream() -> Vec<u8> {
    // Control: 3 waitstates, clock divider 2, OPMODE; 8-bit device.
    let mut s = vec![3 | 2 << 3 | 0x40, 0];
    // 24-bit PM block at 0x000010: payload starts on a 4-byte boundary.
    header(&mut s, 0, 0x10, 2);
    s.extend_from_slice(&[0, 0]);
    s.extend_from_slice(&[0x00, 0x56, 0x34, 0x12, 0x00, 0xCC, 0xBB, 0xAA]);
    // 16-bit DM block into 16-bit memory.
    header(&mut s, 1, 0x8100, 3);
    for w in [0x1111u16, 0x2222, 0x3333] {
        s.extend_from_slice(&w.to_le_bytes());
    }
    // Zero-fill block (no payload, no alignment).
    header(&mut s, 4, 0x20, 4);
    // 16-bit DM block into 24-bit memory lands in bits 23:8.
    header(&mut s, 1, 0x30, 1);
    s.extend_from_slice(&0xBEEFu16.to_le_bytes());
    // Final DM block.
    header(&mut s, 3, 0x8200, 1);
    s.extend_from_slice(&0x7777u16.to_le_bytes());
    s
}

#[test]
fn eprom_stream_loads_every_block_kind() {
    let bytes = stream();
    let len = bytes.len() as u32;
    let mut c = chip(bytes, false, 0b001);
    // Pre-fill the zero block's target to see it cleared.
    for a in 0x20..0x24 {
        c.core.write_mem(a, 0xFF_FFFF);
    }
    let r = c.boot().expect("boots");
    assert_eq!(
        r,
        BootReport {
            control: [0x53, 0],
            blocks: 5,
            words: 2 + 3 + 4 + 1 + 1,
            end: len,
        }
    );
    let m = c.core.mem();
    assert_eq!(&m[0x10..0x12], &[0x12_3456, 0xAA_BBCC]);
    assert_eq!(&m[0x8100..0x8103], &[0x1111, 0x2222, 0x3333]);
    assert_eq!(&m[0x20..0x24], &[0; 4]);
    assert_eq!(m[0x30], 0xBE_EF00);
    assert_eq!(m[0x8200], 0x7777);
    assert_eq!(c.core.pc(), 0);
    // SYSCR: RMODE and OPMODE set, BMODE kept.
    let sc = c.periph().clock.syscr();
    assert_eq!(sc, syscr::RMODE | syscr::OPMODE | 0b010);
    // BMSCTL from the control byte; 8-bit bus.
    assert_eq!(
        c.periph().emi.reg_read(0x202),
        0x0800 | 3 | 3 << 3 | 1 << 6 | 2 << 8
    );
    assert!(!c.periph().emi.bus16());
}

#[test]
fn control_byte_without_opmode_clears_it() {
    let mut s = vec![0, 0];
    header(&mut s, 3, 0x8000, 0);
    let mut c = chip(s, false, 0b001);
    // (Setting OPMODE = BMODE2 would make `Chip::boot` see mode 101: call the kernel.)
    c.periph_mut().clock.set_syscr(syscr::OPMODE | 0b010);
    let io = &mut c.io;
    let r = adsp2191::boot::eprom(
        &mut io.board,
        &mut io.periph.emi,
        &mut io.periph.clock,
        &mut c.core,
    )
    .expect("boots");
    assert_eq!((r.blocks, r.words, r.end), (1, 0, 10));
    assert_eq!(c.periph().clock.syscr(), syscr::RMODE | 0b010);
}

#[test]
fn sixteen_bit_device_reads_byte_pairs() {
    // The bus-width flag is read with 8-bit addressing at byte address 1, which on a
    // 16-bit device is the low byte of word 1 (the first block's flag).
    let mut s = vec![0x05, 0x00];
    header(&mut s, 3, 0x8010, 2);
    s.extend_from_slice(&0xA1B2u16.to_le_bytes());
    s.extend_from_slice(&0xC3D4u16.to_le_bytes());
    let mut c = chip(s, true, 0b001);
    let r = c.boot().expect("boots");
    assert_eq!(r.control, [0x05, 0x03]);
    assert_eq!(r.end, 14);
    assert_eq!(&c.core.mem()[0x8010..0x8012], &[0xA1B2, 0xC3D4]);
    assert!(c.periph().emi.bus16());
}

#[test]
fn reserved_flag_is_reported_with_its_offset() {
    let mut s = vec![0, 0];
    header(&mut s, 0, 0x10, 1);
    s.extend_from_slice(&[0, 0, 0, 0, 0, 0]); // pad to 4 + one 24-bit word
    let at = s.len() as u32;
    header(&mut s, 8, 0, 0);
    let mut c = chip(s, false, 0b001);
    assert_eq!(
        c.boot(),
        Err(BootError::BadFlag {
            flag: 8,
            offset: at
        })
    );
}

#[test]
fn stream_without_final_block_is_unterminated() {
    // An all-zero device is an endless run of empty PM blocks.
    let mut c = chip(Vec::new(), false, 0b001);
    assert_eq!(c.boot(), Err(BootError::Unterminated));
}

#[test]
fn boot_errors_display() {
    assert_eq!(
        BootError::Unsupported(0b011).to_string(),
        "boot mode 011 is not modelled"
    );
    assert_eq!(
        BootError::BadFlag {
            flag: 0x10,
            offset: 42
        }
        .to_string(),
        "reserved boot block flag 0x0010 at byte 42"
    );
    assert_eq!(
        BootError::Unterminated.to_string(),
        "boot stream has no final DM block"
    );
}

#[test]
fn host_uart_and_spi_boot_modes_are_unsupported() {
    for mode in [0b010, 0b011, 0b101, 0b110, 0b111] {
        let mut c = chip(stream(), false, mode);
        assert_eq!(c.boot(), Err(BootError::Unsupported(mode)), "{mode:03b}");
    }
}

#[test]
fn no_boot_modes_jump_to_external_memory() {
    for (mode, bus16) in [(0b000, true), (0b100, false)] {
        let mut c = chip(Vec::new(), false, mode);
        let r = c.boot().expect("no-boot");
        assert_eq!(
            r,
            BootReport {
                control: [0, 0],
                blocks: 0,
                words: 0,
                end: 0
            }
        );
        assert_eq!(c.core.pc(), 0x01_0000, "{mode:03b}");
        assert_eq!(c.periph().emi.bus16(), bus16, "{mode:03b}");
        assert_eq!(
            c.periph().emi.reg_read(0x202),
            0x0800 | 7 | 7 << 3 | 1 << 6 | 5 << 8
        );
        assert_eq!(c.periph().clock.syscr() & syscr::RMODE, 0);
    }
}
