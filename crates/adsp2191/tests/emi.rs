//! External memory interface: packing, bank selection, boot-space override and timing.

#![allow(clippy::cast_possible_truncation)]

use std::collections::HashMap;

use adsp219x::core::Access;
use adsp2191::emi::{Emi, emictl, estat};
use adsp2191::{Board, Space};

#[derive(Default)]
struct Ram(HashMap<(Space, u32), u16>);

impl Board for Ram {
    fn ext_read(&mut self, space: Space, phys: u32) -> u16 {
        self.0.get(&(space, phys)).copied().unwrap_or(0xFFFF)
    }

    fn ext_write(&mut self, space: Space, phys: u32, value: u16) {
        self.0.insert((space, phys), value);
    }
}

#[test]
fn fetch_24_bit_over_8_bit_bus() {
    let mut emi = Emi::new();
    let mut ram = Ram::default();
    // Logical 0x010005 → physical byte 4 × 0x010005; the word sits in bytes 1..3.
    let phys = 0x01_0005 * 4;
    for (i, b) in [0x00, 0x56, 0x34, 0x12].into_iter().enumerate() {
        ram.0.insert((Space::Bank(0), phys + i as u32), b);
    }
    let r = emi.read(&mut ram, 0x01_0005, Access::Fetch, 2);
    assert_eq!(r.value, 0x12_3456);
    // MS0CTL at reset: 7 waitstates in "both" mode do not count (ACK ready), EMICLK =
    // HCLK/32 → a bus cycle is 64 HCLK; 3 cycles plus fixed overhead.
    assert_eq!(r.waits, 2 * (3 * 64 + 3) + 2 - 1);
}

#[test]
fn sixteen_bit_bus_packing_and_writes() {
    let mut emi = Emi::new();
    emi.reg_write(0x201, 0x0070 | emictl::BWS);
    emi.set_e_stat(estat::DFS);
    let mut ram = Ram::default();
    // 24-bit data over 16 bits: w0 = lo << 8, w1 = hi << 8 | mid.
    emi.write(&mut ram, 0x40, 0xAB_CDEF, Access::Pm, 1, 0);
    assert_eq!(ram.0[&(Space::Bank(0), 0x80)], 0xEF00);
    assert_eq!(ram.0[&(Space::Bank(0), 0x81)], 0xABCD);
    assert_eq!(emi.read(&mut ram, 0x40, Access::Pm, 1).value, 0xAB_CDEF);
    // 16-bit DM data in 24-bit format occupies two bus words.
    emi.write(&mut ram, 0x50, 0x1234, Access::Dm, 1, 0);
    assert_eq!(ram.0[&(Space::Bank(0), 0xA0)], 0x1234);
    assert_eq!(emi.read(&mut ram, 0x50, Access::Dm, 1).value, 0x1234);
}

#[test]
fn banks_and_boot_override() {
    let mut emi = Emi::new();
    let mut ram = Ram::default();
    // Reset banking: MS1 from page 0x40, MS2 from 0x80, MS3 from 0xC0.
    assert_eq!(emi.bank_of(0x3F_FFFF), 0);
    assert_eq!(emi.bank_of(0x40_0000), 1);
    assert_eq!(emi.bank_of(0x80_0000), 2);
    assert_eq!(emi.bank_of(0xC0_0000), 3);
    ram.0.insert((Space::Boot, 2 * 0x10), 0x34);
    ram.0.insert((Space::Boot, 2 * 0x10 + 1), 0x12);
    emi.set_e_stat(estat::DD_BE);
    assert_eq!(emi.read(&mut ram, 0x10, Access::Dm, 1).value, 0x1234);
}

#[test]
fn posted_write_sets_pending_flag() {
    let mut emi = Emi::new();
    let mut ram = Ram::default();
    let stall = emi.write(&mut ram, 0x100, 0x55, Access::Dm, 1, 1000);
    assert_eq!(stall, 1, "write is posted");
    assert_ne!(emi.e_stat(1001) & estat::WPF, 0);
    assert_eq!(emi.e_stat(1_000_000) & estat::WPF, 0);
    // A second write waits for the first to finish.
    assert!(emi.write(&mut ram, 0x101, 0x66, Access::Dm, 1, 1001) > 1);
}
