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

#[test]
fn register_map_and_control_lock() {
    let mut emi = Emi::default();
    let reset: Vec<u16> = (0x201..=0x20A).map(|a| emi.reg_read(a)).collect();
    assert_eq!(
        reset,
        [
            0x0070, 0x0DFF, 0x0DFF, 0x0DFF, 0x0DFF, 0, 0, 0, 0x4001, 0xC080
        ]
    );
    for a in 0x202..=0x207 {
        emi.reg_write(a, a);
    }
    emi.reg_write(0x208, 0xFFFF);
    assert_eq!(emi.reg_read(0x208), 0, "EMISTAT always idle");
    assert_eq!(
        (0x202..=0x207).map(|a| emi.reg_read(a)).collect::<Vec<_>>(),
        [0x202, 0x203, 0x204, 0x205, 0x206, 0x207]
    );
    // CRL locks the bank control registers, not EMICTL or the page registers.
    emi.reg_write(0x201, emictl::CRL);
    for a in 0x202..=0x207 {
        emi.reg_write(a, 0);
        assert_eq!(emi.reg_read(a), a, "{a:#x} locked");
    }
    emi.reg_write(0x209, 0x2010);
    emi.reg_write(0x20A, 0x3020);
    assert_eq!(emi.reg_read(0x209), 0x2010);
    assert_eq!(emi.reg_read(0x20A), 0x3020);
    emi.reg_write(0x201, 0);
    emi.reg_write(0x202, 0x1234);
    assert_eq!(emi.reg_read(0x202), 0x1234, "unlocked again");
    assert_eq!(emi.reg_read(0x200), 0);
    assert_eq!(emi.reg_read(0x20B), 0);
}

#[test]
fn mempg_registers_move_bank_boundaries() {
    let mut emi = Emi::new();
    emi.reg_write(0x209, 0x1000); // MS1 from page 0x10
    emi.reg_write(0x20A, 0x3020); // MS2 from 0x20, MS3 from 0x30
    assert_eq!(emi.bank_of(0x0F_FFFF), 0);
    assert_eq!(emi.bank_of(0x10_0000), 1);
    assert_eq!(emi.bank_of(0x1F_FFFF), 1);
    assert_eq!(emi.bank_of(0x20_0000), 2);
    assert_eq!(emi.bank_of(0x30_0000), 3);
    assert_eq!(emi.bank_of(0xFF_0000), 3);
    // Only the page byte counts.
    assert_eq!(emi.bank_of(0x0130_0000), 3);
}

#[test]
fn e_stat_keeps_four_control_bits() {
    let mut emi = Emi::new();
    assert_eq!(emi.e_stat(0), 0x0200);
    emi.set_e_stat(0xFFFF);
    assert_eq!(emi.e_stat(0), 0x020F, "WPF is read-only and idle");
}

#[test]
fn boot_rom_page_reads_zero_and_ignores_writes() {
    let mut emi = Emi::new();
    let mut ram = Ram::default();
    let r = emi.read(&mut ram, 0xFF_0010, Access::Fetch, 2);
    assert_eq!((r.value, r.waits), (0, 0));
    assert_eq!(emi.write(&mut ram, 0xFF_0010, 0x1234, Access::Dm, 2, 0), 0);
    assert!(ram.0.is_empty());
    assert_eq!(emi.e_stat(1) & estat::WPF, 0, "nothing posted");
}

/// Core waits for a 16-bit DM read over the 8-bit bus with MS0CTL = `ctl`.
fn dm_read_waits(ctl: u16, hclk_div: u32) -> u32 {
    let mut emi = Emi::new();
    emi.reg_write(0x203, ctl);
    emi.read(&mut Ram::default(), 0x100, Access::Dm, hclk_div)
        .waits
}

#[test]
fn bus_cycle_waitstate_modes_and_clock_divider() {
    // Two bus cycles of (2 + ws) << CDS HCLK, plus 3 HCLK and 4 core cycles, minus 1.
    let waits = |bus: u32, div: u32| div * (2 * bus + 3) + 4 - 1;
    // Mode 0 (ACK) and 3 (either) ignore the read waitstates (ACK always ready).
    assert_eq!(dm_read_waits(0x0003, 1), waits(2, 1));
    assert_eq!(dm_read_waits(0x00C3, 1), waits(2, 1));
    // Mode 1 (waitstates) and 2 (both) count them.
    assert_eq!(dm_read_waits(0x0043, 1), waits(5, 1));
    assert_eq!(dm_read_waits(0x0083, 1), waits(5, 1));
    // Write waitstates (bits 5:3) do not affect reads.
    assert_eq!(dm_read_waits(0x0078, 1), waits(2, 1));
    // EMICLK = HCLK / 2^CDS, CDS 6 and 7 behave as 5.
    assert_eq!(dm_read_waits(0x0243, 1), waits(20, 1));
    assert_eq!(dm_read_waits(0x0500, 1), waits(64, 1));
    assert_eq!(dm_read_waits(0x0600, 1), waits(64, 1));
    assert_eq!(dm_read_waits(0x0700, 1), waits(64, 1));
    // HCLK = CCLK / 2 doubles the bus part.
    assert_eq!(dm_read_waits(0x0043, 2), waits(5, 2));
}

#[test]
fn dma_cost_by_width_and_bus() {
    let mut emi = Emi::new();
    emi.reg_write(0x203, 0x0058); // MS0: read ws 0, write ws 3, mode 1, CDS 0
    let b0 = Space::Bank(0);
    assert_eq!(emi.dma_cost(b0, true, false), 3 * 2);
    assert_eq!(emi.dma_cost(b0, false, false), 2 * 2);
    assert_eq!(emi.dma_cost(b0, true, true), 3 * 5);
    assert_eq!(emi.dma_cost(b0, false, true), 2 * 5);
    emi.reg_write(0x201, 0x0070 | emictl::BWS);
    assert!(emi.bus16());
    assert_eq!(emi.dma_cost(b0, true, false), 2 * 2);
    assert_eq!(emi.dma_cost(b0, false, false), 2);
    assert_eq!(emi.dma_cost(b0, false, true), 5);
    // Reset control values of the other spaces: BMSCTL 0x0DFF (mode 3, CDS 5),
    // MS3CTL and IOMSCTL 0.
    assert_eq!(emi.dma_cost(Space::Boot, false, false), 64);
    assert_eq!(emi.dma_cost(Space::Bank(3), false, false), 2);
    assert_eq!(emi.dma_cost(Space::Io, false, false), 2);
}

#[test]
fn external_io_space_packing() {
    let mut emi = Emi::new();
    let mut ram = Ram::default();
    emi.io_write(&mut ram, 9, 0x405, 0xBEEF);
    let logical = 9 << 10 | 0x005;
    assert_eq!(ram.0[&(Space::Io, logical * 2)], 0xEF);
    assert_eq!(ram.0[&(Space::Io, logical * 2 + 1)], 0xBE);
    assert_eq!(emi.io_read(&mut ram, 9, 0x005), 0xBEEF);
    emi.reg_write(0x201, emictl::BWS);
    emi.io_write(&mut ram, 8, 0x3FF, 0x1234);
    assert_eq!(ram.0[&(Space::Io, 8 << 10 | 0x3FF)], 0x1234);
    assert_eq!(emi.io_read(&mut ram, 8, 0x3FF), 0x1234);
}

#[test]
fn dma_word_packing_round_trips() {
    for (bus16, want) in [
        (
            false,
            &[
                (0x41, 0xEF),
                (0x42, 0xCD),
                (0x43, 0xAB),
                (0x80, 0x78),
                (0x81, 0x56),
            ][..],
        ),
        (true, &[(0x20, 0xEF00), (0x21, 0xABCD), (0x40, 0x5678)][..]),
    ] {
        let mut emi = Emi::new();
        if bus16 {
            emi.reg_write(0x201, emictl::BWS);
        }
        let mut ram = Ram::default();
        let b1 = Space::Bank(1);
        emi.dma_write(&mut ram, b1, 0x10, 0xAB_CDEF, true);
        emi.dma_write(&mut ram, b1, 0x40, 0x1_5678, false);
        assert_eq!(emi.dma_read(&mut ram, b1, 0x10, true), 0xAB_CDEF);
        assert_eq!(emi.dma_read(&mut ram, b1, 0x40, false), 0x5678);
        let mut cells: Vec<(u32, u16)> = ram
            .0
            .iter()
            .map(|(&(s, a), &v)| {
                assert_eq!(s, b1);
                (a, v)
            })
            .collect();
        cells.sort_unstable();
        assert_eq!(cells, want, "bus16 {bus16}");
    }
}

#[test]
fn twenty_four_bit_data_over_8_bit_bus() {
    let mut emi = Emi::new();
    emi.set_e_stat(estat::DFS);
    let mut ram = Ram::default();
    emi.write(&mut ram, 0x30, 0x12_3456, Access::Pm, 1, 0);
    let b = |a: u32| ram.0[&(Space::Bank(0), a)];
    assert_eq!([b(0xC1), b(0xC2), b(0xC3)], [0x56, 0x34, 0x12]);
    assert!(!ram.0.contains_key(&(Space::Bank(0), 0xC0)));
    assert_eq!(emi.read(&mut ram, 0x30, Access::Pm, 1).value, 0x12_3456);
}

#[test]
fn sixteen_bit_pm_data_sits_in_the_upper_bits() {
    let mut emi = Emi::new();
    let mut ram = Ram::default();
    emi.write(&mut ram, 0x08, 0xAB_CD12, Access::Pm, 1, 0);
    assert_eq!(ram.0[&(Space::Bank(0), 0x10)], 0xCD);
    assert_eq!(ram.0[&(Space::Bank(0), 0x11)], 0xAB);
    let r = emi.read(&mut ram, 0x08, Access::Pm, 1);
    assert_eq!(r.value, 0xAB_CD00);
    // 16-bit read: two default-mode (CDS 5) bus cycles of 64 HCLK.
    assert_eq!(r.waits, 2 * 64 + 3 + 4 - 1);
}

#[test]
fn back_to_back_writes_accumulate_the_posted_time() {
    let mut emi = Emi::new();
    emi.reg_write(0x203, 0); // MS0: 2 HCLK bus cycles
    let mut ram = Ram::default();
    // One 16-bit DM write over 8 bits: 2 bus cycles, 2·2 + 4 HCLK + 3 = 11 cycles.
    assert_eq!(emi.write(&mut ram, 0x10, 1, Access::Dm, 1, 100), 1);
    assert_ne!(emi.e_stat(110) & estat::WPF, 0);
    assert_eq!(emi.e_stat(111) & estat::WPF, 0);
    assert_eq!(emi.write(&mut ram, 0x11, 2, Access::Dm, 1, 104), 1 + 7);
    assert_ne!(emi.e_stat(121) & estat::WPF, 0);
    assert_eq!(emi.e_stat(122) & estat::WPF, 0);
}

#[test]
fn configure_boot_sets_bmsctl_and_bus_width() {
    let mut emi = Emi::new();
    emi.configure_boot(0xF, 0xA, true);
    assert_eq!(emi.reg_read(0x202), 0x0800 | 7 | 7 << 3 | 1 << 6 | 2 << 8);
    assert!(emi.bus16());
    emi.configure_boot(2, 1, false);
    assert_eq!(emi.reg_read(0x202), 0x0800 | 2 | 2 << 3 | 1 << 6 | 1 << 8);
    assert!(!emi.bus16());
    assert_eq!(emi.reg_read(0x201), 0x0070, "other EMICTL bits kept");
}
