//! The whole chip: cycle and HCLK accounting, quiet runs, software reset and DMA
//! cycle stealing through internal and external memory.

#![allow(clippy::cast_possible_truncation)]

use std::collections::HashMap;

use adsp2191::clock::syscr;
use adsp2191::dma::{CHANNEL_BASE, cfg, ch};
use adsp2191::{Board, Chip, ChipConfig, NullBoard, Source, Space};

/// Internal memory is zero after reset: the core executes NOPs.
fn nop_chip() -> Chip<NullBoard> {
    Chip::new(NullBoard, ChipConfig::default())
}

#[test]
fn default_config_is_16_mhz_bypass_eprom() {
    let c = ChipConfig::default();
    assert!((c.clkin_hz - 16e6).abs() < f64::EPSILON);
    assert_eq!(c.straps, adsp2191::Straps::default());
}

#[test]
fn steps_count_core_and_hclk_cycles() {
    let mut c = nop_chip();
    for _ in 0..10 {
        assert!(c.step().is_some(), "no DMA: every cycle is the core's");
    }
    c.run(90);
    assert_eq!(c.cycle(), 100);
    assert_eq!(c.io.cycle(), 100);
    assert_eq!(c.core.cycles(), 100);
    assert_eq!(c.periph().hclk(), 50, "HCLK = CCLK / 2 at reset");
    assert_eq!(c.stats, adsp2191::ChipStats::default());
}

#[test]
fn hclk_cycle_rounding() {
    let mut c = nop_chip();
    // At reset the very next cycle carries an HCLK edge.
    let at: Vec<u64> = (0..6).map(|k| c.hclk_cycle_at_or_after(k)).collect();
    assert_eq!(at, [0, 2, 2, 4, 4, 6]);
    c.step();
    let at: Vec<u64> = (1..6).map(|k| c.hclk_cycle_at_or_after(k)).collect();
    assert_eq!(at, [2, 2, 4, 4, 6]);
}

#[test]
fn quiet_horizon_waits_for_the_first_full_hclk() {
    let mut c = nop_chip();
    assert!(c.can_run_quiet());
    assert_eq!(c.quiet_horizon(), 0, "fresh peripherals need a full tick");
    assert_eq!(c.run_quiet(0), 0, "horizon not ahead");
    c.run(4);
    // With RXD low (NullBoard) only the UART's break timer is running: a character
    // time of 16 × 65536 × 7 HCLK, of which two edges have passed.
    let h = c.quiet_horizon();
    let edges = 16 * 65536 * 7 - 2;
    assert_eq!(h, c.cycle() + c.periph().clock.cycles_to_hclk(edges) - 1);
}

#[test]
fn quiet_run_matches_single_stepping() {
    let mut a = nop_chip();
    a.run(7);
    let mut b = nop_chip();
    b.run(7);
    let target = a.cycle() + 1001;
    assert!(a.quiet_horizon() > target);
    assert_eq!(a.run_quiet(target), 1001);
    while b.cycle() < target {
        b.step();
    }
    assert_eq!(a.cycle(), b.cycle());
    assert_eq!(a.core.pc(), b.core.pc());
    assert_eq!(a.periph().hclk(), b.periph().hclk());
    // Bulk-applied edges advance the pins' HCLK index but leave `cycle` at the last
    // fully ticked edge (it is only meaningful inside `Board::hclk`).
    let mut pa = a.periph().pins.clone();
    let pb = &b.periph().pins;
    assert_eq!(pa.cycle, 6);
    assert_eq!(pb.cycle, 1006);
    pa.cycle = pb.cycle;
    assert_eq!(&pa, pb);
    assert_eq!(a.quiet_horizon(), b.quiet_horizon());
}

#[test]
fn sync_from_core_takes_the_core_cycle_count() {
    let mut c = nop_chip();
    c.core.run(&mut c.io, 5);
    c.run(3);
    c.sync_from_core();
    assert_eq!(c.cycle(), c.core.cycles());
}

#[test]
fn swrst_resets_peripherals_and_takes_nxtscr() {
    let mut c = nop_chip();
    c.periph_mut().touches = Some(std::collections::BTreeMap::default());
    c.run(5);
    c.periph_mut().io_write(5, 0x007, 0x5A, 0); // UART SCR
    c.periph_mut().io_write(1, 0x200, 0x1111, 0); // IPR0
    c.periph_mut().io_write(0, 0x201, 0x40, 0); // LOCKCNT
    c.periph_mut().io_write(0, 0x203, syscr::RMODE, 0); // NXTSCR
    c.periph_mut().io_write(0, 0x202, 7, 0); // SWRST
    assert!(c.periph().clock.soft_reset_pending());
    c.step();
    assert_eq!(c.stats.soft_resets, 1);
    let p = c.periph();
    assert_eq!(p.io_peek(5, 0x007, 0), 0, "UART reset");
    assert_eq!(p.io_peek(1, 0x200, 0), 0x3210, "IPR0 reset");
    assert_eq!(p.io_peek(0, 0x201, 0), 0x40, "PLL settings kept");
    assert_eq!(p.clock.syscr(), syscr::RMODE, "SYSCR = NXTSCR");
    assert_eq!(p.hclk(), 0, "HCLK count restarts");
    let t = p.touches.as_ref().expect("touch counts survive");
    assert_eq!(t[&(0, 0x202)].writes, 1);
    assert_eq!(c.core.pc(), 0, "RMODE = 1: restart at 0");
}

#[test]
fn swrst_with_rmode_clear_reboots() {
    let mut c = nop_chip();
    c.run(3);
    // NXTSCR = OPMODE only: boot code 100 (no boot, 8-bit external memory).
    c.periph_mut().io_write(0, 0x203, syscr::OPMODE, 0);
    c.soft_reset();
    assert_eq!(c.stats.soft_resets, 1);
    assert_eq!(c.core.pc(), 0x01_0000, "no-boot jumps to external memory");
    // A failed reboot (NullBoard reads 0xFFFF: a reserved flag) leaves the core at 0.
    c.periph_mut().io_write(0, 0x203, 0b010, 0);
    c.soft_reset();
    assert_eq!(c.stats.soft_resets, 2);
    assert_eq!(c.core.pc(), 0);
}

fn set_dma(c: &mut Chip<impl Board>, n: usize, desc: u16) {
    let (page, base) = CHANNEL_BASE[n];
    let p = c.periph_mut();
    p.io_write(page, base + 5, desc, 0);
    p.io_write(page, base + 6, 1, 0);
    p.io_write(page, base + 1, cfg::DEN, 0);
}

fn descriptor(c: &mut Chip<impl Board>, at: u16, head: u16, srp: u16, sra: u16, cnt: u16) {
    for (i, w) in [head, srp, sra, cnt, 0].into_iter().enumerate() {
        c.core.write_mem(at + i as u16, u32::from(w));
    }
}

/// Runs `n` steps; returns how many the DMA controller stole.
fn run_counting_stolen(c: &mut Chip<impl Board>, n: usize) -> u64 {
    (0..n).filter(|_| c.step().is_none()).count() as u64
}

#[test]
fn memory_dma_steals_one_cycle_per_internal_access() {
    let mut c = nop_chip();
    for i in 0..4 {
        c.core.write_mem(0xA000 + i, 0x100 + u32::from(i));
    }
    descriptor(&mut c, 0x9000, cfg::DOWN | cfg::DCOME, 0, 0xA000, 4);
    // 16-bit words into 24-bit memory land in bits 23:8.
    descriptor(
        &mut c,
        0x9010,
        cfg::DOWN | cfg::TRAN | cfg::DCOME,
        0,
        0x0100,
        4,
    );
    set_dma(&mut c, ch::MEMR, 0x9000);
    set_dma(&mut c, ch::MEMW, 0x9010);
    let stolen = run_counting_stolen(&mut c, 400);
    let m = c.core.mem();
    assert_eq!(&m[0x100..0x104], &[0x1_0000, 0x1_0100, 0x1_0200, 0x1_0300]);
    // 2 × (5 descriptor loads + 4 words + 1 write-back).
    assert_eq!(stolen, 20);
    assert_eq!(c.stats.dma_stolen, 20);
    assert_eq!(c.cycle(), 400);
    assert_eq!(c.core.cycles(), 380);
    assert_ne!(c.periph().sources() & Source::MemDma.bit(), 0);
    assert_eq!(m[0x9000] & u32::from(cfg::DOWN), 0, "ownership returned");
}

#[test]
fn wide_dma_reads_24_bit_words_whole() {
    let mut c = nop_chip();
    for i in 0..3 {
        c.core.write_mem(0x200 + i, 0xAB_0000 + u32::from(i));
    }
    let wide = cfg::DOWN | cfg::DTYPE;
    descriptor(&mut c, 0x9000, wide, 0, 0x200, 3);
    descriptor(&mut c, 0x9010, wide | cfg::TRAN, 0, 0x300, 3);
    set_dma(&mut c, ch::MEMR, 0x9000);
    set_dma(&mut c, ch::MEMW, 0x9010);
    c.run(300);
    assert_eq!(
        &c.core.mem()[0x300..0x303],
        &[0xAB_0000, 0xAB_0001, 0xAB_0002]
    );
}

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
fn external_dma_costs_bus_cycles_times_hclk_div() {
    let mut c = Chip::new(Ram::default(), ChipConfig::default());
    // MS0CTL: zero waitstates, EMICLK = HCLK: 2 HCLK per bus cycle.
    c.periph_mut().io_write(6, 0x203, 0, 0);
    for i in 0..2u32 {
        c.core.write_mem(0xA000 + i as u16, 0x1234 + i);
    }
    descriptor(&mut c, 0x9000, cfg::DOWN, 0, 0xA000, 2);
    // Page 1 of memory space: external bank 0, 8-bit bus.
    descriptor(&mut c, 0x9010, cfg::DOWN | cfg::TRAN, 1, 0x0010, 2);
    set_dma(&mut c, ch::MEMR, 0x9000);
    set_dma(&mut c, ch::MEMW, 0x9010);
    let stolen = run_counting_stolen(&mut c, 400);
    let ram = &c.board().0;
    let phys = 0x01_0010 * 2;
    let b0 = Space::Bank(0);
    assert_eq!(
        [
            ram[&(b0, phys)],
            ram[&(b0, phys + 1)],
            ram[&(b0, phys + 2)],
            ram[&(b0, phys + 3)]
        ],
        [0x34, 0x12, 0x35, 0x12]
    );
    // Internal accesses cost 1; each external word 2 bus cycles × 2 HCLK × 2 CCLK.
    assert_eq!(stolen, 2 * (5 + 1) + 2 + 2 * 8);
    // Boot-space DMA (SRP.MS) goes to the boot device.
    let mut c = Chip::new(Ram::default(), ChipConfig::default());
    c.board().0.insert((Space::Boot, 2 * 5), 0xCD);
    c.board().0.insert((Space::Boot, 2 * 5 + 1), 0xAB);
    descriptor(&mut c, 0x9000, cfg::DOWN, 0x100, 5, 1);
    descriptor(&mut c, 0x9010, cfg::DOWN | cfg::TRAN, 0, 0xB000, 1);
    set_dma(&mut c, ch::MEMR, 0x9000);
    set_dma(&mut c, ch::MEMW, 0x9010);
    c.run(2000);
    assert_eq!(c.core.mem()[0xB000], 0xABCD);
}
