//! Clock tree: strap latching, PLL ratio math, lock counting, HCLK division and the
//! page-0 system control registers.

// The ratios are small integers and powers of two, exact in f64.
#![allow(clippy::float_cmp)]

use adsp2191::clock::{Clock, LOCKCNT_RESET, Straps, pllctl, syscr};

const PLLCTL: u16 = 0x200;
const LOCKCNT: u16 = 0x201;
const SWRST: u16 = 0x202;
const NXTSCR: u16 = 0x203;
const SYSCR: u16 = 0x204;

const fn pll(msel: u8, df: bool) -> Straps {
    Straps {
        msel,
        df,
        bypass: false,
        boot_mode: 0b001,
    }
}

#[test]
fn boot_code_maps_onto_syscr() {
    let want = [
        (0b000, 0b000),
        (0b001, 0b010),
        (0b010, 0b100),
        (0b011, 0b110),
        (0b100, 0b001),
        (0b101, 0b011),
        (0b110, 0b101),
        (0b111, 0b111),
    ];
    for (mode, sc) in want {
        let s = Straps {
            boot_mode: mode,
            ..Straps::default()
        };
        assert_eq!(s.syscr(), sc, "boot mode {mode:03b}");
    }
}

#[test]
fn straps_latch_into_pllctl() {
    assert_eq!(Straps::default().pllctl(), 0x0010 | 1 << 9 | pllctl::BYPASS);
    assert_eq!(pll(0, false).pllctl(), pllctl::RESET);
    assert_eq!(pll(0, true).pllctl(), pllctl::RESET | pllctl::DF);
    assert_eq!(pll(0x7F, false).pllctl(), pllctl::RESET | pllctl::MSEL_MASK);
    // MSEL is 7 bits: anything above is dropped.
    assert_eq!(pll(0xFF, false).pllctl(), pll(0x7F, false).pllctl());
}

#[test]
fn default_straps_are_eprom_boot_in_bypass() {
    let s = Straps::default();
    assert_eq!(
        (s.msel, s.df, s.bypass, s.boot_mode),
        (1, false, true, 0b001)
    );
    let c = Clock::new(16e6, s);
    assert_eq!(c.ratio(), 1.0);
    assert_eq!(c.cclk_hz(), 16e6);
    assert_eq!(c.hclk_div(), 2);
    assert_eq!(c.hclk_hz(), 8e6);
    assert_eq!(c.clkin_hz(), 16e6);
    assert_eq!(c.straps(), s);
    assert!(!c.locking());
    assert_eq!(c.read(LOCKCNT), LOCKCNT_RESET);
    assert_eq!(c.syscr(), 0b010);
    assert!(!c.spi_mode());
}

#[test]
fn pll_ratio_from_msel_and_df() {
    let cases: [(u8, bool, f64); 9] = [
        (1, false, 1.0),
        (6, false, 6.0),
        (31, false, 31.0),
        // MSEL4-0 = 0 multiplies by 32.
        (0, false, 32.0),
        (6, true, 3.0),
        (5, true, 2.5),
        // MSEL5 (PLLCTL bit 14) doubles, MSEL6 (bit 15) halves.
        (0x20 | 3, false, 6.0),
        (0x40 | 3, false, 1.5),
        (0x60 | 3, true, 1.5),
    ];
    for (msel, df, want) in cases {
        let c = Clock::new(10e6, pll(msel, df));
        assert_eq!(c.ratio(), want, "MSEL {msel:#x} DF {df}");
        assert_eq!(c.cclk_hz(), 10e6 * want);
        assert_eq!(c.hclk_hz(), 10e6 * want / 2.0);
    }
}

#[test]
fn bypass_with_div2_halves_clkin() {
    let mut c = Clock::new(20e6, Straps::default());
    c.write(PLLCTL, pllctl::BYPASS | pllctl::DIV2 | pllctl::IOSEL);
    assert!(!c.locking(), "staying in bypass does not relock");
    assert_eq!(c.ratio(), 0.5);
    assert_eq!(c.cclk_hz(), 10e6);
    c.write(PLLCTL, pllctl::BYPASS);
    assert_eq!(c.ratio(), 1.0);
    assert_eq!(c.hclk_div(), 1, "IOSEL clear: HCLK = CCLK");
    assert_eq!(c.hclk_hz(), 20e6);
}

#[test]
fn leaving_bypass_locks_for_lockcnt_cycles() {
    let mut c = Clock::new(10e6, Straps::default());
    c.write(LOCKCNT, 0xFFFF);
    assert_eq!(c.read(LOCKCNT), 0x3FF, "LOCKCNT is 10 bits");
    c.write(LOCKCNT, 0x10);
    c.write(PLLCTL, pllctl::IOSEL | 4 << 9);
    assert!(c.locking());
    assert_eq!(c.ratio(), 1.0, "bypass rate while locking");
    assert_eq!(c.read(LOCKCNT), 0x10, "reads the remaining count");
    for _ in 0..5 {
        c.tick();
    }
    assert_eq!(c.read(LOCKCNT), 0x0B);
    for _ in 0..10 {
        c.tick();
    }
    assert!(c.locking());
    assert_eq!(c.read(LOCKCNT), 1);
    c.tick();
    assert!(!c.locking());
    assert_eq!(c.ratio(), 4.0);
    assert_eq!(c.read(LOCKCNT), 0x10, "programmed value once locked");
}

#[test]
fn locking_bypass_rate_honours_div2() {
    let mut c = Clock::new(10e6, Straps::default());
    c.write(PLLCTL, pllctl::DIV2 | 4 << 9);
    assert!(c.locking());
    assert_eq!(c.ratio(), 0.5);
}

#[test]
fn retuning_a_running_pll_relocks_only_for_msel_df_po() {
    let mut c = Clock::new(10e6, pll(4, false));
    assert!(!c.locking(), "hardware reset starts locked");
    c.write(LOCKCNT, 3);
    let base = c.read(PLLCTL);
    c.write(PLLCTL, base ^ pllctl::CKOUTEN);
    assert!(!c.locking(), "CKOUTEN does not retune");
    c.write(PLLCTL, base ^ pllctl::IOSEL);
    assert!(!c.locking(), "IOSEL does not retune");
    for bit in [pllctl::DF, pllctl::PO, 1 << 10] {
        let mut c = c.clone();
        c.write(PLLCTL, base ^ bit);
        assert!(c.locking(), "bit {bit:#06x} retunes");
        assert_eq!(c.read(LOCKCNT), 3);
    }
    // Entering bypass never locks.
    c.write(PLLCTL, base | pllctl::BYPASS | 1 << 10);
    assert!(!c.locking());
}

#[test]
fn hclk_edges_every_other_cycle_with_iosel() {
    let mut c = Clock::new(16e6, Straps::default());
    let edges: Vec<bool> = (0..6).map(|_| c.tick()).collect();
    assert_eq!(edges, [true, false, true, false, true, false]);
    assert_eq!(c.cycles_to_hclk(1), 1);
    assert_eq!(c.cycles_to_hclk(3), 5);
    c.tick();
    assert_eq!(c.cycles_to_hclk(1), 2);
    assert_eq!(c.cycles_to_hclk(3), 6);
}

#[test]
fn hclk_every_cycle_without_iosel() {
    let mut c = Clock::new(16e6, Straps::default());
    c.tick();
    c.write(PLLCTL, pllctl::BYPASS);
    assert_eq!(c.hclk_div(), 1);
    assert!((0..5).all(|_| c.tick()));
    assert_eq!(c.cycles_to_hclk(4), 4);
    assert_eq!(c.skip(7), 7);
    assert_eq!(c.skip(0), 0);
}

#[test]
fn toggling_iosel_restarts_the_divider_phase() {
    let mut c = Clock::new(16e6, Straps::default());
    c.tick();
    assert_eq!(c.cycles_to_hclk(1), 2, "mid-period");
    c.write(PLLCTL, pllctl::BYPASS);
    c.write(PLLCTL, pllctl::BYPASS | pllctl::IOSEL);
    assert_eq!(c.cycles_to_hclk(1), 1, "phase reset: next cycle is an edge");
    assert!(c.tick());
}

#[test]
fn skip_matches_ticking_one_by_one() {
    for iosel in [false, true] {
        for start in 0..3u64 {
            for n in 0..9u64 {
                let mut a = Clock::new(10e6, Straps::default());
                a.write(LOCKCNT, 5);
                let ctl = if iosel { pllctl::IOSEL } else { 0 } | 2 << 9;
                a.write(PLLCTL, ctl);
                for _ in 0..start {
                    a.tick();
                }
                let mut b = a.clone();
                let want = (0..n).filter(|_| b.tick()).count() as u64;
                assert_eq!(a.skip(n), want, "iosel {iosel} start {start} n {n}");
                assert_eq!(a.cycles_to_hclk(1), b.cycles_to_hclk(1));
                assert_eq!(a.read(LOCKCNT), b.read(LOCKCNT));
                assert_eq!(a.locking(), b.locking());
            }
        }
    }
}

#[test]
fn swrst_needs_all_three_bits() {
    let mut c = Clock::new(16e6, Straps::default());
    for v in [1, 3, 5, 6, 0x10] {
        c.write(SWRST, v);
        assert!(!c.soft_reset_pending(), "{v:#x}");
    }
    c.write(SWRST, 0xFF);
    assert!(c.soft_reset_pending());
    assert_eq!(c.read(SWRST), 0, "write-only");
    assert!(c.take_soft_reset());
    assert!(!c.take_soft_reset());
    assert!(!c.soft_reset_pending());
}

#[test]
fn syscr_keeps_pin_latched_bmode() {
    let mut c = Clock::new(
        16e6,
        Straps {
            boot_mode: 0b011,
            ..Straps::default()
        },
    );
    assert_eq!(c.read(SYSCR), syscr::BMODE_MASK);
    c.write(SYSCR, 0xFFFF);
    assert_eq!(c.read(SYSCR), 0x3F);
    assert!(c.spi_mode());
    c.write(SYSCR, 0);
    assert_eq!(c.read(SYSCR), syscr::BMODE_MASK);
    c.write(SYSCR, syscr::RMODE | syscr::PFMODE);
    assert_eq!(c.syscr(), syscr::BMODE_MASK | syscr::RMODE | syscr::PFMODE);
    // The boot ROM model can set any value.
    c.set_syscr(0x0001);
    assert_eq!(c.syscr(), 1);
}

#[test]
fn soft_reset_loads_nxtscr_and_keeps_the_pll() {
    let mut c = Clock::new(10e6, pll(6, false));
    c.write(NXTSCR, 0xFFFF);
    assert_eq!(c.read(NXTSCR), 0x3F);
    c.write(NXTSCR, syscr::RMODE | syscr::OPMODE);
    c.write(LOCKCNT, 0x40);
    c.write(SWRST, 7);
    c.tick();
    let before = c.read(PLLCTL);
    c.soft_reset();
    assert_eq!(c.syscr(), syscr::RMODE | syscr::OPMODE);
    assert!(!c.soft_reset_pending());
    assert_eq!(c.read(PLLCTL), before);
    assert_eq!(c.read(LOCKCNT), 0x40);
    assert_eq!(c.ratio(), 6.0);
    assert_eq!(c.cycles_to_hclk(1), 1, "divider phase restarts");
}

#[test]
fn unknown_page0_addresses_read_zero() {
    let mut c = Clock::new(16e6, Straps::default());
    let snapshot: Vec<u16> = (0x200..=0x204).map(|a| c.read(a)).collect();
    for a in [0x000, 0x1FF, 0x205, 0x2FF] {
        c.write(a, 0xFFFF);
        assert_eq!(c.read(a), 0, "{a:#x}");
    }
    let after: Vec<u16> = (0x200..=0x204).map(|a| c.read(a)).collect();
    assert_eq!(snapshot, after);
}
