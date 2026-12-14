//! System interrupt controller: IPR routing, masking, edge latching and INTRD reads.

mod common;

use adsp2191::Source;
use adsp2191::sic::{IPR_RESET, Sic};
use common::{Inputs, Rig, irq_bit};

#[test]
fn sources_are_numbered_in_ipr_order() {
    for (n, s) in Source::ALL.iter().enumerate() {
        assert_eq!(*s as usize, n);
        assert_eq!(s.bit(), 1 << n);
    }
    let names: Vec<&str> = Source::ALL.iter().map(|s| s.name()).collect();
    assert_eq!(
        names,
        [
            "HOST",
            "SP0RX",
            "SP0TX",
            "SP1RX",
            "SP1TX",
            "SP2RX/SPI0",
            "SP2TX/SPI1",
            "UARTRX",
            "UARTTX",
            "TMR0",
            "TMR1",
            "TMR2",
            "FLAGA",
            "FLAGB",
            "MDMA",
        ]
    );
}

#[test]
fn reset_routing_puts_source_n_on_level_n() {
    let s = Sic::default();
    assert_eq!(s.ipr(), IPR_RESET);
    for src in Source::ALL {
        let n = src as u8;
        assert_eq!(s.level(src), Some(n.min(11)), "{}", src.name());
        assert_eq!(s.lines(src.bit()), irq_bit(src));
    }
    // Every source at once: all twelve user levels.
    assert_eq!(s.lines(0x7FFF), 0xFFF0);
    // Bits beyond the 15 sources are ignored.
    assert_eq!(s.lines(0x8000), 0);
}

#[test]
fn ipr_fields_route_and_mask() {
    let mut s = Sic::new();
    // Timer0 (source 9 = IPR2 field 1) to level 0, Timer1 masked (15), Timer2 to 12
    // (also masked: only 0-11 are levels).
    s.write(0x202, 0xCF08);
    assert_eq!(s.read(0x202), 0xCF08);
    assert_eq!(s.level(Source::Timer0), Some(0));
    assert_eq!(s.level(Source::Timer1), None);
    assert_eq!(s.level(Source::Timer2), None);
    assert_eq!(s.level(Source::UartTx), Some(8));
    assert_eq!(s.lines(Source::Timer0.bit()), 1 << 4);
    assert_eq!(
        s.lines(Source::Timer1.bit() | Source::Timer2.bit()),
        0,
        "masked"
    );
    // Two sources on one level share a line.
    s.write(0x200, 0x3333);
    assert_eq!(
        s.lines(Source::Host.bit() | Source::Sport0Tx.bit()),
        1 << (3 + 4)
    );
}

#[test]
fn requests_latch_on_rising_edges_only() {
    let mut s = Sic::new();
    let t0 = Source::Timer0.bit();
    let fa = Source::FlagA.bit();
    assert_eq!(s.update(t0), irq_bit(Source::Timer0));
    assert_eq!(s.update(t0), 0, "held high: no new request");
    assert_eq!(s.update(t0 | fa), irq_bit(Source::FlagA));
    assert_eq!(s.active(), t0 | fa);
    assert_eq!(s.update(0), 0, "falling never requests");
    assert_eq!(s.active(), 0);
    assert_eq!(s.update(t0), irq_bit(Source::Timer0), "re-asserted");
}

#[test]
fn intrd_reads_active_sources_per_level() {
    let mut s = Sic::new();
    s.update(Source::UartRx.bit() | Source::FlagA.bit() | Source::FlagB.bit() | 1);
    assert_eq!(s.read(0x204), Source::Host.bit(), "INTRD0");
    assert_eq!(s.read(0x204 + 7), Source::UartRx.bit(), "INTRD7");
    // Level 11 holds Timer2, FlagA, FlagB and MDMA at reset.
    assert_eq!(
        s.read(0x204 + 11),
        Source::FlagA.bit() | Source::FlagB.bit()
    );
    assert_eq!(s.read(0x204 + 3), 0);
    // Masked sources appear on no level.
    s.write(0x203, 0x0FFF);
    assert_eq!(s.read(0x204 + 11), 0);
    // INTRD is read-only; addresses outside the register file read 0.
    s.write(0x205, 0xFFFF);
    assert_eq!(s.read(0x205), 0);
    assert_eq!(s.read(0x210), 0);
    assert_eq!(s.read(0x000), 0);
    assert_eq!(s.ipr()[3], 0x0FFF);
}

#[test]
fn peripheral_rig_routes_through_page1() {
    let mut r = Rig::new(Inputs::default());
    // Route FlagA to level 2 and check the raised IRPTL bit.
    r.wr(1, 0x203, 0x0BB2);
    assert_eq!(r.rd(1, 0x203), 0x0BB2);
    r.wr(6, 0x000, 1);
    r.wr(6, 0x003, 1);
    r.wr(6, 0x005, 1);
    assert_eq!(r.tick(), 1 << (2 + 4));
    assert_eq!(r.rd(1, 0x204 + 2), Source::FlagA.bit());
    assert_eq!(r.p.io_peek(1, 0x204 + 2, 0), Source::FlagA.bit());
}
