//! SPI0 as a slave, driven bit by bit by an external master on the pins.

mod common;

use adsp2191::Source;
use adsp2191::board::SpiMaster;
use adsp2191::spi::{ctl, st};
use common::{Rig, irq_bit};

const SPICTL0: u16 = 0x000;
const SPIST0: u16 = 0x002;
const TDBR0: u16 = 0x003;
const RDBR0: u16 = 0x004;

/// SYSCR.OPMODE = 1 gives the shared pins to SPI0/1 instead of SPORT2 (HWR p14-11).
fn spi_pins<B: adsp2191::Board>(r: &mut Rig<B>) {
    let sc = r.rd(0, 0x204);
    r.wr(0, 0x204, sc | 1);
}

/// Runs two one-byte messages through the slave; returns (bytes the chip received,
/// bytes the master received, HCLK of each interrupt).
fn exchange(cpol: bool, cpha: bool, invert_sck: bool) -> (Vec<u16>, Vec<u8>, Vec<u64>) {
    let mut m = SpiMaster::new(0, 0, 4);
    m.cpol = cpol;
    m.cpha = cpha;
    m.invert_sck = invert_sck;
    let mut r = Rig::new(m);
    spi_pins(&mut r);
    let chip_cpol = cpol ^ invert_sck;
    let mut c = ctl::SPE | ctl::EMISO;
    if chip_cpol {
        c |= ctl::CPOL;
    }
    if cpha {
        c |= ctl::CPHA;
    }
    r.wr(4, SPICTL0, c);
    r.wr(4, TDBR0, 0x5A);
    // Let the idle levels settle before the master selects.
    for _ in 0..4 {
        r.tick();
    }
    r.b.send(&[0xA5]);
    r.b.send(&[0x3C]);
    let replies = [0xC3u16, 0];
    let mut got = Vec::new();
    let mut irqs = Vec::new();
    for _ in 0..400 {
        if r.tick() & irq_bit(Source::Sport2RxSpi0) != 0 {
            irqs.push(r.hclk);
            assert_ne!(r.rd(4, SPIST0) & st::RXS, 0);
            got.push(r.rd(4, RDBR0));
            r.wr(4, TDBR0, replies[got.len() - 1]);
        }
    }
    assert!(r.b.idle());
    let miso = r.b.take_done().into_iter().flat_map(|m| m.miso).collect();
    (got, miso, irqs)
}

#[test]
fn slave_all_modes() {
    for cpol in [false, true] {
        for cpha in [false, true] {
            let (got, miso, irqs) = exchange(cpol, cpha, false);
            let mode = format!("CPOL={} CPHA={}", u8::from(cpol), u8::from(cpha));
            assert_eq!(got, [0xA5, 0x3C], "{mode}: chip RX");
            assert_eq!(miso, [0x5A, 0xC3], "{mode}: master RX");
            assert_eq!(irqs.len(), 2, "{mode}: one interrupt per word");
        }
    }
}

#[test]
fn slave_with_inverted_sck() {
    // A board inverter between master and chip: the chip sees the opposite CPOL.
    for cpha in [false, true] {
        let (got, miso, _) = exchange(false, cpha, true);
        assert_eq!(got, [0xA5, 0x3C]);
        assert_eq!(miso, [0x5A, 0xC3]);
    }
}

#[test]
fn interrupt_latency_after_last_edge() {
    // Mode 0, 4 HCLK per half period, set-up gap of 4 HCLK. The master selects on the
    // first HCLK after `send`, waits `gap`, then makes 16 edges 4 HCLK apart: the last
    // (sampling) edge of bit 7 is edge 15 (trailing). Sampling edges for CPHA = 0 are
    // the leading ones: edge 14 is the last.
    let (_, _, irqs) = exchange(false, false, false);
    let select = 5; // HCLK at which `send` takes effect (4 warm-up ticks + 1)
    let first_edge = select + 4 + 1;
    let last_sample = first_edge + 14 * 4;
    // RXS two HCLK after the sampling edge, the interrupt one HCLK later.
    assert_eq!(irqs[0], last_sample + 2 + 1);
}

#[test]
fn rbsy_when_rdbr_not_read() {
    let mut r = Rig::new(SpiMaster::new(0, 0, 2));
    spi_pins(&mut r);
    r.wr(4, SPICTL0, ctl::SPE | ctl::EMISO);
    r.b.send(&[0x11]);
    r.b.send(&[0x22]);
    for _ in 0..200 {
        r.tick();
    }
    let s = r.rd(4, SPIST0);
    assert_ne!(s & st::RXS, 0);
    assert_ne!(s & st::RBSY, 0, "second word arrived with RDBR full");
    assert_ne!(s & st::TXE, 0, "transmitted with TDBR empty");
    assert_eq!(r.rd(4, RDBR0), 0x11, "GM = 0 keeps the old word");
    r.wr(4, SPIST0, st::RBSY | st::TXE);
    assert_eq!(r.rd(4, SPIST0) & (st::RBSY | st::TXE | st::RXS), 0);
}

#[test]
fn word_level_exchange() {
    let mut r = Rig::new(adsp2191::NullBoard);
    r.wr(4, SPICTL0, ctl::SPE | ctl::EMISO | ctl::SIZE);
    r.wr(4, TDBR0, 0xBEEF);
    assert_eq!(r.p.spi[0].slave_exchange(0x1234), 0xBEEF);
    assert_eq!(r.rd(4, RDBR0), 0x1234);
}
