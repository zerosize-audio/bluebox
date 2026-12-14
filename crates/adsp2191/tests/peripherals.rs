//! The I/O register file: page routing, read-back of unmodelled registers, access
//! counts, source selection by OPMODE, bulk HCLK skipping, soft reset, SPI master
//! transfers, flag register aliases and UART DMA.

mod common;

use std::collections::BTreeMap;

use adsp2191::dma::{CHANNEL_BASE, DmaAddr, DmaMem, cfg, ch};
use adsp2191::flags::Flags;
use adsp2191::spi::{ctl, st};
use adsp2191::uart::lsr;
use adsp2191::{Board, NullBoard, Pins, Source, Touch};
use common::{Inputs, Rig, irq_bit};

#[test]
fn every_page_routes_to_its_peripheral() {
    let mut r = Rig::new(NullBoard);
    // (page, addr, value written, value read back)
    let cases: [(u8, u16, u16, u16); 11] = [
        (0, 0x203, 0xFFFF, 0x003F), // NXTSCR
        (1, 0x201, 0x1234, 0x1234), // IPR1
        (2, 0x204, 0x0007, 0x0007), // SP0 TSCKDIV
        (3, 0x005, 0x0102, 0x0102), // SP1 RSCKDIV
        (3, 0x206, 0x0304, 0x0304), // SP2 TFSDIV
        (4, 0x005, 0x0010, 0x0010), // SPIBAUD0
        (4, 0x205, 0x0020, 0x0020), // SPIBAUD1
        (5, 0x007, 0x01A5, 0x00A5), // UART SCR
        (6, 0x00A, 0x00F0, 0x00F0), // FSSR
        (6, 0x209, 0x2001, 0x2001), // MEMPG10
        (7, 0x0FD, 0x0001, 0x0001), // HPSMPHB
    ];
    for (page, addr, v, want) in cases {
        r.wr(page, addr, v);
        assert_eq!(r.rd(page, addr), want, "{page}:{addr:#05x}");
        assert_eq!(r.p.io_peek(page, addr, 0), want, "peek {page}:{addr:#05x}");
    }
    // The other ports did not see those writes.
    assert_eq!(r.p.sport[0].peek(0x05), 0);
    assert_eq!(r.p.sport[2].peek(0x05), 0);
    assert_eq!(r.p.spi[0].peek(5), 0x0010);
    assert_eq!(r.p.spi[1].peek(5), 0x0020);
    // E_STAT on page 0.
    r.wr(0, 0x080, 0xFFFF);
    assert_eq!(r.rd(0, 0x080), 0x020F);
    // DMA channel registers win over the peripheral blocks around them.
    let (page, base) = CHANNEL_BASE[ch::UARTR];
    r.wr(page, base + 3, 0x4321);
    assert_eq!(r.rd(page, base + 3), 0x4321);
    assert_eq!(r.p.dma.read(ch::UARTR, 3), 0x4321);
}

#[test]
fn unmodelled_registers_read_back() {
    let mut r = Rig::new(NullBoard);
    for (page, addr) in [
        (0u8, 0x300u16),
        (2, 0x000),
        (4, 0x007),
        (6, 0x100),
        (5, 0x300),
    ] {
        assert_eq!(r.rd(page, addr), 0);
        r.wr(page, addr, addr ^ 0x5A5A);
        assert_eq!(r.rd(page, addr), addr ^ 0x5A5A);
        assert_eq!(r.p.io_peek(page, addr, 0), addr ^ 0x5A5A);
    }
}

#[test]
fn touch_counts_reads_and_writes_when_enabled() {
    let mut r = Rig::new(NullBoard);
    r.rd(5, 0x005);
    assert!(r.p.touches.is_none());
    r.p.touches = Some(BTreeMap::new());
    r.rd(5, 0x005);
    r.rd(5, 0x005);
    r.wr(5, 0x007, 1);
    let _ = r.p.io_peek(5, 0x007, 0);
    let t = r.p.touches.as_ref().expect("enabled");
    assert_eq!(
        t[&(5, 0x005)],
        Touch {
            reads: 2,
            writes: 0
        }
    );
    assert_eq!(
        t[&(5, 0x007)],
        Touch {
            reads: 0,
            writes: 1
        }
    );
    assert_eq!(t.len(), 2, "peeks are not counted");
}

#[test]
fn read_has_side_effects_peek_does_not() {
    let mut r = Rig::new(NullBoard);
    r.wr(5, 0x004, 0x10); // UART loopback
    r.wr(5, 0x003, 0x80);
    r.wr(5, 0x000, 1);
    r.wr(5, 0x003, 0x00);
    r.wr(5, 0x000, 0x42);
    for _ in 0..200 {
        r.tick();
    }
    assert_eq!(r.p.io_peek(5, 0x005, 0) & lsr::DR, lsr::DR);
    assert_eq!(r.p.io_peek(5, 0x000, 0), 0x42);
    assert_eq!(r.p.io_peek(5, 0x005, 0) & lsr::DR, lsr::DR);
    assert_eq!(r.rd(5, 0x000), 0x42);
    assert_eq!(r.p.io_peek(5, 0x005, 0) & lsr::DR, 0);
}

#[test]
fn opmode_selects_spi_or_sport2_interrupt_sources() {
    let mut r = Rig::new(NullBoard);
    // SPI0 and SPI1 enabled with TIMOD = 1 and TDBR empty: both request.
    r.wr(4, 0x000, ctl::SPE | 1);
    r.wr(4, 0x200, ctl::SPE | 1);
    let spi = Source::Sport2RxSpi0.bit() | Source::Sport2TxSpi1.bit();
    assert_eq!(r.p.sources() & spi, 0, "SPORT2 owns the pins");
    let sc = r.rd(0, 0x204);
    r.wr(0, 0x204, sc | 1);
    assert_eq!(r.p.sources() & spi, spi);
    let raised = r.tick();
    assert_eq!(
        raised & (irq_bit(Source::Sport2RxSpi0) | irq_bit(Source::Sport2TxSpi1)),
        irq_bit(Source::Sport2RxSpi0) | irq_bit(Source::Sport2TxSpi1)
    );
}

#[test]
fn skip_hclk_counts_edges_and_timers() {
    let mut r = Rig::new(Inputs {
        rxd: true,
        ..Inputs::default()
    });
    assert_eq!(r.p.quiet_edges(), 1, "fresh after reset");
    r.tick();
    r.tick();
    assert_eq!(r.p.quiet_edges(), u64::MAX, "nothing running");
    assert_eq!(r.p.hclk_count(), 2);
    r.p.skip_hclk(0);
    assert_eq!(r.p.hclk(), 2);
    r.p.skip_hclk(1000);
    assert_eq!(r.p.hclk(), 1002);
    assert_eq!(r.p.pins.hclk, 1002);
    // An access makes the next edge a full one again.
    r.wr(6, 0x000, 1);
    assert_eq!(r.p.quiet_edges(), 1);
}

#[test]
fn soft_reset_keeps_clock_touches_and_pins() {
    let mut r = Rig::new(Inputs {
        pf: 0x0F,
        ..Inputs::default()
    });
    r.p.touches = Some(BTreeMap::new());
    r.wr(0, 0x203, 0x10); // NXTSCR: RMODE
    r.wr(0, 0x201, 0x77); // LOCKCNT
    r.wr(6, 0x000, 0xF0);
    r.wr(5, 0x007, 9);
    r.tick();
    r.p.soft_reset();
    assert_eq!(r.p.clock.syscr(), 0x10);
    assert_eq!(r.p.clock.read(0x201), 0x77);
    assert_eq!(r.rd(6, 0x000), 0, "flags reset");
    assert_eq!(r.rd(5, 0x007), 0, "UART reset");
    assert_eq!(r.p.hclk(), 0);
    assert_eq!(r.p.pins.pf_in, 0x0F, "pins kept");
    assert!(
        r.p.touches
            .as_ref()
            .is_some_and(|t| t.contains_key(&(5, 0x007)))
    );
}

/// A board that wires each SPI port's MOSI back to its MISO.
#[derive(Default)]
struct SpiLoop {
    sck: Vec<bool>,
    ss: Vec<bool>,
}

impl Board for SpiLoop {
    fn hclk(&mut self, pins: &mut Pins) {
        for p in &mut pins.spi {
            p.miso_in = p.mosi_out;
        }
        pins.pf_in = 1; // SPISS0 high
        self.sck.push(pins.spi[0].sck_out);
        self.ss
            .push(pins.pf_dir & 1 << 2 != 0 && pins.pf_out & 1 << 2 != 0);
    }
}

const SPICTL: u16 = 0;
const SPIFLG: u16 = 1;
const SPIST: u16 = 2;
const TDBR: u16 = 3;
const RDBR: u16 = 4;
const SPIBAUD: u16 = 5;
const RDBRS: u16 = 6;

fn spi_master(c: u16, baud: u16) -> Rig<SpiLoop> {
    let mut r = Rig::new(SpiLoop::default());
    let sc = r.rd(0, 0x204);
    r.wr(0, 0x204, sc | 1);
    r.wr(4, SPIBAUD, baud);
    r.wr(4, SPIFLG, 1 << 1); // FLS1: PF2 is a slave select
    r.wr(4, SPICTL, ctl::SPE | ctl::MSTR | c);
    r
}

fn edges(v: &[bool]) -> usize {
    v.windows(2).filter(|w| w[0] != w[1]).count()
}

#[test]
fn master_loopback_in_every_mode() {
    for cpol in [false, true] {
        for cpha in [false, true] {
            for (size, word) in [(0, 0xA5u16), (ctl::SIZE, 0xC3A5)] {
                for lsbf in [0, ctl::LSBF] {
                    let mut c = 1 | size | lsbf;
                    if cpol {
                        c |= ctl::CPOL;
                    }
                    if cpha {
                        c |= ctl::CPHA;
                    }
                    let mut r = spi_master(c, 2);
                    r.wr(4, TDBR, word);
                    for _ in 0..100 {
                        r.tick();
                    }
                    let tag = format!("ctl {c:#06x}");
                    let s = r.rd(4, SPIST);
                    assert_eq!(s & (st::RXS | st::SPIF), st::RXS | st::SPIF, "{tag}");
                    assert_eq!(r.rd(4, RDBRS), word, "{tag}");
                    assert_eq!(r.rd(4, RDBR), word, "{tag}");
                    let bits = if size == 0 { 8 } else { 16 };
                    // (Sample 0 is the pins' reset level, before SCK idles at CPOL.)
                    assert_eq!(edges(&r.b.sck[1..]), 2 * bits, "{tag}: SCK edges");
                    let idle = r.b.sck.last().copied();
                    assert_eq!(idle, Some(cpol), "{tag}: SCK idles at CPOL");
                }
            }
        }
    }
}

#[test]
fn master_timing_and_slave_select() {
    let mut r = spi_master(1, 3);
    r.wr(4, TDBR, 0x81);
    let spi0 = irq_bit(Source::Sport2RxSpi0);
    let mut irqs = Vec::new();
    for n in 1..=80u64 {
        if r.tick() & spi0 != 0 {
            irqs.push(n);
        }
    }
    // 16 SCK half periods of SPIBAUD HCLK each.
    assert_eq!(edges(&r.b.sck), 16);
    // The board samples the pins driven on the previous edge. The word loads on the
    // first HCLK; SCK then toggles every SPIBAUD = 3 HCLK, 16 times.
    let toggles: Vec<usize> = (1..r.b.sck.len())
        .filter(|&i| r.b.sck[i] != r.b.sck[i - 1])
        .collect();
    let want: Vec<usize> = (0..16).map(|k| 4 + 3 * k).collect();
    assert_eq!(toggles, want);
    // CPHA = 0: PF2 is driven low for the transfer and high from the edge after it.
    let high: Vec<usize> = (0..r.b.ss.len()).filter(|&i| r.b.ss[i]).collect();
    assert_eq!(high.first(), Some(&49));
    assert_eq!(high.len(), r.b.ss.len() - 49, "stays high");
    assert_eq!(r.p.pins.pf_dir & 1 << 2, 1 << 2);
    // TIMOD = 1 requests when TDBR empties (the word moves to the shifter).
    assert_eq!(irqs, [1]);
}

#[test]
fn baud_below_two_stops_the_master() {
    for baud in [0, 1] {
        let mut r = spi_master(1, baud);
        r.wr(4, TDBR, 0x55);
        for _ in 0..50 {
            r.tick();
        }
        assert_eq!(edges(&r.b.sck), 0);
        assert_ne!(r.rd(4, SPIST) & st::TXS, 0, "never loaded");
    }
}

#[test]
fn read_initiated_transfers_and_send_zero() {
    for (sz, second) in [(0, 0x3Cu16), (ctl::SZ, 0)] {
        let mut r = spi_master(sz, 2);
        r.wr(4, TDBR, 0x3C);
        for _ in 0..20 {
            r.tick();
        }
        assert_eq!(edges(&r.b.sck), 0, "TIMOD 0 waits for an RDBR read");
        r.rd(4, RDBR);
        for _ in 0..60 {
            r.tick();
        }
        assert_eq!(r.rd(4, RDBRS), 0x3C);
        // The read started another word with TDBR empty.
        r.rd(4, RDBR);
        for _ in 0..60 {
            r.tick();
        }
        let s = r.rd(4, SPIST);
        assert_ne!(s & st::TXE, 0);
        assert_eq!(r.rd(4, RDBRS), second, "SZ {sz:#x}");
        assert_eq!(r.rd(4, TDBR), second);
        r.wr(4, SPIST, st::TXE);
        assert_eq!(r.rd(4, SPIST) & st::TXE, 0);
    }
}

#[test]
fn get_more_overwrites_a_full_rdbr() {
    for (gm, want) in [(0, 0x11u16), (ctl::GM, 0x22)] {
        let mut r = spi_master(1 | gm, 2);
        r.wr(4, TDBR, 0x11);
        for _ in 0..60 {
            r.tick();
        }
        r.wr(4, TDBR, 0x22);
        for _ in 0..60 {
            r.tick();
        }
        let s = r.p.spi[0].status();
        assert_ne!(s & st::RBSY, 0);
        assert_eq!(r.p.spi[0].peek(RDBR), want, "GM {gm:#x}");
    }
}

#[test]
fn mode_fault_disables_the_master() {
    let mut r = Rig::new(Inputs::default()); // PF0 = SPISS0 low
    let sc = r.rd(0, 0x204);
    r.wr(0, 0x204, sc | 1);
    r.wr(4, SPIBAUD, 2);
    r.wr(4, SPICTL, ctl::SPE | ctl::MSTR | ctl::PSSE | 1);
    let raised = r.tick();
    assert_ne!(raised & irq_bit(Source::Sport2RxSpi0), 0);
    assert_ne!(r.rd(4, SPIST) & st::MODF, 0);
    assert_eq!(r.rd(4, SPICTL) & (ctl::SPE | ctl::MSTR), 0);
    // While MODF is set SPE/MSTR cannot be re-enabled.
    r.wr(4, SPICTL, ctl::SPE | ctl::MSTR | 1);
    assert_eq!(r.rd(4, SPICTL), 1);
    r.wr(4, SPIST, st::MODF);
    r.wr(4, SPICTL, ctl::SPE | ctl::MSTR | 1);
    assert_eq!(r.rd(4, SPICTL), ctl::SPE | ctl::MSTR | 1);
    // SPIFLG keeps only the FLS/FLG bits 7:1 and 15:9.
    r.wr(4, SPIFLG, 0xFFFF);
    assert_eq!(r.rd(4, SPIFLG), 0xFEFE);
}

#[test]
fn spi_select_outputs_follow_flg_with_cpha1() {
    let mut r = spi_master(ctl::CPHA | 1, 2);
    r.wr(4, SPIFLG, 0b0000_0110 | 0b0000_0100 << 8); // FLS1, FLS2; FLG2 high
    let (mask, level) = r.p.spi[0].select_outputs();
    assert_eq!(mask, 1 << 2 | 1 << 4);
    assert_eq!(level, 1 << 4);
    // SPI1 uses the odd pins; a slave drives none.
    r.wr(4, 0x200 + SPIFLG, 0b10);
    r.wr(4, 0x200 + SPICTL, ctl::SPE | ctl::MSTR | ctl::CPHA);
    assert_eq!(r.p.spi[1].select_outputs(), (1 << 3, 0));
    r.wr(4, 0x200 + SPICTL, ctl::SPE);
    assert_eq!(r.p.spi[1].select_outputs(), (0, 0));
    assert_eq!(r.p.spi[1].ss_pf(), 1);
}

#[test]
fn flag_register_aliases_and_mask_clears() {
    let mut f = Flags::new();
    for (a, b) in [
        (0x000, 0x001),
        (0x008, 0x009),
        (0x00A, 0x00B),
        (0x00C, 0x00D),
    ] {
        f.write(b, 0x1230 | b);
        assert_eq!(f.read(a), 0x1230 | b, "{b:#x} aliases {a:#x}");
        assert_eq!(f.read(b), 0x1230 | b);
    }
    assert!(f.is_dirty());
    assert!(f.take_dirty());
    assert!(!f.is_dirty());
    f.write(0x005, 0x00FF);
    f.write(0x004, 0x000F);
    assert_eq!((f.read(0x004), f.read(0x005)), (0x00F0, 0x00F0));
    f.write(0x007, 0xFF00);
    f.write(0x006, 0x0F00);
    assert_eq!((f.read(0x006), f.read(0x007)), (0xF000, 0xF000));
    f.write(0x00E, 0xFFFF);
    assert_eq!(f.read(0x00E), 0);
}

#[test]
fn switching_a_pin_to_output_keeps_its_level() {
    let mut f = Flags::new();
    f.tick(0b1010);
    assert_eq!(f.levels(), 0b1010);
    f.write(0x000, 0b0011);
    assert_eq!(f.out() & 0b0011, 0b0010, "PF1 was high, PF0 low");
    assert_eq!(f.dir(), 0b0011);
    f.tick(0b0101);
    assert_eq!(f.levels(), 0b0110, "outputs from the latch, inputs synced");
    // FLAGS on an edge-sensitive input sets its latch.
    f.write(0x00A, 0b0100);
    f.write(0x002, 0b0100);
    f.write(0x003, 0b0100);
    assert_eq!(f.value() & 0b0100, 0b0100);
}

struct Mem(Vec<u32>);

impl DmaMem for Mem {
    fn read(&mut self, a: DmaAddr) -> (u32, u32) {
        (self.0[usize::from(a.addr)], 1)
    }

    fn write(&mut self, a: DmaAddr, v: u32) -> u32 {
        self.0[usize::from(a.addr)] = v;
        1
    }
}

fn start_channel(
    r: &mut Rig<Inputs>,
    m: &mut Mem,
    n: usize,
    at: u16,
    head: u16,
    buf: u16,
    cnt: u16,
) {
    for (i, w) in [head, 0, buf, cnt, 0].into_iter().enumerate() {
        m.0[usize::from(at) + i] = u32::from(w);
    }
    let (page, base) = CHANNEL_BASE[n];
    r.wr(page, base + 5, at);
    r.wr(page, base + 6, 1);
    r.wr(page, base + 1, cfg::DEN);
}

#[test]
fn uart_transmit_and_receive_by_dma_in_loopback() {
    let mut r = Rig::new(Inputs {
        rxd: true,
        ..Inputs::default()
    });
    let mut m = Mem(vec![0; 0x1000]);
    for (i, b) in b"Hi!".iter().enumerate() {
        m.0[0x400 + i] = u32::from(*b);
    }
    r.wr(5, 0x003, 0x80);
    r.wr(5, 0x000, 1);
    r.wr(5, 0x003, 0x03);
    r.wr(5, 0x004, 0x10); // loopback
    r.wr(5, 0x001, 3); // ERBFI | ETBEI: masked while DMA owns the channels
    start_channel(
        &mut r,
        &mut m,
        ch::UARTR,
        0x100,
        cfg::DOWN | cfg::TRAN | cfg::DCOME,
        0x500,
        3,
    );
    start_channel(
        &mut r,
        &mut m,
        ch::UARTT,
        0x110,
        cfg::DOWN | cfg::DCOME,
        0x400,
        3,
    );
    let core_irqs = irq_bit(Source::UartRx) | irq_bit(Source::UartTx);
    let mut raised = 0;
    for _ in 0..800 {
        raised |= r.tick();
        r.p.dma_service(&mut m);
    }
    assert_eq!(r.p.uart.sent, b"Hi!");
    assert_eq!(&m.0[0x500..0x503], &[0x48, 0x69, 0x21]);
    assert!(r.p.dma.irq(ch::UARTR) && r.p.dma.irq(ch::UARTT));
    // The DMA completion interrupts arrive on the UART sources.
    assert_eq!(raised & core_irqs, core_irqs);
    // The chains ended (next = 0): the channels are off and the core's own THRE
    // request (IER.ETBEI) is live again.
    assert!(!r.p.dma.enabled(ch::UARTT) && !r.p.dma.enabled(ch::UARTR));
    assert!(r.p.uart.tx_irq());
    assert!(!r.p.uart.rx_irq());
    assert_eq!(r.rd(5, 0x005) & lsr::DR, 0, "every character taken by DMA");
}
