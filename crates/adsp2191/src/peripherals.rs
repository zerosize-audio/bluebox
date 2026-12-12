//! The on-chip I/O register file (IO pages 0–7) and the per-HCLK peripheral step.

use std::collections::{BTreeMap, HashMap};

use crate::board::{Board, Pins};
use crate::clock::{Clock, Straps};
use crate::dma::{self, Dma, DmaMem, DmaPorts, DmaWord, ch};
use crate::emi::Emi;
use crate::flags::Flags;
use crate::sic::{Sic, Source};
use crate::spi::Spi;
use crate::sport::Sport;
use crate::timer::Timers;
use crate::uart::{HostPort, Uart};

/// Read/write counts of one IO register.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Touch {
    /// Core reads.
    pub reads: u64,
    /// Core writes.
    pub writes: u64,
}

/// Every on-chip peripheral.
#[derive(Debug, Clone)]
pub struct Peripherals {
    /// PLL and system control (page 0).
    pub clock: Clock,
    /// Interrupt controller (page 1).
    pub sic: Sic,
    /// Programmable flags (page 6).
    pub flags: Flags,
    /// Timers 0–2 (page 5).
    pub timers: Timers,
    /// SPI0/1 (page 4).
    pub spi: [Spi; 2],
    /// SPORT0–2 (pages 2–3).
    pub sport: [Sport; 3],
    /// External memory interface (page 0 `E_STAT`, page 6).
    pub emi: Emi,
    /// DMA controller.
    pub dma: Dma,
    /// UART (page 5).
    pub uart: Uart,
    /// Host port registers (page 7).
    pub host: HostPort,
    /// The pins as of the last HCLK edge.
    pub pins: Pins,
    /// Registers with no behaviour (DMA bus bridge, trace buffer, JTAG): read back.
    misc: HashMap<(u8, u16), u16>,
    hclk: u64,
    /// IO-register access counts by `(page, addr)`, when enabled.
    pub touches: Option<BTreeMap<(u8, u16), Touch>>,
}

struct Ports<'a> {
    sport: &'a mut [Sport; 3],
    spi: &'a mut [Spi; 2],
    uart: &'a mut Uart,
}

impl DmaPorts for Ports<'_> {
    fn take(&mut self, n: usize) -> Option<DmaWord> {
        match n {
            ch::SP0R | ch::SP1R | ch::SP2R => self.sport[n].dma_rx_pop(),
            ch::SPI0 | ch::SPI1 => self.spi[n - ch::SPI0].dma_take().map(DmaWord::Data),
            ch::UARTR => self.uart.dma_take().map(DmaWord::Data),
            _ => None,
        }
    }

    fn wants(&self, n: usize) -> bool {
        match n {
            ch::SP0T | ch::SP1T | ch::SP2T => self.sport[n - ch::SP0T].dma_tx_space(),
            ch::SPI0 | ch::SPI1 => self.spi[n - ch::SPI0].dma_wants(),
            ch::UARTT => self.uart.dma_wants(),
            _ => false,
        }
    }

    fn put(&mut self, n: usize, v: u16) {
        match n {
            ch::SP0T | ch::SP1T | ch::SP2T => self.sport[n - ch::SP0T].dma_tx_push(v),
            ch::SPI0 | ch::SPI1 => self.spi[n - ch::SPI0].dma_put(v),
            ch::UARTT => self.uart.dma_put(v),
            _ => {}
        }
    }
}

impl Peripherals {
    /// All peripherals after a hardware reset.
    #[must_use]
    pub fn new(clkin_hz: f64, straps: Straps) -> Self {
        Self {
            clock: Clock::new(clkin_hz, straps),
            sic: Sic::new(),
            flags: Flags::new(),
            timers: Timers::new(),
            spi: [Spi::new(0), Spi::new(1)],
            sport: [Sport::new(), Sport::new(), Sport::new()],
            emi: Emi::new(),
            dma: Dma::new(),
            uart: Uart::new(),
            host: HostPort::new(),
            pins: Pins::default(),
            misc: HashMap::new(),
            hclk: 0,
            touches: None,
        }
    }

    /// Software reset: every peripheral except the clock tree returns to its reset
    /// state, and SYSCR takes NXTSCR (HWR p14-15).
    pub fn soft_reset(&mut self) {
        let mut clock = self.clock.clone();
        clock.soft_reset();
        let touches = self.touches.take();
        let pins = std::mem::take(&mut self.pins);
        *self = Self::new(clock.clkin_hz(), clock.straps());
        self.clock = clock;
        self.touches = touches;
        self.pins = pins;
    }

    /// HCLK edges since reset.
    #[must_use]
    pub const fn hclk(&self) -> u64 {
        self.hclk
    }

    fn note(&mut self, page: u8, addr: u16, write: bool) {
        if let Some(t) = self.touches.as_mut() {
            let e = t.entry((page, addr)).or_default();
            if write {
                e.writes += 1;
            } else {
                e.reads += 1;
            }
        }
    }

    /// Core read of an on-chip IO register (page 0–7) at core cycle `now`.
    pub fn io_read(&mut self, page: u8, addr: u16, now: u64) -> u16 {
        self.note(page, addr, false);
        if let Some((n, off)) = dma::channel_at(page, addr) {
            return self.dma.read(n, off);
        }
        match (page, addr) {
            (0, 0x080) => self.emi.e_stat(now),
            (0, 0x200..=0x204) => self.clock.read(addr),
            (1, _) => self.sic.read(addr),
            (2, 0x200..=0x21A) => self.sport[0].read(addr - 0x200),
            (3, 0x000..=0x01A) => self.sport[1].read(addr),
            (3, 0x200..=0x21A) => self.sport[2].read(addr - 0x200),
            (4, 0x000..=0x006) => self.spi[0].read(addr),
            (4, 0x200..=0x206) => self.spi[1].read(addr - 0x200),
            (5, 0x000..=0x007) => self.uart.read(addr),
            (5, 0x200..=0x217) => self.timers.read(addr),
            (6, 0x000..=0x00D) => self.flags.read(addr),
            (6, 0x201..=0x20A) => self.emi.reg_read(addr),
            (7, _) => self.host.read(addr),
            _ => self.misc.get(&(page, addr)).copied().unwrap_or(0),
        }
    }

    /// Side-effect-free read (for debuggers and tests).
    #[must_use]
    pub fn io_peek(&self, page: u8, addr: u16, now: u64) -> u16 {
        if let Some((n, off)) = dma::channel_at(page, addr) {
            return self.dma.read(n, off);
        }
        match (page, addr) {
            (0, 0x080) => self.emi.e_stat(now),
            (0, 0x200..=0x204) => self.clock.read(addr),
            (1, _) => self.sic.read(addr),
            (2, 0x200..=0x21A) => self.sport[0].peek(addr - 0x200),
            (3, 0x000..=0x01A) => self.sport[1].peek(addr),
            (3, 0x200..=0x21A) => self.sport[2].peek(addr - 0x200),
            (4, 0x000..=0x006) => self.spi[0].peek(addr),
            (4, 0x200..=0x206) => self.spi[1].peek(addr - 0x200),
            (5, 0x000..=0x007) => self.uart.peek(addr),
            (5, 0x200..=0x217) => self.timers.read(addr),
            (6, 0x000..=0x00D) => self.flags.read(addr),
            (6, 0x201..=0x20A) => self.emi.reg_read(addr),
            (7, _) => self.host.read(addr),
            _ => self.misc.get(&(page, addr)).copied().unwrap_or(0),
        }
    }

    /// Core write of an on-chip IO register at core cycle `now`.
    pub fn io_write(&mut self, page: u8, addr: u16, v: u16, now: u64) {
        self.note(page, addr, true);
        if let Some((n, off)) = dma::channel_at(page, addr) {
            return self.dma.write(n, off, v);
        }
        match (page, addr) {
            (0, 0x080) => self.emi.set_e_stat(v),
            (0, 0x200..=0x204) => self.clock.write(addr, v),
            (1, _) => self.sic.write(addr, v),
            (2, 0x200..=0x21A) => self.sport[0].write(addr - 0x200, v),
            (3, 0x000..=0x01A) => self.sport[1].write(addr, v),
            (3, 0x200..=0x21A) => self.sport[2].write(addr - 0x200, v),
            (4, 0x000..=0x006) => self.spi[0].write(addr, v),
            (4, 0x200..=0x206) => self.spi[1].write(addr - 0x200, v),
            (5, 0x000..=0x007) => self.uart.write(addr, v),
            (5, 0x200..=0x217) => self.timers.write(addr, v, now),
            (6, 0x000..=0x00D) => self.flags.write(addr, v),
            (6, 0x201..=0x20A) => self.emi.reg_write(addr, v),
            (7, _) => self.host.write(addr, v),
            // ASSUMPTION(HWR Table B-1): registers without modelled behaviour (DMA bus
            // bridge, trace buffer, JTAG, reserved addresses) read back what was written.
            _ => {
                self.misc.insert((page, addr), v);
            }
        }
    }

    /// Request levels of the 15 interrupt sources (bit n = [`Source`] n).
    #[must_use]
    pub fn sources(&self) -> u16 {
        let d = &self.dma;
        let spi_mode = self.clock.spi_mode();
        let s5 = if spi_mode {
            self.spi[0].irq() || d.irq(ch::SPI0)
        } else {
            self.sport[2].rx_irq() || d.irq(ch::SP2R)
        };
        let s6 = if spi_mode {
            self.spi[1].irq() || d.irq(ch::SPI1)
        } else {
            self.sport[2].tx_irq() || d.irq(ch::SP2T)
        };
        let levels = [
            d.irq(ch::HOST),
            self.sport[0].rx_irq() || d.irq(ch::SP0R),
            self.sport[0].tx_irq() || d.irq(ch::SP0T),
            self.sport[1].rx_irq() || d.irq(ch::SP1R),
            self.sport[1].tx_irq() || d.irq(ch::SP1T),
            s5,
            s6,
            self.uart.rx_irq() || d.irq(ch::UARTR),
            self.uart.tx_irq() || d.irq(ch::UARTT),
            self.timers.irq(0),
            self.timers.irq(1),
            self.timers.irq(2),
            self.flags.irq_a(),
            self.flags.irq_b(),
            d.irq(ch::MEMR) || d.irq(ch::MEMW),
        ];
        Source::ALL
            .iter()
            .zip(levels)
            .filter(|&(_, l)| l)
            .fold(0, |acc, (s, _)| acc | s.bit())
    }

    /// Advances every peripheral by one HCLK edge at core cycle `cycle`; returns the
    /// IRPTL bits (4–15) to latch.
    pub fn tick_hclk<B: Board>(&mut self, board: &mut B, cycle: u64) -> u16 {
        self.hclk += 1;
        self.pins.hclk = self.hclk;
        self.pins.cycle = cycle;
        board.hclk(&mut self.pins);

        // DMA mode of each port follows its channel's enable.
        let d = &self.dma;
        for n in 0..3 {
            self.sport[n].dma_rx = d.enabled(ch::SP0R + n);
            self.sport[n].dma_tx = d.enabled(ch::SP0T + n);
        }
        for n in 0..2 {
            let c = ch::SPI0 + n;
            self.spi[n].dma_rx = d.enabled(c).then(|| d.enabled_rx(c));
        }
        self.uart.dma_rx = d.enabled(ch::UARTR);
        self.uart.dma_tx = d.enabled(ch::UARTT);

        let pins = &mut self.pins;
        self.flags.tick(pins.pf_in);
        self.timers.tick(pins.tmr_in, pins.rxd, cycle);
        pins.tmr_out = self.timers.pins();
        let spi_mode = self.clock.spi_mode();
        self.sport[0].tick(&mut pins.sport[0]);
        self.sport[1].tick(&mut pins.sport[1]);
        if spi_mode {
            for n in 0..2 {
                let ss = pins.pf_in & (1 << self.spi[n].ss_pf()) != 0;
                self.spi[n].tick(&mut pins.spi[n], ss);
            }
        } else {
            self.sport[2].tick(&mut pins.sport[2]);
        }
        self.uart.tick(pins.rxd);
        pins.txd = true;

        // PF outputs: the flag latch, overridden by SPI master slave-selects.
        let mut dir = self.flags.dir();
        let mut out = self.flags.out() & dir;
        for s in &self.spi {
            let (mask, level) = s.select_outputs();
            dir |= mask;
            out = (out & !mask) | (level & mask);
        }
        pins.pf_dir = dir;
        pins.pf_out = out;

        let src = self.sources();
        self.sic.update(src)
    }

    /// Lets the DMA controller perform one access; returns the core cycles stolen.
    pub fn dma_service<M: DmaMem>(&mut self, mem: &mut M) -> u32 {
        let mut ports = Ports {
            sport: &mut self.sport,
            spi: &mut self.spi,
            uart: &mut self.uart,
        };
        self.dma.service(&mut ports, mem)
    }
}
