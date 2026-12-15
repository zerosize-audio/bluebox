//! SPI0 and SPI1 (HWR ch. 10): master and slave, CPOL/CPHA, 8/16-bit words, slave
//! selects on PF pins, TDBR/RDBR with the RDBRS shadow, SPIST status and DMA.
//!
//! IO page 4, SPI0 at 0x000 and SPI1 at 0x200: SPICTL, SPIFLG, SPIST, TDBR, RDBR,
//! SPIBAUD, RDBRS.

use crate::board::SpiPins;

/// SPICTL bits (HWR Table 10-2, p10-10).
pub mod ctl {
    /// Transfer initiation mode (bits 1:0): 00 = RDBR read, 01 = TDBR write, 10 = DMA.
    pub const TIMOD: u16 = 3;
    /// Send zeros (vs the last word) when TDBR is empty.
    pub const SZ: u16 = 1 << 2;
    /// Get more data (overwrite) when RDBR is full.
    pub const GM: u16 = 1 << 3;
    /// Slave-select input enable for a master (mode-fault detection).
    pub const PSSE: u16 = 1 << 4;
    /// Enable MISO (slave output).
    pub const EMISO: u16 = 1 << 5;
    /// 16-bit words.
    pub const SIZE: u16 = 1 << 8;
    /// LSB first.
    pub const LSBF: u16 = 1 << 9;
    /// Clock phase.
    pub const CPHA: u16 = 1 << 10;
    /// Clock polarity (1 = SCK idles high).
    pub const CPOL: u16 = 1 << 11;
    /// Master.
    pub const MSTR: u16 = 1 << 12;
    /// Open-drain (wired-OR) outputs.
    pub const WOM: u16 = 1 << 13;
    /// SPI enable.
    pub const SPE: u16 = 1 << 14;
}

/// SPIST bits (HWR Table 10-6, p10-17).
pub mod st {
    /// Single-word transfer complete.
    pub const SPIF: u16 = 1 << 0;
    /// Mode fault.
    pub const MODF: u16 = 1 << 1;
    /// Transmission with TDBR empty.
    pub const TXE: u16 = 1 << 2;
    /// TDBR full.
    pub const TXS: u16 = 1 << 3;
    /// Receive with RDBR full.
    pub const RBSY: u16 = 1 << 4;
    /// RDBR full.
    pub const RXS: u16 = 1 << 5;
    /// Transmit collision.
    pub const TXCOL: u16 = 1 << 6;
    /// Write-1-to-clear bits.
    pub const W1C: u16 = MODF | TXE | RBSY | TXCOL;
}

/// HCLK edges from the last sampling edge to RXS (HWR p10-31 "typically a few HCLK
/// cycles").
// ASSUMPTION(HWR p10-31): "a few" = 2 HCLK.
pub const RXS_LATENCY: u8 = 2;

/// One SPI port.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct Spi {
    index: usize,
    ctl: u16,
    flg: u16,
    st: u16,
    tdbr: u16,
    rdbr: u16,
    baud: u16,
    /// Word being shifted out / in.
    tx: u16,
    rx: u16,
    /// Bits sampled in the current word.
    bit: u8,
    active: bool,
    prev_sck: bool,
    prev_ss: bool,
    miso: bool,
    rx_pending: Option<(u16, u8)>,
    rxs_seen: bool,
    // Master state.
    m_start: bool,
    m_timer: u16,
    m_step: u16,
    sck: bool,
    mosi: bool,
    spif_timer: u16,
    /// DMA direction while TIMOD = DMA: `Some(true)` = receive.
    pub(crate) dma_rx: Option<bool>,
    /// A register access or DMA transfer since the last tick.
    dirty: bool,
    /// Inputs at the last tick (packed, see [`Self::inputs`]).
    last_in: u8,
}

impl Spi {
    /// SPI port `index` (0 or 1) after reset.
    #[must_use]
    pub const fn new(index: usize) -> Self {
        Self {
            index,
            ctl: 0x0400,
            flg: 0xFF00,
            st: st::SPIF,
            tdbr: 0,
            rdbr: 0,
            baud: 0,
            tx: 0,
            rx: 0,
            bit: 0,
            active: false,
            prev_sck: false,
            prev_ss: true,
            miso: false,
            rx_pending: None,
            rxs_seen: false,
            m_start: false,
            m_timer: 0,
            m_step: 0,
            sck: false,
            mosi: false,
            spif_timer: 0,
            dma_rx: None,
            dirty: true,
            last_in: 0,
        }
    }

    const fn inputs(pins: SpiPins, ss: bool) -> u8 {
        pins.sck_in as u8 | (pins.mosi_in as u8) << 1 | (pins.miso_in as u8) << 2 | (ss as u8) << 3
    }

    /// Sets the DMA mode (`Some(rx)` while the port's channel is enabled).
    pub(crate) fn set_dma(&mut self, rx: Option<bool>) {
        if rx != self.dma_rx {
            self.dma_rx = rx;
            self.dirty = true;
        }
    }

    /// Whether [`Self::tick`] could change anything: `false` only for a disabled port
    /// or an enabled slave whose inputs are those of the last tick, with nothing
    /// accessed since and no received word, SPIF delay or RXS → interrupt delay in
    /// flight. A tick in that state is the identity.
    #[inline]
    #[must_use]
    pub fn needs_tick(&self, pins: SpiPins, ss: bool) -> bool {
        self.dirty
            || self.rx_pending.is_some()
            || self.spif_timer != 0
            || self.rxs_seen != (self.st & st::RXS != 0)
            || (self.enabled() && self.master())
            || Self::inputs(pins, ss) != self.last_in
    }

    /// Whether ticks with unchanged inputs would still change something: a received
    /// word, SPIF or the RXS → interrupt delay in flight.
    #[must_use]
    pub const fn settling(&self) -> bool {
        self.rx_pending.is_some()
            || self.spif_timer != 0
            || self.rxs_seen != (self.st & st::RXS != 0)
    }

    /// Whether a tick with the slave select high (`ss`) ignores SCK, MOSI and MISO
    /// apart from remembering SCK for the next tick (a disabled port or a slave).
    #[must_use]
    pub const fn deaf_while_deselected(&self) -> bool {
        !(self.enabled() && self.master())
    }

    /// For an enabled slave with clock phase 0 and nothing in flight (no access since
    /// the last tick, no received word or interrupt delay pending, no DMA): which of
    /// the upcoming SCK changes only shift a bit in
    /// or out, given the select stays low: the index in `levels` (SCK after each
    /// change) of the first change that does more, or the number of levels if none
    /// does. `None` in any other state.
    #[must_use]
    pub fn quiet_slave_edges(&self, levels: impl IntoIterator<Item = bool>) -> Option<u32> {
        if !self.enabled()
            || self.master()
            || self.ctl & ctl::CPHA != 0
            || self.dirty
            || self.rx_pending.is_some()
            || self.spif_timer != 0
            || self.rxs_seen != (self.st & st::RXS != 0)
            || self.dma_rx.is_some()
        {
            return None;
        }
        let cpol = self.ctl & ctl::CPOL != 0;
        let n = self.bits();
        let (mut bit, mut prev) = (self.bit, self.prev_sck);
        let mut safe = 0;
        for sck in levels {
            if sck == prev {
                safe += 1;
                continue;
            }
            prev = sck;
            if sck != cpol {
                // Leading: loads a word when idle, completes one on its last bit.
                if !self.active || bit + 1 >= n {
                    return Some(safe);
                }
                bit += 1;
            } else if !self.active && bit == n {
                return Some(safe);
            }
            safe += 1;
        }
        Some(safe)
    }

    /// SPICTL.
    #[must_use]
    pub const fn ctl(&self) -> u16 {
        self.ctl
    }

    /// SPIST.
    #[must_use]
    pub const fn status(&self) -> u16 {
        self.st
    }

    const fn bits(&self) -> u8 {
        if self.ctl & ctl::SIZE != 0 { 16 } else { 8 }
    }

    const fn enabled(&self) -> bool {
        self.ctl & ctl::SPE != 0
    }

    const fn master(&self) -> bool {
        self.ctl & ctl::MSTR != 0
    }

    const fn timod(&self) -> u16 {
        self.ctl & ctl::TIMOD
    }

    /// The PF pin that is this port's `SPISS` input (PF0 for SPI0, PF1 for SPI1, HWR
    /// Table 14-1).
    #[must_use]
    pub const fn ss_pf(&self) -> u8 {
        self.index as u8
    }

    /// Interrupt request level (HWR p10-7, TIMOD in Table 10-2).
    #[must_use]
    pub const fn irq(&self) -> bool {
        if self.st & st::MODF != 0 {
            return true;
        }
        if !self.enabled() {
            return false;
        }
        match self.timod() {
            // Interrupt one HCLK after RXS (HWR p10-32).
            0 => self.rxs_seen && self.st & st::RXS != 0,
            1 => self.st & st::TXS == 0,
            _ => false,
        }
    }

    /// Whether the slave select falling now could raise the interrupt request (a slave
    /// with clock phase 0 loads its transmit word on the select's falling edge, which
    /// with `TIMOD` = 1 empties `TDBR`). Its rising edge never does.
    #[must_use]
    pub const fn select_may_raise(&self) -> bool {
        !self.irq()
            && self.enabled()
            && !self.master()
            && self.ctl & ctl::CPHA == 0
            && self.timod() == 1
    }

    /// PF pins driven as slave selects in master mode: `(mask, levels)`.
    ///
    /// `FLSn` enables PF(2n) for SPI0 and PF(2n+1) for SPI1 (HWR Tables 10-4/10-5). With
    /// CPHA = 0 the hardware drives the enabled selects low for the transfer and high
    /// otherwise; with CPHA = 1 they follow `FLGn` (HWR p10-15).
    #[must_use]
    pub fn select_outputs(&self) -> (u16, u16) {
        if !(self.enabled() && self.master()) {
            return (0, 0);
        }
        let mut mask = 0;
        let mut level = 0;
        for n in 1..8u16 {
            if self.flg & (1 << n) == 0 {
                continue;
            }
            let pf = 2 * n + self.index as u16;
            mask |= 1 << pf;
            let high = if self.ctl & ctl::CPHA == 0 {
                !self.active
            } else {
                self.flg & (1 << (n + 8)) != 0
            };
            if high {
                level |= 1 << pf;
            }
        }
        (mask, level)
    }

    /// Reads a register (offset 0–6 within the port's block).
    pub fn read(&mut self, off: u16) -> u16 {
        self.dirty = true;
        match off {
            0 => self.ctl,
            1 => self.flg,
            2 => self.st,
            3 => self.tdbr,
            4 => {
                self.st &= !st::RXS;
                self.rxs_seen = false;
                if self.enabled() && self.master() && self.timod() == 0 {
                    self.m_start = true;
                }
                self.rdbr
            }
            5 => self.baud,
            6 => self.rdbr,
            _ => 0,
        }
    }

    /// Reads without side effects (for debuggers).
    #[must_use]
    pub const fn peek(&self, off: u16) -> u16 {
        match off {
            0 => self.ctl,
            1 => self.flg,
            2 => self.st,
            3 => self.tdbr,
            4 | 6 => self.rdbr,
            5 => self.baud,
            _ => 0,
        }
    }

    /// Writes a register.
    pub fn write(&mut self, off: u16, v: u16) {
        self.dirty = true;
        match off {
            0 => {
                let mut v = v;
                // HWR p10-17: MODF blocks re-enabling SPE/MSTR until it is cleared.
                if self.st & st::MODF != 0 {
                    v &= !(ctl::SPE | ctl::MSTR);
                }
                if v & ctl::SPE == 0 || (v ^ self.ctl) & ctl::MSTR != 0 {
                    self.active = false;
                    self.bit = 0;
                    self.m_start = false;
                }
                self.ctl = v;
            }
            1 => self.flg = v & 0xFEFE,
            2 => self.st &= !(v & st::W1C),
            3 => {
                self.tdbr = v;
                self.st |= st::TXS;
            }
            5 => self.baud = v,
            // RDBR, RDBRS are read-only.
            _ => {}
        }
    }

    /// Loads the shifter at the start of a word (HWR p10-27, SZ).
    fn load(&mut self) {
        if self.st & st::TXS != 0 {
            self.tx = self.tdbr;
            self.st &= !st::TXS;
        } else {
            self.st |= st::TXE;
            if self.ctl & ctl::SZ != 0 {
                self.tx = 0;
                // HWR p10-19: with SZ set TDBR may read back 0.
                self.tdbr = 0;
            }
        }
        self.rx = 0;
        self.bit = 0;
        self.active = true;
        self.st &= !st::SPIF;
    }

    const fn tx_bit(&self, i: u8) -> bool {
        let n = self.bits();
        let k = if self.ctl & ctl::LSBF != 0 {
            i
        } else {
            n - 1 - i
        };
        (self.tx >> k) & 1 != 0
    }

    const fn shift_in(&mut self, b: bool) {
        let i = self.bit;
        if self.ctl & ctl::LSBF != 0 {
            self.rx |= (b as u16) << i;
        } else {
            self.rx = (self.rx << 1) | b as u16;
        }
        self.bit += 1;
    }

    fn complete(&mut self, slave: bool) {
        self.active = false;
        self.rx_pending = Some((self.rx, RXS_LATENCY));
        // A slave sets SPIF with RXS (in `deliver`); a master half an SCK period after
        // the last edge (HWR p10-32).
        if !slave {
            self.spif_timer = self.baud;
        }
    }

    fn deliver(&mut self, v: u16) {
        if self.st & st::RXS != 0 {
            self.st |= st::RBSY;
            if self.ctl & ctl::GM != 0 {
                self.rdbr = v;
            }
        } else {
            self.rdbr = v;
            self.st |= st::RXS;
        }
        if !self.master() {
            self.st |= st::SPIF;
        }
    }

    /// Word-level slave transfer: as if an external master clocked `mosi` in through a
    /// whole word with SPISS low; returns the word shifted out on MISO. RXS, RBSY, TXS,
    /// TXE and SPIF update as for a bit-level transfer, without the RXS latency.
    pub fn slave_exchange(&mut self, mosi: u16) -> u16 {
        self.dirty = true;
        self.load();
        let out = self.tx;
        self.active = false;
        self.bit = self.bits();
        self.deliver(mosi);
        self.rxs_seen = true;
        out
    }

    /// Word-level slave operation: the slave select changes to `ss` (high = deselected).
    /// With clock phase 0 the falling select loads the shifter (as the bit-level
    /// [`Self::tick`] does); a rising select abandons a word in progress.
    pub fn slave_select(&mut self, ss: bool) {
        let fell = self.prev_ss && !ss;
        self.prev_ss = ss;
        if !self.enabled() || self.master() {
            return;
        }
        self.dirty = true;
        if ss {
            self.active = false;
            self.bit = 0;
        } else if fell && self.ctl & ctl::CPHA == 0 {
            self.load();
        }
    }

    /// Word-level slave operation: an external master clocks a whole word through while
    /// the port is selected. `mosi` holds the bits as they arrive on MOSI, the first in
    /// the most significant position of the word size. Returns the bits driven on MISO
    /// in the same order, or `None` if the port does not take part (disabled, a master,
    /// or deselected) or leaves MISO undriven.
    ///
    /// The receive side behaves as at the end of a bit-level word (RXS, RBSY, SPIF, the
    /// interrupt without the RXS latency). `sck_rest` is the level SCK returns to after
    /// the word: with clock phase 0, the select still low and that last edge a trailing
    /// one (`sck_rest` = CPOL), the next word is loaded right away, as on the trailing
    /// edge that follows a word (HWR p10-27).
    pub fn slave_word(&mut self, mosi: u16, sck_rest: bool) -> Option<u16> {
        if !self.enabled() || self.master() || self.prev_ss {
            return None;
        }
        self.dirty = true;
        if !self.active {
            self.load();
        }
        let out = if self.ctl & (ctl::LSBF | ctl::SIZE) == 0 {
            // Fast path: 8-bit MSB-first slave exchange (the Evolver's PIC<->DSP link).
            let out = self.tx & 0xFF;
            self.rx = mosi & 0xFF;
            out
        } else {
            let n = self.bits();
            let mut out = 0u16;
            for i in 0..n {
                out = (out << 1) | u16::from(self.tx_bit(i));
                self.shift_in((mosi >> (n - 1 - i)) & 1 != 0);
            }
            out
        };
        self.active = false;
        let rx = self.rx;
        self.deliver(rx);
        self.rxs_seen = true;
        if self.ctl & ctl::CPHA == 0 && sck_rest == (self.ctl & ctl::CPOL != 0) {
            self.load();
        }
        (self.ctl & ctl::EMISO != 0).then_some(out)
    }

    /// If this slave port will deterministically return a constant MISO byte (either
    /// disabled / MISO undriven -> `0xFF`, or 8-bit MSB-first `EMISO` with no queued
    /// `TXS` word so `load()` repeats `tx` or `0`), returns that byte; `None` otherwise.
    #[must_use]
    pub const fn slave_miso_const(&self) -> Option<u8> {
        if !self.enabled() || self.master() || (self.ctl & ctl::EMISO == 0) {
            Some(0xFF)
        } else if (self.ctl & (ctl::LSBF | ctl::SIZE)) == 0 && (self.st & st::TXS) == 0 {
            if self.ctl & ctl::SZ != 0 {
                if !self.active || self.tx == 0 {
                    Some(0x00)
                } else {
                    None
                }
            } else {
                Some((self.tx & 0xFF) as u8)
            }
        } else {
            None
        }
    }

    /// DMA: takes a received word (receive DMA).
    pub(crate) const fn dma_take(&mut self) -> Option<u16> {
        self.dirty = true;
        if self.st & st::RXS != 0 {
            self.st &= !st::RXS;
            self.rxs_seen = false;
            Some(self.rdbr)
        } else {
            None
        }
    }

    /// DMA: whether TDBR can take a word (transmit DMA).
    pub(crate) const fn dma_wants(&self) -> bool {
        self.enabled() && self.st & st::TXS == 0
    }

    /// DMA: writes TDBR.
    pub(crate) fn dma_put(&mut self, v: u16) {
        self.write(3, v);
    }

    /// Advances one HCLK edge. `ss` is the SPISS pin level (PF0/PF1).
    pub fn tick(&mut self, pins: &mut SpiPins, ss: bool) {
        self.dirty = false;
        self.last_in = Self::inputs(*pins, ss);
        // Received-word latency and the one-HCLK RXS → interrupt delay.
        self.rxs_seen = self.st & st::RXS != 0;
        if let Some((v, k)) = self.rx_pending {
            if k <= 1 {
                self.rx_pending = None;
                self.deliver(v);
            } else {
                self.rx_pending = Some((v, k - 1));
            }
        }
        if self.spif_timer > 0 {
            self.spif_timer -= 1;
            if self.spif_timer == 0 {
                self.st |= st::SPIF;
            }
        }
        if !self.enabled() {
            pins.miso_en = false;
            self.prev_sck = pins.sck_in;
            self.prev_ss = ss;
            return;
        }
        if self.master() {
            self.tick_master(pins, ss);
        } else {
            self.tick_slave(pins, ss);
        }
    }

    fn tick_slave(&mut self, pins: &mut SpiPins, ss: bool) {
        let sck = pins.sck_in;
        let cpol = self.ctl & ctl::CPOL != 0;
        let cpha = self.ctl & ctl::CPHA != 0;
        let fell = self.prev_ss && !ss;
        let edge = sck != self.prev_sck;
        self.prev_sck = sck;
        self.prev_ss = ss;
        if ss {
            self.active = false;
            self.bit = 0;
            pins.miso_en = false;
            return;
        }
        pins.miso_en = self.ctl & ctl::EMISO != 0;
        let n = self.bits();
        let leading = edge && sck != cpol;
        let trailing = edge && sck == cpol;
        if !cpha {
            // CPHA = 0: the select edge starts the word and presents bit 0.
            if fell {
                self.load();
                self.miso = self.tx_bit(0);
            }
            if leading {
                if !self.active {
                    self.load();
                }
                self.shift_in(pins.mosi_in);
                if self.bit == n {
                    self.complete(true);
                }
            } else if trailing {
                if self.active {
                    self.miso = self.tx_bit(self.bit);
                } else if self.bit == n {
                    // ASSUMPTION(HWR p10-27 step 5): back-to-back words with SPISS held
                    // low start on the trailing edge after the previous word.
                    self.load();
                    self.miso = self.tx_bit(0);
                }
            }
        } else if leading {
            if !self.active {
                self.load();
            }
            self.miso = self.tx_bit(self.bit);
        } else if trailing && self.active {
            self.shift_in(pins.mosi_in);
            if self.bit == n {
                self.complete(true);
            }
        }
        pins.miso_out = self.miso;
    }

    fn tick_master(&mut self, pins: &mut SpiPins, ss: bool) {
        let cpol = self.ctl & ctl::CPOL != 0;
        let cpha = self.ctl & ctl::CPHA != 0;
        // Mode fault: another master pulled our SPISS low (HWR p10-6, PSSE).
        if self.ctl & ctl::PSSE != 0 && !ss {
            self.st |= st::MODF;
            self.ctl &= !(ctl::MSTR | ctl::SPE);
            self.active = false;
            return;
        }
        if !self.active {
            self.sck = cpol;
            let start = match self.timod() {
                0 => std::mem::take(&mut self.m_start),
                1 => self.st & st::TXS != 0,
                _ => match self.dma_rx {
                    Some(true) => self.st & st::RXS == 0 && self.rx_pending.is_none(),
                    Some(false) => self.st & st::TXS != 0,
                    None => false,
                },
            };
            // SPIBAUD 0 or 1 disables the serial clock (HWR p10-9).
            if start && self.baud >= 2 {
                self.load();
                self.m_step = 0;
                self.m_timer = self.baud;
                if !cpha {
                    self.mosi = self.tx_bit(0);
                }
            }
        } else if self.m_timer > 1 {
            self.m_timer -= 1;
        } else {
            self.m_timer = self.baud;
            let n = u16::from(self.bits());
            let s = self.m_step;
            self.m_step += 1;
            let leading = s.is_multiple_of(2);
            self.sck = if leading { !cpol } else { cpol };
            let sample = leading != cpha;
            if sample {
                self.shift_in(pins.miso_in);
            } else {
                // CPHA = 0 drives the next bit after sampling; CPHA = 1 the current bit
                // before sampling: either way the index is the count sampled so far.
                if u16::from(self.bit) < n {
                    self.mosi = self.tx_bit(self.bit);
                }
            }
            if s + 1 == 2 * n {
                self.complete(false);
            }
        }
        pins.sck_out = self.sck;
        pins.mosi_out = self.mosi;
    }
}
