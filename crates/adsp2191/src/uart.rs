//! UART (HWR ch. 11), register-level with character timing, and the host port
//! registers (HWR ch. 8, registers only).
//!
//! UART registers, IO page 5: THR/RBR/DLL (0x000), IER/DLH (0x001), IIR (0x002), LCR
//! (0x003), MCR (0x004), LSR (0x005), MSR (0x006), SCR (0x007). The divisor latch is
//! visible while LCR.DLAB is set. Bit time = 16 × divisor HCLK cycles (HWR p11-3).

/// LSR bits.
pub mod lsr {
    /// Receive data ready.
    pub const DR: u16 = 1 << 0;
    /// Overrun.
    pub const OE: u16 = 1 << 1;
    /// Parity error.
    pub const PE: u16 = 1 << 2;
    /// Framing error.
    pub const FE: u16 = 1 << 3;
    /// Break.
    pub const BI: u16 = 1 << 4;
    /// THR empty.
    pub const THRE: u16 = 1 << 5;
    /// Transmitter empty.
    pub const TEMT: u16 = 1 << 6;
}

/// The UART.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct Uart {
    rbr: u16,
    thr: Option<u16>,
    shifting: Option<(u16, u32)>,
    ier: u16,
    lcr: u16,
    mcr: u16,
    lsr: u16,
    scr: u16,
    dll: u16,
    dlh: u16,
    /// HCLK edges until the receiver frames the next character.
    rx_timer: u32,
    break_seen: bool,
    thre_irq_cleared: bool,
    /// Characters transmitted (for tests and logs).
    pub sent: Vec<u8>,
    /// UART DMA enabled on the RX / TX channel.
    pub(crate) dma_rx: bool,
    pub(crate) dma_tx: bool,
    /// A register access or DMA transfer since the last tick.
    dirty: bool,
}

impl Default for Uart {
    fn default() -> Self {
        Self::new()
    }
}

impl Uart {
    /// After reset (HWR Table B-1: IIR 0x01, LSR 0x60, everything else 0).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rbr: 0,
            thr: None,
            shifting: None,
            ier: 0,
            lcr: 0,
            mcr: 0,
            lsr: lsr::THRE | lsr::TEMT,
            scr: 0,
            dll: 0,
            dlh: 0,
            rx_timer: 0,
            break_seen: false,
            thre_irq_cleared: false,
            sent: Vec::new(),
            dma_rx: false,
            dma_tx: false,
            dirty: true,
        }
    }

    /// Sets the DMA mode of the RX / TX channel.
    pub(crate) const fn set_dma(&mut self, rx: bool, tx: bool) {
        if rx != self.dma_rx || tx != self.dma_tx {
            self.dma_rx = rx;
            self.dma_tx = tx;
            self.dirty = true;
        }
    }

    /// Whether [`Self::tick`] with this RXD level could change anything: `false` when
    /// nothing was accessed since the last tick, nothing is being transmitted and the
    /// receiver is idle (line high and no break timing) or has already reported the
    /// break of a line held low.
    #[inline]
    pub(crate) const fn needs_tick(&self, rxd: bool) -> bool {
        let rx_idle = self.mcr & 0x10 != 0
            || if rxd {
                !self.break_seen && self.rx_timer == 0
            } else {
                self.break_seen
            };
        self.dirty || self.thr.is_some() || self.shifting.is_some() || !rx_idle
    }

    /// HCLK edges from now until the first whose [`Self::tick`] is more than a count
    /// of a low receive line (1 = the next edge, `u64::MAX` = never), with `rxd` held.
    pub(crate) const fn quiet_edges(&self, rxd: bool) -> u64 {
        if self.dirty || self.thr.is_some() || self.shifting.is_some() {
            1
        } else if self.mcr & 0x10 != 0 || (rxd && !self.break_seen && self.rx_timer == 0) {
            u64::MAX
        } else if rxd {
            1
        } else if self.break_seen {
            u64::MAX
        } else {
            let left = self.char_time().saturating_sub(self.rx_timer) as u64;
            if left > 1 { left } else { 1 }
        }
    }

    /// Applies `edges` HCLK edges that are only counts (fewer than
    /// [`Self::quiet_edges`]).
    pub(crate) fn advance(&mut self, rxd: bool, edges: u64) {
        if self.mcr & 0x10 == 0 && !rxd && !self.break_seen {
            self.rx_timer += u32::try_from(edges).unwrap_or(u32::MAX);
        }
    }

    const fn dlab(&self) -> bool {
        self.lcr & 0x80 != 0
    }

    /// DLH:DLL, where 0 means 65536 (HWR p11-4).
    const fn divisor(&self) -> u32 {
        match (self.dlh as u32) << 8 | self.dll as u32 {
            0 => 0x1_0000,
            d => d,
        }
    }

    /// HCLK edges per character (start + data + parity + stop bits).
    const fn char_time(&self) -> u32 {
        let bits = 1
            + 5
            + (self.lcr & 3) as u32
            + ((self.lcr >> 3) & 1) as u32
            + 1
            + ((self.lcr >> 2) & 1) as u32;
        16 * self.divisor() * bits
    }

    /// IIR value: NINT (bit 0) and STATUS (bits 2:1), highest priority first (HWR Table
    /// B-12).
    #[must_use]
    pub const fn iir(&self) -> u16 {
        if self.ier & 4 != 0 && self.lsr & (lsr::OE | lsr::PE | lsr::FE | lsr::BI) != 0 {
            3 << 1
        } else if self.ier & 1 != 0 && self.lsr & lsr::DR != 0 {
            2 << 1
        } else if self.ier & 2 != 0 && self.lsr & lsr::THRE != 0 && !self.thre_irq_cleared {
            1 << 1
        } else {
            1
        }
    }

    /// RX interrupt request (data ready or line status).
    #[must_use]
    pub const fn rx_irq(&self) -> bool {
        !self.dma_rx && matches!(self.iir() >> 1, 2 | 3) && self.iir() & 1 == 0
    }

    /// TX interrupt request (THR empty).
    #[must_use]
    pub const fn tx_irq(&self) -> bool {
        !self.dma_tx && self.iir() == 2
    }

    /// Reads a register (0x000–0x007).
    pub fn read(&mut self, addr: u16) -> u16 {
        self.dirty = true;
        match addr {
            0 if self.dlab() => self.dll,
            0 => {
                self.lsr &= !lsr::DR;
                self.rbr
            }
            1 if self.dlab() => self.dlh,
            2 => {
                let v = self.iir();
                if v == 2 {
                    // HWR Table B-12: reading IIR clears a THR-empty interrupt.
                    self.thre_irq_cleared = true;
                }
                v
            }
            5 => {
                let v = self.lsr;
                self.lsr &= !(lsr::OE | lsr::PE | lsr::FE | lsr::BI);
                v
            }
            _ => self.peek(addr),
        }
    }

    /// Reads without side effects.
    #[must_use]
    pub const fn peek(&self, addr: u16) -> u16 {
        match addr {
            0 if self.dlab() => self.dll,
            0 => self.rbr,
            1 if self.dlab() => self.dlh,
            1 => self.ier,
            2 => self.iir(),
            3 => self.lcr,
            4 => self.mcr,
            5 => self.lsr,
            7 => self.scr,
            // ASSUMPTION(HWR p. B-78): no modem inputs are wired; MSR (6) reads 0.
            _ => 0,
        }
    }

    /// Writes a register.
    pub fn write(&mut self, addr: u16, v: u16) {
        self.dirty = true;
        let v = v & 0xFF;
        match addr {
            0 if self.dlab() => self.dll = v,
            0 => {
                self.thr = Some(v);
                self.lsr &= !(lsr::THRE | lsr::TEMT);
                self.thre_irq_cleared = false;
            }
            1 if self.dlab() => self.dlh = v,
            1 => {
                self.ier = v & 7;
                self.thre_irq_cleared = false;
            }
            3 => self.lcr = v,
            4 => self.mcr = v & 0x1F,
            7 => self.scr = v,
            _ => {}
        }
    }

    pub(crate) const fn dma_take(&mut self) -> Option<u16> {
        self.dirty = true;
        if self.lsr & lsr::DR != 0 {
            self.lsr &= !lsr::DR;
            Some(self.rbr)
        } else {
            None
        }
    }

    pub(crate) const fn dma_wants(&self) -> bool {
        self.thr.is_none()
    }

    pub(crate) fn dma_put(&mut self, v: u16) {
        let dlab = self.lcr & 0x80;
        self.lcr &= !0x80;
        self.write(0, v);
        self.lcr |= dlab;
    }

    fn receive(&mut self, v: u16, frame_err: bool, brk: bool) {
        if self.lsr & lsr::DR != 0 {
            self.lsr |= lsr::OE;
        }
        self.rbr = v;
        self.lsr |= lsr::DR;
        if frame_err {
            self.lsr |= lsr::FE;
        }
        if brk {
            self.lsr |= lsr::BI;
        }
    }

    /// Advances one HCLK edge. `rxd` is the RXD pin.
    ///
    // ASSUMPTION(HWR ch. 11): TXD is not modelled bit by bit; characters are timed and
    // appended to `sent`, and the pin stays at its idle (high) level.
    pub fn tick(&mut self, rxd: bool) {
        self.dirty = false;
        let ct = self.char_time();
        let loopback = self.mcr & 0x10 != 0;
        // Transmitter: THR → shift register → line.
        if self.shifting.is_none()
            && let Some(c) = self.thr.take()
        {
            self.shifting = Some((c, ct.max(1)));
            self.lsr |= lsr::THRE;
        }
        if let Some((c, left)) = self.shifting {
            if left <= 1 {
                self.shifting = None;
                self.sent.push(c as u8);
                if loopback {
                    self.receive(c, false, false);
                }
                if self.thr.is_none() {
                    self.lsr |= lsr::TEMT;
                }
            } else {
                self.shifting = Some((c, left - 1));
            }
        }
        // Receiver: a line held low frames as a break once, until it goes high again
        // (HWR p11-2 "Break interrupt (RXD held low)").
        if !loopback {
            if rxd {
                self.break_seen = false;
                self.rx_timer = 0;
            } else if !self.break_seen {
                self.rx_timer += 1;
                if self.rx_timer >= ct {
                    self.break_seen = true;
                    self.receive(0, true, true);
                }
            }
        }
    }
}

/// Host port registers (page 7), storage only: HPCR, HPPR, HPDER and the semaphores
/// HPSMPHA–D. No host is ever attached.
#[derive(Debug, Clone, Default)]
pub struct HostPort {
    regs: [u16; 3],
    sem: [u16; 4],
}

impl HostPort {
    /// After reset: all zero.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads 0x001–0x003, 0x0FC–0x0FF.
    #[must_use]
    pub const fn read(&self, addr: u16) -> u16 {
        match addr {
            0x001..=0x003 => self.regs[(addr - 1) as usize],
            0x0FC..=0x0FF => self.sem[(addr - 0xFC) as usize],
            _ => 0,
        }
    }

    /// Writes 0x001–0x003, 0x0FC–0x0FF.
    pub const fn write(&mut self, addr: u16, v: u16) {
        match addr {
            0x001..=0x003 => self.regs[(addr - 1) as usize] = v,
            0x0FC..=0x0FF => self.sem[(addr - 0xFC) as usize] = v,
            _ => {}
        }
    }
}
