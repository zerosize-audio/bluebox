//! System interrupt controller: IPR0–3 route the 15 peripheral sources onto the 12
//! user interrupt levels `DSPIRQ0`–`DSPIRQ11` = IRPTL bits 4–15 (HWR ch. 6 "Interrupt
//! Priority Registers", Figures B-3..B-5).

/// Peripheral interrupt sources, numbered as their IPR fields (HWR Figure B-3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Source {
    /// Host port.
    Host = 0,
    /// SPORT0 receive.
    Sport0Rx = 1,
    /// SPORT0 transmit.
    Sport0Tx = 2,
    /// SPORT1 receive.
    Sport1Rx = 3,
    /// SPORT1 transmit.
    Sport1Tx = 4,
    /// SPORT2 receive or SPI0 (per `SYSCR.OPMODE`).
    Sport2RxSpi0 = 5,
    /// SPORT2 transmit or SPI1.
    Sport2TxSpi1 = 6,
    /// UART receive.
    UartRx = 7,
    /// UART transmit.
    UartTx = 8,
    /// Timer 0.
    Timer0 = 9,
    /// Timer 1.
    Timer1 = 10,
    /// Timer 2.
    Timer2 = 11,
    /// Programmable flag interrupt A.
    FlagA = 12,
    /// Programmable flag interrupt B.
    FlagB = 13,
    /// Memory DMA.
    MemDma = 14,
}

impl Source {
    /// All sources in IPR order.
    pub const ALL: [Self; 15] = [
        Self::Host,
        Self::Sport0Rx,
        Self::Sport0Tx,
        Self::Sport1Rx,
        Self::Sport1Tx,
        Self::Sport2RxSpi0,
        Self::Sport2TxSpi1,
        Self::UartRx,
        Self::UartTx,
        Self::Timer0,
        Self::Timer1,
        Self::Timer2,
        Self::FlagA,
        Self::FlagB,
        Self::MemDma,
    ];

    /// Bit of this source in a source mask.
    #[must_use]
    pub const fn bit(self) -> u16 {
        1 << self as u8
    }

    /// Short name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Host => "HOST",
            Self::Sport0Rx => "SP0RX",
            Self::Sport0Tx => "SP0TX",
            Self::Sport1Rx => "SP1RX",
            Self::Sport1Tx => "SP1TX",
            Self::Sport2RxSpi0 => "SP2RX/SPI0",
            Self::Sport2TxSpi1 => "SP2TX/SPI1",
            Self::UartRx => "UARTRX",
            Self::UartTx => "UARTTX",
            Self::Timer0 => "TMR0",
            Self::Timer1 => "TMR1",
            Self::Timer2 => "TMR2",
            Self::FlagA => "FLAGA",
            Self::FlagB => "FLAGB",
            Self::MemDma => "MDMA",
        }
    }
}

/// IPR reset values (HWR Figures B-3..B-5): source n at level n, sources 12–14 at 11.
pub const IPR_RESET: [u16; 4] = [0x3210, 0x7654, 0xBA98, 0x0BBB];

/// The interrupt controller state.
#[derive(Debug, Clone)]
pub struct Sic {
    ipr: [u16; 4],
    prev: u16,
    active: u16,
}

impl Default for Sic {
    fn default() -> Self {
        Self::new()
    }
}

impl Sic {
    /// After reset.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ipr: IPR_RESET,
            prev: 0,
            active: 0,
        }
    }

    /// The DSPIRQ level a source is routed to, or `None` if masked (field ≥ 12).
    #[must_use]
    pub const fn level(&self, s: Source) -> Option<u8> {
        let n = s as u8;
        let p = (self.ipr[(n / 4) as usize] >> ((n % 4) * 4)) as u8 & 0xF;
        if p < 12 { Some(p) } else { None }
    }

    /// IPR register values.
    #[must_use]
    pub const fn ipr(&self) -> [u16; 4] {
        self.ipr
    }

    /// Source request levels seen by the last [`Self::update`].
    #[must_use]
    pub const fn active(&self) -> u16 {
        self.active
    }

    /// Takes the source request levels for one HCLK and returns the IRPTL bits to latch.
    ///
    // ASSUMPTION(HWR ch. 6 "Interrupt Priority Registers"): a request is
    // latched on the rising edge of its source line; de-asserting a source never
    // withdraws an IRPTL bit (the core clears it on entry to the service routine).
    pub fn update(&mut self, active: u16) -> u16 {
        let rising = active & !self.prev;
        self.prev = active;
        self.active = active;
        self.lines(rising)
    }

    /// IRPTL bits (4–15) for a source mask.
    #[must_use]
    pub fn lines(&self, sources: u16) -> u16 {
        let mut rest = sources & ((1 << Source::ALL.len()) - 1);
        let mut acc = 0;
        while rest != 0 {
            let n = rest.trailing_zeros();
            rest &= rest - 1;
            let p = (self.ipr[(n / 4) as usize] >> ((n % 4) * 4)) & 0xF;
            if p < 12 {
                acc |= 1 << (p + 4);
            }
        }
        acc
    }

    /// Reads IPR0–3 (0x200–0x203) or INTRD0–11 (0x204–0x20F) of page 1.
    #[must_use]
    pub fn read(&self, addr: u16) -> u16 {
        match addr {
            0x200..=0x203 => self.ipr[usize::from(addr - 0x200)],
            0x204..=0x20F => {
                let lvl = (addr - 0x204) as u8;
                Source::ALL
                    .iter()
                    .filter(|&&s| self.active & s.bit() != 0 && self.level(s) == Some(lvl))
                    .fold(0, |acc, &s| acc | s.bit())
            }
            _ => 0,
        }
    }

    /// Writes IPR0–3; `INTRDx` are read-only.
    pub const fn write(&mut self, addr: u16, v: u16) {
        if let 0x200..=0x203 = addr {
            self.ipr[(addr - 0x200) as usize] = v;
        }
    }
}
