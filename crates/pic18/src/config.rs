//! Configuration words (DS39564C §19.1, Table 19-1) and emulator timing parameters.

/// Oscillator mode (`CONFIG1H.FOSC2:0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Oscillator {
    /// `000` LP crystal.
    Lp,
    /// `001` XT crystal.
    Xt,
    /// `010` HS crystal.
    Hs,
    /// `011` RC oscillator.
    Rc,
    /// `100` external clock, OSC2 = Fosc/4.
    Ec,
    /// `101` external clock, OSC2 = RA6.
    EcIo,
    /// `110` HS crystal with the 4× PLL.
    HsPll,
    /// `111` RC oscillator, OSC2 = RA6.
    RcIo,
}

impl Oscillator {
    const fn from_bits(bits: u8) -> Self {
        match bits & 7 {
            0 => Self::Lp,
            1 => Self::Xt,
            2 => Self::Hs,
            3 => Self::Rc,
            4 => Self::Ec,
            5 => Self::EcIo,
            6 => Self::HsPll,
            _ => Self::RcIo,
        }
    }

    const fn bits(self) -> u8 {
        match self {
            Self::Lp => 0,
            Self::Xt => 1,
            Self::Hs => 2,
            Self::Rc => 3,
            Self::Ec => 4,
            Self::EcIo => 5,
            Self::HsPll => 6,
            Self::RcIo => 7,
        }
    }

    /// RA6 is a port pin only in the ECIO and RCIO modes.
    #[must_use]
    pub const fn ra6_is_io(self) -> bool {
        matches!(self, Self::EcIo | Self::RcIo)
    }
}

/// The 14 configuration bytes at program address `0x300000..=0x30000D`.
///
/// The byte layout is the data sheet's; unimplemented bits read 0. [`ConfigWords::default`]
/// is what the original firmware needs (its HEX file carries no configuration):
/// HS-PLL, WDT disabled (software-controllable through `WDTCON.SWDTEN`), postscale 1:128,
/// STVREN on, everything else unprogrammed.
///
/// # Examples
///
/// ```
/// use pic18::{ConfigWords, Oscillator};
///
/// let cfg = ConfigWords::default();
/// assert_eq!(cfg.oscillator(), Oscillator::HsPll);
/// assert!(!cfg.wdt_enabled());
/// assert!(cfg.stvren());
/// let cfg = cfg.with_wdt(true, 4);
/// assert!(cfg.wdt_enabled());
/// assert_eq!(cfg.wdt_postscale(), 4);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigWords {
    /// Raw bytes, index = address − `0x300000`.
    pub bytes: [u8; 14],
}

/// Implemented bits of each configuration byte (Table 19-1).
pub(crate) const CONFIG_MASK: [u8; 14] = [
    0x00, 0x27, 0x0F, 0x0F, 0x00, 0x01, 0x85, 0x00, 0x0F, 0xC0, 0x0F, 0xE0, 0x0F, 0x40,
];

/// Unprogrammed (erased) value of each configuration byte.
pub const CONFIG_ERASED: [u8; 14] = CONFIG_MASK;

impl Default for ConfigWords {
    fn default() -> Self {
        Self::erased()
            .with_oscillator(Oscillator::HsPll)
            .with_wdt(false, 128)
            .with_stvren(true)
    }
}

impl ConfigWords {
    /// All configuration bits unprogrammed (RC oscillator, WDT on, STVREN on, LVP on).
    #[must_use]
    pub const fn erased() -> Self {
        Self {
            bytes: CONFIG_ERASED,
        }
    }

    /// Selects the oscillator mode.
    #[must_use]
    pub const fn with_oscillator(mut self, osc: Oscillator) -> Self {
        self.bytes[1] = (self.bytes[1] & !7) | osc.bits();
        self
    }

    /// Sets `WDTEN` and the postscaler (rounded down to a power of two in 1..=128).
    #[must_use]
    pub const fn with_wdt(mut self, enabled: bool, postscale: u8) -> Self {
        let ps = if postscale == 0 {
            0
        } else {
            7 - postscale.leading_zeros() as u8
        };
        let ps = if ps > 7 { 7 } else { ps };
        self.bytes[3] = (ps << 1) | enabled as u8;
        self
    }

    /// Sets `STVREN` (stack full/underflow reset).
    #[must_use]
    pub const fn with_stvren(mut self, on: bool) -> Self {
        self.bytes[6] = (self.bytes[6] & !1) | on as u8;
        self
    }

    /// Oscillator mode.
    #[must_use]
    pub const fn oscillator(&self) -> Oscillator {
        Oscillator::from_bits(self.bytes[1])
    }

    /// `WDTEN`: the WDT is forced on.
    #[must_use]
    pub const fn wdt_enabled(&self) -> bool {
        self.bytes[3] & 1 != 0
    }

    /// WDT postscale ratio (1..=128).
    #[must_use]
    pub const fn wdt_postscale(&self) -> u8 {
        1 << ((self.bytes[3] >> 1) & 7)
    }

    /// `STVREN`.
    #[must_use]
    pub const fn stvren(&self) -> bool {
        self.bytes[6] & 1 != 0
    }

    /// `BOREN`.
    #[must_use]
    pub const fn boren(&self) -> bool {
        self.bytes[2] & 2 != 0
    }
}

/// Emulator timing parameters. All durations are in oscillator (Fosc) cycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timing {
    /// Oscillator frequency in Hz (40 MHz = 10 MHz crystal × 4 PLL).
    pub fosc_hz: u64,
    /// Nominal WDT period before the postscaler (TWDT typ 18 ms, parameter 31).
    pub wdt_period: u64,
    /// Data EEPROM erase/write time (TDEW typ 4 ms, D122).
    pub eeprom_write: u64,
    /// Flash row erase / 8-byte write / config write stall (TIW typ 2 ms, D133A).
    pub flash_write: u64,
    /// Oscillator restart time after a SLEEP wake-up.
    pub wake_delay: u64,
    /// A/D conversion time when the A/D clock is the internal RC (12 × TAD, TAD ≈ 4 µs).
    pub adc_rc_conversion: u64,
}

impl Timing {
    /// Timing for a given oscillator frequency with the data sheet's typical values.
    #[must_use]
    pub const fn typical(fosc_hz: u64) -> Self {
        Self {
            fosc_hz,
            wdt_period: fosc_hz * 18 / 1000,
            eeprom_write: fosc_hz * 4 / 1000,
            flash_write: fosc_hz * 2 / 1000,
            // ASSUMPTION(ref): wake from SLEEP costs the 1024-Tosc OST of the 10 MHz
            // crystal (= 4096 Fosc at 40 MHz); PLL re-lock time is not specified for wake.
            wake_delay: 4096,
            adc_rc_conversion: fosc_hz * 48 / 1_000_000,
        }
    }
}

impl Default for Timing {
    fn default() -> Self {
        Self::typical(40_000_000)
    }
}
