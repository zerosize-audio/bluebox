//! Clock generation: CLKIN → PLL → CCLK (core) and HCLK (peripherals), plus the system
//! control registers of IO page 0 (HWR ch. 14 "Managing DSP Clocks", Figures B-1/B-2).

/// PLLCTL bits (HWR Figure B-1).
pub mod pllctl {
    /// Divide CLKIN by 2 before the PLL.
    pub const DF: u16 = 1 << 0;
    /// PLL off.
    pub const PO: u16 = 1 << 1;
    /// CCLK and HCLK stopped.
    pub const STOPALL: u16 = 1 << 2;
    /// CCLK stopped.
    pub const STOPCK: u16 = 1 << 3;
    /// HCLK = CCLK / 2.
    pub const IOSEL: u16 = 1 << 4;
    /// PLL power-down.
    pub const PDWN: u16 = 1 << 5;
    /// CLKOUT = HCLK.
    pub const CKOUTEN: u16 = 1 << 6;
    /// CCLK = CLKIN / 2 in bypass.
    pub const DIV2: u16 = 1 << 7;
    /// PLL bypass.
    pub const BYPASS: u16 = 1 << 8;
    /// MSEL6–0 (bits 15:9).
    pub const MSEL_MASK: u16 = 0xFE00;
    /// Reset value with all strap pins low (HWR Table B-1).
    pub const RESET: u16 = IOSEL;
}

/// SYSCR / NXTSCR bits (HWR Figure B-2).
pub mod syscr {
    /// 1 = SPI0/1 enabled, SPORT2 disabled.
    pub const OPMODE: u16 = 1 << 0;
    /// BMODE1–0.
    pub const BMODE_MASK: u16 = 3 << 1;
    /// 1 = execute from internal memory at 0; vectors at 0.
    pub const RMODE: u16 = 1 << 4;
    /// 1 = PF15–8 enabled (8-bit external bus).
    pub const PFMODE: u16 = 1 << 5;
}

/// Pin straps sampled at hardware reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Straps {
    /// MSEL6–0 (multiplexed on PF6–0 during reset).
    pub msel: u8,
    /// DF pin.
    pub df: bool,
    /// BYPASS pin.
    pub bypass: bool,
    /// Boot mode `BMODE2:BMODE1:BMODE0` (BMODE2 is the OPMODE pin); 0b001 = EPROM boot.
    pub boot_mode: u8,
}

impl Default for Straps {
    /// EPROM boot, PLL bypassed (CCLK = CLKIN).
    fn default() -> Self {
        Self {
            msel: 1,
            df: false,
            bypass: true,
            boot_mode: 0b001,
        }
    }
}

impl Straps {
    /// SYSCR as latched from the boot-mode pins.
    // ASSUMPTION(hw_2191.md §3.1 [AMBIGUOUS]): the 3-bit boot code maps onto SYSCR as
    // BMODE2 → b0 (OPMODE), BMODE1:0 → b2:1.
    #[must_use]
    pub const fn syscr(self) -> u16 {
        let m = self.boot_mode as u16;
        ((m >> 2) & 1) | ((m & 3) << 1)
    }

    /// PLLCTL after hardware reset: the IOSEL reset value plus the latched straps.
    // ASSUMPTION(HWR p14-33 "Bits 15-9 (MSEL6-0) ... latched from the mode pins"): the
    // Table B-1 reset value 0x0010 is the value with every strap low; DF and BYPASS are
    // latched from their pins too.
    #[must_use]
    pub const fn pllctl(self) -> u16 {
        let mut v = pllctl::RESET | ((self.msel as u16 & 0x7F) << 9);
        if self.df {
            v |= pllctl::DF;
        }
        if self.bypass {
            v |= pllctl::BYPASS;
        }
        v
    }
}

/// The PLL and system control registers, and the HCLK divider.
#[derive(Debug, Clone)]
pub struct Clock {
    clkin_hz: f64,
    straps: Straps,
    pllctl: u16,
    lockcnt: u16,
    lock_left: u32,
    nxtscr: u16,
    syscr: u16,
    hclk_phase: bool,
    soft_reset: bool,
}

/// LOCKCNT value used after reset.
// ASSUMPTION(HWR p14-31 "requires approximately 500 clock cycles to stabilize"; Table
// B-1 lists LOCKCNT as "ni"): reset LOCKCNT = 512 CLKIN cycles.
pub const LOCKCNT_RESET: u16 = 0x200;

impl Clock {
    /// A clock tree after hardware reset.
    #[must_use]
    pub fn new(clkin_hz: f64, straps: Straps) -> Self {
        Self {
            clkin_hz,
            straps,
            pllctl: straps.pllctl(),
            lockcnt: LOCKCNT_RESET,
            lock_left: 0,
            nxtscr: 0,
            syscr: straps.syscr(),
            hclk_phase: false,
            soft_reset: false,
        }
    }

    /// Soft reset: SYSCR ← NXTSCR, PLL settings kept (HWR p14-15).
    // ASSUMPTION(HWR p14-15): a soft reset leaves PLLCTL/LOCKCNT alone (they set the
    // clock the reset itself runs on).
    pub fn soft_reset(&mut self) {
        self.syscr = self.nxtscr;
        self.soft_reset = false;
        self.hclk_phase = false;
    }

    /// CLKIN frequency.
    #[must_use]
    pub const fn clkin_hz(&self) -> f64 {
        self.clkin_hz
    }

    /// The reset straps.
    #[must_use]
    pub const fn straps(&self) -> Straps {
        self.straps
    }

    /// CCLK / CLKIN for the current PLLCTL (HWR Table 14-11 and its note 6).
    #[must_use]
    pub fn ratio(&self) -> f64 {
        let p = self.pllctl;
        if p & pllctl::BYPASS != 0 || self.lock_left > 0 {
            return if p & pllctl::DIV2 != 0 { 0.5 } else { 1.0 };
        }
        let msel = (p >> 9) & 0x1F;
        let mut r = if msel == 0 { 32.0 } else { f64::from(msel) };
        if p & pllctl::DF != 0 {
            r /= 2.0;
        }
        if p & (1 << 14) != 0 {
            r *= 2.0;
        }
        if p & (1 << 15) != 0 {
            r /= 2.0;
        }
        r
    }

    /// Core clock frequency.
    #[must_use]
    pub fn cclk_hz(&self) -> f64 {
        self.clkin_hz * self.ratio()
    }

    /// Core cycles per HCLK cycle (1 or 2, from IOSEL).
    #[must_use]
    pub const fn hclk_div(&self) -> u32 {
        if self.pllctl & pllctl::IOSEL != 0 {
            2
        } else {
            1
        }
    }

    /// Peripheral clock frequency.
    #[must_use]
    pub fn hclk_hz(&self) -> f64 {
        self.cclk_hz() / f64::from(self.hclk_div())
    }

    /// Whether the PLL is still locking (the chip runs at the bypass rate meanwhile).
    #[must_use]
    pub const fn locking(&self) -> bool {
        self.lock_left > 0
    }

    /// `SYSCR` (RMODE, OPMODE, BMODE, PFMODE).
    #[must_use]
    pub const fn syscr(&self) -> u16 {
        self.syscr
    }

    /// Sets SYSCR (used by the boot ROM model).
    pub const fn set_syscr(&mut self, v: u16) {
        self.syscr = v;
    }

    /// Whether SPI0/1 own the shared pins (`SYSCR.OPMODE`).
    #[must_use]
    pub const fn spi_mode(&self) -> bool {
        self.syscr & syscr::OPMODE != 0
    }

    /// Whether a SWRST request is pending.
    #[must_use]
    pub const fn soft_reset_pending(&self) -> bool {
        self.soft_reset
    }

    /// Takes a pending SWRST request.
    pub const fn take_soft_reset(&mut self) -> bool {
        std::mem::replace(&mut self.soft_reset, false)
    }

    /// Advances `n` core cycles at once, exactly as `n` calls of [`Self::tick`]; returns
    /// the number of HCLK edges among them.
    pub fn skip(&mut self, n: u64) -> u64 {
        self.lock_left = self
            .lock_left
            .saturating_sub(u32::try_from(n).unwrap_or(u32::MAX));
        if self.pllctl & pllctl::IOSEL == 0 {
            if n > 0 {
                self.hclk_phase = false;
            }
            return n;
        }
        // The k-th tick produces an edge when the phase it leaves is high.
        let edges = if self.hclk_phase {
            n / 2
        } else {
            n.div_ceil(2)
        };
        self.hclk_phase ^= n % 2 == 1;
        edges
    }

    /// Core cycles (ticks) from now up to and including the one producing the `k`-th next
    /// HCLK edge (`k` ≥ 1).
    #[must_use]
    pub const fn cycles_to_hclk(&self, k: u64) -> u64 {
        if self.pllctl & pllctl::IOSEL == 0 {
            k
        } else if self.hclk_phase {
            2 * k
        } else {
            2 * k - 1
        }
    }

    /// Advances one core cycle; returns `true` when an HCLK rising edge occurs in it.
    pub const fn tick(&mut self) -> bool {
        // ASSUMPTION(HWR p14-31): LOCKCNT counts CLKIN cycles; while locking the chip
        // runs at the bypass rate (CCLK = CLKIN), so one core cycle = one count.
        if self.lock_left > 0 {
            self.lock_left -= 1;
        }
        if self.pllctl & pllctl::IOSEL == 0 {
            self.hclk_phase = false;
            return true;
        }
        self.hclk_phase = !self.hclk_phase;
        self.hclk_phase
    }

    /// Reads a page-0 clock/system register (addresses 0x200–0x204).
    #[must_use]
    pub const fn read(&self, addr: u16) -> u16 {
        match addr {
            0x200 => self.pllctl,
            // ASSUMPTION(HWR p14-31 "poll the LOCKCNT register"): while the PLL locks,
            // LOCKCNT reads the remaining count; otherwise the programmed value.
            0x201 => {
                if self.lock_left > 0 {
                    self.lock_left as u16
                } else {
                    self.lockcnt
                }
            }
            0x203 => self.nxtscr,
            0x204 => self.syscr,
            _ => 0,
        }
    }

    /// Writes a page-0 clock/system register.
    pub fn write(&mut self, addr: u16, v: u16) {
        match addr {
            0x200 => {
                let old = self.pllctl;
                self.pllctl = v;
                let leaving_bypass = old & pllctl::BYPASS != 0 && v & pllctl::BYPASS == 0;
                let retuned = v & pllctl::BYPASS == 0
                    && (old ^ v) & (pllctl::MSEL_MASK | pllctl::DF | pllctl::PO) != 0;
                if leaving_bypass || retuned {
                    self.lock_left = u32::from(self.lockcnt & 0x3FF);
                }
                if (old ^ v) & pllctl::IOSEL != 0 {
                    self.hclk_phase = false;
                }
            }
            0x201 => self.lockcnt = v & 0x3FF,
            // HWR p14-15: writing ones to the SWR bits requests a software reset.
            0x202 => {
                if v & 7 == 7 {
                    self.soft_reset = true;
                }
            }
            0x203 => self.nxtscr = v & 0x3F,
            // ASSUMPTION(HWR Figure B-2): SYSCR is writable at run time (RMODE, OPMODE,
            // PFMODE); BMODE bits are pin-latched and read-only.
            0x204 => {
                self.syscr = (v & !syscr::BMODE_MASK & 0x3F) | (self.syscr & syscr::BMODE_MASK);
            }
            _ => {}
        }
    }
}
