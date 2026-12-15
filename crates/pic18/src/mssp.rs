//! MSSP in SPI master mode, with SCK/SDO edges at exact Fosc times.
//!
//! A transfer started by an SSPBUF write in instruction cycle `c` begins at
//! `ts = 4(c + 1)`. With half period `h` (2, 8 or 32 Fosc, or the TMR2 match period) the
//! transfer is divided into 16 half periods; half-period boundary `s` (0..=16) is at
//! `ts + s·h`:
//!
//! * SDO shows bit `7 − s/2` from boundary `s` (even `s < 16`);
//! * SCK toggles at boundaries `0..=15` when `CKE = 0` (data changes on the idle→active
//!   edge) and `1..=16` when `CKE = 1` (data valid before the first edge);
//! * SDI is sampled at odd boundaries (`SMP = 0`, middle of the data-output time) or at
//!   even boundaries `2..=16` (`SMP = 1`, end of the data-output time);
//! * at boundary 16 the byte lands in SSPBUF and BF and SSPIF are set.

use crate::board::{Board, Port, SpiTransfer};
use crate::chip::{Ev, Pic18};
use crate::sfr::*;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mssp {
    pub buf: u8,
    /// A master transfer is in progress.
    pub busy: bool,
    pub tx: u8,
    pub rx: u8,
    pub step: u8,
    pub t_start: u64,
    pub half: u64,
    /// SCK output level.
    pub sck: bool,
    /// SDO output level.
    pub sdo: bool,
}

impl<B: Board> Pic18<B> {
    /// SSPEN set and SSPM selects an SPI master mode.
    pub(crate) fn spi_master(&self) -> bool {
        let con = self.ram[SSPCON1 as usize];
        con & SSPCON1_SSPEN != 0 && con & 0x0F <= 3
    }

    /// SSPEN set and SSPM selects an SPI mode (master or slave).
    pub(crate) fn spi_enabled(&self) -> bool {
        let con = self.ram[SSPCON1 as usize];
        con & SSPCON1_SSPEN != 0 && con & 0x0F <= 5
    }

    fn spi_half_period(&self) -> u64 {
        match self.ram[SSPCON1 as usize] & 0x0F {
            0 => 2,
            1 => 8,
            2 => 32,
            // ASSUMPTION(ref): SCK = TMR2 output / 2, i.e. one half period per TMR2 match;
            // the phase relative to TMR2 is ignored.
            _ => self.tmr2_period(),
        }
    }

    pub(crate) fn read_sspbuf(&mut self) -> u8 {
        self.ram[SSPSTAT as usize] &= !SSPSTAT_BF;
        self.mssp.buf
    }

    pub(crate) fn write_sspbuf(&mut self, v: u8) {
        if self.mssp.busy {
            self.ram[SSPCON1 as usize] |= SSPCON1_WCOL;
            return;
        }
        self.mssp.buf = v;
        if !self.spi_master() {
            // ASSUMPTION(ref): slave SPI and I²C are register-only.
            return;
        }
        let ts = self.ctx_t + 4;
        self.mssp.busy = true;
        self.mssp.tx = v;
        self.mssp.rx = 0;
        self.mssp.step = 0;
        self.mssp.t_start = ts;
        self.mssp.half = self.spi_half_period();
        if self.board.spi_byte_mode() {
            // One event at the end of the byte.
            self.mssp.step = 16;
            self.schedule(Ev::Spi, ts + 16 * self.mssp.half);
        } else {
            self.schedule(Ev::Spi, ts);
        }
    }

    pub(crate) fn write_sspcon1(&mut self, v: u8) {
        let was = self.spi_enabled();
        self.ram[SSPCON1 as usize] = v;
        if !self.spi_master() && self.mssp.busy {
            self.mssp.busy = false;
            self.cancel(Ev::Spi);
        }
        if self.spi_enabled() && !was {
            // ASSUMPTION(ref): SDO starts low when the module is enabled.
            self.mssp.sdo = false;
        }
        self.mssp.sck = v & SSPCON1_CKP != 0;
        self.update_port(Port::C);
    }

    pub(crate) fn spi_event(&mut self, t: u64) {
        if !self.mssp.busy {
            return;
        }
        self.ctx_t = t;
        let s = self.mssp.step;
        let stat = self.ram[SSPSTAT as usize];
        let cke = stat & SSPSTAT_CKE != 0;
        let smp = stat & SSPSTAT_SMP != 0;
        if self.board.spi_byte_mode() {
            return self.spi_byte_end(t, cke, smp);
        }
        let sample = if smp {
            s >= 2 && s.is_multiple_of(2)
        } else {
            s % 2 == 1
        };
        if sample {
            let tb = self.board_time(t);
            let sdi = self.board.read_port(Port::C, tb) & 0x10 != 0;
            self.mssp.rx = self.mssp.rx << 1 | u8::from(sdi);
        }
        let toggles = if cke { (1..=16).contains(&s) } else { s < 16 };
        if toggles {
            self.mssp.sck = !self.mssp.sck;
        }
        if s < 16 && s.is_multiple_of(2) {
            self.mssp.sdo = self.mssp.tx >> (7 - s / 2) & 1 != 0;
        }
        self.update_port(Port::C);
        if s == 16 {
            self.mssp.busy = false;
            self.mssp.buf = self.mssp.rx;
            self.ram[SSPSTAT as usize] |= SSPSTAT_BF;
            self.set_flag(PIR1, PIR1_SSPIF);
            let xfer = SpiTransfer {
                t_start: self.mssp.t_start,
                t_end: t,
                mosi: self.mssp.tx,
                miso: self.mssp.rx,
                half_period: self.mssp.half,
                ckp: self.ram[SSPCON1 as usize] & SSPCON1_CKP != 0,
                cke,
                smp,
            };
            self.board.spi_transfer(&xfer);
            self.refresh_board_event();
        } else {
            self.mssp.step = s + 1;
            self.schedule(Ev::Spi, t + self.mssp.half);
        }
    }

    /// The end of a byte-level transfer: the board exchanges the whole byte, SCK and
    /// SDO take their levels after the 16 half periods.
    fn spi_byte_end(&mut self, t: u64, cke: bool, smp: bool) {
        let mut xfer = SpiTransfer {
            t_start: self.mssp.t_start,
            t_end: t,
            mosi: self.mssp.tx,
            miso: 0,
            half_period: self.mssp.half,
            ckp: self.ram[SSPCON1 as usize] & SSPCON1_CKP != 0,
            cke,
            smp,
        };
        let (rx, need_refresh) = self.board.spi_byte_refresh(&xfer);
        xfer.miso = rx;
        // SCK toggles 16 times; SDO ends on bit 0.
        let new_sdo = self.mssp.tx & 1 != 0;
        if new_sdo != self.mssp.sdo {
            self.mssp.sdo = new_sdo;
            self.update_port(Port::C);
        }
        self.mssp.busy = false;
        self.mssp.rx = rx;
        self.mssp.buf = rx;
        self.ram[SSPSTAT as usize] |= SSPSTAT_BF;
        self.set_flag(PIR1, PIR1_SSPIF);
        self.board.spi_transfer(&xfer);
        if need_refresh {
            self.refresh_board_event();
        }
    }
}
