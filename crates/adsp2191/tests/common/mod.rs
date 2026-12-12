//! A bare peripheral rig: the I/O register file and a board, ticked one HCLK at a time.

#![allow(dead_code)]

use adsp2191::clock::Straps;
use adsp2191::{Board, Peripherals, Pins};

pub struct Rig<B: Board> {
    pub p: Peripherals,
    pub b: B,
    pub hclk: u64,
}

impl<B: Board> Rig<B> {
    pub fn new(b: B) -> Self {
        Self {
            p: Peripherals::new(16e6, Straps::default()),
            b,
            hclk: 0,
        }
    }

    /// One HCLK edge; returns the IRPTL bits raised. Event timestamps are HCLK numbers.
    pub fn tick(&mut self) -> u16 {
        self.hclk += 1;
        self.p.tick_hclk(&mut self.b, self.hclk)
    }

    pub fn wr(&mut self, page: u8, addr: u16, v: u16) {
        self.p.io_write(page, addr, v, self.hclk);
    }

    pub fn rd(&mut self, page: u8, addr: u16) -> u16 {
        self.p.io_read(page, addr, self.hclk)
    }
}

/// A board whose input pins are set directly by the test.
#[derive(Debug, Default)]
pub struct Inputs {
    pub pf: u16,
    pub tmr: [bool; 3],
    pub rxd: bool,
}

impl Board for Inputs {
    fn hclk(&mut self, pins: &mut Pins) {
        pins.pf_in = self.pf;
        pins.tmr_in = self.tmr;
        pins.rxd = self.rxd;
    }
}

/// IRPTL bit of a source at its reset IPR level.
pub const fn irq_bit(source: adsp2191::Source) -> u16 {
    let n = source as u16;
    let level = if n < 12 { n } else { 11 };
    1 << (level + 4)
}
