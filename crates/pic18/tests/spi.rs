//! MSSP SPI master: SCK/SDO edge times, SDI sampling, BF/SSPIF/WCOL.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::with_board;
use pic18::sfr::*;
use pic18::{Board, Pic18, PinEvent, Port, SpiTransfer};

/// Records SCK/SDO levels after time 0 and every completed transfer; SDI reads `sdi`.
struct Slave {
    sdi: bool,
    sdo: Vec<(u64, bool)>,
    sck: Vec<(u64, bool)>,
    xfers: Vec<SpiTransfer>,
}

impl Slave {
    fn new(sdi: bool) -> Self {
        Self {
            sdi,
            sdo: Vec::new(),
            sck: Vec::new(),
            xfers: Vec::new(),
        }
    }
}

impl Board for Slave {
    fn read_port(&mut self, port: Port, _t: u64) -> u8 {
        if port == Port::C && !self.sdi {
            0xEF
        } else {
            0xFF
        }
    }

    fn pin_event(&mut self, ev: &PinEvent) {
        if ev.port != Port::C || ev.t == 0 {
            return;
        }
        if ev.changed & 0x08 != 0 {
            self.sck.push((ev.t, ev.level & 0x08 != 0));
        }
        if ev.changed & 0x20 != 0 {
            self.sdo.push((ev.t, ev.level & 0x20 != 0));
        }
    }

    fn spi_transfer(&mut self, xfer: &SpiTransfer) {
        self.xfers.push(*xfer);
    }
}

fn master(sspcon1: u8, sspstat: u8, sdi: bool) -> Pic18<Slave> {
    let mut pic = with_board(Slave::new(sdi), &[]);
    pic.write_data(TRISC, 0x90);
    pic.write_data(SSPSTAT, sspstat);
    pic.write_data(SSPCON1, sspcon1);
    pic
}

/// A slave whose SDO (our SDI) presents bit `i` during half periods `2i` and `2i+1`.
struct TimedSlave {
    reply: u8,
    ts: u64,
    half: u64,
}

impl Board for TimedSlave {
    fn read_port(&mut self, port: Port, t: u64) -> u8 {
        if port != Port::C || t < self.ts {
            return 0xFF;
        }
        let i = ((t - self.ts) / (2 * self.half)).min(7);
        if self.reply << i & 0x80 != 0 {
            0xFF
        } else {
            0xEF
        }
    }
}

#[test]
fn fosc4_cke0_edges_and_sampling() {
    let mut pic = master(SSPCON1_SSPEN, 0, true);
    pic.run_until(400);
    pic.write_data(SSPBUF, 0xA5); // cycle 100 → ts = 404
    let ts = 404;
    pic.run_until(ts + 40);
    let b = pic.board();
    // CKE = 0, CKP = 0: 16 edges every 2 Fosc starting at ts; rising first.
    let expect: Vec<(u64, bool)> = (0..16).map(|k| (ts + 2 * k, k % 2 == 0)).collect();
    assert_eq!(b.sck, expect);
    // SDO changes at bit boundaries ts + 4i where the bit differs (0xA5 = 1010 0101).
    let sdo: Vec<(u64, bool)> = b.sdo.iter().copied().filter(|&(t, _)| t >= ts).collect();
    assert_eq!(sdo[0], (ts, true));
    assert_eq!(sdo.len(), 7);
    assert_eq!(b.xfers.len(), 1);
    assert_eq!(
        (b.xfers[0].t_start, b.xfers[0].t_end, b.xfers[0].mosi),
        (ts, ts + 32, 0xA5)
    );
    // BF and SSPIF at ts + 32.
    assert_ne!(pic.peek_data(SSPSTAT) & SSPSTAT_BF, 0);
    assert_ne!(pic.peek_data(PIR1) & PIR1_SSPIF, 0);
    assert_eq!(pic.read_data(SSPBUF), 0xFF);
    assert_eq!(pic.peek_data(SSPSTAT) & SSPSTAT_BF, 0);
}

#[test]
fn completion_time_is_exact() {
    let mut pic = master(SSPCON1_SSPEN, 0, false);
    pic.write_data(SSPBUF, 0x00); // cycle 0 → ts = 4, done at 36
    pic.run_until(32);
    assert_eq!(pic.peek_data(PIR1) & PIR1_SSPIF, 0);
    pic.run_until(36);
    assert_ne!(pic.peek_data(PIR1) & PIR1_SSPIF, 0);
}

#[test]
fn sdi_sampled_mid_bit_and_at_end() {
    for (smp, reply) in [(0, 0xC3), (SSPSTAT_SMP, 0x5A)] {
        let mut pic = with_board(
            TimedSlave {
                reply,
                ts: 4,
                half: 8,
            },
            &[],
        );
        pic.write_data(TRISC, 0x90);
        pic.write_data(SSPSTAT, smp);
        pic.write_data(SSPCON1, SSPCON1_SSPEN | 1); // Fosc/16
        pic.write_data(SSPBUF, 0x00);
        pic.run_until(4 + 16 * 8 + 4);
        let got = pic.read_data(SSPBUF);
        if smp == 0 {
            assert_eq!(got, reply);
        } else {
            // Sampling at the end of each output time sees the next bit.
            assert_eq!(got, reply << 1 | (reply & 1));
        }
    }
}

#[test]
fn cke1_ckp1_fosc16() {
    let mut pic = master(SSPCON1_SSPEN | SSPCON1_CKP | 1, SSPSTAT_CKE, false);
    assert_ne!(pic.peek_data(PORTC) & 0x08, 0, "CKP = 1 idles high");
    pic.write_data(SSPBUF, 0x80); // ts = 4, h = 8
    pic.run_until(200);
    let b = pic.board();
    let edges: Vec<(u64, bool)> = b.sck.clone();
    // First edge one half period after ts (data valid before it), active = low.
    let expect: Vec<(u64, bool)> = (0..16).map(|k| (4 + 8 * (k + 1), k % 2 == 1)).collect();
    assert_eq!(edges, expect);
    assert_eq!(b.sdo.first(), Some(&(4, true)));
    assert_eq!(b.xfers[0].t_end, 4 + 16 * 8);
}

#[test]
fn write_collision() {
    let mut pic = master(SSPCON1_SSPEN, 0, true);
    pic.write_data(SSPBUF, 0x12);
    pic.run_cycles(2);
    pic.write_data(SSPBUF, 0x34);
    assert_ne!(pic.peek_data(SSPCON1) & SSPCON1_WCOL, 0);
    pic.run_cycles(20);
    assert_eq!(pic.board().xfers.len(), 1);
    assert_eq!(pic.board().xfers[0].mosi, 0x12);
    // WCOL is cleared by software.
    pic.write_data(SSPCON1, SSPCON1_SSPEN);
    assert_eq!(pic.peek_data(SSPCON1) & SSPCON1_WCOL, 0);
}

#[test]
fn slave_board_sees_every_edge() {
    let mut pic = master(SSPCON1_SSPEN | 2, 0, true); // Fosc/64
    pic.write_data(SSPBUF, 0xFF);
    pic.run_until(2000);
    let b = pic.board();
    assert_eq!(b.sck.len(), 16);
    assert!(b.sck.windows(2).all(|w| w[1].0 - w[0].0 == 32));
    assert_eq!((b.xfers[0].half_period, b.xfers[0].miso), (32, 0xFF));
}
