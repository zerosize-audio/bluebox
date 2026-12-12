//! USART asynchronous mode at 31 250 baud (SPBRG = 0x4F, BRGH = 1: 1280 Fosc per bit).

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{chip, with_board};
use pic18::sfr::*;
use pic18::{Board, MidiLoopback, Pic18, Port, UartWave};

const BIT: u64 = 1280;

fn setup<B: Board>(pic: &mut Pic18<B>, cren: bool) {
    pic.write_data(TRISC, 0x90);
    pic.write_data(SPBRG, 0x4F); // BRG phase origin: Fosc 0
    pic.write_data(TXSTA, TXSTA_TXEN | TXSTA_BRGH);
    pic.write_data(RCSTA, RCSTA_SPEN | if cren { RCSTA_CREN } else { 0 });
}

#[test]
fn bit_time_follows_brgh_and_spbrg() {
    let mut pic = chip(&[]);
    setup(&mut pic, false);
    pic.enable_pin_trace();
    pic.write_data(TXSTA, TXSTA_TXEN); // BRGH = 0: 64 × 80 = 5120 Fosc per bit
    pic.write_data(TXREG, 0x00);
    pic.run_until(20 * 5120);
    let edges: Vec<u64> = pic
        .take_pin_trace()
        .iter()
        .filter(|e| e.port == Port::C && e.changed & 0x40 != 0)
        .map(|e| e.t)
        .collect();
    // Start bit at the first BRG tick after the TSR load, stop bit 9 bits later.
    assert_eq!(edges, [5120, 5120 + 9 * 5120]);
}

#[test]
fn transmit_waveform_txif_and_trmt() {
    let mut pic = with_board(MidiLoopback::new(), &[]);
    setup(&mut pic, false);
    assert_ne!(pic.peek_data(PIR1) & PIR1_TXIF, 0, "TXEN sets TXIF");
    pic.enable_pin_trace();
    pic.run_until(400);
    pic.write_data(TXREG, 0x55);
    assert_eq!(pic.peek_data(PIR1) & PIR1_TXIF, 0);
    // TXREG → TSR one TCY later; TXIF set again, TRMT cleared.
    pic.run_until(404);
    assert_ne!(pic.peek_data(PIR1) & PIR1_TXIF, 0);
    assert_eq!(pic.peek_data(TXSTA) & TXSTA_TRMT, 0);

    let end = BIT + 10 * BIT;
    pic.run_until(end - 4);
    assert_eq!(pic.peek_data(TXSTA) & TXSTA_TRMT, 0);
    pic.run_until(end);
    assert_ne!(pic.peek_data(TXSTA) & TXSTA_TRMT, 0);

    // 0x55 = start 0, 1,0,1,0,1,0,1,0, stop 1: an edge at every bit boundary.
    let tx: Vec<(u64, bool)> = pic
        .take_pin_trace()
        .iter()
        .filter(|e| e.port == Port::C && e.changed & 0x40 != 0)
        .map(|e| (e.t, e.level & 0x40 != 0))
        .collect();
    let expect: Vec<(u64, bool)> = (0..10).map(|i| (BIT + i * BIT, i % 2 == 1)).collect();
    assert_eq!(tx, expect);
    assert_eq!(pic.board().sent, [(BIT, 0x55)]);
}

#[test]
fn back_to_back_frames() {
    let mut pic = with_board(MidiLoopback::new(), &[]);
    setup(&mut pic, false);
    pic.write_data(TXREG, 0x90);
    pic.run_cycles(2);
    pic.write_data(TXREG, 0x3C);
    pic.run_cycles(2);
    // TSR busy: the second byte waits in TXREG, TXIF stays clear.
    assert_eq!(pic.peek_data(PIR1) & PIR1_TXIF, 0);
    pic.run_until(BIT + 10 * BIT);
    assert_ne!(pic.peek_data(PIR1) & PIR1_TXIF, 0);
    pic.run_until(BIT + 20 * BIT);
    assert_eq!(pic.board().sent, [(BIT, 0x90), (BIT + 10 * BIT, 0x3C)]);
}

#[test]
fn loopback_receive_timing() {
    let mut pic = with_board(MidiLoopback::new(), &[]);
    setup(&mut pic, true);
    pic.write_data(TXREG, 0xA5);
    // RX sees the start edge at BIT + 1; the stop bit's last sample is at
    // start + BIT/2 + 9·BIT + BIT/16.
    let rcif_at = BIT + 1 + BIT / 2 + 9 * BIT + BIT / 16;
    pic.run_until(rcif_at - 1);
    assert_eq!(pic.peek_data(PIR1) & PIR1_RCIF, 0);
    pic.run_until(rcif_at + 3);
    assert_ne!(pic.peek_data(PIR1) & PIR1_RCIF, 0);
    assert_eq!(pic.peek_data(RCSTA) & (RCSTA_FERR | RCSTA_OERR), 0);
    assert_eq!(pic.read_data(RCREG), 0xA5);
    assert_eq!(pic.peek_data(PIR1) & PIR1_RCIF, 0);
}

/// Drives RC7 from a list of `(time, level)` changes.
struct RxLine(Vec<(u64, bool)>);

impl Board for RxLine {
    fn read_port(&mut self, port: Port, t: u64) -> u8 {
        let high = self
            .0
            .iter()
            .rev()
            .find(|&&(ct, _)| ct <= t)
            .is_none_or(|&(_, l)| l);
        if port == Port::C && !high { 0x7F } else { 0xFF }
    }

    fn next_input_change(&mut self, after: u64) -> Option<u64> {
        self.0.iter().map(|&(t, _)| t).find(|&t| t > after)
    }
}

#[test]
fn framing_error() {
    // 0x00 with a low stop bit; the line returns high one bit later.
    let mut pic = with_board(RxLine(vec![(1000, false), (1000 + 11 * BIT, true)]), &[]);
    setup(&mut pic, true);
    pic.run_until(1000 + 11 * BIT);
    assert_ne!(pic.peek_data(PIR1) & PIR1_RCIF, 0);
    assert_ne!(pic.peek_data(RCSTA) & RCSTA_FERR, 0);
    assert_eq!(pic.read_data(RCREG), 0);
    assert_eq!(pic.peek_data(RCSTA) & RCSTA_FERR, 0);
}

#[test]
fn short_glitch_is_not_a_start_bit() {
    let mut pic = with_board(RxLine(vec![(1000, false), (1100, true)]), &[]);
    setup(&mut pic, true);
    pic.run_until(20 * BIT);
    assert_eq!(pic.peek_data(PIR1) & PIR1_RCIF, 0);
}

struct Wave(UartWave);

impl Board for Wave {
    fn read_port(&mut self, port: Port, t: u64) -> u8 {
        if port == Port::C && !self.0.level_at(t) {
            0x7F
        } else {
            0xFF
        }
    }

    fn next_input_change(&mut self, after: u64) -> Option<u64> {
        self.0.next_change_after(after)
    }
}

#[test]
fn overrun_after_two_queued_words() {
    let mut wave = UartWave::new(BIT);
    let end = wave.send(2000, &[0x11, 0x22, 0x33, 0x44]);
    let mut pic = with_board(Wave(wave), &[]);
    setup(&mut pic, true);
    pic.run_until(end + BIT);
    assert_ne!(pic.peek_data(RCSTA) & RCSTA_OERR, 0);
    assert_eq!(pic.read_data(RCREG), 0x11);
    assert_eq!(pic.read_data(RCREG), 0x22);
    assert_eq!(pic.peek_data(PIR1) & PIR1_RCIF, 0);
    // Reception stopped; clearing CREN clears OERR and re-arms the receiver.
    pic.write_data(RCSTA, RCSTA_SPEN);
    assert_eq!(pic.peek_data(RCSTA) & RCSTA_OERR, 0);
    pic.write_data(RCSTA, RCSTA_SPEN | RCSTA_CREN);
    let t = pic.now() + 100;
    pic.board_mut().0.send(t, &[0x5A]);
    pic.run_until(pic.now() + 12 * BIT);
    assert_eq!(pic.read_data(RCREG), 0x5A);
}
