//! Timer0–3 counting, prescalers, overflow timing and the 16-bit read/write latches.
//!
//! Erased flash (0xFFFF) executes as one-cycle NOPs, so after a short setup the timing of
//! every test is a plain count of instruction cycles.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{chip, with_board};
use pic18::asm::{self, ACCESS};
use pic18::sfr::*;
use pic18::{Board, Port};

/// Program: MOVLW v; MOVWF reg (cycle 1), then NOPs.
fn start_timer(reg: u16, v: u8) -> pic18::Pic18<pic18::NullBoard> {
    chip(&[asm::movlw(v), asm::movwf(reg as u8, ACCESS)])
}

#[test]
fn tmr0_8bit_overflow_timing() {
    // On, 8-bit, internal clock, no prescaler; enabled in cycle 1 → the tick of cycle 256
    // overflows, TMR0IF visible from cycle 257.
    let mut pic = start_timer(T0CON, 0xC8);
    pic.run_until(4 * 256);
    assert_eq!(pic.peek_data(INTCON) & INTCON_TMR0IF, 0);
    assert_eq!(pic.peek_data(TMR0L), 255);
    pic.run_until(4 * 257);
    assert_ne!(pic.peek_data(INTCON) & INTCON_TMR0IF, 0);
    assert_eq!(pic.peek_data(TMR0L), 0);
}

#[test]
fn tmr0_16bit_prescaler_and_high_byte_latch() {
    // On, 16-bit, internal, prescaler 1:4.
    let mut pic = start_timer(T0CON, 0x81);
    pic.run_until(4 * 41);
    // Ticks of cycles 1..=40 → 10 increments.
    assert_eq!(pic.read_data(TMR0L), 10);
    assert_eq!(pic.read_data(TMR0H), 0);
    // Write 0x12FE through the TMR0H buffer, read back after 2 increments + inhibit.
    pic.write_data(TMR0H, 0x12);
    pic.write_data(TMR0L, 0xFE);
    pic.run_cycles(3 + 8);
    assert_eq!(pic.read_data(TMR0L), 0x00);
    assert_eq!(pic.read_data(TMR0H), 0x13);
}

#[test]
fn tmr0_write_inhibits_two_cycles() {
    let mut pic = start_timer(T0CON, 0xC8);
    pic.run_until(4 * 10);
    pic.write_data(TMR0L, 0x50); // cycle 10
    let mut seen = Vec::new();
    for c in 11..=15 {
        pic.run_until(4 * c);
        seen.push(pic.read_data(TMR0L));
    }
    assert_eq!(seen, [0x50, 0x50, 0x50, 0x51, 0x52]);
}

#[test]
fn tmr0_external_clock_counts_t0cki_edges() {
    /// RA4 toggles every 1000 Fosc starting at 1000.
    struct Clock;
    impl Board for Clock {
        fn read_port(&mut self, port: Port, t: u64) -> u8 {
            if port == Port::A && (t / 1000) % 2 == 1 {
                0xEF
            } else {
                0xFF
            }
        }
        fn next_input_change(&mut self, after: u64) -> Option<u64> {
            Some((after / 1000 + 1) * 1000)
        }
    }
    // On, 8-bit, T0CKI, rising edge (T0SE = 0), no prescaler.
    let mut pic = with_board(Clock, &[asm::movlw(0xE8), asm::movwf(T0CON as u8, ACCESS)]);
    pic.write_data(ADCON1, 0x06);
    pic.write_data(TRISA, 0xFF);
    pic.run_until(10_500);
    // Rising edges at 2000, 4000, 6000, 8000, 10000.
    assert_eq!(pic.peek_data(TMR0L), 5);
}

#[test]
fn tmr1_rd16_latch_and_overflow() {
    // RD16, 1:1, internal, on.
    let mut pic = start_timer(T1CON, 0x81);
    pic.run_until(4 * 301);
    // Ticks of cycles 1..=300.
    assert_eq!(pic.read_data(TMR1L), 44);
    assert_eq!(pic.read_data(TMR1H), 1);
    // Load 0xFFF0 (high byte through the buffer).
    pic.write_data(TMR1H, 0xFF);
    pic.write_data(TMR1L, 0xF0);
    let t0 = pic.tcy();
    // Written in cycle t0: the 16th tick is that of cycle t0 + 15.
    pic.run_until(4 * (t0 + 15));
    assert_eq!(pic.peek_data(PIR1) & PIR1_TMR1IF, 0);
    pic.run_until(4 * (t0 + 16));
    assert_ne!(pic.peek_data(PIR1) & PIR1_TMR1IF, 0);

    // Without RD16, TMR1H reads the live counter.
    let mut pic = start_timer(T1CON, 0x01);
    pic.run_until(4 * 300);
    assert_eq!(pic.read_data(TMR1H), 1);
}

#[test]
fn tmr2_period_and_postscaler() {
    // PR2 = 50, prescale 1:4, postscale 1:10 → TMR2IF every 2040 TCY (4902 Hz at 40 MHz).
    let mut pic = chip(&[
        asm::movlw(50),
        asm::movwf(PR2 as u8, ACCESS),
        asm::movlw(0x4D),
        asm::movwf(T2CON as u8, ACCESS),
    ]);
    // Enabled in cycle 3: 2040 ticks end with the tick of cycle 2042.
    pic.run_until(4 * 2043 - 4);
    assert_eq!(pic.peek_data(PIR1) & PIR1_TMR2IF, 0);
    pic.run_until(4 * 2043);
    assert_ne!(pic.peek_data(PIR1) & PIR1_TMR2IF, 0);
    pic.write_data(PIR1, 0);
    pic.run_until(4 * (2043 + 2040) - 4);
    assert_eq!(pic.peek_data(PIR1) & PIR1_TMR2IF, 0);
    pic.run_until(4 * (2043 + 2040));
    assert_ne!(pic.peek_data(PIR1) & PIR1_TMR2IF, 0);
    // TMR2 counts 0..=PR2.
    pic.run_until(4 * (2043 + 2040 + 4 * 50));
    assert_eq!(pic.peek_data(TMR2), 50);
    pic.run_cycles(4);
    assert_eq!(pic.peek_data(TMR2), 0);
}

#[test]
fn tmr3_prescaled_overflow() {
    let mut pic = chip(&[]);
    pic.write_data(TMR3H, 0xFF);
    pic.write_data(TMR3L, 0xF0);
    pic.write_data(T3CON, 0xB1); // RD16, 1:8, on
    // 16 increments × 8 ticks; enabled at cycle 0.
    pic.run_until(4 * 127);
    assert_eq!(pic.peek_data(PIR2) & PIR2_TMR3IF, 0);
    pic.run_until(4 * 128);
    assert_ne!(pic.peek_data(PIR2) & PIR2_TMR3IF, 0);
}

#[test]
fn timers_stop_in_sleep() {
    let mut pic = chip(&[
        asm::movlw(0x88),
        asm::movwf(T0CON as u8, ACCESS),
        asm::SLEEP,
    ]);
    pic.write_data(WDTCON, 0);
    pic.run_instructions(3);
    let v = pic.peek_data(TMR0L);
    pic.run_until(100_000);
    assert_eq!(pic.peek_data(TMR0L), v);
}
