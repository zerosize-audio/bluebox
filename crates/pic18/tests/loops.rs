//! Busy-loop fast-forwarding: runs with it on and off end in the same state at every
//! run boundary, with interrupts, SPI transfers and EEPROM writes ending inside the
//! loops.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{prog, with_board};
use pic18::asm::{self, ACCESS, F, Insn, W};
use pic18::sfr::*;
use pic18::{Board, Pic18, PinEvent, SpiTransfer};

/// Records every pin event and transfer.
#[derive(Default, PartialEq, Eq, Debug)]
struct Log {
    pins: Vec<PinEvent>,
    spi: Vec<SpiTransfer>,
}

impl Board for Log {
    fn pin_event(&mut self, ev: &PinEvent) {
        self.pins.push(*ev);
    }

    fn spi_transfer(&mut self, xfer: &SpiTransfer) {
        self.spi.push(*xfer);
    }
}

const fn a(sfr: u16) -> u8 {
    sfr as u8
}

/// GPRs used by the test program.
const ISR_COUNT: u8 = 0x30;
const TOGGLE: u8 = 0x31;
const PASS: u8 = 0x32;
const COUNT: u8 = 0x33;
const SCRATCH: u8 = 0x34;

/// The program: a TMR0 interrupt (every 2048 TCY) that counts and toggles a GPR bit,
/// and a main loop running each loop shape with initial values that change per pass.
fn program() -> Vec<u16> {
    use Insn::One;
    let mut p = vec![0u16; 0x40];
    // Reset: GOTO 0x40.
    p[..2].copy_from_slice(&asm::goto(0x40));
    // High-priority vector at 0x08.
    let isr = prog(&[
        One(asm::incf(ISR_COUNT, F, ACCESS)),
        One(asm::btg(TOGGLE, 0, ACCESS)),
        // Clobber PROD and W inside the ISR (restored by RETFIE FAST for W only).
        One(asm::movlw(0x5A)),
        One(asm::bcf(a(INTCON), 2, ACCESS)),
        One(asm::retfie(true)),
    ]);
    p[4..4 + isr.len()].copy_from_slice(&isr);
    let main = prog(&[
        // TMR0: 8-bit, prescaler 1:8, on; TMR0IE and GIE on.
        One(asm::movlw(0xC2)),
        One(asm::movwf(a(T0CON), ACCESS)),
        One(asm::movlw(0xA0)),
        One(asm::movwf(a(INTCON), ACCESS)),
        // SPI master at Fosc/64 (a byte takes 128 TCY).
        One(asm::movlw(0x10)),
        One(asm::movwf(a(TRISC), ACCESS)),
        One(asm::movlw(0x22)),
        One(asm::movwf(a(SSPCON1), ACCESS)),
        // --- pass (word 8, address 0x50) ---
        One(asm::incf(PASS, F, ACCESS)),
        // 16-bit count up from PASS:0 to 0x16A8 (signed).
        One(asm::movf(PASS, W, ACCESS)),
        One(asm::andlw(0x0F)),
        One(asm::movwf(a(PRODH), ACCESS)),
        One(asm::clrf(a(PRODL), ACCESS)),
        One(asm::infsnz(a(PRODL), F, ACCESS)),
        One(asm::incf(a(PRODH), F, ACCESS)),
        One(asm::movf(a(PRODH), W, ACCESS)),
        One(asm::xorlw(0x80)),
        One(asm::addlw(0x6A)),
        One(asm::movlw(0xA8)),
        One(asm::btfsc(a(STATUS), 2, ACCESS)),
        One(asm::subwf(a(PRODL), W, ACCESS)),
        One(asm::btfss(a(STATUS), 0, ACCESS)),
        One(asm::bra(-10)),
        // Count up FSR2L from 0 to PASS (FSR1L).
        One(asm::movf(PASS, W, ACCESS)),
        One(asm::movwf(a(FSR1L), ACCESS)),
        One(asm::clrf(a(FSR2L), ACCESS)),
        One(asm::movf(a(FSR1L), W, ACCESS)),
        One(asm::subwf(a(FSR2L), W, ACCESS)),
        One(asm::btfsc(a(STATUS), 0, ACCESS)),
        One(asm::bra(2)),
        One(asm::incf(a(FSR2L), F, ACCESS)),
        One(asm::bra(-6)),
        // SPI byte, then poll BF with a timeout of PASS/4 iterations (often shorter,
        // sometimes longer than the byte).
        One(asm::movf(a(SSPBUF), W, ACCESS)),
        One(asm::movf(PASS, W, ACCESS)),
        One(asm::movwf(a(SSPBUF), ACCESS)),
        One(asm::rrncf(PASS, W, ACCESS)),
        One(asm::rrncf(a(WREG), W, ACCESS)),
        One(asm::andlw(0x3F)),
        One(asm::movwf(COUNT, ACCESS)),
        One(asm::btfsc(a(SSPSTAT), 0, ACCESS)),
        One(asm::bra(2)),
        One(asm::decfsz(COUNT, F, ACCESS)),
        One(asm::bra(-4)),
        // Wait for the byte to end anyway (tight poll on BF).
        One(asm::btfss(a(SSPSTAT), 0, ACCESS)),
        One(asm::bra(-2)),
        // Tight poll on a bit the ISR toggles.
        One(asm::movf(TOGGLE, W, ACCESS)),
        One(asm::movwf(SCRATCH, ACCESS)),
        One(asm::btfsc(TOGGLE, 0, ACCESS)),
        One(asm::bra(-2)),
        One(asm::btfss(TOGGLE, 0, ACCESS)),
        One(asm::bra(-2)),
        One(asm::bra(-44)),
    ]);
    p.extend(main);
    p
}

fn chip(ff: bool) -> Pic18<Log> {
    let mut pic = with_board(Log::default(), &program());
    pic.set_fast_forward(ff);
    pic
}

fn assert_same(x: &Pic18<Log>, y: &Pic18<Log>, at: u64) {
    let state = |p: &Pic18<Log>| {
        (
            p.now(),
            p.pc(),
            p.w(),
            p.status(),
            p.bsr(),
            [p.fsr(0), p.fsr(1), p.fsr(2)],
            p.stack_pointer(),
            p.tos(),
            p.state(),
        )
    };
    assert_eq!(state(x), state(y), "state at run boundary {at}");
    for addr in 0..0x1000u16 {
        assert_eq!(
            x.peek_data(addr),
            y.peek_data(addr),
            "data {addr:#05x} at run boundary {at}"
        );
    }
    assert_eq!(x.stats(), y.stats(), "statistics at run boundary {at}");
    assert_eq!(
        x.board(),
        y.board(),
        "pins and transfers at run boundary {at}"
    );
}

#[test]
fn fast_forward_matches_interpretation() {
    let mut on = chip(true);
    let mut off = chip(false);
    // Run lengths from a fixed pseudo-random sequence: 1 to ~4000 Fosc.
    let mut seed = 0x1234_5678u32;
    let mut t = 0;
    for k in 0..4000 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        t += u64::from(seed % 4000 + 1);
        on.run_until(t);
        off.run_until(t);
        assert_same(&on, &off, k);
    }
    // Every loop shape ran and was left both ways.
    assert!(on.peek_data(u16::from(PASS)) > 3, "passes");
    assert!(on.stats().irq_high > 10, "interrupts");
}

#[test]
fn fast_forward_with_long_runs() {
    let mut on = chip(true);
    let mut off = chip(false);
    for k in 1..=20 {
        let t = k * 1_000_003;
        on.run_until(t);
        off.run_until(t);
        assert_same(&on, &off, k);
    }
    assert!(on.peek_data(u16::from(PASS)) > 20, "passes");
}

/// The firmware's own delay loop exits after 5800 iterations of 11 TCY.
#[test]
fn delay_loop_timing() {
    use Insn::One;
    let words = prog(&[
        One(asm::clrf(a(PRODL), ACCESS)),
        One(asm::clrf(a(PRODH), ACCESS)),
        One(asm::infsnz(a(PRODL), F, ACCESS)),
        One(asm::incf(a(PRODH), F, ACCESS)),
        One(asm::movf(a(PRODH), W, ACCESS)),
        One(asm::xorlw(0x80)),
        One(asm::addlw(0x6A)),
        One(asm::movlw(0xA8)),
        One(asm::btfsc(a(STATUS), 2, ACCESS)),
        One(asm::subwf(a(PRODL), W, ACCESS)),
        One(asm::btfss(a(STATUS), 0, ACCESS)),
        One(asm::bra(-10)),
        One(asm::bra(-1)),
    ]);
    let mut on = with_board(Log::default(), &words);
    let mut off = with_board(Log::default(), &words);
    off.set_fast_forward(false);
    // 2 + 0x16A8 iterations (the last one exits through BTFSS: 1 TCY less, no BRA).
    let end = 4 * (2 + 0x16A8 * 11 - 1);
    on.run_until(end);
    off.run_until(end);
    assert_eq!((on.pc(), off.pc()), (24, 24));
    assert_eq!(on.now(), end);
    assert_same(&on, &off, 0);
}
