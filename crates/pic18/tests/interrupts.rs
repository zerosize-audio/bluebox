//! Interrupt priority, latency, SLEEP/WDT and the return stack.

// SFR addresses are 12-bit; `as u8` takes the access-bank operand of 0xF80..=0xFFF.
#![allow(clippy::cast_possible_truncation)]

mod common;

use common::{chip, prog, with_board};
use pic18::asm::{self, ACCESS, F, W};
use pic18::sfr::*;
use pic18::{Board, ConfigWords, CpuState, NullBoard, Pic18, Port};

/// A board that drives PORTB from a time-ordered schedule (other ports read high).
struct PortB {
    changes: Vec<(u64, u8)>,
}

impl Board for PortB {
    fn read_port(&mut self, port: Port, t: u64) -> u8 {
        if port != Port::B {
            return 0xFF;
        }
        self.changes
            .iter()
            .rev()
            .find(|&&(ct, _)| ct <= t)
            .map_or(0xFF, |&(_, v)| v)
    }

    fn next_input_change(&mut self, after: u64) -> Option<u64> {
        self.changes.iter().map(|&(t, _)| t).find(|&t| t > after)
    }
}

const SPIN: u16 = 0xD7FF; // BRA $

#[test]
fn software_flag_vectors_after_two_cycles() {
    let mut pic = chip(&[]);
    pic.load_words(0x08, &[asm::movlw(0x77), SPIN]);
    pic.load_words(0x100, &[asm::bsf(INTCON as u8, 2, ACCESS), asm::NOP, SPIN]);
    pic.set_pc(0x100);
    pic.write_data(INTCON, INTCON_GIEH | INTCON_TMR0IE);
    pic.set_w(0x12);
    pic.set_status(0x05);
    pic.step(); // BSF TMR0IF at cycle 0
    assert_eq!(pic.tcy(), 1);
    assert!(pic.run_to_pc(0x08, 10));
    // Two cycles of vectoring: ISR starts at cycle 3.
    assert_eq!(pic.tcy(), 3);
    assert_eq!(pic.tos(), 0x102);
    assert_eq!(pic.peek_data(INTCON) & INTCON_GIEH, 0);
    assert_eq!(pic.shadows(), [0x12, 0x05, 0]);
    assert_eq!(pic.stats().irq_high, 1);
}

#[test]
fn peripheral_sources_need_peie_in_compatibility_mode() {
    let mut pic = chip(&[SPIN]);
    pic.load_words(0x08, &[SPIN]);
    pic.write_data(PIE1, PIR1_TMR1IF);
    pic.write_data(PIR1, PIR1_TMR1IF);
    pic.write_data(INTCON, INTCON_GIEH);
    pic.run_cycles(5);
    assert_eq!(pic.stats().irq_high, 0);
    // Peripheral interrupts also wake... and with PEIE set the interrupt is taken.
    pic.write_data(INTCON, INTCON_GIEH | INTCON_GIEL);
    pic.run_cycles(5);
    assert_eq!(pic.stats().irq_high, 1);
    assert_eq!(pic.pc(), 0x08);
}

#[test]
fn priority_levels_and_retfie() {
    let mut pic = chip(&[SPIN]);
    // Low ISR at 0x18: raise a high-priority INT0 flag, then return.
    pic.load_words(
        0x18,
        &[
            asm::bsf(INTCON as u8, 1, ACCESS),
            asm::NOP,
            asm::retfie(false),
        ],
    );
    // High ISR at 0x08: clear INT0IF and return.
    pic.load_words(
        0x08,
        &[asm::bcf(INTCON as u8, 1, ACCESS), asm::retfie(false)],
    );
    pic.write_data(RCON, RCON_IPEN);
    pic.write_data(IPR1, 0); // all PIR1 sources low priority
    pic.write_data(PIE1, PIR1_TMR1IF);
    pic.write_data(INTCON, INTCON_GIEH | INTCON_INT0IE);
    pic.write_data(PIR1, PIR1_TMR1IF);
    pic.run_cycles(4);
    assert_eq!(pic.stats().irq_low, 0, "low priority needs GIEL");
    pic.write_data(INTCON, INTCON_GIEH | INTCON_GIEL | INTCON_INT0IE);
    pic.step();
    assert_eq!(pic.pc(), 0x18);
    assert_eq!(
        pic.peek_data(INTCON) & (INTCON_GIEH | INTCON_GIEL),
        INTCON_GIEH
    );
    pic.step(); // BSF INT0IF → high priority preempts the low ISR
    pic.step();
    assert_eq!(pic.pc(), 0x08);
    assert_eq!(pic.peek_data(INTCON) & (INTCON_GIEH | INTCON_GIEL), 0);
    assert_eq!(pic.stack_pointer(), 2);
    pic.run_instructions(2); // BCF, RETFIE → GIEH back
    assert_eq!(pic.pc(), 0x1A);
    assert_eq!(
        pic.peek_data(INTCON) & (INTCON_GIEH | INTCON_GIEL),
        INTCON_GIEH
    );
    // Clear the TMR1 flag so the low ISR does not re-enter, then RETFIE → GIEL back.
    pic.write_data(PIR1, 0);
    pic.run_instructions(2);
    assert_eq!(pic.pc(), 0);
    assert_eq!(
        pic.peek_data(INTCON) & (INTCON_GIEH | INTCON_GIEL),
        INTCON_GIEH | INTCON_GIEL
    );
    assert_eq!((pic.stats().irq_high, pic.stats().irq_low), (1, 1));
}

#[test]
fn retfie_fast_restores_shadows() {
    let mut pic = chip(&[asm::movlw(0x11), SPIN]);
    pic.load_words(
        0x08,
        &[
            asm::movlw(0x99),
            asm::bcf(INTCON as u8, 2, ACCESS),
            asm::retfie(true),
        ],
    );
    pic.write_data(INTCON, INTCON_GIEH | INTCON_TMR0IE | INTCON_TMR0IF);
    // The flag is already set: vector first, then MOVLW, BCF, RETFIE FAST.
    pic.run_instructions(3);
    assert_eq!((pic.pc(), pic.w()), (0, 0));
    pic.run_instructions(1);
    assert_eq!(pic.w(), 0x11);
}

/// TMR0 (8-bit, no prescaler) enabled in cycle 1 overflows on the tick of cycle 256, so
/// TMR0IF is visible from cycle 257. The ISR starts two cycles after the first
/// instruction boundary at or after that.
fn latency_program(insn_at_256: &[u16]) -> Pic18<NullBoard> {
    let mut words = vec![asm::movlw(0xC8), asm::movwf(T0CON as u8, ACCESS)];
    words.extend(std::iter::repeat_n(asm::NOP, 254));
    words.extend_from_slice(insn_at_256);
    words.extend([asm::NOP, asm::NOP, SPIN]);
    let mut pic = chip(&[]);
    pic.load_words(0x200, &words);
    pic.load_words(0x08, &[SPIN]);
    pic.set_pc(0x200);
    pic.write_data(INTCON, INTCON_GIEH | INTCON_TMR0IE);
    pic
}

#[test]
fn interrupt_latency_one_and_two_cycle_instructions() {
    let mut pic = latency_program(&[asm::NOP]);
    assert!(pic.run_to_pc(0x08, 1000));
    assert_eq!(pic.tcy(), 259);
    assert_eq!(pic.tos(), 0x200 + 2 * 257);

    // A GOTO in cycles 256–257 completes first.
    let target = 0x200 + 2 * 258;
    let mut pic = latency_program(&prog(&[asm::goto(target).into()]));
    assert!(pic.run_to_pc(0x08, 1000));
    assert_eq!(pic.tcy(), 260);
    assert_eq!(pic.tos(), target);
}

#[test]
fn int0_edge_latency() {
    // RB0 falls at Fosc 401 (inside cycle 100). Flag at cycle 102, ISR at cycle 104.
    let board = PortB {
        changes: vec![(401, 0xFE)],
    };
    let mut pic = with_board(board, &[SPIN]);
    pic.load_words(0x08, &[SPIN]);
    pic.write_data(INTCON2, 0); // INTEDG0 = 0: falling edge
    pic.write_data(INTCON, INTCON_GIEH | INTCON_INT0IE);
    assert!(pic.run_to_pc(0x08, 1000));
    assert_eq!(pic.tcy(), 104);
    assert_ne!(pic.peek_data(INTCON) & INTCON_INT0IF, 0);
}

#[test]
fn rb_change_mismatch_keeps_setting_rbif() {
    let board = PortB {
        changes: vec![(1000, 0xEF)],
    };
    let mut pic = with_board(
        board,
        &[asm::movf(PORTB as u8, W, ACCESS), asm::NOP, asm::NOP, SPIN],
    );
    pic.run_cycles(3);
    assert_eq!(pic.peek_data(INTCON) & INTCON_RBIF, 0);
    pic.run_until(1100);
    assert_ne!(pic.peek_data(INTCON) & INTCON_RBIF, 0);
    // Clearing RBIF without reading PORTB: the mismatch sets it again.
    pic.write_data(INTCON, 0);
    assert_ne!(pic.peek_data(INTCON) & INTCON_RBIF, 0);
    // Reading PORTB ends the mismatch.
    assert_eq!(pic.read_data(PORTB), 0xEF);
    pic.write_data(INTCON, 0);
    assert_eq!(pic.peek_data(INTCON) & INTCON_RBIF, 0);
}

#[test]
fn sleep_and_wake_on_interrupt() {
    // GIE = 0: wake and continue after SLEEP.
    let board = PortB {
        changes: vec![(40_000, 0xFE)],
    };
    let mut pic = with_board(board, &[asm::SLEEP, asm::movlw(1), asm::movlw(2), SPIN]);
    pic.load_words(0x08, &[SPIN]);
    pic.write_data(INTCON, INTCON_INT0IE);
    pic.write_data(INTCON2, 0);
    pic.step();
    assert_eq!(pic.state(), CpuState::Sleeping);
    assert_eq!(pic.peek_data(RCON) & (RCON_TO | RCON_PD), RCON_TO);
    pic.run_until(39_000);
    assert_eq!(pic.state(), CpuState::Sleeping);
    pic.run_instructions(2);
    assert_eq!((pic.pc(), pic.w()), (6, 2));
    // INT0IF at cycle 10_002; oscillator restart 4096 Fosc.
    assert!(pic.now() >= 40_008 + 4096);

    // GIE = 1: the instruction after SLEEP runs, then the vector is taken.
    let board = PortB {
        changes: vec![(40_000, 0xFE)],
    };
    let mut pic = with_board(board, &[asm::SLEEP, asm::movlw(1), asm::movlw(2), SPIN]);
    pic.load_words(0x08, &[SPIN]);
    pic.write_data(INTCON, INTCON_INT0IE | INTCON_GIEH);
    pic.write_data(INTCON2, 0);
    assert!(pic.run_to_pc(0x08, 100_000));
    assert_eq!((pic.w(), pic.tos()), (1, 4));
}

#[test]
fn sleep_with_pending_interrupt_is_a_nop() {
    let mut pic = chip(&[asm::SLEEP, asm::movlw(5), SPIN]);
    pic.write_data(INTCON, INTCON_TMR0IE | INTCON_TMR0IF);
    let rcon = pic.peek_data(RCON);
    pic.run_instructions(2);
    assert_eq!((pic.w(), pic.tcy(), pic.peek_data(RCON)), (5, 2, rcon));
}

#[test]
fn watchdog_reset_and_wake() {
    let cfg = ConfigWords::default().with_wdt(true, 1);
    let mut pic = Pic18::new(NullBoard, cfg);
    pic.load_words(0, &[asm::incf(0x30, F, ACCESS), SPIN]);
    let period = pic.timing().wdt_period;
    pic.run_until(period - 4);
    assert_eq!(pic.stats().resets, 0);
    pic.run_until(period + 8);
    assert_eq!(pic.stats().resets, 1);
    assert_eq!(pic.peek_data(RCON) & (RCON_TO | RCON_PD), RCON_PD);
    assert_eq!(
        pic.peek_data(0x30),
        2,
        "ran once before and once after the reset"
    );

    // CLRWDT in the loop prevents the reset.
    let mut pic = Pic18::new(NullBoard, cfg);
    pic.load_words(0, &[asm::CLRWDT, asm::bra(-2)]);
    pic.run_until(3 * period);
    assert_eq!(pic.stats().resets, 0);

    // In SLEEP the time-out wakes the chip: TO = 0, PD = 0, execution continues.
    let mut pic = Pic18::new(NullBoard, cfg);
    pic.load_words(0, &[asm::SLEEP, asm::movlw(7), SPIN]);
    pic.run_instructions(2);
    assert_eq!(pic.w(), 7);
    assert_eq!(pic.stats().resets, 0);
    assert_eq!(pic.peek_data(RCON) & (RCON_TO | RCON_PD), 0);
    assert!(pic.now() >= period);

    // Software-enabled WDT (SWDTEN).
    let mut pic = Pic18::new(NullBoard, ConfigWords::default().with_wdt(false, 1));
    pic.load_words(0, &[SPIN]);
    pic.write_data(WDTCON, 1);
    pic.run_until(period + 8);
    assert_eq!(pic.stats().resets, 1);
}

fn nested_calls(stvren: bool, depth: usize) -> Pic18<NullBoard> {
    let cfg = ConfigWords::default().with_stvren(stvren);
    let mut pic = Pic18::new(NullBoard, cfg);
    // 0x100: RCALL to itself+2 … a chain of `depth` calls, then spin.
    let mut words = vec![asm::rcall(0); depth];
    words.push(SPIN);
    pic.load_words(0x100, &words);
    pic.load_words(0, &[SPIN]);
    pic.set_pc(0x100);
    pic.run_instructions(depth as u64);
    pic
}

#[test]
fn stack_full_and_underflow() {
    let pic = nested_calls(true, 30);
    assert_eq!((pic.stack_pointer(), pic.peek_data(STKPTR) & 0xC0), (30, 0));

    // STVREN = 1: the 31st push sets STKFUL and resets.
    let pic = nested_calls(true, 31);
    assert_eq!((pic.pc(), pic.stack_pointer()), (0, 0));
    assert_eq!(pic.peek_data(STKPTR) & STKPTR_STKFUL, STKPTR_STKFUL);
    assert_eq!(pic.stats().resets, 1);

    // STVREN = 0: SP stays at 31 and entry 31 is not overwritten.
    let pic = nested_calls(false, 33);
    assert_eq!((pic.stack_pointer(), pic.stats().resets), (31, 0));
    assert_eq!(pic.tos(), 0x100 + 2 * 31);
    assert_eq!(pic.peek_data(STKPTR), STKPTR_STKFUL | 31);

    // Underflow without STVREN: PC = 0, STKUNF.
    let cfg = ConfigWords::default().with_stvren(false);
    let mut pic = Pic18::new(NullBoard, cfg);
    pic.load_words(0x40, &[asm::ret(false)]);
    pic.set_pc(0x40);
    pic.step();
    assert_eq!((pic.pc(), pic.peek_data(STKPTR)), (0, STKPTR_STKUNF));
    // Software clears the flag.
    pic.write_data(STKPTR, 0);
    assert_eq!(pic.peek_data(STKPTR), 0);

    // Underflow with STVREN resets.
    let mut pic = chip(&[]);
    pic.load_words(0x40, &[asm::POP]);
    pic.set_pc(0x40);
    pic.step();
    assert_eq!(pic.stats().resets, 1);
    assert_eq!(pic.stats().stack_underflows, 1);
}
