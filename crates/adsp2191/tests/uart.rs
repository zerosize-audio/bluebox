//! UART: divisor latch, character timing, LSR/IIR status and interrupts, loopback,
//! break detection; host port register storage.

#![allow(clippy::cast_possible_truncation)]

mod common;

use adsp2191::Source;
use adsp2191::uart::{HostPort, Uart, lsr};
use common::{Inputs, Rig, irq_bit};

const THR: u16 = 0;
const IER: u16 = 1;
const IIR: u16 = 2;
const LCR: u16 = 3;
const MCR: u16 = 4;
const LSR: u16 = 5;
const MSR: u16 = 6;
const SCR: u16 = 7;

const DLAB: u16 = 0x80;
const LOOP: u16 = 0x10;

/// A UART with divisor `div` and line control `lcr` (DLAB cleared afterwards).
fn uart(div: u16, lcr: u16) -> Uart {
    let mut u = Uart::new();
    u.write(LCR, DLAB);
    u.write(0, div & 0xFF);
    u.write(1, div >> 8);
    u.write(LCR, lcr);
    u
}

/// HCLK edges (RXD idle high) until the queued characters have all been sent.
fn ticks_until_sent(u: &mut Uart, chars: usize) -> u32 {
    let mut n = 0;
    while u.sent.len() < chars {
        u.tick(true);
        n += 1;
        assert!(n < 1_000_000, "never sent");
    }
    n
}

#[test]
fn reset_values() {
    let mut u = Uart::default();
    let want = [0, 0, 1, 0, 0, lsr::THRE | lsr::TEMT, 0, 0];
    for (a, w) in want.into_iter().enumerate() {
        assert_eq!(u.peek(a as u16), w, "reg {a}");
        assert_eq!(u.read(a as u16), w, "reg {a}");
    }
    assert!(!u.rx_irq() && !u.tx_irq());
    assert_eq!(u.sent, [] as [u8; 0]);
}

#[test]
fn divisor_latch_shadows_thr_and_ier() {
    let mut u = Uart::new();
    u.write(IER, 0xFF);
    assert_eq!(u.peek(IER), 7, "IER keeps 3 bits");
    u.write(LCR, DLAB | 3);
    u.write(0, 0x1234);
    u.write(1, 0xABCD);
    assert_eq!(u.read(0), 0x34, "8-bit registers");
    assert_eq!(u.read(1), 0xCD);
    assert_eq!(u.peek(0), 0x34);
    assert_eq!(u.peek(1), 0xCD);
    u.write(LCR, 3);
    assert_eq!(u.peek(IER), 7, "IER untouched by the latch writes");
    assert_eq!(u.peek(0), 0, "RBR visible again");
    assert_eq!(u.peek(LSR), lsr::THRE | lsr::TEMT, "THR untouched");
    assert_eq!(u.sent, [] as [u8; 0]);
}

#[test]
fn other_registers_mask_and_ignore() {
    let mut u = Uart::new();
    u.write(MCR, 0xFF);
    assert_eq!(u.peek(MCR), 0x1F);
    u.write(SCR, 0x1A5);
    assert_eq!(u.read(SCR), 0xA5);
    u.write(LCR, 0x17F);
    assert_eq!(u.peek(LCR), 0x7F);
    // IIR, LSR and MSR are read-only; MSR reads 0 (no modem inputs).
    u.write(IIR, 0xFF);
    u.write(LSR, 0);
    u.write(MSR, 0xFF);
    assert_eq!(u.peek(IIR), 1);
    assert_eq!(u.peek(LSR), lsr::THRE | lsr::TEMT);
    assert_eq!(u.read(MSR), 0);
    assert_eq!(u.peek(8), 0);
}

#[test]
fn character_time_is_16_divisor_bit_times() {
    // (LCR, bits per character): start + 5..8 data + parity + 1 or 2 stop.
    let shapes = [
        (0x00, 7),
        (0x03, 10),
        (0x0B, 11),
        (0x07, 11),
        (0x0F, 12),
        (0x04, 8),
    ];
    for div in [1u16, 3, 0x100] {
        for (lcr, bits) in shapes {
            let mut u = uart(div, lcr);
            u.write(THR, 0x41);
            let n = ticks_until_sent(&mut u, 1);
            assert_eq!(n, 16 * u32::from(div) * bits, "div {div} LCR {lcr:#x}");
        }
    }
}

#[test]
fn transmit_status_and_buffering() {
    let mut u = uart(1, 0x03);
    u.write(THR, 0x31);
    assert_eq!(u.peek(LSR), 0, "THR and shifter busy");
    u.tick(true);
    assert_eq!(u.peek(LSR), lsr::THRE, "THR moved to the shifter");
    u.write(THR, 0x132);
    assert_eq!(u.peek(LSR), 0);
    let first = ticks_until_sent(&mut u, 1);
    assert_eq!(first, 159, "one tick already spent");
    assert_eq!(u.peek(LSR), 0, "second character waiting");
    let second = ticks_until_sent(&mut u, 2);
    assert_eq!(second, 160);
    assert_eq!(u.peek(LSR), lsr::THRE | lsr::TEMT);
    assert_eq!(u.sent, [0x31, 0x32]);
}

#[test]
fn thre_interrupt_cleared_by_reading_iir_and_rearmed_by_ier() {
    let mut u = uart(1, 0x03);
    assert!(!u.tx_irq());
    u.write(IER, 2);
    assert_eq!(u.iir(), 2);
    assert!(u.tx_irq());
    assert!(!u.rx_irq());
    assert_eq!(u.read(IIR), 2);
    assert_eq!(u.iir(), 1, "read cleared the THRE interrupt");
    assert!(!u.tx_irq());
    // Peek does not clear.
    u.write(IER, 2);
    assert_eq!(u.peek(IIR), 2);
    assert_eq!(u.peek(IIR), 2);
    // A THR write clears and re-arms it when the buffer empties again.
    u.read(IIR);
    u.write(THR, 0x55);
    assert_eq!(u.iir(), 1);
    u.tick(true);
    assert_eq!(u.iir(), 2, "THR empty again");
}

#[test]
fn loopback_receives_what_is_sent() {
    let mut u = uart(1, 0x03);
    u.write(MCR, LOOP);
    u.write(IER, 1);
    u.write(THR, 0x5A);
    ticks_until_sent(&mut u, 1);
    assert_eq!(u.peek(LSR) & lsr::DR, lsr::DR);
    assert_eq!(u.iir(), 4, "receive data available");
    assert!(u.rx_irq());
    assert_eq!(u.peek(0), 0x5A, "peek leaves DR set");
    assert_eq!(u.peek(LSR) & lsr::DR, lsr::DR);
    assert_eq!(u.read(0), 0x5A);
    assert_eq!(u.peek(LSR) & lsr::DR, 0);
    assert!(!u.rx_irq());
}

#[test]
fn overrun_and_line_status_priority() {
    let mut u = uart(1, 0x03);
    u.write(MCR, LOOP);
    u.write(IER, 7);
    u.write(THR, 1);
    ticks_until_sent(&mut u, 1);
    u.write(THR, 2);
    ticks_until_sent(&mut u, 2);
    let s = u.peek(LSR);
    assert_eq!(s & (lsr::DR | lsr::OE), lsr::DR | lsr::OE);
    assert_eq!(u.iir(), 6, "line status beats data ready and THRE");
    assert!(u.rx_irq());
    assert_eq!(u.read(0), 2, "newest character kept");
    assert_eq!(u.read(LSR) & lsr::OE, lsr::OE);
    assert_eq!(
        u.peek(LSR) & lsr::OE,
        0,
        "reading LSR clears the error bits"
    );
    assert_eq!(u.iir(), 2, "THRE is next");
}

#[test]
fn held_low_rxd_frames_one_break() {
    let mut u = uart(1, 0x00);
    u.write(IER, 4);
    let ct = 16 * 7;
    for _ in 0..ct - 1 {
        u.tick(false);
    }
    assert_eq!(u.peek(LSR) & lsr::DR, 0);
    u.tick(false);
    let s = u.peek(LSR);
    assert_eq!(
        s & (lsr::DR | lsr::FE | lsr::BI),
        lsr::DR | lsr::FE | lsr::BI
    );
    assert_eq!(u.iir(), 6);
    assert_eq!(u.read(0), 0);
    u.read(LSR);
    // Still low: no second break.
    for _ in 0..3 * ct {
        u.tick(false);
    }
    assert_eq!(u.peek(LSR) & (lsr::DR | lsr::BI), 0);
    // A high pulse rearms the detector.
    u.tick(true);
    for _ in 0..ct {
        u.tick(false);
    }
    assert_eq!(u.peek(LSR) & lsr::BI, lsr::BI);
}

#[test]
fn short_low_pulses_are_not_a_break() {
    let mut u = uart(1, 0x00);
    for _ in 0..10 {
        for _ in 0..16 * 7 - 1 {
            u.tick(false);
        }
        u.tick(true);
    }
    assert_eq!(u.peek(LSR), lsr::THRE | lsr::TEMT);
}

#[test]
fn loopback_ignores_rxd() {
    let mut u = uart(1, 0x00);
    u.write(MCR, LOOP);
    for _ in 0..1000 {
        u.tick(false);
    }
    assert_eq!(u.peek(LSR) & lsr::BI, 0);
}

#[test]
fn tx_interrupt_reaches_the_sic() {
    let mut r = Rig::new(Inputs {
        rxd: true,
        ..Inputs::default()
    });
    r.tick();
    r.wr(5, LCR, DLAB);
    r.wr(5, 0, 1);
    r.wr(5, LCR, 0x03);
    r.wr(5, IER, 2);
    assert_ne!(r.tick() & irq_bit(Source::UartTx), 0);
    assert_eq!(r.rd(5, IIR), 2);
    assert_eq!(r.tick() & irq_bit(Source::UartTx), 0);
    r.wr(5, THR, 0x7E);
    let mut edges = Vec::new();
    for n in 1..=200 {
        if r.tick() & irq_bit(Source::UartTx) != 0 {
            edges.push(n);
        }
    }
    assert_eq!(edges, [1], "THR empties on the next HCLK");
    assert_eq!(r.p.uart.sent, [0x7E]);
}

#[test]
fn host_port_stores_registers_and_semaphores() {
    let mut h = HostPort::new();
    for a in [0x001, 0x002, 0x003, 0x0FC, 0x0FD, 0x0FE, 0x0FF] {
        assert_eq!(h.read(a), 0);
        h.write(a, a ^ 0xA5A5);
    }
    for a in [0x001, 0x002, 0x003, 0x0FC, 0x0FD, 0x0FE, 0x0FF] {
        assert_eq!(h.read(a), a ^ 0xA5A5, "{a:#x}");
    }
    for a in [0x000, 0x004, 0x0FB, 0x100] {
        h.write(a, 0xFFFF);
        assert_eq!(h.read(a), 0, "{a:#x}");
    }
}
