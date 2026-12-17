//! Timers driven directly: the global status register, counter read-back, quiet-edge
//! bookkeeping against single ticks, capture overflow and a PWM period whose new
//! values fail the plausibility check.

#![allow(clippy::cast_possible_truncation)]

use adsp2191::TimerEvent;
use adsp2191::timer::{Timers, cfg};

const GSR: u16 = 0x200;
const CFGR: u16 = 0x201;
const CNTL: u16 = 0x202;
const CNTH: u16 = 0x203;
const PRDL: u16 = 0x204;
const PRDH: u16 = 0x205;
const WLR: u16 = 0x206;
const WHR: u16 = 0x207;

const fn reg(n: u16, r: u16) -> u16 {
    r + 8 * n
}

const fn timen(n: u16) -> u16 {
    1 << (8 + 2 * n)
}

const fn timdis(n: u16) -> u16 {
    1 << (9 + 2 * n)
}

/// A `PWM_OUT` timer 0 with period `p` and width `w`, enabled at cycle 0.
fn pwm(p: u32, w: u32, extra: u16) -> Timers {
    let mut t = Timers::new();
    t.write(CFGR, cfg::PWM_OUT | cfg::PULSE_HI | extra, 0);
    t.write(PRDL, p as u16, 0);
    t.write(PRDH, (p >> 16) as u16, 0);
    t.write(WHR, (w >> 16) as u16, 0);
    t.write(WLR, w as u16, 0);
    t.write(GSR, timen(0), 0);
    t
}

#[test]
fn global_status_register_views_and_write_one_to_clear() {
    let mut t = pwm(10, 4, cfg::IRQ_ENA);
    assert!(t.irq_enabled(0) && !t.irq_enabled(1));
    // Every timer's GSR address shows the same register.
    for n in 0..3 {
        assert_eq!(t.read(reg(n, GSR)), timen(0));
    }
    for c in 1..=20 {
        t.tick([false; 3], false, c);
    }
    assert_eq!(t.read(GSR) & 1, 1, "TIMIL0 after a pulse");
    assert!(t.irq(0));
    t.write(reg(2, GSR), 1, 21);
    assert_eq!(t.read(GSR) & 7, 0, "cleared through timer 2's address");
    t.write(GSR, timdis(0), 22);
    assert!(!t.enabled(0));
    assert_eq!(t.read(GSR), 0);
}

#[test]
fn counter_reads_back_and_is_read_only() {
    let mut t = pwm(0x0002_0000, 0x0001_0000, 0);
    for c in 1..=3 {
        t.tick([false; 3], false, c);
    }
    // Started: the counter runs up from 2^32 − 1 − width.
    let start = u32::MAX - 0x0001_0000;
    assert_eq!(t.read(CNTL), start as u16);
    assert_eq!(t.read(CNTH), (start >> 16) as u16);
    t.write(CNTL, 0, 4);
    t.write(CNTH, 0, 4);
    t.tick([false; 3], false, 4);
    let now = start + 1;
    assert_eq!(
        (t.read(CNTL), t.read(CNTH)),
        (now as u16, (now >> 16) as u16)
    );
    // PWM mode reads back the buffered period/width.
    t.write(PRDL, 0x1234, 5);
    assert_eq!(t.read(PRDL), 0x1234);
    assert_eq!(t.read(PRDH), 2);
    assert_eq!((t.read(WLR), t.read(WHR)), (0, 1));
}

#[test]
fn configuration_frozen_while_enabled() {
    let mut t = pwm(10, 4, 0);
    t.write(CFGR, cfg::WDTH_CAP, 1);
    assert_eq!(t.read(CFGR), cfg::PWM_OUT | cfg::PULSE_HI);
    t.write(GSR, timdis(0), 2);
    t.write(CFGR, 0xFFFF, 3);
    assert_eq!(t.read(CFGR), 0x3F);
}

#[test]
fn quiet_edges_and_advance_match_ticking() {
    let mut a = pwm(1000, 300, cfg::PERIOD_CNT);
    assert_eq!(a.quiet_edges(), 1, "written since the last tick");
    for c in 1..=5 {
        a.tick([false; 3], false, c);
    }
    let q = a.quiet_edges();
    assert_eq!(q, 300 - 2, "edges to the end of the pulse");
    assert_eq!(a.quiet_edges_of([true, false, false]), q);
    assert_eq!(a.quiet_edges_of([false, true, true]), u64::MAX);
    assert!(!a.watches_input(0) && !a.may_watch_input(0));
    let mut b = a.clone();
    a.advance(q - 1);
    for c in 0..q - 1 {
        b.tick([false; 3], false, 6 + c);
    }
    assert_eq!((a.read(CNTL), a.read(CNTH)), (b.read(CNTL), b.read(CNTH)));
    assert_eq!(a.quiet_edges(), 1);
    // The next edge ends the pulse in both.
    a.tick([false; 3], false, 1000);
    b.tick([false; 3], false, 1000);
    assert_eq!(a.pins(), [false; 3]);
    assert_eq!(a.pins(), b.pins());
    let ev = a.take_events();
    assert_eq!(
        ev,
        [
            TimerEvent {
                cycle: 3,
                timer: 0,
                level: true
            },
            TimerEvent {
                cycle: 1000,
                timer: 0,
                level: false
            },
        ]
    );
    assert_eq!(a.take_events(), [] as [adsp2191::TimerEvent; 0]);
    assert_eq!(a.events(), &[]);
}

#[test]
fn capture_counter_overflow_stops_with_an_error() {
    let mut t = Timers::new();
    t.write(CFGR, cfg::WDTH_CAP | cfg::PULSE_HI | cfg::IRQ_ENA, 0);
    t.write(GSR, timen(0), 0);
    assert!(t.may_watch_input(0), "starting");
    assert!(!t.watches_input(0));
    for c in 1..=3 {
        t.tick([false; 3], false, c);
    }
    assert!(t.watches_input(0), "armed");
    assert_eq!(t.quiet_edges(), u64::MAX, "waits for the input");
    t.tick([true, false, false], false, 4);
    let q = t.quiet_edges();
    assert_eq!(q, u64::from(u32::MAX - 1));
    t.advance(q - 1);
    assert!(t.enabled(0));
    t.tick([true, false, false], false, 5);
    assert!(!t.enabled(0));
    assert_eq!(t.read(GSR), 1 | 1 << 4, "TIMIL0 and OVF_ERR0");
    assert!(t.irq(0));
    t.write(GSR, 1 << 4, 6);
    assert_eq!(t.read(GSR), 1, "OVF_ERR is write-one-to-clear");
}

#[test]
fn implausible_values_committed_mid_run_stop_the_pwm() {
    let mut t = pwm(6, 2, cfg::PERIOD_CNT);
    for c in 1..=5 {
        t.tick([false; 3], false, c);
    }
    assert_eq!(t.pins(), [false; 3], "pulse over");
    // Width = period: committed by the WLR write, rejected at the period's end.
    t.write(WLR, 6, 6);
    let mut c = 6;
    while t.enabled(0) {
        c += 1;
        t.tick([false; 3], false, c);
        assert!(c < 50, "never stopped");
    }
    assert_eq!(t.read(GSR) & 0x11, 0x11, "TIMIL0 and OVF_ERR0");
    assert_eq!(t.pins(), [false; 3]);
    assert_eq!(c, 10, "fourth idle edge after the 2-edge pulse");
}

#[test]
fn rxd_can_be_the_capture_input() {
    let mut t = Timers::new();
    t.write(
        reg(1, CFGR),
        cfg::WDTH_CAP | cfg::PULSE_HI | cfg::TIN_SEL,
        0,
    );
    t.write(GSR, timen(1), 0);
    for c in 1..=3 {
        t.tick([false; 3], false, c);
    }
    // The TMR1 pin is ignored; RXD high-low-high captures.
    t.tick([false, true, false], true, 4);
    for c in 5..9 {
        t.tick([false, true, false], true, c);
    }
    for c in 9..12 {
        t.tick([false, false, false], false, c);
    }
    t.tick([false; 3], true, 12);
    assert_eq!(t.read(reg(1, WLR)), 5, "high for 5 edges");
    assert_eq!(t.read(reg(1, PRDL)), 8, "period of 8 edges");
}
