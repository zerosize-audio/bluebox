//! Timers: `PWM_OUT` edge timestamps, `WDTH_CAP` and `EXT_CLK`.

mod common;

use adsp2191::Source;
use adsp2191::TimerEvent;
use adsp2191::timer::cfg;
use common::{Inputs, Rig, irq_bit};

const T0: u16 = 0x200;

fn ev(cycle: u64, level: bool) -> TimerEvent {
    TimerEvent {
        cycle,
        timer: 0,
        level,
    }
}

#[test]
fn pwm_out_edges_are_exact() {
    let mut r = Rig::new(Inputs::default());
    r.wr(
        5,
        T0 + 1,
        cfg::PWM_OUT | cfg::PULSE_HI | cfg::PERIOD_CNT | cfg::IRQ_ENA,
    );
    r.wr(5, T0 + 4, 10); // period
    r.wr(5, T0 + 5, 0);
    r.wr(5, T0 + 7, 0);
    r.wr(5, T0 + 6, 4); // width low word commits
    r.wr(5, T0, 0x0100); // TIMEN0 after HCLK 0
    let mut irqs = Vec::new();
    for _ in 0..40 {
        if r.tick() & irq_bit(Source::Timer0) != 0 {
            irqs.push(r.hclk);
            r.wr(5, T0, 1); // clear TIMIL0
        }
    }
    // Counter starts 3 HCLK after TIMEN (HWR p12-3); high for 4, period 10.
    let want = vec![
        ev(3, true),
        ev(7, false),
        ev(13, true),
        ev(17, false),
        ev(23, true),
        ev(27, false),
        ev(33, true),
        ev(37, false),
    ];
    assert_eq!(r.p.timers.events(), want.as_slice());
    assert_eq!(irqs, vec![13, 23, 33], "TIMIL at the end of each period");
    // Disabling drives the pin low regardless of PULSE_HI (HWR p12-8).
    r.wr(5, T0, 0x0200);
    assert!(!r.p.timers.pins()[0]);
}

#[test]
fn pwm_out_active_low_single_pulse() {
    let mut r = Rig::new(Inputs::default());
    r.wr(5, T0 + 8 + 1, cfg::PWM_OUT | cfg::IRQ_ENA); // timer 1, PERIOD_CNT = 0
    r.wr(5, T0 + 8 + 4, 100);
    r.wr(5, T0 + 8 + 6, 5);
    r.wr(5, T0, 0x0400); // TIMEN1 through the shared status register
    for _ in 0..20 {
        r.tick();
    }
    let ev1: Vec<_> =
        r.p.timers
            .events()
            .iter()
            .map(|e| (e.cycle, e.timer, e.level))
            .collect();
    // Active low: the pin is already low (idle) at start, rises after the pulse.
    assert_eq!(ev1, vec![(8, 1, true)]);
    assert!(!r.p.timers.enabled(1), "single pulse stops the timer");
    assert_eq!(r.rd(5, T0 + 8) & 0x2, 0x2, "TIMIL1 set");
}

#[test]
fn pwm_plausibility_error() {
    let mut r = Rig::new(Inputs::default());
    r.wr(5, T0 + 1, cfg::PWM_OUT | cfg::PERIOD_CNT);
    r.wr(5, T0 + 4, 4);
    r.wr(5, T0 + 6, 4); // width == period
    r.wr(5, T0, 0x0100);
    r.tick();
    assert_eq!(r.rd(5, T0) & 0x11, 0);
    r.tick();
    assert_eq!(
        r.rd(5, T0) & 0x11,
        0x11,
        "OVF_ERR0 and TIMIL0 after two HCLK"
    );
    assert!(r.p.timers.events().is_empty());
}

#[test]
fn width_capture() {
    let mut r = Rig::new(Inputs::default());
    r.wr(
        5,
        T0 + 1,
        cfg::WDTH_CAP | cfg::PULSE_HI | cfg::PERIOD_CNT | cfg::IRQ_ENA,
    );
    r.wr(5, T0, 0x0100);
    for _ in 0..5 {
        r.tick();
    }
    // Square wave: 7 HCLK high, 5 low.
    let mut irq_at = Vec::new();
    for k in 0..40u64 {
        r.b.tmr[0] = k % 12 < 7;
        if r.tick() & irq_bit(Source::Timer0) != 0 {
            irq_at.push(k);
        }
    }
    assert_eq!(r.rd(5, T0 + 6), 7, "width");
    assert_eq!(r.rd(5, T0 + 4), 12, "period");
    assert_eq!(irq_at.len(), 1, "registers sticky while TIMIL is pending");
    // New duty cycle; acknowledging each interrupt lets the next capture through.
    r.wr(5, T0, 1);
    for k in 40..64u64 {
        r.b.tmr[0] = k % 12 < 3;
        if r.tick() & irq_bit(Source::Timer0) != 0 {
            r.wr(5, T0, 1);
        }
    }
    assert_eq!(r.rd(5, T0 + 6), 3);
    assert_eq!(r.rd(5, T0 + 4), 12);
}

#[test]
fn ext_clk_counts_rising_edges() {
    let mut r = Rig::new(Inputs::default());
    r.wr(5, T0 + 16 + 1, cfg::EXT_CLK | cfg::IRQ_ENA);
    r.wr(5, T0 + 16 + 4, 3);
    r.wr(5, T0 + 16 + 6, 0);
    r.wr(5, T0, 0x1000); // TIMEN2
    for _ in 0..4 {
        r.tick();
    }
    let mut irqs = 0;
    for k in 0..40 {
        r.b.tmr[2] = k % 4 < 2;
        if r.tick() & irq_bit(Source::Timer2) != 0 {
            irqs += 1;
            r.wr(5, T0, 4);
        }
    }
    // Ten rising edges: the first loads, then every third edge reaches 0xFFFF_FFFE.
    assert_eq!(irqs, 3);
}
