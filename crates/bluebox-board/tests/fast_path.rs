//! The cycle-exact engine's quiet-run shortcut
//! ([`bluebox_board::dsp_side::DspRunner::fast`]) against its reference path that ticks
//! every peripheral on every HCLK edge: the same firmware run both ways must agree on
//! everything observable. Skipped when the private firmware is not available. (The
//! transaction-level engine is compared with the exact one in `fast_engine.rs`.)

use bluebox_board::{BoardParams, Engine, Machine, Time};

fn state(b: &mut Machine) -> String {
    let dac = b.dsp_mut().side_mut().codec.codec.take_dac_tap();
    let d = b.dsp();
    let c = &d.chip;
    let core = &c.core;
    let mem = core.mem().iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &w| {
        (h ^ u64::from(w)).wrapping_mul(0x0100_0000_01B3)
    });
    let now = c.cycle();
    let p = c.periph();
    let io: Vec<u16> = (0..8u8)
        .flat_map(|page| (0..0x400u16).map(move |a| (page, a)))
        .map(|(page, a)| p.io_peek(page, a, now))
        .collect();
    let codec = b.codec();
    format!(
        "{} {} {:05x} {:?} {:?} {:?} {:?} {:?} {mem:x} {io:?} {dac:?} {} {} {:?} {:?} {:?} {} {}",
        d.steps,
        now,
        core.pc(),
        core.stats(),
        c.stats,
        core.regs_bank(false),
        core.regs_bank(true),
        core.dag_bank(false),
        codec.edges(),
        codec.frames,
        codec.codec.registers(),
        d.timer_pins(),
        d.range_pins(),
        b.spi_log().len(),
        b.timer_edges().len(),
    )
}

#[test]
#[ignore = "about 15 seconds of wall time: run with --release -- --ignored"]
fn fast_path_matches_reference_path() {
    let boards = [true, false].map(|fast| {
        Machine::from_private(BoardParams {
            engine: Engine::Exact,
            ..BoardParams::default()
        })
        .expect("firmware parses")
        .map(|mut b| {
            b.dsp_mut().fast = fast;
            b.dsp_mut().side_mut().codec.codec.set_dac_tap(true);
            b
        })
    });
    let [Some(mut fast), Some(mut slow)] = boards else {
        return;
    };
    let mut t: f64 = 0.0;
    while t < 1_700.0 {
        t += 2.5;
        if (t - 1_500.0).abs() < 1e-9 {
            // Program change and notes over MIDI: SPI traffic, voice CV updates.
            for b in [&mut fast, &mut slow] {
                b.midi_send(&[0xC0, 0x05, 0x90, 0x40, 0x64]);
            }
        }
        fast.run_until(Time::from_ms(t));
        slow.run_until(Time::from_ms(t));
        assert_eq!(state(&mut fast), state(&mut slow), "diverged by {t} ms");
    }
    assert_eq!(fast.spi_log(), slow.spi_log());
    assert_eq!(fast.timer_edges(), slow.timer_edges());
    assert_eq!(fast.midi_out(), slow.midi_out());
    let (q, n) = (fast.dsp().quiet_cycles, fast.dsp().steps);
    assert!(q * 10 > n * 9, "only {q} of {n} cycles ran quietly");
}
