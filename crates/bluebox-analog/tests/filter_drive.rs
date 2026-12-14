//! VCF character under drive and resonance: the pin-15 level plan (analog mix against
//! DAC2), distortion against input level, resonance peak and its squelch by a loud
//! input, bass under resonance, self-oscillation against cutoff, and the last cell's
//! swing limit.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

mod common;

use bluebox_analog::filter::{Filter, FilterParams};
use bluebox_analog::physics::T_REF_CURTIS;
use bluebox_analog::rng::Rng;
use bluebox_analog::tolerance::{Draw, Tolerances};
use common::{FS, db, tone};
use std::f64::consts::TAU;
use std::fmt::Write as _;

/// The FM-amount pin at the firmware's "off" level.
const MOD_OFF: f64 = -0.234;
/// Pin-15 peak of a full-scale analog waveform (0.35 V p-p).
const MIX_PEAK: f64 = 0.175;
/// Resonance CVs for the panel's RES 0, 50 and 100 (the firmware's two-slope table).
const RES_0_50_100: [f64; 3] = [0.0, 1.95, 5.0];

fn filter() -> Filter {
    let mut d = Draw::new(Rng::new(11), Tolerances::nominal());
    let p = FilterParams::draw(&mut d, 12.0, -5.0);
    Filter::new(p, FS, T_REF_CURTIS, T_REF_CURTIS, false)
}

/// Fundamental amplitude and THD (harmonics 2–9) of the output for a pin-15 sine of
/// `amp` about `dc` at `freq`, after settling.
fn sine_run(freq: f64, amp: f64, dc: f64, v_freq: f64, v_res: f64) -> (f64, f64) {
    let mut f = filter();
    let settle = ((0.05 * FS) as usize).max((6.0 * FS / freq) as usize);
    let periods = (freq * 0.02).ceil().max(8.0);
    let n = (periods * FS / freq).round() as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..settle + n {
        let x = amp.mul_add((TAU * freq * i as f64 / FS).sin(), dc);
        let y = f.step(x, v_freq, v_res, MOD_OFF, 0.0, true, [0.0; 4]);
        if i >= settle {
            out.push(y);
        }
    }
    let fund = tone(&out, freq, FS);
    let h: f64 = (2..10)
        .map(|k| tone(&out, freq * f64::from(k), FS).powi(2))
        .sum();
    (fund, h.sqrt() / fund)
}

fn pole_hz(v_freq: f64) -> f64 {
    let mut f = filter();
    f.step(0.0, v_freq, 0.0, 0.0, 0.0, true, [0.0; 4]);
    f.cutoff_hz()
}

#[test]
fn dac2_full_scale_drives_the_filter_like_an_analog_oscillator() {
    // The firmware sends osc 3/4 at level 100 to DAC2 at full scale (±2.83 V through the
    // unity-gain reconstruction filter) and the manual treats all four oscillators as
    // peers: DAC2 full scale must reach pin 15 at about an analog waveform's level.
    let f = filter();
    let analog = f.pin15(1.0, 0.0, 0.0) / 2.0;
    let dac2 = f.pin15(0.0, 2.0 * std::f64::consts::SQRT_2, 0.0);
    eprintln!(
        "pin 15: analog full scale ±{:.0} mV, DAC2 full scale ±{:.0} mV ({:+.1} dB)",
        analog * 1e3,
        dac2 * 1e3,
        db(dac2 / analog)
    );
    assert!((analog / MIX_PEAK - 1.0).abs() < 0.02, "{analog}");
    assert!(db(dac2 / analog).abs() < 4.0, "{}", db(dac2 / analog));
}

#[test]
fn hot_input_saturates_the_first_cells() {
    // Tone one octave below the pole (where the first cells see the most differential
    // drive), filter at 0 V (1.59 kHz pole), no resonance.
    let fc = pole_hz(0.0);
    let levels = [0.05, 0.1, MIX_PEAK, 0.4, 0.6, 1.0];
    let thd: Vec<f64> = levels
        .iter()
        .map(|&a| sine_run(fc / 2.0, a, 0.0, 0.0, 0.0).1)
        .collect();
    let mut line = String::from("THD at fc/2 vs pin-15 peak:");
    for (a, t) in levels.iter().zip(&thd) {
        write!(line, " {a} V {:.3} %", t * 100.0).unwrap();
    }
    eprintln!("{line}");
    for w in thd.windows(2) {
        assert!(w[1] > w[0], "{thd:?}");
    }
    // One analog oscillator is clean, the whole mix (analog plus DAC2 at full scale,
    // ±0.4 V) is audibly driven, and twice that is gritty.
    assert!(thd[2] < 0.002, "{thd:?}");
    assert!(thd[3] > 2.0 * thd[2], "{thd:?}");
    assert!(thd[5] > 0.01, "{thd:?}");
}

/// Resonant peak (dB over the pass band) and its frequency, for a pin-15 sine of `amp`.
fn peak(amp: f64, v_res: f64) -> (f64, f64) {
    let fc = pole_hz(0.0);
    let pass = sine_run(fc / 30.0, amp, 0.0, 0.0, v_res).0;
    let (fr, g) = (0..16)
        .map(|k| {
            let fr = fc * 0.5 * 2f64.powf(f64::from(k) / 16.0);
            (fr, sine_run(fr, amp, 0.0, 0.0, v_res).0)
        })
        .fold((0.0, 0.0), |b, x| if x.1 > b.1 { x } else { b });
    (db(g / pass), fr)
}

#[test]
fn loud_input_squelches_the_resonance() {
    // Small signals: the peak grows with RES up to the oscillation point. A full-scale
    // waveform saturates the resonance pair and the first cell, so the same RES gives a
    // much lower peak at a lower frequency (the familiar "squelch" of OTA filters).
    let mut prev = -100.0;
    let mut line = String::from("resonant peak (small / full scale):");
    for v_res in [1.0, 1.95, 2.81, 3.5, 3.9] {
        let (small, f_small) = peak(0.01, v_res);
        let (loud, f_loud) = peak(MIX_PEAK, v_res);
        write!(
            line,
            " | {v_res} V: {small:+.1} dB @ {f_small:.0} Hz / {loud:+.1} dB @ {f_loud:.0} Hz"
        )
        .unwrap();
        assert!(small > prev, "{line}");
        assert!(loud <= small + 0.1, "{line}");
        prev = small;
        if v_res >= 3.5 {
            assert!(small - loud > 6.0, "{line}");
            assert!(f_loud < f_small, "{line}");
        }
    }
    eprintln!("{line}");
    assert!(prev > 15.0, "{line}");
}

#[test]
fn bass_survives_resonance() {
    // CEM3396: pass-band output constant from no to full resonance (0 ± 2 dB). The
    // resonance pair amplifies output minus input, so a 50 Hz full-scale waveform keeps
    // its level at RES 50 and 100 (where the filter also self-oscillates above it).
    for v_freq in [0.0, -1.0] {
        let b: Vec<f64> = RES_0_50_100
            .iter()
            .map(|&r| sine_run(50.0, MIX_PEAK, MIX_PEAK, v_freq, r).0)
            .collect();
        eprintln!(
            "bass (50 Hz) at {:.0} Hz pole: RES 50 {:+.2} dB, RES 100 {:+.2} dB",
            pole_hz(v_freq),
            db(b[1] / b[0]),
            db(b[2] / b[0])
        );
        assert!(db(b[1] / b[0]).abs() < 1.0 && db(b[2] / b[0]).abs() < 2.0);
    }
}

/// Self-oscillation (frequency, output rms) at RES +5 V, from a small kick.
fn oscillation(v_freq: f64) -> (f64, f64) {
    let mut f = filter();
    let secs = (60.0 / pole_hz(v_freq)).max(0.25);
    let n = (secs * FS) as usize;
    let keep = n / 3;
    let mut tail = Vec::with_capacity(keep);
    for i in 0..n {
        let kick = if i < 40 { 0.05 } else { 0.0 };
        let y = f.step(kick, v_freq, 5.0, MOD_OFF, 0.0, true, [0.0; 4]);
        if i >= n - keep {
            tail.push(y);
        }
    }
    let m = common::mean(&tail);
    let cross: Vec<f64> = tail
        .windows(2)
        .enumerate()
        .filter(|(_, w)| w[0] < m && w[1] >= m)
        .map(|(i, w)| i as f64 + (m - w[0]) / (w[1] - w[0]))
        .collect();
    let freq = match cross.as_slice() {
        [first, .., last] => (cross.len() - 1) as f64 * FS / (last - first),
        _ => 0.0,
    };
    (freq, common::ac_rms(&tail))
}

#[test]
fn self_oscillation_tracks_the_cutoff() {
    // Constant amplitude across the audio range (the data sheet's constant output
    // level), a sine a fixed fraction below the pole, with the amplitude falling off
    // only near the top where the node capacitances add phase.
    let (_, a0) = oscillation(0.0);
    let mut line = String::from("self-oscillation:");
    for v_freq in [2.0, 1.0, 0.0, -1.0, -1.5, -2.0] {
        let fp = pole_hz(v_freq);
        let (fr, a) = oscillation(v_freq);
        write!(
            line,
            " | pole {fp:.0} Hz: {fr:.0} Hz ({:.3}), {a:.2} V rms",
            fr / fp
        )
        .unwrap();
        assert!((0.72..0.9).contains(&(fr / fp)), "{line}");
        if v_freq >= -1.0 {
            assert!(db(a / a0).abs() < 1.0, "{line}");
        } else {
            assert!((-6.0..0.5).contains(&db(a / a0)), "{line}");
        }
    }
    eprintln!("{line}");
}

#[test]
fn last_cell_swing_limits_a_hot_resonant_output() {
    // A saw of ±0.6 V at pin 15 with full resonance drives the ×70 node to its
    // compliance: the output stops at the cell's limit (≈ 6.4 V, inverted) and at the
    // buffer's negative rail, and the loop sees the clipped node.
    let mut f = filter();
    let (lo_rail, _) = f.params().out_rails;
    let (cell_lo, _) = f.params().cell4_rails;
    let cell_top = f.params().v_out_q - f.params().out_gain * cell_lo;
    let n = (0.2 * FS) as usize;
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for i in 0..n {
        let ph = (600.0 * i as f64 / FS).fract();
        let x = 0.6 * 2.0f64.mul_add(-ph, 1.0);
        let y = f.step(x, 0.0, 5.0, MOD_OFF, 0.0, true, [0.0; 4]);
        if i > n / 2 {
            lo = lo.min(y);
            hi = hi.max(y);
        }
    }
    eprintln!("hot resonant saw: output {lo:.2} … {hi:.2} V (cell limit {cell_top:.2} V)");
    assert!(hi < cell_top + 0.3 && hi > cell_top - 0.5, "{hi}");
    assert!(lo > lo_rail - 0.1, "{lo}");
}
