//! The "extended headroom" output staging ([`Headroom::Analog`]): the VCA's output
//! stage limits softly below the codec's ADC1 full scale, so the codec is not hit, while
//! levels below the knee pass exactly as in the stock staging.
//!
//! The VCA and the return path are driven directly with a filter-output pin voltage (a
//! band-limited saw or pulse about the pin's 2.6 V quiescent level) so the drive can go
//! far beyond what one oscillator through the filter gives.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

mod common;

use ad1836::dsp::{Clipper, Decimator, Oversampling};
use common::lattice::{pick_fc, power_spectrum, split};
use common::{FS, db};
use bluebox_analog::output::OutputStage;
use bluebox_analog::physics::T_REF_CURTIS;
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::vca::{HEADROOM_CEILING_A, HEADROOM_ONSET, Headroom, SoftLimit, Vca};
use bluebox_analog::voice::{Supplies, VoiceComponents};
use std::fmt::Write as _;

/// AD1836 ADC full scale: 2.18 V rms differential.
const ADC_FS_PEAK: f64 = 2.18 * std::f64::consts::SQRT_2;
/// Filter-output pin quiescent level, V.
const V_Q: f64 = 2.6;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Wave {
    Saw,
    /// Pulse of the given duty cycle.
    Pulse(f64),
}

/// A unit's VCA (full gain, panned to pin 26) and return path; the ADC1 input over `n`
/// samples for a pin waveform of fundamental `f` and peak deviation `amp` V, band-limited
/// at 60 kHz (as the mixer path and the filter deliver it).
fn run(seed: u64, headroom: Headroom, wave: Wave, f: f64, amp: f64, n: usize) -> Vec<f64> {
    let comp = VoiceComponents::draw(seed, Tolerances::typical(), Supplies::NOMINAL);
    let mut vca = Vca::new(comp.vca, FS, T_REF_CURTIS, false);
    vca.set_headroom(headroom);
    let mut out = OutputStage::new(comp.output, FS, 300.0, None);
    let kmax = (60e3 / f) as usize;
    // Fourier series of a zero-mean saw (peak 1) or pulse (peak-to-peak 2).
    let coef: Vec<(f64, f64)> = (1..=kmax)
        .map(|k| {
            let kf = k as f64;
            match wave {
                Wave::Saw => (2.0 / (std::f64::consts::PI * kf), 0.0),
                Wave::Pulse(d) => {
                    let a = 2.0 / (std::f64::consts::PI * kf);
                    (
                        a * (std::f64::consts::TAU * kf * d).sin(),
                        a * (1.0 - (std::f64::consts::TAU * kf * d).cos()),
                    )
                }
            }
        })
        .collect();
    // Peak of the series, to scale it to `amp`.
    let shape = |t: f64| -> f64 {
        coef.iter()
            .enumerate()
            .map(|(k, &(s, c))| {
                let ph = std::f64::consts::TAU * (k + 1) as f64 * f * t;
                s.mul_add(ph.sin(), c * ph.cos())
            })
            .sum()
    };
    let probe = 4096;
    let pk = (0..probe)
        .map(|i| shape(f64::from(i) / (f64::from(probe) * f)).abs())
        .fold(0.0, f64::max);
    // A gentle fade-in so the coupling capacitor's step response stays small.
    let ramp = (0.01 * FS) as usize;
    (0..n)
        .map(|i| {
            let fade = (i as f64 / ramp as f64).min(1.0);
            let v = (amp * fade / pk).mul_add(shape(i as f64 / FS), V_Q);
            let o = vca.step(v, 5.0, 0.0, 0.0);
            out.step(-o.left).adc_diff
        })
        .collect()
}

/// Largest excursion about the mean over the second half.
fn excursion(x: &[f64]) -> f64 {
    let t = &x[x.len() / 2..];
    let m = t.iter().sum::<f64>() / t.len() as f64;
    t.iter().fold(0.0f64, |a, &s| a.max((s - m).abs()))
}

/// Stock-staging ADC1 peak per volt of pin deviation (small-signal, unit `seed`).
fn stock_gain(seed: u64) -> f64 {
    let x = run(seed, Headroom::Stock, Wave::Saw, 1000.0, 0.2, 40_000);
    excursion(&x) / 0.2
}

#[test]
fn knee_is_exact_below_its_onset_and_smooth_above() {
    let l = SoftLimit::new(0.7, 1.0);
    for i in 0..=700 {
        let x = f64::from(i) * 1e-3;
        assert_eq!(l.curve(x).to_bits(), x.to_bits());
        assert_eq!(l.curve(-x).abs().to_bits(), x.to_bits());
    }
    let mut prev = l.curve(0.7);
    let mut slope_prev = 1.0;
    for i in 1..6_000 {
        let x = f64::from(i).mul_add(1e-3, 0.7);
        let y = l.curve(x);
        let slope = (y - prev) / 1e-3;
        // (Monotone to rounding: L(x) = x + residual cancels ~x·ulp.)
        assert!(
            y >= prev - 1e-14 && y < 1.0,
            "monotone below the ceiling at {x}"
        );
        assert!(slope <= slope_prev + 1e-9, "concave at {x}");
        assert!((l.curve(-x) + y).abs() < 1e-15, "odd at {x}");
        (prev, slope_prev) = (y, slope);
    }
    // Continuous slope at the onset, 1 − 1/e of the headroom one knee width past it.
    assert!((l.curve(0.7 + 1e-6) - (0.7 + 1e-6)).abs() < 1e-11);
    assert!((l.curve(1.0) - (0.7 + 0.3 * (1.0 - (-1.0f64).exp()))).abs() < 1e-12);
    // The ADAA'd process passes samples inside the onset untouched.
    let mut p = SoftLimit::new(0.7, 1.0);
    for i in 0..1000 {
        let x = 0.69 * (f64::from(i) * 0.37).sin();
        assert_eq!(p.process(x).to_bits(), x.to_bits());
    }
}

#[test]
fn onset_and_ceiling_sit_below_adc_full_scale() {
    // The ceiling is −1 dBFS and the onset −4 dBFS through the nominal return path.
    let ceil_v = HEADROOM_CEILING_A * 2.0 * 8.2e3;
    assert!((db(ceil_v / ADC_FS_PEAK) + 1.0).abs() < 1e-9);
    assert!((db(ceil_v * HEADROOM_ONSET / ADC_FS_PEAK) + 4.0).abs() < 0.02);
    for seed in 1..=4 {
        let g = stock_gain(seed);
        let mut line = format!("seed {seed}:");
        let mut prev = 0.0;
        for over_db in [-12.0, -6.0, -4.5, -3.0, -1.0, 0.0, 3.0, 6.0, 9.5, 12.0] {
            let amp = ADC_FS_PEAK * 10f64.powf(over_db / 20.0) / g;
            let stock = excursion(&run(seed, Headroom::Stock, Wave::Saw, 1000.0, amp, 40_000));
            let new = excursion(&run(seed, Headroom::Analog, Wave::Saw, 1000.0, amp, 40_000));
            let (sd, nd) = (db(stock / ADC_FS_PEAK), db(new / ADC_FS_PEAK));
            write!(
                line,
                " | {over_db:+} dB: stock {sd:+.2}, analog {nd:+.2} dBFS"
            )
            .unwrap();
            if over_db <= -4.5 {
                // Below the onset (with margin for the unit's R_f) the level stays: the
                // stock core's input saturation, which the headroom staging does not
                // have, compresses by < 0.03 dB there.
                assert!((nd - sd).abs() < 0.05, "{over_db}: {nd} vs {sd}");
            }
            // The codec is never reached, and the limit is monotone. (The decimated
            // residual's band limit lets the peaks overshoot the −1 dBFS ceiling by a few
            // tenths of a dB at the top of the range; +9.5 dB is as far as the filter
            // output's swing can drive the VCA.)
            assert!(nd < -0.3, "{over_db} dB over: {nd:.2} dBFS");
            assert!(new >= prev);
            prev = new;
            if over_db >= 3.0 {
                assert!(nd > -1.6, "ceiling too low: {nd:.2} dBFS");
                // The stock staging overloads the codec there.
                assert!(sd > 0.0);
            }
        }
        eprintln!("{line}");
    }
}

#[test]
fn twelve_db_over_full_scale_never_reaches_the_adc() {
    for seed in 1..=4 {
        let g = stock_gain(seed);
        let amp = ADC_FS_PEAK * 4.0 / g;
        for wave in [Wave::Saw, Wave::Pulse(0.5), Wave::Pulse(0.1)] {
            for f in [55.0, 440.0, 3520.0] {
                let x = run(seed, Headroom::Analog, wave, f, amp, 60_000);
                let pk = x[x.len() / 4..].iter().fold(0.0f64, |a, &s| a.max(s.abs()));
                assert!(
                    pk < 0.95 * ADC_FS_PEAK,
                    "seed {seed} {wave:?} {f} Hz: {:.2} dBFS",
                    db(pk / ADC_FS_PEAK)
                );
            }
        }
    }
}

/// In-band alias of a hot waveform through the limiter, at the codec's 48 kHz output
/// (its own decimation filter), relative to the wanted (harmonic) power, and the worst
/// single alias line; the stock staging's codec clip for comparison.
fn alias(headroom: Headroom, wave: Wave, over_db: f64) -> (f64, f64) {
    let seed = 1;
    let g = stock_gain(seed);
    let n48 = 1usize << 15;
    // Skip 0.85 s: the coupling capacitor's settling (τ = 75 ms) shifts a clipped
    // waveform's crossings, which spreads the harmonics into sidebands.
    let pad = 20_480;
    let f = pick_fc(1000.0, 1.0, 8);
    let amp = ADC_FS_PEAK * 10f64.powf(over_db / 20.0) / g;
    let x = run(seed, headroom, wave, f, amp, (n48 + 2 * pad) * 8);
    let mut dec = Decimator::new(Oversampling::X8);
    let mut clip = Clipper::new();
    let y: Vec<f64> = x
        .iter()
        .filter_map(|&v| dec.push(clip.process(v / ADC_FS_PEAK)))
        .collect();
    let sp = split(
        &power_spectrum(&y[2 * pad..2 * pad + n48]),
        48_000.0,
        f,
        20.0,
        20_000.0,
    );
    (sp.alias_dbc(), sp.worst_dbc())
}

#[test]
fn hot_saw_and_pulse_through_the_limiter_do_not_alias() {
    let mut worst: f64 = -300.0;
    for wave in [Wave::Saw, Wave::Pulse(0.5), Wave::Pulse(0.1)] {
        for over_db in [0.0, 6.0, 12.0] {
            let (a, w) = alias(Headroom::Analog, wave, over_db);
            let (sa, sw) = alias(Headroom::Stock, wave, over_db);
            eprintln!(
                "{wave:?} {over_db:+} dB: analog alias {a:.1} dBc (worst line {w:.1}); \
                 stock codec clip {sa:.1} dBc (worst line {sw:.1})"
            );
            worst = worst.max(a);
        }
    }
    assert!(worst < -90.0, "alias {worst:.1} dBc");
}
