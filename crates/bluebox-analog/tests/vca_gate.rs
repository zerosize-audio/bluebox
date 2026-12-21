//! The zero-cross VCA gate (`bluebox_analog::vca_gate`) in a whole voice: a dark,
//! nearly sinusoidal tone gated by an instant gain CV (attack and release 0), with the
//! gate off, on, and on with the oscillator phase reset.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::vca_gate::{GateCounts, VcaGate, ZeroCrossGate};
use bluebox_analog::voice::{Probes, Thermal, Voice, VoiceOutput, VoiceParams};
use common::{FS, db, reset_train};

const F: f64 = 110.0;
/// Longest wait for a zero crossing of the tone: half a period, and a little.
const WAIT_S: f64 = 0.5 / F + 0.000_5;

/// Gain-CV edges (s): on, off, on, off, … at phases spread over the period.
fn edges() -> Vec<f64> {
    (0..8)
        .flat_map(|k| {
            let t = 0.2 + 0.12 * f64::from(k) + 0.000_83 * f64::from(k);
            [t, t + 0.061_3]
        })
        .collect()
}

/// VCA output current of the voice over the gated phrase, and its gate's counts.
fn run(seed: u64, gate: VcaGate) -> (Vec<f64>, Option<GateCounts>) {
    let mut v = Voice::new(VoiceParams {
        seed,
        tolerances: Tolerances::typical(),
        noise: false,
        thermal: Thermal::off(),
        vca_gate: gate,
        ..VoiceParams::default()
    });
    let p = v.components().converter_a;
    let v_ws = 5.0 * p.rt * (p.ct + p.c_stray) * F;
    let n = (1.3 * FS) as usize;
    let resets = reset_train(0.001, 1.0 / F, 2e-6, n as f64 / FS);
    let e = edges();
    let gain: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / FS;
            if e.iter().filter(|&&te| te <= t).count() % 2 == 1 {
                5.0
            } else {
                0.0
            }
        })
        .collect();
    let inputs = VoiceInputs {
        cv: CvInputs {
            wave_shape_a: Signal::Const(v_ws),
            wave_select: Signal::Const(1.8),
            pulse_width_a: Signal::Const(2.5),
            balance: Signal::Const(2.0),
            // Cutoff ≈ 0.7 kHz, no resonance: a dark tone whose own slope is small.
            frequency: Signal::Const(0.6),
            resonance: Signal::Const(0.0),
            gain: Signal::Samples(&gain),
            ..CvInputs::stock()
        },
        reset: &resets,
        ..VoiceInputs::default()
    };
    // x-gate VCA: the onsets the instrument would pass on (the CV's rising edges).
    let onsets: Vec<f64> = e.iter().step_by(2).copied().collect();
    let inputs = VoiceInputs {
        onset: &onsets,
        ..inputs
    };
    let mut out = VoiceOutput::default();
    let mut pr = Probes::default();
    v.process(n, &inputs, &mut out, Some(&mut pr));
    let counts = v.vca_gate().map(ZeroCrossGate::counts);
    (pr.vca_out, counts)
}

/// Largest sample-to-sample step of `x` near each gain edge (from 1 ms before to the
/// longest wait plus 2 ms after), relative to the largest step while the note sounds
/// steadily (the tone's own steepest slope), dB.
fn steps(x: &[f64]) -> Vec<f64> {
    let d = |i: usize| (x[i] - x[i - 1]).abs();
    let at = |t: f64| (t * FS) as usize;
    let e = edges();
    let steady = e
        .chunks(2)
        .map(|w| {
            (at(w[0] + 0.02)..at(w[1] - 0.002))
                .map(d)
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max);
    e.iter()
        .map(|&t| {
            let m = (at(t - 0.001)..at(t + WAIT_S + 0.002))
                .map(d)
                .fold(0.0, f64::max);
            db(m / steady)
        })
        .collect()
}

/// Without the gate an instant gain step lands wherever the waveform is and steps the
/// output by up to the tone's amplitude: tens of times its own steepest slope. With the
/// gate every opening and closing falls on a zero crossing of the VCA's input, and the
/// step stays at the size of the tone's own slope, plus the VCA's control feedthrough
/// (a DC step of 0.3 µA typical, which is a physical property of the part and not
/// removed).
#[test]
fn gate_removes_attack_and_release_steps() {
    for seed in 1..=3 {
        let (off, none) = run(seed, VcaGate::Off);
        let (on, counts) = run(seed, VcaGate::ZeroCross);
        assert!(none.is_none());
        let c = counts.expect("gate enabled");
        let s_off = steps(&off);
        let s_on = steps(&on);
        let fmt = |s: &[f64]| {
            s.iter()
                .map(|v| format!("{v:+.1}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        eprintln!("seed {seed}: gate off steps [{}] dB", fmt(&s_off));
        eprintln!(
            "seed {seed}: gate on  steps [{}] dB ({} crossings, {} silent)",
            fmt(&s_on),
            c.crossings,
            c.silent
        );
        assert_eq!((c.crossings, c.silent), (16, 0));
        assert!(c.longest_wait as f64 / FS <= WAIT_S);
        let worst_off = s_off.iter().copied().fold(f64::MIN, f64::max);
        let worst_on = s_on.iter().copied().fold(f64::MIN, f64::max);
        assert!(worst_off > 20.0, "gate off {worst_off:.1} dB");
        assert!(worst_on < 4.0, "gate on {worst_on:.1} dB");
    }
}

/// While the gate is closed the VCA's output is exactly zero (with noise off): no
/// residual signal feedthrough and no control feedthrough.
#[test]
fn closed_gate_is_true_zero() {
    let (on, _) = run(1, VcaGate::ZeroCross);
    let (off, _) = run(1, VcaGate::Off);
    let before = (0.19 * FS) as usize;
    assert!(on[..before].iter().all(|&x| x == 0.0));
    // Stock: the residual feedthrough (−100 dB) leaks the tone.
    assert!(off[..before].iter().any(|&x| x != 0.0));
}

/// The gate shifts the whole note by its onset lag (at most half a period of the tone
/// here, well inside the longest wait) and keeps its length.
#[test]
fn note_is_shifted_not_shortened() {
    let (on, _) = run(2, VcaGate::ZeroCross);
    let e = edges();
    let half = (FS / F / 2.0) as usize + 2;
    for w in e.chunks(2) {
        let (a, b) = ((w[0] * FS) as usize, (w[1] * FS) as usize);
        let first = a + on[a..].iter().position(|&x| x != 0.0).unwrap();
        let last = b + on[b..].iter().position(|&x| x == 0.0).unwrap();
        assert!(first - a <= half, "onset lag {} samples", first - a);
        let len = (last - first) as f64;
        let want = (b - a) as f64;
        assert!((len - want).abs() <= half as f64, "{len} vs {want}");
    }
}

/// With the phase reset every note restarts the oscillator at its onset: every note
/// then waits the same stretch for its first crossing (here ≈ 4.9 ms: the 1.5 ms
/// settling time and then the restarted waveform's crossing) and starts with the same
/// waveform. The notes here differ only in where the free-running oscillator was.
#[test]
fn phase_reset_starts_every_note_alike() {
    let (on, counts) = run(3, VcaGate::XGate);
    let c = counts.expect("gate enabled");
    assert_eq!((c.crossings, c.silent), (16, 0));
    let e = edges();
    let len = (0.02 * FS) as usize;
    let starts: Vec<(usize, &[f64])> = e
        .chunks(2)
        .map(|w| {
            let a = (w[0] * FS) as usize;
            let first = a + on[a..].iter().position(|&x| x != 0.0).unwrap();
            // Compared from the onset (where the oscillator restarts), past the opening.
            let from = a + (0.006 * FS) as usize;
            (first - a, &on[from..from + len])
        })
        .collect();
    let (lag0, w0) = starts[0];
    let peak = w0.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
    for &(lag, w) in &starts[1..] {
        // Within 20 µs (42 µs for the first note): the coupling capacitor's charge differs
        // a little from note to note and moves the crossing by its offset over the
        // waveform's slope.
        // The first note (after 0.2 s of free run from power-up) opens 14 samples (36 µs)
        // after the others with the CB-SPMP oscillators; notes 2 to 8 agree within 3.
        assert!(lag.abs_diff(lag0) <= 16, "lags {lag0} and {lag}");
        assert!(
            lag.abs_diff(starts[1].0) <= 8,
            "lags {} and {lag}",
            starts[1].0
        );
        // About their means: the coupling capacitor's charge at the onset depends on
        // where the old waveform was, and its offset decays with its 75 ms time constant.
        let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        let (m, m0) = (mean(w), mean(w0));
        let diff = w
            .iter()
            .zip(w0)
            .fold(0.0f64, |acc, (a, b)| acc.max(((a - m) - (b - m0)).abs()));
        assert!(
            diff < 0.05 * peak,
            "notes differ by {:.1} %",
            100.0 * diff / peak
        );
    }
    // Without the reset the starts differ (the onsets fall at spread phases).
    let (free, _) = run(3, VcaGate::ZeroCross);
    let free_lags: Vec<usize> = e
        .chunks(2)
        .map(|w| {
            let a = (w[0] * FS) as usize;
            free[a..].iter().position(|&x| x != 0.0).unwrap()
        })
        .collect();
    assert!(free_lags.iter().max().unwrap() - free_lags.iter().min().unwrap() > 100);
}

/// The mode is a global setting flipped at run time: off → x-gate between notes gates
/// the following notes (all of them open at a crossing), x-gate → off removes it.
#[test]
fn mode_flips_at_run_time() {
    let mut v = Voice::new(VoiceParams {
        seed: 1,
        tolerances: Tolerances::typical(),
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    let p = v.components().converter_a;
    let v_ws = 5.0 * p.rt * (p.ct + p.c_stray) * F;
    let n = (1.3 * FS) as usize;
    let resets = reset_train(0.001, 1.0 / F, 2e-6, n as f64 / FS);
    let e = edges();
    let gain: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / FS;
            if e.iter().filter(|&&te| te <= t).count() % 2 == 1 {
                5.0
            } else {
                0.0
            }
        })
        .collect();
    let onsets: Vec<f64> = e.iter().step_by(2).copied().collect();
    let mut out = VoiceOutput::default();
    // In blocks; the mode flips in the gaps: on at 0.52 s (after the third note), off at
    // 1.12 s (after the last).
    let block = 4096;
    let mut k = 0;
    let mut counts_at_flip_back = None;
    while k < n {
        let m = block.min(n - k);
        let t = k as f64 / FS;
        if v.vca_gate().is_none() && (0.52..1.12).contains(&t) {
            v.set_vca_gate(VcaGate::XGate);
        }
        if t >= 1.12 && counts_at_flip_back.is_none() {
            counts_at_flip_back = v.vca_gate().map(ZeroCrossGate::counts);
            v.set_vca_gate(VcaGate::Off);
        }
        let (t0, t1) = (t, (k + m) as f64 / FS);
        let rs: Vec<_> = resets
            .iter()
            .copied()
            .filter(|r| r.time >= t0 && r.time < t1)
            .collect();
        let os: Vec<f64> = onsets
            .iter()
            .copied()
            .filter(|&o| o >= t0 && o < t1)
            .collect();
        let inputs = VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Const(v_ws),
                wave_select: Signal::Const(1.8),
                pulse_width_a: Signal::Const(2.5),
                balance: Signal::Const(2.0),
                frequency: Signal::Const(0.6),
                resonance: Signal::Const(0.0),
                gain: Signal::Samples(&gain[k..k + m]),
                ..CvInputs::stock()
            },
            reset: &rs,
            onset: &os,
            ..VoiceInputs::default()
        };
        v.process(m, &inputs, &mut out, None);
        k += m;
    }
    // The last five notes open and close under the gate, each at a crossing.
    let c = counts_at_flip_back.expect("gate on until 1.12 s");
    assert_eq!((c.crossings, c.silent), (10, 0));
    assert!(v.vca_gate().is_none() && v.phase_reset().is_none());
}
