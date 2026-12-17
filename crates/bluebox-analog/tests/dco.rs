//! Waveform converter: ramp slope, range switch, reset recovery, shapes, sub-sample
//! timing and alias suppression.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::dco::{ConverterEvent, ConverterParams, WaveConverter};
use bluebox_analog::physics::{ZERO_CELSIUS, kelvin};
use bluebox_analog::rng::Rng;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::{Draw, Tolerances};
use bluebox_analog::voice::{Probes, Thermal, Voice, VoiceOutput, VoiceParams};
use common::{FS, db, reset_train, tone};

const H: f64 = 1.0 / FS;

fn converter() -> WaveConverter {
    let mut d = Draw::new(Rng::new(5), Tolerances::nominal());
    WaveConverter::new(ConverterParams::draw(&mut d, 12.0), kelvin(25.0))
}

fn quiet_voice(seed: u64, tol: Tolerances) -> Voice {
    Voice::new(VoiceParams {
        seed,
        tolerances: tol,
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    })
}

/// Discharges the capacitor, then measures the free-running slope.
fn slope(c: &mut WaveConverter, v_ws: f64) -> f64 {
    c.advance(H, v_ws, 0.0, &[(0.0, ConverterEvent::Timer(true))]);
    for _ in 0..3 {
        c.advance(H, v_ws, 0.0, &[]);
    }
    c.advance(H, v_ws, 0.0, &[(0.0, ConverterEvent::Timer(false))]);
    for _ in 0..4 {
        c.advance(H, v_ws, 0.0, &[]);
    }
    let a = c.ct_voltage();
    for _ in 0..20 {
        c.advance(H, v_ws, 0.0, &[]);
    }
    (c.ct_voltage() - a) / (20.0 * H)
}

#[test]
fn ramp_slope_is_current_over_capacitance() {
    let mut c = converter();
    let p = *c.params();
    for v in [0.5, 1.0, 2.0] {
        let s = slope(&mut c, v);
        let want = v / (p.rt * (p.ct + p.c_stray));
        eprintln!("V_ws {v} V: slope {s:.1} V/s, I/C {want:.1} V/s");
        // Mirror Early effect at ~1 V on the capacitor: < 2 %.
        assert!((s / want - 1.0).abs() < 0.02, "{s} vs {want}");
    }
}

#[test]
fn range_switch_multiplies_the_current() {
    let mut c = converter();
    let lo = slope(&mut c, 0.5);
    c.advance(H, 0.5, 0.0, &[(0.0, ConverterEvent::Range(true))]);
    for _ in 0..40 {
        c.advance(H, 0.5, 0.0, &[]);
    }
    let hi = slope(&mut c, 0.5);
    let p = *c.params();
    // 100 k ∥ (22 k + switch): ≈ 5.5 ×.
    let want = 1.0 + p.rt / p.rt_switched;
    eprintln!("range ratio {:.3} (resistor ratio {want:.3})", hi / lo);
    assert!((hi / lo / want - 1.0).abs() < 0.02, "{} vs {want}", hi / lo);
}

/// Runs `n` samples with timer edges at absolute times (s); returns the capacitor
/// voltage at the end of each sample.
fn run_edges(c: &mut WaveConverter, v_ws: f64, edges: &[(f64, bool)], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t0 = i as f64 * H;
            let ev: Vec<(f64, ConverterEvent)> = edges
                .iter()
                .filter(|(t, _)| (t0..t0 + H).contains(t))
                .map(|&(t, hi)| (t - t0, ConverterEvent::Timer(hi)))
                .collect();
            c.advance(H, v_ws, 0.0, &ev);
            c.ct_voltage()
        })
        .collect()
}

#[test]
fn reset_discharges_the_capacitor() {
    let mut c = converter();
    let ct = run_edges(
        &mut c,
        1.0,
        &[(1000.1 * H, true), (1000.1 * H + 2e-6, false)],
        1010,
    );
    let v0 = ct[999];
    let v_min = ct[1000..].iter().copied().fold(f64::INFINITY, f64::min);
    eprintln!("2 µs reset from {v0:.3} V: minimum {:.2} mV", v_min * 1e3);
    assert!(v0 > 2.0, "{v0}");
    // The saturated transistor leaves V_CE(sat) ≈ V_T·ln(1 + 1/β_R) at near-zero I_C.
    assert!((0.005..0.05).contains(&v_min), "{v_min}");
}

#[test]
fn reset_recovery_time() {
    // After a 2 µs pulse the ramp restarts as if from the V_CE(sat) floor once the
    // transistor's stored base charge is gone: compare the time the ramp needs to reach
    // 0.5 V after the falling edge with a ramp starting from rest.
    let v_ws = 1.0;
    let cross = |ct: &[f64], from: usize, level: f64| {
        let i = (from..ct.len())
            .find(|&i| ct[i] >= level)
            .expect("crosses the level");
        let prev = if i == 0 { 0.0 } else { ct[i - 1] };
        (i as f64 - 1.0) * H + (level - prev) / (ct[i] - prev) * H
    };
    let fresh = run_edges(&mut converter(), v_ws, &[], 200);
    let t_fall = 1000.3 * H + 2e-6;
    let ct = run_edges(
        &mut converter(),
        v_ws,
        &[(1000.3 * H, true), (t_fall, false)],
        1100,
    );
    let floor = ct[1001];
    let t_after = cross(&ct, 1001, 0.1) - t_fall;
    // A delay-free restart from the floor follows the fresh ramp from that voltage on.
    let delay = t_after - (cross(&fresh, 0, 0.1) - cross(&fresh, 0, floor));
    eprintln!(
        "restart delay after the pulse {:.3} µs (floor {:.1} mV)",
        delay * 1e6,
        floor * 1e3
    );
    assert!(delay.abs() < 1.0e-6, "{delay}");
}

#[test]
fn waveform_shapes() {
    // Peak 5 V (V_ws = 5 V·R·C·f): the slope output is a triangle; peak 2.5 V: a saw.
    let f = 200.0;
    let shape = |v_peak: f64| {
        let mut v = quiet_voice(2, Tolerances::nominal());
        let p = v.components().converter_a;
        let v_ws = v_peak * p.rt * (p.ct + p.c_stray) * f;
        let n = (0.03 * FS) as usize;
        let edges = reset_train(0.005, 1.0 / f, 2e-6, n as f64 * H);
        let inputs = VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Const(v_ws),
                wave_select: Signal::Const(4.0),
                pulse_width_a: Signal::Const(-1.0),
                balance: Signal::Const(5.0),
                ..CvInputs::stock()
            },
            reset: &edges,
            ..VoiceInputs::default()
        };
        let mut out = VoiceOutput::default();
        let mut pr = Probes::default();
        v.process(n, &inputs, &mut out, Some(&mut pr));
        // One period after settling.
        let i0 = ((0.005 + 2.0 / f) * FS).ceil() as usize + 4;
        let per = (FS / f) as usize - 8;
        pr.mix[i0..i0 + per].to_vec()
    };
    let tri = shape(5.0);
    let (imax, max) = tri
        .iter()
        .enumerate()
        .fold((0, f64::MIN), |a, (i, &x)| if x > a.1 { (i, x) } else { a });
    let frac = imax as f64 / tri.len() as f64;
    eprintln!(
        "triangle: peak {max:.3} at {:.3} of the period, end {:.3}",
        frac,
        tri[tri.len() - 1]
    );
    assert!((frac - 0.5).abs() < 0.03, "{frac}");
    assert!(tri[tri.len() - 1] < 0.05);
    let saw = shape(2.5);
    let rising = saw.windows(2).filter(|w| w[1] > w[0]).count() as f64 / saw.len() as f64;
    eprintln!(
        "saw: rising for {:.3} of the period, peak {:.3}",
        rising,
        saw.iter().copied().fold(f64::MIN, f64::max)
    );
    assert!(rising > 0.95, "{rising}");
}

#[test]
fn pulse_width_follows_comparator_level() {
    let f = 500.0;
    let mut v = quiet_voice(3, Tolerances::nominal());
    let p = v.components().converter_a;
    let v_ws = 2.5 * p.rt * (p.ct + p.c_stray) * f;
    let n = (0.02 * FS) as usize;
    let edges = reset_train(0.002, 1.0 / f, 2e-6, n as f64 * H);
    for (v_pw, duty) in [(0.625, 0.25), (1.25, 0.5), (1.875, 0.75)] {
        let inputs = VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Const(v_ws),
                wave_select: Signal::Const(1.8),
                pulse_width_a: Signal::Const(v_pw),
                balance: Signal::Const(5.0),
                ..CvInputs::stock()
            },
            reset: &edges,
            ..VoiceInputs::default()
        };
        let mut out = VoiceOutput::default();
        let mut pr = Probes::default();
        let mut vv = v.clone();
        vv.process(n, &inputs, &mut out, Some(&mut pr));
        let i0 = ((0.002 + 3.0 / f) * FS).ceil() as usize;
        let seg = &pr.mix[i0..i0 + (4.0 * FS / f) as usize];
        let (lo, hi) = seg
            .iter()
            .fold((f64::MAX, f64::MIN), |a, &x| (a.0.min(x), a.1.max(x)));
        // Measure the steady pulse plateau (using the midpoint threshold so symmetric
        // Gibbs overshoot from `CubicSf3` at the step edge does not bias `lo`/`hi`).
        let mid = 0.5 * (lo + hi);
        let measured = seg.iter().filter(|&&x| x > mid).count() as f64 / seg.len() as f64;
        eprintln!("PW CV {v_pw} V: duty {measured:.4} (ideal {duty})");
        // The ramp starts from V_CE(sat) and loses the reset interval: ≈ −1 % absolute.
        assert!((measured - duty).abs() < 0.02, "{measured} vs {duty}");
    }
    v.process(
        1,
        &VoiceInputs::default(),
        &mut VoiceOutput::default(),
        None,
    );
}

#[test]
fn reset_time_is_resolved_below_one_sample() {
    // Delaying the reset by 0.37 sample shifts the ramp by 0.37 sample.
    let run = |shift: f64| {
        let t = (50.2 + shift) * H;
        run_edges(&mut converter(), 1.0, &[(t, true), (t + 2e-6, false)], 70)
    };
    let a = run(0.0);
    let b = run(0.37);
    let s = (a[69] - a[68]) / H;
    let shift = (a[69] - b[69]) / s / H;
    eprintln!("ramp shift {shift:.4} samples for a 0.37-sample reset delay");
    assert!((shift - 0.37).abs() < 0.01, "{shift}");
}

#[test]
fn saw_aliasing_is_suppressed() {
    // 3.1 kHz saw in the high range: alias products in the audio band are far below the
    // fundamental thanks to the moment-based (quadratic B-spline) output kernel.
    let f = 3_100.0;
    let mut v = quiet_voice(4, Tolerances::nominal());
    let c = v.components().converter_a;
    let rt = 1.0 / (1.0 / c.rt + 1.0 / c.rt_switched);
    let v_ws = 2.5 * rt * (c.ct + c.c_stray) * f;
    let n = 1 << 16;
    let edges = reset_train(0.001, 1.0 / f, 1e-6, n as f64 * H);
    let range = [LogicEdge::new(0.0, true)];
    let inputs = VoiceInputs {
        cv: CvInputs {
            wave_shape_a: Signal::Const(v_ws),
            wave_select: Signal::Const(4.0),
            pulse_width_a: Signal::Const(-1.0),
            balance: Signal::Const(5.0),
            ..CvInputs::stock()
        },
        reset: &edges,
        range: &range,
        ..VoiceInputs::default()
    };
    let mut out = VoiceOutput::default();
    let mut pr = Probes::default();
    v.process(n, &inputs, &mut out, Some(&mut pr));
    let x = &pr.mix[4096..];
    let fund = tone(x, f, FS);
    // Probe frequencies between harmonics across the audio band.
    let worst = (1..6)
        .map(|k| tone(x, (f64::from(k) + 0.5) * f, FS))
        .fold(0.0, f64::max);
    eprintln!(
        "alias/inharmonic floor {:.1} dB re fundamental",
        db(worst / fund)
    );
    assert!(db(worst / fund) < -70.0);
}

#[test]
fn output_is_smooth_in_the_thermal_voltage() {
    // The reset is a smooth function of the unit's parameters: a 1e-12 relative change
    // of the absolute temperature (and with it V_T) moves ADC1 by far less than
    // −140 dBFS (codec full scale 3.1 V), at a low and a high pitch, with drifting
    // control voltages. A solver with adaptive steps, event detection or table lookups
    // that are not smooth would show jumps here.
    const T_C: f64 = 31.0;
    for (f, high_range) in [(110.0, false), (4_000.0, true)] {
        let run = |rel: f64| {
            let mut v = quiet_voice(6, Tolerances::typical());
            let t_k = kelvin(T_C) * (1.0 + rel);
            v.set_ambient_temperature(t_k - ZERO_CELSIUS);
            let c = v.components().converter_a;
            let rt = if high_range {
                1.0 / (1.0 / c.rt + 1.0 / c.rt_switched)
            } else {
                c.rt
            };
            let v_ws = 2.5 * rt * (c.ct + c.c_stray) * f;
            let n = (0.03 * FS) as usize;
            let edges = reset_train(0.001, 1.0 / f, 2e-6, n as f64 * H);
            let range = [LogicEdge::new(0.0, high_range)];
            let droop: Vec<f64> = (0..n)
                .map(|i| v_ws - 1e-3 * (i as f64 * H * 37.0).fract())
                .collect();
            let inputs = VoiceInputs {
                cv: CvInputs {
                    wave_shape_a: Signal::Samples(&droop),
                    wave_select: Signal::Const(1.8),
                    pulse_width_a: Signal::Const(1.25),
                    balance: Signal::Const(2.0),
                    frequency: Signal::Const(-2.9),
                    gain: Signal::Const(3.5),
                    ..CvInputs::stock()
                },
                reset: &edges,
                range: &range,
                ..VoiceInputs::default()
            };
            let mut out = VoiceOutput::default();
            v.process(n, &inputs, &mut out, None);
            out.adc1
        };
        let (a, b) = (run(0.0), run(1e-12));
        let dev = a
            .iter()
            .zip(&b)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        let level = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        eprintln!(
            "{f} Hz: ADC1 peak {:.1} dBFS, change for δT/T = 1e-12: {:.1} dBFS",
            db(level / 3.1),
            db(dev / 3.1)
        );
        assert!(level > 0.03, "the voice must be audible: {level}");
        assert!(db(dev / 3.1) < -140.0, "{}", db(dev / 3.1));
    }
}
