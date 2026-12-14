//! VCF API and invariants not covered by the response tests: fast versus reference
//! numerics, the resonance and FM control laws, the pin-15 network, its noise, and a
//! custom cell law.

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

mod common;

use bluebox_analog::filter::{BipolarPair, Cell, F_POLE_0V, Filter, FilterParams};
use bluebox_analog::physics::{T_REF_CURTIS, kelvin, thermal_current_psd};
use bluebox_analog::precision::Precision;
use bluebox_analog::rng::Rng;
use bluebox_analog::tolerance::{Draw, Tolerances};
use common::FS;

fn params(seed: u64, tol: Tolerances) -> FilterParams {
    let mut d = Draw::new(Rng::new(seed), tol);
    FilterParams::draw(&mut d, 12.0, -5.0)
}

fn filter() -> Filter {
    Filter::new(
        params(11, Tolerances::nominal()),
        FS,
        T_REF_CURTIS,
        T_REF_CURTIS,
        false,
    )
}

/// Runs `n` samples of a pin-15 sine with slowly moving CVs; returns the outputs.
fn run(f: &mut Filter, n: usize, four: bool) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64 / FS;
            let v15 = 0.15 * (std::f64::consts::TAU * 700.0 * t).sin();
            let v_freq = 1.0 + 2.0 * (std::f64::consts::TAU * 20.0 * t).sin();
            let v_res = 2.0 + 1.5 * (std::f64::consts::TAU * 13.0 * t).sin();
            let fm = (std::f64::consts::TAU * 300.0 * t).sin();
            f.step(v15, v_freq, v_res, 1.0, fm, four, [0.0; 4])
        })
        .collect()
}

#[test]
fn fast_numerics_track_the_reference() {
    for four in [true, false] {
        let mut r = filter();
        let mut f = filter();
        assert_eq!(r.precision(), Precision::Reference);
        f.set_precision(Precision::Fast);
        assert_eq!(f.precision(), Precision::Fast);
        let a = run(&mut r, 6000, four);
        let b = run(&mut f, 6000, four);
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-6, "four-pole {four}: {worst:e} V");
        assert!((r.tail_current() / f.tail_current() - 1.0).abs() < 1e-9);
        // Switching back mid-stream keeps running from the same state.
        f.set_precision(Precision::Reference);
        let c = run(&mut f, 100, four);
        assert!(c.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn reference_numerics_are_deterministic() {
    let a = run(&mut filter(), 3000, true);
    let b = run(&mut filter(), 3000, true);
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn resonance_loop_gain_law() {
    let mut f = filter();
    let p = *f.params();
    let mut gain = |v: f64| {
        f.step(0.0, 0.0, v, 0.0, 0.0, true, [0.0; 4]);
        f.loop_gain()
    };
    // Normalised to 4 (four equal poles' oscillation point) at 4.0 V.
    assert!((gain(4.0) - 4.0 * p.res_scale).abs() < 1e-12);
    // Monotonic, about zero well below the onset, linear well above it.
    let mut prev = -1.0;
    for i in 0..=50 {
        let g = gain(0.1 * f64::from(i));
        assert!(g > prev, "{}", 0.1 * f64::from(i));
        prev = g;
    }
    assert!(gain(p.res_v0 - 0.5) < 1e-6);
    let slope_a = gain(4.5) - gain(4.0);
    let slope_b = gain(5.0) - gain(4.5);
    assert!((slope_a / slope_b - 1.0).abs() < 1e-6);
}

#[test]
fn filter_fm_moves_the_tail_current_with_the_mod_cv() {
    let mut f = filter();
    let mut tail = |v_mod: f64, fm: f64| {
        f.step(0.0, 1.0, 0.0, v_mod, fm, true, [0.0; 4]);
        f.tail_current()
    };
    let base = tail(0.0, 0.0);
    let p = filter().params().to_owned();
    // Full depth: ±fm_full at the expo input, i.e. a factor e^(±fm_full/V_T).
    let up = tail(p.mod_v_full, 1.0);
    let down = tail(p.mod_v_full, -1.0);
    assert!(up > base && down < base);
    let r = (up / base).ln() / (base / down).ln();
    assert!((r - 1.0).abs() < 0.05, "symmetric in octaves: {r}");
    // Beyond full scale the depth is clamped; at 0 V only the floor is left.
    assert_eq!(tail(2.0 * p.mod_v_full, 1.0), up);
    let floor = tail(0.0, 1.0);
    let floor_oct = (floor / base).ln();
    let full_oct = (up / base).ln();
    assert!(
        (floor_oct / full_oct - p.mod_floor).abs() < 0.05,
        "{floor_oct} {full_oct}"
    );
}

#[test]
fn cutoff_follows_the_tail_current() {
    let mut f = filter();
    f.step(0.0, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
    let vt = bluebox_analog::physics::thermal_voltage(T_REF_CURTIS);
    let want = f.tail_current() / (2.0 * vt * std::f64::consts::TAU * 33e-9);
    assert!((f.cutoff_hz() - want).abs() < 1e-9 * want);
    assert!((f.cutoff_hz() / F_POLE_0V - 1.0).abs() < 1e-3);
    // Half a volt per octave: 1 V lower on the pin, two octaves up.
    f.step(0.0, -1.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
    let up2 = f.cutoff_hz() / F_POLE_0V;
    assert!((up2.log2() - 2.0).abs() < 0.05, "{up2}");
}

#[test]
fn pin15_network_is_linear_and_its_noise_thermal() {
    let f = filter();
    let p = *f.params();
    assert_eq!(f.pin15(0.0, 0.0, 0.0), 0.0);
    let (a, b, c) = (0.7, -1.3, 2e-5);
    let sum = f.pin15(a, 0.0, 0.0) + f.pin15(0.0, b, 0.0) + f.pin15(0.0, 0.0, c);
    assert!((f.pin15(a, b, c) - sum).abs() < 1e-15);
    // Full-scale mix: the open-circuit level divided by the source and the loads.
    let g = 1.0 / p.r_src + 1.0 / p.r_dac2 + 1.0 / p.r_in;
    assert!((f.pin15(1.0, 0.0, 0.0) - p.v_mix_fs / p.r_src / g).abs() < 1e-15);
    let psd = f.pin15_noise_psd();
    let want = thermal_current_psd(p.r_src, T_REF_CURTIS)
        + thermal_current_psd(p.r_in, T_REF_CURTIS)
        + thermal_current_psd(p.r_dac2, T_REF_CURTIS);
    assert!((psd - want).abs() < 1e-12 * want);
    let mut hot = filter();
    hot.set_temperature(kelvin(70.0), kelvin(70.0));
    let r = hot.pin15_noise_psd() / psd;
    assert!((r - kelvin(70.0) / T_REF_CURTIS).abs() < 1e-12, "{r}");
}

#[test]
fn settled_nodes_hold_the_dc_operating_point() {
    let mut f = filter();
    let mut out = 0.0;
    for _ in 0..20_000 {
        out = f.step(0.0, -2.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
    }
    let v = f.nodes();
    let again = f.step(0.0, -2.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
    assert!((again - out).abs() < 1e-7, "{again} vs {out}");
    assert_eq!(v.map(f64::is_finite), [true; 4]);
    // The cell nodes are settled to a few µV (one node alternates by about ±3.5 µV
    // from sample to sample at this high cutoff; the output does not show it).
    for (a, b) in f.nodes().iter().zip(v) {
        assert!((a - b).abs() < 2e-5, "{a} vs {b}: {v:?}");
    }
    // The output buffer sits at its quiescent level with no input.
    assert!((out - f.params().v_out_q).abs() < 0.2, "{out}");
}

/// A linear transconductor with the bipolar pair's small-signal gm.
#[derive(Debug, Clone, Copy)]
struct Linear;

impl Cell for Linear {
    fn current(&self, vd: f64, i_tail: f64, vt: f64) -> (f64, f64) {
        let g = i_tail * 0.5 / vt;
        (g * vd, g)
    }
}

#[test]
fn custom_cell_law_matches_the_pair_at_small_signal_only() {
    let p = params(11, Tolerances::nominal());
    let swing = |amp: f64, linear: bool| -> f64 {
        let mut pair = Filter::with_cell(p, BipolarPair, FS, T_REF_CURTIS, T_REF_CURTIS, false);
        let mut lin = Filter::with_cell(p, Linear, FS, T_REF_CURTIS, T_REF_CURTIS, false);
        let y: Vec<f64> = (0..8000)
            .map(|i| {
                // An octave below the pole, where the first cells see the most drive.
                let x = amp * (std::f64::consts::TAU * 800.0 * f64::from(i) / FS).sin();
                if linear {
                    lin.step(x, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4])
                } else {
                    pair.step(x, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4])
                }
            })
            .collect();
        let tail = &y[4000..];
        tail.iter().copied().fold(f64::MIN, f64::max)
            - tail.iter().copied().fold(f64::MAX, f64::min)
    };
    let small = swing(1e-3, false) / swing(1e-3, true);
    assert!((small - 1.0).abs() < 0.01, "{small}");
    // A hot input compresses in the tanh cells but not in the linear ones.
    let hot = swing(1.5, false) / swing(1.5, true);
    assert!(hot < small - 0.01, "{hot} vs {small}");
}
