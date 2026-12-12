//! VCF: cutoff tracking, slopes, resonance, saturation.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use common::{FS, db, tone};
use bluebox_analog::filter::{Filter, FilterParams};
use bluebox_analog::physics::{T_REF_CURTIS, kelvin};
use bluebox_analog::rng::Rng;
use bluebox_analog::tolerance::{Draw, Tolerances};

fn filter_at(t_k: f64) -> Filter {
    let mut d = Draw::new(Rng::new(11), Tolerances::nominal());
    let p = FilterParams::draw(&mut d, 12.0, -5.0);
    Filter::new(p, FS, t_k, t_k, false)
}

fn filter() -> Filter {
    filter_at(T_REF_CURTIS)
}

/// Output amplitude for a pin-15 sine of `amp` at `freq` (after settling).
fn response(f: &mut Filter, freq: f64, amp: f64, v_freq: f64, v_res: f64, four: bool) -> f64 {
    let periods = (freq * 0.01).ceil().max(8.0);
    let settle = ((0.02 * FS) as usize).max((3.0 * FS / freq) as usize);
    let n = (periods * FS / freq).round() as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..settle + n {
        let x = amp * (std::f64::consts::TAU * freq * i as f64 / FS).sin();
        let y = f.step(x, v_freq, v_res, 0.0, 0.0, four, [0.0; 4]);
        if i >= settle {
            out.push(y);
        }
    }
    tone(&out, freq, FS)
}

#[test]
fn cutoff_falls_half_volt_per_octave() {
    // A higher FREQ voltage lowers the cutoff (the factory calibration's sense).
    let mut f = filter();
    let mut fc = Vec::new();
    for v in [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0] {
        f.step(0.0, v, 0.0, 0.0, 0.0, true, [0.0; 4]);
        fc.push(f.cutoff_hz());
    }
    for w in fc.windows(2) {
        let oct = (w[0] / w[1]).log2();
        assert!((oct - 1.0).abs() < 0.02, "{oct} octaves per 0.5 V");
    }
    // Emitter bulk resistance compresses the top of the range a little (the data sheet
    // allows up to 8 % scale error outside −1.5…+2.5 V).
    f.step(0.0, -2.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
    let a = f.cutoff_hz();
    f.step(0.0, -2.5, 0.0, 0.0, 0.0, true, [0.0; 4]);
    let top = (f.cutoff_hz() / a).log2();
    assert!(
        (0.9..0.995).contains(&top),
        "{top} octaves from −2 to −2.5 V"
    );
    // Sweep range over the data sheet's −2.5…+5 V: ≈ 15 octaves, 50 kHz down to ≈ 1.5 Hz.
    let hi = f.cutoff_hz();
    f.step(0.0, 5.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
    let lo = f.cutoff_hz();
    eprintln!(
        "tracking: {fc:?} Hz for −1..2 V; {hi:.0}..{lo:.2} Hz for −2.5..5 V; top {top:.3} oct"
    );
    assert!((hi / lo).log2() > 13.0, "{lo} .. {hi}");
    assert!((20e3..80e3).contains(&hi), "{hi} Hz at −2.5 V");
}

#[test]
fn measured_cutoff_is_minus_twelve_db_point() {
    // Four equal poles: |H(fc)| = −12 dB relative to DC.
    let mut f = filter();
    f.step(0.0, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
    let fc = f.cutoff_hz();
    let dc = response(&mut f, fc / 30.0, 0.01, 0.0, 0.0, true);
    let at = response(&mut f, fc, 0.01, 0.0, 0.0, true);
    let g = db(at / dc);
    eprintln!("|H(fc)| = {g:.2} dB at fc = {fc:.1} Hz");
    assert!((g + 12.0).abs() < 1.0, "{g} dB at fc = {fc} Hz");
}

#[test]
fn scale_tempco_is_kt_over_q() {
    // 0.5 V/oct at 20 °C grows to 0.5·T/T₀ (≈ +3300 ppm/°C).
    let oct_per_volt = |t: f64| {
        let mut f = filter_at(t);
        f.step(0.0, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
        let a = f.cutoff_hz();
        f.step(0.0, 2.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
        (a / f.cutoff_hz()).log2() / 2.0
    };
    let cold = oct_per_volt(T_REF_CURTIS);
    let hot = oct_per_volt(kelvin(50.0));
    let ppm = (cold / hot - 1.0) / 30.0 * 1e6;
    eprintln!("scale tempco {ppm:.0} ppm/°C");
    assert!((ppm - 3300.0).abs() < 400.0, "{ppm} ppm/°C");
    // f(0 V) tempco: +500 ppm/°C.
    let f0 = |t: f64| {
        let mut f = filter_at(t);
        f.step(0.0, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
        f.cutoff_hz()
    };
    let tc0 = (f0(kelvin(50.0)) / f0(T_REF_CURTIS) - 1.0) / 30.0 * 1e6;
    eprintln!("f(0 V) tempco {tc0:.0} ppm/°C");
    assert!((tc0 - 500.0).abs() < 200.0, "{tc0} ppm/°C at 0 V");
}

#[test]
fn four_pole_and_two_pole_slopes() {
    let slope = |four: bool| {
        // fc ≈ 170 Hz.
        let mut f = filter();
        f.step(0.0, 1.6, 0.0, 0.0, 0.0, four, [0.0; 4]);
        let fc = f.cutoff_hz();
        let a = response(&mut f, 8.0 * fc, 0.02, 1.6, 0.0, four);
        let b = response(&mut f, 16.0 * fc, 0.02, 1.6, 0.0, four);
        db(b / a)
    };
    let s4 = slope(true);
    let s2 = slope(false);
    eprintln!("slopes: 4-pole {s4:.2} dB/oct, 2-pole {s2:.2} dB/oct");
    assert!((s4 + 24.0).abs() < 2.0, "4-pole slope {s4} dB/oct");
    assert!((s2 + 12.0).abs() < 2.0, "2-pole slope {s2} dB/oct");
}

#[test]
fn resonance_keeps_passband_level_and_peaks() {
    let mut f = filter();
    f.step(0.0, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
    let fc = f.cutoff_hz();
    let dc0 = response(&mut f, fc / 30.0, 0.01, 0.0, 0.0, true);
    let dc3 = response(&mut f, fc / 30.0, 0.01, 0.0, 3.0, true);
    assert!(
        db(dc3 / dc0).abs() < 1.0,
        "pass band moves {} dB",
        db(dc3 / dc0)
    );
    let peak = response(&mut f, fc, 0.01, 0.0, 3.0, true);
    eprintln!(
        "res 3 V: pass band {:.2} dB, peak {:.2} dB",
        db(dc3 / dc0),
        db(peak / dc3)
    );
    assert!(db(peak / dc3) > 3.0, "peak {} dB", db(peak / dc3));
}

/// Output amplitude after 80 ms from a small kick, for resonance CV `v_res`.
fn ring(v_res: f64, four: bool) -> f64 {
    let mut f = filter();
    let n = (0.08 * FS) as usize;
    let mut tail = Vec::new();
    for i in 0..n {
        let kick = if i < 40 { 0.05 } else { 0.0 };
        // fc ≈ 2.8 kHz.
        let y = f.step(kick, -0.4, v_res, 0.0, 0.0, four, [0.0; 4]);
        if i > n - 4000 {
            tail.push(y);
        }
    }
    common::ac_rms(&tail)
}

#[test]
fn self_oscillation_threshold_near_four_volts() {
    let thr = {
        let (mut lo, mut hi) = (3.0, 5.0);
        for _ in 0..8 {
            let mid = 0.5 * (lo + hi);
            if ring(mid, true) > 0.05 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };
    eprintln!(
        "self-oscillation threshold {thr:.3} V, amplitude at 4.4 V {:.3} V rms",
        ring(4.4, true)
    );
    assert!((3.5..4.5).contains(&thr));
    assert!(ring(3.6, true) < 1e-3, "{}", ring(3.6, true));
    let osc = ring(4.4, true);
    assert!(osc > 0.3, "{osc}");
    // A few volts peak-to-peak at the output: limited by the feedback pair.
    assert!(osc < 3.0, "{osc}");
    // Two-pole mode cannot oscillate (180° maximum phase shift).
    assert!(ring(5.0, false) < 1e-3);
}

#[test]
fn distortion_rises_with_drive() {
    let thd = |amp: f64| {
        // A 200 Hz tone one octave below the cutoff, where the cells see the most drive.
        let (freq, v_freq) = (200.0, 1.1);
        let mut f = filter();
        let mut out = Vec::new();
        let n = (0.05 * FS) as usize;
        for i in 0..2 * n {
            let x = amp * (std::f64::consts::TAU * freq * i as f64 / FS).sin();
            let y = f.step(x, v_freq, 0.0, 0.0, 0.0, true, [0.0; 4]);
            if i >= n {
                out.push(y);
            }
        }
        let fund = tone(&out, freq, FS);
        let h: f64 = (2..6)
            .map(|k| tone(&out, freq * f64::from(k), FS).powi(2))
            .sum();
        h.sqrt() / fund
    };
    let small = thd(0.02);
    let full = thd(0.35);
    let hot = thd(1.0);
    eprintln!(
        "THD: {:.4} % at 20 mV, {:.3} % at 0.35 V, {:.2} % at 1 V (pin 15 peak)",
        small * 100.0,
        full * 100.0,
        hot * 100.0
    );
    assert!(small < 0.003, "THD at 20 mV: {small}");
    assert!(full > small && hot > full, "{small} {full} {hot}");
    assert!((0.003..0.15).contains(&full), "THD at full scale: {full}");
}

/// Self-oscillation frequency and output rms (last 0.2 s of 0.5 s) of a filter at RES
/// `v_res`, 4-pole, with pin 15 at `v15` (DC) and the FM pin at the firmware's "off"
/// level.
fn oscillation(f: &mut Filter, v_freq: f64, v_res: f64, v15: f64) -> (f64, f64) {
    let n = (0.5 * FS) as usize;
    let keep = (0.2 * FS) as usize;
    let mut tail = Vec::with_capacity(keep);
    for i in 0..n {
        let kick = if i < 40 { 0.05 } else { 0.0 };
        let y = f.step(v15 + kick, v_freq, v_res, -0.234, 0.0, true, [0.0; 4]);
        if i >= n - keep {
            tail.push(y);
        }
    }
    let m = common::mean(&tail);
    let mut cross = Vec::new();
    for (i, w) in tail.windows(2).enumerate() {
        let (a, b) = (w[0] - m, w[1] - m);
        if a < 0.0 && b >= 0.0 {
            cross.push(i as f64 + a / (a - b));
        }
    }
    let freq = match cross.as_slice() {
        [first, .., last] => (cross.len() - 1) as f64 * FS / (last - first),
        _ => 0.0,
    };
    (freq, common::ac_rms(&tail))
}

/// Factory calibration targets of the instrument (self-oscillation at RES +5 V,
/// 4-pole, as the comparator sees it): FREQ pin voltage and frequency.
const CAL_TARGETS: [(f64, f64); 3] = [(0.830, 415.3), (0.118, 1046.5), (-0.591, 2637.0)];

/// Chip temperature of a warm instrument: 25 °C ambient plus the default self-heating.
const T_WARM_C: f64 = 25.0 + 0.24 * 60.0;

#[test]
fn self_oscillation_hits_the_factory_calibration_targets() {
    let mut f = filter_at(kelvin(T_WARM_C));
    let mut meas = Vec::new();
    for (v, target) in CAL_TARGETS {
        let (hz, rms) = oscillation(&mut f, v, 5.0, 0.0);
        eprintln!("{v:+.3} V: {hz:.1} Hz (target {target}), {rms:.3} V rms");
        assert!((hz / target - 1.0).abs() < 0.02, "{hz} Hz at {v} V");
        meas.push((v, hz));
    }
    let (v0, f0) = meas[0];
    let (v2, f2) = meas[2];
    let slope = (v0 - v2) / (f2 / f0).log2();
    eprintln!("slope {slope:.4} V/oct (calibration 0.533)");
    assert!((slope - 0.533).abs() < 0.01, "{slope} V/oct");
}

#[test]
fn self_oscillation_ignores_pin15_dc() {
    // The level-0 state: converter B's pulse is permanently on, a full-scale DC at pin
    // 15 (≈ 0.35 V). It must neither stop nor detune the oscillation.
    let mut f = filter_at(kelvin(T_WARM_C));
    let dc = f.pin15(1.0, 0.0, 0.0);
    let (hz0, rms0) = oscillation(&mut f, 0.83, 5.0, 0.0);
    let mut f = filter_at(kelvin(T_WARM_C));
    let (hz1, rms1) = oscillation(&mut f, 0.83, 5.0, dc);
    eprintln!(
        "pin 15 at {dc:.3} V: {hz1:.1} Hz {rms1:.3} V rms (none: {hz0:.1} Hz {rms0:.3} V rms)"
    );
    assert!(dc > 0.3);
    assert!(
        rms1 > 0.5 && (rms1 / rms0 - 1.0).abs() < 0.05,
        "{rms1} vs {rms0}"
    );
    assert!((hz1 / hz0 - 1.0).abs() < 0.005, "{hz1} vs {hz0}");
}
