//! VCA gain law and feedthrough, I/V bandwidth, voice noise floor.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use bluebox_analog::output::{OutputParams, OutputStage};
use bluebox_analog::physics::kelvin;
use bluebox_analog::rng::Rng;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::{Draw, Tolerances};
use bluebox_analog::vca::{LIMIT_DELAY, Vca, VcaParams};
use bluebox_analog::voice::{Thermal, Voice, VoiceOutput, VoiceParams};
use common::{FS, ac_rms, db, decimate, mean, tone};

fn vca() -> Vca {
    let mut d = Draw::new(Rng::new(21), Tolerances::nominal());
    Vca::new(VcaParams::draw(&mut d), FS, kelvin(25.0), false)
}

#[test]
fn vca_gain_law_is_linear_with_deep_cutoff() {
    let v = vca();
    let full = v.gain(4.5);
    let off = db(v.gain(0.15) / full);
    eprintln!(
        "VCA: {off:.1} dB at 0.15 V; gain at 1/2/3/4 V: {:.3} {:.3} {:.3} {:.3}",
        v.gain(1.0),
        v.gain(2.0),
        v.gain(3.0),
        v.gain(4.0)
    );
    assert!(off < -85.0, "{off}");
    // Linear between the toe and full scale: equal steps give equal increments.
    let steps: Vec<f64> = [0.75, 1.5, 2.25, 3.0]
        .windows(2)
        .map(|w| v.gain(w[1]) - v.gain(w[0]))
        .collect();
    for s in &steps {
        assert!((s / steps[0] - 1.0).abs() < 0.02, "{steps:?}");
    }
}

#[test]
fn vca_control_feedthrough_is_small() {
    // Gain CV step with the coupling capacitor settled and no signal: the output current
    // steps by the control feedthrough only (CEM3396: 0.3 µA typ, 2 µA max).
    let mut d = Draw::new(Rng::new(22), Tolerances::typical());
    let mut v = Vca::new(VcaParams::draw(&mut d), FS, kelvin(25.0), false);
    let q = 2.6;
    for _ in 0..(2.0 * FS) as usize {
        v.step(q, 0.0, 0.0, 0.0);
    }
    let off = v.step(q, 0.0, 0.0, 0.0).left;
    // The default output staging is LIMIT_DELAY samples late.
    let on = (0..=LIMIT_DELAY)
        .map(|_| v.step(q, 4.5, 0.0, 0.0).left)
        .last()
        .unwrap();
    let ft = on - off;
    eprintln!(
        "gain-CV feedthrough {:.3} µA (drawn {:.3} µA)",
        ft * 1e6,
        v.params().feedthrough * 1e6
    );
    assert!(ft.abs() < 2e-6, "{ft}");
    assert!((ft - v.params().feedthrough).abs() < 0.05e-6, "{ft}");
}

#[test]
fn iv_converter_bandwidth_is_129_khz() {
    // 1/(2π·8.2 k·150 pF) = 129 kHz; measured at a 16 MHz internal rate.
    let fs = 16e6;
    let mut d = Draw::new(Rng::new(1), Tolerances::nominal());
    let p = OutputParams::draw(&mut d, 2.25, 5.0, -5.0);
    let gain = |f: f64| {
        let mut s = OutputStage::new(p, fs, kelvin(25.0), None);
        let n = (40.0 * fs / f) as usize;
        let mut out = Vec::new();
        for i in 0..2 * n {
            let i_in = 20e-6 * (std::f64::consts::TAU * f * i as f64 / fs).sin();
            let o = s.step(i_in);
            if i >= n {
                out.push(o.v_iv);
            }
        }
        tone(&out, f, fs) / 20e-6
    };
    let dc = gain(1e3);
    let mut lo: f64 = 50e3;
    let mut hi = 400e3;
    for _ in 0..20 {
        let mid = (lo * hi).sqrt();
        if db(gain(mid) / dc) > -3.0103 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let f3 = (lo * hi).sqrt();
    eprintln!("I/V: {dc:.0} Ω at 1 kHz, −3 dB at {:.1} kHz", f3 / 1e3);
    assert!((dc / p.rf - 1.0).abs() < 1e-3);
    assert!((f3 / 129.4e3 - 1.0).abs() < 0.05, "{f3}");
}

fn quiet_input<'a>() -> VoiceInputs<'a> {
    // No oscillator reset, converter A slope and pulses off (wave select 1.8 V, PW
    // below zero), balance to B (its DC level), filter open, VCA at full gain.
    VoiceInputs {
        cv: CvInputs {
            wave_select: Signal::Const(1.8),
            pulse_width_a: Signal::Const(-1.0),
            pulse_width_b: Signal::Const(-1.0),
            balance: Signal::Const(-5.0),
            frequency: Signal::Const(-3.4),
            gain: Signal::Const(4.5),
            ..CvInputs::stock()
        },
        ..VoiceInputs::default()
    }
}

#[test]
fn noise_floor() {
    let mut v = Voice::new(VoiceParams {
        seed: 3,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    let mut out = VoiceOutput::default();
    let inputs = quiet_input();
    // Let the 10 µF coupling network settle.
    for _ in 0..8 {
        v.process(96_000, &inputs, &mut out, None);
    }
    v.process(1 << 17, &inputs, &mut out, None);
    // Audio-band (≈ 24 kHz) noise, decimated by 8.
    let base = decimate(&out.adc1, 8);
    let n_on = ac_rms(&base);
    let mut closed = inputs;
    closed.cv.gain = Signal::Const(0.0);
    // Past the gain step's feedthrough (which the default output staging delays by
    // LIMIT_DELAY samples).
    v.process(64, &closed, &mut out, None);
    v.process(1 << 17, &closed, &mut out, None);
    let n_off = ac_rms(&decimate(&out.adc1, 8));
    // Full scale: a 0 → 1 waveform through the whole chain ≈ 2.85 V p-p at ADC1
    // (2.6 V p-p at the filter output, 7.5 k, VCA current gain 0.5, 2 × 8.2 k).
    let fs_rms = 2.85 / 2.0 / std::f64::consts::SQRT_2;
    eprintln!(
        "noise at ADC1 (to 24 kHz): VCA open {:.2} µV rms ({:.1} dB re FS), closed {:.2} µV rms ({:.1} dB); DC {:.2} mV",
        n_on * 1e6,
        db(n_on / fs_rms),
        n_off * 1e6,
        db(n_off / fs_rms),
        mean(&out.adc1) * 1e3
    );
    assert!(n_off < n_on);
    assert!(
        (-105.0..-80.0).contains(&db(n_on / fs_rms)),
        "{}",
        db(n_on / fs_rms)
    );
    assert!(db(n_off / fs_rms) < -95.0);
}

#[test]
fn same_seed_is_bit_identical_and_seeds_differ() {
    let run = |seed: u64| {
        let mut v = Voice::new(VoiceParams {
            seed,
            ..VoiceParams::default()
        });
        let mut out = VoiceOutput::default();
        let mut inputs = quiet_input();
        inputs.cv.balance = Signal::Const(5.0);
        inputs.cv.wave_shape_a = Signal::Const(1.0);
        inputs.cv.wave_select = Signal::Const(4.0);
        v.process(20_000, &inputs, &mut out, None);
        (
            out.adc1,
            v.filter().cutoff_hz(),
            v.components().converter_a.ct,
        )
    };
    let a = run(7);
    let b = run(7);
    let c = run(8);
    assert!(
        a.0.iter()
            .zip(&b.0)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    assert_ne!(a.0, c.0);
    eprintln!(
        "seed 7 vs 8: VCF cutoff {:.1} / {:.1} Hz, Ct {:.3} / {:.3} nF",
        a.1,
        c.1,
        a.2 * 1e9,
        c.2 * 1e9
    );
    assert!((a.1 / c.1 - 1.0).abs() > 1e-3);
    // Units spread like the data sheet: f(0 V) at 20 °C within 500..980 Hz, read as the
    // −3 dB point of the four-pole response (0.435 × the pole frequency).
    let f0: Vec<f64> = (0..24)
        .map(|seed| {
            let mut v = Voice::new(VoiceParams {
                seed,
                temperature_c: 20.0,
                thermal: Thermal::off(),
                noise: false,
                ..VoiceParams::default()
            });
            v.process(
                1,
                &VoiceInputs::default(),
                &mut VoiceOutput::default(),
                None,
            );
            0.435 * v.filter().cutoff_hz()
        })
        .collect();
    let (lo, hi) = f0
        .iter()
        .fold((f64::MAX, f64::MIN), |a, &f| (a.0.min(f), a.1.max(f)));
    eprintln!("f(0 V) over 24 units: {lo:.0}..{hi:.0} Hz");
    assert!(f0.iter().all(|f| (500.0..980.0).contains(f)), "{f0:?}");
    assert!(hi / lo > 1.1);
}
