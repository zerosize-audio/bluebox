//! The thru-zero FM input inside a sample: the core follows the modulator (and the OTA's
//! curve along it) between the samples it is given. Regression guards at 2× (the
//! plugin's realtime rate), where the per-sample hold mattered most.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use std::f64::consts::TAU;

use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{Probes, Thermal, Voice, VoiceOutput, VoiceParams};
use common::lattice::{fir_decimate, hq_filter, pick_fc, power_spectrum, split};
use common::reset_train;

/// 2× of 48 kHz.
const OS: usize = 2;
const FS: f64 = 48_000.0 * OS as f64;
/// Analysis length at 48 kHz and the settling pad on either side.
const N48: usize = 1 << 15;
const PAD: usize = 1024;

fn voice(core: TzCore, params: TzfmParams) -> Voice {
    let mut v = Voice::new(VoiceParams {
        seed: 3,
        tolerances: Tolerances::nominal(),
        sample_rate_hz: FS,
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    v.set_tzfm(Some(TzfmConfig {
        core,
        params,
        thru_zero: true,
    }));
    v
}

/// Wave-shape CV for a ramp of `span` V at `f` Hz (high range).
fn ws(v: &Voice, f: f64, span: f64) -> f64 {
    let p = v.components().converter_a;
    let g = 1.0 / p.rt + 1.0 / p.rt_switched;
    span * (p.ct + p.c_stray) * f / p.mirror_gain / g + p.vi_offset
}

fn cv(w: f64) -> CvInputs<'static> {
    CvInputs {
        wave_shape_a: Signal::Const(w),
        pulse_width_a: Signal::Const(-1.0),
        wave_select: Signal::Const(4.0),
        balance: Signal::Const(5.0),
        frequency: Signal::Const(3.0),
        gain: Signal::Const(4.0),
        ..CvInputs::stock()
    }
}

/// A saw carrier at `fc` under full-depth TZFM by a sine at `fm` (the modulator as its
/// value at each sample's end): the probes, and the ideal core's span `V_pk`.
fn sine_fm(
    core: TzCore,
    params: TzfmParams,
    fc: f64,
    fm: f64,
    depth: f64,
    n: usize,
) -> (Probes, f64) {
    let h = 1.0 / FS;
    let mut v = voice(core, params);
    let w = ws(&v, fc, 2.5);
    let resets = reset_train(0.5 / fc, 1.0 / fc, 2e-6, n as f64 * h);
    let range_on = [LogicEdge::new(0.0, true)];
    let block = 256 * OS;
    let (mut out, mut pr, mut all) = (VoiceOutput::default(), Probes::default(), Probes::default());
    let mut ri = 0;
    let mut k0 = 0;
    while k0 < n {
        let len = block.min(n - k0);
        let t1 = (k0 + len) as f64 * h;
        let r0 = ri;
        while ri < resets.len() && resets[ri].time < t1 {
            ri += 1;
        }
        let m: Vec<f64> = (k0..k0 + len)
            .map(|k| (TAU * fm * (k + 1) as f64 * h).sin())
            .collect();
        let inputs = VoiceInputs {
            cv: cv(w),
            reset: &resets[r0..ri],
            range: if k0 == 0 { &range_on } else { &[] },
            ..VoiceInputs::default()
        };
        let tz = TzfmInputs {
            depth: Signal::Const(depth),
            modulator: Modulator::Samples(Signal::Samples(&m)),
            f0: Some(Signal::Const(fc)),
            sync: &[],
        };
        v.process_tzfm(len, &inputs, &tz, &mut out, Some(&mut pr));
        all.extend_from(&pr);
        k0 += len;
    }
    let pa = v.components().converter_a;
    let v_pk = (v.converter().charge_current() + pa.i_offset) / (pa.ct + pa.c_stray) / fc;
    (all, v_pk)
}

/// Lattice alias (dBc) of a 2× `mix` probe with lattice spacing `spacing`.
fn alias_dbc(mix: &[f64], spacing: f64) -> f64 {
    let y = fir_decimate(mix, &hq_filter(OS), OS);
    split(
        &power_spectrum(&y[PAD..PAD + N48]),
        48_000.0,
        spacing,
        20.0,
        20_000.0,
    )
    .alias_dbc()
}

#[test]
fn the_core_follows_the_modulator_between_samples() {
    // Ideal core, so that the phase has a closed form: dφ/dt = f₀(1 + 4·d·sin(2π f_m t)).
    // A per-sample first-order hold of the modulator loses its curvature inside every
    // sample (a phase error of order f₀·4d·(2π f_m h)²/(12·2π f_m)); the cubic follows
    // it to fourth order, (2π f_m h)² times less again (f_m/f_s = 0.073 here).
    let (fc, fm, depth) = (1000.0, 7000.0, 0.5);
    let n = 9600;
    let (p, v_pk) = sine_fm(TzCore::Ideal, TzfmParams::ideal(), fc, fm, depth, n);
    let h = 1.0 / FS;
    let exact = |t: f64| fc * t - fc * 4.0 * depth * (TAU * fm * t).cos() / (TAU * fm);
    // From the first engaged sample on (the core starts at the reference ramp).
    let k0 = 200;
    let mut phi = p.ct[k0] / v_pk;
    let off = phi - exact((k0 + 1) as f64 * h);
    let mut worst: f64 = 0.0;
    for k in k0 + 1..n {
        let d = (p.ct[k] - p.ct[k - 1]) / v_pk;
        phi += d - d.round();
        let err = phi - exact((k + 1) as f64 * h) - off;
        worst = worst.max((err - err.round()).abs());
    }
    println!("worst phase error {worst:.3e} cycles");
    // First-order hold: 1.24e-3 cycles; the cubic: 9.5e-5.
    assert!(worst < 2e-4, "{worst}");
}

#[test]
fn full_depth_tzfm_at_2x_keeps_alias_low() {
    // A 5 kHz saw under full-depth TZFM by a sine at 1.41·f_c (the alias benchmark's
    // hardest common case at 2×): −57.6 dBc with the modulator held linearly per sample,
    // −77 with the cubic (the kernel's own limit for this spectrum is below that).
    let fc = pick_fc(5000.0, 100.0, OS);
    let n = (N48 + 2 * PAD) * OS;
    for (core, params) in [
        (TzCore::Ideal, TzfmParams::ideal()),
        (
            TzCore::Circuit,
            TzfmParams {
                c_ratio: 1.0,
                thr_lo: 0.0,
                thr_hi: 0.0,
                ota_offset: 0.0,
                ..TzfmParams::draw(11, Tolerances::typical())
            },
        ),
    ] {
        let (p, _) = sine_fm(core, params, fc, 1.41 * fc, 1.0, n);
        let a = alias_dbc(&p.mix, fc / 100.0);
        println!("{core:?}: alias {a:.1} dBc");
        assert!(a < -72.0, "{core:?}: {a}");
    }
}
