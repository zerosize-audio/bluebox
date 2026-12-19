//! Pulse-width modulation aliasing. The pulse-width pin's level moves inside each
//! sample (linear between end values extrapolated from its averages) and the
//! comparator's edge is where the ramp meets that moving level, so fast PWM is
//! band-limited as well as a static pulse. With the level held per sample the edges
//! were off by the level's slope times the sample, which left −37 / −32 dBc (2 / 5 kHz,
//! 2× OS) and −35 dBc with thru-zero FM and sync on top. Measured by the lattice method
//! of `tests/tzfm.rs` at the voice's `mix` (the converter kernel's output).
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

mod common;

use std::f64::consts::TAU;

use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{Probes, Thermal, Voice, VoiceOutput, VoiceParams};
use common::lattice::{fir_decimate, hq_filter, pick_fc, power_spectrum, split};

const N48: usize = 1 << 18;
const PAD: usize = 2048;

/// Total and worst-line alias (dBc) of a pulse at `f0` (2× OS) whose width sweeps
/// 10–90 % of the ramp at `fp`, on a lattice of `spacing`; with `tz`, the ideal
/// thru-zero core at full depth with a sine modulator at `fm` and hard sync at `master`.
fn pwm_alias(os: usize, f0: f64, fp: f64, spacing: f64, tz: Option<(f64, f64)>) -> (f64, f64) {
    let fs = 48_000.0 * os as f64;
    let dt = 1.0 / fs;
    let n_os = (N48 + 2 * PAD) * os;
    let mut voice = Voice::new(VoiceParams {
        seed: 3,
        tolerances: Tolerances::nominal(),
        sample_rate_hz: fs,
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    if tz.is_some() {
        voice.set_tzfm(Some(TzfmConfig {
            core: TzCore::Ideal,
            params: TzfmParams::ideal(),
            thru_zero: true,
        }));
    }
    let conv = voice.components().converter_a;
    let span = 2.5;
    // High range (RT ∥ 22 k) from t = 0.
    let g_t = 1.0 / conv.rt + 1.0 / conv.rt_switched;
    let ws = span * (conv.ct + conv.c_stray) * f0 / conv.mirror_gain / g_t + conv.vi_offset;
    let t_end = n_os as f64 * dt;
    let resets = common::reset_train(0.5 / f0, 1.0 / f0, 2e-6, t_end);
    let mut masters = Vec::new();
    if let Some((_, fmst)) = tz {
        let mut tm = 0.37 / fmst;
        while tm < t_end {
            masters.push(tm);
            tm += 1.0 / fmst;
        }
    }
    let block = 256 * os;
    let range_on = [LogicEdge::new(0.0, true)];
    let mut out = VoiceOutput::default();
    let mut pr = Probes::default();
    let mut mix = Vec::with_capacity(n_os);
    let (mut ri, mut si) = (0, 0);
    let mut pw = vec![0.0; block];
    let mut fm_cv = vec![0.0; block];
    let mut k0 = 0;
    while k0 < n_os {
        let len = block.min(n_os - k0);
        let t1 = (k0 + len) as f64 * dt;
        let r0 = ri;
        while ri < resets.len() && resets[ri].time < t1 {
            ri += 1;
        }
        let s0 = si;
        while si < masters.len() && masters[si] < t1 {
            si += 1;
        }
        for j in 0..len {
            let k = (k0 + j) as f64;
            pw[j] = span * 0.4f64.mul_add((TAU * fp * (k + 0.5) * dt).sin(), 0.5);
            fm_cv[j] = tz.map_or(0.0, |(fm, _)| (TAU * fm * (k + 1.0) * dt).sin());
        }
        let inputs = VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Const(ws),
                pulse_width_a: Signal::Samples(&pw[..len]),
                wave_select: Signal::Const(2.0),
                balance: Signal::Const(5.0),
                frequency: Signal::Const(3.0),
                gain: Signal::Const(4.0),
                ..CvInputs::stock()
            },
            reset: &resets[r0..ri],
            range: if k0 == 0 { &range_on } else { &[] },
            ..VoiceInputs::default()
        };
        if tz.is_some() {
            let tzi = TzfmInputs {
                depth: Signal::Const(1.0),
                modulator: Modulator::Samples(Signal::Samples(&fm_cv[..len])),
                f0: Some(Signal::Const(f0)),
                sync: &masters[s0..si],
            };
            voice.process_tzfm(len, &inputs, &tzi, &mut out, Some(&mut pr));
        } else {
            voice.process(len, &inputs, &mut out, Some(&mut pr));
        }
        mix.extend_from_slice(&pr.mix);
        k0 += len;
    }
    let decimated = fir_decimate(&mix, &hq_filter(os), os);
    let sp = split(
        &power_spectrum(&decimated[PAD..PAD + N48]),
        48_000.0,
        spacing,
        20.0,
        20_000.0,
    );
    (sp.alias_dbc(), sp.worst_dbc())
}

#[test]
fn fast_pwm_is_band_limited_at_2x() {
    // PW at f0/3.7 (lattice f0/37); −37 / −32 dBc with the level held per sample.
    for (target, limit) in [(2000.0, -72.0), (5000.0, -60.0)] {
        let f0 = pick_fc(target, 37.0, 2);
        let (alias, worst) = pwm_alias(2, f0, f0 / 3.7, f0 / 37.0, None);
        println!("2x PWM f0 {f0:.0}: alias {alias:.1} dBc, worst line {worst:.1} dBc");
        assert!(alias < limit, "f0 {f0:.0}: {alias:.1} dBc");
    }
}

#[test]
fn pwm_with_thru_zero_fm_and_sync_is_band_limited_at_2x() {
    // Master F, slave 3.3F, fm 1.41F, PW at 0.37F (lattice F/100); −35 dBc with the
    // level held per sample.
    let f = pick_fc(2000.0, 100.0, 2);
    let (alias, worst) = pwm_alias(2, 3.3 * f, 0.37 * f, f / 100.0, Some((1.41 * f, f)));
    println!("2x TZFM+sync+PWM F {f:.0}: alias {alias:.1} dBc, worst line {worst:.1} dBc");
    assert!(alias < -52.0, "{alias:.1} dBc");
}
