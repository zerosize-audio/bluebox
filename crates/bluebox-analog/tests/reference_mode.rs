//! The reference oscillator stepping ([`OscQuality::Reference`]): the standard stepping
//! is untouched by it, it is far closer than the standard stepping to a fixed fine
//! stepping (64 pieces per sample) wherever the oscillators are modulated, it equals the
//! standard stepping to rounding where nothing modulates them, and it stays
//! deterministic and finite under deep self and thru-zero cross modulation.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

mod common;

use bluebox_analog::precision::Precision;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{
    OscQuality, Thermal, Voice, VoiceOutput, VoiceParams, process_pair, process_pair_with,
};
use common::reset_train;

/// Voice rate: 2× (the realtime default).
const OS: usize = 2;
const BLOCK: usize = 64 * OS;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Saw,
    Tri,
    /// Pulse, high for the first `w` of the cycle.
    Pulse(f64),
}

/// What drives the two thru-zero cores.
#[derive(Clone, Copy, Debug)]
enum Patch {
    /// Osc 1 modulates itself (`own` weight); osc 2 idle.
    SelfFm(f64),
    /// Each oscillator modulates the other (`d1`: osc 1 → osc 2, `d2`: osc 2 → osc 1).
    Cross(f64, f64),
    /// Osc 1 takes a 660 Hz sine of this depth from outside the board (osc 3).
    External(f64),
    /// Osc 1's core runs at depth 1 with nothing modulating it.
    Static,
    /// No thru-zero inputs at all.
    Off,
}

/// The pair's two converter outputs (`osc_a`) and the voices' ADC1 outputs, at the
/// voice rate, for `dur` seconds of `patch` stepped at `quality`.
struct Out {
    osc: [Vec<f64>; 2],
    adc: [Vec<f64>; 2],
}

fn voice(seed: u64, fs: f64, core: TzCore) -> Voice {
    let mut v = Voice::new(VoiceParams {
        sample_rate_hz: fs,
        seed,
        noise: false,
        thermal: Thermal::off(),
        precision: Precision::Fast,
        ..VoiceParams::default()
    });
    let params = match core {
        TzCore::Circuit => TzfmParams::draw(seed, v.params().tolerances),
        TzCore::Ideal => TzfmParams::ideal(),
    };
    v.set_tzfm(Some(TzfmConfig {
        core,
        params,
        thru_zero: true,
    }));
    v
}

fn cv(shape: Shape, f: f64, v: &Voice) -> CvInputs<'static> {
    let p = &v.components().converter_a;
    let span = if shape == Shape::Tri { 5.0 } else { 2.5 };
    let (wsel, pw) = match shape {
        Shape::Saw | Shape::Tri => (4.0, -1.0),
        Shape::Pulse(w) => (2.0, w * span),
    };
    CvInputs {
        wave_shape_a: Signal::Const(
            span * (p.ct + p.c_stray) * f * p.rt / p.mirror_gain + p.vi_offset,
        ),
        pulse_width_a: Signal::Const(pw),
        wave_select: Signal::Const(wsel),
        balance: Signal::Const(5.0),
        frequency: Signal::Const(4.0),
        gain: Signal::Const(4.0),
        ..CvInputs::stock()
    }
}

#[allow(clippy::too_many_lines)]
fn run(
    patch: Patch,
    shapes: [Shape; 2],
    core: TzCore,
    quality: OscQuality,
    standard_entry: bool,
    dur: f64,
) -> Out {
    let fs = 48_000.0 * OS as f64;
    let blocks = (dur * fs) as usize / BLOCK;
    let [f1, f2] = [220.0, 331.0];
    #[allow(clippy::large_stack_arrays)]
    let mut voices = [voice(31, fs, core), voice(37, fs, core)];
    let r1 = reset_train(0.31 / f1, 1.0 / f1, 2e-6, dur);
    let r2 = reset_train(0.67 / f2, 1.0 / f2, 2e-6, dur);
    let cv1 = cv(shapes[0], f1, &voices[0]);
    let cv2 = cv(shapes[1], f2, &voices[1]);
    let mut outs = [VoiceOutput::default(), VoiceOutput::default()];
    let mut res = Out {
        osc: [Vec::new(), Vec::new()],
        adc: [Vec::new(), Vec::new()],
    };
    let mut ext = vec![0.0; BLOCK];
    for b in 0..blocks {
        let t0 = (b * BLOCK) as f64 / fs;
        let t1 = ((b + 1) * BLOCK) as f64 / fs;
        let pick = |r: &[bluebox_analog::comparator::LogicEdge]| -> Vec<_> {
            r.iter()
                .copied()
                .filter(|e| e.time >= t0 && e.time < t1)
                .collect()
        };
        let (e1, e2) = (pick(&r1), pick(&r2));
        let i1 = VoiceInputs {
            cv: cv1,
            reset: &e1,
            ..VoiceInputs::default()
        };
        let i2 = VoiceInputs {
            cv: cv2,
            reset: &e2,
            ..VoiceInputs::default()
        };
        for (i, x) in ext.iter_mut().enumerate() {
            // The FM input stream as the board hands it on: its value at each sample's end.
            let t = t0 + (i + 1) as f64 / fs;
            *x = (std::f64::consts::TAU * 660.0 * t).sin();
        }
        let (t1_in, t2_in) = match patch {
            Patch::SelfFm(own) => (
                Some(tz(
                    1.0,
                    Modulator::MixWithSelf {
                        samples: Signal::Const(0.0),
                        other: Signal::Const(0.0),
                        own: Signal::Const(own),
                    },
                    f1,
                )),
                None,
            ),
            Patch::Cross(d1, d2) => (
                Some(tz(d2, Modulator::OtherVoice, f1)),
                Some(tz(d1, Modulator::OtherVoice, f2)),
            ),
            Patch::External(d) => (
                Some(tz(d, Modulator::Samples(Signal::Samples(&ext)), f1)),
                None,
            ),
            Patch::Static => (
                Some(tz(1.0, Modulator::Samples(Signal::Const(0.0)), f1)),
                None,
            ),
            Patch::Off => (None, None),
        };
        let tzs = [t1_in.as_ref(), t2_in.as_ref()];
        if standard_entry {
            process_pair(&mut voices, BLOCK, [&i1, &i2], tzs, &mut outs, None);
        } else {
            process_pair_with(
                &mut voices,
                BLOCK,
                [&i1, &i2],
                tzs,
                &mut outs,
                None,
                quality,
            );
        }
        for k in 0..2 {
            res.osc[k].extend_from_slice(&outs[k].osc_a);
            res.adc[k].extend_from_slice(&outs[k].adc1);
        }
    }
    res
}

/// Thru-zero inputs at a constant `depth` and `f₀`.
const fn tz(depth: f64, modulator: Modulator<'_>, f: f64) -> TzfmInputs<'_> {
    TzfmInputs {
        depth: Signal::Const(depth),
        modulator,
        f0: Some(Signal::Const(f)),
        sync: &[],
    }
}

/// RMS of `a − b` relative to the RMS of `b` (after `skip` samples).
fn rel(a: &[f64], b: &[f64], skip: usize) -> f64 {
    let (a, b) = (&a[skip..], &b[skip..]);
    let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
    let r: f64 = b.iter().map(|y| y * y).sum();
    (d / r.max(1e-300)).sqrt()
}

/// Pieces per sample of the fine stepping the others are measured against.
const FINE: u32 = 64;

/// The standard stepping through the `_with` entry points is the standard stepping.
#[test]
fn standard_through_the_quality_entry_is_bit_identical() {
    for patch in [
        Patch::SelfFm(0.7),
        Patch::Cross(0.6, 0.4),
        Patch::External(1.5),
    ] {
        let shapes = [Shape::Saw, Shape::Tri];
        let a = run(
            patch,
            shapes,
            TzCore::Circuit,
            OscQuality::Standard,
            true,
            0.02,
        );
        let b = run(
            patch,
            shapes,
            TzCore::Circuit,
            OscQuality::Standard,
            false,
            0.02,
        );
        for k in 0..2 {
            assert!(
                a.adc[k]
                    .iter()
                    .zip(&b.adc[k])
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{patch:?}: voice {k} differs"
            );
        }
    }
}

/// The reference stepping agrees with a fixed fine stepping ([`FINE`] pieces per sample)
/// far more closely than the standard stepping does, for self modulation, thru-zero
/// cross modulation (mutual and one-way) and FM from outside the board.
#[test]
fn reference_converges_where_modulation_is_coupled() {
    assert_eq!(
        OscQuality::Reference.substeps(48_000.0 * OS as f64),
        Some(16)
    );
    let dur = 0.06;
    let skip = 96;
    let cases = [
        ("self-FM saw", Patch::SelfFm(0.7), [Shape::Saw, Shape::Tri]),
        ("self-FM tri", Patch::SelfFm(0.9), [Shape::Tri, Shape::Tri]),
        (
            "cross saw/tri",
            Patch::Cross(0.6, 0.4),
            [Shape::Saw, Shape::Tri],
        ),
        (
            "self-FM pulse",
            Patch::SelfFm(0.7),
            [Shape::Pulse(0.3), Shape::Tri],
        ),
        (
            "cross one-way",
            Patch::Cross(0.0, 0.8),
            [Shape::Saw, Shape::Saw],
        ),
        (
            "cross pulse/saw",
            Patch::Cross(0.5, 0.5),
            [Shape::Pulse(0.4), Shape::Saw],
        ),
        (
            "external FM",
            Patch::External(1.5),
            [Shape::Saw, Shape::Tri],
        ),
    ];
    for (name, patch, shapes) in cases {
        let core = TzCore::Circuit;
        let std = run(patch, shapes, core, OscQuality::Standard, true, dur);
        let r1 = run(patch, shapes, core, OscQuality::Reference, false, dur);
        let r4 = run(
            patch,
            shapes,
            core,
            OscQuality::ReferenceSubsteps(FINE),
            false,
            dur,
        );
        let k = 0;
        let e_std = rel(&std.osc[k], &r4.osc[k], skip);
        let e_ref = rel(&r1.osc[k], &r4.osc[k], skip);
        let a_std = rel(&std.adc[k], &r4.adc[k], skip);
        let a_ref = rel(&r1.adc[k], &r4.adc[k], skip);
        println!(
            "{name}: osc 1 vs fine: standard {:.1} dB, reference {:.1} dB \
             (voice out: {:.1} dB, {:.1} dB)",
            20.0 * e_std.log10(),
            20.0 * e_ref.log10(),
            20.0 * a_std.log10(),
            20.0 * a_ref.log10(),
        );
        assert!(
            e_ref < 0.25 * e_std || e_ref < 1e-9,
            "{name}: reference is {e_ref:.2e} from the fine stepping, standard {e_std:.2e}"
        );
    }
}

/// Where nothing inside the board modulates the oscillators, the reference stepping is
/// the standard one to rounding, without thru-zero inputs and with a core running
/// unmodulated (the pieces' exact moments assemble the sample's).
#[test]
fn reference_equals_standard_for_a_static_oscillator() {
    let shapes = [Shape::Saw, Shape::Pulse(0.3)];
    let std = run(
        Patch::Off,
        shapes,
        TzCore::Circuit,
        OscQuality::Standard,
        true,
        0.03,
    );
    let rf = run(
        Patch::Off,
        shapes,
        TzCore::Circuit,
        OscQuality::Reference,
        false,
        0.03,
    );
    for k in 0..2 {
        let (e, a) = (
            rel(&rf.osc[k], &std.osc[k], 0),
            rel(&rf.adc[k], &std.adc[k], 0),
        );
        println!("no thru-zero inputs, voice {k}: osc {e:.1e}, voice out {a:.1e}");
        assert!(
            e < 1e-9 && a < 1e-9,
            "no thru-zero inputs: voice {k} differs"
        );
    }
    for core in [TzCore::Ideal, TzCore::Circuit] {
        for shape in [Shape::Saw, Shape::Tri, Shape::Pulse(0.3)] {
            let shapes = [shape, Shape::Tri];
            let std = run(
                Patch::Static,
                shapes,
                core,
                OscQuality::Standard,
                true,
                0.03,
            );
            let rf = run(
                Patch::Static,
                shapes,
                core,
                OscQuality::Reference,
                false,
                0.03,
            );
            let e = rel(&rf.osc[0], &std.osc[0], 0);
            let a = rel(&rf.adc[0], &std.adc[0], 0);
            println!(
                "static {core:?} {shape:?}: osc {:.1} dB, voice out {:.1} dB",
                20.0 * e.log10(),
                20.0 * a.log10()
            );
            assert!(
                e < 1e-9 && a < 1e-9,
                "{core:?} {shape:?}: {e:.2e} / {a:.2e}"
            );
        }
    }
}

/// Deep self modulation and deep thru-zero cross modulation (saw, triangle and pulse):
/// the reference stepping is deterministic and every output finite and bounded.
#[test]
fn reference_is_deterministic_and_finite_under_deep_modulation() {
    let cases = [
        (Patch::SelfFm(1.0), [Shape::Saw, Shape::Tri]),
        (Patch::SelfFm(1.0), [Shape::Pulse(0.25), Shape::Tri]),
        (Patch::Cross(1.0, 1.0), [Shape::Saw, Shape::Tri]),
        (Patch::Cross(1.0, 1.0), [Shape::Pulse(0.5), Shape::Saw]),
        (Patch::External(4.0), [Shape::Tri, Shape::Saw]),
    ];
    for (patch, shapes) in cases {
        for core in [TzCore::Ideal, TzCore::Circuit] {
            let a = run(patch, shapes, core, OscQuality::Reference, false, 0.03);
            let b = run(patch, shapes, core, OscQuality::Reference, false, 0.03);
            for k in 0..2 {
                assert!(
                    a.adc[k]
                        .iter()
                        .zip(&b.adc[k])
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{patch:?} {shapes:?} {core:?}: voice {k} not deterministic"
                );
                assert!(
                    a.osc[k].iter().all(|x| x.is_finite() && x.abs() <= 1.0),
                    "{patch:?} {shapes:?} {core:?}: osc {k} out of range"
                );
                assert!(
                    a.adc[k].iter().all(|x| x.is_finite() && x.abs() < 10.0),
                    "{patch:?} {shapes:?} {core:?}: voice {k} out of range"
                );
            }
        }
    }
}
