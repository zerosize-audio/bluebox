//! Level plan: how loud a full-scale waveform is at each stage, against the voice chip's
//! data-sheet figures and the codec's input range.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use common::{FS, reset_train};
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::voice::{Probes, Thermal, Voice, VoiceOutput, VoiceParams};

const H: f64 = 1.0 / FS;

/// AD1836 ADC full scale: 2.18 V rms differential, ±3.08 V peak.
const ADC_FS_PEAK: f64 = 3.08;

/// Peak excursions about the mean of the VCA output current (A) and of the ADC1 input
/// (V) over the last 0.2 s of a 0.6 s note: oscillator A as a pulse at full level
/// through the filter at frequency CV `v_freq` and resonance `v_res`, VCA fully open.
fn full_scale_pulse(seed: u64, f: f64, v_pw_frac: f64, v_freq: f64, v_res: f64) -> (f64, f64) {
    let mut v = Voice::new(VoiceParams {
        seed,
        tolerances: Tolerances::typical(),
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    let p = v.components().converter_a;
    // Ramp peak 5 V, as the firmware sets it (pulse shapes).
    let v_ws = 5.0 * p.rt * (p.ct + p.c_stray) * f;
    let n = (0.6 * FS) as usize;
    let edges = reset_train(0.001, 1.0 / f, 2e-6, n as f64 * H);
    let inputs = VoiceInputs {
        cv: CvInputs {
            wave_shape_a: Signal::Const(v_ws),
            wave_select: Signal::Const(1.8),
            pulse_width_a: Signal::Const(5.0 * v_pw_frac),
            balance: Signal::Const(2.0),
            frequency: Signal::Const(v_freq),
            resonance: Signal::Const(v_res),
            gain: Signal::Const(5.0),
            ..CvInputs::stock()
        },
        reset: &edges,
        ..VoiceInputs::default()
    };
    let mut out = VoiceOutput::default();
    let mut pr = Probes::default();
    v.process(n, &inputs, &mut out, Some(&mut pr));
    let from = n - (0.2 * FS) as usize;
    let excursion = |x: &[f64]| {
        let m = x.iter().sum::<f64>() / x.len() as f64;
        x.iter().fold(0.0f64, |a, &s| a.max((s - m).abs()))
    };
    (excursion(&pr.vca_out[from..]), excursion(&out.adc1[from..]))
}

/// The AS3397 data sheet: with 4.7 k from the filter output to the gain-set input (the
/// the instrument's value) the maximum output current is ≈ ±150 µA; the instrument's return path
/// (8.2 k I/V and a unity inverter, differential) turns that into ±2.5 V, inside the
/// codec's ±3.08 V. A full-level pulse with mid-range resonance (bank 1 program 1 runs
/// its right voice like this) reaches that maximum and stays inside the codec's range.
/// With unity current gain in the VCA it drove ±320 µA and ±5 V.
///
/// The resonance pair amplifies output minus input, so a pulse edge's ringing is
/// bounded by the pair's range rather than riding on a linear (1 + k) input gain: the
/// resonant peaks sit ≈ 1 dB lower than with the earlier output-only feedback
/// (≈ ±105–120 µA at 1.8 V against ±115–137 µA); the pass band without resonance is
/// unchanged.
#[test]
fn full_level_pulse_with_resonance_stays_inside_the_codec_range() {
    for seed in 1..=3 {
        // Cutoff ≈ 0.7, 4.8 and 22 kHz.
        for v_freq in [0.6, -0.8, -1.9] {
            let (i_pk, adc_pk) = full_scale_pulse(seed, 32.75, 0.5, v_freq, 1.8);
            eprintln!(
                "seed {seed} freq {v_freq} V res 1.8 V: VCA output ±{:.1} µA, ADC1 ±{adc_pk:.3} V",
                i_pk * 1e6
            );
            assert!((100e-6..185e-6).contains(&i_pk), "±{:.1} µA", i_pk * 1e6);
            assert!(adc_pk < ADC_FS_PEAK, "ADC1 ±{adc_pk:.3} V");
        }
    }
}

/// Without resonance the same pulse leaves about 6 dB of headroom for resonance and
/// for the 10 µF coupling network's tilt (it was 0.3 dB over full scale).
#[test]
fn full_level_pulse_without_resonance_leaves_headroom() {
    for seed in 1..=3 {
        let (i_pk, adc_pk) = full_scale_pulse(seed, 32.75, 0.5, -1.9, 0.0);
        let dbfs = 20.0 * (adc_pk / ADC_FS_PEAK).log10();
        eprintln!(
            "seed {seed}: VCA output ±{:.1} µA, ADC1 ±{adc_pk:.3} V ({dbfs:.1} dBFS)",
            i_pk * 1e6
        );
        assert!((-9.0..-4.0).contains(&dbfs), "{dbfs:.1} dBFS");
    }
}
