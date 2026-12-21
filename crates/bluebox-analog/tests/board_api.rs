//! The board's public API: construction defaults, accessors, the voices' shared
//! rails, temperature changes, the TZFM entry without add-on inputs, and pinned
//! characterisation values of short deterministic renders.
//!
//! The renders avoid timer resets so that no reset table has to be built (that takes
//! seconds), and stay short enough for debug builds.

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

use bluebox_analog::board::{AnalogBoard, BoardOutput, BoardParams};
use bluebox_analog::precision::Precision;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::vca::Headroom;
use bluebox_analog::vca_gate::VcaGate;
use bluebox_analog::voice::{DEFAULT_SAMPLE_RATE, Probes, Supplies, Thermal};
use bluebox_math::Det as _;

fn quiet(seed: u64) -> BoardParams {
    BoardParams {
        seed,
        noise: false,
        thermal: Thermal::off(),
        ..BoardParams::default()
    }
}

/// A free-running ramp (no resets) into an open filter and VCA, with a tone on DAC2.
fn inputs(dac2: &[f64]) -> VoiceInputs<'_> {
    VoiceInputs {
        cv: CvInputs {
            wave_shape_a: Signal::Const(1.0),
            wave_select: Signal::Const(4.0),
            balance: Signal::Const(5.0),
            frequency: Signal::Const(3.0),
            resonance: Signal::Const(1.0),
            gain: Signal::Const(4.0),
            ..CvInputs::stock()
        },
        dac2: Signal::Samples(dac2),
        ..VoiceInputs::default()
    }
}

fn tone(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.8 * (std::f64::consts::TAU * 1000.0 * i as f64 / DEFAULT_SAMPLE_RATE).det_sin())
        .collect()
}

#[test]
fn default_parameters() {
    let p = BoardParams::default();
    assert_eq!(p.seed, 0);
    assert_eq!(p.temperature_c, 25.0);
    assert_eq!(p.tolerances, Tolerances::typical());
    assert_eq!(p.sample_rate_hz, DEFAULT_SAMPLE_RATE);
    assert_eq!(DEFAULT_SAMPLE_RATE, 384_000.0);
    assert!(p.noise);
    assert_eq!(p.thermal, Thermal::default());
    assert_eq!(p.precision, Precision::Reference);
    assert_eq!(p.headroom, Headroom::Analog);
    assert_eq!(p.vca_gate, VcaGate::Off);
    let t = Thermal::default();
    assert!(t.enabled && t.start_warm);
    assert_eq!((t.theta_ja, t.tau_s, t.power_w), (60.0, 60.0, 0.24));
    assert!(!Thermal::off().enabled);
    assert_eq!(Supplies::NOMINAL.vcc, 12.0);
    assert_eq!(Supplies::NOMINAL.vee, -5.0);
}

#[test]
fn voices_share_the_drawn_rails_and_take_the_board_settings() {
    let p = BoardParams {
        seed: 42,
        temperature_c: 31.0,
        sample_rate_hz: 192_000.0,
        ..quiet(42)
    };
    let board = AnalogBoard::new(p);
    let s = *board.supplies();
    // Drawn around the nominal rails within the regulators' tolerances.
    assert!((s.vcc / 12.0 - 1.0).abs() <= 0.03 + 1e-12, "{s:?}");
    assert!((s.vee / -4.9 - 1.0).abs() <= 0.02 + 1e-12, "{s:?}");
    assert!((s.v5a / 5.0 - 1.0).abs() <= 0.04 + 1e-12, "{s:?}");
    assert!((s.v_bias / 2.25 - 1.0).abs() <= 0.02 + 1e-12, "{s:?}");
    for v in board.voices() {
        assert_eq!(v.components().supplies, s);
        assert_eq!(v.sample_rate(), 192_000.0);
        assert_eq!(v.params().temperature_c, 31.0);
        assert!((v.chip_temperature_c() - 31.0).abs() < 1e-12, "thermal off");
        assert_eq!(v.sample_index(), 0);
    }
    let [l, r] = board.voices();
    assert_ne!(
        l.params().seed,
        r.params().seed,
        "voices draw their own parts"
    );
    assert_ne!(l.components(), r.components());
    // Same seed, same board; the parts carry the same rails.
    let again = AnalogBoard::new(p);
    assert_eq!(*again.supplies(), s);
    assert_eq!(again.voices()[0].components(), l.components());
    let (voices, _cmp, supplies) = again.into_parts();
    assert_eq!(supplies, s);
    assert_eq!(voices[1].components(), r.components());
    // A different seed draws different rails.
    assert_ne!(*AnalogBoard::new(quiet(43)).supplies(), s);
}

#[test]
fn ambient_temperature_reaches_both_voices() {
    let mut board = AnalogBoard::new(quiet(3));
    let cut0 = board.voices()[0].filter().cutoff_hz();
    board.set_ambient_temperature(45.0);
    for v in board.voices() {
        assert!((v.chip_temperature_c() - 45.0).abs() < 1e-12);
    }
    // The uncompensated exponential converter: kT/q grows, the cutoff at a fixed CV moves.
    assert_ne!(board.voices()[0].filter().cutoff_hz(), cut0);
    board.voices_mut()[1].set_ambient_temperature(10.0);
    assert!((board.voices()[1].chip_temperature_c() - 10.0).abs() < 1e-12);
    assert!((board.voices()[0].chip_temperature_c() - 45.0).abs() < 1e-12);
}

#[test]
fn tzfm_entry_without_add_on_inputs_is_bit_identical() {
    let n = 600;
    let d = tone(n);
    let inp = inputs(&d);
    let mut a = AnalogBoard::new(quiet(11));
    let mut b = AnalogBoard::new(quiet(11));
    let (mut oa, mut ob) = (BoardOutput::default(), BoardOutput::default());
    for _ in 0..2 {
        a.process(n, [&inp, &inp], &mut oa, None);
        b.process_tzfm(n, [&inp, &inp], [None, None], &mut ob, None);
        assert_eq!(oa, ob);
        assert_eq!(oa.adc1.len(), n);
    }
    assert_eq!(a.voices()[0].sample_index(), 2 * n as u64);
    assert!((a.voices()[0].time() - 2.0 * n as f64 / DEFAULT_SAMPLE_RATE).abs() < 1e-15);
    assert_eq!(a.comparator_output(), b.comparator_output());
}

#[test]
fn probes_are_filled_per_sample_for_both_voices() {
    let n = 300;
    let d = tone(n);
    let inp = inputs(&d);
    let mut board = AnalogBoard::new(quiet(5));
    let mut out = BoardOutput::default();
    let mut probes = [Probes::default(), Probes::default()];
    board.process(n, [&inp, &inp], &mut out, Some(&mut probes));
    for (k, p) in probes.iter().enumerate() {
        for len in [
            p.ct.len(),
            p.mix.len(),
            p.pin15.len(),
            p.vcf_out.len(),
            p.vca_out.len(),
            p.dac2.len(),
            p.vca_in.len(),
            p.iv_out.len(),
            p.adc1.len(),
            p.cv.len(),
            p.slope_a.len(),
        ] {
            assert_eq!(len, n);
        }
        let adc: Vec<f64> = out.adc1.iter().map(|s| s[k]).collect();
        assert_eq!(p.adc1, adc, "voice {k}");
        // The control pins as seen by the chip: balance, frequency, resonance, gain.
        let last = p.cv[n - 1];
        assert!(
            (last[0] - 5.0).abs() < 0.05 && (last[3] - 4.0).abs() < 0.05,
            "{last:?}"
        );
    }
    // Probes of a second block replace the first; extend_from accumulates.
    let mut all = probes[0].clone();
    board.process(n, [&inp, &inp], &mut out, Some(&mut probes));
    assert_eq!(probes[0].ct.len(), n);
    all.extend_from(&probes[0]);
    assert_eq!(all.ct.len(), 2 * n);
    assert_eq!(all.adc1[n..], probes[0].adc1[..]);
}

/// FNV-1a over the bit patterns of the samples.
fn fnv(x: impl IntoIterator<Item = f64>) -> u64 {
    x.into_iter().fold(0xCBF2_9CE4_8422_2325_u64, |h, v| {
        v.to_bits()
            .to_le_bytes()
            .iter()
            .fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3))
    })
}

#[test]
fn short_quiet_render_is_reproducible() {
    let n = 800;
    let d = tone(n);
    let inp = inputs(&d);
    // the scalar CB-SPMP kernels, the same on every machine (see `tests/golden.rs`)
    cb_spmp_handover::simd::set_force_scalar(true);
    let render = || {
        let mut board = AnalogBoard::new(quiet(7));
        let mut out = BoardOutput::default();
        board.process(n, [&inp, &inp], &mut out, None);
        out
    };
    let (a, b) = (render(), render());
    assert_eq!(a, b);
    let h = fnv(a.adc1.iter().flatten().copied());
    assert_eq!(h, fnv(b.adc1.iter().flatten().copied()));
    // Pinned: any change to the voice model's numerics shows up here (re-recorded when the
    // oscillators moved to CB-SPMP).
    assert_eq!(h, 0xe494_ea1f_1601_9803, "render checksum {h:#018x}");
    assert!(
        a.adc1
            .iter()
            .flatten()
            .all(|v| v.is_finite() && v.abs() < 6.0)
    );
    // The voices are different units: their outputs differ.
    assert!(a.adc1.iter().any(|s| s[0] != s[1]));
}
