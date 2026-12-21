//! Component accessors and settings reached through the voice and the board: output
//! staging, the soft limit's knee, fast numerics against the reference, the reset
//! network of converter A, and the comparator's drawn parameters.

#![allow(clippy::cast_precision_loss, clippy::float_cmp)]

use bluebox_analog::board::{AnalogBoard, BoardParams};
use bluebox_analog::precision::Precision;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::vca::{Headroom, OversampledLimit};
use bluebox_analog::voice::{DEFAULT_SAMPLE_RATE, Thermal, Voice, VoiceOutput, VoiceParams};

fn voice(precision: Precision, headroom: Headroom) -> Voice {
    Voice::new(VoiceParams {
        seed: 8,
        noise: false,
        thermal: Thermal::off(),
        precision,
        headroom,
        ..VoiceParams::default()
    })
}

/// A hot free-running ramp with resonance and a DAC2 tone.
fn render(v: &mut Voice, n: usize) -> Vec<f64> {
    let dac2: Vec<f64> = (0..n)
        .map(|i| 1.5 * (std::f64::consts::TAU * 2000.0 * i as f64 / DEFAULT_SAMPLE_RATE).sin())
        .collect();
    let gain: Vec<f64> = (0..n).map(|i| 2.0 + 2.5 * (i as f64 / n as f64)).collect();
    let inp = VoiceInputs {
        cv: CvInputs {
            wave_shape_a: Signal::Const(3.0),
            wave_select: Signal::Const(4.0),
            balance: Signal::Const(5.0),
            frequency: Signal::Const(1.0),
            resonance: Signal::Const(3.0),
            gain: Signal::Samples(&gain),
            ..CvInputs::stock()
        },
        dac2: Signal::Samples(&dac2),
        ..VoiceInputs::default()
    };
    let mut out = VoiceOutput::default();
    v.process(n, &inp, &mut out, None);
    out.adc1
}

#[test]
fn output_staging_follows_the_parameters() {
    let analog = voice(Precision::Reference, Headroom::Analog);
    let stock = voice(Precision::Reference, Headroom::Stock);
    assert_eq!(Headroom::default(), Headroom::Analog);
    assert_eq!(analog.vca().headroom(), Headroom::Analog);
    assert_eq!(stock.vca().headroom(), Headroom::Stock);
    let limit = OversampledLimit::new(1.0, 1.5);
    assert_eq!(limit.knee().onset(), 1.0);
    assert_eq!(limit.knee().ceiling(), 1.5);
    // Same parts either way.
    assert_eq!(analog.vca().params(), stock.vca().params());
}

#[test]
fn fast_numerics_stay_close_to_the_reference() {
    for headroom in [Headroom::Analog, Headroom::Stock] {
        let a = render(&mut voice(Precision::Reference, headroom), 3000);
        let b = render(&mut voice(Precision::Fast, headroom), 3000);
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        let peak = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(peak > 0.1, "{headroom:?}: the render is audible ({peak} V)");
        // Far below the codec's noise floor (about 5 µV rms at ADC1). The fast converter
        // current moves the CB-SPMP oscillators' exact edges by its rounding; 1.07e-7 V
        // over this run.
        assert!(worst < 2e-7, "{headroom:?}: {worst:e} V");
    }
}

#[test]
fn small_signals_stay_on_the_linear_output_solver() {
    let mut v = voice(Precision::Reference, Headroom::Stock);
    let n = 2000;
    let inp = VoiceInputs::default();
    let mut out = VoiceOutput::default();
    v.process(n, &inp, &mut out, None);
    assert_eq!(v.output_stage().nonlinear_steps(), 0);
    let p = v.output_stage().params();
    assert!(p.v_bias > 2.0 && p.v_bias < 2.5, "{}", p.v_bias);
}

#[test]
fn converter_reset_network_matches_the_drawn_parts() {
    let v = voice(Precision::Reference, Headroom::Analog);
    let p = v.components().converter_a;
    let net = v.converter().reset_network();
    assert!((net.capacitance() - (p.ct + p.c_stray)).abs() < 1e-24);
    let vt = bluebox_analog::physics::thermal_voltage(bluebox_analog::physics::kelvin(25.0));
    assert!((net.vt() - vt).abs() < 1e-9, "{}", net.vt());
}

#[test]
fn comparator_parameters_and_initial_level() {
    let board = AnalogBoard::new(BoardParams {
        seed: 12,
        noise: false,
        ..BoardParams::default()
    });
    let supply = board.supplies().v5a;
    assert!(!board.comparator_output());
    let (_, cmp, _) = board.into_parts();
    let p = cmp.params();
    assert_eq!(
        p.v_ref_supply, supply,
        "reference from the +5 V analog rail"
    );
    assert!(!cmp.output());
    assert_eq!(Tolerances::default(), Tolerances::typical());
}
