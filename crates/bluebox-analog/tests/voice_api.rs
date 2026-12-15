//! The voice's public API: defaults, accessors, the VCA gate switch, the TZFM entry
//! points (bypass identity, the three cores, sync, the pair entry, panics), and the
//! input-length checks. Renders are short and use no timer resets, so no reset table
//! has to be built.

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

use bluebox_analog::cv::CvPin;
use bluebox_analog::precision::Precision;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::vca::Headroom;
use bluebox_analog::vca_gate::{GateCounts, VcaGate};
use bluebox_analog::voice::{
    DEFAULT_SAMPLE_RATE, Probes, Thermal, Voice, VoiceOutput, VoiceParams, process_pair,
    process_pair_split,
};

fn quiet(seed: u64) -> Voice {
    Voice::new(VoiceParams {
        seed,
        tolerances: Tolerances::nominal(),
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    })
}

fn inputs() -> VoiceInputs<'static> {
    VoiceInputs {
        cv: CvInputs {
            wave_shape_a: Signal::Const(2.0),
            wave_select: Signal::Const(4.0),
            balance: Signal::Const(5.0),
            frequency: Signal::Const(2.0),
            gain: Signal::Const(4.0),
            ..CvInputs::stock()
        },
        ..VoiceInputs::default()
    }
}

fn run(v: &mut Voice, n: usize) -> VoiceOutput {
    let mut out = VoiceOutput::default();
    v.process(n, &inputs(), &mut out, None);
    out
}

#[test]
fn default_parameters() {
    let p = VoiceParams::default();
    assert_eq!(p.seed, 0);
    assert_eq!(p.temperature_c, 25.0);
    assert_eq!(p.tolerances, Tolerances::typical());
    assert_eq!(p.sample_rate_hz, DEFAULT_SAMPLE_RATE);
    assert!(p.noise);
    assert_eq!(p.thermal, Thermal::default());
    assert_eq!(p.precision, Precision::Reference);
    assert_eq!(p.headroom, Headroom::Analog);
    assert_eq!(p.vca_gate, VcaGate::Off);
}

#[test]
fn accessors_reflect_the_construction() {
    let mut v = quiet(4);
    assert_eq!(v.params().seed, 4);
    assert_eq!(v.sample_rate(), DEFAULT_SAMPLE_RATE);
    assert_eq!(v.sample_index(), 0);
    assert_eq!(v.time(), 0.0);
    assert!((v.chip_temperature_c() - 25.0).abs() < 1e-12);
    assert!(v.tzfm().is_none());
    assert!(v.vca_gate().is_none() && v.phase_reset().is_none());
    assert_eq!(v.converter().params(), &v.components().converter_a);
    assert_eq!(v.filter().params(), &v.components().filter);
    let closed = v.vca_closed_below();
    assert!(
        closed.is_finite() && closed > 0.0 && closed < 1.0,
        "{closed}"
    );
    let _ = (v.vca(), v.output_stage());
    let out = run(&mut v, 500);
    assert_eq!(out.adc1.len(), 500);
    assert_eq!(out.iv_out.len(), 500);
    assert_eq!(v.sample_index(), 500);
    // Pin currents at the last sample's voltages, one per pin, in pin order.
    let currents = v.cv_pin_currents();
    for ((pin, i), want) in currents.iter().zip(CvPin::ALL) {
        assert_eq!(*pin, want);
        assert!(i.is_finite() && i.abs() < 1e-3, "{pin:?}: {i}");
    }
    let gain = currents.iter().find(|(p, _)| *p == CvPin::Gain).unwrap().1;
    assert_eq!(gain, v.cv_pin_current(CvPin::Gain, 4.0));
}

#[test]
fn vca_gate_mode_switches_the_add_ons() {
    let mut v = quiet(1);
    v.set_vca_gate(VcaGate::Off);
    assert!(v.vca_gate().is_none() && v.phase_reset().is_none());
    v.set_vca_gate(VcaGate::XGate);
    assert_eq!(v.params().vca_gate, VcaGate::XGate);
    assert!(v.vca_gate().is_some() && v.phase_reset().is_some());
    let g = v.vca_gate().unwrap();
    assert!(g.is_closed(), "a gate put in starts closed");
    assert_eq!(g.lag(), 0, "nothing buffered yet");
    assert_eq!(g.counts(), GateCounts::default());
    v.set_vca_gate(VcaGate::ZeroCross);
    assert!(v.vca_gate().is_some() && v.phase_reset().is_none());
    v.set_vca_gate(VcaGate::Off);
    assert!(v.vca_gate().is_none() && v.phase_reset().is_none());
    assert_eq!(VcaGate::default(), VcaGate::Off);
    for mode in [VcaGate::Off, VcaGate::ZeroCross, VcaGate::XGate] {
        assert_eq!(mode.gates(), mode != VcaGate::Off);
        assert_eq!(mode.resets_phase(), mode == VcaGate::XGate);
    }
}

#[test]
fn x_gate_voice_runs_and_counts_onsets() {
    let mut v = Voice::new(VoiceParams {
        vca_gate: VcaGate::XGate,
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    let onset = [100.0 / DEFAULT_SAMPLE_RATE];
    let inp = VoiceInputs {
        onset: &onset,
        ..inputs()
    };
    let mut out = VoiceOutput::default();
    v.process(400, &inp, &mut out, None);
    assert!(out.adc1.iter().all(|x| x.is_finite()));
    assert_eq!(v.phase_reset().unwrap().resets(), 1);
}

fn tz_cfg(core: TzCore) -> TzfmConfig {
    TzfmConfig {
        core,
        params: TzfmParams::ideal(),
        thru_zero: true,
    }
}

#[test]
fn tzfm_at_depth_zero_is_bit_identical_to_plain_processing() {
    let n = 700;
    let m: Vec<f64> = (0..n).map(|i| (i as f64 * 0.05).sin()).collect();
    let tz = TzfmInputs {
        depth: Signal::Const(0.0),
        modulator: Modulator::Samples(Signal::Samples(&m)),
        f0: Some(Signal::Const(400.0)),
        sync: &[],
    };
    for core in [TzCore::Circuit, TzCore::Ideal, TzCore::Naive] {
        let mut a = quiet(2);
        let mut b = quiet(2);
        b.set_tzfm(Some(tz_cfg(core)));
        assert_eq!(b.tzfm().unwrap().config().core, core);
        let plain = run(&mut a, n);
        let mut out = VoiceOutput::default();
        b.process_tzfm(n, &inputs(), &tz, &mut out, None);
        assert_eq!(plain, out, "{core:?}");
        assert!(!b.tzfm().unwrap().engaged());
    }
    // No add-on configured: also identical.
    let mut a = quiet(2);
    let mut b = quiet(2);
    let mut out = VoiceOutput::default();
    b.process_tzfm(n, &inputs(), &tz, &mut out, None);
    assert_eq!(run(&mut a, n), out);
    // Removing the add-on.
    b.set_tzfm(Some(tz_cfg(TzCore::Ideal)));
    b.set_tzfm(None);
    assert!(b.tzfm().is_none());
}

/// A short engaged TZFM render: `(adc1, slope_a)` of the voice.
fn engaged(core: TzCore, syncs: &[f64]) -> (Vec<f64>, Vec<f64>, bool) {
    let n = 1500;
    let m: Vec<f64> = (0..n)
        .map(|i| (std::f64::consts::TAU * 900.0 * i as f64 / DEFAULT_SAMPLE_RATE).sin())
        .collect();
    let tz = TzfmInputs {
        depth: Signal::Const(0.5),
        modulator: Modulator::Samples(Signal::Samples(&m)),
        f0: Some(Signal::Const(600.0)),
        sync: syncs,
    };
    let mut v = quiet(6);
    v.set_tzfm(Some(tz_cfg(core)));
    let mut out = VoiceOutput::default();
    let mut probes = Probes::default();
    v.process_tzfm(n, &inputs(), &tz, &mut out, Some(&mut probes));
    (out.adc1, probes.slope_a, v.tzfm().unwrap().engaged())
}

#[test]
fn engaged_cores_run_and_differ() {
    let (a_ideal, s_ideal, e_ideal) = engaged(TzCore::Ideal, &[]);
    let (a_naive, s_naive, e_naive) = engaged(TzCore::Naive, &[]);
    let (a_circ, s_circ, e_circ) = engaged(TzCore::Circuit, &[]);
    assert!(e_ideal && e_naive && e_circ, "depth 0.5 engages the add-on");
    for s in [&s_ideal, &s_naive, &s_circ] {
        assert!(s.iter().all(|x| x.is_finite() && x.abs() <= 1.0 + 1e-9));
    }
    for a in [&a_ideal, &a_naive, &a_circ] {
        assert!(a.iter().all(|x| x.is_finite()));
    }
    // The ideal parts make the circuit core equal to the ideal one (to rounding of the
    // reconstruction); the naive core is point-sampled and so differs visibly.
    let d_circ = s_ideal
        .iter()
        .zip(&s_circ)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    let d_naive = s_ideal
        .iter()
        .zip(&s_naive)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(d_circ < 1e-6, "{d_circ}");
    assert!(d_naive > 1e-3, "{d_naive}");
    // Deterministic.
    assert_eq!(engaged(TzCore::Circuit, &[]).0, a_circ);
}

#[test]
fn sync_instants_restart_every_core() {
    let syncs = [400.5 / DEFAULT_SAMPLE_RATE, 900.25 / DEFAULT_SAMPLE_RATE];
    for core in [TzCore::Ideal, TzCore::Naive, TzCore::Circuit] {
        let (_, free, _) = engaged(core, &[]);
        let (_, synced, _) = engaged(core, &syncs);
        assert_eq!(
            free[..400],
            synced[..400],
            "{core:?}: before the first sync"
        );
        assert!(
            free[401..].iter().zip(&synced[401..]).any(|(a, b)| a != b),
            "{core:?}: the sync changes the waveform"
        );
    }
}

#[test]
fn pair_entry_matches_single_voices_and_cross_modulates() {
    let n = 600;
    let m: Vec<f64> = (0..n).map(|i| (i as f64 * 0.01).sin()).collect();
    let samples = TzfmInputs {
        depth: Signal::Const(0.3),
        modulator: Modulator::Samples(Signal::Samples(&m)),
        f0: Some(Signal::Const(500.0)),
        sync: &[],
    };
    let mk = |seed| {
        let mut v = quiet(seed);
        v.set_tzfm(Some(tz_cfg(TzCore::Ideal)));
        v
    };
    // Sample-stream modulators: the pair gives what each voice gives alone.
    let (mut a, mut b) = (mk(1), mk(2));
    let mut solo = [VoiceOutput::default(), VoiceOutput::default()];
    a.process_tzfm(n, &inputs(), &samples, &mut solo[0], None);
    b.process_tzfm(n, &inputs(), &samples, &mut solo[1], None);
    #[allow(clippy::large_stack_arrays)]
    let mut voices = [mk(1), mk(2)];
    let mut outs = [VoiceOutput::default(), VoiceOutput::default()];
    let inp = inputs();
    process_pair(
        &mut voices,
        n,
        [&inp, &inp],
        [Some(&samples), Some(&samples)],
        &mut outs,
        None,
    );
    assert_eq!(outs, solo);

    // Voice 0 modulated by voice 1 (and by a mix), through the split entry with probes.
    let other = TzfmInputs {
        modulator: Modulator::OtherVoice,
        ..samples
    };
    let mix = TzfmInputs {
        modulator: Modulator::Mix {
            samples: Signal::Samples(&m),
            other: Signal::Const(0.5),
        },
        ..samples
    };
    for tz0 in [other, mix] {
        #[allow(clippy::large_stack_arrays)]
        let [mut l, mut r] = [mk(1), mk(2)];
        let [mut ol, mut or] = [VoiceOutput::default(), VoiceOutput::default()];
        let [mut pl, mut pr] = [Probes::default(), Probes::default()];
        process_pair_split(
            [&mut l, &mut r],
            n,
            [&inp, &inp],
            [Some(&tz0), None],
            [&mut ol, &mut or],
            [Some(&mut pl), Some(&mut pr)],
        );
        assert!(l.tzfm().unwrap().engaged());
        assert_eq!(ol.adc1.len(), n);
        assert_eq!(pl.slope_a.len(), n);
        assert!(ol.adc1.iter().all(|x| x.is_finite()));
        // The unmodulated voice runs as it would alone.
        let mut alone = mk(2);
        let mut o = VoiceOutput::default();
        alone.process(n, &inp, &mut o, None);
        assert_eq!(or, o);
        // The modulated one differs from the sample-stream-only run.
        assert_ne!(ol.adc1, solo[0].adc1);
    }
    // Both directions at once.
    #[allow(clippy::large_stack_arrays)]
    let mut voices = [mk(1), mk(2)];
    process_pair(
        &mut voices,
        n,
        [&inp, &inp],
        [Some(&other), Some(&other)],
        &mut outs,
        None,
    );
    assert!(outs.iter().all(|o| o.adc1.iter().all(|x| x.is_finite())));
}

#[test]
#[should_panic(expected = "cross-voice modulation needs process_pair")]
fn single_voice_cannot_take_the_other_voice_as_modulator() {
    let tz = TzfmInputs {
        modulator: Modulator::OtherVoice,
        ..TzfmInputs::default()
    };
    let mut v = quiet(1);
    v.process_tzfm(10, &inputs(), &tz, &mut VoiceOutput::default(), None);
}

#[test]
#[should_panic(expected = "TZFM streams shorter than the block")]
fn short_tzfm_stream_panics() {
    let d = [0.5; 3];
    let tz = TzfmInputs {
        depth: Signal::Samples(&d),
        ..TzfmInputs::default()
    };
    let mut v = quiet(1);
    v.process_tzfm(10, &inputs(), &tz, &mut VoiceOutput::default(), None);
}

#[test]
#[should_panic(expected = "input streams shorter than the block")]
fn short_cv_stream_panics() {
    let g = [4.0; 5];
    let inp = VoiceInputs {
        cv: CvInputs {
            gain: Signal::Samples(&g),
            ..CvInputs::stock()
        },
        ..VoiceInputs::default()
    };
    let mut v = quiet(1);
    v.process(6, &inp, &mut VoiceOutput::default(), None);
}

#[test]
fn signals_and_cv_defaults() {
    assert_eq!(Signal::default(), Signal::Const(0.0));
    assert_eq!(Signal::Const(2.5).at(1_000_000), 2.5);
    assert_eq!(Signal::Samples(&[1.0, 2.0]).at(1), 2.0);
    let stock = CvInputs::default();
    assert_eq!(stock, CvInputs::stock());
    for pin in CvPin::ALL {
        let want = if pin == CvPin::PulseWidthB { 5.0 } else { 0.0 };
        assert_eq!(*stock.pin(pin), Signal::Const(want), "{pin:?}");
    }
}
