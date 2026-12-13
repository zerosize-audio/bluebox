//! Board level: comparator edges, CV pin currents, pole switching, DAC2 path, warm-up.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use common::{FS, ac_rms, reset_train, sine, tone};
use bluebox_analog::board::{AnalogBoard, BoardOutput, BoardParams};
use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::cv::CvPin;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::voice::{Probes, Thermal, Voice, VoiceOutput, VoiceParams};

const H: f64 = 1.0 / FS;

fn board() -> AnalogBoard {
    AnalogBoard::new(BoardParams {
        seed: 42,
        noise: false,
        thermal: Thermal::off(),
        ..BoardParams::default()
    })
}

#[test]
fn comparator_edges_follow_the_oscillator() {
    let mut b = board();
    let f = 500.0;
    let n = (0.6 * FS) as usize;
    let c = b.voices()[0].components().converter_a;
    let v_ws = 2.5 * c.rt * (c.ct + c.c_stray) * f;
    let edges = reset_train(0.001, 1.0 / f, 2e-6, n as f64 * H);
    let osc = VoiceInputs {
        cv: CvInputs {
            wave_shape_a: Signal::Const(v_ws),
            wave_select: Signal::Const(4.0),
            pulse_width_a: Signal::Const(-1.0),
            balance: Signal::Const(5.0),
            frequency: Signal::Const(-2.5),
            gain: Signal::Const(4.5),
            ..CvInputs::stock()
        },
        reset: &edges,
        ..VoiceInputs::default()
    };
    let silent = VoiceInputs::default();
    let mut out = BoardOutput::default();
    // The coupling capacitor settles from its initial charge first.
    b.process(n, [&osc, &silent], &mut out, None);
    let rising: Vec<f64> = out
        .comparator
        .iter()
        .filter(|e| e.high)
        .map(|e| e.time)
        .collect();
    assert!(
        out.comparator
            .windows(2)
            .all(|w| w[0].high != w[1].high && w[1].time > w[0].time)
    );
    // After the 75 ms coupling time constant has settled.
    let late: Vec<f64> = rising.into_iter().filter(|&t| t > 0.5).collect();
    let periods: Vec<f64> = late.windows(2).map(|w| w[1] - w[0]).collect();
    eprintln!(
        "comparator: {} rising edges after 0.5 s, periods {:.3}..{:.3} µs",
        late.len(),
        periods.iter().copied().fold(f64::MAX, f64::min) * 1e6,
        periods.iter().copied().fold(f64::MIN, f64::max) * 1e6
    );
    assert!(late.len() >= 45, "{}", late.len());
    for p in &periods {
        assert!((p * f - 1.0).abs() < 1e-3, "{p}");
    }
}

#[test]
fn cv_pin_currents_match_data_sheet_magnitudes() {
    let b = board();
    let v = &b.voices()[0];
    for pin in CvPin::ALL {
        let i0 = v.cv_pin_current(pin, 0.0);
        let i3 = v.cv_pin_current(pin, 3.0);
        let limit = match pin {
            CvPin::WaveSelect => 300e-9,
            _ => 3e-9,
        };
        eprintln!(
            "pin {:2} {pin:?}: {:.3} nA at 0 V, {:.3} nA at 3 V",
            pin.number(),
            i0 * 1e9,
            i3 * 1e9
        );
        assert!(i0.abs() <= limit && i3.abs() <= limit, "{pin:?}");
    }
    assert!(v.cv_pin_current(CvPin::WaveSelect, 1.8) < -5e-9);
    // Clamp diodes beyond the rails.
    assert!(v.cv_pin_current(CvPin::Frequency, 13.0) > 1e-6);
}

#[test]
fn pole_switch_click_is_bounded() {
    let mut v = Voice::new(VoiceParams {
        seed: 9,
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    let n = 20_000;
    let sw = [
        LogicEdge::new(0.0, true),
        LogicEdge::new(10_000.0 * H, false),
    ];
    let inputs = VoiceInputs {
        cv: CvInputs {
            frequency: Signal::Const(-1.4),
            gain: Signal::Const(4.5),
            ..CvInputs::stock()
        },
        four_pole: &sw,
        ..VoiceInputs::default()
    };
    let mut out = VoiceOutput::default();
    let mut p = Probes::default();
    v.process(n, &inputs, &mut out, Some(&mut p));
    let before = p.vcf_out[9_990];
    let step = p.vcf_out[10_000..10_400]
        .iter()
        .map(|x| (x - before).abs())
        .fold(0.0, f64::max);
    eprintln!("4→2-pole switch: filter output moves {:.2} mV", step * 1e3);
    assert!(step < 0.05, "{step}");
}

#[test]
fn dac2_path_reaches_the_filter() {
    // The 47 k from the DAC2 reconstruction filter sums into pin 15.
    let mut v = Voice::new(VoiceParams {
        seed: 5,
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    let n = 40_000;
    let x = sine(n, 1000.0, 1.0, 0.0, FS);
    let inputs = VoiceInputs {
        cv: CvInputs {
            frequency: Signal::Const(-2.5),
            gain: Signal::Const(4.5),
            ..CvInputs::stock()
        },
        dac2: Signal::Samples(&x),
        ..VoiceInputs::default()
    };
    let mut out = VoiceOutput::default();
    let mut p = Probes::default();
    v.process(n, &inputs, &mut out, Some(&mut p));
    let pin = tone(&p.pin15[20_000..], 1000.0, FS);
    let adc = tone(&out.adc1[20_000..], 1000.0, FS);
    eprintln!(
        "DAC2 1 V peak → pin 15 {:.1} mV, ADC1 {:.3} V peak",
        pin * 1e3,
        adc
    );
    // Divider 1/(47 k·(1/R_src + 1/R_in + 1/47 k)) ≈ 8.2 % (R_src ≈ 8 k): ±1 V gives
    // about half the internal mix's ±175 mV (AS3397: ±1 V through 47 k → ±80 µA at the
    // VCA output, about half its maximum).
    assert!((0.065..0.10).contains(&pin), "{pin}");
    assert!(adc > 0.1, "{adc}");
}

#[test]
fn chip_warms_up_and_the_filter_drifts() {
    let mut v = Voice::new(VoiceParams {
        seed: 1,
        noise: false,
        thermal: Thermal {
            start_warm: false,
            tau_s: 0.5,
            ..Thermal::default()
        },
        ..VoiceParams::default()
    });
    let t0 = v.chip_temperature_c();
    let inputs = VoiceInputs {
        cv: CvInputs {
            frequency: Signal::Const(-2.4),
            ..CvInputs::stock()
        },
        ..VoiceInputs::default()
    };
    let mut out = VoiceOutput::default();
    v.process(1, &inputs, &mut out, None);
    let f_cold = v.filter().cutoff_hz();
    for _ in 0..30 {
        v.process(38_400, &inputs, &mut out, None);
    }
    let t1 = v.chip_temperature_c();
    let f_warm = v.filter().cutoff_hz();
    eprintln!("warm-up: {t0:.1} → {t1:.1} °C, VCF at −2.4 V {f_cold:.0} → {f_warm:.0} Hz");
    assert!((t1 - t0 - 14.4).abs() < 0.5);
    assert!(f_warm < f_cold);
}

#[test]
fn board_is_deterministic_and_voices_differ() {
    let run = || {
        let mut b = AnalogBoard::new(BoardParams {
            seed: 3,
            ..BoardParams::default()
        });
        let mut out = BoardOutput::default();
        let inputs = VoiceInputs {
            cv: CvInputs {
                frequency: Signal::Const(-2.5),
                gain: Signal::Const(4.5),
                ..CvInputs::stock()
            },
            ..VoiceInputs::default()
        };
        b.process(4096, [&inputs, &inputs], &mut out, None);
        out.adc1
    };
    let a = run();
    assert_eq!(a, run());
    let l: Vec<f64> = a.iter().map(|s| s[0]).collect();
    let r: Vec<f64> = a.iter().map(|s| s[1]).collect();
    assert!(ac_rms(&l) > 0.0 && l != r);
}

/// The board in the state of the instrument's factory filter calibration (and of a patch
/// with both oscillator levels at 0): balance −2.93 V (converter B only, its pulse
/// permanently on), wave select +1.8 V, pulse width and wave shape A at 0 V, filter FM
/// "off" (−0.234 V), 4-pole, the voice under test at full VCA gain and FREQ `v_freq`,
/// the other voice muted at −1.875 V. A nominal unit, warm. Returns the comparator's
/// rising-edge times over the last 0.25 s of 0.5 s and the voice's filter-output rms.
fn level_zero_state(v_freq: f64, v_res: f64) -> (Vec<f64>, f64) {
    let mut b = AnalogBoard::new(BoardParams {
        seed: 7,
        noise: false,
        tolerances: Tolerances::nominal(),
        ..BoardParams::default()
    });
    let n = (0.5 * FS) as usize;
    let poles = [LogicEdge::new(0.0, true)];
    let side = |v_freq: f64, gain: f64| CvInputs {
        wave_select: Signal::Const(1.8),
        balance: Signal::Const(-2.93),
        filter_mod: Signal::Const(-0.234),
        frequency: Signal::Const(v_freq),
        resonance: Signal::Const(v_res),
        gain: Signal::Const(gain),
        ..CvInputs::stock()
    };
    let test = VoiceInputs {
        cv: side(v_freq, 5.0),
        four_pole: &poles,
        ..VoiceInputs::default()
    };
    let other = VoiceInputs {
        cv: side(-1.875, 0.0),
        four_pole: &poles,
        ..VoiceInputs::default()
    };
    let mut out = BoardOutput::default();
    let mut probes = [Probes::default(), Probes::default()];
    b.process(n, [&test, &other], &mut out, Some(&mut probes));
    let from = n - (0.25 * FS) as usize;
    let rising = out
        .comparator
        .iter()
        .filter(|e| e.high && e.time > from as f64 * H)
        .map(|e| e.time)
        .collect();
    let pin15 = common::mean(&probes[0].pin15[from..]);
    eprintln!("level-0 state: pin 15 at {pin15:.3} V DC");
    (rising, ac_rms(&probes[0].vcf_out[from..]))
}

#[test]
fn filter_self_oscillates_with_oscillators_off() {
    for (v_freq, target) in [(0.830, 415.3), (0.118, 1046.5), (-0.591, 2637.0)] {
        let (rising, rms) = level_zero_state(v_freq, 5.0);
        let hz = (rising.len() - 1) as f64 / (rising[rising.len() - 1] - rising[0]);
        eprintln!(
            "FREQ {v_freq:+.3} V, RES 5 V: comparator {hz:.1} Hz (target {target}), \
             filter output {rms:.3} V rms"
        );
        assert!(rms > 0.5, "{rms}");
        assert!((hz / target - 1.0).abs() < 0.03, "{hz} Hz");
    }
}

#[test]
fn level_zero_oscillation_onset_near_four_volts() {
    let osc = |v_res: f64| level_zero_state(0.83, v_res).1;
    let quiet = osc(3.6);
    eprintln!("RES 3.6 V: {quiet:.2e} V rms");
    assert!(quiet < 1e-3, "{quiet}");
    let (mut lo, mut hi) = (3.0, 5.0);
    for _ in 0..6 {
        let mid = 0.5 * (lo + hi);
        if osc(mid) > 0.05 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let thr = 0.5 * (lo + hi);
    eprintln!("level-0 onset {thr:.3} V");
    assert!((3.5..4.5).contains(&thr), "{thr}");
}
