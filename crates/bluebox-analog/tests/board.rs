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
            frequency: Signal::Const(5.0),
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
            frequency: Signal::Const(2.0),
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
            frequency: Signal::Const(5.0),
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
    // Divider 1/(47 k·(1/R_src + 1/R_in + 1/47 k)) ≈ 1.6 %.
    assert!((0.010..0.025).contains(&pin), "{pin}");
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
            frequency: Signal::Const(3.0),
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
    eprintln!("warm-up: {t0:.1} → {t1:.1} °C, VCF at 3 V {f_cold:.0} → {f_warm:.0} Hz");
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
                frequency: Signal::Const(4.0),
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
