//! Converter behaviour: volume ramp and mute, full scale, clipping, PGA, high-pass
//! filter, noise floor, distortion and determinism.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use std::f64::consts::{PI, SQRT_2};

use ad1836::analog::{unit_to_word, word_to_unit};
use ad1836::dsp::{FilterKind, Oversampling};
use ad1836::{Ad1836, AnalogIn, AnalogParams, Config, Reg};

const FS: f64 = 48_000.0;

fn codec(analog: AnalogParams, os: Oversampling) -> Ad1836 {
    Ad1836::new(Config {
        oversampling: os,
        analog,
        ..Config::default()
    })
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

fn tone(x: &[f64], f: f64, rate: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, v) in x.iter().enumerate() {
        let ph = 2.0 * PI * f * n as f64 / rate;
        re += v * ph.cos();
        im -= v * ph.sin();
    }
    2.0 * re.hypot(im) / x.len() as f64
}

#[test]
fn volume_ramps_one_lsb_per_sample() {
    let mut c = codec(AnalogParams::ideal(), Oversampling::X2);
    let half = 0x40_0000; // 0.5 FS DC
    c.write_register(Reg::Dac1LVol, 1023);
    let mut gains = Vec::new();
    for _ in 0..1100 {
        c.dac_frame([half; 6]);
        gains.push(c.dac_gain(0));
    }
    // Up from 0 at 1/1023 per sample: full scale after 1023 samples.
    for (n, g) in gains.iter().enumerate().take(1023) {
        assert!(
            (g - (n + 1) as f64 / 1023.0).abs() < 1e-9,
            "sample {n}: {g}"
        );
    }
    assert!(gains[1023..].iter().all(|&g| (g - 1.0).abs() < 1e-12));
    // The output follows: 0.5 FS × gain, through the unity-gain interpolator.
    let v: Vec<[f64; 6]> = c.dac_out().collect();
    let fs_v = AnalogParams::ideal().dac_full_scale_peak();
    let last = v.last().expect("output")[0];
    // Within the passband ripple (±0.01 dB) plus the −70 dB image of DC at fs.
    assert!((last / (0.5 * fs_v) - 1.0).abs() < 1.5e-3, "{last} V");
    assert!(
        v.last().expect("output")[1].abs() < 1e-12,
        "DAC1R volume 0 is silent"
    );

    // Half volume: ramp down 511 steps to 512/1023.
    c.write_register(Reg::Dac1LVol, 512);
    for _ in 0..510 {
        c.dac_frame([half; 6]);
    }
    assert!((c.dac_gain(0) - 513.0 / 1023.0).abs() < 1e-9);
    c.dac_frame([half; 6]);
    assert!((c.dac_gain(0) - 512.0 / 1023.0).abs() < 1e-12);

    // Mute ramps to zero (clickless), unmute ramps back.
    c.write_register(Reg::DacCtrl2, 0b1);
    for n in 1..=512 {
        c.dac_frame([half; 6]);
        assert!((c.dac_gain(0) - f64::from(512 - n) / 1023.0).abs() < 1e-9);
    }
    c.write_register(Reg::DacCtrl2, 0);
    c.dac_frame([half; 6]);
    assert!((c.dac_gain(0) - 1.0 / 1023.0).abs() < 1e-9);
}

#[test]
fn dac_full_scale_offset_and_power_down() {
    let mut c = codec(AnalogParams::ideal(), Oversampling::X8);
    c.write_register(Reg::Dac2LVol, 1023);
    for _ in 0..1100 {
        c.dac_frame([0; 6]);
    }
    c.dac_out().for_each(drop);
    // A full-scale 1 kHz sine: 2.0 V rms differential, 2.83 V peak.
    let mut y = Vec::new();
    for n in 0..4900 {
        let x = (2.0 * PI * 1_000.0 * f64::from(n) / FS).sin();
        c.dac_frame([0, 0, unit_to_word(x * (1.0 - 2f64.powi(-23))), 0, 0, 0]);
        let out: Vec<f64> = c.dac_out().map(|v| v[2]).collect();
        if n >= 100 {
            y.extend(out);
        }
    }
    assert!((rms(&y) - 2.0).abs() < 2e-3, "{} V rms", rms(&y));
    let peak = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!((peak - 2.0 * SQRT_2).abs() < 3e-3, "{peak} V");

    // Typical parts: 55 mV differential offset.
    let mut t = codec(
        AnalogParams {
            dac_noise_dbfs: f64::NEG_INFINITY,
            ..AnalogParams::typical()
        },
        Oversampling::X2,
    );
    t.dac_frame([0; 6]);
    assert!(t.dac_out().all(|v| (v[0] - 0.055).abs() < 1e-12));

    // Digital power-down: silence at once.
    c.write_register(Reg::DacCtrl1, 1 << 2);
    for _ in 0..60 {
        c.dac_frame([0x7F_FFFF; 6]);
    }
    let tail: Vec<[f64; 6]> = c.dac_out().collect();
    assert!(tail[tail.len() - 8..].iter().all(|v| v[2].abs() < 1e-9));
}

#[test]
fn adc_full_scale_and_clipping() {
    let p = AnalogParams::ideal();
    let fs_v = p.adc_full_scale_peak();
    assert!((fs_v - 2.18 * SQRT_2).abs() < 1e-12);
    for (level, clip) in [(0.9, false), (2.0, true)] {
        let mut c = codec(p, Oversampling::X4);
        let rate = FS * 4.0;
        c.adc_in((0..4 * 2400).map(|n| AnalogIn {
            adc1: [
                level * fs_v * (2.0 * PI * 1_000.0 * f64::from(n) / rate).sin(),
                0.0,
            ],
            ..AnalogIn::default()
        }));
        let y: Vec<i32> = (0..2400).map(|_| c.adc_frame()[0]).skip(100).collect();
        let max = *y.iter().max().expect("samples");
        let min = *y.iter().min().expect("samples");
        if clip {
            assert_eq!(max, 0x7F_FFFF, "saturates at +FS");
            assert_eq!(min, -0x80_0000, "saturates at −FS");
            let pinned = y
                .iter()
                .filter(|&&v| v == 0x7F_FFFF || v == -0x80_0000)
                .count();
            assert!(pinned > y.len() / 4, "{pinned} clipped samples");
            assert_eq!(c.register(Reg::Adc1LPeak), 0, "peak reads 0 dB FS");
        } else {
            let pk = word_to_unit(max);
            assert!((pk - 0.9).abs() < 1e-3, "{pk}");
            assert_eq!(
                c.register(Reg::Adc1LPeak) >> 4,
                0,
                "−0.9 dB truncates to 0 dB"
            );
        }
    }
}

#[test]
fn adc2_pga_modes_and_96k() {
    let p = AnalogParams::ideal();
    let fs_v = p.adc_full_scale_peak();
    let s = AnalogIn {
        adc1: [0.0; 2],
        adc2: [0.25 * fs_v, 0.25 * fs_v],
        adc2_mux1: [0.1 * fs_v, 0.1 * fs_v],
    };
    let settle = |c: &mut Ad1836| {
        c.adc_in(std::iter::repeat_n(s, 2 * 200));
        (0..200).map(|_| c.adc_frame()).last().expect("frames")
    };
    let unit = |w: i32| word_to_unit(w);
    // Direct: no gain even if a gain is programmed.
    let mut c = codec(p, Oversampling::X2);
    c.write_register(Reg::AdcCtrl1, 0b010_100); // L 6 dB, R 12 dB
    let w = settle(&mut c);
    assert!((unit(w[2]) - 0.25).abs() < 1e-5 && (unit(w[3]) - 0.25).abs() < 1e-5);
    // Differential PGA (Figure 14: 00 1010).
    c.write_register(Reg::AdcCtrl3, 0b00_1010);
    let w = settle(&mut c);
    assert!(
        (unit(w[2]) - 0.25 * 10f64.powf(6.0 / 20.0)).abs() < 1e-5,
        "{}",
        unit(w[2])
    );
    assert!((unit(w[3]) - 0.25 * 4.0f64.min(10f64.powf(0.6))).abs() < 1e-5);
    // Single-ended MUX, input 2 (Figure 13: 11 1111).
    c.write_register(Reg::AdcCtrl3, 0b11_1111);
    let w = settle(&mut c);
    assert!((unit(w[2]) - 0.1 * 10f64.powf(0.3)).abs() < 1e-5);
    // 96 kHz: ADC2 off.
    c.write_register(Reg::AdcCtrl1, 1 << 6);
    let w = settle(&mut c);
    assert_eq!((w[2], w[3]), (0, 0));
    // Mute bits.
    c.write_register(Reg::AdcCtrl1, 0);
    c.write_register(Reg::AdcCtrl2, 0b1111);
    let w = settle(&mut c);
    assert_eq!(w, [0; 4]);
}

#[test]
fn high_pass_removes_dc_but_not_from_the_peak_detector() {
    let p = AnalogParams::ideal();
    let fs_v = p.adc_full_scale_peak();
    let mut c = codec(p, Oversampling::X2);
    c.write_register(Reg::AdcCtrl1, 1 << 8);
    let dc = AnalogIn {
        adc1: [0.316 * fs_v, 0.0], // −10 dB FS
        ..AnalogIn::default()
    };
    // Half a second: the 1.42 Hz (48 kHz) corner leaves e^(−2π·1.42·0.5) ≈ 1.2 %.
    let n = 24_000;
    c.adc_in(std::iter::repeat_n(dc, 2 * n));
    let mut y = Vec::with_capacity(n);
    for k in 0..n {
        if k == 1000 {
            // Clear the detector after the step's filter overshoot.
            c.spi_transfer(ad1836::ControlWord::read(Reg::Adc1LPeak).encode());
        }
        y.push(word_to_unit(c.adc_frame()[0]));
    }
    assert!(y[200] > 0.3, "passes the step at first: {}", y[200]);
    assert!(y[n - 1].abs() < 0.02 * 0.316, "{}", y[n - 1]);
    assert_eq!(
        c.register(Reg::Adc1LPeak) >> 4,
        10,
        "peak still sees the DC"
    );
}

#[test]
fn dac_noise_floor_matches_dynamic_range() {
    let p = AnalogParams::typical();
    let mut c = codec(p, Oversampling::X8);
    for _ in 0..2000 {
        c.dac_frame([0; 6]);
    }
    let y: Vec<f64> = c.dac_out().map(|v| v[4] - p.dac_offset_v).collect();
    // White over 0–192 kHz with −105 dB re 2 V rms in 20 kHz.
    let want = 2.0 * 10f64.powf(-105.0 / 20.0) * (192_000.0f64 / 20_000.0).sqrt();
    let got = rms(&y);
    assert!((got / want - 1.0).abs() < 0.03, "{got} vs {want}");
    // In the 20 kHz band that is the data sheet's 105 dB dynamic range.
    let band = got * (20_000.0f64 / 192_000.0).sqrt();
    assert!((20.0 * (2.0 / band).log10() - 105.0).abs() < 0.3);
}

#[test]
fn adc_noise_floor_matches_dynamic_range() {
    let p = AnalogParams::typical();
    let os = Oversampling::X4;
    let mut c = codec(p, os);
    let y: Vec<f64> = (0..6000)
        .map(|_| word_to_unit(c.adc_frame()[0]))
        .skip(200)
        .collect();
    // Input noise σ (fraction of the full-scale peak) through the decimator: Σh².
    let sigma_in = 10f64.powf(-102.0 / 20.0) / SQRT_2 * (96_000.0f64 / 20_000.0).sqrt();
    let h = FilterKind::Adc.coefficients(os);
    let want = sigma_in * h.iter().map(|c| c * c).sum::<f64>().sqrt();
    let got = rms(&y);
    assert!((got / want - 1.0).abs() < 0.05, "{got} vs {want}");
}

#[test]
fn harmonic_distortion_at_the_typical_level() {
    let p = AnalogParams {
        dac_noise_dbfs: f64::NEG_INFINITY,
        dac_offset_v: 0.0,
        ..AnalogParams::typical()
    };
    let mut c = codec(p, Oversampling::X2);
    c.write_register(Reg::Dac1LVol, 1023);
    for _ in 0..1100 {
        c.dac_frame([0; 6]);
    }
    c.dac_out().for_each(drop);
    let mut y = Vec::new();
    for n in 0..4900 {
        let x = 0.999_999 * (2.0 * PI * 1_000.0 * f64::from(n) / FS).sin();
        c.dac_frame([unit_to_word(x); 6]);
        let out: Vec<f64> = c.dac_out().map(|v| v[0]).collect();
        if n >= 100 {
            y.extend(out);
        }
    }
    let h1 = tone(&y, 1_000.0, 2.0 * FS);
    let h3 = tone(&y, 3_000.0, 2.0 * FS);
    let thd = 20.0 * (h3 / h1).log10();
    assert!((thd + 95.5).abs() < 0.2, "{thd} dB");
}

#[test]
fn noise_is_seeded() {
    let run = |seed| {
        let mut c = Ad1836::new(Config {
            seed,
            oversampling: Oversampling::X2,
            ..Config::default()
        });
        for _ in 0..10 {
            c.dac_frame([0; 6]);
        }
        c.dac_out().map(|v| v[0]).collect::<Vec<_>>()
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
}
