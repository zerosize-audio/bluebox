//! Converter filters: passband ripple and stopband attenuation of every design, group
//! delay measured from impulse responses through the codec, and image/alias rejection
//! measured with on-bin DFTs of the codec's analog streams.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use std::f64::consts::PI;

use ad1836::dsp::remez::amplitude;
use ad1836::dsp::{FilterKind, Oversampling};
use ad1836::{Ad1836, AnalogIn, AnalogParams, Config, Reg};

const FS: f64 = 48_000.0;
const ALL: [Oversampling; 4] = [
    Oversampling::X2,
    Oversampling::X4,
    Oversampling::X8,
    Oversampling::X16,
];

fn ideal(os: Oversampling) -> Ad1836 {
    let mut c = Ad1836::new(Config {
        oversampling: os,
        analog: AnalogParams::ideal(),
        ramp_lsb_per_sample: 2048.0, // instant volume changes
        ..Config::default()
    });
    for reg in [
        Reg::Dac1LVol,
        Reg::Dac1RVol,
        Reg::Dac2LVol,
        Reg::Dac2RVol,
        Reg::Dac3LVol,
        Reg::Dac3RVol,
    ] {
        c.write_register(reg, 1023);
    }
    c
}

/// Amplitude of `f` Hz in `x` sampled at `rate` (exact for on-bin frequencies).
fn tone(x: &[f64], f: f64, rate: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (n, v) in x.iter().enumerate() {
        let ph = 2.0 * PI * f * n as f64 / rate;
        re += v * ph.cos();
        im -= v * ph.sin();
    }
    2.0 * re.hypot(im) / x.len() as f64
}

/// Group delay (samples) of a sequence at normalised frequency `f`.
fn group_delay(g: &[f64], f: f64) -> f64 {
    let w = 2.0 * PI * f;
    let (mut a, mut b, mut c, mut d) = (0.0, 0.0, 0.0, 0.0);
    for (n, v) in g.iter().enumerate() {
        let (s, co) = (w * n as f64).sin_cos();
        let nf = n as f64;
        // H = Σ g e^{-jwn}, H' = Σ n g e^{-jwn}; τ = Re(H'/H)
        a += v * co;
        b -= v * s;
        c += nf * v * co;
        d -= nf * v * s;
    }
    (c * a + d * b) / (a * a + b * b)
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

#[test]
fn designs_meet_table_6() {
    for kind in [FilterKind::Dac, FilterKind::Adc] {
        let s = kind.spec();
        for os in ALL {
            let h = kind.coefficients(os);
            let l = os.factor() as f64;
            assert_eq!(h.len(), kind.taps(os));
            let ripple = (0..=4000)
                .map(|i| db(amplitude(h, s.pass_edge / l * f64::from(i) / 4000.0)).abs())
                .fold(0.0, f64::max);
            let stop = (0..=40_000)
                .map(|i| {
                    let f = s.stop_edge / l + (0.5 - s.stop_edge / l) * f64::from(i) / 40_000.0;
                    amplitude(h, f).abs()
                })
                .fold(0.0, f64::max);
            let atten = -db(stop);
            assert!(
                ripple <= s.ripple_db,
                "{kind:?} {os:?}: ripple ±{ripple} dB"
            );
            assert!(atten >= s.atten_db, "{kind:?} {os:?}: {atten} dB");
            // Linear phase: symmetric taps.
            let n = h.len();
            assert!((0..n / 2).all(|k| (h[k] - h[n - 1 - k]).abs() < 1e-12));
        }
    }
}

#[test]
fn realised_group_delays_match_table_6() {
    for os in ALL {
        let dac = FilterKind::Dac.group_delay(os);
        let adc = FilterKind::Adc.group_delay(os);
        assert!((dac - 19.684).abs() <= 0.33, "{os:?}: DAC {dac}");
        assert!((adc - 43.668).abs() <= 0.17, "{os:?}: ADC {adc}");
    }
    assert!((FilterKind::Dac.group_delay(Oversampling::X8) * 1e6 / 44_100.0 - 450.68).abs() < 0.01);
}

#[test]
fn dac_group_delay_from_impulse_response() {
    for os in ALL {
        let mut c = ideal(os);
        let l = os.factor();
        let mut y = Vec::new();
        for n in 0..120 {
            let x = if n == 0 { 0x10_0000 } else { 0 };
            c.dac_frame([x; 6]);
            y.extend(c.dac_out().map(|v| v[0]));
        }
        for f in [1_000.0, 10_000.0, 19_000.0] {
            let tau = group_delay(&y, f / (FS * l as f64)) / l as f64;
            let want = FilterKind::Dac.group_delay(os);
            assert!((tau - want).abs() < 1e-6, "{os:?} {f} Hz: {tau} vs {want}");
        }
    }
}

#[test]
fn adc_group_delay_from_impulse_response() {
    for os in ALL {
        let mut c = ideal(os);
        let l = os.factor();
        let fs_v = AnalogParams::ideal().adc_full_scale_peak();
        // An analog impulse in the first input sample of frame 0.
        let mut inp = vec![AnalogIn::default(); 160 * l];
        inp[0].adc1[0] = 0.5 * fs_v;
        c.adc_in(inp);
        let g: Vec<f64> = (0..160).map(|_| f64::from(c.adc_frame()[0])).collect();
        for f in [1_000.0, 10_000.0] {
            // Output n is taken after input (n+1)·L − 1: refer the delay to that.
            let tau = group_delay(&g, f / FS) + (l as f64 - 1.0) / l as f64;
            let want = FilterKind::Adc.group_delay(os);
            assert!((tau - want).abs() < 1e-3, "{os:?} {f} Hz: {tau} vs {want}");
        }
    }
}

#[test]
fn dac_passband_and_image_rejection() {
    let os = Oversampling::X8;
    let mut c = ideal(os);
    let rate = FS * 8.0;
    let fs_v = AnalogParams::ideal().dac_full_scale_peak();
    for f0 in [1_000.0, 18_000.0] {
        let amp = 0.5;
        let mut y = Vec::new();
        // 0.1 s after a 100-sample settle: every tone is on a 10 Hz bin.
        for n in 0..4900 {
            let x = amp * (2.0 * PI * f0 * f64::from(n) / FS).sin();
            c.dac_frame([ad1836::analog::unit_to_word(x); 6]);
            let out: Vec<f64> = c.dac_out().map(|v| v[0] / fs_v).collect();
            if n >= 100 {
                y.extend(out);
            }
        }
        let a = tone(&y, f0, rate);
        let gain_db = db(a / amp);
        assert!(gain_db.abs() <= 0.01, "{f0} Hz: {gain_db} dB");
        // Images at k·fs ± f0 up to 4·fs.
        for k in 1..=4 {
            for img in [f64::from(k) * FS - f0, f64::from(k) * FS + f0] {
                if img < rate / 2.0 {
                    let rej = db(tone(&y, img, rate) / a);
                    assert!(rej <= -70.0, "{f0} Hz image at {img}: {rej} dB");
                }
            }
        }
    }
}

#[test]
fn adc_passband_and_alias_rejection() {
    let os = Oversampling::X8;
    let rate = FS * 8.0;
    let fs_v = AnalogParams::ideal().adc_full_scale_peak();
    // (input Hz, expected output Hz, gain dB or rejection limit)
    for (fin, fout, pass) in [
        (1_000.0, 1_000.0, true),
        (19_000.0, 19_000.0, true),
        (30_000.0, 18_000.0, false), // above 0.5442·fs: aliased into the band
        (100_000.0, 4_000.0, false),
    ] {
        let mut c = ideal(os);
        let amp = 0.5;
        let n_out = 4900;
        c.adc_in((0..n_out * 8).map(|n| AnalogIn {
            adc1: [
                amp * fs_v * (2.0 * PI * fin * f64::from(n) / rate).sin(),
                0.0,
            ],
            ..AnalogIn::default()
        }));
        let y: Vec<f64> = (0..n_out)
            .map(|_| ad1836::analog::word_to_unit(c.adc_frame()[0]))
            .skip(100)
            .collect();
        let a = tone(&y, fout, FS);
        if pass {
            let g = db(a / amp);
            assert!(g.abs() <= 0.0001, "{fin} Hz: {g} dB");
        } else {
            let r = db(a / amp);
            assert!(r <= -120.0, "{fin} Hz alias at {fout} Hz: {r} dB");
        }
    }
}

#[test]
fn deemphasis_through_the_dac() {
    let mut c = ideal(Oversampling::X2);
    c.write_register(Reg::DacCtrl1, 0b11 << 8); // 48 kHz curve
    let fs_v = AnalogParams::ideal().dac_full_scale_peak();
    for f0 in [1_000.0, 5_000.0, 10_000.0, 16_000.0] {
        let mut y = Vec::new();
        for n in 0..4900 {
            let x = 0.5 * (2.0 * PI * f0 * f64::from(n) / FS).sin();
            c.dac_frame([ad1836::analog::unit_to_word(x); 6]);
            let out: Vec<f64> = c.dac_out().map(|v| v[2] / fs_v).collect();
            if n >= 100 {
                y.extend(out);
            }
        }
        let got = db(tone(&y, f0, 2.0 * FS) / 0.5);
        let want = db(ad1836::dsp::iir::deemphasis_ideal(f0));
        assert!((got - want).abs() <= 0.1, "{f0} Hz: {got} vs {want} dB");
    }
}
