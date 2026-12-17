//! Head-to-head aliasing, passband, VCF-saturation, and throughput benchmark comparing
//! continuous-time converter anti-aliasing kernels:
//! - `AntiAliasKernel::QuadraticBSpline` (B2, 3-tap, sinc^3)
//! - `AntiAliasKernel::CubicBSpline`     (B3, 4-tap, sinc^4)
//! - `AntiAliasKernel::CubicSf3`         (6-tap symmetric C1 cubic Strang-Fix order 3)
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::f64::consts::{PI, TAU};
use std::time::Instant;

use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::precision::Precision;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{AntiAliasKernel, Probes, Thermal, Voice, VoiceOutput, VoiceParams};

fn reset_train(first: f64, period: f64, width: f64, dur: f64) -> Vec<LogicEdge> {
    let mut out = Vec::new();
    let mut t = first;
    while t < dur {
        out.push(LogicEdge::new(t, true));
        if t + width < dur {
            out.push(LogicEdge::new(t + width, false));
        }
        t += period;
    }
    out
}

fn hq_filter(m: usize) -> Vec<f64> {
    let half = 32 * m;
    let n = 2 * half + 1;
    let fc = 0.45 / m as f64;
    let beta = 14.0;
    let i0 = |x: f64| -> f64 {
        let mut s = 1.0;
        let mut t = 1.0;
        for k in 1..40 {
            t *= (0.5 * x / f64::from(k)).powi(2);
            s += t;
            if t < 1e-18 * s {
                break;
            }
        }
        s
    };
    let d = i0(beta);
    let mut h: Vec<f64> = (0..n)
        .map(|k| {
            let x = k as f64 - half as f64;
            let sinc = if x == 0.0 {
                2.0 * fc
            } else {
                (TAU * fc * x).sin() / (PI * x)
            };
            let r = x / half as f64;
            sinc * i0(beta * (1.0 - r * r).max(0.0).sqrt()) / d
        })
        .collect();
    let s: f64 = h.iter().sum();
    for x in &mut h {
        *x /= s;
    }
    h
}

fn fir_decimate(x: &[f64], h: &[f64], m: usize) -> Vec<f64> {
    let half = h.len() / 2;
    let mut y = Vec::with_capacity(x.len() / m);
    let mut i = half;
    while i + half < x.len() {
        let mut s = 0.0;
        for (k, &hk) in h.iter().enumerate() {
            s += hk * x[i + k - half];
        }
        y.push(s);
        i += m;
    }
    y
}

/// Kaiser-windowed (beta = 16, sidelobes < -145 dB) radix-2 FFT power spectrum.
fn fft_power(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    assert!(n.is_power_of_two());
    let beta = 16.0;
    let i0 = |v: f64| -> f64 {
        let mut s = 1.0;
        let mut t = 1.0;
        for k in 1..45 {
            t *= (0.5 * v / f64::from(k)).powi(2);
            s += t;
            if t < 1e-18 * s {
                break;
            }
        }
        s
    };
    let d = i0(beta);
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    let mut w_sum = 0.0;
    let mean = x.iter().sum::<f64>() / n as f64;
    let half_n = 0.5 * (n - 1) as f64;
    for (i, &v) in x.iter().enumerate() {
        let r = (i as f64 - half_n) / half_n;
        let w = i0(beta * (1.0 - r * r).max(0.0).sqrt()) / d;
        re[i] = (v - mean) * w;
        w_sum += w;
    }
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    // Cooley-Tukey radix-2
    let mut len = 2;
    while len <= n {
        let half = len >> 1;
        let ang = -TAU / len as f64;
        let (w_re, w_im) = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let (mut ur, mut ui) = (1.0, 0.0);
            for k in 0..half {
                let (vr, vi) = (
                    re[i + k + half] * ur - im[i + k + half] * ui,
                    re[i + k + half] * ui + im[i + k + half] * ur,
                );
                re[i + k + half] = re[i + k] - vr;
                im[i + k + half] = im[i + k] - vi;
                re[i + k] += vr;
                im[i + k] += vi;
                let nr = ur * w_re - ui * w_im;
                ui = ur * w_im + ui * w_re;
                ur = nr;
            }
        }
        len <<= 1;
    }
    let scale = 2.0 / (w_sum * w_sum);
    (0..=n / 2)
        .map(|k| (re[k] * re[k] + im[k] * im[k]) * scale)
        .collect()
}

/// Computes in-band RMS alias power (dBc relative to signal harmonics) in `[20, 20_000] Hz`
/// given lattice spacing `grid_hz` (all true harmonics/sidebands lie on multiples of `grid_hz`).
fn alias_dbc(sig_48k: &[f64], grid_hz: f64) -> (f64, f64) {
    let n = 8192;
    let start = sig_48k.len().saturating_sub(n + 512);
    let slice = &sig_48k[start..start + n];
    let p = fft_power(slice);
    let df = 48_000.0 / n as f64;
    let mut sig_p = 0.0;
    let mut ali_p = 0.0;
    let mut worst = 0.0f64;
    let k_lo = (120.0 / df).ceil() as usize;
    let k_hi = ((20_000.0 / df).floor() as usize).min(p.len() - 1);
    for (k, &pk) in p.iter().enumerate().take(k_hi + 1).skip(k_lo) {
        let f = k as f64 * df;
        let nearest = (f / grid_hz).round() * grid_hz;
        // Kaiser(16) main lobe half-width ≈ 6 bins
        if (f - nearest).abs() <= 6.5 * df && nearest >= 0.5 * grid_hz {
            sig_p += pk;
        } else {
            ali_p += pk;
            worst = worst.max(pk);
        }
    }
    (
        10.0 * (ali_p / sig_p.max(1e-30)).max(1e-30).log10(),
        10.0 * (worst / sig_p.max(1e-30)).max(1e-30).log10(),
    )
}

fn run_dco(
    os: usize,
    kernel: AntiAliasKernel,
    f0: f64,
    pulse: bool,
    hot_vcf: bool,
) -> (Vec<f64>, Vec<f64>) {
    let fs = 48_000.0 * os as f64;
    let n = 12_288 * os;
    let mut voice = Voice::new(VoiceParams {
        seed: 7,
        tolerances: Tolerances::nominal(),
        sample_rate_hz: fs,
        noise: false,
        thermal: Thermal::off(),
        precision: Precision::Fast,
        kernel,
        ..VoiceParams::default()
    });
    let p = &voice.components().converter_a;
    let ws = 2.5 * (p.ct + p.c_stray) * f0 * p.rt / p.mirror_gain + p.vi_offset;
    let resets = reset_train(0.5 / f0, 1.0 / f0, 2e-6, n as f64 / fs);
    let block = 256 * os;
    let mut out = VoiceOutput::default();
    let mut pr = Probes::default();
    let mut mix_all = Vec::with_capacity(n);
    let mut adc_all = Vec::with_capacity(n);
    for b in 0..n / block {
        let (t0, t1) = ((b * block) as f64 / fs, ((b + 1) * block) as f64 / fs);
        let edges: Vec<LogicEdge> = resets
            .iter()
            .copied()
            .filter(|e| e.time >= t0 && e.time < t1)
            .collect();
        let inputs = VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Const(ws),
                pulse_width_a: Signal::Const(if pulse { 0.5 } else { -1.0 }),
                wave_select: Signal::Const(if pulse { 0.5 } else { 4.0 }),
                balance: Signal::Const(5.0),
                // Open filter (-5 V = high cutoff) vs driven mid-cutoff (-2 V, resonance 2.5)
                frequency: Signal::Const(if hot_vcf { -2.0 } else { -5.0 }),
                resonance: Signal::Const(if hot_vcf { 2.5 } else { 0.0 }),
                gain: Signal::Const(if hot_vcf { 5.0 } else { 3.5 }),
                ..CvInputs::stock()
            },
            reset: &edges,
            ..VoiceInputs::default()
        };
        voice.process(block, &inputs, &mut out, Some(&mut pr));
        mix_all.extend_from_slice(&pr.mix);
        adc_all.extend_from_slice(&out.adc1);
    }
    let h = hq_filter(os);
    (
        fir_decimate(&mix_all, &h, os),
        fir_decimate(&adc_all, &h, os),
    )
}

fn run_tzfm(
    os: usize,
    kernel: AntiAliasKernel,
    f0: f64,
    fm: f64,
    beta: f64,
    pulse: bool,
) -> (Vec<f64>, Vec<f64>) {
    let fs = 48_000.0 * os as f64;
    let n = 12_288 * os;
    let mut voice = Voice::new(VoiceParams {
        seed: 7,
        tolerances: Tolerances::nominal(),
        sample_rate_hz: fs,
        noise: false,
        thermal: Thermal::off(),
        precision: Precision::Fast,
        kernel,
        ..VoiceParams::default()
    });
    voice.set_tzfm(Some(TzfmConfig {
        core: TzCore::Ideal,
        params: TzfmParams::ideal(),
        thru_zero: true,
    }));
    let p = &voice.components().converter_a;
    let ws = 2.5 * (p.ct + p.c_stray) * f0 * p.rt / p.mirror_gain + p.vi_offset;
    let resets = reset_train(0.5 / f0, 1.0 / f0, 2e-6, n as f64 / fs);
    let depth = beta * (fm / f0) / 4.0;
    let block = 256 * os;
    let mut out = VoiceOutput::default();
    let mut pr = Probes::default();
    let mut mix_all = Vec::with_capacity(n);
    let mut adc_all = Vec::with_capacity(n);
    let mut mod_buf = vec![0.0; block];
    for b in 0..n / block {
        let (t0, t1) = ((b * block) as f64 / fs, ((b + 1) * block) as f64 / fs);
        let edges: Vec<LogicEdge> = resets
            .iter()
            .copied()
            .filter(|e| e.time >= t0 && e.time < t1)
            .collect();
        for (k, slot) in mod_buf.iter_mut().enumerate() {
            let idx = b * block + k;
            *slot = (TAU * fm * (idx + 1) as f64 / fs).sin();
        }
        let inputs = VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Const(ws),
                pulse_width_a: Signal::Const(if pulse { 0.5 } else { -1.0 }),
                wave_select: Signal::Const(if pulse { 0.5 } else { 4.0 }),
                balance: Signal::Const(5.0),
                frequency: Signal::Const(-5.0),
                resonance: Signal::Const(0.0),
                gain: Signal::Const(3.5),
                ..CvInputs::stock()
            },
            reset: &edges,
            ..VoiceInputs::default()
        };
        let tz = TzfmInputs {
            depth: Signal::Const(depth),
            modulator: Modulator::Samples(Signal::Samples(&mod_buf)),
            f0: Some(Signal::Const(f0)),
            sync: &[],
        };
        voice.process_tzfm(block, &inputs, &tz, &mut out, Some(&mut pr));
        mix_all.extend_from_slice(&pr.mix);
        adc_all.extend_from_slice(&out.adc1);
    }
    let h = hq_filter(os);
    (
        fir_decimate(&mix_all, &h, os),
        fir_decimate(&adc_all, &h, os),
    )
}

#[test]
fn benchmark_anti_alias_kernels() {
    let kernels = [
        ("B2 (quad)", AntiAliasKernel::QuadraticBSpline),
        ("B3 (cubic)", AntiAliasKernel::CubicBSpline),
        ("SF3-6 (C1)", AntiAliasKernel::CubicSf3),
    ];

    println!("\n=== DCO Aliasing (in-band 120 Hz .. 20 kHz, dBc re signal) ===");
    println!(
        "{:<24} | {:>14} | {:>14} | {:>14}",
        "Case", "B2 (mix/adc1)", "B3 (mix/adc1)", "SF3-6 (mix/adc1)"
    );
    let cases = [
        ("2x Saw 997 Hz (open)", 2, 997.0, false, false),
        ("2x Saw 4001 Hz (open)", 2, 4001.0, false, false),
        ("2x Saw 7919 Hz (open)", 2, 7919.0, false, false),
        ("2x Pulse10% 4k (open)", 2, 4001.0, true, false),
        ("2x Saw 4k (HOT VCF)", 2, 4001.0, false, true),
        ("2x Pulse 4k (HOT VCF)", 2, 4001.0, true, true),
        ("4x Saw 4001 Hz (open)", 4, 4001.0, false, false),
        ("4x Saw 7919 Hz (open)", 4, 7919.0, false, false),
    ];
    let mut saw_7k_b2 = 0.0;
    let mut saw_7k_sf3 = 0.0;
    let mut hot_vcf_sf3 = 0.0;
    for (label, os, f0, pulse, hot) in cases {
        let mut cols = Vec::new();
        for &(_, k) in &kernels {
            let (m, a) = run_dco(os, k, f0, pulse, hot);
            let (am, _) = alias_dbc(&m, f0);
            let (aa, _) = alias_dbc(&a, f0);
            if label == "2x Saw 7919 Hz (open)" {
                if k == AntiAliasKernel::QuadraticBSpline {
                    saw_7k_b2 = aa;
                } else if k == AntiAliasKernel::CubicSf3 {
                    saw_7k_sf3 = aa;
                }
            } else if label == "2x Saw 4k (HOT VCF)" && k == AntiAliasKernel::CubicSf3 {
                hot_vcf_sf3 = aa;
            }
            cols.push(format!("{am:6.1}/{aa:6.1}"));
        }
        println!(
            "{label:<24} | {:>14} | {:>14} | {:>14}",
            cols[0], cols[1], cols[2]
        );
    }
    assert!(
        saw_7k_sf3 <= saw_7k_b2 - 20.0,
        "expected SF3-6 to beat B2 by >= 20 dB on 2x 7.9 kHz saw: B2={saw_7k_b2:.1}, SF3-6={saw_7k_sf3:.1}"
    );
    assert!(
        hot_vcf_sf3 <= -95.0,
        "expected SF3-6 + 30 kHz MixBandLimit hot VCF aliasing <= -95 dBc: {hot_vcf_sf3:.1}"
    );

    println!(
        "\n=== Hard TZFM Aliasing (f0=997 Hz, fm=1495.5 Hz -> grid=498.5 Hz, 96k/498.5=192.58 off-grid!) ==="
    );
    let mut tz_b2 = 0.0;
    let mut tz_sf3 = 0.0;
    for (label, os, beta, pulse) in [
        ("2x TZFM Saw b=3", 2, 3.0, false),
        ("2x TZFM Saw b=10", 2, 10.0, false),
        ("2x TZFM Pulse b=10", 2, 10.0, true),
        ("4x TZFM Saw b=10", 4, 10.0, false),
    ] {
        let mut cols = Vec::new();
        for &(_, k) in &kernels {
            let (m, a) = run_tzfm(os, k, 997.0, 1495.5, beta, pulse);
            let (am, _) = alias_dbc(&m, 498.5);
            let (aa, _) = alias_dbc(&a, 498.5);
            if label == "2x TZFM Saw b=10" {
                if k == AntiAliasKernel::QuadraticBSpline {
                    tz_b2 = aa;
                } else if k == AntiAliasKernel::CubicSf3 {
                    tz_sf3 = aa;
                }
            }
            cols.push(format!("{am:6.1}/{aa:6.1}"));
        }
        println!(
            "{label:<24} | {:>14} | {:>14} | {:>14}",
            cols[0], cols[1], cols[2]
        );
    }
    assert!(
        tz_sf3 <= tz_b2 - 20.0,
        "expected SF3-6 to beat B2 by >= 20 dB on 2x hard TZFM: B2={tz_b2:.1}, SF3-6={tz_sf3:.1}"
    );

    println!("\n=== Throughput at 2x OS (96 kHz, Precision::Fast, 2.0 s audio) ===");
    let fs = 96_000.0;
    let n = 192_000;
    let block = 512;
    let resets = reset_train(0.5 / 1200.0, 1.0 / 1200.0, 2e-6, 2.0);
    let mod_buf: Vec<f64> = (0..block)
        .map(|k| (TAU * 777.0 * k as f64 / fs).sin())
        .collect();
    for &(name, k) in &kernels {
        // Warm up reset tables + caches before timing
        let mut v = Voice::new(VoiceParams {
            seed: 7,
            sample_rate_hz: fs,
            noise: false,
            thermal: Thermal::off(),
            precision: Precision::Fast,
            kernel: k,
            ..VoiceParams::default()
        });
        let p = &v.components().converter_a;
        let ws = 2.5 * (p.ct + p.c_stray) * 1200.0 * p.rt / p.mirror_gain + p.vi_offset;
        let mut out = VoiceOutput::default();
        for b in 0..8 {
            let (t0, t1) = ((b * block) as f64 / fs, ((b + 1) * block) as f64 / fs);
            let edges: Vec<LogicEdge> = resets
                .iter()
                .copied()
                .filter(|e| e.time >= t0 && e.time < t1)
                .collect();
            let inputs = VoiceInputs {
                cv: CvInputs {
                    wave_shape_a: Signal::Const(ws),
                    pulse_width_a: Signal::Const(0.5),
                    wave_select: Signal::Const(4.0),
                    balance: Signal::Const(5.0),
                    frequency: Signal::Const(-2.5),
                    resonance: Signal::Const(2.0),
                    gain: Signal::Const(4.0),
                    ..CvInputs::stock()
                },
                reset: &edges,
                ..VoiceInputs::default()
            };
            v.process(block, &inputs, &mut out, None);
        }
        // Plain DCO (fresh timed run, tables already warm)
        let mut v = Voice::new(VoiceParams {
            seed: 7,
            sample_rate_hz: fs,
            noise: false,
            thermal: Thermal::off(),
            precision: Precision::Fast,
            kernel: k,
            ..VoiceParams::default()
        });
        let t_start = Instant::now();
        for b in 0..n / block {
            let (t0, t1) = ((b * block) as f64 / fs, ((b + 1) * block) as f64 / fs);
            let edges: Vec<LogicEdge> = resets
                .iter()
                .copied()
                .filter(|e| e.time >= t0 && e.time < t1)
                .collect();
            let inputs = VoiceInputs {
                cv: CvInputs {
                    wave_shape_a: Signal::Const(ws),
                    pulse_width_a: Signal::Const(0.5),
                    wave_select: Signal::Const(4.0),
                    balance: Signal::Const(5.0),
                    frequency: Signal::Const(-2.5),
                    resonance: Signal::Const(2.0),
                    gain: Signal::Const(4.0),
                    ..CvInputs::stock()
                },
                reset: &edges,
                ..VoiceInputs::default()
            };
            v.process(block, &inputs, &mut out, None);
        }
        let dco_rt = 2.0 / t_start.elapsed().as_secs_f64();

        // TZFM
        v.set_tzfm(Some(TzfmConfig::default()));
        let t_start = Instant::now();
        for b in 0..n / block {
            let (t0, t1) = ((b * block) as f64 / fs, ((b + 1) * block) as f64 / fs);
            let edges: Vec<LogicEdge> = resets
                .iter()
                .copied()
                .filter(|e| e.time >= t0 && e.time < t1)
                .collect();
            let inputs = VoiceInputs {
                cv: CvInputs {
                    wave_shape_a: Signal::Const(ws),
                    pulse_width_a: Signal::Const(0.5),
                    wave_select: Signal::Const(4.0),
                    balance: Signal::Const(5.0),
                    frequency: Signal::Const(-2.5),
                    resonance: Signal::Const(2.0),
                    gain: Signal::Const(4.0),
                    ..CvInputs::stock()
                },
                reset: &edges,
                ..VoiceInputs::default()
            };
            let tz = TzfmInputs {
                depth: Signal::Const(0.8),
                modulator: Modulator::Samples(Signal::Samples(&mod_buf)),
                f0: Some(Signal::Const(1200.0)),
                sync: &[],
            };
            v.process_tzfm(block, &inputs, &tz, &mut out, None);
        }
        let tz_rt = 2.0 / t_start.elapsed().as_secs_f64();
        println!("{name:<12} | DCO: {dco_rt:6.1}x RT | TZFM: {tz_rt:6.1}x RT");
    }
}
