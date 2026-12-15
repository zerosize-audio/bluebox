//! Thru-zero FM add-on: bypass bit-identity, pitch accuracy, depth law and Bessel
//! sidebands, through-zero time reversal, alias (the audit's lattice method), circuit vs
//! ideal core, sync, range switching, hand-over and cross-voice modulation.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::float_cmp,
    clippy::too_many_lines
)]

mod common;

use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{Probes, Thermal, Voice, VoiceOutput, VoiceParams, process_pair};
use common::lattice::{bessel_j, fir_decimate, hq_filter, pick_fc, power_spectrum, split};
use common::{FS, reset_train, tone};

const BLOCK: usize = 384;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    /// Ramp to 2.5 V: saw.
    Saw,
    /// Ramp to 5 V: triangle.
    Tri,
    /// Pulse only, high for the first `w` of the cycle.
    Pulse(f64),
}

/// A TZFM run of one voice.
struct Run {
    f0: f64,
    shape: Shape,
    cfg: Option<TzfmConfig>,
    seed: u64,
    tol: Tolerances,
    n: usize,
    /// Depth and modulator per sample.
    depth: Box<dyn Fn(usize) -> f64>,
    m: Box<dyn Fn(usize) -> f64>,
    syncs: Vec<f64>,
    /// Range switch (high) at this sample, with the wave-shape CV scaled to keep the span.
    range_at: Option<usize>,
    /// Use `Voice::process` (no add-on) instead of `process_tzfm`.
    plain: bool,
    /// Measure f₀ from the timer instead of passing it.
    timer_f0: bool,
}

impl Run {
    fn new(f0: f64, shape: Shape, core: TzCore, params: TzfmParams) -> Self {
        Self {
            f0,
            shape,
            cfg: Some(TzfmConfig {
                core,
                params,
                thru_zero: true,
            }),
            seed: 3,
            tol: Tolerances::nominal(),
            n: 38_400,
            depth: Box::new(|_| 1.0),
            m: Box::new(|_| 0.0),
            syncs: Vec::new(),
            range_at: None,
            plain: false,
            timer_f0: false,
        }
    }

    fn voice(&self) -> Voice {
        let mut v = Voice::new(VoiceParams {
            seed: self.seed,
            tolerances: self.tol,
            noise: false,
            thermal: Thermal::off(),
            ..VoiceParams::default()
        });
        v.set_tzfm(self.cfg);
        v
    }

    /// Wave-shape CV for the span (low or high range).
    fn v_ws(&self, voice: &Voice, high: bool) -> f64 {
        let p = &voice.components().converter_a;
        let span = match self.shape {
            Shape::Saw | Shape::Pulse(_) => 2.5,
            Shape::Tri => 5.0,
        };
        let i = span * (p.ct + p.c_stray) * self.f0 / p.mirror_gain;
        let g = if high {
            1.0 / p.rt + 1.0 / p.rt_switched
        } else {
            1.0 / p.rt
        };
        i / g + p.vi_offset
    }

    fn go(&self) -> Probes {
        let mut v = self.voice();
        self.go_with(&mut v)
    }

    fn go_with(&self, v: &mut Voice) -> Probes {
        let t_end = self.n as f64 / FS;
        let resets = reset_train(0.5 / self.f0, 1.0 / self.f0, 2e-6, t_end);
        let span_ws = [self.v_ws(v, false), self.v_ws(v, true)];
        let (wsel, pw) = match self.shape {
            Shape::Saw | Shape::Tri => (4.0, -1.0),
            Shape::Pulse(w) => (2.0, w * 2.5),
        };
        let mut all = Probes::default();
        let mut probes = Probes::default();
        let mut out = VoiceOutput::default();
        let (mut ri, mut si) = (0, 0);
        for b in 0..self.n.div_ceil(BLOCK) {
            let k0 = b * BLOCK;
            let len = BLOCK.min(self.n - k0);
            let t1 = (k0 + len) as f64 / FS;
            let r0 = ri;
            while ri < resets.len() && resets[ri].time < t1 {
                ri += 1;
            }
            let s0 = si;
            while si < self.syncs.len() && self.syncs[si] < t1 {
                si += 1;
            }
            let ws: Vec<f64> = (k0..k0 + len)
                .map(|k| span_ws[usize::from(self.range_at.is_some_and(|r| k >= r))])
                .collect();
            let range: Vec<LogicEdge> = self
                .range_at
                .filter(|&r| r >= k0 && r < k0 + len)
                .map(|r| vec![LogicEdge::new(r as f64 / FS, true)])
                .unwrap_or_default();
            let depth: Vec<f64> = (k0..k0 + len).map(|k| (self.depth)(k)).collect();
            let m: Vec<f64> = (k0..k0 + len).map(|k| (self.m)(k)).collect();
            let inputs = VoiceInputs {
                cv: CvInputs {
                    wave_shape_a: Signal::Samples(&ws),
                    pulse_width_a: Signal::Const(pw),
                    wave_select: Signal::Const(wsel),
                    balance: Signal::Const(5.0),
                    frequency: Signal::Const(3.0),
                    gain: Signal::Const(4.0),
                    ..CvInputs::stock()
                },
                reset: &resets[r0..ri],
                range: &range,
                ..VoiceInputs::default()
            };
            let f0 = Signal::Const(self.f0);
            let tz = TzfmInputs {
                depth: Signal::Samples(&depth),
                modulator: Modulator::Samples(Signal::Samples(&m)),
                f0: (!self.timer_f0).then_some(f0),
                sync: &self.syncs[s0..si],
            };
            if self.plain {
                v.process(len, &inputs, &mut out, Some(&mut probes));
            } else {
                v.process_tzfm(len, &inputs, &tz, &mut out, Some(&mut probes));
            }
            all.extend_from(&probes);
        }
        all
    }
}

/// Wrap times of a rising ramp (`V_eq` probe drops by more than half its span), by
/// linear extrapolation of the samples after each wrap back to the bottom.
fn wraps(ct: &[f64], span: f64, rising: bool) -> Vec<f64> {
    let mut w = Vec::new();
    for k in 1..ct.len() - 1 {
        let d = ct[k] - ct[k - 1];
        if (rising && d < -0.5 * span) || (!rising && d > 0.5 * span) {
            let slope = ct[k + 1] - ct[k];
            let bottom = if rising { 0.0 } else { span };
            // Time (in samples, at the sample end k+1 ≡ index k) when the ramp left the
            // bottom.
            w.push((k + 1) as f64 - (ct[k] - bottom) / slope);
        }
    }
    w
}

fn measured_freq(ct: &[f64], span: f64, rising: bool, skip: usize) -> f64 {
    let w = wraps(&ct[skip..], span, rising);
    let n = w.len() - 1;
    n as f64 / ((w[n] - w[0]) / FS)
}

fn cents(r: f64) -> f64 {
    1200.0 * r.log2()
}

#[test]
fn depth_zero_is_bit_identical_to_the_voice_without_the_add_on() {
    for core in [TzCore::Circuit, TzCore::Ideal] {
        let mut r = Run::new(
            311.0,
            Shape::Saw,
            core,
            TzfmParams::draw(3, Tolerances::typical()),
        );
        r.tol = Tolerances::typical();
        r.n = 20_000;
        r.depth = Box::new(|_| 0.0);
        r.m = Box::new(|k| (k as f64 * 0.01).sin());
        let a = r.go();
        r.plain = true;
        r.cfg = None;
        let b = r.go();
        assert_eq!(a.adc1, b.adc1, "{core:?}");
        assert_eq!(a.mix, b.mix, "{core:?}");
    }
}

#[test]
fn pitch_at_zero_modulation_is_f0() {
    for (core, params, tol, limit_cents) in [
        (
            TzCore::Ideal,
            TzfmParams::ideal(),
            Tolerances::nominal(),
            1e-6,
        ),
        (
            TzCore::Circuit,
            TzfmParams::ideal(),
            Tolerances::nominal(),
            1e-6,
        ),
        // Early effect on: exact, because the threshold integrates the same current.
        (
            TzCore::Circuit,
            TzfmParams::draw(3, Tolerances::nominal()),
            Tolerances::nominal(),
            1e-6,
        ),
        // Drawn parts: capacitor match and comparator offsets.
        (
            TzCore::Circuit,
            TzfmParams::draw(3, Tolerances::typical()),
            Tolerances::typical(),
            6.0,
        ),
    ] {
        for (f0, shape) in [
            (110.0, Shape::Saw),
            (1234.5, Shape::Tri),
            (3000.0, Shape::Saw),
        ] {
            let mut r = Run::new(f0, shape, core, params);
            r.tol = tol;
            r.n = 192_000;
            let p = r.go();
            let span = p.ct[1000..].iter().copied().fold(0.0, f64::max);
            let f = measured_freq(&p.ct, span, true, 1000);
            let c = cents(f / f0);
            println!("{core:?} {params:?} f0 {f0}: {f} Hz ({c:+.2e} cents)");
            assert!(c.abs() < limit_cents, "{core:?} f0 {f0}: {c} cents");
        }
    }
}

#[test]
fn timer_measured_f0_matches_the_reset_period() {
    let mut r = Run::new(523.25, Shape::Saw, TzCore::Circuit, TzfmParams::ideal());
    r.timer_f0 = true;
    r.n = 192_000;
    let p = r.go();
    let span = p.ct[20_000..].iter().copied().fold(0.0, f64::max);
    let f = measured_freq(&p.ct, span, true, 20_000);
    assert!(cents(f / 523.25).abs() < 1e-6, "{f}");
}

#[test]
fn depth_law_swings_four_times_f0() {
    // depth·m = +1 → 5 f₀ (rising); −1 → −3 f₀ (falling); −0.5 → −f₀.
    for (core, params, tol) in [
        (TzCore::Ideal, TzfmParams::ideal(), 1e-6),
        (TzCore::Circuit, TzfmParams::ideal(), 1e-6),
        (
            TzCore::Circuit,
            TzfmParams::draw(5, Tolerances::typical()),
            25.0,
        ),
    ] {
        for (x, want) in [(1.0, 5.0f64), (-1.0, -3.0), (-0.5, -1.0), (0.25, 2.0)] {
            let f0 = 400.0;
            let mut r = Run::new(f0, Shape::Saw, core, params);
            r.n = 96_000;
            r.m = Box::new(move |_| x);
            let p = r.go();
            let span = p.ct[1000..].iter().copied().fold(0.0, f64::max);
            let f = measured_freq(&p.ct, span, want > 0.0, 1000);
            let c = cents(f / (want.abs() * f0));
            println!("{core:?} x {x}: {f} Hz, {c:+.3e} cents");
            assert!(c.abs() < tol, "{core:?} x {x}: {f} Hz");
        }
    }
}

#[test]
fn average_frequency_under_modulation_is_f0() {
    // Net phase advance over whole modulator periods (50 Hz = 7680 samples), through
    // zero (depth 0.6: −1.4 f₀ … 3.4 f₀).
    for core in [TzCore::Ideal, TzCore::Circuit] {
        let f0 = 700.0;
        let mut r = Run::new(f0, Shape::Saw, core, TzfmParams::ideal());
        r.n = 7680 * 12;
        r.depth = Box::new(|_| 0.6);
        r.m = Box::new(|k| (std::f64::consts::TAU * 50.0 * (k + 1) as f64 / FS).sin());
        let p = r.go();
        let span = 2.5 * 0.999_2; // V_pk below; refined from the data
        let v_pk = p.ct.iter().copied().fold(0.0, f64::max).max(span);
        let (a, b) = (7680 * 2, 7680 * 11);
        let mut cycles = 0.0;
        for k in a + 1..=b {
            let d = p.ct[k] - p.ct[k - 1];
            if d < -0.5 * v_pk {
                cycles += 1.0;
            } else if d > 0.5 * v_pk {
                cycles -= 1.0;
            }
        }
        cycles += (p.ct[b] - p.ct[a]) / v_pk;
        let f = cycles / ((b - a) as f64 / FS);
        println!("{core:?}: average {f} Hz");
        assert!((f / f0 - 1.0).abs() < 1e-4, "{core:?}: {f}");
    }
}

/// Peak amplitudes of the FM lines |f₀ + k·fm| for k in −kmax..=kmax.
fn fm_lines(x: &[f64], f0: f64, fm: f64, kmax: i32) -> Vec<(i32, f64)> {
    (-kmax..=kmax)
        .map(|k| (k, tone(x, (f0 + f64::from(k) * fm).abs(), FS)))
        .collect()
}

#[test]
fn bessel_sidebands_follow_the_depth_law() {
    // Triangle carrier at 1 kHz, sine modulator at 47 Hz: the fundamental's lines at
    // |f₀ + k·fm| have amplitudes A₁·|J_k(β)| with β = 4·depth·f₀/fm (the triangle's
    // other harmonics' lines fall between them). β = 1 and β = 42.6 (through zero, the
    // frequency swings −1 … 3 kHz).
    let (f0, fm) = (1000.0, 47.0);
    for core in [TzCore::Ideal, TzCore::Circuit] {
        for depth in [fm / (4.0 * f0), 0.5] {
            let beta = 4.0 * depth * f0 / fm;
            let mut r = Run::new(f0, Shape::Tri, core, TzfmParams::ideal());
            r.n = 384_000 + 8000;
            r.depth = Box::new(move |_| depth);
            r.m = Box::new(move |k| (std::f64::consts::TAU * fm * (k + 1) as f64 / FS).sin());
            let p = r.go();
            let x = &p.mix[8000..];
            let kmax = (beta as i32) + 25;
            let lines = fm_lines(x, f0, fm, kmax);
            let a1 = lines.iter().map(|(_, a)| a * a).sum::<f64>().sqrt();
            let j = bessel_j(kmax as usize, beta);
            let mut worst: f64 = 0.0;
            for &(k, a) in &lines {
                let want = j[k.unsigned_abs() as usize].abs();
                worst = worst.max((a / a1 - want).abs());
            }
            println!("{core:?} beta {beta:.2}: A1 {a1:.5}, worst |A_k/A1 − |J_k|| = {worst:.2e}");
            assert!(worst < 1e-3, "{core:?} beta {beta}: {worst}");
        }
    }
}

#[test]
fn negative_frequency_is_the_time_reverse() {
    // f = +2 f₀ and −2 f₀ from a sync at sample 1000: mix₋[n] = mix₊[2s + kP + 1 − n]
    // (the kernel is centred on the middle of the previous sample; P = 192 samples).
    // The Early effect bends the ramp but keeps the period (and the symmetry). The
    // comparator offsets keep the symmetry too, but move the period off 192 samples
    // and the restart point of a sync off the orbit, so this index test leaves them out.
    let early = TzfmParams {
        early: true,
        ..TzfmParams::ideal()
    };
    for (core, params) in [
        (TzCore::Ideal, TzfmParams::ideal()),
        (TzCore::Circuit, TzfmParams::ideal()),
        (TzCore::Circuit, early),
    ] {
        for shape in [Shape::Saw, Shape::Tri, Shape::Pulse(0.1)] {
            let s = 1000usize;
            let run = |x: f64| {
                let mut r = Run::new(1000.0, shape, core, params);
                r.n = 4000;
                r.m = Box::new(move |_| x);
                r.syncs = vec![s as f64 / FS];
                r.go().mix
            };
            let up = run(0.25);
            let down = run(-0.75);
            let mut worst: f64 = 0.0;
            for n in s + 10..s + 410 {
                let m = 2 * s + 3 * 192 + 1 - n;
                worst = worst.max((down[n] - up[m]).abs());
            }
            println!("{core:?} {shape:?}: worst {worst:.2e}");
            assert!(worst < 1e-11, "{core:?} {shape:?}: {worst}");
        }
    }
}

/// Lattice alias of a TZFM run measured at the converter kernel's output (the voice's
/// `mix`, 384 kHz), decimated to 48 kHz by the audit's 160 dB decimator: carrier `fc`
/// picked so the folds of 384 kHz and 48 kHz fall between lattice lines (spacing
/// `fc/q`), modulator `ratio·fc`, index β = 4·depth·fc/fm.
fn alias(
    core: TzCore,
    params: TzfmParams,
    shape: Shape,
    ratio: f64,
    q: f64,
    beta: f64,
) -> (f64, f64) {
    let n48 = 1usize << 18;
    let pad = 2048;
    let fc = pick_fc(1000.0, q, 8);
    let fm = ratio * fc;
    let depth = beta * fm / (4.0 * fc);
    let mut r = Run::new(fc, shape, core, params);
    r.n = (n48 + 2 * pad) * 8;
    r.depth = Box::new(move |_| depth);
    r.m = Box::new(move |k| (std::f64::consts::TAU * fm * (k + 1) as f64 / FS).sin());
    let p = r.go();
    let y = fir_decimate(&p.mix, &hq_filter(8), 8);
    let sp = split(
        &power_spectrum(&y[pad..pad + n48]),
        48_000.0,
        fc / q,
        20.0,
        20_000.0,
    );
    (sp.alias_dbc(), sp.worst_dbc())
}

#[test]
fn alias_stays_below_minus_100_dbc() {
    // The audit's grid: saw and 10 % pulse, β = 1, 3, 10, 30, ratios fc:fm = 1:1,
    // 1:1.41, 3.7:1. β = 30 needs depth·k beyond the ±4 f₀ law (depth up to 7.5): the
    // phase cores take it, the drawn circuit only where its OTA stays inside its range.
    let mut jobs = Vec::new();
    // Drawn parts that only detune the carrier (capacitor match, comparator and OTA
    // offsets) are left out: the lattice needs the exact carrier. The OTA's
    // linearisation residue, the I_ABC mirror error and the Early effect stay.
    let drawn = TzfmParams {
        c_ratio: 1.0,
        thr_lo: 0.0,
        thr_hi: 0.0,
        ota_offset: 0.0,
        ..TzfmParams::draw(11, Tolerances::typical())
    };
    for (rn, ratio, q) in [
        ("1:1", 1.0, 1.0),
        ("1:1.41", 1.41, 100.0),
        ("3.7:1", 1.0 / 3.7, 37.0),
    ] {
        for beta in [1.0, 3.0, 10.0, 30.0] {
            for shape in [Shape::Saw, Shape::Pulse(0.1)] {
                for (cn, core, params) in [
                    ("ideal", TzCore::Ideal, TzfmParams::ideal()),
                    (
                        "circuit (ideal parts)",
                        TzCore::Circuit,
                        TzfmParams::ideal(),
                    ),
                    ("circuit (drawn parts)", TzCore::Circuit, drawn),
                ] {
                    let depth = beta * ratio / 4.0;
                    if cn.contains("drawn") && depth * drawn.x_max > 0.95 {
                        continue;
                    }
                    jobs.push((rn, ratio, q, beta, shape, cn, core, params));
                }
            }
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(rn, ratio, q, beta, shape, cn, core, params)) = jobs.get(i) else {
                        break;
                    };
                    let (a, w) = alias(core, params, shape, ratio, q, beta);
                    results
                        .lock()
                        .unwrap()
                        .push((i, format!("{rn:<7} β {beta:>4} {shape:<12?} {cn:<22} alias {a:7.1} dBc, worst line {w:7.1} dBc"), a));
                }
            });
        }
    });
    let mut res = results.into_inner().unwrap();
    res.sort_by_key(|r| r.0);
    for (_, line, _) in &res {
        println!("{line}");
    }
    for (_, line, a) in &res {
        assert!(*a <= -100.0, "{line}");
    }
}

/// A modulated run through zero with syncs and a depth ramp (both cores).
fn sweep(core: TzCore, params: TzfmParams, shape: Shape) -> Probes {
    let mut r = Run::new(440.0, shape, core, params);
    r.n = 96_000;
    r.depth = Box::new(|k| 0.02 + 0.98 * (k as f64 / 96_000.0));
    r.m = Box::new(|k| (std::f64::consts::TAU * 311.0 * (k + 1) as f64 / FS).sin());
    r.syncs = vec![0.031_234_5, 0.090_000_1, 0.171_717_17, 0.2];
    r.go()
}

#[test]
fn circuit_with_ideal_parts_agrees_with_the_ideal_core() {
    // Same trajectory by different arithmetic (V_eq and the flip-flop, with a mid-span
    // reflection, against a wrapping phase): agreement to 1e-10 of full scale.
    for shape in [Shape::Saw, Shape::Tri, Shape::Pulse(0.3)] {
        let a = sweep(TzCore::Ideal, TzfmParams::ideal(), shape);
        let b = sweep(TzCore::Circuit, TzfmParams::ideal(), shape);
        let worst = a
            .mix
            .iter()
            .zip(&b.mix)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        println!("{shape:?}: ideal vs circuit (ideal parts) worst {worst:.2e}");
        assert!(worst < 1e-10, "{shape:?}: {worst}");
        // Drawn parts: report the deviation (detuning makes the phase drift apart).
        let c = sweep(
            TzCore::Circuit,
            TzfmParams::draw(3, Tolerances::typical()),
            shape,
        );
        let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
        let d: Vec<f64> = a.mix[..9600]
            .iter()
            .zip(&c.mix)
            .map(|(x, y)| x - y)
            .collect();
        println!(
            "{shape:?}: ideal vs circuit (drawn parts) over the first 25 ms: rms difference {:.1} dB re signal",
            20.0 * (rms(&d) / rms(&a.mix[..9600])).log10()
        );
    }
}

#[test]
fn sync_resets_the_phase_in_either_direction() {
    // A sync 0.3 sample into sample 2000: with f > 0 the ramp restarts from 0, with
    // f < 0 from the top of its span (φ = 1) and runs down.
    let ts = 2000.3 / FS;
    for core in [TzCore::Ideal, TzCore::Circuit] {
        for x in [0.5, -0.75] {
            let f0 = 600.0;
            let mut r = Run::new(f0, Shape::Saw, core, TzfmParams::ideal());
            r.n = 4000;
            r.m = Box::new(move |_| x);
            r.syncs = vec![ts];
            let p = r.go();
            let f = f0 * (1.0 + 4.0 * x);
            // The span the wave-shape CV was set for (nominal parts, linear ramp).
            let v_pk = 2.5;
            let since = 2001.0 / FS - ts;
            let want = if f > 0.0 {
                v_pk * f * since
            } else {
                v_pk * f.mul_add(since, 1.0)
            };
            assert!(
                (p.ct[2000] - want).abs() < 1e-9,
                "{core:?} x {x}: {} vs {want}",
                p.ct[2000]
            );
            assert!(if f > 0.0 {
                p.ct[2000] < 0.02
            } else {
                p.ct[2000] > 0.98 * v_pk
            });
        }
    }
}

#[test]
fn range_switch_keeps_the_pitch() {
    // Low → high range half way (the wave-shape CV rescaled to keep the 2.5 V span):
    // the pitch stays f₀ on both sides, the span is kept.
    for core in [TzCore::Ideal, TzCore::Circuit] {
        let f0 = 1500.0;
        let mut r = Run::new(f0, Shape::Saw, core, TzfmParams::ideal());
        r.n = 96_000;
        r.range_at = Some(48_000);
        let p = r.go();
        let span = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        let (lo, hi) = (&p.ct[2000..47_000], &p.ct[49_000..]);
        let (s_lo, s_hi) = (span(lo), span(hi));
        let f_lo = measured_freq(lo, s_lo, true, 0);
        let f_hi = measured_freq(hi, s_hi, true, 0);
        println!("{core:?}: {f_lo} Hz (span {s_lo:.4} V) → {f_hi} Hz (span {s_hi:.4} V)");
        assert!(cents(f_lo / f0).abs() < 1e-6 && cents(f_hi / f0).abs() < 1e-6);
        assert!((s_hi / s_lo - 1.0).abs() < 0.02);
    }
}

#[test]
fn hand_over_is_phase_continuous_and_returns_to_the_reference_ramp() {
    // Depth 0 → 0.2 at sample 10 000 → 0 at 30 000: the add-on starts at the reference
    // ramp's voltage, and after the next timer edge the CT voltage is the reference
    // ramp's again, sample for sample.
    let f0 = 500.0;
    let mut r = Run::new(
        f0,
        Shape::Saw,
        TzCore::Circuit,
        TzfmParams::draw(3, Tolerances::typical()),
    );
    r.tol = Tolerances::typical();
    r.n = 48_000;
    r.depth = Box::new(|k| {
        if (10_000..30_000).contains(&k) {
            0.2
        } else {
            0.0
        }
    });
    r.m = Box::new(|k| (k as f64 * 0.003).sin());
    let a = r.go();
    r.plain = true;
    let b = r.go();
    // Before: identical. At the switch: the same voltage, no jump.
    assert_eq!(a.ct[..10_000], b.ct[..10_000]);
    let step = (a.ct[10_000] - a.ct[9_999]).abs();
    let slope = (b.ct[9_999] - b.ct[9_998]).abs();
    assert!(step < 3.0 * slope + 1e-3, "jump {step} vs slope {slope}");
    // The next rising timer edge after 30 000 (period 768 samples from 384).
    let period = FS / f0;
    let next = ((30_000.0 - 0.5 * period) / period)
        .ceil()
        .mul_add(period, 0.5 * period) as usize;
    assert!(
        a.ct[30_000..next]
            .iter()
            .zip(&b.ct[30_000..next])
            .any(|(x, y)| x != y)
    );
    assert_eq!(a.ct[next + 1..], b.ct[next + 1..]);
}

#[test]
fn cross_voice_modulation_matches_the_recorded_modulator() {
    // Voice 2 (saw, 330 Hz) modulates voice 1 (saw, 220 Hz) through zero. The pair
    // driven in lock-step gives exactly what voice 1 gives alone with voice 2's
    // converter output as a sample stream.
    let n = 3840 * 4;
    let mk = |seed: u64| {
        let mut v = Voice::new(VoiceParams {
            seed,
            noise: false,
            thermal: Thermal::off(),
            ..VoiceParams::default()
        });
        v.set_tzfm(Some(TzfmConfig::default()));
        v
    };
    let ws = |v: &Voice, f: f64| {
        let p = &v.components().converter_a;
        2.5 * (p.ct + p.c_stray) * f * p.rt / p.mirror_gain + p.vi_offset
    };
    let (f1, f2) = (220.0, 330.0);
    #[allow(clippy::large_stack_arrays)]
    let [mut v1, mut v2] = [mk(1), mk(2)];
    let r1 = reset_train(0.5 / f1, 1.0 / f1, 2e-6, n as f64 / FS);
    let r2 = reset_train(0.5 / f2, 1.0 / f2, 2e-6, n as f64 / FS);
    let (w1, w2) = (ws(&v1, f1), ws(&v2, f2));
    let cv = |w: f64| CvInputs {
        wave_shape_a: Signal::Const(w),
        pulse_width_a: Signal::Const(-1.0),
        wave_select: Signal::Const(4.0),
        balance: Signal::Const(5.0),
        frequency: Signal::Const(3.0),
        gain: Signal::Const(4.0),
        ..CvInputs::stock()
    };
    let block_edges = |r: &[LogicEdge], b: usize| -> Vec<LogicEdge> {
        let (t0, t1) = ((b * BLOCK) as f64 / FS, ((b + 1) * BLOCK) as f64 / FS);
        r.iter()
            .copied()
            .filter(|e| e.time >= t0 && e.time < t1)
            .collect()
    };
    let f0s = [Signal::Const(f1), Signal::Const(f2)];
    let mut outs = [VoiceOutput::default(), VoiceOutput::default()];
    let mut pr = [Probes::default(), Probes::default()];
    let mut pair = [Probes::default(), Probes::default()];
    {
        #[allow(clippy::large_stack_arrays)]
        let mut voices = [v1.clone(), v2.clone()];
        for b in 0..n / BLOCK {
            let (e1, e2) = (block_edges(&r1, b), block_edges(&r2, b));
            let i1 = VoiceInputs {
                cv: cv(w1),
                reset: &e1,
                ..VoiceInputs::default()
            };
            let i2 = VoiceInputs {
                cv: cv(w2),
                reset: &e2,
                ..VoiceInputs::default()
            };
            let t1 = TzfmInputs {
                depth: Signal::Const(0.6),
                modulator: Modulator::OtherVoice,
                f0: Some(f0s[0]),
                sync: &[],
            };
            process_pair(
                &mut voices,
                BLOCK,
                [&i1, &i2],
                [Some(&t1), None],
                &mut outs,
                Some(&mut pr),
            );
            pair[0].extend_from(&pr[0]);
            pair[1].extend_from(&pr[1]);
        }
    }
    // Voice 2 alone (no add-on inputs), then voice 1 alone with voice 2's slope.
    let mut alone2 = Probes::default();
    let mut alone1 = Probes::default();
    let mut p = Probes::default();
    let mut out = VoiceOutput::default();
    for b in 0..n / BLOCK {
        let e2 = block_edges(&r2, b);
        let i2 = VoiceInputs {
            cv: cv(w2),
            reset: &e2,
            ..VoiceInputs::default()
        };
        v2.process(BLOCK, &i2, &mut out, Some(&mut p));
        alone2.extend_from(&p);
    }
    for b in 0..n / BLOCK {
        let e1 = block_edges(&r1, b);
        let i1 = VoiceInputs {
            cv: cv(w1),
            reset: &e1,
            ..VoiceInputs::default()
        };
        let m = &alone2.slope_a[b * BLOCK..(b + 1) * BLOCK];
        let t1 = TzfmInputs {
            depth: Signal::Const(0.6),
            modulator: Modulator::Samples(Signal::Samples(m)),
            f0: Some(f0s[0]),
            sync: &[],
        };
        v1.process_tzfm(BLOCK, &i1, &t1, &mut out, Some(&mut p));
        alone1.extend_from(&p);
    }
    assert_eq!(pair[1].adc1, alone2.adc1);
    assert_eq!(pair[0].adc1, alone1.adc1);
    // And the modulation is there: voice 1 differs from its unmodulated self.
    assert!(alone1.slope_a.iter().any(|&s| s < -0.9) && alone1.slope_a.iter().any(|&s| s > 0.9));
    // Mutual modulation (each takes the other's previous sample) runs and stays finite.
    #[allow(clippy::large_stack_arrays)]
    let mut voices = [mk(1), mk(2)];
    for b in 0..n / BLOCK {
        let (e1, e2) = (block_edges(&r1, b), block_edges(&r2, b));
        let i1 = VoiceInputs {
            cv: cv(w1),
            reset: &e1,
            ..VoiceInputs::default()
        };
        let i2 = VoiceInputs {
            cv: cv(w2),
            reset: &e2,
            ..VoiceInputs::default()
        };
        let t = |k: usize| TzfmInputs {
            depth: Signal::Const(0.3),
            modulator: Modulator::OtherVoice,
            f0: Some(f0s[k]),
            sync: &[],
        };
        let (t1, t2) = (t(0), t(1));
        process_pair(
            &mut voices,
            BLOCK,
            [&i1, &i2],
            [Some(&t1), Some(&t2)],
            &mut outs,
            None,
        );
        assert!(outs.iter().all(|o| o.adc1.iter().all(|v| v.is_finite())));
    }
}
