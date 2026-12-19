//! SCRATCH (research/innovative-oscillators): baseline aliasing of the analog converter
//! and the thru-zero FM add-on under hard conditions, by the lattice method of
//! `tests/tzfm.rs` (`common::lattice`). Not for merge as is.
//!
//! Run: `cargo +1.100 test --release -p bluebox-analog --test alias_bench -- --ignored --nocapture`
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::large_stack_arrays
)]

mod common;

use std::f64::consts::TAU;
use std::time::Instant;

use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::precision::Precision;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{AntiAliasKernel, Probes, Thermal, Voice, VoiceOutput, VoiceParams};
use common::lattice::{HALF_LOBE, fir_decimate, hq_filter, pick_fc, power_spectrum, split};

const N48: usize = 1 << 18;
const PAD: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Wave {
    Saw,
    Tri,
    Pulse,
}

#[derive(Debug, Clone, Copy)]
enum Pw {
    /// Duty (fraction of the span).
    Const(f64),
    /// `span·(0.5 + 0.4·sin(2π f t))`, sampled at each sample's midpoint (held over it).
    Sine(f64),
}

#[derive(Debug, Clone, Copy)]
struct Tz {
    core: TzCore,
    params: TzfmParams,
    depth: f64,
    /// Sine modulator frequency (0: none).
    fm: f64,
}

#[derive(Debug, Clone, Copy)]
struct Spec {
    os: usize,
    kernel: AntiAliasKernel,
    precision: Precision,
    wave: Wave,
    /// Converter (timer) frequency, Hz.
    f0: f64,
    /// Lattice spacing, Hz.
    spacing: f64,
    pw: Pw,
    tz: Option<Tz>,
    /// Hard-sync master frequency: timer resets restarted at master instants (no add-on),
    /// or the add-on's sync input (with `tz`).
    master: Option<f64>,
}

impl Spec {
    fn plain(os: usize, wave: Wave, f0: f64) -> Self {
        Self {
            os,
            kernel: AntiAliasKernel::default(),
            precision: Precision::Reference,
            wave,
            f0,
            spacing: f0,
            pw: Pw::Const(0.1),
            tz: None,
            master: None,
        }
    }
}

fn span(w: Wave) -> f64 {
    match w {
        Wave::Saw | Wave::Pulse => 2.5,
        Wave::Tri => 5.0,
    }
}

/// The voice's `mix` probe (converter kernel output) at the internal rate, `n` samples.
fn render(s: &Spec, n: usize) -> Vec<f64> {
    let fs = 48_000.0 * s.os as f64;
    let h = 1.0 / fs;
    let mut v = Voice::new(VoiceParams {
        seed: 3,
        tolerances: Tolerances::nominal(),
        sample_rate_hz: fs,
        noise: false,
        thermal: Thermal::off(),
        precision: s.precision,
        kernel: s.kernel,
        ..VoiceParams::default()
    });
    if let Some(tz) = s.tz {
        v.set_tzfm(Some(TzfmConfig {
            core: tz.core,
            params: tz.params,
            thru_zero: true,
        }));
    }
    let p = v.components().converter_a;
    let sp = span(s.wave);
    // High range (RT ∥ 22 k) from t = 0.
    let g = 1.0 / p.rt + 1.0 / p.rt_switched;
    let ws = sp * (p.ct + p.c_stray) * s.f0 / p.mirror_gain / g + p.vi_offset;
    let t_end = n as f64 * h;
    // Timer resets (2 µs pulses), and the master instants.
    let mut resets = Vec::new();
    let mut masters = Vec::new();
    match (s.master, s.tz) {
        (Some(fm), None) => {
            // Stock-style sync: the slave's timer restarts at every master instant.
            let mut tm = 0.37 / fm;
            while tm < t_end {
                let next = tm + 1.0 / fm;
                let mut t = tm;
                while t < next - 4e-6 && t + 2e-6 < t_end {
                    resets.push(LogicEdge::new(t, true));
                    resets.push(LogicEdge::new(t + 2e-6, false));
                    t += 1.0 / s.f0;
                }
                tm = next;
            }
        }
        (m, _) => {
            resets = common::reset_train(0.5 / s.f0, 1.0 / s.f0, 2e-6, t_end);
            if let Some(fm) = m {
                let mut tm = 0.37 / fm;
                while tm < t_end {
                    masters.push(tm);
                    tm += 1.0 / fm;
                }
            }
        }
    }
    let (wsel, pw_default) = match s.wave {
        Wave::Saw | Wave::Tri => (4.0, -1.0),
        Wave::Pulse => (2.0, 0.0),
    };
    let block = 256 * s.os;
    let range_on = [LogicEdge::new(0.0, true)];
    let mut out = VoiceOutput::default();
    let mut pr = Probes::default();
    let mut mix = Vec::with_capacity(n);
    let (mut ri, mut si) = (0, 0);
    let mut pw_buf = vec![0.0; block];
    let mut m_buf = vec![0.0; block];
    let mut k0 = 0;
    while k0 < n {
        let len = block.min(n - k0);
        let t1 = (k0 + len) as f64 * h;
        let r0 = ri;
        while ri < resets.len() && resets[ri].time < t1 {
            ri += 1;
        }
        let s0 = si;
        while si < masters.len() && masters[si] < t1 {
            si += 1;
        }
        for j in 0..len {
            let k = k0 + j;
            pw_buf[j] = match (s.wave, s.pw) {
                (Wave::Pulse, Pw::Const(d)) => d * sp,
                (Wave::Pulse, Pw::Sine(fp)) => {
                    sp * 0.4f64.mul_add((TAU * fp * (k as f64 + 0.5) * h).sin(), 0.5)
                }
                _ => pw_default,
            };
            // The add-on reads the modulator as its value at the sample's end.
            m_buf[j] =
                s.tz.filter(|tz| tz.fm > 0.0)
                    .map_or(0.0, |tz| (TAU * tz.fm * (k + 1) as f64 * h).sin());
        }
        let inputs = VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Const(ws),
                pulse_width_a: Signal::Samples(&pw_buf[..len]),
                wave_select: Signal::Const(wsel),
                balance: Signal::Const(5.0),
                frequency: Signal::Const(3.0),
                gain: Signal::Const(4.0),
                ..CvInputs::stock()
            },
            reset: &resets[r0..ri],
            range: if k0 == 0 { &range_on } else { &[] },
            ..VoiceInputs::default()
        };
        if let Some(tz) = s.tz {
            let f0 = Signal::Const(s.f0);
            let tzi = TzfmInputs {
                depth: Signal::Const(tz.depth),
                modulator: Modulator::Samples(Signal::Samples(&m_buf[..len])),
                f0: Some(f0),
                sync: &masters[s0..si],
            };
            v.process_tzfm(len, &inputs, &tzi, &mut out, Some(&mut pr));
        } else {
            v.process(len, &inputs, &mut out, Some(&mut pr));
        }
        mix.extend_from_slice(&pr.mix);
        k0 += len;
    }
    mix
}

/// Decimated 48 kHz power spectrum of a spec.
fn spectrum48(s: &Spec) -> Vec<f64> {
    let n = (N48 + 2 * PAD) * s.os;
    let mix = render(s, n);
    let y = fir_decimate(&mix, &hq_filter(s.os), s.os);
    power_spectrum(&y[PAD..PAD + N48])
}

fn alias_of(s: &Spec) -> (f64, f64) {
    let p = spectrum48(s);
    let sp = split(&p, 48_000.0, s.spacing, 20.0, 20_000.0);
    (sp.alias_dbc(), sp.worst_dbc())
}

/// Power of every lattice line in band (sum over its lobe).
fn lattice_lines(p: &[f64], spacing: f64) -> Vec<f64> {
    let n = (p.len() - 1) * 2;
    let bin = 48_000.0 / n as f64;
    let mut out = Vec::new();
    let mut j = (20.0 / spacing).ceil().max(1.0);
    while j * spacing <= 20_000.0 {
        let c = (j * spacing / bin).round() as usize;
        let a = c.saturating_sub(HALF_LOBE);
        let b = (c + HALF_LOBE).min(p.len() - 1);
        out.push(p[a..=b].iter().sum());
        j += 1.0;
    }
    out
}

/// On-lattice magnitude error of `p` against `r` (same lattice), dB re `r`'s power.
fn line_error_db(p: &[f64], r: &[f64], spacing: f64) -> f64 {
    let a = lattice_lines(p, spacing);
    let b = lattice_lines(r, spacing);
    let num: f64 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x.sqrt() - y.sqrt()).powi(2))
        .sum();
    let den: f64 = b.iter().sum();
    10.0 * (num / den).max(1e-300).log10()
}

fn par<T: Sync, R: Send>(jobs: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let res = std::sync::Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(j) = jobs.get(i) else { break };
                    let r = f(j);
                    res.lock().unwrap().push((i, r));
                }
            });
        }
    });
    let mut v = res.into_inner().unwrap();
    v.sort_by_key(|r| r.0);
    v.into_iter().map(|r| r.1).collect()
}

fn drawn() -> TzfmParams {
    TzfmParams {
        c_ratio: 1.0,
        thr_lo: 0.0,
        thr_hi: 0.0,
        ota_offset: 0.0,
        ..TzfmParams::draw(11, Tolerances::typical())
    }
}

fn ideal_tz(depth: f64, fm: f64) -> Tz {
    Tz {
        core: TzCore::Ideal,
        params: TzfmParams::ideal(),
        depth,
        fm,
    }
}

/// The baseline table.
fn baseline_specs() -> Vec<(String, Spec)> {
    let mut v = Vec::new();
    for os in [2usize, 8] {
        // (a) static waveforms.
        for wave in [Wave::Saw, Wave::Pulse, Wave::Tri] {
            for target in [2000.0, 5000.0, 10_000.0, 15_000.0] {
                let f0 = pick_fc(target, 1.0, os);
                v.push((
                    format!("a {os}x static {wave:?} f0 {f0:.0}"),
                    Spec::plain(os, wave, f0),
                ));
            }
        }
        // (b) TZFM, sine modulator, full depth, ideal and drawn circuit core.
        for (rn, ratio, q) in [("fm=1.41fc", 1.41, 100.0), ("fm=fc/3.7", 1.0 / 3.7, 37.0)] {
            for target in [500.0, 2000.0, 5000.0, 10_000.0] {
                for (cn, core, params) in [
                    ("ideal", TzCore::Ideal, TzfmParams::ideal()),
                    ("circuit", TzCore::Circuit, drawn()),
                ] {
                    for wave in [Wave::Saw, Wave::Pulse] {
                        let fc = pick_fc(target, q, os);
                        // The drawn OTA saturates past x_max·depth ≈ 1: full depth = 1.
                        let mut s = Spec::plain(os, wave, fc);
                        s.spacing = fc / q;
                        s.pw = Pw::Const(0.5);
                        s.tz = Some(Tz {
                            core,
                            params,
                            depth: 1.0,
                            fm: ratio * fc,
                        });
                        v.push((format!("b {os}x TZFM {cn} {wave:?} fc {fc:.0} {rn}"), s));
                    }
                }
            }
        }
        // (c) hard sync: add-on sync input, and stock timer sync.
        for target in [500.0, 2000.0] {
            for ratio in [3.3, 7.7] {
                let fmst = pick_fc(target, 1.0, os);
                let mut s = Spec::plain(os, Wave::Saw, ratio * fmst);
                s.spacing = fmst;
                s.master = Some(fmst);
                v.push((
                    format!("c {os}x timer-sync saw master {fmst:.0} x{ratio}"),
                    s,
                ));
                s.tz = Some(ideal_tz(1.0, 0.0));
                v.push((format!("c {os}x TZ-sync saw master {fmst:.0} x{ratio}"), s));
            }
        }
        // (d) fast PWM (sine PW at f0/3.7, 10–90 %).
        for target in [2000.0, 5000.0, 10_000.0] {
            let f0 = pick_fc(target, 37.0, os);
            let mut s = Spec::plain(os, Wave::Pulse, f0);
            s.spacing = f0 / 37.0;
            s.pw = Pw::Sine(f0 / 3.7);
            v.push((format!("d {os}x PWM f0 {f0:.0} fp=f0/3.7"), s));
        }
        // (e) TZFM + sync + PWM: master F, slave 3.3F, fm 1.41F, fp 0.37F.
        for target in [1000.0, 2000.0] {
            let f = pick_fc(target, 100.0, os);
            for (cn, core, params) in [
                ("ideal", TzCore::Ideal, TzfmParams::ideal()),
                ("circuit", TzCore::Circuit, drawn()),
            ] {
                let mut s = Spec::plain(os, Wave::Pulse, 3.3 * f);
                s.spacing = f / 100.0;
                s.master = Some(f);
                s.pw = Pw::Sine(0.37 * f);
                s.tz = Some(Tz {
                    core,
                    params,
                    depth: 1.0,
                    fm: 1.41 * f,
                });
                v.push((format!("e {os}x TZFM+sync+PWM {cn} F {f:.0}"), s));
            }
        }
    }
    v
}

#[test]
#[ignore = "scratch measurement"]
fn zz_baseline_table() {
    // `ALIAS_BENCH_FILTER=TZFM` runs the cases whose name contains the given text.
    let filter = std::env::var("ALIAS_BENCH_FILTER").unwrap_or_default();
    let specs: Vec<_> = baseline_specs()
        .into_iter()
        .filter(|(name, _)| name.contains(filter.as_str()))
        .collect();
    let t = Instant::now();
    let res = par(&specs, |(_, s)| alias_of(s));
    for ((name, _), (a, w)) in specs.iter().zip(&res) {
        println!("{name:<55} alias {a:7.1} dBc  worst line {w:7.1} dBc");
    }
    println!("({:.0} s)", t.elapsed().as_secs_f64());
}

/// Method floor: an ideal band-limited saw (harmonics below 20 kHz) synthesised at the
/// internal rate goes through the same decimator, window and split.
#[test]
#[ignore = "scratch measurement"]
fn zz_method_floor() {
    for os in [2usize, 8] {
        for target in [2000.0, 10_000.0] {
            let f0 = pick_fc(target, 1.0, os);
            let fs = 48_000.0 * os as f64;
            let n = (N48 + 2 * PAD) * os;
            let kmax = (20_000.0 / f0).floor() as usize;
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    let t = i as f64 / fs;
                    (1..=kmax)
                        .map(|k| (TAU * k as f64 * f0 * t).sin() / k as f64)
                        .sum()
                })
                .collect();
            let y = fir_decimate(&x, &hq_filter(os), os);
            let p = power_spectrum(&y[PAD..PAD + N48]);
            let sp = split(&p, 48_000.0, f0, 20.0, 20_000.0);
            println!(
                "floor {os}x f0 {f0:.0}: alias {:.1} dBc worst {:.1} dBc",
                sp.alias_dbc(),
                sp.worst_dbc()
            );
        }
    }
}

/// Attribution: kernel and oversampling sweeps of selected hard cases.
#[test]
#[ignore = "scratch measurement"]
fn zz_attribution() {
    let mut jobs: Vec<(String, Spec)> = Vec::new();
    for os in [2usize, 4, 8, 16] {
        for (kn, k) in [
            ("B2", AntiAliasKernel::QuadraticBSpline),
            ("B3", AntiAliasKernel::CubicBSpline),
            ("SF3", AntiAliasKernel::CubicSf3),
        ] {
            let f0 = pick_fc(5000.0, 1.0, os);
            let mut s = Spec::plain(os, Wave::Saw, f0);
            s.kernel = k;
            jobs.push((format!("{os:>2}x {kn:<3} static saw 5k"), s));
            let mut s = Spec::plain(os, Wave::Pulse, f0);
            s.kernel = k;
            jobs.push((format!("{os:>2}x {kn:<3} static pulse10% 5k"), s));
            let fc = pick_fc(5000.0, 100.0, os);
            let mut s = Spec::plain(os, Wave::Saw, fc);
            s.kernel = k;
            s.spacing = fc / 100.0;
            s.tz = Some(ideal_tz(1.0, 1.41 * fc));
            jobs.push((format!("{os:>2}x {kn:<3} TZFM ideal saw 5k 1.41"), s));
            let fc = pick_fc(2000.0, 100.0, os);
            let mut s = Spec::plain(os, Wave::Saw, fc);
            s.kernel = k;
            s.spacing = fc / 100.0;
            s.tz = Some(ideal_tz(1.0, 1.41 * fc));
            jobs.push((format!("{os:>2}x {kn:<3} TZFM ideal saw 2k 1.41"), s));
            let f0 = pick_fc(5000.0, 37.0, os);
            let mut s = Spec::plain(os, Wave::Pulse, f0);
            s.kernel = k;
            s.spacing = f0 / 37.0;
            s.pw = Pw::Sine(f0 / 3.7);
            jobs.push((format!("{os:>2}x {kn:<3} PWM 5k"), s));
            let fm = pick_fc(2000.0, 1.0, os);
            let mut s = Spec::plain(os, Wave::Saw, 7.7 * fm);
            s.kernel = k;
            s.spacing = fm;
            s.master = Some(fm);
            jobs.push((
                format!("{os:>2}x {kn:<3} timer-sync 2k x7.7"),
                s.clone_with_tz(None),
            ));
            s.tz = Some(ideal_tz(1.0, 0.0));
            jobs.push((format!("{os:>2}x {kn:<3} TZ-sync 2k x7.7"), s));
        }
    }
    let res = par(&jobs, |(_, s)| alias_of(s));
    for ((name, _), (a, w)) in jobs.iter().zip(&res) {
        println!("{name:<36} alias {a:7.1} dBc  worst {w:7.1} dBc");
    }
}

impl Spec {
    const fn clone_with_tz(self, tz: Option<Tz>) -> Self {
        Self { tz, ..self }
    }
}

/// On-lattice (harmonic-amplitude) error against a 32× render: errors that the lattice
/// method cannot see because they fold onto the lattice (the modulator and the CVs are
/// sampled on the same grid as the output).
#[test]
#[ignore = "scratch measurement"]
fn zz_on_lattice_error() {
    // One carrier for all rates: pick for 2× and check the others print sane alias.
    let fc = pick_fc(5000.0, 100.0, 2);
    let f0p = pick_fc(5000.0, 37.0, 2);
    let mut jobs = Vec::new();
    for os in [2usize, 4, 8, 16, 32] {
        let mut s = Spec::plain(os, Wave::Saw, fc);
        s.spacing = fc / 100.0;
        s.tz = Some(ideal_tz(1.0, 1.41 * fc));
        jobs.push(("TZFM ideal saw 5k fm 1.41fc", s));
        let mut s = Spec::plain(os, Wave::Pulse, f0p);
        s.spacing = f0p / 37.0;
        s.pw = Pw::Sine(f0p / 3.7);
        jobs.push(("PWM 5k fp f0/3.7", s));
    }
    let specs: Vec<Spec> = jobs.iter().map(|j| j.1).collect();
    let spectra = par(&specs, spectrum48);
    for name in ["TZFM ideal saw 5k fm 1.41fc", "PWM 5k fp f0/3.7"] {
        let idx: Vec<usize> = (0..jobs.len()).filter(|&i| jobs[i].0 == name).collect();
        let r = &spectra[*idx.last().unwrap()];
        for &i in &idx {
            let s = &jobs[i].1;
            let sp = split(&spectra[i], 48_000.0, s.spacing, 20.0, 20_000.0);
            println!(
                "{name:<30} {:>2}x  alias {:7.1} dBc  on-lattice error vs 32x {:7.1} dB",
                s.os,
                sp.alias_dbc(),
                line_error_db(&spectra[i], r, s.spacing)
            );
        }
    }
}

/// CPU per voice-sample (whole voice: converter, mixer, filter, VCA, output stage).
#[test]
#[ignore = "scratch measurement"]
fn zz_cpu() {
    for precision in [Precision::Reference, Precision::Fast] {
        for os in [2usize, 8] {
            let n = 48_000 * os; // one second
            let f0 = 2000.0;
            let mut cases = vec![("static saw 2k", Spec::plain(os, Wave::Saw, f0))];
            let mut s = Spec::plain(os, Wave::Saw, f0);
            s.tz = Some(ideal_tz(1.0, 1.41 * f0));
            cases.push(("TZFM ideal 2k", s));
            let mut s = Spec::plain(os, Wave::Saw, f0);
            s.tz = Some(Tz {
                core: TzCore::Circuit,
                params: drawn(),
                depth: 1.0,
                fm: 1.41 * f0,
            });
            cases.push(("TZFM circuit 2k", s));
            let mut s = Spec::plain(os, Wave::Pulse, f0);
            s.pw = Pw::Sine(f0 / 3.7);
            cases.push(("PWM 2k", s));
            for (name, mut s) in cases {
                s.precision = precision;
                let _ = render(&s, n / 10);
                let t = Instant::now();
                let y = render(&s, n);
                let dt = t.elapsed().as_secs_f64();
                assert!(y.iter().all(|v| v.is_finite()));
                println!(
                    "{precision:?} {os}x {name:<16} {:.0} ns/sample, {:.2}x realtime per voice",
                    dt / n as f64 * 1e9,
                    1.0 / dt
                );
            }
        }
    }
}

/// PWM alias against the PWM rate and the oversampling (the PW CV is held per sample).
#[test]
#[ignore = "scratch measurement"]
fn zz_pwm_rate() {
    let mut jobs = Vec::new();
    for os in [2usize, 4, 8, 16] {
        for (fname, div) in [("f0/3.7", 3.7), ("f0/37", 37.0)] {
            let f0 = pick_fc(2000.0, 37.0, os);
            let mut s = Spec::plain(os, Wave::Pulse, f0);
            s.spacing = f0 / 37.0;
            s.pw = Pw::Sine(f0 / div);
            jobs.push((format!("{os:>2}x PWM f0 {f0:.0} fp={fname}"), s));
        }
    }
    let res = par(&jobs, |(_, s)| alias_of(s));
    for ((name, _), (a, w)) in jobs.iter().zip(&res) {
        println!("{name:<36} alias {a:7.1} dBc  worst {w:7.1} dBc");
    }
}

/// One-way cross-voice TZFM (voice B's saw modulates voice A through the cross path of the
/// coupled solver): alias of A's `mix`.
fn cross_alias(os: usize, fc: f64, fm: f64, spacing: f64, depth: f64) -> (f64, f64, f64) {
    let n = (N48 + 2 * PAD) * os;
    let (mix, ct, v_pk) = cross_render(os, fc, fm, depth, n, 256 * os);
    let h = 1.0 / (48_000.0 * os as f64);
    // A's mean frequency from its unwrapped phase (ideal core: V_eq = φ·V_pk).
    let (j0, j1) = (PAD * os, (PAD + N48) * os);
    let mut phase = 0.0;
    for j in j0 + 1..=j1 {
        let d = (ct[j] - ct[j - 1]) / v_pk;
        phase += d - d.round();
    }
    let f_hat = phase / ((j1 - j0) as f64 * h);
    // Phase residual φ(t) − f̂·t sampled once per period of the pair (100/fc): constant
    // for a periodic system; its spread is phase wander.
    let mut ph = vec![0.0; ct.len()];
    for j in j0 + 1..=j1 {
        let d = (ct[j] - ct[j - 1]) / v_pk;
        ph[j] = ph[j - 1] + d - d.round();
    }
    let period = 1.0 / spacing;
    let mut res = Vec::new();
    let mut t = j0 as f64 * h;
    while t < j1 as f64 * h - period {
        let x = t / h;
        let j = x.floor() as usize;
        let f = x - j as f64;
        let p = ph[j] + f * (ph[j + 1] - ph[j]);
        res.push(p - f_hat * (t - j0 as f64 * h));
        t += period;
    }
    let mean = res.iter().sum::<f64>() / res.len() as f64;
    let sd = (res.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / res.len() as f64).sqrt();
    let (lo, hi) = res
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), &r| (a.min(r), b.max(r)));
    println!(
        "  phase residual at the pair period ({} pts): sd {sd:.2e} cycles, range {:.2e}; samples {:?}",
        res.len(),
        hi - lo,
        res.iter()
            .step_by((res.len() / 12).max(1))
            .map(|r| (r * 1e3).round() / 1e3)
            .collect::<Vec<_>>()
    );
    let y = fir_decimate(&mix, &hq_filter(os), os);
    let p = power_spectrum(&y[PAD..PAD + N48]);
    let sp = split(&p, 48_000.0, spacing, 20.0, 20_000.0);
    (sp.alias_dbc(), sp.worst_dbc(), f_hat)
}

thread_local! {
    /// Span of the modulating voice B (2.5 V saw, 5 V triangle).
    static B_SPAN: std::cell::Cell<f64> = const { std::cell::Cell::new(2.5) };
}

/// A's `mix` and `ct` probes and its span `V_pk`, processed in blocks of `block`.
fn cross_render(
    os: usize,
    fc: f64,
    fm: f64,
    depth: f64,
    n: usize,
    block: usize,
) -> (Vec<f64>, Vec<f64>, f64) {
    use bluebox_analog::voice::process_pair;
    let fs = 48_000.0 * os as f64;
    let h = 1.0 / fs;
    let mk = || {
        let mut v = Voice::new(VoiceParams {
            seed: 3,
            tolerances: Tolerances::nominal(),
            sample_rate_hz: fs,
            noise: false,
            thermal: Thermal::off(),
            ..VoiceParams::default()
        });
        v.set_tzfm(Some(TzfmConfig {
            core: TzCore::Ideal,
            params: TzfmParams::ideal(),
            thru_zero: true,
        }));
        v
    };
    let mut voices = [mk(), mk()];
    let ws = |v: &Voice, f: f64, span: f64| {
        let p = v.components().converter_a;
        let g = 1.0 / p.rt + 1.0 / p.rt_switched;
        span * (p.ct + p.c_stray) * f / p.mirror_gain / g + p.vi_offset
    };
    let ws_a = ws(&voices[0], fc, 2.5);
    let ws_b = ws(&voices[1], fm, B_SPAN.with(std::cell::Cell::get));
    let t_end = n as f64 * h;
    let ra = common::reset_train(0.5 / fc, 1.0 / fc, 2e-6, t_end);
    let rb = common::reset_train(0.31 / fm, 1.0 / fm, 2e-6, t_end);
    let range_on = [LogicEdge::new(0.0, true)];
    let mut outs = [VoiceOutput::default(), VoiceOutput::default()];
    let mut probes = [Probes::default(), Probes::default()];
    let mut mix = Vec::with_capacity(n);
    let mut ct = Vec::with_capacity(n);
    let (mut ia, mut ib) = (0, 0);
    let mut k0 = 0;
    while k0 < n {
        let len = block.min(n - k0);
        let t1 = (k0 + len) as f64 * h;
        let (a0, b0) = (ia, ib);
        while ia < ra.len() && ra[ia].time < t1 {
            ia += 1;
        }
        while ib < rb.len() && rb[ib].time < t1 {
            ib += 1;
        }
        let cv = |w: f64| CvInputs {
            wave_shape_a: Signal::Const(w),
            pulse_width_a: Signal::Const(-1.0),
            wave_select: Signal::Const(4.0),
            balance: Signal::Const(5.0),
            frequency: Signal::Const(3.0),
            gain: Signal::Const(4.0),
            ..CvInputs::stock()
        };
        let range: &[LogicEdge] = if k0 == 0 { &range_on } else { &[] };
        let in_a = VoiceInputs {
            cv: cv(ws_a),
            reset: &ra[a0..ia],
            range,
            ..VoiceInputs::default()
        };
        let in_b = VoiceInputs {
            cv: cv(ws_b),
            reset: &rb[b0..ib],
            range,
            ..VoiceInputs::default()
        };
        let fa = Signal::Const(fc);
        let fb = Signal::Const(fm);
        let tz_a = TzfmInputs {
            depth: Signal::Const(depth),
            modulator: Modulator::OtherVoice,
            f0: Some(fa),
            sync: &[],
        };
        let tz_b = TzfmInputs {
            depth: Signal::Const(0.0),
            modulator: Modulator::Samples(Signal::Const(0.0)),
            f0: Some(fb),
            sync: &[],
        };
        process_pair(
            &mut voices,
            len,
            [&in_a, &in_b],
            [Some(&tz_a), Some(&tz_b)],
            &mut outs,
            Some(&mut probes),
        );
        mix.extend_from_slice(&probes[0].mix);
        ct.extend_from_slice(&probes[0].ct);
        k0 += len;
    }
    let pa = voices[0].components().converter_a;
    let v_pk = (voices[0].converter().charge_current() + pa.i_offset) / (pa.ct + pa.c_stray) / fc;
    (mix, ct, v_pk)
}

/// Whether the one-way cross path depends on the block size.
#[test]
#[ignore = "scratch measurement"]
fn zz_cross_chunking() {
    for os in [2usize, 8] {
        let n = 48_000 * os / 4;
        let (a, _, _) = cross_render(os, 2000.0, 2820.0, 1.0, n, 256 * os);
        let (b, _, _) = cross_render(os, 2000.0, 2820.0, 1.0, n, 997);
        let (c, _, _) = cross_render(os, 2000.0, 2820.0, 1.0, n, n);
        let d = |x: &[f64], y: &[f64]| {
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0, f64::max)
        };
        println!(
            "{os}x one-way cross: max |mix(256·os) − mix(997)| {:.3e}, vs one block {:.3e}",
            d(&a, &b),
            d(&a, &c)
        );
    }
}

#[test]
#[ignore = "scratch measurement"]
fn zz_cross() {
    let mut jobs = Vec::new();
    for os in [2usize, 8] {
        for target in [500.0, 2000.0] {
            let fc = pick_fc(target, 100.0, os);
            for depth in [0.25, 1.0] {
                for b_span in [2.5, 5.0] {
                    jobs.push((os, fc, 1.41 * fc, fc / 100.0, depth, b_span));
                }
            }
        }
    }
    // Pass 1 measures the carrier's shift by the modulator's DC (DC-coupled path); pass 2
    // sets f0 so that the actual carrier sits on the lattice.
    let res = par(&jobs, |&(os, fc, fm, sp, d, b_span)| {
        B_SPAN.with(|c| c.set(b_span));
        let (_, _, f1) = cross_alias(os, fc, fm, sp, d);
        let set = fc * fc / f1;
        let (a, w, f2) = cross_alias(os, set, fm, sp, d);
        (a, w, f1, f2)
    });
    for ((os, fc, _, _, d, b_span), (a, w, f1, f2)) in jobs.iter().zip(&res) {
        let bw = if *b_span > 3.0 { "tri" } else { "saw" };
        println!(
            "{os}x cross one-way {bw}->saw fc {fc:.3} fm 1.41fc depth {d}: carrier pass1 {f1:.4} pass2 {f2:.5}: alias {a:7.1} dBc worst {w:7.1} dBc"
        );
    }
}

/// CPU of the waveform converter alone (`WaveConverter::advance`, moments only).
#[test]
#[ignore = "scratch measurement"]
fn zz_cpu_converter() {
    use bluebox_analog::dco::{ConverterEvent, WaveConverter};
    let v = Voice::new(VoiceParams {
        seed: 3,
        tolerances: Tolerances::nominal(),
        noise: false,
        thermal: Thermal::off(),
        ..VoiceParams::default()
    });
    let p = v.components().converter_a;
    for os in [2usize, 8] {
        for (name, pw) in [("saw", -1.0), ("pulse", 1.25)] {
            let fs = 48_000.0 * os as f64;
            let h = 1.0 / fs;
            let f0 = 2000.0;
            let ws = 2.5 * (p.ct + p.c_stray) * f0 * p.rt / p.mirror_gain + p.vi_offset;
            let mut c = WaveConverter::new(p, 298.15);
            let n = 48_000 * os;
            let resets = common::reset_train(0.5 / f0, 1.0 / f0, 2e-6, n as f64 * h);
            let mut ev = Vec::new();
            let mut ri = 0;
            let mut acc = 0.0;
            for pass in 0..2 {
                let t = Instant::now();
                for k in 0..n {
                    let t0 = k as f64 * h;
                    ev.clear();
                    while ri < resets.len() && resets[ri].time < t0 + h {
                        ev.push((resets[ri].time - t0, ConverterEvent::Timer(resets[ri].high)));
                        ri += 1;
                    }
                    acc += c.advance(h, ws, pw, &ev).slope[0];
                }
                if pass == 1 {
                    let dt = t.elapsed().as_secs_f64();
                    println!(
                        "converter {os}x {name}: {:.0} ns/sample",
                        dt / n as f64 * 1e9
                    );
                }
                ri = 0;
                c = WaveConverter::new(p, 298.15);
            }
            assert!(acc.is_finite());
        }
    }
}

/// Cross path with the modulator's period an integer number of samples (its resets always
/// at the same sub-sample position): does A's phase still wander?
#[test]
#[ignore = "scratch measurement"]
fn zz_cross_grid_locked() {
    let jobs: Vec<(usize, f64)> = vec![(2, 96_000.0 / 33.0), (8, 96_000.0 / 33.0)];
    let res = par(&jobs, |&(os, fm)| {
        let fc = fm / 1.41;
        let (_, _, f1) = cross_alias(os, fc, fm, fc / 100.0, 1.0);
        let set = fc * fc / f1;
        cross_alias(os, set, fm, fc / 100.0, 1.0)
    });
    for ((os, fm), (a, w, f)) in jobs.iter().zip(&res) {
        println!(
            "{os}x grid-locked fm {fm:.3}: carrier {f:.5} alias {a:.1} worst {w:.1} (lattice not valid: folds on lattice)"
        );
    }
}

/// Cross path with a constant modulator (voice B's ramp held at 0 V): A must run at a
/// constant rate, its phase exactly linear.
#[test]
#[ignore = "scratch measurement"]
fn zz_cross_constant_modulator() {
    for os in [2usize, 8] {
        B_SPAN.with(|c| c.set(1e-9));
        let fc = 2063.0;
        let (_, _, f1) = cross_alias(os, fc, 96_000.0 / 33.0, fc / 100.0, 0.1);
        println!(
            "{os}x constant modulator: carrier {f1:.6} (expected {:.6} for m = −1)",
            fc * 0.6
        );
    }
}
