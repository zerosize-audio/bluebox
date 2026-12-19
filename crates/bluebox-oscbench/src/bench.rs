//! Running the suite: rendering, metrics, references and CPU time.

use std::time::Instant;

use crate::FS48;
use crate::methods::{Algo, Method, REFERENCE_OS, ideal_reference, render};
use crate::nmr::nmr;
use crate::scenario::{Group, Scenario};
use crate::spectrum::{BAND, HALF_LOBE, lattice_lines, power_spectrum, split};

/// Analysis length and settling pad, 48 kHz samples.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Analysed samples (power of two).
    pub n48: usize,
    /// Samples discarded at each end (start-up transient, decimator edges).
    pub pad: usize,
    /// Whether to render the 64× references and report the line-magnitude error.
    pub references: bool,
}

impl Settings {
    /// The published configuration: 2¹⁸ samples (0.18 Hz bins), 2048-sample pads.
    #[must_use]
    pub const fn full() -> Self {
        Self {
            n48: 1 << 18,
            pad: 2048,
            references: true,
        }
    }
    /// A quick configuration for tests: 2¹⁵ samples, no references.
    #[must_use]
    pub const fn quick() -> Self {
        Self {
            n48: 1 << 15,
            pad: 1024,
            references: false,
        }
    }
}

/// Metrics of one method on one scenario.
#[derive(Debug, Clone)]
pub struct Metrics {
    /// Total alias power in 20 Hz–20 kHz, dBc.
    pub alias_dbc: f64,
    /// Strongest alias line, dBc.
    pub worst_dbc: f64,
    /// Simplified A-weighted NMR (mean over critical bands), dB.
    pub nmr_db: f64,
    /// Largest critical-band NMR, dB.
    pub nmr_max_db: f64,
    /// Power of every wanted lattice line in band.
    pub lines: Vec<f64>,
}

/// Whether the lattice of `s` is resolvable at this analysis length (lines further apart
/// than two main lobes plus margin).
#[must_use]
pub fn resolvable(s: &Scenario, st: Settings) -> bool {
    s.spacing >= (2 * HALF_LOBE + 4) as f64 * FS48 / st.n48 as f64
}

/// Measures a 48 kHz render (pads included).
#[must_use]
pub fn measure(y48: &[f64], s: &Scenario, st: Settings) -> Metrics {
    let p = power_spectrum(&y48[st.pad..st.pad + st.n48]);
    let sp = split(&p, FS48, s.spacing, BAND.0, BAND.1);
    let nm = nmr(&p, FS48, s.spacing);
    Metrics {
        alias_dbc: sp.alias_dbc(),
        worst_dbc: sp.worst_dbc(),
        nmr_db: nm.mean_db,
        nmr_max_db: nm.max_db,
        lines: lattice_lines(&p, FS48, s.spacing),
    }
}

/// Line-magnitude error of `a` against reference `b`: `Σ(|a|−|b|)² / Σ|b|²`, dB.
#[must_use]
pub fn line_error(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x.sqrt() - y.sqrt()).powi(2))
        .sum();
    let den: f64 = b.iter().sum();
    10.0 * (num / den).max(1e-300).log10()
}

/// One result row.
#[derive(Debug, Clone)]
pub struct Row {
    /// Scenario identifier.
    pub scenario: String,
    /// Scenario family.
    pub group: Group,
    /// Method.
    pub method: Method,
    /// Metrics (`None`: method does not support the scenario).
    pub metrics: Option<Metrics>,
    /// Wanted-line magnitude error against the 64× reference, dB (modulated only).
    pub line_err_db: Option<f64>,
}

/// Runs `f` over `jobs` on all cores, results in job order.
pub fn par<T: Sync, R: Send>(jobs: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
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
                    res.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push((i, r));
                }
            });
        }
    });
    let mut v = res
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    v.sort_by_key(|r| r.0);
    v.into_iter().map(|r| r.1).collect()
}

/// Rough relative cost of a job, for scheduling the slow ones first.
fn cost(m: Method) -> usize {
    let per = if m.algo == Algo::Bluebox { 60 } else { 1 };
    per * m.os
}

/// Runs every method (and, with `st.references`, the 64× references) on every scenario.
#[must_use]
pub fn run(scenarios: &[Scenario], methods: &[Method], st: Settings) -> Vec<Row> {
    // Jobs: (scenario index, method, is reference).
    let mut jobs: Vec<(usize, Method, bool)> = Vec::new();
    for (i, s) in scenarios.iter().enumerate() {
        if !resolvable(s, st) {
            continue;
        }
        for &m in methods {
            jobs.push((i, m, false));
        }
        if st.references && s.modulated() {
            jobs.push((i, ideal_reference(), true));
            if methods.iter().any(|m| m.algo == Algo::Bluebox) {
                jobs.push((i, Method::new(Algo::Bluebox, REFERENCE_OS), true));
            }
        }
    }
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    order.sort_by_key(|&j| std::cmp::Reverse(cost(jobs[j].1)));
    let sorted: Vec<(usize, Method, bool)> = order.iter().map(|&j| jobs[j]).collect();
    let n_total = st.n48 + 2 * st.pad;
    let done = std::sync::atomic::AtomicUsize::new(0);
    let t0 = Instant::now();
    let results = par(&sorted, |&(i, m, _)| {
        let s = &scenarios[i];
        let tj = Instant::now();
        let r = render(m, s, n_total).map(|y| measure(&y, s, st));
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if k.is_multiple_of(50) || m.algo == Algo::Bluebox {
            eprintln!(
                "[{:6.1} s] {k}/{} {} {} ({:.1} s)",
                t0.elapsed().as_secs_f64(),
                sorted.len(),
                m.name(),
                s.id,
                tj.elapsed().as_secs_f64()
            );
        }
        r
    });
    let find = |i: usize, m: Method, reference: bool| {
        sorted
            .iter()
            .position(|&(a, b, c)| a == i && b == m && c == reference)
            .and_then(|k| results[k].as_ref())
    };
    let mut rows = Vec::new();
    for (i, s) in scenarios.iter().enumerate() {
        for &m in methods {
            let metrics = find(i, m, false).cloned();
            let reference = if m.algo == Algo::Bluebox {
                Method::new(Algo::Bluebox, REFERENCE_OS)
            } else {
                ideal_reference()
            };
            let line_err_db = match (&metrics, find(i, reference, true)) {
                (Some(a), Some(b)) => Some(line_error(&a.lines, &b.lines)),
                _ => None,
            };
            rows.push(Row {
                scenario: s.id.clone(),
                group: s.group,
                method: m,
                metrics,
                line_err_db,
            });
        }
    }
    rows
}

/// CPU time of `m` on `s`, ns per 48 kHz output sample (decimation included), best of
/// `reps` renders of `seconds` of output on one thread.
///
/// # Panics
///
/// If the method renders a non-finite sample.
#[must_use]
pub fn cpu(m: Method, s: &Scenario, seconds: f64, reps: usize) -> Option<f64> {
    let n = (FS48 * seconds) as usize;
    let _ = render(m, s, n / 10)?;
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        let y = render(m, s, n)?;
        let dt = t.elapsed().as_secs_f64();
        assert!(y.iter().all(|v| v.is_finite()), "non-finite output");
        best = best.min(dt);
    }
    Some(best / n as f64 * 1e9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::{Fm, Wave, Width, suite};

    fn find<'a>(id: &str, all: &'a [Scenario]) -> &'a Scenario {
        all.iter().find(|s| s.id == id).expect("scenario")
    }

    fn alias(m: Method, s: &Scenario) -> f64 {
        let st = Settings::quick();
        let y = render(m, s, st.n48 + 2 * st.pad).expect("supported");
        measure(&y, s, st).alias_dbc
    }

    /// The naive saw aliases badly; every correction helps; oversampling improves
    /// monotonically.
    #[test]
    fn methods_rank_as_expected() {
        let all = suite();
        let s = find("static-saw-5000", &all);
        let naive = alias(Method::new(Algo::Naive, 1), s);
        assert!(naive > -40.0, "naive {naive}");
        let poly = alias(Method::new(Algo::PolyBlep, 1), s);
        let b4 = alias(Method::new(Algo::BSpline4, 1), s);
        let minb = alias(Method::new(Algo::MinBlep, 1), s);
        let blit = alias(Method::new(Algo::BlitSws, 1), s);
        assert!(poly < naive - 10.0, "polyBLEP {poly} naive {naive}");
        assert!(b4 < poly - 5.0, "B-spline4 {b4} polyBLEP {poly}");
        assert!(minb < naive - 20.0, "minBLEP {minb}");
        assert!(blit < naive - 20.0, "BLIT {blit}");
        let mut last = naive;
        for os in [2, 4, 8] {
            let a = alias(Method::new(Algo::Naive, os), s);
            assert!(a < last - 3.0, "OS{os} {a} vs {last}");
            last = a;
        }
    }

    /// The triangle's slope corrections (polyBLAMP) matter.
    #[test]
    fn blamp_improves_the_triangle() {
        let all = suite();
        let s = find("static-tri-5000", &all);
        let naive = alias(Method::new(Algo::Naive, 1), s);
        let poly = alias(Method::new(Algo::PolyBlep, 1), s);
        let minb = alias(Method::new(Algo::MinBlep, 1), s);
        assert!(poly < naive - 10.0, "{poly} {naive}");
        assert!(minb < naive - 20.0, "{minb} {naive}");
    }

    /// An ideal band-limited saw through the 8× decimator: the measurement floor.
    #[test]
    fn decimated_additive_saw_gives_the_floor() {
        let st = Settings::quick();
        let f0 = crate::spectrum::pick_f0(3000.0, 1.0, &crate::scenario::RATES);
        let os = 8;
        let fs = FS48 * os as f64;
        let n = (st.n48 + 2 * st.pad) * os;
        let kmax = (20_000.0 / f0).floor() as usize;
        let x: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (1..=kmax)
                    .map(|k| (std::f64::consts::TAU * k as f64 * f0 * t).sin() / k as f64)
                    .sum()
            })
            .collect();
        let y = crate::decimate::Cascade::new(os).process(&x);
        let s = Scenario {
            id: "floor".into(),
            group: Group::Static,
            wave: Wave::Saw,
            f0,
            spacing: f0,
            width: Width::Const(0.5),
            fm: None,
            master: None,
        };
        let m = measure(&y, &s, st);
        assert!(m.alias_dbc < -130.0, "floor {}", m.alias_dbc);
        assert!(m.nmr_db < -130.0, "NMR floor {}", m.nmr_db);
    }

    /// The 64× reference has converged: 32× and 64× agree on the line magnitudes of a
    /// thru-zero FM case, and the polyBLEP and B-spline references agree.
    #[test]
    fn reference_converges() {
        let st = Settings::quick();
        let f0 = crate::spectrum::pick_f0(5000.0, 100.0, &crate::scenario::RATES);
        let s = Scenario {
            id: "tz".into(),
            group: Group::Tzfm,
            wave: Wave::Saw,
            f0,
            spacing: f0 / 100.0,
            width: Width::Const(0.5),
            fm: Some(Fm {
                fm: 1.41 * f0,
                index: 4.0,
            }),
            master: None,
        };
        let n = st.n48 + 2 * st.pad;
        let lines = |m: Method| measure(&render(m, &s, n).expect("render"), &s, st).lines;
        let r64 = lines(Method::new(Algo::BSpline4, 64));
        let r32 = lines(Method::new(Algo::BSpline4, 32));
        let p64 = lines(Method::new(Algo::PolyBlep, 64));
        // The held-increment error falls 12 dB per octave, so the 64× reference sits
        // about 12 dB below the 32×–64× difference.
        assert!(line_error(&r32, &r64) < -60.0, "{}", line_error(&r32, &r64));
        assert!(line_error(&p64, &r64) < -60.0, "{}", line_error(&p64, &r64));
        // At 1× the held increment and the kernel droop are visible.
        let p1 = lines(Method::new(Algo::PolyBlep, 1));
        assert!(line_error(&p1, &r64) > -60.0);
    }

    /// With a constant slope, minBLEP + minBLAMP only delay the discontinuities, so the
    /// wanted lines keep their magnitudes (saw and triangle at 1×).
    #[test]
    fn minblep_keeps_constant_slope_magnitudes() {
        let st = Settings::quick();
        let all = suite();
        for id in ["static-saw-5000", "static-tri-5000"] {
            let s = find(id, &all);
            let n = st.n48 + 2 * st.pad;
            let lines = |m: Method| measure(&render(m, s, n).expect("render"), s, st).lines;
            let e = line_error(
                &lines(Method::new(Algo::MinBlep, 1)),
                &lines(Method::new(Algo::BSpline4, 64)),
            );
            assert!(e < -60.0, "{id}: {e}");
        }
    }
}
