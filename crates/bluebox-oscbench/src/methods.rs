//! The methods under test and their rendering to 48 kHz.
//!
//! Every competitor renders the trivial waveform and its events ([`crate::engine`]) at
//! `os × 48 kHz`, applies its correction, and is decimated by the half-band cascade
//! ([`crate::decimate`]); at `os = 1` it is used as is. Naive oversampling is
//! [`Algo::Naive`] at `os > 1`.

use std::sync::OnceLock;

use crate::FS48;
use crate::decimate::Cascade;
use crate::engine::{RateHold, Trivial, trivial};
use crate::kernels::{BSpline, Blit, Kernel, MinBlep, apply};
use crate::scenario::{Scenario, Wave};

/// Algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Algo {
    /// Trivial sampling (naive; with `os > 1`, naive oversampling).
    Naive,
    /// 2-point polyBLEP + polyBLAMP.
    PolyBlep,
    /// 4-point B-spline polyBLEP + polyBLAMP.
    BSpline4,
    /// minBLEP + minBLAMP.
    MinBlep,
    /// BLIT-SWS, leaky-integrated (saw and pulse; no triangle).
    BlitSws,
    /// The Bluebox analog converter (and TZFM add-on).
    Bluebox,
}

/// An algorithm at an internal rate of `os × 48 kHz`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Method {
    /// Algorithm.
    pub algo: Algo,
    /// Oversampling factor (power of two).
    pub os: usize,
    /// Intra-sample reconstruction of the phase increment (competitors only; Bluebox
    /// always interpolates linearly).
    pub hold: RateHold,
}

impl Method {
    /// A method with the classic held increment.
    #[must_use]
    pub const fn new(algo: Algo, os: usize) -> Self {
        Self {
            algo,
            os,
            hold: RateHold::Held,
        }
    }

    /// The same method with the increment interpolated linearly within each sample.
    #[must_use]
    pub const fn linear_rate(self) -> Self {
        Self {
            hold: RateHold::Linear,
            ..self
        }
    }

    /// Display name.
    #[must_use]
    pub fn name(&self) -> String {
        let base = match self.algo {
            Algo::Naive if self.os > 1 => return format!("naive OS{}x", self.os),
            Algo::Naive => "naive",
            Algo::PolyBlep => "polyBLEP2",
            Algo::BSpline4 => "B-spline4",
            Algo::MinBlep => "minBLEP",
            Algo::BlitSws => "BLIT-SWS",
            Algo::Bluebox => "Bluebox",
        };
        let lin = if self.hold == RateHold::Linear && self.algo != Algo::Bluebox {
            "+lin"
        } else {
            ""
        };
        format!("{base}{lin} {}x", self.os)
    }

    /// Whether the method can render `s` (BLIT-SWS has no triangle here).
    #[must_use]
    pub fn supports(&self, s: &Scenario) -> bool {
        !(self.algo == Algo::BlitSws && s.wave == Wave::Tri)
    }
}

/// The compared methods (Bluebox at its realtime default 2× and at 8×). The `+lin`
/// variants give minBLEP and the B-spline polyBLEP the linearly interpolated increment
/// (quadratic phase, events at the exact roots) that Bluebox's TZFM core uses, to separate
/// the contribution of the trajectory from that of the kernel.
#[must_use]
pub fn lineup() -> Vec<Method> {
    vec![
        Method::new(Algo::Naive, 1),
        Method::new(Algo::PolyBlep, 1),
        Method::new(Algo::BSpline4, 1),
        Method::new(Algo::MinBlep, 1),
        Method::new(Algo::BlitSws, 1),
        Method::new(Algo::PolyBlep, 2),
        Method::new(Algo::BSpline4, 2),
        Method::new(Algo::MinBlep, 2),
        Method::new(Algo::BlitSws, 2),
        Method::new(Algo::Naive, 2),
        Method::new(Algo::Naive, 4),
        Method::new(Algo::Naive, 8),
        Method::new(Algo::MinBlep, 1).linear_rate(),
        Method::new(Algo::MinBlep, 2).linear_rate(),
        Method::new(Algo::BSpline4, 2).linear_rate(),
        Method::new(Algo::Bluebox, 2),
        Method::new(Algo::Bluebox, 8),
    ]
}

/// Oversampling factor of the reference renders.
pub const REFERENCE_OS: usize = 64;

/// The reference for competitor methods: the ideal waveform by the 4-point B-spline
/// polyBLEP at 64× with the linearly interpolated increment (phase error ∝ `(f_m/f_s)²`, below
/// −75 dB on the line magnitudes there).
#[must_use]
pub const fn ideal_reference() -> Method {
    Method::new(Algo::BSpline4, REFERENCE_OS).linear_rate()
}

struct Kernels {
    b2: BSpline,
    b4: BSpline,
    min: MinBlep,
    blit: Blit,
}

fn kernels() -> &'static Kernels {
    static K: OnceLock<Kernels> = OnceLock::new();
    K.get_or_init(|| Kernels {
        b2: BSpline::new(2),
        b4: BSpline::new(4),
        min: MinBlep::new(),
        blit: Blit::new(),
    })
}

/// BLIT-SWS: the waveform's derivative per sample — its continuous increments plus one
/// band-limited impulse per jump (normalised to the jump height, placed at the centre of
/// the sample interval it integrates over) — through a leaky integrator with its pole at
/// 4 Hz. Slope jumps (triangle corners) are not band-limited by this form.
#[must_use]
pub fn blit_sws(tr: &Trivial, fs: f64) -> Vec<f64> {
    let k = &kernels().blit;
    let n = tr.y.len();
    let mut d = vec![0.0; n];
    for m in 1..n {
        d[m] = tr.y[m] - tr.y[m - 1];
    }
    let reach = Blit::ZEROS as f64;
    let mut w = Vec::with_capacity(2 * Blit::ZEROS + 2);
    for e in &tr.events {
        // The jump's own trivial increment is replaced by its band-limited impulse.
        let own = e.t.ceil() as usize;
        if own < n {
            d[own] -= e.dv;
        }
        let lo = (e.t + 0.5 - reach).ceil().max(1.0) as usize;
        let hi = (e.t + 0.5 + reach).floor().min((n - 1) as f64);
        if hi < lo as f64 {
            continue;
        }
        w.clear();
        w.extend((lo..=hi as usize).map(|m| k.at(m as f64 - 0.5 - e.t)));
        let s: f64 = w.iter().sum();
        for (m, v) in (lo..).zip(&w) {
            d[m] += e.dv * v / s;
        }
    }
    let leak = 1.0 - std::f64::consts::TAU * 4.0 / fs;
    let mut y = vec![0.0; n];
    if n > 0 {
        y[0] = tr.y[0];
    }
    for m in 1..n {
        y[m] = leak.mul_add(y[m - 1], d[m]);
    }
    y
}

/// Renders `n48` samples of `s` at 48 kHz with method `m` (`None` if unsupported).
#[must_use]
pub fn render(m: Method, s: &Scenario, n48: usize) -> Option<Vec<f64>> {
    if !m.supports(s) {
        return None;
    }
    let fs = FS48 * m.os as f64;
    let n = n48 * m.os;
    let x = match m.algo {
        Algo::Bluebox => crate::bluebox::render(s, m.os, n),
        Algo::BlitSws => blit_sws(&trivial(s, fs, n, m.hold), fs),
        algo => {
            let mut tr = trivial(s, fs, n, m.hold);
            let k: Option<&dyn Kernel> = match algo {
                Algo::PolyBlep => Some(&kernels().b2),
                Algo::BSpline4 => Some(&kernels().b4),
                Algo::MinBlep => Some(&kernels().min),
                _ => None,
            };
            if let Some(k) = k {
                apply(&mut tr.y, &tr.events, k);
            }
            tr.y
        }
    };
    Some(Cascade::new(m.os).process(&x))
}
