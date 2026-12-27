//! Closed-form Fourier series of every shape.
//!
//! Every shape is written as
//!
//! ```text
//! f(p) = dc + Σₖ (aₖ·cos 2πkp + bₖ·sin 2πkp),   k = 1, 2, …
//! ```
//!
//! and the coefficients come from exact formulas, never from sampling the waveform:
//!
//! - sine: b₁ = 1;
//! - triangle: bₖ = 8(−1)^((k−1)/2) / (π²k²) for odd k;
//! - saw: bₖ = 2(−1)^(k+1) / (πk);
//! - pulse of width w: dc = 2w − 1, aₖ = 2 sin(2πkw) / (πk), bₖ = 4 sin²(πkw) / (πk);
//! - the classic family's linear crossfades crossfade these coefficients;
//! - harmonic family: its own partials, 1/k (the fading partial scaled by its fraction),
//!   divided by the same peak constant the naive reference uses;
//! - sync, sin(2πrp) on one cycle: with s = sin 2πr and c = 1 − cos 2πr,
//!   dc = c / (2πr), aₖ = c/(2π)·(1/(r+k) + 1/(r−k)), bₖ = s/(2π)·(1/(r−k) − 1/(r+k)),
//!   with the removable singularity at r = k taken as its limit (aₖ → 0, the sinc → 1);
//! - fold: the folded sine is ±(d·sin x − 2i) between the points where d·sin x crosses an
//!   odd integer, so each coefficient is a finite sum of elementary integrals over those
//!   pieces (no Bessel series, no quadrature).
//!
//! Each is evaluated to [`MAX_HARMONIC`] and checked against numerical integration of the
//! naive waveform in the tests.

use bluebox_math::Det as _;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::{Family, MAX_FOLD_DRIVE, MAX_SYNC_RATIO, MIN_PULSE_WIDTH, Shape, harmonic_partials};

/// Highest harmonic stored for any shape. With the default band limit every harmonic below
/// 20 kHz is present for fundamentals down to 5.6 Hz (48 kHz sampling).
pub const MAX_HARMONIC: usize = 4096;

/// SIMD lanes of the evaluation kernel; stored coefficient arrays are padded to a multiple.
pub(crate) const LANES: usize = 16;

/// Coefficients at or below this magnitude count as zero when deciding a spectrum's
/// symmetry and trimming its tail. Dropping them changes no output by more than
/// `MAX_HARMONIC · 1e-17`.
const NEGLIGIBLE: f64 = 1e-17;

/// sin(2πx), reduced to a quarter cycle first so that whole and half-integer arguments
/// give exact zeros.
fn sin_tau(x: f64) -> f64 {
    let r = x - x.round(); // −½..=½
    let q = if r > 0.25 {
        0.5 - r
    } else if r < -0.25 {
        -0.5 - r
    } else {
        r
    };
    (TAU * q).det_sin()
}

/// sin(πx), reduced in half-cycles first.
fn sin_pi(x: f64) -> f64 {
    sin_tau(0.5 * x)
}

/// Dense coefficients, index = harmonic number (index 0 unused).
struct Dense {
    dc: f64,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Dense {
    fn zero() -> Self {
        Self {
            dc: 0.0,
            cos: vec![0.0; MAX_HARMONIC + 1],
            sin: vec![0.0; MAX_HARMONIC + 1],
        }
    }

    fn from_fn(dc: f64, mut f: impl FnMut(f64) -> (f64, f64)) -> Self {
        let mut d = Self::zero();
        d.dc = dc;
        for k in 1..=MAX_HARMONIC {
            let (a, b) = f(k as f64);
            d.cos[k] = a;
            d.sin[k] = b;
        }
        d
    }

    /// `(1 − t)·self + t·other`, the series of the crossfaded waveform.
    fn lerp(mut self, other: &Self, t: f64) -> Self {
        let mix = |x: f64, y: f64| t.mul_add(y - x, x);
        self.dc = mix(self.dc, other.dc);
        for (x, &y) in self.cos.iter_mut().zip(&other.cos) {
            *x = mix(*x, y);
        }
        for (x, &y) in self.sin.iter_mut().zip(&other.sin) {
            *x = mix(*x, y);
        }
        self
    }
}

fn sine() -> Dense {
    let mut d = Dense::zero();
    d.sin[1] = 1.0;
    d
}

fn triangle() -> Dense {
    Dense::from_fn(0.0, |k| {
        // Truncation is exact: k is a small whole number.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let b = match k as usize % 4 {
            1 => 8.0 / (PI * PI * k * k),
            3 => -8.0 / (PI * PI * k * k),
            _ => 0.0,
        };
        (0.0, b)
    })
}

fn saw() -> Dense {
    Dense::from_fn(0.0, |k| {
        let sign = if k % 2.0 > 0.5 { 1.0 } else { -1.0 };
        (0.0, sign * 2.0 / (PI * k))
    })
}

fn pulse(w: f64) -> Dense {
    Dense::from_fn(2.0f64.mul_add(w, -1.0), |k| {
        let s = sin_pi(k * w);
        (2.0 * sin_tau(k * w) / (PI * k), 4.0 * s * s / (PI * k))
    })
}

fn classic(morph: f64) -> Dense {
    let s = morph * 4.0;
    if s < 1.0 {
        sine().lerp(&triangle(), s)
    } else if s < 2.0 {
        triangle().lerp(&saw(), s - 1.0)
    } else if s < 3.0 {
        saw().lerp(&pulse(0.5), s - 2.0)
    } else {
        pulse((s - 3.0).mul_add(MIN_PULSE_WIDTH - 0.5, 0.5))
    }
}

fn harmonic(morph: f64) -> Dense {
    let (whole, frac, peak) = harmonic_partials(morph);
    let mut d = Dense::zero();
    for (k, s) in d.sin.iter_mut().enumerate().take(whole + 1).skip(1) {
        *s = 1.0 / (k as f64 * peak);
    }
    if frac > 0.0 && whole < d.sin.len() - 1 {
        d.sin[whole + 1] = frac / ((whole + 1) as f64 * peak);
    }
    d
}

fn sync(morph: f64) -> Dense {
    let r = morph.mul_add(MAX_SYNC_RATIO - 1.0, 1.0);
    // Reduced so that both stay accurate when r is near an integer.
    let s = sin_tau(r);
    let h = sin_pi(r);
    let c = 2.0 * h * h; // 1 − cos 2πr
    Dense::from_fn(c / (TAU * r), |k| {
        let (plus, minus) = (r + k, r - k);
        if minus == 0.0 {
            // r = k exactly: c = s = 0 and the r − k terms tend to 0 (cosine) and 1 (sine).
            (c / (TAU * plus), 1.0 - s / (TAU * plus))
        } else {
            (
                c / TAU * (1.0 / plus + 1.0 / minus),
                s / TAU * (1.0 / minus - 1.0 / plus),
            )
        }
    })
}

/// ∫ₐᵇ sin x · sin nx dx.
fn int_sin_sin(n: f64, a: f64, b: f64) -> f64 {
    if n < 1.5 {
        let g = |x: f64| 0.5 * x - 0.25 * (2.0 * x).det_sin();
        g(b) - g(a)
    } else {
        let g = |x: f64| {
            0.5 * (((n - 1.0) * x).det_sin() / (n - 1.0) - ((n + 1.0) * x).det_sin() / (n + 1.0))
        };
        g(b) - g(a)
    }
}

/// ∫ₐᵇ sin nx dx.
fn int_sin(n: f64, a: f64, b: f64) -> f64 {
    ((n * a).det_cos() - (n * b).det_cos()) / n
}

fn fold(morph: f64) -> Dense {
    let d = morph.mul_add(MAX_FOLD_DRIVE - 1.0, 1.0);
    // On x ∈ [0, π/2] the input d·sin x rises from 0 to d and crosses the folds at the odd
    // integers. Piece i spans d·sin x ∈ [2i − 1, 2i + 1] where the folder gives
    // (−1)^i (d·sin x − 2i).
    let mut edges = vec![0.0];
    let mut odd = 1.0;
    while odd < d {
        edges.push((odd / d).det_asin());
        odd += 2.0;
    }
    edges.push(FRAC_PI_2);
    // The folded sine is odd and symmetric about x = π/2, so only odd sine harmonics
    // remain and bₙ = (4/π) ∫₀^{π/2} f(x) sin nx dx.
    let mut out = Dense::zero();
    for n in (1..=MAX_HARMONIC).step_by(2) {
        let nf = n as f64;
        let mut sum = 0.0;
        let mut sign = 1.0_f64;
        for (i, w) in edges.windows(2).enumerate() {
            let piece = d.mul_add(
                int_sin_sin(nf, w[0], w[1]),
                -2.0 * i as f64 * int_sin(nf, w[0], w[1]),
            );
            sum = sign.mul_add(piece, sum);
            sign = -sign;
        }
        out.sin[n] = 4.0 / PI * sum;
    }
    out
}

fn dense(shape: Shape) -> Dense {
    let m = shape.morph.clamp(0.0, 1.0);
    match shape.family {
        Family::Classic => classic(m),
        Family::Harmonic => harmonic(m),
        Family::Sync => sync(m),
        Family::Fold => fold(m),
    }
}

/// The Fourier series of one shape, stored compactly for fast band-limited evaluation.
///
/// Odd-symmetric shapes keep only sine coefficients, half-wave-symmetric ones only odd
/// harmonics, and trailing zero coefficients are dropped, so the evaluation loop does no
/// work for terms that are identically zero.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    pub(crate) dc: f64,
    /// 1: entry m is harmonic m + 1; 2: entry m is harmonic 2m + 1 (odd harmonics only).
    pub(crate) stride: usize,
    /// Sine coefficients by entry, zero-padded to a multiple of [`LANES`].
    pub(crate) sin: Vec<f64>,
    /// Cosine coefficients by entry, same length as `sin`; empty for a sine series.
    pub(crate) cos: Vec<f64>,
    /// Entries before the zero padding.
    pub(crate) terms: usize,
}

impl Spectrum {
    /// The exact series of `shape` up to [`MAX_HARMONIC`].
    #[must_use]
    pub fn new(shape: Shape) -> Self {
        Self::from_dense(&dense(shape))
    }

    /// The exact series of a cycle of samples joined by straight lines, as a wavetable
    /// oscillator with linear interpolation plays it: harmonic `k` of the samples' own
    /// (periodic) spectrum times `sinc²(k / samples)`.
    ///
    /// # Panics
    /// If `samples` is empty.
    #[must_use]
    pub fn from_samples(samples: &[f64]) -> Self {
        let n = samples.len();
        assert!(n > 0, "a cycle has samples");
        let turn: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let x = i as f64 / n as f64;
                (sin_tau(x + 0.25), sin_tau(x))
            })
            .collect();
        // 1/n Σ x·cos and 1/n Σ x·sin at each harmonic below n.
        let base: Vec<(f64, f64)> = (0..n)
            .map(|k| {
                let (mut c, mut s) = (0.0, 0.0);
                for (i, &x) in samples.iter().enumerate() {
                    let (cos, sin) = turn[k * i % n];
                    c += x * cos;
                    s += x * sin;
                }
                (c / n as f64, s / n as f64)
            })
            .collect();
        Self::from_dense(&Dense::from_fn(base[0].0, |k| {
            // Truncation is exact: k is a small whole number.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let (c, s) = base[k as usize % n];
            let x = k / n as f64;
            let sinc = sin_pi(x) / (PI * x);
            let gain = 2.0 * sinc * sinc;
            (gain * c, gain * s)
        }))
    }

    fn from_dense(d: &Dense) -> Self {
        let has_cos = d.cos.iter().any(|c| c.abs() > NEGLIGIBLE);
        let odd_only = (2..=MAX_HARMONIC)
            .step_by(2)
            .all(|k| d.sin[k].abs() <= NEGLIGIBLE && d.cos[k].abs() <= NEGLIGIBLE);
        let stride = if odd_only { 2 } else { 1 };
        let pick =
            |v: &[f64]| -> Vec<f64> { (1..=MAX_HARMONIC).step_by(stride).map(|k| v[k]).collect() };
        let mut sin = pick(&d.sin);
        let mut cos = if has_cos { pick(&d.cos) } else { Vec::new() };
        let mut len = sin.len();
        while len > 0
            && sin[len - 1].abs() <= NEGLIGIBLE
            && cos.get(len - 1).is_none_or(|c| c.abs() <= NEGLIGIBLE)
        {
            len -= 1;
        }
        let padded = len.div_ceil(LANES) * LANES;
        for v in [&mut sin, &mut cos] {
            if !v.is_empty() {
                v.truncate(len);
                v.resize(padded, 0.0);
            }
        }
        Self {
            dc: d.dc,
            stride,
            sin,
            cos,
            terms: len,
        }
    }

    /// The constant term.
    #[must_use]
    pub fn dc(&self) -> f64 {
        self.dc
    }

    /// `(aₖ, bₖ)`, the cosine and sine coefficients of harmonic `k` (`k ≥ 1`); zero for
    /// harmonics above [`MAX_HARMONIC`].
    #[must_use]
    pub fn harmonic(&self, k: usize) -> (f64, f64) {
        if k == 0 || (self.stride == 2 && k.is_multiple_of(2)) {
            return (0.0, 0.0);
        }
        let m = (k - 1) / self.stride;
        (
            self.cos.get(m).copied().unwrap_or(0.0),
            self.sin.get(m).copied().unwrap_or(0.0),
        )
    }

    /// Bytes of coefficient storage.
    #[must_use]
    pub fn memory(&self) -> usize {
        (self.sin.len() + self.cos.len()) * size_of::<f64>()
    }

    /// Highest harmonic with a nonzero coefficient (0 for a constant).
    #[must_use]
    pub fn top_harmonic(&self) -> usize {
        (0..self.sin.len())
            .rev()
            .find(|&m| self.sin[m] != 0.0 || self.cos.get(m).is_some_and(|&c| c != 0.0))
            .map_or(0, |m| 1 + m * self.stride)
    }
}
