//! Parks–McClellan (Remez exchange) design of odd-length linear-phase FIR filters.
//!
//! A type I filter of length `N = 2M + 1` has the zero-phase response
//! `A(ω) = Σ_{k=0}^{M} a_k cos kω`, a degree-M polynomial in `x = cos ω`. The exchange
//! keeps M + 2 extremal frequencies, solves for the levelled error δ with the
//! barycentric form of the interpolating polynomial, moves the extremals to the peaks
//! of the weighted error on a dense grid and stops when the peaks are level. The
//! barycentric weights are computed in the log domain so that filters with several
//! hundred taps neither overflow nor underflow.

use bluebox_math::Det as _;
use std::f64::consts::PI;

/// One band of a piecewise-constant specification. Frequencies are fractions of the
/// sample rate (0–0.5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    /// Lower edge.
    pub lo: f64,
    /// Upper edge.
    pub hi: f64,
    /// Desired amplitude.
    pub gain: f64,
    /// Error weight.
    pub weight: f64,
}

/// Why a design failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemezError {
    /// The length must be odd and at least 3.
    BadLength,
    /// The exchange lost alternation (too few extremals on the grid).
    LostAlternation,
}

impl std::fmt::Display for RemezError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::BadLength => "filter length must be odd and at least 3",
            Self::LostAlternation => "Remez exchange lost alternation",
        })
    }
}

impl std::error::Error for RemezError {}

/// Grid points per extremal.
const DENSITY: usize = 16;
/// Exchange iterations before giving up on perfect levelling.
const MAX_ITER: usize = 250;

/// Designs an odd-length linear-phase FIR filter to the band specification.
///
/// # Errors
/// [`RemezError::BadLength`] for an even or too short length,
/// [`RemezError::LostAlternation`] if the grid cannot support the exchange.
pub fn remez(taps: usize, bands: &[Band]) -> Result<Vec<f64>, RemezError> {
    if taps < 3 || taps.is_multiple_of(2) {
        return Err(RemezError::BadLength);
    }
    let m = (taps - 1) / 2;
    let r = m + 1; // cosine coefficients; the alternation set has r + 1 points

    // Dense grid over the bands.
    let delf = 0.5 / (DENSITY * r) as f64;
    let mut freq = Vec::new();
    let mut want = Vec::new();
    let mut wt = Vec::new();
    for b in bands {
        let n = (((b.hi - b.lo) / delf).ceil() as usize).max(1);
        for i in 0..=n {
            freq.push(b.lo + (b.hi - b.lo) * i as f64 / n as f64);
            want.push(b.gain);
            wt.push(b.weight);
        }
    }
    let g = freq.len();
    if g < r + 1 {
        return Err(RemezError::LostAlternation);
    }
    let x: Vec<f64> = freq.iter().map(|f| (2.0 * PI * f).det_cos()).collect();

    let mut err = vec![0.0; g];
    let mut ext = initial_reference(bands, m, &freq, &want, &wt, &mut err, r + 1)
        .unwrap_or_else(|| (0..=r).map(|k| k * (g - 1) / r).collect());
    let mut interp = Interp::default();
    for _ in 0..MAX_ITER {
        interp.fit(&ext, &x, &want, &wt);
        for i in 0..g {
            err[i] = wt[i] * (want[i] - interp.eval(x[i]));
        }
        let Some(next) = extremals(&err, r + 1) else {
            return Err(RemezError::LostAlternation);
        };
        let (lo, hi) = next
            .iter()
            .map(|&i| err[i].abs())
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), e| {
                (lo.min(e), hi.max(e))
            });
        let done = next == ext || (hi - lo) <= 1e-9 * hi;
        ext = next;
        if done {
            break;
        }
    }
    interp.fit(&ext, &x, &want, &wt);

    // Sample A(ω) at ω_j = πj/M and invert the DCT-I to get the cosine coefficients.
    let samples: Vec<f64> = (0..=m)
        .map(|j| interp.eval((PI * j as f64 / m as f64).det_cos()))
        .collect();
    let mut a = vec![0.0; m + 1];
    for (k, ak) in a.iter_mut().enumerate() {
        let mut s = 0.0;
        for (j, &aj) in samples.iter().enumerate() {
            let c = (PI * (j * k % (2 * m)) as f64 / m as f64).det_cos();
            let half = if j == 0 || j == m { 0.5 } else { 1.0 };
            s += half * aj * c;
        }
        *ak = 2.0 * s / m as f64;
    }
    a[0] *= 0.5;
    a[m] *= 0.5;

    let mut h = vec![0.0; taps];
    h[m] = a[0];
    for k in 1..=m {
        h[m - k] = a[k] / 2.0;
        h[m + k] = a[k] / 2.0;
    }
    Ok(h)
}

/// A starting reference for the exchange: the alternating peaks of the weighted error of a
/// Kaiser-windowed design (the best of a few window shapes).
///
/// Starting from evenly spaced points, the first levelled error of a long filter (several
/// hundred taps) can be many orders of magnitude below the optimum and below the rounding
/// noise of the interpolant, so the alternation is lost and the exchange never settles. A
/// near-optimal windowed design starts it close to the optimum instead.
fn initial_reference(
    bands: &[Band],
    m: usize,
    freq: &[f64],
    want: &[f64],
    wt: &[f64],
    err: &mut [f64],
    count: usize,
) -> Option<Vec<usize>> {
    // Piecewise-constant ideal response over [0, π], each transition band split at its middle.
    let mut sorted: Vec<Band> = bands.to_vec();
    sorted.sort_by(|a, b| a.lo.total_cmp(&b.lo));
    let mut edges = Vec::with_capacity(sorted.len() + 1);
    edges.push(0.0);
    for w in sorted.windows(2) {
        edges.push(PI * (w[0].hi + w[1].lo));
    }
    edges.push(PI);
    // Cosine coefficients of the ideal response: A(ω) = Σ c_k cos kω.
    let ideal: Vec<f64> = (0..=m)
        .map(|k| {
            let s: f64 = sorted
                .iter()
                .zip(edges.windows(2))
                .map(|(b, e)| {
                    if k == 0 {
                        b.gain * (e[1] - e[0])
                    } else {
                        let kf = k as f64;
                        b.gain * ((kf * e[1]).det_sin() - (kf * e[0]).det_sin()) / kf
                    }
                })
                .sum();
            if k == 0 { s / PI } else { 2.0 * s / PI }
        })
        .collect();
    let mut best: Option<(f64, Vec<f64>)> = None;
    for beta in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0] {
        let i0b = bessel_i0(beta);
        let c: Vec<f64> = ideal
            .iter()
            .enumerate()
            .map(|(k, &a)| {
                let t = k as f64 / (m + 1) as f64;
                a * bessel_i0(beta * (1.0 - t * t).sqrt()) / i0b
            })
            .collect();
        let mut peak = 0.0f64;
        let e: Vec<f64> = freq
            .iter()
            .zip(want.iter().zip(wt))
            .map(|(&f, (&d, &w))| {
                let x = 2.0 * PI * f;
                let a: f64 = c
                    .iter()
                    .enumerate()
                    .map(|(k, &ck)| ck * (k as f64 * x).det_cos())
                    .sum();
                let v = w * (d - a);
                peak = peak.max(v.abs());
                v
            })
            .collect();
        if best.as_ref().is_none_or(|(p, _)| peak < *p) {
            best = Some((peak, e));
        }
    }
    let (_, e) = best?;
    err.copy_from_slice(&e);
    extremals(err, count)
}

/// The modified Bessel function of the first kind, order 0 (power series).
fn bessel_i0(x: f64) -> f64 {
    let q = 0.25 * x * x;
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..200 {
        term *= q / f64::from(k * k);
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

/// The levelled interpolant through the current extremals (barycentric form).
#[derive(Debug, Default)]
struct Interp {
    nodes: Vec<f64>,
    weights: Vec<f64>,
    values: Vec<f64>,
}

impl Interp {
    fn fit(&mut self, ext: &[usize], x: &[f64], want: &[f64], wt: &[f64]) {
        self.nodes = ext.iter().map(|&i| x[i]).collect();
        let n = self.nodes.len();
        // log|w_k| = −Σ_{j≠k} ln|x_k − x_j|, with the sign tracked separately.
        let mut logs = vec![0.0; n];
        let mut signs = vec![1.0; n];
        for k in 0..n {
            let xk = self.nodes[k];
            let mut l = 0.0;
            let mut s = 1.0;
            for (j, &xj) in self.nodes.iter().enumerate() {
                if j != k {
                    let d = xk - xj;
                    l -= d.abs().max(1e-300).det_ln();
                    if d < 0.0 {
                        s = -s;
                    }
                }
            }
            logs[k] = l;
            signs[k] = s;
        }
        let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        self.weights = logs
            .iter()
            .zip(&signs)
            .map(|(&l, &s)| s * (l - top).det_exp())
            .collect();
        let (mut num, mut den) = (0.0, 0.0);
        for (k, &i) in ext.iter().enumerate() {
            let sgn = if k % 2 == 0 { 1.0 } else { -1.0 };
            num += self.weights[k] * want[i];
            den += self.weights[k] * sgn / wt[i];
        }
        let delta = num / den;
        self.values = ext
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let sgn = if k % 2 == 0 { 1.0 } else { -1.0 };
                want[i] - sgn * delta / wt[i]
            })
            .collect();
    }

    fn eval(&self, x: f64) -> f64 {
        let (mut num, mut den) = (0.0, 0.0);
        for ((&xk, &wk), &yk) in self.nodes.iter().zip(&self.weights).zip(&self.values) {
            let d = x - xk;
            if d.abs() < 1e-13 {
                return yk;
            }
            let c = wk / d;
            num += c * yk;
            den += c;
        }
        num / den
    }
}

/// Picks `want` alternating extremals of the error curve: all local peaks, merged so
/// that signs alternate (keeping the larger of a same-sign pair), then trimmed from
/// the ends (dropping the smaller end) to the required count.
fn extremals(err: &[f64], want: usize) -> Option<Vec<usize>> {
    let g = err.len();
    let mut cand: Vec<usize> = Vec::with_capacity(want * 2);
    for i in 0..g {
        let e = err[i];
        let first = i == 0;
        let last = i + 1 == g;
        let peak = if e > 0.0 {
            (first || e >= err[i - 1]) && (last || e > err[i + 1])
        } else if e < 0.0 {
            (first || e <= err[i - 1]) && (last || e < err[i + 1])
        } else {
            false
        };
        if peak {
            cand.push(i);
        }
    }
    let mut alt: Vec<usize> = Vec::with_capacity(cand.len());
    for i in cand {
        match alt.last() {
            Some(&j) if (err[j] > 0.0) == (err[i] > 0.0) => {
                if err[i].abs() > err[j].abs() {
                    *alt.last_mut().expect("invariant: non-empty") = i;
                }
            }
            _ => alt.push(i),
        }
    }
    // Too few peaks (typically on the first iterations): split the widest gaps so the
    // exchange can continue; the next iterations restore true alternation.
    while alt.len() < want {
        let mut bounds = Vec::with_capacity(alt.len() + 2);
        bounds.push(0);
        bounds.extend_from_slice(&alt);
        bounds.push(g - 1);
        let (at, gap) = bounds
            .windows(2)
            .enumerate()
            .map(|(k, w)| (k, w[1] - w[0]))
            .max_by_key(|&(_, gap)| gap)
            .expect("invariant: at least one window");
        if gap < 2 {
            return None;
        }
        let mid = bounds[at] + gap / 2;
        if !alt.contains(&mid) {
            alt.insert(at, mid);
        }
    }
    let (mut lo, mut hi) = (0, alt.len());
    while hi - lo > want {
        if err[alt[lo]].abs() < err[alt[hi - 1]].abs() {
            lo += 1;
        } else {
            hi -= 1;
        }
    }
    Some(alt[lo..hi].to_vec())
}

/// Zero-phase amplitude response of a symmetric odd-length filter at `f` (fraction of
/// the sample rate).
#[must_use]
pub fn amplitude(h: &[f64], f: f64) -> f64 {
    let m = (h.len() - 1) / 2;
    let w = 2.0 * PI * f;
    h[m] + (1..=m)
        .map(|k| 2.0 * h[m + k] * (w * k as f64).det_cos())
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_lowpass_is_equiripple() {
        let bands = [
            Band {
                lo: 0.0,
                hi: 0.1,
                gain: 1.0,
                weight: 1.0,
            },
            Band {
                lo: 0.2,
                hi: 0.5,
                gain: 0.0,
                weight: 1.0,
            },
        ];
        let h = remez(31, &bands).expect("design");
        let pass = (0..=100)
            .map(|i| (amplitude(&h, 0.1 * f64::from(i) / 100.0) - 1.0).abs())
            .fold(0.0, f64::max);
        let stop = (0..=300)
            .map(|i| amplitude(&h, 0.2 + 0.3 * f64::from(i) / 300.0).abs())
            .fold(0.0, f64::max);
        assert!((pass - stop).abs() < 0.05 * pass, "{pass} vs {stop}");
        assert!(stop < 2e-3, "{stop}");
        // Symmetry.
        for k in 0..15 {
            assert!((h[k] - h[30 - k]).abs() < 1e-15);
        }
    }

    #[test]
    fn rejects_even_length() {
        assert_eq!(remez(30, &[]), Err(RemezError::BadLength));
    }
}
