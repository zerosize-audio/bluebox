//! Band-limited evaluation: the shape's Fourier series summed at one phase, each harmonic
//! weighted by a smooth function of its frequency.
//!
//! # Weights
//!
//! Harmonic k of a fundamental `inc` cycles/sample sits at `k·|inc|`. Its weight is
//!
//! ```text
//! g(k) = T((k·|inc| − pass) / (stop − pass)) · T((k − ⅞K) / (K − ⅞K)),
//! T(u) = 1 − smootherstep(clamp(u, 0, 1)) = 1 − u³(10 − 15u + 6u²)
//! ```
//!
//! with `K` = [`BandLimit::max_harmonic`]. The first factor fades harmonics out between
//! `pass` and `stop` (default 18 and 20 kHz at 48 kHz: everything at or above `stop` is
//! removed, so nothing can fold back below Nyquist). The second only matters below the
//! lowest fully band-limited pitch (`stop / (⅞K)`, 5.6 Hz by default) and keeps the
//! harmonic count bounded as `inc → 0`. `T` is C² and exactly 1 or 0 outside its ramp, so
//! every harmonic's amplitude is a twice continuously differentiable function of `inc`:
//! pitch sweeps and FM move harmonics in and out without steps, clicks or zipper noise.
//! Only `|inc|` enters, so negative increments (through-zero FM) band-limit identically.
//!
//! # Kernel
//!
//! Consecutive harmonics are held in blocks of L SIMD lanes (up to 16 for sine series and 8
//! when there are cosine terms too; fewer for short sums, whose cost is mostly setup).
//! Lane j of block m is harmonic `k = 1 + s(Lm + j)` (`s` = 2 for odd-harmonic shapes),
//! so along m each lane's `sin kθ` (and `cos kθ`) obeys the two-term
//! recurrence `yₘ₊₁ = 2cos φ·yₘ − yₘ₋₁` with the same φ = sLθ for every lane. Where
//! `|sin φ| ≥ 1/8` it runs as is, one fused multiply-add per harmonic and track (sign
//! rotation avoids any negation); its error after m steps is below about `24·m·ε`.
//! Closer to φ = 0 or π, where that form would lose up to `1/sin φ`, Reinsch's form takes
//! over (`y += d; d −= 4sin²(φ/2)·y`, or the same on `(−1)^m yₘ` with `4cos²(φ/2)`),
//! which stays accurate to `O(m·ε)` there at two operations per step. The initial lanes
//! come from a single `sin_cos` by complex doubling. Harmonics with weight exactly 1 are
//! summed straight from the stored coefficients; the few in the fade are first weighted
//! into a small stack buffer, so the recurrence loop is the same branch-free code for both.

// The lane loops index several fixed-size arrays in lockstep, the numeric kernel uses the
// short names of its formulas, and the per-block helpers must be inlined into their
// loops (left to itself LLVM calls them, sending the recurrence state through memory).
#![allow(
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::inline_always
)]

use std::f64::consts::TAU;

use crate::simd::F2;
use crate::spectrum::{LANES as L, MAX_HARMONIC, Spectrum};

/// Where the band limit sits, in cycles per sample (multiply by the sample rate for Hz).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandLimit {
    /// Harmonics at or below this frequency keep their full amplitude.
    pub pass: f64,
    /// Harmonics at or above this frequency are removed. Must exceed `pass` and stay below
    /// 0.5 (Nyquist) for alias-free output.
    pub stop: f64,
    /// Upper bound on the harmonic number (1 to [`MAX_HARMONIC`]); it bounds the cost at
    /// very low pitch. Harmonics above ⅞ of it are faded out smoothly.
    pub max_harmonic: usize,
}

impl BandLimit {
    /// 18 kHz → 20 kHz at 48 kHz sampling, all [`MAX_HARMONIC`] harmonics.
    pub const DEFAULT: Self = Self {
        pass: 18_000.0 / 48_000.0,
        stop: 20_000.0 / 48_000.0,
        max_harmonic: MAX_HARMONIC,
    };

    /// The weight of harmonic `k` at fundamental `inc` cycles/sample.
    #[must_use]
    pub fn gain(&self, k: usize, inc: f64) -> f64 {
        let k = k as f64;
        let max = self.max_harmonic.clamp(1, MAX_HARMONIC) as f64;
        let cap_lo = CAP_START * max;
        taper((k * inc.abs() - self.pass) / (self.stop - self.pass))
            * taper((k - cap_lo) / (max - cap_lo))
    }
}

impl Default for BandLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Fraction of `max_harmonic` where its fade-out starts.
const CAP_START: f64 = 7.0 / 8.0;

/// `1 − smootherstep(u)`: 1 for `u ≤ 0`, 0 for `u ≥ 1`, C² in between.
#[inline]
fn taper(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    let s = u * u * u * u.mul_add(u.mul_add(6.0, -15.0), 10.0);
    1.0 - s
}

/// Number of entries (`0..=len`) for a real-valued bound, NaN-safe.
#[inline]
fn entries(x: f64, len: usize) -> usize {
    if x >= len as f64 {
        len
    } else if x > 0.0 {
        // In range: 0 < x < len.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = x as usize;
        n
    } else {
        0
    }
}

#[inline]
fn cmul(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    (ar.mul_add(br, -(ai * bi)), ar.mul_add(bi, ai * br))
}

/// `a·b` for complex vectors `a` and splatted scalars `b`.
#[inline]
fn vcmul(ar: F2, ai: F2, br: F2, bi: F2) -> (F2, F2) {
    (ar.mul(br).fms(ai, bi), ar.mul(bi).fma(ai, br))
}

/// Recurrence forms (const parameter of the loops).
///
/// `CHEB`: `yₘ₊₁ = 2cos φ·yₘ − yₘ₋₁`, one fused multiply-add per step. A rounding error
/// made at one step reappears scaled by `sin(nφ)/sin φ` n steps later, so this form is
/// used only for `|sin φ| ≥` [`CHEB_MIN_SIN`], where the error stays below
/// `≈ 3ε·m/CHEB_MIN_SIN` after m steps.
const CHEB: u8 = 0;
/// Reinsch's form for cos φ > 0: `y += d; d −= 4sin²(φ/2)·y`. Accurate as φ → 0.
const LOW: u8 = 1;
/// Reinsch's form on `(−1)^m yₘ` (angle π − φ) for cos φ < 0. Accurate as φ → π.
const HIGH: u8 = 2;

/// Smallest `|sin φ|` handled by the [`CHEB`] form.
const CHEB_MIN_SIN: f64 = 0.125;

/// One recurrence for a vector of lanes. [`CHEB`]: `p` and `q` hold consecutive terms,
/// sign-rotated (see [`cheb_block`]); [`LOW`]/[`HIGH`]: `q` = yₘ, `p` = yₘ₊₁ − yₘ.
#[derive(Clone, Copy)]
struct Track<const V: usize> {
    p: [F2; V],
    q: [F2; V],
}

impl<const V: usize> Track<V> {
    /// Back to the canonical [`CHEB`] layout (`q` = yₘ, `p` = −yₘ₋₁) after `r % 4`
    /// sign-rotated steps.
    #[inline(always)]
    fn cheb_normalize(&mut self, r: usize) {
        let neg = |x: F2| F2::splat(0.0).sub(x);
        for v in 0..V {
            let (p, q) = (self.p[v], self.q[v]);
            (self.q[v], self.p[v]) = match r % 4 {
                1 => (p, neg(q)),
                2 => (neg(q), neg(p)),
                3 => (neg(p), q),
                _ => (q, p),
            };
        }
    }
}

/// Recurrence state for blocks of `2V` harmonics: lane j of block m is harmonic
/// `k = 1 + stride·(2V·m + j)`; along m each lane steps by φ = stride·2V·θ.
struct State<const V: usize> {
    /// Tracks sin kθ.
    sin: Track<V>,
    /// Tracks cos kθ.
    cos: Track<V>,
    /// [`CHEB`]: 2cos φ; [`LOW`]: 4 sin²(φ/2); [`HIGH`]: 4 cos²(φ/2).
    lam: F2,
    /// [`HIGH`]: the block sign `(−1)^m` that undoes the mirroring.
    sgn: F2,
    mode: u8,
}

impl<const V: usize> State<V> {
    /// State at block 0 for angle θ = 2π·`phase` (`phase` in `0..1`).
    ///
    /// The lanes' `e^{ikθ}` come from one `sin_cos` by complex doubling (depth log₂ V,
    /// error a few ulp); `e^{iφ/2}` falls out of the same doubling. Reinsch's first
    /// differences are formed without cancellation:
    /// `sin(a + φ) − sin a = 2 sin(φ/2) cos(a + φ/2)` and so on.
    #[inline]
    fn new(phase: f64, stride: usize) -> Self {
        let (si, co) = (TAU * phase).sin_cos();
        let zs = if stride == 1 {
            (co, si)
        } else {
            cmul(co, si, co, si)
        };
        let z1 = cmul(co, si, zs.0, zs.1);
        let mut re = [F2::splat(0.0); V];
        let mut im = [F2::splat(0.0); V];
        re[0] = F2::new(co, z1.0);
        im[0] = F2::new(si, z1.1);
        // Doubling: vectors [n, 2n) = vectors [0, n) · zs^{2n}.
        let mut half = zs;
        let mut p = cmul(zs.0, zs.1, zs.0, zs.1);
        let mut n = 1;
        while n < V {
            let (pr, pi) = (F2::splat(p.0), F2::splat(p.1));
            for v in 0..n {
                (re[n + v], im[n + v]) = vcmul(re[v], im[v], pr, pi);
            }
            n *= 2;
            half = p;
            p = cmul(p.0, p.1, p.0, p.1);
        }
        // half = e^{iφ/2}.
        let (ch, sh) = half;
        let (cos_phi, sin_phi) = ((ch - sh) * (ch + sh), 2.0 * ch * sh);
        let zero = [F2::splat(0.0); V];
        let mut st = Self {
            sin: Track { p: zero, q: im },
            cos: Track { p: zero, q: re },
            lam: F2::splat(0.0),
            sgn: F2::splat(1.0),
            mode: CHEB,
        };
        if sin_phi.abs() >= CHEB_MIN_SIN {
            // p = −y₋₁: −sin(kθ − φ) and −cos(kθ − φ).
            let (c, s) = (F2::splat(cos_phi), F2::splat(sin_phi));
            for v in 0..V {
                st.sin.p[v] = re[v].mul(s).fms(im[v], c);
                st.cos.p[v] = F2::splat(0.0).fms(re[v], c).fms(im[v], s);
            }
            st.lam = F2::splat(2.0 * cos_phi);
        } else {
            let (hr, hi) = (F2::splat(ch), F2::splat(sh));
            let high = cos_phi < 0.0;
            let g = F2::splat(if high { -2.0 * ch } else { 2.0 * sh });
            for v in 0..V {
                let (ur, ui) = vcmul(re[v], im[v], hr, hi);
                if high {
                    // −2cos(φ/2)·sin(a + φ/2), −2cos(φ/2)·cos(a + φ/2)
                    st.sin.p[v] = g.mul(ui);
                    st.cos.p[v] = g.mul(ur);
                } else {
                    // 2sin(φ/2)·cos(a + φ/2), −2sin(φ/2)·sin(a + φ/2)
                    st.sin.p[v] = g.mul(ur);
                    st.cos.p[v] = F2::splat(0.0).fms(g, ui);
                }
            }
            let h = if high { ch } else { sh };
            st.lam = F2::splat(4.0 * h * h);
            st.mode = if high { HIGH } else { LOW };
        }
        st
    }
}

/// Per-harmonic weight parameters: weight = T(k·kp − p0)·T(k·kc − c0).
struct Taper {
    kp: f64,
    p0: f64,
    kc: f64,
    c0: f64,
}

/// Vector [`taper`] of `k·scale − offset`: `1 + u³(−10 + u(15 − 6u))`, u clamped to 0..1.
#[inline(always)]
fn taper2(k: F2, scale: F2, neg_offset: F2) -> F2 {
    let one = F2::splat(1.0);
    let u = neg_offset.fma(k, scale).clamp(F2::splat(0.0), one);
    let p = F2::splat(15.0).fms(u, F2::splat(6.0));
    let p = F2::splat(-10.0).fma(u, p);
    one.fma(u.mul(u).mul(u), p)
}

/// Entries per weighting chunk (a multiple of every block width, and of four blocks).
const CHUNK: usize = 128;
/// Weighting buffer for short bands (one widest block).
const SHORT: usize = 16;

/// `wb = b·g`, `wa = a·g` (when `COS`) for the entries starting at harmonic `k0`, step
/// `stride`, with g the band-limit weight. Lengths are even.
#[inline]
fn weigh<const COS: bool, const CAP: bool>(
    b: &[f64],
    a: &[f64],
    wb: &mut [f64],
    wa: &mut [f64],
    k0: f64,
    stride: f64,
    t: &Taper,
) {
    let (kp, p0) = (F2::splat(t.kp), F2::splat(-t.p0));
    let (kc, c0) = (F2::splat(t.kc), F2::splat(-t.c0));
    let step = F2::splat(2.0 * stride);
    let mut k = F2::new(k0, k0 + stride);
    for i in (0..b.len()).step_by(2) {
        let mut g = taper2(k, kp, p0);
        if CAP {
            g = g.mul(taper2(k, kc, c0));
        }
        wb[i..i + 2].copy_from_slice(&F2::load(&b[i..]).mul(g).to_array());
        if COS {
            wa[i..i + 2].copy_from_slice(&F2::load(&a[i..]).mul(g).to_array());
        }
        k = k.add(step);
    }
}

/// One [`CHEB`] block in sign-rotated form. With σ = +, +, −, − for m ≡ 0, 1, 2, 3
/// (mod 4) and σ₋₁ = −, the registers hold zₘ = σₘyₘ, and
/// `zₘ₊₁ = zₘ₋₁ + σₘ₊₁σₘ·2cos φ·zₘ`, where `σₘ₊₁σₘ` alternates +, −: every step is a
/// single FMLA or FMLS overwriting the older term, with no negation. Phase `P` = m mod 4;
/// the current term is in `q` for even P and in `p` for odd P.
#[inline(always)]
fn cheb_block<const V: usize, const COS: bool, const P: u8>(
    b: &[f64],
    a: &[f64],
    st: &mut State<V>,
    acc: &mut [F2; V],
    accc: &mut [F2; V],
) {
    let lam = st.lam;
    for v in 0..V {
        let cb = F2::load(&b[2 * v..]);
        let ca = if COS { F2::load(&a[2 * v..]) } else { cb };
        let ys = if P.is_multiple_of(2) {
            st.sin.q[v]
        } else {
            st.sin.p[v]
        };
        acc[v] = if P < 2 {
            acc[v].fma(cb, ys)
        } else {
            acc[v].fms(cb, ys)
        };
        if P.is_multiple_of(2) {
            st.sin.p[v] = st.sin.p[v].fma(lam, ys);
        } else {
            st.sin.q[v] = st.sin.q[v].fms(lam, ys);
        }
        if COS {
            let xs = if P.is_multiple_of(2) {
                st.cos.q[v]
            } else {
                st.cos.p[v]
            };
            accc[v] = if P < 2 {
                accc[v].fma(ca, xs)
            } else {
                accc[v].fms(ca, xs)
            };
            if P.is_multiple_of(2) {
                st.cos.p[v] = st.cos.p[v].fma(lam, xs);
            } else {
                st.cos.q[v] = st.cos.q[v].fms(lam, xs);
            }
        }
    }
}

/// One [`LOW`] or [`HIGH`] block.
#[inline(always)]
fn reinsch_block<const V: usize, const COS: bool, const MODE: u8>(
    b: &[f64],
    a: &[f64],
    st: &mut State<V>,
    acc: &mut [F2; V],
    accc: &mut [F2; V],
) {
    let lam = st.lam;
    for v in 0..V {
        let mut cb = F2::load(&b[2 * v..]);
        let mut ca = if COS { F2::load(&a[2 * v..]) } else { cb };
        if MODE == HIGH {
            cb = cb.mul(st.sgn);
            ca = ca.mul(st.sgn);
        }
        acc[v] = acc[v].fma(cb, st.sin.q[v]);
        st.sin.q[v] = st.sin.q[v].add(st.sin.p[v]);
        st.sin.p[v] = st.sin.p[v].fms(lam, st.sin.q[v]);
        if COS {
            accc[v] = accc[v].fma(ca, st.cos.q[v]);
            st.cos.q[v] = st.cos.q[v].add(st.cos.p[v]);
            st.cos.p[v] = st.cos.p[v].fms(lam, st.cos.q[v]);
        }
    }
    if MODE == HIGH {
        st.sgn = F2::splat(0.0).sub(st.sgn);
    }
}

/// Σ over whole blocks of `sin`/`cos` (multiples of `2V` long), continuing the state.
/// `COS`: the shape has cosine terms. `MODE`: the recurrence form.
///
/// Kept out of line so each loop gets the whole register file: the widest loop holds
/// 24 vectors of state.
#[inline(never)]
fn sum<const V: usize, const COS: bool, const MODE: u8>(
    sin: &[f64],
    cos: &[f64],
    st: &mut State<V>,
    acc: &mut [F2; V],
    accc: &mut [F2; V],
) {
    let lanes = 2 * V;
    if MODE == CHEB {
        let quad = 4 * lanes;
        let mut groups = sin.chunks_exact(quad).zip(cos.chunks_exact(quad));
        for (b, a) in &mut groups {
            cheb_block::<V, COS, 0>(b, a, st, acc, accc);
            cheb_block::<V, COS, 1>(&b[lanes..], &a[lanes..], st, acc, accc);
            cheb_block::<V, COS, 2>(&b[2 * lanes..], &a[2 * lanes..], st, acc, accc);
            cheb_block::<V, COS, 3>(&b[3 * lanes..], &a[3 * lanes..], st, acc, accc);
        }
        let done = sin.len() / quad * quad;
        let (b, a) = (&sin[done..], &cos[done..]);
        let r = b.len() / lanes;
        if r > 0 {
            cheb_block::<V, COS, 0>(b, a, st, acc, accc);
        }
        if r > 1 {
            cheb_block::<V, COS, 1>(&b[lanes..], &a[lanes..], st, acc, accc);
        }
        if r > 2 {
            cheb_block::<V, COS, 2>(&b[2 * lanes..], &a[2 * lanes..], st, acc, accc);
        }
        st.sin.cheb_normalize(r);
        if COS {
            st.cos.cheb_normalize(r);
        }
    } else {
        for (b, a) in sin.chunks_exact(lanes).zip(cos.chunks_exact(lanes)) {
            reinsch_block::<V, COS, MODE>(b, a, st, acc, accc);
        }
    }
}

/// Which entries of a spectrum are summed, and how, for one `(inc, limit)`.
struct Bounds {
    /// Entries `0..ones` have weight exactly 1.
    ones: usize,
    /// Entries `live..` have weight exactly 0.
    live: usize,
    /// Whether the `max_harmonic` fade reaches the live entries.
    cap: bool,
    taper: Taper,
}

impl Bounds {
    #[inline]
    fn new(sp: &Spectrum, inc: f64, limit: &BandLimit) -> Self {
        let f = inc.abs();
        let len = sp.terms;
        let s = sp.stride as f64;
        let kmax = limit.max_harmonic.clamp(1, MAX_HARMONIC) as f64;
        let cap_lo = CAP_START * kmax;
        let width = limit.stop - limit.pass;
        // Harmonics with weight exactly 1 (k ≤ k_one) and exactly 0 (k ≥ k_zero).
        let (k_pass, k_stop) = if f > 0.0 {
            (limit.pass / f, limit.stop / f)
        } else {
            (f64::INFINITY, f64::INFINITY)
        };
        let k_one = k_pass.min(cap_lo);
        let k_zero = k_stop.min(kmax);
        // Entry m holds harmonic 1 + s·m.
        Self {
            ones: entries(((k_one - 1.0) / s).floor() + 1.0, len),
            live: entries(((k_zero - 1.0) / s).ceil(), len),
            cap: k_zero > cap_lo,
            taper: Taper {
                kp: f / width,
                p0: limit.pass / width,
                kc: 1.0 / (kmax - cap_lo),
                c0: cap_lo / (kmax - cap_lo),
            },
        }
    }
}

impl Spectrum {
    /// The band-limited value at `phase` (cycles, any real) for a fundamental of `inc`
    /// cycles/sample (any sign, may be 0), with the default [`BandLimit`].
    #[must_use]
    #[inline]
    pub fn eval(&self, phase: f64, inc: f64) -> f64 {
        self.eval_with(phase, inc, &BandLimit::DEFAULT)
    }

    /// [`Spectrum::eval`] with an explicit band limit.
    #[must_use]
    pub fn eval_with(&self, phase: f64, inc: f64, limit: &BandLimit) -> f64 {
        let b = Bounds::new(self, inc, limit);
        if b.live == 0 {
            return self.dc;
        }
        // Narrow blocks for short sums: the setup cost scales with the block width.
        match (self.cos.is_empty(), b.live) {
            (true, 0..=2) => self.eval_impl::<1, false>(phase, &b),
            (true, 3..=4) => self.eval_impl::<2, false>(phase, &b),
            (true, 5..=256) => self.eval_impl::<4, false>(phase, &b),
            (true, _) => self.eval_impl::<{ L / 2 }, false>(phase, &b),
            (false, 0..=2) => self.eval_impl::<1, true>(phase, &b),
            (false, 3..=4) => self.eval_impl::<2, true>(phase, &b),
            (false, _) => self.eval_impl::<{ L / 4 }, true>(phase, &b),
        }
    }

    fn eval_impl<const V: usize, const COS: bool>(&self, phase: f64, bounds: &Bounds) -> f64 {
        let mut st = State::<V>::new(phase - phase.floor(), self.stride);
        // Separate accumulators for the sine and cosine terms keep each FMA chain one
        // deep per block.
        let mut acc = [F2::splat(0.0); V];
        let mut accc = [F2::splat(0.0); V];
        match st.mode {
            CHEB => self.run::<V, COS, CHEB>(&mut st, &mut acc, &mut accc, bounds),
            LOW => self.run::<V, COS, LOW>(&mut st, &mut acc, &mut accc, bounds),
            _ => self.run::<V, COS, HIGH>(&mut st, &mut acc, &mut accc, bounds),
        }
        if COS {
            for v in 0..V {
                acc[v] = acc[v].add(accc[v]);
            }
        }
        // Pairwise reduction.
        let mut n = V;
        while n > 1 {
            n /= 2;
            for v in 0..n {
                acc[v] = acc[v].add(acc[v + n]);
            }
        }
        let [x, y] = acc[0].to_array();
        self.dc + (x + y)
    }

    /// The weight-1 entries, then the tapered ones (weighted a chunk at a time into a
    /// stack buffer), in whole blocks.
    #[inline]
    fn run<const V: usize, const COS: bool, const MODE: u8>(
        &self,
        st: &mut State<V>,
        acc: &mut [F2; V],
        accc: &mut [F2; V],
        bounds: &Bounds,
    ) {
        let lanes = 2 * V;
        let plain_end = bounds.ones / lanes * lanes;
        let live_end = bounds.live.div_ceil(lanes) * lanes;
        let cos = if COS { &self.cos[..] } else { &self.sin[..] };
        if plain_end > 0 {
            sum::<V, COS, MODE>(&self.sin[..plain_end], &cos[..plain_end], st, acc, accc);
        }
        if live_end - plain_end <= SHORT {
            self.band::<V, COS, MODE, SHORT>(st, acc, accc, bounds, plain_end, live_end);
        } else {
            self.band::<V, COS, MODE, CHUNK>(st, acc, accc, bounds, plain_end, live_end);
        }
    }

    /// The tapered entries `start..end`, weighted `N` at a time into a stack buffer (sized
    /// to the band, so short bands don't pay for initialising a long buffer).
    #[inline]
    fn band<const V: usize, const COS: bool, const MODE: u8, const N: usize>(
        &self,
        st: &mut State<V>,
        acc: &mut [F2; V],
        accc: &mut [F2; V],
        bounds: &Bounds,
        start: usize,
        end: usize,
    ) {
        let stride = self.stride as f64;
        let cos = if COS { &self.cos[..] } else { &self.sin[..] };
        let mut wb = [0.0; N];
        let mut wa = [0.0; N];
        let mut m = start;
        while m < end {
            let stop = end.min(m + N);
            let n = stop - m;
            let (b, a) = (&self.sin[m..stop], &cos[m..stop]);
            let k0 = (m as f64).mul_add(stride, 1.0);
            let t = &bounds.taper;
            if bounds.cap {
                weigh::<COS, true>(b, a, &mut wb, &mut wa, k0, stride, t);
            } else {
                weigh::<COS, false>(b, a, &mut wb, &mut wa, k0, stride, t);
            }
            let wa = if COS { &wa[..n] } else { &wb[..n] };
            sum::<V, COS, MODE>(&wb[..n], wa, st, acc, accc);
            m = stop;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taper_ends_and_midpoint() {
        assert!((taper(-1.0) - 1.0).abs() < f64::EPSILON);
        assert!((taper(0.0) - 1.0).abs() < f64::EPSILON);
        assert!(taper(1.0).abs() < f64::EPSILON);
        assert!(taper(2.0).abs() < f64::EPSILON);
        assert!((taper(0.5) - 0.5).abs() < 1e-15);
    }

    #[test]
    fn default_band_edges() {
        let b = BandLimit::DEFAULT;
        let inc = 1000.0 / 48_000.0;
        assert!((b.gain(18, inc) - 1.0).abs() < f64::EPSILON);
        assert!(b.gain(20, inc).abs() < 1e-12);
        assert!((b.gain(19, inc) - 0.5).abs() < 1e-12);
        assert!((b.gain(19, -inc) - 0.5).abs() < 1e-12);
        // Cap: weight 1 up to ⅞·4096 = 3584 at inc = 0, then fades to 0 at 4096.
        assert!((b.gain(3584, 0.0) - 1.0).abs() < f64::EPSILON);
        assert!(b.gain(4096, 0.0).abs() < f64::EPSILON);
    }
}
