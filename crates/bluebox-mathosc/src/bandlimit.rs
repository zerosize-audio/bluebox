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
//!
//! # Two limits at once
//!
//! [`Spectrum::eval_pair`] evaluates one series for two band limits (an FM oscillator's
//! wide output and the narrow copy it feeds to another oscillator). The block width and
//! recurrence are those of the limit that keeps more harmonics; the harmonics both limits
//! pass in full are summed once, the partial sums are then copied, and up to the end of
//! the other limit's band every term goes into both sets of sums with its two weights.
//! The rest is that limit's single evaluation, so its value is bit-identical to
//! [`Spectrum::eval_with`]; the other differs from its own by rounding only.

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

/// Coefficients of a run of whole blocks: `b`/`a` (sine/cosine) feed the first
/// accumulators, `b2`/`a2` the second ones (read only when the loop is `DUAL`). For a sine
/// series `a` aliases `b`, and when not `DUAL` `b2`/`a2` alias `b`/`a`.
#[derive(Clone, Copy)]
struct Coefs<'a> {
    b: &'a [f64],
    a: &'a [f64],
    b2: &'a [f64],
    a2: &'a [f64],
}

impl<'a> Coefs<'a> {
    #[inline(always)]
    fn single(b: &'a [f64], a: &'a [f64]) -> Self {
        Self { b, a, b2: b, a2: a }
    }

    #[inline(always)]
    fn from(self, i: usize) -> Self {
        Self {
            b: &self.b[i..],
            a: &self.a[i..],
            b2: &self.b2[i..],
            a2: &self.a2[i..],
        }
    }
}

/// Per-lane partial sums of the sine (`s`) and cosine (`c`) terms.
#[derive(Clone, Copy)]
struct Accs<const V: usize> {
    s: [F2; V],
    c: [F2; V],
}

impl<const V: usize> Accs<V> {
    fn new() -> Self {
        let z = [F2::splat(0.0); V];
        Self { s: z, c: z }
    }

    /// Sum of all lanes, pairwise.
    fn total<const COS: bool>(&self) -> f64 {
        let mut acc = self.s;
        if COS {
            for v in 0..V {
                acc[v] = acc[v].add(self.c[v]);
            }
        }
        let mut n = V;
        while n > 1 {
            n /= 2;
            for v in 0..n {
                acc[v] = acc[v].add(acc[v + n]);
            }
        }
        let [x, y] = acc[0].to_array();
        x + y
    }
}

/// One [`CHEB`] block in sign-rotated form. With σ = +, +, −, − for m ≡ 0, 1, 2, 3
/// (mod 4) and σ₋₁ = −, the registers hold zₘ = σₘyₘ, and
/// `zₘ₊₁ = zₘ₋₁ + σₘ₊₁σₘ·2cos φ·zₘ`, where `σₘ₊₁σₘ` alternates +, −: every step is a
/// single FMLA or FMLS overwriting the older term, with no negation. Phase `P` = m mod 4;
/// the current term is in `q` for even P and in `p` for odd P. `DUAL`: each term also
/// goes, with the second coefficients, into the second accumulators.
#[inline(always)]
fn cheb_block<const V: usize, const COS: bool, const DUAL: bool, const P: u8>(
    k: Coefs,
    st: &mut State<V>,
    ac: &mut Accs<V>,
    ac2: &mut Accs<V>,
) {
    let lam = st.lam;
    let acc = |a: F2, c: F2, y: F2| if P < 2 { a.fma(c, y) } else { a.fms(c, y) };
    for v in 0..V {
        let ys = if P.is_multiple_of(2) {
            st.sin.q[v]
        } else {
            st.sin.p[v]
        };
        ac.s[v] = acc(ac.s[v], F2::load(&k.b[2 * v..]), ys);
        if DUAL {
            ac2.s[v] = acc(ac2.s[v], F2::load(&k.b2[2 * v..]), ys);
        }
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
            ac.c[v] = acc(ac.c[v], F2::load(&k.a[2 * v..]), xs);
            if DUAL {
                ac2.c[v] = acc(ac2.c[v], F2::load(&k.a2[2 * v..]), xs);
            }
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
fn reinsch_block<const V: usize, const COS: bool, const DUAL: bool, const MODE: u8>(
    k: Coefs,
    st: &mut State<V>,
    ac: &mut Accs<V>,
    ac2: &mut Accs<V>,
) {
    let lam = st.lam;
    let sgn = |x: F2| if MODE == HIGH { x.mul(st.sgn) } else { x };
    for v in 0..V {
        ac.s[v] = ac.s[v].fma(sgn(F2::load(&k.b[2 * v..])), st.sin.q[v]);
        if DUAL {
            ac2.s[v] = ac2.s[v].fma(sgn(F2::load(&k.b2[2 * v..])), st.sin.q[v]);
        }
        st.sin.q[v] = st.sin.q[v].add(st.sin.p[v]);
        st.sin.p[v] = st.sin.p[v].fms(lam, st.sin.q[v]);
        if COS {
            ac.c[v] = ac.c[v].fma(sgn(F2::load(&k.a[2 * v..])), st.cos.q[v]);
            if DUAL {
                ac2.c[v] = ac2.c[v].fma(sgn(F2::load(&k.a2[2 * v..])), st.cos.q[v]);
            }
            st.cos.q[v] = st.cos.q[v].add(st.cos.p[v]);
            st.cos.p[v] = st.cos.p[v].fms(lam, st.cos.q[v]);
        }
    }
    if MODE == HIGH {
        st.sgn = F2::splat(0.0).sub(st.sgn);
    }
}

/// Σ over whole blocks of the coefficients `k` (multiples of `2V` long), continuing the
/// state. `COS`: the shape has cosine terms. `MODE`: the recurrence form. `DUAL`: also sum
/// the second coefficients into the second accumulators.
///
/// Kept out of line so each loop gets the whole register file: the widest single loop
/// holds 24 vectors of state.
#[inline(never)]
fn sum<const V: usize, const COS: bool, const MODE: u8>(
    b: &[f64],
    a: &[f64],
    st: &mut State<V>,
    ac: &mut Accs<V>,
) {
    let mut unused = Accs::new();
    sum_impl::<V, COS, MODE, false>(Coefs::single(b, a), st, ac, &mut unused);
}

/// [`sum`] into both sets of accumulators.
#[inline(never)]
fn sum2<const V: usize, const COS: bool, const MODE: u8>(
    k: Coefs,
    st: &mut State<V>,
    ac: &mut Accs<V>,
    ac2: &mut Accs<V>,
) {
    sum_impl::<V, COS, MODE, true>(k, st, ac, ac2);
}

#[inline(always)]
fn sum_impl<const V: usize, const COS: bool, const MODE: u8, const DUAL: bool>(
    k: Coefs,
    st: &mut State<V>,
    ac: &mut Accs<V>,
    ac2: &mut Accs<V>,
) {
    let lanes = 2 * V;
    let len = k.b.len();
    if MODE == CHEB {
        let quad = 4 * lanes;
        let quads = |q: Coefs, st: &mut State<V>, ac: &mut Accs<V>, ac2: &mut Accs<V>| {
            cheb_block::<V, COS, DUAL, 0>(q, st, ac, ac2);
            cheb_block::<V, COS, DUAL, 1>(q.from(lanes), st, ac, ac2);
            cheb_block::<V, COS, DUAL, 2>(q.from(2 * lanes), st, ac, ac2);
            cheb_block::<V, COS, DUAL, 3>(q.from(3 * lanes), st, ac, ac2);
        };
        // The single loop walks only the coefficients it reads.
        if DUAL {
            let groups = (k.b.chunks_exact(quad).zip(k.a.chunks_exact(quad)))
                .zip(k.b2.chunks_exact(quad).zip(k.a2.chunks_exact(quad)));
            for ((b, a), (b2, a2)) in groups {
                quads(Coefs { b, a, b2, a2 }, st, ac, ac2);
            }
        } else {
            for (b, a) in k.b.chunks_exact(quad).zip(k.a.chunks_exact(quad)) {
                quads(Coefs::single(b, a), st, ac, ac2);
            }
        }
        let done = len / quad * quad;
        let q = k.from(done);
        let r = (len - done) / lanes;
        if r > 0 {
            cheb_block::<V, COS, DUAL, 0>(q, st, ac, ac2);
        }
        if r > 1 {
            cheb_block::<V, COS, DUAL, 1>(q.from(lanes), st, ac, ac2);
        }
        if r > 2 {
            cheb_block::<V, COS, DUAL, 2>(q.from(2 * lanes), st, ac, ac2);
        }
        st.sin.cheb_normalize(r);
        if COS {
            st.cos.cheb_normalize(r);
        }
    } else if DUAL {
        let blocks = (k.b.chunks_exact(lanes).zip(k.a.chunks_exact(lanes)))
            .zip(k.b2.chunks_exact(lanes).zip(k.a2.chunks_exact(lanes)));
        for ((b, a), (b2, a2)) in blocks {
            reinsch_block::<V, COS, DUAL, MODE>(Coefs { b, a, b2, a2 }, st, ac, ac2);
        }
    } else {
        for (b, a) in k.b.chunks_exact(lanes).zip(k.a.chunks_exact(lanes)) {
            reinsch_block::<V, COS, DUAL, MODE>(Coefs::single(b, a), st, ac, ac2);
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

    /// Weights entries `m..m + b.len()` of `(b, a)` into `(wb, wa)`.
    #[inline(always)]
    fn weigh<const COS: bool>(
        &self,
        stride: usize,
        m: usize,
        (b, a): (&[f64], &[f64]),
        (wb, wa): (&mut [f64], &mut [f64]),
    ) {
        let stride = stride as f64;
        let k0 = (m as f64).mul_add(stride, 1.0);
        if self.cap {
            weigh::<COS, true>(b, a, wb, wa, k0, stride, &self.taper);
        } else {
            weigh::<COS, false>(b, a, wb, wa, k0, stride, &self.taper);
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
        self.eval_bounds::<false>(phase, &Bounds::new(self, inc, limit), None)
            .0
    }

    /// [`Spectrum::eval_with`] for two band limits at once: `(eval_with(…, a),
    /// eval_with(…, b))`, from a single harmonic series.
    ///
    /// The harmonics both limits pass in full are summed once, those in either fade feed
    /// two sums with their two weights, and the rest feed only the wider limit, so the
    /// cost is about that of the wider limit alone. The value for the limit that keeps
    /// more harmonics is bit-identical to its [`Spectrum::eval_with`]; the other one
    /// differs from its own by rounding only (the recurrence then runs on a different
    /// block width), a few ulp of the series' magnitude.
    #[must_use]
    pub fn eval_pair(&self, phase: f64, inc: f64, a: &BandLimit, b: &BandLimit) -> (f64, f64) {
        let (ba, bb) = (Bounds::new(self, inc, a), Bounds::new(self, inc, b));
        if bb.live > ba.live {
            let (y, x) = self.eval_bounds::<true>(phase, &bb, Some(&ba));
            (x, y)
        } else {
            self.eval_bounds::<true>(phase, &ba, Some(&bb))
        }
    }

    /// The values for `main` and for `second` (`dc` without it), where `second` keeps no
    /// more entries than `main`. `PAIR` is whether `second` is given (the single
    /// evaluation compiles to its own code, free of the joint one's bookkeeping).
    #[inline(always)]
    fn eval_bounds<const PAIR: bool>(
        &self,
        phase: f64,
        main: &Bounds,
        second: Option<&Bounds>,
    ) -> (f64, f64) {
        if main.live == 0 {
            return (self.dc, self.dc);
        }
        match second.filter(|s| PAIR && s.live > 0) {
            Some(sec) => self.eval_blocks::<true>(phase, main, Some(sec)),
            None => self.eval_blocks::<false>(phase, main, None),
        }
    }

    /// [`Spectrum::eval_bounds`] for `main.live > 0`, with `second` given iff `PAIR`.
    #[inline(always)]
    fn eval_blocks<const PAIR: bool>(
        &self,
        phase: f64,
        main: &Bounds,
        second: Option<&Bounds>,
    ) -> (f64, f64) {
        // Narrow blocks for short sums: the setup cost scales with the block width.
        match (self.cos.is_empty(), main.live) {
            (true, 0..=2) => self.eval_impl::<PAIR, 1, false>(phase, main, second),
            (true, 3..=4) => self.eval_impl::<PAIR, 2, false>(phase, main, second),
            (true, 5..=256) => self.eval_impl::<PAIR, 4, false>(phase, main, second),
            (true, _) => self.eval_impl::<PAIR, { L / 2 }, false>(phase, main, second),
            (false, 0..=2) => self.eval_impl::<PAIR, 1, true>(phase, main, second),
            (false, 3..=4) => self.eval_impl::<PAIR, 2, true>(phase, main, second),
            (false, _) => self.eval_impl::<PAIR, { L / 4 }, true>(phase, main, second),
        }
    }

    fn eval_impl<const PAIR: bool, const V: usize, const COS: bool>(
        &self,
        phase: f64,
        main: &Bounds,
        second: Option<&Bounds>,
    ) -> (f64, f64) {
        let mut st = State::<V>::new(phase - phase.floor(), self.stride);
        // Separate accumulators for the sine and cosine terms keep each FMA chain one
        // deep per block.
        let mut ac = Accs::<V>::new();
        let mut ac2 = Accs::<V>::new();
        match st.mode {
            CHEB => self.run::<PAIR, V, COS, CHEB>(&mut st, &mut ac, &mut ac2, main, second),
            LOW => self.run::<PAIR, V, COS, LOW>(&mut st, &mut ac, &mut ac2, main, second),
            _ => self.run::<PAIR, V, COS, HIGH>(&mut st, &mut ac, &mut ac2, main, second),
        }
        let x = self.dc + ac.total::<COS>();
        let y = if PAIR {
            self.dc + ac2.total::<COS>()
        } else {
            self.dc
        };
        (x, y)
    }

    /// In whole blocks: for `main` alone, its weight-1 entries, then its tapered ones
    /// (weighted a chunk at a time into a stack buffer). With `second`, the entries both
    /// pass in full come first, summed once and copied into the second accumulators, then
    /// those up to the end of `second`'s band feed both, each with its own weights.
    #[inline]
    fn run<const PAIR: bool, const V: usize, const COS: bool, const MODE: u8>(
        &self,
        st: &mut State<V>,
        ac: &mut Accs<V>,
        ac2: &mut Accs<V>,
        main: &Bounds,
        second: Option<&Bounds>,
    ) {
        let lanes = 2 * V;
        let plain_end = main.ones / lanes * lanes;
        let live_end = main.live.div_ceil(lanes) * lanes;
        let cos = if COS { &self.cos[..] } else { &self.sin[..] };
        let mut m = 0;
        if let Some(sec) = second.filter(|_| PAIR) {
            let shared = plain_end.min(sec.ones / lanes * lanes);
            // `second` keeps no more entries than `main`, so this stays within live_end.
            let sec_end = sec.live.div_ceil(lanes) * lanes;
            if shared > 0 {
                sum::<V, COS, MODE>(&self.sin[..shared], &cos[..shared], st, ac);
            }
            *ac2 = *ac;
            if sec_end - shared <= SHORT {
                self.band2::<V, COS, MODE, SHORT>(st, [ac, ac2], [main, sec], shared..sec_end);
            } else {
                self.band2::<V, COS, MODE, CHUNK>(st, [ac, ac2], [main, sec], shared..sec_end);
            }
            m = sec_end;
        }
        if m < plain_end {
            sum::<V, COS, MODE>(&self.sin[m..plain_end], &cos[m..plain_end], st, ac);
            m = plain_end;
        }
        if live_end - m <= SHORT {
            self.band::<V, COS, MODE, SHORT>(st, ac, main, m, live_end);
        } else {
            self.band::<V, COS, MODE, CHUNK>(st, ac, main, m, live_end);
        }
    }

    /// The tapered entries `start..end`, weighted `N` at a time into a stack buffer (sized
    /// to the band, so short bands don't pay for initialising a long buffer).
    #[inline(always)]
    fn band<const V: usize, const COS: bool, const MODE: u8, const N: usize>(
        &self,
        st: &mut State<V>,
        ac: &mut Accs<V>,
        bounds: &Bounds,
        start: usize,
        end: usize,
    ) {
        let cos = if COS { &self.cos[..] } else { &self.sin[..] };
        let mut wb = [0.0; N];
        let mut wa = [0.0; N];
        let mut m = start;
        while m < end {
            let stop = end.min(m + N);
            let n = stop - m;
            let src = (&self.sin[m..stop], &cos[m..stop]);
            bounds.weigh::<COS>(self.stride, m, src, (&mut wb[..n], &mut wa[..n]));
            let wa = if COS { &wa[..n] } else { &wb[..n] };
            sum::<V, COS, MODE>(&wb[..n], wa, st, ac);
            m = stop;
        }
    }

    /// [`Spectrum::band`] for two band limits: entries `range` weighted for each and
    /// summed into the matching accumulators.
    #[inline]
    fn band2<const V: usize, const COS: bool, const MODE: u8, const N: usize>(
        &self,
        st: &mut State<V>,
        [ac, ac2]: [&mut Accs<V>; 2],
        [main, second]: [&Bounds; 2],
        range: std::ops::Range<usize>,
    ) {
        let (start, end) = (range.start, range.end);
        let cos = if COS { &self.cos[..] } else { &self.sin[..] };
        let (mut wb, mut wa) = ([0.0; N], [0.0; N]);
        let (mut wb2, mut wa2) = ([0.0; N], [0.0; N]);
        let mut m = start;
        while m < end {
            let stop = end.min(m + N);
            let n = stop - m;
            let src = (&self.sin[m..stop], &cos[m..stop]);
            main.weigh::<COS>(self.stride, m, src, (&mut wb[..n], &mut wa[..n]));
            second.weigh::<COS>(self.stride, m, src, (&mut wb2[..n], &mut wa2[..n]));
            let (b, b2) = (&wb[..n], &wb2[..n]);
            let (a, a2) = if COS { (&wa[..n], &wa2[..n]) } else { (b, b2) };
            sum2::<V, COS, MODE>(Coefs { b, a, b2, a2 }, st, ac, ac2);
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
