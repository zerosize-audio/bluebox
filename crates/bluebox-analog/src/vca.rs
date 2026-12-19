//! Output VCA: the external coupling network from the filter-output pin into the
//! gain-set (current) input, the linear-control current-mode VCA, and the pan stage
//! that splits the output current between pins 26 and 27.
//!
//! Evidence (CEM3396 / AS3397): the VCA input is a current set by the external
//! resistance at the gain-set pin (AS3397: ±150 µA at 4.7 k, ±400 µA at 0 Ω, which
//! implies ≈2.8 k on chip); the linear control gives 90 dB attenuation at 0–0.15 V and
//! full gain at 4.5 V; control feedthrough 0.3 µA typ, 2 µA max; S/N −96 dB. The output
//! is a current with compliance from −0.2 V to Vcc − 1.2 V. The core's current gain at
//! full control is not specified anywhere; see [`VcaParams::g_max`].
//!
//! The VCA core is modelled as a predistorted (diode-linearised) current multiplier:
//! exactly linear while the input current stays inside the linearising diodes' bias,
//! limiting beyond it, with an emitter-area mismatch giving a small even-order term.
//!
//! # Headroom: "extended headroom" soft output limit (an emulator enhancement)
//!
//! In the stock instrument a hot voice reaches the AD1836's ADC1 full scale (±3.08 V
//! differential) and is clipped hard there, digitally, inside the modulator (the panel
//! clip LED watches that ADC). The VCA core itself only saturates at about +1.4…+2.5
//! dBFS (its diode bias, 450 µA ± 8 % at current gain 0.5, through the 2 × 8.2 k return
//! path). [`Headroom::Stock`] keeps exactly that, bit for bit.
//!
//! [`Headroom::Analog`] (the default) is a re-staged variant of the same parts in which
//! the analog chain saturates before the converter:
//!
//! * The output (pan) stage's current limit — specified as "maximum output current
//!   300 µA min, 400 µA typ", far above anything the stock staging uses — is taken down
//!   to just below the current that fills the codec, and the stage approaches it
//!   softly:
//!
//!   - `|i| ≤ I_on`: `L(i) = i` exactly;
//!   - `|i| > I_on`: `L(i) = sgn(i)·(I_on + H·(1 − e^{−(|i| − I_on)/H}))`,
//!     `H = I_ceil − I_on`,
//!
//!   a knee with continuous slope (1 at the onset) that approaches `I_ceil`
//!   exponentially, as an output pair whose tail current runs out does (each further
//!   `H` of overdrive takes the remaining headroom down by e). ASSUMPTION ("extended headroom
//!   headroom", not the stock part): `I_ceil` = −1 dBFS at ADC1 (±2.75 V, 168 µA
//!   through the nominal 2 × 8.2 k), the onset 3 dB lower (−4 dBFS, ±1.95 V, 119 µA).
//!   With the I/V resistor's ±5 % the ceiling stays ≥ 0.5 dB below full scale, and the
//!   1 dB keeps it out of the codec peak register's top (0 dB) step. The limit acts on
//!   the output current, after the gain control: it depends on the level that reaches
//!   the codec, not on how far the VCA is open.
//! * ASSUMPTION: the gain-set input's linearising diodes are biased well above the
//!   filter output's swing, so the core no longer saturates at its 450 µA input (the
//!   stock `x/(1 + x⁶)^{1/6}` knee is gone; the drawn emitter mismatch and its
//!   even-order term stay). Below the onset this changes the output by less than
//!   `x⁶/6` relative (5e-4 at a full-scale waveform's ±1.3 V filter swing, −65 dB),
//!   and it keeps a second, un-anti-aliased knee out of the path.
//! * The limit runs on its residual `L(i) − i` at four times the voice rate
//!   ([`OversampledLimit`]), with first-order ADAA there, and the output is delayed by
//!   [`LIMIT_DELAY`] samples (36 µs) to line up with it. A hard-driven limit turns
//!   edges into steps far shorter than a sample at 384 kHz: at the voice rate, even with
//!   ADAA, a saw 12 dB into the limit folded back at −58 dBc; here every tested saw and
//!   pulse up to +12 dB stays at or below −100 dBc after the codec's decimation. The
//!   band limit of the decimated residual lets the peaks overshoot the ceiling by a
//!   few tenths of a dB at the top of the range (−0.6 … −0.9 dBFS at +12 dB).
//! * The return path's slewing fallback uses θ = 0.55 sub-steps instead of backward
//!   Euler (see [`crate::output::OutputStage::set_theta`]); the stock staging keeps
//!   backward Euler.

use crate::physics::{
    ELEMENTARY_CHARGE, T_REF_CURTIS, fast_exp_m1, fast_logistic, fast_softplus, logistic,
    sample_sigma, softplus, thermal_voltage,
};
use crate::precision::Precision;
use crate::tolerance::Draw;
use bluebox_math::Det as _;

/// How the voice's output reaches the codec's range: see the module docs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Headroom {
    /// Stock gain staging: the VCA stays linear past ADC1 full scale and the codec clips
    /// hard (the real instrument).
    Stock,
    /// "extended headroom": the VCA's output stage limits softly below ADC1 full scale.
    #[default]
    Analog,
}

/// Output-current ceiling of the [`Headroom::Analog`] staging at full gain, A: −1 dBFS
/// of the AD1836 ADC1 (2.18 V rms differential full scale) through the nominal
/// 2 × 8.2 k return path.
pub const HEADROOM_CEILING_A: f64 =
    2.18 * std::f64::consts::SQRT_2 * 0.891_250_938_133_745_5 / (2.0 * 8.2e3);
/// Onset of the [`Headroom::Analog`] knee relative to its ceiling (−3 dB: −4 dBFS).
pub const HEADROOM_ONSET: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// The soft output-current limit of [`Headroom::Analog`]: identity up to `onset`, then an
/// exponential approach to `ceiling` (see the module docs), with first-order ADAA on
/// the residual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftLimit {
    onset: f64,
    h: f64,
    inv_h: f64,
    prev: f64,
    prev_f1: f64,
}

/// Below this step (relative to the knee width) the residual's average is taken at the
/// step's midpoint instead of the difference quotient (which loses precision there).
const ADAA_MIN_STEP: f64 = 1e-9;

impl SoftLimit {
    /// A limit with knee onset `onset` and ceiling `ceiling`, at rest.
    ///
    /// # Panics
    ///
    /// Unless `0 < onset < ceiling`.
    #[must_use]
    pub fn new(onset: f64, ceiling: f64) -> Self {
        assert!(0.0 < onset && onset < ceiling, "{onset} {ceiling}");
        let h = ceiling - onset;
        Self {
            onset,
            h,
            inv_h: 1.0 / h,
            prev: 0.0,
            prev_f1: 0.0,
        }
    }

    /// Onset of the knee.
    #[must_use]
    pub const fn onset(&self) -> f64 {
        self.onset
    }

    /// Ceiling (the asymptote).
    #[must_use]
    pub fn ceiling(&self) -> f64 {
        self.onset + self.h
    }

    /// The static curve `L(x)`.
    #[must_use]
    pub fn curve(&self, x: f64) -> f64 {
        x + self.residual(x)
    }

    /// `L(x) − x`.
    fn residual(&self, x: f64) -> f64 {
        let e = x.abs() - self.onset;
        if e <= 0.0 {
            return 0.0;
        }
        // h·(1 − e^{−e/h}) − e = −h·g(e/h), g(u) = u − 1 + e^{−u} ≥ 0.
        let u = e / self.h;
        -(self.h * (u + (-u).det_exp_m1())).copysign(x)
    }

    /// Antiderivative of the residual, zero inside the onset (even in `x`).
    fn residual_integral(&self, x: f64) -> f64 {
        let e = x.abs() - self.onset;
        if e <= 0.0 {
            return 0.0;
        }
        // ∫₀ᵉ −h·g(s/h) ds = −h²·(u²/2 − u + 1 − e^{−u}).
        let u = e / self.h;
        -self.h * self.h * (u.mul_add(0.5 * u, -u) - (-u).det_exp_m1())
    }

    /// Fast `L(x) − x` using [`fast_exp_m1`].
    #[inline]
    fn residual_fast(&self, x: f64) -> f64 {
        let e = x.abs() - self.onset;
        if e <= 0.0 {
            return 0.0;
        }
        let u = e * self.inv_h;
        -(self.h * (u + fast_exp_m1(-u))).copysign(x)
    }

    /// Fast antiderivative of the residual using [`fast_exp_m1`].
    #[inline]
    fn residual_integral_fast(&self, x: f64) -> f64 {
        let e = x.abs() - self.onset;
        if e <= 0.0 {
            return 0.0;
        }
        let u = e * self.inv_h;
        -self.h * self.h * (u.mul_add(0.5 * u, -u) - fast_exp_m1(-u))
    }

    /// Resets the previous sample and primes its cached antiderivative (reference path).
    #[inline]
    fn set_prev(&mut self, x: f64) {
        self.prev = x;
        self.prev_f1 = self.residual_integral(x);
    }

    /// Resets the previous sample and primes its cached antiderivative (fast path).
    #[inline]
    fn set_prev_fast(&mut self, x: f64) {
        self.prev = x;
        self.prev_f1 = self.residual_integral_fast(x);
    }

    /// Fast ADAA residual `L_adaa(x) − x` (used in [`Precision::Fast`]).
    #[inline]
    fn process_residual_fast(&mut self, x: f64) -> f64 {
        let x0 = std::mem::replace(&mut self.prev, x);
        if x.abs() <= self.onset && x0.abs() <= self.onset {
            self.prev_f1 = 0.0;
            return 0.0;
        }
        let f1 = self.residual_integral_fast(x);
        let f0 = std::mem::replace(&mut self.prev_f1, f1);
        let dx = x - x0;
        if dx.abs() < ADAA_MIN_STEP * self.h {
            self.residual_fast(0.5 * (x + x0))
        } else {
            (f1 - f0) / dx
        }
    }

    /// Limits one sample: the residual averaged over the linear segment from the previous
    /// sample to `x`, added to `x`. Exactly `x` while neither end is beyond the onset.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let x0 = std::mem::replace(&mut self.prev, x);
        if x.abs() <= self.onset && x0.abs() <= self.onset {
            self.prev_f1 = 0.0;
            return x;
        }
        let f1 = self.residual_integral(x);
        let f0 = std::mem::replace(&mut self.prev_f1, f1);
        let dx = x - x0;
        let r = if dx.abs() < ADAA_MIN_STEP * self.h {
            self.residual(0.5 * (x + x0))
        } else {
            (f1 - f0) / dx
        };
        x + r
    }
}

/// Oversampling factor of [`OversampledLimit`].
pub const LIMIT_OVERSAMPLING: usize = 4;
/// Delay of the [`Headroom::Analog`] output path, samples of the voice rate.
pub const LIMIT_DELAY: usize = 14;
/// Taps of the interpolation and decimation filters at the oversampled rate.
const LIMIT_TAPS: usize = LIMIT_OVERSAMPLING * LIMIT_DELAY + 1;
/// Phase taps (base-rate samples spanned by one interpolation phase).
const LIMIT_SPAN: usize = LIMIT_TAPS.div_ceil(LIMIT_OVERSAMPLING);

/// Zeroth-order modified Bessel function (power series), for the Kaiser window.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    let q = 0.25 * x * x;
    for k in 1..60 {
        term *= q / f64::from(k * k);
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

/// Kaiser-windowed sinc (β = 10.06, ≈ 100 dB) of `N` taps cut at half the voice rate on
/// the oversampled grid, symmetric (delay `(N − 1)/2`); unity DC gain.
fn kaiser_lowpass<const N: usize>() -> [f64; N] {
    let beta = 10.06;
    let half = (N - 1) as f64 / 2.0;
    let m = half;
    let fc = 0.5 / LIMIT_OVERSAMPLING as f64;
    let mut h: [f64; N] = std::array::from_fn(|k| {
        let t = k as f64 - m;
        let sinc = if t == 0.0 {
            2.0 * fc
        } else {
            (std::f64::consts::TAU * fc * t).det_sin() / (std::f64::consts::PI * t)
        };
        let r = (k as f64 - half) / (half + 0.5);
        sinc * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
    });
    let g: f64 = h.iter().sum();
    for v in &mut h {
        *v /= g;
    }
    h
}

/// [`SoftLimit`] run at [`LIMIT_OVERSAMPLING`] times the voice rate on its *residual*
/// only, so that it stays exact below the onset and does not alias above it.
///
/// A hard-driven limit turns the edges of a waveform into steps much faster than the
/// voice rate (an open filter passes the oscillator's edges at the mixer path's 60 kHz;
/// driven 12 dB into the limit, the output crosses from one ceiling to the other in a
/// quarter of that edge). At the voice rate, even with first-order ADAA, the steps fold
/// back into the audio band at −57 dBc (saw, +12 dB). Here the input is interpolated by
/// a linear-phase FIR (Kaiser, β = 10, 57 taps at 4 × 384 kHz: flat to ≈ 100 kHz, images
/// above 280 kHz down 100 dB), the knee's residual `L(x) − x` is taken on the
/// oversampled stream with first-order ADAA, decimated by the same FIR, and added to the
/// input delayed by the two filters' delay ([`LIMIT_DELAY`] samples, 36 µs at 384 kHz).
/// While the input stays below the onset (with the interpolator's overshoot bound) the
/// residual is exactly zero, nothing is computed and the output is the delayed input,
/// bit for bit.
/// Ring length for [`OversampledLimit`] input history (power of two).
const HIST_RING: usize = LIMIT_SPAN + 1;
/// Ring length for [`OversampledLimit`] residual history.
const RHO_RING: usize = LIMIT_TAPS + LIMIT_OVERSAMPLING - 1;

#[derive(Debug, Clone)]
pub struct OversampledLimit {
    knee: SoftLimit,
    /// Interpolation phases: `phase[p][q]` weighs the input `q` samples back.
    phase: [[f64; LIMIT_SPAN]; LIMIT_OVERSAMPLING],
    /// Decimation filter (unity DC gain, delay `(LIMIT_TAPS − 2)/2`).
    h: [f64; LIMIT_TAPS - 1],
    /// Input below which the oversampled stream cannot pass the onset.
    quiet: f64,
    /// Doubled ring buffer for input history, newest at `hist_pos`.
    hist: [f64; 2 * HIST_RING],
    hist_pos: usize,
    /// Doubled ring buffer for oversampled residual history, newest at `rho_pos`.
    rho: [f64; 2 * RHO_RING],
    rho_pos: usize,
    /// Samples left in which the interpolator / the decimator still sees a hot input /
    /// a nonzero residual.
    interp_left: usize,
    decim_left: usize,
}

impl OversampledLimit {
    /// The limit with knee onset `onset` and ceiling `ceiling`, at rest.
    #[must_use]
    pub fn new(onset: f64, ceiling: f64) -> Self {
        let h: [f64; LIMIT_TAPS] = kaiser_lowpass();
        // The ADAA'd residual at oversampled index j is the average over (j − 1, j), centred
        // at j − ½: the decimator, one tap shorter (delay (N − 2)/2), lines it up with the
        // delayed input.
        let hd: [f64; LIMIT_TAPS - 1] = kaiser_lowpass();
        let os = LIMIT_OVERSAMPLING as f64;
        let phase: [[f64; LIMIT_SPAN]; LIMIT_OVERSAMPLING] = std::array::from_fn(|p| {
            std::array::from_fn(|q| h.get(p + q * LIMIT_OVERSAMPLING).map_or(0.0, |c| os * c))
        });
        for (q, &c) in phase[0].iter().enumerate() {
            debug_assert!(
                q == 7 || c.abs() < 1e-14,
                "expected halfband zero at phase[0][{q}], got {c}",
            );
        }
        #[allow(clippy::float_cmp)]
        {
            debug_assert_eq!(phase[1][LIMIT_SPAN - 1], 0.0);
            debug_assert_eq!(phase[2][LIMIT_SPAN - 1], 0.0);
            debug_assert_eq!(phase[3][LIMIT_SPAN - 1], 0.0);
        }
        let bound = phase
            .iter()
            .map(|c| c.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0, f64::max);
        Self {
            knee: SoftLimit::new(onset, ceiling),
            phase,
            h: hd,
            quiet: onset / bound,
            hist: [0.0; 2 * HIST_RING],
            hist_pos: 0,
            rho: [0.0; 2 * RHO_RING],
            rho_pos: 0,
            interp_left: 0,
            decim_left: 0,
        }
    }

    /// The static curve.
    #[must_use]
    pub const fn knee(&self) -> &SoftLimit {
        &self.knee
    }

    /// Oversampled input of phase `p`, `back` input samples ago.
    #[inline]
    fn interp(&self, p: usize, back: usize) -> f64 {
        let c = &self.phase[p];
        let start = self.hist_pos + back;
        let x = &self.hist[start..start + LIMIT_SPAN];
        c.iter().zip(x).fold(0.0, |a, (c, x)| c.mul_add(*x, a))
    }

    /// Oversampled input of phase `p`, `back` input samples ago (4-way parallel sum).
    #[inline]
    fn interp_fast(&self, p: usize, back: usize) -> f64 {
        let c = &self.phase[p];
        let start = self.hist_pos + back;
        let x = &self.hist[start..start + LIMIT_SPAN];
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let mut k = 0;
        while k + 4 <= LIMIT_SPAN {
            s0 = c[k].mul_add(x[k], s0);
            s1 = c[k + 1].mul_add(x[k + 1], s1);
            s2 = c[k + 2].mul_add(x[k + 2], s2);
            s3 = c[k + 3].mul_add(x[k + 3], s3);
            k += 4;
        }
        while k < LIMIT_SPAN {
            s0 = c[k].mul_add(x[k], s0);
            k += 1;
        }
        (s0 + s1) + (s2 + s3)
    }

    /// Fast 4-phase simultaneous interpolation at `back == 0` using 2-wide NEON FMA on
    /// aarch64 (loads `x` once for phases 1..=3 and uses the single non-zero tap for
    /// phase 0).
    #[inline]
    fn interp4_fast(&self) -> [f64; LIMIT_OVERSAMPLING] {
        #[allow(clippy::items_after_statements)]
        const _: () = assert!(LIMIT_SPAN == 15 && LIMIT_OVERSAMPLING == 4);
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{vaddvq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64};
            let xp = self.hist.as_ptr().wrapping_add(self.hist_pos);
            let p1 = self.phase[1].as_ptr();
            let p2 = self.phase[2].as_ptr();
            let p3 = self.phase[3].as_ptr();
            // SAFETY: NEON (`float64x2_t`) is mandatory on aarch64; `LIMIT_SPAN == 15`
            // and `self.hist` has length `2 * (LIMIT_SPAN + 1)`, so `xp..xp+14` is in-bounds.
            // Phase 0 is an exact Nyquist-M halfband phase (sole non-zero tap at `q == 7`),
            // and `phase[1..=3][14]` are exact `0.0` (indices 57..=59 beyond `LIMIT_TAPS`).
            unsafe {
                let mut a1 = vdupq_n_f64(0.0);
                let mut a2 = vdupq_n_f64(0.0);
                let mut a3 = vdupq_n_f64(0.0);
                let mut k = 0usize;
                while k < LIMIT_SPAN - 1 {
                    let xv = vld1q_f64(xp.add(k));
                    a1 = vfmaq_f64(a1, vld1q_f64(p1.add(k)), xv);
                    a2 = vfmaq_f64(a2, vld1q_f64(p2.add(k)), xv);
                    a3 = vfmaq_f64(a3, vld1q_f64(p3.add(k)), xv);
                    k += 2;
                }
                [
                    self.phase[0][7] * *xp.add(7),
                    vaddvq_f64(a1),
                    vaddvq_f64(a2),
                    vaddvq_f64(a3),
                ]
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            [
                self.phase[0][7] * self.hist[self.hist_pos + 7],
                self.interp_fast(1, 0),
                self.interp_fast(2, 0),
                self.interp_fast(3, 0),
            ]
        }
    }

    /// Fast variant of [`OversampledLimit::process`] for [`Precision::Fast`]: uses
    /// [`fast_exp_m1`], NEON 4-phase simultaneous interpolation, and NEON symmetric folded decimation.
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn process_fast(&mut self, x: f64) -> f64 {
        let pos = if self.hist_pos == 0 {
            HIST_RING - 1
        } else {
            self.hist_pos - 1
        };
        self.hist_pos = pos;
        self.hist[pos] = x;
        self.hist[pos + HIST_RING] = x;
        if x.abs() > self.quiet {
            if self.interp_left == 0 {
                let u0 = self.interp_fast(LIMIT_OVERSAMPLING - 1, 1);
                self.knee.set_prev_fast(u0);
            }
            self.interp_left = LIMIT_SPAN;
        }
        let delayed = self.hist[pos + LIMIT_DELAY];
        if self.interp_left == 0 && self.decim_left == 0 {
            return delayed;
        }
        let rpos = if self.rho_pos >= LIMIT_OVERSAMPLING {
            self.rho_pos - LIMIT_OVERSAMPLING
        } else {
            self.rho_pos + RHO_RING - LIMIT_OVERSAMPLING
        };
        self.rho_pos = rpos;
        if self.interp_left > 0 {
            self.interp_left -= 1;
            let us = self.interp4_fast();
            for (p, &u) in us.iter().enumerate() {
                let r = self.knee.process_residual_fast(u);
                let idx = rpos + (LIMIT_OVERSAMPLING - 1 - p);
                self.rho[idx] = r;
                self.rho[idx + RHO_RING] = r;
                if r != 0.0 {
                    self.decim_left = LIMIT_SPAN + 1;
                }
            }
        } else {
            for k in 0..LIMIT_OVERSAMPLING {
                self.rho[rpos + k] = 0.0;
                self.rho[rpos + k + RHO_RING] = 0.0;
            }
        }
        if self.decim_left == 0 {
            return delayed;
        }
        self.decim_left -= 1;
        // `self.h` has even length (LIMIT_TAPS - 1 = 56) and is symmetric (`h[k] == h[N-1-k]`),
        // so folding cuts the multiplies in half.
        #[allow(clippy::items_after_statements)]
        const LEN: usize = LIMIT_TAPS - 1;
        #[allow(clippy::items_after_statements)]
        const HALF: usize = LEN / 2;
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{
                vaddq_f64, vaddvq_f64, vdupq_n_f64, vextq_f64, vfmaq_f64, vld1q_f64,
            };
            let hp = self.h.as_ptr();
            let vp = self
                .rho
                .as_ptr()
                .wrapping_add(rpos + LIMIT_OVERSAMPLING - 1);
            // SAFETY: NEON (`float64x2_t`) is mandatory on aarch64; `HALF == 28` is a
            // multiple of 4 and `vp..vp+LEN` fits in the doubled `rho` ring.
            let sum = unsafe {
                let mut s0 = vdupq_n_f64(0.0);
                let mut s1 = vdupq_n_f64(0.0);
                let mut k = 0usize;
                while k < HALF {
                    let lo0 = vld1q_f64(vp.add(k));
                    let hi0 = vld1q_f64(vp.add(LEN - 2 - k));
                    let hi0_rev = vextq_f64::<1>(hi0, hi0);
                    s0 = vfmaq_f64(s0, vld1q_f64(hp.add(k)), vaddq_f64(lo0, hi0_rev));
                    let lo1 = vld1q_f64(vp.add(k + 2));
                    let hi1 = vld1q_f64(vp.add(LEN - 4 - k));
                    let hi1_rev = vextq_f64::<1>(hi1, hi1);
                    s1 = vfmaq_f64(s1, vld1q_f64(hp.add(k + 2)), vaddq_f64(lo1, hi1_rev));
                    k += 4;
                }
                vaddvq_f64(vaddq_f64(s0, s1))
            };
            delayed + sum
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let v = &self.rho[rpos + LIMIT_OVERSAMPLING - 1..rpos + LIMIT_OVERSAMPLING - 1 + LEN];
            let mut s0 = 0.0;
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            let mut s3 = 0.0;
            let mut k = 0;
            while k + 4 <= HALF {
                s0 = self.h[k].mul_add(v[k] + v[LEN - 1 - k], s0);
                s1 = self.h[k + 1].mul_add(v[k + 1] + v[LEN - 2 - k], s1);
                s2 = self.h[k + 2].mul_add(v[k + 2] + v[LEN - 3 - k], s2);
                s3 = self.h[k + 3].mul_add(v[k + 3] + v[LEN - 4 - k], s3);
                k += 4;
            }
            while k < HALF {
                s0 = self.h[k].mul_add(v[k] + v[LEN - 1 - k], s0);
                k += 1;
            }
            delayed + ((s0 + s1) + (s2 + s3))
        }
    }

    /// Limits one sample; the output is [`LIMIT_DELAY`] samples late.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let pos = if self.hist_pos == 0 {
            HIST_RING - 1
        } else {
            self.hist_pos - 1
        };
        self.hist_pos = pos;
        self.hist[pos] = x;
        self.hist[pos + HIST_RING] = x;
        if x.abs() > self.quiet {
            if self.interp_left == 0 {
                // Resuming: the ADAA's previous point is the last oversampled input.
                let u0 = self.interp(LIMIT_OVERSAMPLING - 1, 1);
                self.knee.set_prev(u0);
            }
            self.interp_left = LIMIT_SPAN;
        }
        let delayed = self.hist[pos + LIMIT_DELAY];
        if self.interp_left == 0 && self.decim_left == 0 {
            return delayed;
        }
        let rpos = if self.rho_pos >= LIMIT_OVERSAMPLING {
            self.rho_pos - LIMIT_OVERSAMPLING
        } else {
            self.rho_pos + RHO_RING - LIMIT_OVERSAMPLING
        };
        self.rho_pos = rpos;
        if self.interp_left > 0 {
            self.interp_left -= 1;
            for p in 0..LIMIT_OVERSAMPLING {
                let u = self.interp(p, 0);
                let r = self.knee.process(u) - u;
                let idx = rpos + (LIMIT_OVERSAMPLING - 1 - p);
                self.rho[idx] = r;
                self.rho[idx + RHO_RING] = r;
                if r != 0.0 {
                    self.decim_left = LIMIT_SPAN + 1;
                }
            }
        } else {
            for k in 0..LIMIT_OVERSAMPLING {
                self.rho[rpos + k] = 0.0;
                self.rho[rpos + k + RHO_RING] = 0.0;
            }
        }
        if self.decim_left == 0 {
            return delayed;
        }
        self.decim_left -= 1;
        // The newest oversampled sample is phase OS − 1 (index 0); the decimated output
        // takes phase 0 of this sample, index OS − 1, as its newest tap.
        let r = self
            .h
            .iter()
            .zip(&self.rho[rpos + LIMIT_OVERSAMPLING - 1..])
            .fold(0.0, |a, (c, v)| c.mul_add(*v, a));
        delayed + r
    }
}

/// Drawn VCA parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VcaParams {
    /// Coupling capacitor (10 µF electrolytic, ±20 %), F.
    pub c_couple: f64,
    /// Series resistor (4.7 k), Ω.
    pub r_couple: f64,
    /// On-chip resistance of the gain-set input, Ω.
    pub r_pin: f64,
    /// DC level of the gain-set input, V.
    pub v_pin: f64,
    /// Linear input range (linearising-diode bias), A.
    pub i_lin: f64,
    /// Output current per input current at full gain (the current gain of the core).
    pub g_max: f64,
    /// Emitter-area mismatch of the linearising pair (as an offset in atanh units).
    pub mismatch: f64,
    /// Control onset and full-gain voltages, V.
    pub v_onset: f64,
    /// See `v_onset`.
    pub v_full: f64,
    /// Control feedthrough at full gain (DC output current step), A.
    pub feedthrough: f64,
    /// Residual signal feedthrough at zero gain (relative).
    pub floor: f64,
    /// Pan stage centre voltage, V, and its slope in units of V_T at 20 °C.
    pub pan_center: f64,
    /// See `pan_center`.
    pub pan_slope: f64,
    /// Equivalent core current for output shot noise at full gain, A.
    pub i_noise: f64,
    /// [`Headroom::Analog`]: output-current ceiling, A, and knee onset relative to it.
    pub limit_ceiling: f64,
    /// See `limit_ceiling`.
    pub limit_onset: f64,
}

impl VcaParams {
    /// Draws a unit.
    #[must_use]
    pub fn draw(d: &mut Draw) -> Self {
        let vt0 = thermal_voltage(T_REF_CURTIS);
        Self {
            c_couple: d.passive(10e-6, 0.2),
            r_couple: d.passive(4.7e3, 0.05),
            r_pin: d.relative(2.8e3, 0.08, Some(0.2)),
            // ASSUMPTION: gain-set input DC level as the CEM3396 gain-set pin (+1.3 V).
            v_pin: d.relative(1.3, 0.05, None),
            // ASSUMPTION: linear range set by the 400 µA maximum output current.
            i_lin: d.relative(450e-6, 0.08, None),
            // ASSUMPTION: the core's current gain at full control is 0.5. No data sheet
            // gives it. The AS3397's two figures (±150 µA at 4.7 k, ±400 µA at 0 Ω) fix
            // only the on-chip resistance (2.8 k) and the product of filter-output swing
            // and gain (1.13 V); with the CEM3396's 2.6 V p-p full-scale swing and a
            // resonant overshoot of ≈ +5 dB on a full-level pulse at mid resonance they
            // give 0.49. Unity gain (the earlier assumption) made the factory programs
            // overload the codec's ADC1 by up to 5 dB, which the real instrument, whose
            // panel clip LED watches ADC1, does not do; with 0.5 the hottest of bank 1
            // programs 1–8 (program 1's right voice) peaks at −0.4 dBFS.
            // Not drawn (spread unknown), so every seed keeps its other components.
            g_max: 0.5,
            mismatch: d.offset(0.01, None),
            v_onset: 0.30 + d.offset(0.04, Some(0.1)),
            v_full: d.relative(4.5, 0.03, Some(0.11)),
            feedthrough: d.signed_typ(0.3e-6, 2e-6),
            floor: 1e-5,
            pan_center: 2.33 + d.offset(0.05, None),
            // 0.15 V → 99 % to VCA_L, 4.5 V → 99 % to VCA_R.
            pan_slope: 4.6 / (2.33 - 0.15) * vt0,
            // −96 dB re a full-scale output (a 2.6 V p-p square through 7.5 k at current
            // gain 0.5: ≈ 87 µA, ≈ 53 µA rms for a sine of that peak) in 20 kHz ⇒
            // 6 pA/√Hz ⇒ 2qI with I ≈ 112 µA.
            i_noise: 112e-6,
            // Not drawn (see the module docs).
            limit_ceiling: HEADROOM_CEILING_A,
            limit_onset: HEADROOM_ONSET,
        }
    }
}

/// VCA output currents.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VcaOut {
    /// Current out of pin 26 (VCA_L), A ([`LIMIT_DELAY`] samples late with
    /// [`Headroom::Analog`]).
    pub left: f64,
    /// Current out of pin 27 (VCA_R), A.
    pub right: f64,
    /// Input current into the gain-set pin, A.
    pub input: f64,
}

/// The VCA with its coupling network.
#[derive(Debug, Clone)]
pub struct Vca {
    p: VcaParams,
    vt: f64,
    decay: f64,
    v_c: f64,
    gain_key: u64,
    gain_v: f64,
    gain: f64,
    pan_key: u64,
    pan_v: f64,
    pan_l: f64,
    inv_r_in: f64,
    inv_i_lin: f64,
    norm: f64,
    sigma: f64,
    /// `tanh(mismatch)`: the core's output at zero input.
    core_zero: f64,
    precision: Precision,
    /// The output limit, when the staging is [`Headroom::Analog`].
    limit: Option<Box<OversampledLimit>>,
    /// Control voltage below which the gain is under [`crate::vca_gate::CLOSED_GAIN`].
    v_closed: f64,
    /// Cached `(gain, sigma * sqrt(i_noise * gain + 5e-6))` for [`Precision::Fast`].
    noise_gain_v: f64,
    noise_amp: f64,
}

impl Vca {
    /// A VCA at sample rate `fs`, chip temperature `t_k`; `noise` enables shot noise.
    #[must_use]
    pub fn new(p: VcaParams, fs: f64, t_k: f64, noise: bool) -> Self {
        let tau = p.c_couple * (p.r_couple + p.r_pin);
        let mut v = Self {
            p,
            vt: thermal_voltage(t_k),
            decay: (-1.0 / (fs * tau)).det_exp(),
            // Start with the coupling capacitor charged to the quiescent difference.
            v_c: 2.6 - p.v_pin,
            gain_key: u64::MAX,
            gain_v: f64::NAN,
            gain: 0.0,
            pan_key: u64::MAX,
            pan_v: f64::NAN,
            pan_l: 1.0,
            inv_r_in: 1.0 / (p.r_couple + p.r_pin),
            inv_i_lin: 1.0 / p.i_lin,
            norm: 1.0,
            sigma: if noise {
                sample_sigma(2.0 * ELEMENTARY_CHARGE, fs)
            } else {
                0.0
            },
            core_zero: p.mismatch.det_tanh(),
            precision: Precision::Reference,
            limit: Some(Box::new(OversampledLimit::new(
                p.limit_ceiling * p.limit_onset,
                p.limit_ceiling,
            ))),
            v_closed: 0.0,
            noise_gain_v: f64::NAN,
            noise_amp: 0.0,
        };
        v.norm = 1.0 / v.raw_gain(5.0);
        v.v_closed = v.solve_closed();
        v
    }

    /// The control voltage at which the gain falls to the closed threshold (the gain law
    /// is monotonic; bisection to 1 µV).
    fn solve_closed(&self) -> f64 {
        let (mut lo, mut hi) = (-1.0, self.p.v_full);
        while hi - lo > 1e-6 {
            let mid = 0.5 * (lo + hi);
            if self.raw_gain(mid) < crate::vca_gate::CLOSED_GAIN {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    }

    /// Control voltage below which the VCA counts as closed (gain under
    /// [`crate::vca_gate::CLOSED_GAIN`]).
    #[must_use]
    pub const fn closed_below(&self) -> f64 {
        self.v_closed
    }

    /// The input current the next [`Vca::step`] with filter-output voltage `v_in` will
    /// see, A.
    #[must_use]
    pub fn input_current(&self, v_in: f64) -> f64 {
        let p = &self.p;
        (v_in - p.v_pin - self.v_c) / (p.r_couple + p.r_pin)
    }

    /// Sets the chip temperature.
    pub fn set_temperature(&mut self, t_k: f64) {
        self.vt = thermal_voltage(t_k);
        self.norm = 1.0;
        self.norm = 1.0 / self.raw_gain(5.0);
        self.v_closed = self.solve_closed();
        self.gain_key = u64::MAX;
        self.gain_v = f64::NAN;
        self.pan_key = u64::MAX;
        self.pan_v = f64::NAN;
    }

    /// Selects the numerics (see [`Precision`]); the reference by default.
    pub const fn set_precision(&mut self, precision: Precision) {
        self.precision = precision;
    }

    /// Selects the output staging (see [`Headroom`]); [`Headroom::Analog`] by default.
    pub fn set_headroom(&mut self, headroom: Headroom) {
        let p = &self.p;
        self.limit = (headroom == Headroom::Analog).then(|| {
            Box::new(OversampledLimit::new(
                p.limit_ceiling * p.limit_onset,
                p.limit_ceiling,
            ))
        });
    }

    /// The output staging in use.
    #[must_use]
    pub const fn headroom(&self) -> Headroom {
        if self.limit.is_some() {
            Headroom::Analog
        } else {
            Headroom::Stock
        }
    }

    /// Drawn parameters.
    #[must_use]
    pub const fn params(&self) -> &VcaParams {
        &self.p
    }

    fn raw_gain(&self, v: f64) -> f64 {
        let p = &self.p;
        if self.precision == Precision::Fast {
            let x = self.vt * fast_softplus((v - p.v_onset) / self.vt) / (p.v_full - p.v_onset);
            let den = if x <= 0.15 {
                1.0
            } else if x >= 1e10 {
                x
            } else {
                let x2 = x * x;
                let x4 = x2 * x2;
                let x8 = x4 * x4;
                x8.mul_add(x8, 1.0).sqrt().sqrt().sqrt().sqrt()
            };
            self.norm * x / den
        } else {
            let x = self.vt * softplus((v - p.v_onset) / self.vt) / (p.v_full - p.v_onset);
            self.norm * x / x.powi(16).det_ln_1p().mul_add(1.0 / 16.0, 0.0).det_exp()
        }
    }

    /// Current gain at control voltage `v` (0..≈1).
    #[must_use]
    pub fn gain(&self, v: f64) -> f64 {
        self.raw_gain(v) + self.p.floor
    }

    /// Advances one sample with filter-output pin voltage `v_in`, gain CV `v_gain`, pan
    /// CV `v_pan` and a unit noise sample `z`.
    pub fn step(&mut self, v_in: f64, v_gain: f64, v_pan: f64, z: f64) -> VcaOut {
        self.step_scaled(v_in, v_gain, 1.0, v_pan, z)
    }

    /// As [`Vca::step`], with the gain multiplied by `scale` (0 gives exactly zero gain:
    /// no residual signal or control feedthrough; see [`crate::vca_gate`]).
    pub fn step_scaled(
        &mut self,
        v_in: f64,
        v_gain: f64,
        scale: f64,
        v_pan: f64,
        z: f64,
    ) -> VcaOut {
        let fast = self.precision == Precision::Fast;
        if v_gain.to_bits() != self.gain_key {
            self.gain_key = v_gain.to_bits();
            if !(fast && (v_gain - self.gain_v).abs() < 1e-5) {
                self.gain_v = v_gain;
                self.gain = self.gain(v_gain);
            }
        }
        if v_pan.to_bits() != self.pan_key {
            self.pan_key = v_pan.to_bits();
            if !(fast && (v_pan - self.pan_v).abs() < 1e-5) {
                self.pan_v = v_pan;
                let arg = -(v_pan - self.p.pan_center) * self.p.pan_slope / self.vt;
                self.pan_l = if fast {
                    fast_logistic(arg)
                } else {
                    logistic(arg)
                };
            }
        }
        let p = &self.p;
        let target = v_in - p.v_pin;
        let i_in = if fast {
            (target - self.v_c) * self.inv_r_in
        } else {
            (target - self.v_c) / (p.r_couple + p.r_pin)
        };
        // Coupling capacitor: exact first-order response to the held input.
        self.v_c = target + (self.v_c - target) * self.decay;
        // Predistorted multiplier core.
        let x = if fast {
            i_in * self.inv_i_lin
        } else {
            i_in / p.i_lin
        };
        let core = if self.limit.is_some() {
            let a = (x * 0.999_999).clamp(-10.0, 10.0);
            if self.core_zero == 0.0 {
                a
            } else {
                (a + self.core_zero) / a.mul_add(self.core_zero, 1.0) - self.core_zero
            }
        } else if self.precision == Precision::Fast {
            let ax = x.abs();
            let xs = if ax <= 0.02 {
                x
            } else if ax >= 1e10 {
                x.signum()
            } else {
                let x2 = ax * ax;
                let x6 = x2 * x2 * x2;
                x / (1.0 + x6).det_cbrt().sqrt()
            };
            let a = xs * 0.999_999;
            // tanh(atanh(a) + m) = (a + tanh m)/(1 + a·tanh m), without the two
            // transcendental calls.
            (a + self.core_zero) / a.mul_add(self.core_zero, 1.0) - self.core_zero
        } else {
            let xs = x / x
                .abs()
                .powi(6)
                .det_ln_1p()
                .mul_add(1.0 / 6.0, 0.0)
                .det_exp();
            let a = xs * 0.999_999;
            (a.det_atanh() + p.mismatch).det_tanh() - self.core_zero
        };
        let gain = self.gain * scale;
        let mut i_out = (p.i_lin * p.g_max).mul_add(core, p.feedthrough) * gain;
        if self.sigma > 0.0 {
            if fast {
                if (gain - self.noise_gain_v).abs() > 1e-5 {
                    self.noise_gain_v = gain;
                    self.noise_amp = self.sigma * (p.i_noise * gain + 5e-6).sqrt();
                }
                i_out += z * self.noise_amp;
            } else {
                i_out += z * self.sigma * (p.i_noise * gain + 5e-6).sqrt();
            }
        }
        if let Some(l) = &mut self.limit {
            i_out = if fast {
                l.process_fast(i_out)
            } else {
                l.process(i_out)
            };
        }
        VcaOut {
            left: i_out * self.pan_l,
            right: i_out * (1.0 - self.pan_l),
            input: i_in,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::tolerance::Tolerances;

    fn vca() -> Vca {
        let mut d = Draw::new(Rng::new(4), Tolerances::nominal());
        Vca::new(VcaParams::draw(&mut d), 384_000.0, T_REF_CURTIS, false)
    }

    #[test]
    fn gain_law() {
        let v = vca();
        assert!((v.gain(5.0) - 1.0).abs() < 1e-4);
        assert!(20.0 * v.gain(0.15).det_log10() < -88.0, "{}", v.gain(0.15));
        let mid = v.gain(2.4) / v.gain(4.0);
        let lin = (2.4 - 0.3) / (4.0 - 0.3);
        assert!((mid / lin - 1.0).abs() < 0.02, "{mid} vs {lin}");
    }

    #[test]
    fn pan_at_zero_volts_routes_to_pin_26() {
        let mut v = vca();
        // The default staging's output is LIMIT_DELAY samples late.
        let o = (0..=LIMIT_DELAY)
            .map(|_| v.step(2.0, 5.0, 0.0, 0.0))
            .last()
            .unwrap();
        assert!(o.right.abs() < 0.01 * o.left.abs(), "{o:?}");
    }
}
