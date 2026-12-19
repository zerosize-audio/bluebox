//! Four-pole voltage-controlled low-pass filter: an OTA-C cascade with an uncompensated
//! exponential current generator, a resonance VCA feeding the output back to the input,
//! input-level compensation, and the external pole capacitors including the instrument's
//! transistor-switched 2/4-pole arrangement.
//!
//! # Topology and evidence
//!
//! The CEM3396 block diagram shows four "ΔGm" cells, each loading one grounded external
//! capacitor, one exponential generator for all four, and a resonance VCA summing into
//! the input. The data sheet's scale tempco (+3300 ppm/°C) is that of a bare kT/q
//! expo converter, and its external-signal note (coupling capacitor 0.03·Ca per volt
//! p-p) puts the cell signal level at ~30 mV p-p — bare bipolar differential pairs
//! (`i = I·tanh(v_d/2V_T)`). The last cell is marked "70×" and its capacitor is 1/70 of
//! the others (430–560 pF against 33 nF); the model reads it as an integrator with a
//! 1/70 feedback divider (DC gain 70, same pole when `C_D = C_A/70`). Together with a
//! unipolar waveform of 37 mV at the cells this reproduces the data sheet's gain-set DC
//! levels (+2.6 V → 0 V) exactly.
//!
//! The cell model is kept behind [`Cell`] so a ladder or a linearised OTA can be dropped
//! in if better evidence turns up.
//!
//! # Frequency control: sense, scale and offset
//!
//! A *higher* voltage on the FREQ pin gives a *lower* cutoff. The instrument's factory
//! calibration targets (self-oscillation at 415.3, 1046.5 and 2637 Hz for +0.830, +0.118
//! and −0.591 V, 4-pole, RES +5 V) and its control range (clamped at −2.5 V for the top of
//! the range) only make sense with this sense, and the data sheet's −2.5…+5 V CV range
//! then spans ≈ 30 kHz down to a few hertz, the audio band its 12–14 octave sweep
//! describes. The model reads it as the pin's attenuator driving the *reference* side of
//! the expo pair: `I = I_ref·exp(−V_FREQ·a/V_T)`. ASSUMPTION: which base the attenuator
//! reaches is not documented; only the sign is fixed by the evidence. The scale is still a
//! bare kT/q law (+3300 ppm/°C), so the sign changes nothing in the tempco.
//!
//! The scale stays the data sheet's 0.50 V/oct at 20 °C. In the instrument the chip runs
//! at ≈ 39 °C (25 °C ambient plus ≈ 14 K self-heating), where kT/q makes it
//! 0.50 × 312.6/293.2 = 0.533 V/oct, the slope of the calibration targets (one unit's
//! other side shows 0.546, within the drawn spread).
//!
//! The offset is fitted to the same targets with a nominal unit, warm. The oscillation
//! sits ≈ 0.4 octave below the small-signal pole frequency at RES +5 V: the loop gain is
//! then 1.26× the oscillation threshold, the feedback pair limits the amplitude, and the
//! first cells (bare pairs, see above) are driven into slewing, which adds phase lag. The
//! fit gives a pole frequency of 1.59 kHz at 0 V and 20 °C; the −3 dB point of four equal
//! poles is 0.435× that, 692 Hz, which matches the data sheet's "700 Hz typ at 0 V" when
//! that figure is read as the filter's −3 dB frequency.
//!
//! The filter-FM current is generated on the chip from converter A and summed on the
//! signal side of the expo pair, so the external pin's inversion does not reach it: a
//! rising slope still raises the cutoff. ASSUMPTION: the firmware constrains only the
//! FM depth (none at the −0.23 V it writes for "off", linear in volts above), not its
//! polarity, which only decides whether the cutoff peaks at the ramp's top or bottom.
//!
//! # Resonance feedback and input compensation
//!
//! The resonance VCA is a differential pair whose output current sums into the first
//! cell's input. Its bases see the output (through the last cell's 1/70 divider) and the
//! filter input (after the pin-15 divider). It therefore amplifies `y − x`, not `y`:
//!
//! `u = x − k·V_L·tanh((y − c·x)/V_L)`, linearised `u = (1 + c·k)·x − k·y`.
//!
//! This is the data sheet's constant pass-band level under resonance (the `(1 + k)`
//! input compensation), with no separate input amplifier. It also makes the loop DC-free:
//! every cell has unity DC gain (the last one ×70 behind its 1/70 divider), so at DC
//! `y = x` and the pair sits at its balance point whatever DC the input carries.
//!
//! The DC matters in the instrument. With both oscillator levels at 0, the balance CV
//! (−2.93 V) selects converter B, whose CT pin is grounded and whose pulse width pin is
//! tied to +5 V, so its pulse is permanently on. That full-scale DC (≈ +0.35 V at pin 15,
//! ≈ 37 mV at the cells, 1.4 V_T) is apparently deliberate: the balance then acts as a
//! level control about a fixed DC reference rather than shifting the output's DC. Both
//! the manual's "self-oscillates with the oscillators off" and the factory filter
//! calibration (which runs in exactly this state and needs the comparator to toggle)
//! require self-oscillation there. Feeding back `y` alone (the earlier model) puts that
//! DC across the feedback pair, whose `tanh` slope then drops by sech²(37 mV/V_L): a 2V_T
//! linear range loses ≈ 40 % of its incremental gain, the loop gain falls below the
//! oscillation threshold at RES +5 V, and any pin-15 DC above ≈ 0.25 V killed the
//! oscillation. No coupling capacitor is needed or implied: the DC leaves the filter
//! output unchanged (the gain-set figure, +2.6 V with no input and 0 V with full-scale
//! DC, holds at any resonance, to within the compensation mismatch).
//!
//! # Drive and swing limits
//!
//! The cells are bare pairs, so the filter distorts where their differential inputs are
//! large: near and above the pole, and in the first cell, whose input carries the
//! resonance pair's `(1 + c·k)` input compensation. One analog oscillator at full scale
//! (±175 mV at pin 15, ±19 mV at the cells) stays below 0.1 % THD; the whole mix with
//! DAC2 at full scale (≈ ±0.4 V) passes 0.4 %, and loud inputs squelch the resonant peak
//! (+24 dB small-signal against +9 dB at full scale, RES 3.9 V). The pin-15 level plan
//! is set by [`R_MIX_SOURCE`].
//!
//! The last (×70) cell's output node swings volts. Its buffer limits the output pin at
//! [`FilterParams::out_rails`], outside the loop, but the node itself is limited by the
//! cell's own compliance ([`FilterParams::cell4_rails`]), and that limit is inside the
//! loop: a hot, resonant input then clips the node that the resonance pair reads, as
//! the chip's does. The clamp is a soft diode law (`CELL4_SOFT` wide, strong enough to
//! absorb the cell's whole tail current) included in the Newton Jacobian; its θ follows
//! the clamp's conductance so a clamped node is not left ringing by the trapezoidal
//! rule.
//!
//! # Numerics
//!
//! Each node is advanced with the θ-method (trapezoidal, θ = ½, for cells whose pole is
//! below the sample rate; θ → 1 for the stiff floating-capacitor cells of the 2-pole
//! mode, which keeps them L-stable). The switched capacitors' bottom plates are
//! eliminated locally, so every cell becomes `E·v − R = hθ·f(v, x)`. Newton on the
//! whole loop then needs only an O(N) back-substitution per iteration (the classic
//! zero-delay-feedback resolution, but with the exact device Jacobian), typically two
//! iterations per sample.

use crate::bjt::{BjtModel, Q2N3904};
use crate::filter_models::AltFilterState;
pub use crate::filter_models::FilterType;
use crate::physics::{
    ELEMENTARY_CHARGE, T_REF_CURTIS, fast_logistic, fast_softplus, sample_sigma, softplus,
    thermal_voltage,
};
use crate::precision::Precision;
use crate::tolerance::Draw;
use bluebox_math::Det as _;

/// Chebyshev degree-11 odd minimax polynomial coefficients for `tanh(x)` on `[-0.65, 0.65]`
/// (max error `< 3.5e-9`, zero divisions).
const TANH_P0: f64 = 9.999_999_938_484_44e-1;
const TANH_P1: f64 = -3.333_322_825_276_861e-1;
const TANH_P2: f64 = 1.333_039_599_723_321_6e-1;
const TANH_P3: f64 = -5.366_401_975_872_648e-2;
const TANH_P4: f64 = 2.041_179_989_876_155_3e-2;
const TANH_P5: f64 = -5.465_067_507_765_295e-3;

/// Fast `tanh(x)`: division-free Chebyshev degree-11 for `|x| <= 0.65` (`< 3.5e-9`),
/// direct Padé `[7/6]` for `0.65 < |x| <= 2.0` (`< 1.1e-8`), and Padé `[7/6]` on `x/2`
/// with angle doubling for `|x| > 2.0` (`< 1.6e-8` everywhere).
#[inline]
pub(crate) fn fast_tanh(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 0.65 {
        let s = x * x;
        x * s.mul_add(
            s.mul_add(
                s.mul_add(s.mul_add(s.mul_add(TANH_P5, TANH_P4), TANH_P3), TANH_P2),
                TANH_P1,
            ),
            TANH_P0,
        )
    } else if ax <= 2.0 {
        let x2 = x * x;
        let num = x * x2.mul_add(x2.mul_add(x2 + 378.0, 17325.0), 135_135.0);
        let den = x2.mul_add(x2.mul_add(x2.mul_add(28.0, 3150.0), 62370.0), 135_135.0);
        num / den
    } else {
        let xc = x.clamp(-11.0, 11.0);
        let u = xc * 0.5;
        let u2 = u * u;
        let num = u * u2.mul_add(u2.mul_add(u2 + 378.0, 17325.0), 135_135.0);
        let den = u2.mul_add(u2.mul_add(u2.mul_add(28.0, 3150.0), 62370.0), 135_135.0);
        (2.0 * num * den) / den.mul_add(den, num * num)
    }
}

/// Fast `tan(x) / x` on `[0, 0.45 * π]` using Padé `[6/6]` in `x²` (max relative error
/// `< 3.8e-9`, exact `1.0` at `x = 0`, single division).
#[inline]
pub(crate) fn fast_tan_ratio(x: f64) -> f64 {
    let s = x * x;
    let num = s.mul_add(s.mul_add(378.0 - s, -17_325.0), 135_135.0);
    let den = s.mul_add(s.mul_add(s.mul_add(-28.0, 3_150.0), -62_370.0), 135_135.0);
    num / den
}

/// Fast `tan(x)` on `[0, 0.45 * π]` (max relative error `< 3.8e-9`).
#[inline]
pub(crate) fn fast_tan(x: f64) -> f64 {
    x * fast_tan_ratio(x)
}

/// High-accuracy zero-`libm` `eˣ` (Cody–Waite range reduction + degree-9 Taylor on
/// `[-ln2/2, ln2/2]`, max relative error `< 1e-11`).
#[inline]
pub(crate) fn fast_exp_hi(x: f64) -> f64 {
    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    const LN2_HI: f64 = 0.693_147_180_369_123_8;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    if x < -708.0 {
        return 0.0;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    let kf = (x * INV_LN2).round();
    #[allow(clippy::cast_possible_truncation)]
    let k = kf as i64;
    let r = (-kf).mul_add(LN2_LO, (-kf).mul_add(LN2_HI, x));
    let p = r
        .mul_add(
            r.mul_add(
                r.mul_add(
                    r.mul_add(
                        r.mul_add(
                            r.mul_add(
                                r.mul_add(
                                    r.mul_add(1.0 / 362_880.0, 1.0 / 40_320.0),
                                    1.0 / 5_040.0,
                                ),
                                1.0 / 720.0,
                            ),
                            1.0 / 120.0,
                        ),
                        1.0 / 24.0,
                    ),
                    1.0 / 6.0,
                ),
                0.5,
            ),
            1.0,
        )
        .mul_add(r, 1.0);
    #[allow(clippy::cast_sign_loss)]
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    p * scale
}

/// Four-lane `fast_tanh` using 2-wide NEON `float64x2_t` on aarch64.
#[inline]
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_lines)]
pub(crate) fn fast_tanh_4(x: [f64; 4]) -> [f64; 4] {
    let max_a = x[0].abs().max(x[1].abs()).max(x[2].abs()).max(x[3].abs());
    if max_a <= 0.65 {
        use std::arch::aarch64::{vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vst1q_f64};
        // SAFETY: NEON (`float64x2_t`) is mandatory on aarch64; `x`/`out` have length 4.
        unsafe {
            let p0 = vdupq_n_f64(TANH_P0);
            let p1 = vdupq_n_f64(TANH_P1);
            let p2 = vdupq_n_f64(TANH_P2);
            let p3 = vdupq_n_f64(TANH_P3);
            let p4 = vdupq_n_f64(TANH_P4);
            let p5 = vdupq_n_f64(TANH_P5);
            let x0 = vld1q_f64(x.as_ptr());
            let x1 = vld1q_f64(x.as_ptr().add(2));
            let s0 = vmulq_f64(x0, x0);
            let s1 = vmulq_f64(x1, x1);
            let r0 = vmulq_f64(
                x0,
                vfmaq_f64(
                    p0,
                    s0,
                    vfmaq_f64(
                        p1,
                        s0,
                        vfmaq_f64(p2, s0, vfmaq_f64(p3, s0, vfmaq_f64(p4, s0, p5))),
                    ),
                ),
            );
            let r1 = vmulq_f64(
                x1,
                vfmaq_f64(
                    p0,
                    s1,
                    vfmaq_f64(
                        p1,
                        s1,
                        vfmaq_f64(p2, s1, vfmaq_f64(p3, s1, vfmaq_f64(p4, s1, p5))),
                    ),
                ),
            );
            let mut out = [0.0; 4];
            vst1q_f64(out.as_mut_ptr(), r0);
            vst1q_f64(out.as_mut_ptr().add(2), r1);
            out
        }
    } else if max_a <= 2.0 {
        use std::arch::aarch64::{
            vdivq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vst1q_f64,
        };
        // SAFETY: NEON (`float64x2_t`) is mandatory on all aarch64 targets, and
        // `x`/`out` are 4-element `f64` arrays valid for two 2-lane loads/stores.
        unsafe {
            let c135 = vdupq_n_f64(135_135.0);
            let c17325 = vdupq_n_f64(17325.0);
            let c378 = vdupq_n_f64(378.0);
            let c62370 = vdupq_n_f64(62370.0);
            let c3150 = vdupq_n_f64(3150.0);
            let c28 = vdupq_n_f64(28.0);
            let one = vdupq_n_f64(1.0);

            let x0 = vld1q_f64(x.as_ptr());
            let x1 = vld1q_f64(x.as_ptr().add(2));
            let s0 = vmulq_f64(x0, x0);
            let s1 = vmulq_f64(x1, x1);

            let n0 = vmulq_f64(
                x0,
                vfmaq_f64(c135, s0, vfmaq_f64(c17325, s0, vfmaq_f64(c378, s0, one))),
            );
            let d0 = vfmaq_f64(c135, s0, vfmaq_f64(c62370, s0, vfmaq_f64(c3150, s0, c28)));
            let n1 = vmulq_f64(
                x1,
                vfmaq_f64(c135, s1, vfmaq_f64(c17325, s1, vfmaq_f64(c378, s1, one))),
            );
            let d1 = vfmaq_f64(c135, s1, vfmaq_f64(c62370, s1, vfmaq_f64(c3150, s1, c28)));

            let r0 = vdivq_f64(n0, d0);
            let r1 = vdivq_f64(n1, d1);
            let mut out = [0.0; 4];
            vst1q_f64(out.as_mut_ptr(), r0);
            vst1q_f64(out.as_mut_ptr().add(2), r1);
            out
        }
    } else {
        use std::arch::aarch64::{
            vdivq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmaxq_f64, vminq_f64, vmulq_f64,
            vst1q_f64,
        };
        // SAFETY: NEON (`float64x2_t`) is mandatory on all aarch64 targets, and
        // `x`/`out` are 4-element `f64` arrays valid for two 2-lane loads/stores.
        unsafe {
            let lo = vdupq_n_f64(-11.0);
            let hi = vdupq_n_f64(11.0);
            let half = vdupq_n_f64(0.5);
            let two = vdupq_n_f64(2.0);
            let one = vdupq_n_f64(1.0);
            let c135 = vdupq_n_f64(135_135.0);
            let c17325 = vdupq_n_f64(17325.0);
            let c378 = vdupq_n_f64(378.0);
            let c62370 = vdupq_n_f64(62370.0);
            let c3150 = vdupq_n_f64(3150.0);
            let c28 = vdupq_n_f64(28.0);

            let x0 = vminq_f64(vmaxq_f64(vld1q_f64(x.as_ptr()), lo), hi);
            let x1 = vminq_f64(vmaxq_f64(vld1q_f64(x.as_ptr().add(2)), lo), hi);
            let u0 = vmulq_f64(x0, half);
            let u1 = vmulq_f64(x1, half);
            let s0 = vmulq_f64(u0, u0);
            let s1 = vmulq_f64(u1, u1);

            let n0 = vmulq_f64(
                u0,
                vfmaq_f64(c135, s0, vfmaq_f64(c17325, s0, vfmaq_f64(c378, s0, one))),
            );
            let d0 = vfmaq_f64(c135, s0, vfmaq_f64(c62370, s0, vfmaq_f64(c3150, s0, c28)));
            let n1 = vmulq_f64(
                u1,
                vfmaq_f64(c135, s1, vfmaq_f64(c17325, s1, vfmaq_f64(c378, s1, one))),
            );
            let d1 = vfmaq_f64(c135, s1, vfmaq_f64(c62370, s1, vfmaq_f64(c3150, s1, c28)));

            let num0 = vmulq_f64(vmulq_f64(two, n0), d0);
            let den0 = vfmaq_f64(vmulq_f64(n0, n0), d0, d0);
            let num1 = vmulq_f64(vmulq_f64(two, n1), d1);
            let den1 = vfmaq_f64(vmulq_f64(n1, n1), d1, d1);

            let r0 = vdivq_f64(num0, den0);
            let r1 = vdivq_f64(num1, den1);
            let mut out = [0.0; 4];
            vst1q_f64(out.as_mut_ptr(), r0);
            vst1q_f64(out.as_mut_ptr().add(2), r1);
            out
        }
    }
}

#[inline]
#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn fast_tanh_4(x: [f64; 4]) -> [f64; 4] {
    [
        fast_tanh(x[0]),
        fast_tanh(x[1]),
        fast_tanh(x[2]),
        fast_tanh(x[3]),
    ]
}

/// Four-lane reciprocal `1.0 / d` using 2-wide NEON `fdiv.2d` on aarch64.
#[inline]
#[cfg(target_arch = "aarch64")]
pub(crate) fn recip_4(d: [f64; 4]) -> [f64; 4] {
    use std::arch::aarch64::{vdivq_f64, vdupq_n_f64, vld1q_f64, vst1q_f64};
    // SAFETY: NEON (`float64x2_t`) is mandatory on aarch64; arrays have length 4.
    unsafe {
        let one = vdupq_n_f64(1.0);
        let r0 = vdivq_f64(one, vld1q_f64(d.as_ptr()));
        let r1 = vdivq_f64(one, vld1q_f64(d.as_ptr().add(2)));
        let mut out = [0.0; 4];
        vst1q_f64(out.as_mut_ptr(), r0);
        vst1q_f64(out.as_mut_ptr().add(2), r1);
        out
    }
}

#[inline]
#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn recip_4(d: [f64; 4]) -> [f64; 4] {
    [1.0 / d[0], 1.0 / d[1], 1.0 / d[2], 1.0 / d[3]]
}

/// The transconductance cell law: output current for differential input `vd`, tail
/// current `i_tail`, thermal voltage `vt`. Returns (current, ∂current/∂vd).
pub trait Cell: std::fmt::Debug {
    /// Output current and incremental transconductance.
    fn current(&self, vd: f64, i_tail: f64, vt: f64) -> (f64, f64);

    /// Fast approximation of [`Cell::current`] used in [`Precision::Fast`].
    #[inline]
    fn current_fast(&self, vd: f64, i_tail: f64, vt: f64) -> (f64, f64) {
        self.current(vd, i_tail, vt)
    }

    /// Fast approximation taking precomputed `inv_2vt = 0.5 / vt`.
    #[inline]
    fn current_fast_k(&self, vd: f64, i_tail: f64, vt: f64, _inv_2vt: f64) -> (f64, f64) {
        self.current_fast(vd, i_tail, vt)
    }

    /// Four-cell batched fast evaluation for [`Precision::Fast`].
    #[inline]
    fn current_fast_4(
        &self,
        vd: [f64; 4],
        i_tail: [f64; 4],
        vt: f64,
        inv_2vt: f64,
    ) -> ([f64; 4], [f64; 4]) {
        let (c0, g0) = self.current_fast_k(vd[0], i_tail[0], vt, inv_2vt);
        let (c1, g1) = self.current_fast_k(vd[1], i_tail[1], vt, inv_2vt);
        let (c2, g2) = self.current_fast_k(vd[2], i_tail[2], vt, inv_2vt);
        let (c3, g3) = self.current_fast_k(vd[3], i_tail[3], vt, inv_2vt);
        ([c0, c1, c2, c3], [g0, g1, g2, g3])
    }
}

/// A bare bipolar differential pair with mirror output: `I·tanh(v_d/2V_T)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BipolarPair;

impl Cell for BipolarPair {
    #[inline]
    fn current(&self, vd: f64, i_tail: f64, vt: f64) -> (f64, f64) {
        let k = 0.5 / vt;
        let t = (vd * k).det_tanh();
        (i_tail * t, i_tail * k * t.mul_add(-t, 1.0))
    }

    #[inline]
    fn current_fast(&self, vd: f64, i_tail: f64, vt: f64) -> (f64, f64) {
        let k = 0.5 / vt;
        let t = fast_tanh(vd * k);
        (i_tail * t, i_tail * k * t.mul_add(-t, 1.0))
    }

    #[inline]
    fn current_fast_k(&self, vd: f64, i_tail: f64, _vt: f64, inv_2vt: f64) -> (f64, f64) {
        let t = fast_tanh(vd * inv_2vt);
        (i_tail * t, i_tail * inv_2vt * t.mul_add(-t, 1.0))
    }

    #[inline]
    fn current_fast_4(
        &self,
        vd: [f64; 4],
        i_tail: [f64; 4],
        _vt: f64,
        inv_2vt: f64,
    ) -> ([f64; 4], [f64; 4]) {
        let t = fast_tanh_4([
            vd[0] * inv_2vt,
            vd[1] * inv_2vt,
            vd[2] * inv_2vt,
            vd[3] * inv_2vt,
        ]);
        let ic = [
            i_tail[0] * t[0],
            i_tail[1] * t[1],
            i_tail[2] * t[2],
            i_tail[3] * t[3],
        ];
        let g = [
            (i_tail[0] * inv_2vt) * t[0].mul_add(-t[0], 1.0),
            (i_tail[1] * inv_2vt) * t[1].mul_add(-t[1], 1.0),
            (i_tail[2] * inv_2vt) * t[2].mul_add(-t[2], 1.0),
            (i_tail[3] * inv_2vt) * t[3].mul_add(-t[3], 1.0),
        ];
        (ic, g)
    }
}

/// Drawn filter parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterParams {
    /// External pole capacitors A..D (33 n, 33 n, 33 n, 470 p, all 5 %), F.
    pub c_ext: [f64; 4],
    /// On-chip node and pin capacitance of each cell output, F.
    pub c_node: [f64; 4],
    /// Feedback divider of the last cell (nominal 70).
    pub k4: f64,
    /// Relative transconductance of each cell (mismatch).
    pub gm_ratio: [f64; 4],
    /// Expo reference current at 20 °C, A (sets the pole frequency at 0 V on the FREQ
    /// pin, [`F_POLE_0V`] nominal with 33 nF).
    pub i_ref: f64,
    /// Tempco of the reference current, 1/K.
    pub i_ref_tc: f64,
    /// Attenuation from the frequency CV pin to the expo pair (0.5 V/oct at 20 °C; a
    /// higher pin voltage lowers the cutoff).
    pub cv_div: f64,
    /// Expo pair offset referred to its base, V.
    pub expo_vos: f64,
    /// Expo transistor bulk (emitter + base/β) resistance, Ω.
    pub r_bulk: f64,
    /// Early voltage of the outputs of cells A–C, V.
    pub v_a: f64,
    /// Effective Early voltage of the last cell's output, V.
    pub v_a4: f64,
    /// Pin-15 network: source resistance of the internal mix (≈8 k, see [`R_MIX_SOURCE`]),
    /// resistance into the filter input divider (≈8.95 k) and the divider ratio to the
    /// first cell.
    pub r_src: f64,
    /// See `r_src`.
    pub r_in: f64,
    /// See `r_src`.
    pub in_div: f64,
    /// External resistor from the DAC2 reconstruction filter (47 k), Ω.
    pub r_dac2: f64,
    /// Full-scale open-circuit voltage of the internal mix for a normalised waveform of
    /// 1, V.
    pub v_mix_fs: f64,
    /// Resonance law: control voltage of the loop-gain onset, V, and gain scale.
    pub res_v0: f64,
    /// See `res_v0`.
    pub res_scale: f64,
    /// Input compensation factor: scale of the filter input at the resonance pair's
    /// reference base (1 = exact constant pass-band level).
    pub comp: f64,
    /// Resonance feedback pair linear range in units of 2V_T.
    pub fb_range: f64,
    /// Filter FM: full-depth modulation at the expo input, V, mod CV for full depth, and
    /// the residual depth at 0 V.
    pub fm_full: f64,
    /// See `fm_full`.
    pub mod_v_full: f64,
    /// See `fm_full`.
    pub mod_floor: f64,
    /// Output buffer quiescent level and gain (inverting).
    pub v_out_q: f64,
    /// See `v_out_q`.
    pub out_gain: f64,
    /// Output swing limits, V.
    pub out_rails: (f64, f64),
    /// Compliance of the last (×70) cell's output node, V (see the module docs, "Drive and
    /// swing limits").
    pub cell4_rails: (f64, f64),
    /// Pole-switch transistors (for CAPA, CAPB), their base resistors (1.5 k) and the
    /// port-pin high level.
    pub q_sw: [BjtModel; 2],
    /// See `q_sw`.
    pub r_base_sw: [f64; 2],
    /// See `q_sw`.
    pub v_port_high: f64,
    /// Bottom-plate capacitance besides the switch junction (trace, pad), F.
    pub c_bottom: f64,
    /// Shot-noise factor of a cell (output noise current = n·2qI).
    pub noise_factor: f64,
}

/// Nominal source resistance of the internal oscillator mix into pin 15, Ω.
///
/// ASSUMPTION: 8 k. The AS3397 description gives "800 Ohm" from the mix to pin 15 (then 8 k
/// to the filter input and ground), but three independent figures say the node is about
/// ten times higher in impedance, which an 8 k source gives (pin 15 ≈ 3.9 k to ground):
///
/// * the same data sheet: ±1 V through 47 k into pin 15 gives ±80 µA at the VCA output,
///   about half the ±150 µA maximum that the internal mix's ±150–200 mV reach. With 8 k
///   the 47 k injection gives ±82 mV at pin 15 (≈ ±70 µA); with 800 Ω it gives ±15 mV
///   (≈ ±13 µA);
/// * the firmware's level plan: osc 3/4 at level 100 drive DAC2 at full scale with no
///   attenuation, and the manual treats all four oscillators as peers. DAC2 full scale
///   (±2.83 V through the unity-gain reconstruction filter and 47 k) gives ±232 mV at pin
///   15 with 8 k against an analog oscillator's ±175 mV (+2.4 dB); with 800 Ω, ±44 mV
///   (−12 dB);
/// * the factory programs: with 800 Ω, the ten programs of bank 1 that use only osc 3/4
///   peaked at −23 dBFS at ADC1 (median) against −3 dBFS for programs that use only the
///   analog oscillators, a balance no sound designer would have left.
///
/// The full-scale level of the internal mix at pin 15 ([`FilterParams::v_mix_fs`]) does not
/// depend on this choice.
pub const R_MIX_SOURCE: f64 = 8.0e3;

impl FilterParams {
    /// Draws a unit for supplies `vcc`, `vee`.
    #[must_use]
    pub fn draw(d: &mut Draw, vcc: f64, vee: f64) -> Self {
        let vt0 = thermal_voltage(T_REF_CURTIS);
        // On-chip resistors: absolute spread ±20 %, ratios within ~1 %.
        let sheet = d.relative(1.0, 0.08, Some(0.2));
        let mix_gain = d.relative(1.0, 0.03, Some(0.1));
        let r_src = R_MIX_SOURCE * sheet * d.relative(1.0, 0.005, None);
        let r_in = 8950.0 * sheet * d.relative(1.0, 0.005, None);
        Self {
            c_ext: [
                d.passive(33e-9, 0.05),
                d.passive(33e-9, 0.05),
                d.passive(33e-9, 0.05),
                d.passive(470e-12, 0.05),
            ],
            c_node: [3e-12; 4],
            k4: d.relative(70.0, 0.01, None),
            gm_ratio: std::array::from_fn(|_| d.relative(1.0, 0.01, None)),
            // Pole frequency at 0 V and 20 °C, I/(2 V_T · 2π · 33 nF) = 1.59 kHz: fitted to
            // the factory calibration targets (self-oscillation at RES +5 V, chip warm),
            // and the data sheet's 700 Hz typ (500–980) read as the −3 dB point of the
            // four-pole response, 0.435 × the pole frequency (see the module docs).
            i_ref: d.lognormal(2.0 * vt0 * std::f64::consts::TAU * F_POLE_0V * 33e-9, 0.15),
            // Data sheet: tempco of f(0 V) +500 ppm/°C = tc(I_ref) − 1/T.
            i_ref_tc: 500e-6 + 1.0 / T_REF_CURTIS + d.offset(150e-6, None),
            // 0.50 V/oct (0.47–0.53) at 20 °C: V_T·ln2 / 0.5 V. Warm (39.4 °C in the
            // instrument) this is 0.533 V/oct, the factory calibration's slope.
            cv_div: d.relative(vt0 * std::f64::consts::LN_2 / 0.5, 0.02, Some(0.06)),
            expo_vos: d.offset(0.5e-3, None),
            // ASSUMPTION: ≈3 Ω bulk resistance. The top of the range is −2.5 V (≈ 50 kHz,
            // ≈ 0.5 mA), where it costs ≈ 4 % of scale over the last half volt, inside the
            // data sheet's 8 % outside −1.5…+2.5 V. The sweep over −2.5…+5 V is then
            // ≈ 15 octaves; the data sheet's 12–14 presumably loses the bottom octaves
            // (nanoamp tail currents) to leakage, which is not modelled.
            r_bulk: d.relative(3.0, 0.2, None),
            v_a: 40.0,
            // ASSUMPTION: the last cell swings volts (×70); its output must be cascoded
            // for the data sheet's gain-set levels to hold, so V_A ≈ 1 kV.
            v_a4: 1000.0,
            r_src,
            r_in,
            in_div: 0.95 / 8.95 * d.relative(1.0, 0.005, None),
            r_dac2: d.passive(47e3, 0.05),
            // 0.35 V at pin 15 (AS3397: ±150–200 mV) for a full-scale waveform.
            v_mix_fs: 0.35 * (1.0 + r_src / r_in + r_src / 47e3) * mix_gain,
            res_v0: d.relative(0.2, 0.25, None),
            // Oscillation at 4.0 V (3.5–4.5): σ ≈ 5 %.
            res_scale: d.relative(1.0, 0.05, Some(0.12)),
            comp: d.relative(1.0, 0.03, None),
            fb_range: 1.0,
            // ASSUMPTION: "2.0×" maximum depth read as ±1 octave at the expo input.
            fm_full: vt0 * std::f64::consts::LN_2,
            mod_v_full: d.relative(4.5, 0.05, Some(0.11)),
            mod_floor: d.relative(0.01, 0.5, Some(0.04)),
            v_out_q: d.relative(2.6, 0.03, None),
            out_gain: d.relative(1.0, 0.01, None),
            out_rails: (vee + 1.6, vcc - 1.0),
            // ASSUMPTION: the last cell's mirror output reaches within ≈ 0.8 V of the
            // negative supply (a saturated sinking transistor plus its emitter
            // degeneration) and 1 V of the positive one, like the buffer.
            cell4_rails: (vee + 0.8, vcc - 1.0),
            q_sw: [Q2N3904.draw(d), Q2N3904.draw(d)],
            r_base_sw: [d.passive(1.5e3, 0.05), d.passive(1.5e3, 0.05)],
            v_port_high: d.supply(4.9, 0.02),
            c_bottom: d.passive(2e-12, 0.3),
            // ASSUMPTION: tail + mirror shot noise ≈ 2·2qI at the cell output.
            noise_factor: 2.0,
        }
    }
}

/// Control values of one sample (see [`Filter::control`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Control {
    /// Cell tail current, A.
    i_f: f64,
    /// Resonance loop gain.
    k: f64,
}

/// Switch state of one switched pole capacitor.
#[derive(Debug, Clone, Copy, Default)]
struct Switch {
    r_on: f64,
    v_off: f64,
    c_off: f64,
}

/// The filter's state.
#[derive(Debug, Clone)]
pub struct Filter<C: Cell = BipolarPair> {
    p: FilterParams,
    cell: C,
    vt: f64,
    t_k: f64,
    h: f64,
    fs: f64,
    sw: [Switch; 2],
    v: [f64; 4],
    w: [f64; 2],
    f_prev: [f64; 4],
    u: f64,
    i_f: f64,
    expo_key: (u64, u64),
    noise_scale: f64,
    // Cached control laws.
    res_key: u64,
    res_v: f64,
    k: f64,
    mod_key: u64,
    mod_depth: f64,
    // Per-unit and per-temperature constants.
    /// `√gm_ratio` of each cell (noise scale).
    sqrt_gm: [f64; 4],
    /// Expo reference current at the present chip temperature, and its logarithm.
    i_ref_t: f64,
    ln_ref: f64,
    /// Resonance law at 4.0 V (the normalisation point).
    res_law_4: f64,
    precision: Precision,
    /// Fast mode: `ln(i_f)` kept alongside `i_f`, and the previous sample's node
    /// voltages (Newton predictor).
    ln_i_f: f64,
    v_prev: [f64; 4],
    u_prev: f64,
    /// The last cell's compliance-clamp conductance at the end of the previous sample
    /// (chooses its θ), S.
    g_clamp: f64,
    // Precomputed inverses & cached shot-noise sigma for fast mode.
    inv_vt: f64,
    inv_2vt: f64,
    rv_vt: f64,
    inv_k4: f64,
    inv_va: [f64; 4],
    inv_vl: f64,
    inv_r_on: [f64; 2],
    pin15_mix_gain: f64,
    pin15_dac2_gain: f64,
    pin15_inv_g: f64,
    cell4_lo_safe: f64,
    cell4_hi_safe: f64,
    out_lo_safe: f64,
    out_hi_safe: f64,
    /// Precomputed `1 / e_est` for cells 0..2 (`[2-pole, 4-pole]`) and `1 / (cp + c_ext)` for cells 2..4.
    inv_e_est_01: [[f64; 2]; 2],
    e_23: [f64; 2],
    inv_e_23: [f64; 2],
    /// Precomputed `t = 0.5` coefficients for cells 0..2 (`[2-pole, 4-pole]`):
    /// `(inv_den, alpha, e, ht_gs, ht_gs_vs)`.
    #[allow(clippy::type_complexity)]
    half_01: [[(f64, f64, f64, f64, f64); 2]; 2],
    /// Precomputed `t = 0.5` coefficients for 2× internal sub-stepping (`0.5 * h`).
    #[allow(clippy::type_complexity)]
    half_01_sub: [[(f64, f64, f64, f64, f64); 2]; 2],
    /// Precomputed fused linear coefficients when all 4 cells use `θ = 0.5` and `g_clamp == 0`:
    /// `(alpha, beta_w, beta_c, r_w, r_c)` for cells 0..2 (`[2-pole, 4-pole]`).
    #[allow(clippy::type_complexity)]
    half_fast: [[(f64, f64, f64, f64, f64); 2]; 2],
    /// Same as `half_fast` for 2× internal sub-stepping (`0.5 * h`).
    #[allow(clippy::type_complexity)]
    half_fast_sub: [[(f64, f64, f64, f64, f64); 2]; 2],
    /// Effective capacitances `e[0..4]` when all 4 cells use `θ = 0.5` (`[2-pole, 4-pole]`).
    e_half: [[f64; 4]; 2],
    /// Effective capacitances `e[0..4]` for 2× internal sub-stepping (`0.5 * h`).
    e_half_sub: [[f64; 4]; 2],
    /// Maximum `i_f` where all 4 cells stay on `θ = 0.5` when `g_clamp == 0` (`[2-pole, 4-pole]`).
    i_f_half_max: [f64; 2],
    /// Same ceiling for 2× internal sub-stepping (`0.5 * h`).
    i_f_half_max_sub: [f64; 2],
    /// Precomputed bilinear prewarp angle scale `π * (f_mean / i_f)` for `[2-pole, 4-pole]`.
    warp_x_scale: [f64; 2],
    /// Precomputed 4-pole switch-resistance prewarp correction `(0.25 * r_on_mean) / (2 * V_T)`
    /// for `[2-pole, 4-pole]` (`0.0` in 2-pole).
    warp_ron_scale: [f64; 2],
    /// Previous sample's pin-15 voltage for midpoint interpolation during 2× internal sub-stepping.
    prev_sig: f64,
    sig_i_f: f64,
    sig_cached: f64,
    mode: FilterType,
    alt: AltFilterState,
}

/// Nominal small-signal pole frequency of a 33 nF cell at 0 V on the FREQ pin and 20 °C,
/// Hz (see the module docs).
pub const F_POLE_0V: f64 = 1590.0;

/// Softness of the output buffer's swing limits, V.
const OUT_SOFT: f64 = 0.05;
/// Softness of the last cell's compliance limits, V.
const CELL4_SOFT: f64 = 0.1;
/// Strength of the last cell's compliance limit: the clamp conductance in units of the
/// cell's tail current per [`CELL4_SOFT`] (enough to absorb the whole tail current within
/// a tenth of the knee).
const CELL4_CLAMP: f64 = 10.0;
/// Newton tolerance on node voltages, V.
const TOL: f64 = 1e-11;
/// Fast mode: Newton step below which the iterate is converged to ~2e-10 V.
const TOL_FAST: f64 = 3e-6;
/// Bottom-plate leakage of an open switch, S.
const G_LEAK: f64 = 1e-11;

impl Filter<BipolarPair> {
    /// A filter with bipolar-pair cells at sample rate `fs`, chip temperature `t_chip`
    /// and switch-transistor temperature `t_board` (kelvin). `noise` enables cell shot
    /// noise.
    #[must_use]
    pub fn new(p: FilterParams, fs: f64, t_chip: f64, t_board: f64, noise: bool) -> Self {
        Self::with_cell(p, BipolarPair, fs, t_chip, t_board, noise)
    }
}

impl<C: Cell> Filter<C> {
    /// A filter with a custom cell law.
    #[must_use]
    pub fn with_cell(
        p: FilterParams,
        cell: C,
        fs: f64,
        t_chip: f64,
        t_board: f64,
        noise: bool,
    ) -> Self {
        let g15 = 1.0 / p.r_src + 1.0 / p.r_dac2 + 1.0 / p.r_in;
        let pin15_inv_g = 1.0 / g15;
        let pin15_mix_gain = (p.v_mix_fs / p.r_src) * pin15_inv_g;
        let pin15_dac2_gain = (1.0 / p.r_dac2) * pin15_inv_g;
        let cell4_lo_safe = p.cell4_rails.0 + 26.0 * CELL4_SOFT;
        let cell4_hi_safe = p.cell4_rails.1 - 26.0 * CELL4_SOFT;
        let out_lo_safe = p.out_rails.0 + 26.0 * OUT_SOFT;
        let out_hi_safe = p.out_rails.1 - 26.0 * OUT_SOFT;
        let e_23 = [p.c_node[2] + p.c_ext[2], p.c_node[3] + p.c_ext[3]];
        let inv_e_23 = [1.0 / e_23[0], 1.0 / e_23[1]];
        let mut f = Self {
            p,
            cell,
            vt: 0.0,
            t_k: 0.0,
            h: 1.0 / fs,
            fs,
            sw: [Switch::default(); 2],
            v: [0.0; 4],
            w: [0.0; 2],
            f_prev: [0.0; 4],
            g_clamp: 0.0,
            u: 0.0,
            i_f: p.i_ref,
            expo_key: (u64::MAX, u64::MAX),
            noise_scale: f64::from(u8::from(noise)),
            res_key: u64::MAX,
            res_v: f64::NAN,
            k: 0.0,
            mod_key: u64::MAX,
            mod_depth: 0.0,
            sqrt_gm: p.gm_ratio.map(f64::sqrt),
            i_ref_t: 0.0,
            ln_ref: 0.0,
            res_law_4: 0.0,
            precision: Precision::Reference,
            ln_i_f: p.i_ref.det_ln(),
            v_prev: [0.0; 4],
            u_prev: 0.0,
            inv_vt: 0.0,
            inv_2vt: 0.0,
            rv_vt: 0.0,
            inv_k4: 1.0 / p.k4,
            inv_va: [1.0 / p.v_a, 1.0 / p.v_a, 1.0 / p.v_a, 1.0 / p.v_a4],
            inv_vl: 0.0,
            inv_r_on: [0.0; 2],
            pin15_mix_gain,
            pin15_dac2_gain,
            pin15_inv_g,
            cell4_lo_safe,
            cell4_hi_safe,
            out_lo_safe,
            out_hi_safe,
            inv_e_est_01: [[0.0; 2]; 2],
            e_23,
            inv_e_23,
            half_01: [[(0.0, 0.0, 0.0, 0.0, 0.0); 2]; 2],
            half_01_sub: [[(0.0, 0.0, 0.0, 0.0, 0.0); 2]; 2],
            half_fast: [[(0.0, 0.0, 0.0, 0.0, 0.0); 2]; 2],
            half_fast_sub: [[(0.0, 0.0, 0.0, 0.0, 0.0); 2]; 2],
            e_half: [[0.0; 4]; 2],
            e_half_sub: [[0.0; 4]; 2],
            i_f_half_max: [0.0; 2],
            i_f_half_max_sub: [0.0; 2],
            warp_x_scale: [0.0; 2],
            warp_ron_scale: [0.0; 2],
            prev_sig: 0.0,
            sig_i_f: -1.0,
            sig_cached: 0.0,
            mode: FilterType::Cem3396,
            alt: AltFilterState::new(fs),
        };
        f.set_temperature(t_chip, t_board);
        f
    }

    /// Sets the chip and board temperatures (kelvin).
    pub fn set_temperature(&mut self, t_chip: f64, t_board: f64) {
        self.t_k = t_chip;
        self.vt = thermal_voltage(t_chip);
        let vtb = thermal_voltage(t_board);
        for (i, s) in self.sw.iter_mut().enumerate() {
            let q = self.p.q_sw[i].at_temperature(t_board);
            let (r_on, v_off) =
                q.inverted_switch(self.p.v_port_high, self.p.r_base_sw[i], 10e-6, vtb);
            // Open switch: emitter–base depletion capacitance at zero bias (base held low
            // through the base resistor) plus pad and trace.
            *s = Switch {
                r_on,
                v_off,
                c_off: q.cje + self.p.c_bottom,
            };
        }
        let p = &self.p;
        self.i_ref_t = p.i_ref * p.i_ref_tc.mul_add(self.t_k - T_REF_CURTIS, 1.0);
        self.ln_ref = self.i_ref_t.det_ln();
        self.res_law_4 = self.res_law(4.0);
        self.ln_i_f = self.i_f.det_ln();
        self.inv_vt = 1.0 / self.vt;
        self.inv_2vt = 0.5 * self.inv_vt;
        self.rv_vt = p.r_bulk * self.inv_vt;
        self.inv_vl = 1.0 / (2.0 * self.vt * p.fb_range);
        self.inv_r_on = [1.0 / self.sw[0].r_on, 1.0 / self.sw[1].r_on];
        let half_h = 0.5 * self.h;
        let half_h_sub = 0.25 * self.h;
        for i in 0..2 {
            let c_ext = p.c_ext[i];
            let cp = p.c_node[i];
            let cj = self.sw[i].c_off;
            self.inv_e_est_01[0][i] = 1.0 / (cp + c_ext * cj / (c_ext + cj));
            self.inv_e_est_01[1][i] = 1.0 / (cp + c_ext);
            for (fp, (gs, vs)) in [
                (0, (G_LEAK, 0.0)),
                (1, (self.inv_r_on[i], self.sw[i].v_off)),
            ] {
                let ht_gs = half_h * gs;
                let inv_den = 1.0 / (cj + c_ext + ht_gs);
                let alpha = c_ext * inv_den;
                let e = c_ext.mul_add(1.0 - alpha, cp);
                self.half_01[fp][i] = (inv_den, alpha, e, ht_gs, ht_gs * vs);
                let beta_w = (cj + c_ext - ht_gs) * inv_den;
                let beta_c = (2.0 * ht_gs * vs) * inv_den;
                let r_w = c_ext * (beta_w - 1.0);
                let r_c = c_ext * beta_c;
                self.half_fast[fp][i] = (alpha, beta_w, beta_c, r_w, r_c);
                self.e_half[fp][i] = e;

                let ht_gs_s = half_h_sub * gs;
                let inv_den_s = 1.0 / (cj + c_ext + ht_gs_s);
                let alpha_s = c_ext * inv_den_s;
                let e_s = c_ext.mul_add(1.0 - alpha_s, cp);
                self.half_01_sub[fp][i] = (inv_den_s, alpha_s, e_s, ht_gs_s, ht_gs_s * vs);
                let beta_w_s = (cj + c_ext - ht_gs_s) * inv_den_s;
                let beta_c_s = (2.0 * ht_gs_s * vs) * inv_den_s;
                let r_w_s = c_ext * (beta_w_s - 1.0);
                let r_c_s = c_ext * beta_c_s;
                self.half_fast_sub[fp][i] = (alpha_s, beta_w_s, beta_c_s, r_w_s, r_c_s);
                self.e_half_sub[fp][i] = e_s;
            }
        }
        // Keep grounded and floating cells strictly within the non-oscillatory `a <= 1.0`
        // regime (`θ = 0.5` has strictly positive eigenvalue `(1 - a/2)/(1 + a/2) >= 1/3`).
        // At 2× OS (`fs < 150 kHz`), `step_controlled_fast` always runs at 2× internal
        // sub-stepping (`192 kHz`), so `a <= 1.0` already covers up to `~30.6 kHz` (well
        // above the audible band) without ever risking trapezoidal Nyquist ringing.
        // Reserve a small margin (`1.0 / 1.10`) at 2× OS so prewarped `h_w <= 1.093 * h_sub`
        // keeps effective `a_eff <= 1.0` throughout the fast branch.
        let half_a_max = if self.fs < 150_000.0 { 1.0 / 1.10 } else { 1.0 };
        for fp in 0..2 {
            self.e_half[fp][2] = self.e_23[0];
            self.e_half[fp][3] = self.e_23[1];
            self.e_half_sub[fp][2] = self.e_23[0];
            self.e_half_sub[fp][3] = self.e_23[1];
            let m0 =
                half_a_max / (self.h * p.gm_ratio[0] * self.inv_2vt * self.inv_e_est_01[fp][0]);
            let m1 =
                half_a_max / (self.h * p.gm_ratio[1] * self.inv_2vt * self.inv_e_est_01[fp][1]);
            let m2 = half_a_max / (self.h * p.gm_ratio[2] * self.inv_2vt * self.inv_e_23[0]);
            let m3 = half_a_max
                / (self.h * p.gm_ratio[3] * self.inv_2vt * self.inv_k4 * self.inv_e_23[1]);
            self.i_f_half_max[fp] = m0.min(m1).min(m2).min(m3) * 0.999_999;
            self.i_f_half_max_sub[fp] = 2.0 * self.i_f_half_max[fp];
        }
        // Per-unit mean grounded pole angular frequency per ampere (`ω_mean / i_f`),
        // multiplied by 0.5 so `x = π * f_mean * h = i_f * h * warp_x_scale[fp]`.
        let w2 = p.gm_ratio[2] * self.inv_2vt * self.inv_e_23[0];
        let w3 = p.gm_ratio[3] * self.inv_2vt * self.inv_k4 * self.inv_e_23[1];
        let w0 = p.gm_ratio[0] * self.inv_2vt * self.inv_e_est_01[1][0];
        let w1 = p.gm_ratio[1] * self.inv_2vt * self.inv_e_est_01[1][1];
        self.warp_x_scale = [0.25 * (w2 + w3), 0.125 * (w0 + w1 + w2 + w3)];
        self.warp_ron_scale = [
            0.0,
            0.125
                * self.inv_2vt
                * (p.gm_ratio[0] * self.sw[0].r_on + p.gm_ratio[1] * self.sw[1].r_on),
        ];
        self.sig_i_f = -1.0;
        self.expo_key = (u64::MAX, u64::MAX);
        self.res_key = u64::MAX;
        self.res_v = f64::NAN;
    }

    /// The resonance VCA's control law: linear with a V_T-wide toe at its onset.
    fn res_law(&self, v: f64) -> f64 {
        self.vt * softplus((v - self.p.res_v0) / self.vt)
    }

    /// Selects the numerics (see [`Precision`]); the reference by default.
    pub fn set_precision(&mut self, precision: Precision) {
        self.precision = precision;
        self.ln_i_f = self.i_f.det_ln();
        self.v_prev = self.v;
        self.u_prev = self.u;
    }

    /// Switches the active filter topology / multimode response live with a ~2 ms
    /// clickless crossfade.
    pub fn set_filter_type(&mut self, ty: FilterType) {
        if ty == self.mode {
            return;
        }
        let old = self.mode;
        if old == FilterType::Cem3396 {
            // `Cem3396` bypasses `alt.track_dc`, so re-seed the DC tracker from the
            // active CEM DC operating point instead of reusing a stale estimate.
            self.alt.seed_dc(self.v[3] * self.inv_k4);
        }
        if !old.is_cem_cascade() && ty.is_cem_cascade() {
            // Re-equilibrate the dormant CEM cascade to the tracked pin-15 DC voltage
            // so switching back does not inject a stale `f_prev` or predictor impulse.
            let dc = if self.alt.x_dc.is_finite() {
                self.alt.x_dc
            } else {
                0.0
            };
            self.v = [dc, dc, dc, dc * self.p.k4];
            self.v_prev = self.v;
            self.w = [0.0; 2];
            self.f_prev = [0.0; 4];
            self.u = dc;
            self.u_prev = dc;
            self.g_clamp = 0.0;
            self.prev_sig = dc / self.p.in_div;
        }
        self.mode = ty;
        self.alt.on_switch(ty);
    }

    /// The active filter topology / multimode response.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.mode
    }

    /// The numerics in use.
    #[must_use]
    pub const fn precision(&self) -> Precision {
        self.precision
    }

    /// Drawn parameters.
    #[must_use]
    pub const fn params(&self) -> &FilterParams {
        &self.p
    }

    /// Present expo (cell tail) current, A.
    #[must_use]
    pub const fn tail_current(&self) -> f64 {
        self.i_f
    }

    /// Small-signal pole frequency of a 33 nF cell at the present tail current, Hz.
    #[must_use]
    pub fn cutoff_hz(&self) -> f64 {
        self.i_f / (2.0 * self.vt * std::f64::consts::TAU * 33e-9)
    }

    /// Present resonance loop gain.
    #[must_use]
    pub const fn loop_gain(&self) -> f64 {
        self.k
    }

    /// Node voltages of the four cells, V.
    #[must_use]
    pub const fn nodes(&self) -> [f64; 4] {
        self.v
    }

    /// Voltage at pin 15 for internal mix `w_mix` (normalised), DAC2 filter output
    /// `v_dac2` and node noise current `i_n`.
    #[must_use]
    pub fn pin15(&self, w_mix: f64, v_dac2: f64, i_n: f64) -> f64 {
        let p = &self.p;
        let g = 1.0 / p.r_src + 1.0 / p.r_dac2 + 1.0 / p.r_in;
        (w_mix * p.v_mix_fs / p.r_src + v_dac2 / p.r_dac2 + i_n) / g
    }

    /// Division-free [`Filter::pin15`] for [`Precision::Fast`].
    #[inline]
    #[must_use]
    pub(crate) fn pin15_fast(&self, w_mix: f64, v_dac2: f64, i_n: f64) -> f64 {
        w_mix.mul_add(
            self.pin15_mix_gain,
            v_dac2.mul_add(self.pin15_dac2_gain, i_n * self.pin15_inv_g),
        )
    }

    /// Thermal noise current density at pin 15 (A²/Hz) at chip temperature.
    #[must_use]
    pub fn pin15_noise_psd(&self) -> f64 {
        let p = &self.p;
        crate::physics::thermal_current_psd(p.r_src, self.t_k)
            + crate::physics::thermal_current_psd(p.r_in, self.t_k)
            + crate::physics::thermal_current_psd(p.r_dac2, self.t_k)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_expo(&mut self, x_volts: f64) {
        let key = (x_volts.to_bits(), self.t_k.to_bits());
        if key == self.expo_key {
            return;
        }
        self.expo_key = key;
        if self.precision == Precision::Fast {
            self.update_expo_fast(x_volts);
            return;
        }
        self.update_expo_ref(x_volts);
    }

    #[cold]
    #[inline(never)]
    fn update_expo_ref(&mut self, x_volts: f64) {
        let p = &self.p;
        let i_ref = self.i_ref_t;
        let x = (x_volts + p.expo_vos) / self.vt;
        let rv = p.r_bulk / self.vt;
        // Solve ln(I/I_ref) + (I − I_ref)·r/V_T = x in the log domain.
        let ln_ref = self.ln_ref;
        let mut y = self.i_f.max(1e-15).det_ln();
        for _ in 0..30 {
            let e = y.det_exp();
            let g = y - ln_ref + (e - i_ref) * rv - x;
            let dy = g / e.mul_add(rv, 1.0);
            y -= dy.clamp(-2.0, 2.0);
            if dy.abs() < 1e-12 {
                break;
            }
        }
        self.i_f = y.det_exp();
    }

    /// The expo solve warm-started from the previous solution with its exponential
    /// known. Once the Newton step is below `0.04` a Halley step finishes it and the
    /// new exponential comes from the degree-5 series of `e^−d − 1` (`< 6e-12` at
    /// `|d| = 0.04`), so slowly moving control voltages cost no transcendental call at all.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_expo_fast(&mut self, x_volts: f64) {
        const SMALL: f64 = 0.04;
        let x = (x_volts + self.p.expo_vos) * self.inv_vt;
        let rv = self.rv_vt;
        let y = self.ln_i_f;
        let e = self.i_f;
        let g = y - self.ln_ref + (e - self.i_ref_t) * rv - x;
        if g.abs() < 1e-11 {
            return;
        }
        let e_rv = e * rv;
        let g1 = e_rv + 1.0;
        let dy = g / g1;
        if dy.abs() < SMALL {
            let d = if e_rv * dy.abs() < 1e-10 {
                dy
            } else {
                let d0 = g / (0.5 * dy).mul_add(-e_rv, g1);
                let corr = d0.mul_add(d0.mul_add(-1.0 / 24.0, 1.0 / 6.0), -0.5);
                g / (e_rv * d0).mul_add(corr, g1)
            };
            self.ln_i_f = y - d;
            let em1 = d * d.mul_add(
                d.mul_add(
                    d.mul_add(d.mul_add(-1.0 / 120.0, 1.0 / 24.0), -1.0 / 6.0),
                    0.5,
                ),
                -1.0,
            );
            self.i_f = e.mul_add(em1, e);
            return;
        }
        self.update_expo_fast_slow(x);
    }

    /// Direct Lambert-W / Halley solver for large expo steps: solves
    /// `y + rv * exp(y) = c` starting from `y0 = c = ln_ref + x + i_ref * rv`,
    /// `e0 = fast_exp(y0)`. Converges to `< 1e-11` across the entire 15+ octave range
    /// in a single `fast_exp` call for nearly all audio frequencies.
    #[inline]
    fn update_expo_fast_slow(&mut self, x: f64) {
        let rv = self.rv_vt;
        let c = self.ln_ref + x + self.i_ref_t * rv;
        let e0 = fast_exp_hi(c);
        if !e0.is_finite() {
            // Unphysical overflow guard (`c > 709`): asymptotically `y ≈ ln(c / rv)`.
            let mut y = (c / rv.max(1e-12)).max(1e-12).det_ln();
            let mut e = fast_exp_hi(y);
            for _ in 0..8 {
                let e_rv = e * rv;
                let g = y + e_rv - c;
                let g1 = e_rv + 1.0;
                let dy = g / g1;
                let d = g / (0.5 * dy).mul_add(-e_rv, g1);
                y -= d.clamp(-2.0, 2.0);
                e = fast_exp_hi(y);
                if d.abs() < 1e-11 {
                    break;
                }
            }
            self.ln_i_f = y;
            self.i_f = e;
            return;
        }
        let z = e0 * rv;
        let g1 = z + 1.0;
        let dy = z / g1;
        let d = z / (0.5 * dy).mul_add(-z, g1);
        let mut y = c - d;
        let mut e = if d < 0.05 {
            let em1 = d * d.mul_add(
                d.mul_add(
                    d.mul_add(d.mul_add(-1.0 / 120.0, 1.0 / 24.0), -1.0 / 6.0),
                    0.5,
                ),
                -1.0,
            );
            e0.mul_add(em1, e0)
        } else {
            fast_exp_hi(y)
        };
        // At high cutoff (`z > 2e-3`, > ~2 kHz), 1–2 cheap Halley polish steps remove the
        // `O(z^4)` residual to `< 1e-11` without another `fast_exp_hi` below ~45 kHz.
        if z > 2e-3 {
            for _ in 0..2 {
                let e_rv = e * rv;
                let g = y + e_rv - c;
                if g.abs() < 1e-11 {
                    break;
                }
                let g1_p = e_rv + 1.0;
                let dy_p = g / g1_p;
                let d_p = g / (0.5 * dy_p).mul_add(-e_rv, g1_p);
                y -= d_p;
                if d_p.abs() < 0.05 {
                    let em1 = d_p
                        * d_p.mul_add(
                            d_p.mul_add(
                                d_p.mul_add(d_p.mul_add(-1.0 / 120.0, 1.0 / 24.0), -1.0 / 6.0),
                                0.5,
                            ),
                            -1.0,
                        );
                    e = e.mul_add(em1, e);
                } else {
                    e = fast_exp_hi(y);
                }
            }
        }
        self.ln_i_f = y;
        self.i_f = e;
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_res(&mut self, v_res: f64) {
        let bits = v_res.to_bits();
        if bits == self.res_key {
            return;
        }
        if self.precision == Precision::Fast && (v_res - self.res_v).abs() < 1e-5 {
            self.res_key = bits;
            return;
        }
        self.update_res_slow(v_res, bits);
    }

    #[cold]
    #[inline(never)]
    fn update_res_slow(&mut self, v_res: f64, bits: u64) {
        self.res_key = bits;
        self.res_v = v_res;
        // Linear VCA with a V_T-wide toe at its onset; normalised so that the loop gain
        // is 4 (the oscillation point of four equal poles) at 4.0 V.
        let law = if self.precision == Precision::Fast {
            self.vt * fast_softplus((v_res - self.p.res_v0) / self.vt)
        } else {
            self.res_law(v_res)
        };
        self.k = 4.0 * self.p.res_scale * law / self.res_law_4;
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update_mod(&mut self, v_mod: f64) {
        let bits = v_mod.to_bits();
        if bits == self.mod_key {
            return;
        }
        self.mod_key = bits;
        let p = &self.p;
        let x = (v_mod / p.mod_v_full).clamp(0.0, 1.0);
        self.mod_depth = (1.0 - p.mod_floor).mul_add(x, p.mod_floor);
    }

    /// The last cell's compliance limit: the current that holds its output node inside
    /// [`FilterParams::cell4_rails`] and its conductance (−∂i/∂v), for node voltage `v3`
    /// and tail current `i_tail`.
    #[inline]
    fn clamp4(&self, v3: f64, i_tail: f64) -> (f64, f64) {
        let (lo, hi) = self.p.cell4_rails;
        let (a_lo, a_hi) = ((lo - v3) / CELL4_SOFT, (v3 - hi) / CELL4_SOFT);
        if a_lo < -35.0 && a_hi < -35.0 {
            return (0.0, 0.0);
        }
        let g = CELL4_CLAMP * i_tail / CELL4_SOFT;
        let sig = |a: f64| 1.0 / (1.0 + (-a).det_exp());
        (
            g * CELL4_SOFT * (softplus(a_lo) - softplus(a_hi)),
            g * (sig(a_lo) + sig(a_hi)),
        )
    }

    #[inline]
    fn clamp4_fast(&self, v3: f64, i_tail: f64) -> (f64, f64) {
        let (lo, hi) = self.p.cell4_rails;
        let inv_soft = 1.0 / CELL4_SOFT;
        let (a_lo, a_hi) = ((lo - v3) * inv_soft, (v3 - hi) * inv_soft);
        if a_lo < -26.0 && a_hi < -26.0 {
            return (0.0, 0.0);
        }
        let g = CELL4_CLAMP * i_tail * inv_soft;
        (
            g * CELL4_SOFT * (fast_softplus(a_lo) - fast_softplus(a_hi)),
            g * (fast_logistic(a_lo) + fast_logistic(a_hi)),
        )
    }

    /// Advances one sample.
    ///
    /// * `v15`: pin-15 node voltage (see [`Filter::pin15`]), V;
    /// * `v_freq`, `v_res`, `v_mod`: frequency, resonance and FM-amount CV pins, V;
    /// * `fm`: modulation source (converter A slope, −1..1);
    /// * `four_pole`: pole switches on;
    /// * `z`: four unit-variance noise samples for the cells.
    ///
    /// Returns the filter-output pin voltage, V.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        v15: f64,
        v_freq: f64,
        v_res: f64,
        v_mod: f64,
        fm: f64,
        four_pole: bool,
        z: [f64; 4],
    ) -> f64 {
        let c = self.control(v_freq, v_res, v_mod, fm);
        self.step_controlled(v15, c, four_pole, z)
    }

    /// The control laws of one sample: resonance loop gain, FM depth and the expo
    /// solve (which depends only on the previous solution), as [`Filter::step`] applies
    /// them. A caller may run these ahead of the signal path.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn control(&mut self, v_freq: f64, v_res: f64, v_mod: f64, fm: f64) -> Control {
        self.update_res(v_res);
        self.update_mod(v_mod);
        // The FREQ pin's attenuator drives the reference side of the expo pair: a
        // higher pin voltage gives a lower cutoff (see the module docs). The FM current
        // is summed on the signal side.
        let x_expo = (-v_freq).mul_add(self.p.cv_div, self.mod_depth * self.p.fm_full * fm);
        self.update_expo(x_expo);
        Control {
            i_f: self.i_f,
            k: self.k,
        }
    }

    /// The signal path of one sample under control values `c` from
    /// [`Filter::control`].
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn step_controlled(
        &mut self,
        v15: f64,
        c: Control,
        four_pole: bool,
        z: [f64; 4],
    ) -> f64 {
        if !self.mode.is_cem_cascade() {
            return self.step_alternate(v15, c, four_pole, z[0]);
        }
        if self.precision == Precision::Fast {
            return self.step_controlled_fast(v15, c, four_pole, z);
        }
        let i_f = c.i_f;
        let h = self.h;
        let k = c.k;
        let k4 = self.p.k4;
        let vt = self.vt;
        // The input divider's output drives the first cell directly and the reference
        // base of the resonance pair (scaled by `comp`), so the pair amplifies the
        // difference between the filter's output and its input (see the module docs).
        // For pole-mixed non-LP modes, subtract only the slow DC baseline so the
        // feedback pair stays DC-balanced without boosting HF passband gain by (1 + k).
        let x_in = v15 * self.p.in_div;
        let x_ref = if self.mode == FilterType::Cem3396 {
            x_in * self.p.comp
        } else {
            self.alt.track_dc(x_in)
        };
        let i_tail: [f64; 4] = std::array::from_fn(|i| i_f * self.p.gm_ratio[i]);
        let g_o: [f64; 4] =
            std::array::from_fn(|i| i_tail[i] / if i == 3 { self.p.v_a4 } else { self.p.v_a });
        let sig = if self.noise_scale > 0.0 {
            sample_sigma(2.0 * ELEMENTARY_CHARGE * self.p.noise_factor * i_f, self.fs)
        } else {
            0.0
        };

        // Per-cell effective capacitance E, history R and θ.
        let mut e = [0.0; 4];
        let mut r = [0.0; 4];
        let mut th = [0.5; 4];
        let mut alpha = [0.0; 2];
        let mut beta = [0.0; 2];
        for i in 0..4 {
            let c = self.p.c_ext[i];
            let cp = self.p.c_node[i];
            let lin_g = i_tail[i] / (2.0 * vt) / if i == 3 { k4 } else { 1.0 };
            let n = sig * z[i] * self.sqrt_gm[i];
            if i < 2 {
                let s = self.sw[i];
                let (gs, vs) = if four_pole {
                    (1.0 / s.r_on, s.v_off)
                } else {
                    (G_LEAK, 0.0)
                };
                let cj = s.c_off;
                let e_est = cp + if four_pole { c } else { c * cj / (c + cj) };
                let a = h * lin_g / e_est;
                th[i] = if a <= 1.0 { 0.5 } else { 1.0 - 0.5 / a };
                let t = th[i];
                let den = cj + c + h * t * gs;
                let (v0, w0) = (self.v[i], self.w[i]);
                alpha[i] = c / den;
                beta[i] = (cj * w0 - c * (v0 - w0) - h * (1.0 - t) * gs * (w0 - vs)
                    + h * t * gs * vs)
                    / den;
                e[i] = c.mul_add(1.0 - alpha[i], cp);
                r[i] =
                    cp * v0 + c * (v0 - w0) + c * beta[i] + h * (1.0 - t) * self.f_prev[i] + h * n;
            } else {
                e[i] = cp + c;
                let g_cl = if i == 3 { self.g_clamp } else { 0.0 };
                let a = h * (lin_g + g_cl) / e[i];
                th[i] = if a <= 1.0 { 0.5 } else { 1.0 - 0.5 / a };
                r[i] = e[i] * self.v[i] + h * (1.0 - th[i]) * self.f_prev[i] + h * n;
            }
        }

        // Newton on the loop with O(N) resolution.
        let vl = 2.0 * vt * self.p.fb_range;
        let mut v = self.v;
        let mut u = self.u;
        let mut aa = [0.0; 4];
        let mut bb = [0.0; 4];
        for _ in 0..12 {
            for i in 0..4 {
                let x = if i == 0 { u } else { v[i - 1] };
                let (vd, dvd_dv) = if i == 3 {
                    (x - v[i] / k4, 1.0 / k4)
                } else {
                    (x - v[i], 1.0)
                };
                let (ic, g) = self.cell.current(vd, i_tail[i], vt);
                let (icl, gcl) = if i == 3 {
                    self.clamp4(v[3], i_tail[3])
                } else {
                    (0.0, 0.0)
                };
                let f0 = ic - g_o[i] * v[i] + icl;
                let fv = -g * dvd_dv - g_o[i] - gcl;
                let ht = h * th[i];
                let den = e[i] - ht * fv;
                aa[i] = (r[i] + ht * (f0 - g * x - fv * v[i])) / den;
                bb[i] = ht * g / den;
            }
            let y = v[3] / k4;
            let tf = ((y - x_ref) / vl).det_tanh();
            let dfb = tf.mul_add(-tf, 1.0);
            let u0 = x_in - k * vl.mul_add(tf, -(dfb * y));
            let kappa = k * dfb / k4;
            let (mut pp, mut qq) = (aa[0], bb[0]);
            for i in 1..4 {
                pp = aa[i] + bb[i] * pp;
                qq *= bb[i];
            }
            let v3 = qq.mul_add(u0, pp) / qq.mul_add(kappa, 1.0);
            let un = kappa.mul_add(-v3, u0);
            let mut nv = [0.0; 4];
            nv[0] = bb[0].mul_add(un, aa[0]);
            for i in 1..4 {
                nv[i] = bb[i].mul_add(nv[i - 1], aa[i]);
            }
            let mut err = (un - u).abs();
            for i in 0..4 {
                err = err.max((nv[i] - v[i]).abs() / if i == 3 { k4 } else { 1.0 });
            }
            v = nv;
            u = un;
            if err < TOL {
                break;
            }
        }
        for i in 0..4 {
            let x = if i == 0 { u } else { v[i - 1] };
            let vd = if i == 3 { x - v[i] / k4 } else { x - v[i] };
            let ic = self.cell.current(vd, i_tail[i], vt).0;
            let icl = if i == 3 {
                let (icl, gcl) = self.clamp4(v[3], i_tail[3]);
                self.g_clamp = gcl;
                icl
            } else {
                0.0
            };
            self.f_prev[i] = ic - g_o[i] * v[i] + icl;
        }
        for i in 0..2 {
            self.w[i] = alpha[i].mul_add(v[i], beta[i]);
        }
        self.v = v;
        self.u = u;
        let v_tap = if self.mode == FilterType::Cem3396 {
            v[3]
        } else {
            self.mode
                .mix_cem_stages([u, v[0], v[1], v[2], v[3] / k4], four_pole, k)
                * k4
        };
        let out = self.p.out_gain.mul_add(-v_tap, self.p.v_out_q);
        let (lo, hi) = self.p.out_rails;
        let (a_hi, a_lo) = ((out - hi) / OUT_SOFT, (lo - out) / OUT_SOFT);
        let clamped = out - OUT_SOFT * softplus(a_hi) + OUT_SOFT * softplus(a_lo);
        self.alt.finish_out(clamped)
    }

    /// Runs one of the alternate nonlinear filter topologies (`Ladder`, `SEM`, `MS-20`,
    /// `Diode 303`, `Comb`, `Formant`) and maps its output back onto the CEM3396 pin-23
    /// voltage scale and soft output rails.
    #[inline]
    fn step_alternate(&mut self, v15: f64, c: Control, four_pole: bool, z0: f64) -> f64 {
        let x_in = v15 * self.p.in_div;
        let x_dc = self.alt.track_dc(x_in);
        let x_ac = x_in - x_dc;
        let fc = c.i_f * self.inv_2vt / (std::f64::consts::TAU * 33e-9);
        let y_cell = self.alt.step_alt(self.mode, x_ac, fc, c.k, four_pole, z0);
        let out = self
            .p
            .out_gain
            .mul_add(-(y_cell * self.p.k4), self.p.v_out_q);
        let clamped = if out > self.out_lo_safe && out < self.out_hi_safe {
            out
        } else {
            let (lo, hi) = self.p.out_rails;
            let inv_soft = 1.0 / OUT_SOFT;
            let (a_hi, a_lo) = ((out - hi) * inv_soft, (lo - out) * inv_soft);
            out - OUT_SOFT * fast_softplus(a_hi) + OUT_SOFT * fast_softplus(a_lo)
        };
        self.alt.finish_out(clamped)
    }

    /// Dedicated [`Precision::Fast`] path for [`Filter::step_controlled`].
    ///
    /// At 2× OS (`fs < 150 kHz`), applies bilinear frequency prewarping (`h_w = h * tan(x)/x`)
    /// to grounded cells, raises the grounded `θ = 0.5` ceiling to `a <= 4.0`, and performs
    /// filter-only 2× internal sub-stepping when actively resonant or driven to suppress
    /// nonlinear `tanh` folding without paying global 4× OS cost.
    #[inline]
    #[allow(clippy::too_many_lines)]
    fn step_controlled_fast(&mut self, v15: f64, c: Control, four_pole: bool, z: [f64; 4]) -> f64 {
        let i_f = c.i_f;
        let k = c.k;
        let inv_k4 = self.inv_k4;
        let i_tail = [
            i_f * self.p.gm_ratio[0],
            i_f * self.p.gm_ratio[1],
            i_f * self.p.gm_ratio[2],
            i_f * self.p.gm_ratio[3],
        ];
        let g_o = [
            i_tail[0] * self.inv_va[0],
            i_tail[1] * self.inv_va[1],
            i_tail[2] * self.inv_va[2],
            i_tail[3] * self.inv_va[3],
        ];
        let substep = self.fs < 150_000.0;
        let sig = if self.noise_scale > 0.0 {
            if (i_f - self.sig_i_f).abs() > 1e-4 * self.sig_i_f.max(1e-12) {
                self.sig_i_f = i_f;
                // Both 0.5*h substeps share the same `z` draw, so total injected charge is
                // `2 * (0.5 * h) * sig * z = h * sig * z`; use `self.fs` (not `2 * self.fs`)
                // so in-band filter shot noise stays at physical 0 dB across 2×/4×/8× OS.
                self.sig_cached =
                    sample_sigma(2.0 * ELEMENTARY_CHARGE * self.p.noise_factor * i_f, self.fs);
            }
            self.sig_cached
        } else {
            0.0
        };

        let x_in = v15 * self.p.in_div;
        let x_dc_alt = if self.mode == FilterType::Cem3396 {
            0.0
        } else {
            self.alt.track_dc(x_in)
        };

        if substep {
            let v15_mid = 0.5 * (self.prev_sig + v15);
            let x_mid = v15_mid * self.p.in_div;
            let x_ref_mid = if self.mode == FilterType::Cem3396 {
                x_mid * self.p.comp
            } else {
                x_dc_alt
            };
            self.step_controlled_fast_core(
                x_mid, x_ref_mid, i_f, k, i_tail, g_o, sig, four_pole, z, true,
            );
            let x_ref = if self.mode == FilterType::Cem3396 {
                x_in * self.p.comp
            } else {
                x_dc_alt
            };
            self.step_controlled_fast_core(
                x_in, x_ref, i_f, k, i_tail, g_o, sig, four_pole, z, true,
            );
        } else {
            let x_ref = if self.mode == FilterType::Cem3396 {
                x_in * self.p.comp
            } else {
                x_dc_alt
            };
            self.step_controlled_fast_core(
                x_in, x_ref, i_f, k, i_tail, g_o, sig, four_pole, z, false,
            );
        }
        self.prev_sig = v15;

        let v = self.v;
        let u = self.u;
        let v_tap = if self.mode == FilterType::Cem3396 {
            v[3]
        } else {
            self.mode
                .mix_cem_stages([u, v[0], v[1], v[2], v[3] * inv_k4], four_pole, k)
                * self.p.k4
        };
        let out = self.p.out_gain.mul_add(-v_tap, self.p.v_out_q);
        let clamped = if out > self.out_lo_safe && out < self.out_hi_safe {
            out
        } else {
            let (lo, hi) = self.p.out_rails;
            let inv_soft = 1.0 / OUT_SOFT;
            let (a_hi, a_lo) = ((out - hi) * inv_soft, (lo - out) * inv_soft);
            out - OUT_SOFT * fast_softplus(a_hi) + OUT_SOFT * fast_softplus(a_lo)
        };
        self.alt.finish_out(clamped)
    }

    /// Single fast-mode integration step of duration `h` (`sub == false`) or `0.5 * h`
    /// (`sub == true`), advancing `self.v`, `self.u`, `self.w`, `self.f_prev`, and
    /// `self.g_clamp`.
    #[inline]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn step_controlled_fast_core(
        &mut self,
        x_in: f64,
        x_ref: f64,
        i_f: f64,
        k: f64,
        i_tail: [f64; 4],
        g_o: [f64; 4],
        sig: f64,
        four_pole: bool,
        z: [f64; 4],
        sub: bool,
    ) {
        let h = if sub { 0.5 * self.h } else { self.h };
        let inv_k4 = self.inv_k4;
        let vt = self.vt;
        let inv_2vt = self.inv_2vt;
        let fast_2x = self.fs < 150_000.0;
        let fp = usize::from(four_pole);
        let h_w = if fast_2x {
            // At 192 kHz internal sub-step rate, `x = π * f_c / 192_000 <= 0.5` covers
            // up to 30.6 kHz with `tan(x)/x <= 1.093`, keeping prewarping smooth and
            // strictly bounded without inflating `h_w` on wide-open filters.
            let base_x = i_f * h * self.warp_x_scale[fp];
            let x = (base_x * self.warp_ron_scale[fp].mul_add(i_f, 1.0)).min(0.5);
            h * fast_tan_ratio(x)
        } else {
            h
        };
        let half_h = 0.5 * h;
        let half_hw = 0.5 * h_w;
        let i_f_half_max = if sub {
            self.i_f_half_max_sub[fp]
        } else {
            self.i_f_half_max[fp]
        };
        let (e, r, ht_arr, alpha, beta) = if i_f <= i_f_half_max && self.g_clamp == 0.0 {
            let e = if sub {
                self.e_half_sub[fp]
            } else {
                self.e_half[fp]
            };
            let (al0, bw0, bc0, rw0, rc0) = if sub {
                self.half_fast_sub[fp][0]
            } else {
                self.half_fast[fp][0]
            };
            let (al1, bw1, bc1, rw1, rc1) = if sub {
                self.half_fast_sub[fp][1]
            } else {
                self.half_fast[fp][1]
            };
            let beta = [
                bw0.mul_add(self.w[0], (-al0).mul_add(self.v[0], bc0)),
                bw1.mul_add(self.w[1], (-al1).mul_add(self.v[1], bc1)),
            ];
            let h_sig = h * sig;
            let ht01 = if four_pole { half_hw } else { half_h };
            let r = [
                e[0].mul_add(
                    self.v[0],
                    rw0.mul_add(
                        self.w[0],
                        ht01.mul_add(self.f_prev[0], (h_sig * self.sqrt_gm[0]).mul_add(z[0], rc0)),
                    ),
                ),
                e[1].mul_add(
                    self.v[1],
                    rw1.mul_add(
                        self.w[1],
                        ht01.mul_add(self.f_prev[1], (h_sig * self.sqrt_gm[1]).mul_add(z[1], rc1)),
                    ),
                ),
                e[2].mul_add(
                    self.v[2],
                    half_hw.mul_add(self.f_prev[2], h_sig * self.sqrt_gm[2] * z[2]),
                ),
                e[3].mul_add(
                    self.v[3],
                    half_hw.mul_add(self.f_prev[3], h_sig * self.sqrt_gm[3] * z[3]),
                ),
            ];
            (e, r, [ht01, ht01, half_hw, half_hw], [al0, al1], beta)
        } else {
            let mut e = [0.0; 4];
            let mut r = [0.0; 4];
            let mut ht_arr = [0.0; 4];
            let mut alpha = [0.0; 2];
            let mut beta = [0.0; 2];
            let grounded_a_max = 1.0;
            for i in 0..2 {
                let c_ext = self.p.c_ext[i];
                let cp = self.p.c_node[i];
                let lin_g = i_tail[i] * inv_2vt;
                let n = sig * z[i] * self.sqrt_gm[i];
                let s = self.sw[i];
                let cj = s.c_off;
                let a = h * lin_g * self.inv_e_est_01[fp][i];
                let a_max = if four_pole { grounded_a_max } else { 1.0 };
                let (v0, w0) = (self.v[i], self.w[i]);
                if a <= a_max {
                    let (inv_den, al, ei, ht_gs, ht_gs_vs) = if sub {
                        self.half_01_sub[fp][i]
                    } else {
                        self.half_01[fp][i]
                    };
                    let ht_i = if four_pole { half_hw } else { half_h };
                    ht_arr[i] = ht_i;
                    alpha[i] = al;
                    let vs = if four_pole { s.v_off } else { 0.0 };
                    beta[i] =
                        (cj * w0 - c_ext * (v0 - w0) - ht_gs * (w0 - vs) + ht_gs_vs) * inv_den;
                    e[i] = ei;
                    r[i] = cp * v0
                        + c_ext * (v0 - w0)
                        + c_ext * beta[i]
                        + ht_i * self.f_prev[i]
                        + h * n;
                } else {
                    let (gs, vs) = if four_pole {
                        (self.inv_r_on[i], s.v_off)
                    } else {
                        (G_LEAK, 0.0)
                    };
                    let t = 1.0 - 0.5 / a;
                    let h_cell = if four_pole { h_w } else { h };
                    ht_arr[i] = h_cell * t;
                    let ht_sw = h * t;
                    let inv_den = 1.0 / (cj + c_ext + ht_sw * gs);
                    alpha[i] = c_ext * inv_den;
                    beta[i] = (cj * w0 - c_ext * (v0 - w0) - h * (1.0 - t) * gs * (w0 - vs)
                        + ht_sw * gs * vs)
                        * inv_den;
                    e[i] = c_ext.mul_add(1.0 - alpha[i], cp);
                    r[i] = cp * v0
                        + c_ext * (v0 - w0)
                        + c_ext * beta[i]
                        + h_cell * (1.0 - t) * self.f_prev[i]
                        + h * n;
                }
            }
            for i in 2..4 {
                let lin_g = i_tail[i] * inv_2vt * if i == 3 { inv_k4 } else { 1.0 };
                let n = sig * z[i] * self.sqrt_gm[i];
                let ei = self.e_23[i - 2];
                e[i] = ei;
                let g_cl = if i == 3 { self.g_clamp } else { 0.0 };
                let a = h * (lin_g + g_cl) * self.inv_e_23[i - 2];
                let a_max = if g_cl == 0.0 { grounded_a_max } else { 1.0 };
                if a <= a_max {
                    ht_arr[i] = half_hw;
                    r[i] = ei.mul_add(self.v[i], half_hw.mul_add(self.f_prev[i], h * n));
                } else {
                    let t = 1.0 - 0.5 / a;
                    ht_arr[i] = h_w * t;
                    r[i] = ei.mul_add(self.v[i], (h_w * (1.0 - t)).mul_add(self.f_prev[i], h * n));
                }
            }
            (e, r, ht_arr, alpha, beta)
        };

        // Precompute `e + ht * g_o` outside the Newton loop so `e` and `g_o` do not stay live
        // across iterations and 4 FMAs per iteration are eliminated.
        let e_go = [
            ht_arr[0].mul_add(g_o[0], e[0]),
            ht_arr[1].mul_add(g_o[1], e[1]),
            ht_arr[2].mul_add(g_o[2], e[2]),
            ht_arr[3].mul_add(g_o[3], e[3]),
        ];

        let vl = 2.0 * vt * self.p.fb_range;
        let inv_vl = self.inv_vl;
        let mut v = [
            2.0f64.mul_add(self.v[0], -self.v_prev[0]),
            2.0f64.mul_add(self.v[1], -self.v_prev[1]),
            2.0f64.mul_add(self.v[2], -self.v_prev[2]),
            2.0f64.mul_add(self.v[3], -self.v_prev[3]),
        ];
        let mut u = 2.0f64.mul_add(self.u, -self.u_prev);
        let mut lin_vd = [0.0; 4];
        let mut lin_ic = [0.0; 4];
        let mut lin_g = [0.0; 4];
        let lo_safe = self.cell4_lo_safe;
        let hi_safe = self.cell4_hi_safe;

        for iter in 0..12 {
            // Fused `vd -> tanh -> ic, g -> ht*g -> inv_den -> aa, bb`.
            let vd = [u - v[0], v[0] - v[1], v[1] - v[2], v[2] - v[3] * inv_k4];
            let (ic, g) = self.cell.current_fast_4(vd, i_tail, vt, inv_2vt);
            let (icl, gcl) = if v[3] > lo_safe && v[3] < hi_safe {
                (0.0, 0.0)
            } else {
                self.clamp4_fast(v[3], i_tail[3])
            };
            let ht_g0 = ht_arr[0] * g[0];
            let ht_g1 = ht_arr[1] * g[1];
            let ht_g2 = ht_arr[2] * g[2];
            let ht_g3 = ht_arr[3] * g[3];
            let inv_den = recip_4([
                e_go[0] + ht_g0,
                e_go[1] + ht_g1,
                e_go[2] + ht_g2,
                ht_g3.mul_add(inv_k4, ht_arr[3].mul_add(gcl, e_go[3])),
            ]);
            let aa0 = ht_g0.mul_add(-vd[0], ht_arr[0].mul_add(ic[0], r[0])) * inv_den[0];
            let bb0 = ht_g0 * inv_den[0];
            let aa1 = ht_g1.mul_add(-vd[1], ht_arr[1].mul_add(ic[1], r[1])) * inv_den[1];
            let bb1 = ht_g1 * inv_den[1];
            let aa2 = ht_g2.mul_add(-vd[2], ht_arr[2].mul_add(ic[2], r[2])) * inv_den[2];
            let bb2 = ht_g2 * inv_den[2];
            let aa3 = ht_g3.mul_add(
                -vd[3],
                ht_arr[3].mul_add(ic[3] + gcl.mul_add(v[3], icl), r[3]),
            ) * inv_den[3];
            let bb3 = ht_g3 * inv_den[3];

            let y = v[3] * inv_k4;
            let tf = fast_tanh((y - x_ref) * inv_vl);
            let dfb = tf.mul_add(-tf, 1.0);
            let u0 = x_in - k * vl.mul_add(tf, -(dfb * y));
            let kappa = k * dfb * inv_k4;
            let pp = bb3.mul_add(bb2.mul_add(bb1.mul_add(aa0, aa1), aa2), aa3);
            let qq = bb0 * bb1 * bb2 * bb3;
            let v3 = qq.mul_add(u0, pp) / qq.mul_add(kappa, 1.0);
            let un = kappa.mul_add(-v3, u0);
            let nv0 = bb0.mul_add(un, aa0);
            let nv1 = bb1.mul_add(nv0, aa1);
            let nv2 = bb2.mul_add(nv1, aa2);
            let nv3 = bb3.mul_add(nv2, aa3);
            let err = (un - u)
                .abs()
                .max((nv0 - v[0]).abs())
                .max((nv1 - v[1]).abs())
                .max((nv2 - v[2]).abs())
                .max((nv3 - v[3]).abs() * inv_k4);
            v = [nv0, nv1, nv2, nv3];
            u = un;
            // With quadratic Newton convergence (curvature ~1/(2 V_T) ≈ 18.6 V^-1), a
            // first-iteration step below 1.2e-4 V leaves residual error < 3e-7 V,
            // saving a redundant verification iteration on smooth samples.
            if err < TOL_FAST || (iter == 0 && err < 1.2e-4) || iter == 11 {
                lin_vd = vd;
                lin_ic = ic;
                lin_g = g;
                break;
            }
        }
        self.f_prev[0] = lin_g[0].mul_add((u - v[0]) - lin_vd[0], lin_ic[0]) - g_o[0] * v[0];
        self.f_prev[1] = lin_g[1].mul_add((v[0] - v[1]) - lin_vd[1], lin_ic[1]) - g_o[1] * v[1];
        self.f_prev[2] = lin_g[2].mul_add((v[1] - v[2]) - lin_vd[2], lin_ic[2]) - g_o[2] * v[2];
        {
            let vd = v[2] - v[3] * inv_k4;
            let ic = lin_g[3].mul_add(vd - lin_vd[3], lin_ic[3]);
            let (icl, gcl) = if v[3] > lo_safe && v[3] < hi_safe {
                (0.0, 0.0)
            } else {
                self.clamp4_fast(v[3], i_tail[3])
            };
            self.g_clamp = gcl;
            self.f_prev[3] = ic - g_o[3] * v[3] + icl;
        }
        self.v_prev = self.v;
        self.u_prev = self.u;
        self.w[0] = alpha[0].mul_add(v[0], beta[0]);
        self.w[1] = alpha[1].mul_add(v[1], beta[1]);
        self.v = v;
        self.u = u;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::tolerance::Tolerances;

    fn filter() -> Filter {
        let mut d = Draw::new(Rng::new(3), Tolerances::nominal());
        let p = FilterParams::draw(&mut d, 12.0, -5.0);
        Filter::new(p, 384_000.0, T_REF_CURTIS, T_REF_CURTIS, false)
    }

    #[test]
    fn nominal_pole_at_zero_volts() {
        let mut f = filter();
        f.step(0.0, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
        assert!((f.cutoff_hz() - F_POLE_0V).abs() < 1.0, "{}", f.cutoff_hz());
    }

    #[test]
    fn dc_levels_match_gain_set_figures() {
        // Full-scale DC (pulse at 100 %) at pin 15 → output ≈ 0 V; none → 2.6 V. The
        // resonance pair sees output minus input, so resonance does not move it.
        for v_res in [0.0, 3.0, 3.8] {
            let mut f = filter();
            let v15 = f.pin15(1.0, 0.0, 0.0);
            let mut out = 0.0;
            for _ in 0..40_000 {
                out = f.step(v15, -2.0, v_res, 0.0, 0.0, true, [0.0; 4]);
            }
            assert!(out.abs() < 0.03, "{out} at {v_res} V");
        }
    }

    #[test]
    fn half_volt_per_octave_falling() {
        // A higher FREQ voltage lowers the cutoff.
        let mut f = filter();
        f.step(0.0, 1.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
        let a = f.cutoff_hz();
        f.step(0.0, 1.5, 0.0, 0.0, 0.0, true, [0.0; 4]);
        let b = f.cutoff_hz();
        assert!((a / b - 2.0).abs() < 0.01, "{}", a / b);
    }

    /// Measures steady-state AC RMS of `f` driven by a sine at `freq_hz` (at `fc ≈ 1590 Hz`).
    fn sine_gain(
        ty: FilterType,
        four_pole: bool,
        freq_hz: f64,
        v_res: f64,
        prec: Precision,
    ) -> f64 {
        let mut d = Draw::new(Rng::new(3), Tolerances::nominal());
        let p = FilterParams::draw(&mut d, 12.0, -5.0);
        let fs = 96_000.0; // 2x oversampling (realtime default)
        let mut f = Filter::new(p, fs, T_REF_CURTIS, T_REF_CURTIS, false);
        f.set_precision(prec);
        f.set_filter_type(ty);
        let v_dc = f.pin15(0.5, 0.0, 0.0);
        // Settle DC tracker and filter state.
        let settle = 6_000;
        let measure = 4_000;
        let mut sum = 0.0;
        let mut sum2 = 0.0;
        for i in 0..(settle + measure) {
            let sig = 0.5 + 0.35 * (std::f64::consts::TAU * freq_hz * f64::from(i) / fs).det_sin();
            let v15 = f.pin15(sig, 0.0, 0.0);
            let _ = v_dc;
            let y = f.step(v15, 0.0, v_res, 0.0, 0.0, four_pole, [0.0; 4]);
            assert!(
                y.is_finite(),
                "{ty:?} fp={four_pole} produced non-finite {y}"
            );
            if i >= settle {
                sum += y;
                sum2 += y * y;
            }
        }
        let n = f64::from(measure);
        let mean = sum / n;
        (sum2 / n - mean * mean).max(0.0).sqrt()
    }

    #[test]
    fn all_filter_types_match_expected_responses_and_stay_stable() {
        for prec in [Precision::Reference, Precision::Fast] {
            // Low-pass modes pass 150 Hz and strongly attenuate 8 kHz (fc ≈ 1590 Hz).
            for (ty, fp) in [
                (FilterType::Cem3396, true),
                (FilterType::Cem3396, false),
                (FilterType::Ladder, true),
                (FilterType::Ladder, false),
                (FilterType::SemLpHp, false),
                (FilterType::Ms20, true),
                (FilterType::Diode303, true),
                (FilterType::Diode303, false),
            ] {
                let lo = sine_gain(ty, fp, 150.0, 0.0, prec);
                let hi = sine_gain(ty, fp, 8000.0, 0.0, prec);
                assert!(
                    lo > hi * 4.0 && lo > 0.1,
                    "{prec:?} {ty:?} fp={fp}: expected LP (lo={lo:.4}, hi={hi:.4})"
                );
            }

            // High-pass modes attenuate 150 Hz and pass 8 kHz.
            for (ty, fp) in [
                (FilterType::CemHighPass, true),
                (FilterType::CemHighPass, false),
                (FilterType::SemLpHp, true),
                (FilterType::Ms20, false),
            ] {
                let lo = sine_gain(ty, fp, 150.0, 0.0, prec);
                let hi = sine_gain(ty, fp, 8000.0, 0.0, prec);
                assert!(
                    hi > lo * 4.0 && hi > 0.1,
                    "{prec:?} {ty:?} fp={fp}: expected HP (lo={lo:.4}, hi={hi:.4})"
                );
            }

            // Band-pass modes peak at fc (1590 Hz) and attenuate both 150 Hz and 8 kHz.
            for (ty, fp) in [
                (FilterType::CemBandPass, true),
                (FilterType::CemBandPass, false),
                (FilterType::SemBpNotch, false),
            ] {
                let lo = sine_gain(ty, fp, 150.0, 0.0, prec);
                let mid = sine_gain(ty, fp, 1590.0, 0.0, prec);
                let hi = sine_gain(ty, fp, 8000.0, 0.0, prec);
                assert!(
                    mid > lo * 2.5 && mid > hi * 2.5 && mid > 0.1,
                    "{prec:?} {ty:?} fp={fp}: expected BP (lo={lo:.4}, mid={mid:.4}, hi={hi:.4})"
                );
            }

            // Notch modes dip sharply at fc (1590 Hz) while passing 150 Hz and 8 kHz.
            for (ty, fp) in [
                (FilterType::CemNotch, true),
                (FilterType::CemNotch, false),
                (FilterType::SemBpNotch, true),
            ] {
                let lo = sine_gain(ty, fp, 150.0, 0.0, prec);
                let mid = sine_gain(ty, fp, 1590.0, 0.0, prec);
                let hi = sine_gain(ty, fp, 8000.0, 0.0, prec);
                assert!(
                    lo > mid * 3.0 && hi > mid * 3.0 && lo > 0.1,
                    "{prec:?} {ty:?} fp={fp}: expected Notch (lo={lo:.4}, mid={mid:.4}, hi={hi:.4})"
                );
            }

            // 4-stage CEM Phaser notches at tan(pi/8)*fc ≈ 659 Hz and passes fc ≈ 1590 Hz.
            let ph_notch = sine_gain(FilterType::CemPhaser, true, 659.0, 0.0, prec);
            let ph_mid = sine_gain(FilterType::CemPhaser, true, 1590.0, 0.0, prec);
            assert!(
                ph_mid > ph_notch * 3.0 && ph_mid > 0.1,
                "{prec:?} CemPhaser4: expected phaser notch (notch={ph_notch:.4}, mid={ph_mid:.4})"
            );

            // Comb resonator: positive resonates at fc, negative resonates at fc/2.
            let comb_pos_peak = sine_gain(FilterType::Comb, true, 1590.0, 3.5, prec);
            let comb_pos_dip = sine_gain(FilterType::Comb, true, 795.0, 3.5, prec);
            assert!(
                comb_pos_peak > comb_pos_dip * 2.0,
                "{prec:?} Comb+: expected peak at fc ({comb_pos_peak:.4} vs {comb_pos_dip:.4})"
            );
            let comb_neg_peak = sine_gain(FilterType::Comb, false, 1590.0, 3.5, prec);
            let comb_neg_dip = sine_gain(FilterType::Comb, false, 3180.0, 3.5, prec);
            assert!(
                comb_neg_peak > comb_neg_dip * 2.0,
                "{prec:?} Comb-: expected peak at fc ({comb_neg_peak:.4} vs {comb_neg_dip:.4})"
            );

            // Formant filter at fc ≈ 1590 Hz sits near vowel "I" (F1 ≈ 303 Hz, F2 ≈ 1957 Hz,
            // deep valley around 900 Hz, suppressed sub at 60 Hz).
            for fp in [false, true] {
                let f1 = sine_gain(FilterType::Formant, fp, 303.0, 2.5, prec);
                let f2 = sine_gain(FilterType::Formant, fp, 1957.0, 2.5, prec);
                let valley = sine_gain(FilterType::Formant, fp, 900.0, 2.5, prec);
                let sub = sine_gain(FilterType::Formant, fp, 60.0, 2.5, prec);
                assert!(
                    f1 > sub * 3.0 && f2 > valley * 2.5 && f1 > 0.1,
                    "{prec:?} Formant fp={fp}: expected vocal peaks (f1={f1:.4}, f2={f2:.4}, valley={valley:.4}, sub={sub:.4})"
                );
            }
        }
    }

    #[test]
    fn all_filter_types_survive_max_resonance_audio_fm_and_live_switching() {
        let mut d = Draw::new(Rng::new(7), Tolerances::nominal());
        let p = FilterParams::draw(&mut d, 12.0, -5.0);
        let fs = 96_000.0;
        let mut f = Filter::new(p, fs, T_REF_CURTIS, T_REF_CURTIS, false);
        f.set_precision(Precision::Fast);

        // Sweep through every filter type + pole switch while applying full resonance (5 V)
        // and audio-rate filter FM (4.5 V) with an active signal: must stay finite, bounded,
        // and free of extreme step clicks across switches.
        let mut prev = f.step(f.pin15(0.5, 0.0, 0.0), 0.0, 5.0, 4.5, 0.0, true, [0.0; 4]);
        let mut max_switch_step = 0.0_f64;
        for &ty in &FilterType::ALL {
            f.set_filter_type(ty);
            for fp in [false, true] {
                for i in 0..1024 {
                    let t = f64::from(i) / fs;
                    let sig = 0.5 + 0.4 * (std::f64::consts::TAU * 220.0 * t).det_sin();
                    let fm = (std::f64::consts::TAU * 330.0 * t).det_sin();
                    let v15 = f.pin15(sig, 0.0, 0.0);
                    let z = [(f64::from(i) * 0.13).det_sin(); 4];
                    let y = f.step(v15, 0.2, 5.0, 4.5, fm, fp, z);
                    assert!(y.is_finite() && y.abs() < 15.0, "{ty:?} fp={fp}: out={y}");
                    if i == 0 && !fp {
                        max_switch_step = max_switch_step.max((y - prev).abs());
                    }
                    prev = y;
                }
            }
        }
        assert!(
            max_switch_step < 0.25,
            "live filter switch step too sharp: {max_switch_step:.4} V"
        );
    }

    #[test]
    fn fast_tan_ratio_accuracy_across_prewarp_range() {
        assert!((fast_tan_ratio(0.0) - 1.0).abs() < 1e-15);
        let mut max_rel = 0.0_f64;
        for i in 1..=2000 {
            let x = (0.45 * std::f64::consts::PI) * f64::from(i) / 2000.0;
            let exact = x.det_tan() / x;
            let approx = fast_tan_ratio(x);
            max_rel = max_rel.max((approx - exact).abs() / exact);
        }
        assert!(max_rel < 1e-6, "fast_tan_ratio max_rel = {max_rel:.3e}");
    }

    #[test]
    fn fast_tanh_4_matches_exact_across_all_regimes() {
        let cases: [[f64; 4]; 6] = [
            [0.0, 0.1, -0.35, 0.64],
            [0.65, 1.2, -1.9, 2.0],
            [2.01, -3.5, 0.15, 7.5],
            [-11.0, 11.0, -25.0, 40.0],
            [2.5, 0.0, -0.001, -4.2],
            [-2.05, 2.05, -0.5, 0.5],
        ];
        for c in cases {
            let got = fast_tanh_4(c);
            for i in 0..4 {
                let exact = c[i].det_tanh();
                let err = (got[i] - exact).abs();
                assert!(
                    err < 2e-8,
                    "fast_tanh_4({c:?})[{i}]: got {} vs exact {exact} (err {err:.3e})",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn update_expo_fast_matches_reference_across_fifteen_octaves() {
        let mut d = Draw::new(Rng::new(19), Tolerances::nominal());
        let p = FilterParams::draw(&mut d, 12.0, -5.0);
        let mut f_ref = Filter::new(p, 96_000.0, T_REF_CURTIS, T_REF_CURTIS, false);
        let mut f_fast = Filter::new(p, 96_000.0, T_REF_CURTIS, T_REF_CURTIS, false);
        f_fast.set_precision(Precision::Fast);

        // Large jumps across the full −2.5..+5.0 V (~15-octave) sweep range.
        for v_freq in [5.0, -2.5, 3.5, -2.0, 0.0, -1.5, 4.5, -2.4, 1.0, -2.5] {
            f_ref.control(v_freq, 0.0, 0.0, 0.0);
            f_fast.control(v_freq, 0.0, 0.0, 0.0);
            let rel = (f_fast.tail_current() - f_ref.tail_current()).abs() / f_ref.tail_current();
            assert!(
                rel < 1e-9,
                "large jump v_freq={v_freq}: rel err {rel:.3e} ({} vs {})",
                f_fast.tail_current(),
                f_ref.tail_current()
            );
        }
        // Small smooth steps testing the widened `|dy| < 0.04` no-exp path.
        let mut v = 2.0;
        for _ in 0..400 {
            v -= 0.011;
            f_ref.control(v, 0.0, 0.0, 0.0);
            f_fast.control(v, 0.0, 0.0, 0.0);
            let rel = (f_fast.tail_current() - f_ref.tail_current()).abs() / f_ref.tail_current();
            assert!(
                rel < 1e-8,
                "smooth sweep v={v:.3}: rel err {rel:.3e} ({} vs {})",
                f_fast.tail_current(),
                f_ref.tail_current()
            );
        }
    }

    /// Small-signal complex transfer gain `H(freq)` at `fs` via exact coherent demodulation.
    fn small_signal_transfer(
        p: &FilterParams,
        fs: f64,
        prec: Precision,
        v_freq: f64,
        freq: f64,
    ) -> (f64, f64) {
        let mut f = Filter::new(*p, fs, T_REF_CURTIS, T_REF_CURTIS, false);
        f.set_precision(prec);
        let amp = 0.004;
        let settle = 2_000_usize;
        let cycles = 32.0_f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = (cycles * fs / freq).round() as usize;
        let mut re = 0.0;
        let mut im = 0.0;
        for i in 0..(settle + n) {
            #[allow(clippy::cast_precision_loss)]
            let ph = std::f64::consts::TAU * freq * (i as f64) / fs;
            let y = f.step(amp * ph.det_sin(), v_freq, 0.0, 0.0, 0.0, true, [0.0; 4]) - p.v_out_q;
            if i >= settle {
                re += y * ph.det_sin();
                im += y * ph.det_cos();
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = 2.0 / ((n as f64) * amp);
        (re * scale, im * scale)
    }

    #[test]
    fn fast_96k_cutoff_tracks_within_two_cents_at_10_to_15_khz() {
        let mut d = Draw::new(Rng::new(3), Tolerances::nominal());
        let p = FilterParams::draw(&mut d, 12.0, -5.0);
        // v_freq = -1.33 V (~10 kHz) and -1.62 V (~15 kHz) on nominal 0.5 V/oct unit.
        for v_freq in [-1.33, -1.62] {
            let mut probe = Filter::new(p, 96_000.0, T_REF_CURTIS, T_REF_CURTIS, false);
            probe.set_precision(Precision::Fast);
            probe.control(v_freq, 0.0, 0.0, 0.0);
            let fc = probe.cutoff_hz();
            assert!((9_500.0..16_000.0).contains(&fc), "unexpected fc={fc}");

            // Binary-search the exact −180° phase-crossing frequency (the 4-pole pole /
            // self-oscillation frequency) for both 384 kHz Reference and 96 kHz Fast.
            let find_f180 = |fs: f64, prec: Precision| -> f64 {
                let (mut lo, mut hi) = (0.9 * fc, 1.1 * fc);
                for _ in 0..18 {
                    let mid = 0.5 * (lo + hi);
                    let (re, im) = small_signal_transfer(&p, fs, prec, v_freq, mid);
                    // Filter output is inverting (`-out_gain * v3`): at DC, H = +1 (in-phase
                    // with sin? No: inverting output gives re < 0 at DC, so at -180 deg
                    // `re > 0` and `im` crosses from `+` (above -180) to `-` (below -180)).
                    // Use phase sign: as f rises past f_180, `im` flips sign.
                    let _ = re;
                    if im > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            };

            // Compare 96 kHz Fast against the true continuous-time pole frequency (obtained by
            // unwarping the 384 kHz Reference bilinear frequency, which itself sits −4 to −9
            // cents flat at 10–15 kHz).
            let fs_ref = 384_000.0;
            let f_ref_disc = find_f180(fs_ref, Precision::Reference);
            let f_cont = (fs_ref / std::f64::consts::PI)
                * (std::f64::consts::PI * f_ref_disc / fs_ref).det_tan();
            let f_fast = find_f180(96_000.0, Precision::Fast);
            let cents = 1200.0 * (f_fast / f_cont).det_log2();
            eprintln!(
                "fc={fc:.1} Hz (v_freq={v_freq}): 96k Fast={f_fast:.2} Hz vs cont={f_cont:.2} Hz \
                 (384k Ref={f_ref_disc:.2} Hz), err={cents:+.2} cents"
            );
            assert!(
                cents.abs() < 2.0,
                "fc={fc:.1} Hz (v_freq={v_freq}): 96k Fast={f_fast:.2} Hz vs cont={f_cont:.2} Hz ({cents:+.2} cents)"
            );
        }
    }

    #[test]
    fn fast_96k_open_filter_has_no_nyquist_ringing() {
        let mut d = Draw::new(Rng::new(7), Tolerances::nominal());
        let p = FilterParams::draw(&mut d, 12.0, -5.0);
        // Wide-open filter (v_freq = -3.0 V, f_c >> 20 kHz) must stay strictly non-oscillatory
        // at 96 kHz Fast and closely match 384 kHz Reference RMS without Nyquist ringing.
        for four_pole in [true, false] {
            let mut f96 = Filter::new(p, 96_000.0, T_REF_CURTIS, T_REF_CURTIS, false);
            f96.set_precision(Precision::Fast);
            let mut f384 = Filter::new(p, 384_000.0, T_REF_CURTIS, T_REF_CURTIS, false);
            f384.set_precision(Precision::Reference);

            let n96 = 4096usize;
            let mut y96 = Vec::with_capacity(n96);
            let mut y384 = Vec::with_capacity(n96);
            for i in 0..n96 {
                #[allow(clippy::cast_precision_loss)]
                let ph = ((i as f64) * 261.63 / 96_000.0).fract();
                let x = 0.6 * (2.0 * ph - 1.0);
                let out96 = f96.step(x, -3.0, 0.0, 0.0, 0.0, four_pole, [0.0; 4]) - p.v_out_q;
                y96.push(out96);
                let mut out384 = 0.0;
                for s in 0..4 {
                    #[allow(clippy::cast_precision_loss)]
                    let ph4 = (((4 * i + s) as f64) * 261.63 / 384_000.0).fract();
                    let x4 = 0.6 * (2.0 * ph4 - 1.0);
                    out384 = f384.step(x4, -3.0, 0.0, 0.0, 0.0, four_pole, [0.0; 4]) - p.v_out_q;
                }
                y384.push(out384);
            }
            let rms = |xs: &[f64]| (xs.iter().map(|v| v * v).sum::<f64>() / xs.len() as f64).sqrt();
            let r96 = rms(&y96[512..]);
            let r384 = rms(&y384[512..]);
            let ratio = r96 / r384;
            assert!(
                (0.95..1.05).contains(&ratio),
                "four_pole={four_pole}: 96k Fast rms={r96:.4} vs 384k Ref rms={r384:.4} (ratio={ratio:.3})"
            );
            let max_step = |xs: &[f64]| {
                xs.windows(2)
                    .map(|w| (w[1] - w[0]).abs())
                    .fold(0.0_f64, f64::max)
            };
            let s96 = max_step(&y96[512..]);
            let s384 = max_step(&y384[512..]);
            assert!(
                s96 < s384 * 1.25,
                "four_pole={four_pole}: 96k Fast max_step={s96:.4} vs 384k Ref max_step={s384:.4}"
            );
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn fast_96k_noise_matches_384k_and_cutoff_sweep_is_continuous_across_a_eq_1() {
        let mut d = Draw::new(Rng::new(11), Tolerances::nominal());
        let p = FilterParams::draw(&mut d, 12.0, -5.0);
        // 1. In-band noise power at 96 kHz Fast (shared `z` across 2 substeps) must match
        // 384 kHz Fast within ±0.8 dB (guards against the +3 dB double-counting bug).
        let mut f96 = Filter::new(p, 96_000.0, T_REF_CURTIS, T_REF_CURTIS, true);
        f96.set_precision(Precision::Fast);
        let mut f384 = Filter::new(p, 384_000.0, T_REF_CURTIS, T_REF_CURTIS, true);
        f384.set_precision(Precision::Fast);
        let mut rng96 = Rng::new(101);
        let mut rng384 = Rng::new(202);
        let n48 = 16_384usize;
        let mut acc96 = 0.0;
        let mut acc384 = 0.0;
        for i in 0..n48 {
            let mut s96 = 0.0;
            for _ in 0..2 {
                let z = [
                    rng96.gaussian(),
                    rng96.gaussian(),
                    rng96.gaussian(),
                    rng96.gaussian(),
                ];
                s96 += f96.step(0.0, -0.5, 0.0, 0.0, 0.0, true, z) - p.v_out_q;
            }
            let mut s384 = 0.0;
            for _ in 0..8 {
                let z = [
                    rng384.gaussian(),
                    rng384.gaussian(),
                    rng384.gaussian(),
                    rng384.gaussian(),
                ];
                s384 += f384.step(0.0, -0.5, 0.0, 0.0, 0.0, true, z) - p.v_out_q;
            }
            if i >= 1024 {
                acc96 += (s96 * 0.5).powi(2);
                acc384 += (s384 * 0.125).powi(2);
            }
        }
        let ratio_db = 10.0 * (acc96 / acc384).det_log10();
        assert!(
            ratio_db.abs() < 1.0,
            "96k vs 384k filter noise power mismatch: {ratio_db:+.2} dB"
        );

        // 2. Smooth cutoff sweep across `a = 1.0` (~30.6 kHz) must not jump discontinuously
        // (compare 2nd-difference peak against 384 kHz Reference).
        for four_pole in [true, false] {
            let mut f96 = Filter::new(p, 96_000.0, T_REF_CURTIS, T_REF_CURTIS, false);
            f96.set_precision(Precision::Fast);
            let mut f384 = Filter::new(p, 384_000.0, T_REF_CURTIS, T_REF_CURTIS, false);
            f384.set_precision(Precision::Reference);
            let mut y96 = Vec::with_capacity(2000);
            let mut y384 = Vec::with_capacity(2000);
            for i in 0..2000i32 {
                let v_freq = -1.5 - 2.0 * (f64::from(i) / 2000.0);
                let x = 0.3 * (std::f64::consts::TAU * 6000.0 * f64::from(i) / 96_000.0).det_sin();
                y96.push(f96.step(x, v_freq, 0.0, 0.0, 0.0, four_pole, [0.0; 4]) - p.v_out_q);
                let mut o384 = 0.0;
                for s in 0..4i32 {
                    let t = f64::from(4 * i + s) / 384_000.0;
                    let vf = -1.5 - 2.0 * ((f64::from(i) + 0.25 * f64::from(s)) / 2000.0);
                    let x4 = 0.3 * (std::f64::consts::TAU * 6000.0 * t).det_sin();
                    o384 = f384.step(x4, vf, 0.0, 0.0, 0.0, four_pole, [0.0; 4]) - p.v_out_q;
                }
                y384.push(o384);
            }
            let max_d2 = |xs: &[f64]| {
                xs[200..]
                    .windows(3)
                    .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
                    .fold(0.0_f64, f64::max)
            };
            let d96 = max_d2(&y96);
            let d384 = max_d2(&y384);
            assert!(
                d96 < d384 * 1.15,
                "four_pole={four_pole}: cutoff sweep d2 jump across a=1.0 too large: 96k={d96:.4} vs 384k={d384:.4}"
            );
        }
    }
}
