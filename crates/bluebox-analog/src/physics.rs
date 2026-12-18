//! Physical constants and temperature-dependent device quantities.

use bluebox_math::Det as _;
/// Boltzmann constant, J/K (exact, SI 2019).
pub const BOLTZMANN: f64 = 1.380_649e-23;
/// Elementary charge, C (exact, SI 2019).
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;
/// 0 °C in kelvin.
pub const ZERO_CELSIUS: f64 = 273.15;
/// Reference temperature of the data-sheet figures used here (20 °C for the Curtis
/// parts, 25 °C for most others; each model notes which one it uses).
pub const T_REF_CURTIS: f64 = ZERO_CELSIUS + 20.0;
/// SPICE nominal temperature (27 °C) for the transistor model parameters.
pub const T_NOM_SPICE: f64 = ZERO_CELSIUS + 27.0;

/// Thermal voltage kT/q at `t_k` kelvin.
#[must_use]
pub fn thermal_voltage(t_k: f64) -> f64 {
    BOLTZMANN * t_k / ELEMENTARY_CHARGE
}

/// Celsius to kelvin.
#[must_use]
pub fn kelvin(t_c: f64) -> f64 {
    t_c + ZERO_CELSIUS
}

/// One-sided white-noise density of a resistor's thermal (Johnson–Nyquist) current,
/// A²/Hz: 4kT/R.
#[must_use]
pub fn thermal_current_psd(r: f64, t_k: f64) -> f64 {
    4.0 * BOLTZMANN * t_k / r
}

/// One-sided shot-noise density of a DC current, A²/Hz: 2qI.
#[must_use]
pub fn shot_psd(i: f64) -> f64 {
    2.0 * ELEMENTARY_CHARGE * i.abs()
}

/// Standard deviation of one sample of band-limited white noise with one-sided density
/// `psd` (unit²/Hz) held constant over a sample of a stream at `fs` (the sampled sequence
/// then has the same density up to fs/2).
#[must_use]
pub fn sample_sigma(psd: f64, fs: f64) -> f64 {
    (psd * 0.5 * fs).sqrt()
}

/// Linear tempco helper: `x0 · (1 + tc·(t − t0))`.
#[must_use]
pub fn tempco(x0: f64, tc_per_k: f64, t_k: f64, t0_k: f64) -> f64 {
    x0 * tc_per_k.mul_add(t_k - t0_k, 1.0)
}

/// `ln(1 + eˣ)` without overflow (soft rectifier used for one-quadrant control laws).
#[must_use]
pub fn softplus(x: f64) -> f64 {
    if x > 35.0 {
        x
    } else if x < -35.0 {
        x.det_exp()
    } else {
        x.det_exp().det_ln_1p()
    }
}

/// Logistic `1 / (1 + e⁻ˣ)`.
#[must_use]
pub fn logistic(x: f64) -> f64 {
    if x > 40.0 {
        // e^−40 is below half an ulp of 1, so the formula below returns exactly 1.
        1.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).det_exp())
    } else {
        let e = x.det_exp();
        e / (1.0 + e)
    }
}

/// Fast `eˣ` (Cody–Waite range reduction + degree-6 Taylor on `[-ln2/2, ln2/2]`).
/// Relative error `< 2e-12` across `[-700, 700]`, zero branches in the normal range.
#[inline]
#[must_use]
pub fn fast_exp(x: f64) -> f64 {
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
    // Horner degree-6 Taylor on |r| <= 0.347 (max relative error < 2e-12).
    let p = r
        .mul_add(
            r.mul_add(
                r.mul_add(
                    r.mul_add(r.mul_add(1.0 / 720.0, 1.0 / 120.0), 1.0 / 24.0),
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

/// Fast `eˣ − 1` for [`crate::precision::Precision::Fast`], accurate near 0.
#[inline]
#[must_use]
pub fn fast_exp_m1(x: f64) -> f64 {
    if x.abs() < 1e-3 {
        x * x
            .mul_add(
                x.mul_add(x.mul_add(1.0 / 120.0, 1.0 / 24.0), 1.0 / 6.0),
                0.5,
            )
            .mul_add(x, 1.0)
    } else {
        fast_exp(x) - 1.0
    }
}

/// Fast `ln(1 + eˣ)` for [`crate::precision::Precision::Fast`].
#[inline]
#[must_use]
pub(crate) fn fast_softplus(x: f64) -> f64 {
    if x > 26.0 {
        x
    } else if x < -26.0 {
        0.0
    } else if x > 0.0 {
        x + fast_exp(-x).det_ln_1p()
    } else {
        fast_exp(x).det_ln_1p()
    }
}

/// Fast logistic `1 / (1 + e⁻ˣ)` for [`crate::precision::Precision::Fast`].
#[inline]
#[must_use]
pub(crate) fn fast_logistic(x: f64) -> f64 {
    if x > 26.0 {
        1.0
    } else if x < -26.0 {
        0.0
    } else {
        1.0 / (1.0 + fast_exp(-x))
    }
}

/// `(eˣ − 1)/x`, accurate near 0.
#[inline]
#[must_use]
pub fn exprel(x: f64) -> f64 {
    if x.abs() < 0.25 {
        // Degree-10 Taylor polynomial evaluated via Estrin's scheme:
        // |R_10| <= 0.25^11 / 12! * 1.02 < 5.1e-16 (full f64 accuracy).
        let x2 = x * x;
        let x4 = x2 * x2;
        let p0 = x.mul_add(0.5, 1.0);
        let p1 = x.mul_add(1.0 / 24.0, 1.0 / 6.0);
        let p2 = x.mul_add(1.0 / 720.0, 1.0 / 120.0);
        let p3 = x.mul_add(1.0 / 40_320.0, 1.0 / 5_040.0);
        let p4 = x.mul_add(1.0 / 3_628_800.0, 1.0 / 362_880.0);
        let q0 = x2.mul_add(p1, p0);
        let q1 = x2.mul_add(p3, p2);
        let q2 = x2.mul_add(1.0 / 39_916_800.0, p4);
        x4.mul_add(x4.mul_add(q2, q1), q0)
    } else {
        x.det_exp_m1() / x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermal_voltage_at_room_temperature() {
        let vt = thermal_voltage(kelvin(27.0));
        assert!((vt - 0.025_865).abs() < 1e-6, "{vt}");
    }

    #[test]
    fn exprel_is_continuous() {
        assert!((exprel(1e-6) - exprel(1.1e-5)).abs() < 1e-5);
        assert!((exprel(1.0) - (std::f64::consts::E - 1.0)).abs() < 1e-12);
    }

    #[test]
    fn constants_and_conversions() {
        assert!((kelvin(0.0) - ZERO_CELSIUS).abs() < f64::EPSILON);
        assert!((T_REF_CURTIS - 293.15).abs() < 1e-12);
        assert!((T_NOM_SPICE - 300.15).abs() < 1e-12);
        // kT/q scales with absolute temperature.
        let r = thermal_voltage(kelvin(100.0)) / thermal_voltage(kelvin(0.0));
        assert!((r - 373.15 / 273.15).abs() < 1e-15);
    }

    #[test]
    fn noise_densities() {
        let t = 300.0;
        // 1 kΩ at 300 K: 4kT/R = 1.657e-23 A²/Hz.
        assert!((thermal_current_psd(1e3, t) / 1.656_778_8e-23 - 1.0).abs() < 1e-6);
        // Halving R doubles the current noise density.
        assert!((thermal_current_psd(500.0, t) / thermal_current_psd(1e3, t) - 2.0).abs() < 1e-15);
        // Shot noise of 1 mA: 2qI = 3.204e-22 A²/Hz, sign-independent.
        assert!((shot_psd(1e-3) / 3.204_353_268e-22 - 1.0).abs() < 1e-9);
        assert!((shot_psd(-1e-3) - shot_psd(1e-3)).abs() < f64::EPSILON);
        assert!(shot_psd(0.0).abs() < f64::EPSILON);
        // White noise of density S over fs/2: σ² = S·fs/2.
        assert!((sample_sigma(2.0, 4.0) - 2.0).abs() < f64::EPSILON);
        assert!(sample_sigma(0.0, 48e3).abs() < f64::EPSILON);
    }

    #[test]
    fn tempco_is_linear_about_the_reference() {
        assert!((tempco(10.0, 1e-3, 310.0, 300.0) - 10.1).abs() < 1e-12);
        assert!((tempco(10.0, 1e-3, 290.0, 300.0) - 9.9).abs() < 1e-12);
        assert!((tempco(10.0, 0.5, 300.0, 300.0) - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn softplus_and_logistic_cover_every_branch() {
        for x in [-50.0_f64, -35.1, -34.9, -1.0, 0.0, 1.0, 34.9, 35.1, 50.0] {
            let sp = softplus(x);
            let exact = if x > 0.0 {
                x + (-x).det_exp().det_ln_1p()
            } else {
                x.det_exp().det_ln_1p()
            };
            assert!((sp - exact).abs() <= 1e-15 * exact.abs().max(1e-300), "{x}");
            let lg = logistic(x);
            assert!((lg - 1.0 / (1.0 + (-x).det_exp())).abs() < 1e-15, "{x}");
            // logistic is the derivative of softplus.
            let h = 1e-6;
            let d = (softplus(x + h) - softplus(x - h)) / (2.0 * h);
            assert!((d - lg).abs() < 1e-8, "{x}: {d} vs {lg}");
        }
        assert!((softplus(0.0) - std::f64::consts::LN_2).abs() < f64::EPSILON);
        assert!((logistic(0.0) - 0.5).abs() < f64::EPSILON);
        assert!((logistic(41.0) - 1.0).abs() < f64::EPSILON);
        assert!(logistic(-800.0) >= 0.0);
        assert!((logistic(3.0) + logistic(-3.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn exprel_matches_the_definition_on_both_sides_of_the_switch() {
        for x in [
            -3.0_f64, -0.251, -0.249_999, -0.1, -1e-4, -9e-6, -1e-12, 0.0, 1e-12, 9e-6, 1e-4, 0.1,
            0.249_999, 0.251, 2.0,
        ] {
            let want = if x == 0.0 { 1.0 } else { x.det_exp_m1() / x };
            assert!((exprel(x) - want).abs() < 1e-15, "{x}");
        }
    }
}
