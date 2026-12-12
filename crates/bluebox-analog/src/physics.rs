//! Physical constants and temperature-dependent device quantities.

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
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Logistic `1 / (1 + e⁻ˣ)`.
#[must_use]
pub fn logistic(x: f64) -> f64 {
    if x > 40.0 {
        // e^−40 is below half an ulp of 1, so the formula below returns exactly 1.
        1.0
    } else if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `(eˣ − 1)/x`, accurate near 0.
#[must_use]
pub fn exprel(x: f64) -> f64 {
    if x.abs() < 1e-5 {
        x.mul_add(x.mul_add(1.0 / 6.0, 0.5), 1.0)
    } else {
        x.exp_m1() / x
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
}
