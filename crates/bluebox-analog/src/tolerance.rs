//! Per-unit component tolerances.
//!
//! Every component draws its deviation from the voice's seeded component stream when the
//! voice is built. The spreads themselves (resistor and capacitor tolerance classes,
//! data-sheet min/typ/max ranges of the semiconductors) live next to each model; this
//! struct only scales them, so `Tolerances::nominal()` builds the exact typical unit and
//! `Tolerances::typical()` builds a unit as it leaves the factory.

use bluebox_math::Det as _;
use crate::rng::Rng;

/// Scale factors for the tolerance bands (1.0 = the parts' stated tolerances).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerances {
    /// Passive parts: resistors and capacitors within their marked tolerance class.
    pub passive: f64,
    /// Semiconductors: on-chip mismatch and process spread of the voice chip, discrete
    /// transistor parameters, op-amp and comparator offsets.
    pub semiconductor: f64,
    /// Supply-rail regulator tolerances.
    pub supply: f64,
}

impl Tolerances {
    /// No spread: every part at its nominal (typical) value.
    #[must_use]
    pub const fn nominal() -> Self {
        Self {
            passive: 0.0,
            semiconductor: 0.0,
            supply: 0.0,
        }
    }

    /// Parts within their stated tolerances.
    #[must_use]
    pub const fn typical() -> Self {
        Self {
            passive: 1.0,
            semiconductor: 1.0,
            supply: 1.0,
        }
    }
}

impl Default for Tolerances {
    fn default() -> Self {
        Self::typical()
    }
}

/// Draws component values from a seeded stream.
#[derive(Debug)]
pub struct Draw {
    rng: Rng,
    tol: Tolerances,
}

impl Draw {
    /// A drawer over `rng` with scale factors `tol`.
    #[must_use]
    pub const fn new(rng: Rng, tol: Tolerances) -> Self {
        Self { rng, tol }
    }

    // ASSUMPTION: within a marked tolerance class the distribution is a normal with
    // σ = band/2.5 truncated at the band edge (manufacturers' Cpk ≈ 0.8–1 lots); the
    // semiconductor figures use σ = data-sheet "typ" deviation, truncated at the
    // data-sheet max (or 3σ when no max is given).

    /// A passive part: `nominal · (1 + band·z)`, z ~ N(0, 0.4²) truncated to ±1.
    pub fn passive(&mut self, nominal: f64, band: f64) -> f64 {
        let z = 0.4 * self.rng.gaussian_truncated(2.5);
        nominal * (band * self.tol.passive).mul_add(z, 1.0)
    }

    /// A regulator output: `nominal · (1 + band·z)`, same distribution as `passive`.
    pub fn supply(&mut self, nominal: f64, band: f64) -> f64 {
        let z = 0.4 * self.rng.gaussian_truncated(2.5);
        nominal * (band * self.tol.supply).mul_add(z, 1.0)
    }

    /// A relative semiconductor spread: `nominal · (1 + sigma·z)`, z ~ N(0,1) truncated
    /// at `limit/sigma` (or 3σ).
    pub fn relative(&mut self, nominal: f64, sigma: f64, limit: Option<f64>) -> f64 {
        nominal * (1.0 + self.offset(sigma, limit))
    }

    /// A log-normal semiconductor spread (for saturation currents and gains that span
    /// ratios rather than differences).
    pub fn lognormal(&mut self, nominal: f64, sigma_ln: f64) -> f64 {
        let z = self.rng.gaussian_truncated(3.0);
        nominal * (sigma_ln * self.tol.semiconductor * z).det_exp()
    }

    /// An absolute semiconductor offset with standard deviation `sigma`, truncated at
    /// `limit` (or 3σ).
    pub fn offset(&mut self, sigma: f64, limit: Option<f64>) -> f64 {
        let s = sigma * self.tol.semiconductor;
        if s == 0.0 {
            // Keep the stream position independent of the scale factor.
            let _ = self.rng.gaussian();
            return 0.0;
        }
        let lim = limit.map_or(3.0, |l| (l / sigma).max(0.5));
        s * self.rng.gaussian_truncated(lim)
    }

    /// A data-sheet "typ ±x, max ±y" quantity whose sign is random: magnitude around
    /// `typ`, bounded by `max`.
    pub fn signed_typ(&mut self, typ: f64, max: f64) -> f64 {
        self.offset(typ, Some(max))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::float_cmp)]
    fn nominal_draws_are_exact() {
        let mut d = Draw::new(Rng::new(5), Tolerances::nominal());
        assert_eq!(d.passive(1000.0, 0.01), 1000.0);
        assert_eq!(d.relative(2.0, 0.1, None), 2.0);
        assert_eq!(d.lognormal(3.0, 0.3), 3.0);
    }

    #[test]
    fn passive_draws_stay_in_band() {
        let mut d = Draw::new(Rng::new(5), Tolerances::typical());
        for _ in 0..10_000 {
            let r = d.passive(1000.0, 0.01);
            assert!((990.0..=1010.0).contains(&r), "{r}");
        }
    }
}
