//! A simplified, A-weighted noise-to-mask ratio (NMR) of the alias.
//!
//! Lehtonen, Pekonen & Välimäki ("Audibility of aliasing distortion in sawtooth signals
//! and its implications for oscillator algorithm design", JASA 132(4):2721–2733, 2012)
//! rate oscillator aliasing by an A-weighted NMR: the aliased components are the noise,
//! the wanted harmonics produce the masking threshold. Välimäki, Pekonen & Nam (JASA
//! 131(1), 2012) take NMR < −10 dB as inaudible. This module implements a **simplified**
//! version whose every step is stated here, so the numbers are reproducible but are *not*
//! claimed to equal the published model's:
//!
//! 1. Wanted and alias power come from the lattice split ([`crate::spectrum`]), per bin,
//!    20 Hz–20 kHz.
//! 2. Both are A-weighted per bin (IEC 61672-1 A curve, 0 dB at 1 kHz).
//! 3. Bins are pooled into the 25 critical bands of Zwicker (edges [`BAND_EDGES`]); each
//!    band sits at the Bark value of its geometric centre (Zwicker & Terhardt 1980).
//! 4. Masking threshold of band `b`: `T_b = Σ_j W_j · 10^((SF(z_b − z_j) − O_j)/10)`, the
//!    A-weighted wanted power `W_j` of every band spread with the Schroeder, Atal & Hall
//!    (1979) spreading function `SF(Δz) = 15.81 + 7.5(Δz + 0.474) − 17.5·√(1 + (Δz +
//!    0.474)²)` dB and lowered by Johnston's (1988) tonal-masker offset
//!    `O_j = 14.5 + z_j` dB (the wanted components are lines).
//! 5. The mask is at least the absolute threshold of hearing (Terhardt 1979,
//!    `3.64 f⁻⁰·⁸ − 6.5 e^(−0.6(f − 3.3)²) + 10⁻³ f⁴` dB SPL, `f` in kHz) at the band's
//!    centre, A-weighted like everything else, with the wanted signal's total unweighted
//!    power calibrated to [`LISTENING_LEVEL_DB`] SPL. Without it, bands below the
//!    fundamental (no masker) would divide numerical noise by a vanishing spread mask.
//!    No temporal masking, no per-bin (sub-band) masking resolution.
//! 6. `NMR = 10·log₁₀( mean_b N_b / T_b )` with `N_b` the band's A-weighted alias power
//!    (the "total NMR" averaging of Brandenburg's NMR measure); the largest band ratio is
//!    reported too.

use crate::spectrum::{band_bins, on_lattice};

/// Critical-band edges (Zwicker), Hz.
pub const BAND_EDGES: [f64; 26] = [
    20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0, 1480.0, 1720.0,
    2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0, 12_000.0,
    15_500.0, 20_000.0,
];

/// Calibration: total wanted power, dB SPL.
pub const LISTENING_LEVEL_DB: f64 = 80.0;

/// Absolute threshold of hearing, dB SPL (Terhardt 1979).
#[must_use]
pub fn threshold_in_quiet_db(f: f64) -> f64 {
    let k = f / 1000.0;
    1e-3f64.mul_add(
        k.powi(4),
        3.64f64.mul_add(k.powf(-0.8), -6.5 * (-0.6 * (k - 3.3).powi(2)).exp()),
    )
}

/// A-weighting power gain at `f` Hz (IEC 61672-1; 1.0 at 1 kHz).
#[must_use]
pub fn a_weight_power(f: f64) -> f64 {
    let f2 = f * f;
    let ra = 12_194.0f64.powi(2) * f2 * f2
        / ((f2 + 20.6f64.powi(2))
            * ((f2 + 107.7f64.powi(2)) * (f2 + 737.9f64.powi(2))).sqrt()
            * (f2 + 12_194.0f64.powi(2)));
    // +2.00 dB normalises the curve to 0 dB at 1 kHz.
    (ra * 10f64.powf(2.0 / 20.0)).powi(2)
}

/// Critical-band rate, Bark (Zwicker & Terhardt 1980).
#[must_use]
pub fn bark(f: f64) -> f64 {
    13.0f64.mul_add((0.00076 * f).atan(), 3.5 * (f / 7500.0).powi(2).atan())
}

/// Schroeder spreading function, dB, at Bark distance `dz` (maskee − masker).
#[must_use]
pub fn spreading_db(dz: f64) -> f64 {
    let u = dz + 0.474;
    17.5f64.mul_add(-u.mul_add(u, 1.0).sqrt(), 7.5f64.mul_add(u, 15.81))
}

/// Noise-to-mask ratio of a spectrum's alias.
#[derive(Debug, Clone, Copy)]
pub struct Nmr {
    /// Mean over critical bands of the alias-to-mask power ratio, dB.
    pub mean_db: f64,
    /// Largest band ratio, dB.
    pub max_db: f64,
}

/// Simplified A-weighted NMR of the off-lattice power of `p` (see the module docs).
#[must_use]
pub fn nmr(p: &[f64], fs: f64, spacing: f64) -> Nmr {
    let nb = BAND_EDGES.len() - 1;
    let (k0, k1, bin) = band_bins(p, fs, BAND_EDGES[0], BAND_EDGES[nb]);
    let mut wanted = vec![0.0; nb];
    let mut alias = vec![0.0; nb];
    let mut total = 0.0;
    let mut b = 0;
    for (k, &pk) in p.iter().enumerate().take(k1 + 1).skip(k0) {
        let f = k as f64 * bin;
        while b + 1 < nb && f >= BAND_EDGES[b + 1] {
            b += 1;
        }
        let v = pk * a_weight_power(f);
        if on_lattice(k, bin, spacing) {
            total += pk;
            wanted[b] += v;
        } else {
            alias[b] += v;
        }
    }
    let fc: Vec<f64> = (0..nb)
        .map(|b| (BAND_EDGES[b] * BAND_EDGES[b + 1]).sqrt())
        .collect();
    let z: Vec<f64> = fc.iter().map(|&f| bark(f)).collect();
    let mut sum = 0.0;
    let mut max = 0.0f64;
    for b in 0..nb {
        let t: f64 = (0..nb)
            .map(|j| wanted[j] * 10f64.powf((spreading_db(z[b] - z[j]) - (14.5 + z[j])) / 10.0))
            .sum::<f64>()
            .max(
                total
                    * a_weight_power(fc[b])
                    * 10f64.powf((threshold_in_quiet_db(fc[b]) - LISTENING_LEVEL_DB) / 10.0),
            );
        let r = alias[b] / t.max(1e-300);
        sum += r;
        max = max.max(r);
    }
    Nmr {
        mean_db: 10.0 * (sum / nb as f64).max(1e-300).log10(),
        max_db: 10.0 * max.max(1e-300).log10(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves_are_normalised() {
        assert!((10.0 * a_weight_power(1000.0).log10()).abs() < 0.01);
        assert!((10.0 * a_weight_power(100.0).log10() + 19.1).abs() < 0.1);
        assert!(spreading_db(0.0).abs() < 0.01);
        assert!((bark(1000.0) - 8.5).abs() < 0.1);
        assert!(threshold_in_quiet_db(1000.0).abs() < 4.0);
        assert!(threshold_in_quiet_db(3300.0) < -3.0);
    }

    /// Alias 20 dB further down lowers NMR by 20 dB (NMR is a power ratio).
    #[test]
    fn nmr_scales_with_alias_power() {
        let fs = 48_000.0;
        let n = 4097;
        let bin = fs / ((n - 1) * 2) as f64;
        let spacing = 100.0 * bin;
        let mut p = vec![0.0; n];
        for k in (100..1600).step_by(100) {
            p[k] = 1.0;
        }
        let mut q = p.clone();
        for k in (150..1600).step_by(100) {
            p[k] = 1e-6;
            q[k] = 1e-8;
        }
        let a = nmr(&p, fs, spacing);
        let b = nmr(&q, fs, spacing);
        assert!((a.mean_db - b.mean_db - 20.0).abs() < 1e-9);
    }
}
