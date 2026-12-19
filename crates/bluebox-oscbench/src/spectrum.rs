//! The lattice method: a windowed power spectrum of the 48 kHz output in which every
//! wanted component lies on a multiple of a known spacing, so wanted and aliased power
//! separate exactly.
//!
//! The analysis window is Kaiser β = 24 (side lobes ≈ −200 dB, main lobe ≈ ±7.7 bins);
//! a bin within [`HALF_LOBE`] bins of a lattice line is wanted, every other bin in the
//! band is alias (or numerical floor). Signal frequencies are chosen by [`pick_f0`] so that
//! the folds of the sample rates land between lattice lines (an alias that folds exactly
//! onto the lattice would be invisible; [`line_error_db`] catches those through the line
//! magnitudes). This is the method of `bluebox-analog/tests/common/lattice.rs`.

use crate::dsp::{fft, kaiser};

/// Kaiser β of the analysis window.
pub const BETA: f64 = 24.0;
/// Half width of a line's main lobe, bins.
pub const HALF_LOBE: usize = 10;
/// Analysed band, Hz.
pub const BAND: (f64, f64) = (20.0, 20_000.0);

/// One-sided power per bin of the mean-removed signal (a sine of amplitude A sums to
/// A²/2 over its lobe).
#[must_use]
pub fn power_spectrum(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let w = kaiser(n, BETA);
    let mean = x.iter().sum::<f64>() / n as f64;
    let mut re: Vec<f64> = x.iter().zip(&w).map(|(v, w)| (v - mean) * w).collect();
    let mut im = vec![0.0; n];
    fft(&mut re, &mut im, false);
    let sw2: f64 = w.iter().map(|v| v * v).sum();
    (0..=n / 2)
        .map(|k| {
            let s = if k == 0 || k == n / 2 { 1.0 } else { 2.0 };
            s * re[k].mul_add(re[k], im[k] * im[k]) / (n as f64 * sw2)
        })
        .collect()
}

/// Whether bin `k` (of a spectrum with bin width `bin`) is on the lattice.
#[must_use]
pub fn on_lattice(k: usize, bin: f64, spacing: f64) -> bool {
    let r = k as f64 * bin / spacing;
    (r - r.round()).abs() * spacing <= HALF_LOBE as f64 * bin
}

/// Power on and off the lattice.
#[derive(Debug, Clone, Copy, Default)]
pub struct Split {
    /// On the lattice (wanted), in band.
    pub wanted: f64,
    /// Off the lattice (alias and numerical floor), in band.
    pub alias: f64,
    /// Strongest single off-lattice line (summed over its lobe).
    pub worst: f64,
}

impl Split {
    /// Alias power re wanted, dB.
    #[must_use]
    pub fn alias_dbc(&self) -> f64 {
        10.0 * (self.alias / self.wanted).max(1e-300).log10()
    }
    /// Worst alias line re wanted, dB.
    #[must_use]
    pub fn worst_dbc(&self) -> f64 {
        10.0 * (self.worst / self.wanted).max(1e-300).log10()
    }
}

/// Bin range of `[lo, hi]` Hz in a one-sided spectrum `p` at rate `fs`, and the bin width.
#[must_use]
pub fn band_bins(p: &[f64], fs: f64, lo: f64, hi: f64) -> (usize, usize, f64) {
    let n = (p.len() - 1) * 2;
    let bin = fs / n as f64;
    let k0 = (lo / bin).ceil().max(1.0) as usize;
    let k1 = ((hi / bin).floor() as usize).min(p.len() - 1);
    (k0, k1, bin)
}

/// Classifies bins in `[lo, hi]` Hz: wanted within [`HALF_LOBE`] bins of a multiple of
/// `spacing`.
#[must_use]
pub fn split(p: &[f64], fs: f64, spacing: f64, lo: f64, hi: f64) -> Split {
    let (k0, k1, bin) = band_bins(p, fs, lo, hi);
    let on = |k: usize| on_lattice(k, bin, spacing);
    let mut s = Split::default();
    for (k, &pk) in p.iter().enumerate().take(k1 + 1).skip(k0) {
        if on(k) {
            s.wanted += pk;
        } else {
            s.alias += pk;
        }
    }
    for k in k0..=k1 {
        if on(k) || p[k] < p[k - 1] || (k + 1 < p.len() && p[k] < p[k + 1]) {
            continue;
        }
        let a = k.saturating_sub(HALF_LOBE).max(k0);
        let b = (k + HALF_LOBE).min(k1);
        let sum: f64 = (a..=b).filter(|&j| !on(j)).map(|j| p[j]).sum();
        s.worst = s.worst.max(sum);
    }
    s
}

/// Power of every lattice line in band (sum over its lobe).
#[must_use]
pub fn lattice_lines(p: &[f64], fs: f64, spacing: f64) -> Vec<f64> {
    let (_, _, bin) = band_bins(p, fs, BAND.0, BAND.1);
    let mut out = Vec::new();
    let mut j = (BAND.0 / spacing).ceil().max(1.0);
    while j * spacing <= BAND.1 {
        let c = (j * spacing / bin).round() as usize;
        let a = c.saturating_sub(HALF_LOBE);
        let b = (c + HALF_LOBE).min(p.len() - 1);
        out.push(p[a..=b].iter().sum());
        j += 1.0;
    }
    out
}

/// Magnitude error of the wanted lines of `p` against a reference spectrum `r` on the
/// same lattice: `Σ (|a_j| − |b_j|)² / Σ |b_j|²`, dB. Magnitudes only (no phase), so a
/// pure delay or a polarity difference costs nothing.
#[must_use]
pub fn line_error_db(p: &[f64], r: &[f64], fs: f64, spacing: f64) -> f64 {
    let a = lattice_lines(p, fs, spacing);
    let b = lattice_lines(r, fs, spacing);
    let num: f64 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x.sqrt() - y.sqrt()).powi(2))
        .sum();
    let den: f64 = b.iter().sum();
    10.0 * (num / den).max(1e-300).log10()
}

/// Picks a frequency near `target` (stepping up in 0.0137 Hz steps) such that the folds
/// of every rate in `rates` (harmonics 1–5 of each) land as far as possible from the
/// lattice of spacing `target/q`; stops at the first that keeps 18 % of a spacing clear.
#[must_use]
pub fn pick_f0(target: f64, q: f64, rates: &[f64]) -> f64 {
    let mut best = target;
    let mut best_score = -1.0;
    for i in 0..8000 {
        let fc = 0.0137f64.mul_add(f64::from(i), target);
        let s = fc / q;
        let mut score = 1.0f64;
        for &base in rates {
            for j in 1..=5 {
                let fr = (f64::from(j) * base / s).fract();
                score = score.min(fr.min(1.0 - fr));
            }
        }
        if score > best_score {
            best_score = score;
            best = fc;
        }
        if score > 0.18 {
            break;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// A pure sine on the lattice gives the numerical floor.
    #[test]
    fn pure_sine_gives_the_floor() {
        let f = pick_f0(1000.0, 1.0, &[48_000.0]);
        let n: usize = 1 << 16;
        let x: Vec<f64> = (0..n)
            .map(|i| (TAU * f * i as f64 / 48_000.0).sin())
            .collect();
        let p = power_spectrum(&x);
        let s = split(&p, 48_000.0, f, BAND.0, BAND.1);
        assert!(s.alias_dbc() < -180.0, "floor {}", s.alias_dbc());
        assert!((s.wanted - 0.5).abs() < 1e-6, "wanted {}", s.wanted);
    }

    /// An off-lattice tone at −60 dB is measured as −60 dBc total and worst.
    #[test]
    fn off_lattice_tone_is_measured() {
        let f = pick_f0(1000.0, 1.0, &[48_000.0]);
        let n: usize = 1 << 16;
        let x: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 48_000.0;
                (TAU * f * t).sin() + 1e-3 * (TAU * 2.5 * f * t).sin()
            })
            .collect();
        let s = split(&power_spectrum(&x), 48_000.0, f, BAND.0, BAND.1);
        assert!((s.alias_dbc() + 60.0).abs() < 0.01, "{}", s.alias_dbc());
        assert!((s.worst_dbc() + 60.0).abs() < 0.01, "{}", s.worst_dbc());
    }
}
