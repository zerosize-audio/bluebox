//! Decimation to 48 kHz by a cascade of linear-phase half-band FIR stages.
//!
//! Each stage halves the rate. Its pass band ends at 20 kHz and, the filter being
//! half-band, its stop band starts at `f_in/2 − 20 kHz`: whatever survives between 20 kHz
//! and the output Nyquist frequency only folds above 20 kHz, and the next stage removes
//! the rest. Stages are Kaiser-windowed sincs at `f_in/4` with [`STOPBAND_DB`] attenuation
//! (every second tap is zero; the centre tap is ½). This is the decimator of the
//! oversampling methods *and* the analysis decimator for every method rendered above
//! 48 kHz (Bluebox included), so no method gets a better decimator than another.

use std::f64::consts::PI;

use crate::FS48;
use crate::dsp::kaiser_at;

/// Stop-band attenuation of every half-band stage, dB.
pub const STOPBAND_DB: f64 = 140.0;
/// Upper edge of the protected band, Hz.
pub const PASS_HZ: f64 = 20_000.0;

/// One half-band stage: `y[j] = ½·x[2j] + Σ c_k (x[2j−k] + x[2j+k])`, odd `k`.
#[derive(Debug, Clone)]
pub struct Halfband {
    /// `(k, c_k)` for the non-zero odd offsets `k > 0`.
    taps: Vec<(usize, f64)>,
}

impl Halfband {
    /// Designs the stage for input rate `fs_in`.
    #[must_use]
    pub fn design(fs_in: f64) -> Self {
        let stop = fs_in / 2.0 - PASS_HZ;
        let dw = 2.0 * PI * (stop - PASS_HZ) / fs_in;
        let n = ((STOPBAND_DB - 8.0) / (2.285 * dw)).ceil() as usize + 1;
        // Half length odd, so the outermost taps are the (non-zero) odd ones.
        let mut half = n / 2;
        if half.is_multiple_of(2) {
            half += 1;
        }
        let beta = 0.1102 * (STOPBAND_DB - 8.7);
        let mut taps: Vec<(usize, f64)> = (1..=half)
            .step_by(2)
            .map(|k| {
                let kf = k as f64;
                let ideal = (PI * kf / 2.0).sin() / (PI * kf);
                (k, ideal * kaiser_at(kf / (half + 1) as f64, beta))
            })
            .collect();
        // Unity DC gain: the odd taps (both sides) sum to ½.
        let s: f64 = taps.iter().map(|t| 2.0 * t.1).sum();
        for t in &mut taps {
            t.1 *= 0.5 / s;
        }
        Self { taps }
    }

    /// Number of non-zero taps (multiplies per output sample, counting the centre).
    #[must_use]
    pub fn cost(&self) -> usize {
        self.taps.len() + 1
    }

    /// Filters and halves the rate (zero-phase; samples outside `x` are zero).
    #[must_use]
    pub fn process(&self, x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let reach = self.taps.last().map_or(0, |t| t.0);
        (0..n / 2)
            .map(|j| {
                let c = 2 * j;
                let mut acc = 0.5 * x[c];
                if c >= reach && c + reach < n {
                    for &(k, h) in &self.taps {
                        acc = h.mul_add(x[c - k] + x[c + k], acc);
                    }
                } else {
                    for &(k, h) in &self.taps {
                        let a = c.checked_sub(k).map_or(0.0, |i| x[i]);
                        let b = x.get(c + k).copied().unwrap_or(0.0);
                        acc = h.mul_add(a + b, acc);
                    }
                }
                acc
            })
            .collect()
    }
}

/// A cascade of half-band stages from `ratio · 48 kHz` to 48 kHz.
#[derive(Debug, Clone)]
pub struct Cascade {
    stages: Vec<Halfband>,
}

impl Cascade {
    /// Builds the cascade for a power-of-two `ratio` (1: no stage).
    ///
    /// # Panics
    ///
    /// If `ratio` is not a power of two.
    #[must_use]
    pub fn new(ratio: usize) -> Self {
        assert!(ratio.is_power_of_two(), "decimation ratio {ratio}");
        let mut stages = Vec::new();
        let mut r = ratio;
        while r > 1 {
            stages.push(Halfband::design(FS48 * r as f64));
            r /= 2;
        }
        Self { stages }
    }

    /// Decimates `x` to 48 kHz.
    #[must_use]
    pub fn process(&self, x: &[f64]) -> Vec<f64> {
        let mut y = x.to_vec();
        for s in &self.stages {
            y = s.process(&y);
        }
        y
    }

    /// Multiplies per 48 kHz output sample.
    #[must_use]
    pub fn cost_per_output(&self) -> usize {
        let mut m = 1;
        let mut total = 0;
        for s in self.stages.iter().rev() {
            total += s.cost() * m;
            m *= 2;
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone in the pass band keeps its amplitude; one in a stop band vanishes.
    #[test]
    fn halfband_cascade_passes_and_stops() {
        for ratio in [2usize, 4, 8] {
            let c = Cascade::new(ratio);
            let fs = FS48 * ratio as f64;
            let n = 1 << 15;
            let tone = |f: f64| -> Vec<f64> {
                (0..n * ratio)
                    .map(|i| (2.0 * PI * f * i as f64 / fs).sin())
                    .collect()
            };
            let amp = |y: &[f64]| {
                y[n / 4..3 * n / 4]
                    .iter()
                    .fold(0.0f64, |m, v| m.max(v.abs()))
            };
            let pass = c.process(&tone(19_000.0));
            assert!(
                (amp(&pass) - 1.0).abs() < 1e-3,
                "{ratio}x pass {}",
                amp(&pass)
            );
            // Folds to 48 k − 30 k = 18 kHz (first stage at 2×) — must be gone.
            let stop = c.process(&tone(30_000.0));
            assert!(amp(&stop) < 1e-6, "{ratio}x stop {}", amp(&stop));
        }
    }
}
