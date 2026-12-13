//! Measurement helpers shared by the integration tests.
#![allow(dead_code, clippy::cast_precision_loss)]

use bluebox_analog::comparator::LogicEdge;

/// Internal sample rate used by the tests.
pub const FS: f64 = 384_000.0;

/// Peak amplitude of `x` at `freq` (single-bin DFT of the mean-removed signal with a
/// Hann window).
pub fn tone(x: &[f64], freq: f64, fs: f64) -> f64 {
    let n = x.len();
    let m = mean(x);
    let w = std::f64::consts::TAU * freq / fs;
    let (mut re, mut im, mut wsum) = (0.0, 0.0, 0.0);
    for (i, &v) in x.iter().enumerate() {
        let win = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos();
        let ph = w * i as f64;
        re += (v - m) * win * ph.cos();
        im -= (v - m) * win * ph.sin();
        wsum += win;
    }
    2.0 * re.hypot(im) / wsum
}

/// Mean of a slice.
pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// RMS about the mean.
pub fn ac_rms(x: &[f64]) -> f64 {
    let m = mean(x);
    (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
}

/// Decimates by averaging blocks of `k` (a crude 1/k band limit).
pub fn decimate(x: &[f64], k: usize) -> Vec<f64> {
    x.chunks_exact(k).map(mean).collect()
}

/// Decibels of an amplitude ratio.
pub fn db(r: f64) -> f64 {
    20.0 * r.log10()
}

/// A periodic timer reset train (`width` s pulses) starting at `t0`, up to `t_end`.
pub fn reset_train(t0: f64, period: f64, width: f64, t_end: f64) -> Vec<LogicEdge> {
    let mut v = Vec::new();
    let mut t = t0;
    while t + width < t_end {
        v.push(LogicEdge::new(t, true));
        v.push(LogicEdge::new(t + width, false));
        t += period;
    }
    v
}

/// Sine samples of `amp` at `freq` around `offset`.
pub fn sine(n: usize, freq: f64, amp: f64, offset: f64, fs: f64) -> Vec<f64> {
    (0..n)
        .map(|i| amp.mul_add((std::f64::consts::TAU * freq * i as f64 / fs).sin(), offset))
        .collect()
}
pub mod lattice;
