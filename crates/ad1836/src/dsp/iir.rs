//! First-order recursive filters at fs: DAC de-emphasis and the ADC high-pass filter.

use bluebox_math::Det as _;
use std::f64::consts::PI;

use crate::regs::Deemphasis;

/// First-order section `y = g·(1 − q·z⁻¹)/(1 − p·z⁻¹)·x`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FirstOrder {
    g: f64,
    q: f64,
    p: f64,
    x1: f64,
    y1: f64,
}

impl FirstOrder {
    /// A section with gain `g`, zero `q` and pole `p`.
    #[must_use]
    pub const fn new(g: f64, q: f64, p: f64) -> Self {
        Self {
            g,
            q,
            p,
            x1: 0.0,
            y1: 0.0,
        }
    }

    /// The identity.
    #[must_use]
    pub const fn identity() -> Self {
        Self::new(1.0, 0.0, 0.0)
    }

    /// Filters one sample.
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.g * (x - self.q * self.x1) + self.p * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    /// Magnitude response at `f` (fraction of fs).
    #[must_use]
    pub fn magnitude(&self, f: f64) -> f64 {
        let w = 2.0 * PI * f;
        let (c, s) = (w.det_cos(), w.det_sin());
        // |1 − a·e^{−jw}| = sqrt((1 − a cos w)² + (a sin w)²)
        let num = (1.0 - self.q * c).det_hypot(self.q * s);
        let den = (1.0 - self.p * c).det_hypot(self.p * s);
        self.g * num / den
    }
}

/// The 50/15 µs de-emphasis curve `(1 + jω·15 µs)/(1 + jω·50 µs)` at `hz`.
#[must_use]
pub fn deemphasis_ideal(hz: f64) -> f64 {
    let w = 2.0 * PI * hz;
    (1.0f64).det_hypot(w * 15e-6) / (1.0f64).det_hypot(w * 50e-6)
}

/// The de-emphasis filter for a curve selection, designed for its nominal rate.
///
/// The pole/zero pairs are minimax fits of a first-order section to the 50/15 µs curve
/// over 0 Hz–min(20 kHz, 0.45·fs) with unity DC gain (coordinate search on `p`, `q`).
/// Worst-case error: 0.093 dB at 32 kHz, 0.073 dB at 44.1 kHz, 0.049 dB at 48 kHz,
/// inside the data sheet's ±0.1 dB "de-emphasis gain error".
///
// ASSUMPTION(Table 2 "De-emphasis Gain Error ±0.1 dB"): the chip's de-emphasis is
// a fixed filter per setting, accurate to ±0.1 dB over the audio band; a first-order
// minimax fit meets that.
#[must_use]
pub fn deemphasis_filter(sel: Deemphasis) -> FirstOrder {
    let (p, q) = match sel {
        Deemphasis::None => return FirstOrder::identity(),
        Deemphasis::Fs32k => (0.519_923_743_768_433_3, 0.071_933_581_384_651_89),
        Deemphasis::Fs44k1 => (0.627_045_116_216_495, 0.190_322_599_165_002_4),
        Deemphasis::Fs48k => (0.654_281_074_624_819_8, 0.229_023_013_376_596_22),
    };
    FirstOrder::new((1.0 - p) / (1.0 - q), q, p)
}

/// Nominal sample rate of a de-emphasis selection, in Hz.
#[must_use]
pub const fn deemphasis_rate(sel: Deemphasis) -> Option<f64> {
    match sel {
        Deemphasis::None => None,
        Deemphasis::Fs32k => Some(32_000.0),
        Deemphasis::Fs44k1 => Some(44_100.0),
        Deemphasis::Fs48k => Some(48_000.0),
    }
}

/// Corner of the ADC high-pass filter as a fraction of fs: "1.3 Hz, 6 dB per octave
/// cutoff at a 44.1 kHz sample rate … scales directly with sample frequency".
pub const HPF_CORNER: f64 = 1.3 / 44_100.0;

/// The ADC DC-removal filter: `(1+a)/2·(1 − z⁻¹)/(1 − a·z⁻¹)` with `a = e^{−2π·fc/fs}`
/// (unity gain at fs/2, −3 dB at fc).
#[must_use]
pub fn high_pass() -> FirstOrder {
    let a = (-2.0 * PI * HPF_CORNER).det_exp();
    FirstOrder::new(0.5 * (1.0 + a), 1.0, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deemphasis_within_tenth_of_a_db() {
        for sel in [Deemphasis::Fs32k, Deemphasis::Fs44k1, Deemphasis::Fs48k] {
            let fs = deemphasis_rate(sel).expect("rate");
            let f = deemphasis_filter(sel);
            let top = (20_000.0f64).min(0.45 * fs);
            let worst = (0..=400)
                .map(|i| {
                    let hz = top * f64::from(i) / 400.0;
                    let d = 20.0 * (f.magnitude(hz / fs) / deemphasis_ideal(hz)).det_log10();
                    d.abs()
                })
                .fold(0.0, f64::max);
            assert!(worst < 0.1, "{sel:?}: {worst} dB");
        }
    }

    #[test]
    fn high_pass_corner() {
        let h = high_pass();
        let db = 20.0 * h.magnitude(HPF_CORNER).det_log10();
        assert!((db + 3.01).abs() < 0.02, "{db}");
        assert!((h.magnitude(0.25) - 1.0).abs() < 1e-3);
        assert!(h.magnitude(0.0) < 1e-12);
    }
}
