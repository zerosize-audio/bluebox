//! Modulator overload: the hard limit at full scale, anti-aliased.
//!
//! The real ADC clips inside its 64·fs modulator, so the harmonics of a clipped waveform
//! are generated far above the audio band and the decimation filter removes them. The
//! model's analog stream runs at 8·fs: clipping it sample by sample folds the
//! harmonics above 4·fs into the audio band (a sine 3 dB over full scale at 7 kHz:
//! −66 dBc against −104 dBc at the modulator's rate).
//!
//! [`Clipper`] applies first-order antiderivative anti-aliasing (ADAA) to the clip's
//! *residual* `r(x) = clip(x) − x`, which is zero inside full scale: the residual is
//! averaged over the stream's linear interpolation between the previous and the
//! present sample, `(R(xₙ) − R(xₙ₋₁))/(xₙ − xₙ₋₁)` with `R` its antiderivative, and added
//! to the present sample. While neither sample is beyond full scale the residual and
//! its average are exactly zero and the input passes through untouched (two
//! comparisons, no arithmetic): the output is bit-identical to the input whenever no
//! sample clips. The averaged residual is centred half a sample (1.3 µs at 384 kHz)
//! before the sample it is added to; that is a small timing error of the clipped
//! part (a linear effect, no alias), and lets the limit overshoot full scale by up
//! to half the excess of one sample step at the onset of clipping.

/// Hard limit at ±1 with first-order ADAA on its residual (see the module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Clipper {
    prev: f64,
}

/// Below this input step the residual's average is taken at the step's midpoint (the
/// difference quotient loses about ulp(R)/Δx; the midpoint rule errs by Δx²·R‴/24 = 0
/// on each side of the knee and by Δx/8 of the knee's jump in slope, both far below
/// the stream's resolution at 1e-7).
const MIN_STEP: f64 = 1e-7;

impl Clipper {
    /// A clipper whose previous sample is 0.
    #[must_use]
    pub const fn new() -> Self {
        Self { prev: 0.0 }
    }

    /// Limits one sample (fraction of full scale).
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let x0 = std::mem::replace(&mut self.prev, x);
        if x.abs() <= 1.0 && x0.abs() <= 1.0 {
            return x;
        }
        let dx = x - x0;
        let r = if dx.abs() < MIN_STEP {
            residual(0.5 * (x + x0))
        } else {
            (residual_integral(x) - residual_integral(x0)) / dx
        };
        x + r
    }
}

/// `clip(x) − x` for the limit at ±1.
fn residual(x: f64) -> f64 {
    x.clamp(-1.0, 1.0) - x
}

/// Antiderivative of [`residual`], zero inside full scale.
fn residual_integral(x: f64) -> f64 {
    let e = x.abs() - 1.0;
    if e > 0.0 { -0.5 * e * e } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_unclipped_samples_bit_exactly() {
        let mut c = Clipper::new();
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..100_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            #[allow(clippy::cast_precision_loss)]
            let x = (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            assert_eq!(c.process(x).to_bits(), x.to_bits());
        }
        assert_eq!(c.process(1.0).to_bits(), 1.0f64.to_bits());
        assert_eq!(c.process(-1.0).to_bits(), (-1.0f64).to_bits());
    }

    #[test]
    fn holds_a_steady_overload_at_full_scale() {
        let mut c = Clipper::new();
        c.process(1.5);
        assert_eq!(c.process(1.5).to_bits(), 1.0f64.to_bits());
        for _ in 0..10 {
            // Steps below `MIN_STEP` take the midpoint: off by half the step.
            assert!((c.process(1.5 + 1e-9) - 1.0).abs() < 1e-9);
            assert!((c.process(1.5) - 1.0).abs() < 1e-9);
        }
        let mut c = Clipper::new();
        c.process(-3.0);
        assert_eq!(c.process(-3.0).to_bits(), (-1.0f64).to_bits());
    }

    #[test]
    fn averages_the_residual_over_the_step() {
        // From 0.5 to 2.0: the clip's residual over the linear step is −(x − 1) on its
        // last two thirds, whose mean over the whole step is −(1/2)(1)(2/3) = −1/3.
        let mut c = Clipper::new();
        c.process(0.5);
        assert!((c.process(2.0) - (2.0 - 1.0 / 3.0)).abs() < 1e-15);
        // Back inside: the mean residual of the step from 2.0 to 0.5.
        assert!((c.process(0.5) - (0.5 - 1.0 / 3.0)).abs() < 1e-15);
        // Both inside again: untouched.
        assert_eq!(c.process(0.25).to_bits(), 0.25f64.to_bits());
    }
}
