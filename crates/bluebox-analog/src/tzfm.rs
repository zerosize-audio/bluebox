//! Thru-zero linear FM (TZFM) for converter A: an enhancement over the hardware.
//!
//! The instrument's analog oscillator is a timer-reset ramp: the DSP timer discharges the
//! timing capacitor once per period, so the frequency cannot go through zero. This
//! module adds a thru-zero phase core that takes converter A's place while FM is applied,
//! feeding the chip's own waveshaper (saw/triangle from the CT voltage), pulse
//! comparator, mixer, filter, VCA and return path unchanged:
//!
//! ```text
//! f(t) = f₀ · (1 + k · x(t)),   x = depth · m,   m ∈ [−1, 1],   k = 4 (DEPTH_LAW)
//! ```
//!
//! so full depth swings the frequency by ±4·f₀ (−3 f₀ … +5 f₀). `f₀` is the frequency
//! the firmware sets with the reset timer: measured from the period between rising
//! timer edges, or given explicitly by the board (which knows the timer's period
//! register). Depth 0 bypasses the add-on: the voice output is then bit-identical to the
//! voice without it.
//!
//! # The core
//!
//! A pure phase oscillator: `dφ/dt = f₀(1 + k·x)`, `φ` wrapping in `[0, 1)` in both
//! directions. It hands the shaper the ramp `V_eq = φ·V_pk` with `V_pk = α·T/C_T`,
//! `T = 1/f₀` and `α = I₀ + I_os` the chip mirror's zero-volt current: a straight ramp
//! spanning the voltage the firmware set with `WS_A`, so the shaper still gives saw below
//! 2.5 V and triangle up to 5 V. The Early-effect curvature of the converter's own ramp
//! ([`crate::dco`]) belongs to the converter and is not in the core's.
//!
//! The timer keeps running while the core is engaged, so at depth 0 the converter's ramp is
//! the reference's again from the next timer edge on.
//!
//! # Through zero, sync, range
//!
//! * Negative instantaneous frequency runs the phase backwards: the output is the
//!   time-reverse of the positive-frequency waveform (saw falls and wraps upwards,
//!   pulse edges swap order, the triangle is symmetric). Zero frequency holds the phase.
//! * Hard sync (`TzfmInputs::sync`) resets the phase to 0 (mod 1). With negative
//!   frequency the waveform restarts from the top of its span (φ = 1) and runs down;
//!   with positive frequency it restarts from 0. Both are the waveform's period
//!   boundary approached from the side the phase is moving.
//! * Range switching changes the mirror current `I₀`: the pitch is unchanged and only the
//!   span changes with `WS_A`.
//!
//! # Engagement
//!
//! The add-on drives the shaper in every sample with non-zero depth once `f₀` is known,
//! from the voltage the converter's ramp had (in the last 2 % or so of a curved ramp that
//! lies past the straight one's peak, so the core wraps at once), and hands the voltage
//! back when the depth returns to 0; the timer then resets the ramp again. The rising
//! timer edges keep measuring the period either way.
//!
//! # Numerics
//!
//! The core is integrated by the CB-SPMP engine ([`crate::osc`]): the modulator is
//! presented once per sample (`x[i]`, the value at the sample's end; no look-ahead), and
//! within a sample it is the causal cubic through `x` at the ends of the last four
//! samples. The rate law ([`Tzfm::rate_scale`]: `1 + k·x`, bent to the diode clamp's floor
//! without thru-zero) is applied along that curve by CB-SPMP's phase clocks (7-point
//! Gauss collocation, exact for a polynomial law of degree ≤ 6, so exact for the
//! thru-zero law), or, when the law reads an oscillator's output (self modulation, the
//! other voice), by the Gauss–Legendre collocation of the pair's network. Every event
//! (wraps, sync, zero frequency, the shaper's corners and the pulse comparator's
//! crossings against its moving level) is located on the phase polynomial and the
//! waveform's moments are exact.

use cb_spmp_handover::lanes::Simd;

use crate::signal::Signal;

/// Deviation per unit `depth·m`: full depth swings the frequency by ±4·f₀.
pub const DEPTH_LAW: f64 = 4.0;
/// Peak phase deviation (in cycles) at unit self-modulation depth (`±0.5` cycles = `±π`
/// radians, matching classic DX7 max feedback).
pub const SELF_PM_CYCLES: f64 = 0.5;

/// FM / TZFM configuration of one voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TzfmConfig {
    /// When `true` (default), instantaneous frequency runs through zero (reversing
    /// phase); when `false`, linear FM clamps frequency at 0 Hz (non-thru-zero).
    pub thru_zero: bool,
}

impl Default for TzfmConfig {
    fn default() -> Self {
        Self { thru_zero: true }
    }
}

/// Where the modulator comes from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Modulator<'a> {
    /// A sequence at the voice rate (e.g. digital oscillator 3/4, upsampled by the
    /// board), nominally in `[−1, 1]`.
    Samples(Signal<'a>),
    /// The other voice's converter output (`2·slope − 1`, the normalised sloped
    /// waveform), sample by sample; needs [`crate::voice::process_pair`].
    OtherVoice,
    /// A sum of both: `m = samples[i] + other[i] · (other voice's output)`, for a voice
    /// modulated by a sample stream and by the other voice at once (each term already
    /// scaled by its own depth; pass the depth as a gate). Needs
    /// [`crate::voice::process_pair`].
    Mix {
        /// The sample-stream term.
        samples: Signal<'a>,
        /// The weight of the other voice's output.
        other: Signal<'a>,
    },
    /// Like [`Self::Mix`], plus audio-rate self-modulation (`own[i] · (this voice's
    /// band-limited previous output)`). Does not require [`crate::voice::process_pair`]
    /// when `other` is `Signal::Const(0.0)`.
    MixWithSelf {
        /// The sample-stream term.
        samples: Signal<'a>,
        /// The weight of the other voice's output.
        other: Signal<'a>,
        /// The weight of this voice's own previous output (self-FM feedback).
        own: Signal<'a>,
    },
}

impl Modulator<'_> {
    /// Whether the modulator takes the other voice's output.
    #[must_use]
    pub const fn uses_other_voice(&self) -> bool {
        match self {
            Self::OtherVoice
            | Self::Mix {
                other: Signal::Samples(_),
                ..
            }
            | Self::MixWithSelf {
                other: Signal::Samples(_),
                ..
            } => true,
            Self::Mix {
                other: Signal::Const(w),
                ..
            }
            | Self::MixWithSelf {
                other: Signal::Const(w),
                ..
            } => *w != 0.0,
            Self::Samples(_) => false,
        }
    }
}

impl Default for Modulator<'_> {
    fn default() -> Self {
        Self::Samples(Signal::Const(0.0))
    }
}

/// Per-block TZFM inputs of one voice.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TzfmInputs<'a> {
    /// Depth per sample (0 = bypass; nominally `[0, 1]`, negative inverts).
    pub depth: Signal<'a>,
    /// Modulator.
    pub modulator: Modulator<'a>,
    /// `f₀` per sample, Hz; `None` measures it from the period between rising timer
    /// edges on the reset input.
    pub f0: Option<Signal<'a>>,
    /// Hard-sync times (absolute, s, sorted, inside the block).
    pub sync: &'a [f64],
}

/// Smooth `C¹` unipolar frequency multiplier for non-thru-zero linear FM.
///
/// Exact identity (`u`) for `u >= 0.15` so zero modulation and normal positive linear FM
/// stay exact; below `0.15` it bends smoothly toward a 5% diode-clamp floor (`0.05`)
/// instead of hard-clamping at `0.0`, preventing coupled non-thru-zero oscillators from
/// deadlocking at 0 Hz when both waveforms sit negative simultaneously.
#[must_use]
#[inline]
pub fn unipolar_scale(u: f64) -> f64 {
    const U0: f64 = 0.15;
    const U_MIN: f64 = 0.05;
    if u >= U0 {
        u
    } else {
        let d = U0 - U_MIN;
        U_MIN + (d * d) / (d + (U0 - u))
    }
}

/// [`unipolar_scale`] of four rates at once.
// inlined into the vector code that calls it, else it is compiled without vectors
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn unipolar_scale_lanes<S: Simd>(u: S) -> S {
    let (u0, u_min) = (S::splat(0.15), S::splat(0.05));
    let d = u0 - u_min;
    let bent = u_min + (d * d) / (d + (u0 - u));
    S::pick(u.below(u0), bent, u)
}

/// The add-on of one voice.
#[derive(Debug, Clone)]
pub struct Tzfm {
    cfg: TzfmConfig,
    engaged: bool,
    /// Measured timer period, s.
    period: f64,
}

impl Tzfm {
    /// A disengaged add-on.
    #[must_use]
    pub const fn new(cfg: TzfmConfig) -> Self {
        Self {
            cfg,
            engaged: false,
            period: f64::NAN,
        }
    }

    /// Configuration.
    #[must_use]
    pub const fn config(&self) -> &TzfmConfig {
        &self.cfg
    }

    /// Toggles thru-zero frequency reversal without resetting phase state.
    pub fn set_thru_zero(&mut self, on: bool) {
        self.cfg.thru_zero = on;
    }

    /// Whether the core drove the shaper on the last sample (rather than the timer's
    /// ramp).
    #[must_use]
    pub const fn engaged(&self) -> bool {
        self.engaged
    }

    /// Measured timer period (NaN until two rising edges were seen), s.
    #[must_use]
    pub const fn measured_period(&self) -> f64 {
        self.period
    }

    /// Records the last sample's engagement and the measured period.
    pub(crate) const fn set_state(&mut self, engaged: bool, period: f64) {
        self.engaged = engaged;
        self.period = period;
    }

    /// The rate's scale, `a/a(0)`, for the FM input `x` (`depth·m`) and the self
    /// modulation's phase rate (cycles per period of `period`): `1 + k·x`, bent to the
    /// diode clamp's floor without thru-zero. The one law every path uses.
    #[inline]
    #[must_use]
    pub fn rate_scale(&self, x: f64, self_phase_rate: f64, period: f64) -> f64 {
        let mut scale = DEPTH_LAW.mul_add(x, 1.0);
        if self_phase_rate != 0.0 && period.is_finite() && period > 0.0 {
            scale += self_phase_rate * period;
        }
        if !self.cfg.thru_zero {
            scale = unipolar_scale(scale);
        }
        scale
    }
}

#[cfg(test)]
// Exact comparisons check values that are copied, not computed.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn the_depth_law_is_linear_through_zero() {
        let t = Tzfm::new(TzfmConfig::default());
        for x in [-1.5, -1.0, -0.3, 0.0, 0.25, 1.0, 2.0] {
            let want = 1.0 + DEPTH_LAW * x;
            assert!((t.rate_scale(x, 0.0, 1.0) - want).abs() < 1e-15, "{x}");
        }
        // Self modulation adds its phase rate over the period.
        assert_eq!(t.rate_scale(0.25, 0.5, 2.0), 3.0);
        assert_eq!(t.rate_scale(0.25, 0.5, f64::NAN), 2.0);
    }

    #[test]
    fn modulator_sources() {
        assert_eq!(Modulator::default(), Modulator::Samples(Signal::Const(0.0)));
        assert!(!Modulator::Samples(Signal::Const(1.0)).uses_other_voice());
        assert!(Modulator::OtherVoice.uses_other_voice());
        assert!(
            Modulator::Mix {
                samples: Signal::Const(0.0),
                other: Signal::Const(1.0)
            }
            .uses_other_voice()
        );
        let inputs = TzfmInputs::default();
        assert_eq!(inputs.depth, Signal::Const(0.0));
        assert!(inputs.f0.is_none() && inputs.sync.is_empty());
    }

    #[test]
    fn a_new_add_on_is_disengaged() {
        let cfg = TzfmConfig { thru_zero: true };
        let t = Tzfm::new(cfg);
        assert_eq!(*t.config(), cfg);
        assert!(!t.engaged());
        assert!(t.measured_period().is_nan());
        assert!(TzfmConfig::default().thru_zero);
    }

    #[test]
    fn non_thru_zero_mode_bends_at_the_clamp_floor() {
        let mut t = Tzfm::new(TzfmConfig { thru_zero: true });
        assert_eq!(t.rate_scale(-0.5, 0.0, 1.0), -1.0);
        t.set_thru_zero(false);
        let s = t.rate_scale(-0.5, 0.0, 1.0);
        assert!(s > 0.0 && s < 0.06, "{s}");
        assert_eq!(t.rate_scale(0.1, 0.0, 1.0), 1.4);
    }
}
