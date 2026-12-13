//! Block inputs: control-pin voltages, logic edges and the DAC2 audio stream.

use crate::comparator::LogicEdge;
use crate::cv::CvPin;

/// A per-sample input stream at the oversampled rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Signal<'a> {
    /// The same value for the whole block.
    Const(f64),
    /// One value per sample (at least as many as the block length).
    Samples(&'a [f64]),
}

impl Signal<'_> {
    /// Value at sample `i` of the block.
    #[inline]
    #[must_use]
    pub fn at(&self, i: usize) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::Samples(s) => s[i],
        }
    }

    fn len_ok(&self, n: usize) -> bool {
        match self {
            Self::Const(_) => true,
            Self::Samples(s) => s.len() >= n,
        }
    }
}

impl Default for Signal<'_> {
    fn default() -> Self {
        Self::Const(0.0)
    }
}

/// Voltages on the chip's control pins (after any board RC network), V.
///
/// [`CvInputs::stock`] ties the pins the board ties: pan and wave shape B to
/// ground, pulse width B to +5 V.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(missing_docs)]
pub struct CvInputs<'a> {
    pub pan: Signal<'a>,
    pub wave_shape_a: Signal<'a>,
    pub pulse_width_a: Signal<'a>,
    pub wave_select: Signal<'a>,
    pub pulse_width_b: Signal<'a>,
    pub wave_shape_b: Signal<'a>,
    pub filter_mod: Signal<'a>,
    pub balance: Signal<'a>,
    pub resonance: Signal<'a>,
    pub frequency: Signal<'a>,
    pub gain: Signal<'a>,
}

impl CvInputs<'_> {
    /// The instrument's fixed connections, every driven pin at 0 V.
    #[must_use]
    pub const fn stock() -> Self {
        Self {
            pan: Signal::Const(0.0),
            wave_shape_a: Signal::Const(0.0),
            pulse_width_a: Signal::Const(0.0),
            wave_select: Signal::Const(0.0),
            pulse_width_b: Signal::Const(5.0),
            wave_shape_b: Signal::Const(0.0),
            filter_mod: Signal::Const(0.0),
            balance: Signal::Const(0.0),
            resonance: Signal::Const(0.0),
            frequency: Signal::Const(0.0),
            gain: Signal::Const(0.0),
        }
    }

    /// The stream for `pin`.
    #[must_use]
    pub const fn pin(&self, pin: CvPin) -> &Signal<'_> {
        match pin {
            CvPin::Pan => &self.pan,
            CvPin::WaveShapeA => &self.wave_shape_a,
            CvPin::PulseWidthA => &self.pulse_width_a,
            CvPin::WaveSelect => &self.wave_select,
            CvPin::PulseWidthB => &self.pulse_width_b,
            CvPin::WaveShapeB => &self.wave_shape_b,
            CvPin::FilterMod => &self.filter_mod,
            CvPin::Balance => &self.balance,
            CvPin::Resonance => &self.resonance,
            CvPin::Frequency => &self.frequency,
            CvPin::Gain => &self.gain,
        }
    }

    pub(crate) fn len_ok(&self, n: usize) -> bool {
        CvPin::ALL.iter().all(|&p| self.pin(p).len_ok(n))
    }
}

impl Default for CvInputs<'_> {
    fn default() -> Self {
        Self::stock()
    }
}

/// Everything one voice consumes for a block.
///
/// Edge times are absolute (seconds since the voice was built) and must be sorted and
/// lie inside the block, `[t₀, t₀ + n/fs)`; earlier edges are applied at the block
/// start.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VoiceInputs<'a> {
    /// Control-pin voltages.
    pub cv: CvInputs<'a>,
    /// Timer pin driving the reset transistor's base (3.3 V logic; high discharges).
    pub reset: &'a [LogicEdge],
    /// Flag pin driving the range-switch transistor (high = 22 k branch in, high
    /// frequency range).
    pub range: &'a [LogicEdge],
    /// Port pin driving the pole switches (high = 4-pole). Applied at the nearest
    /// sample boundary.
    pub four_pole: &'a [LogicEdge],
    /// DAC2 reconstruction-filter output feeding the 47 k into the filter input, V.
    pub dac2: Signal<'a>,
    /// Note onsets (absolute times, s, sorted, inside the block) for the x-gate VCA's
    /// oscillator restart ([`crate::vca_gate::VcaGate::XGate`]); the instrument detects
    /// them from the firmware's VCA word. Ignored in the other modes.
    pub onset: &'a [f64],
}

impl VoiceInputs<'_> {
    pub(crate) fn len_ok(&self, n: usize) -> bool {
        self.cv.len_ok(n) && self.dac2.len_ok(n)
    }
}
