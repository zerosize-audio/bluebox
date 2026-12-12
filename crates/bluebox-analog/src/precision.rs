//! Numerical precision of the voice model.

/// How exactly the voice reproduces its reference numerics.
///
/// [`Precision::Reference`] is the model's defining computation: every output sample is
/// bit-identical from build to build (given the platform's libm), and golden checks use
/// it. [`Precision::Fast`] replaces some of the work *downstream of the waveform
/// converter* (filter, mixer, VCA) by cheaper evaluations of the same equations —
/// predicted Newton starts with a quadratic-convergence stop, linearised end-of-step
/// currents, warm-started expo solve, closed-form identities — whose deviation from the
/// reference stays far below the codec's noise floor (see the crate's real-time example
/// for the measured bound). The waveform converter itself is always computed exactly:
/// its adaptive reset integration amplifies any rounding change into a different step
/// sequence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Precision {
    /// The defining numerics, bit-reproducible.
    #[default]
    Reference,
    /// Cheaper evaluation with a bounded, tiny deviation from the reference.
    Fast,
}
