//! Math function generators for the digital oscillators (osc 3 and 4).
//!
//! The original instrument plays these oscillators from 128-sample tables. Here every
//! waveform is a closed-form function of phase instead: there is no table anywhere. The
//! firmware still owns pitch, glide, FM, ring modulation, level and mixing; it only asks
//! this crate for the oscillator's value at its own phase.
//!
//! # Shape
//!
//! The 128 shape positions form four morphing families of 32 steps each. Within a family
//! the waveform changes continuously with position, so shape modulation sweeps instead of
//! jumping between unrelated waves:
//!
//! | positions | family | morph |
//! |---|---|---|
//! | 0–31 | [`Family::Classic`] | sine → triangle → saw → square → narrow pulse |
//! | 32–63 | [`Family::Harmonic`] | sine, adding 1/k partials up to 32 (saw-like) |
//! | 64–95 | [`Family::Sync`] | hard-synced sine, slave ratio 1 → 16 |
//! | 96–127 | [`Family::Fold`] | sine through a triangle folder, drive 1 → 8 |
//!
//! Every family starts from a pure sine.
//!
//! # Sampling
//!
//! Values are the exact function at the given phase, without band-limiting, so
//! discontinuous shapes alias at high pitches exactly as a naively sampled function does.
//!
//! # Examples
//!
//! ```
//! use bluebox_mathosc::{Shape, value};
//!
//! let sine = Shape::from_position(0.0);
//! assert!((value(sine, 0.25) - 1.0).abs() < 1e-12);
//! let square = Shape::from_position(3.0 * 31.0 / 4.0);
//! assert_eq!(value(square, 0.1), 1.0);
//! ```

// Every usize → f64 conversion here is of a count below 2^14.
#![allow(clippy::cast_precision_loss)]

use std::f64::consts::TAU;
use std::sync::LazyLock;

/// Number of shape positions.
pub const POSITIONS: usize = 128;
/// Positions per family.
pub const FAMILY_SPAN: usize = 32;
/// Highest partial of the harmonic family.
pub const MAX_PARTIAL: usize = 32;
/// Highest slave ratio of the sync family.
pub const MAX_SYNC_RATIO: f64 = 16.0;
/// Highest drive of the fold family.
pub const MAX_FOLD_DRIVE: f64 = 8.0;
/// Narrowest pulse width at the end of the classic family.
pub const MIN_PULSE_WIDTH: f64 = 0.05;

/// A waveform family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    /// Sine → triangle → saw → square → narrow pulse.
    Classic,
    /// Additive 1/k partials, 1 → [`MAX_PARTIAL`].
    Harmonic,
    /// Hard-synced sine, slave ratio 1 → [`MAX_SYNC_RATIO`].
    Sync,
    /// Triangle-folded sine, drive 1 → [`MAX_FOLD_DRIVE`].
    Fold,
}

impl Family {
    const ALL: [Self; 4] = [Self::Classic, Self::Harmonic, Self::Sync, Self::Fold];
}

/// A point in the shape space: a family and a morph amount in `0..=1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// The family.
    pub family: Family,
    /// Morph position inside the family, `0` (sine) to `1`.
    pub morph: f64,
}

impl Shape {
    /// The shape at a (possibly fractional) position `0..=127`; out-of-range positions are
    /// clamped.
    #[must_use]
    pub fn from_position(position: f64) -> Self {
        let p = position.clamp(0.0, (POSITIONS - 1) as f64);
        // Truncation is the intent: the family index of a clamped, non-negative position.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let index = ((p / FAMILY_SPAN as f64) as usize).min(Family::ALL.len() - 1);
        let base = (index * FAMILY_SPAN) as f64;
        Self {
            family: Family::ALL[index],
            morph: ((p - base) / (FAMILY_SPAN - 1) as f64).clamp(0.0, 1.0),
        }
    }

    /// The shape at integer position `n` (the firmware's wave number); `n` is wrapped to
    /// `0..128`.
    #[must_use]
    pub fn from_index(n: u8) -> Self {
        Self::from_position(f64::from(n & 0x7F))
    }
}

/// Wraps `phase` (in cycles) to `0..1`.
#[inline]
fn wrap(phase: f64) -> f64 {
    phase - phase.floor()
}

fn sine(p: f64) -> f64 {
    (TAU * p).sin()
}

/// Triangle in phase with the sine: 0 at 0, peak +1 at ¼.
fn triangle(p: f64) -> f64 {
    1.0 - 4.0 * (wrap(p + 0.25) - 0.5).abs()
}

/// Saw in phase with the sine: 0 at 0 rising, jump from +1 to −1 at ½.
fn saw(p: f64) -> f64 {
    2.0 * wrap(p + 0.5) - 1.0
}

/// Pulse of width `w`: +1 for the first `w` of the cycle.
fn pulse(p: f64, w: f64) -> f64 {
    if p < w { 1.0 } else { -1.0 }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    t.mul_add(b - a, a)
}

fn classic(p: f64, morph: f64) -> f64 {
    let s = morph * 4.0;
    if s < 1.0 {
        lerp(sine(p), triangle(p), s)
    } else if s < 2.0 {
        lerp(triangle(p), saw(p), s - 1.0)
    } else if s < 3.0 {
        lerp(saw(p), pulse(p, 0.5), s - 2.0)
    } else {
        pulse(p, lerp(0.5, MIN_PULSE_WIDTH, s - 3.0))
    }
}

/// Unnormalised partial sum: partials 1..=⌊n⌋ at 1/k, the next one faded in by the
/// fractional part of `n`.
fn partial_sum(p: f64, n: f64) -> f64 {
    let whole = n.floor();
    let frac = n - whole;
    let mut sum = 0.0;
    let mut k = 1.0;
    while k <= whole + 1.0 && k <= MAX_PARTIAL as f64 {
        let a = if k > whole { frac } else { 1.0 };
        sum += a * (TAU * k * p).sin() / k;
        k += 1.0;
    }
    sum
}

/// Peak of [`partial_sum`] for each integer partial count, found by dense search. These
/// are 33 normalisation constants, not waveform data.
static HARMONIC_PEAK: LazyLock<[f64; MAX_PARTIAL + 1]> = LazyLock::new(|| {
    const GRID: usize = 1 << 14;
    std::array::from_fn(|n| {
        if n == 0 {
            return 1.0;
        }
        (0..GRID)
            .map(|i| partial_sum(i as f64 / GRID as f64, n as f64).abs())
            .fold(0.0, f64::max)
    })
});

fn harmonic(p: f64, morph: f64) -> f64 {
    let n = morph.mul_add((MAX_PARTIAL - 1) as f64, 1.0);
    // Truncation is the intent: the integer partial counts bracketing `n`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = n.floor() as usize;
    let hi = (lo + 1).min(MAX_PARTIAL);
    let peaks = &*HARMONIC_PEAK;
    let peak = lerp(peaks[lo], peaks[hi], n - lo as f64);
    (partial_sum(p, n) / peak).clamp(-1.0, 1.0)
}

fn sync(p: f64, morph: f64) -> f64 {
    let ratio = morph.mul_add(MAX_SYNC_RATIO - 1.0, 1.0);
    (TAU * ratio * p).sin()
}

/// Triangle folder: identity on `−1..=1`, reflecting beyond.
fn fold_value(x: f64) -> f64 {
    1.0 - 4.0 * (wrap((x + 1.0) / 4.0) - 0.5).abs()
}

fn fold(p: f64, morph: f64) -> f64 {
    let drive = morph.mul_add(MAX_FOLD_DRIVE - 1.0, 1.0);
    fold_value(drive * sine(p))
}

/// The oscillator value of `shape` at `phase` (in cycles; any real value, wrapped), in
/// `−1..=1`.
#[must_use]
pub fn value(shape: Shape, phase: f64) -> f64 {
    let p = wrap(phase);
    match shape.family {
        Family::Classic => classic(p, shape.morph),
        Family::Harmonic => harmonic(p, shape.morph),
        Family::Sync => sync(p, shape.morph),
        Family::Fold => fold(p, shape.morph),
    }
}

/// The oscillator value as a signed 16-bit sample, full scale ±32767.
#[must_use]
pub fn sample_i16(shape: Shape, phase: f64) -> i16 {
    // In range by construction: the value is clamped to −1..=1 before scaling.
    #[allow(clippy::cast_possible_truncation)]
    let s = (value(shape, phase).clamp(-1.0, 1.0) * f64::from(i16::MAX)).round() as i16;
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: usize = 4096;

    fn grid() -> impl Iterator<Item = f64> {
        (0..GRID).map(|i| i as f64 / GRID as f64)
    }

    #[test]
    fn every_family_starts_at_a_sine() {
        for f in 0..4u8 {
            let shape = Shape::from_index(f * 32);
            assert!(shape.morph.abs() < f64::EPSILON);
            for p in grid() {
                assert!(
                    (value(shape, p) - sine(p)).abs() < 1e-12,
                    "{shape:?} at {p}"
                );
            }
        }
    }

    #[test]
    fn values_stay_in_range_everywhere() {
        for n in 0..=127u8 {
            let shape = Shape::from_index(n);
            for p in grid() {
                let v = value(shape, p);
                assert!((-1.0..=1.0).contains(&v), "{n} at {p}: {v}");
            }
        }
    }

    #[test]
    fn harmonic_family_reaches_full_scale() {
        for n in 32..64u8 {
            let peak = grid()
                .map(|p| value(Shape::from_index(n), p).abs())
                .fold(0.0, f64::max);
            assert!(peak > 0.97, "{n}: {peak}");
        }
    }

    #[test]
    fn classic_landmarks() {
        let at = |m: f64| Shape {
            family: Family::Classic,
            morph: m,
        };
        assert!((value(at(0.25), 0.125) - 0.5).abs() < 1e-12, "triangle");
        assert!((value(at(0.5), 0.25) - 0.5).abs() < 1e-12, "saw");
        assert!((value(at(0.75), 0.6) + 1.0).abs() < f64::EPSILON, "square");
        assert!(
            (value(at(1.0), 0.04) - 1.0).abs() < f64::EPSILON,
            "narrow pulse high"
        );
        assert!(
            (value(at(1.0), 0.06) + 1.0).abs() < f64::EPSILON,
            "narrow pulse low"
        );
    }

    #[test]
    fn morph_is_continuous_inside_smooth_families() {
        for family in [Family::Harmonic, Family::Sync, Family::Fold] {
            for i in 0..100 {
                let m = f64::from(i) / 100.0;
                let a = Shape { family, morph: m };
                let b = Shape {
                    family,
                    morph: m + 1e-6,
                };
                for p in grid().step_by(64) {
                    assert!(
                        (value(a, p) - value(b, p)).abs() < 1e-3,
                        "{family:?} {m} {p}"
                    );
                }
            }
        }
    }

    #[test]
    fn sync_and_fold_endpoints() {
        let sync_end = Shape::from_index(95);
        assert!((value(sync_end, 1.0 / 64.0) - (TAU * 16.0 / 64.0).sin()).abs() < 1e-12);
        // Drive 8 at the sine peak folds 8 back to 0.
        assert!(value(Shape::from_index(127), 0.25).abs() < 1e-12);
    }

    #[test]
    fn phase_wraps() {
        let s = Shape::from_index(40);
        assert!((value(s, 0.3) - value(s, 7.3)).abs() < 1e-9);
        assert!((value(s, 0.3) - value(s, -0.7)).abs() < 1e-9);
    }

    #[test]
    fn sample_scaling() {
        let sine = Shape::from_index(0);
        assert_eq!(sample_i16(sine, 0.25), i16::MAX);
        assert_eq!(sample_i16(sine, 0.75), -i16::MAX);
        assert_eq!(sample_i16(sine, 0.0), 0);
    }
}
