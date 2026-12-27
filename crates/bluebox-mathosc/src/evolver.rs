//! Bluebox's own waves for the numbers of the instrument's 128 digital waveshapes.
//!
//! They are not the instrument's waves and hold no data from it. Each was designed for what
//! is published about its number: the name that players' lists give it and the kind of sound
//! it is grouped with (dark, nasal, organ, bell, buzz and so on). Where the name defines the
//! wave (sine, saw, square, two saws two octaves apart, the blank wave) it is that wave. The
//! others are harmonic recipes with the features the name calls for: a drawbar organ's
//! footages, a reed's odd harmonics, the formants of a sung vowel, a bell's sparse partials.
//!
//! A wave is one cycle of [`LEN`] samples without DC, its peak at [`PEAK`] of full scale.

use bluebox_math::Det as _;
use std::f64::consts::{PI, TAU};

/// Samples in a wave.
pub const LEN: usize = 128;
/// Highest harmonic of a wave: below the sampled cycle's Nyquist frequency.
const TOP: usize = LEN / 2 - 1;
/// The peak, as a part of full scale.
pub const PEAK: f64 = 0.98;

/// Amplitudes by harmonic (index 0 unused).
type Harmonics = [f64; TOP + 1];

/// A resonance at a harmonic number: centre, half width, gain.
type Peak = (f64, f64, f64);

// The vowels' first three formants as harmonics of the pitch the vowel is sung at.
const AH: [Peak; 3] = [(5.5, 1.0, 1.0), (8.5, 1.2, 0.6), (19.0, 2.0, 0.2)];
const AOH: [Peak; 3] = [(4.4, 0.9, 1.0), (6.5, 1.0, 0.7), (18.5, 2.0, 0.12)];
const OOH: [Peak; 3] = [(2.3, 0.7, 1.0), (6.7, 0.9, 0.3), (17.0, 1.8, 0.06)];
const EEH: [Peak; 3] = [(2.1, 0.7, 1.0), (17.7, 1.8, 0.45), (23.0, 2.2, 0.35)];
const AH_LOW: [Peak; 3] = [(8.0, 1.4, 1.0), (12.0, 1.6, 0.7), (27.0, 3.0, 0.3)];
const AH_HIGH: [Peak; 3] = [(3.9, 0.8, 1.0), (5.5, 0.9, 0.7), (12.8, 1.5, 0.25)];

/// The listed partials.
fn partials(list: &[(usize, f64)]) -> Harmonics {
    let mut h = [0.0; TOP + 1];
    for &(k, a) in list {
        h[k] += a;
    }
    h
}

/// Every harmonic at `k^-slope`.
fn all(slope: f64) -> Harmonics {
    std::array::from_fn(|k| {
        if k == 0 {
            0.0
        } else {
            (k as f64).det_powf(-slope)
        }
    })
}

/// Odd harmonics at `k^-slope`, even ones `even` times that.
fn odd(slope: f64, even: f64) -> Harmonics {
    let mut h = all(slope);
    for a in h.iter_mut().skip(2).step_by(2) {
        *a *= even;
    }
    h
}

/// The gain of resonances at harmonic `k`.
fn resonance(peaks: &[Peak], k: usize) -> f64 {
    let bell = |&(centre, width, gain): &Peak| {
        let x = (k as f64 - centre) / width;
        gain / (1.0 + x * x)
    };
    peaks.iter().map(bell).sum()
}

/// `h` through resonances, `dry` of it unchanged.
fn formant(mut h: Harmonics, dry: f64, peaks: &[Peak]) -> Harmonics {
    for (k, a) in h.iter_mut().enumerate() {
        *a *= dry + resonance(peaks, k);
    }
    h
}

/// `h` above harmonic `cut` rolled off smoothly (12 dB per octave).
fn soft(mut h: Harmonics, cut: f64) -> Harmonics {
    for (k, a) in h.iter_mut().enumerate() {
        let x = k as f64 / cut;
        *a /= 1.0 + x * x;
    }
    h
}

/// `a` plus `gain` times `b`.
fn mix(mut a: Harmonics, gain: f64, b: &Harmonics) -> Harmonics {
    for (x, y) in a.iter_mut().zip(b) {
        *x += gain * y;
    }
    a
}

/// `h` as a cycle that starts at harmonic `ratio`.
fn at(h: &Harmonics, ratio: usize) -> Harmonics {
    std::array::from_fn(|k| if k % ratio == 0 { h[k / ratio] } else { 0.0 })
}

/// A pulse of width `w`.
fn pulse(w: f64) -> Harmonics {
    std::array::from_fn(|k| match k {
        0 => 0.0,
        _ => (PI * k as f64 * w).det_sin() / k as f64,
    })
}

/// How the harmonics of a wave start.
#[derive(Clone, Copy)]
enum Start {
    /// All as sines: the classic shapes and waves of few partials.
    Sine,
    /// Spread, for an even cycle without a spike: dense waves are as loud as the others.
    Spread,
}

/// One cycle of `h`.
fn cycle(h: &Harmonics, start: Start) -> [f64; LEN] {
    let used = h.iter().filter(|a| **a != 0.0).count().max(1) as f64;
    std::array::from_fn(|i| {
        h.iter()
            .enumerate()
            .skip(1)
            .map(|(k, a)| {
                let k = k as f64;
                let phase = match start {
                    Start::Sine => 0.0,
                    Start::Spread => -PI * k * (k - 1.0) / used,
                };
                a * (TAU * k * i as f64 / LEN as f64 + phase).det_sin()
            })
            .sum()
    })
}

/// A sine in `steps` levels, held for `hold` samples: coarse early digital sound.
fn coarse(steps: f64, hold: usize) -> [f64; LEN] {
    std::array::from_fn(|i| {
        let p = (i / hold * hold) as f64 / LEN as f64;
        ((TAU * p).det_sin() * steps).round() / steps
    })
}

/// A sine whose phase its own output, squared, bends by up to `depth` radians: odd harmonics,
/// near a square.
fn feedback(depth: f64) -> [f64; LEN] {
    let mut y = 0.0;
    let mut out = [0.0; LEN];
    // Settles in the first cycles.
    for i in 0..4 * LEN {
        y = 0.5 * (y + (TAU * i as f64 / LEN as f64 + depth * y * y).det_sin());
        out[i % LEN] = y;
    }
    out
}

/// Wave `n` (0–94) as designed, at any level.
#[allow(clippy::too_many_lines)]
fn design(n: u8) -> [f64; LEN] {
    use Start::{Sine, Spread};
    let square = odd(1.0, 0.0);
    let saw = all(1.0);
    let organ = partials(&[(1, 0.8), (2, 1.0), (3, 0.7), (4, 0.6), (6, 0.35), (8, 0.4)]);
    let (h, start) = match n + 1 {
        // The basic waves.
        1 => (partials(&[(1, 1.0)]), Sine),
        2 => (saw, Sine),
        3 => (square, Sine),
        // Bells, warm to formed.
        4 => (
            partials(&[(1, 1.0), (4, 0.35), (7, 0.15), (10, 0.06)]),
            Sine,
        ),
        5 => (
            partials(&[
                (1, 1.0),
                (3, 0.5),
                (5, 0.4),
                (7, 0.45),
                (11, 0.3),
                (15, 0.15),
            ]),
            Sine,
        ),
        6 => (
            partials(&[(1, 1.0), (2, 0.5), (5, 0.4), (9, 0.3), (12, 0.12)]),
            Sine,
        ),
        7 => (
            partials(&[
                (1, 1.0),
                (3, 0.4),
                (6, 0.45),
                (11, 0.35),
                (17, 0.25),
                (24, 0.12),
            ]),
            Sine,
        ),
        8 => (
            partials(&[
                (1, 0.7),
                (5, 0.4),
                (9, 0.7),
                (10, 0.8),
                (11, 0.5),
                (19, 0.25),
            ]),
            Sine,
        ),
        // Reed and vowels over a bright source.
        9 => (formant(odd(0.6, 0.5), 0.6, &[(9.0, 4.0, 1.0)]), Spread),
        10 => (formant(all(0.5), 0.15, &AOH), Spread),
        11 => (formant(all(0.5), 0.15, &AH), Spread),
        12 => (mix(odd(2.0, 0.0), 0.25, &at(&all(0.7), 9)), Sine),
        13 => (
            partials(&[
                (1, 0.6),
                (3, 0.5),
                (7, 0.8),
                (8, 0.5),
                (13, 0.6),
                (18, 0.4),
                (23, 0.3),
            ]),
            Sine,
        ),
        14 => (pulse(0.25), Sine),
        15 => (pulse(0.1), Sine),
        16 => (formant(square, 0.7, &[(5.0, 2.0, 0.9)]), Sine),
        17 => (formant(all(0.5), 0.05, &OOH), Spread),
        18 => (formant(all(0.4), 0.05, &EEH), Spread),
        19 => return feedback(1.6),
        // Struck strings, bars and their tops.
        20 => (
            formant(all(1.1), 0.8, &[(3.0, 1.5, 0.8), (8.0, 2.0, 0.3)]),
            Spread,
        ),
        21 => (
            partials(&[
                (1, 1.0),
                (2, 0.3),
                (3, 0.1),
                (13, 0.18),
                (14, 0.25),
                (15, 0.12),
            ]),
            Sine,
        ),
        22 => (
            partials(&[
                (1, 0.8),
                (2, 0.6),
                (4, 0.6),
                (8, 0.5),
                (12, 0.4),
                (16, 0.35),
                (24, 0.2),
            ]),
            Sine,
        ),
        23 => (
            partials(&[
                (1, 1.0),
                (2, 0.4),
                (20, 0.25),
                (21, 0.3),
                (22, 0.3),
                (24, 0.25),
            ]),
            Sine,
        ),
        24 => (
            soft(formant(odd(0.8, 0.6), 0.7, &[(4.0, 1.5, 0.8)]), 9.0),
            Spread,
        ),
        // The ones named after their harmonics.
        25 => (partials(&[(3, 1.0), (5, 1.0)]), Sine),
        26 => (partials(&[(1, 1.0), (3, 0.35), (5, 0.12), (7, 0.04)]), Sine),
        27 => (
            partials(&[(1, 0.7), (2, 0.2), (3, 0.15), (7, 1.0), (14, 0.2)]),
            Sine,
        ),
        28 => (mix(organ, 0.5, &partials(&[(11, 0.8), (14, 0.6)])), Sine),
        29 => (partials(&[(1, 1.0), (14, 0.5), (28, 0.3)]), Sine),
        30 => (partials(&[(1, 1.0), (6, 0.45), (7, 0.1), (17, 0.2)]), Sine),
        31 => (
            formant(square, 0.35, &[(1.0, 1.0, 0.6), (9.0, 2.5, 1.2)]),
            Spread,
        ),
        32 => (
            partials(&[
                (1, 0.7),
                (2, 1.0),
                (3, 0.3),
                (5, 0.7),
                (7, 0.4),
                (10, 0.3),
                (12, 0.2),
            ]),
            Sine,
        ),
        // Pipes and organs.
        33 => (
            partials(&[(1, 0.5), (4, 1.0), (8, 0.6), (12, 0.25), (16, 0.2)]),
            Sine,
        ),
        34 => (
            partials(&[
                (1, 0.8),
                (2, 0.8),
                (4, 0.8),
                (6, 0.5),
                (8, 0.7),
                (16, 0.6),
                (32, 0.4),
            ]),
            Spread,
        ),
        35 => (
            mix(organ, 0.8, &formant(odd(0.8, 0.4), 0.4, &[(7.0, 3.0, 0.8)])),
            Spread,
        ),
        36 => (mix(organ, 1.0, &formant(all(0.5), 0.1, &AH)), Spread),
        37 => (
            partials(&[
                (1, 1.0),
                (2, 0.7),
                (3, 0.8),
                (4, 0.4),
                (9, 0.4),
                (10, 0.35),
                (15, 0.25),
            ]),
            Sine,
        ),
        38 => (
            mix(
                organ,
                1.2,
                &partials(&[(12, 0.3), (13, 0.5), (14, 0.5), (15, 0.3)]),
            ),
            Sine,
        ),
        39 => (
            soft(formant(odd(0.7, 0.08), 1.0, &[(9.0, 2.0, 0.6)]), 14.0),
            Spread,
        ),
        // Voices: a woman, a man, a bass, and the same after other vowels.
        40 => (soft(formant(all(0.8), 0.15, &AH_HIGH), 16.0), Spread),
        41 => (soft(formant(all(0.8), 0.15, &AH), 14.0), Spread),
        42 => (formant(all(0.5), 0.12, &AH_LOW), Spread),
        43 => (
            formant(
                all(0.5),
                0.2,
                &[(3.5, 1.0, 1.0), (12.0, 2.0, 0.6), (20.0, 3.0, 0.5)],
            ),
            Spread,
        ),
        44 => (
            formant(
                all(0.6),
                0.08,
                &[(4.5, 0.8, 1.0), (9.5, 1.0, 0.8), (21.0, 2.0, 0.35)],
            ),
            Spread,
        ),
        45 => (
            formant(
                all(0.6),
                0.08,
                &[(5.0, 0.8, 0.9), (7.5, 1.0, 1.0), (18.0, 2.0, 0.3)],
            ),
            Spread,
        ),
        46 => (
            formant(
                all(0.4),
                0.08,
                &[(8.0, 1.5, 0.8), (13.0, 2.0, 1.0), (28.0, 3.0, 0.5)],
            ),
            Spread,
        ),
        // Strings and winds.
        47 => (soft(all(1.0), 4.0), Spread),
        48 => (
            formant(all(0.9), 0.5, &[(2.5, 1.0, 0.6), (6.0, 1.5, 0.8)]),
            Spread,
        ),
        49 => (formant(pulse(0.3), 0.8, &[(4.0, 2.0, 0.5)]), Sine),
        50 => (
            formant(odd(0.8, 0.5), 0.6, &[(3.0, 1.0, 0.7), (12.0, 3.0, 0.6)]),
            Spread,
        ),
        51 => (
            formant(
                all(0.4),
                0.15,
                &[(4.0, 1.3, 1.0), (10.0, 2.0, 0.6), (15.0, 3.0, 0.3)],
            ),
            Spread,
        ),
        52 => (
            partials(&[(1, 1.0), (2, 0.45), (3, 0.2), (4, 0.12), (5, 0.05)]),
            Sine,
        ),
        53 => (
            partials(&[(1, 1.0), (2, 0.6), (3, 0.15), (6, 0.3), (9, 0.15)]),
            Sine,
        ),
        54 => return coarse(2.0, 8),
        55 => return coarse(3.0, 5),
        56 => return coarse(1.0, 11),
        // Pinches (a hard synced edge: a resonance far above the fundamental) and mixtures.
        57 => (formant(all(0.7), 0.3, &[(6.0, 1.5, 1.0)]), Sine),
        58 => (
            partials(&[(1, 0.7), (2, 0.4), (5, 0.7), (8, 0.5), (12, 0.6), (19, 0.3)]),
            Sine,
        ),
        59 => (
            mix(
                partials(&[(1, 0.8), (7, 0.5), (11, 0.4)]),
                1.2,
                &formant(all(0.5), 0.0, &AH),
            ),
            Spread,
        ),
        60 => (
            partials(&[(1, 0.6), (9, 0.5), (12, 0.6), (15, 0.5), (18, 0.4)]),
            Sine,
        ),
        61 => (formant(odd(0.4, 0.5), 0.2, &[(16.0, 5.0, 1.0)]), Spread),
        62 => (
            mix(
                formant(odd(0.6, 0.5), 0.5, &[(8.0, 3.0, 0.7)]),
                0.5,
                &partials(&[(11, 0.8), (18, 0.7), (27, 0.5)]),
            ),
            Spread,
        ),
        63 => (partials(&[(1, 1.0), (2, 0.1), (8, 0.25), (9, 0.08)]), Sine),
        64 => (partials(&[(1, 1.0), (3, 0.25), (4, 0.3), (10, 0.06)]), Sine),
        65 => (partials(&[(1, 1.0), (2, 0.08), (3, 0.03)]), Sine),
        66 => (partials(&[(1, 1.0), (2, 0.25), (3, 0.12), (4, 0.05)]), Sine),
        67 => (
            partials(&[
                (1, 0.9),
                (2, 0.3),
                (6, 0.5),
                (8, 0.55),
                (10, 0.45),
                (13, 0.25),
            ]),
            Sine,
        ),
        68 => (
            partials(&[
                (1, 1.0),
                (2, 0.8),
                (3, 0.5),
                (5, 0.5),
                (8, 0.4),
                (11, 0.25),
                (16, 0.12),
            ]),
            Sine,
        ),
        69 => (
            partials(&[(1, 0.7), (3, 0.6), (8, 0.7), (13, 0.4), (21, 0.25)]),
            Sine,
        ),
        70 => (formant(all(0.5), 0.15, &[(14.0, 2.5, 1.0)]), Sine),
        71 => (
            formant(
                all(0.3),
                0.1,
                &[(19.0, 1.5, 1.0), (23.0, 1.0, 0.9), (29.0, 1.0, 0.7)],
            ),
            Spread,
        ),
        72 => (formant(all(0.6), 0.25, &[(9.0, 2.0, 1.0)]), Sine),
        73 => (
            formant(all(0.5), 0.15, &[(5.5, 1.0, 0.8), (11.0, 1.5, 1.0)]),
            Sine,
        ),
        74 => (
            mix(organ, 0.9, &formant(all(0.5), 0.0, &[(9.0, 1.8, 1.0)])),
            Sine,
        ),
        75 => (
            formant(
                all(0.4),
                0.1,
                &[(5.5, 1.0, 0.6), (8.5, 1.2, 0.6), (20.0, 3.0, 1.0)],
            ),
            Sine,
        ),
        76 => (mix(organ, 0.8, &all(1.2)), Spread),
        77 => (
            formant(odd(0.6, 0.6), 0.4, &[(6.0, 2.0, 1.0), (13.0, 3.0, 0.5)]),
            Spread,
        ),
        78 => {
            let mut h = all(0.7);
            h[1] = 0.0;
            (h, Spread)
        }
        79 => (mix(odd(0.7, 0.4), 0.6, &at(&all(0.8), 5)), Spread),
        80 => {
            let mut h = all(0.4);
            h[1] = 0.2;
            (h, Spread)
        }
        81 => (
            partials(&[(1, 1.0), (2, 0.5), (3, 0.6), (4, 0.3), (5, 0.1), (8, 0.25)]),
            Sine,
        ),
        82 => (
            partials(&[
                (2, 0.5),
                (4, 1.0),
                (5, 0.6),
                (6, 0.6),
                (8, 0.8),
                (11, 0.4),
                (15, 0.25),
            ]),
            Sine,
        ),
        83 => (
            partials(&[
                (1, 0.5),
                (3, 0.6),
                (4, 0.7),
                (9, 0.6),
                (11, 0.5),
                (16, 0.35),
            ]),
            Sine,
        ),
        // Two of a shape at an interval.
        84 => (mix(at(&saw, 3), 1.0, &at(&saw, 5)), Sine),
        85 => (partials(&[(1, 1.0), (3, 1.0)]), Sine),
        86 => (partials(&[(1, 1.0), (4, 1.0)]), Sine),
        87 => (partials(&[(1, 1.0), (16, 1.0)]), Sine),
        88 => (mix(saw, 1.0, &at(&saw, 3)), Sine),
        89 => (mix(saw, 1.0, &at(&saw, 4)), Sine),
        90 => (mix(at(&square, 2), 1.0, &at(&square, 3)), Sine),
        91 => (mix(square, 1.0, &at(&square, 3)), Sine),
        92 => (mix(square, 1.0, &at(&square, 4)), Sine),
        93 => (
            soft(formant(all(0.7), 0.8, &[(2.5, 1.0, 0.7)]), 7.0),
            Spread,
        ),
        94 => (
            partials(&[
                (1, 0.4),
                (5, 0.6),
                (7, 0.8),
                (10, 0.7),
                (13, 0.6),
                (17, 0.45),
                (22, 0.3),
            ]),
            Sine,
        ),
        // 95, the blank wave.
        _ => return [0.0; LEN],
    };
    cycle(&h, start)
}

/// Wave `n` (0–127; the numbers shown are one higher).
///
/// Waves 97–128 are 1–32 again, as the instrument ships them. Nothing is published about
/// wave 96 but that it replaces the VS's noise: here it is a cycle of even, noise-like
/// harmonics.
#[must_use]
pub fn wave(n: u8) -> [i16; LEN] {
    let x = match n & 0x7F {
        95 => {
            // Phases that never line up (the golden angle, squared up).
            let phase = |k: f64| TAU * (k * k * 0.618_033_988_749_895).fract();
            std::array::from_fn(|i| {
                (1..=TOP)
                    .map(|k| k as f64)
                    .map(|k| (TAU * k * i as f64 / LEN as f64 + phase(k)).det_sin())
                    .sum()
            })
        }
        n @ 96.. => design(n - 96),
        n => design(n),
    };
    let mean = x.iter().sum::<f64>() / LEN as f64;
    let peak = x.iter().fold(0.0_f64, |m, v| m.max((v - mean).abs()));
    let scale = if peak > 1e-9 {
        PEAK * 32767.0 / peak
    } else {
        0.0
    };
    // In range: at most PEAK of full scale.
    #[allow(clippy::cast_possible_truncation)]
    x.map(|v| ((v - mean) * scale).round() as i16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Amplitude of harmonic `k` against the strongest one.
    fn harmonics(n: u8) -> [f64; TOP + 1] {
        let w = wave(n - 1);
        let h: [f64; TOP + 1] = std::array::from_fn(|k| {
            let (mut c, mut s) = (0.0, 0.0);
            for (i, &v) in w.iter().enumerate() {
                let (sin, cos) = (TAU * (k * i % LEN) as f64 / LEN as f64).det_sin_cos();
                c += f64::from(v) * cos;
                s += f64::from(v) * sin;
            }
            c.det_hypot(s)
        });
        let top = h.iter().fold(1.0_f64, |m, &a| m.max(a));
        h.map(|a| a / top)
    }

    #[test]
    fn every_wave_but_the_blank_one_fills_the_scale() {
        for n in 0..128u8 {
            let w = wave(n);
            let peak = w.iter().map(|v| v.unsigned_abs()).max().unwrap();
            let rms = (w.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / 128.0).sqrt();
            if n == 94 {
                assert_eq!(peak, 0, "the blank wave");
                continue;
            }
            assert!((32_000..=32_112).contains(&peak), "wave {}: {peak}", n + 1);
            assert!(rms > 5_000.0, "wave {} is quiet: {rms}", n + 1);
            let dc = w.iter().map(|&v| i32::from(v)).sum::<i32>();
            assert!(dc.abs() < 128, "wave {} has DC", n + 1);
        }
    }

    #[test]
    fn no_two_waves_are_alike() {
        let all: Vec<_> = (1..=96).map(harmonics).collect();
        for a in 0..96 {
            for b in 0..a {
                let d: f64 = (0..=TOP).map(|k| (all[a][k] - all[b][k]).powi(2)).sum();
                assert!(
                    d.sqrt() > 0.05,
                    "waves {} and {}: {}",
                    b + 1,
                    a + 1,
                    d.sqrt()
                );
            }
        }
        for n in 0..32 {
            assert_eq!(wave(96 + n), wave(n));
        }
    }

    #[test]
    fn waves_named_after_their_harmonics_have_them() {
        let only = |n: u8, want: &[usize]| {
            for (k, a) in harmonics(n).into_iter().enumerate() {
                let is = want.contains(&k);
                assert!(if is { a > 0.1 } else { a < 0.001 }, "wave {n}, {k}: {a}");
            }
        };
        only(1, &[1]);
        only(25, &[3, 5]);
        only(29, &[1, 14, 28]);
        only(85, &[1, 3]);
        only(86, &[1, 4]);
        only(87, &[1, 16]);
        // A saw's harmonics fall as 1/k; a square has the odd ones.
        let (saw, square) = (harmonics(2), harmonics(3));
        for k in 1..=TOP {
            assert!((saw[k] - 1.0 / k as f64).abs() < 1e-3);
            let want = if k % 2 == 1 { 1.0 / k as f64 } else { 0.0 };
            assert!((square[k] - want).abs() < 1e-3);
        }
        let seventh = harmonics(27);
        assert!(seventh[7] > 0.99 && seventh[1] > 0.5);
        assert!(harmonics(78)[1] < 0.001 && harmonics(80)[1] < 0.3);
    }
}
