//! The public spectrum and shape API: exact coefficients and storage of landmark shapes,
//! shape addressing, 16-bit scaling, and the kernel against direct summation for
//! non-default band limits (small harmonic caps, wide and narrow fades).

// Harmonic counts are small and positive; exact values are expected where compared.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use std::f64::consts::{PI, TAU};

use bluebox_mathosc::{
    BandLimit, FAMILY_SPAN, Family, I16_HEADROOM, MAX_HARMONIC, MAX_PARTIAL, MIN_PULSE_WIDTH,
    OVERSHOOT, POSITIONS, Shape, Spectrum, band_limited, band_limited_i16, band_limited_morph,
    band_limited_with, sample_i16, spectrum, value,
};

fn shape(family: Family, morph: f64) -> Shape {
    Shape { family, morph }
}

#[test]
fn sine_spectra_are_a_single_partial() {
    for (sp, what) in [
        (spectrum(0), "classic"),
        (spectrum(32), "harmonic"),
        (spectrum(64), "sync"),
    ] {
        assert_eq!(sp.dc(), 0.0, "{what}");
        assert_eq!(sp.harmonic(1), (0.0, 1.0), "{what}");
        assert_eq!(sp.top_harmonic(), 1, "{what}");
        for k in 2..=64 {
            assert_eq!(sp.harmonic(k), (0.0, 0.0), "{what} k {k}");
        }
        // One sine coefficient, padded to a 16-lane block, no cosine storage.
        assert_eq!(sp.memory(), 16 * 8, "{what}");
    }
    // The fold family at drive 1 is the sine up to rounding of its piecewise integrals.
    let fold = spectrum(96);
    assert!((fold.harmonic(1).1 - 1.0).abs() < 1e-15);
    for k in 2..=MAX_HARMONIC {
        let (a, b) = fold.harmonic(k);
        assert!(a == 0.0 && b.abs() < 1e-15, "k {k}: {b}");
    }
}

#[test]
fn harmonic_index_edges() {
    let saw = Spectrum::new(shape(Family::Classic, 0.5));
    assert_eq!(saw.harmonic(0), (0.0, 0.0));
    assert_eq!(saw.harmonic(MAX_HARMONIC + 1), (0.0, 0.0));
    assert_eq!(saw.harmonic(usize::MAX / 2), (0.0, 0.0));
}

#[test]
fn saw_triangle_and_square_coefficients() {
    let saw = Spectrum::new(shape(Family::Classic, 0.5));
    assert_eq!(saw.dc(), 0.0);
    assert_eq!(saw.top_harmonic(), MAX_HARMONIC);
    assert_eq!(saw.memory(), MAX_HARMONIC * 8);
    for k in [1usize, 2, 3, 10, 4095, 4096] {
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        let (a, b) = saw.harmonic(k);
        assert_eq!(a, 0.0);
        assert!(
            (b - sign * 2.0 / (PI * k as f64)).abs() < 1e-16,
            "saw k {k}"
        );
    }

    let tri = Spectrum::new(shape(Family::Classic, 0.25));
    assert_eq!(tri.top_harmonic(), MAX_HARMONIC - 1, "odd harmonics only");
    assert_eq!(tri.memory(), MAX_HARMONIC / 2 * 8);
    for k in [1usize, 3, 5, 7, 99] {
        let sign = if k % 4 == 1 { 1.0 } else { -1.0 };
        let want = sign * 8.0 / (PI * PI * (k * k) as f64);
        assert!((tri.harmonic(k).1 - want).abs() < 1e-16, "tri k {k}");
        assert_eq!(tri.harmonic(k + 1), (0.0, 0.0));
    }

    let square = Spectrum::new(shape(Family::Classic, 0.75));
    assert_eq!(square.dc(), 0.0);
    assert_eq!(square.memory(), MAX_HARMONIC / 2 * 8, "no cosine terms");
    for k in [1usize, 3, 5, 101] {
        let (a, b) = square.harmonic(k);
        assert_eq!(a, 0.0);
        assert!((b - 4.0 / (PI * k as f64)).abs() < 1e-15, "square k {k}");
    }
}

#[test]
fn narrow_pulse_has_cosine_terms_and_dc() {
    let sp = spectrum(31);
    let w = MIN_PULSE_WIDTH;
    assert!((sp.dc() - (2.0 * w - 1.0)).abs() < 1e-15);
    assert_eq!(sp.top_harmonic(), MAX_HARMONIC);
    assert_eq!(
        sp.memory(),
        2 * MAX_HARMONIC * 8,
        "sine and cosine, every harmonic"
    );
    for k in [1usize, 2, 7, 19, 21, 333] {
        let kf = k as f64;
        let (a, b) = sp.harmonic(k);
        assert!(
            (a - 2.0 * (TAU * kf * w).sin() / (PI * kf)).abs() < 1e-14,
            "a{k}"
        );
        assert!(
            (b - 4.0 * (PI * kf * w).sin().powi(2) / (PI * kf)).abs() < 1e-14,
            "b{k}"
        );
    }
    // Every 20th harmonic of a 5 % pulse vanishes (to the rounding of k·w).
    for k in [20usize, 40, 4000] {
        let (a, b) = sp.harmonic(k);
        assert!(a.abs() < 1e-15 && b.abs() < 1e-15, "k {k}: {a} {b}");
    }
}

#[test]
fn harmonic_and_sync_family_ends() {
    let full = spectrum(63); // MAX_PARTIAL partials at 1/k over a common peak
    assert_eq!(full.top_harmonic(), MAX_PARTIAL);
    assert_eq!(full.memory(), 32 * 8);
    let peak = 1.0 / full.harmonic(1).1;
    assert!(peak > 1.0 && peak < 2.0, "{peak}");
    for k in 1..=MAX_PARTIAL {
        assert!((full.harmonic(k).1 * k as f64 * peak - 1.0).abs() < 1e-14);
        assert_eq!(full.harmonic(k).0, 0.0);
    }
    // Sync at its top ratio 16: an integer ratio is a pure 16th harmonic.
    let sync = spectrum(95);
    assert_eq!(sync.dc(), 0.0);
    assert_eq!(sync.top_harmonic(), 16);
    assert_eq!(sync.harmonic(16), (0.0, 1.0));
    for k in (1..=64).filter(|&k| k != 16) {
        assert_eq!(sync.harmonic(k), (0.0, 0.0), "k {k}");
    }
}

#[test]
fn shapes_from_positions_and_indices() {
    assert_eq!(Shape::from_position(-3.0), shape(Family::Classic, 0.0));
    assert_eq!(Shape::from_position(1e9), shape(Family::Fold, 1.0));
    assert_eq!(
        Shape::from_position(31.5),
        shape(Family::Classic, 1.0),
        "clamped morph"
    );
    assert_eq!(Shape::from_position(32.0), shape(Family::Harmonic, 0.0));
    assert_eq!(Shape::from_position(79.0), shape(Family::Sync, 15.0 / 31.0));
    for n in 0..=255u8 {
        assert_eq!(Shape::from_index(n), Shape::from_index(n & 0x7F));
        assert_eq!(
            Shape::from_index(n),
            Shape::from_position(f64::from(n & 0x7F))
        );
    }
    assert_eq!(POSITIONS, 4 * FAMILY_SPAN);
    assert!(
        std::ptr::eq(spectrum(0xC8), spectrum(0xC8 & 0x7F)),
        "wrapped and cached"
    );
}

#[test]
fn sixteen_bit_scaling() {
    let sine = Shape::from_index(0);
    assert_eq!(sample_i16(sine, 0.25), i16::MAX);
    assert_eq!(sample_i16(sine, 0.75), -i16::MAX);
    assert_eq!(sample_i16(sine, 0.0), 0);
    let sq = shape(Family::Classic, 0.75);
    assert_eq!(sample_i16(sq, 0.1).abs(), i16::MAX, "{}", value(sq, 0.1));
    assert!((I16_HEADROOM * (1.0 + OVERSHOOT) - 1.0).abs() < 1e-15);
    let inc = 100.0 / 48_000.0;
    let want = (band_limited(0, 0.25, inc) * I16_HEADROOM * 32767.0).round();
    assert_eq!(f64::from(band_limited_i16(0, 0.25, inc)), want);
    assert_eq!(want, (32767.0 / 1.65_f64).round());
}

#[test]
fn fractional_positions_crossfade_neighbours() {
    let inc = 220.0 / 48_000.0;
    for p in [0.3, 0.37, 0.9] {
        let a = band_limited(10, p, inc);
        let b = band_limited(11, p, inc);
        let m = band_limited_morph(10.25, p, inc);
        assert!((m - (a + 0.25 * (b - a))).abs() < 1e-15);
        assert_eq!(band_limited_morph(10.0, p, inc), a);
        // Clamped at both ends.
        assert_eq!(band_limited_morph(500.0, p, inc), band_limited(127, p, inc));
        assert_eq!(band_limited_morph(-2.0, p, inc), band_limited(0, p, inc));
    }
}

#[test]
fn default_band_limit() {
    assert_eq!(BandLimit::default(), BandLimit::DEFAULT);
    assert_eq!(BandLimit::DEFAULT.max_harmonic, MAX_HARMONIC);
    // The cap's fade ends at max_harmonic itself (weight 0 there), so a cap of 1 (and
    // 0, which is clamped to 1) passes nothing at all.
    for cap in [0, 1] {
        let l = BandLimit {
            max_harmonic: cap,
            ..BandLimit::DEFAULT
        };
        assert_eq!(l.gain(1, 0.0), 0.0, "cap {cap}");
        assert_eq!(band_limited_with(40, 0.3, 1e-3, &l), spectrum(40).dc());
    }
    let eight = BandLimit {
        max_harmonic: 8,
        ..BandLimit::DEFAULT
    };
    assert_eq!(eight.gain(7, 0.0), 1.0);
    assert_eq!(eight.gain(8, 0.0), 0.0);
}

/// Σ gₖ(aₖ cos 2πkp + bₖ sin 2πkp) over the harmonics the limit can pass.
fn direct(sp: &Spectrum, phase: f64, inc: f64, limit: &BandLimit) -> f64 {
    let top = if inc == 0.0 {
        MAX_HARMONIC
    } else {
        ((limit.stop / inc.abs()).ceil() as usize).min(MAX_HARMONIC)
    }
    .min(limit.max_harmonic.max(1));
    let mut s = sp.dc();
    for k in 1..=top {
        let (a, b) = sp.harmonic(k);
        let g = limit.gain(k, inc);
        if g == 0.0 || (a == 0.0 && b == 0.0) {
            continue;
        }
        let (si, co) = (TAU * (k as f64 * phase).rem_euclid(1.0)).sin_cos();
        s += g * a.mul_add(co, b * si);
    }
    s
}

#[test]
fn kernel_matches_direct_summation_for_custom_limits() {
    let limits = [
        BandLimit {
            pass: 0.1,
            stop: 0.2,
            max_harmonic: 7,
        },
        BandLimit {
            pass: 0.05,
            stop: 0.45,
            max_harmonic: 40,
        },
        BandLimit {
            pass: 0.3,
            stop: 0.31,
            max_harmonic: 129,
        },
        BandLimit {
            pass: 0.2,
            stop: 0.25,
            max_harmonic: 1000,
        },
    ];
    let incs = [0.0, 1e-4, 3.3e-3, 0.011, 0.07, -0.02, 0.19, 0.4];
    let phases = [
        0.0,
        0.015_625,
        0.031_25 + 1e-12,
        0.25,
        0.4999,
        0.5,
        0.73,
        0.984_375,
    ];
    let mut worst = 0.0_f64;
    for pos in (0..128u8).step_by(5).chain([31, 63, 95, 127]) {
        let sp = spectrum(pos);
        for limit in &limits {
            for &inc in &incs {
                for &p in &phases {
                    let got = band_limited_with(pos, p, inc, limit);
                    let want = direct(sp, p, inc, limit);
                    let e = (got - want).abs();
                    worst = worst.max(e);
                    assert!(
                        e < 1e-11,
                        "pos {pos} {limit:?} inc {inc} phase {p}: {got} vs {want}"
                    );
                }
            }
        }
    }
    eprintln!("custom limits: worst {worst:e}");
}

#[test]
fn nothing_passes_above_the_stop_frequency() {
    // A fundamental at or above the stop frequency leaves only the DC term.
    for pos in [0u8, 15, 31, 50, 80, 110] {
        let sp = spectrum(pos);
        for inc in [0.42, 0.5, 0.9, -0.42] {
            for p in [0.1, 0.6] {
                assert_eq!(sp.eval(p, inc), sp.dc(), "pos {pos} inc {inc}");
            }
        }
    }
}
