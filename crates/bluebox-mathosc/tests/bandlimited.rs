//! Verification of the band-limited oscillator against independent references: numerical
//! integration of the naive waveform, direct per-harmonic summation, and spectra of
//! rendered audio.

// Counts and indices converted here are far below 2^52; the numeric helpers use the short
// names of their formulas.
#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use std::f64::consts::{PI, TAU};

use bluebox_mathosc::{
    BandLimit, Family, MAX_FOLD_DRIVE, MAX_HARMONIC, MAX_SYNC_RATIO, MIN_PULSE_WIDTH, OVERSHOOT,
    Shape, Spectrum, band_limited, band_limited_morph, band_limited_pair, band_limited_with,
    prepare, spectrum, value,
};

const FS: f64 = 48_000.0;

fn inc(hz: f64) -> f64 {
    hz / FS
}

/// Family extremes and midpoints, plus the classic landmarks (≈ triangle, saw, square).
const PROBES: [u8; 15] = [0, 8, 15, 16, 23, 31, 32, 47, 63, 64, 79, 95, 96, 111, 127];

/// Σ gₖ(aₖ cos 2πkp + bₖ sin 2πkp), one `sin_cos` per harmonic: the reference for the
/// recurrence kernel.
fn direct(sp: &Spectrum, phase: f64, inc: f64, limit: &BandLimit) -> f64 {
    let mut s = sp.dc();
    for k in 1..=MAX_HARMONIC {
        let (a, b) = sp.harmonic(k);
        if a == 0.0 && b == 0.0 {
            continue;
        }
        let g = limit.gain(k, inc);
        if g == 0.0 {
            continue;
        }
        let (si, co) = (TAU * (k as f64 * phase).rem_euclid(1.0)).sin_cos();
        s += g * a.mul_add(co, b * si);
    }
    s
}

/// The joint evaluation gives each limit's own value: bit-identical for the limit that
/// keeps more harmonics, within rounding for the other, for every position, the hard
/// phases, increments of either sign from 0 to above the band, and limit pairs either way
/// round (including the emulator's 20/80 kHz pair at 192 kHz, whose wide limit has a
/// harmonic cap).
#[test]
fn pair_matches_separate_evaluations() {
    prepare();
    let at192 = |pass: f64, stop: f64, max_harmonic: usize| BandLimit {
        pass: pass / 192_000.0,
        stop: stop / 192_000.0,
        max_harmonic,
    };
    let narrow = at192(18_000.0, 20_000.0, MAX_HARMONIC);
    let wide = at192(70_000.0, 80_000.0, 512);
    let low_cap = BandLimit {
        max_harmonic: 64,
        ..BandLimit::DEFAULT
    };
    let pairs = [
        (narrow, wide),
        (wide, narrow),
        (BandLimit::DEFAULT, narrow),
        (low_cap, BandLimit::DEFAULT),
        (BandLimit::DEFAULT, BandLimit::DEFAULT),
    ];
    let mut incs = vec![0.0, 1e-9, 0.25, 0.49, 0.6];
    for semi in (0..=132).step_by(3) {
        // Pitches from 8 Hz up, at 48 and 192 kHz.
        let hz = 8.175_8 * 2f64.powf(f64::from(semi) / 12.0);
        incs.extend([hz / 48_000.0, hz / 192_000.0]);
    }
    let incs: Vec<f64> = incs.iter().flat_map(|&i| [i, -i]).collect();
    let phases = hard_phases();
    let mut worst = 0.0_f64;
    for pos in 0..128u8 {
        for (a, b) in &pairs {
            for &i in &incs {
                for &p in phases.iter().step_by(3) {
                    let (ja, jb) = band_limited_pair(pos, p, i, a, b);
                    let (sa, sb) = (
                        band_limited_with(pos, p, i, a),
                        band_limited_with(pos, p, i, b),
                    );
                    assert!(
                        ja.to_bits() == sa.to_bits() || jb.to_bits() == sb.to_bits(),
                        "position {pos}, inc {i}, phase {p}: neither value is exact"
                    );
                    for (j, s) in [(ja, sa), (jb, sb)] {
                        let e = (j - s).abs() / s.abs().max(1.0);
                        worst = worst.max(e);
                        assert!(e <= 1e-12, "position {pos}, inc {i}, phase {p}: {j} vs {s}");
                    }
                }
            }
        }
    }
    println!("joint vs separate: worst relative difference {worst:.2e}");
}

/// Ordinary phases plus the ones where the per-block angle is near 0 or π (multiples of
/// 1/32, 1/64), the accumulator's quantum away from them, and the ends of the cycle.
fn hard_phases() -> Vec<f64> {
    let mut v = vec![0.0, 0.25, 0.5, 0.75, 1e-15, 1.0 - 1e-15, 0.123_456_789];
    for j in [1, 3, 15, 16, 31, 33, 47, 63] {
        let b = f64::from(j) / 64.0;
        for d in [0.0, 1e-12, -1e-12, 1.0 / 8_388_608.0, -1e-6] {
            v.push(b + d);
        }
    }
    v
}

#[test]
fn kernel_matches_direct_summation() {
    let limit = BandLimit::DEFAULT;
    let incs = [
        0.0,
        1e-7,
        inc(8.2),
        inc(30.0),
        inc(997.0),
        inc(7300.0),
        -inc(440.0),
    ];
    let mut worst = 0.0_f64;
    for pos in PROBES {
        let sp = spectrum(pos);
        for &i in &incs {
            for p in hard_phases() {
                let e = (sp.eval(p, i) - direct(sp, p, i, &limit)).abs();
                worst = worst.max(e);
                assert!(e < 1e-11, "position {pos} inc {i} phase {p}: error {e:e}");
            }
        }
    }
    eprintln!("kernel vs direct summation: worst {worst:e}");
}

/// n-point Gauss–Legendre nodes and weights on [−1, 1].
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (1..=n)
        .map(|i| {
            let mut x = (PI * (i as f64 - 0.25) / (n as f64 + 0.5)).cos();
            let mut dp = 0.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let kf = k as f64;
                    let p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let dx = p1 / dp;
                x -= dx;
                if dx.abs() < 1e-16 {
                    break;
                }
            }
            (x, 2.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect()
}

/// Where the naive waveform of `shape` has a jump or a corner, in `0..=1`.
fn breakpoints(shape: Shape) -> Vec<f64> {
    let mut v = vec![0.0, 1.0];
    match shape.family {
        Family::Classic => {
            v.extend([0.25, 0.5, 0.75]);
            let s = shape.morph * 4.0;
            if s >= 3.0 {
                v.push((s - 3.0).mul_add(MIN_PULSE_WIDTH - 0.5, 0.5));
            }
        }
        Family::Fold => {
            let d = shape.morph.mul_add(MAX_FOLD_DRIVE - 1.0, 1.0);
            let mut odd = 1.0;
            while odd < d {
                let x = (odd / d).asin() / TAU;
                v.extend([x, 0.5 - x, 0.5 + x, 1.0 - x]);
                odd += 2.0;
            }
        }
        Family::Harmonic | Family::Sync => {}
    }
    v.sort_by(f64::total_cmp);
    v.dedup();
    v
}

/// (dc, aₖ, bₖ) of the naive waveform by composite Gauss–Legendre quadrature between its
/// breakpoints, subdivided finely enough for harmonic k.
fn integrate(shape: Shape, k: usize) -> (f64, f64, f64) {
    let gl = gauss_legendre(16);
    let edges = breakpoints(shape);
    let (mut dc, mut a, mut b) = (0.0, 0.0, 0.0);
    for w in edges.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        if hi <= lo {
            continue;
        }
        // Positive and small: at most 4k + 8 pieces.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let pieces = ((hi - lo) * k as f64 * 4.0).ceil().max(8.0) as usize;
        let h = (hi - lo) / pieces as f64;
        for i in 0..pieces {
            let mid = lo + (i as f64 + 0.5) * h;
            for &(x, wt) in &gl {
                let p = mid + 0.5 * h * x;
                let f = value(shape, p) * wt * 0.5 * h;
                let (s, c) = (TAU * (k as f64 * p).rem_euclid(1.0)).sin_cos();
                dc += f;
                a += 2.0 * f * c;
                b += 2.0 * f * s;
            }
        }
    }
    (dc, a, b)
}

#[test]
fn coefficients_match_numerical_integration() {
    let mut worst = 0.0_f64;
    let positions = (0..128u8).step_by(9).chain([31, 63, 95, 127]);
    for pos in positions {
        let shape = Shape::from_index(pos);
        let sp = Spectrum::new(shape);
        for k in [1, 2, 3, 5, 8, 33, 257, 2049] {
            let (dc, a, b) = integrate(shape, k);
            let (ca, cb) = sp.harmonic(k);
            let e = (ca - a).abs().max((cb - b).abs()).max((sp.dc() - dc).abs());
            worst = worst.max(e);
            assert!(
                e < 1e-11,
                "position {pos} k {k}: closed form ({}, {ca:e}, {cb:e}) vs quadrature ({dc}, {a:e}, {b:e})",
                sp.dc()
            );
        }
    }
    eprintln!("closed-form coefficients vs quadrature: worst {worst:e}");
}

#[test]
fn smooth_shapes_match_the_naive_waveform() {
    // All of these have finitely many partials, all below 18 kHz at these pitches, so the
    // band-limited series is the naive function itself.
    let cases: Vec<(u8, f64)> = (32..64u8)
        .map(|n| (n, 440.0))
        .chain([(0, 7000.0), (64, 7000.0), (96, 7000.0), (95, 1000.0)])
        .collect();
    let mut worst = 0.0_f64;
    for (pos, hz) in cases {
        let shape = Shape::from_index(pos);
        for i in 0..997 {
            let p = f64::from(i) / 997.0;
            let e = (band_limited(pos, p, inc(hz)) - value(shape, p)).abs();
            worst = worst.max(e);
            assert!(e < 1e-9, "position {pos} at {hz} Hz phase {p}: {e:e}");
        }
    }
    eprintln!("smooth shapes vs naive: worst {worst:e}");
}

/// In-place radix-2 FFT.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    assert!(n.is_power_of_two());
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (-TAU * k as f64 / len as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-20 * sum {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

/// Sinusoid amplitude per bin of `x` under a Kaiser window (β = 20, sidelobes ≈ −190 dB).
fn amplitude_spectrum(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let beta = 20.0;
    let norm = bessel_i0(beta);
    let w: Vec<f64> = (0..n)
        .map(|i| {
            let t = 2.0 * i as f64 / (n - 1) as f64 - 1.0;
            bessel_i0(beta * (1.0 - t * t).max(0.0).sqrt()) / norm
        })
        .collect();
    let gain: f64 = w.iter().sum();
    let mut re: Vec<f64> = x.iter().zip(&w).map(|(a, b)| a * b).collect();
    let mut im = vec![0.0; n];
    fft(&mut re, &mut im);
    (0..=n / 2)
        .map(|k| 2.0 * re[k].hypot(im[k]) / gain)
        .collect()
}

fn render(pos: u8, hz: f64, n: usize) -> Vec<f64> {
    let i = inc(hz);
    (0..n)
        .map(|s| band_limited(pos, (s as f64 * i).fract(), i))
        .collect()
}

#[test]
fn spectra_contain_only_the_expected_harmonics() {
    const N: usize = 1 << 15;
    const GUARD: f64 = 10.0; // bins around each expected line (Kaiser main lobe ±6.4)
    prepare();
    let bin_hz = FS / N as f64;
    let mut worst = 0.0_f64;
    for hz in [997.0, 7300.0, 11_900.0] {
        for pos in PROBES {
            let spec = amplitude_spectrum(&render(pos, hz, N));
            let sp = spectrum(pos);
            // Expected lines: DC and every harmonic with a nonzero weight (< 20 kHz).
            let mut lines = vec![0.0];
            lines.extend(
                (1..=MAX_HARMONIC)
                    .filter(|&k| {
                        BandLimit::DEFAULT.gain(k, inc(hz)) > 0.0 && sp.harmonic(k) != (0.0, 0.0)
                    })
                    .map(|k| k as f64 * hz / bin_hz),
            );
            for (b, &amp) in spec.iter().enumerate() {
                if lines.iter().any(|&l| (b as f64 - l).abs() <= GUARD) {
                    continue;
                }
                worst = worst.max(amp);
                assert!(
                    amp < 1e-7,
                    "position {pos} at {hz} Hz: {:.1} dBFS at {:.0} Hz",
                    20.0 * amp.log10(),
                    b as f64 * bin_hz
                );
            }
        }
    }
    eprintln!(
        "largest component outside the expected harmonics: {:.1} dBFS",
        20.0 * worst.log10()
    );
}

#[test]
fn low_pitch_output_is_exactly_the_tapered_series() {
    // At 8.2 Hz there are ~2400 harmonics below 20 kHz, too dense for a windowed FFT to
    // separate aliases from lines. Instead subtract the expected series (direct summation
    // of the closed-form coefficients) and show the residual's spectrum is empty.
    const N: usize = 1 << 11;
    let limit = BandLimit::DEFAULT;
    let mut worst = 0.0_f64;
    for (pos, hz) in [
        (23, 8.2),
        (31, 8.2),
        (94, 8.2),
        (127, 8.2),
        (16, 30.0),
        (79, 30.0),
    ] {
        let sp = spectrum(pos);
        let i = inc(hz);
        let mut re: Vec<f64> = (0..N)
            .map(|s| {
                let p = (s as f64 * i).fract();
                sp.eval(p, i) - direct(sp, p, i, &limit)
            })
            .collect();
        let mut im = vec![0.0; N];
        fft(&mut re, &mut im);
        let peak = re
            .iter()
            .zip(&im)
            .map(|(a, b)| 2.0 * a.hypot(*b) / N as f64)
            .fold(0.0, f64::max);
        worst = worst.max(peak);
        assert!(
            peak < 1e-12,
            "position {pos} at {hz} Hz: residual line {peak:e}"
        );
    }
    eprintln!(
        "low-pitch residual spectrum peak: {:.1} dBFS",
        20.0 * worst.log10()
    );
}

/// Upper bounds on how fast the output can move: 2π Σ k|cₖ| over the harmonics present
/// at the smaller of `lo`, `hi` (slope per cycle of phase), and Σ k|cₖ|·max|T'|/width over
/// the harmonics whose fade overlaps `lo..=hi` (change per unit of inc).
fn slope_bounds(sp: &Spectrum, lo: f64, hi: f64) -> (f64, f64) {
    let limit = BandLimit::DEFAULT;
    let width = limit.stop - limit.pass;
    let (lo, hi) = (lo.abs().min(hi.abs()), lo.abs().max(hi.abs()));
    let (mut phase, mut pitch) = (0.0, 0.0);
    for k in 1..=MAX_HARMONIC {
        let (a, b) = sp.harmonic(k);
        let c = a.hypot(b);
        let kf = k as f64;
        if c == 0.0 || kf * lo >= limit.stop {
            continue;
        }
        phase += kf * c;
        if kf * hi > limit.pass {
            pitch += kf * c * 1.875 / width;
        }
    }
    (TAU * phase, pitch)
}

#[test]
fn pitch_sweep_has_no_steps() {
    // A fast exponential sweep 4 kHz → 16 kHz, where harmonics leave the band quickly.
    // Each step must stay within what the waveform's own slope and the smooth taper allow.
    const N: usize = 20_000;
    for pos in [23, 31, 47, 79, 111] {
        let sp = spectrum(pos);
        let mut phase = 0.0_f64;
        let mut prev_inc = inc(4000.0);
        let mut prev = sp.eval(phase, prev_inc);
        for s in 1..N {
            let i = inc(4000.0 * 4.0_f64.powf(s as f64 / N as f64));
            phase = (phase + i).fract();
            let v = sp.eval(phase, i);
            let (ds, dp) = slope_bounds(sp, prev_inc, i);
            let bound = ds * i + dp * (i - prev_inc).abs();
            assert!(
                (v - prev).abs() <= bound * 1.000_001 + 1e-12,
                "position {pos} sample {s}: step {} > bound {bound}",
                (v - prev).abs()
            );
            prev = v;
            prev_inc = i;
        }
    }
}

#[test]
fn each_value_is_smooth_in_inc() {
    // Fixed phase, inc swept finely across where harmonic 2 starts to fade (9 kHz) and
    // where it is gone (10 kHz): first differences must follow the derivative bound, and
    // second differences must be tiny (the fade is C²; a hard cutoff would step by |c₂|).
    let step = 1e-7;
    for pos in [16, 23, 31, 79, 127] {
        let sp = spectrum(pos);
        for p in [0.1, 0.37, 0.5, 0.9] {
            for (lo, hi) in [(inc(8_950.0), inc(9_050.0)), (inc(9_950.0), inc(10_050.0))] {
                let (_, dp) = slope_bounds(sp, lo, hi);
                let mut i = lo;
                let mut prev = sp.eval(p, i);
                let mut prev_d: Option<f64> = None;
                while i < hi {
                    i += step;
                    let v = sp.eval(p, i);
                    let d = v - prev;
                    assert!(
                        d.abs() <= dp * step * 1.001 + 1e-13,
                        "position {pos} phase {p}"
                    );
                    if let Some(pd) = prev_d {
                        assert!((d - pd).abs() < 1e-8, "position {pos} phase {p}: kink");
                    }
                    prev_d = Some(d);
                    prev = v;
                }
            }
        }
    }
}

#[test]
fn morph_is_continuous() {
    // Fractional positions crossfade neighbours: continuous by construction, but check it
    // through the public path, including across family boundaries' interiors.
    for i in 0..1270 {
        let a = f64::from(i) / 10.0 + 0.05;
        let (x, y) = (
            band_limited_morph(a, 0.3, inc(220.0)),
            band_limited_morph(a + 1e-6, 0.3, inc(220.0)),
        );
        assert!((x - y).abs() < 1e-5, "position {a}");
    }
    // The spectra of the smooth families are continuous in morph, so their band-limited
    // values are too.
    for family in [Family::Harmonic, Family::Sync, Family::Fold] {
        for i in 0..20 {
            let m = f64::from(i) / 20.0;
            let a = Spectrum::new(Shape { family, morph: m });
            let b = Spectrum::new(Shape {
                family,
                morph: m + 1e-7,
            });
            for p in [0.05, 0.3, 0.77] {
                let d = (a.eval(p, inc(110.0)) - b.eval(p, inc(110.0))).abs();
                assert!(d < 1e-4, "{family:?} morph {m} phase {p}: {d}");
            }
        }
    }
    // Integer sync ratio: the series through r = k is continuous (removable singularity).
    let r = |r: f64| Shape {
        family: Family::Sync,
        morph: (r - 1.0) / (MAX_SYNC_RATIO - 1.0),
    };
    let (a, b) = (Spectrum::new(r(5.0)), Spectrum::new(r(5.0 + 1e-9)));
    for p in [0.1, 0.6, 0.99] {
        assert!((a.eval(p, inc(100.0)) - b.eval(p, inc(100.0))).abs() < 1e-6);
    }
}

#[test]
fn negative_and_zero_increments() {
    for pos in 0..128u8 {
        for hz in [0.5, 30.0, 440.0, 5000.0] {
            for p in [0.0, 0.2, 0.71] {
                let (a, b) = (
                    band_limited(pos, p, inc(hz)),
                    band_limited(pos, p, -inc(hz)),
                );
                assert_eq!(a.to_bits(), b.to_bits(), "position {pos} {hz} Hz phase {p}");
            }
        }
        let z = band_limited(pos, 0.3, 0.0);
        assert!(z.is_finite());
        assert!(
            (z - band_limited(pos, 0.3, 1e-12)).abs() < 1e-9,
            "position {pos}"
        );
    }
    // At inc = 0 the stored series is summed with only the max_harmonic fade.
    let sp = spectrum(16);
    assert!((sp.eval(0.3, 0.0) - direct(sp, 0.3, 0.0, &BandLimit::DEFAULT)).abs() < 1e-11);
}

#[test]
fn output_is_deterministic() {
    let run = || -> Vec<u64> {
        (0..4000u16)
            .map(|s| {
                let i = inc(55.0 * (1.0 + (f64::from(s) * 0.01).sin()));
                let pos = u8::try_from(s % 128).expect("below 128");
                band_limited(pos, (f64::from(s) * 0.0123).fract(), i).to_bits()
            })
            .collect()
    };
    let a = run();
    assert_eq!(a, run());
    let b = std::thread::spawn(run).join().expect("thread");
    assert_eq!(a, b);
}

#[test]
fn overshoot_is_bounded() {
    prepare();
    let mut worst = (0.0_f64, 0u8, 0.0);
    for pos in 0..128u8 {
        for j in 0..14 {
            let hz = 20.0 * 1000.0_f64.powf(f64::from(j) / 13.0);
            for i in 0..512 {
                let v = band_limited(pos, f64::from(i) / 512.0, inc(hz)).abs();
                if v > worst.0 {
                    worst = (v, pos, hz);
                }
            }
        }
    }
    eprintln!(
        "peak |value| {} (position {}, {} Hz)",
        worst.0, worst.1, worst.2
    );
    assert!(worst.0 <= 1.0 + OVERSHOOT, "{worst:?}");
}

#[test]
fn harmonic_family_normalisation_survives_band_limiting() {
    // Removing partials never raises the peak above the full-band normalisation.
    for pos in 32..64u8 {
        for hz in [700.0, 1500.0, 4000.0] {
            let peak = (0..2048)
                .map(|i| band_limited(pos, f64::from(i) / 2048.0, inc(hz)).abs())
                .fold(0.0, f64::max);
            assert!(peak <= 1.0 + 1e-12, "position {pos} at {hz} Hz: {peak}");
        }
    }
}
