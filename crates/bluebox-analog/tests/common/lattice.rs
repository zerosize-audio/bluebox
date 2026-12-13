//! Spectral measurement for the TZFM tests: the lattice method of the alias audit
//! (windowed power spectrum of the decimated signal; every wanted component lies on a
//! multiple of the lattice spacing, the rest is alias), a high-quality Kaiser decimator
//! and Bessel functions of the first kind.
#![allow(
    dead_code,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use std::f64::consts::PI;

/// Modified Bessel function I₀ (power series).
pub fn bessel_i0(x: f64) -> f64 {
    let (mut s, mut t) = (1.0, 1.0);
    let y = x * x / 4.0;
    for k in 1..500 {
        t *= y / (k as f64 * k as f64);
        s += t;
        if t < s * 1e-18 {
            break;
        }
    }
    s
}

/// Kaiser window of length `n`.
pub fn kaiser(n: usize, beta: f64) -> Vec<f64> {
    let d = bessel_i0(beta);
    (0..n)
        .map(|i| {
            let r = 2.0 * i as f64 / (n - 1) as f64 - 1.0;
            bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / d
        })
        .collect()
}

/// In-place radix-2 complex FFT (`re`, `im` of power-of-two length).
pub fn fft(re: &mut [f64], im: &mut [f64]) {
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
        let ang = -2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// Kaiser β of the analysis window (side lobes ≈ −200 dB, main lobe ≈ ±7.7 bins).
pub const BETA: f64 = 24.0;
/// Half width of a line's main lobe, bins.
pub const HALF_LOBE: usize = 10;

/// One-sided power per bin of the mean-removed signal (a sine of amplitude A sums to
/// A²/2 over its lobe).
pub fn power_spectrum(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let w = kaiser(n, BETA);
    let mean = x.iter().sum::<f64>() / n as f64;
    let mut re: Vec<f64> = x.iter().zip(&w).map(|(v, w)| (v - mean) * w).collect();
    let mut im = vec![0.0; n];
    fft(&mut re, &mut im);
    let sw2: f64 = w.iter().map(|v| v * v).sum();
    (0..=n / 2)
        .map(|k| {
            let s = if k == 0 || k == n / 2 { 1.0 } else { 2.0 };
            s * (re[k] * re[k] + im[k] * im[k]) / (n as f64 * sw2)
        })
        .collect()
}

/// Power on and off the lattice.
#[derive(Debug, Clone, Copy, Default)]
pub struct Split {
    /// On the lattice (wanted), in band.
    pub wanted: f64,
    /// Off the lattice (alias and numerical floor), in band.
    pub alias: f64,
    /// Strongest single off-lattice line (summed over its lobe).
    pub worst: f64,
}

impl Split {
    /// Alias power re wanted, dB.
    pub fn alias_dbc(&self) -> f64 {
        10.0 * (self.alias / self.wanted).max(1e-300).log10()
    }
    /// Worst alias line re wanted, dB.
    pub fn worst_dbc(&self) -> f64 {
        10.0 * (self.worst / self.wanted).max(1e-300).log10()
    }
}

/// Classifies bins in `[lo, hi]` Hz: wanted within `HALF_LOBE` bins of a multiple of
/// `spacing`.
pub fn split(p: &[f64], fs: f64, spacing: f64, lo: f64, hi: f64) -> Split {
    let n = (p.len() - 1) * 2;
    let bin = fs / n as f64;
    let hw = HALF_LOBE as f64 * bin;
    let k0 = (lo / bin).ceil().max(1.0) as usize;
    let k1 = ((hi / bin).floor() as usize).min(p.len() - 1);
    let on = |k: usize| {
        let r = k as f64 * bin / spacing;
        (r - r.round()).abs() * spacing <= hw
    };
    let mut s = Split::default();
    for k in k0..=k1 {
        if on(k) {
            s.wanted += p[k];
        } else {
            s.alias += p[k];
        }
    }
    for k in k0..=k1 {
        if on(k) || (k > 0 && p[k] < p[k - 1]) || (k + 1 < p.len() && p[k] < p[k + 1]) {
            continue;
        }
        let a = k.saturating_sub(HALF_LOBE).max(k0);
        let b = (k + HALF_LOBE).min(k1);
        let sum: f64 = (a..=b).filter(|&j| !on(j)).map(|j| p[j]).sum();
        s.worst = s.worst.max(sum);
    }
    s
}

/// Kaiser-windowed-sinc low-pass at `fs`: pass `fp`, stop `fst`, attenuation `a` dB.
pub fn kaiser_lowpass(fs: f64, fp: f64, fst: f64, a: f64) -> Vec<f64> {
    let dw = 2.0 * PI * (fst - fp) / fs;
    let mut n = ((a - 8.0) / (2.285 * dw)).ceil() as usize + 1;
    if n.is_multiple_of(2) {
        n += 1;
    }
    let beta = 0.1102 * (a - 8.7);
    let w = kaiser(n, beta);
    let fc = 0.5 * (fp + fst) / fs;
    let m = (n - 1) as f64 / 2.0;
    let mut h: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 - m;
            let s = if t == 0.0 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * t).sin() / (PI * t)
            };
            s * w[i]
        })
        .collect();
    let g: f64 = h.iter().sum();
    for v in &mut h {
        *v /= g;
    }
    h
}

/// Decimates by `r` with the linear-phase FIR `h` (delay removed).
pub fn fir_decimate(x: &[f64], h: &[f64], r: usize) -> Vec<f64> {
    let d = (h.len() - 1) / 2;
    (0..x.len() / r)
        .map(|j| {
            let c = j * r + d;
            h.iter()
                .enumerate()
                .filter_map(|(k, hk)| c.checked_sub(k).and_then(|i| x.get(i)).map(|v| hk * v))
                .sum()
        })
        .collect()
}

/// The audit's high-quality decimator to 48 kHz: pass 20 kHz, stop 24 kHz, 160 dB.
pub fn hq_filter(r: usize) -> Vec<f64> {
    kaiser_lowpass(48_000.0 * r as f64, 20_000.0, 24_000.0, 160.0)
}

/// Picks a carrier near `target` such that the folds of `r`·48 kHz and 48 kHz
/// (harmonics 1–5) land at least 18 % of a lattice spacing (`fc/q`) away from lattice
/// lines (the audit's choice).
pub fn pick_fc(target: f64, q: f64, r: usize) -> f64 {
    let mut best = target;
    let mut best_score = -1.0;
    for i in 0..4000 {
        let fc = 0.0137f64.mul_add(f64::from(i), target);
        let s = fc / q;
        let mut score = 1.0f64;
        for base in [48_000.0 * r as f64, 48_000.0] {
            for j in 1..=5 {
                let fr = (f64::from(j) * base / s).fract();
                score = score.min(fr.min(1.0 - fr));
            }
        }
        if score > best_score {
            best_score = score;
            best = fc;
        }
        if score > 0.18 {
            break;
        }
    }
    best
}

/// Bessel functions of the first kind `J₀(x) … J_n(x)` (Miller's backward recurrence,
/// normalised by `J₀ + 2ΣJ₂ₖ = 1`).
pub fn bessel_j(n: usize, x: f64) -> Vec<f64> {
    if x == 0.0 {
        let mut v = vec![0.0; n + 1];
        v[0] = 1.0;
        return v;
    }
    let start = 2 * ((n.max(x as usize) + 20 + (40.0 * x).sqrt() as usize) / 2);
    let mut j = vec![0.0; start + 2];
    j[start + 1] = 0.0;
    j[start] = 1e-300;
    for k in (1..=start).rev() {
        j[k - 1] = 2.0 * k as f64 / x * j[k] - j[k + 1];
        if j[k - 1].abs() > 1e250 {
            for v in &mut j[k - 1..] {
                *v *= 1e-250;
            }
        }
    }
    let norm = j[0] + 2.0 * j.iter().skip(2).step_by(2).sum::<f64>();
    j.truncate(n + 1);
    for v in &mut j {
        *v /= norm;
    }
    j
}
