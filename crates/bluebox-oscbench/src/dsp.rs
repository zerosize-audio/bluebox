//! Small DSP building blocks: Bessel I₀, Kaiser and Blackman windows, a radix-2 FFT and a
//! Kaiser-windowed-sinc design.

use std::f64::consts::PI;

/// Modified Bessel function of the first kind, order 0 (power series).
#[must_use]
pub fn bessel_i0(x: f64) -> f64 {
    let (mut s, mut t) = (1.0, 1.0);
    let y = x * x / 4.0;
    for k in 1..500 {
        let k = f64::from(k);
        t *= y / (k * k);
        s += t;
        if t < s * 1e-18 {
            break;
        }
    }
    s
}

/// Kaiser window value at `r ∈ [−1, 1]` (normalised position) for shape `beta`.
#[must_use]
pub fn kaiser_at(r: f64, beta: f64) -> f64 {
    bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
}

/// Kaiser window of length `n`.
#[must_use]
pub fn kaiser(n: usize, beta: f64) -> Vec<f64> {
    let d = bessel_i0(beta);
    (0..n)
        .map(|i| {
            let r = 2.0 * i as f64 / (n - 1) as f64 - 1.0;
            bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / d
        })
        .collect()
}

/// Blackman window value at `r ∈ [−1, 1]`.
#[must_use]
pub fn blackman_at(r: f64) -> f64 {
    let u = PI * (r + 1.0); // 0 … 2π
    0.08f64.mul_add((2.0 * u).cos(), 0.42 - 0.5 * u.cos())
}

/// Normalised sinc, `sin(πx)/(πx)`.
#[must_use]
pub fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// In-place radix-2 complex FFT of power-of-two length; `inverse` uses `e^{+i}` and
/// scales by `1/n`.
///
/// # Panics
///
/// If the length is not a power of two or `re` and `im` differ in length.
pub fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    assert!(n.is_power_of_two() && im.len() == n, "FFT length");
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
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f64;
        let half = len / 2;
        // Twiddles of this stage, computed directly (no recurrence drift).
        let tw: Vec<(f64, f64)> = (0..half).map(|k| (ang * k as f64).sin_cos()).collect();
        for start in (0..n).step_by(len) {
            for (k, &(s, c)) in tw.iter().enumerate() {
                let (a, b) = (start + k, start + k + half);
                let tr = re[b] * c - im[b] * s;
                let ti = re[b].mul_add(s, im[b] * c);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
    if inverse {
        let s = 1.0 / n as f64;
        for v in re.iter_mut().chain(im.iter_mut()) {
            *v *= s;
        }
    }
}

/// Kaiser-windowed-sinc low-pass at `fs`: pass `fp`, stop `fst`, attenuation `a` dB
/// (Kaiser's design formulas), odd length, unity DC gain.
#[must_use]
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
        .map(|i| 2.0 * fc * sinc(2.0 * fc * (i as f64 - m)) * w[i])
        .collect();
    let g: f64 = h.iter().sum();
    for v in &mut h {
        *v /= g;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_round_trip_and_tone() {
        let n = 64;
        let mut re: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 5.0 * i as f64 / 64.0).cos())
            .collect();
        let mut im = vec![0.0; n];
        let orig = re.clone();
        fft(&mut re, &mut im, false);
        assert!((re[5] - 32.0).abs() < 1e-9 && (re[59] - 32.0).abs() < 1e-9);
        fft(&mut re, &mut im, true);
        for (a, b) in re.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
