//! Correction kernels of the BLEP family: the band-limited step minus the ideal step
//! (`r0`, the BLEP residual) and its integral, the band-limited ramp minus the ideal ramp
//! (`r1`, the BLAMP residual), as functions of the distance `x = m − t_e` (samples) from
//! the discontinuity at `t_e` to the output sample `m`.

use crate::dsp::{blackman_at, fft, sinc};
use crate::engine::Event;

/// A BLEP/BLAMP correction kernel.
pub trait Kernel: Sync {
    /// Samples before the event that the correction reaches.
    fn before(&self) -> f64;
    /// Samples after the event that the correction reaches.
    fn after(&self) -> f64;
    /// Step residual at distance `x`.
    fn r0(&self, x: f64) -> f64;
    /// Ramp residual at distance `x` (per unit slope jump, value per sample), up to
    /// [`Kernel::after`].
    fn r1(&self, x: f64) -> f64;
    /// Constant value of the ramp residual beyond [`Kernel::after`] (0 for a kernel
    /// centred on the event; the negative delay of a minimum-phase one).
    fn r1_tail(&self) -> f64 {
        0.0
    }
}

/// Adds every event's correction to the trivial samples `y` (offline, so a kernel's
/// look-ahead is free; a real-time version delays the output by [`Kernel::before`]).
pub fn apply<K: Kernel + ?Sized>(y: &mut [f64], events: &[Event], k: &K) {
    if y.is_empty() {
        return;
    }
    let last = (y.len() - 1) as f64;
    let tail = k.r1_tail();
    // Running sum of the ramp residuals' constant tails (a real-time version keeps one
    // accumulator).
    let mut tails = vec![0.0; if tail == 0.0 { 0 } else { y.len() + 1 }];
    for e in events {
        let lo = (e.t - k.before()).ceil().max(0.0) as usize;
        let hi = (e.t + k.after()).floor().min(last);
        if hi < 0.0 {
            continue;
        }
        for (m, v) in y.iter_mut().enumerate().take(hi as usize + 1).skip(lo) {
            let x = m as f64 - e.t;
            *v += e.dv.mul_add(k.r0(x), e.ds * k.r1(x));
        }
        if !tails.is_empty() && e.ds != 0.0 {
            tails[hi as usize + 1] += e.ds * tail;
        }
    }
    let mut acc = 0.0;
    for (v, t) in y.iter_mut().zip(&tails) {
        acc += t;
        *v += acc;
    }
}

/// Polynomial BLEP/BLAMP from the integrated centred B-spline of order `N` (degree
/// `N − 1`, support `N` samples).
///
/// * Order 2 (the triangle kernel) is the classic 2-point polyBLEP of Välimäki &
///   Huovilainen ("Antialiasing oscillators in subtractive synthesis", IEEE Signal
///   Processing Magazine 24(2), 2007); its integral is the 2-point polyBLAMP of Esqueda,
///   Välimäki & Bilbao ("Rounding corners with BLAMP", DAFx-16; IEEE TSP 64(20), 2016).
/// * Order 4 (cubic B-spline) is the 4-point B-spline polyBLEP of Välimäki, Pekonen & Nam
///   ("Perceptually informed synthesis of bandlimited classical waveforms using
///   integrated polynomial interpolation", JASA 131(1):974–986, 2012), with the matching
///   integrated (4-point) polyBLAMP.
///
/// Closed forms by truncated powers: `S_N(x) = 1/N! Σₖ (−1)ᵏ C(N,k) (x + N/2 − k)₊ᴺ`, the
/// ramp likewise with power `N+1` over `(N+1)!`.
#[derive(Debug, Clone)]
pub struct BSpline {
    order: i32,
    /// `(−1)ᵏ C(N,k)`.
    coef: Vec<f64>,
    fact_n: f64,
    fact_n1: f64,
}

impl BSpline {
    /// The kernel of B-spline order `order` (≥ 1).
    #[must_use]
    pub fn new(order: i32) -> Self {
        let n = order;
        let mut coef = Vec::new();
        let mut c = 1.0;
        for k in 0..=n {
            coef.push(if k % 2 == 0 { c } else { -c });
            c = c * f64::from(n - k) / f64::from(k + 1);
        }
        let fact_n: f64 = (1..=n).map(f64::from).product();
        Self {
            order,
            coef,
            fact_n,
            fact_n1: fact_n * f64::from(n + 1),
        }
    }

    fn sum(&self, x: f64, pow: i32) -> f64 {
        let h = f64::from(self.order) / 2.0;
        self.coef
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let u = x + h - k as f64;
                if u > 0.0 { c * u.powi(pow) } else { 0.0 }
            })
            .sum()
    }

    /// The band-limited step `S_N(x)`.
    #[must_use]
    pub fn step(&self, x: f64) -> f64 {
        let h = f64::from(self.order) / 2.0;
        if x <= -h {
            0.0
        } else if x >= h {
            1.0
        } else {
            self.sum(x, self.order) / self.fact_n
        }
    }
}

impl Kernel for BSpline {
    fn before(&self) -> f64 {
        f64::from(self.order) / 2.0
    }
    fn after(&self) -> f64 {
        f64::from(self.order) / 2.0
    }
    fn r0(&self, x: f64) -> f64 {
        let h = f64::from(self.order) / 2.0;
        if x <= -h || x >= h {
            return 0.0;
        }
        let s = self.sum(x, self.order) / self.fact_n;
        if x >= 0.0 { s - 1.0 } else { s }
    }
    fn r1(&self, x: f64) -> f64 {
        let h = f64::from(self.order) / 2.0;
        if x <= -h || x >= h {
            return 0.0;
        }
        self.sum(x, self.order + 1) / self.fact_n1 - x.max(0.0)
    }
}

/// Minimum-phase BLEP (Brandt, "Hard sync without aliasing", ICMC 2001), table-based:
///
/// 1. a Blackman-windowed sinc with [`MinBlep::ZEROS`] zero crossings per side, cut-off at
///    Nyquist, sampled [`MinBlep::OVERSAMPLING`] times per sample (Brandt's parameters);
/// 2. made minimum-phase by folding its real cepstrum (FFT of 2¹⁵ points; the log
///    magnitude is floored at −200 dB re its peak);
/// 3. integrated (running sum, normalised to end at 1): the minBLEP table, looked up with
///    linear interpolation; the residual is `table(x) − 1` for `0 ≤ x < 2·ZEROS`.
///
/// The minBLAMP is the running integral of that residual. A minimum-phase step lags the
/// ideal one by its centroid `d` (≈ 2.6 samples), so that integral tends to `−d`, not 0:
/// the band-limited corner lags like the band-limited step does, and the constant `−d`
/// per unit slope jump persists after the table ([`Kernel::r1_tail`]). Every discontinuity
/// is thus delayed by `d` while the smooth parts of the trivial waveform are not — a pure
/// delay for a constant slope, a waveform error when the slope varies (FM).
#[derive(Debug, Clone)]
pub struct MinBlep {
    step: Vec<f64>,
    ramp: Vec<f64>,
}

impl MinBlep {
    /// Zero crossings of the windowed sinc per side.
    pub const ZEROS: usize = 16;
    /// Table points per sample.
    pub const OVERSAMPLING: usize = 64;

    /// Builds the tables.
    #[must_use]
    pub fn new() -> Self {
        let (nz, om) = (Self::ZEROS, Self::OVERSAMPLING);
        let len = 2 * nz * om + 1;
        let nfft = 1 << 15;
        let c = (nz * om) as f64;
        let mut re = vec![0.0; nfft];
        let mut im = vec![0.0; nfft];
        for (i, v) in re.iter_mut().take(len).enumerate() {
            let k = i as f64 - c;
            *v = sinc(k / om as f64) * blackman_at(k / c);
        }
        // Real cepstrum of the magnitude.
        fft(&mut re, &mut im, false);
        let peak = re
            .iter()
            .zip(&im)
            .map(|(a, b)| a.hypot(*b))
            .fold(0.0f64, f64::max);
        for i in 0..nfft {
            re[i] = re[i].hypot(im[i]).max(peak * 1e-10).ln();
            im[i] = 0.0;
        }
        fft(&mut re, &mut im, true);
        // Fold to the causal (minimum-phase) cepstrum.
        for v in &mut re[1..nfft / 2] {
            *v *= 2.0;
        }
        re[nfft / 2 + 1..].fill(0.0);
        im.fill(0.0);
        fft(&mut re, &mut im, false);
        for i in 0..nfft {
            let (s, co) = im[i].sin_cos();
            let e = re[i].exp();
            re[i] = e * co;
            im[i] = e * s;
        }
        fft(&mut re, &mut im, true);
        let mut step = Vec::with_capacity(len);
        let mut acc = 0.0;
        for v in re.iter().take(len) {
            acc += v;
            step.push(acc);
        }
        let total = acc;
        for v in &mut step {
            *v /= total;
        }
        // minBLAMP: running integral of the residual (trapezoid).
        let h = 1.0 / om as f64;
        let mut ramp = vec![0.0; len];
        for i in 1..len {
            ramp[i] = ramp[i - 1] + 0.5 * h * ((step[i - 1] - 1.0) + (step[i] - 1.0));
        }
        Self { step, ramp }
    }

    fn lookup(table: &[f64], x: f64) -> f64 {
        let u = x * Self::OVERSAMPLING as f64;
        let i = u.floor() as usize;
        let f = u - i as f64;
        if i + 1 >= table.len() {
            return table[table.len() - 1];
        }
        f.mul_add(table[i + 1] - table[i], table[i])
    }

    /// Group delay (centroid) of the minimum-phase step, samples.
    #[must_use]
    pub fn delay(&self) -> f64 {
        let h = 1.0 / Self::OVERSAMPLING as f64;
        self.step.iter().map(|s| (1.0 - s) * h).sum()
    }
}

impl Default for MinBlep {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernel for MinBlep {
    fn before(&self) -> f64 {
        0.0
    }
    fn after(&self) -> f64 {
        (2 * Self::ZEROS) as f64
    }
    fn r0(&self, x: f64) -> f64 {
        if !(0.0..self.after()).contains(&x) {
            return 0.0;
        }
        Self::lookup(&self.step, x) - 1.0
    }
    fn r1(&self, x: f64) -> f64 {
        if x < 0.0 {
            return 0.0;
        }
        Self::lookup(&self.ramp, x)
    }
    fn r1_tail(&self) -> f64 {
        self.ramp[self.ramp.len() - 1]
    }
}

/// Windowed-sinc band-limited impulse of BLIT-SWS (Stilson & Smith, "Alias-free digital
/// synthesis of classic analog waveforms", ICMC 1996): Blackman-windowed sinc with
/// [`Blit::ZEROS`] zero crossings per side, cut-off at Nyquist, tabulated
/// [`Blit::OVERSAMPLING`] times per sample with linear interpolation.
#[derive(Debug, Clone)]
pub struct Blit {
    table: Vec<f64>,
}

impl Blit {
    /// Zero crossings per side.
    pub const ZEROS: usize = 16;
    /// Table points per sample.
    pub const OVERSAMPLING: usize = 512;

    /// Builds the table (one side, `x ≥ 0`).
    #[must_use]
    pub fn new() -> Self {
        let n = Self::ZEROS * Self::OVERSAMPLING + 1;
        let table = (0..n)
            .map(|i| {
                let x = i as f64 / Self::OVERSAMPLING as f64;
                sinc(x) * blackman_at(x / Self::ZEROS as f64)
            })
            .collect();
        Self { table }
    }

    /// Impulse value at distance `x`, samples.
    #[must_use]
    pub fn at(&self, x: f64) -> f64 {
        let u = x.abs() * Self::OVERSAMPLING as f64;
        let i = u.floor() as usize;
        if i + 1 >= self.table.len() {
            return 0.0;
        }
        let f = u - i as f64;
        f.mul_add(self.table[i + 1] - self.table[i], self.table[i])
    }
}

impl Default for Blit {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bspline_step_and_ramp_are_consistent() {
        for order in [2, 4] {
            let k = BSpline::new(order);
            let h = f64::from(order) / 2.0;
            assert!(k.step(-h).abs() < 1e-15 && (k.step(h) - 1.0).abs() < 1e-15);
            assert!((k.step(0.0) - 0.5).abs() < 1e-12);
            // r0 continuous at the support edges, r1 vanishes there (symmetric kernel).
            assert!(k.r0(h - 1e-9).abs() < 1e-6 && k.r1(h - 1e-9).abs() < 1e-6);
            assert!(k.r1(-h + 1e-9).abs() < 1e-6);
            // r1' = r0 (finite difference).
            for x in [-0.7, -0.2, 0.3, 0.9] {
                let d = (k.r1(x + 1e-6) - k.r1(x - 1e-6)) / 2e-6;
                assert!((d - k.r0(x)).abs() < 1e-6, "order {order} x {x}");
            }
        }
        // Order 2 is the textbook polyBLEP: residual t²/2 + t + ½ before the step.
        let k = BSpline::new(2);
        let t: f64 = -0.3;
        assert!((k.r0(t) - (t * t / 2.0 + t + 0.5)).abs() < 1e-15);
    }

    #[test]
    fn minblep_is_a_minimum_phase_step() {
        let k = MinBlep::new();
        assert!(k.r0(-0.1).abs() <= 0.0);
        assert!((k.r0(0.0) + 1.0).abs() < 0.05);
        assert!(k.r0(31.99).abs() < 1e-3);
        // The transition is over within a few samples (centroid ≈ 2.6 samples).
        assert!(k.r0(1.0) < -0.99 && k.r0(6.0).abs() < 0.05 && k.r0(8.0).abs() < 0.05);
        let d = k.delay();
        assert!(d > 0.5 && d < 4.0, "delay {d}");
        // The ramp residual ends at minus the step's delay.
        assert!((k.r1_tail() + d).abs() < 0.02, "{} {d}", k.r1_tail());
    }
}
