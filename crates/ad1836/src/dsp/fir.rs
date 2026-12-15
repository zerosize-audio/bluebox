//! The converters' digital filters as polyphase FIRs between fs and L·fs.
//!
//! # Design
//!
//! Each filter is one odd-length, linear-phase lowpass at L·fs designed with the
//! Parks–McClellan exchange ([`super::remez`]) to the data sheet's Table 6 figures,
//! which are given at fs = 44.1 kHz and are used here as fractions of fs:
//!
//! | | passband | stopband | ripple | attenuation | group delay |
//! |---|---|---|---|---|---|
//! | DAC interpolation | 20 kHz = 0.4535·fs | 24 kHz = 0.5442·fs | ±0.01 dB | 70 dB | 446.35 µs = 19.684/fs |
//! | ADC decimation | 0.4535·fs | 0.5442·fs | ±0.0001 dB | 120 dB | 990.20 µs = 43.668/fs |
//!
//! The length is set by the group delay: a linear-phase filter of `N` taps at L·fs
//! delays by `(N − 1)/(2L)` input samples, so the starting point is
//! `N = 2·round(D·L) + 1` for the delay `D` above. The band weights are the ratio of
//! the passband to the stopband deviation (δp/δs), so the exchange spreads the slack
//! over both bands. For the ADC that length beats the specification by a wide margin
//! (≈137 dB, ±0.000013 dB). For the DAC it falls just short (69.3 dB / ±0.011 dB at
//! 8×), so the DAC filter is lengthened by the fewest taps that meet both figures:
//!
//! | L | DAC taps | DAC delay (1/fs) | ADC taps | ADC delay (1/fs) |
//! |---|---|---|---|---|
//! | 2 | 81 (79 + 2) | 20.000 | 175 | 43.500 |
//! | 4 | 161 (159 + 2) | 20.000 | 351 | 43.750 |
//! | 8 | 319 (315 + 4) | 19.875 | 699 | 43.625 |
//!
//! against 19.684 (DAC) and 43.668 (ADC) from Table 6, i.e. within +0.32 and ±0.17
//! input samples ([`FilterKind::group_delay`]).
//!
// ASSUMPTION(Table 6): the filter figures are given at 44.1 kHz only; they are used as
// fractions of fs at every rate, including the 96 kHz modes.

use std::sync::OnceLock;

use super::remez::{Band, remez};

/// Output (DAC) / input (ADC) rate as a multiple of the sample rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Oversampling {
    /// 2·fs.
    X2,
    /// 4·fs.
    X4,
    /// 8·fs.
    #[default]
    X8,
    /// 16·fs.
    X16,
}

impl Oversampling {
    /// The ratio L.
    #[must_use]
    pub const fn factor(self) -> usize {
        match self {
            Self::X2 => 2,
            Self::X4 => 4,
            Self::X8 => 8,
            Self::X16 => 16,
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::X2 => 0,
            Self::X4 => 1,
            Self::X8 => 2,
            Self::X16 => 3,
        }
    }
}

/// A converter filter specification from data sheet Table 6, normalised to fs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterSpec {
    /// Passband edge / fs.
    pub pass_edge: f64,
    /// Stopband edge / fs.
    pub stop_edge: f64,
    /// Passband ripple, ± dB.
    pub ripple_db: f64,
    /// Stopband attenuation, dB.
    pub atten_db: f64,
    /// Group delay in input samples.
    pub delay: f64,
}

impl FilterSpec {
    /// Peak passband deviation (linear) for the ripple.
    #[must_use]
    pub fn delta_pass(&self) -> f64 {
        10f64.powf(self.ripple_db / 20.0) - 1.0
    }

    /// Peak stopband amplitude (linear) for the attenuation.
    #[must_use]
    pub fn delta_stop(&self) -> f64 {
        10f64.powf(-self.atten_db / 20.0)
    }
}

/// Table 6 at 44.1 kHz.
const FS_REF: f64 = 44_100.0;

/// DAC interpolation filter (Table 6).
pub const DAC_SPEC: FilterSpec = FilterSpec {
    pass_edge: 20_000.0 / FS_REF,
    stop_edge: 24_000.0 / FS_REF,
    ripple_db: 0.01,
    atten_db: 70.0,
    delay: 446.35e-6 * FS_REF,
};

/// ADC decimation filter (Table 6).
pub const ADC_SPEC: FilterSpec = FilterSpec {
    pass_edge: 20_000.0 / FS_REF,
    stop_edge: 24_000.0 / FS_REF,
    ripple_db: 0.0001,
    atten_db: 120.0,
    delay: 990.20e-6 * FS_REF,
};

/// Which converter filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FilterKind {
    /// DAC interpolation filter.
    Dac,
    /// ADC decimation filter.
    Adc,
}

impl FilterKind {
    /// The data sheet specification.
    #[must_use]
    pub const fn spec(self) -> FilterSpec {
        match self {
            Self::Dac => DAC_SPEC,
            Self::Adc => ADC_SPEC,
        }
    }

    /// Number of taps at L·fs (see the module docs for the derivation).
    #[must_use]
    pub const fn taps(self, os: Oversampling) -> usize {
        match (self, os) {
            (Self::Dac, Oversampling::X2) => 81,
            (Self::Dac, Oversampling::X4) => 161,
            (Self::Dac, Oversampling::X8) => 319,
            (Self::Dac, Oversampling::X16) => 637,
            (Self::Adc, Oversampling::X2) => 175,
            (Self::Adc, Oversampling::X4) => 351,
            (Self::Adc, Oversampling::X8) => 699,
            (Self::Adc, Oversampling::X16) => 1399,
        }
    }

    /// Realised group delay in input samples.
    #[must_use]
    pub fn group_delay(self, os: Oversampling) -> f64 {
        (self.taps(os) - 1) as f64 / (2 * os.factor()) as f64
    }

    /// The impulse response at L·fs with unity passband gain (cached per process).
    ///
    /// # Panics
    /// If the exchange fails, which the unit tests rule out for every ratio.
    #[must_use]
    pub fn coefficients(self, os: Oversampling) -> &'static [f64] {
        static CACHE: [[OnceLock<Vec<f64>>; 4]; 2] = [
            [
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
            ],
            [
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
                OnceLock::new(),
            ],
        ];
        let k = match self {
            Self::Dac => 0,
            Self::Adc => 1,
        };
        CACHE[k][os.index()].get_or_init(|| {
            let s = self.spec();
            let l = os.factor() as f64;
            let bands = [
                Band {
                    lo: 0.0,
                    hi: s.pass_edge / l,
                    gain: 1.0,
                    weight: 1.0,
                },
                Band {
                    lo: s.stop_edge / l,
                    hi: 0.5,
                    gain: 0.0,
                    weight: s.delta_pass() / s.delta_stop(),
                },
            ];
            remez(self.taps(os), &bands).expect("invariant: converter filter design converges")
        })
    }
}

/// One channel of the DAC interpolator: fs in, L·fs out.
#[derive(Debug, Clone)]
pub struct Interpolator {
    /// `phases[p][k] = L·h[p + kL]`.
    phases: Vec<Vec<f64>>,
    hist: Vec<f64>,
}

/// 8-way unrolled dot product so the compiler pipelines parallel SIMD FMAs instead of a
/// single serial floating-point dependency chain.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = [0.0f64; 8];
    let ac = a.chunks_exact(8);
    let bc = b.chunks_exact(8);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        s[0] = x[0].mul_add(y[0], s[0]);
        s[1] = x[1].mul_add(y[1], s[1]);
        s[2] = x[2].mul_add(y[2], s[2]);
        s[3] = x[3].mul_add(y[3], s[3]);
        s[4] = x[4].mul_add(y[4], s[4]);
        s[5] = x[5].mul_add(y[5], s[5]);
        s[6] = x[6].mul_add(y[6], s[6]);
        s[7] = x[7].mul_add(y[7], s[7]);
    }
    let mut tail = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (&x, &y) in ar.iter().zip(br) {
        tail = x.mul_add(y, tail);
    }
    tail
}

/// 8-way unrolled symmetric linear-phase dot product for odd-length symmetric FIR `h`
/// (`h[i] == h[n - 1 - i]`), halving multiplies and pipelining SIMD FMAs.
#[inline]
fn dot_sym(h: &[f64], w: &[f64]) -> f64 {
    debug_assert_eq!(h.len(), w.len());
    let n = h.len();
    let half = n / 2;
    let mut s = [0.0f64; 8];
    let mut i = 0;
    while i + 8 <= half {
        let j = n - 1 - i;
        s[0] = h[i].mul_add(w[i] + w[j], s[0]);
        s[1] = h[i + 1].mul_add(w[i + 1] + w[j - 1], s[1]);
        s[2] = h[i + 2].mul_add(w[i + 2] + w[j - 2], s[2]);
        s[3] = h[i + 3].mul_add(w[i + 3] + w[j - 3], s[3]);
        s[4] = h[i + 4].mul_add(w[i + 4] + w[j - 4], s[4]);
        s[5] = h[i + 5].mul_add(w[i + 5] + w[j - 5], s[5]);
        s[6] = h[i + 6].mul_add(w[i + 6] + w[j - 6], s[6]);
        s[7] = h[i + 7].mul_add(w[i + 7] + w[j - 7], s[7]);
        i += 8;
    }
    let mut tail = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    while i < half {
        tail = h[i].mul_add(w[i] + w[n - 1 - i], tail);
        i += 1;
    }
    if n & 1 == 1 {
        tail = h[half].mul_add(w[half], tail);
    }
    tail
}

impl Interpolator {
    /// An interpolator with the DAC filter for `os`, history cleared.
    #[must_use]
    pub fn new(os: Oversampling) -> Self {
        Self::from_taps(FilterKind::Dac.coefficients(os), os.factor())
    }

    /// An interpolator by `l` with the given prototype at L·fs.
    #[must_use]
    pub fn from_taps(h: &[f64], l: usize) -> Self {
        let k = h.len().div_ceil(l);
        let phases = (0..l)
            .map(|p| {
                (0..k)
                    .map(|j| h.get(p + j * l).map_or(0.0, |c| c * l as f64))
                    .collect()
            })
            .collect();
        Self {
            phases,
            hist: vec![0.0; k],
        }
    }

    /// The ratio L.
    #[must_use]
    pub fn factor(&self) -> usize {
        self.phases.len()
    }

    /// Pushes one input sample and writes the L output samples (exact summation order).
    pub fn push(&mut self, x: f64, out: &mut [f64]) {
        self.hist.rotate_right(1);
        self.hist[0] = x;
        for (o, ph) in out.iter_mut().zip(&self.phases) {
            *o = ph.iter().zip(&self.hist).map(|(c, v)| c * v).sum();
        }
    }

    /// Fast SIMD-pipelined variant of [`Self::push`] (equivalent within ~1e-15).
    pub fn push_fast(&mut self, x: f64, out: &mut [f64]) {
        self.hist.rotate_right(1);
        self.hist[0] = x;
        for (o, ph) in out.iter_mut().zip(&self.phases) {
            *o = dot(ph, &self.hist);
        }
    }
}

/// One channel of the ADC decimator: L·fs in, fs out.
#[derive(Debug, Clone)]
pub struct Decimator {
    h: &'static [f64],
    /// Twice the filter length so the window is always contiguous.
    buf: Vec<f64>,
    pos: usize,
    l: usize,
    phase: usize,
}

impl Decimator {
    /// A decimator with the ADC filter for `os`, history cleared.
    #[must_use]
    pub fn new(os: Oversampling) -> Self {
        let h = FilterKind::Adc.coefficients(os);
        Self {
            h,
            buf: vec![0.0; 2 * h.len()],
            pos: 0,
            l: os.factor(),
            phase: 0,
        }
    }

    /// Pushes one input sample at L·fs; every L-th call returns an output sample.
    pub fn push(&mut self, x: f64) -> Option<f64> {
        let n = self.h.len();
        self.buf[self.pos] = x;
        self.buf[self.pos + n] = x;
        self.pos = (self.pos + 1) % n;
        self.phase += 1;
        if self.phase < self.l {
            return None;
        }
        self.phase = 0;
        // The window holds the last N inputs oldest-first; h is symmetric.
        let w = &self.buf[self.pos..self.pos + n];
        Some(self.h.iter().zip(w).map(|(c, v)| c * v).sum())
    }

    /// Fast symmetric SIMD-pipelined variant of [`Self::push`] (equivalent within ~1e-15).
    pub fn push_fast(&mut self, x: f64) -> Option<f64> {
        let n = self.h.len();
        self.buf[self.pos] = x;
        self.buf[self.pos + n] = x;
        self.pos += 1;
        if self.pos == n {
            self.pos = 0;
        }
        self.phase += 1;
        if self.phase < self.l {
            return None;
        }
        self.phase = 0;
        let w = &self.buf[self.pos..self.pos + n];
        Some(dot_sym(self.h, w))
    }
}
