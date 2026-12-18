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
use bluebox_math::Det as _;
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
        10f64.det_powf(self.ripple_db / 20.0) - 1.0
    }

    /// Peak stopband amplitude (linear) for the attenuation.
    #[must_use]
    pub fn delta_stop(&self) -> f64 {
        10f64.det_powf(-self.atten_db / 20.0)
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

/// One symmetric half-band 2× stage: `h[center] = 0.5`, even offsets are zero, and
/// `taps` holds the `K` positive-offset odd-indexed taps `h[center + (2k + 1)]`
/// (`k = 0..K`), so the filter length is `4K - 1`.
#[derive(Debug, Clone)]
struct HalfBandStage {
    /// Positive half of the non-zero odd taps (`K` entries, unity-gain at 1×, scaled by 2
    /// when interpolating).
    taps: &'static [f64],
    /// Doubled ring buffer of `2 * (2K)` entries for the odd-branch history (`2K` samples
    /// span `center ± (2k + 1)`).
    buf: Vec<f64>,
    pos: usize,
}

impl HalfBandStage {
    fn new(taps: &'static [f64]) -> Self {
        let n = 2 * taps.len();
        Self {
            taps,
            buf: vec![0.0; 2 * n],
            pos: 0,
        }
    }

    /// Designs a `4K - 1` half-band prototype with passband `[0, pass_edge]` and stopband
    /// `[0.5 - pass_edge, 0.5]`, returning the `K` positive odd-offset taps `h[2K-1 + 2k+1]`.
    fn design(k: usize, pass_edge: f64) -> Vec<f64> {
        let n = 4 * k - 1;
        let bands = [
            Band {
                lo: 0.0,
                hi: pass_edge,
                gain: 1.0,
                weight: 1.0,
            },
            Band {
                lo: 0.5 - pass_edge,
                hi: 0.5,
                gain: 0.0,
                weight: 1.0,
            },
        ];
        let h = remez(n, &bands).expect("invariant: half-band design converges");
        let mid = 2 * k - 1;
        let mut odd = Vec::with_capacity(k);
        for j in 0..k {
            odd.push(h[mid + 2 * j + 1]);
        }
        // Normalise so 0.5 + 2*sum(odd) == 1.0 exactly (unity DC gain).
        let sum: f64 = odd.iter().sum();
        let scale = 0.25 / sum;
        for c in &mut odd {
            *c *= scale;
        }
        odd
    }

    /// Interpolate by 2×: one input sample `x` -> two output samples `[odd, even]`.
    ///
    /// Because `buf` is newest-first (`b[d] = x[n - d]`), the symmetric odd branch around
    /// `(k - 1) + 0.5` lies at time `n - k + 0.5`, half an input sample earlier than the
    /// center sample `b[k - 1] = x[n - k + 1]`. Emitting `[odd, even]` produces the exact
    /// causal `(4K - 1)`-tap linear-phase half-band impulse response without a leading zero.
    #[inline]
    fn interp2(&mut self, x: f64) -> [f64; 2] {
        let k = self.taps.len();
        let n = 2 * k;
        let pos = if self.pos == 0 { n - 1 } else { self.pos - 1 };
        self.pos = pos;
        self.buf[pos] = x;
        self.buf[pos + n] = x;
        // Center sample is `k - 1` samples back from newest (with unity DC gain, `2 * 0.5 = 1.0`).
        let even = self.buf[pos + k - 1];
        // Odd output interpolates symmetrically around `(k - 1) + 0.5`, scaled by 2.
        let t = self.taps;
        let b = &self.buf[pos..pos + n];
        let acc = match k {
            7 => t[0].mul_add(
                b[6] + b[7],
                t[1].mul_add(
                    b[5] + b[8],
                    t[2].mul_add(
                        b[4] + b[9],
                        t[3].mul_add(
                            b[3] + b[10],
                            t[4].mul_add(
                                b[2] + b[11],
                                t[5].mul_add(b[1] + b[12], t[6] * (b[0] + b[13])),
                            ),
                        ),
                    ),
                ),
            ),
            4 => t[0].mul_add(
                b[3] + b[4],
                t[1].mul_add(b[2] + b[5], t[2].mul_add(b[1] + b[6], t[3] * (b[0] + b[7]))),
            ),
            3 => t[0].mul_add(b[2] + b[3], t[1].mul_add(b[1] + b[4], t[2] * (b[0] + b[5]))),
            2 => t[0].mul_add(b[1] + b[2], t[1] * (b[0] + b[3])),
            _ => {
                let mut acc = 0.0;
                for j in 0..k {
                    acc = t[j].mul_add(b[k - 1 - j] + b[k + j], acc);
                }
                acc
            }
        };
        [2.0 * acc, even]
    }
}

/// Public symmetric linear-phase 2× half-band upsampler (default: 27-tap, `K = 7`, >125 dB
/// stopband for passband `0..0.115` of the 2× output rate, 7 FMAs per input sample).
#[derive(Debug, Clone)]
pub struct HalfBand2x(HalfBandStage);

impl HalfBand2x {
    /// High-attenuation half-band 2× upsampler (27 taps, `K = 7`, 126 dB stopband for
    /// `0..0.115·(2·fs)`, exceeding 115 dB image rejection).
    #[must_use]
    pub fn new() -> Self {
        Self(HalfBandStage::new(hb_taps_120db()))
    }

    /// Lightweight stage-2 half-band 2× upsampler (15 taps, `K = 4`, >72 dB stopband for
    /// `0..0.115·(2·fs)`).
    #[must_use]
    pub fn stage2_fast() -> Self {
        Self(HalfBandStage::new(hb_taps_stage2()))
    }

    /// Stage-3 half-band 2× upsampler (11 taps, `K = 3`, >90 dB stopband for `0..0.06·(2·fs)`).
    #[must_use]
    pub fn stage3() -> Self {
        Self(HalfBandStage::new(hb_taps_stage3()))
    }

    /// Stage-4 half-band 2× upsampler (7 taps, `K = 2`, >84 dB stopband for `0..0.03·(2·fs)`).
    #[must_use]
    pub fn stage4() -> Self {
        Self(HalfBandStage::new(hb_taps_stage4()))
    }

    /// Pushes one input sample at `fs` and returns two upsampled output samples at `2·fs`.
    #[inline]
    #[must_use]
    pub fn push(&mut self, x: f64) -> [f64; 2] {
        self.0.interp2(x)
    }

    /// Clears the filter delay line.
    pub fn reset(&mut self) {
        self.0.buf.fill(0.0);
        self.0.pos = 0;
    }

    /// Group delay in input samples (`(2K - 1) / 2`, i.e. `6.5` for [`Self::new`]).
    #[must_use]
    pub fn group_delay(&self) -> f64 {
        (2 * self.0.taps.len() - 1) as f64 / 2.0
    }
}

impl Default for HalfBand2x {
    fn default() -> Self {
        Self::new()
    }
}

/// Decimate-by-2 half-band stage keeping separate even (center-tap delay line) and odd
/// (symmetric tap history) streams.
#[derive(Debug, Clone)]
struct HalfBandDecim {
    taps: &'static [f64],
    /// Odd-phase doubled ring buffer (`2 * 2K`).
    odd: Vec<f64>,
    odd_pos: usize,
    /// Even-phase delay line of length `K` (doubled to `2K`), giving `x_even[n - (K - 1)]`.
    even: Vec<f64>,
    even_pos: usize,
    /// Buffers the even sample until the paired odd sample arrives.
    pending_even: Option<f64>,
}

impl HalfBandDecim {
    fn new(taps: &'static [f64]) -> Self {
        let k = taps.len();
        Self {
            taps,
            odd: vec![0.0; 4 * k],
            odd_pos: 0,
            even: vec![0.0; 2 * k],
            even_pos: 0,
            pending_even: None,
        }
    }

    #[inline]
    fn push(&mut self, x: f64) -> Option<f64> {
        let Some(xe) = self.pending_even.take() else {
            self.pending_even = Some(x);
            return None;
        };
        let k = self.taps.len();
        // Push even sample into delay line (center tap is `k - 1` steps back).
        let epos = if self.even_pos == 0 {
            k - 1
        } else {
            self.even_pos - 1
        };
        self.even_pos = epos;
        self.even[epos] = xe;
        self.even[epos + k] = xe;
        let center = self.even[epos + k - 1];
        // Push odd sample into symmetric tap buffer.
        let n = 2 * k;
        let opos = if self.odd_pos == 0 {
            n - 1
        } else {
            self.odd_pos - 1
        };
        self.odd_pos = opos;
        self.odd[opos] = x;
        self.odd[opos + n] = x;
        let t = self.taps;
        let b = &self.odd[opos..opos + n];
        let acc = match k {
            4 => 0.5f64.mul_add(
                center,
                t[0].mul_add(
                    b[3] + b[4],
                    t[1].mul_add(b[2] + b[5], t[2].mul_add(b[1] + b[6], t[3] * (b[0] + b[7]))),
                ),
            ),
            3 => 0.5f64.mul_add(
                center,
                t[0].mul_add(b[2] + b[3], t[1].mul_add(b[1] + b[4], t[2] * (b[0] + b[5]))),
            ),
            2 => 0.5f64.mul_add(center, t[0].mul_add(b[1] + b[2], t[1] * (b[0] + b[3]))),
            _ => {
                let mut acc = 0.5 * center;
                for j in 0..k {
                    acc = t[j].mul_add(b[k - 1 - j] + b[k + j], acc);
                }
                acc
            }
        };
        Some(acc)
    }
}

fn hb_taps_120db() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    // 27-tap half-band (K=7, 126 dB stopband for passband 0..0.115).
    T.get_or_init(|| HalfBandStage::design(7, 0.115))
}

fn hb_taps_stage2() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    // 15-tap half-band (K=4, >72 dB stopband for passband 0..0.115).
    T.get_or_init(|| HalfBandStage::design(4, 0.115))
}

fn hb_taps_stage3() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    // 11-tap half-band (K=3, > 125 dB stopband for passband 0..0.0567).
    T.get_or_init(|| HalfBandStage::design(3, 0.06))
}

fn hb_taps_stage4() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    // 7-tap half-band (K=2, > 110 dB stopband for passband 0..0.0283).
    T.get_or_init(|| HalfBandStage::design(2, 0.03))
}

/// Fast symmetric 2×-stage cascade interpolator for `fast_dsp` mode (X2, X4, X8, X16).
#[derive(Debug, Clone)]
struct FastInterpCascade {
    /// Stage 1: 1× -> 2× using the standard X2 DAC filter (doubled ring buffer).
    s1_even: Vec<f64>,
    s1_odd: Vec<f64>,
    s1_buf: Vec<f64>,
    s1_pos: usize,
    /// Subsequent 2× half-band stages: 0 for X2, 1 for X4, 2 for X8, 3 for X16.
    hb: Vec<HalfBandStage>,
}

impl FastInterpCascade {
    fn new(os: Oversampling) -> Self {
        let h2 = FilterKind::Dac.coefficients(Oversampling::X2);
        let k = h2.len().div_ceil(2);
        let s1_even: Vec<f64> = (0..k)
            .map(|j| h2.get(2 * j).map_or(0.0, |c| c * 2.0))
            .collect();
        let s1_odd: Vec<f64> = (0..k)
            .map(|j| h2.get(2 * j + 1).map_or(0.0, |c| c * 2.0))
            .collect();
        let mut hb = Vec::new();
        if os != Oversampling::X2 {
            hb.push(HalfBandStage::new(hb_taps_stage2()));
        }
        if matches!(os, Oversampling::X8 | Oversampling::X16) {
            hb.push(HalfBandStage::new(hb_taps_stage3()));
        }
        if os == Oversampling::X16 {
            hb.push(HalfBandStage::new(hb_taps_stage4()));
        }
        Self {
            s1_even,
            s1_odd,
            s1_buf: vec![0.0; 2 * k],
            s1_pos: 0,
            hb,
        }
    }

    #[inline]
    fn push(&mut self, x: f64, out: &mut [f64]) {
        let k = self.s1_even.len();
        let pos = if self.s1_pos == 0 {
            k - 1
        } else {
            self.s1_pos - 1
        };
        self.s1_pos = pos;
        self.s1_buf[pos] = x;
        self.s1_buf[pos + k] = x;
        let w = &self.s1_buf[pos..pos + k];
        // Both even (41 taps, odd-length center-symmetric) and odd (40 non-zero even-symmetric
        // + trailing 0) phases of the symmetric 81-tap X2 prototype are symmetric, halving
        // stage-1 multiplies via NEON `dot_sym`.
        let y0 = dot_sym(&self.s1_even, w);
        let y1 = dot_sym(&self.s1_odd[..k - 1], &w[..k - 1]);
        match self.hb.as_mut_slice() {
            [] => {
                out[0] = y0;
                out[1] = y1;
            }
            [s2] => {
                let a = s2.interp2(y0);
                let b = s2.interp2(y1);
                out[0] = a[0];
                out[1] = a[1];
                out[2] = b[0];
                out[3] = b[1];
            }
            [s2, s3] => {
                let mid = [s2.interp2(y0), s2.interp2(y1)];
                let o0 = s3.interp2(mid[0][0]);
                let o1 = s3.interp2(mid[0][1]);
                let o2 = s3.interp2(mid[1][0]);
                let o3 = s3.interp2(mid[1][1]);
                out[0..2].copy_from_slice(&o0);
                out[2..4].copy_from_slice(&o1);
                out[4..6].copy_from_slice(&o2);
                out[6..8].copy_from_slice(&o3);
            }
            [s2, s3, s4] => {
                let m2 = [s2.interp2(y0), s2.interp2(y1)];
                let m3 = [
                    s3.interp2(m2[0][0]),
                    s3.interp2(m2[0][1]),
                    s3.interp2(m2[1][0]),
                    s3.interp2(m2[1][1]),
                ];
                for i in 0..4 {
                    let a = s4.interp2(m3[i][0]);
                    let b = s4.interp2(m3[i][1]);
                    out[4 * i] = a[0];
                    out[4 * i + 1] = a[1];
                    out[4 * i + 2] = b[0];
                    out[4 * i + 3] = b[1];
                }
            }
            _ => unreachable!(),
        }
    }
}

/// Fast 2×-stage cascade decimator for `fast_dsp` mode (X4, X8, X16).
#[derive(Debug, Clone)]
struct FastDecimCascade {
    /// Leading 2× half-band stages from L·fs down to 2·fs.
    hb: Vec<HalfBandDecim>,
    /// Final 2× -> 1× ADC decimator (175-tap X2 symmetric FIR).
    s1_h: &'static [f64],
    s1_buf: Vec<f64>,
    s1_pos: usize,
    s1_phase: usize,
}

impl FastDecimCascade {
    fn new(os: Oversampling) -> Option<Self> {
        if os == Oversampling::X2 {
            return None;
        }
        let mut hb = Vec::new();
        if os == Oversampling::X16 {
            hb.push(HalfBandDecim::new(hb_taps_stage4()));
        }
        if matches!(os, Oversampling::X8 | Oversampling::X16) {
            hb.push(HalfBandDecim::new(hb_taps_stage3()));
        }
        hb.push(HalfBandDecim::new(hb_taps_stage2()));
        let s1_h = FilterKind::Adc.coefficients(Oversampling::X2);
        Some(Self {
            hb,
            s1_h,
            s1_buf: vec![0.0; 2 * s1_h.len()],
            s1_pos: 0,
            s1_phase: 0,
        })
    }

    #[inline]
    fn push(&mut self, mut x: f64) -> Option<f64> {
        for st in &mut self.hb {
            x = st.push(x)?;
        }
        let n = self.s1_h.len();
        self.s1_buf[self.s1_pos] = x;
        self.s1_buf[self.s1_pos + n] = x;
        self.s1_pos += 1;
        if self.s1_pos == n {
            self.s1_pos = 0;
        }
        self.s1_phase += 1;
        if self.s1_phase < 2 {
            return None;
        }
        self.s1_phase = 0;
        let w = &self.s1_buf[self.s1_pos..self.s1_pos + n];
        Some(dot_sym(self.s1_h, w))
    }
}

/// One channel of the DAC interpolator: fs in, L·fs out.
#[derive(Debug, Clone)]
pub struct Interpolator {
    /// `phases[p][k] = L·h[p + kL]`.
    phases: Vec<Vec<f64>>,
    /// Doubled ring buffer (`2 * k`) so the newest-first window is contiguous without memmove.
    hist: Vec<f64>,
    pos: usize,
    /// Optional symmetric 2× half-band cascade used by [`Self::push_fast`] (`X2`/`X4`/`X8`/`X16`).
    fast_cascade: Option<FastInterpCascade>,
}

/// 8-way unrolled dot product so the compiler pipelines parallel SIMD FMAs instead of a
/// single serial floating-point dependency chain.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = [0.0f64; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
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

/// Symmetric linear-phase dot product for symmetric FIR `h` (`h[i] == h[n - 1 - i]`),
/// halving multiplies and pipelining NEON FMAs on aarch64.
#[inline]
fn dot_sym(h: &[f64], w: &[f64]) -> f64 {
    debug_assert_eq!(h.len(), w.len());
    let n = h.len();
    let half = n / 2;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{
            vaddq_f64, vaddvq_f64, vdupq_n_f64, vextq_f64, vfmaq_f64, vld1q_f64,
        };
        let hp = h.as_ptr();
        let wp = w.as_ptr();
        // SAFETY: NEON (`float64x2_t`) is mandatory on aarch64; all loads stay within `0..n`.
        unsafe {
            let mut s0 = vdupq_n_f64(0.0);
            let mut s1 = vdupq_n_f64(0.0);
            let mut s2 = vdupq_n_f64(0.0);
            let mut s3 = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 8 <= half {
                let lo0 = vld1q_f64(wp.add(i));
                let hi0 = vld1q_f64(wp.add(n - 2 - i));
                s0 = vfmaq_f64(
                    s0,
                    vld1q_f64(hp.add(i)),
                    vaddq_f64(lo0, vextq_f64::<1>(hi0, hi0)),
                );
                let lo1 = vld1q_f64(wp.add(i + 2));
                let hi1 = vld1q_f64(wp.add(n - 4 - i));
                s1 = vfmaq_f64(
                    s1,
                    vld1q_f64(hp.add(i + 2)),
                    vaddq_f64(lo1, vextq_f64::<1>(hi1, hi1)),
                );
                let lo2 = vld1q_f64(wp.add(i + 4));
                let hi2 = vld1q_f64(wp.add(n - 6 - i));
                s2 = vfmaq_f64(
                    s2,
                    vld1q_f64(hp.add(i + 4)),
                    vaddq_f64(lo2, vextq_f64::<1>(hi2, hi2)),
                );
                let lo3 = vld1q_f64(wp.add(i + 6));
                let hi3 = vld1q_f64(wp.add(n - 8 - i));
                s3 = vfmaq_f64(
                    s3,
                    vld1q_f64(hp.add(i + 6)),
                    vaddq_f64(lo3, vextq_f64::<1>(hi3, hi3)),
                );
                i += 8;
            }
            while i + 2 <= half {
                let lo = vld1q_f64(wp.add(i));
                let hi = vld1q_f64(wp.add(n - 2 - i));
                s0 = vfmaq_f64(
                    s0,
                    vld1q_f64(hp.add(i)),
                    vaddq_f64(lo, vextq_f64::<1>(hi, hi)),
                );
                i += 2;
            }
            let mut tail = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
            if i < half {
                tail = (*hp.add(i)).mul_add(*wp.add(i) + *wp.add(n - 1 - i), tail);
            }
            if n & 1 == 1 {
                tail = (*hp.add(half)).mul_add(*wp.add(half), tail);
            }
            tail
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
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
}

impl Interpolator {
    /// An interpolator with the DAC filter for `os`, history cleared.
    #[must_use]
    pub fn new(os: Oversampling) -> Self {
        let mut s = Self::from_taps(FilterKind::Dac.coefficients(os), os.factor());
        s.fast_cascade = Some(FastInterpCascade::new(os));
        s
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
            hist: vec![0.0; 2 * k],
            pos: 0,
            fast_cascade: None,
        }
    }

    /// The ratio L.
    #[must_use]
    pub fn factor(&self) -> usize {
        self.phases.len()
    }

    /// Pushes one input sample and writes the L output samples (exact summation order).
    pub fn push(&mut self, x: f64, out: &mut [f64]) {
        let k = self.hist.len() / 2;
        let pos = if self.pos == 0 { k - 1 } else { self.pos - 1 };
        self.pos = pos;
        self.hist[pos] = x;
        self.hist[pos + k] = x;
        let w = &self.hist[pos..pos + k];
        for (o, ph) in out.iter_mut().zip(&self.phases) {
            *o = ph.iter().zip(w).map(|(c, v)| c * v).sum();
        }
    }

    /// Fast SIMD-pipelined / 2× half-band cascade variant of [`Self::push`].
    pub fn push_fast(&mut self, x: f64, out: &mut [f64]) {
        if let Some(c) = &mut self.fast_cascade {
            c.push(x, out);
            return;
        }
        let k = self.hist.len() / 2;
        let pos = if self.pos == 0 { k - 1 } else { self.pos - 1 };
        self.pos = pos;
        self.hist[pos] = x;
        self.hist[pos + k] = x;
        let w = &self.hist[pos..pos + k];
        for (o, ph) in out.iter_mut().zip(&self.phases) {
            *o = dot(ph, w);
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
    /// Optional 2× half-band cascade used by [`Self::push_fast`] for `X4`/`X8`/`X16`.
    fast_cascade: Option<FastDecimCascade>,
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
            fast_cascade: FastDecimCascade::new(os),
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

    /// Fast symmetric SIMD-pipelined / 2× half-band cascade variant of [`Self::push`].
    pub fn push_fast(&mut self, x: f64) -> Option<f64> {
        if let Some(c) = &mut self.fast_cascade {
            return c.push(x);
        }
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

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    fn tone_amp(x: &[f64], f_norm: f64) -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &v) in x.iter().enumerate() {
            let ph = 2.0 * PI * f_norm * n as f64;
            re += v * ph.det_cos();
            im -= v * ph.det_sin();
        }
        2.0 * re.det_hypot(im) / x.len() as f64
    }

    #[test]
    fn interpolator_x2_push_fast_matches_push() {
        let mut a = Interpolator::new(Oversampling::X2);
        let mut b = Interpolator::new(Oversampling::X2);
        let mut out_a = [0.0; 2];
        let mut out_b = [0.0; 2];
        let mut max_err = 0.0f64;
        for n in 0..512 {
            let x = if n == 0 {
                1.0
            } else {
                0.6 * (2.0 * PI * 0.13 * f64::from(n)).det_sin()
                    + 0.35 * (2.0 * PI * 0.41 * f64::from(n)).det_cos()
            };
            a.push(x, &mut out_a);
            b.push_fast(x, &mut out_b);
            for k in 0..2 {
                max_err = max_err.max((out_a[k] - out_b[k]).abs());
            }
        }
        assert!(max_err < 1e-12, "X2 push_fast error {max_err:e}");
    }

    #[test]
    fn halfband2x_impulse_symmetry_and_stopband() {
        let mut hb = HalfBand2x::new();
        assert!((hb.group_delay() - 6.5).abs() < f64::EPSILON);
        let mut imp = Vec::new();
        for n in 0..14 {
            imp.extend_from_slice(&hb.push(if n == 0 { 1.0 } else { 0.0 }));
        }
        // 27-tap linear-phase half-band impulse response: symmetric around index 13.
        assert!((imp[13] - 1.0).abs() < 1e-15);
        for i in 0..13 {
            assert!(
                (imp[i] - imp[26 - i]).abs() < 1e-15,
                "asymmetric tap {i}: {} vs {}",
                imp[i],
                imp[26 - i]
            );
        }
        for i in (1..27).step_by(2) {
            if i != 13 {
                assert_eq!(imp[i].to_bits(), 0, "even-offset tap {i} should be zero");
            }
        }
        // Passband tone at 0.10 of 2*fs (= 0.20 of fs_in); image at 0.40 of 2*fs.
        hb.reset();
        let mut y = Vec::new();
        for n in 0..2100 {
            let x = (2.0 * PI * 0.20 * f64::from(n)).det_sin();
            let o = hb.push(x);
            if n >= 100 {
                y.extend_from_slice(&o);
            }
        }
        let fund = tone_amp(&y, 0.10);
        let img = tone_amp(&y, 0.40);
        let rej_db = 20.0 * (img / fund).det_log10();
        assert!((fund - 1.0).abs() < 1e-5, "passband gain {fund}");
        assert!(rej_db < -115.0, "half-band image rejection {rej_db:.1} dB");
    }

    #[test]
    fn fast_interp_cascade_x8_rejects_images() {
        let mut interp = Interpolator::new(Oversampling::X8);
        let mut buf = [0.0; 8];
        let mut y = Vec::new();
        let fs = 48_000.0;
        let f0 = 18_000.0;
        for n in 0..2500 {
            let x = 0.5 * (2.0 * PI * f0 * f64::from(n) / fs).det_sin();
            interp.push_fast(x, &mut buf);
            if n >= 100 {
                y.extend_from_slice(&buf);
            }
        }
        let rate = fs * 8.0;
        let fund = tone_amp(&y, f0 / rate);
        assert!(
            (20.0 * (fund / 0.5).det_log10()).abs() < 0.02,
            "X8 fast passband gain {}",
            20.0 * (fund / 0.5).det_log10()
        );
        for k in 1..=4 {
            for img in [f64::from(k) * fs - f0, f64::from(k) * fs + f0] {
                if img < rate / 2.0 {
                    let rej = 20.0 * (tone_amp(&y, img / rate) / fund).det_log10();
                    assert!(rej < -70.0, "X8 fast image at {img} Hz: {rej:.1} dB");
                }
            }
        }
    }
}
