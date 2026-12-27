//! Math oscillators for osc 3/4 (an emulator extension): the digital oscillators play the
//! band-limited function generators of [`bluebox_mathosc`] instead of the 128-sample
//! wavetables, which the emulated flash does not hold.
//!
//! The firmware keeps computing everything it computes per sample (pitch with glide,
//! fine tune and modulation, FM and ring-mod amounts, levels, wave numbers); DSP PC hooks
//! read those control values every sample and the oscillators, their FM, ring modulation
//! and levels are recomputed here at four times the sample rate (192 kHz) and decimated
//! back to 48 kHz. The results go where the firmware expects them: the oscillator samples
//! to DM `0xF7D0`/`0xF7D2` and the level-scaled outputs into the DAC2 accumulations.
//!
//! # Per sample (all at the firmware's own points in the sample)
//!
//! * FM (`0x1055` osc 3, `0x10CF` osc 4): the hook reads the firmware's FM amount (MX0,
//!   ≥ 0) and zeroes the product about to be added to the pitch, so the firmware's pitch
//!   is the unmodulated one.
//! * Pitch (`0x1244`, inside the shared pitch routine, which oscillator by the return
//!   address on the PC stack): the final pitch `P` in 1/256 semitone, glide, fine tune
//!   and modulation included.
//! * Levels and ring modulation (`0x02F9` osc 3, `0x031B` osc 4): the level after
//!   modulation (DM `0xF7CF`/`0xF7D1`) and the ring-mod amount (AR, ≥ 0). At `0x031B`
//!   every control value of the sample is known and the oscillators run.
//! * DAC2 (`0x0357`/`0x035D` left, `0x036A`/`0x0370` right): the multiply-accumulate of
//!   oscillator × level is replaced by the decimated 192 kHz product (the accumulator is
//!   pre-corrected so that the instruction itself, flags included, adds it).
//!
//! # The oscillators at 192 kHz
//!
//! Four sub-steps per sample, each with the firmware's laws evaluated on the other
//! oscillator's value of the previous sub-step (a modulator band-limited to 20 kHz):
//!
//! * exponential FM: `P + amt·m` (the firmware adds `amt·M/32768` to `P`), then the
//!   firmware's increment law: semitone `P/256` (capped at 126) and fraction, linear
//!   between the pitch table's neighbours (PM `0x18C0`, 7.16 per 48 kHz sample, 2²³ per
//!   cycle);
//! * thru-zero FM 71 (osc 3 by osc 4) and 72 (osc 4 by osc 3) from [`crate::tzfm`]: the
//!   increment times `1 + 4·depth·m`, signed (the phase runs backwards through zero);
//!   the depth ramps linearly over each 12 kHz control period to its new value (a
//!   first-order hold one period late, as for destinations 69/70/73/74), so depth
//!   changes make no steps;
//! * the waveform: [`bluebox_mathosc::band_limited_with`] at the firmware's wave number
//!   (DM `0xF7FD`/`0xF7FE`). An unmodulated oscillator is band-limited to 20 kHz; one
//!   that is frequency- or ring-modulated keeps its harmonics to 80 kHz (fade from
//!   70 kHz), which the 192 kHz rate holds without folding, so FM and ring-mod sidebands
//!   of the upper harmonics land where the ideal ones would. Scaled by
//!   [`bluebox_mathosc::I16_HEADROOM`] (never clips). With a bank of waveshapes
//!   ([`WavetableBank::waves`]) the waveform is the wave of that number instead, at the
//!   level the firmware plays it.
//! * level: `clamp(level + rm·m, 0, 32767)/32768` (the firmware's ring modulation, a
//!   level modulation clamped at 0). The clamp's kinks have no band limit: at 192 kHz
//!   what they make above 164 kHz folds into the audio band, −75 dBc for full ring
//!   modulation alone (−137 dBc while the clamp does not act; see the tests).
//!
//! Decimation: a 2-stage 4:1 cascade on all four streams (osc 3, osc 4 and their
//! level-scaled outputs):
//! * Stage 1 (192 → 96 kHz): 27-tap symmetric equiripple half-band FIR (`K = 7` non-zero
//!   odd pairs, >115 dB stopband on 71–96 kHz, 14 pair-FMAs + 2 center multiplies per
//!   48 kHz output);
//! * Stage 2 (96 → 48 kHz): 92-tap minimum-phase FIR (cepstral minimum-phase equivalent of
//!   a Kaiser-windowed β 11.4 sinc at 24 kHz).
//!
//! Composite passband is flat to 20 kHz within 0.00004 dB, ≥ 112.5 dB down across
//! 28–96 kHz. Group delay is 20.86 sub-steps (5.22 samples, 109 µs) at low frequencies,
//! rising to 22.54 at 10 kHz and 35.05 at 20 kHz.

use bluebox_math::Det as _;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use adsp219x::core::{Core, HookAction};
use adsp219x::units::{Acc40, Mstat};
use bluebox_mathosc::{BandLimit, I16_HEADROOM, MAX_HARMONIC, Spectrum, spectrum};

use crate::tzfm::{self, DepthRamp, FINGERPRINT_35, TzTap};

/// DSP 3.5 addresses.
pub mod addr {
    /// Osc 3 FM: `AR = MR1 + SR0` (MX0 = amount).
    pub const OSC3_FM: u32 = 0x1055;
    /// Osc 4 FM.
    pub const OSC4_FM: u32 = 0x10CF;
    /// The pitch routine with the final pitch in AR.
    pub const PITCH: u32 = 0x1244;
    /// Return addresses of osc 3's and osc 4's calls of the pitch routine.
    pub const PITCH_RETURNS: [u32; 2] = [0x1061, 0x10DB];
    /// Osc 3 ring modulation (AR = amount, level in DM 0xF7CF).
    pub const OSC3_RM: u32 = 0x02F9;
    /// Osc 4 ring modulation (AR = amount, level in DM 0xF7D1).
    pub const OSC4_RM: u32 = 0x031B;
    /// DAC2 left and right multiply-accumulates (two paths each).
    pub const MAC: [[u32; 2]; 2] = [[0x0357, 0x035D], [0x036A, 0x0370]];
    /// Pitch table (PM, 24-bit 7.16 increments per semitone).
    pub const PITCH_TABLE: usize = 0x18C0;
    /// Osc 3/4 sample outputs.
    pub const OUT: [u16; 2] = [0xF7D0, 0xF7D2];
    /// Osc 3/4 levels after modulation.
    pub const LEVEL: [usize; 2] = [0xF7CF, 0xF7D1];
    /// Osc 3/4 wave numbers.
    pub const WAVE: [usize; 2] = [0xF7FD, 0xF7FE];
}

/// Sub-steps per sample.
pub const OS: usize = 4;
/// Stage-1 (192 → 96 kHz) symmetric equiripple half-band FIR length (`4 * HB1_K - 1`).
const HB1_K: usize = 7;
const HB1_TAPS: usize = 4 * HB1_K - 1;
const HB1_MID: usize = HB1_TAPS / 2;
/// Stage-1 half-band odd-pair coefficients (`fp = 25.0 kHz`, −115.1 dB stopband on
/// 71–96 kHz), normalised with [`HB1_CENTER`] so DC gain is exact 1.0.
const HB1_CENTER: f64 = 0.499_999_113_614_644_3;
const HB1_ODD: [f64; HB1_K] = [
    0.310_906_155_617_694_3,
    -0.085_695_580_153_286_9,
    0.034_797_787_484_439_1,
    -0.013_444_617_989_335_0,
    0.004_315_621_536_689_6,
    -0.001_010_007_193_168_0,
    0.000_131_077_660_784_8,
];
/// Stage-2 (96 → 48 kHz) minimum-phase FIR length (multiple of 4 for 4-way unroll).
const S2_TAPS: usize = 92;
/// Composite 192 kHz impulse support rounded up to a multiple of [`OS`], used for
/// priming on 1× → 4× transitions and drain counting.
const PRIME_SUBS: usize = (HB1_TAPS + 2 * (S2_TAPS - 1)).div_ceil(OS) * OS;
/// Kaiser β of the Stage-2 decimator's linear-phase prototype.
const BETA: f64 = 11.4;
/// Decimator group delay at low frequencies, 48 kHz samples (20.86 sub-steps = 5.22
/// samples at 100 Hz; rises to 22.54 at 10 kHz and 35.05 at 20 kHz).
pub const LATENCY: f64 = 20.865 / 4.0;
/// Highest semitone the firmware's pitch split allows.
const MAX_SEMI: f64 = 126.0;

/// Band limits at 192 kHz (4×) and 48 kHz (1× unmodulated fast path).
const NARROW: BandLimit = BandLimit {
    pass: 18_000.0 / 192_000.0,
    stop: 20_000.0 / 192_000.0,
    max_harmonic: MAX_HARMONIC,
};
const NARROW_1X: BandLimit = BandLimit {
    pass: 18_000.0 / 48_000.0,
    stop: 20_000.0 / 48_000.0,
    max_harmonic: MAX_HARMONIC,
};
const WIDE: BandLimit = BandLimit {
    pass: 70_000.0 / 192_000.0,
    stop: 80_000.0 / 192_000.0,
    max_harmonic: WIDE_HARMONICS,
};
/// Harmonic cap of the wide band (bounds the cost at low pitch: full 80 kHz above
/// 156 Hz, 448 harmonics in full below; the cap fades smoothly).
const WIDE_HARMONICS: usize = 512;

/// Mip-mapped band-limited wavetable parameters for [`MathOsc::fast`].
///
/// 4 mips per octave (`2^(1/4) ≈ 1.1892`) keeps the 20 kHz stop-band strictly below
/// 24 kHz Nyquist (`20 * 1.1892 = 23.78 kHz`) across every interpolation interval.
/// `WT_LEN = 4096` holds up to 2,047 harmonics (full 20 kHz down to 9.8 Hz, and 16.7 kHz
/// at MIDI note 0 = 8.17 Hz) with zero fallback to the per-sample Fourier sum.
const WT_LEN: usize = 4096;
const WT_PER_OCT: f64 = 4.0;
const WT_BASE_INC: f64 = 8.0 / 48_000.0;
const WT_MIPS: usize = 48;
const WT_WAVES: usize = 128;

/// The 128 waves the oscillators play: their exact Fourier series, and mip-mapped tables
/// built from them on first use. Voices share a bank (an [`Arc`]), so each table is built
/// and kept once.
#[derive(Debug)]
pub struct WavetableBank {
    /// `None`: the function generators of [`bluebox_mathosc`].
    spectra: Option<Vec<Spectrum>>,
    /// Output level.
    level: f64,
    tables: Box<[OnceLock<Box<[f32; WT_LEN + 4]>>]>,
}

impl WavetableBank {
    fn with(spectra: Option<Vec<Spectrum>>, level: f64) -> Arc<Self> {
        Arc::new(Self {
            spectra,
            level,
            tables: std::iter::repeat_with(OnceLock::new)
                .take(WT_WAVES * WT_MIPS)
                .collect(),
        })
    }

    /// The function generators of [`bluebox_mathosc`], one bank for the whole process.
    #[must_use]
    pub fn math() -> Arc<Self> {
        static MATH: OnceLock<Arc<WavetableBank>> = OnceLock::new();
        Arc::clone(MATH.get_or_init(|| Self::with(None, I16_HEADROOM)))
    }

    /// The waveshapes `samples` gives for each number (0–127), at the level the firmware
    /// plays them and with its linear interpolation, but band-limited.
    #[must_use]
    pub fn waves(samples: impl Fn(u8) -> [i16; crate::flash::WAVE_LEN / 2]) -> Arc<Self> {
        let spectrum = |n| Spectrum::from_samples(&samples(n).map(|s| f64::from(s) / 32768.0));
        Self::with(Some((0u8..).take(WT_WAVES).map(spectrum).collect()), 1.0)
    }

    fn spectrum(&self, wave: u8) -> &Spectrum {
        let n = wave & 0x7F;
        self.spectra
            .as_ref()
            .map_or_else(|| spectrum(n), |s| &s[usize::from(n)])
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn sample_table(tab: &[f32; WT_LEN + 4], phase: f64) -> f64 {
        if !phase.is_finite() {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let x = phase * (WT_LEN as f64);
        let xf = x.floor();
        #[allow(clippy::cast_possible_truncation)]
        let f = (x - xf) as f32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i = (xf as isize).rem_euclid(WT_LEN.cast_signed()) as usize;
        let y0 = tab[i];
        let y1 = tab[i + 1];
        let y2 = tab[i + 2];
        let y3 = tab[i + 3];
        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        f64::from(((c3 * f + c2) * f + c1) * f + c0)
    }

    fn build_mip(&self, wave: u8, mip: usize) -> Box<[f32; WT_LEN + 4]> {
        #[allow(clippy::cast_precision_loss)]
        let inc_m = WT_BASE_INC * 2.0_f64.det_powf(mip as f64 / WT_PER_OCT);
        let sp = self.spectrum(wave);
        let mut re = vec![0.0f64; WT_LEN];
        let mut im = vec![0.0f64; WT_LEN];
        re[0] = sp.dc();
        let top = sp.top_harmonic().min(WT_LEN / 2 - 1);
        for k in 1..=top {
            let g = NARROW_1X.gain(k, inc_m);
            if g == 0.0 {
                break;
            }
            let (a, b) = sp.harmonic(k);
            re[k] = a * g;
            im[k] = -b * g;
        }
        if top > 0 {
            fft(&mut re, &mut im, true);
        } else {
            re.fill(sp.dc());
        }
        let mut tab: Box<[f32; WT_LEN + 4]> = vec![0.0f32; WT_LEN + 4]
            .into_boxed_slice()
            .try_into()
            .expect("WT_LEN + 4");
        #[allow(clippy::cast_possible_truncation)]
        {
            tab[0] = re[WT_LEN - 1] as f32;
            for n in 0..WT_LEN {
                tab[n + 1] = re[n] as f32;
            }
            tab[WT_LEN + 1] = re[0] as f32;
            tab[WT_LEN + 2] = re[1] as f32;
            tab[WT_LEN + 3] = re[2] as f32;
        }
        tab
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn table(&self, wave: u8, mip: usize) -> &[f32; WT_LEN + 4] {
        let idx = usize::from(wave & 0x7F) * WT_MIPS + mip;
        if let Some(tab) = self.tables[idx].get() {
            return tab;
        }
        self.build_slot(idx, wave, mip)
    }

    #[cold]
    #[inline(never)]
    fn build_slot(&self, idx: usize, wave: u8, mip: usize) -> &[f32; WT_LEN + 4] {
        self.tables[idx].get_or_init(|| self.build_mip(wave, mip))
    }

    /// Evaluates `wave` at `phase` (`0..1`) band-limited to `NARROW_1X` at fundamental
    /// `abs_inc` cycles/sample (pass `4 * |inc|` for `NARROW` at 4× oversampling).
    #[inline]
    fn eval(&self, wave: u8, phase: f64, abs_inc: f64) -> f64 {
        if abs_inc >= NARROW_1X.stop {
            return self.spectrum(wave).dc();
        }
        if abs_inc <= WT_BASE_INC {
            return Self::sample_table(self.table(wave, 0), phase);
        }
        // Fast IEEE-754 `log2(abs_inc / WT_BASE_INC)` (cubic minimax on m in [1, 2),
        // max error < 1.5e-4 octaves, zero `libm::log2` calls).
        let ratio = abs_inc * (1.0 / WT_BASE_INC);
        let bits = ratio.to_bits();
        #[allow(clippy::cast_possible_wrap)]
        let exp = ((bits >> 52) as i64) - 1023;
        let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
        let u = m - 1.0;
        let frac_log2 = u * u.mul_add(
            u.mul_add(0.164_042_561_3, -0.605_426_361_0),
            1.441_383_799_7,
        );
        #[allow(clippy::cast_precision_loss)]
        let pos = (exp as f64 + frac_log2) * WT_PER_OCT;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let m0 = (pos as usize).min(WT_MIPS - 1);
        let m1 = (m0 + 1).min(WT_MIPS - 1);
        #[allow(clippy::cast_precision_loss)]
        let frac = (pos - m0 as f64).clamp(0.0, 1.0);
        let v0 = Self::sample_table(self.table(wave, m0), phase);
        if frac == 0.0 || m0 == m1 {
            return v0;
        }
        let v1 = Self::sample_table(self.table(wave, m1), phase);
        (v1 - v0).mul_add(frac, v0)
    }
}

/// 2-stage 4:1 decimator on four streams (192 → 96 kHz half-band + 96 → 48 kHz minimum-phase).
#[derive(Debug, Clone)]
struct Decimator {
    h2: &'static [f64],
    /// Stage-1 (192 kHz) ring buffer, newest first, twice over.
    hist1: [[f64; 4]; 2 * HB1_TAPS],
    pos1: usize,
    /// Stage-1 decimate-by-2 phase toggle (fires Stage 1 every 2nd 192 kHz push).
    parity: bool,
    /// Stage-2 (96 kHz) ring buffer, newest first, twice over.
    hist2: Vec<[f64; 4]>,
    pos2: usize,
    /// Remaining 96 kHz samples during which streams 2 & 3 may still hold non-zero history.
    out_active: usize,
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-17 * sum {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

/// Packed per-stage positive-angle FFT twiddle table `(cos, sin)` for `WT_LEN = 4096`
/// (4095 entries = 64 KB, stride-1 sequential access, computed once).
#[allow(clippy::cast_precision_loss)]
fn wt_fft_twiddles() -> &'static [(f64, f64)] {
    static TW: OnceLock<Box<[(f64, f64)]>> = OnceLock::new();
    TW.get_or_init(|| {
        let mut out = Vec::with_capacity(WT_LEN - 1);
        let mut len = 2usize;
        while len <= WT_LEN {
            let w = std::f64::consts::TAU / len as f64;
            for k in 0..len / 2 {
                let (s, c) = (w * k as f64).det_sin_cos();
                out.push((c, s));
            }
            len *= 2;
        }
        out.into_boxed_slice()
    })
}

/// Cached half-turn FFT twiddle table `(cos, sin)` for sizes up to `1 << 16` (`minimum_phase`).
#[allow(clippy::cast_precision_loss)]
fn big_fft_twiddles() -> &'static [(f64, f64)] {
    const MAX_N: usize = 1 << 16;
    static TW: OnceLock<Box<[(f64, f64)]>> = OnceLock::new();
    TW.get_or_init(|| {
        let w = std::f64::consts::TAU / MAX_N as f64;
        (0..MAX_N / 2)
            .map(|k| {
                let (s, c) = (w * k as f64).det_sin_cos();
                (c, s)
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
    })
}

/// In-place radix-2 FFT (`re.len()` a power of two); `inverse` without the 1/N.
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    if n <= WT_LEN {
        let tw = wt_fft_twiddles();
        let mut off = 0usize;
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let stage_tw = &tw[off..off + half];
            for start in (0..n).step_by(len) {
                for (k, &(c, s_pos)) in stage_tw.iter().enumerate() {
                    let s = sign * s_pos;
                    let (a, b) = (start + k, start + k + half);
                    let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            off += half;
            len *= 2;
        }
    } else if n <= (1 << 16) {
        let tw = big_fft_twiddles();
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = (1 << 16) / len;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let (c, s_pos) = tw[k * step];
                    let s = sign * s_pos;
                    let (a, b) = (start + k, start + k + half);
                    let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    } else {
        let mut len = 2;
        while len <= n {
            let w = sign * std::f64::consts::TAU / len as f64;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (s, c) = (w * k as f64).det_sin_cos();
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }
}

/// The minimum-phase equivalent of `h` (same magnitude response), `h.len()` taps, by
/// the cepstral method on a 2¹⁶-point grid (zeros on the unit circle floored at
/// −200 dB), normalised to unity at DC.
#[allow(clippy::cast_precision_loss)]
fn minimum_phase(h: &[f64]) -> Vec<f64> {
    const N: usize = 1 << 16;
    let (mut re, mut im) = (vec![0.0; N], vec![0.0; N]);
    re[..h.len()].copy_from_slice(h);
    fft(&mut re, &mut im, false);
    for (r, i) in re.iter_mut().zip(&mut im) {
        *r = r.det_hypot(*i).max(1e-10).det_ln();
        *i = 0.0;
    }
    // The real cepstrum, folded onto positive quefrencies.
    fft(&mut re, &mut im, true);
    for (k, (r, i)) in re.iter_mut().zip(&mut im).enumerate() {
        let w = match k {
            0 => 1.0,
            k if k < N / 2 => 2.0,
            k if k == N / 2 => 1.0,
            _ => 0.0,
        };
        *r *= w / N as f64;
        *i = 0.0;
    }
    fft(&mut re, &mut im, false);
    for (r, i) in re.iter_mut().zip(&mut im) {
        let (s, c) = i.det_sin_cos();
        let m = r.det_exp();
        (*r, *i) = (m * c, m * s);
    }
    fft(&mut re, &mut im, true);
    let mut out: Vec<f64> = re[..h.len()].iter().map(|v| v / N as f64).collect();
    let s: f64 = out.iter().sum();
    for c in &mut out {
        *c /= s;
    }
    out
}

/// Stage-2 (96 → 48 kHz) minimum-phase FIR coefficients (computed once).
fn stage2_taps() -> &'static [f64] {
    static H2: OnceLock<Vec<f64>> = OnceLock::new();
    H2.get_or_init(|| {
        #[allow(clippy::cast_precision_loss)]
        let m = (S2_TAPS - 1) as f64 / 2.0;
        let fc = 24_000.0 / 96_000.0;
        let h: Vec<f64> = (0..S2_TAPS)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f64 - m;
                let sinc = if t == 0.0 {
                    2.0 * fc
                } else {
                    (std::f64::consts::TAU * fc * t).det_sin() / (std::f64::consts::PI * t)
                };
                let r = t / m;
                sinc * bessel_i0(BETA * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(BETA)
            })
            .collect();
        minimum_phase(&h)
    })
}

/// Equivalent 192 kHz composite impulse response `conv(h1, upsample2(h2))` for testing.
#[cfg(test)]
fn decimator_composite_taps() -> Vec<f64> {
    let mut h1 = [0.0; HB1_TAPS];
    h1[HB1_MID] = HB1_CENTER;
    for (m, &c) in HB1_ODD.iter().enumerate() {
        let off = 2 * m + 1;
        h1[HB1_MID - off] = c;
        h1[HB1_MID + off] = c;
    }
    let h2 = stage2_taps();
    let mut comp = vec![0.0; HB1_TAPS + 2 * (S2_TAPS - 1)];
    for (i, &c1) in h1.iter().enumerate() {
        if c1 == 0.0 {
            continue;
        }
        for (j, &c2) in h2.iter().enumerate() {
            comp[i + 2 * j] += c1 * c2;
        }
    }
    comp
}

impl Decimator {
    fn new() -> Self {
        Self {
            h2: stage2_taps(),
            hist1: [[0.0; 4]; 2 * HB1_TAPS],
            pos1: 0,
            parity: false,
            hist2: vec![[0.0; 4]; 2 * S2_TAPS],
            pos2: 0,
            out_active: 0,
        }
    }

    #[inline]
    fn eval_stage1(&self, do_out: bool) -> [f64; 4] {
        let h1 = &self.hist1[self.pos1..self.pos1 + HB1_TAPS];
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on all aarch64 targets; `h1` has length `HB1_TAPS`
            // and every index `HB1_MID ± (2*m + 1)` is in `0..HB1_TAPS`.
            unsafe {
                use std::arch::aarch64::{
                    vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vst1q_f64,
                };
                let c_mid = vdupq_n_f64(HB1_CENTER);
                let mut acc01 = vmulq_f64(c_mid, vld1q_f64(h1[HB1_MID].as_ptr()));
                if do_out {
                    let mut acc23 = vmulq_f64(c_mid, vld1q_f64(h1[HB1_MID].as_ptr().add(2)));
                    for (m, &coeff) in HB1_ODD.iter().enumerate() {
                        let off = 2 * m + 1;
                        let cv = vdupq_n_f64(coeff);
                        let a = &h1[HB1_MID - off];
                        let b = &h1[HB1_MID + off];
                        let s01 = vaddq_f64(vld1q_f64(a.as_ptr()), vld1q_f64(b.as_ptr()));
                        let s23 =
                            vaddq_f64(vld1q_f64(a.as_ptr().add(2)), vld1q_f64(b.as_ptr().add(2)));
                        acc01 = vfmaq_f64(acc01, cv, s01);
                        acc23 = vfmaq_f64(acc23, cv, s23);
                    }
                    let mut out = [0.0; 4];
                    vst1q_f64(out.as_mut_ptr(), acc01);
                    vst1q_f64(out.as_mut_ptr().add(2), acc23);
                    out
                } else {
                    for (m, &coeff) in HB1_ODD.iter().enumerate() {
                        let off = 2 * m + 1;
                        let cv = vdupq_n_f64(coeff);
                        let a = &h1[HB1_MID - off];
                        let b = &h1[HB1_MID + off];
                        let s01 = vaddq_f64(vld1q_f64(a.as_ptr()), vld1q_f64(b.as_ptr()));
                        acc01 = vfmaq_f64(acc01, cv, s01);
                    }
                    let mut out = [0.0; 4];
                    vst1q_f64(out.as_mut_ptr(), acc01);
                    out
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mid = h1[HB1_MID];
            let mut acc = [
                HB1_CENTER * mid[0],
                HB1_CENTER * mid[1],
                if do_out { HB1_CENTER * mid[2] } else { 0.0 },
                if do_out { HB1_CENTER * mid[3] } else { 0.0 },
            ];
            let lanes = if do_out { 4 } else { 2 };
            for (m, &coeff) in HB1_ODD.iter().enumerate() {
                let off = 2 * m + 1;
                let a = h1[HB1_MID - off];
                let b = h1[HB1_MID + off];
                for k in 0..lanes {
                    acc[k] = coeff.mul_add(a[k] + b[k], acc[k]);
                }
            }
            acc
        }
    }

    #[inline]
    fn push(&mut self, x: [f64; 4]) {
        if x[2] != 0.0 || x[3] != 0.0 {
            self.out_active = S2_TAPS + HB1_TAPS / 2 + 2;
        }
        self.pos1 = if self.pos1 == 0 {
            HB1_TAPS - 1
        } else {
            self.pos1 - 1
        };
        self.hist1[self.pos1] = x;
        self.hist1[self.pos1 + HB1_TAPS] = x;
        self.parity = !self.parity;
        if !self.parity {
            let do_out = self.out_active > 0;
            if do_out {
                self.out_active -= 1;
            }
            let y96 = self.eval_stage1(do_out);
            self.pos2 = if self.pos2 == 0 {
                S2_TAPS - 1
            } else {
                self.pos2 - 1
            };
            self.hist2[self.pos2] = y96;
            self.hist2[self.pos2 + S2_TAPS] = y96;
        }
    }

    /// Stage-2 (96 → 48 kHz) four-stream dot product. When `compute_out` is `false` and
    /// streams 2 & 3 have drained to zero, streams 2 & 3 are bypassed completely.
    fn output_with(&self, compute_out: bool) -> [f64; 4] {
        const _: () = assert!(S2_TAPS.is_multiple_of(4));
        let do_out = compute_out || self.out_active > 0;
        let hist = &self.hist2[self.pos2..self.pos2 + S2_TAPS];
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on all aarch64 targets; `self.h2` and `hist` both
            // have length `S2_TAPS` (multiple of 4), and each element is `[f64; 4]`.
            unsafe {
                use std::arch::aarch64::{vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vst1q_f64};
                let z = vdupq_n_f64(0.0);
                let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                if do_out {
                    let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
                    for (c, x) in self
                        .h2
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(hist.as_chunks::<4>().0)
                    {
                        let c0 = vdupq_n_f64(c[0]);
                        let c1 = vdupq_n_f64(c[1]);
                        let c2 = vdupq_n_f64(c[2]);
                        let c3 = vdupq_n_f64(c[3]);
                        a0 = vfmaq_f64(a0, c0, vld1q_f64(x[0].as_ptr()));
                        b0 = vfmaq_f64(b0, c0, vld1q_f64(x[0].as_ptr().add(2)));
                        a1 = vfmaq_f64(a1, c1, vld1q_f64(x[1].as_ptr()));
                        b1 = vfmaq_f64(b1, c1, vld1q_f64(x[1].as_ptr().add(2)));
                        a2 = vfmaq_f64(a2, c2, vld1q_f64(x[2].as_ptr()));
                        b2 = vfmaq_f64(b2, c2, vld1q_f64(x[2].as_ptr().add(2)));
                        a3 = vfmaq_f64(a3, c3, vld1q_f64(x[3].as_ptr()));
                        b3 = vfmaq_f64(b3, c3, vld1q_f64(x[3].as_ptr().add(2)));
                    }
                    let sum01 = vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3));
                    let sum23 = vaddq_f64(vaddq_f64(b0, b1), vaddq_f64(b2, b3));
                    let mut out = [0.0; 4];
                    vst1q_f64(out.as_mut_ptr(), sum01);
                    vst1q_f64(out.as_mut_ptr().add(2), sum23);
                    out
                } else {
                    for (c, x) in self
                        .h2
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(hist.as_chunks::<4>().0)
                    {
                        a0 = vfmaq_f64(a0, vdupq_n_f64(c[0]), vld1q_f64(x[0].as_ptr()));
                        a1 = vfmaq_f64(a1, vdupq_n_f64(c[1]), vld1q_f64(x[1].as_ptr()));
                        a2 = vfmaq_f64(a2, vdupq_n_f64(c[2]), vld1q_f64(x[2].as_ptr()));
                        a3 = vfmaq_f64(a3, vdupq_n_f64(c[3]), vld1q_f64(x[3].as_ptr()));
                    }
                    let sum01 = vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3));
                    let mut out = [0.0; 4];
                    vst1q_f64(out.as_mut_ptr(), sum01);
                    out
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            if do_out {
                let mut acc = [[0.0; 4]; 4];
                for (c, x) in self
                    .h2
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(hist.as_chunks::<4>().0)
                {
                    for j in 0..4 {
                        for k in 0..4 {
                            acc[j][k] = c[j].mul_add(x[j][k], acc[j][k]);
                        }
                    }
                }
                std::array::from_fn(|k| (acc[0][k] + acc[1][k]) + (acc[2][k] + acc[3][k]))
            } else {
                let mut acc = [[0.0; 2]; 4];
                for (c, x) in self
                    .h2
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(hist.as_chunks::<4>().0)
                {
                    for j in 0..4 {
                        acc[j][0] = c[j].mul_add(x[j][0], acc[j][0]);
                        acc[j][1] = c[j].mul_add(x[j][1], acc[j][1]);
                    }
                }
                [
                    (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]),
                    (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]),
                    0.0,
                    0.0,
                ]
            }
        }
    }

    #[cfg(test)]
    fn output(&self) -> [f64; 4] {
        self.output_with(true)
    }
}

/// Per-sample control values read from the firmware.
#[derive(Debug, Clone, Copy, Default)]
struct Controls {
    /// Final pitch, 1/256 semitone.
    pitch: [f64; 2],
    /// FM amount (≥ 0).
    fm: [f64; 2],
    /// Ring-mod amount (≥ 0).
    rm: [f64; 2],
    /// Level after modulation (≥ 0).
    level: [f64; 2],
}

/// The oscillators' state.
#[derive(Debug)]
pub struct MathOsc {
    /// The waves played ([`WavetableBank::math`] at first).
    pub bank: Arc<WavetableBank>,
    ctl: Controls,
    phase: [f64; 2],
    /// Each oscillator's modulator value (20 kHz) of the last sub-step.
    modv: [f64; 2],
    /// Transparent ~10 Hz AC-coupling DC trackers for digital cross-TZFM (`3↔4`) and
    /// analog→digital cross-TZFM (`1/2→3/4`), preventing DC fixed-point lock-up in mutual loops.
    cross_dc: [f64; 2],
    analog_dc: [f64; 2],
    /// Previous sub-step evaluated phase (for instantaneous `eff_inc` under self-PM).
    prev_eval_ph: [f64; 2],
    next_mod: [f64; 2],
    dec: Decimator,
    /// Thru-zero FM depths 71/72, ramped over each 12 kHz period.
    tz: [DepthRamp; 2],
    /// Audio-rate self-TZPM depths (`3→3`, `4→4`), ramped over each 12 kHz period.
    tz_self: [DepthRamp; 2],
    /// Audio-rate analog→digital TZFM depths (`[dig_k][analog_src]`: `1→3, 2→3; 1→4, 2→4`).
    tz_a2d: [[DepthRamp; 2]; 2],
    /// Previous 48 kHz `[osc 1, osc 2]` analog samples for smooth 4× upsampling into 192 kHz.
    analog_prev: [f64; 2],
    /// Pending DAC2 terms (MR1 units).
    dac: [f64; 2],
    tap: Option<Arc<TzTap>>,
    ok: Option<bool>,
    calls: u32,
    /// Samples computed.
    pub samples: u64,
    /// Wall time spent in the synthesis hook, ns (if timing is on).
    pub busy_ns: u64,
    /// Measure the synthesis hook's wall time.
    pub timing: bool,
    /// Fast real-time mode: evaluate unmodulated oscillators directly at 48 kHz (1×),
    /// since a signal band-limited to 20 kHz is already alias-free at 48 kHz. Falls back
    /// automatically to 4× (192 kHz) whenever FM, RM, or TZFM is active.
    pub fast: bool,
    /// Remaining 48 kHz samples to drain the 4× decimator after modulation turns off.
    dec_warm: usize,
    /// Whether the 4× decimator path is currently active (kept active while audible so
    /// LFO/Env zero-crossings never produce a 2.6-sample decimator group-delay click).
    dec_active: bool,
    /// Remaining 48 kHz samples of linear crossfade from 1× to 4× after engaging modulation.
    dec_xfade: usize,
    /// Parallel 1× unmodulated reference phase used during `dec_xfade`.
    xfade_phase: [f64; 2],
    /// Previous sub-step's raw ring-modulator gain input `level + rm·m` per oscillator,
    /// for zero-phase `B₁`-convolved clamp anti-aliasing (`gain_smooth`).
    prev_rm_x: [f64; 2],
    /// Latest 4× (192 kHz) sub-step oscillator values for direct digital→analog TZFM tap
    /// (`Some` when the 4× path ran on the most recent frame).
    last_sub_v: Option<[[f64; OS]; 2]>,
    /// x-gate VCA onsets: both oscillators restart at phase 0 where the VCA word opens
    /// ([`crate::xgate`]).
    pub xgate: Option<Arc<crate::xgate::XGateTap>>,
}

/// 3.4 Hz 1-pole AC-coupling coefficient at 192 kHz (`1 - exp(-2π·3.4/192000)`),
/// matching the analog `1 µF + 47 kΩ` TZFM input coupling: prevents mutual DC
/// fixed-point lock-up while keeping closed-loop poles strictly sub-audio.
const CROSS_DC_ALPHA_192K: f64 = 1.112_587_619_238_925_7e-4;
/// Matching 3.4 Hz 1-pole AC-coupling coefficient at 48 kHz (1× fast path).
const CROSS_DC_ALPHA_48K: f64 = 4.449_607_949_591_218e-4;

impl MathOsc {
    /// Oscillators at phase 0; `tap` gives the thru-zero FM depths (71/72).
    #[must_use]
    pub fn new(tap: Option<Arc<TzTap>>) -> Self {
        Self {
            bank: WavetableBank::math(),
            ctl: Controls::default(),
            phase: [0.0; 2],
            modv: [0.0; 2],
            cross_dc: [0.0; 2],
            analog_dc: [0.0; 2],
            prev_eval_ph: [0.0; 2],
            next_mod: [0.0; 2],
            dec: Decimator::new(),
            tz: [DepthRamp::default(); 2],
            tz_self: [DepthRamp::default(); 2],
            tz_a2d: [[DepthRamp::default(); 2]; 2],
            analog_prev: [0.0; 2],
            dac: [0.0; 2],
            tap,
            ok: None,
            calls: 0,
            samples: 0,
            busy_ns: 0,
            timing: false,
            fast: false,
            dec_warm: 0,
            dec_active: false,
            dec_xfade: 0,
            xfade_phase: [0.0; 2],
            prev_rm_x: [0.0; 2],
            last_sub_v: None,
            xgate: None,
        }
    }

    fn firmware_ok(&mut self, core: &Core) -> bool {
        self.calls = self.calls.wrapping_add(1);
        if self.ok.is_none() || self.calls.is_multiple_of(1 << 16) {
            self.ok = Some(tzfm::firmware_fingerprint(core.mem()) == FINGERPRINT_35);
        }
        self.ok == Some(true)
    }

    /// Increment (cycles per sub-step) at pitch `p` (1/256 semitone).
    #[allow(clippy::many_single_char_names)]
    fn increment(mem: &[u32], p: f64) -> f64 {
        let p = p.max(0.0) / 256.0;
        let mut s = p.floor();
        let f = p - s;
        s = s.min(MAX_SEMI);
        // In range: 0 ≤ s ≤ 126.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i = addr::PITCH_TABLE + s as usize;
        let (a, b) = (f64::from(mem[i]), f64::from(mem[i + 1]));
        #[allow(clippy::cast_precision_loss)]
        let os = OS as f64;
        (b - a).mul_add(f, a) / f64::from(1u32 << 23) / os
    }

    /// Runs the sample: four sub-steps, decimation; returns the oscillator samples and
    /// the DAC2 terms.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn run(&mut self, mem: &[u32]) -> [f64; 4] {
        let c = self.ctl;
        let wt = &*self.bank;
        let waves = addr::WAVE.map(|a| (mem[a] & 0x7F) as u8);
        // Depths 71/72, self-TZPM 3->3 / 4->4, and analog->digital 1/2->3/4:
        // a 12 kHz period is four samples of four sub-steps.
        let mut analog_now = [0.0; 2];
        if let Some(t) = &self.tap {
            let d0 = t.depth(2);
            let d1 = t.depth(3);
            if d0 != 0 || d1 != 0 || !self.tz[0].idle() || !self.tz[1].idle() {
                self.tz[0].set(f64::from(d0) / 32768.0, 4 * OS);
                self.tz[1].set(f64::from(d1) / 32768.0, 4 * OS);
            }
            let s0 = t.self_depth(2);
            let s1 = t.self_depth(3);
            if s0 != 0 || s1 != 0 || !self.tz_self[0].idle() || !self.tz_self[1].idle() {
                // Self-PM shifts phase directly (`eval_ph = phase + beta * w`), so a
                // 0.5 ms (24-sample) depth ramp matching analog `DepthRamp` avoids
                // 6 kHz phase-derivative clicks on square-LFO modulation edges.
                self.tz_self[0].set(f64::from(s0) / 32768.0, 24 * OS);
                self.tz_self[1].set(f64::from(s1) / 32768.0, 24 * OS);
            }
            // analog_to_dig indices: 0 = 1->3, 1 = 1->4, 2 = 2->3, 3 = 2->4.
            let a2d = [
                [t.analog_to_dig_depth(0), t.analog_to_dig_depth(2)],
                [t.analog_to_dig_depth(1), t.analog_to_dig_depth(3)],
            ];
            for (ramps, vals) in self.tz_a2d.iter_mut().zip(a2d) {
                for (ramp, val) in ramps.iter_mut().zip(vals) {
                    if val != 0 || !ramp.idle() {
                        ramp.set(f64::from(val) / 32768.0, 4 * OS);
                    }
                }
            }
            analog_now = [
                f64::from(t.analog_osc(0)) / 32768.0,
                f64::from(t.analog_osc(1)) / 32768.0,
            ];
        }
        let tz_on: [bool; 2] = std::array::from_fn(|k| {
            !self.tz[k].idle()
                || !self.tz_self[k].idle()
                || !self.tz_a2d[k][0].idle()
                || !self.tz_a2d[k][1].idle()
        });
        let other = |k: usize| 1 - k;
        // Modulated oscillators keep their harmonics to 80 kHz; modulators feed 20 kHz.
        let modulated: [bool; 2] =
            std::array::from_fn(|k| c.fm[k] != 0.0 || c.rm[k] != 0.0 || tz_on[k]);
        let modulating: [bool; 2] =
            std::array::from_fn(|k| modulated[other(k)] || !self.tz_self[k].idle());
        let dig_mod_analog = self
            .tap
            .as_deref()
            .is_some_and(TzTap::dig_modulating_analog);
        let base = [0, 1].map(|k| Self::increment(mem, c.pitch[k]));
        if self.fast && !modulated[0] && !modulated[1] && !dig_mod_analog {
            if !self.dec_active {
                let mut v = [0.0; 2];
                let mut out = [0.0; 2];
                for k in 0..2 {
                    #[allow(clippy::cast_precision_loss)]
                    let inc = base[k] * OS as f64;
                    let ph = self.phase[k] + inc;
                    self.phase[k] = ph - ph.floor();
                    v[k] = wt.eval(waves[k], self.phase[k], inc.abs()) * wt.level;
                    self.modv[k] = v[k];
                    self.cross_dc[k] += CROSS_DC_ALPHA_48K * (v[k] - self.cross_dc[k]);
                    self.analog_dc[k] += CROSS_DC_ALPHA_48K * (analog_now[k] - self.analog_dc[k]);
                    self.prev_eval_ph[k] = self.phase[k];
                    self.prev_rm_x[k] = c.level[k];
                    out[k] = v[k] * 32767.0 * gain(c.level[k], 0.0, 0.0);
                }
                self.last_sub_v = None;
                self.analog_prev = analog_now;
                self.samples += 1;
                return [v[0], v[1], out[0], out[1]];
            }
            let dig_mod_active = tzfm::SLOTS.iter().any(|&(src, _, dst)| {
                let s = mem[(tzfm::addr::PARAMS + src) as usize] & 0xFFFF;
                let d = mem[(tzfm::addr::PARAMS + dst) as usize] & 0xFFFF;
                (s == 23 || s == 24) && d != 0
            }) || tzfm::DEST_PARAMS.iter().any(|&p| {
                let d = (mem[tzfm::addr::PARAMS as usize + p] & 0xFFFF) as u16;
                matches!(d, 69..=72)
            }) || tzfm::SEQ_DEST_PARAMS.iter().any(|&p| {
                let d = (mem[tzfm::addr::PARAMS as usize + p] & 0xFFFF) as u16;
                let class = bluebox_mod_core::classify_dispatch_dest(d, true);
                (bluebox_mod_core::DISPATCH_FM_BASE..bluebox_mod_core::DISPATCH_FM_BASE + 4)
                    .contains(&class)
            });
            if c.level[0] == 0.0 && c.level[1] == 0.0 && !dig_mod_active {
                if self.dec_warm == 0 {
                    self.dec_active = false;
                    self.dec_xfade = 0;
                } else {
                    self.dec_warm -= 1;
                }
            }
        } else if self.fast {
            if !self.dec_active {
                // Prime the 4× decimator history from the current unmodulated waveform so
                // the very first 1× -> 4× transition has no stale-history step click.
                for j in 0..PRIME_SUBS {
                    #[allow(clippy::cast_precision_loss)]
                    let back = (PRIME_SUBS - 1 - j) as f64;
                    let mut v = [0.0; 2];
                    let mut out = [0.0; 2];
                    for k in 0..2 {
                        let p = self.phase[k] - back * base[k];
                        let ph = p - p.floor();
                        v[k] = wt.eval(waves[k], ph, base[k].abs() * 4.0) * wt.level;
                        out[k] = v[k] * 32767.0 * gain(c.level[k], 0.0, 0.0);
                    }
                    self.dec.push([v[0], v[1], out[0], out[1]]);
                }
                self.xfade_phase = self.phase;
                self.dec_xfade = 16;
                self.dec_active = true;
            }
            self.dec_warm = PRIME_SUBS / OS;
        }
        let sp = waves.map(|w| wt.spectrum(w));
        // An unmodulated oscillator runs first, so that the other one sees its value of
        // the same sub-step; two oscillators modulating each other see each other's
        // value of the previous sub-step.
        let order = if modulated[0] && !modulated[1] {
            [1, 0]
        } else {
            [0, 1]
        };
        let mutual = modulated[0] && modulated[1];
        let thru_zero = self.tap.as_ref().is_none_or(|t| t.thru_zero());
        let need_out = [
            c.level[0] != 0.0 || c.rm[0] != 0.0,
            c.level[1] != 0.0 || c.rm[1] != 0.0,
        ];
        let a_prev = self.analog_prev;
        let a_diff = [analog_now[0] - a_prev[0], analog_now[1] - a_prev[1]];
        #[allow(clippy::cast_precision_loss)]
        let inv_os = 1.0 / OS as f64;
        let mut sub_v = [[0.0; 2]; OS];
        for (sub, sub_slot) in sub_v.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let frac = (sub + 1) as f64 * inv_os;
            let a_osc = [
                a_diff[0].mul_add(frac, a_prev[0]),
                a_diff[1].mul_add(frac, a_prev[1]),
            ];
            for (dc, &a) in self.analog_dc.iter_mut().zip(&a_osc) {
                *dc += CROSS_DC_ALPHA_192K * (a - *dc);
            }
            let a_ac = [
                (a_osc[0] - self.analog_dc[0]).clamp(-1.0, 1.0),
                (a_osc[1] - self.analog_dc[1]).clamp(-1.0, 1.0),
            ];
            let mut v = [0.0; 2];
            let mut out = [0.0; 2];
            let tz = [self.tz[0].advance(), self.tz[1].advance()];
            let tz_self = [self.tz_self[0].advance(), self.tz_self[1].advance()];
            let tz_a = [
                [self.tz_a2d[0][0].advance(), self.tz_a2d[0][1].advance()],
                [self.tz_a2d[1][0].advance(), self.tz_a2d[1][1].advance()],
            ];
            for k in order {
                let mo = self.modv[other(k)];
                let mo_ac = if mutual {
                    (mo - self.cross_dc[other(k)]).clamp(-1.0, 1.0)
                } else {
                    mo
                };
                let mut inc = if c.fm[k] == 0.0 {
                    base[k]
                } else {
                    Self::increment(mem, c.fm[k].mul_add(mo, c.pitch[k]))
                };
                if tz[k] != 0.0 || tz_a[k][0] != 0.0 || tz_a[k][1] != 0.0 {
                    let drive = tz[k] * mo_ac + tz_a[k][0] * a_ac[0] + tz_a[k][1] * a_ac[1];
                    let scale = 1.0 + 4.0 * drive;
                    inc *= if thru_zero {
                        scale
                    } else {
                        bluebox_analog::tzfm::unipolar_scale(scale)
                    };
                }
                let ph = self.phase[k] + inc;
                self.phase[k] = ph - ph.floor();
                let mod_inc = base[k].abs().max(inc.abs());
                let (eval_ph, eff_inc) = if tz_self[k] == 0.0 {
                    (self.phase[k], inc)
                } else {
                    // Zero-delay 2-stage Picard averaging at 192 kHz (single-valued,
                    // chaos-free, no 6 kHz LP dulling across octaves). Band-limiting
                    // `eval_mod` by `max(|base|, |inc|, 0.008)` prevents MIP-0 harmonic
                    // spikes when external TZFM reverses `inc` through zero and keeps
                    // sharp saw/square/VS edges smooth enough for Picard contraction
                    // without dulling sine/triangle self-PM.
                    let beta = bluebox_analog::tzfm::SELF_PM_CYCLES * tz_self[k];
                    let fb_inc = mod_inc.max(0.008);
                    let eval_mod = |p: f64| -> f64 {
                        let pw = p - p.floor();
                        let raw = if self.fast {
                            wt.eval(waves[k], pw, fb_inc * 4.0)
                        } else {
                            sp[k].eval_with(pw, fb_inc, &NARROW)
                        };
                        raw * wt.level
                    };
                    let s0 = eval_mod(self.phase[k]);
                    let ph1 = (0.5 * beta).mul_add(s0, self.phase[k]);
                    let s1 = eval_mod(ph1);
                    let p = (0.5 * beta).mul_add(s0 + s1, self.phase[k]);
                    let ep = p - p.floor();
                    let mut dp = ep - self.prev_eval_ph[k];
                    if dp > 0.5 {
                        dp -= 1.0;
                    } else if dp < -0.5 {
                        dp += 1.0;
                    }
                    // Keep `eff_inc` strictly below the DC-collapse stopband while
                    // tracking real instantaneous FM speed.
                    (ep, mod_inc.max(dp.abs()).min(0.24))
                };
                self.prev_eval_ph[k] = eval_ph;
                let (wide, narrow) = if self.fast {
                    let ai = eff_inc.abs();
                    if modulating[k] && modulated[k] {
                        (
                            wt.eval(waves[k], eval_ph, ai),
                            wt.eval(waves[k], eval_ph, (ai * 4.0).min(0.35)),
                        )
                    } else {
                        let eff = if modulated[k] {
                            ai
                        } else {
                            (ai * 4.0).min(0.35)
                        };
                        let x = wt.eval(waves[k], eval_ph, eff);
                        (x, x)
                    }
                } else if modulating[k] && modulated[k] {
                    sp[k].eval_pair(eval_ph, eff_inc, &WIDE, &NARROW)
                } else {
                    let limit = if modulated[k] { &WIDE } else { &NARROW };
                    let x = sp[k].eval_with(eval_ph, eff_inc, limit);
                    (x, x)
                };
                v[k] = wide * wt.level;
                sub_slot[k] = v[k];
                let nm = narrow * wt.level;
                out[k] = if need_out[k] {
                    v[k] * 32767.0 * gain_smooth(c.level[k], c.rm[k], mo, &mut self.prev_rm_x[k])
                } else {
                    self.prev_rm_x[k] = 0.0;
                    0.0
                };
                if mutual {
                    // Taken by the other oscillator from the next sub-step on.
                    self.next_mod[k] = nm;
                } else {
                    self.modv[k] = nm;
                    self.cross_dc[k] += CROSS_DC_ALPHA_192K * (nm - self.cross_dc[k]);
                }
            }
            if mutual {
                self.modv = self.next_mod;
                for (dc, &mv) in self.cross_dc.iter_mut().zip(&self.modv) {
                    *dc += CROSS_DC_ALPHA_192K * (mv - *dc);
                }
            }
            self.dec.push([v[0], v[1], out[0], out[1]]);
        }
        self.last_sub_v = Some([
            std::array::from_fn(|s| sub_v[s][0]),
            std::array::from_fn(|s| sub_v[s][1]),
        ]);
        self.analog_prev = analog_now;
        self.samples += 1;
        let dec_out = self.dec.output_with(need_out[0] || need_out[1]);
        if self.dec_xfade > 0 {
            const DEC_XFADE_LEN: usize = 16;
            let mut v1x = [0.0; 2];
            let mut out1x = [0.0; 2];
            for k in 0..2 {
                #[allow(clippy::cast_precision_loss)]
                let inc = base[k] * OS as f64;
                let ph = self.xfade_phase[k] + inc;
                self.xfade_phase[k] = ph - ph.floor();
                v1x[k] = wt.eval(waves[k], self.xfade_phase[k], inc.abs()) * wt.level;
                out1x[k] = v1x[k] * 32767.0 * gain(c.level[k], 0.0, 0.0);
            }
            let ref1x = [v1x[0], v1x[1], out1x[0], out1x[1]];
            #[allow(clippy::cast_precision_loss)]
            let alpha = (DEC_XFADE_LEN - self.dec_xfade + 1) as f64 / DEC_XFADE_LEN as f64;
            self.dec_xfade -= 1;
            std::array::from_fn(|j| alpha.mul_add(dec_out[j] - ref1x[j], ref1x[j]))
        } else {
            dec_out
        }
    }

    fn synthesize(&mut self, core: &mut Core) {
        let t0 = self.timing.then(std::time::Instant::now);
        if self.xgate.as_ref().is_some_and(|t| t.observe(core.mem())) {
            self.phase = [0.0; 2];
            self.prev_eval_ph = [0.0; 2];
            self.dec_xfade = 0;
        }
        let r = self.run(core.mem());
        for (k, v) in r[..2].iter().enumerate() {
            // In range: |r| ≤ 1 + filter ripple, clamped.
            #[allow(clippy::cast_possible_truncation)]
            let s = (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            #[allow(clippy::cast_sign_loss)]
            core.write_dm16_fast(addr::OUT[k], s as u16);
            if let Some(t) = &self.tap {
                t.set_osc(k, s);
                if let Some(sub) = self.last_sub_v {
                    t.set_osc_4x(k, sub[k]);
                }
            }
        }
        if let Some(t) = &self.tap {
            t.set_osc_4x_valid(self.last_sub_v.is_some());
        }
        self.dac = [r[2], r[3]];
        if let Some(t0) = t0 {
            self.busy_ns += u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        }
    }

    /// Direct per-sample entry point for verified lean-mode DSP audio kernels,
    /// bypassing the 7 per-sample PC hooks.
    #[inline]
    pub(crate) fn run_direct(
        &mut self,
        core: &mut Core,
        fm: [f64; 2],
        pitch: [f64; 2],
        rm: [f64; 2],
        level: [f64; 2],
    ) -> Option<[f64; 2]> {
        if !self.firmware_ok(core) {
            return None;
        }
        self.ctl = Controls {
            pitch,
            fm,
            rm,
            level,
        };
        self.synthesize(core);
        Some(self.dac)
    }
}

/// The firmware's oscillator gain with ring modulation (`level + rm·M/32768`, saturated,
/// clamped at 0), as a fraction of full scale.
#[must_use]
pub fn gain(level: f64, rm: f64, m: f64) -> f64 {
    rm.mul_add(m, level).clamp(0.0, 32767.0) / 32768.0
}

/// Zero-phase maximally-flat (`K_flat`) `PolyBLAMP` anti-aliasing for the ring-modulator
/// clamp law `clamp(level + rm·m, 0, 32767) / 32768`.
///
/// Uses the zero-second-moment sharpened triangular kernel
/// `K_flat(τ) = (7/6)·B₁(τ) − (1/12)·B₁(τ − 1) − (1/12)·B₁(τ + 1)`, which satisfies:
/// * exact DC conservation (`∫ K_flat = 1`) and zero second moment (`∫ τ² K_flat = 0`),
///   so `H(f) = 1 + O(f⁴)` (no DC or in-band harmonic tilt);
/// * bit-exact identity whenever `|x| ≥ 2|s|` and `|x − C| ≥ 2|s|` (unclamped: unchanged);
/// * zero phase delay (`0.0` sub-steps);
/// * ~30–35 dB lower aliasing on hard ring-modulator clamping at 192 kHz.
#[inline]
fn gain_smooth(level: f64, rm: f64, m: f64, prev_x: &mut f64) -> f64 {
    const C: f64 = 32767.0;
    #[inline]
    fn b1_clamp(v: f64, s: f64) -> f64 {
        let mut y = v.clamp(0.0, C);
        let av = v.abs();
        if av < s {
            let u = 1.0 - av / s;
            y += s * (u * u * u) * (1.0 / 6.0);
        }
        let d_hi = (v - C).abs();
        if d_hi < s {
            let u = 1.0 - d_hi / s;
            y -= s * (u * u * u) * (1.0 / 6.0);
        }
        y
    }
    let x = rm.mul_add(m, level);
    let s = (x - *prev_x).abs();
    *prev_x = x;
    if rm == 0.0 || s <= 1e-6 {
        return x.clamp(0.0, C) / 32768.0;
    }
    let two_s = 2.0 * s;
    let y = if x.abs() < two_s || (x - C).abs() < two_s {
        (7.0 / 6.0) * b1_clamp(x, s) - (1.0 / 12.0) * (b1_clamp(x - s, s) + b1_clamp(x + s, s))
    } else {
        x.clamp(0.0, C)
    };
    y / 32768.0
}

#[allow(clippy::cast_possible_wrap)]
fn signed(v: u16) -> f64 {
    f64::from(v as i16)
}

/// Replaces the multiply-accumulate about to run (`MR = MR + MX0*MY0 (SS)`) by `MR +
/// term` (MR1 units): the accumulator is pre-corrected by the product the instruction
/// will add.
fn inject(core: &mut Core, term: f64) {
    let frac = core.mstat_effective() & Mstat::M_MODE == 0;
    let r = core.regs();
    #[allow(clippy::cast_possible_wrap)]
    let prod = (i64::from(r.mx0 as i16) * i64::from(r.my0 as i16)) << u8::from(frac);
    // In range: |term| < 2^16, the product < 2^31.
    #[allow(clippy::cast_possible_truncation)]
    let add = (term * 65536.0).round() as i64;
    let mr = r.mr.value() + add - prod;
    core.regs_mut().mr = Acc40::new(mr);
}

/// Registers the math-oscillator hooks (they do nothing on another firmware).
///
/// # Panics
/// A hook finds the shared state poisoned (another hook panicked).
#[allow(clippy::too_many_lines)]
pub fn install(core: &mut Core, osc: &Arc<Mutex<MathOsc>>) {
    /// Lock-free mirror of the per-sample hook handoff between the 9 PC hooks on the DSP
    /// thread, reducing `Mutex::lock` traffic from 9×/sample to 1×/sample.
    #[derive(Default)]
    struct HookMirror {
        /// 0 = unknown, 1 = mismatch, 2 = DSP 3.5 ok.
        ok: AtomicU8,
        fm: [AtomicU64; 2],
        pitch: [AtomicU64; 2],
        rm0: AtomicU64,
        level0: AtomicU64,
        dac: [AtomicU64; 2],
    }

    impl HookMirror {
        fn is_ok(&self, osc: &Arc<Mutex<MathOsc>>, core: &Core) -> bool {
            match self.ok.load(Ordering::Relaxed) {
                2 => true,
                1 => false,
                _ => {
                    let ok = osc.lock().expect("math osc").firmware_ok(core);
                    self.ok.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                    ok
                }
            }
        }
    }

    bluebox_mathosc::prepare();
    let mirror = Arc::new(HookMirror::default());
    let lock = |o: &Arc<Mutex<MathOsc>>| Arc::clone(o);
    for (k, pc) in [addr::OSC3_FM, addr::OSC4_FM].into_iter().enumerate() {
        let o = lock(osc);
        let m = Arc::clone(&mirror);
        core.add_hook(
            pc,
            Box::new(move |c: &mut Core| {
                if m.is_ok(&o, c) {
                    m.fm[k].store(signed(c.regs().mx0).max(0.0).to_bits(), Ordering::Relaxed);
                    c.regs_mut().mr = Acc40::ZERO;
                }
                HookAction::Continue
            }),
        );
    }
    {
        let m = Arc::clone(&mirror);
        core.add_hook(
            addr::PITCH,
            Box::new(move |c: &mut Core| {
                let top = c.pc_stack().last().copied();
                if let Some(k) = addr::PITCH_RETURNS.iter().position(|&r| Some(r) == top) {
                    m.pitch[k].store(f64::from(c.regs().ar).to_bits(), Ordering::Relaxed);
                }
                HookAction::Continue
            }),
        );
    }
    {
        let o = lock(osc);
        let m = Arc::clone(&mirror);
        core.add_hook(
            addr::OSC3_RM,
            Box::new(move |c: &mut Core| {
                if m.is_ok(&o, c) {
                    m.rm0
                        .store(signed(c.regs().ar).max(0.0).to_bits(), Ordering::Relaxed);
                    let lvl = f64::from(c.mem()[addr::LEVEL[0]] & 0xFFFF).min(32767.0);
                    m.level0.store(lvl.to_bits(), Ordering::Relaxed);
                }
                HookAction::Continue
            }),
        );
    }
    {
        let o = lock(osc);
        let m = Arc::clone(&mirror);
        core.add_hook(
            addr::OSC4_RM,
            Box::new(move |c: &mut Core| {
                let mut s = o.lock().expect("math osc");
                let ok = s.firmware_ok(c);
                m.ok.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                if !ok {
                    return HookAction::Continue;
                }
                s.ctl.fm[0] = f64::from_bits(m.fm[0].load(Ordering::Relaxed));
                s.ctl.fm[1] = f64::from_bits(m.fm[1].load(Ordering::Relaxed));
                s.ctl.pitch[0] = f64::from_bits(m.pitch[0].load(Ordering::Relaxed));
                s.ctl.pitch[1] = f64::from_bits(m.pitch[1].load(Ordering::Relaxed));
                s.ctl.rm[0] = f64::from_bits(m.rm0.load(Ordering::Relaxed));
                s.ctl.level[0] = f64::from_bits(m.level0.load(Ordering::Relaxed));
                s.ctl.rm[1] = signed(c.regs().ar).max(0.0);
                s.ctl.level[1] = f64::from(c.mem()[addr::LEVEL[1]] & 0xFFFF).min(32767.0);
                s.synthesize(c);
                m.dac[0].store(s.dac[0].to_bits(), Ordering::Relaxed);
                m.dac[1].store(s.dac[1].to_bits(), Ordering::Relaxed);
                HookAction::Continue
            }),
        );
    }
    for (k, pcs) in addr::MAC.into_iter().enumerate() {
        for pc in pcs {
            let m = Arc::clone(&mirror);
            core.add_hook(
                pc,
                Box::new(move |c: &mut Core| {
                    if m.ok.load(Ordering::Relaxed) == 2 {
                        let term = f64::from_bits(m.dac[k].load(Ordering::Relaxed));
                        inject(c, term);
                    }
                    HookAction::Continue
                }),
            );
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
mod tests {
    use super::*;
    use bluebox_mathosc::{band_limited_pair, band_limited_with};

    const N: usize = 1 << 15;
    const WARM: usize = 2048;

    /// A memory image with a synthetic equal-tempered pitch table (A4 = 440 Hz at
    /// semitone 69; not the firmware's) and the given wave numbers.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn mem(waves: [u8; 2]) -> Vec<u32> {
        let mut m = vec![0u32; 0x10000];
        for s in 0..128 {
            let f = 440.0 * 2f64.det_powf((f64::from(s) - 69.0) / 12.0);
            m[addr::PITCH_TABLE + s as usize] =
                (f / 48_000.0 * f64::from(1u32 << 23)).round() as u32;
        }
        m[addr::WAVE[0]] = u32::from(waves[0]);
        m[addr::WAVE[1]] = u32::from(waves[1]);
        m
    }

    fn pitch(semi: f64) -> f64 {
        semi * 256.0
    }

    fn render(o: &mut MathOsc, m: &[u32], n: usize) -> Vec<[f64; 4]> {
        (0..WARM + n).map(|_| o.run(m)).skip(WARM).collect()
    }

    /// The same oscillators with each 192 kHz sub-step's waveform evaluated at sixteen
    /// points (3.072 MHz, identical control values and phase path), brought to the
    /// 192 kHz grid by a long linear-phase low-pass flat far beyond the audio band
    /// (Kaiser β 12, 120 kHz, 513 taps, a delay of exactly four 48 kHz samples), then
    /// through the oscillators' own decimator: the continuous signal's audio band
    /// without the 192 kHz sampling's aliases, aligned with [`MathOsc::run`]'s output.
    /// Osc 3 output only; `o` as for [`MathOsc::run`].
    #[allow(clippy::cast_precision_loss)]
    fn reference(o: &mut MathOsc, m: &[u32], n: usize) -> Vec<f64> {
        const R: usize = 16;
        const TAPS1: usize = 513;
        // Stage-1 delay in 48 kHz samples.
        const DELAY: usize = (TAPS1 - 1) / 2 / (R * OS);
        let (beta, fc, mid) = (
            12.0,
            120_000.0 / (192_000.0 * R as f64),
            (TAPS1 - 1) as f64 / 2.0,
        );
        let mut h: Vec<f64> = (0..TAPS1)
            .map(|i| {
                let t = i as f64 - mid;
                let sinc = if t == 0.0 {
                    2.0 * fc
                } else {
                    (std::f64::consts::TAU * fc * t).det_sin() / (std::f64::consts::PI * t)
                };
                let r = t / mid;
                sinc * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
            })
            .collect();
        let norm: f64 = h.iter().sum();
        for c in &mut h {
            *c /= norm;
        }
        let mut dec = Decimator::new();
        let mut hist = vec![0.0; TAPS1];
        let mut pos = 0;
        let mut out = Vec::new();
        let c = o.ctl;
        let wave = addr::WAVE.map(|a| (m[a] & 0x7F) as u8);
        let fine = |l: &BandLimit| BandLimit {
            pass: l.pass / R as f64,
            stop: l.stop / R as f64,
            max_harmonic: l.max_harmonic,
        };
        // The phase path first: osc 4 unmodulated (run first, as in `run`), osc 3's
        // unwrapped phase at every 192 kHz sub-step.
        let subs = (WARM + n + DELAY) * OS;
        let mut path = Vec::with_capacity(subs + 2);
        let mut incs = Vec::with_capacity(subs + 2);
        let mut unwrapped = o.phase[0];
        path.push(unwrapped);
        incs.push(MathOsc::increment(m, c.pitch[0]));
        for _ in 0..=subs {
            let inc4 = MathOsc::increment(m, c.pitch[1]);
            let p4 = o.phase[1] + inc4;
            o.phase[1] = p4 - p4.floor();
            let m4 = band_limited_with(wave[1], o.phase[1], inc4, &NARROW) * I16_HEADROOM;
            let inc = MathOsc::increment(m, c.fm[0].mul_add(m4, c.pitch[0]));
            unwrapped += inc;
            path.push(unwrapped);
            incs.push(inc);
        }
        let limit = fine(if c.fm[0] == 0.0 { &NARROW } else { &WIDE });
        // Between sub-steps the phase follows a Catmull-Rom curve through them (smooth,
        // through the same points the 192 kHz samples see); the reference then differs
        // from the 192 kHz samples only by what their sampling folds.
        for j in 1..=subs {
            let p0 = path[j.saturating_sub(2)];
            let (p1, p2, p3) = (path[j - 1], path[j], path[j + 1]);
            for i in 1..=R {
                let t = i as f64 / R as f64;
                let (t2, t3) = (t * t, t * t * t);
                let ph = 0.5
                    * (2.0 * p1
                        + (p2 - p0) * t
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t3);
                // The band limit follows the sub-steps' own increments (linearly), so
                // that at the shared points both weigh the harmonics alike.
                let d = (incs[j] - incs[j - 1]).mul_add(t, incs[j - 1]);
                let v = band_limited_with(wave[0], ph - ph.floor(), d / R as f64, &limit)
                    * I16_HEADROOM;
                pos = if pos == 0 { TAPS1 - 1 } else { pos - 1 };
                hist[pos] = v;
            }
            let y: f64 = (0..TAPS1).map(|i| h[i] * hist[(pos + i) % TAPS1]).sum();
            dec.push([y, 0.0, 0.0, 0.0]);
            if j % OS == 0 && j / OS > WARM + DELAY {
                out.push(dec.output()[0]);
            }
        }
        out
    }

    /// The ring-modulated output of osc 3 (the level-scaled DAC2 term, stream 2) with
    /// both oscillators unmodulated in pitch, computed at `R` points per 192 kHz
    /// sub-step: the carrier, the modulator and the firmware's gain law (its clamp
    /// included) all at the fine rate, then [`reference`]'s path to 48 kHz. `o` as for
    /// [`MathOsc::run`].
    #[allow(clippy::cast_precision_loss)]
    fn reference_rm<const R: usize>(o: &MathOsc, m: &[u32], n: usize) -> Vec<f64> {
        // As long in time at every R: a delay of four 48 kHz samples.
        let taps1 = 32 * R + 1;
        let delay = 4;
        let (beta, fc, mid) = (
            12.0,
            120_000.0 / (192_000.0 * R as f64),
            (taps1 - 1) as f64 / 2.0,
        );
        let mut h: Vec<f64> = (0..taps1)
            .map(|i| {
                let t = i as f64 - mid;
                let sinc = if t == 0.0 {
                    2.0 * fc
                } else {
                    (std::f64::consts::TAU * fc * t).det_sin() / (std::f64::consts::PI * t)
                };
                let r = t / mid;
                sinc * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
            })
            .collect();
        let norm: f64 = h.iter().sum();
        for c in &mut h {
            *c /= norm;
        }
        let fine = |l: &BandLimit| BandLimit {
            pass: l.pass / R as f64,
            stop: l.stop / R as f64,
            max_harmonic: l.max_harmonic,
        };
        let (wide, narrow) = (fine(&WIDE), fine(&NARROW));
        let c = o.ctl;
        let wave = addr::WAVE.map(|a| (m[a] & 0x7F) as u8);
        let inc = [0, 1].map(|k| MathOsc::increment(m, c.pitch[k]));
        let mut dec = Decimator::new();
        let mut hist = vec![0.0; taps1];
        let mut pos = 0;
        let mut out = Vec::new();
        let subs = (WARM + n + delay) * OS;
        for j in 1..=subs {
            for i in 1..=R {
                let t = (j - 1) as f64 + i as f64 / R as f64;
                let ph = [0, 1].map(|k| inc[k].mul_add(t, o.phase[k]));
                let v3 =
                    band_limited_with(wave[0], ph[0] - ph[0].floor(), inc[0] / R as f64, &wide)
                        * I16_HEADROOM;
                let m4 =
                    band_limited_with(wave[1], ph[1] - ph[1].floor(), inc[1] / R as f64, &narrow)
                        * I16_HEADROOM;
                pos = if pos == 0 { taps1 - 1 } else { pos - 1 };
                hist[pos] = v3 * 32767.0 * gain(c.level[0], c.rm[0], m4);
            }
            let y: f64 = (0..taps1).map(|i| h[i] * hist[(pos + i) % taps1]).sum();
            dec.push([0.0, 0.0, y, 0.0]);
            if j % OS == 0 && j / OS > WARM + delay {
                out.push(dec.output()[2]);
            }
        }
        out
    }

    /// Ring modulation of osc 3 by osc 4 (the firmware's law, a level modulation
    /// clamped at 0, kept as the firmware has it): the alias of the 192 kHz processing
    /// against the same law evaluated at 3.07 MHz (and, to show that reference has
    /// converged, against 6.14 MHz). Measured (saw near 997 Hz, sine near 1400 Hz):
    /// −137 dBc while the clamp does not act, so the 4× chain itself (band limits,
    /// decimator) adds nothing measurable; −75 dBc for ring modulation alone and
    /// −80 dBc for level ¼ + full ring modulation, where the clamp acts. Its kinks make
    /// harmonics without end, and at 192 kHz those above 164 kHz fold into the audio
    /// band: that is the whole of the deviation from the ideal.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
    fn ring_mod_alias_at_4x() {
        let m = mem([15, 0]);
        let mut worst = [f64::MIN; 2];
        for (name, level, rm) in [
            ("level 1/2 + rm 1/2 (no clamp)", 16384.0, 16384.0),
            ("rm 1 alone (clamped half the time)", 0.0, 32767.0),
            ("level 1/4 + rm 1 (clamped)", 8192.0, 32767.0),
        ] {
            let ctl = Controls {
                pitch: [pitch(83.0 + 0.1), pitch(89.0 - 0.01)],
                rm: [rm, 0.0],
                level: [level, 0.0],
                ..Controls::default()
            };
            let mut a = MathOsc::new(None);
            a.ctl = ctl;
            let x: Vec<f64> = render(&mut a, &m, 4096).iter().map(|r| r[2]).collect();
            let mut b = MathOsc::new(None);
            b.ctl = ctl;
            let r16 = reference_rm::<16>(&b, &m, 4096);
            let r32 = reference_rm::<32>(&b, &m, 4096);
            let (db, conv) = (error_db(&x, &r16), error_db(&r16, &r32));
            let clamped = level < rm;
            worst[usize::from(clamped)] = worst[usize::from(clamped)].max(db);
            println!("ring mod, {name}: alias {db:.1} dBc (reference converged to {conv:.1} dB)");
            assert!(conv < db - 10.0, "the reference is the finer one");
        }
        assert!(worst[0] < -120.0, "without the clamp: {:.1} dBc", worst[0]);
        assert!(
            worst[1] < -90.0,
            "with the clamp (K_flat PolyBLAMP): {:.1} dBc",
            worst[1]
        );
    }

    /// The decimator: flat passband, deep stopband, minimum phase (its group delay at
    /// low frequencies is [`LATENCY`]).
    #[test]
    fn decimator_response() {
        let h = decimator_composite_taps();
        let resp = |f: f64| {
            let w = std::f64::consts::TAU * f / 192_000.0;
            let (mut re, mut im) = (0.0, 0.0);
            for (k, c) in h.iter().enumerate() {
                let (s, co) = (w * k as f64).det_sin_cos();
                re += c * co;
                im -= c * s;
            }
            (re, im)
        };
        let db = |f: f64| {
            let (re, im) = resp(f);
            20.0 * re.det_hypot(im).det_log10()
        };
        let pass = (0..=2000)
            .map(|i| db(f64::from(i) * 10.0).abs())
            .fold(0.0, f64::max);
        let stop = (0..=6800)
            .map(|i| db(28_000.0 + f64::from(i) * 10.0))
            .fold(f64::MIN, f64::max);
        let gd = |f: f64| {
            let (df, a, b) = (1.0, resp(f), resp(f + 1.0));
            let ph = |(re, im): (f64, f64)| im.det_atan2(re);
            let mut d = ph(b) - ph(a);
            d -= std::f64::consts::TAU * (d / std::f64::consts::TAU).round();
            -d / (std::f64::consts::TAU * df / 192_000.0)
        };
        let (g0, g10, g20) = (gd(100.0), gd(10_000.0), gd(19_999.0));
        println!(
            "decimator: passband within {pass:.5} dB, stopband {stop:.1} dB, \
             group delay {g0:.2} / {g10:.2} / {g20:.2} sub-steps at 0.1 / 10 / 20 kHz"
        );
        assert!(pass < 0.01, "{pass} dB");
        assert!(stop < -108.0, "{stop} dB");
        assert!((g0 / OS as f64 - LATENCY).abs() < 0.01, "{g0}");
        assert!(g20 < 40.0, "{g20}");
    }

    /// Error power of `x` against `r` relative to the power of `r`, dB, both first
    /// low-passed to 17.5 kHz (the reference's long decimator is flat only to about
    /// 19.5 kHz). −∞ when there is no signal.
    #[allow(clippy::cast_precision_loss)]
    fn error_db(x: &[f64], r: &[f64]) -> f64 {
        let taps = 401;
        let mid = 200.0;
        let fc = 17_500.0 / 48_000.0;
        let h: Vec<f64> = (0..taps)
            .map(|i| {
                let t = f64::from(i) - mid;
                let sinc = if t == 0.0 {
                    2.0 * fc
                } else {
                    (std::f64::consts::TAU * fc * t).det_sin() / (std::f64::consts::PI * t)
                };
                let q = t / mid;
                sinc * bessel_i0(12.0 * (1.0 - q * q).max(0.0).sqrt()) / bessel_i0(12.0)
            })
            .collect();
        let lp = |v: &[f64]| -> Vec<f64> {
            (taps as usize..v.len())
                .map(|n| (0..taps as usize).map(|i| h[i] * v[n - i]).sum())
                .collect()
        };
        let (a, b) = (lp(x), lp(r));
        let e: f64 = a.iter().zip(&b).map(|(p, q)| (p - q).powi(2)).sum();
        let s: f64 = b.iter().map(|q| q * q).sum();
        if s == 0.0 {
            return f64::NEG_INFINITY;
        }
        10.0 * (e / s).det_log10()
    }

    /// |X(b)|² for b < N/2 (radix-2 FFT).
    #[allow(clippy::cast_precision_loss)]
    fn power_spectrum(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let bits = n.trailing_zeros();
        let mut re: Vec<f64> = (0..n)
            .map(|i| x[i.reverse_bits() >> (usize::BITS - bits)])
            .collect();
        let mut im = vec![0.0; n];
        let mut len = 2;
        while len <= n {
            let w = -std::f64::consts::TAU / len as f64;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (s, c) = (w * k as f64).det_sin_cos();
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
        (0..n / 2).map(|b| re[b] * re[b] + im[b] * im[b]).collect()
    }

    fn alias_db(waves: [u8; 2], ctl: Controls, n: usize) -> f64 {
        let m = mem(waves);
        let mut a = MathOsc::new(None);
        a.ctl = ctl;
        let mut b = MathOsc::new(None);
        b.ctl = ctl;
        let x: Vec<f64> = render(&mut a, &m, n).iter().map(|r| r[0]).collect();
        let r = reference(&mut b, &m, n);
        error_db(&x, &r)
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
    fn unmodulated_families_do_not_alias() {
        let mut worst = f64::MIN;
        for wave in [15u8, 23, 31, 63, 95, 127] {
            for semi in [36.0, 60.0, 84.0, 103.5] {
                let ctl = Controls {
                    pitch: [pitch(semi), pitch(60.0)],
                    ..Controls::default()
                };
                let db = alias_db([wave, 0], ctl, 4096);
                worst = worst.max(db);
                assert!(db < -100.0, "wave {wave} semitone {semi}: {db:.1} dB");
            }
        }
        println!("unmodulated: worst alias {worst:.1} dB");
    }

    /// The audit case: a saw near 997 Hz frequency-modulated by a sine near 1400 Hz at
    /// FM amount 25 (and 10).
    #[test]
    #[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
    fn fm_25_stays_below_minus_85_dbc() {
        let ctl = Controls {
            pitch: [pitch(83.0 + 0.1), pitch(89.0 - 0.01)],
            fm: [25.0 * 163.0, 0.0],
            ..Controls::default()
        };
        let db = alias_db([15, 0], ctl, 4096);
        println!("FM 25 alias {db:.1} dBc");
        let fm10 = alias_db(
            [15, 0],
            Controls {
                fm: [10.0 * 163.0, 0.0],
                ..ctl
            },
            4096,
        );
        println!("FM 10 alias {fm10:.1} dBc");
        assert!(fm10 < -100.0, "{fm10:.1} dB");
        assert!(db < -85.0, "{db:.1} dB");
    }

    #[test]
    fn fm_law_is_the_firmwares() {
        let m = mem([0, 0]);
        // One FM step (163) with a full-scale modulator adds 163/256 semitone to the
        // pitch, which the firmware turns into an increment linearly between the
        // neighbouring semitones' table entries.
        let f0 = MathOsc::increment(&m, pitch(60.0));
        let f1 = MathOsc::increment(&m, 163.0f64.mul_add(1.0, pitch(60.0)));
        let next = MathOsc::increment(&m, pitch(61.0));
        let want = (next - f0).mul_add(163.0 / 256.0, f0);
        assert!((f1 / want - 1.0).abs() < 1e-12, "{f1} vs {want}");
        // The firmware caps the semitone at 126 and never goes below pitch 0.
        let top = MathOsc::increment(&m, pitch(126.5));
        assert_eq!(MathOsc::increment(&m, pitch(140.5)), top);
        assert_eq!(MathOsc::increment(&m, -500.0), MathOsc::increment(&m, 0.0));
    }

    #[test]
    fn ring_mod_is_level_modulation_clamped_at_zero() {
        assert_eq!(gain(0.0, 16384.0, -0.5), 0.0);
        assert_eq!(gain(8192.0, 16384.0, 0.5), 0.5);
        assert_eq!(gain(32767.0, 16384.0, 1.0), 32767.0 / 32768.0);
        // Ring modulation alone: the output follows osc 3 where osc 4 is positive.
        let m = mem([0, 0]);
        let mut o = MathOsc::new(None);
        o.ctl = Controls {
            pitch: [pitch(72.0), pitch(48.0)],
            rm: [32767.0, 0.0],
            ..Controls::default()
        };
        let r = render(&mut o, &m, 4800);
        let (pos, neg): (Vec<&[f64; 4]>, Vec<&[f64; 4]>) = r.iter().partition(|x| x[1] > 0.1);
        let rms =
            |v: &[&[f64; 4]]| (v.iter().map(|x| x[2] * x[2]).sum::<f64>() / v.len() as f64).sqrt();
        let neg: Vec<&[f64; 4]> = neg.into_iter().filter(|x| x[1] < -0.1).collect();
        assert!(rms(&pos) > 3000.0, "{}", rms(&pos));
        assert!(
            rms(&neg) < 0.01 * rms(&pos),
            "{} vs {}",
            rms(&neg),
            rms(&pos)
        );
    }

    /// Depths 71/72 ramp over the 12 kHz period after a change (16 sub-steps), as
    /// the analog destinations do, instead of stepping.
    #[test]
    fn tz_depth_ramps_over_a_control_period() {
        let m = mem([0, 0]);
        let tap = TzTap::new();
        let mut o = MathOsc::new(Some(Arc::clone(&tap)));
        o.ctl.pitch = [pitch(60.0), pitch(50.0)];
        o.run(&m);
        assert_eq!(o.tz[0].value(), 0.0);
        tap.set_depth(2, 16384);
        tap.set_depth(3, -8192);
        let mut seen = Vec::new();
        for _ in 0..5 {
            o.run(&m);
            seen.push((o.tz[0].value(), o.tz[1].value()));
        }
        // Smoothstep S(t) = t²(3 − 2t) on a step from rest: S(0.25) = 5/32, S(0.75) = 27/32.
        assert!((seen[0].0 - 0.5 * (5.0 / 32.0)).abs() < 1e-15, "{seen:?}");
        assert!((seen[2].1 + 0.25 * (27.0 / 32.0)).abs() < 1e-15, "{seen:?}");
        assert_eq!(seen[3], (0.5, -0.25));
        assert_eq!(seen[4], (0.5, -0.25));
    }

    /// Cost of the oscillators per 48 kHz sample with osc 3 and osc 4 frequency-
    /// modulating each other (the most expensive case), at a few pitches; then osc 3
    /// modulated by an unmodulated osc 4, and both unmodulated, for comparison.
    #[test]
    #[ignore = "a benchmark: cargo test --release -p bluebox-board --lib mutual_fm_cost -- --ignored --nocapture"]
    fn mutual_fm_cost() {
        let m = mem([15, 15]);
        let depth = 25.0 * 163.0;
        for (name, fm) in [
            ("mutual FM 25", [depth, depth]),
            ("FM 25 of osc 3", [depth, 0.0]),
            ("unmodulated", [0.0, 0.0]),
        ] {
            let mut total = 0.0;
            for (a, b) in [(36.0, 43.0), (48.0, 55.0), (60.0, 67.0), (72.0, 79.0)] {
                let mut o = MathOsc::new(None);
                o.ctl = Controls {
                    pitch: [pitch(a), pitch(b)],
                    fm,
                    ..Controls::default()
                };
                for _ in 0..4800 {
                    o.run(&m);
                }
                let n = 48_000;
                let t = std::time::Instant::now();
                let mut acc = 0.0;
                for _ in 0..n {
                    acc += o.run(&m)[0];
                }
                let ns = t.elapsed().as_nanos() as f64 / f64::from(n);
                total += ns;
                println!("{name}, saws at semitones {a}/{b}: {ns:.0} ns per sample ({acc:.3})");
            }
            println!("{name}: mean {:.0} ns per sample", total / 4.0);
        }
        let mut d = Decimator::new();
        let t = std::time::Instant::now();
        let mut acc = 0.0;
        for i in 0..48_000 {
            for _ in 0..4 {
                d.push([f64::from(i), 1.0, 2.0, 3.0]);
            }
            acc += d.output()[1];
        }
        println!(
            "decimator {:.0} ns per sample ({acc})",
            t.elapsed().as_nanos() as f64 / 48e3
        );
        for (semi, lim) in [
            (36.0, &WIDE),
            (36.0, &NARROW),
            (72.0, &WIDE),
            (72.0, &NARROW),
        ] {
            let inc = MathOsc::increment(&m, pitch(semi));
            let t = std::time::Instant::now();
            let mut acc = 0.0;
            for i in 0..100_000 {
                acc += band_limited_with(15, f64::from(i) * 0.000_37, inc, lim);
            }
            println!(
                "eval {semi} {:?}: {:.1} ns ({acc:.2})",
                lim.stop * 192e3,
                t.elapsed().as_nanos() as f64 / 1e5
            );
        }
        for semi in [36.0, 72.0] {
            let inc = MathOsc::increment(&m, pitch(semi));
            let t = std::time::Instant::now();
            let mut acc = 0.0;
            for i in 0..100_000 {
                let (w, n) = band_limited_pair(15, f64::from(i) * 0.000_37, inc, &WIDE, &NARROW);
                acc += w + n;
            }
            println!(
                "eval {semi} 80000 + 20000 jointly: {:.1} ns ({acc:.2})",
                t.elapsed().as_nanos() as f64 / 1e5
            );
        }
    }

    /// Linear thru-zero FM (destination 71) on osc 3: the mean frequency stays, so with
    /// carrier and modulator on a common grid every component stays on it; the energy
    /// off the grid is the alias.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
    #[allow(clippy::cast_precision_loss)]
    fn digital_tzfm_71_runs_through_zero_without_aliasing() {
        // Grid g = 3·48000/N (three bins); increments 768·k (7.16) give k·g exactly.
        let g = 3.0 * 48_000.0 / N as f64;
        let mut m = mem([0, 0]);
        let (kc, km) = (1361u32, 1907u32);
        m[addr::PITCH_TABLE + 60] = 768 * kc;
        m[addr::PITCH_TABLE + 61] = 768 * kc;
        m[addr::PITCH_TABLE + 50] = 768 * km;
        m[addr::PITCH_TABLE + 51] = 768 * km;
        let tap = TzTap::new();
        tap.set_depth(2, 16384);
        let mut o = MathOsc::new(Some(Arc::clone(&tap)));
        o.ctl = Controls {
            pitch: [pitch(60.0), pitch(50.0)],
            ..Controls::default()
        };
        // Whole periods only: let the decimator settle, then N samples.
        for _ in 0..N {
            o.run(&m);
        }
        let mut min_phase_step = f64::MAX;
        let x: Vec<f64> = (0..N)
            .map(|_| {
                let before = o.phase[0];
                let r = o.run(&m)[0];
                let mut d = o.phase[0] - before;
                d -= d.round();
                min_phase_step = min_phase_step.min(d);
                r
            })
            .collect();
        assert!(min_phase_step < 0.0, "the phase runs backwards at times");
        // Power per bin (rectangular window: everything is periodic in N).
        let p = power_spectrum(&x);
        let (mut on, mut off) = (0.0, 0.0);
        for (b, &pb) in p.iter().enumerate().skip(1) {
            if b % 3 == 0 {
                on += pb;
            } else {
                off += pb;
            }
        }
        // The lower sideband fc − fm folds to |kc − km|·g.
        let lower = p[3 * (km - kc) as usize];
        let alias = 10.0 * (off / on).det_log10();
        println!("TZFM 71 (depth 0.5): alias {alias:.1} dBc, grid {g:.3} Hz");
        assert!(lower > 1e-3 * on, "sidebands present");
        assert!(alias < -85.0, "{alias:.1} dBc");
    }

    #[test]
    fn sample_table_handles_boundary_phases_without_exploding() {
        let bank = WavetableBank::math();
        let tab = bank.table(0, 0);
        let at_zero = WavetableBank::sample_table(tab, 0.0);
        for ph in [1.0, -1e-17, 1.0 - 1e-16, -1.0, 2.0] {
            let v = WavetableBank::sample_table(tab, ph);
            assert!(v.is_finite(), "non-finite sample at phase {ph}: {v}");
            assert!(
                (v - at_zero).abs() < 1e-4,
                "phase {ph} diverged from phase 0: {v} vs {at_zero}"
            );
        }
        assert_eq!(WavetableBank::sample_table(tab, f64::NAN), 0.0);
    }

    #[test]
    fn decimator_2stage_matches_direct_convolution_and_bypasses_zero_outputs() {
        let comp = decimator_composite_taps();
        let mut dec = Decimator::new();
        let mut hist = vec![[0.0; 4]; comp.len()];
        for n in 0..200 {
            for sub in 0..OS {
                let idx = (n * OS + sub) as f64;
                let x = [
                    (0.11 * idx).det_sin(),
                    (0.23 * idx).det_cos(),
                    if n < 40 { (0.07 * idx).det_sin() } else { 0.0 },
                    if n < 40 { (0.17 * idx).det_cos() } else { 0.0 },
                ];
                dec.push(x);
                hist.rotate_right(1);
                hist[0] = x;
            }
            let got = dec.output_with(n < 40);
            let mut want = [0.0; 4];
            for (c, s) in comp.iter().zip(&hist) {
                for k in 0..4 {
                    want[k] += c * s[k];
                }
            }
            for k in 0..4 {
                assert!(
                    (got[k] - want[k]).abs() < 1e-12,
                    "n={n} stream={k}: got={} want={}",
                    got[k],
                    want[k]
                );
            }
            if n >= 120 {
                assert_eq!(dec.out_active, 0, "streams 2/3 should be bypassed at n={n}");
                assert_eq!(got[2], 0.0);
                assert_eq!(got[3], 0.0);
            }
        }
    }

    #[test]
    fn picard_self_pm_preserves_high_octave_brightness_and_pitch() {
        let m = mem([0, 0]);
        let tap = TzTap::new();
        tap.set_self_depth(2, 16384); // 0.5 self-PM on Osc 3
        let mut o = MathOsc::new(Some(Arc::clone(&tap)));
        o.ctl = Controls {
            pitch: [pitch(96.0), pitch(60.0)], // ~2093 Hz (C7)
            level: [32767.0, 0.0],
            ..Controls::default()
        };
        let out = render(&mut o, &m, 4096);
        let x: Vec<f64> = out.iter().map(|r| r[0]).collect();
        let p = power_spectrum(&x);
        // Fundamental ~2093 Hz -> bin ~179; 2nd harmonic ~4186 Hz -> bin ~357; 3rd ~6279 Hz -> bin ~536
        let peak_near = |f: f64| -> f64 {
            #[allow(clippy::cast_possible_truncation)]
            let b = (f * 4096.0 / 48_000.0).round() as usize;
            p[b.saturating_sub(3)..=(b + 3).min(p.len() - 1)]
                .iter()
                .copied()
                .fold(0.0, f64::max)
        };
        let p1 = peak_near(2093.0);
        let p2 = peak_near(4186.0);
        let p3 = peak_near(6279.0);
        assert!(p1 > 0.0, "fundamental missing");
        // Without the old 6 kHz LP dulling, 2nd & 3rd harmonics of a 2.1 kHz sine under
        // 0.5 Picard self-PM must remain strong (Bessel J2/J3 at beta=0.25*2pi ≈ 1.57).
        assert!(p2 > 0.05 * p1, "2nd harmonic dulled: p2={p2} vs p1={p1}");
        assert!(p3 > 0.01 * p1, "3rd harmonic dulled: p3={p3} vs p1={p1}");
    }

    #[test]
    fn picard_self_pm_non_sine_and_tzfm_zero_crossing_never_collapses_or_spikes() {
        // Sawtooth wavetable (index 0 in Prophet-VS/standard bank; test rich wave 2 & 3)
        // under full self-PM + external cross-TZFM reversing `inc` through 0.
        for wave in [1u8, 2, 3, 20] {
            let m = mem([wave, 0]);
            let tap = TzTap::new();
            tap.set_self_depth(2, 32767); // full 1.0 self-PM on Osc 3
            tap.set_depth(2, 24000); // strong 4->3 cross-TZFM forcing zero crossings
            let mut o = MathOsc::new(Some(Arc::clone(&tap)));
            o.fast = true;
            o.ctl = Controls {
                pitch: [pitch(48.0), pitch(55.0)],
                level: [32767.0, 32767.0],
                ..Controls::default()
            };
            let out = render(&mut o, &m, 4096);
            let x: Vec<f64> = out.iter().map(|r| r[0]).collect();
            assert!(x.iter().all(|v| v.is_finite()));
            let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
            assert!(
                rms > 0.15,
                "wave={wave}: self-PM + cross-TZFM collapsed output (rms={rms:.4})"
            );
            // Check 4th difference stays bounded (no violent MIP-0 or DC-collapse spikes).
            let d4 = (x
                .windows(5)
                .map(|w| (w[4] - 4.0 * w[3] + 6.0 * w[2] - 4.0 * w[1] + w[0]).powi(2))
                .sum::<f64>()
                / (x.len() - 4) as f64)
                .sqrt()
                / 16.0;
            assert!(
                d4 < 0.08,
                "wave={wave}: excessive high-frequency aliasing/glitches (d4={d4:.5})"
            );
        }
    }

    #[test]
    fn lfo_dest69_keeps_mathosc_4x_warm_when_osc34_level_is_zero() {
        let mut m = mem([1, 1]);
        // LFO1 destination (param 43) = Dest 69 (FM 3->1), while Osc 3 & 4 levels are 0.
        m[tzfm::addr::PARAMS as usize + 43] = 69;
        let tap = TzTap::new();
        let mut o = MathOsc::new(Some(Arc::clone(&tap)));
        o.fast = true;
        o.ctl = Controls {
            pitch: [pitch(60.0), pitch(60.0)],
            level: [0.0, 0.0],
            ..Controls::default()
        };
        // First activate 4× mode via a brief non-zero depth, then dwell at depth 0 for 200 frames
        // (> dec_warm = 53 frames) as an LFO/Env would during zero crossings.
        tap.set_depth(0, 16000);
        let _ = render(&mut o, &m, 16);
        tap.set_depth(0, 0);
        let _ = render(&mut o, &m, 200);
        assert!(
            o.last_sub_v.is_some(),
            "MathOsc dropped out of 4× mode while LFO1 targeted Dest 69, freezing TzUpsampler hist_4x"
        );
    }

    #[test]
    fn mutual_digital_cross_tzfm_never_locks_up() {
        for (w1, w2) in [(0u8, 0u8), (1, 1), (2, 2), (2, 1), (3, 2)] {
            let m = mem([w1, w2]);
            for &(p1, p2) in &[(48.0, 48.0), (48.0, 48.2), (48.0, 55.0)] {
                for &d2 in &[11_263i32, 17_151, 25_087, 32_767] {
                    let tap = TzTap::new();
                    tap.set_depth(2, d2); // 4 -> 3
                    tap.set_depth(3, 17_151); // 3 -> 4 (+67)
                    let mut o = MathOsc::new(Some(Arc::clone(&tap)));
                    o.ctl = Controls {
                        pitch: [pitch(p1), pitch(p2)],
                        level: [32767.0, 32767.0],
                        ..Controls::default()
                    };
                    let out = render(&mut o, &m, 9600);
                    let tail = &out[4800..];
                    for ch in 0..2 {
                        let mean = tail.iter().map(|r| r[ch]).sum::<f64>() / tail.len() as f64;
                        let rms = (tail.iter().map(|r| (r[ch] - mean).powi(2)).sum::<f64>()
                            / tail.len() as f64)
                            .sqrt();
                        assert!(
                            rms > 0.15,
                            "w=({w1},{w2}) p=({p1},{p2}) d2={d2} ch={ch}: digital cross-TZFM locked up (rms={rms:.4})"
                        );
                    }
                }
            }
        }
    }
}
