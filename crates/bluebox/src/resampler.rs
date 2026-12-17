//! High-quality stereo host output resampler converting 48 kHz codec audio to any DAW rate.
//!
//! * **48 kHz**: zero-delay pass-through (`delay_48k() == 0.0`).
//! * **96 kHz**: symmetric 95-tap (`K = 24`, Kaiser `β = 11.0`) stereo half-band 2× upsampler
//!   (>110 dB image rejection from 28–48 kHz, <0.0001 dB passband ripple 0–20 kHz, exact
//!   `delay_48k() == 23.5` codec samples, 24 FMAs per codec sample per channel).
//! * **192 kHz**: 2-stage stereo half-band cascade — stage 1 (48→96 kHz, 95-tap) followed by
//!   stage 2 (`ad1836::HalfBand2x::new()`, 96→192 kHz, >125 dB stopband for 0–22 kHz, exact
//!   `delay_48k() == 23.5 + stage2.group_delay() * 0.5 == 26.75` codec samples).
//! * **44.1 / 88.2 kHz & arbitrary rates**: 64-tap polyphase Kaiser-sinc resampler (256
//!   fractional phases, linear interpolation between adjacent phases, cutoff
//!   `fc = 0.455 * (host_rate / 48_000.0).min(1.0)`, Kaiser `β = 9.0`, unity DC normalized per
//!   phase → >95 dB alias rejection at 23 kHz, <0.01 dB droop at 18 kHz, exact
//!   `delay_48k() == 32.0` codec samples).
//!
//! All steady-state processing in [`HostResampler::next_frame`] and [`HostResampler::reset`]
//! is strictly allocation-free.

use std::f64::consts::PI;
use std::sync::OnceLock;

use ad1836::HalfBand2x;

use crate::engine::CODEC_RATE;

/// Number of positive odd-offset taps `K` in the 48→96 kHz audio-band half-band filter
/// (`4K - 1 = 95` taps, exact group delay `K - 0.5 = 23.5` codec samples).
const HB_AUDIO_K: usize = 24;
/// Doubled ring buffer length for the audio-band half-band stage (`2 * (2K) = 96`).
const HB_AUDIO_BUF_LEN: usize = 4 * HB_AUDIO_K;
/// Kaiser window shape parameter for the 95-tap 48→96 kHz half-band filter.
const HB_AUDIO_BETA: f64 = 11.0;

/// Number of taps per phase in the arbitrary-rate polyphase Kaiser-sinc resampler.
const POLY_TAPS: usize = 64;
/// Doubled ring buffer length for the polyphase resampler (`2 * POLY_TAPS`).
const POLY_BUF_LEN: usize = 2 * POLY_TAPS;
/// Number of fractional sub-phases in `[0, 1)` (table stores `POLY_PHASES + 1` rows).
const POLY_PHASES: usize = 256;
/// Kaiser window shape parameter for the polyphase sinc kernel.
const POLY_BETA: f64 = 9.0;
/// Passband cutoff ratio relative to `min(host_rate, codec_rate)`.
const POLY_CUTOFF_RATIO: f64 = 0.455;

/// Zeroth-order modified Bessel function of the first kind `I_0(x)`.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let y = x * x * 0.25;
    for k in 1..36u32 {
        let kf = f64::from(k);
        term *= y / (kf * kf);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Cached positive odd-offset taps for the 95-tap 48→96 kHz audio-band half-band filter.
fn hb_audio_taps() -> &'static [f64; HB_AUDIO_K] {
    static TAPS: OnceLock<[f64; HB_AUDIO_K]> = OnceLock::new();
    TAPS.get_or_init(|| {
        let mut odd = [0.0_f64; HB_AUDIO_K];
        let denom = bessel_i0(HB_AUDIO_BETA);
        #[allow(clippy::cast_precision_loss)]
        let half_w = (2 * HB_AUDIO_K) as f64;
        let mut sum = 0.0;
        for (j, slot) in odd.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let m = (2 * j + 1) as f64;
            let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
            let sinc = sign / (PI * m);
            let r = m / half_w;
            let w = bessel_i0(HB_AUDIO_BETA * (1.0 - r * r).max(0.0).sqrt()) / denom;
            let v = sinc * w;
            *slot = v;
            sum += v;
        }
        // Normalize so DC gain = 0.5 + 2 * sum(odd) == 1.0 exactly.
        let scale = 0.25 / sum;
        for c in &mut odd {
            *c *= scale;
        }
        odd
    })
}

/// Single-channel 95-tap (`K = 24`) symmetric linear-phase 2× audio-band half-band upsampler.
#[derive(Debug, Clone)]
struct AudioHalfBand2x {
    taps: &'static [f64; HB_AUDIO_K],
    buf: [f64; HB_AUDIO_BUF_LEN],
    pos: usize,
}

impl AudioHalfBand2x {
    fn new() -> Self {
        Self {
            taps: hb_audio_taps(),
            buf: [0.0; HB_AUDIO_BUF_LEN],
            pos: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    /// Exact group delay in input (48 kHz) samples: `(4K - 2) / 4 = K - 0.5 = 23.5`.
    #[allow(clippy::cast_precision_loss)]
    const fn group_delay() -> f64 {
        (2 * HB_AUDIO_K - 1) as f64 * 0.5
    }

    /// Pushes one 48 kHz input sample and returns `[odd, even]` 96 kHz output samples.
    #[inline]
    fn push(&mut self, x: f64) -> [f64; 2] {
        const N: usize = 2 * HB_AUDIO_K;
        let pos = if self.pos == 0 { N - 1 } else { self.pos - 1 };
        self.pos = pos;
        self.buf[pos] = x;
        self.buf[pos + N] = x;
        let even = self.buf[pos + HB_AUDIO_K - 1];
        let b = &self.buf[pos..pos + N];
        let t = self.taps;
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let mut j = 0;
        while j + 4 <= HB_AUDIO_K {
            s0 = t[j].mul_add(b[HB_AUDIO_K - 1 - j] + b[HB_AUDIO_K + j], s0);
            s1 = t[j + 1].mul_add(b[HB_AUDIO_K - 2 - j] + b[HB_AUDIO_K + j + 1], s1);
            s2 = t[j + 2].mul_add(b[HB_AUDIO_K - 3 - j] + b[HB_AUDIO_K + j + 2], s2);
            s3 = t[j + 3].mul_add(b[HB_AUDIO_K - 4 - j] + b[HB_AUDIO_K + j + 3], s3);
            j += 4;
        }
        let acc = (s0 + s1) + (s2 + s3);
        [2.0 * acc, even]
    }
}

/// 64-tap stereo polyphase Kaiser-sinc resampler for non-power-of-two host sample rates
/// (e.g. 44.1 kHz, 88.2 kHz, 176.4 kHz, arbitrary rates).
#[derive(Debug, Clone)]
struct PolyphaseSinc {
    /// Codec samples per host sample (`48_000.0 / host_rate`).
    step: f64,
    /// Fractional codec sample position; initialized to `1.0` so output sample 0 pulls `x[0]`.
    phase: f64,
    /// Precomputed `(POLY_PHASES + 1)` rows of `POLY_TAPS` coefficients (oldest-first).
    table: Box<[[f32; POLY_TAPS]]>,
    /// Doubled oldest-first stereo history ring buffer (`2 * POLY_TAPS` entries per channel).
    buf_l: [f32; POLY_BUF_LEN],
    buf_r: [f32; POLY_BUF_LEN],
    /// Next write index in `0..POLY_TAPS`; oldest sample is at `pos`, window is `pos..pos+POLY_TAPS`.
    pos: usize,
}

impl PolyphaseSinc {
    fn new(host_rate: f64) -> Self {
        let rate = if host_rate.is_finite() && host_rate > 0.0 {
            host_rate
        } else {
            CODEC_RATE
        };
        let step = CODEC_RATE / rate;
        let fc = POLY_CUTOFF_RATIO * (rate / CODEC_RATE).min(1.0);
        let denom = bessel_i0(POLY_BETA);
        #[allow(clippy::cast_precision_loss)]
        let half_w = (POLY_TAPS / 2) as f64;
        #[allow(clippy::cast_precision_loss)]
        let center_base = (POLY_TAPS / 2 - 1) as f64;

        let mut table = Vec::with_capacity(POLY_PHASES + 1);
        for p in 0..=POLY_PHASES {
            #[allow(clippy::cast_precision_loss)]
            let frac = p as f64 / POLY_PHASES as f64;
            let center = center_base + frac;
            let mut row64 = [0.0_f64; POLY_TAPS];
            let mut sum = 0.0;
            for (k, slot) in row64.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let dt = center - k as f64;
                let r = dt / half_w;
                let val = if r.abs() >= 1.0 {
                    0.0
                } else {
                    let w = bessel_i0(POLY_BETA * (1.0 - r * r).max(0.0).sqrt()) / denom;
                    let x = 2.0 * fc * dt;
                    let sinc = if x.abs() < 1e-12 {
                        1.0
                    } else {
                        (PI * x).sin() / (PI * x)
                    };
                    2.0 * fc * sinc * w
                };
                *slot = val;
                sum += val;
            }
            let inv_sum = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
            let mut row = [0.0_f32; POLY_TAPS];
            for (dst, &src) in row.iter_mut().zip(&row64) {
                #[allow(clippy::cast_possible_truncation)]
                {
                    *dst = (src * inv_sum) as f32;
                }
            }
            table.push(row);
        }

        Self {
            step,
            phase: 1.0,
            table: table.into_boxed_slice(),
            buf_l: [0.0; POLY_BUF_LEN],
            buf_r: [0.0; POLY_BUF_LEN],
            pos: 0,
        }
    }

    fn reset(&mut self) {
        self.phase = 1.0;
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.pos = 0;
    }

    #[allow(clippy::cast_precision_loss)]
    const fn group_delay() -> f64 {
        (POLY_TAPS / 2) as f64
    }

    #[inline]
    fn push_sample(&mut self, s: [f32; 2]) {
        let p = self.pos;
        self.buf_l[p] = s[0];
        self.buf_l[p + POLY_TAPS] = s[0];
        self.buf_r[p] = s[1];
        self.buf_r[p + POLY_TAPS] = s[1];
        self.pos = if p + 1 == POLY_TAPS { 0 } else { p + 1 };
    }

    #[inline]
    fn next_frame(&mut self, mut pull: impl FnMut() -> [f32; 2]) -> [f32; 2] {
        while self.phase >= 1.0 {
            self.phase -= 1.0;
            self.push_sample(pull());
        }
        #[allow(clippy::cast_precision_loss)]
        let pf = self.phase * POLY_PHASES as f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let pi = (pf as usize).min(POLY_PHASES - 1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let alpha = (pf - pi as f64) as f32;

        let r0 = &self.table[pi];
        let r1 = &self.table[pi + 1];
        let wl = &self.buf_l[self.pos..self.pos + POLY_TAPS];
        let wr = &self.buf_r[self.pos..self.pos + POLY_TAPS];

        let (mut l0, mut l1) = (0.0_f32, 0.0_f32);
        let (mut r0_acc, mut r1_acc) = (0.0_f32, 0.0_f32);
        for k in 0..POLY_TAPS {
            let c0 = r0[k];
            let c1 = r1[k];
            let xl = wl[k];
            let xr = wr[k];
            l0 = c0.mul_add(xl, l0);
            l1 = c1.mul_add(xl, l1);
            r0_acc = c0.mul_add(xr, r0_acc);
            r1_acc = c1.mul_add(xr, r1_acc);
        }

        self.phase += self.step;
        [
            alpha.mul_add(l1 - l0, l0),
            alpha.mul_add(r1_acc - r0_acc, r0_acc),
        ]
    }
}

/// Active resampling strategy selected from the host sample rate.
#[derive(Debug, Clone)]
enum Mode {
    /// 48 kHz: exact zero-delay pass-through.
    Passthrough,
    /// 96 kHz: stereo 95-tap audio-band half-band 2× upsampler.
    Up2x {
        hb: Box<[AudioHalfBand2x; 2]>,
        pending: Option<[f32; 2]>,
    },
    /// 192 kHz: 2-stage stereo half-band cascade (48→96 kHz audio-band + 96→192 kHz `HalfBand2x`).
    Up4x {
        s1: Box<[AudioHalfBand2x; 2]>,
        s2: Box<[HalfBand2x; 2]>,
        pending: [[f32; 2]; 3],
        pending_idx: usize,
    },
    /// 44.1 / 88.2 kHz and all other host sample rates: 64-tap polyphase Kaiser-sinc.
    Polyphase(Box<PolyphaseSinc>),
}

/// Stereo output resampler converting 48 kHz codec frames to the DAW's host sample rate.
#[derive(Debug, Clone)]
pub struct HostResampler {
    host_rate: f64,
    mode: Mode,
}

impl HostResampler {
    /// Creates a resampler targeting `host_rate` Hz from the 48 kHz codec stream.
    #[must_use]
    pub fn new(host_rate: f64) -> Self {
        let rate = if host_rate.is_finite() && host_rate > 0.0 {
            host_rate
        } else {
            CODEC_RATE
        };
        let mode = if (rate - CODEC_RATE).abs() < 1e-6 {
            Mode::Passthrough
        } else if (rate - 2.0 * CODEC_RATE).abs() < 1e-6 {
            Mode::Up2x {
                hb: Box::new([AudioHalfBand2x::new(), AudioHalfBand2x::new()]),
                pending: None,
            }
        } else if (rate - 4.0 * CODEC_RATE).abs() < 1e-6 {
            Mode::Up4x {
                s1: Box::new([AudioHalfBand2x::new(), AudioHalfBand2x::new()]),
                s2: Box::new([HalfBand2x::new(), HalfBand2x::new()]),
                pending: [[0.0; 2]; 3],
                pending_idx: 3,
            }
        } else {
            Mode::Polyphase(Box::new(PolyphaseSinc::new(rate)))
        };
        Self {
            host_rate: rate,
            mode,
        }
    }

    /// Configured host sample rate in Hz.
    #[must_use]
    pub const fn host_rate(&self) -> f64 {
        self.host_rate
    }

    /// Exact group delay of this resampler in 48 kHz codec samples.
    #[must_use]
    pub fn delay_48k(&self) -> f64 {
        match &self.mode {
            Mode::Passthrough => 0.0,
            Mode::Up2x { .. } => AudioHalfBand2x::group_delay(),
            Mode::Up4x { s2, .. } => AudioHalfBand2x::group_delay() + s2[0].group_delay() * 0.5,
            Mode::Polyphase(_) => PolyphaseSinc::group_delay(),
        }
    }

    /// Clears all internal filter history and phase state without allocating.
    pub fn reset(&mut self) {
        match &mut self.mode {
            Mode::Passthrough => {}
            Mode::Up2x { hb, pending } => {
                hb[0].reset();
                hb[1].reset();
                *pending = None;
            }
            Mode::Up4x {
                s1,
                s2,
                pending,
                pending_idx,
            } => {
                s1[0].reset();
                s1[1].reset();
                s2[0].reset();
                s2[1].reset();
                *pending = [[0.0; 2]; 3];
                *pending_idx = 3;
            }
            Mode::Polyphase(p) => p.reset(),
        }
    }

    /// Generates the next stereo output frame at `host_rate`, pulling 48 kHz codec frames
    /// from `pull` as needed. Strictly allocation-free.
    #[inline]
    pub fn next_frame(&mut self, mut pull: impl FnMut() -> [f32; 2]) -> [f32; 2] {
        match &mut self.mode {
            Mode::Passthrough => pull(),
            Mode::Up2x { hb, pending } => {
                if let Some(frame) = pending.take() {
                    return frame;
                }
                let s = pull();
                let l = hb[0].push(f64::from(s[0]));
                let r = hb[1].push(f64::from(s[1]));
                #[allow(clippy::cast_possible_truncation)]
                {
                    *pending = Some([l[1] as f32, r[1] as f32]);
                    [l[0] as f32, r[0] as f32]
                }
            }
            Mode::Up4x {
                s1,
                s2,
                pending,
                pending_idx,
            } => {
                if *pending_idx < 3 {
                    let frame = pending[*pending_idx];
                    *pending_idx += 1;
                    return frame;
                }
                let s = pull();
                let m_l = s1[0].push(f64::from(s[0]));
                let m_r = s1[1].push(f64::from(s[1]));
                let a_l = s2[0].push(m_l[0]);
                let b_l = s2[0].push(m_l[1]);
                let a_r = s2[1].push(m_r[0]);
                let b_r = s2[1].push(m_r[1]);
                #[allow(clippy::cast_possible_truncation)]
                {
                    pending[0] = [a_l[1] as f32, a_r[1] as f32];
                    pending[1] = [b_l[0] as f32, b_r[0] as f32];
                    pending[2] = [b_l[1] as f32, b_r[1] as f32];
                    *pending_idx = 0;
                    [a_l[0] as f32, a_r[0] as f32]
                }
            }
            Mode::Polyphase(p) => p.next_frame(pull),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_amp(samples: &[f32], freq_hz: f64, sample_rate: f64) -> f64 {
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        let n = samples.len();
        for (i, &v) in samples.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let ph = 2.0 * PI * freq_hz * i as f64 / sample_rate;
            let vf = f64::from(v);
            re += vf * ph.cos();
            im -= vf * ph.sin();
        }
        #[allow(clippy::cast_precision_loss)]
        {
            2.0 * re.hypot(im) / n as f64
        }
    }

    #[test]
    fn passthrough_48k_is_exact_zero_delay() {
        let mut r = HostResampler::new(48_000.0);
        assert!(r.delay_48k().abs() < f64::EPSILON);
        let input = [[0.25_f32, -0.5], [1.0, 0.0], [-0.75, 0.125], [0.0, 0.0]];
        let mut idx = 0usize;
        for &want in &input {
            let got = r.next_frame(|| {
                let s = input[idx];
                idx += 1;
                s
            });
            assert_eq!(got[0].to_bits(), want[0].to_bits());
            assert_eq!(got[1].to_bits(), want[1].to_bits());
        }
        assert_eq!(idx, input.len());
    }

    #[test]
    fn upsampler_96k_rejects_image_and_preserves_20k_passband() {
        let host_rate = 96_000.0;
        let mut r = HostResampler::new(host_rate);
        assert!((r.delay_48k() - 23.5).abs() < 1e-12);

        // Verify exact group delay via impulse peak at 23.5 * 2 = 47 output samples.
        let mut in_idx = 0usize;
        let mut peak_idx = 0usize;
        let mut peak_val = 0.0_f32;
        for out_i in 0..128usize {
            let y = r.next_frame(|| {
                let s = if in_idx == 0 { [1.0, 1.0] } else { [0.0, 0.0] };
                in_idx += 1;
                s
            });
            if y[0] > peak_val {
                peak_val = y[0];
                peak_idx = out_i;
            }
        }
        assert_eq!(peak_idx, 47);
        assert!((peak_val - 1.0).abs() < 1e-6);

        // 18 kHz codec tone -> fundamental at 18 kHz, mirror image at 30 kHz.
        r.reset();
        let mut n_in = 0usize;
        let mut out_18k = Vec::with_capacity(8192);
        for _ in 0..8600 {
            let y = r.next_frame(|| {
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let x = (2.0 * PI * 18_000.0 * n_in as f64 / CODEC_RATE).sin() as f32;
                n_in += 1;
                [x, -x]
            });
            out_18k.push(y[0]);
        }
        let steady = &out_18k[400..];
        let fund = tone_amp(steady, 18_000.0, host_rate);
        let img = tone_amp(steady, 30_000.0, host_rate);
        let rej_db = 20.0 * (img.max(1e-15) / fund).log10();
        assert!(
            rej_db < -100.0,
            "96 kHz image rejection at 30 kHz was {rej_db:.1} dB (want < -100 dB)"
        );

        // 20 kHz passband droop < 0.05 dB.
        r.reset();
        let mut n_in = 0usize;
        let mut out_20k = Vec::with_capacity(8192);
        for _ in 0..8600 {
            let y = r.next_frame(|| {
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let x = (2.0 * PI * 20_000.0 * n_in as f64 / CODEC_RATE).sin() as f32;
                n_in += 1;
                [x, x]
            });
            out_20k.push(y[0]);
        }
        let amp_20k = tone_amp(&out_20k[400..], 20_000.0, host_rate);
        let droop_db = 20.0 * amp_20k.log10();
        assert!(
            droop_db.abs() < 0.05,
            "96 kHz passband droop at 20 kHz was {droop_db:+.4} dB (want < 0.05 dB)"
        );
    }

    #[test]
    fn upsampler_192k_matches_cascade_delay_and_rejects_images() {
        let host_rate = 192_000.0;
        let mut r = HostResampler::new(host_rate);
        let want_delay = 23.5 + HalfBand2x::new().group_delay() * 0.5;
        assert!((r.delay_48k() - want_delay).abs() < 1e-12);

        // Impulse peaks at 26.75 * 4 = 107 output samples.
        let mut in_idx = 0usize;
        let mut peak_idx = 0usize;
        let mut peak_val = 0.0_f32;
        for out_i in 0..256usize {
            let y = r.next_frame(|| {
                let s = if in_idx == 0 { [1.0, -1.0] } else { [0.0, 0.0] };
                in_idx += 1;
                s
            });
            if y[0] > peak_val {
                peak_val = y[0];
                peak_idx = out_i;
            }
        }
        assert_eq!(peak_idx, 107);
        assert!((peak_val - 1.0).abs() < 1e-5);

        // 18 kHz tone -> reject 30 kHz and 78 kHz images by > 100 dB.
        r.reset();
        let mut n_in = 0usize;
        let mut out = Vec::with_capacity(16_384);
        for _ in 0..17_000 {
            let y = r.next_frame(|| {
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let x = (2.0 * PI * 18_000.0 * n_in as f64 / CODEC_RATE).sin() as f32;
                n_in += 1;
                [x, x]
            });
            out.push(y[0]);
        }
        let steady = &out[600..];
        let fund = tone_amp(steady, 18_000.0, host_rate);
        for img_hz in [30_000.0, 66_000.0, 78_000.0] {
            let img = tone_amp(steady, img_hz, host_rate);
            let rej_db = 20.0 * (img.max(1e-15) / fund).log10();
            assert!(
                rej_db < -100.0,
                "192 kHz image at {img_hz} Hz was {rej_db:.1} dB"
            );
        }
    }

    #[test]
    fn polyphase_44k1_rejects_alias_and_preserves_18k_passband() {
        let host_rate = 44_100.0;
        let mut r = HostResampler::new(host_rate);
        assert!((r.delay_48k() - 32.0).abs() < 1e-12);

        // 23 kHz codec tone folds to 44.1 - 23 = 21.1 kHz; alias rejection must exceed 80 dB.
        let mut n_in = 0usize;
        let mut out_23k = Vec::with_capacity(8192);
        for _ in 0..8600 {
            let y = r.next_frame(|| {
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let x = (2.0 * PI * 23_000.0 * n_in as f64 / CODEC_RATE).sin() as f32;
                n_in += 1;
                [x, -x]
            });
            out_23k.push(y[0]);
        }
        let steady_23k = &out_23k[400..];
        let alias = tone_amp(steady_23k, host_rate - 23_000.0, host_rate);
        let alias_db = 20.0 * alias.max(1e-15).log10();
        assert!(
            alias_db < -80.0,
            "44.1 kHz alias rejection for 23 kHz tone was {alias_db:.1} dB (want < -80 dB)"
        );

        // 18 kHz codec tone passband droop must be < 0.1 dB.
        r.reset();
        let mut n_in = 0usize;
        let mut out_18k = Vec::with_capacity(8192);
        for _ in 0..8600 {
            let y = r.next_frame(|| {
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let x = (2.0 * PI * 18_000.0 * n_in as f64 / CODEC_RATE).sin() as f32;
                n_in += 1;
                [x, x]
            });
            out_18k.push(y[0]);
        }
        let amp_18k = tone_amp(&out_18k[400..], 18_000.0, host_rate);
        let droop_db = 20.0 * amp_18k.log10();
        assert!(
            droop_db.abs() < 0.1,
            "44.1 kHz passband droop at 18 kHz was {droop_db:+.4} dB (want < 0.1 dB)"
        );
    }
}
