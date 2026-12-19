//! The converters' sample-level behaviour: DAC (de-emphasis, volume ramp, mute,
//! interpolation, full scale, offset, distortion, noise) and ADC (input selection, PGA,
//! full scale, overload, decimation, high-pass filter, peak detectors, mute).

use bluebox_math::Det as _;
use std::f64::consts::SQRT_2;

use crate::dsp::iir::{deemphasis_filter, high_pass};
use crate::dsp::{Clipper, Decimator, FirstOrder, Gaussian, Interpolator, Oversampling};
use crate::regs::{Adc2Input, Deemphasis, Registers};

/// Analog parameters of the converters. [`AnalogParams::typical`] (the default) uses
/// the data sheet's typical figures (Table 2, AD1836AAS grade);
/// [`AnalogParams::ideal`] turns noise, offset and distortion off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalogParams {
    /// DAC differential full-scale output, V rms (Table 2: 2.0 V rms, ±1.4 V per pin).
    pub dac_full_scale_vrms: f64,
    /// DAC differential output offset, V (Table 2: 15/55/95 mV min/typ/max).
    pub dac_offset_v: f64,
    /// DAC output noise in `noise_bandwidth_hz`, dB re full scale (Table 2: dynamic
    /// range 105 dB unweighted). `f64::NEG_INFINITY` disables it.
    pub dac_noise_dbfs: f64,
    /// DAC third harmonic at 0 dB FS, dB re the fundamental. `f64::NEG_INFINITY`
    /// disables it.
    pub dac_h3_dbc: f64,
    /// ADC differential full-scale input, V rms (Table 2: 2.18 V rms = 6.16 V p-p).
    pub adc_full_scale_vrms: f64,
    /// ADC input offset, V (Table 2: ±10 mV max, 0 typ).
    pub adc_offset_v: f64,
    /// ADC input-referred noise in `noise_bandwidth_hz`, dB re full scale (Table 2:
    /// dynamic range 102 dB unweighted). `f64::NEG_INFINITY` disables it.
    pub adc_noise_dbfs: f64,
    /// ADC third harmonic at 0 dB FS, dB re the fundamental.
    pub adc_h3_dbc: f64,
    /// Bandwidth the noise figures refer to, Hz (Table 1: 20 Hz–20 kHz).
    pub noise_bandwidth_hz: f64,
}

impl AnalogParams {
    /// Typical figures from data sheet Table 2.
    ///
    /// The third-harmonic levels are chosen so that THD + N comes out at the typical
    /// value together with the noise: DAC −95 dB at 0 dB FS with −105 dB noise leaves
    /// −95.5 dB of distortion; ADC −92 dB at −1 dB FS with −101 dB noise (re signal)
    /// leaves −92.6 dB at −1 dB FS, i.e. −90.6 dB at 0 dB FS for a cubic term.
    #[must_use]
    pub const fn typical() -> Self {
        Self {
            dac_full_scale_vrms: 2.0,
            dac_offset_v: 0.055,
            dac_noise_dbfs: -105.0,
            dac_h3_dbc: -95.5,
            adc_full_scale_vrms: 2.18,
            adc_offset_v: 0.0,
            adc_noise_dbfs: -102.0,
            adc_h3_dbc: -90.6,
            noise_bandwidth_hz: 20_000.0,
        }
    }

    /// No noise, offset or distortion; full scales as typical.
    #[must_use]
    pub const fn ideal() -> Self {
        Self {
            dac_offset_v: 0.0,
            dac_noise_dbfs: f64::NEG_INFINITY,
            dac_h3_dbc: f64::NEG_INFINITY,
            adc_offset_v: 0.0,
            adc_noise_dbfs: f64::NEG_INFINITY,
            adc_h3_dbc: f64::NEG_INFINITY,
            ..Self::typical()
        }
    }

    /// DAC peak output for a full-scale digital sine, V.
    #[must_use]
    pub fn dac_full_scale_peak(&self) -> f64 {
        self.dac_full_scale_vrms * SQRT_2
    }

    /// ADC input that reads as digital full scale, V peak.
    #[must_use]
    pub fn adc_full_scale_peak(&self) -> f64 {
        self.adc_full_scale_vrms * SQRT_2
    }

    /// Noise standard deviation for white noise at `rate_hz` whose share in
    /// `noise_bandwidth_hz` is `dbfs` below a full-scale sine of `fs_vrms`.
    fn sigma(&self, dbfs: f64, fs_vrms: f64, rate_hz: f64) -> f64 {
        if dbfs == f64::NEG_INFINITY {
            return 0.0;
        }
        let band = fs_vrms * 10f64.det_powf(dbfs / 20.0);
        band * (0.5 * rate_hz / self.noise_bandwidth_hz).max(1.0).sqrt()
    }
}

impl Default for AnalogParams {
    fn default() -> Self {
        Self::typical()
    }
}

/// Cubic coefficient giving a third harmonic of `dbc` re the fundamental at amplitude 1
/// (`x + k·x³` with `k/4 = 10^(dbc/20)`).
fn cubic(dbc: f64) -> f64 {
    if dbc == f64::NEG_INFINITY {
        0.0
    } else {
        4.0 * 10f64.det_powf(dbc / 20.0)
    }
}

/// One oversampled sample of the analog inputs, differential volts.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AnalogIn {
    /// ADC1 left/right (`ADC1INxP` − `ADC1INxN`).
    pub adc1: [f64; 2],
    /// ADC2 left/right: the differential input in direct and differential-PGA modes,
    /// MUX input 0 (relative to VREF) in single-ended MUX/PGA mode.
    pub adc2: [f64; 2],
    /// ADC2 left/right MUX input 1 (single-ended MUX/PGA mode only).
    pub adc2_mux1: [f64; 2],
}

/// Full-scale code of a 24-bit word.
const FS_CODE: f64 = 8_388_608.0;
/// Volume steps (0–1023 → gain 0–1).
const VOL_STEPS: f64 = 1023.0;

/// Converts a 24-bit two's-complement word to a fraction of full scale.
#[must_use]
pub fn word_to_unit(w: i32) -> f64 {
    f64::from(w) / FS_CODE
}

/// Rounds a fraction of full scale to a saturated 24-bit word.
#[must_use]
pub fn unit_to_word(x: f64) -> i32 {
    (x * FS_CODE).round().clamp(-FS_CODE, FS_CODE - 1.0) as i32
}

/// Cache key for precomputed DAC transcendentals (`fs_peak`, `k3`, `sigma`, `sigma_1x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DacCacheKey {
    fs_vrms: u64,
    noise_dbfs: u64,
    h3_dbc: u64,
    noise_bw: u64,
    rate_hz: u64,
}

/// The six DAC channels from serial word to analog voltage.
#[derive(Debug, Clone)]
pub(crate) struct DacPath {
    interp: Vec<Interpolator>,
    deemph_sel: Deemphasis,
    deemph: [FirstOrder; 6],
    gain: [f64; 6],
    noise: Vec<Gaussian>,
    buf: Vec<f64>,
    /// Gain change per sample while ramping.
    ramp: f64,
    /// Use fast SIMD-pipelined FIR and zero-transcendental white noise.
    fast_dsp: bool,
    /// Enabled-channel bitmask (bits 0..6 for `[1L, 1R, 2L, 2R, 3L, 3R]`, default `0x3F`).
    channel_mask: u8,
    /// When `true`, DAC1 L/R (`ch = 0, 1`) bypasses FIR interpolation and outputs at 48 kHz.
    dac1_passthrough: bool,
    /// Last 48 kHz DAC1 `[L, R]` differential volts produced in passthrough mode.
    last_dac1_48k: [f64; 2],
    cached_key: Option<DacCacheKey>,
    cached_fs_peak: f64,
    cached_k3: f64,
    cached_sigma: f64,
    cached_sigma_1x: f64,
}

impl DacPath {
    pub(crate) fn new(os: Oversampling, seed: u64, ramp_lsb_per_sample: f64) -> Self {
        Self {
            interp: (0..6).map(|_| Interpolator::new(os)).collect(),
            deemph_sel: Deemphasis::None,
            deemph: [FirstOrder::identity(); 6],
            gain: [0.0; 6],
            noise: (0..6u64)
                .map(|c| Gaussian::new(seed ^ (0xDAC0 + c).wrapping_mul(0x9E37_79B9)))
                .collect(),
            buf: vec![0.0; os.factor()],
            ramp: ramp_lsb_per_sample / VOL_STEPS,
            fast_dsp: false,
            channel_mask: 0x3F,
            dac1_passthrough: false,
            last_dac1_48k: [0.0; 2],
            cached_key: None,
            cached_fs_peak: 0.0,
            cached_k3: 0.0,
            cached_sigma: 0.0,
            cached_sigma_1x: 0.0,
        }
    }

    pub(crate) const fn set_fast_dsp(&mut self, on: bool) {
        self.fast_dsp = on;
    }

    pub(crate) const fn fast_dsp(&self) -> bool {
        self.fast_dsp
    }

    pub(crate) const fn set_channel_mask(&mut self, mask: u8) {
        self.channel_mask = mask & 0x3F;
    }

    pub(crate) const fn channel_mask(&self) -> u8 {
        self.channel_mask
    }

    pub(crate) const fn set_dac1_passthrough(&mut self, on: bool) {
        self.dac1_passthrough = on;
    }

    pub(crate) const fn dac1_passthrough(&self) -> bool {
        self.dac1_passthrough
    }

    pub(crate) const fn last_dac1_48k(&self) -> [f64; 2] {
        self.last_dac1_48k
    }

    /// Current (ramped) gain of a channel.
    pub(crate) const fn gain(&self, ch: usize) -> f64 {
        self.gain[ch]
    }

    fn refresh_cache(&mut self, p: &AnalogParams, rate_hz: f64, l: usize) {
        let key = DacCacheKey {
            fs_vrms: p.dac_full_scale_vrms.to_bits(),
            noise_dbfs: p.dac_noise_dbfs.to_bits(),
            h3_dbc: p.dac_h3_dbc.to_bits(),
            noise_bw: p.noise_bandwidth_hz.to_bits(),
            rate_hz: rate_hz.to_bits(),
        };
        if self.cached_key != Some(key) {
            self.cached_key = Some(key);
            self.cached_fs_peak = p.dac_full_scale_peak();
            self.cached_k3 = cubic(p.dac_h3_dbc);
            self.cached_sigma =
                p.sigma(p.dac_noise_dbfs, p.dac_full_scale_vrms, rate_hz * l as f64);
            self.cached_sigma_1x = p.sigma(p.dac_noise_dbfs, p.dac_full_scale_vrms, rate_hz);
        }
    }

    /// Processes one input frame (`[1L, 1R, 2L, 2R, 3L, 3R]`) and appends L output
    /// frames of differential volts.
    ///
    // ASSUMPTION(Features "auto-ramp", "clickless mute"): the data sheet does not give the
    // ramp law. Volume and mute changes move the gain linearly toward the target by
    // `ramp_lsb_per_sample` volume LSBs (1/1023) per sample, so a full-scale change takes
    // 1023 samples (21 ms at 48 kHz) at the default of 1. Power-down zeroes the digital
    // signal at once.
    pub(crate) fn process(
        &mut self,
        words: [i32; 6],
        regs: &Registers,
        p: &AnalogParams,
        rate_hz: f64,
        out: &mut std::collections::VecDeque<[f64; 6]>,
    ) {
        let sel = regs.deemphasis();
        if sel != self.deemph_sel {
            self.deemph_sel = sel;
            self.deemph = [deemphasis_filter(sel); 6];
        }
        let l = self.buf.len();
        let first = out.len();
        out.extend(std::iter::repeat_n([0.0; 6], l));
        self.refresh_cache(p, rate_hz, l);
        let fs_peak = self.cached_fs_peak;
        let k3 = self.cached_k3;
        let sigma = self.cached_sigma;
        let sigma_1x = self.cached_sigma_1x;
        let pd = regs.dac_power_down();
        let mask = self.channel_mask;
        for ch in 0..6 {
            let target = if regs.dac_mute(ch) {
                0.0
            } else {
                f64::from(regs.dac_volume(ch)) / VOL_STEPS
            };
            let g = &mut self.gain[ch];
            *g = if (target - *g).abs() <= self.ramp {
                target
            } else {
                *g + self.ramp.copysign(target - *g)
            };
            if (mask & (1 << ch)) == 0 {
                if self.dac1_passthrough && ch < 2 {
                    self.last_dac1_48k[ch] = 0.0;
                }
                continue;
            }
            let x = if pd {
                0.0
            } else {
                self.deemph[ch].process(word_to_unit(words[ch])) * *g
            };
            if self.dac1_passthrough && ch < 2 {
                let y = x + k3 * x * x * x;
                let n = if sigma_1x > 0.0 {
                    sigma_1x
                        * if self.fast_dsp {
                            self.noise[ch].sample_fast()
                        } else {
                            self.noise[ch].sample()
                        }
                } else {
                    0.0
                };
                self.last_dac1_48k[ch] = if self.fast_dsp {
                    y.mul_add(fs_peak, p.dac_offset_v + n)
                } else {
                    y * fs_peak + p.dac_offset_v + n
                };
                continue;
            }
            if self.fast_dsp {
                self.interp[ch].push_fast(x, &mut self.buf);
                for (k, &y) in self.buf.iter().enumerate() {
                    let y = y + k3 * y * y * y;
                    let n = if sigma > 0.0 {
                        sigma * self.noise[ch].sample_fast()
                    } else {
                        0.0
                    };
                    out[first + k][ch] = y.mul_add(fs_peak, p.dac_offset_v + n);
                }
            } else {
                self.interp[ch].push(x, &mut self.buf);
                for (k, &y) in self.buf.iter().enumerate() {
                    let y = y + k3 * y * y * y;
                    let n = if sigma > 0.0 {
                        sigma * self.noise[ch].sample()
                    } else {
                        0.0
                    };
                    out[first + k][ch] = y * fs_peak + p.dac_offset_v + n;
                }
            }
        }
    }
}

/// Cache key for precomputed ADC transcendentals (`fs_peak`, `inv_fs`, `k3`, `sigma`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AdcCacheKey {
    fs_vrms: u64,
    noise_dbfs: u64,
    h3_dbc: u64,
    noise_bw: u64,
    rate_hz: u64,
}

/// The four ADC channels from analog voltage to serial word.
#[derive(Debug, Clone)]
pub(crate) struct AdcPath {
    dec: Vec<Decimator>,
    clip: [Clipper; 4],
    hpf: [FirstOrder; 4],
    hpf_on: bool,
    noise: Vec<Gaussian>,
    peak: [f64; 4],
    l: usize,
    fast_dsp: bool,
    /// Enabled-channel bitmask (bits 0..4 for `[1L, 1R, 2L, 2R]`, default `0x0F`).
    channel_mask: u8,
    cached_key: Option<AdcCacheKey>,
    cached_fs_peak: f64,
    cached_inv_fs: f64,
    cached_k3: f64,
    cached_sigma: f64,
    cached_pga_db: [u16; 2],
    cached_pga_lin: [f64; 2],
}

/// Peak register code for a magnitude (fraction of full scale): attenuation in whole
/// dB, 0–60.
///
// ASSUMPTION(Table 20): the code is the attenuation truncated to whole dB (so anything
// within 1 dB of full scale reads 0 dB FS), limited to the −60 dB minimum; a cleared
// detector (no sample since the last read) reads −60 dB.
#[must_use]
pub fn peak_code(mag: f64) -> u16 {
    if mag <= 0.0 {
        return 60;
    }
    let att = -20.0 * mag.min(1.0).det_log10();
    (att.floor() as u16).min(60)
}

impl AdcPath {
    pub(crate) fn new(os: Oversampling, seed: u64) -> Self {
        Self {
            dec: (0..4).map(|_| Decimator::new(os)).collect(),
            clip: [Clipper::new(); 4],
            hpf: [high_pass(); 4],
            hpf_on: false,
            noise: (0..4u64)
                .map(|c| Gaussian::new(seed ^ (0xADC0 + c).wrapping_mul(0x9E37_79B9)))
                .collect(),
            peak: [0.0; 4],
            l: os.factor(),
            fast_dsp: false,
            channel_mask: 0x0F,
            cached_key: None,
            cached_fs_peak: 0.0,
            cached_inv_fs: 0.0,
            cached_k3: 0.0,
            cached_sigma: 0.0,
            cached_pga_db: [u16::MAX; 2],
            cached_pga_lin: [1.0; 2],
        }
    }

    pub(crate) const fn set_fast_dsp(&mut self, on: bool) {
        self.fast_dsp = on;
    }

    pub(crate) const fn set_channel_mask(&mut self, mask: u8) {
        self.channel_mask = mask & 0x0F;
    }

    pub(crate) const fn channel_mask(&self) -> u8 {
        self.channel_mask
    }

    /// Input samples consumed per output sample.
    pub(crate) const fn factor(&self) -> usize {
        self.l
    }

    /// Peak register value of channel `ch` without clearing it.
    pub(crate) fn peek_peak(&self, ch: usize) -> u16 {
        peak_code(self.peak[ch]) << 4
    }

    /// The four detectors' magnitudes, clearing them.
    pub(crate) fn take_peaks(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.peak)
    }

    /// Folds magnitudes seen by another instance into the detectors.
    pub(crate) fn merge_peaks(&mut self, p: [f64; 4]) {
        for (d, x) in self.peak.iter_mut().zip(p) {
            *d = d.max(x);
        }
    }

    /// Peak register value of channel `ch`, clearing the detector (an SPI read).
    pub(crate) fn take_peak(&mut self, ch: usize) -> u16 {
        let v = self.peek_peak(ch);
        self.peak[ch] = 0.0;
        v
    }

    fn refresh_cache(&mut self, regs: &Registers, p: &AnalogParams, rate_hz: f64) {
        let key = AdcCacheKey {
            fs_vrms: p.adc_full_scale_vrms.to_bits(),
            noise_dbfs: p.adc_noise_dbfs.to_bits(),
            h3_dbc: p.adc_h3_dbc.to_bits(),
            noise_bw: p.noise_bandwidth_hz.to_bits(),
            rate_hz: rate_hz.to_bits(),
        };
        if self.cached_key != Some(key) {
            self.cached_key = Some(key);
            let fs_peak = p.adc_full_scale_peak();
            self.cached_fs_peak = fs_peak;
            self.cached_inv_fs = 1.0 / fs_peak;
            self.cached_k3 = cubic(p.adc_h3_dbc);
            self.cached_sigma = p.sigma(
                p.adc_noise_dbfs,
                p.adc_full_scale_vrms,
                rate_hz * self.l as f64,
            );
        }
        for side in 0..2 {
            let db = regs.pga_gain_db(side == 1);
            if db != self.cached_pga_db[side] {
                self.cached_pga_db[side] = db;
                self.cached_pga_lin[side] = 10f64.det_powf(f64::from(db) / 20.0);
            }
        }
    }

    /// Consumes L input samples and returns one output frame `[1L, 1R, 2L, 2R]`.
    ///
    // ASSUMPTION(Table 2, "Functional Overview"): the PGA (0–12 dB, ADC Control 1) acts
    // on ADC2 only and only when ADC Control 3 routes it through the MUX/PGA; a
    // single-ended MUX input has the same full scale (relative to VREF) as a
    // differential one. The modulator overloads at full scale, so the oversampled input
    // is clipped to ±1 before decimation (anti-aliased, see `dsp::clip`; untouched while
    // inside full scale) and the decimated word saturates at 24 bits.
    // The peak detectors see the decimated word before the high-pass filter (which
    // "does not remove these offsets from the peak level measurement").
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn process(
        &mut self,
        inputs: &mut dyn Iterator<Item = AnalogIn>,
        regs: &Registers,
        p: &AnalogParams,
        rate_hz: f64,
    ) -> [i32; 4] {
        self.refresh_cache(regs, p, rate_hz);
        let fs_peak = self.cached_fs_peak;
        let inv_fs = self.cached_inv_fs;
        let k3 = self.cached_k3;
        let sigma = self.cached_sigma;
        let pga_gain: [f64; 2] = std::array::from_fn(|side| match regs.adc2_input(side == 1) {
            Adc2Input::Direct => 1.0,
            Adc2Input::DifferentialPga | Adc2Input::Mux { .. } => self.cached_pga_lin[side],
        });
        let adc2_mux1: [bool; 2] = std::array::from_fn(|side| {
            matches!(regs.adc2_input(side == 1), Adc2Input::Mux { input1: true })
        });
        let mask = self.channel_mask;
        let mut y = [0.0; 4];
        for _ in 0..self.l {
            let s = inputs.next().unwrap_or_default();
            for ch in 0..4 {
                if (mask & (1 << ch)) == 0 {
                    continue;
                }
                let raw = match ch {
                    0 | 1 => s.adc1[ch],
                    _ => {
                        let side = ch - 2;
                        let v = if adc2_mux1[side] {
                            s.adc2_mux1[side]
                        } else {
                            s.adc2[side]
                        };
                        v * pga_gain[side]
                    }
                };
                let mut v = raw + p.adc_offset_v;
                if sigma > 0.0 {
                    v += sigma
                        * if self.fast_dsp {
                            self.noise[ch].sample_fast()
                        } else {
                            self.noise[ch].sample()
                        };
                }
                let x = if self.fast_dsp {
                    v * inv_fs
                } else {
                    v / fs_peak
                };
                let x = self.clip[ch].process(x + k3 * x * x * x);
                let out_s = if self.fast_dsp {
                    self.dec[ch].push_fast(x)
                } else {
                    self.dec[ch].push(x)
                };
                if let Some(o) = out_s {
                    y[ch] = o;
                }
            }
        }
        if regs.adc_hpf() && !self.hpf_on {
            self.hpf = [high_pass(); 4];
        }
        self.hpf_on = regs.adc_hpf();
        let two_ch = regs.adc_96k();
        let mut words = [0; 4];
        for ch in 0..4 {
            if (mask & (1 << ch)) == 0 {
                continue;
            }
            let w = unit_to_word(y[ch]);
            let u = word_to_unit(w);
            self.peak[ch] = self.peak[ch].max(u.abs());
            let u = if self.hpf_on {
                self.hpf[ch].process(u)
            } else {
                u
            };
            let off = regs.adc_power_down() || regs.adc_mute(ch) || (two_ch && ch >= 2);
            words[ch] = if off { 0 } else { unit_to_word(u) };
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use crate::{Ad1836, AnalogIn, AnalogParams, Config, Oversampling, Reg};
    use bluebox_math::Det as _;

    fn ideal_codec(os: Oversampling) -> Ad1836 {
        let mut c = Ad1836::new(Config {
            oversampling: os,
            analog: AnalogParams::ideal(),
            ramp_lsb_per_sample: 2048.0,
            ..Config::default()
        });
        for reg in [
            Reg::Dac1LVol,
            Reg::Dac1RVol,
            Reg::Dac2LVol,
            Reg::Dac2RVol,
            Reg::Dac3LVol,
            Reg::Dac3RVol,
        ] {
            c.write_register(reg, 1023);
        }
        c
    }

    #[test]
    fn dac_mask_skips_disabled_channels() {
        let mut full = ideal_codec(Oversampling::X4);
        let mut masked = ideal_codec(Oversampling::X4);
        masked.set_dac_mask(0b00_1100); // DAC2 L/R only
        let frame = [
            0x20_0000, -0x30_0000, 0x40_0000, -0x10_0000, 0x50_0000, -0x20_0000,
        ];
        for _ in 0..64 {
            full.dac_frame(frame);
            masked.dac_frame(frame);
        }
        let a: Vec<[f64; 6]> = full.dac_out().collect();
        let b: Vec<[f64; 6]> = masked.dac_out().collect();
        assert_eq!(a.len(), b.len());
        for (va, vb) in a.iter().zip(&b) {
            assert_eq!(vb[0].to_bits(), 0);
            assert_eq!(vb[1].to_bits(), 0);
            assert_eq!(vb[2].to_bits(), va[2].to_bits());
            assert_eq!(vb[3].to_bits(), va[3].to_bits());
            assert_eq!(vb[4].to_bits(), 0);
            assert_eq!(vb[5].to_bits(), 0);
        }
    }

    #[test]
    fn adc_mask_skips_disabled_channels() {
        let fs_v = AnalogParams::ideal().adc_full_scale_peak();
        let sample = AnalogIn {
            adc1: [0.3 * fs_v, -0.4 * fs_v],
            adc2: [0.2 * fs_v, -0.5 * fs_v],
            adc2_mux1: [0.0; 2],
        };
        let mut full = ideal_codec(Oversampling::X2);
        let mut masked = ideal_codec(Oversampling::X2);
        masked.set_adc_mask(0b0101); // ADC1L + ADC2L only
        full.adc_in(std::iter::repeat_n(sample, 2 * 120));
        masked.adc_in(std::iter::repeat_n(sample, 2 * 120));
        for _ in 0..120 {
            let wf = full.adc_frame();
            let wm = masked.adc_frame();
            assert_eq!(wm[0], wf[0]);
            assert_eq!(wm[1], 0);
            assert_eq!(wm[2], wf[2]);
            assert_eq!(wm[3], 0);
        }
        assert_eq!(masked.adc_backlog(), 0);
    }

    #[test]
    fn dac1_passthrough_bypasses_fir_and_applies_gain_deemph_h3_noise() {
        let p = AnalogParams {
            dac_noise_dbfs: f64::NEG_INFINITY,
            ..AnalogParams::typical()
        };
        let mut c = Ad1836::new(Config {
            oversampling: Oversampling::X8,
            analog: p,
            ramp_lsb_per_sample: 2048.0,
            ..Config::default()
        });
        c.write_register(Reg::Dac1LVol, 1023);
        c.write_register(Reg::Dac1RVol, 512);
        c.write_register(Reg::Dac2LVol, 1023);
        c.set_dac1_passthrough(true);

        let w_l = super::unit_to_word(0.5);
        let w_r = super::unit_to_word(-0.25);
        c.dac_frame([w_l, w_r, w_l, 0, 0, 0]);

        // Output queue has 0.0 for DAC1 L/R, while DAC2L still interpolates normally.
        let out: Vec<[f64; 6]> = c.dac_out().collect();
        assert_eq!(out.len(), 8);
        for v in &out {
            assert_eq!(v[0].to_bits(), 0);
            assert_eq!(v[1].to_bits(), 0);
        }
        assert!(out.iter().any(|v| v[2] != 0.0));

        // Check exact 48 kHz passthrough math (gain + H3 + full scale + offset).
        let k3 = super::cubic(p.dac_h3_dbc);
        let fs_peak = p.dac_full_scale_peak();
        let xl = super::word_to_unit(w_l) * 1.0;
        let xr = super::word_to_unit(w_r) * (512.0 / 1023.0);
        let want_l = (xl + k3 * xl * xl * xl) * fs_peak + p.dac_offset_v;
        let want_r = (xr + k3 * xr * xr * xr) * fs_peak + p.dac_offset_v;
        let got = c.last_dac1_48k();
        assert!((got[0] - want_l).abs() < 1e-12, "{} vs {want_l}", got[0]);
        assert!((got[1] - want_r).abs() < 1e-12, "{} vs {want_r}", got[1]);

        // Muting DAC1L drops its signal to offset only.
        c.write_register(Reg::DacCtrl2, 0b00_0001);
        c.dac_frame([w_l, w_r, 0, 0, 0, 0]);
        assert!((c.last_dac1_48k()[0] - p.dac_offset_v).abs() < 1e-12);
    }

    #[test]
    fn adc_pga_cache_invalidates_on_register_change() {
        let p = AnalogParams::ideal();
        let fs_v = p.adc_full_scale_peak();
        let sample = AnalogIn {
            adc1: [0.0; 2],
            adc2: [0.25 * fs_v, 0.25 * fs_v],
            adc2_mux1: [0.0; 2],
        };
        let mut c = ideal_codec(Oversampling::X2);
        c.write_register(Reg::AdcCtrl3, 0b00_1010); // diff PGA both sides
        c.write_register(Reg::AdcCtrl1, 0b001_010); // L 3 dB, R 6 dB
        c.adc_in(std::iter::repeat_n(sample, 2 * 160));
        let w1 = (0..160).map(|_| c.adc_frame()).last().expect("frames");
        assert!((super::word_to_unit(w1[2]) - 0.25 * 10f64.det_powf(3.0 / 20.0)).abs() < 1e-4);
        assert!((super::word_to_unit(w1[3]) - 0.25 * 10f64.det_powf(6.0 / 20.0)).abs() < 1e-4);

        // Change PGA gain on L to 9 dB and R to 0 dB: cache must update.
        c.write_register(Reg::AdcCtrl1, 0b011_000);
        c.adc_in(std::iter::repeat_n(sample, 2 * 160));
        let w2 = (0..160).map(|_| c.adc_frame()).last().expect("frames");
        assert!((super::word_to_unit(w2[2]) - 0.25 * 10f64.det_powf(9.0 / 20.0)).abs() < 1e-4);
        assert!((super::word_to_unit(w2[3]) - 0.25).abs() < 1e-4);
    }
}
