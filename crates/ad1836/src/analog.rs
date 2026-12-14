//! The converters' sample-level behaviour: DAC (de-emphasis, volume ramp, mute,
//! interpolation, full scale, offset, distortion, noise) and ADC (input selection, PGA,
//! full scale, overload, decimation, high-pass filter, peak detectors, mute).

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
        let band = fs_vrms * 10f64.powf(dbfs / 20.0);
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
        4.0 * 10f64.powf(dbc / 20.0)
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
        }
    }

    pub(crate) const fn set_fast_dsp(&mut self, on: bool) {
        self.fast_dsp = on;
    }

    pub(crate) const fn fast_dsp(&self) -> bool {
        self.fast_dsp
    }

    /// Current (ramped) gain of a channel.
    pub(crate) const fn gain(&self, ch: usize) -> f64 {
        self.gain[ch]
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
        let fs_peak = p.dac_full_scale_peak();
        let k3 = cubic(p.dac_h3_dbc);
        let sigma = p.sigma(p.dac_noise_dbfs, p.dac_full_scale_vrms, rate_hz * l as f64);
        let pd = regs.dac_power_down();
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
            let x = if pd {
                0.0
            } else {
                self.deemph[ch].process(word_to_unit(words[ch])) * *g
            };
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
    let att = -20.0 * mag.min(1.0).log10();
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
        }
    }

    pub(crate) const fn set_fast_dsp(&mut self, on: bool) {
        self.fast_dsp = on;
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
        let fs_peak = p.adc_full_scale_peak();
        let k3 = cubic(p.adc_h3_dbc);
        let sigma = p.sigma(
            p.adc_noise_dbfs,
            p.adc_full_scale_vrms,
            rate_hz * self.l as f64,
        );
        let pga_gain: [f64; 2] = std::array::from_fn(|side| {
            let right = side == 1;
            match regs.adc2_input(right) {
                Adc2Input::Direct => 1.0,
                Adc2Input::DifferentialPga | Adc2Input::Mux { .. } => {
                    10f64.powf(f64::from(regs.pga_gain_db(right)) / 20.0)
                }
            }
        });
        let adc2_mux1: [bool; 2] = std::array::from_fn(|side| {
            matches!(regs.adc2_input(side == 1), Adc2Input::Mux { input1: true })
        });
        let inv_fs = 1.0 / fs_peak;
        let mut y = [0.0; 4];
        for _ in 0..self.l {
            let s = inputs.next().unwrap_or_default();
            for ch in 0..4 {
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
