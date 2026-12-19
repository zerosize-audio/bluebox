//! One analog voice: the voice chip (two waveform converters, wave select, balance
//! mixer, VCF, VCA, pan) with the external parts the instrument hangs on it, and the I/V
//! return path to the codec.

use crate::comparator::LogicEdge;
use crate::cv::{CvPin, CvPins};
use crate::dco::{ConverterEvent, ConverterParams, Moments, Shaper, Threshold, WaveConverter};
use crate::filter::{Control, Filter, FilterParams, fast_exp_hi, fast_tanh};
use crate::output::{OutputParams, OutputStage};
use crate::phase_reset::PhaseReset;
use crate::physics::{T_REF_CURTIS, exprel, kelvin, logistic, sample_sigma, thermal_voltage};
use crate::precision::Precision;
use crate::rng::Rng;
use crate::signal::{Signal, VoiceInputs};
use crate::tolerance::{Draw, Tolerances};
use crate::tzfm::{
    Drive as TzDrive, Modulator, SELF_PM_CYCLES, Track, TzCore, Tzfm, TzfmConfig, TzfmInputs,
    ln_1p_small,
};
use crate::vca::{Headroom, Vca, VcaParams};
use crate::vca_gate::{VcaGate, ZeroCrossGate};
use bluebox_math::Det as _;

/// Default internal sample rate: 8 × 48 kHz, matching the codec model's analog streams.
pub const DEFAULT_SAMPLE_RATE: f64 = 384_000.0;

/// Supply rails seen by a voice, V.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Supplies {
    /// Chip positive supply (+12 V regulator).
    pub vcc: f64,
    /// Chip and op-amp negative supply (−5 V charge pump).
    pub vee: f64,
    /// +5 V analog rail (op-amps, comparator reference, pulse-width B tie).
    pub v5a: f64,
    /// Op-amp bias = codec reference (FILTR).
    pub v_bias: f64,
}

impl Supplies {
    /// Nominal rails.
    pub const NOMINAL: Self = Self {
        vcc: 12.0,
        vee: -5.0,
        v5a: 5.0,
        v_bias: 2.25,
    };

    /// Draws a board's rails: LM2940-12 (±3 %), 7805 (±4 %), LM2662 charge pump
    /// (≈ −(5 V − drop)), AD1836 reference.
    #[must_use]
    pub fn draw(d: &mut Draw) -> Self {
        Self {
            vcc: d.supply(12.0, 0.03),
            vee: d.supply(-4.9, 0.02),
            v5a: d.supply(5.0, 0.04),
            v_bias: d.supply(2.25, 0.02),
        }
    }
}

/// Self-heating of the voice chip.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thermal {
    /// Model the chip's junction temperature rise.
    pub enabled: bool,
    /// Junction-to-ambient thermal resistance (SOIC-28 wide on FR-4), K/W.
    pub theta_ja: f64,
    /// Thermal time constant of chip plus surrounding board, s.
    pub tau_s: f64,
    /// Dissipation (15 mA from +12 V, 12 mA from −5 V typical), W.
    pub power_w: f64,
    /// Start at thermal equilibrium instead of cold (power-on drift).
    pub start_warm: bool,
}

impl Default for Thermal {
    fn default() -> Self {
        Self {
            enabled: true,
            // ASSUMPTION: θJA 60 K/W and a 60 s time constant (package + local copper).
            theta_ja: 60.0,
            tau_s: 60.0,
            power_w: 0.24,
            start_warm: true,
        }
    }
}

impl Thermal {
    /// No self-heating: the chip sits at ambient.
    #[must_use]
    pub fn off() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }
}

/// Continuous-time anti-aliasing kernel projecting per-sample waveform moments
/// `(∫ w dt, ∫ t·w dt, ∫ t²·w dt, ∫ t³·w dt)` onto the oversampled voice stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AntiAliasKernel {
    /// 2nd-order (quadratic) B-spline (`sinc³`, 3-tap, non-negative, −18 dB/oct).
    QuadraticBSpline,
    /// 3rd-order (cubic) B-spline (`sinc⁴`, 4-tap, strictly non-negative, −24 dB/oct).
    CubicBSpline,
    /// 6-tap symmetric `C¹` piecewise-cubic Strang–Fix order-3 kernel with exact dyadic
    /// `/512` coefficients (`v₁ = −25/512`, `v₂ = 84/512`, `d₁ = −51/512`, `d₂ = 358/512`).
    /// Exact partition of unity, linear reproduction, and quadratic moment constancy
    /// (3rd-order zeros at every `k·f_s`), flat passband (`−0.56 dB` at 20 kHz / 2× OS),
    /// and ~20–28 dB lower aliasing than `QuadraticBSpline` across 2×–8× OS.
    #[default]
    CubicSf3,
}

/// Rate at which [`OscQuality::Reference`] steps the analog oscillators: 256 × 48 kHz,
/// Hz (128 sub-steps per voice sample at 2× oversampling, 64 at 4×, 32 at 8×, 16 at 16×).
pub const REFERENCE_OSC_HZ: f64 = 256.0 * 48_000.0;

/// How finely the analog oscillators and the modulation between them are stepped inside
/// each voice sample. Only the oscillators change: the anti-aliasing kernel, mixer,
/// filter, VCA and output stage run at the voice rate in either mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OscQuality {
    /// The realtime stepping: modulation inside the board (self modulation, the cross
    /// path between the two oscillators) is integrated in sub-steps of 1.3–2.6 µs only
    /// while it is in use, and an oscillator driven only from outside the board takes the
    /// FM input's causal cubic once per sample.
    #[default]
    Standard,
    /// Every running thru-zero core of a voice pair is stepped at [`REFERENCE_OSC_HZ`]:
    /// each sub-step re-evaluates every modulation computed inside the board (self
    /// modulation, the cross path, the pulse comparator, sync and timer edges), and reads
    /// the inputs from outside the board (the FM input stream on its causal cubic, the
    /// CVs and levels on the lines the standard stepping uses) at the sub-step. Each
    /// sample's kernel moments are assembled exactly from the sub-steps' moments. Many
    /// times slower than [`Self::Standard`]: meant for offline rendering.
    Reference,
    /// [`Self::Reference`] with exactly this many sub-steps per voice sample (for
    /// convergence studies and tests).
    ReferenceSubsteps(u32),
}

impl OscQuality {
    /// Sub-steps per voice sample at the voice rate `fs`, Hz; `None` for
    /// [`Self::Standard`].
    #[must_use]
    pub fn substeps(self, fs: f64) -> Option<usize> {
        match self {
            Self::Standard => None,
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            Self::Reference => Some((REFERENCE_OSC_HZ / fs).round().max(1.0) as usize),
            Self::ReferenceSubsteps(n) => Some(n.max(1) as usize),
        }
    }
}

/// Construction parameters of a voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceParams {
    /// Seed for component tolerances and noise.
    pub seed: u64,
    /// Ambient temperature, °C.
    pub temperature_c: f64,
    /// Tolerance scaling.
    pub tolerances: Tolerances,
    /// Internal (oversampled) sample rate, Hz.
    pub sample_rate_hz: f64,
    /// Enable all noise sources.
    pub noise: bool,
    /// Chip self-heating.
    pub thermal: Thermal,
    /// Numerics: the bit-reproducible reference (default) or the faster near-identical
    /// evaluation.
    pub precision: Precision,
    /// Output staging: the soft analog limit below the codec's full scale (default) or
    /// the stock staging, where the codec clips (see [`crate::vca`]).
    pub headroom: Headroom,
    /// VCA gate: stock (default), the zero-cross gate, or the gate with oscillator phase
    /// reset (see [`crate::vca_gate`]).
    pub vca_gate: VcaGate,
    /// Continuous-time converter anti-aliasing kernel.
    pub kernel: AntiAliasKernel,
}

impl Default for VoiceParams {
    fn default() -> Self {
        Self {
            seed: 0,
            temperature_c: 25.0,
            tolerances: Tolerances::typical(),
            sample_rate_hz: DEFAULT_SAMPLE_RATE,
            noise: true,
            thermal: Thermal::default(),
            precision: Precision::Reference,
            headroom: Headroom::Analog,
            vca_gate: VcaGate::Off,
            kernel: AntiAliasKernel::default(),
        }
    }
}

/// On-chip mixer: wave select (four-level), balance VCA and their feedthroughs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixerParams {
    /// Wave-select thresholds: A turns off (rising from "A and B"), B turns off, A turns
    /// on again (CEM3396: −0.30, +1.3, +2.6 V typ).
    pub thresholds: [f64; 3],
    /// Transition width of the select comparators, V.
    pub select_width: f64,
    /// DC feedthrough of the slope switches (normalised; −30 dB typ, −15 dB max).
    pub select_ft: [f64; 2],
    /// Balance offset, V, and slope in units of V_T at 20 °C per volt.
    pub bal_offset: f64,
    /// See `bal_offset`.
    pub bal_slope: f64,
    /// Balance control feedthrough (normalised; −30 dB typ).
    pub bal_ft: f64,
    /// Pulse amplitude relative to the slope maximum, converters A and B.
    pub pulse_gain: [f64; 2],
    /// Corner of the band limit of the path from the converters through the mixer to
    /// pin 15 (fourth-order Butterworth), Hz; see [`MixBandLimit`].
    pub bandwidth_hz: f64,
}

impl MixerParams {
    fn draw(d: &mut Draw) -> Self {
        let vt0 = thermal_voltage(T_REF_CURTIS);
        Self {
            thresholds: [
                -0.30 + d.offset(0.075, Some(0.15)),
                1.30 + d.offset(0.1, Some(0.2)),
                2.60 + d.offset(0.2, Some(0.4)),
            ],
            select_width: 0.02,
            select_ft: [d.signed_typ(0.03, 0.18), d.signed_typ(0.03, 0.18)],
            bal_offset: d.offset(0.03, None),
            // 80 dB at ±2 V: ln(10⁴)/2 V per volt.
            bal_slope: 10_000f64.det_ln() / 2.0 * vt0,
            bal_ft: d.signed_typ(0.03, 0.18),
            // ASSUMPTION: pulse and slope full-scale amplitudes equal (not specified).
            pulse_gain: [d.relative(1.0, 0.02, None), d.relative(1.0, 0.02, None)],
            // Not drawn (no RNG draw, so every other component keeps its value).
            bandwidth_hz: MIX_BANDWIDTH_HZ,
        }
    }
}

/// Corner of the converter → mixer → pin 15 band limit, Hz (see [`MixBandLimit`]).
///
/// ASSUMPTION: no data sheet gives a bandwidth for this path. Between the timing
/// capacitor and pin 15 the signal passes the waveshaper's folding stages, the
/// four-level wave select, the current-mode balance VCA and the mix output buffer —
/// lateral-PNP mirrors and feedback stages whose closed-loop bandwidths put such a
/// path's −3 dB point in the 50–150 kHz range (the chips are specified for the audio
/// band only). Passive parasitics alone do not reach it: pin 15's ≈ 10–20 pF (pad,
/// ESD structure, trace, the 47 k's end) on the ≈ 730 Ω node is a pole above 10 MHz.
/// The model lumps the stages into two second-order feedback sections with a maximally
/// flat (Butterworth) fourth-order response at 60 kHz, the low end of that range
/// (the lowest plausible corner keeps the most alias out): in the audio band it is
/// flat to 4e-4 dB (20 kHz) with a group delay of 7 µs, and it keeps the 20–192 kHz
/// content of the waveform's edges out of the filter cells' `tanh` pairs, whose
/// intermodulation products above the 192 kHz Nyquist frequency of the model would
/// otherwise fold into the audio band (−48 … −90 dBc at the filter output; −77 …
/// −115 dBc with the band limit). A real chip has that content and its products, but
/// they stay ultrasonic.
pub const MIX_BANDWIDTH_HZ: f64 = 60e3;

/// The band limit of the converter → mixer → pin 15 path: a fourth-order Butterworth
/// low-pass at [`MixerParams::bandwidth_hz`], discretised by the bilinear transform
/// prewarped at the corner (two transposed direct-form-II biquads; the transform's zero
/// at the Nyquist frequency adds to the stop band).
#[derive(Debug, Clone, Copy)]
pub struct MixBandLimit {
    /// Per section: b0, b1, b2, a1, a2.
    c: [[f64; 5]; 2],
    s: [[f64; 2]; 2],
}

impl MixBandLimit {
    /// A band limit at corner `fc` for sample rate `fs`, at rest.
    #[must_use]
    pub fn new(fc: f64, fs: f64) -> Self {
        // Pole-pair quality factors of the fourth-order Butterworth: 1/(2 cos(kπ/8)).
        let q = [
            0.5 / (std::f64::consts::PI / 8.0).det_cos(),
            0.5 / (3.0 * std::f64::consts::PI / 8.0).det_cos(),
        ];
        // At 4×/8×/16× OS (`fs >= 192 kHz`), `fc = 60 kHz <= 0.3125 * fs` is unchanged.
        // At 2× OS (`fs = 96 kHz`), `60 kHz` exceeds Nyquist; clamping to `0.3125 * fs`
        // (30 kHz) keeps the 20 kHz passband within −0.17 dB while suppressing 30–48 kHz
        // ultrasonic harmonics before the nonlinear VCF `tanh` cells.
        let k = (std::f64::consts::PI * (fc / fs).min(0.3125)).det_tan();
        let c = q.map(|q| {
            let n = 1.0 / (1.0 + k / q + k * k);
            let b0 = k * k * n;
            [
                b0,
                2.0 * b0,
                b0,
                2.0 * (k * k - 1.0) * n,
                (1.0 - k / q + k * k) * n,
            ]
        });
        Self {
            c,
            s: [[0.0; 2]; 2],
        }
    }

    /// Filters one sample.
    #[inline]
    pub fn step(&mut self, x: f64) -> f64 {
        let mut y = x;
        for (c, s) in self.c.iter().zip(&mut self.s) {
            let o = c[0].mul_add(y, s[0]);
            s[0] = c[1].mul_add(y, (-c[3]).mul_add(o, s[1]));
            s[1] = c[2].mul_add(y, -c[4] * o);
            y = o;
        }
        y
    }
}

/// All drawn parameters of a voice.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceComponents {
    /// Supply rails.
    pub supplies: Supplies,
    /// Converter A and its timing network.
    pub converter_a: ConverterParams,
    /// Converter B's comparator offset and shaper (its CT pin is grounded).
    pub converter_b: ConverterParams,
    /// Mixer.
    pub mixer: MixerParams,
    /// Filter.
    pub filter: FilterParams,
    /// VCA.
    pub vca: VcaParams,
    /// Return path.
    pub output: OutputParams,
    /// Control pins.
    pub pins: CvPins,
}

impl VoiceComponents {
    /// Draws all components from the seed's component stream with `supplies`.
    #[must_use]
    pub fn draw(seed: u64, tol: Tolerances, supplies: Supplies) -> Self {
        let mut d = Draw::new(Rng::stream(seed, "components"), tol);
        Self {
            supplies,
            converter_a: ConverterParams::draw(&mut d, supplies.vcc),
            converter_b: ConverterParams::draw(&mut d, supplies.vcc),
            mixer: MixerParams::draw(&mut d),
            filter: FilterParams::draw(&mut d, supplies.vcc, supplies.vee),
            vca: VcaParams::draw(&mut d),
            output: OutputParams::draw(&mut d, supplies.v_bias, supplies.v5a, supplies.vee),
            pins: CvPins::draw(&mut d, supplies.vcc, supplies.vee),
        }
    }
}

/// Per-sample outputs of a block.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VoiceOutput {
    /// Differential voltage at the codec's ADC1 input for this channel, V.
    pub adc1: Vec<f64>,
    /// I/V converter output (comparator input), V.
    pub iv_out: Vec<f64>,
    /// Converter A's pre-level oscillator output (normalised `−1..=1`).
    pub osc_a: Vec<f64>,
}

/// Optional internal signals for inspection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Probes {
    /// Timing-capacitor voltage at the end of each sample, V.
    pub ct: Vec<f64>,
    /// Normalised mixer output (the converter kernel's output), before the path's band
    /// limit ([`MixBandLimit`]) and the pin-15 network.
    pub mix: Vec<f64>,
    /// Pin-15 voltage, V.
    pub pin15: Vec<f64>,
    /// Filter-output pin voltage, V.
    pub vcf_out: Vec<f64>,
    /// VCA output current (pin 26), A. With the default output staging
    /// ([`Headroom::Analog`]) it is [`crate::vca::LIMIT_DELAY`] samples later than the
    /// filter and VCA-input probes.
    pub vca_out: Vec<f64>,
    /// DAC2 reconstruction-filter output driving the 47 k into pin 15, V.
    pub dac2: Vec<f64>,
    /// Signal current into the gain-set input (after the coupling capacitor), A.
    pub vca_in: Vec<f64>,
    /// I/V converter output, V.
    pub iv_out: Vec<f64>,
    /// Differential ADC1 input, V.
    pub adc1: Vec<f64>,
    /// Control pins (balance, frequency, resonance, gain) as the chip saw them, V.
    pub cv: Vec<[f64; 4]>,
    /// Converter A's sloped waveform averaged over each sample, as `2·s − 1` (the
    /// filter-FM and cross-voice TZFM modulator).
    pub slope_a: Vec<f64>,
}

impl Probes {
    fn clear(&mut self) {
        self.ct.clear();
        self.mix.clear();
        self.pin15.clear();
        self.vcf_out.clear();
        self.vca_out.clear();
        self.dac2.clear();
        self.vca_in.clear();
        self.iv_out.clear();
        self.adc1.clear();
        self.cv.clear();
        self.slope_a.clear();
    }

    /// Appends `other`'s samples to `self`.
    pub fn extend_from(&mut self, other: &Self) {
        self.ct.extend_from_slice(&other.ct);
        self.mix.extend_from_slice(&other.mix);
        self.pin15.extend_from_slice(&other.pin15);
        self.vcf_out.extend_from_slice(&other.vcf_out);
        self.vca_out.extend_from_slice(&other.vca_out);
        self.dac2.extend_from_slice(&other.dac2);
        self.vca_in.extend_from_slice(&other.vca_in);
        self.iv_out.extend_from_slice(&other.iv_out);
        self.adc1.extend_from_slice(&other.adc1);
        self.cv.extend_from_slice(&other.cv);
        self.slope_a.extend_from_slice(&other.slope_a);
    }
}

/// One voice chip with its external circuit.
#[derive(Debug, Clone)]
pub struct Voice {
    comp: VoiceComponents,
    params: VoiceParams,
    fs: f64,
    h: f64,
    sample: u64,
    t_ambient: f64,
    t_chip: f64,
    conv_a: WaveConverter,
    band_limit: MixBandLimit,
    filter: Filter,
    vca: Vca,
    out: OutputStage,
    pins: CvPins,
    four_pole: bool,
    /// Continuous-time anti-aliasing kernel overlap-add state (up to 6-tap kernel):
    /// lane 0 holds the mixer output (`mix`), lane 1 holds the `CubicSf3` anti-aliased
    /// `osc_a` mod-matrix tap, packed `[mix, osc_a]` for 2-lane NEON updates on aarch64.
    kernel_buf: [[f64; 2]; 5],
    /// Precomputed `comp.converter_b.shaper(0.0)` (converter B's CT pin is grounded).
    s_b: f64,
    /// Optional 2×-OS 3-tap post-VCF HF tilt trim (`[-a, 1+2a, -a]`, `a = 30/512`),
    /// active only at `fs < 120 kHz` with `CubicSf3` to flatten 20 kHz droop from
    /// −0.73 dB to ±0.05 dB without touching 4×/8×/16× OS or adding pre-VCF overshoot.
    hf_trim_en: bool,
    hf_trim_z: [f64; 2],
    rng_dco: Rng,
    rng_vcf: Rng,
    sigma_pin15: f64,
    events: Vec<(f64, ConverterEvent)>,
    last_cv: [f64; 11],
    vt: f64,
    /// Noise drawn ahead for a block: converter shot noise, and the filter-side stream
    /// (pin-15 current, four cells, VCA per sample).
    noise_dco: Vec<f64>,
    noise_vcf: Vec<f64>,
    /// Slim converter-side results of a block for the filter pass (32 B/sample).
    stage: Vec<Staged>,
    /// Filter-output pin voltages for a block, written by the filter pass and consumed by
    /// the VCA/output pass (compact 8 B/sample).
    stage_vcf: Vec<f64>,
    /// Optional converter-side probe staging (populated only when `probes.is_some()`).
    stage_probes: Vec<ProbeStage>,
    /// Thru-zero FM add-on on converter A.
    tz: Option<Box<Tzfm>>,
    /// Converter A's normalised slope over the last sample (cross-voice modulator).
    last_mod: f64,
    /// Output of this voice's cross-modulation path (one pole, [`CROSS_PATH_TAU`]) as the
    /// other voice's TZFM input sees it.
    cross_y: f64,
    /// Whether `cross_y` was being integrated on the last coupled sub-step; otherwise it
    /// restarts from the waveform's instantaneous value when the other voice reads it again.
    cross_live: bool,
    /// One-pole (~6 kHz) low-passed `last_mod` for stable, sample-rate-invariant self-PM.
    last_self_fb: f64,
    self_fb_alpha: f64,
    /// Previous sample's self-PM phase offset (cycles), for exact derivative `dφ_self/dt`.
    last_self_phase: f64,
    /// Previous sample's coupled-TZFM modulation weights across block boundaries.
    coupled_prev_w: Option<(f64, f64, f64, f64, Option<f64>)>,
    /// The coupled solver's FM input stream (`samples`) at the ends of the last three
    /// samples, oldest first: the history of its causal cubic in [`OscQuality::Reference`].
    coupled_samp_hist: [f64; 3],
    /// Timestamp of converter A's last rising timer edge (s) and measured cycle period (s),
    /// always kept fresh even when `tz` is disengaged so one-way cross-voice sub-stepping
    /// knows the unmodulated modulator's exact `v_pk`.
    last_rise_t: f64,
    measured_period: f64,
    /// Converter A's pulse-width pin: its value for the previous sample, and the level
    /// at that sample's end (NaN before the first sample; see [`Voice::pw_knots`]).
    pw_prev: f64,
    pw_end: f64,
    /// Converter A's waveshaper (for the add-on).
    shaper_a: Shaper,
    /// Zero-cross VCA gate add-on.
    gate: Option<Box<ZeroCrossGate>>,
    /// Oscillator phase reset at onsets, with its scratch for the delayed reset edges
    /// and sync instants of a block.
    phase: Option<Box<PhaseReset>>,
    phase_edges: Vec<LogicEdge>,
    phase_sync: Vec<f64>,
    // Cached wave-select / balance sigmoid outputs and precomputed constants for fast mode.
    inv_h: f64,
    inv_h2: f64,
    inv_h3: f64,
    inv_h4: f64,
    norm_h3: f64,
    wsel_key: u64,
    wsel_v: f64,
    wsel_ea: f64,
    wsel_eb: f64,
    bal_key: u64,
    bal_v: f64,
    bal_ga: f64,
    bal_scale: f64,
}

/// Per-block state of the converter pass.
#[derive(Debug, Clone, Copy, Default)]
struct Cursor {
    /// Next reset, range, pole and sync edge.
    ri: usize,
    gi: usize,
    fi: usize,
    si: usize,
    noise: bool,
    pin15_noise: bool,
    vcf_per_sample: usize,
    record_probes: bool,
}

/// Whether `m` carries a potentially non-zero self-PM feedback weight.
const fn modulator_uses_self(m: &Modulator<'_>) -> bool {
    match m {
        Modulator::MixWithSelf {
            own: Signal::Samples(_),
            ..
        } => true,
        Modulator::MixWithSelf {
            own: Signal::Const(w),
            ..
        } => *w != 0.0,
        Modulator::Samples(_) | Modulator::OtherVoice | Modulator::Mix { .. } => false,
    }
}

fn tz_len_ok(tz: &TzfmInputs<'_>, n: usize) -> bool {
    let ok = |s: &Signal<'_>| match s {
        Signal::Const(_) => true,
        Signal::Samples(v) => v.len() >= n,
    };
    ok(&tz.depth)
        && tz.f0.as_ref().is_none_or(ok)
        && match &tz.modulator {
            Modulator::Samples(s) => ok(s),
            Modulator::OtherVoice => true,
            Modulator::Mix { samples, other } => ok(samples) && ok(other),
            Modulator::MixWithSelf {
                samples,
                other,
                own,
            } => ok(samples) && ok(other) && ok(own),
        }
}

/// Processes `n` samples of two voices in lock-step, so that either may take the
/// other's converter output as its TZFM modulator ([`Modulator::OtherVoice`]): osc 2
/// modulating osc 1 and vice versa. A voice modulated by the other sees the other's
/// sample `i` when only one direction is used (the modulator is then evaluated first,
/// matching [`Voice::process_tzfm`] given the same modulator samples); when both voices
/// cross-modulate each other with TZFM enabled, the pair is integrated jointly via a
/// 2nd-order midpoint (RK2) coupled solver on the memoryless continuous oscillator ODE
/// (~768 kHz internal rate) to avoid discrete-delay chaos and sliding-mode chatter.
///
/// # Panics
///
/// Panics if a stream is shorter than `n`.
pub fn process_pair(
    voices: &mut [Voice; 2],
    n: usize,
    inputs: [&VoiceInputs<'_>; 2],
    tz: [Option<&TzfmInputs<'_>>; 2],
    outs: &mut [VoiceOutput; 2],
    probes: Option<&mut [Probes; 2]>,
) {
    process_pair_with(voices, n, inputs, tz, outs, probes, OscQuality::Standard);
}

/// [`process_pair`] with the oscillators stepped at `quality` ([`OscQuality`]).
///
/// # Panics
///
/// Panics if a stream is shorter than `n`.
pub fn process_pair_with(
    voices: &mut [Voice; 2],
    n: usize,
    inputs: [&VoiceInputs<'_>; 2],
    tz: [Option<&TzfmInputs<'_>>; 2],
    outs: &mut [VoiceOutput; 2],
    probes: Option<&mut [Probes; 2]>,
    quality: OscQuality,
) {
    let [vl, vr] = voices;
    let [ol, or] = outs;
    let [pl, pr] = probes.map_or([None, None], |[a, b]| [Some(a), Some(b)]);
    process_pair_split_with([vl, vr], n, inputs, tz, [ol, or], [pl, pr], quality);
}

/// The zero-cross gate of a voice in gate mode `mode` at sample rate `fs`, if any.
fn gate_for(mode: VcaGate, fs: f64) -> Option<Box<ZeroCrossGate>> {
    mode.gates().then(|| {
        Box::new(if mode.resets_phase() {
            ZeroCrossGate::with_settle(fs)
        } else {
            ZeroCrossGate::new(fs)
        })
    })
}

/// Opaque state handed from [`stage_pair_split`] to [`Voice::finish_staged_block`] so
/// the two voices' filters, VCAs and output stages can run in parallel after the coupled
/// oscillator pass.
#[derive(Clone, Copy)]
pub struct StagedBlock {
    cur: Cursor,
    reset_len: usize,
}

/// [`process_pair`] for two voices (and their outputs and probes) held apart, e.g. in
/// different structures.
///
/// # Panics
///
/// Panics if a stream is shorter than `n`.
pub fn process_pair_split(
    voices: [&mut Voice; 2],
    n: usize,
    inputs: [&VoiceInputs<'_>; 2],
    tz: [Option<&TzfmInputs<'_>>; 2],
    outs: [&mut VoiceOutput; 2],
    probes: [Option<&mut Probes>; 2],
) {
    process_pair_split_with(voices, n, inputs, tz, outs, probes, OscQuality::Standard);
}

/// [`process_pair_split`] with the oscillators stepped at `quality` ([`OscQuality`]).
///
/// # Panics
///
/// Panics if a stream is shorter than `n`.
pub fn process_pair_split_with(
    voices: [&mut Voice; 2],
    n: usize,
    inputs: [&VoiceInputs<'_>; 2],
    tz: [Option<&TzfmInputs<'_>>; 2],
    outs: [&mut VoiceOutput; 2],
    probes: [Option<&mut Probes>; 2],
    quality: OscQuality,
) {
    let [mut pl, mut pr] = probes;
    let [vl, vr] = voices;
    let [ol, or] = outs;
    let [sl, sr] = stage_pair_split_with(
        [vl, vr],
        n,
        inputs,
        tz,
        [ol, or],
        [pl.as_deref_mut(), pr.as_deref_mut()],
        quality,
    );
    vl.finish_staged_block(n, inputs[0], sl, ol, pl);
    vr.finish_staged_block(n, inputs[1], sr, or, pr);
}

/// Runs the coupled oscillator / mixer staging pass of [`process_pair_split`] without
/// running either voice's filter, VCA or output stage. Follow with
/// [`Voice::finish_staged_block`] on each voice (which are independent and may run in
/// parallel).
///
/// # Panics
///
/// Panics if a stream is shorter than `n`.
pub fn stage_pair_split(
    voices: [&mut Voice; 2],
    n: usize,
    inputs: [&VoiceInputs<'_>; 2],
    tz: [Option<&TzfmInputs<'_>>; 2],
    outs: [&mut VoiceOutput; 2],
    probes: [Option<&mut Probes>; 2],
) -> [StagedBlock; 2] {
    stage_pair_split_with(voices, n, inputs, tz, outs, probes, OscQuality::Standard)
}

/// [`stage_pair_split`] with the oscillators stepped at `quality` ([`OscQuality`]).
///
/// With [`OscQuality::Reference`], every block in which either voice has thru-zero FM
/// inputs runs through the pair's coupled solver at the reference sub-step, whatever
/// modulates the cores: one integration for every modulation path.
///
/// # Panics
///
/// Panics if a stream is shorter than `n`.
#[allow(clippy::too_many_lines)]
pub fn stage_pair_split_with(
    voices: [&mut Voice; 2],
    n: usize,
    inputs: [&VoiceInputs<'_>; 2],
    tz: [Option<&TzfmInputs<'_>>; 2],
    outs: [&mut VoiceOutput; 2],
    probes: [Option<&mut Probes>; 2],
    quality: OscQuality,
) -> [StagedBlock; 2] {
    for t in tz.iter().flatten() {
        assert!(tz_len_ok(t, n), "TZFM streams shorter than the block");
    }
    let cross = tz.map(|t| t.is_some_and(|t| t.modulator.uses_other_voice()));
    // Order: a voice that takes the other's output runs second.
    let order = if cross[0] && !cross[1] {
        [1, 0]
    } else {
        [0, 1]
    };
    let [pl, pr] = probes;
    let [vl, vr] = voices;
    let [ol, or] = outs;
    let scratch = [
        vl.retime(n, inputs[0], tz[0].map_or(&[][..], |t| t.sync)),
        vr.retime(n, inputs[1], tz[1].map_or(&[][..], |t| t.sync)),
    ];
    let retimed: [Option<(VoiceInputs<'_>, Option<TzfmInputs<'_>>)>; 2] =
        std::array::from_fn(|k| {
            scratch[k].as_ref().map(|(e, s)| {
                (
                    VoiceInputs {
                        reset: e,
                        ..*inputs[k]
                    },
                    tz[k].map(|t| TzfmInputs { sync: s, ..*t }),
                )
            })
        });
    let inputs: [&VoiceInputs<'_>; 2] =
        std::array::from_fn(|k| retimed[k].as_ref().map_or(inputs[k], |r| &r.0));
    let tz: [Option<&TzfmInputs<'_>>; 2] =
        std::array::from_fn(|k| retimed[k].as_ref().map_or(tz[k], |r| r.1.as_ref()));
    let reset_lens = [inputs[0].reset.len(), inputs[1].reset.len()];
    let mut cur = [
        vl.begin_block(n, inputs[0], ol, pl),
        vr.begin_block(n, inputs[1], or, pr),
    ];
    let idle_tz = TzfmInputs::default();
    let self_pm = tz.map(|t| t.is_some_and(|t| modulator_uses_self(&t.modulator)));
    // Every voice that reads the other does so through the coupled solver's cross path.
    let one_way_sub = cross[0] || cross[1];
    let ref_sub = quality.substeps(vl.fs);
    // Reference: every block with thru-zero FM inputs runs through the coupled solver.
    let reference_tz = ref_sub.is_some() && (tz[0].is_some() || tz[1].is_some());
    if ((cross[0] && cross[1]) || one_way_sub || self_pm[0] || self_pm[1] || reference_tz)
        && vl.tz.is_some()
        && vr.tz.is_some()
    {
        let tz0 = tz[0].unwrap_or(&idle_tz);
        let tz1 = tz[1].unwrap_or(&idle_tz);
        process_pair_coupled(
            [vl, vr],
            n,
            inputs,
            [tz0, tz1],
            &mut cur,
            [&mut ol.osc_a, &mut or.osc_a],
            ref_sub,
        );
    } else {
        vl.coupled_prev_w = None;
        vl.cross_live = false;
        vr.coupled_prev_w = None;
        vr.cross_live = false;
        let mut last = [vl.last_mod, vr.last_mod];
        let mut self_fb = [vl.last_self_fb, vr.last_self_fb];
        let mut self_ph = [vl.last_self_phase, vr.last_self_phase];
        let fb_alpha = [vl.self_fb_alpha, vr.self_fb_alpha];
        let inv_h = [vl.inv_h, vr.inv_h];
        for i in 0..n {
            for &k in &order {
                let other = last[1 - k];
                let v = if k == 0 { &mut *vl } else { &mut *vr };
                let osc_a_out = if k == 0 { &mut ol.osc_a } else { &mut or.osc_a };
                let tzk = tz[k].map(|t| {
                    let (m, next_ph) = match t.modulator {
                        Modulator::Samples(s) => (s.at(i), 0.0),
                        Modulator::OtherVoice => (other, 0.0),
                        Modulator::Mix { samples, other: w } => {
                            (w.at(i).mul_add(other, samples.at(i)), 0.0)
                        }
                        Modulator::MixWithSelf {
                            samples,
                            other: w_other,
                            own: w_own,
                        } => {
                            let beta = SELF_PM_CYCLES * w_own.at(i);
                            let ph = v.compute_self_pm_phase(i, inputs[k], t, beta, self_fb[k]);
                            (w_other.at(i).mul_add(other, samples.at(i)), ph)
                        }
                    };
                    let rate = (next_ph - self_ph[k]) * inv_h[k];
                    self_ph[k] = next_ph;
                    (t, m, rate)
                });
                if tzk.is_none() {
                    self_ph[k] = 0.0;
                }
                let out_m = v.converter_sample(i, inputs[k], &mut cur[k], tzk, osc_a_out);
                last[k] = out_m;
                self_fb[k] += fb_alpha[k] * (out_m - self_fb[k]);
            }
        }
        vl.last_mod = last[0];
        vr.last_mod = last[1];
        vl.last_self_fb = self_fb[0];
        vr.last_self_fb = self_fb[1];
        vl.last_self_phase = self_ph[0];
        vr.last_self_phase = self_ph[1];
    }
    let [sl, sr] = scratch;
    vl.restore_phase(sl);
    vr.restore_phase(sr);
    [
        StagedBlock {
            cur: cur[0],
            reset_len: reset_lens[0],
        },
        StagedBlock {
            cur: cur[1],
            reset_len: reset_lens[1],
        },
    ]
}

/// Per-sample converter state extracted ahead of coupled TZFM sub-stepping.
struct PreparedConverter {
    t0: f64,
    ma_dco: Moments,
    ct_dco: f64,
    drive: TzDrive,
    rises: [f64; 4],
    n_rises: usize,
    syncs: [f64; 4],
    n_syncs: usize,
    ea: f64,
    eb: f64,
    v_pw: f64,
}

/// Target internal coupled ODE integration rate for high-frequency / extreme-FM coupled
/// thru-zero oscillators, Hz (8 sub-steps at 2× OS, 4 at 4×, 2 at 8×, 1 at 16×).
const COUPLED_TARGET_HZ: f64 = 768_000.0;
/// Base coupled ODE integration rate for moderate instantaneous frequency (`<= 6 kHz`),
/// Hz (4 sub-steps at 2× OS, 2 at 4×, 1 at 8×/16×; RK2 phase error `< 1e-4` cycles).
const COUPLED_BASE_HZ: f64 = 384_000.0;
/// Peak instantaneous frequency threshold (Hz) above which the coupled RK2 solver steps
/// up from [`COUPLED_BASE_HZ`] to [`COUPLED_TARGET_HZ`].
const COUPLED_HIGH_FREQ_HZ: f64 = 6_000.0;
/// Memoryless continuous flyback/comparator transition width (fraction of one cycle) for
/// the instantaneous modulator of self modulation. A voice reading the other voice does
/// not use it: see [`CROSS_PATH_TAU`].
const FLYBACK_EPS: f64 = 0.10;
/// Time constant (s) of the analog path from one voice's converter output to the other
/// voice's TZFM input (output buffer and the add-on's V/I stage), one-way or mutual.
///
/// A voice sees the other's waveform with its hard edges (the saw's reset, the pulse
/// comparator) slewed by this pole in time, as the circuit does. Edges smoothed in
/// *phase* instead (a ramp over a fraction of the cycle) give the waveform steep
/// segments that the coupled pair can freeze on (the frequency through zero on both
/// sides): stalls and kHz chatter that the circuit does not have. One-way, the sampled
/// modulator puts each edge on the sample grid instead; the path keeps it where it is.
///
/// ASSUMPTION: ~80 kHz bandwidth; a brute-force reference of the pair behaves the same
/// for 0.2–2 µs (`tests/tzfm.rs`). The path is DC-coupled, as drawn in [`crate::tzfm`].
const CROSS_PATH_TAU: f64 = 2e-6;
/// Points per coupled sub-step (1.3–2.6 µs) at which the two cross paths are integrated
/// jointly ([`cross_path_pair_step`]): each point a predictor-corrector step of the two
/// cores' rates, a waveform edge inside a point placed where it falls.
const CROSS_PATH_POINTS: usize = 8;

/// Exact piecewise-linear mean and peak-deviation reciprocal `(mean, inv_peak_dev)` of
/// the CEM3396 waveshaper over `[0, v_pk]`. Reduces identically to `(0.5, 2.0)` (i.e.
/// `2·s − 1`) on pure sawtooth (`v_pk == v_peak`) and pure triangle (`v_pk == v_zero`),
/// while removing the DC offset of any morphed saw/triangle shape (`v_peak < v_pk < v_zero`)
/// so envelope-swept TZFM never shifts carrier pitch.
#[inline]
fn shaper_norm_params(v_pk: f64, v_peak: f64, v_zero: f64) -> (f64, f64) {
    if !v_pk.is_finite() || v_pk <= 1e-6 || v_peak <= 1e-6 || v_zero <= v_peak + 1e-6 {
        return (0.5, 2.0);
    }
    let (mean, s_max) = if v_pk <= v_peak {
        let sm = v_pk / v_peak;
        (0.5 * sm, sm)
    } else if v_pk <= v_zero {
        let s_end = (v_zero - v_pk) / (v_zero - v_peak);
        let area = 0.5 * v_peak + 0.5 * (v_pk - v_peak) * (1.0 + s_end);
        (area / v_pk, 1.0)
    } else {
        (0.5 * v_zero / v_pk, 1.0)
    };
    let peak_dev = mean.max(s_max - mean).max(1e-6);
    (mean, 1.0 / peak_dev)
}

/// Where a voice's ramp is over one coupled sub-step, for the cross path.
#[derive(Clone, Copy)]
enum SubRamp<'a> {
    /// A running thru-zero core, followed by its own walker ([`Track`]) at the rate the
    /// other voice's path gives it as [`cross_path_pair_step`] goes.
    Core(Track),
    /// A plain converter: its own ramp inside the sample (timer resets included),
    /// from `t_s` on, the sample being `h` long; `span` is the ramp's top.
    Converter {
        prep: &'a PreparedConverter,
        h: f64,
        t_s: f64,
        span: f64,
    },
}

/// One side of [`cross_path_pair_step`]: the voice's ramp and the converter that turns
/// it into the wire's waveform ([`wire_value`]).
#[derive(Clone, Copy)]
struct PathSide<'a> {
    ramp: SubRamp<'a>,
    shaper: &'a Shaper,
    ea: f64,
    v_pw: f64,
    v_zero: f64,
    span: Ramp,
}

/// A running core's rate law over a coupled sub-step, as the core itself steps
/// ([`Tzfm::rate_scale`]): its FM input is `depth·(other_w·m + samples)`, `m` the other
/// voice's path.
#[derive(Clone, Copy)]
struct CoreLaw<'a> {
    core: &'a Tzfm,
    depth: f64,
    samples: f64,
    other_w: f64,
    self_rate: f64,
    period: f64,
}

impl CoreLaw<'_> {
    #[inline]
    fn scale(&self, m_other: f64) -> f64 {
        let x = self.depth * self.other_w.mul_add(m_other, self.samples);
        self.core.rate_scale(x, self.self_rate, self.period)
    }
}

/// Drives a pole at `y` with the held value `m` for `x` time constants, `a = 1 − e^−x`
/// its step; returns its exact mean over that time.
#[inline]
fn pole_hold(y: &mut f64, m: f64, x: f64, a: f64) -> f64 {
    let y0 = *y;
    *y = a.mul_add(m - y0, y0);
    if x > 1e-12 {
        (y0 - m).mul_add(a / x, m)
    } else {
        y0
    }
}

impl PathSide<'_> {
    /// The pulse comparator's level while in pulse mode, as [`wire_value`] tests it.
    fn pulse_level(&self) -> Option<f64> {
        (self.ea < 0.5 && self.v_pw > 0.01 && self.v_pw < self.v_zero).then_some(self.v_pw)
    }

    /// A converter's ramp voltage a fraction `f` into point `j` (each `hp` long).
    #[inline]
    fn v_in_point(&self, j: usize, f: f64, hp: f64) -> f64 {
        match self.ramp {
            SubRamp::Core(_) => unreachable!("a core's ramp is followed by its track"),
            SubRamp::Converter { prep, h, t_s, span } => {
                #[allow(clippy::cast_precision_loss)]
                let t = (j as f64 + f).mul_add(hp, t_s);
                unmodulated_v_eq(prep, span, h, t)
            }
        }
    }

    /// Where, as fractions of point `j`, a converter's hard edges fall (its timer reset,
    /// the pulse comparator), in order; `n` of them.
    fn edges_in_point(&self, j: usize, hp: f64) -> ([f64; 4], usize) {
        let mut e = [0.0; 4];
        let mut n = 0;
        let push = |f: f64, e: &mut [f64; 4], n: &mut usize| {
            if f > 0.0 && f < 1.0 && *n < e.len() {
                e[*n] = f;
                *n += 1;
            }
        };
        let SubRamp::Converter { prep, t_s, .. } = self.ramp else {
            return (e, 0);
        };
        #[allow(clippy::cast_precision_loss)]
        let t0 = (j as f64).mul_add(hp, t_s);
        if prep.n_rises != 0 {
            push((prep.rises[0] - t0) / hp, &mut e, &mut n);
        }
        if let Some(l) = self.pulse_level() {
            // Between resets the ramp is straight in time: the crossing of the
            // comparator's level by interpolation inside each piece.
            let cuts = [0.0, if n == 1 { e[0] } else { 1.0 }, 1.0];
            for w in cuts.windows(2) {
                let (fa, fb) = (w[0], w[1]);
                if fb - fa < 1e-9 {
                    continue;
                }
                let inset = 1e-6 * (fb - fa);
                let va = self.v_in_point(j, fa + inset, hp);
                let vb = self.v_in_point(j, fb - inset, hp);
                if (va - l) * (vb - l) < 0.0 {
                    push(((l - va) / (vb - va)).mul_add(fb - fa, fa), &mut e, &mut n);
                }
            }
        }
        e[..n].sort_by(f64::total_cmp);
        (e, n)
    }
}

/// Advances both cross paths' poles `y` jointly over one coupled sub-step of `dt` seconds
/// at `points` points ([`CROSS_PATH_POINTS`] in the standard stepping). A running core's ramp is followed by its own walker
/// ([`Track`]) at its own rate law (`laws`) under the other path at each point, and the
/// converter's hard-edged output drives the voice's own pole, held between the
/// waveform's edges, which are placed where they fall inside the point (the pole's
/// response is then exact: an edge on the point grid instead jitters by up to half a
/// point, enough to throw the pair off an orbit the circuit keeps). An idle side (`None`)
/// has no path and reads as `0`.
///
/// Returns each core's mean rate scale over the sub-step, under the other path's mean
/// over each point, which the core then steps at: the core's trajectory depends only on
/// the integral of its rate, so it lands where the path followed it.
#[inline]
fn cross_path_pair_step(
    y: &mut [f64; 2],
    sides: [Option<PathSide<'_>>; 2],
    laws: [Option<CoreLaw<'_>>; 2],
    dt: f64,
    points: usize,
) -> [f64; 2] {
    #[allow(clippy::cast_precision_loss)]
    let inv_n = 1.0 / points as f64;
    let hp = dt * inv_n;
    let x = hp / CROSS_PATH_TAU;
    // Not `f64::exp`: the C runtime's can differ by an ulp between CPUs and platforms.
    let a = 1.0 - fast_exp_hi(-x);
    let mut tracks = sides.map(|s| match s {
        Some(PathSide {
            ramp: SubRamp::Core(t),
            ..
        }) => Some(t),
        _ => None,
    });
    let read = |y: [f64; 2], k: usize| if sides[k].is_some() { y[k] } else { 0.0 };
    // One point of side `k` at the rate scale `sc`: the pole moved, its mean returned.
    let point = |k: usize, j: usize, sc: f64, yk: &mut f64, track: &mut Option<Track>| -> f64 {
        let Some(side) = sides[k] else { return 0.0 };
        let wire = |v: f64| wire_value(v, side.shaper, side.ea, side.v_pw, side.v_zero, side.span);
        if let Some(track) = track.as_mut() {
            let mut acc = 0.0;
            track.run(hp, sc, side.pulse_level(), |ta, tb, v| {
                let xp = x * (tb - ta) / hp;
                let ap = if tb - ta >= hp {
                    a
                } else {
                    1.0 - fast_exp_hi(-xp)
                };
                acc += (tb - ta) / hp * pole_hold(yk, wire(v), xp, ap);
            });
            acc
        } else {
            let (edges, n) = side.edges_in_point(j, hp);
            let mut acc = 0.0;
            let mut fa = 0.0;
            for &fb in edges[..n].iter().chain(std::iter::once(&1.0)) {
                let v = side.v_in_point(j, 0.5 * (fa + fb), hp);
                let (xp, ap) = if n == 0 {
                    (x, a)
                } else {
                    (x * (fb - fa), 1.0 - fast_exp_hi(-x * (fb - fa)))
                };
                acc += (fb - fa) * pole_hold(yk, wire(v), xp, ap);
                fa = fb;
            }
            acc
        }
    };
    let scale = |k: usize, m: [f64; 2]| laws[k].map_or(1.0, |l| l.scale(read(m, 1 - k)));
    let mut scale_sum = [0.0; 2];
    for j in 0..points {
        // Predictor: each core at the rate the other path gives it at the point's start.
        let mut y_mean = [0.0; 2];
        for k in 0..2 {
            let (mut yk, mut tk) = (y[k], tracks[k]);
            y_mean[k] = point(k, j, scale(k, *y), &mut yk, &mut tk);
        }
        // Corrector: at the rate of the other path's mean over the point, which is also the
        // rate the core steps at.
        let sc = [scale(0, y_mean), scale(1, y_mean)];
        for k in 0..2 {
            point(k, j, sc[k], &mut y[k], &mut tracks[k]);
            scale_sum[k] += sc[k];
        }
    }
    scale_sum.map(|s| s * inv_n)
}

/// A converter's ramp over one cycle: its top, V, and the curvature `g = β/α`, 1/V, that
/// the mirror's Early effect gives it. The capacitor charges as `dV/dt ∝ α + β·V`, so at
/// phase `u` it stands at `V(u) = ((1 + g·top)^u − 1)/g`: linear for `g = 0`.
#[derive(Clone, Copy, Debug)]
struct Ramp {
    top: f64,
    g: f64,
}

impl Ramp {
    /// No period known yet.
    const UNKNOWN: Self = Self {
        top: f64::NAN,
        g: 0.0,
    };

    fn known(self) -> bool {
        self.top.is_finite() && self.top > 0.0
    }

    /// The phase in `[0, 1)` at which the ramp passes `v`.
    #[inline]
    fn phase_at(self, v: f64) -> f64 {
        if self.g > 0.0 {
            ln_1p_small(self.g * v) / ln_1p_small(self.g * self.top)
        } else {
            v / self.top
        }
    }
}

/// Duty of the pulse comparator (high while the ramp is below `v_pw`): the fraction of
/// the cycle the ramp spends below it (`v_pw / v_zero`, the triangle's end, while the
/// ramp is unknown).
#[inline]
fn pulse_duty(v_pw: f64, ramp: Ramp, v_zero: f64) -> f64 {
    let duty = if ramp.known() {
        ramp.phase_at(v_pw)
    } else {
        v_pw / v_zero
    };
    duty.clamp(0.01, 0.99)
}

/// The converter output a voice sends to the other voice's TZFM input, at ramp voltage
/// `v`: the sloped waveform as `2·slope − 1`, the pulse about its own duty (zero mean),
/// as the voice's output (`osc_a`) and its per-sample modulator compute it.
#[inline]
fn wire_value(v: f64, shaper: &Shaper, ea: f64, v_pw: f64, v_zero: f64, ramp: Ramp) -> f64 {
    if ea < 0.5 && v_pw > 0.01 && v_pw < v_zero {
        let duty = pulse_duty(v_pw, ramp, v_zero);
        (f64::from(u8::from(v < v_pw)) - duty) / duty.max(1.0 - duty)
    } else {
        shaper.eval_fast(v).mul_add(2.0, -1.0).clamp(-1.0, 1.0)
    }
}

/// Evaluates a converter's instantaneous, memoryless continuous zero-DC bipolar modulator
/// output from its equivalent ramp voltage `v_eq` in `[0, v_pk)`, for self modulation.
/// (Another voice reads this one through the cross path instead: [`wire_value`].) Exact identity on
/// triangle waves (already continuous at the wrap); smoothly bridges sawtooth reset
/// flyback and pulse comparator edges over [`FLYBACK_EPS`] cycles; removes DC bias on
/// both pulse waves (all widths) and morphed saw/triangle shapes.
#[inline]
fn instant_mod_out(
    v_eq: f64,
    v_pk: f64,
    shaper: &Shaper,
    ea: f64,
    v_pw: f64,
    v_peak: f64,
    v_zero: f64,
) -> f64 {
    mod_out_edges(v_eq, v_pk, shaper, ea, v_pw, v_peak, v_zero, FLYBACK_EPS)
}

/// [`instant_mod_out`] with the edge width `eps` (fraction of a cycle) given; `0` gives
/// the waveform with its hard edges.
#[inline]
#[allow(clippy::too_many_arguments)]
fn mod_out_edges(
    v_eq: f64,
    v_pk: f64,
    shaper: &Shaper,
    ea: f64,
    v_pw: f64,
    v_peak: f64,
    v_zero: f64,
    eps: f64,
) -> f64 {
    if !v_pk.is_finite() || v_pk <= 0.0 {
        return 0.0;
    }
    let u = v_eq / v_pk;
    let u = u - u.floor();
    if ea < 0.5 && v_pw > 0.01 && v_pw < v_zero {
        if v_pw >= v_pk {
            return 0.0;
        }
        let u_pw = (v_pw / v_pk).clamp(0.01, 0.99);
        let e = eps.min(0.45 * u_pw).min(0.45 * (1.0 - u_pw));
        let p = if u < e {
            u / e
        } else if u < u_pw {
            1.0
        } else if u < u_pw + e {
            1.0 - (u - u_pw) / e
        } else {
            0.0
        };
        (p - u_pw) / u_pw.max(1.0 - u_pw)
    } else {
        let s = if u < 1.0 - eps {
            shaper.eval_fast(u * v_pk)
        } else {
            let s_hi = shaper.eval_fast((1.0 - eps) * v_pk);
            let s_lo = shaper.eval_fast(0.0);
            let f = (u - (1.0 - eps)) / eps;
            f.mul_add(s_lo - s_hi, s_hi)
        };
        let (mean, inv_dev) = shaper_norm_params(v_pk, v_peak, v_zero);
        ((s - mean) * inv_dev).clamp(-1.0, 1.0)
    }
}

/// Zero-delay, sample-rate-invariant 2-stage Picard-averaged self-PM phase offset
/// (cycles). Single-valued and chaos-free for all `|beta| <= 0.45`, tracks pitch cleanly
/// across all octaves (no 6 kHz LP dulling), and telescopes to exact zero pitch drift.
#[inline]
#[allow(clippy::too_many_arguments)]
fn self_pm_offset(
    v_eq: f64,
    v_pk: f64,
    beta: f64,
    shaper: &Shaper,
    ea: f64,
    v_pw: f64,
    v_peak: f64,
    v_zero: f64,
) -> f64 {
    if !v_pk.is_finite() || v_pk <= 0.0 || beta == 0.0 {
        return 0.0;
    }
    let s0 = instant_mod_out(v_eq, v_pk, shaper, ea, v_pw, v_peak, v_zero);
    let v1 = (0.5 * beta * s0).mul_add(v_pk, v_eq);
    let s1 = instant_mod_out(v1, v_pk, shaper, ea, v_pw, v_peak, v_zero);
    0.5 * beta * (s0 + s1)
}

/// Evaluates an unmodulated converter's continuous ramp voltage at sub-sample time
/// `t_rel ∈ [0, h]` for sub-stepped one-way cross-voice TZFM at 2×/4× OS.
#[inline]
fn unmodulated_v_eq(prep: &PreparedConverter, v_pk: f64, h: f64, t_rel: f64) -> f64 {
    let v0 = prep.drive.v_ref;
    let v1 = prep.ct_dco;
    if prep.n_rises == 0 {
        let f = (t_rel / h).clamp(0.0, 1.0);
        if prep.drive.resetting || v1 < v0 {
            // Reset straddling the sample start: the wrap is completing to `v1`, never
            // sweep backwards from `v0` through the triangle peak (`v_peak`).
            f * v1
        } else {
            f.mul_add(v1 - v0, v0)
        }
    } else {
        let tr = prep.rises[0];
        let slope = (prep.drive.i0 + prep.drive.i_os) / prep.drive.c_t.max(1e-12);
        if t_rel < tr {
            (v0 + slope * t_rel).clamp(0.0, v_pk.max(v0))
        } else {
            let rem = (h - tr).max(1e-12);
            let f = ((t_rel - tr) / rem).clamp(0.0, 1.0);
            f * v1
        }
    }
}

/// Evaluates a converter's normalised bipolar modulator output over an interval of
/// duration `dt` from its `Moments`, removing duty-cycle DC in pulse mode.
#[inline]
fn moments_mod_out(m: &Moments, inv_dt: f64, ea: f64, v_pw: f64, v_zero: f64) -> f64 {
    if ea < 0.5 && v_pw > 0.01 && v_pw < v_zero {
        let duty = (v_pw / v_zero).clamp(0.01, 0.99);
        let p_frac = m.pulse[0] * inv_dt;
        (p_frac - duty) / duty.max(1.0 - duty)
    } else {
        (m.slope[0] * inv_dt).mul_add(2.0, -1.0)
    }
}

/// The causal cubic of a stream inside a sample, at the fraction `f` of it: through the
/// stream's values `hist` at the ends of the three previous samples (oldest first) and
/// `x` at this one's end, as [`crate::tzfm`]'s intra-sample FM rate takes its input
/// (no look-ahead). Written about the last end so that a held stream stays exact.
#[inline]
fn causal_cubic_at(hist: [f64; 3], x: f64, f: f64) -> f64 {
    let [x3, x2, x1] = hist;
    // Lagrange weights of the nodes −3, −2, 0 (sample ends, in samples) at `u = f − 1`.
    let u = f - 1.0;
    let l3 = -(u + 2.0) * (u + 1.0) * u / 6.0;
    let l2 = 0.5 * (u + 3.0) * (u + 1.0) * u;
    let l0 = (u + 3.0) * (u + 2.0) * (u + 1.0) / 6.0;
    l0.mul_add(x - x1, l3.mul_add(x3 - x1, l2 * (x2 - x1))) + x1
}

/// Accumulates sub-step moments on `[0, dt]` shifted by `t_s` into full-sample `[0, h]`
/// moments (`∫ w`, `∫ t·w`, `∫ t²·w`, `∫ t³·w`), preserving exact cubic anti-aliasing.
#[inline]
fn accumulate_shifted_moments(tot: &mut Moments, sub: &Moments, t_s: f64) {
    let t2 = t_s * t_s;
    let two_t = 2.0 * t_s;
    tot.slope[0] += sub.slope[0];
    tot.slope[1] += t_s.mul_add(sub.slope[0], sub.slope[1]);
    tot.slope[2] += two_t.mul_add(sub.slope[1], t2.mul_add(sub.slope[0], sub.slope[2]));
    tot.slope[3] += t_s.mul_add(
        t_s.mul_add(
            t_s.mul_add(sub.slope[0], 3.0 * sub.slope[1]),
            3.0 * sub.slope[2],
        ),
        sub.slope[3],
    );
    tot.pulse[0] += sub.pulse[0];
    tot.pulse[1] += t_s.mul_add(sub.pulse[0], sub.pulse[1]);
    tot.pulse[2] += two_t.mul_add(sub.pulse[1], t2.mul_add(sub.pulse[0], sub.pulse[2]));
    tot.pulse[3] += t_s.mul_add(
        t_s.mul_add(
            t_s.mul_add(sub.pulse[0], 3.0 * sub.pulse[1]),
            3.0 * sub.pulse[2],
        ),
        sub.pulse[3],
    );
}

/// Solves a cross-modulated pair of analog thru-zero oscillators (one-way, mutual or
/// self-modulated) jointly in sub-steps of ~1.3–2.6 µs (`COUPLED_TARGET_HZ`,
/// `COUPLED_BASE_HZ`) with exact shifted B-spline moment accumulation. Inside each
/// sub-step the two cross paths are integrated jointly ([`cross_path_pair_step`]), each
/// running core followed by its own walker; each core then steps at the mean of the rate
/// the path gave it. The result does not depend on the sub-step or the oversampling:
/// both only sample a trajectory that is integrated where its edges fall.
///
/// `ref_sub` (from [`OscQuality::Reference`]) fixes the sub-steps per sample instead:
/// every sample is cut into that many, each a single point of the cross paths, and the
/// FM input stream is read on its causal cubic ([`causal_cubic_at`]) at each sub-step.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn process_pair_coupled(
    voices: [&mut Voice; 2],
    n: usize,
    inputs: [&VoiceInputs<'_>; 2],
    tz: [&TzfmInputs<'_>; 2],
    cur: &mut [Cursor; 2],
    osc_a_out: [&mut Vec<f64>; 2],
    ref_sub: Option<usize>,
) {
    let [vl, vr] = voices;
    let [osc_a_l, osc_a_r] = osc_a_out;
    let h = vl.h;
    let (sub_max, sub_mid) = if let Some(m) = ref_sub {
        (m, m)
    } else {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let sub_max = (COUPLED_TARGET_HZ / vl.fs).round().clamp(1.0, 8.0) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let sub_mid = (COUPLED_BASE_HZ / vl.fs).round().clamp(1.0, sub_max as f64) as usize;
        (sub_max, sub_mid)
    };
    // The cross paths' points per sub-step: a reference sub-step is already shorter than
    // a standard point.
    let points = if ref_sub.is_some() {
        1
    } else {
        CROSS_PATH_POINTS
    };
    #[allow(clippy::cast_precision_loss)]
    let dt_max = h / sub_max as f64;
    #[allow(clippy::cast_precision_loss)]
    let dt_mid = h / sub_mid as f64;
    let self_alpha_max = 1.0 - (-std::f64::consts::TAU * 6_000.0 * dt_max).det_exp();
    let self_alpha_mid = 1.0 - (-std::f64::consts::TAU * 6_000.0 * dt_mid).det_exp();
    let self_alpha_1 = vl.self_fb_alpha;

    let mut self_fb = [vl.last_self_fb, vr.last_self_fb];
    let mut self_ph = [vl.last_self_phase, vr.last_self_phase];
    let mut last = [vl.last_mod, vr.last_mod];
    let mut cy = [vl.cross_y, vr.cross_y];
    let mut live = [vl.cross_live, vr.cross_live];
    let v_peak = [vl.conv_a.params().v_peak, vr.conv_a.params().v_peak];
    let v_zero = [vl.conv_a.params().v_zero, vr.conv_a.params().v_zero];

    let sample_mod_weights = |t: &TzfmInputs<'_>, i: usize| -> (f64, f64, f64, f64, Option<f64>) {
        let depth = t.depth.at(i);
        let (samp, other_w, own_w) = match t.modulator {
            Modulator::Samples(s) => (s.at(i), 0.0, 0.0),
            Modulator::OtherVoice => (0.0, 1.0, 0.0),
            Modulator::Mix { samples, other } => (samples.at(i), other.at(i), 0.0),
            Modulator::MixWithSelf {
                samples,
                other,
                own,
            } => (samples.at(i), other.at(i), own.at(i)),
        };
        let f0 = t.f0.map(|f| f.at(i));
        (depth, samp, other_w, own_w, f0)
    };

    let lerp_w = |w0: (f64, f64, f64, f64, Option<f64>),
                  w1: (f64, f64, f64, f64, Option<f64>),
                  frac: f64| {
        let depth = frac.mul_add(w1.0 - w0.0, w0.0);
        let samp = frac.mul_add(w1.1 - w0.1, w0.1);
        let other_w = frac.mul_add(w1.2 - w0.2, w0.2);
        let own_w = frac.mul_add(w1.3 - w0.3, w0.3);
        let f0 = match (w0.4, w1.4) {
            (Some(a), Some(b)) if a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0 => {
                Some(frac.mul_add(b - a, a))
            }
            (_, Some(b)) if b.is_finite() && b > 0.0 => Some(b),
            (Some(a), _) if a.is_finite() && a > 0.0 => Some(a),
            (_, b) => b,
        };
        (depth, samp, other_w, own_w, f0)
    };

    let fresh = [vl.coupled_prev_w.is_none(), vr.coupled_prev_w.is_none()];
    let mut prev_w = [
        vl.coupled_prev_w.unwrap_or_else(|| {
            if n > 0 {
                sample_mod_weights(tz[0], 0)
            } else {
                (0.0, 0.0, 0.0, 0.0, None)
            }
        }),
        vr.coupled_prev_w.unwrap_or_else(|| {
            if n > 0 {
                sample_mod_weights(tz[1], 0)
            } else {
                (0.0, 0.0, 0.0, 0.0, None)
            }
        }),
    ];

    // The FM input stream's history for its causal cubic (held before a fresh start).
    let mut samp_hist = [
        if fresh[0] {
            [prev_w[0].1; 3]
        } else {
            vl.coupled_samp_hist
        },
        if fresh[1] {
            [prev_w[1].1; 3]
        } else {
            vr.coupled_samp_hist
        },
    ];

    // Block-level peak envelope of external (`samples`) modulators so substep promotion
    // never toggles mid-waveform at audio rate as a digital modulator crosses zero.
    let samp_peak = [0, 1].map(|k| match tz[k].modulator {
        Modulator::OtherVoice => 0.0,
        Modulator::Samples(s)
        | Modulator::Mix { samples: s, .. }
        | Modulator::MixWithSelf { samples: s, .. } => match s {
            Signal::Const(v) => v.abs(),
            Signal::Samples(xs) => xs[..n.min(xs.len())]
                .iter()
                .fold(0.0_f64, |acc, &x| acc.max(x.abs())),
        },
    });

    for i in 0..n {
        let cur_w = [sample_mod_weights(tz[0], i), sample_mod_weights(tz[1], i)];
        let skip_dco = [
            vl.tz.as_deref().is_some_and(|t| {
                prev_w[0].0 > 0.0
                    && cur_w[0].0 > 0.0
                    && t.will_stay_engaged(prev_w[0].0, prev_w[0].4)
                    && t.will_stay_engaged(cur_w[0].0, cur_w[0].4)
            }),
            vr.tz.as_deref().is_some_and(|t| {
                prev_w[1].0 > 0.0
                    && cur_w[1].0 > 0.0
                    && t.will_stay_engaged(prev_w[1].0, prev_w[1].4)
                    && t.will_stay_engaged(cur_w[1].0, cur_w[1].4)
            }),
        ];
        let prep = [
            vl.prepare_converter_sample(i, inputs[0], &mut cur[0], tz[0], skip_dco[0]),
            vr.prepare_converter_sample(i, inputs[1], &mut cur[1], tz[1], skip_dco[1]),
        ];
        let v_active = [
            vl.tz.as_deref().is_some_and(Tzfm::engaged) || prev_w[0].0 != 0.0 || cur_w[0].0 != 0.0,
            vr.tz.as_deref().is_some_and(Tzfm::engaged) || prev_w[1].0 != 0.0 || cur_w[1].0 != 0.0,
        ];
        let coupling_active = v_active[0]
            && v_active[1]
            && (prev_w[0].2 != 0.0 || cur_w[0].2 != 0.0)
            && (prev_w[1].2 != 0.0 || cur_w[1].2 != 0.0);
        let has_self =
            prev_w[0].3 != 0.0 || cur_w[0].3 != 0.0 || prev_w[1].3 != 0.0 || cur_w[1].3 != 0.0;
        let self_active = (v_active[0] && (prev_w[0].3 != 0.0 || cur_w[0].3 != 0.0))
            || (v_active[1] && (prev_w[1].3 != 0.0 || cur_w[1].3 != 0.0));
        let one_way_active = !coupling_active
            && ((v_active[0] && (prev_w[0].2 != 0.0 || cur_w[0].2 != 0.0))
                || (v_active[1] && (prev_w[1].2 != 0.0 || cur_w[1].2 != 0.0)));
        let need_mod_from = [
            v_active[1] && (prev_w[1].2 != 0.0 || cur_w[1].2 != 0.0),
            v_active[0] && (prev_w[0].2 != 0.0 || cur_w[0].2 != 0.0),
        ];
        let f0_fallback = [
            (vl.measured_period > 0.0 && vl.measured_period.is_finite())
                .then_some(1.0 / vl.measured_period),
            (vr.measured_period > 0.0 && vr.measured_period.is_finite())
                .then_some(1.0 / vr.measured_period),
        ];
        let (sub, dt, self_alpha) = if ref_sub.is_some() {
            (sub_max, dt_max, self_alpha_max)
        } else if coupling_active || one_way_active || self_active {
            let est_peak = |active: bool,
                            tz_opt: Option<&Tzfm>,
                            fallback_f0: Option<f64>,
                            ext_peak: f64,
                            w0: (f64, f64, f64, f64, Option<f64>),
                            w1: (f64, f64, f64, f64, Option<f64>)|
             -> f64 {
                if !active {
                    return 0.0;
                }
                let f0 =
                    w1.4.filter(|f| f.is_finite() && *f > 0.0)
                        .or_else(|| {
                            let p = tz_opt.map_or(f64::NAN, Tzfm::measured_period);
                            (p.is_finite() && p > 0.0).then_some(1.0 / p)
                        })
                        .or(fallback_f0)
                        .unwrap_or(COUPLED_HIGH_FREQ_HZ);
                let d_max = (w0.0 * (w0.2.abs() + ext_peak))
                    .abs()
                    .max((w1.0 * (w1.2.abs() + ext_peak)).abs());
                let self_boost = 4.0 * w0.3.abs().max(w1.3.abs());
                f0 * (1.0 + 4.0 * d_max + self_boost)
            };
            let peak_hz = est_peak(
                v_active[0] || need_mod_from[0],
                vl.tz.as_deref(),
                f0_fallback[0],
                samp_peak[0],
                prev_w[0],
                cur_w[0],
            )
            .max(est_peak(
                v_active[1] || need_mod_from[1],
                vr.tz.as_deref(),
                f0_fallback[1],
                samp_peak[1],
                prev_w[1],
                cur_w[1],
            ));
            if peak_hz > COUPLED_HIGH_FREQ_HZ {
                (sub_max, dt_max, self_alpha_max)
            } else {
                (sub_mid, dt_mid, self_alpha_mid)
            }
        } else {
            (1, h, self_alpha_1)
        };
        let inv_dt = 1.0 / dt;
        #[allow(clippy::cast_precision_loss)]
        let inv_sub = 1.0 / sub as f64;
        let const_f0 = [
            prev_w[0].4.map(f64::to_bits) == cur_w[0].4.map(f64::to_bits),
            prev_w[1].4.map(f64::to_bits) == cur_w[1].4.map(f64::to_bits),
        ];
        let mut v_pk_dirty = [!const_f0[0], !const_f0[1]];
        let mut cached_v_pk = [
            vl.tz
                .as_deref()
                .expect("tz checked above")
                .v_pk(&prep[0].drive, cur_w[0].4.or(f0_fallback[0])),
            vr.tz
                .as_deref()
                .expect("tz checked above")
                .v_pk(&prep[1].drive, cur_w[1].4.or(f0_fallback[1])),
        ];

        let mut ma_tot = [Moments::default(), Moments::default()];
        let mut used_tz = [false; 2];
        // Each voice reads the other through the cross path's pole (`cy`, see
        // [`CROSS_PATH_TAU`]), one-way or mutual alike. While a voice's output drives
        // nothing its pole is idle; when it is read again it starts from the waveform.
        for k in 0..2 {
            if !need_mod_from[k] {
                live[k] = false;
            }
        }
        // The ramp each modulating voice runs on: a running core's own span, or the
        // converter's.
        let conv_ramp = [vl.converter_ramp(None), vr.converter_ramp(None)];
        let core_g = [vl.core_curvature(), vr.core_curvature()];

        for s in 0..sub {
            #[allow(clippy::cast_precision_loss)]
            let t_s = s as f64 * dt;
            #[allow(clippy::cast_precision_loss)]
            let t_e = if s + 1 == sub { h } else { (s + 1) as f64 * dt };
            #[allow(clippy::cast_precision_loss)]
            let frac_start = s as f64 * inv_sub;
            #[allow(clippy::cast_precision_loss)]
            let frac_mid = (s as f64 + 0.5) * inv_sub;

            let ws = [
                lerp_w(prev_w[0], cur_w[0], frac_start),
                lerp_w(prev_w[1], cur_w[1], frac_start),
            ];
            let mut wm = [
                lerp_w(prev_w[0], cur_w[0], frac_mid),
                lerp_w(prev_w[1], cur_w[1], frac_mid),
            ];
            if ref_sub.is_some() {
                for k in 0..2 {
                    wm[k].1 = causal_cubic_at(samp_hist[k], cur_w[k].1, frac_mid);
                }
            }

            // Where each ramp stands at t_s (the self modulation reads it there).
            if v_pk_dirty[0] || !const_f0[0] {
                cached_v_pk[0] = vl
                    .tz
                    .as_deref()
                    .expect("tz checked above")
                    .v_pk(&prep[0].drive, ws[0].4.or(f0_fallback[0]));
                v_pk_dirty[0] = false;
            }
            if v_pk_dirty[1] || !const_f0[1] {
                cached_v_pk[1] = vr
                    .tz
                    .as_deref()
                    .expect("tz checked above")
                    .v_pk(&prep[1].drive, ws[1].4.or(f0_fallback[1]));
                v_pk_dirty[1] = false;
            }
            let v_pk = cached_v_pk;
            let mut self_rate = [0.0_f64; 2];
            let v_now = [
                if need_mod_from[0] || has_self && wm[0].3 != 0.0 {
                    if v_active[0] {
                        vl.tz
                            .as_deref()
                            .expect("tz checked above")
                            .current_v_eq(&prep[0].drive, v_pk[0])
                    } else {
                        unmodulated_v_eq(&prep[0], v_pk[0], h, t_s)
                    }
                } else {
                    0.0
                },
                if need_mod_from[1] || has_self && wm[1].3 != 0.0 {
                    if v_active[1] {
                        vr.tz
                            .as_deref()
                            .expect("tz checked above")
                            .current_v_eq(&prep[1].drive, v_pk[1])
                    } else {
                        unmodulated_v_eq(&prep[1], v_pk[1], h, t_s)
                    }
                } else {
                    0.0
                },
            ];
            if has_self {
                for k in 0..2 {
                    if !v_active[k] {
                        self_ph[k] = 0.0;
                    } else if wm[k].3 != 0.0 {
                        let beta = SELF_PM_CYCLES * wm[k].3;
                        let pulse_mode =
                            prep[k].ea < 0.5 && prep[k].v_pw > 0.01 && prep[k].v_pw < v_zero[k];
                        let next_ph = if pulse_mode {
                            // Pulse self-PM: hard comparator edges violate |d(self_pm)/du| < 1
                            // on the zero-lag RK2 feedback loop and trigger period-4 subharmonic
                            // bifurcation at full depth; use the substepped 6 kHz LP feedback.
                            beta * self_fb[k]
                        } else {
                            let sh = if k == 0 { &vl.shaper_a } else { &vr.shaper_a };
                            self_pm_offset(
                                v_now[k],
                                v_pk[k],
                                beta,
                                sh,
                                prep[k].ea,
                                prep[k].v_pw,
                                v_peak[k],
                                v_zero[k],
                            )
                        };
                        self_rate[k] = (next_ph - self_ph[k]) * inv_dt;
                        self_ph[k] = next_ph;
                    } else if self_ph[k] != 0.0 {
                        self_rate[k] = -self_ph[k] * inv_dt;
                        self_ph[k] = 0.0;
                    }
                }
            } else {
                self_ph = [0.0; 2];
            }
            let span = [0, 1].map(|k| {
                if v_active[k] {
                    Ramp {
                        top: v_pk[k],
                        g: core_g[k],
                    }
                } else {
                    conv_ramp[k]
                }
            });
            for k in 0..2 {
                if need_mod_from[k] && !live[k] {
                    // The path follows the waveform within microseconds: start it there.
                    let (v, p) = if k == 0 {
                        (&*vl, &prep[0])
                    } else {
                        (&*vr, &prep[1])
                    };
                    cy[k] = wire_value(v_now[k], &v.shaper_a, p.ea, p.v_pw, v_zero[k], span[k]);
                    live[k] = true;
                }
            }
            let track = [0, 1].map(|k| {
                let v = if k == 0 { &*vl } else { &*vr };
                let period = wm[k].4.or(f0_fallback[k]).map_or(f64::NAN, |f| 1.0 / f);
                v.tz.as_deref()
                    .and_then(|c| c.track(&prep[k].drive, v_pk[k], period))
            });
            // Only voices whose output modulates the other voice run their path (skips the
            // unmodulated carrier side during one-way FM and both sides during standalone
            // self-PM).
            let sides = [0, 1].map(|k| {
                if !need_mod_from[k] {
                    return None;
                }
                let (v, p) = if k == 0 {
                    (&*vl, &prep[0])
                } else {
                    (&*vr, &prep[1])
                };
                Some(PathSide {
                    ramp: match (v_active[k], track[k]) {
                        (true, Some(t)) => SubRamp::Core(t),
                        _ => SubRamp::Converter {
                            prep: p,
                            h,
                            t_s,
                            span: span[k].top,
                        },
                    },
                    shaper: &v.shaper_a,
                    ea: p.ea,
                    v_pw: p.v_pw,
                    v_zero: v_zero[k],
                    span: span[k],
                })
            });
            let laws = [0, 1].map(|k| {
                if !v_active[k] {
                    return None;
                }
                let v = if k == 0 { &*vl } else { &*vr };
                let core = v.tz.as_deref().expect("tz checked above");
                let period = wm[k].4.or(f0_fallback[k]).map_or(f64::NAN, |f| 1.0 / f);
                Some(CoreLaw {
                    core,
                    depth: wm[k].0,
                    samples: wm[k].1,
                    other_w: if need_mod_from[1 - k] { wm[k].2 } else { 0.0 },
                    self_rate: self_rate[k],
                    period,
                })
            });
            let rate_scale = cross_path_pair_step(&mut cy, sides, laws, dt, points);

            // Advance active TZFM cores over [t_s, t_s + dt] at the mean rate the paths
            // gave them (constant over the sub-step, no lag) with exact analytical moment
            // accumulation; unmodulated one-way modulators reuse exact `ma_dco`.
            for k in 0..2 {
                if !v_active[k] {
                    continue;
                }
                let (depth, samp, _, _, f0) = wm[k];

                let mut sr = [0.0_f64; 4];
                let mut nsr = 0;
                if prep[k].n_rises != 0 {
                    for &tau in &prep[k].rises[..prep[k].n_rises] {
                        if tau >= t_s && (tau < t_e || s + 1 == sub) && nsr < sr.len() {
                            sr[nsr] = tau - t_s;
                            nsr += 1;
                        }
                    }
                }
                let mut ss = [0.0_f64; 4];
                let mut nss = 0;
                if prep[k].n_syncs != 0 {
                    for &tau in &prep[k].syncs[..prep[k].n_syncs] {
                        if tau >= t_s && (tau < t_e || s + 1 == sub) && nss < ss.len() {
                            ss[nss] = tau - t_s;
                            nss += 1;
                        }
                    }
                }

                let v = if k == 0 { &mut *vl } else { &mut *vr };
                let core = v.tz.as_deref_mut().expect("tz checked above");
                let known_v_pk = if const_f0[k] && nsr == 0 {
                    Some(v_pk[k])
                } else {
                    None
                };
                // The comparator's level from the sub-step's start.
                let drive = TzDrive {
                    v_pw: prep[k].drive.v_pw.shifted(t_s),
                    ..prep[k].drive
                };
                if let Some(mt) = core.step_constant_rate(
                    prep[k].t0 + t_s,
                    dt,
                    &drive,
                    &v.shaper_a,
                    &sr[..nsr],
                    &ss[..nss],
                    depth,
                    depth * samp,
                    self_rate[k],
                    f0,
                    known_v_pk,
                    Some(rate_scale[k]),
                    s == 0,
                    s + 1 == sub,
                ) {
                    used_tz[k] = true;
                    accumulate_shifted_moments(&mut ma_tot[k], &mt, t_s);
                    if has_self {
                        let sm = moments_mod_out(&mt, inv_dt, prep[k].ea, prep[k].v_pw, v_zero[k]);
                        self_fb[k] += self_alpha * (sm - self_fb[k]);
                    }
                } else {
                    let s_avg = prep[k].ma_dco.slope[0] * v.inv_h;
                    let p_avg = prep[k].ma_dco.pulse[0] * v.inv_h;
                    let dt2 = dt * dt;
                    let (d0, d1, d2, d3) = (dt, 0.5 * dt2, dt2 * dt / 3.0, 0.25 * dt2 * dt2);
                    let fallback = Moments {
                        slope: [s_avg * d0, s_avg * d1, s_avg * d2, s_avg * d3],
                        pulse: [p_avg * d0, p_avg * d1, p_avg * d2, p_avg * d3],
                    };
                    accumulate_shifted_moments(&mut ma_tot[k], &fallback, t_s);
                    if has_self {
                        let sm = moments_mod_out(
                            &prep[k].ma_dco,
                            v.inv_h,
                            prep[k].ea,
                            prep[k].v_pw,
                            v_zero[k],
                        );
                        self_fb[k] += self_alpha * (sm - self_fb[k]);
                    }
                }
                if f0.is_none() && nsr > 0 {
                    v_pk_dirty[k] = true;
                }
            }
        }

        prev_w = cur_w;
        for k in 0..2 {
            samp_hist[k] = [samp_hist[k][1], samp_hist[k][2], cur_w[k].1];
        }
        for k in 0..2 {
            let v = if k == 0 { &mut *vl } else { &mut *vr };
            let osc_a_vec = if k == 0 { &mut *osc_a_l } else { &mut *osc_a_r };
            let (ma, ct) = if used_tz[k] {
                let ct = match v.tz.as_deref() {
                    Some(tz) if tz.engaged() => tz.v_eq(),
                    _ => prep[k].ct_dco,
                };
                (ma_tot[k], ct)
            } else {
                (prep[k].ma_dco, prep[k].ct_dco)
            };
            last[k] = v.finish_converter_sample(
                i,
                inputs[k],
                &cur[k],
                ma,
                ct,
                prep[k].ea,
                prep[k].eb,
                prep[k].v_pw,
                if used_tz[k] {
                    Ramp {
                        top: cached_v_pk[k],
                        g: core_g[k],
                    }
                } else {
                    conv_ramp[k]
                },
                osc_a_vec,
            );
            if !(has_self && v_active[k]) {
                self_fb[k] += v.self_fb_alpha * (last[k] - self_fb[k]);
            }
        }
    }

    if n > 0 {
        vl.coupled_prev_w = Some(prev_w[0]);
        vr.coupled_prev_w = Some(prev_w[1]);
        vl.coupled_samp_hist = samp_hist[0];
        vr.coupled_samp_hist = samp_hist[1];
    }

    vl.last_mod = last[0];
    vr.last_mod = last[1];
    vl.cross_y = cy[0];
    vr.cross_y = cy[1];
    vl.cross_live = live[0];
    vr.cross_live = live[1];
    vl.last_self_fb = self_fb[0];
    vr.last_self_fb = self_fb[1];
    vl.last_self_phase = self_ph[0];
    vr.last_self_phase = self_ph[1];
}

/// Slim converter-side results of one sample for the filter pass (32 bytes).
#[derive(Debug, Clone, Copy)]
struct Staged {
    v15: f64,
    control: Control,
    four_pole: bool,
}

const _: () = assert!(std::mem::size_of::<Staged>() == 32);

/// Optional converter-side probe values captured only when [`Probes`] are requested.
#[derive(Debug, Clone, Copy)]
struct ProbeStage {
    ct: f64,
    mix: f64,
    slope: f64,
}

impl Voice {
    /// Builds a voice with its own drawn supplies.
    #[must_use]
    pub fn new(params: VoiceParams) -> Self {
        let mut d = Draw::new(Rng::stream(params.seed, "supplies"), params.tolerances);
        let supplies = Supplies::draw(&mut d);
        Self::with_supplies(params, supplies)
    }

    /// Builds a voice on given supply rails (a board shares them between voices).
    #[must_use]
    pub fn with_supplies(params: VoiceParams, supplies: Supplies) -> Self {
        let comp = VoiceComponents::draw(params.seed, params.tolerances, supplies);
        Self::from_components(params, comp)
    }

    /// Builds a voice from explicit components.
    #[must_use]
    pub fn from_components(params: VoiceParams, comp: VoiceComponents) -> Self {
        let fs = params.sample_rate_hz;
        let t_ambient = kelvin(params.temperature_c);
        let th = params.thermal;
        let t_chip = if th.enabled && th.start_warm {
            t_ambient + th.power_w * th.theta_ja
        } else {
            t_ambient
        };
        let noise_seed = params.noise.then_some(params.seed);
        let mut pins = comp.pins.clone();
        pins.set_temperature(t_chip);
        let converter_a = comp.converter_a;
        let s_b = comp.converter_b.shaper(0.0);
        let h = 1.0 / fs;
        let vt = thermal_voltage(t_chip);
        let bal_scale = comp.mixer.bal_slope / vt;
        let mut v = Self {
            conv_a: WaveConverter::new(converter_a, t_ambient),
            band_limit: MixBandLimit::new(comp.mixer.bandwidth_hz, fs),
            filter: Filter::new(comp.filter, fs, t_chip, t_ambient, params.noise),
            vca: Vca::new(comp.vca, fs, t_chip, params.noise),
            out: OutputStage::new(comp.output, fs, t_ambient, noise_seed),
            pins,
            comp,
            params,
            fs,
            h,
            sample: 0,
            t_ambient,
            t_chip,
            four_pole: false,
            kernel_buf: [[0.0; 2]; 5],
            s_b,
            hf_trim_en: fs < 120_000.0 && params.kernel == AntiAliasKernel::CubicSf3,
            hf_trim_z: [0.0; 2],
            rng_dco: Rng::stream(params.seed, "noise.dco"),
            rng_vcf: Rng::stream(params.seed, "noise.vcf"),
            sigma_pin15: 0.0,
            events: Vec::with_capacity(8),
            last_cv: [0.0; 11],
            vt,
            noise_dco: Vec::new(),
            noise_vcf: Vec::new(),
            stage: Vec::new(),
            stage_vcf: Vec::new(),
            stage_probes: Vec::new(),
            tz: None,
            last_mod: 0.0,
            cross_y: 0.0,
            cross_live: false,
            last_self_fb: 0.0,
            self_fb_alpha: 1.0 - (-std::f64::consts::TAU * 6_000.0 * h).det_exp(),
            last_self_phase: 0.0,
            coupled_prev_w: None,
            coupled_samp_hist: [0.0; 3],
            last_rise_t: f64::NAN,
            measured_period: f64::NAN,
            pw_prev: f64::NAN,
            pw_end: f64::NAN,
            shaper_a: Shaper::new(&converter_a),
            gate: gate_for(params.vca_gate, fs),
            phase: params
                .vca_gate
                .resets_phase()
                .then(|| Box::new(PhaseReset::new())),
            phase_edges: Vec::new(),
            phase_sync: Vec::new(),
            inv_h: fs,
            inv_h2: fs * fs,
            inv_h3: fs * fs * fs,
            inv_h4: fs * fs * fs * fs,
            norm_h3: 0.5 * fs * fs * fs,
            wsel_key: u64::MAX,
            wsel_v: f64::NAN,
            wsel_ea: 0.0,
            wsel_eb: 0.0,
            bal_key: u64::MAX,
            bal_v: f64::NAN,
            bal_ga: 0.0,
            bal_scale,
        };
        v.conv_a.set_precision(params.precision);
        v.filter.set_precision(params.precision);
        v.vca.set_precision(params.precision);
        v.out.set_precision(params.precision);
        v.vca.set_headroom(params.headroom);
        // The stock staging keeps the return path's earlier (backward Euler) fallback
        // numerics too, so that it reproduces the earlier output exactly.
        if params.headroom == Headroom::Stock {
            v.out.set_theta(1.0);
        }
        v.sigma_pin15 = if params.noise {
            sample_sigma(v.filter.pin15_noise_psd(), fs)
        } else {
            0.0
        };
        v
    }

    /// Drawn components.
    #[must_use]
    pub const fn components(&self) -> &VoiceComponents {
        &self.comp
    }

    /// Construction parameters.
    #[must_use]
    pub const fn params(&self) -> &VoiceParams {
        &self.params
    }

    /// Internal sample rate, Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> f64 {
        self.fs
    }

    /// Time at the start of the next block, s.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.sample as f64 * self.h
    }

    /// Samples processed so far.
    #[must_use]
    pub const fn sample_index(&self) -> u64 {
        self.sample
    }

    /// Chip junction temperature, °C.
    #[must_use]
    pub fn chip_temperature_c(&self) -> f64 {
        self.t_chip - crate::physics::ZERO_CELSIUS
    }

    /// Changes the ambient temperature (°C). External parts follow at once; the chip
    /// follows with its thermal time constant if self-heating is enabled.
    pub fn set_ambient_temperature(&mut self, t_c: f64) {
        self.t_ambient = kelvin(t_c);
        self.conv_a.set_temperature(self.t_ambient);
        if !self.params.thermal.enabled {
            self.t_chip = self.t_ambient;
        }
        self.apply_chip_temperature();
    }

    fn apply_chip_temperature(&mut self) {
        self.filter.set_temperature(self.t_chip, self.t_ambient);
        self.vca.set_temperature(self.t_chip);
        self.pins.set_temperature(self.t_chip);
        self.vt = thermal_voltage(self.t_chip);
        self.bal_scale = self.comp.mixer.bal_slope / self.vt;
        self.bal_key = u64::MAX;
        self.bal_v = f64::NAN;
    }

    /// The filter (for inspection).
    #[must_use]
    pub const fn filter(&self) -> &Filter {
        &self.filter
    }

    /// Converter A (for inspection).
    #[must_use]
    pub const fn converter(&self) -> &WaveConverter {
        &self.conv_a
    }

    /// Selects how the converter integrates its resets (default: the tables).
    pub fn set_reset_solver(&mut self, solver: crate::dco::ResetSolver) {
        self.conv_a.set_reset_solver(solver);
    }

    /// The VCA (for inspection).
    #[must_use]
    pub const fn vca(&self) -> &Vca {
        &self.vca
    }

    /// The return path (for inspection).
    #[must_use]
    pub const fn output_stage(&self) -> &OutputStage {
        &self.out
    }

    /// Current into control pin `pin` at voltage `v`, A (negative: out of the pin).
    #[must_use]
    pub fn cv_pin_current(&self, pin: CvPin, v: f64) -> f64 {
        self.pins.current(pin, v)
    }

    /// Currents into all control pins at the voltages of the last processed sample.
    #[must_use]
    pub fn cv_pin_currents(&self) -> [(CvPin, f64); 11] {
        CvPin::ALL.map(|p| (p, self.pins.current(p, self.last_cv[p as usize])))
    }

    #[inline]
    fn sig(&self, x: f64) -> f64 {
        if self.params.precision == Precision::Fast {
            if x > 22.0 {
                1.0
            } else if x < -22.0 {
                0.0
            } else {
                0.5 * (1.0 + fast_tanh(0.5 * x))
            }
        } else {
            logistic(x)
        }
    }

    /// Wave-select enables (A, B) at `v`, cached across unchanged samples.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn select(&mut self, v: f64) -> (f64, f64) {
        let bits = v.to_bits();
        if bits == self.wsel_key {
            return (self.wsel_ea, self.wsel_eb);
        }
        if self.params.precision == Precision::Fast && (v - self.wsel_v).abs() < 1e-6 {
            self.wsel_key = bits;
            return (self.wsel_ea, self.wsel_eb);
        }
        self.select_slow(v, bits)
    }

    #[cold]
    #[inline(never)]
    fn select_slow(&mut self, v: f64, bits: u64) -> (f64, f64) {
        self.wsel_key = bits;
        self.wsel_v = v;
        let m = &self.comp.mixer;
        let inv_w = 1.0 / m.select_width;
        let [t1, t2, t3] = m.thresholds;
        let (ea, eb) = if self.params.precision == Precision::Fast {
            (
                self.sig(-(v - t1) * inv_w) + self.sig((v - t3) * inv_w),
                self.sig(-(v - t2) * inv_w),
            )
        } else {
            let w = m.select_width;
            (
                self.sig(-(v - t1) / w) + self.sig((v - t3) / w),
                self.sig(-(v - t2) / w),
            )
        };
        self.wsel_ea = ea;
        self.wsel_eb = eb;
        (ea, eb)
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn balance_gain(&mut self, v_bal: f64) -> f64 {
        let bits = v_bal.to_bits();
        if bits == self.bal_key {
            return self.bal_ga;
        }
        if self.params.precision == Precision::Fast && (v_bal - self.bal_v).abs() < 1e-6 {
            self.bal_key = bits;
            return self.bal_ga;
        }
        self.balance_gain_slow(v_bal, bits)
    }

    #[cold]
    #[inline(never)]
    fn balance_gain_slow(&mut self, v_bal: f64, bits: u64) -> f64 {
        self.bal_key = bits;
        self.bal_v = v_bal;
        let mx = &self.comp.mixer;
        let arg = if self.params.precision == Precision::Fast {
            (v_bal - mx.bal_offset) * self.bal_scale
        } else {
            (v_bal - mx.bal_offset) * mx.bal_slope / self.vt
        };
        let ga = self.sig(arg);
        self.bal_ga = ga;
        ga
    }

    /// Processes `n` samples.
    ///
    /// # Panics
    ///
    /// Panics if a sample stream in `inputs` is shorter than `n`.
    pub fn process(
        &mut self,
        n: usize,
        inputs: &VoiceInputs<'_>,
        out: &mut VoiceOutput,
        mut probes: Option<&mut Probes>,
    ) {
        let scratch = self.retime(n, inputs, &[]);
        let retimed;
        let inputs = match &scratch {
            Some((e, _)) => {
                retimed = VoiceInputs {
                    reset: e,
                    ..*inputs
                };
                &retimed
            }
            None => inputs,
        };
        let mut cur = self.begin_block(n, inputs, out, probes.as_deref_mut());
        self.last_self_phase = 0.0;
        self.coupled_prev_w = None;
        self.cross_live = false;
        for i in 0..n {
            let out_m = self.converter_sample(i, inputs, &mut cur, None, &mut out.osc_a);
            self.last_mod = out_m;
            self.last_self_fb += self.self_fb_alpha * (out_m - self.last_self_fb);
        }
        self.finish_block(n, inputs, &cur, out, probes);
        self.restore_phase(scratch);
    }

    /// Processes `n` samples with the thru-zero FM add-on (see [`crate::tzfm`]); the
    /// modulator must be a sample stream (cross-voice modulation runs through
    /// [`process_pair`]). Without a configured add-on, or at depth 0, the output is
    /// bit-identical to [`Voice::process`]. It steps the oscillator the standard way
    /// ([`OscQuality::Standard`]); the reference stepping runs through
    /// [`process_pair_with`].
    ///
    /// # Panics
    ///
    /// Panics if a stream is shorter than `n` or the modulator is
    /// [`Modulator::OtherVoice`].
    pub fn process_tzfm(
        &mut self,
        n: usize,
        inputs: &VoiceInputs<'_>,
        tz: &TzfmInputs<'_>,
        out: &mut VoiceOutput,
        mut probes: Option<&mut Probes>,
    ) {
        assert!(
            !tz.modulator.uses_other_voice(),
            "cross-voice modulation needs process_pair"
        );
        assert!(tz_len_ok(tz, n), "TZFM streams shorter than the block");
        let scratch = self.retime(n, inputs, tz.sync);
        let (retimed, tz_retimed);
        let (inputs, tz) = match &scratch {
            Some((e, s)) => {
                retimed = VoiceInputs {
                    reset: e,
                    ..*inputs
                };
                tz_retimed = TzfmInputs { sync: s, ..*tz };
                (&retimed, &tz_retimed)
            }
            None => (inputs, tz),
        };
        let mut cur = self.begin_block(n, inputs, out, probes.as_deref_mut());
        self.coupled_prev_w = None;
        self.cross_live = false;
        match tz.modulator {
            Modulator::Samples(ms) => {
                self.last_self_phase = 0.0;
                for i in 0..n {
                    let out_m = self.converter_sample(
                        i,
                        inputs,
                        &mut cur,
                        Some((tz, ms.at(i), 0.0)),
                        &mut out.osc_a,
                    );
                    self.last_mod = out_m;
                    self.last_self_fb += self.self_fb_alpha * (out_m - self.last_self_fb);
                }
            }
            Modulator::MixWithSelf { samples, own, .. } => {
                for i in 0..n {
                    let beta = SELF_PM_CYCLES * own.at(i);
                    let next_ph =
                        self.compute_self_pm_phase(i, inputs, tz, beta, self.last_self_fb);
                    let rate = (next_ph - self.last_self_phase) * self.inv_h;
                    self.last_self_phase = next_ph;
                    let out_m = self.converter_sample(
                        i,
                        inputs,
                        &mut cur,
                        Some((tz, samples.at(i), rate)),
                        &mut out.osc_a,
                    );
                    self.last_mod = out_m;
                    self.last_self_fb += self.self_fb_alpha * (out_m - self.last_self_fb);
                }
            }
            Modulator::OtherVoice | Modulator::Mix { .. } => {
                unreachable!("uses_other_voice checked above");
            }
        }
        self.finish_block(n, inputs, &cur, out, probes);
        self.restore_phase(scratch);
    }

    /// Enables (or with `None` removes) the thru-zero FM add-on on converter A.
    pub fn set_tzfm(&mut self, cfg: Option<TzfmConfig>) {
        self.tz = cfg.map(|c| Box::new(Tzfm::new(c)));
        self.coupled_prev_w = None;
        self.cross_live = false;
        self.cross_y = 0.0;
    }

    /// Toggles thru-zero frequency reversal on the active TZFM add-on without resetting
    /// oscillator phase.
    pub fn set_tzfm_thru_zero(&mut self, on: bool) {
        if let Some(tz) = self.tz.as_deref_mut() {
            tz.set_thru_zero(on);
        }
    }

    /// Gain CV below which the VCA counts as closed (−90 dB), V.
    #[must_use]
    pub fn vca_closed_below(&self) -> f64 {
        self.vca.closed_below()
    }

    /// Switches the active analog filter topology / multimode response live with a ~2 ms
    /// clickless crossfade.
    pub fn set_filter_type(&mut self, ty: crate::filter::FilterType) {
        self.filter.set_filter_type(ty);
    }

    /// The active analog filter topology / multimode response.
    #[must_use]
    pub const fn filter_type(&self) -> crate::filter::FilterType {
        self.filter.filter_type()
    }

    /// Switches the VCA gate mode (a global setting, flipped at any time). A gate taken
    /// out drops its lag (the VCA jumps to the firmware's CV); one put in starts closed
    /// (a sounding note pauses until the next zero). The phase reset taken out drops its
    /// delay (the oscillator returns to the DSP's timing at its next pulse).
    pub fn set_vca_gate(&mut self, mode: VcaGate) {
        if mode == self.params.vca_gate {
            return;
        }
        self.params.vca_gate = mode;
        self.gate = gate_for(mode, 1.0 / self.h);
        self.phase = mode.resets_phase().then(|| Box::new(PhaseReset::new()));
    }

    /// The zero-cross VCA gate, if enabled.
    #[must_use]
    pub fn vca_gate(&self) -> Option<&ZeroCrossGate> {
        self.gate.as_deref()
    }

    /// The oscillator phase reset, if enabled.
    #[must_use]
    pub fn phase_reset(&self) -> Option<&PhaseReset> {
        self.phase.as_deref()
    }

    /// With the phase reset: the block's reset edges and sync instants, delayed (taken
    /// from the voice's scratch; give them back with [`Voice::restore_phase`]).
    fn retime(
        &mut self,
        n: usize,
        inputs: &VoiceInputs<'_>,
        sync: &[f64],
    ) -> Option<(Vec<LogicEdge>, Vec<f64>)> {
        let p = self.phase.as_deref_mut()?;
        let (mut e, mut s) = (
            std::mem::take(&mut self.phase_edges),
            std::mem::take(&mut self.phase_sync),
        );
        #[allow(clippy::cast_precision_loss)]
        let t_end = (self.sample + n as u64) as f64 * self.h;
        p.block(t_end, inputs.reset, sync, inputs.onset, &mut e, &mut s);
        Some((e, s))
    }

    fn restore_phase(&mut self, scratch: Option<(Vec<LogicEdge>, Vec<f64>)>) {
        if let Some((e, s)) = scratch {
            self.phase_edges = e;
            self.phase_sync = s;
        }
    }

    /// The thru-zero FM add-on, if configured.
    #[must_use]
    pub fn tzfm(&self) -> Option<&Tzfm> {
        self.tz.as_deref()
    }

    /// Start of a block: clears the outputs, advances the chip temperature and draws the
    /// block's noise.
    fn begin_block(
        &mut self,
        n: usize,
        inputs: &VoiceInputs<'_>,
        out: &mut VoiceOutput,
        probes: Option<&mut Probes>,
    ) -> Cursor {
        assert!(inputs.len_ok(n), "input streams shorter than the block");
        out.adc1.clear();
        out.iv_out.clear();
        out.osc_a.clear();
        out.adc1.reserve(n);
        out.iv_out.reserve(n);
        out.osc_a.reserve(n);
        let record_probes = probes.is_some();
        if let Some(p) = probes {
            p.clear();
        }
        self.update_thermal(n);
        // Every noise stream is drawn ahead for the block, in the order the samples
        // consume it.
        let noise = self.params.noise;
        let pin15_noise = self.sigma_pin15 > 0.0;
        let vcf_per_sample = usize::from(pin15_noise) + 5 * usize::from(noise);
        self.noise_dco.resize(if noise { n } else { 0 }, 0.0);
        self.noise_vcf.resize(vcf_per_sample * n, 0.0);
        let (dco, rng_dco) = (&mut self.noise_dco, &mut self.rng_dco);
        let (vcf, rng_vcf) = (&mut self.noise_vcf, &mut self.rng_vcf);
        // One loop over all five generators, so their dependency chains overlap.
        if self.params.precision == Precision::Fast {
            self.out.clear_noise();
            if !dco.is_empty() {
                rng_dco.fill_gaussian_fast(dco);
            }
            if !vcf.is_empty() {
                rng_vcf.fill_gaussian_fast(vcf);
            }
        } else {
            self.out.prepare_noise_with(n, |i, zig| {
                if let Some(z) = dco.get_mut(i) {
                    *z = rng_dco.gaussian_in(zig);
                }
                for z in &mut vcf[i * vcf_per_sample..(i + 1) * vcf_per_sample] {
                    *z = rng_vcf.gaussian_in(zig);
                }
            });
        }
        // Converter, mixer and the filter's control laws for the whole block first:
        // none of them depends on the signal path that follows, their dependency chains
        // are independent of each other (so the core overlaps them), and two short loops
        // keep each chain visible to the out-of-order window.
        self.stage.clear();
        self.stage.reserve(n);
        self.stage_probes.clear();
        if record_probes {
            self.stage_probes.reserve(n);
        }
        Cursor {
            noise,
            pin15_noise,
            vcf_per_sample,
            record_probes,
            ..Cursor::default()
        }
    }

    /// Computes the zero-delay 2-stage Picard self-PM phase offset (cycles) for sample `i`,
    /// falling back to `beta * self_fb` when no TZFM core is configured.
    #[inline]
    fn compute_self_pm_phase(
        &mut self,
        i: usize,
        inputs: &VoiceInputs<'_>,
        tz: &TzfmInputs<'_>,
        beta: f64,
        self_fb: f64,
    ) -> f64 {
        if beta != 0.0 && self.tz.is_some() {
            let (ea, _) = self.select(inputs.cv.wave_select.at(i));
            let pa = self.conv_a.params();
            let v_pw = inputs.cv.pulse_width_a.at(i) + pa.pw_offset;
            let v_peak = pa.v_peak;
            let v_zero = pa.v_zero;
            if ea < 0.5 && v_pw > 0.01 && v_pw < v_zero {
                return beta * self_fb;
            }
            let drive = TzDrive {
                i0: self.conv_a.charge_current(),
                i_os: pa.i_offset,
                v_a: pa.mirror_va,
                c_t: pa.ct + pa.c_stray,
                v_ref: self.conv_a.ct_voltage(),
                resetting: self.conv_a.resetting(),
                v_pw: Threshold::constant(v_pw),
            };
            let f0 = tz.f0.map(|f| f.at(i));
            let tz_core = self.tz.as_deref().expect("tz checked above");
            let v_pk = tz_core.v_pk(&drive, f0);
            let v_eq = tz_core.current_v_eq(&drive, v_pk);
            self_pm_offset(v_eq, v_pk, beta, &self.shaper_a, ea, v_pw, v_peak, v_zero)
        } else {
            beta * self_fb
        }
    }

    /// The converter, mixer and filter-control part of sample `i`; returns converter A's
    /// normalised sloped waveform over the sample (the cross-voice modulator).
    // One call site per loop; inlining keeps the per-sample state in registers.
    #[inline(always)]
    #[allow(clippy::too_many_lines, clippy::inline_always)]
    fn converter_sample(
        &mut self,
        i: usize,
        inputs: &VoiceInputs<'_>,
        cur: &mut Cursor,
        tz: Option<(&TzfmInputs<'_>, f64, f64)>,
        osc_a_out: &mut Vec<f64>,
    ) -> f64 {
        let h = self.h;
        let cv = &inputs.cv;
        let noise = cur.noise;
        let t0 = (self.sample + i as u64) as f64 * h;
        let t1 = t0 + h;
        // Converter events inside this sample, merged in time order.
        self.events.clear();
        loop {
            let r = inputs.reset.get(cur.ri).filter(|e| e.time < t1);
            let g = inputs.range.get(cur.gi).filter(|e| e.time < t1);
            let (e, ev) = match (r, g) {
                (Some(r), Some(g)) if g.time < r.time => {
                    cur.gi += 1;
                    (g, ConverterEvent::Range(g.high))
                }
                (Some(r), _) => {
                    cur.ri += 1;
                    (r, ConverterEvent::Timer(r.high))
                }
                (None, Some(g)) => {
                    cur.gi += 1;
                    (g, ConverterEvent::Range(g.high))
                }
                (None, None) => break,
            };
            debug_assert!(e.time >= t0 - h, "edge before the block start");
            self.events.push(((e.time - t0).max(0.0), ev));
        }
        while let Some(e) = inputs
            .four_pole
            .get(cur.fi)
            .filter(|e| e.time < t0 + 0.5 * h)
        {
            self.four_pole = e.high;
            cur.fi += 1;
        }
        let v_ws_a = cv.wave_shape_a.at(i);
        let v_pw_a = cv.pulse_width_a.at(i);
        let pw_knots = self.pw_knots(v_pw_a);
        let v_wsel = cv.wave_select.at(i);

        // Converter A over the sample, converter B with its CT pin grounded.
        let (v_ref, resetting) = (self.conv_a.ct_voltage(), self.conv_a.resetting());
        let skip_dco_moments = v_ws_a > self.conv_a.params().vi_offset + 0.05
            && tz.is_some_and(|(tzi, _, _)| {
                self.tz.as_deref().is_some_and(|core| {
                    core.will_stay_engaged(tzi.depth.at(i), tzi.f0.map(|f| f.at(i)))
                })
            });
        let mut ma: Moments = if skip_dco_moments {
            self.conv_a.advance_state_only(h, v_ws_a, &self.events);
            Moments::default()
        } else {
            self.conv_a.advance_pw(h, v_ws_a, pw_knots, &self.events)
        };
        if noise {
            self.conv_a.add_shot_noise(h, self.noise_dco[i]);
        }
        for &(tau, ev) in &self.events {
            if ev == ConverterEvent::Timer(true) {
                let tr = t0 + tau;
                if self.last_rise_t.is_finite() {
                    let p = tr - self.last_rise_t;
                    if p > 1e-6 && p < 1.0 {
                        self.measured_period = p;
                    }
                }
                self.last_rise_t = tr;
            }
        }
        let mut ct = self.conv_a.ct_voltage();
        if let Some((tzi, m, self_phase_rate)) = tz
            && let Some(mt) = self.tz_sample(
                i,
                t0,
                tzi,
                m,
                self_phase_rate,
                cur,
                v_ref,
                resetting,
                pw_knots,
            )
        {
            ma = mt;
            ct = self.tz.as_deref().map_or(ct, Tzfm::v_eq);
        }
        let (ea, eb) = self.select(v_wsel);
        let v_pw = v_pw_a + self.conv_a.params().pw_offset;
        let ramp = self.converter_ramp(tz.and_then(|(tzi, _, _)| tzi.f0.map(|f| f.at(i))));
        self.finish_converter_sample(i, inputs, cur, ma, ct, ea, eb, v_pw, ramp, osc_a_out)
    }

    /// The add-on's part of sample `i`: its moments when engaged.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn tz_sample(
        &mut self,
        i: usize,
        t0: f64,
        tzi: &TzfmInputs<'_>,
        m: f64,
        self_phase_rate: f64,
        cur: &mut Cursor,
        v_ref: f64,
        resetting: bool,
        pw_knots: [f64; 2],
    ) -> Option<Moments> {
        let h = self.h;
        let t1 = t0 + h;
        let core = self.tz.as_deref_mut()?;
        let mut rises = [0.0f64; 4];
        let mut nr = 0;
        for &(tau, ev) in &self.events {
            if ev == ConverterEvent::Timer(true) && nr < rises.len() {
                rises[nr] = tau;
                nr += 1;
            }
        }
        let mut syncs = [0.0f64; 4];
        let mut ns = 0;
        while let Some(&ts) = tzi.sync.get(cur.si).filter(|&&ts| ts < t1) {
            if ns < syncs.len() {
                syncs[ns] = (ts - t0).max(0.0);
                ns += 1;
            }
            cur.si += 1;
        }
        let pa = self.conv_a.params();
        let drive = TzDrive {
            i0: self.conv_a.charge_current(),
            i_os: pa.i_offset,
            v_a: pa.mirror_va,
            c_t: pa.ct + pa.c_stray,
            v_ref,
            resetting,
            v_pw: Threshold::ramp(pw_knots[0] + pa.pw_offset, pw_knots[1] + pa.pw_offset, h),
        };
        let depth = tzi.depth.at(i);
        core.step(
            t0,
            h,
            &drive,
            &self.shaper_a,
            &rises[..nr],
            &syncs[..ns],
            depth,
            depth * m,
            self_phase_rate,
            tzi.f0.map(|f| f.at(i)),
        )
    }

    /// Runs the reference converter A and extracts timer/sync edges for sample `i`
    /// ahead of coupled TZFM sub-stepping in [`process_pair_coupled`].
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn prepare_converter_sample(
        &mut self,
        i: usize,
        inputs: &VoiceInputs<'_>,
        cur: &mut Cursor,
        tzi: &TzfmInputs<'_>,
        skip_dco_moments: bool,
    ) -> PreparedConverter {
        let h = self.h;
        let cv = &inputs.cv;
        let t0 = (self.sample + i as u64) as f64 * h;
        let t1 = t0 + h;
        self.events.clear();
        loop {
            let r = inputs.reset.get(cur.ri).filter(|e| e.time < t1);
            let g = inputs.range.get(cur.gi).filter(|e| e.time < t1);
            let (e, ev) = match (r, g) {
                (Some(r), Some(g)) if g.time < r.time => {
                    cur.gi += 1;
                    (g, ConverterEvent::Range(g.high))
                }
                (Some(r), _) => {
                    cur.ri += 1;
                    (r, ConverterEvent::Timer(r.high))
                }
                (None, Some(g)) => {
                    cur.gi += 1;
                    (g, ConverterEvent::Range(g.high))
                }
                (None, None) => break,
            };
            debug_assert!(e.time >= t0 - h, "edge before the block start");
            self.events.push(((e.time - t0).max(0.0), ev));
        }
        while let Some(e) = inputs
            .four_pole
            .get(cur.fi)
            .filter(|e| e.time < t0 + 0.5 * h)
        {
            self.four_pole = e.high;
            cur.fi += 1;
        }
        let v_ws_a = cv.wave_shape_a.at(i);
        let v_pw_a = cv.pulse_width_a.at(i);
        let pw_knots = self.pw_knots(v_pw_a);
        let v_wsel = cv.wave_select.at(i);

        let (v_ref, resetting) = (self.conv_a.ct_voltage(), self.conv_a.resetting());
        let ma_dco = if skip_dco_moments && v_ws_a > self.conv_a.params().vi_offset + 0.05 {
            self.conv_a.advance_state_only(h, v_ws_a, &self.events);
            Moments::default()
        } else {
            self.conv_a.advance_pw(h, v_ws_a, pw_knots, &self.events)
        };
        if cur.noise {
            self.conv_a.add_shot_noise(h, self.noise_dco[i]);
        }
        let ct_dco = self.conv_a.ct_voltage();

        let mut rises = [0.0f64; 4];
        let mut n_rises = 0;
        for &(tau, ev) in &self.events {
            if ev == ConverterEvent::Timer(true) {
                let tr = t0 + tau;
                if self.last_rise_t.is_finite() {
                    let p = tr - self.last_rise_t;
                    if p > 1e-6 && p < 1.0 {
                        self.measured_period = p;
                    }
                }
                self.last_rise_t = tr;
                if n_rises < rises.len() {
                    rises[n_rises] = tau;
                    n_rises += 1;
                }
            }
        }
        let mut syncs = [0.0f64; 4];
        let mut n_syncs = 0;
        while let Some(&ts) = tzi.sync.get(cur.si).filter(|&&ts| ts < t1) {
            if n_syncs < syncs.len() {
                syncs[n_syncs] = (ts - t0).max(0.0);
                n_syncs += 1;
            }
            cur.si += 1;
        }
        let pa = self.conv_a.params();
        let v_pw = v_pw_a + pa.pw_offset;
        let drive = TzDrive {
            i0: self.conv_a.charge_current(),
            i_os: pa.i_offset,
            v_a: pa.mirror_va,
            c_t: pa.ct + pa.c_stray,
            v_ref,
            resetting,
            v_pw: Threshold::ramp(pw_knots[0] + pa.pw_offset, pw_knots[1] + pa.pw_offset, h),
        };
        let (ea, eb) = self.select(v_wsel);
        PreparedConverter {
            t0,
            ma_dco,
            ct_dco,
            drive,
            rises,
            n_rises,
            syncs,
            n_syncs,
            ea,
            eb,
            v_pw,
        }
    }

    /// The pulse-width pin's level at the start and end of this sample, from its
    /// value `v_pw` for this sample (the pin's average over it): the end is
    /// extrapolated from the last two averages (half a sample past this one's centre,
    /// so the level has no lag), the start is the previous sample's end, so the level
    /// is continuous like the RC-filtered pin. A held pin gives `v_pw` at both ends;
    /// the first sample holds it.
    fn pw_knots(&mut self, v_pw: f64) -> [f64; 2] {
        let prev = if self.pw_prev.is_nan() {
            v_pw
        } else {
            self.pw_prev
        };
        let start = if self.pw_end.is_nan() {
            v_pw
        } else {
            self.pw_end
        };
        let end = 0.5f64.mul_add(v_pw - prev, v_pw);
        self.pw_prev = v_pw;
        self.pw_end = end;
        [start, end]
    }

    /// Converter A's own ramp ([`Ramp`]): what the chip's mirror charges `C_T` to in one
    /// timer period (`α·T/C_T` raised by its Early effect), or the running TZFM core's
    /// span at `f0` (its measured period without one). Unknown until a period is.
    fn converter_ramp(&self, f0: Option<f64>) -> Ramp {
        let pa = self.conv_a.params();
        let i0 = self.conv_a.charge_current();
        let (alpha, c_t) = (i0 + pa.i_offset, pa.ct + pa.c_stray);
        if let Some(core) = self.tz.as_deref().filter(|t| t.engaged()) {
            let drive = TzDrive {
                i0,
                i_os: pa.i_offset,
                v_a: pa.mirror_va,
                c_t,
                v_ref: 0.0,
                resetting: false,
                v_pw: Threshold::constant(0.0),
            };
            return Ramp {
                top: core.v_pk(&drive, f0),
                g: self.core_curvature(),
            };
        }
        let t = self.measured_period;
        if !(t.is_finite() && t > 0.0) {
            return Ramp::UNKNOWN;
        }
        let beta = i0 / pa.mirror_va;
        Ramp {
            top: alpha * t / c_t * exprel(beta * t / c_t),
            g: beta / alpha,
        }
    }

    /// The curvature `g` ([`Ramp`]) of the TZFM core's ramp: the converter's, where the
    /// circuit core's current has the mirror's Early effect; 0 (linear) otherwise.
    fn core_curvature(&self) -> f64 {
        let Some(core) = self.tz.as_deref() else {
            return 0.0;
        };
        let cfg = core.config();
        if cfg.core != TzCore::Circuit || !cfg.params.early {
            return 0.0;
        }
        let pa = self.conv_a.params();
        let i0 = self.conv_a.charge_current();
        i0 / pa.mirror_va / (i0 + pa.i_offset)
    }

    /// Completes mixer anti-aliasing projection, band-limiting, pin-15 summing, and
    /// filter-control staging for sample `i` (shared by both single-voice and coupled paths).
    #[inline(always)]
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::inline_always
    )]
    fn finish_converter_sample(
        &mut self,
        i: usize,
        inputs: &VoiceInputs<'_>,
        cur: &Cursor,
        ma: Moments,
        ct: f64,
        ea: f64,
        eb: f64,
        v_pw: f64,
        ramp: Ramp,
        osc_a_out: &mut Vec<f64>,
    ) -> f64 {
        let h = self.h;
        let cv = &inputs.cv;
        let mx = self.comp.mixer;
        let v_pw_b = cv.pulse_width_b.at(i);
        let v_bal = cv.balance.at(i);

        let b = &self.comp.converter_b;
        let s_b = self.s_b;
        let p_b = f64::from(u8::from(0.0 < v_pw_b + b.pw_offset));
        let ga = self.balance_gain(v_bal);
        let gb = 1.0 - ga;
        let dc = mx.select_ft[0] * ea + mx.select_ft[1] * eb + mx.bal_ft * ga.mul_add(2.0, -1.0);
        let level_b = gb * eb.mul_add(s_b, mx.pulse_gain[1] * p_b) + dc;
        let ka = ga * ea;
        let kp = ga * mx.pulse_gain[0];
        let fast = self.params.precision == Precision::Fast;
        let v_zero = self.conv_a.params().v_zero;
        let pulse_mode = ea < 0.5 && v_pw > 0.01 && v_pw < v_zero;
        let src = if pulse_mode { &ma.pulse } else { &ma.slope };

        let (mix, aa) = if self.params.kernel == AntiAliasKernel::CubicSf3 {
            let (q0_m, q1_m, q2_m, q3_m) = if fast {
                (
                    ka.mul_add(ma.slope[0], kp * ma.pulse[0])
                        .mul_add(self.inv_h, level_b),
                    ka.mul_add(ma.slope[1], kp * ma.pulse[1])
                        .mul_add(self.inv_h2, 0.5 * level_b),
                    ka.mul_add(ma.slope[2], kp * ma.pulse[2])
                        .mul_add(self.inv_h3, (1.0 / 3.0) * level_b),
                    ka.mul_add(ma.slope[3], kp * ma.pulse[3])
                        .mul_add(self.inv_h4, 0.25 * level_b),
                )
            } else {
                let b0 = ka.mul_add(ma.slope[0], kp * ma.pulse[0]) + level_b * h;
                let b1 = ka.mul_add(ma.slope[1], kp * ma.pulse[1]) + level_b * 0.5 * h * h;
                let b2 = ka.mul_add(ma.slope[2], kp * ma.pulse[2]) + level_b * (h * h * h / 3.0);
                let b3 =
                    ka.mul_add(ma.slope[3], kp * ma.pulse[3]) + level_b * (0.25 * h * h * h * h);
                (
                    b0 * self.inv_h,
                    b1 * self.inv_h2,
                    b2 * self.inv_h3,
                    b3 * self.inv_h4,
                )
            };
            self.step_cubic_sf3_pair(
                [q0_m, src[0] * self.inv_h],
                [q1_m, src[1] * self.inv_h2],
                [q2_m, src[2] * self.inv_h3],
                [q3_m, src[3] * self.inv_h4],
            )
        } else {
            let b0 = ka.mul_add(ma.slope[0], kp * ma.pulse[0]) + level_b * h;
            let b1 = ka.mul_add(ma.slope[1], kp * ma.pulse[1]) + level_b * 0.5 * h * h;
            let b2 = ka.mul_add(ma.slope[2], kp * ma.pulse[2]) + level_b * (h * h * h / 3.0);
            let b3 = ka.mul_add(ma.slope[3], kp * ma.pulse[3]) + level_b * (0.25 * h * h * h * h);
            let mix = self.step_kernel_legacy(b0, b1, b2, b3, fast);
            let aa = self.step_osc_a_sf3(src);
            (mix, aa)
        };

        let i_n15 = if cur.pin15_noise {
            self.sigma_pin15 * self.noise_vcf[i * cur.vcf_per_sample]
        } else {
            0.0
        };
        let bl = self.band_limit.step(mix);
        let v15 = if fast {
            self.filter.pin15_fast(bl, inputs.dac2.at(i), i_n15)
        } else {
            self.filter.pin15(bl, inputs.dac2.at(i), i_n15)
        };
        let fm = if fast {
            (ma.slope[0] * self.inv_h).mul_add(2.0, -1.0)
        } else {
            (ma.slope[0] / h).mul_add(2.0, -1.0)
        };
        let (mod_out, osc_a) = if pulse_mode {
            let duty = pulse_duty(v_pw, ramp, v_zero);
            let inv_dev = 1.0 / duty.max(1.0 - duty);
            let p_frac = if fast {
                ma.pulse[0] * self.inv_h
            } else {
                ma.pulse[0] / h
            };
            (
                (p_frac - duty) * inv_dev,
                ((aa - duty) * inv_dev).clamp(-1.0, 1.0),
            )
        } else {
            (fm, aa.mul_add(2.0, -1.0).clamp(-1.0, 1.0))
        };
        osc_a_out.push(osc_a);
        let control = self.filter.control(
            cv.frequency.at(i),
            cv.resonance.at(i),
            cv.filter_mod.at(i),
            fm,
        );
        self.stage.push(Staged {
            v15,
            control,
            four_pole: self.four_pole,
        });
        if cur.record_probes {
            self.stage_probes.push(ProbeStage { ct, mix, slope: fm });
        }
        mod_out
    }

    /// Fused 2-lane `CubicSf3` projection for `[mix, osc_a]`, executing both 6-tap
    /// Strang–Fix cubic filters in one `float64x2_t` NEON pass on `aarch64`.
    #[inline]
    fn step_cubic_sf3_pair(
        &mut self,
        q0: [f64; 2],
        q1: [f64; 2],
        q2: [f64; 2],
        q3: [f64; 2],
    ) -> (f64, f64) {
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{
                vaddq_f64, vdupq_n_f64, vfmaq_f64, vgetq_lane_f64, vld1q_f64, vmulq_n_f64,
                vnegq_f64, vst1q_f64, vsubq_f64,
            };
            // SAFETY: NEON (`float64x2_t`) is mandatory on aarch64; `q0..q3` and each row
            // of `self.kernel_buf` are `[f64; 2]`.
            unsafe {
                let vq0 = vld1q_f64(q0.as_ptr());
                let vq1 = vld1q_f64(q1.as_ptr());
                let vq2 = vld1q_f64(q2.as_ptr());
                let vq3 = vld1q_f64(q3.as_ptr());
                let a0 = vmulq_n_f64(vq0, -25.0);
                let a1 = vmulq_n_f64(vq0, 84.0);
                let p1 = vmulq_n_f64(vq1, 51.0);
                let p2 = vmulq_n_f64(vq1, 358.0);
                let r1 = vmulq_n_f64(vq3, 89.0);
                let r2 = vmulq_n_f64(vq3, 262.0);
                let c0 = vaddq_f64(vfmaq_f64(vaddq_f64(a0, p1), vdupq_n_f64(-27.0), vq2), vq3);
                let c1 = vsubq_f64(vfmaq_f64(vsubq_f64(a1, p2), vdupq_n_f64(338.0), vq2), r1);
                let c2 = vfmaq_f64(
                    vfmaq_f64(r2, vdupq_n_f64(-572.0), vq2),
                    vdupq_n_f64(394.0),
                    vq0,
                );
                let c3 = vsubq_f64(vfmaq_f64(vaddq_f64(a1, p2), vdupq_n_f64(214.0), vq2), r2);
                let c4 = vaddq_f64(vfmaq_f64(vsubq_f64(a0, p1), vdupq_n_f64(71.0), vq2), r1);
                let c5 = vfmaq_f64(vnegq_f64(vq3), vdupq_n_f64(-24.0), vq2);
                let b0 = vld1q_f64(self.kernel_buf[0].as_ptr());
                let b1 = vld1q_f64(self.kernel_buf[1].as_ptr());
                let b2 = vld1q_f64(self.kernel_buf[2].as_ptr());
                let b3 = vld1q_f64(self.kernel_buf[3].as_ptr());
                let b4 = vld1q_f64(self.kernel_buf[4].as_ptr());
                let out = vmulq_n_f64(vaddq_f64(b0, c0), 1.0 / 512.0);
                vst1q_f64(self.kernel_buf[0].as_mut_ptr(), vaddq_f64(b1, c1));
                vst1q_f64(self.kernel_buf[1].as_mut_ptr(), vaddq_f64(b2, c2));
                vst1q_f64(self.kernel_buf[2].as_mut_ptr(), vaddq_f64(b3, c3));
                vst1q_f64(self.kernel_buf[3].as_mut_ptr(), vaddq_f64(b4, c4));
                vst1q_f64(self.kernel_buf[4].as_mut_ptr(), c5);
                (vgetq_lane_f64::<0>(out), vgetq_lane_f64::<1>(out))
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0.0; 2];
            for lane in 0..2 {
                let (q0, q1, q2, q3) = (q0[lane], q1[lane], q2[lane], q3[lane]);
                let a0 = -25.0 * q0;
                let a1 = 84.0 * q0;
                let p1 = 51.0 * q1;
                let p2 = 358.0 * q1;
                let r1 = 89.0 * q3;
                let r2 = 262.0 * q3;
                let c0 = (-27.0f64).mul_add(q2, a0 + p1) + q3;
                let c1 = 338.0f64.mul_add(q2, a1 - p2) - r1;
                let c2 = 394.0f64.mul_add(q0, (-572.0f64).mul_add(q2, r2));
                let c3 = 214.0f64.mul_add(q2, a1 + p2) - r2;
                let c4 = 71.0f64.mul_add(q2, a0 - p1) + r1;
                let c5 = (-24.0f64).mul_add(q2, -q3);
                out[lane] = (self.kernel_buf[0][lane] + c0) * (1.0 / 512.0);
                self.kernel_buf[0][lane] = self.kernel_buf[1][lane] + c1;
                self.kernel_buf[1][lane] = self.kernel_buf[2][lane] + c2;
                self.kernel_buf[2][lane] = self.kernel_buf[3][lane] + c3;
                self.kernel_buf[3][lane] = self.kernel_buf[4][lane] + c4;
                self.kernel_buf[4][lane] = c5;
            }
            (out[0], out[1])
        }
    }

    /// Projects per-sample continuous-time moments through the non-default B-spline
    /// anti-aliasing kernels (lane 0 of `kernel_buf`).
    #[inline]
    fn step_kernel_legacy(&mut self, b0: f64, b1: f64, b2: f64, b3: f64, fast: bool) -> f64 {
        match self.params.kernel {
            AntiAliasKernel::QuadraticBSpline => {
                let h = self.h;
                let hb1 = h * b1;
                let hhb0 = h * h * b0;
                let here = (-2.0f64).mul_add(hb1, hhb0) + b2;
                let next = 2.0f64.mul_add(hb1, hhb0) - 2.0 * b2;
                let norm = if fast {
                    self.norm_h3
                } else {
                    0.5 / (h * h * h)
                };
                let mix = (self.kernel_buf[0][0] + here) * norm;
                self.kernel_buf[0][0] = self.kernel_buf[1][0] + next;
                self.kernel_buf[1][0] = b2;
                mix
            }
            AntiAliasKernel::CubicBSpline => {
                let q0 = b0 * self.inv_h;
                let q1 = b1 * self.inv_h2;
                let q2 = b2 * self.inv_h3;
                let q3 = b3 * self.inv_h4;
                let t1 = 3.0 * q1;
                let t2 = 3.0 * q2;
                let t3 = 3.0 * q3;
                let c0 = (q0 - t1) + (t2 - q3);
                let c1 = 4.0f64.mul_add(q0, (-2.0f64).mul_add(t2, t3));
                let c2 = (q0 + t1) + (t2 - t3);
                let mix = (self.kernel_buf[0][0] + c0) * (1.0 / 6.0);
                self.kernel_buf[0][0] = self.kernel_buf[1][0] + c1;
                self.kernel_buf[1][0] = self.kernel_buf[2][0] + c2;
                self.kernel_buf[2][0] = q3;
                mix
            }
            AntiAliasKernel::CubicSf3 => unreachable!("handled by step_cubic_sf3_pair"),
        }
    }

    /// Projects converter A's moments through `CubicSf3` for the `osc_a` tap (lane 1 of
    /// `kernel_buf`) when a legacy mix kernel is selected.
    #[inline]
    fn step_osc_a_sf3(&mut self, src: &[f64; 4]) -> f64 {
        let q0 = src[0] * self.inv_h;
        let q1 = src[1] * self.inv_h2;
        let q2 = src[2] * self.inv_h3;
        let q3 = src[3] * self.inv_h4;
        let a0 = -25.0 * q0;
        let a1 = 84.0 * q0;
        let p1 = 51.0 * q1;
        let p2 = 358.0 * q1;
        let r1 = 89.0 * q3;
        let r2 = 262.0 * q3;
        let c0 = (-27.0f64).mul_add(q2, a0 + p1) + q3;
        let c1 = 338.0f64.mul_add(q2, a1 - p2) - r1;
        let c2 = 394.0f64.mul_add(q0, (-572.0f64).mul_add(q2, r2));
        let c3 = 214.0f64.mul_add(q2, a1 + p2) - r2;
        let c4 = 71.0f64.mul_add(q2, a0 - p1) + r1;
        let c5 = (-24.0f64).mul_add(q2, -q3);
        let aa = (self.kernel_buf[0][1] + c0) * (1.0 / 512.0);
        self.kernel_buf[0][1] = self.kernel_buf[1][1] + c1;
        self.kernel_buf[1][1] = self.kernel_buf[2][1] + c2;
        self.kernel_buf[2][1] = self.kernel_buf[3][1] + c3;
        self.kernel_buf[3][1] = self.kernel_buf[4][1] + c4;
        self.kernel_buf[4][1] = c5;
        aa
    }

    /// Applies the 2×-OS 3-tap post-VCF HF tilt trim `[-a, 1+2a, -a]` (`a = 30/512`) to
    /// `x`, flattening 20 kHz droop at 96 kHz from −0.73 dB to ±0.05 dB (exact unity DC;
    /// no-op at 4×/8×/16× OS).
    #[inline]
    fn apply_hf_trim(en: bool, z: &mut [f64; 2], x: f64) -> f64 {
        const A: f64 = 30.0 / 512.0;
        const B: f64 = 1.0 + 2.0 * A;
        if !en {
            return x;
        }
        let y = B.mul_add(z[0], -A * (x + z[1]));
        z[1] = z[0];
        z[0] = x;
        y
    }

    /// Completes a block staged by [`stage_pair_split`]: runs the filter, VCA and return
    /// path independently for this voice.
    pub fn finish_staged_block(
        &mut self,
        n: usize,
        inputs: &VoiceInputs<'_>,
        staged: StagedBlock,
        out: &mut VoiceOutput,
        probes: Option<&mut Probes>,
    ) {
        self.finish_block_with_reset_len(n, inputs, &staged.cur, staged.reset_len, out, probes);
    }

    /// End of a block: filter, VCA and return path over the staged samples.
    fn finish_block(
        &mut self,
        n: usize,
        inputs: &VoiceInputs<'_>,
        cur: &Cursor,
        out: &mut VoiceOutput,
        probes: Option<&mut Probes>,
    ) {
        self.finish_block_with_reset_len(n, inputs, cur, inputs.reset.len(), out, probes);
    }

    fn finish_block_with_reset_len(
        &mut self,
        n: usize,
        inputs: &VoiceInputs<'_>,
        cur: &Cursor,
        reset_len: usize,
        out: &mut VoiceOutput,
        mut probes: Option<&mut Probes>,
    ) {
        let cv = &inputs.cv;
        let noise = cur.noise;
        let vcf_per_sample = cur.vcf_per_sample;
        // With the oscillator restart: the samples at which the oscillators restart.
        #[allow(clippy::cast_precision_loss)]
        let t_start = self.sample as f64 * self.h;
        let mut restarts = inputs
            .onset
            .iter()
            .filter(|_| self.phase.is_some())
            .map(|&t| ((t - t_start) / self.h).ceil().max(0.0))
            .peekable();
        // Filter for the block (its Newton chain is the long one), then VCA and return
        // path, whose short chains then run at throughput.
        let first_z = usize::from(cur.pin15_noise);
        self.stage_vcf.clear();
        self.stage_vcf.reserve(n);
        for (i, st) in self.stage.iter().enumerate() {
            let zs = &self.noise_vcf[i * vcf_per_sample..(i + 1) * vcf_per_sample];
            let z = if noise {
                std::array::from_fn(|k| zs[first_z + k])
            } else {
                [0.0; 4]
            };
            self.stage_vcf.push(
                self.filter
                    .step_controlled(st.v15, st.control, st.four_pole, z),
            );
        }
        out.adc1.reserve(n);
        out.iv_out.reserve(n);
        if probes.is_none() && self.gate.is_none() {
            for (i, &vcf) in self.stage_vcf.iter().enumerate() {
                let zv = if noise {
                    self.noise_vcf[i * vcf_per_sample + first_z + 4]
                } else {
                    0.0
                };
                let vo = self.vca.step(vcf, cv.gain.at(i), cv.pan.at(i), zv);
                let o = self.out.step(-vo.left);
                let adc = Self::apply_hf_trim(self.hf_trim_en, &mut self.hf_trim_z, o.adc_diff);
                out.adc1.push(adc);
                out.iv_out.push(o.v_iv);
            }
        } else {
            for (i, &vcf) in self.stage_vcf.iter().enumerate() {
                let zs = &self.noise_vcf[i * vcf_per_sample..(i + 1) * vcf_per_sample];
                let zv = if noise { zs[first_z + 4] } else { 0.0 };
                let vo = if let Some(g) = &mut self.gate {
                    #[allow(clippy::cast_precision_loss)]
                    while restarts.next_if(|&k| k <= i as f64).is_some() {
                        g.restart();
                    }
                    let i_in = self.vca.input_current(vcf);
                    let o = g.step(cv.gain.at(i), i_in, self.vca.closed_below());
                    self.vca.step_scaled(vcf, o.cv, o.scale, cv.pan.at(i), zv)
                } else {
                    self.vca.step(vcf, cv.gain.at(i), cv.pan.at(i), zv)
                };
                // ASSUMPTION (firmware factory calibration): pin 26 sinks the VCA's signal
                // current (an NPN collector output, compliance −0.2 V … Vcc − 1.2 V), so the
                // current into the I/V summing node is minus the VCA output and a rise at the
                // filter-output pin raises the I/V output. The oscillator calibration looks
                // for the first comparator toggle as a narrow pulse-A notch appears at the
                // ramp top (PW_A = +5 V); the inverting filter buffer turns the notch into an
                // upward spike at pin 23, and only an upward excursion of the I/V output can
                // trip the comparator (bias 2.25 V, threshold 2.5 V on the average).
                let o = self.out.step(-vo.left);
                let adc = Self::apply_hf_trim(self.hf_trim_en, &mut self.hf_trim_z, o.adc_diff);
                out.adc1.push(adc);
                out.iv_out.push(o.v_iv);
                if let Some(p) = probes.as_deref_mut() {
                    let ps = self.stage_probes.get(i).copied().unwrap_or(ProbeStage {
                        ct: 0.0,
                        mix: 0.0,
                        slope: 0.0,
                    });
                    p.ct.push(ps.ct);
                    p.mix.push(ps.mix);
                    p.slope_a.push(ps.slope);
                    p.pin15.push(self.stage[i].v15);
                    p.vcf_out.push(vcf);
                    p.vca_out.push(vo.left);
                    p.dac2.push(inputs.dac2.at(i));
                    p.vca_in.push(vo.input);
                    p.iv_out.push(o.v_iv);
                    p.adc1.push(adc);
                    p.cv.push([
                        cv.balance.at(i),
                        cv.frequency.at(i),
                        cv.resonance.at(i),
                        cv.gain.at(i),
                    ]);
                }
            }
        }
        if let Some(last) = n.checked_sub(1) {
            self.last_cv = CvPin::ALL.map(|p| cv.pin(p).at(last));
        }
        // Edges past the block end belong to the next block.
        debug_assert!(cur.ri == reset_len, "reset edges beyond the block");
        debug_assert!(cur.gi == inputs.range.len(), "range edges beyond the block");
        self.sample += n as u64;
    }

    fn update_thermal(&mut self, n: usize) {
        let th = self.params.thermal;
        if !th.enabled {
            return;
        }
        let target = self.t_ambient + th.power_w * th.theta_ja;
        let dt = n as f64 * self.h;
        let new = target + (self.t_chip - target) * (-dt / th.tau_s).det_exp();
        if (new - self.t_chip).abs() > 1e-4 {
            self.t_chip = new;
            self.apply_chip_temperature();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steady-state gain of the mixer path's band limit at `f`: the output's projection
    /// on the input sine over the second half of a long run.
    fn band_limit_gain(f: f64) -> f64 {
        let fs = DEFAULT_SAMPLE_RATE;
        let mut bl = MixBandLimit::new(MIX_BANDWIDTH_HZ, fs);
        let n: u32 = 384_000;
        let (mut c, mut s) = (0.0, 0.0);
        for i in 0..n {
            let ph = std::f64::consts::TAU * f * f64::from(i) / fs;
            let y = bl.step(ph.det_sin());
            if i >= n / 2 {
                c += y * ph.det_cos();
                s += y * ph.det_sin();
            }
        }
        c.det_hypot(s) / (f64::from(n) / 4.0)
    }

    #[test]
    fn mix_band_limit_is_flat_in_band_and_cuts_the_ultrasonic_range() {
        let db = |g: f64| 20.0 * g.det_log10();
        // Butterworth: −3 dB at the corner, flat in the audio band.
        assert!(db(band_limit_gain(20e3)).abs() < 1e-3);
        assert!((db(band_limit_gain(MIX_BANDWIDTH_HZ)) + 3.01).abs() < 0.05);
        // The content whose intermodulation would fold: ≥ 35 dB down from 120 kHz on
        // (the bilinear transform's zero at 192 kHz deepens the top of the range).
        assert!(db(band_limit_gain(120e3)) < -35.0);
        assert!(db(band_limit_gain(180e3)) < -100.0);
        let mut bl = MixBandLimit::new(MIX_BANDWIDTH_HZ, DEFAULT_SAMPLE_RATE);
        let dc = (0..10_000).map(|_| bl.step(1.0)).last().unwrap();
        assert!((dc - 1.0).abs() < 1e-12, "DC gain {dc}");
    }
}
