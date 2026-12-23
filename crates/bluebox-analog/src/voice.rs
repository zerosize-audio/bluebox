//! One analog voice: the voice chip (two waveform converters, wave select, balance
//! mixer, VCF, VCA, pan) with the external parts the instrument hangs on it, and the I/V
//! return path to the codec.

use crate::comparator::LogicEdge;
use crate::cv::{CvPin, CvPins};
use crate::dco::{ConverterEvent, ConverterParams, WaveConverter};
use crate::filter::{Control, Filter, FilterParams, fast_tanh};
use crate::osc::{self, Event, Law, Tick, TickOut, Wave};
use crate::output::{OutputParams, OutputStage};
use crate::phase_reset::PhaseReset;
use crate::physics::{T_REF_CURTIS, exprel, kelvin, logistic, sample_sigma, thermal_voltage};
use crate::precision::Precision;
use crate::rng::Rng;
use crate::signal::{Signal, VoiceInputs};
use crate::tolerance::{Draw, Tolerances};
use crate::tzfm::{Modulator, SELF_PM_CYCLES, Tzfm, TzfmConfig, TzfmInputs};
use crate::vca::{Headroom, Vca, VcaParams};
use crate::vca_gate::{VcaGate, ZeroCrossGate};
use bluebox_math::Det as _;
use cb_spmp_handover::exact::Moments;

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

/// Shortest rising-edge spacing taken as the timer's period, s: the firmware's hard-sync
/// restart puts a second reset 5 µs after the first (`bluebox-board`'s `tzfm` module),
/// which is not a period of the oscillator (its fastest is about 50 µs).
const MIN_TIMER_PERIOD: f64 = 2e-5;

/// The realtime network's defect tolerance, in units of its rounding-level bound: 2¹⁶,
/// a phase-rate defect of about 2·10⁻⁸ of the rate at a piece's end.
pub const STANDARD_TOL: f64 = 65_536.0;

/// The reference network's finest split: 2⁷ = 128 pieces per span (CB-SPMP's cap is 2¹²;
/// the defect sits at its rounding floor well before, and each level doubles the cost).
pub const REFERENCE_MAX_LEVEL: u32 = 7;

/// How finely the analog oscillators are integrated inside each voice sample (one
/// CB-SPMP tick; see [`crate::osc`]). Only the oscillators change: the projection ring,
/// mixer, filter, VCA and output stage are the same in every mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OscQuality {
    /// The realtime stepping: an open-loop oscillator takes one phase piece per span
    /// between events; the collocation network of oscillators whose rate reads an
    /// oscillator's output (self modulation, the cross path) splits each span into up
    /// to 2² pieces as its defect control asks ([`osc::Net`]), at a defect tolerance of
    /// [`STANDARD_TOL`] times rounding level (a tick over it is redone finer).
    #[default]
    Standard,
    /// The most accurate stepping: 16 pieces per span for an open-loop oscillator, and
    /// the network's defect control at rounding level (CB-SPMP's bound), a tick redone
    /// finer until it meets it, up to [`REFERENCE_MAX_LEVEL`]. The accuracy yardstick
    /// for tests and offline studies (the plugin always uses [`Self::Standard`]).
    Reference,
    /// Exactly this many pieces per span, open-loop and network alike (for convergence
    /// studies and tests).
    ReferenceSubsteps(u32),
}

impl OscQuality {
    /// Pieces per span of a fixed split (`None` for [`Self::Standard`]): the
    /// non-standard modes.
    #[must_use]
    pub fn substeps(self, _fs: f64) -> Option<usize> {
        match self {
            Self::Standard => None,
            Self::Reference => Some(16),
            Self::ReferenceSubsteps(n) => Some(n.max(1) as usize),
        }
    }

    /// Pieces per span of an open-loop oscillator.
    fn open_pieces(self) -> usize {
        self.substeps(0.0).unwrap_or(1)
    }

    /// Sets a network's split for this mode.
    fn configure<const K: usize, const N: usize>(self, net: &mut osc::Net<K, N>) {
        (net.max_level, net.fixed, net.tol, net.redo) = match self {
            Self::Standard => (2, None, STANDARD_TOL, true),
            Self::Reference => (REFERENCE_MAX_LEVEL, None, 1.0, true),
            Self::ReferenceSubsteps(n) => (0, Some(n.max(1) as usize), 1.0, false),
        };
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
    /// Precomputed `comp.converter_b.shaper(0.0)` (converter B's CT pin is grounded).
    s_b: f64,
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
    /// Converter A's oscillator (the CB-SPMP engine's state).
    osc: Box<OscState>,
    /// Converter A's last rising timer edge (s) and the measured timer period (s).
    last_rise_t: f64,
    measured_period: f64,
    /// Converter A's pulse-width pin: its value for the previous sample, and the level
    /// at that sample's end (NaN before the first sample; see [`Voice::pw_knots`]).
    pw_prev: f64,
    pw_end: f64,
    /// Zero-cross VCA gate add-on.
    gate: Option<Box<ZeroCrossGate>>,
    /// Oscillator phase reset at onsets, with its scratch for the delayed reset edges
    /// and sync instants of a block.
    phase: Option<Box<PhaseReset>>,
    phase_edges: Vec<LogicEdge>,
    phase_sync: Vec<f64>,
    // Cached wave-select / balance sigmoid outputs and precomputed constants for fast mode.
    inv_h: f64,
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
/// modulating osc 1 and vice versa. Whenever an
/// oscillator's rate reads an oscillator's output (self modulation or the cross path, in
/// either or both directions) the oscillators concerned are solved together, each sample,
/// by CB-SPMP's Gauss–Legendre collocation network ([`crate::osc::Net`]) over the phases
/// and their output wires.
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
/// When either voice's rate law reads an oscillator's output (the cross path between
/// the two, or self modulation), the pair's two oscillators are one collocation network
/// ([`osc::Net`]) for the block; otherwise each runs open-loop ([`osc::tick_open`]).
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
    let network = tz
        .iter()
        .flatten()
        .any(|t| t.modulator.uses_other_voice() || modulator_uses_self(&t.modulator));
    let n_sub = quality.open_pieces();
    if network {
        let mut net = vl.osc.net2.take().unwrap_or_default();
        quality.configure(&mut net);
        let tau = osc::WIRE_TAU * vl.fs;
        for i in 0..n {
            let a = tz[0].map(|t| (t, Voice::tz_in(t, i)));
            let b = tz[1].map(|t| (t, Voice::tz_in(t, i)));
            let p0 = vl.osc_prepare(i, inputs[0], &mut cur[0], a);
            let p1 = vr.osc_prepare(i, inputs[1], &mut cur[1], b);
            vl.carry_phase(&p0);
            vr.carry_phase(&p1);
            let mut y = [vl.osc.theta, vr.osc.theta, vl.wire(&p0), vr.wire(&p1)];
            let [o0, o1] = {
                let t = [vl.tick(&p0), vr.tick(&p1)];
                net.tick(&t, &mut y, tau)
            };
            [vl.osc.theta, vr.osc.theta, vl.osc.q, vr.osc.q] = y;
            vl.osc_finish(i, inputs[0], &cur[0], &p0, &o0, &mut ol.osc_a);
            vr.osc_finish(i, inputs[1], &cur[1], &p1, &o1, &mut or.osc_a);
        }
        vl.osc.net2 = Some(net);
    } else {
        for (k, v) in [&mut *vl, &mut *vr].into_iter().enumerate() {
            let osc_a = if k == 0 { &mut ol.osc_a } else { &mut or.osc_a };
            v.osc_open_block(n, inputs[k], &mut cur[k], tz[k], n_sub, osc_a);
        }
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

/// The thru-zero FM inputs of one sample.
#[derive(Debug, Clone, Copy, Default)]
struct TzIn {
    depth: f64,
    samples: f64,
    other: f64,
    own: f64,
    f0: Option<f64>,
}

/// Converter A's sample, prepared for the engine.
#[derive(Debug, Clone, Copy)]
struct Prep {
    wave: Wave,
    omega: f64,
    engaged: bool,
    drive: [f64; 4],
    cross: f64,
    beta: [f64; 2],
    hold: bool,
    events: [(f64, Event); 8],
    n_events: usize,
    ea: f64,
    eb: f64,
    /// The previous sample's waveform where the phase is carried over by the ramp's
    /// voltage ([`Voice::carry_phase`]).
    prev: Option<Wave>,
    /// The pole switch, as the filter's control reads it.
    four_pole: bool,
}

/// Converter A's oscillator state.
#[derive(Debug, Clone)]
struct OscState {
    /// Phase, cycles (a running core: in `[0, 1)`; the plain converter: since the last
    /// reset).
    theta: f64,
    /// The output wire (one pole, [`osc::WIRE_TAU`]).
    q: f64,
    /// Whether `q` holds the wire's state (else it starts settled on the drive).
    wire_set: bool,
    timer_high: bool,
    was_engaged: bool,
    prev: Option<Wave>,
    drive_hist: [f64; 3],
    beta_prev: f64,
    ring: osc::Ring,
    align: osc::Align,
    scratch: osc::Scratch,
    group: osc::Group,
    net1: Option<Box<osc::Net<1, 2>>>,
    net2: Option<Box<osc::Net<2, 4>>>,
}

impl OscState {
    fn new() -> Self {
        Self {
            theta: 0.0,
            q: 0.0,
            wire_set: false,
            timer_high: false,
            was_engaged: false,
            prev: None,
            drive_hist: [0.0; 3],
            beta_prev: 0.0,
            ring: osc::Ring::new(),
            align: osc::Align::new(),
            scratch: osc::Scratch::default(),
            group: osc::Group::default(),
            net1: None,
            net2: None,
        }
    }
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
            s_b,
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
            osc: Box::new(OscState::new()),
            last_rise_t: f64::NAN,
            measured_period: f64::NAN,
            pw_prev: f64::NAN,
            pw_end: f64::NAN,
            gate: gate_for(params.vca_gate, fs),
            phase: params
                .vca_gate
                .resets_phase()
                .then(|| Box::new(PhaseReset::new())),
            phase_edges: Vec::new(),
            phase_sync: Vec::new(),
            inv_h: fs,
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
        self.osc_open_block(n, inputs, &mut cur, None, 1, &mut out.osc_a);
        self.finish_block(n, inputs, &cur, out, probes);
        self.restore_phase(scratch);
    }

    /// Processes `n` samples with the thru-zero FM add-on (see [`crate::tzfm`]); the
    /// modulator must not read the other voice (cross-voice modulation runs through
    /// [`process_pair`]). Without a configured add-on, or at depth 0, the output is
    /// identical to [`Voice::process`]. Steps the oscillator at
    /// [`OscQuality::Standard`].
    ///
    /// # Panics
    ///
    /// Panics if a stream is shorter than `n` or the modulator reads the other voice.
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
        if modulator_uses_self(&tz.modulator) {
            for i in 0..n {
                let p = self.osc_prepare(i, inputs, &mut cur, Some((tz, Self::tz_in(tz, i))));
                self.carry_phase(&p);
                let o = self.osc_self(&p, OscQuality::Standard);
                self.osc_finish(i, inputs, &cur, &p, &o, &mut out.osc_a);
            }
        } else {
            self.osc_open_block(n, inputs, &mut cur, Some(tz), 1, &mut out.osc_a);
        }
        self.finish_block(n, inputs, &cur, out, probes);
        self.restore_phase(scratch);
    }

    /// Enables (or with `None` removes) the thru-zero FM add-on on converter A.
    pub fn set_tzfm(&mut self, cfg: Option<TzfmConfig>) {
        self.tz = cfg.map(|c| Box::new(Tzfm::new(c)));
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

    /// The thru-zero FM inputs of sample `i`.
    fn tz_in(t: &TzfmInputs<'_>, i: usize) -> TzIn {
        let (samples, other, own) = match t.modulator {
            Modulator::Samples(s) => (s.at(i), 0.0, 0.0),
            Modulator::OtherVoice => (0.0, 1.0, 0.0),
            Modulator::Mix { samples, other } => (samples.at(i), other.at(i), 0.0),
            Modulator::MixWithSelf {
                samples,
                other,
                own,
            } => (samples.at(i), other.at(i), own.at(i)),
        };
        TzIn {
            depth: t.depth.at(i),
            samples,
            other,
            own,
            f0: t.f0.map(|f| f.at(i)),
        }
    }

    /// Converter A's set-up for sample `i`: its events (timer, range, sync), the
    /// waveform, the rate law and the mixer's selection.
    #[allow(clippy::too_many_lines)]
    fn osc_prepare(
        &mut self,
        i: usize,
        inputs: &VoiceInputs<'_>,
        cur: &mut Cursor,
        tz: Option<(&TzfmInputs<'_>, TzIn)>,
    ) -> Prep {
        let h = self.h;
        let cv = &inputs.cv;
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
        let pw_knots = self.pw_knots(cv.pulse_width_a.at(i));
        let v_pw = cv.pulse_width_a.at(i) + self.conv_a.params().pw_offset;
        self.conv_a.set_drive(v_ws_a, &self.events);
        let tzi = tz.map(|(_, t)| t).unwrap_or_default();
        // f₀: the board's, else the measured timer period (as measured before this sample)
        let f0 = tz
            .and_then(|(_, t)| t.f0)
            .filter(|f| f.is_finite() && *f > 0.0)
            .or_else(|| {
                (self.measured_period.is_finite() && self.measured_period > 0.0)
                    .then(|| 1.0 / self.measured_period)
            });
        let engaged = tz.is_some() && self.tz.is_some() && tzi.depth != 0.0 && f0.is_some();
        let mut evs = [(0.0, Event::Reset); 8];
        let mut ne = 0;
        let hold = !engaged && self.osc.timer_high;
        for &(tau, ev) in &self.events {
            if let ConverterEvent::Timer(high) = ev {
                if high {
                    let tr = t0 + tau;
                    if self.last_rise_t.is_finite() {
                        let p = tr - self.last_rise_t;
                        // Not the 5 µs hard-sync restart pair: the plain converter's
                        // ramp is normalised to this period and bounded at 64 of them.
                        if p > MIN_TIMER_PERIOD && p < 1.0 {
                            self.measured_period = p;
                        }
                    }
                    self.last_rise_t = tr;
                }
                self.osc.timer_high = high;
                if !engaged && ne + 2 <= evs.len() {
                    let u = (tau * self.inv_h).clamp(0.0, 1.0);
                    if high {
                        evs[ne] = (u, Event::Reset);
                        evs[ne + 1] = (u, Event::HoldOn);
                        ne += 2;
                    } else {
                        evs[ne] = (u, Event::HoldOff);
                        ne += 1;
                    }
                }
            }
        }
        if let Some((t, _)) = tz {
            while let Some(&ts) = t.sync.get(cur.si).filter(|&&ts| ts < t1) {
                if ne < evs.len() {
                    evs[ne] = (((ts - t0) * self.inv_h).clamp(0.0, 1.0), Event::Reset);
                    ne += 1;
                }
                cur.si += 1;
            }
        }
        evs[..ne].sort_by(|a, b| a.0.total_cmp(&b.0));
        // The ramp: α + β·V charges C_T; the span is what it reaches in one period.
        let pa = *self.conv_a.params();
        let i0 = self.conv_a.charge_current();
        let c_t = pa.ct + pa.c_stray;
        let alpha = (i0 + pa.i_offset).max(1e-15);
        let beta = i0.max(0.0) / pa.mirror_va;
        // The plain converter's ramp does not depend on the period it is normalised to
        // (`V(t)` is exact for any); it takes the measured one, so that an add-on at depth
        // 0 changes nothing.
        let measured = (self.measured_period.is_finite() && self.measured_period > 0.0)
            .then_some(self.measured_period);
        let period = match f0 {
            Some(f) if engaged => 1.0 / f,
            _ => measured.unwrap_or(c_t * pa.v_zero / alpha),
        };
        // The thru-zero core's ramp is straight; the converter's has the mirror's Early
        // curvature.
        let kappa = if engaged { 0.0 } else { beta * period / c_t };
        let v_pk = alpha * period / c_t * exprel(kappa);
        let (ea, eb) = self.select(cv.wave_select.at(i));
        let pulse_mode = ea < 0.5 && v_pw > 0.01 && v_pw < pa.v_zero;
        let wave = Wave::new(
            engaged,
            v_pk,
            kappa,
            pa.v_peak,
            pa.v_zero,
            [pw_knots[0] + pa.pw_offset, pw_knots[1] + pa.pw_offset],
            pulse_mode,
            osc::edge_width(SELF_PM_CYCLES * tzi.own),
        );
        // Continuity: a running thru-zero core keeps its phase. Everything else keeps the
        // ramp's voltage: the plain converter when its span changes, and the hand-over
        // between it and the core, whose ramps differ by the Early effect's curvature.
        let st = &mut self.osc;
        let prev = st.prev.filter(|_| !(engaged && st.was_engaged));
        st.was_engaged = engaged;
        st.prev = Some(wave);
        let x_now = tzi.depth * tzi.samples;
        let drive = [st.drive_hist[0], st.drive_hist[1], st.drive_hist[2], x_now];
        st.drive_hist = [st.drive_hist[1], st.drive_hist[2], x_now];
        let b_now = SELF_PM_CYCLES * tzi.own;
        let b = [st.beta_prev, b_now];
        st.beta_prev = b_now;
        if let Some(c) = self.tz.as_deref_mut() {
            c.set_state(engaged, self.measured_period);
        }
        Prep {
            wave,
            omega: h / period,
            engaged,
            drive,
            cross: tzi.depth * tzi.other,
            beta: b,
            hold,
            events: evs,
            n_events: ne,
            ea,
            eb,
            prev,
            four_pole: self.four_pole,
        }
    }

    /// Carries the phase over to a prepared sample's waveform.
    fn carry_phase(&mut self, p: &Prep) {
        let st = &mut self.osc;
        if let Some(prev) = p.prev {
            st.theta = p.wave.x_of(prev.v_of(st.theta)).max(0.0);
        }
        if p.engaged {
            st.theta -= st.theta.floor();
        }
    }

    /// The block's samples when the rate law does not read the oscillators' outputs:
    /// [`osc::LANES`] of them at a time through [`osc::Group`], and the ones it does not
    /// take through [`osc::tick_open`], in `n_sub` pieces per span (only the latter for
    /// `n_sub > 1`).
    fn osc_open_block(
        &mut self,
        n: usize,
        inputs: &VoiceInputs<'_>,
        cur: &mut Cursor,
        tz: Option<&TzfmInputs<'_>>,
        n_sub: usize,
        osc_a_out: &mut Vec<f64>,
    ) {
        let mut group = std::mem::take(&mut self.osc.group);
        let mut scratch = std::mem::take(&mut self.osc.scratch);
        for first in (0..n).step_by(osc::LANES) {
            let len = osc::LANES.min(n - first);
            let preps: [Option<Prep>; osc::LANES] = std::array::from_fn(|k| {
                (k < len).then(|| {
                    let i = first + k;
                    self.osc_prepare(i, inputs, cur, tz.map(|t| (t, Self::tz_in(t, i))))
                })
            });
            if n_sub == 1 {
                group.solve(&preps, |p| self.open_tick(p));
            }
            for (k, p) in preps.iter().flatten().enumerate() {
                self.carry_phase(p);
                let mut th = self.osc.theta;
                let t = self.open_tick(p);
                let o = if n_sub == 1 && osc::Group::fits(&t) {
                    group.tick(k, &t, &mut th, &mut scratch)
                } else {
                    osc::tick_open(&t, &mut th, n_sub, &mut scratch)
                };
                self.osc.theta = th;
                // the wire, for a later network tick
                self.osc.q = p.wave.mod_out(o.mu_s[0], o.mu_p[0]);
                self.osc.wire_set = true;
                self.osc_finish(first + k, inputs, cur, p, &o, osc_a_out);
            }
        }
        self.osc.group = group;
        self.osc.scratch = scratch;
    }

    /// The engine's view of a prepared sample.
    fn tick(&self, p: &Prep) -> Tick<'_> {
        Tick {
            wave: p.wave,
            law: Law {
                omega: p.omega,
                core: if p.engaged { self.tz.as_deref() } else { None },
                drive: p.drive,
                cross: p.cross,
                beta: p.beta,
            },
            hold: p.hold,
            events: p.events,
            n_events: p.n_events,
        }
    }

    /// The engine's view of a prepared sample whose rate law does not read the
    /// oscillators' outputs.
    fn open_tick(&self, p: &Prep) -> Tick<'_> {
        let mut t = self.tick(p);
        t.law.cross = 0.0;
        t.law.beta = [0.0; 2];
        t
    }

    /// The wire's state for a network tick: settled on the drive at the phase if no tick
    /// has set it yet.
    fn wire(&mut self, p: &Prep) -> f64 {
        if !self.osc.wire_set {
            self.osc.wire_set = true;
            self.osc.q = p.wave.m_at(self.osc.theta);
        }
        self.osc.q
    }

    /// The mixer, the band limit, pin 15 and the filter's control for sample `i` from the
    /// tick's moments; returns the sample's modulator (the tick's mean).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn osc_finish(
        &mut self,
        i: usize,
        inputs: &VoiceInputs<'_>,
        cur: &Cursor,
        p: &Prep,
        o: &TickOut,
        osc_a_out: &mut Vec<f64>,
    ) -> f64 {
        let cv = &inputs.cv;
        let mx = self.comp.mixer;
        let v_pw_b = cv.pulse_width_b.at(i);
        let v_bal = cv.balance.at(i);
        let (ea, eb) = (p.ea, p.eb);
        let b = &self.comp.converter_b;
        let s_b = self.s_b;
        let p_b = f64::from(u8::from(0.0 < v_pw_b + b.pw_offset));
        let ga = self.balance_gain(v_bal);
        let gb = 1.0 - ga;
        let dc = mx.select_ft[0] * ea + mx.select_ft[1] * eb + mx.bal_ft * ga.mul_add(2.0, -1.0);
        let level_b = gb * eb.mul_add(s_b, mx.pulse_gain[1] * p_b) + dc;
        let ka = ga * ea;
        let kp = ga * mx.pulse_gain[0];
        let mut mu: Moments = std::array::from_fn(|d| ka.mul_add(o.mu_s[d], kp * o.mu_p[d]));
        mu[0] += level_b;
        let mix = self.osc.ring.push(&mu);
        let (mean_s, mean_p) = (o.mu_s[0], o.mu_p[0]);
        let mod_out = p.wave.mod_out(mean_s, mean_p);
        let [fm, osc_a] = self
            .osc
            .align
            .push([mean_s.mul_add(2.0, -1.0), mod_out.clamp(-1.0, 1.0)]);
        osc_a_out.push(osc_a);
        let i_n15 = if cur.pin15_noise {
            self.sigma_pin15 * self.noise_vcf[i * cur.vcf_per_sample]
        } else {
            0.0
        };
        let bl = self.band_limit.step(mix);
        let v15 = if self.params.precision == Precision::Fast {
            self.filter.pin15_fast(bl, inputs.dac2.at(i), i_n15)
        } else {
            self.filter.pin15(bl, inputs.dac2.at(i), i_n15)
        };
        let control = self.filter.control(
            cv.frequency.at(i),
            cv.resonance.at(i),
            cv.filter_mod.at(i),
            fm,
        );
        self.stage.push(Staged {
            v15,
            control,
            four_pole: p.four_pole,
        });
        if cur.record_probes {
            let th = self.osc.theta;
            let x = if p.wave.wrap { th - th.floor() } else { th };
            self.stage_probes.push(ProbeStage {
                ct: p.wave.v_of(x),
                mix,
                slope: fm,
            });
        }
        mod_out
    }

    /// One sample of a voice whose rate law reads its own output (self modulation
    /// without the other voice): the network of one oscillator.
    fn osc_self(&mut self, p: &Prep, quality: OscQuality) -> TickOut {
        let mut net = self.osc.net1.take().unwrap_or_default();
        quality.configure(&mut net);
        let tau = osc::WIRE_TAU * self.fs;
        let mut y = [self.osc.theta, self.wire(p)];
        let o = {
            let t = [self.tick(p)];
            net.tick(&t, &mut y, tau)
        };
        [self.osc.theta, self.osc.q] = y;
        self.osc.net1 = Some(net);
        o[0]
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
                let adc = o.adc_diff;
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
                let adc = o.adc_diff;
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
