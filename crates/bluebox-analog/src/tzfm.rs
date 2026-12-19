//! Thru-zero linear FM (TZFM) for converter A: an enhancement over the hardware.
//!
//! The instrument's analog oscillator is a timer-reset ramp: the DSP timer discharges the
//! timing capacitor once per period, so the frequency cannot go through zero. This
//! module adds what a thru-zero add-on board on converter A would do, plus an ideal
//! reference, both feeding the chip's own waveshaper (saw/triangle from the CT
//! voltage), pulse comparator, mixer, filter, VCA and return path unchanged:
//!
//! ```text
//! f(t) = f₀ · (1 + k · x(t)),   x = depth · m,   m ∈ [−1, 1],   k = 4 (DEPTH_LAW)
//! ```
//!
//! so full depth swings the frequency by ±4·f₀ (−3 f₀ … +5 f₀). `f₀` is the frequency
//! the firmware sets with the reset timer: measured from the period between rising
//! timer edges, or given explicitly by the board (which knows the timer's period
//! register). Depth 0 bypasses the add-on: the voice output is then bit-identical to the
//! voice without it.
//!
//! # Circuit core ([`TzCore::Circuit`], the default)
//!
//! A classic thru-zero triangle core (integrator + window comparator + direction
//! flip-flop) whose triangle is turned back into the ramp the chip's shaper expects:
//!
//! ```text
//!            WS_A ─► chip V/I ─► mirror ─► CT pin ◄── U1 forcing buffer (holds CT = V_eq)
//!                                          │ I_M sensed in U1's output (R_s, diff amp U2)
//!                ┌─────────────── 1:1 ─────┴────── 4:1 ───────┐
//!                ▼                                            ▼ I_ABC = 4·I_M
//!   period integrator (ping-pong C_R,                OTA (LM13700 half, linearising
//!   switched at each rising timer edge)               diodes) ◄── x = depth·m (V/I, R_in)
//!        │ S&H: Q_T = ∫_T I_M dt                              │ I_FM = 4·I_M·x
//!        ▼                                                    ▼
//!   V_hi = Q_T / (2 C_R) ──────┐               I_core = I_M + I_FM  (bipolar)
//!                              │                              │
//!                              │            D-controlled polarity switch (CD4053 + inverter)
//!                              │                              ▼
//!                              │        op-amp integrator on C_Z:  dv/dt = D·I_core / C_Z
//!                              ▼                              │
//!                window comparator {lo = 0, hi = V_hi} ──► toggle flip-flop D
//!                              │                              │
//!                              └── reconstruction: V_eq = V_hi + D·(v − V_hi) ──► U1
//! ```
//!
//! The flip-flop toggles whenever the integrator voltage `v` leaves the window
//! `[lo, hi]`; the toggle reverses the capacitor current, so `v` reflects off the window
//! instead of being reset, whichever the sign of `I_core`. `D` is the half of the cycle
//! the true phase φ is in (`D = +1` for φ < ½), so `(v, D)` encodes φ uniquely:
//! `φ = v/(2V_hi)` for `D = +1`, `1 − v/(2V_hi)` for `D = −1`. The reconstruction stage
//! (an analog switch selecting a buffer or an inverter around `V_hi`, summed with
//! `V_hi`) forms `V_eq = V_hi + D(v − V_hi) = 2V_hi·φ`, the ramp the original converter
//! would produce: it rises from 0 to `2V_hi` for positive frequency, wraps from `2V_hi`
//! to 0 at the bottom reflection with `D = −1` (the saw's reset), and for negative
//! frequency runs downwards and wraps from 0 to `2V_hi` (the time-reverse). The top
//! reflection is continuous in `V_eq`. Between toggles
//!
//! ```text
//! dV_eq/dt = I_core / C_Z = (1 + F(x)) · (α + β·V_eq) / C_Z,   α = I₀ + I_os,  β = I₀/V_A
//! ```
//!
//! whatever `D` is, where `I₀(1 + V_eq/V_A) + I_os` is the chip mirror's output at the CT
//! pin voltage (Early effect and offset current of [`crate::dco`]), and every toggle maps
//! `V_eq → 2V_hi − V_eq`.
//!
//! The period integrator takes the same sensed current over the last timer period, so its
//! steady-state output is the charge the core needs per cycle: with the Early effect
//! `V_hi = α·T/(2C_R) · exprel(βT/C_R)`, and the core's cycle at `x = 0` is exactly
//! `T·C_Z/C_R`. The waveform therefore spans the voltage the firmware set with `WS_A`
//! (the chip's ramp reaches `I₀T/C_T` raised by its Early effect), so the shaper still
//! gives saw below 2.5 V and triangle up to 5 V.
//!
//! Every part and its non-ideality (all drawn per unit from the voice seed's own
//! `tzfm.components` stream; [`TzfmParams::ideal`] removes them):
//!
//! * OTA with linearising diodes: `I_FM = I_ABC/x_max · tanh((1+ε_g)·atanh(x_max·x) + ε_o)`
//!   (ideal: `I_ABC·x`); `x_max` = 0.8 is the diode drive at full scale, ε_g the
//!   linearisation residue (diode/pair mismatch), ε_o the residual input offset after
//!   trimming; the 4:1 mirror for `I_ABC` has a ratio error.
//! * Matched timing capacitors: `C_Z/C_R` sets the pitch accuracy (0.1 % pair).
//! * Window comparator offsets `lo = ε_lo`, `hi = V_hi + ε_hi`: they change the span and
//!   leave a step of `2ε_hi` in `V_eq` at the top reflection (the reconstruction is
//!   centred on `V_hi`, the comparator on `V_hi + ε_hi`).
//! * The chip mirror's Early effect and offset current enter through the sensed current.
//!
//! ASSUMPTION: the op-amp integrator, the forcing buffer and the polarity switch are
//! ideal (integrator offset and the switch's charge injection are trimmed or negligible
//! against the comparator offsets); the comparators and the flip-flop have no delay (a
//! 5 ns comparator would overshoot by < 0.1 mV and shift the pitch by < 2e-5 at 1 kHz);
//! the period integrator and the threshold divider are modelled by their steady-state
//! output (a one-period lag of `V_hi` after a pitch change is not modelled; with an
//! explicit `f₀` the board's own value is used). The reference ramp (C_T and the reset
//! transistor of [`crate::dco`]) keeps running from a replica of the mirror current, so
//! the bypass at depth 0 and the hand-over in both directions are seamless.
//!
//! # Ideal core ([`TzCore::Ideal`])
//!
//! A pure phase oscillator: `dφ/dt = f₀(1 + k·x)`, `φ` wrapping in `[0, 1)` in both
//! directions, `V_eq = φ·V_pk` with `V_pk = α·T/C_T` (a linear ramp at the mirror's
//! zero-volt current). With [`TzfmParams::ideal`] the circuit core reduces to exactly
//! this.
//!
//! # Through zero, sync, range
//!
//! * Negative instantaneous frequency runs the phase backwards: the output is the
//!   time-reverse of the positive-frequency waveform (saw falls and wraps upwards,
//!   pulse edges swap order, the triangle is symmetric). Zero frequency holds the phase.
//! * Hard sync (`TzfmInputs::sync`) resets the phase to 0 (mod 1): the circuit
//!   discharges `C_Z` with `D = +1`. With negative frequency the core reflects off the
//!   bottom at once, so the waveform restarts from the top of its span (φ = 1) and runs
//!   down; with positive frequency it restarts from 0. Both are the waveform's period
//!   boundary approached from the side the phase is moving.
//! * Range switching changes the mirror current `I₀`; the threshold and the core current
//!   both follow it, so the pitch is unchanged and only the span changes with `WS_A`.
//!
//! # Hand-over
//!
//! The add-on engages at the start of the first sample with non-zero depth once `f₀` is
//! known and the reference ramp is not in a reset; the core starts at the reference
//! ramp's voltage (phase-continuous). When depth returns to 0 the core keeps running at
//! `f₀` and is synced by the next rising timer edge, the moment the reference ramp
//! resets too; the voice returns to the reference ramp from the next sample.
//!
//! # Numerics
//!
//! The modulator is presented once per sample (`x[i]`, the value at the sample's end; no
//! look-ahead, so no latency beyond the sample it is presented for). Within a sample it
//! is the cubic through `x` at the ends of the last four samples, the rate law (the OTA's
//! curve for the circuit) is applied along that curve at `t = 0, h/3, 2h/3, h`, and the
//! core's frequency (current) is the cubic through those four values, so the phase is a
//! quartic. A first-order hold (a linear rate between sample ends) puts images of the
//! modulator at `k·f_s ± f_m` that fall only as `(f_m/f_s)²` and droops the in-band index
//! as `sinc²`; the cubic makes both fourth order. Every event — window reflections,
//! wraps, sync, zero frequency, the shaper's corners and the pulse comparator's
//! crossings (the comparator's level moves linearly over the sample like the converter's,
//! and is met on each side of the one point where its slope and the ramp's agree) — is
//! located on that trajectory by one algorithm whatever the input does:
//! safeguarded Newton started from the closed-form root of the rate's linear part,
//! bracketed by the piece, which stops at once when that start already solves it to
//! rounding (a constant or linearly moving input). The rate's zeros are found the same
//! way between its derivative's roots, so no thru-zero turn is missed. A constant input
//! is not a separate case: its history makes the cubic's higher coefficients exactly 0,
//! and every step above reduces to the closed form. The per-sample moments
//! `∫w, ∫t·w, ∫t²·w, ∫t³·w` of the exact piecewise waveform go to the voice's kernel like
//! the converter's, by 5-point Gauss–Legendre on every span (exact to degree 9: `V·t³`
//! on the shaper's linear pieces without the Early effect). The band-limiting of every
//! discontinuity (steps and kinks, at any sub-sample time, in either direction) comes
//! from that projection; no separate BLEP is needed (see the tests).

use crate::dco::{GAUSS5, Moments, Shaper, Threshold, cube_span, quartic_span};
use crate::physics::exprel;
use crate::rng::Rng;
use crate::signal::Signal;
use crate::tolerance::{Draw, Tolerances};
use bluebox_math::Det as _;

/// Deviation per unit `depth·m`: full depth swings the frequency by ±4·f₀.
pub const DEPTH_LAW: f64 = 4.0;
/// Peak phase deviation (in cycles) at unit self-modulation depth (`±0.5` cycles = `±π`
/// radians, matching classic DX7 max feedback).
pub const SELF_PM_CYCLES: f64 = 0.5;

/// Which oscillator core runs while TZFM is engaged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TzCore {
    /// Component-level thru-zero triangle core with ramp reconstruction (the default).
    #[default]
    Circuit,
    /// Pure phase oscillator with the same waveform outputs.
    Ideal,
    /// Uncorrected reference: phase accumulated with the frequency held per sample and
    /// the waveform point-sampled at the sample end (no events, no band-limiting). For
    /// comparisons only.
    Naive,
}

/// Drawn parameters of the thru-zero add-on (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TzfmParams {
    /// Deviation per unit `depth·m` (nominally [`DEPTH_LAW`]).
    pub k: f64,
    /// Relative error of the 4:1 `I_ABC` mirror.
    pub mirror_k: f64,
    /// Linearising-diode drive at full scale (fraction of the diode bias).
    pub x_max: f64,
    /// Linearisation residue ε_g (gain of the tanh argument minus one).
    pub ota_gain: f64,
    /// Residual input offset ε_o of the OTA after trimming (tanh argument).
    pub ota_offset: f64,
    /// `C_Z / C_R` (core over period-integrator capacitor).
    pub c_ratio: f64,
    /// Lower window-comparator offset, V.
    pub thr_lo: f64,
    /// Upper window-comparator offset, V.
    pub thr_hi: f64,
    /// The core current follows the chip mirror's Early effect (as the sensed current
    /// does); `false` makes the core ramp linear.
    pub early: bool,
}

impl TzfmParams {
    /// Every part at its ideal value: the circuit core then equals the ideal core.
    #[must_use]
    pub const fn ideal() -> Self {
        Self {
            k: DEPTH_LAW,
            mirror_k: 0.0,
            x_max: 0.8,
            ota_gain: 0.0,
            ota_offset: 0.0,
            c_ratio: 1.0,
            thr_lo: 0.0,
            thr_hi: 0.0,
            early: false,
        }
    }

    /// Draws a unit from `seed`'s own `tzfm.components` stream (the voice's other parts
    /// are not disturbed).
    #[must_use]
    pub fn draw(seed: u64, tol: Tolerances) -> Self {
        let mut d = Draw::new(Rng::stream(seed, "tzfm.components"), tol);
        Self {
            k: DEPTH_LAW,
            // ASSUMPTION: matched-transistor 4:1 mirror, ±0.5 % typ / ±2 % max.
            mirror_k: d.signed_typ(0.005, 0.02),
            x_max: 0.8,
            // ASSUMPTION: LM13700 diode/pair mismatch leaves ±0.5 % typ (±2 % max) of
            // the tanh argument; the input offset is trimmed to ±10 µV typ (±50 µV max)
            // over 2V_T.
            ota_gain: d.signed_typ(0.005, 0.02),
            ota_offset: d.signed_typ(10e-6, 50e-6) / 0.0517,
            // ASSUMPTION: C0G/polystyrene pair matched to 0.1 %.
            c_ratio: d.passive(1.0, 0.001),
            // ASSUMPTION: precision comparators, ±0.5 mV typ / ±2 mV max.
            thr_lo: d.signed_typ(0.5e-3, 2e-3),
            thr_hi: d.signed_typ(0.5e-3, 2e-3),
            early: true,
        }
    }

    fn is_ideal_ota(&self) -> bool {
        self.mirror_k == 0.0 && self.ota_gain == 0.0 && self.ota_offset == 0.0
    }

    /// Relative FM current `F(x) = I_FM / I_M` for drive `x = depth·m`.
    #[must_use]
    pub fn fm_gain(&self, x: f64) -> f64 {
        if self.is_ideal_ota() {
            return self.k * x;
        }
        let k = self.k * (1.0 + self.mirror_k);
        // The diodes starve beyond ±1: the pair's output saturates at ±I_ABC.
        let u = (self.x_max * x).clamp(-1.0 + 1e-12, 1.0 - 1e-12);
        k / self.x_max
            * (1.0 + self.ota_gain)
                .mul_add(u.det_atanh(), self.ota_offset)
                .det_tanh()
    }
}

impl Default for TzfmParams {
    fn default() -> Self {
        Self::ideal()
    }
}

/// FM / TZFM configuration of one voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TzfmConfig {
    /// Core used while engaged.
    pub core: TzCore,
    /// Add-on parts (used by the circuit core).
    pub params: TzfmParams,
    /// When `true` (default), instantaneous frequency runs through zero (reversing
    /// phase); when `false`, linear FM clamps frequency at 0 Hz (non-thru-zero).
    pub thru_zero: bool,
}

impl Default for TzfmConfig {
    fn default() -> Self {
        Self {
            core: TzCore::default(),
            params: TzfmParams::default(),
            thru_zero: true,
        }
    }
}

/// Where the modulator comes from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Modulator<'a> {
    /// A sequence at the voice rate (e.g. digital oscillator 3/4, upsampled by the
    /// board), nominally in `[−1, 1]`.
    Samples(Signal<'a>),
    /// The other voice's converter output (`2·slope − 1`, the normalised sloped
    /// waveform), sample by sample; needs [`crate::voice::process_pair`].
    OtherVoice,
    /// A sum of both: `m = samples[i] + other[i] · (other voice's output)`, for a voice
    /// modulated by a sample stream and by the other voice at once (each term already
    /// scaled by its own depth; pass the depth as a gate). Needs
    /// [`crate::voice::process_pair`].
    Mix {
        /// The sample-stream term.
        samples: Signal<'a>,
        /// The weight of the other voice's output.
        other: Signal<'a>,
    },
    /// Like [`Self::Mix`], plus audio-rate self-modulation (`own[i] · (this voice's
    /// band-limited previous output)`). Does not require [`crate::voice::process_pair`]
    /// when `other` is `Signal::Const(0.0)`.
    MixWithSelf {
        /// The sample-stream term.
        samples: Signal<'a>,
        /// The weight of the other voice's output.
        other: Signal<'a>,
        /// The weight of this voice's own previous output (self-FM feedback).
        own: Signal<'a>,
    },
}

impl Modulator<'_> {
    /// Whether the modulator takes the other voice's output.
    #[must_use]
    pub const fn uses_other_voice(&self) -> bool {
        match self {
            Self::OtherVoice
            | Self::Mix {
                other: Signal::Samples(_),
                ..
            }
            | Self::MixWithSelf {
                other: Signal::Samples(_),
                ..
            } => true,
            Self::Mix {
                other: Signal::Const(w),
                ..
            }
            | Self::MixWithSelf {
                other: Signal::Const(w),
                ..
            } => *w != 0.0,
            Self::Samples(_) => false,
        }
    }
}

impl Default for Modulator<'_> {
    fn default() -> Self {
        Self::Samples(Signal::Const(0.0))
    }
}

/// Per-block TZFM inputs of one voice.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TzfmInputs<'a> {
    /// Depth per sample (0 = bypass; nominally `[0, 1]`, negative inverts).
    pub depth: Signal<'a>,
    /// Modulator.
    pub modulator: Modulator<'a>,
    /// `f₀` per sample, Hz; `None` measures it from the period between rising timer
    /// edges on the reset input.
    pub f0: Option<Signal<'a>>,
    /// Hard-sync times (absolute, s, sorted, inside the block).
    pub sync: &'a [f64],
}

/// Smooth `C¹` unipolar frequency multiplier for non-thru-zero linear FM.
///
/// Exact identity (`u`) for `u >= 0.15` so zero modulation and normal positive linear FM
/// stay exact; below `0.15` it bends smoothly toward a 5% diode-clamp floor (`0.05`)
/// instead of hard-clamping at `0.0`, preventing coupled non-thru-zero oscillators from
/// deadlocking at 0 Hz when both waveforms sit negative simultaneously.
#[must_use]
#[inline]
pub fn unipolar_scale(u: f64) -> f64 {
    const U0: f64 = 0.15;
    const U_MIN: f64 = 0.05;
    if u >= U0 {
        u
    } else {
        let d = U0 - U_MIN;
        U_MIN + (d * d) / (d + (U0 - u))
    }
}

/// Converter-side quantities the add-on needs for one sample.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Drive {
    /// Mirror current at 0 V (with range), A.
    pub i0: f64,
    /// Mirror offset current, A.
    pub i_os: f64,
    /// Mirror Early voltage, V.
    pub v_a: f64,
    /// Timing capacitance of the reference ramp (C_T + stray), F.
    pub c_t: f64,
    /// Reference ramp voltage at the sample start, V.
    pub v_ref: f64,
    /// Reference ramp in a reset at the sample start.
    pub resetting: bool,
    /// Pulse comparator threshold including its offset over the step, V.
    pub v_pw: Threshold,
}

#[derive(Debug, Clone, Copy)]
enum State {
    /// `V_eq` and the flip-flop `D` (±1).
    Circuit { v: f64, d: f64 },
    /// Phase in cycles.
    Phase { phi: f64 },
}

const FM_LUT_N: usize = 512;
const FM_LUT_MAX_U: f64 = 0.90;
const FM_LUT_STEP: f64 = (2.0 * FM_LUT_MAX_U) / FM_LUT_N as f64;
const FM_LUT_INV_STEP: f64 = FM_LUT_N as f64 / (2.0 * FM_LUT_MAX_U);

/// Precomputed cubic-Hermite lookup table for [`TzfmParams::fm_gain`] over
/// `u = x_max * x ∈ [-FM_LUT_MAX_U, FM_LUT_MAX_U]`, eliminating `libm::atanh`/`tanh` calls
/// on the coupled 768 kHz TZFM hot path while preserving `< 1e-11` accuracy.
#[derive(Debug, Clone)]
struct FmGainLut {
    ideal: bool,
    k_lin: f64,
    x_max: f64,
    scale: f64,
    y: [f64; FM_LUT_N + 1],
    m: [f64; FM_LUT_N + 1],
}

impl FmGainLut {
    fn new(p: &TzfmParams) -> Self {
        let ideal = p.is_ideal_ota();
        let k_lin = p.k;
        let x_max = p.x_max;
        let k_eff = p.k * (1.0 + p.mirror_k);
        let scale = if x_max == 0.0 { 0.0 } else { k_eff / x_max };
        let mut y = [0.0; FM_LUT_N + 1];
        let mut m = [0.0; FM_LUT_N + 1];
        if !ideal {
            let g1 = 1.0 + p.ota_gain;
            for i in 0..=FM_LUT_N {
                #[allow(clippy::cast_precision_loss)]
                let u = (i as f64).mul_add(FM_LUT_STEP, -FM_LUT_MAX_U);
                let yi = g1.mul_add(u.det_atanh(), p.ota_offset).det_tanh();
                let dy_du = g1 * yi.mul_add(-yi, 1.0) / u.mul_add(-u, 1.0);
                y[i] = yi;
                m[i] = dy_du * FM_LUT_STEP;
            }
        }
        Self {
            ideal,
            k_lin,
            x_max,
            scale,
            y,
            m,
        }
    }

    #[inline]
    fn eval(&self, p: &TzfmParams, x: f64) -> f64 {
        if self.ideal {
            return self.k_lin * x;
        }
        let u = self.x_max * x;
        if u.abs() < FM_LUT_MAX_U {
            let pos = (u + FM_LUT_MAX_U) * FM_LUT_INV_STEP;
            #[allow(clippy::cast_possible_truncation)]
            let idx = bluebox_mod_core::lut_bin_index(pos as i32, FM_LUT_N as u32) as usize;
            #[allow(clippy::cast_precision_loss)]
            let t = pos - idx as f64;
            let y0 = self.y[idx];
            let y1 = self.y[idx + 1];
            let m0 = self.m[idx];
            let m1 = self.m[idx + 1];
            let dy = y1 - y0;
            // Cubic Hermite in Horner form: y0 + t*(m0 + t*(3*dy - 2*m0 - m1 + t*(m0 + m1 - 2*dy)))
            let c2 = 3.0f64.mul_add(dy, -2.0f64.mul_add(m0, m1));
            let c3 = (-2.0f64).mul_add(dy, m0 + m1);
            let y = t.mul_add(t.mul_add(c3.mul_add(t, c2), m0), y0);
            self.scale * y
        } else {
            p.fm_gain(x)
        }
    }
}

/// The add-on of one voice.
#[derive(Debug, Clone)]
pub struct Tzfm {
    cfg: TzfmConfig,
    fm_lut: FmGainLut,
    engaged: bool,
    pending_off: bool,
    /// Disengage requested on an earlier sub-step of the current sample; applied at
    /// `allow_disengage` (end of the sample) so all sub-steps in the sample stay in one
    /// continuous B-spline trajectory.
    disengaging: bool,
    state: State,
    /// The FM input `x = depth·m` at the ends of the last three samples, oldest first
    /// (the history [`Tzfm::rate_poly`] interpolates).
    x_hist: [f64; 3],
    /// Last rising timer edge (absolute), s.
    last_rise: f64,
    /// Measured timer period, s.
    period: f64,
    /// `V_hi` of the previous sample (circuit).
    v_hi_prev: f64,
    /// `V_eq` at the end of the last sample.
    v_eq: f64,
}

impl Tzfm {
    /// A disengaged add-on.
    #[must_use]
    pub fn new(cfg: TzfmConfig) -> Self {
        let fm_lut = FmGainLut::new(&cfg.params);
        Self {
            cfg,
            fm_lut,
            engaged: false,
            pending_off: false,
            disengaging: false,
            state: State::Phase { phi: 0.0 },
            x_hist: [0.0; 3],
            last_rise: f64::NAN,
            period: f64::NAN,
            v_hi_prev: 0.0,
            v_eq: 0.0,
        }
    }

    /// Configuration.
    #[must_use]
    pub const fn config(&self) -> &TzfmConfig {
        &self.cfg
    }

    /// Toggles thru-zero frequency reversal without resetting phase state.
    pub fn set_thru_zero(&mut self, on: bool) {
        self.cfg.thru_zero = on;
    }

    /// Whether the core drives the shaper (rather than the reference ramp).
    #[must_use]
    pub const fn engaged(&self) -> bool {
        self.engaged
    }

    /// Whether a subsequent step with `depth` and optional `f0` is guaranteed to remain
    /// engaged and return `Some(Moments)` (provided the charging current is positive), so
    /// the caller can skip computing reference-converter moments.
    #[inline]
    pub(crate) fn will_stay_engaged(&self, depth: f64, f0: Option<f64>) -> bool {
        self.engaged
            && depth != 0.0
            && (f0.is_some_and(|f| f.is_finite() && f > 0.0)
                || (self.period.is_finite() && self.period > 0.0))
    }

    /// CT pin voltage driven by the add-on (`V_eq`) at the end of the last engaged
    /// sample, V.
    #[must_use]
    pub const fn v_eq(&self) -> f64 {
        self.v_eq
    }

    /// Measured timer period (NaN until two rising edges were seen), s.
    #[must_use]
    pub const fn measured_period(&self) -> f64 {
        self.period
    }

    /// One sample. `t0` is the absolute sample start, `timer_rises` the rising timer
    /// edges inside it (offsets), `syncs` the sync times inside it (offsets), `x` the
    /// external FM drive `depth·m`, and `self_phase_rate` the thru-zero phase-modulation
    /// self-feedback derivative `d(β·m_lp)/dt` in cycles/s. Returns the moments when
    /// engaged, `None` when the reference ramp drives the shaper.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        t0: f64,
        h: f64,
        drive: &Drive,
        shaper: &Shaper,
        timer_rises: &[f64],
        syncs: &[f64],
        depth: f64,
        x: f64,
        self_phase_rate: f64,
        f0: Option<f64>,
    ) -> Option<Moments> {
        self.step_impl(
            t0,
            h,
            drive,
            shaper,
            timer_rises,
            syncs,
            depth,
            x,
            self_phase_rate,
            f0,
            None,
            None,
            false,
            true,
            true,
        )
    }

    /// Like [`Self::step`], but integrates over `h` at the constant rate `a_end`
    /// instead of following the FM input's in-sample curve: at the rate scale `scale` when given
    /// (the mean of [`Self::rate_scale`] over `h` that a caller following the core worked
    /// out; the trajectory only depends on the rate's integral), else at the one `x` and
    /// `self_phase_rate` give. Used by the coupled solver so closed feedback loops have no
    /// integration lag.
    ///
    /// `known_v_pk`, when `Some` and `timer_rises` is empty, reuses the caller's already
    /// computed reference span `V_pk` without recomputing `exprel(beta * period / c_t)`.
    /// `allow_engage` should be true only on the first sub-step of a sample (when
    /// `drive.v_ref` is exact at `t0`), and `allow_disengage` only on the last sub-step
    /// so a mid-sample hand-back sync integrates the rest of the sample cleanly at `f0`
    /// instead of mixing TZFM and constant-slab fallback moments.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_constant_rate(
        &mut self,
        t0: f64,
        h: f64,
        drive: &Drive,
        shaper: &Shaper,
        timer_rises: &[f64],
        syncs: &[f64],
        depth: f64,
        x: f64,
        self_phase_rate: f64,
        f0: Option<f64>,
        known_v_pk: Option<f64>,
        scale: Option<f64>,
        allow_engage: bool,
        allow_disengage: bool,
    ) -> Option<Moments> {
        self.step_impl(
            t0,
            h,
            drive,
            shaper,
            timer_rises,
            syncs,
            depth,
            x,
            self_phase_rate,
            f0,
            known_v_pk,
            scale,
            true,
            allow_engage,
            allow_disengage,
        )
    }

    /// The rate's scale, `a/a(0)`, for the FM input `x` (`depth·m`) and the self
    /// modulation's phase rate: `1 + k·x` for the phase cores, the OTA's curve for the
    /// circuit; bent to the diode clamp's floor without thru-zero. The one law both
    /// [`Self::step`] and a caller tracking the core's phase between steps use.
    #[inline]
    pub(crate) fn rate_scale(&self, x: f64, self_phase_rate: f64, period: f64) -> f64 {
        let mut scale = if self.cfg.core == TzCore::Circuit {
            1.0 + self.fm_lut.eval(&self.cfg.params, x)
        } else {
            TzfmParams::ideal().k.mul_add(x, 1.0)
        };
        if self_phase_rate != 0.0 && period.is_finite() && period > 0.0 {
            scale += self_phase_rate * period;
        }
        if !self.cfg.thru_zero {
            scale = unipolar_scale(scale);
        }
        scale
    }

    /// The core's walker as its next step would start it at the span `v_pk`, for a caller
    /// that follows the core's ramp between steps ([`Track`]); `None` while disengaged,
    /// for an unknown span, or for the naive core.
    pub(crate) fn track(&self, drive: &Drive, v_pk: f64, period: f64) -> Option<Track> {
        if !self.engaged || !v_pk.is_finite() || v_pk <= 0.0 {
            return None;
        }
        let w = match (self.cfg.core, self.state) {
            (TzCore::Ideal, State::Phase { phi }) => {
                if !period.is_finite() || period <= 0.0 {
                    return None;
                }
                let w = Walker {
                    x: phi,
                    d: 1.0,
                    alpha: 1.0,
                    beta: 0.0,
                    scale: v_pk,
                    reflect: 1.0,
                    mode: Mode::Phase,
                };
                return Some(Track {
                    w,
                    a_per_scale: 1.0 / period,
                });
            }
            (TzCore::Circuit, State::Circuit { mut v, d }) => {
                let p = &self.cfg.params;
                let v_hi = 0.5 * v_pk;
                if d < 0.0 {
                    v += 2.0 * (v_hi - self.v_hi_prev);
                }
                let (lo, hi) = (p.thr_lo, v_hi + p.thr_hi);
                Walker {
                    x: v,
                    d,
                    alpha: drive.i0 + drive.i_os,
                    beta: if p.early { drive.i0 / drive.v_a } else { 0.0 },
                    scale: 1.0,
                    reflect: 2.0 * v_hi,
                    mode: if hi > lo + 1e-9 {
                        Mode::Window(lo, hi)
                    } else {
                        Mode::Stopped
                    },
                }
            }
            _ => return None,
        };
        Some(Track {
            w,
            a_per_scale: 1.0 / (drive.c_t * self.cfg.params.c_ratio),
        })
    }

    /// Reference ramp span `V_pk` for `drive` and period `f0` (or the last measured timer
    /// period), V; `NaN` when no period is known yet.
    #[inline]
    pub(crate) fn v_pk(&self, drive: &Drive, f0: Option<f64>) -> f64 {
        let period = match f0 {
            Some(f) if f.is_finite() && f > 0.0 => 1.0 / f,
            _ => self.period,
        };
        if !period.is_finite() || period <= 0.0 {
            return f64::NAN;
        }
        let circuit = self.cfg.core == TzCore::Circuit;
        let p = if circuit {
            self.cfg.params
        } else {
            TzfmParams::ideal()
        };
        let alpha = drive.i0 + drive.i_os;
        let beta = if p.early { drive.i0 / drive.v_a } else { 0.0 };
        alpha * period / drive.c_t * exprel(beta * period / drive.c_t)
    }

    /// Instantaneous equivalent ramp voltage `V_eq` in `[0, v_pk)` for coupled ODE
    /// evaluation (falls back to `drive.v_ref` while disengaged).
    #[inline]
    pub(crate) fn current_v_eq(&self, drive: &Drive, v_pk: f64) -> f64 {
        if !self.engaged || !v_pk.is_finite() || v_pk <= 0.0 {
            return drive.v_ref;
        }
        let v = match self.state {
            State::Circuit { v, d } => {
                if d < 0.0 {
                    v + 2.0 * (0.5 * v_pk - self.v_hi_prev)
                } else {
                    v
                }
            }
            State::Phase { phi } => phi * v_pk,
        };
        v - v_pk * (v / v_pk).floor()
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn step_impl(
        &mut self,
        t0: f64,
        h: f64,
        drive: &Drive,
        shaper: &Shaper,
        timer_rises: &[f64],
        syncs: &[f64],
        depth: f64,
        x: f64,
        self_phase_rate: f64,
        f0: Option<f64>,
        known_v_pk: Option<f64>,
        scale: Option<f64>,
        constant_rate: bool,
        allow_engage: bool,
        allow_disengage: bool,
    ) -> Option<Moments> {
        for &tau in timer_rises {
            let t = t0 + tau;
            if self.last_rise.is_finite() && t > self.last_rise {
                self.period = t - self.last_rise;
            }
            self.last_rise = t;
        }
        let period = match f0 {
            Some(f) if f.is_finite() && f > 0.0 => {
                let p = 1.0 / f;
                self.period = p;
                p
            }
            _ => self.period,
        };
        let circuit = self.cfg.core == TzCore::Circuit;
        let p = if circuit {
            self.cfg.params
        } else {
            TzfmParams::ideal()
        };
        // The span: what the reference ramp reaches in one period (with the Early
        // effect only where the core's current has it).
        let alpha = drive.i0 + drive.i_os;
        let beta = if p.early { drive.i0 / drive.v_a } else { 0.0 };
        let v_pk = match known_v_pk {
            Some(v) if timer_rises.is_empty() && v.is_finite() && v > 0.0 => v,
            _ if period.is_finite() && period > 0.0 => {
                alpha * period / drive.c_t * exprel(beta * period / drive.c_t)
            }
            _ => f64::NAN,
        };
        // Rate knot at the sample end: dV_eq/dt = a·(α + βV) (circuit, a = (1+F)/C_Z)
        // or dφ/dt = a (phase cores, a = f₀(1 + k·x)). Self-modulation enters as exact
        // thru-zero phase modulation (`dφ_self/dt` outside the OTA clamp) so its cycle
        // integral telescopes to zero — zero pitch drift and no DC fixed-point stall.
        // When thru-zero is disabled, bend smoothly to a positive diode-clamp floor
        // (`unipolar_scale`) so mutual non-thru-zero cross-FM never deadlocks at 0 Hz.
        let scale = scale.unwrap_or_else(|| self.rate_scale(x, self_phase_rate, period));
        let unit = if circuit {
            1.0 / (drive.c_t * p.c_ratio)
        } else {
            1.0 / period
        };
        let a_end = scale * unit;
        if !self.engaged {
            if !allow_engage || depth == 0.0 || !v_pk.is_finite() || v_pk <= 0.0 || drive.resetting
            {
                return None;
            }
            self.engage(drive.v_ref, v_pk, circuit, x);
        } else if !v_pk.is_finite() || v_pk <= 0.0 {
            return None;
        }
        self.pending_off = depth == 0.0;
        if depth != 0.0 {
            self.disengaging = false;
        }
        // The hand-back sync: the next rising timer edge once depth is back at 0.
        let off_at = if self.pending_off {
            timer_rises.first().copied()
        } else {
            None
        };
        let mut m = Moments::default();
        let rate = if constant_rate {
            self.x_hist = [x; 3];
            RatePoly::constant(a_end)
        } else {
            let rate = self.rate_poly(x, scale, unit, self_phase_rate, period, h);
            self.x_hist = [self.x_hist[1], self.x_hist[2], x];
            rate
        };
        match self.cfg.core {
            TzCore::Naive => {
                let State::Phase { phi } = &mut self.state else {
                    unreachable!()
                };
                if !syncs.is_empty() || off_at.is_some() {
                    *phi = 0.0;
                }
                *phi += 0.5 * (rate.at(0.0) + a_end) * h;
                *phi -= phi.floor();
                let v = *phi * v_pk;
                let s = shaper.eval(v);
                let h2 = h * h;
                let (dt, dm, dq, d4) = (h, 0.5 * h2, h2 * h / 3.0, 0.25 * h2 * h2);
                m.slope = [s * dt, s * dm, s * dq, s * d4];
                if let Some((pa, pb)) = drive.v_pw.below(v, 0.0, h) {
                    m.add_pulse(pa, pb);
                }
                self.v_eq = v;
            }
            TzCore::Ideal => {
                let State::Phase { phi } = self.state else {
                    unreachable!()
                };
                let mut w = Walker {
                    x: phi,
                    d: 1.0,
                    alpha: 1.0,
                    beta: 0.0,
                    scale: v_pk,
                    reflect: 1.0,
                    mode: Mode::Phase,
                };
                w.run(h, &rate, syncs, off_at, shaper, &drive.v_pw, &mut m);
                self.state = State::Phase { phi: w.x };
                self.v_eq = w.x * v_pk;
            }
            TzCore::Circuit => {
                let State::Circuit { mut v, mut d } = self.state else {
                    unreachable!()
                };
                let v_hi = 0.5 * v_pk;
                if d < 0.0 {
                    // The integrator holds its voltage; the reconstruction moves with
                    // the threshold.
                    v += 2.0 * (v_hi - self.v_hi_prev);
                }
                self.v_hi_prev = v_hi;
                let lo = p.thr_lo;
                let hi = v_hi + p.thr_hi;
                let mut w = Walker {
                    x: v,
                    d,
                    alpha,
                    beta,
                    scale: 1.0,
                    reflect: 2.0 * v_hi,
                    mode: if hi > lo + 1e-9 {
                        Mode::Window(lo, hi)
                    } else {
                        Mode::Stopped
                    },
                };
                w.run(h, &rate, syncs, off_at, shaper, &drive.v_pw, &mut m);
                (v, d) = (w.x, w.d);
                self.state = State::Circuit { v, d };
                self.v_eq = v;
            }
        }
        if off_at.is_some() {
            self.disengaging = true;
        }
        if self.disengaging && allow_disengage {
            self.engaged = false;
            self.pending_off = false;
            self.disengaging = false;
        }
        Some(m)
    }

    /// The rate over the coming sample from the FM input's history: `x(t)` is the cubic
    /// through `x` at the ends of the last three samples and of this one (causal: no
    /// look-ahead, no latency beyond the sample the input is presented for), the rate law
    /// ([`Self::rate_scale`], the OTA's curve for the circuit) is applied along it at
    /// `t = 0, h/3, 2h/3, h`, and the rate is the cubic through those four values. Exact
    /// for the ideal core (its law is linear in `x`); for the circuit the composition with
    /// the OTA's smooth curve is interpolated to fourth order, like `x` itself. Both make
    /// the hold's images at `k·f_s ± f` fall as `(f/f_s)⁴` instead of `(f/f_s)²`, and keep
    /// the modulation index in band (no `sinc²` droop).
    #[inline]
    fn rate_poly(
        &self,
        x: f64,
        scale_end: f64,
        unit: f64,
        self_phase_rate: f64,
        period: f64,
        h: f64,
    ) -> RatePoly {
        let [x3, x2, x1] = self.x_hist;
        // Lagrange weights of the nodes −3, −2, −1, 0 (sample ends, in samples) at
        // −2/3 and −1/3, written about `x1` so that a constant history stays exact.
        let (e3, e2, e0) = (x3 - x1, x2 - x1, x - x1);
        let xa = x1 + 14.0f64.mul_add(e0, 4.0f64.mul_add(e3, -21.0 * e2)) / 81.0;
        let xb = x1 + 40.0f64.mul_add(e0, 5.0f64.mul_add(e3, -24.0 * e2)) / 81.0;
        let sc = |x: f64| self.rate_scale(x, self_phase_rate, period) * unit;
        RatePoly::through([sc(x1), sc(xa), sc(xb), scale_end * unit], h)
    }

    fn engage(&mut self, v_ref: f64, v_pk: f64, circuit: bool, x: f64) {
        let v = v_ref.clamp(0.0, v_pk * (1.0 - 1e-12));
        self.state = if circuit {
            State::Circuit {
                v,
                d: if v < 0.5 * v_pk { 1.0 } else { -1.0 },
            }
        } else {
            State::Phase { phi: v / v_pk }
        };
        self.v_hi_prev = 0.5 * v_pk;
        self.x_hist = [x; 3];
        self.engaged = true;
        self.pending_off = false;
        self.disengaging = false;
    }
}

/// A copy of a core's walker run ahead of the core at a held rate, piece by piece: what
/// the core's ramp does between two of its steps, by the same closed form and the same
/// window (comparator offsets, the Early effect's curve), without the output's moments.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Track {
    w: Walker,
    a_per_scale: f64,
}

impl Track {
    /// Runs `h` seconds at the rate scale `sc` ([`Tzfm::rate_scale`]) and hands `f` each
    /// smooth piece `(t_a, t_b, V_eq at its midpoint)` in order. Pieces end where the
    /// ramp reflects or wraps (its hard edges) and where `V_eq` crosses `level`.
    pub(crate) fn run(
        &mut self,
        h: f64,
        sc: f64,
        level: Option<f64>,
        mut f: impl FnMut(f64, f64, f64),
    ) {
        let a = sc * self.a_per_scale;
        let w = &mut self.w;
        if !a.is_finite() || a == 0.0 || w.mode == Mode::Stopped {
            f(0.0, h, w.scale * w.x);
            return;
        }
        let s = a.signum();
        let mut t = 0.0;
        for _ in 0..64 {
            if t >= h {
                return;
            }
            let target = w.target(s);
            if if s > 0.0 { w.x > target } else { w.x < target } {
                w.x = w.reflect - w.x;
                w.d = -w.d;
                continue;
            }
            let ramp = Ramp {
                t0: t,
                x0: w.x,
                g: w.beta.mul_add(w.x, w.alpha),
                beta: w.beta,
                b: [a, 0.0, 0.0, 0.0],
            };
            let xc = ramp.x(h);
            let crossed = if s > 0.0 { xc >= target } else { xc <= target };
            let (tb, xb) = if crossed {
                (ramp.t_at(target, t, h), target)
            } else {
                (h, xc)
            };
            // The level's crossing inside the piece splits it.
            let mut ta = t;
            if let Some(l) = level.map(|l| l / w.scale)
                && (w.x - l) * (xb - l) < 0.0
            {
                let tl = ramp.t_at(l, t, tb);
                f(ta, tl, w.scale * ramp.x(0.5 * (ta + tl)));
                ta = tl;
            }
            f(ta, tb, w.scale * ramp.x(0.5 * (ta + tb)));
            if crossed {
                w.x = w.reflect - target;
                w.d = -w.d;
            } else {
                w.x = xc;
            }
            t = tb;
        }
    }
}

/// `ln(1 + z)` without the C runtime's `ln` (which can differ by an ulp between CPUs),
/// for the small `z` of a ramp's curvature (`|z| < 0.5`): `2·artanh(z / (2 + z))`.
#[inline]
pub(crate) fn ln_1p_small(z: f64) -> f64 {
    let s = z / (2.0 + z);
    let s2 = s * s;
    let p = s2.mul_add(
        s2.mul_add(
            s2.mul_add(
                s2.mul_add(
                    s2.mul_add(
                        s2.mul_add(s2.mul_add(1.0 / 15.0, 1.0 / 13.0), 1.0 / 11.0),
                        1.0 / 9.0,
                    ),
                    1.0 / 7.0,
                ),
                1.0 / 5.0,
            ),
            1.0 / 3.0,
        ),
        1.0,
    );
    2.0 * s * p
}

/// The core's rate over one step as a polynomial in the time `t` from the step's start:
/// `a(t) = c₀ + c₁t + c₂t² + c₃t³` (core units: `dV_eq/dt = a·(α + βV_eq)` or `dφ/dt = a`).
///
/// [`Tzfm::step`] builds it from the FM input's history ([`Tzfm::rate_poly`]); the
/// coupled solver and [`Track`] hold the rate constant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RatePoly {
    c: [f64; 4],
}

impl RatePoly {
    /// The constant rate `a`.
    #[inline]
    pub(crate) const fn constant(a: f64) -> Self {
        Self {
            c: [a, 0.0, 0.0, 0.0],
        }
    }

    /// The cubic through the rates `r` at `t = 0, h/3, 2h/3, h` (Newton's forward
    /// differences on the equispaced nodes, then the power basis in `t`).
    #[inline]
    pub(crate) fn through(r: [f64; 4], h: f64) -> Self {
        let d1 = r[1] - r[0];
        let d2 = (r[2] - r[1]) - d1;
        let d3 = 3.0f64.mul_add(r[1] - r[2], r[3] - r[0]);
        let s = 3.0 / h;
        let u1 = (d3 / 3.0) + d1 - 0.5 * d2;
        let u2 = 0.5 * (d2 - d3);
        let u3 = d3 / 6.0;
        Self {
            c: [r[0], u1 * s, u2 * s * s, u3 * s * s * s],
        }
    }

    /// The rate at `t`.
    #[inline]
    pub(crate) fn at(&self, t: f64) -> f64 {
        let c = &self.c;
        t.mul_add(t.mul_add(t.mul_add(c[3], c[2]), c[1]), c[0])
    }

    /// The same polynomial in `d = t − t₀` (Taylor shift).
    #[inline]
    fn shifted(&self, t0: f64) -> [f64; 4] {
        let c = &self.c;
        [
            self.at(t0),
            t0.mul_add((3.0 * c[3]).mul_add(t0, 2.0 * c[2]), c[1]),
            (3.0 * c[3]).mul_add(t0, c[2]),
            c[3],
        ]
    }

    /// The rate's turns (its derivative's zeros) in `(0, h)`, ascending; `n` of them.
    /// (The stable quadratic formula needs no case for a lower degree: a missing leading
    /// term puts that root at ±∞ or NaN, outside `(0, h)`.)
    fn turns(&self, h: f64) -> ([f64; 2], usize) {
        let c = &self.c;
        let mut out = ([0.0; 2], 0);
        let (qa, qb, qc) = (3.0 * c[3], 2.0 * c[2], c[1]);
        let disc = qb.mul_add(qb, -4.0 * qa * qc);
        if disc > 0.0 {
            let q = -0.5 * (qb + disc.sqrt().copysign(qb));
            let (r1, r2) = (q / qa, qc / q);
            let (r1, r2) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
            for t in [r1, r2] {
                if t > 0.0 && t < h {
                    out.0[out.1] = t;
                    out.1 += 1;
                }
            }
        }
        out
    }

    /// The rate's sign changes in `(0, h)`, ascending; `n` of them.
    fn zeros(&self, h: f64) -> ([f64; 3], usize) {
        let mut z = [0.0; 3];
        let mut n = 0;
        let c = &self.c;
        // Monotone stretches between the rate's turns, each with at most one root.
        let (tt, nt) = self.turns(h);
        let mut cuts = [0.0, h, h, h];
        cuts[1..=nt].copy_from_slice(&tt[..nt]);
        let nc = nt + 1;
        cuts[nc] = h;
        for w in 0..nc {
            let (mut lo, mut hi) = (cuts[w], cuts[w + 1]);
            let (flo, fhi) = (self.at(lo), self.at(hi));
            if flo * fhi >= 0.0 || flo.is_nan() || fhi.is_nan() {
                continue;
            }
            // Safeguarded Newton on the monotone stretch, from the tangent at its start
            // (for a linear rate that is the root itself, `−c₀/c₁`, and the first
            // correction is below the tolerance).
            let rising = fhi > 0.0;
            let fp = |t: f64| t.mul_add(t.mul_add(3.0 * c[3], 2.0 * c[2]), c[1]);
            let mut t = lo - flo / fp(lo);
            if !(t > lo && t < hi) {
                t = 0.5 * (lo + hi);
            }
            for _ in 0..60 {
                let f = self.at(t);
                if (f > 0.0) == rising {
                    hi = t;
                } else {
                    lo = t;
                }
                let step = f / fp(t);
                if step.abs() <= 1e-15 * h || hi - lo <= 1e-15 * h {
                    break;
                }
                let mut tn = t - step;
                if !(tn > lo && tn < hi) {
                    tn = 0.5 * (lo + hi);
                }
                t = tn;
            }
            if t > 0.0 && t < h && n < z.len() {
                z[n] = t;
                n += 1;
            }
        }
        (z, n)
    }
}

/// One closed-form piece of the core's trajectory from `t0`:
/// `x(t) = x₀ + (α + βx₀)·P·exprel(βP)` with `P(t) = ∫_{t₀}^t a`, the rate `a` a cubic
/// in `d = t − t₀` with coefficients `b` (`P = b₀d + b₁d²/2 + b₂d³/3 + b₃d⁴/4`). With
/// the Early effect (`β ≠ 0`) this is still exact: `dx/dt = a(t)·(α + βx)` separates.
#[derive(Debug, Clone, Copy)]
struct Ramp {
    t0: f64,
    x0: f64,
    g: f64,
    beta: f64,
    b: [f64; 4],
}

impl Ramp {
    /// `P(t₀ + d)`.
    #[inline]
    fn p_of(&self, d: f64) -> f64 {
        let b = &self.b;
        d * d.mul_add(
            d.mul_add(d.mul_add(0.25 * b[3], b[2] / 3.0), 0.5 * b[1]),
            b[0],
        )
    }

    /// The rate at `t₀ + d`.
    #[inline]
    fn rate_of(&self, d: f64) -> f64 {
        let b = &self.b;
        d.mul_add(d.mul_add(d.mul_add(b[3], b[2]), b[1]), b[0])
    }

    #[inline]
    fn x(&self, t: f64) -> f64 {
        let p = self.p_of(t - self.t0);
        if self.beta == 0.0 {
            self.g.mul_add(p, self.x0)
        } else {
            (self.g * p).mul_add(exprel(self.beta * p), self.x0)
        }
    }

    /// The time in `[ta, tb]` at which the (monotone) piece reaches `x`.
    #[inline]
    fn t_at(&self, x: f64, ta: f64, tb: f64) -> f64 {
        let dx = x - self.x0;
        let p_lin = dx / self.g;
        let p = if self.beta == 0.0 {
            p_lin
        } else {
            let z = self.beta * p_lin;
            if z.abs() < 0.05 {
                // ln(1 + z) / z = 1 - z/2 + z^2/3 - z^3/4 + z^4/5 - z^5/6 + z^6/7 - z^7/8 + z^8/9
                // Error < 0.05^9 / 10 < 2e-13 with zero libm calls.
                let ratio = z.mul_add(
                    z.mul_add(
                        z.mul_add(
                            z.mul_add(
                                z.mul_add(
                                    z.mul_add(
                                        z.mul_add(z.mul_add(1.0 / 9.0, -1.0 / 8.0), 1.0 / 7.0),
                                        -1.0 / 6.0,
                                    ),
                                    1.0 / 5.0,
                                ),
                                -0.25,
                            ),
                            1.0 / 3.0,
                        ),
                        -0.5,
                    ),
                    1.0,
                );
                p_lin * ratio
            } else {
                z.det_ln_1p() / self.beta
            }
        };
        // Start from the root of a₀d + a₁d²/2 = p (the rate's linear part; exact when
        // that is all of it), d ≥ 0. The piece moves in the direction of `p` (a₀ itself
        // may carry the wrong sign by rounding when the piece starts at the rate's
        // zero), and the form 2p/(a₀ ± √·) avoids cancellation (it is p/a₀ for a₁ = 0).
        let (a0, a1) = (self.b[0], self.b[1]);
        let disc = (2.0 * a1).mul_add(p, a0 * a0).max(0.0);
        let q = a0 + disc.sqrt().copysign(p);
        let d = if q == 0.0 { 0.0 } else { 2.0 * p / q };
        // Then safeguarded Newton on P(d) = p: P is monotone over the piece (the rate
        // keeps its sign between its zeros, where pieces are cut), so it converges to the
        // one solution in the bracket; it stops at once when the start already solves it
        // to rounding.
        let (mut lo, mut hi) = (ta - self.t0, tb - self.t0);
        if p == 0.0 || hi <= lo {
            return (self.t0 + d).clamp(ta, tb);
        }
        let up = p > 0.0;
        let tol = 1e-15 * (hi - lo).abs().max(hi.abs());
        let mut d = if d.is_finite() && d >= lo && d <= hi {
            d
        } else {
            0.5 * (lo + hi)
        };
        for _ in 0..60 {
            let f = self.p_of(d) - p;
            if (f > 0.0) == up {
                hi = d;
            } else {
                lo = d;
            }
            let step = f / self.rate_of(d);
            if step.abs() <= tol || hi - lo <= tol {
                break;
            }
            let mut dn = d - step;
            if !(dn > lo && dn < hi) {
                dn = 0.5 * (lo + hi);
            }
            d = dn;
        }
        (self.t0 + d).clamp(ta, tb)
    }
}

/// The event loop of a core over one sample.
#[derive(Debug, Clone, Copy)]
struct Walker {
    /// State in ramp units (`V_eq` for the circuit, φ for the ideal core).
    x: f64,
    /// Flip-flop (circuit).
    d: f64,
    alpha: f64,
    beta: f64,
    /// `V_eq = scale·x`.
    scale: f64,
    /// Every reflection maps `x → reflect − x` (2V_hi; 1 for the phase).
    reflect: f64,
    mode: Mode,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    /// Phase core: wraps at 0 and 1.
    Phase,
    /// Circuit: window `[lo, hi]` on the integrator voltage.
    Window(f64, f64),
    /// Collapsed window (no current): the core holds.
    Stopped,
}

impl Walker {
    /// The level ahead in direction `s` (in `x` units).
    fn target(&self, s: f64) -> f64 {
        match self.mode {
            Mode::Phase | Mode::Stopped => {
                if s > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Mode::Window(lo, hi) => {
                // x = V_eq; the integrator is v = V_hi + D(V_eq − V_hi).
                let r = self.reflect;
                match (self.d > 0.0, s > 0.0) {
                    (true, true) => hi,
                    (true, false) => lo,
                    (false, true) => r - lo,
                    (false, false) => r - hi,
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        h: f64,
        rate: &RatePoly,
        syncs: &[f64],
        off_at: Option<f64>,
        sh: &Shaper,
        v_pw: &Threshold,
        m: &mut Moments,
    ) {
        let mut ev = [0.0f64; 8];
        let mut ne = 0;
        for &s in syncs.iter().chain(off_at.iter()) {
            if ne < ev.len() {
                ev[ne] = s.clamp(0.0, h);
                ne += 1;
            }
        }
        let ev = &mut ev[..ne];
        if ne > 1 {
            ev.sort_unstable_by(f64::total_cmp);
        }
        // Pieces end where the rate passes through zero (the frequency turns round) and
        // where it turns, so that inside each the rate keeps its sign and is monotone:
        // a moving pulse-width level then meets the ramp at most twice in a piece
        // ([`Threshold::crossings`]).
        let (zs, nz) = rate.zeros(h);
        let (ts, nt) = rate.turns(h);
        let mut tz = [0.0f64; 5];
        tz[..nz].copy_from_slice(&zs[..nz]);
        tz[nz..nz + nt].copy_from_slice(&ts[..nt]);
        let tz = &mut tz[..nz + nt];
        tz.sort_unstable_by(f64::total_cmp);
        let tz = &*tz;
        let mut t = 0.0;
        let mut k = 0;
        loop {
            while k < ev.len() && ev[k] <= t {
                self.sync();
                k += 1;
            }
            if t >= h {
                break;
            }
            let mut c = if k < ev.len() { ev[k] } else { h };
            if let Some(&z) = tz.iter().find(|&&z| z > t)
                && z < c
            {
                c = z;
            }
            self.piece(t, c, rate, sh, v_pw, m);
            t = c;
        }
    }

    /// Advances over `[t, c]`, inside which the rate keeps its sign and is monotone.
    #[allow(clippy::too_many_arguments)]
    fn piece(
        &mut self,
        mut t: f64,
        c: f64,
        rate: &RatePoly,
        sh: &Shaper,
        v_pw: &Threshold,
        m: &mut Moments,
    ) {
        let r_mid = rate.at(0.5 * (t + c));
        if !r_mid.is_finite() || r_mid == 0.0 || self.mode == Mode::Stopped {
            self.flat(t, c, sh, v_pw, m);
            return;
        }
        let s = r_mid.signum();
        // Each reflection moves the state into the window; more than a few per piece
        // cannot happen at audio rates (the guard only stops a degenerate window).
        for _ in 0..64 {
            if t >= c {
                return;
            }
            let ramp = Ramp {
                t0: t,
                x0: self.x,
                g: self.beta.mul_add(self.x, self.alpha),
                beta: self.beta,
                b: rate.shifted(t),
            };
            let target = self.target(s);
            let beyond = if s > 0.0 {
                self.x > target
            } else {
                self.x < target
            };
            if beyond {
                // Outside the window and moving out: the comparator is already asserted
                // and the flip-flop toggles at once.
                self.x = self.reflect - self.x;
                self.d = -self.d;
                continue;
            }
            let xc = ramp.x(c);
            let crossed = if s > 0.0 { xc >= target } else { xc <= target };
            if crossed {
                let tx = ramp.t_at(target, t, c);
                integrate(&ramp, self.scale, t, tx, self.x, target, sh, v_pw, m);
                self.x = self.reflect - target;
                self.d = -self.d;
                t = tx;
            } else {
                integrate(&ramp, self.scale, t, c, self.x, xc, sh, v_pw, m);
                self.x = xc;
                return;
            }
        }
        self.flat(t, c, sh, v_pw, m);
    }

    /// Phase reset: the circuit discharges C_Z with D = +1 (V_eq = 0); the phase core
    /// goes to 0. A negative rate then reflects at once (see [`Walker::run`]).
    fn sync(&mut self) {
        self.x = 0.0;
        self.d = 1.0;
    }

    fn flat(&self, a: f64, b: f64, sh: &Shaper, v_pw: &Threshold, m: &mut Moments) {
        let v = self.scale * self.x;
        let s = sh.eval(v);
        let (dt, dm, dq, d4) = (
            b - a,
            0.5 * (b * b - a * a),
            cube_span(a, b),
            quartic_span(a, b),
        );
        m.slope[0] += s * dt;
        m.slope[1] += s * dm;
        m.slope[2] += s * dq;
        m.slope[3] += s * d4;
        if let Some((pa, pb)) = v_pw.below(v, a, b) {
            m.add_pulse(pa, pb);
        }
    }
}

/// Accumulates the moments of one uncut monotone sub-segment `[a, b]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn integrate_span(
    r: &Ramp,
    scale: f64,
    a: f64,
    b: f64,
    sh: &Shaper,
    v_pw: &Threshold,
    m: &mut Moments,
) {
    let c = 0.5 * (a + b);
    let w = 0.5 * (b - a);
    // 5-point Gauss–Legendre, exact to degree 9: `V(t)` is a polynomial of degree ≤ 4
    // in time without the Early effect (the rate's integral), so `V·t³` on the shaper's
    // linear pieces is integrated exactly whatever the rate does inside the sample.
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    for (x, wt) in GAUSS5 {
        let t = w.mul_add(x, c);
        let y = wt * sh.eval(scale * r.x(t));
        let yt = y * t;
        let yt2 = yt * t;
        s0 += y;
        s1 += yt;
        s2 += yt2;
        s3 += yt2 * t;
    }
    m.slope[0] += w * s0;
    m.slope[1] += w * s1;
    m.slope[2] += w * s2;
    m.slope[3] += w * s3;
    let vm = scale * r.x(c);
    if vm < v_pw.at(c) {
        m.pulse[0] += b - a;
        m.pulse[1] += 0.5 * (b * b - a * a);
        m.pulse[2] += cube_span(a, b);
        m.pulse[3] += quartic_span(a, b);
    }
}

/// Moments of the shaper and pulse outputs along a monotone piece on `[ta, tb]`, split at
/// the shaper's corner edges and the pulse threshold: every span by 5-point
/// Gauss–Legendre (exact on the linear shaper segments for any in-sample rate), the
/// pulse exactly.
#[allow(clippy::too_many_arguments)]
fn integrate(
    r: &Ramp,
    scale: f64,
    ta: f64,
    tb: f64,
    xa: f64,
    xb: f64,
    sh: &Shaper,
    v_pw: &Threshold,
    m: &mut Moments,
) {
    if tb <= ta {
        return;
    }
    let va = scale * xa;
    let vb = scale * xb;
    let (lo, hi) = if va <= vb { (va, vb) } else { (vb, va) };
    let mut cuts = [(0.0f64, 0.0f64); 8];
    let mut n = 0;
    if hi > lo {
        for level in sh.edges() {
            if level > lo && level < hi {
                cuts[n] = (r.t_at(level / scale, ta, tb), level);
                n += 1;
            }
        }
    }
    // dV/dt = scale·rate(t)·(g + β(x − x₀)) along the piece.
    let (edges, ne) = v_pw.crossings(
        ta,
        tb,
        va,
        vb,
        |level| r.t_at(level / scale, ta, tb),
        |t| scale * r.x(t),
        |t| scale * r.rate_of(t - r.t0) * r.beta.mul_add(r.x(t) - r.x0, r.g),
    );
    for &t in &edges[..ne] {
        let t = t.clamp(ta, tb);
        cuts[n] = (t, v_pw.at(t));
        n += 1;
    }
    if n == 0 {
        integrate_span(r, scale, ta, tb, sh, v_pw, m);
        return;
    }
    let cuts = &mut cuts[..n];
    if n > 1 {
        cuts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }
    let mut a = ta;
    for &(b, _) in cuts.iter() {
        if b > a {
            integrate_span(r, scale, a, b, sh, v_pw, m);
        }
        a = b;
    }
    if tb > a {
        integrate_span(r, scale, a, tb, sh, v_pw, m);
    }
}

#[cfg(test)]
// Exact comparisons check values that are copied, not computed.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn rate_poly_passes_its_nodes_and_finds_every_zero() {
        let h = 1.0 / 96_000.0;
        // A cubic with three zeros inside the step.
        let z = [0.2 * h, 0.5 * h, 0.9 * h];
        let f = |t: f64| 1e3 * (t / h - 0.2) * (t / h - 0.5) * (t / h - 0.9);
        let r = RatePoly::through([f(0.0), f(h / 3.0), f(2.0 * h / 3.0), f(h)], h);
        for k in 0..=12 {
            let t = f64::from(k) * h / 12.0;
            assert!((r.at(t) - f(t)).abs() <= 1e-9 * f(0.0).abs(), "{k}");
        }
        let (found, n) = r.zeros(h);
        assert_eq!(n, 3);
        for (a, b) in found.iter().zip(z) {
            assert!((a - b).abs() < 1e-12 * h, "{a} {b}");
        }
        // A constant history stays exactly constant; a linear one has no curvature.
        assert_eq!(RatePoly::through([2.0; 4], h), RatePoly::constant(2.0));
        let s = RatePoly::through([1.0, 2.0, 3.0, 4.0], h).shifted(0.4 * h);
        assert!((s[0] - 2.2).abs() < 1e-12 && s[2] == 0.0 && s[3] == 0.0);
    }

    #[test]
    fn cubic_rate_ramp_inverts_exactly() {
        // P(d) for a rate a(d) = 1 + d + d² + d³ (in units of 1/h), with and without the
        // Early curvature; t_at must land where x(t) reaches the level.
        let h = 1e-5;
        let b = [
            1.0 / h,
            1.0 / (h * h),
            1.0 / (h * h * h),
            1.0 / (h * h * h * h),
        ];
        for beta in [0.0, 0.03] {
            let r = Ramp {
                t0: 0.1 * h,
                x0: 0.2,
                g: 1.0 + 0.2 * beta,
                beta,
                b,
            };
            for frac in [0.05, 0.3, 0.77, 0.99] {
                let t = 0.1f64.mul_add(h, frac * 0.9 * h);
                let x = r.x(t);
                let back = r.t_at(x, 0.1 * h, h);
                assert!((back - t).abs() < 1e-13 * h, "{beta} {frac}: {back} {t}");
            }
        }
    }

    #[test]
    fn ideal_parts_give_the_linear_depth_law() {
        let p = TzfmParams::ideal();
        assert_eq!(TzfmParams::default(), p);
        for x in [-1.5, -1.0, -0.3, 0.0, 0.25, 1.0, 2.0] {
            assert!((p.fm_gain(x) - DEPTH_LAW * x).abs() < 1e-15, "{x}");
        }
        assert!(!p.early);
    }

    #[test]
    fn drawn_units_are_seeded_and_near_ideal() {
        let tol = Tolerances::typical();
        assert_eq!(TzfmParams::draw(9, tol), TzfmParams::draw(9, tol));
        assert_ne!(TzfmParams::draw(9, tol), TzfmParams::draw(10, tol));
        for seed in 0..50 {
            let p = TzfmParams::draw(seed, tol);
            assert_eq!(p.k, DEPTH_LAW);
            assert!(p.early);
            assert!(p.mirror_k.abs() <= 0.02 && p.ota_gain.abs() <= 0.02);
            assert!(p.ota_offset.abs() <= 50e-6 / 0.0517 + 1e-15);
            assert!(p.thr_lo.abs() <= 2e-3 && p.thr_hi.abs() <= 2e-3);
            assert!((p.c_ratio - 1.0).abs() <= 0.001 + 1e-15);
            // Small drives: within the mirror and OTA errors of the linear law.
            let g = p.fm_gain(0.1) / (DEPTH_LAW * 0.1);
            assert!((g - 1.0).abs() < 0.05, "seed {seed}: {g}");
            // Rising inside the diodes' range (|x·x_max| < 1), flat at the pair's
            // saturation beyond it.
            let mut prev = f64::NEG_INFINITY;
            for i in -30..=30 {
                let x = f64::from(i) * 0.1;
                let y = p.fm_gain(x);
                if (x * p.x_max).abs() < 1.0 {
                    assert!(y > prev, "seed {seed} x {x}");
                } else {
                    assert!(y >= prev, "seed {seed} x {x}");
                }
                prev = y;
            }
            let cap = DEPTH_LAW * (1.0 + p.mirror_k) / p.x_max;
            assert!(p.fm_gain(10.0) <= cap && p.fm_gain(10.0) > 0.99 * cap);
            assert!(p.fm_gain(-10.0) >= -cap && p.fm_gain(-10.0) < -0.99 * cap);
            let lut = FmGainLut::new(&p);
            for i in -200..=200 {
                let x = f64::from(i) * 0.008;
                let err = (lut.eval(&p, x) - p.fm_gain(x)).abs();
                assert!(err < 1e-10, "seed {seed} x {x}: lut err {err}");
            }
        }
    }

    #[test]
    fn modulator_sources() {
        assert_eq!(Modulator::default(), Modulator::Samples(Signal::Const(0.0)));
        assert!(!Modulator::Samples(Signal::Const(1.0)).uses_other_voice());
        assert!(Modulator::OtherVoice.uses_other_voice());
        assert!(
            Modulator::Mix {
                samples: Signal::Const(0.0),
                other: Signal::Const(1.0)
            }
            .uses_other_voice()
        );
        let inputs = TzfmInputs::default();
        assert_eq!(inputs.depth, Signal::Const(0.0));
        assert!(inputs.f0.is_none() && inputs.sync.is_empty());
    }

    #[test]
    fn a_new_add_on_is_disengaged() {
        let cfg = TzfmConfig {
            core: TzCore::Ideal,
            params: TzfmParams::ideal(),
            thru_zero: true,
        };
        let t = Tzfm::new(cfg);
        assert_eq!(*t.config(), cfg);
        assert!(!t.engaged());
        assert_eq!(t.v_eq(), 0.0);
        assert!(t.measured_period().is_nan());
        assert_eq!(TzfmConfig::default().core, TzCore::Circuit);
        assert!(TzfmConfig::default().thru_zero);
        assert_eq!(TzCore::default(), TzCore::Circuit);
    }

    #[test]
    fn non_thru_zero_mode_clamps_frequency_at_zero() {
        let drive = Drive {
            i0: 2.5e-6,
            i_os: 0.0,
            v_a: 100.0,
            c_t: 1e-9,
            v_ref: 2.5,
            resetting: false,
            v_pw: Threshold::constant(2.5),
        };
        let mut d = Draw::new(Rng::stream(0, "t"), Tolerances::nominal());
        let shaper = Shaper::new(&crate::dco::ConverterParams::draw(&mut d, 12.0));
        let h = 1.0 / 384_000.0;
        let f0 = Some(500.0);
        // x = -1.0 gives 1 + 4*(-1) = -3: thru-zero reverses v_eq downward; non-TZ holds at 0 Hz.
        let mut tz = Tzfm::new(TzfmConfig {
            core: TzCore::Ideal,
            params: TzfmParams::ideal(),
            thru_zero: true,
        });
        let mut lin = Tzfm::new(TzfmConfig {
            core: TzCore::Ideal,
            params: TzfmParams::ideal(),
            thru_zero: false,
        });
        let _ = tz.step(0.0, h, &drive, &shaper, &[], &[], 1.0, -1.0, 0.0, f0);
        let _ = lin.step(0.0, h, &drive, &shaper, &[], &[], 1.0, -1.0, 0.0, f0);
        let tz_start = tz.v_eq();
        let lin_start = lin.v_eq();
        for k in 1..20u32 {
            let t = f64::from(k) * h;
            let _ = tz.step(t, h, &drive, &shaper, &[], &[], 1.0, -1.0, 0.0, f0);
            let _ = lin.step(t, h, &drive, &shaper, &[], &[], 1.0, -1.0, 0.0, f0);
        }
        assert!(tz.v_eq() < tz_start - 0.1, "thru-zero should run backwards");
        // Non-thru-zero bends smoothly to the ~5% diode-clamp floor (`unipolar_scale(-3.0)`)
        // instead of reversing or hard-stalling at 0 Hz (which would deadlock mutual cross-FM).
        assert_eq!(unipolar_scale(1.0), 1.0);
        let delta = lin.v_eq() - lin_start;
        let expected = unipolar_scale(-3.0) * 500.0 * 19.0 * h * 5.0;
        assert!(
            delta > 0.0 && (delta - expected).abs() < 1e-4,
            "non-thru-zero should crawl forward at the unipolar floor: delta={delta}, expected={expected}"
        );
    }

    #[test]
    fn zero_f0_while_engaged_keeps_last_period_and_stays_finite() {
        let drive = Drive {
            i0: 2.5e-6,
            i_os: 0.0,
            v_a: 60.0,
            c_t: 1e-9,
            v_ref: 1.0,
            resetting: false,
            v_pw: Threshold::constant(2.5),
        };
        let mut d = Draw::new(Rng::stream(0, "t"), Tolerances::typical());
        let shaper = Shaper::new(&crate::dco::ConverterParams::draw(&mut d, 12.0));
        let h = 1.0 / 384_000.0;
        let mut tz = Tzfm::new(TzfmConfig {
            core: TzCore::Circuit,
            params: TzfmParams::draw(1, Tolerances::typical()),
            thru_zero: true,
        });
        let m0 = tz.step(
            0.0,
            h,
            &drive,
            &shaper,
            &[],
            &[],
            1.0,
            0.5,
            0.0,
            Some(500.0),
        );
        assert!(m0.is_some() && tz.engaged());
        // Idle frame arrives with depth=0 and f0=0 while waiting for the hand-back edge.
        let m1 = tz.step(h, h, &drive, &shaper, &[], &[], 0.0, 0.0, 0.0, Some(0.0));
        assert!(
            m1.is_some(),
            "should remain engaged until rising timer edge"
        );
        assert!(
            tz.v_eq().is_finite() && m1.unwrap().slope[0].is_finite(),
            "zero f0 must not poison Tzfm with NaN"
        );
    }

    /// The pulse of a core against a pulse-width level sweeping a 757 Hz sine, each
    /// sample split into `split` steps (the level linear over each, or held at the
    /// sample's midpoint with `hold`), with a hard sync every 37 samples, at the FM input
    /// `x0 + x1·sin(2π·2.9 kHz·t)` (sampled at the sample ends, linear in between as
    /// the core's rate is): per-sample pulse moments about the sample start.
    fn pwm_run(
        core: TzCore,
        params: TzfmParams,
        fm: impl Fn(f64) -> f64,
        samples: u32,
        split: usize,
        hold: bool,
    ) -> Vec<[f64; 2]> {
        let mut d = Draw::new(Rng::stream(0, "t"), Tolerances::nominal());
        let shaper = Shaper::new(&crate::dco::ConverterParams::draw(&mut d, 12.0));
        let h = 1.0 / 96_000.0;
        let mut tz = Tzfm::new(TzfmConfig {
            core,
            params,
            thru_zero: true,
        });
        // V_pk = I·T/C = 0.37 V at 6.75 kHz; the level sweeps 10–90 % of it at 757 Hz.
        let pw = |t: f64| 0.37 * 0.4f64.mul_add((std::f64::consts::TAU * 757.0 * t).sin(), 0.5);
        let mut out = Vec::new();
        for k in 0..samples {
            let (p0, p1) = (pw(f64::from(k) * h), pw(f64::from(k + 1) * h));
            let sync = (k % 37 == 5).then_some(0.4 * h);
            let hs = h / split as f64;
            let mut acc = [0.0; 2];
            for j in 0..split {
                let t_s = j as f64 * hs;
                let lvl = |t: f64| (p1 - p0).mul_add(t / h, p0);
                let v_pw = if hold {
                    Threshold::constant(lvl(0.5 * h))
                } else {
                    Threshold::ramp(lvl(t_s), lvl(t_s + hs), hs)
                };
                let drive = Drive {
                    i0: 2.5e-6,
                    i_os: 0.0,
                    v_a: 60.0,
                    c_t: 1e-9,
                    v_ref: 0.3,
                    resetting: false,
                    v_pw,
                };
                let syncs: Vec<f64> = sync
                    .filter(|&ts| ts >= t_s && ts < t_s + hs)
                    .map(|ts| ts - t_s)
                    .into_iter()
                    .collect();
                let t0 = f64::from(k) * h + t_s;
                let m = tz
                    .step(
                        t0,
                        hs,
                        &drive,
                        &shaper,
                        &[],
                        &syncs,
                        1.0,
                        fm(t0 + hs),
                        0.0,
                        Some(6750.0),
                    )
                    .expect("engaged");
                acc[0] += m.pulse[0];
                acc[1] += t_s.mul_add(m.pulse[0], m.pulse[1]);
            }
            out.push(acc);
        }
        out
    }

    /// The core's pulse edge meets the moving level exactly (splitting the sample
    /// changes nothing), forwards, backwards and through zero (where the level can be
    /// met twice in a piece), for the phase and circuit cores. The core follows its FM
    /// input inside a sample as the cubic through its last four values, so a moving
    /// input is a cubic in time here: the same curve at any step, the turns included.
    #[test]
    fn moving_pulse_width_level_is_met_exactly() {
        let h = 1.0 / 96_000.0;
        let early = TzfmParams {
            early: true,
            ..TzfmParams::ideal()
        };
        // Rate 1 + 4x: forwards, backwards, and cubics through x = −1/4 (rate zero) at
        // three times each, so the frequency turns round inside samples.
        let cubic = |a: f64, b: f64, c: f64, g: f64| {
            move |t: f64| {
                let s = t / (600.0 * h);
                (g * (s - a) * (s - b)).mul_add(s - c, -0.25)
            }
        };
        let inputs: [(&dyn Fn(f64) -> f64, u32); 5] = [
            (&|_| 0.6, 20_000),
            (&|_| -0.7, 20_000),
            (&cubic(0.2, 0.5, 0.8, 6.0), 600),
            (&cubic(0.15, 0.45, 0.9, -5.0), 600),
            (&cubic(0.3, 0.55, 0.7, 12.0), 600),
        ];
        for (core, params) in [
            (TzCore::Ideal, TzfmParams::ideal()),
            (TzCore::Circuit, TzfmParams::ideal()),
            (TzCore::Circuit, early),
        ] {
            for (x, n) in inputs {
                let one = pwm_run(core, params, x, n, 1, false);
                let fine = pwm_run(core, params, x, n, 16, false);
                let held = pwm_run(core, params, x, n, 1, true);
                // From the first sync on (engaging takes the rate of its first step).
                let err = |a: &[[f64; 2]], b: &[[f64; 2]]| {
                    a.iter()
                        .zip(b)
                        .skip(6)
                        .map(|(p, q)| ((p[0] - q[0]).abs() / h).max((p[1] - q[1]).abs() / (h * h)))
                        .fold(0.0f64, f64::max)
                };
                let (e_split, e_held) = (err(&one, &fine), err(&held, &fine));
                println!(
                    "{core:?} early {} n {n}: split {e_split:.2e} held {e_held:.2e}",
                    params.early
                );
                assert!(e_split < 1e-9, "{e_split}");
                assert!(e_held > 1e-2, "{e_held}");
            }
        }
    }
}
