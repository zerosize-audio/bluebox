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
//! * Hard sync (`TzfmInputs::sync`) resets the phase to 0 (mod 1). With negative
//!   frequency the waveform restarts from the top of its span (φ = 1) and runs down;
//!   with positive frequency it restarts from 0. Both are the waveform's period
//!   boundary approached from the side the phase is moving.
//! * Range switching changes the mirror current `I₀`; the threshold and the core current
//!   both follow it, so the pitch is unchanged and only the span changes with `WS_A`.
//!
//! # Engagement
//!
//! The add-on drives the shaper in every sample with non-zero depth once `f₀` is known,
//! from the phase the converter's ramp had (phase-continuous); with depth 0 the timer
//! resets the ramp again. The rising timer edges keep measuring the period either way.
//!
//! # Numerics
//!
//! The core is integrated by the CB-SPMP engine ([`crate::osc`]): the modulator is
//! presented once per sample (`x[i]`, the value at the sample's end; no look-ahead), and
//! within a sample it is the causal cubic through `x` at the ends of the last four
//! samples. The rate law ([`Tzfm::rate_scale`]: `1 + k·x`, the OTA's curve for the
//! circuit, bent to the diode clamp's floor without thru-zero) is applied along that
//! curve by CB-SPMP's `PhaseClock` (7-point Gauss collocation, exact for a polynomial
//! law of degree ≤ 6, so exact for the ideal core), or, when the law reads an
//! oscillator's output (self modulation, the other voice), by the Gauss–Legendre
//! collocation of the pair's network. Every event (wraps, sync, zero frequency, the
//! shaper's corners and the pulse comparator's crossings against its moving level) is
//! located on the phase polynomial and the waveform's moments are exact.
//!
//! ASSUMPTION (as modelled here): the circuit core's window-comparator offsets are not
//! modelled (the reconstructed ramp is `2V_hi·φ` exactly), and its Early-effect
//! curvature is that of the chip's ramp over the period.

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

const FM_LUT_N: usize = 512;
const FM_LUT_MAX_U: f64 = 0.90;
const FM_LUT_STEP: f64 = (2.0 * FM_LUT_MAX_U) / FM_LUT_N as f64;
const FM_LUT_INV_STEP: f64 = FM_LUT_N as f64 / (2.0 * FM_LUT_MAX_U);

/// Precomputed cubic-Hermite lookup table for [`TzfmParams::fm_gain`] over
/// `u = x_max * x ∈ [-FM_LUT_MAX_U, FM_LUT_MAX_U]`, eliminating `libm::atanh`/`tanh` calls
/// on the TZFM hot path while preserving `< 1e-11` accuracy.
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
    /// Measured timer period, s.
    period: f64,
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
            period: f64::NAN,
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

    /// Whether the core drove the shaper on the last sample (rather than the timer's
    /// ramp).
    #[must_use]
    pub const fn engaged(&self) -> bool {
        self.engaged
    }

    /// Measured timer period (NaN until two rising edges were seen), s.
    #[must_use]
    pub const fn measured_period(&self) -> f64 {
        self.period
    }

    /// Records the last sample's engagement and the measured period.
    pub(crate) const fn set_state(&mut self, engaged: bool, period: f64) {
        self.engaged = engaged;
        self.period = period;
    }

    /// Whether the core's ramp has the mirror's Early curvature.
    pub(crate) fn early(&self) -> bool {
        self.cfg.core == TzCore::Circuit && self.cfg.params.early
    }

    /// The core's cycle at `x = 0` over the timer's period (`C_Z/C_R`).
    pub(crate) fn c_ratio(&self) -> f64 {
        if self.cfg.core == TzCore::Circuit {
            self.cfg.params.c_ratio
        } else {
            1.0
        }
    }

    /// The rate's scale, `a/a(0)`, for the FM input `x` (`depth·m`) and the self
    /// modulation's phase rate (cycles per period of `period`): `1 + k·x` for the phase
    /// core, the OTA's curve for the circuit; bent to the diode clamp's floor without
    /// thru-zero. The one law every path uses.
    #[inline]
    #[must_use]
    pub fn rate_scale(&self, x: f64, self_phase_rate: f64, period: f64) -> f64 {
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
}

#[cfg(test)]
// Exact comparisons check values that are copied, not computed.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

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
        assert!(t.measured_period().is_nan());
        assert_eq!(TzfmConfig::default().core, TzCore::Circuit);
        assert!(TzfmConfig::default().thru_zero);
        assert_eq!(TzCore::default(), TzCore::Circuit);
    }

    #[test]
    fn non_thru_zero_mode_bends_at_the_clamp_floor() {
        let mut t = Tzfm::new(TzfmConfig {
            core: TzCore::Ideal,
            params: TzfmParams::ideal(),
            thru_zero: true,
        });
        assert_eq!(t.rate_scale(-0.5, 0.0, 1.0), -1.0);
        t.set_thru_zero(false);
        let s = t.rate_scale(-0.5, 0.0, 1.0);
        assert!(s > 0.0 && s < 0.06, "{s}");
        assert_eq!(t.rate_scale(0.1, 0.0, 1.0), 1.4);
    }
}
