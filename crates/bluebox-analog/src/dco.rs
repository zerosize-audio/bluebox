//! Waveform converter (the "DCO"): the chip's linear V/I converter charging the external
//! timing capacitor, the external 2N3904 that discharges it on every timer pulse, the
//! waveshaper and the pulse-width comparator.
//!
//! Topology (Curtis CEM3396 / Alfa AS3397 data sheets): an op-amp forces the wave-shape
//! CV across the conversion resistance on the RT pin; a PNP mirror copies that current
//! into the CT pin. The instrument's RT pin has 100 k to ground and a second 22 k path
//! switched in by an inverted-mode 2N3904 (range switch); CT has 10 nF to ground and the
//! collector of the reset 2N3904, whose base is driven from a DSP timer pin through
//! 8.2 k.
//!
//! Numerics:
//! * Between reset pulses the CT node obeys `dQ/dt = I₀(1 + v/V_A) + I_os` with the
//!   collector-node charge `Q = C·v − q_bc(−v)` (mirror output conductance, the reset
//!   transistor's collector junction), integrated in closed form: the charge balance is
//!   exact and the voltage follows from it by one Newton step. Events (timer and range
//!   edges) are applied at their exact sub-sample time.
//! * A reset runs from the rising timer edge to a fixed hand-off `T_HOLD` = 2 µs after
//!   the falling edge (the transistor has let go about 1.2 µs after it), where the
//!   state passes to the free run at equal collector-node charge. In between the
//!   collector and base nodes follow the full Gummel–Poon equations, so the finite
//!   discharge current (β·I_B, high-injection droop), the saturation voltage and the
//!   storage time after the pulse are all physical. The reset is taken from tables of
//!   converged Radau IIA integrations ([`crate::reset_table`]): a smooth function of the
//!   capacitor voltage at the rising edge, the charging current and the pulse width,
//!   with a first-order correction for current changes during the reset. Resets outside
//!   the tables' domain (off-grid pulse widths, range edges, large current steps before
//!   the transistor lets go, a pulse-width threshold in the slow part of the waveform)
//!   are integrated directly with the same Radau IIA solver at 1e-13 V per step.
//! * The pulse comparator's threshold moves linearly over each sample (`Threshold`:
//!   the pulse-width pin sits behind an RC network, so it is continuous), and every
//!   pulse edge — free run, reset (tables, direct integration, the fast analytic
//!   discharge) and the thru-zero core — is the root of the trajectory against that
//!   moving level, not against a level held over the sample.
//! * The waveform leaves this block as exact per-sample moments (∫w dt, ∫t·w dt and
//!   ∫t²·w dt) rather than point samples: split at every breakpoint, shaper corner and
//!   event, linear pieces of the shaper integrated exactly, the rounded corners by
//!   Gauss–Legendre. The voice turns the moments into a quadratic B-spline average over
//!   three samples, which band-limits the reset discontinuity with a sinc³ response.

use bluebox_math::Det as _;
use std::sync::Arc;

use crate::bjt::{BjtModel, Q2N3904};
use crate::physics::{ELEMENTARY_CHARGE, exprel, softplus};
use crate::precision::Precision;
use crate::reset::{self, OracleTolerance, ResetNetwork, State, Step};
use crate::reset_table::{Plan, T_HOLD, T_KERNEL, UnitTables, W_QUANTUM};
use crate::tolerance::Draw;

/// Softness of the V/I converter's one-quadrant cut-off, V.
const VI_SOFT: f64 = 1e-3;

/// Drawn parameters of one waveform converter and its external parts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConverterParams {
    /// Timing capacitor (0.01 µF 5 %), F.
    pub ct: f64,
    /// Stray capacitance on CT (pin, mirror output, trace), F.
    pub c_stray: f64,
    /// RT resistor to ground (100 k 1 %), Ω.
    pub rt: f64,
    /// Switched RT resistor (22 k 1 %), Ω.
    pub rt_switched: f64,
    /// Reset transistor.
    pub q_reset: BjtModel,
    /// Reset transistor base resistor (8.2 k), Ω.
    pub r_base_reset: f64,
    /// High level of the timer pin (ADSP-2191 V_OH at light load), V.
    pub v_timer_high: f64,
    /// Range-switch transistor.
    pub q_range: BjtModel,
    /// Range-switch base resistor (8.2 k), Ω.
    pub r_base_range: f64,
    /// High level of the range-switch drive (74AHCT08 at 5 V), V.
    pub v_range_high: f64,
    /// V/I converter input offset (±3 mV typ, ±7 max), V.
    pub vi_offset: f64,
    /// CT current with RT open (±1 nA typ, ±3 max), A.
    pub i_offset: f64,
    /// Mirror ratio (CT current over RT current; ±3 % typ, ±15 % max).
    pub mirror_gain: f64,
    /// Early voltage of the mirror output, V.
    pub mirror_va: f64,
    /// Upper compliance of the CT current source, V.
    pub v_compliance: f64,
    /// Waveshaper maximum point (5/24 Vcc: 2.4/2.5/2.6 V), V.
    pub v_peak: f64,
    /// Waveshaper return-to-minimum point (5/12 Vcc: 4.8/5.0/5.2 V), V.
    pub v_zero: f64,
    /// Waveshaper corner rounding, V.
    pub corner: f64,
    /// Pulse comparator offset (±12 mV max), V.
    pub pw_offset: f64,
}

impl ConverterParams {
    /// Draws a converter for chip supply `vcc`.
    #[must_use]
    pub fn draw(d: &mut Draw, vcc: f64) -> Self {
        Self {
            ct: d.passive(0.01e-6, 0.05),
            c_stray: d.passive(8e-12, 0.3),
            rt: d.passive(100e3, 0.01),
            rt_switched: d.passive(22.0e3, 0.01),
            q_reset: Q2N3904.draw(d),
            r_base_reset: d.passive(8.2e3, 0.05),
            v_timer_high: d.supply(3.25, 0.02),
            q_range: Q2N3904.draw(d),
            r_base_range: d.passive(8.2e3, 0.05),
            v_range_high: d.supply(4.9, 0.02),
            vi_offset: d.signed_typ(3e-3, 7e-3),
            i_offset: d.signed_typ(1e-9, 3e-9),
            mirror_gain: d.relative(1.0, 0.03, Some(0.15)),
            // ASSUMPTION: lateral-PNP mirror output, V_A ≈ 60 V (bends the ramp by
            // ≈ 4 % at 2.5 V; inside the data sheet's ±0.3 % linearity only after the
            // trimming the data sheet recommends, which acts on Vp not on curvature).
            mirror_va: d.relative(60.0, 0.2, None),
            v_compliance: vcc - 1.0,
            v_peak: d.relative(5.0 / 24.0 * vcc, 0.016, Some(0.04)),
            v_zero: d.relative(5.0 / 12.0 * vcc, 0.016, Some(0.04)),
            // ASSUMPTION: corners rounded over ≈ 15 mV (bipolar folding stages run a few
            // Vt; referred to the 2.5 V input scale through the shaper's attenuation).
            corner: 0.015,
            pw_offset: d.signed_typ(4e-3, 12e-3),
        }
    }

    /// Normalised waveshaper transfer (0 = minimum, 1 = maximum) at CT voltage `v`.
    #[must_use]
    pub fn shaper(&self, v: f64) -> f64 {
        Shaper::new(self).eval(v)
    }
}

/// The waveshaper with its per-unit constants evaluated once (bit-identical to
/// [`ConverterParams::shaper`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shaper {
    v_peak: f64,
    v_zero: f64,
    /// Corner half-width in units of `v_peak`.
    e: f64,
    /// `v_zero − v_peak`.
    fall_span: f64,
    inv_v_peak: f64,
    inv_fall_span: f64,
    inv_4e: f64,
    cached_edges: [f64; 6],
}

impl Shaper {
    pub(crate) fn new(p: &ConverterParams) -> Self {
        let vp = p.v_peak;
        let vz = p.v_zero;
        let fs = vz - vp;
        let e = p.corner / vp;
        let k = 1.0 / vp + 1.0 / fs;
        let cached_edges = [
            -e * vp,
            e * vp,
            (vz / fs - e) / k,
            (vz / fs + e) / k,
            e.mul_add(-fs, vz),
            e.mul_add(fs, vz),
        ];
        Self {
            v_peak: vp,
            v_zero: vz,
            e,
            fall_span: fs,
            inv_v_peak: 1.0 / vp,
            inv_fall_span: 1.0 / fs,
            inv_4e: 1.0 / (4.0 * e),
            cached_edges,
        }
    }

    #[inline]
    pub(crate) fn eval(&self, v: f64) -> f64 {
        let rise = v / self.v_peak;
        let fall = (self.v_zero - v) / self.fall_span;
        let tri = rise - soft_ramp(rise - fall, self.e);
        soft_ramp(tri, self.e)
    }

    #[inline]
    pub(crate) fn eval_fast(&self, v: f64) -> f64 {
        let rise = v * self.inv_v_peak;
        let fall = (self.v_zero - v) * self.inv_fall_span;
        let d = rise - fall;
        let sr1 = if d >= self.e {
            d
        } else if d <= -self.e {
            0.0
        } else {
            let t = d + self.e;
            t * t * self.inv_4e
        };
        let tri = rise - sr1;
        if tri >= self.e {
            tri
        } else if tri <= -self.e {
            0.0
        } else {
            let t = tri + self.e;
            t * t * self.inv_4e
        }
    }

    /// Edges of the three rounded corners (minimum, maximum, return to minimum), in
    /// ascending order, V. Between them the transfer is linear in `v`.
    #[inline]
    pub(crate) const fn edges(&self) -> [f64; 6] {
        self.cached_edges
    }

    /// The transfer `a + b·v` in region `r` (the number of [`Shaper::edges`] below
    /// `v`), or `None` inside a corner.
    pub(crate) fn linear(&self, r: usize) -> Option<(f64, f64)> {
        match r {
            0 | 6 => Some((0.0, 0.0)),
            2 => Some((0.0, 1.0 / self.v_peak)),
            4 => Some((self.v_zero / self.fall_span, -1.0 / self.fall_span)),
            _ => None,
        }
    }

    /// The region of `v` (see [`Shaper::linear`]).
    pub(crate) fn region(&self, v: f64) -> usize {
        self.edges().iter().filter(|&&e| e < v).count()
    }
}

/// `max(x, 0)` with a C¹ quadratic corner of half-width `e` (exact outside ±e).
fn soft_ramp(x: f64, e: f64) -> f64 {
    if x >= e {
        x
    } else if x <= -e {
        0.0
    } else {
        (x + e) * (x + e) / (4.0 * e)
    }
}

/// An edge on one of the converter's logic inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConverterEvent {
    /// Timer pin (reset transistor base drive) goes high/low.
    Timer(bool),
    /// Range-switch drive goes high (short RT branch in) / low.
    Range(bool),
}

/// Per-sample moments of the converter outputs, relative to the sample start.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Moments {
    /// ∫ s dt, ∫ (t − t₀) s dt, ∫ (t − t₀)² s dt and ∫ (t − t₀)³ s dt of the normalised
    /// sloped waveform.
    pub slope: [f64; 4],
    /// Same for the pulse (0/1).
    pub pulse: [f64; 4],
}

impl Moments {
    fn add_const(&mut self, level_s: f64, level_p: f64, a: f64, b: f64) {
        let (dt, dm, dq, d4) = (
            b - a,
            0.5 * (b * b - a * a),
            cube_span(a, b),
            quartic_span(a, b),
        );
        self.slope[0] += level_s * dt;
        self.slope[1] += level_s * dm;
        self.slope[2] += level_s * dq;
        self.slope[3] += level_s * d4;
        self.pulse[0] += level_p * dt;
        self.pulse[1] += level_p * dm;
        self.pulse[2] += level_p * dq;
        self.pulse[3] += level_p * d4;
    }

    /// Adds the pulse of a constant voltage `v` against `thr` on `[a, b]`.
    fn add_flat_pulse(&mut self, thr: &Threshold, v: f64, a: f64, b: f64) {
        if let Some((pa, pb)) = thr.below(v, a, b) {
            self.add_pulse(pa, pb);
        }
    }

    /// Adds a pulse that is high on `[a, b]`.
    pub(crate) fn add_pulse(&mut self, a: f64, b: f64) {
        self.pulse[0] += b - a;
        self.pulse[1] += 0.5 * (b * b - a * a);
        self.pulse[2] += cube_span(a, b);
        self.pulse[3] += quartic_span(a, b);
    }
}

/// The pulse comparator's threshold over one step: `c + s·t` with `t` from the step
/// start, V.
///
/// The pulse-width pin sits behind the board's 47 k / 2200 pF network, so its voltage is
/// continuous and the comparator's edge falls where the ramp meets the *moving* level.
/// The voice hands it over linear in each sample (as the thru-zero core's rate is),
/// between the pin's values at the sample's ends, which it extrapolates from the pin's
/// per-sample averages. Every place that places a pulse edge solves
/// `v(t) = c + s·t` on its own exact trajectory with one solver ([`Threshold::meet`]),
/// whatever the level does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Threshold {
    /// Level at the step start, V.
    pub c: f64,
    /// Slope, V/s.
    pub s: f64,
}

impl Threshold {
    /// A level that holds over the step.
    pub(crate) const fn constant(v: f64) -> Self {
        Self { c: v, s: 0.0 }
    }

    /// From `v0` at the step start to `v1` at its end `h` later.
    pub(crate) fn ramp(v0: f64, v1: f64, h: f64) -> Self {
        Self {
            c: v0,
            s: (v1 - v0) / h,
        }
    }

    /// The level at `t`.
    #[inline]
    pub(crate) fn at(&self, t: f64) -> f64 {
        self.s.mul_add(t, self.c)
    }

    /// The same level with the time origin moved to `t0`.
    #[inline]
    pub(crate) fn shifted(self, t0: f64) -> Self {
        Self {
            c: self.at(t0),
            s: self.s,
        }
    }

    /// Where a constant voltage `v` is below the level within `[a, b]` (the pulse is
    /// high), if anywhere.
    #[inline]
    pub(crate) fn below(&self, v: f64, a: f64, b: f64) -> Option<(f64, f64)> {
        let (la, lb) = (self.at(a), self.at(b));
        match (v < la, v < lb) {
            (true, true) => Some((a, b)),
            (false, false) => None,
            (hi_a, _) => {
                let tc = (b - a).mul_add((la - v) / (la - lb), a).clamp(a, b);
                if hi_a { Some((a, tc)) } else { Some((tc, b)) }
            }
        }
    }

    /// Whether a trajectory that is `ga = v(a) − level(a)` and `gb = v(b) − level(b)` away
    /// from the level at the ends of a piece crosses it inside.
    #[inline]
    pub(crate) fn crosses(ga: f64, gb: f64) -> bool {
        (ga < 0.0 && gb > 0.0) || (ga > 0.0 && gb < 0.0)
    }

    /// Every time in `[a, b]` at which a smooth monotone trajectory meets the level, in
    /// order (see [`Threshold::meet`]; `va`, `vb` are its voltages at the ends), with the
    /// number found. The trajectory's slope is monotone over the piece, so `v − level`
    /// has at most one extremum, where the slope equals the level's: a level moving
    /// with the ramp can be met twice (around a thru-zero turn, say), once on each side
    /// of it. A constant level meets a monotone trajectory at most once.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn crossings(
        &self,
        a: f64,
        b: f64,
        va: f64,
        vb: f64,
        t_of: impl Fn(f64) -> f64,
        v_at: impl Fn(f64) -> f64,
        dv_at: impl Fn(f64) -> f64,
    ) -> ([f64; 2], usize) {
        let (ga, gb) = (va - self.at(a), vb - self.at(b));
        let mut out = ([0.0; 2], 0);
        let (da, db) = (dv_at(a) - self.s, dv_at(b) - self.s);
        if Self::crosses(da, db) {
            // The extremum of `v − level`, by bisection on the slopes.
            let (mut lo, mut hi) = (a, b);
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    break;
                }
                if ((dv_at(mid) - self.s) < 0.0) == (da < 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let te = 0.5 * (lo + hi);
            let ge = v_at(te) - self.at(te);
            for (x, y, gx, gy) in [(a, te, ga, ge), (te, b, ge, gb)] {
                if Self::crosses(gx, gy) {
                    out.0[out.1] = self.meet(x, y, gx, gy, &t_of, &v_at, &dv_at).clamp(x, y);
                    out.1 += 1;
                }
            }
            return out;
        }
        if Self::crosses(ga, gb) {
            out.0[0] = self.meet(a, b, ga, gb, t_of, v_at, dv_at);
            out.1 = 1;
        }
        out
    }

    /// The time in `[a, b]` at which a smooth monotone trajectory `v_at` (slope `dv_at`,
    /// exact inverse `t_of` for a fixed level) meets the level, given its offsets `ga`,
    /// `gb` from the level at the ends ([`Threshold::crosses`]): the root of
    /// `v(t) − c − s·t`, by Newton kept inside the bracket, from the trajectory's exact
    /// inverse at the level the secant points to. One solver for every level: one that
    /// holds is met by its first guess, to rounding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn meet(
        &self,
        a: f64,
        b: f64,
        ga: f64,
        gb: f64,
        t_of: impl Fn(f64) -> f64,
        v_at: impl Fn(f64) -> f64,
        dv_at: impl Fn(f64) -> f64,
    ) -> f64 {
        let below_a = ga < 0.0;
        let (mut lo, mut hi) = (a, b);
        // First guess: the trajectory's exact inverse at the level where the secant
        // meets it (for a level that holds, that is already the root).
        let t_sec = (b - a).mul_add(ga / (ga - gb), a).clamp(a, b);
        let t_inv = t_of(self.at(t_sec));
        let mut t = if t_inv >= a && t_inv <= b {
            t_inv
        } else {
            t_sec
        };
        for _ in 0..48 {
            let (v, l) = (v_at(t), self.at(t));
            let g = v - l;
            // Met to rounding: `t` is the root.
            if g.abs() <= 8.0 * f64::EPSILON * (v.abs() + l.abs()) {
                return t;
            }
            if (g < 0.0) == below_a {
                lo = t;
            } else {
                hi = t;
            }
            let tn = t - g / (dv_at(t) - self.s);
            let tn = if tn.is_finite() && tn > lo && tn < hi {
                tn
            } else {
                0.5 * (lo + hi)
            };
            let done = (tn - t).abs() <= 4.0 * f64::EPSILON * t.abs().max(b - a);
            t = tn;
            if done || hi - lo <= 4.0 * f64::EPSILON * hi.abs() {
                break;
            }
        }
        t
    }
}

/// `(b³ − a³)/3 = ∫ₐᵇ t² dt`.
#[inline]
pub(crate) fn cube_span(a: f64, b: f64) -> f64 {
    (b - a) * b.mul_add(b, a.mul_add(a, a * b)) / 3.0
}

/// `(b⁴ − a⁴)/4 = ∫ₐᵇ t³ dt`.
#[inline]
pub(crate) fn quartic_span(a: f64, b: f64) -> f64 {
    0.25 * (b - a) * (b + a) * b.mul_add(b, a * a)
}

/// How the converter integrates a reset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResetSolver {
    /// The tabulated reset map of [`crate::reset_table`] (the default); resets outside
    /// its domain are integrated directly at [`ResetSolver::FALLBACK`].
    Tabulated,
    /// Direct Radau IIA integration of the reset network at the given per-step
    /// tolerances: the reference the tables are built from and checked against.
    Direct(OracleTolerance),
}

impl ResetSolver {
    /// Tolerances of the direct integration when the tables cannot be used.
    pub const FALLBACK: OracleTolerance = OracleTolerance {
        v: 1e-13,
        vb: 1e-10,
    };
}

/// Typical 2N3904 saturation voltage and storage-time hold used by [`ResetMode::FastAnalytic`].
const FAST_V_SAT: f64 = 0.04;
const FAST_SLEW_V_PER_S: f64 = 15e6;
const FAST_T_HOLD: f64 = 0.75e-6;

/// Charging-current changes remembered within one reset.
const MAX_STEPS_I: usize = 8;
/// Largest relative change of the charging current the tables accept before the
/// transistor lets go; a larger step is integrated directly.
const MAX_EARLY_DRIFT: f64 = 1e-3;

/// One reset in progress: from the rising timer edge until the hand-off to the
/// free-run model [`T_HOLD`] after the falling edge.
#[derive(Debug, Clone)]
struct ResetRun {
    /// Rising edge, relative to the start of the current sample, s.
    t_rise: f64,
    /// Falling edge, relative to the start of the current sample, once seen, s.
    t_fall: Option<f64>,
    /// Capacitor voltage at the rising edge, V.
    v0: f64,
    /// Charging current from each time (relative to the rising edge) on.
    i_steps: [(f64, f64); MAX_STEPS_I],
    n_i: usize,
    mode: ResetMode,
}

#[derive(Debug, Clone)]
enum ResetMode {
    /// From the tables.
    Table(Box<Plan>),
    /// Closed-form piecewise-linear discharge for [`Precision::Fast`]: never runs
    /// Radau IIA or builds tables on live audio threads.
    FastAnalytic { v0: f64, v_sat: f64, t_dis: f64 },
    /// Integrated directly.
    Direct {
        x: State,
        dt: f64,
        tol: OracleTolerance,
    },
}

/// Precomputed cubic Hermite lookup table for [`ResetNetwork::collector_charge`] over
/// `[-1.0, 12.0] V` (256 intervals, relative error `< 1e-12`, zero `pow` calls in
/// [`Precision::Fast`]). Stores `[q0, m0, b, a]` per interval.
#[derive(Debug, Clone)]
struct CollectorChargeTable {
    polys: Box<[[f64; 4]; Self::N]>,
}

impl CollectorChargeTable {
    const N: usize = 256;
    const V_MIN: f64 = -1.0;
    const V_MAX: f64 = 12.0;
    const H: f64 = (Self::V_MAX - Self::V_MIN) / 256.0;
    const INV_H: f64 = 256.0 / (Self::V_MAX - Self::V_MIN);

    fn new(net: &ResetNetwork) -> Self {
        let mut pts = [(0.0, 0.0); Self::N + 1];
        for (i, slot) in pts.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let v = (i as f64).mul_add(Self::H, Self::V_MIN);
            *slot = net.collector_charge(v);
        }
        let mut polys = Box::new([[0.0; 4]; Self::N]);
        for i in 0..Self::N {
            let (q0, c0) = pts[i];
            let (q1, c1) = pts[i + 1];
            let m0 = c0 * Self::H;
            let m1 = c1 * Self::H;
            let dq = q1 - q0;
            let a = m0 + m1 - 2.0 * dq;
            let b = 3.0 * dq - 2.0 * m0 - m1;
            polys[i] = [q0, m0, b, a];
        }
        Self { polys }
    }

    #[inline]
    fn eval(&self, net: &ResetNetwork, v: f64) -> (f64, f64) {
        let t = (v - Self::V_MIN) * Self::INV_H;
        if !(0.0..256.0).contains(&t) {
            return net.collector_charge(v);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i = t as usize;
        #[allow(clippy::cast_precision_loss)]
        let u = t - i as f64;
        let [q0, m0, b, a] = self.polys[i];
        let q = a.mul_add(u, b).mul_add(u, m0).mul_add(u, q0);
        let c = (3.0 * a).mul_add(u, 2.0 * b).mul_add(u, m0) * Self::INV_H;
        (q, c)
    }
}

/// One waveform converter with its timing network.
#[derive(Debug, Clone)]
pub struct WaveConverter {
    p: ConverterParams,
    shaper: Shaper,
    /// The reset network at the present temperature.
    net: ResetNetwork,
    qc_table: CollectorChargeTable,
    solver: ResetSolver,
    precision: Precision,
    /// Reset tables for the present network and the expected pulse width.
    tables: Option<Arc<UnitTables>>,
    /// Expected pulse width (that of the last pulse, on the table grid), s.
    w_expected: f64,
    /// Range switch large-signal equivalent (r_on, v_off).
    range_sw: (f64, f64),
    /// Capacitor voltage, V.
    v: f64,
    /// Collector-node charge `C·v − q_bc(−v)` and capacitance in free run.
    q_ct: f64,
    c_ct: f64,
    inv_c_ct: f64,
    inv_mirror_va: f64,
    shot_key: (u64, u64),
    shot_sigma: f64,
    reset: Option<ResetRun>,
    drive: bool,
    range: bool,
    i0: f64,
    v_ws: f64,
}

impl WaveConverter {
    /// A converter at external-part temperature `t_k`.
    #[must_use]
    pub fn new(p: ConverterParams, t_k: f64) -> Self {
        let net = ResetNetwork::new(p.q_reset, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0);
        let qc_table = CollectorChargeTable::new(&net);
        let inv_mirror_va = 1.0 / p.mirror_va;
        let mut c = Self {
            p,
            shaper: Shaper::new(&p),
            net,
            qc_table,
            solver: ResetSolver::Tabulated,
            precision: Precision::Reference,
            tables: None,
            w_expected: 3e-6,
            range_sw: (0.0, 0.0),
            v: 0.0,
            q_ct: 0.0,
            c_ct: 1.0,
            inv_c_ct: 1.0,
            inv_mirror_va,
            shot_key: (u64::MAX, u64::MAX),
            shot_sigma: 0.0,
            reset: None,
            drive: false,
            range: false,
            i0: 0.0,
            v_ws: f64::NAN,
        };
        c.set_temperature(t_k);
        c
    }

    /// Re-derives the temperature-dependent device parameters.
    pub fn set_temperature(&mut self, t_k: f64) {
        let vt = crate::physics::thermal_voltage(t_k);
        self.net = ResetNetwork::new(
            self.p.q_reset.at_temperature(t_k),
            vt,
            self.p.ct + self.p.c_stray,
            self.p.r_base_reset,
            self.p.v_timer_high,
            self.p.mirror_va,
            self.p.v_compliance,
            self.p.i_offset,
        );
        self.qc_table = CollectorChargeTable::new(&self.net);
        self.tables = None;
        let qr = self.p.q_range.at_temperature(t_k);
        self.range_sw = qr.inverted_switch(self.p.v_range_high, self.p.r_base_range, 200e-6, vt);
        self.v_ws = f64::NAN;
        self.set_v(self.v);
    }

    /// Drawn parameters.
    #[must_use]
    pub const fn params(&self) -> &ConverterParams {
        &self.p
    }

    /// Voltage on the timing capacitor, V.
    #[must_use]
    pub const fn ct_voltage(&self) -> f64 {
        self.v
    }

    /// Whether a reset is in progress (from the rising timer edge until the hand-off to
    /// the free-run model, [`T_HOLD`] after the falling edge).
    #[must_use]
    pub const fn resetting(&self) -> bool {
        self.reset.is_some()
    }

    /// Charging current at `v = 0`, A (mirror output, without the offset current).
    #[must_use]
    pub const fn charge_current(&self) -> f64 {
        self.i0
    }

    /// The reset network at the present temperature.
    #[must_use]
    pub const fn reset_network(&self) -> &ResetNetwork {
        &self.net
    }

    /// Selects how resets are integrated.
    pub fn set_reset_solver(&mut self, solver: ResetSolver) {
        self.solver = solver;
    }

    /// Selects the numerics (see [`Precision`]); the reference by default.
    pub const fn set_precision(&mut self, precision: Precision) {
        self.precision = precision;
    }

    #[inline]
    fn collector_charge(&self, v: f64) -> (f64, f64) {
        if self.precision == Precision::Fast {
            self.qc_table.eval(&self.net, v)
        } else {
            self.net.collector_charge(v)
        }
    }

    fn set_v(&mut self, v: f64) {
        self.v = v;
        (self.q_ct, self.c_ct) = self.collector_charge(v);
        self.inv_c_ct = 1.0 / self.c_ct;
    }

    fn update_current(&mut self, v_ws: f64) {
        if v_ws.to_bits() == self.v_ws.to_bits() {
            return;
        }
        // The V/I converter is one-quadrant: below its offset the output transistor
        // cuts off (soft over ~1 mV).
        self.v_ws = v_ws;
        let dv = v_ws - self.p.vi_offset;
        let x = dv / VI_SOFT;
        let v_ra = if self.precision == Precision::Fast && x > 40.0 {
            dv
        } else if self.precision == Precision::Fast && x < -40.0 {
            0.0
        } else {
            VI_SOFT * softplus(x)
        };
        let mut i = v_ra / self.p.rt;
        if self.range {
            let (r_on, v_off) = self.range_sw;
            i += ((v_ra - v_off) / (self.p.rt_switched + r_on)).max(0.0);
        }
        self.i0 = self.p.mirror_gain * i;
    }

    /// Advances one sample of length `h` with wave-shape CV `v_ws`, pulse-width CV
    /// `v_pw` and the sorted `events` (offsets within the sample, seconds).
    pub fn advance(
        &mut self,
        h: f64,
        v_ws: f64,
        v_pw: f64,
        events: &[(f64, ConverterEvent)],
    ) -> Moments {
        self.advance_pw(h, v_ws, [v_pw, v_pw], events)
    }

    /// As [`Self::advance`], with the pulse-width CV moving linearly from `v_pw[0]` at
    /// the sample start to `v_pw[1]` at its end: the comparator's edges fall where the
    /// ramp meets the moving level.
    pub fn advance_pw(
        &mut self,
        h: f64,
        v_ws: f64,
        v_pw: [f64; 2],
        events: &[(f64, ConverterEvent)],
    ) -> Moments {
        let i_before = self.i0;
        self.update_current(v_ws);
        if self.i0.to_bits() != i_before.to_bits() {
            self.current_changed(0.0);
        }
        let v_pw = Threshold::ramp(v_pw[0] + self.p.pw_offset, v_pw[1] + self.p.pw_offset, h);
        let mut m = Moments::default();
        let mut t = 0.0;
        for &(te, ev) in events {
            let te = te.clamp(t, h);
            self.integrate(t, te, v_pw, &mut m);
            t = te;
            match ev {
                ConverterEvent::Timer(level) => self.timer(te, level),
                ConverterEvent::Range(level) => {
                    // The tables assume a current that changes only by drift.
                    if self.precision != Precision::Fast {
                        self.switch_to_direct(te);
                    }
                    self.range = level;
                    self.v_ws = f64::NAN;
                    self.update_current(v_ws);
                    self.current_changed(te);
                }
            }
        }
        self.integrate(t, h, v_pw, &mut m);
        if let Some(r) = &mut self.reset {
            // Not part of the state: the reported capacitor voltage.
            self.v = match &mut r.mode {
                ResetMode::Table(plan) => plan.v_at(h - r.t_rise),
                ResetMode::FastAnalytic { v0, v_sat, t_dis } => {
                    let tau = (h - r.t_rise).max(0.0);
                    if *t_dis > 0.0 && tau < *t_dis {
                        *v0 - (*v0 - *v_sat) * (tau / *t_dis)
                    } else {
                        *v_sat
                    }
                }
                ResetMode::Direct { x, .. } => x.v,
            };
            r.t_rise -= h;
            if let Some(f) = &mut r.t_fall {
                *f -= h;
            }
        }
        m
    }

    /// Advances the converter state by one sample of length `h` without computing
    /// waveform/pulse moments (used when the TZFM core drives the shaper for the entire
    /// sample so `conv_a`'s moments would be discarded). Leaves all internal converter
    /// state identical to [`Self::advance`].
    pub(crate) fn advance_state_only(
        &mut self,
        h: f64,
        v_ws: f64,
        events: &[(f64, ConverterEvent)],
    ) {
        let i_before = self.i0;
        self.update_current(v_ws);
        if self.i0.to_bits() != i_before.to_bits() {
            self.current_changed(0.0);
        }
        let mut t = 0.0;
        for &(te, ev) in events {
            let te = te.clamp(t, h);
            self.integrate_state_only(t, te);
            t = te;
            match ev {
                ConverterEvent::Timer(level) => self.timer(te, level),
                ConverterEvent::Range(level) => {
                    if self.precision != Precision::Fast {
                        self.switch_to_direct(te);
                    }
                    self.range = level;
                    self.v_ws = f64::NAN;
                    self.update_current(v_ws);
                    self.current_changed(te);
                }
            }
        }
        self.integrate_state_only(t, h);
        if let Some(r) = &mut self.reset {
            self.v = match &mut r.mode {
                ResetMode::Table(plan) => plan.v_at(h - r.t_rise),
                ResetMode::FastAnalytic { v0, v_sat, t_dis } => {
                    let tau = (h - r.t_rise).max(0.0);
                    if *t_dis > 0.0 && tau < *t_dis {
                        *v0 - (*v0 - *v_sat) * (tau / *t_dis)
                    } else {
                        *v_sat
                    }
                }
                ResetMode::Direct { x, .. } => x.v,
            };
            r.t_rise -= h;
            if let Some(f) = &mut r.t_fall {
                *f -= h;
            }
        }
    }

    /// Adds shot noise of the charging current over a step `h` (charge variance 2qIh).
    pub fn add_shot_noise(&mut self, h: f64, z: f64) {
        if self.reset.is_none() {
            if self.precision == Precision::Fast {
                let key = (self.i0.to_bits(), h.to_bits());
                if key != self.shot_key {
                    self.shot_key = key;
                    let i = self.i0.abs() + self.p.i_offset.abs();
                    self.shot_sigma = (2.0 * ELEMENTARY_CHARGE * i * h).sqrt();
                }
                let dq = z * self.shot_sigma;
                self.q_ct += dq;
                self.v += dq * self.inv_c_ct;
            } else {
                let i = self.i0.abs() + self.p.i_offset.abs();
                let dq = z * (2.0 * ELEMENTARY_CHARGE * i * h).sqrt();
                self.q_ct += dq;
                self.v += dq / self.c_ct;
            }
        }
    }

    fn current_changed(&mut self, t: f64) {
        let i0 = self.i0;
        let leave_table = self.precision != Precision::Fast
            && self.reset.as_ref().is_some_and(|r| {
                let ResetMode::Table(plan) = &r.mode else {
                    return false;
                };
                // The tables take a current change into account to first order: a larger
                // step before the transistor has let go is integrated directly.
                let early = t - r.t_rise < plan.width() + T_KERNEL;
                let step = (i0 - r.i_steps[0].1).abs() > MAX_EARLY_DRIFT * r.i_steps[0].1.abs();
                r.n_i == MAX_STEPS_I || (early && step)
            });
        if leave_table {
            self.switch_to_direct(t);
        }
        if let Some(r) = &mut self.reset
            && r.n_i < MAX_STEPS_I
        {
            r.i_steps[r.n_i] = (t - r.t_rise, i0);
            r.n_i += 1;
        }
    }

    fn timer(&mut self, t: f64, high: bool) {
        self.drive = high;
        let Some(r) = &self.reset else {
            if high {
                self.start_reset(t);
            }
            return;
        };
        if high {
            // A new pulse before the network has relaxed.
            if self.precision == Precision::Fast {
                self.start_reset(t);
                return;
            }
            self.switch_to_direct(t);
            if let Some(r) = &mut self.reset {
                r.t_fall = None;
            }
            return;
        }
        let w = t - r.t_rise;
        let off_grid = match &r.mode {
            ResetMode::Table(plan) => (w - plan.width()).abs() > 0.5 * W_QUANTUM,
            ResetMode::FastAnalytic { .. } | ResetMode::Direct { .. } => false,
        };
        self.w_expected = (w / W_QUANTUM).round() * W_QUANTUM;
        if off_grid && self.precision != Precision::Fast {
            self.switch_to_direct(t);
        }
        if let Some(r) = &mut self.reset {
            r.t_fall = Some(t);
        }
    }

    fn start_reset(&mut self, t: f64) {
        let (v0, i0) = (self.v, self.i0);
        let direct = |tol| ResetMode::Direct {
            x: State { v: v0, vb: 0.0 },
            dt: 1e-10,
            tol,
        };
        let mode = match self.solver {
            ResetSolver::Direct(tol) => direct(tol),
            ResetSolver::Tabulated => {
                if self
                    .tables
                    .as_ref()
                    .is_none_or(|tb| tb.width().to_bits() != self.w_expected.to_bits())
                {
                    self.tables = Some(UnitTables::get(&self.net, self.w_expected));
                }
                if self.precision == Precision::Fast {
                    self.tables
                        .as_ref()
                        .and_then(|tb| tb.plan_cached(v0, i0))
                        .map_or_else(
                            || {
                                let v_sat = FAST_V_SAT.min(v0);
                                let t_dis = ((v0 - v_sat) / FAST_SLEW_V_PER_S).max(0.0);
                                ResetMode::FastAnalytic { v0, v_sat, t_dis }
                            },
                            |p| ResetMode::Table(Box::new(p)),
                        )
                } else {
                    self.tables
                        .as_ref()
                        .and_then(|tb| tb.plan(v0, i0))
                        .map_or_else(
                            || direct(ResetSolver::FALLBACK),
                            |p| ResetMode::Table(Box::new(p)),
                        )
                }
            }
        };
        let mut i_steps = [(0.0, 0.0); MAX_STEPS_I];
        i_steps[0] = (0.0, i0);
        self.reset = Some(ResetRun {
            t_rise: t,
            t_fall: None,
            v0,
            i_steps,
            n_i: 1,
            mode,
        });
    }

    /// Switches a tabulated reset to direct integration at `t`: integrates the network
    /// from the rising edge with the recorded drive and charging current.
    fn switch_to_direct(&mut self, t: f64) {
        let net = self.net;
        if self.precision == Precision::Fast {
            let Some(r) = &mut self.reset else { return };
            let v_sat = FAST_V_SAT.min(r.v0);
            r.mode = ResetMode::FastAnalytic {
                v0: r.v0,
                v_sat,
                t_dis: ((r.v0 - v_sat) / FAST_SLEW_V_PER_S).max(0.0),
            };
            return;
        }
        let tol = match self.solver {
            ResetSolver::Direct(tol) => tol,
            ResetSolver::Tabulated => ResetSolver::FALLBACK,
        };
        let Some(r) = &mut self.reset else { return };
        if matches!(
            r.mode,
            ResetMode::Direct { .. } | ResetMode::FastAnalytic { .. }
        ) {
            return;
        }
        let tau_end = t - r.t_rise;
        let tau_fall = r.t_fall.map(|f| f - r.t_rise);
        let mut x = State { v: r.v0, vb: 0.0 };
        let mut dt = 1e-10;
        let mut cuts = [0.0; MAX_STEPS_I + 2];
        let mut n = 0;
        for &(tau, _) in &r.i_steps[..r.n_i] {
            cuts[n] = tau;
            n += 1;
        }
        if let Some(f) = tau_fall {
            cuts[n] = f;
            n += 1;
        }
        cuts[n] = tau_end;
        n += 1;
        let cuts = &mut cuts[..n];
        cuts.sort_unstable_by(f64::total_cmp);
        let mut tau = 0.0;
        for &c in cuts.iter() {
            let c = c.min(tau_end);
            if c > tau {
                let i0 = r.i_steps[..r.n_i]
                    .iter()
                    .rev()
                    .find(|s| s.0 <= tau)
                    .map_or(r.i_steps[0].1, |s| s.1);
                let high = tau_fall.is_none_or(|f| tau < f);
                net.integrate_oracle(i0, high, &mut x, tau, c, &mut dt, &tol, |_| true);
                tau = c;
            }
        }
        r.mode = ResetMode::Direct { x, dt, tol };
    }

    fn integrate(&mut self, a: f64, b: f64, v_pw: Threshold, m: &mut Moments) {
        let mut t = a;
        while self.reset.is_some() && t < b {
            t = self.integrate_reset(t, b, v_pw, m);
        }
        if t < b {
            self.integrate_free(t, b, v_pw, m);
        }
    }

    fn integrate_state_only(&mut self, a: f64, b: f64) {
        let mut t = a;
        while self.reset.is_some() && t < b {
            t = self.integrate_reset_state_only(t, b);
        }
        if t < b {
            self.integrate_free_state_only(t, b);
        }
    }

    fn integrate_reset_state_only(&mut self, a: f64, b: f64) -> f64 {
        enum Next {
            Continue(f64),
            Handoff(f64, f64),
            Direct(f64),
        }
        let net = self.net;
        let Some(r) = &mut self.reset else { return a };
        let t_rise = r.t_rise;
        let next = match &mut r.mode {
            ResetMode::Direct { x, dt, tol } => {
                let th = r.t_fall.map(|f| f + T_HOLD);
                let end = th.map_or(b, |th| b.min(th));
                let tol = *tol;
                net.integrate_oracle(self.i0, self.drive, x, a, end, dt, &tol, |_| true);
                if th.is_some_and(|th| end >= th) {
                    Next::Handoff(end, net.handoff(*x))
                } else {
                    Next::Continue(end)
                }
            }
            ResetMode::FastAnalytic { v_sat, .. } => {
                let v_sat = *v_sat;
                let th = r.t_fall.map(|f| f + FAST_T_HOLD);
                let end = th.map_or(b, |th| b.min(th));
                if th.is_some_and(|th| end >= th) {
                    Next::Handoff(end, v_sat)
                } else {
                    Next::Continue(end)
                }
            }
            ResetMode::Table(plan) => {
                let w_tab = plan.width();
                let (th, horizon) = r.t_fall.map_or(
                    (t_rise + w_tab + T_HOLD, t_rise + w_tab + 0.5 * W_QUANTUM),
                    |f| (f + T_HOLD, f + T_HOLD),
                );
                let end = b.min(th).min(horizon);
                if r.t_fall.is_some() && end >= th {
                    let vh = plan.v_handoff(th - T_HOLD - t_rise);
                    let tau_h = th - t_rise;
                    let gain = net.i_src(1.0, vh).0 - net.i_src(0.0, vh).0;
                    let mut dq = 0.0;
                    for k in 1..r.n_i {
                        let (s, i) = r.i_steps[k];
                        if s < tau_h {
                            let di = i - r.i_steps[k - 1].1;
                            dq += di * (tau_h - s).mul_add(gain, plan.current_response(s));
                        }
                    }
                    Next::Handoff(th, vh + dq / net.collector_charge(vh).1)
                } else if end < b && end >= horizon {
                    Next::Direct(end)
                } else {
                    Next::Continue(end)
                }
            }
        };
        match next {
            Next::Continue(t) => t,
            Next::Handoff(t, v) => {
                self.reset = None;
                self.set_v(v);
                t
            }
            Next::Direct(t) => {
                self.switch_to_direct(t);
                t
            }
        }
    }

    fn integrate_free_state_only(&mut self, a: f64, b: f64) {
        let fast = self.precision == Precision::Fast;
        let alpha = self.i0 + self.p.i_offset;
        let (beta, k, slope0) = if fast {
            let beta = self.i0 * self.inv_mirror_va;
            let inv_c = self.inv_c_ct;
            (beta, beta * inv_c, beta.mul_add(self.v, alpha) * inv_c)
        } else {
            let c = self.c_ct;
            let beta = self.i0 / self.p.mirror_va;
            (beta, beta / c, beta.mul_add(self.v, alpha) / c)
        };
        let v0 = self.v;
        let dt = b - a;
        let x = k * dt;
        let er = if fast && x.abs() < 1e-2 {
            x.mul_add(x.mul_add(1.0 / 6.0, 0.5), 1.0)
        } else {
            exprel_fast(x)
        };
        let v_end = v0 + slope0 * dt * er;
        if v_end.max(v0) > self.p.v_compliance - 2.0 {
            let mut m = Moments::default();
            self.integrate_numeric(a, b, Threshold::constant(0.0), &mut m);
            return;
        }
        let er2 = if fast && x.abs() < 1e-2 {
            x.mul_add(x.mul_add(1.0 / 24.0, 1.0 / 6.0), 0.5)
        } else {
            exprel2(x)
        };
        let q_end = self.q_ct + alpha * dt + beta * dt * (slope0 * dt).mul_add(er2, v0);
        let (qg, cg) = self.collector_charge(v_end);
        let (v1, inv_cg) = if fast {
            let inv_cg = self.inv_c_ct * (-cg).mul_add(self.inv_c_ct, 2.0);
            (v_end - (qg - q_end) * inv_cg, inv_cg)
        } else {
            (v_end - (qg - q_end) / cg, 1.0 / cg)
        };
        self.v = v1;
        self.q_ct = q_end;
        self.c_ct = cg;
        self.inv_c_ct = inv_cg;
    }

    /// Advances a reset from `a` towards `b`; returns the time reached (`b`, the
    /// hand-off, or the point where a tabulated reset had to switch to direct
    /// integration).
    fn integrate_reset(&mut self, a: f64, b: f64, v_pw: Threshold, m: &mut Moments) -> f64 {
        enum Next {
            Continue(f64),
            Handoff(f64, f64),
            Direct(f64),
        }
        let net = self.net;
        let Some(r) = &mut self.reset else { return a };
        let t_rise = r.t_rise;
        let next = match &mut r.mode {
            ResetMode::Direct { x, dt, tol } => {
                let th = r.t_fall.map(|f| f + T_HOLD);
                let end = th.map_or(b, |th| b.min(th));
                let (tol, shaper) = (*tol, self.shaper);
                net.integrate_oracle(self.i0, self.drive, x, a, end, dt, &tol, |s| {
                    dense_moments(&shaper, s, &v_pw, m);
                    true
                });
                if th.is_some_and(|th| end >= th) {
                    Next::Handoff(end, net.handoff(*x))
                } else {
                    Next::Continue(end)
                }
            }
            ResetMode::FastAnalytic { v0, v_sat, t_dis } => {
                let (v0, v_sat, t_dis) = (*v0, *v_sat, *t_dis);
                let th = r.t_fall.map(|f| f + FAST_T_HOLD);
                let end = th.map_or(b, |th| b.min(th));
                self.integrate_fast_analytic(t_rise, v0, v_sat, t_dis, a, end, v_pw, m);
                if th.is_some_and(|th| end >= th) {
                    Next::Handoff(end, v_sat)
                } else {
                    Next::Continue(end)
                }
            }
            ResetMode::Table(plan) => {
                let (band_lo, band_hi) = plan.slow_band();
                let w_tab = plan.width();
                let (th, horizon) = r.t_fall.map_or(
                    (t_rise + w_tab + T_HOLD, t_rise + w_tab + 0.5 * W_QUANTUM),
                    |f| (f + T_HOLD, f + T_HOLD),
                );
                let end = b.min(th).min(horizon);
                let (pw_a, pw_b) = (v_pw.at(a), v_pw.at(end));
                if self.precision != Precision::Fast
                    && pw_a.max(pw_b) > band_lo - 1e-3
                    && pw_a.min(pw_b) < band_hi + 1e-3
                {
                    // The pulse edge would sit on the slow part of the waveform, where
                    // the tables' waveform is not accurate enough to place it.
                    Next::Direct(a)
                } else {
                    if end > a {
                        // The plan's moments are about the rising edge; shift them to
                        // the sample start (t = τ + t_rise).
                        let (ta, tb) = (a - t_rise, end - t_rise);
                        let (s0, s1, s2, s3) = plan.slope(&self.shaper, ta, tb);
                        m.slope[0] += s0;
                        m.slope[1] += t_rise.mul_add(s0, s1);
                        m.slope[2] += t_rise.mul_add(t_rise.mul_add(s0, 2.0 * s1), s2);
                        m.slope[3] += t_rise
                            .mul_add(t_rise.mul_add(t_rise.mul_add(s0, 3.0 * s1), 3.0 * s2), s3);
                        let (p0, p1, p2, p3) = plan.pulse(&v_pw.shifted(t_rise), ta, tb);
                        m.pulse[0] += p0;
                        m.pulse[1] += t_rise.mul_add(p0, p1);
                        m.pulse[2] += t_rise.mul_add(t_rise.mul_add(p0, 2.0 * p1), p2);
                        m.pulse[3] += t_rise
                            .mul_add(t_rise.mul_add(t_rise.mul_add(p0, 3.0 * p1), 3.0 * p2), p3);
                    }
                    if r.t_fall.is_some() && end >= th {
                        let vh = plan.v_handoff(th - T_HOLD - t_rise);
                        // Changes of the charging current during the reset, to first
                        // order: plain charging once the transistor has let go, less what
                        // it absorbs before.
                        let tau_h = th - t_rise;
                        let gain = net.i_src(1.0, vh).0 - net.i_src(0.0, vh).0;
                        let mut dq = 0.0;
                        for k in 1..r.n_i {
                            let (s, i) = r.i_steps[k];
                            if s < tau_h {
                                let di = i - r.i_steps[k - 1].1;
                                dq += di * (tau_h - s).mul_add(gain, plan.current_response(s));
                            }
                        }
                        Next::Handoff(th, vh + dq / net.collector_charge(vh).1)
                    } else if end < b && end >= horizon {
                        Next::Direct(end)
                    } else {
                        Next::Continue(end)
                    }
                }
            }
        };
        match next {
            Next::Continue(t) => t,
            Next::Handoff(t, v) => {
                self.reset = None;
                self.set_v(v);
                t
            }
            Next::Direct(t) => {
                self.switch_to_direct(t);
                t
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn integrate_fast_analytic(
        &self,
        t_rise: f64,
        v0: f64,
        v_sat: f64,
        t_dis: f64,
        a: f64,
        end: f64,
        v_pw: Threshold,
        m: &mut Moments,
    ) {
        if a >= end {
            return;
        }
        let t_split = t_rise + t_dis;
        let ramp_end = end.min(t_split);
        if ramp_end > a && t_dis > 0.0 {
            let slope = -(v0 - v_sat) / t_dis;
            let v_at = |t: f64| slope.mul_add(t - t_rise, v0);
            let va = v_at(a);
            let vb = v_at(ramp_end);
            let (lo, hi) = (vb.min(va), vb.max(va));
            let mut cuts = [0.0f64; 8];
            let mut n = 0;
            for level in self.shaper.edges() {
                if level > lo && level < hi {
                    cuts[n] = (t_rise + (level - v0) / slope).clamp(a, ramp_end);
                    n += 1;
                }
            }
            let t_of = |level: f64| t_rise + (level - v0) / slope;
            let (edges, ne) = v_pw.crossings(a, ramp_end, va, vb, t_of, v_at, |_| slope);
            for &t in &edges[..ne] {
                cuts[n] = t.clamp(a, ramp_end);
                n += 1;
            }
            let cuts = &mut cuts[..n];
            cuts.sort_unstable_by(f64::total_cmp);
            let mut ta = a;
            for &tb in cuts.iter().chain(std::iter::once(&ramp_end)) {
                if tb > ta {
                    self.gauss(ta, tb, &v_at, &v_pw, m);
                }
                ta = tb;
            }
        }
        let flat_start = a.max(t_split);
        if end > flat_start {
            m.add_const(self.shaper.eval(v_sat), 0.0, flat_start, end);
            m.add_flat_pulse(&v_pw, v_sat, flat_start, end);
        }
    }

    /// Free run from `a` to `b`: `dQ/dt = I₀(1 + v/V_A) + I_os` with the collector-node
    /// charge `Q = C·v − q_bc(−v)` (the reset transistor's collector junction adds its
    /// bias-dependent depletion capacitance). The voltage follows the closed-form ramp
    /// at the capacitance of the segment start; the charge balance is exact, and the
    /// end voltage is the root of `Q(v) = Q_end` (one Newton step from the ramp's end,
    /// whose error is of second order in the junction's 4e-4 share of the capacitance).
    #[allow(clippy::too_many_lines)]
    fn integrate_free(&mut self, a: f64, b: f64, v_pw: Threshold, m: &mut Moments) {
        let fast = self.precision == Precision::Fast;
        let alpha = self.i0 + self.p.i_offset;
        let (beta, k, slope0) = if fast {
            let beta = self.i0 * self.inv_mirror_va;
            let inv_c = self.inv_c_ct;
            (beta, beta * inv_c, beta.mul_add(self.v, alpha) * inv_c)
        } else {
            let c = self.c_ct;
            let beta = self.i0 / self.p.mirror_va;
            (beta, beta / c, beta.mul_add(self.v, alpha) / c)
        };
        let v0 = self.v;
        let v_at = |t: f64| {
            let dt = t - a;
            let x = k * dt;
            let er = if fast && x.abs() < 1e-2 {
                x.mul_add(x.mul_add(1.0 / 6.0, 0.5), 1.0)
            } else {
                exprel_fast(x)
            };
            v0 + slope0 * dt * er
        };
        // Charge delivered by `t` (∫v dt along the ramp; the ramp's own error enters
        // only through the Early term, far below rounding).
        let q0 = self.q_ct;
        let q_at = |t: f64| {
            let dt = t - a;
            let x = k * dt;
            let er2 = if fast && x.abs() < 1e-2 {
                x.mul_add(x.mul_add(1.0 / 24.0, 1.0 / 6.0), 0.5)
            } else {
                exprel2(x)
            };
            q0 + alpha * dt + beta * dt * (slope0 * dt).mul_add(er2, v0)
        };
        let v_end = v_at(b);
        if v_end.max(v0) > self.p.v_compliance - 2.0 {
            self.integrate_numeric(a, b, v_pw, m);
            return;
        }
        let q_end = q_at(b);
        let (qg, cg) = self.collector_charge(v_end);
        let (v1, inv_cg) = if fast {
            let inv_cg = self.inv_c_ct * (-cg).mul_add(self.inv_c_ct, 2.0);
            (v_end - (qg - q_end) * inv_cg, inv_cg)
        } else {
            (v_end - (qg - q_end) / cg, 1.0 / cg)
        };
        if slope0.abs() < 1e-3 || (v_end - v0).abs() < 1e-9 {
            // Effectively constant over the interval.
            let vm = 0.5 * (v0 + v1);
            let s = if fast {
                self.shaper.eval_fast(vm)
            } else {
                self.shaper.eval(vm)
            };
            m.add_const(s, 0.0, a, b);
            m.add_flat_pulse(&v_pw, vm, a, b);
        } else {
            // Times at which the ramp crosses a level (monotonic within the segment).
            let t_of = |level: f64| {
                let x = k * (level - v0) / slope0;
                if x.abs() < 1e-8 {
                    a + (level - v0) / slope0
                } else {
                    a + x.det_ln_1p() / k
                }
            };
            // The pulse edge where the ramp meets the comparator's level, then from the
            // charge balance: one Newton step in time on `q(t) = Q(level(t))`.
            let below_a = v0 < v_pw.at(a);
            let (mut pulse_edges, n_pulse) = v_pw.crossings(a, b, v0, v_end, t_of, v_at, |t| {
                k.mul_add(v_at(t) - v0, slope0)
            });
            for t in &mut pulse_edges[..n_pulse] {
                let level = v_pw.at(*t);
                let (q_pw, c_pw) = self.collector_charge(level);
                let rate = c_pw.mul_add(-v_pw.s, beta.mul_add(level, alpha));
                *t = (*t + (q_pw - q_at(*t)) / rate).clamp(a, b);
            }
            let pulse_edges = &pulse_edges[..n_pulse];
            let (lo, hi) = if v0 <= v_end {
                (v0, v_end)
            } else {
                (v_end, v0)
            };
            let edges = self.shaper.edges();
            if fast {
                let dt = b - a;
                // Check if `[lo, hi]` lies strictly inside a single linear segment of `shaper`
                // (95%+ of free-running samples) -> closed-form polynomial moments even when
                // `v_pw` crosses inside the interval!
                let lin = if hi <= edges[0] || lo >= edges[5] {
                    Some((0.0, 0.0))
                } else if lo >= edges[1] && hi <= edges[2] {
                    Some((0.0, self.shaper.inv_v_peak))
                } else if lo >= edges[3] && hi <= edges[4] {
                    Some((
                        self.shaper.v_zero * self.shaper.inv_fall_span,
                        -self.shaper.inv_fall_span,
                    ))
                } else {
                    None
                };
                if let Some((c0, c1)) = lin {
                    if c1 != 0.0 {
                        // v(a + u) = v0 + slope0*u + 0.5*slope0*k*u^2 (error O((k*dt)^3) < 1e-11).
                        let s0 = c1.mul_add(v0, c0);
                        let s1 = c1 * slope0;
                        let s2 = 0.5 * s1 * k;
                        let dt2 = dt * dt;
                        let dt3 = dt2 * dt;
                        let dt4 = dt3 * dt;
                        let i0 = dt * s0.mul_add(1.0, dt * (0.5 * s1 + (1.0 / 3.0) * s2 * dt));
                        let i1 = dt2 * s0.mul_add(0.5, dt * ((1.0 / 3.0) * s1 + 0.25 * s2 * dt));
                        let i2 = dt3 * s0.mul_add(1.0 / 3.0, dt * (0.25 * s1 + 0.2 * s2 * dt));
                        let i3 = dt4 * s0.mul_add(0.25, dt * (0.2 * s1 + (1.0 / 6.0) * s2 * dt));
                        m.slope[0] += i0;
                        if a == 0.0 {
                            m.slope[1] += i1;
                            m.slope[2] += i2;
                            m.slope[3] += i3;
                        } else {
                            m.slope[1] += a.mul_add(i0, i1);
                            m.slope[2] += a.mul_add(a.mul_add(i0, 2.0 * i1), i2);
                            m.slope[3] +=
                                a.mul_add(a.mul_add(a.mul_add(i0, 3.0 * i1), 3.0 * i2), i3);
                        }
                    }
                    // The pulse is high from `a` while below and flips at each edge.
                    let mut high = below_a;
                    let mut t = a;
                    for &t_pw in pulse_edges.iter().chain(std::iter::once(&b)) {
                        if high {
                            m.add_pulse(t, t_pw);
                        }
                        high = !high;
                        t = t_pw;
                    }
                    self.v = v1;
                    self.q_ct = q_end;
                    self.c_ct = cg;
                    self.inv_c_ct = inv_cg;
                    return;
                }
            }
            let mut cuts = [0.0f64; 8];
            let mut n = 0;
            // The corners' edges: Gauss–Legendre needs the transfer smooth in a piece.
            for level in edges {
                if level > lo && level < hi {
                    cuts[n] = t_of(level).clamp(a, b);
                    n += 1;
                }
            }
            for &t_pw in pulse_edges {
                cuts[n] = t_pw;
                n += 1;
            }
            let cuts = &mut cuts[..n];
            cuts.sort_unstable_by(f64::total_cmp);
            let mut ta = a;
            for &tb in cuts.iter().chain(std::iter::once(&b)) {
                if tb > ta {
                    self.gauss(ta, tb, &v_at, &v_pw, m);
                }
                ta = tb;
            }
        }
        self.v = v1;
        self.q_ct = q_end;
        self.c_ct = cg;
        self.inv_c_ct = inv_cg;
    }

    fn gauss(&self, a: f64, b: f64, v_at: &impl Fn(f64) -> f64, v_pw: &Threshold, m: &mut Moments) {
        const X: f64 = 0.774_596_669_241_483_4; // √(3/5)
        let fast = self.precision == Precision::Fast;
        let c = 0.5 * (a + b);
        let r = 0.5 * (b - a);
        let mut sb = 0.0;
        let mut sm = 0.0;
        let mut sq = 0.0;
        let mut sc = 0.0;
        // The middle node sits exactly on `c` (r·0 + c), whose voltage the pulse also
        // needs. Three nodes integrate s·t³ exactly where s is linear or quadratic in t.
        let v_mid = v_at(c);
        for (x, w) in [(-X, 5.0 / 9.0), (0.0, 8.0 / 9.0), (X, 5.0 / 9.0)] {
            let t = r.mul_add(x, c);
            let vt = if x == 0.0 { v_mid } else { v_at(t) };
            let s = if fast {
                self.shaper.eval_fast(vt)
            } else {
                self.shaper.eval(vt)
            };
            let ws = w * s;
            let wst = ws * t;
            let wst2 = wst * t;
            sb += ws;
            sm += wst;
            sq += wst2;
            sc += wst2 * t;
        }
        m.slope[0] += r * sb;
        m.slope[1] += r * sm;
        m.slope[2] += r * sq;
        m.slope[3] += r * sc;
        if v_mid < v_pw.at(c) {
            m.add_pulse(a, b);
        }
    }

    /// Sub-stepped trapezoidal free run (only near the current source's compliance,
    /// i.e. when no reset arrives for a long time).
    fn integrate_numeric(&mut self, a: f64, b: f64, v_pw: Threshold, m: &mut Moments) {
        const SUB_FAST: usize = 4;
        const SUB: usize = 16;
        if self.precision == Precision::Fast {
            let dt = b - a;
            let i_cur = self.net.i_src_fast(self.i0, self.v);
            let inv_c = self.inv_c_ct;
            let dv_est = i_cur * inv_c * dt;
            let dark_above = self.shaper.edges()[5].max(v_pw.at(a).max(v_pw.at(b))) + 0.5;
            if self.v > dark_above && (self.v + dv_est) > dark_above {
                // Above both the shaper's return-to-zero and pulse comparator: both
                // slope and pulse moments are identically zero; only track `v`.
                if dv_est.abs() < 1e-4 {
                    let vp = self.v + dv_est;
                    let i1 = self.net.i_src_fast(self.i0, vp);
                    let v1 = self.v + 0.5 * dt * (i_cur + i1) * inv_c;
                    self.set_v(v1);
                } else {
                    let hs = 0.5 * dt;
                    let mut v = self.v;
                    for _ in 0..2 {
                        let i0 = self.net.i_src_fast(self.i0, v);
                        let vp = v + hs * i0 * inv_c;
                        let i1 = self.net.i_src_fast(self.i0, vp);
                        v += 0.5 * hs * (i0 + i1) * inv_c;
                    }
                    self.set_v(v);
                }
                return;
            }
            if dv_est.abs() < 1e-7 {
                let v1 = self.v + dv_est;
                let vm = 0.5 * (self.v + v1);
                m.add_const(self.shaper.eval_fast(vm), 0.0, a, b);
                m.add_flat_pulse(&v_pw, vm, a, b);
                self.set_v(v1);
                return;
            }
            let hs = dt / SUB_FAST as f64;
            for k in 0..SUB_FAST {
                let t0 = (k as f64).mul_add(hs, a);
                let v0 = self.v;
                let c = self.collector_charge(v0).1;
                let i0 = self.net.i_src_fast(self.i0, v0);
                let vp = v0 + hs * i0 / c;
                let i1 = self.net.i_src_fast(self.i0, vp);
                let v1 = v0 + 0.5 * hs * (i0 + i1) / c;
                trap_moments(&self.shaper, t0, t0 + hs, v0, v1, &v_pw, m);
                self.v = v1;
            }
            self.set_v(self.v);
            return;
        }
        let hs = (b - a) / SUB as f64;
        for k in 0..SUB {
            let t0 = (k as f64).mul_add(hs, a);
            let v0 = self.v;
            let c = self.net.collector_charge(v0).1;
            let (i0, _) = self.net.i_src(self.i0, v0);
            let vp = v0 + hs * i0 / c;
            let (i1, _) = self.net.i_src(self.i0, vp);
            let v1 = v0 + 0.5 * hs * (i0 + i1) / c;
            trap_moments(&self.shaper, t0, t0 + hs, v0, v1, &v_pw, m);
            self.v = v1;
        }
        self.set_v(self.v);
    }
}

/// `(eˣ − 1 − x)/x²`, accurate near 0.
/// `(eˣ − 1)/x`, by its Taylor series to x⁷ for small arguments (truncation below
/// 1e-21 at |x| = 0.01; the free run's Early term keeps `x` near 1e-3).
fn exprel_fast(x: f64) -> f64 {
    if x.abs() < 1e-2 {
        let mut acc: f64 = 1.0 / 40_320.0;
        for d in [5040.0, 720.0, 120.0, 24.0, 6.0, 2.0, 1.0] {
            acc = acc.mul_add(x, 1.0 / d);
        }
        acc
    } else {
        exprel(x)
    }
}

fn exprel2(x: f64) -> f64 {
    if x.abs() < 1e-2 {
        // Taylor series to x⁶ (truncation below 1e-19 at |x| = 0.01).
        x.mul_add(
            x.mul_add(
                x.mul_add(
                    x.mul_add(
                        x.mul_add(x.mul_add(1.0 / 362_880.0, 1.0 / 40_320.0), 1.0 / 5040.0),
                        1.0 / 720.0,
                    ),
                    1.0 / 120.0,
                ),
                1.0 / 24.0,
            ),
            1.0 / 6.0,
        )
        .mul_add(x, 0.5)
    } else {
        (x.det_exp_m1() - x) / (x * x)
    }
}

/// Trapezoidal moments of a step from (t0, v0) to (t1, v1), with the pulse edge placed
/// by linear interpolation.
fn trap_moments(
    sh: &Shaper,
    t0: f64,
    t1: f64,
    v0: f64,
    v1: f64,
    v_pw: &Threshold,
    m: &mut Moments,
) {
    let (s0, s1) = (sh.eval(v0), sh.eval(v1));
    let dt = t1 - t0;
    m.slope[0] += 0.5 * dt * (s0 + s1);
    m.slope[1] += 0.5 * dt * (s0 * t0 + s1 * t1);
    m.slope[2] += 0.5 * dt * (s0 * t0 * t0 + s1 * t1 * t1);
    m.slope[3] += 0.5 * dt * (s0 * t0 * t0 * t0 + s1 * t1 * t1 * t1);
    let (l0, l1) = (v_pw.at(t0), v_pw.at(t1));
    let (p0, p1) = (v0 < l0, v1 < l1);
    if p0 == p1 {
        if p0 {
            m.add_pulse(t0, t1);
        }
    } else {
        let tc = t0 + dt * ((l0 - v0) / ((v1 - v0) - (l1 - l0))).clamp(0.0, 1.0);
        let (ta, tb) = if p0 { (t0, tc) } else { (tc, t1) };
        m.add_pulse(ta, tb);
    }
}

/// Moments of one step from its dense output: 5-point Gauss–Legendre on the pieces
/// between the shaper's corner edges, the pulse edge by bisection on the interpolant.
fn dense_moments(sh: &Shaper, s: &Step, v_pw: &Threshold, m: &mut Moments) {
    let (t0, t1) = s.t;
    // Pieces between level crossings (the dense output is checked at its four nodes).
    let ts = [
        t0,
        reset::RADAU_C[0].mul_add(t1 - t0, t0),
        reset::RADAU_C[1].mul_add(t1 - t0, t0),
        t1,
    ];
    let vs = [s.x.0.v, s.mid.0.v, s.mid.1.v, s.x.1.v];
    let mut cuts = [0.0f64; 24];
    let mut n = 0;
    for level in sh.edges() {
        for k in 0..3 {
            if (vs[k] < level) != (vs[k + 1] < level) {
                cuts[n] = bisect_level(s, &Threshold::constant(level), ts[k], ts[k + 1]);
                n += 1;
            }
        }
    }
    let cuts = &mut cuts[..n];
    cuts.sort_unstable_by(f64::total_cmp);
    let mut a = t0;
    for &b in cuts.iter().chain(std::iter::once(&t1)) {
        if b > a {
            let (c, r) = (0.5 * (a + b), 0.5 * (b - a));
            let (mut sb, mut sm, mut sq, mut sc) = (0.0, 0.0, 0.0, 0.0);
            for (x, w) in GAUSS5 {
                let t = r.mul_add(x, c);
                let y = w * sh.eval(s.v_at(t));
                let yt = y * t;
                let yt2 = yt * t;
                sb += y;
                sm += yt;
                sq += yt2;
                sc += yt2 * t;
            }
            m.slope[0] += r * sb;
            m.slope[1] += r * sm;
            m.slope[2] += r * sq;
            m.slope[3] += r * sc;
        }
        a = b;
    }
    let mut a = t0;
    let mut below = vs[0] < v_pw.at(ts[0]);
    for k in 0..3 {
        if (vs[k + 1] < v_pw.at(ts[k + 1])) != below {
            let tc = bisect_level(s, v_pw, ts[k], ts[k + 1]);
            if below {
                m.add_pulse(a, tc);
            }
            a = tc;
            below = !below;
        }
    }
    if below {
        m.add_pulse(a, t1);
    }
}

/// 5-point Gauss–Legendre nodes and weights on [−1, 1].
pub(crate) const GAUSS5: [(f64, f64); 5] = [
    (-0.906_179_845_938_664, 0.236_926_885_056_189),
    (-0.538_469_310_105_683, 0.478_628_670_499_366),
    (0.0, 0.568_888_888_888_889),
    (0.538_469_310_105_683, 0.478_628_670_499_366),
    (0.906_179_845_938_664, 0.236_926_885_056_189),
];

/// Where the dense output of `s` crosses `level` between `a` and `b` (bisection).
fn bisect_level(s: &Step, level: &Threshold, a: f64, b: f64) -> f64 {
    let below_a = s.v_at(a) < level.at(a);
    let (mut lo, mut hi) = (a, b);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if (s.v_at(mid) < level.at(mid)) == below_a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::tolerance::Tolerances;

    fn conv() -> WaveConverter {
        let mut d = Draw::new(Rng::new(2), Tolerances::nominal());
        WaveConverter::new(ConverterParams::draw(&mut d, 12.0), 298.15)
    }

    #[test]
    fn shaper_breakpoints() {
        let c = conv();
        let p = c.params();
        assert!(p.shaper(0.0).abs() < 0.01);
        assert!((p.shaper(2.5) - 1.0).abs() < 0.01);
        assert!((p.shaper(1.25) - 0.5).abs() < 1e-3);
        assert!((p.shaper(3.75) - 0.5).abs() < 1e-3);
        assert!(p.shaper(5.0).abs() < 0.01);
        assert!(p.shaper(7.0).abs() < 1e-3);
    }

    #[test]
    fn free_ramp_slope_is_i_over_c() {
        let mut c = conv();
        let h = 1.0 / 384_000.0;
        c.advance(h, 1.0, 0.0, &[]);
        let v1 = c.ct_voltage();
        c.advance(h, 1.0, 0.0, &[]);
        let v2 = c.ct_voltage();
        let i = 1.0 / 100e3;
        let slope = (v2 - v1) / h;
        let want = i * (1.0 + 0.5 * (v1 + v2) / 60.0) / c.c_ct;
        assert!((slope / want - 1.0).abs() < 1e-3, "{slope} vs {want}");
    }

    #[test]
    fn reset_pulse_discharges_the_capacitor() {
        let mut c = conv();
        let h = 1.0 / 384_000.0;
        // Charge to ~4 V, then a 2 µs reset pulse starting mid-sample.
        while c.ct_voltage() < 4.0 {
            c.advance(h, 5.0, 0.0, &[]);
        }
        let ev = [
            (0.3 * h, ConverterEvent::Timer(true)),
            (0.3 * h + 2e-6, ConverterEvent::Timer(false)),
        ];
        c.advance(h, 5.0, 0.0, &ev[..1]);
        c.advance(h, 5.0, 0.0, &[(ev[1].0 - h, ev[1].1)]);
        assert!(c.ct_voltage() < 0.05, "{}", c.ct_voltage());
        for _ in 0..4 {
            c.advance(h, 5.0, 0.0, &[]);
        }
        assert!(!c.resetting());
        assert!(c.ct_voltage() > 0.0);
    }

    #[test]
    fn advance_state_only_matches_advance() {
        for precision in [Precision::Reference, Precision::Fast] {
            let mut a = conv();
            let mut b = conv();
            a.set_precision(precision);
            b.set_precision(precision);
            let h = 1.0 / 96_000.0;
            for step in 0..80 {
                let v_ws = if step < 40 { 3.2 } else { 4.8 };
                let ev: &[(f64, ConverterEvent)] = match step {
                    20 => &[
                        (0.25 * h, ConverterEvent::Timer(true)),
                        (0.25 * h + 2e-6, ConverterEvent::Timer(false)),
                    ],
                    40 => &[(0.5 * h, ConverterEvent::Range(true))],
                    60 => &[
                        (0.7 * h, ConverterEvent::Timer(true)),
                        (0.7 * h + 2e-6, ConverterEvent::Timer(false)),
                    ],
                    _ => &[],
                };
                a.advance(h, v_ws, 2.5, ev);
                b.advance_state_only(h, v_ws, ev);
                assert_eq!(a.ct_voltage().to_bits(), b.ct_voltage().to_bits());
                assert_eq!(a.charge_current().to_bits(), b.charge_current().to_bits());
                assert_eq!(a.resetting(), b.resetting());
            }
        }
    }

    /// Runs `n` samples of a 2 kHz converter at 96 kHz whose pulse-width level sweeps
    /// a 1.3 kHz sine over most of the ramp, each sample split into `split` steps
    /// (the level linear over each, or held at its midpoint with `hold`); returns the
    /// per-sample pulse moments about the sample start.
    fn pwm_run(
        precision: Precision,
        solver: ResetSolver,
        split: usize,
        hold: bool,
    ) -> Vec<[f64; 2]> {
        let mut c = conv();
        c.set_precision(precision);
        c.set_reset_solver(solver);
        let h = 1.0 / 96_000.0;
        let period = 48;
        let pw = |t: f64| 0.4f64.mul_add((std::f64::consts::TAU * 1300.0 * t).sin(), 0.6);
        let mut out = Vec::new();
        for k in 0..20 * period {
            let rise = (k % period == 0).then_some(0.3 * h);
            let hs = h / split as f64;
            let mut acc = [0.0; 2];
            for j in 0..split {
                let t_s = j as f64 * hs;
                let mut ev = Vec::new();
                if let Some(r) = rise {
                    for (te, high) in [(r, true), (r + 2e-6, false)] {
                        if te >= t_s && te < t_s + hs {
                            ev.push((te - t_s, ConverterEvent::Timer(high)));
                        }
                    }
                }
                // The sample's level: linear between the sine's values at its ends.
                let (p0, p1) = (pw(f64::from(k) * h), pw(f64::from(k + 1) * h));
                let lvl = |t: f64| (p1 - p0).mul_add(t / h, p0);
                let knots = if hold {
                    let v = lvl(t_s + 0.5 * hs);
                    [v, v]
                } else {
                    [lvl(t_s), lvl(t_s + hs)]
                };
                let m = c.advance_pw(hs, 3.2, knots, &ev);
                acc[0] += m.pulse[0];
                acc[1] += t_s.mul_add(m.pulse[0], m.pulse[1]);
            }
            out.push(acc);
        }
        out
    }

    /// The comparator meets the moving level exactly: one step per sample gives the
    /// pulse that splitting the sample into finer steps gives (the old per-sample hold
    /// of the level is off by the level's slope times the sample), on the free run, the
    /// tabulated and the directly integrated resets alike.
    #[test]
    fn moving_pulse_width_level_is_met_exactly() {
        let h = 1.0 / 96_000.0;
        for (precision, solver) in [
            (Precision::Reference, ResetSolver::Tabulated),
            (
                Precision::Reference,
                ResetSolver::Direct(ResetSolver::FALLBACK),
            ),
            (Precision::Fast, ResetSolver::Tabulated),
        ] {
            let one = pwm_run(precision, solver, 1, false);
            let fine = pwm_run(precision, solver, 16, false);
            let held = pwm_run(precision, solver, 1, true);
            let zoh_fine = pwm_run(precision, solver, 256, true);
            let err = |x: &[[f64; 2]], y: &[[f64; 2]]| {
                x.iter()
                    .zip(y)
                    .map(|(a, b)| ((a[0] - b[0]).abs() / h).max((a[1] - b[1]).abs() / (h * h)))
                    .fold(0.0f64, f64::max)
            };
            let (e_split, e_held, e_zoh) =
                (err(&one, &fine), err(&held, &fine), err(&zoh_fine, &fine));
            println!(
                "{precision:?} {solver:?}: split {e_split:.2e} held {e_held:.2e} fine hold {e_zoh:.2e}"
            );
            // Splitting only refines the free run's one-step charge balance (1e-13 s).
            assert!(e_split < 1e-7, "{e_split}");
            assert!(e_zoh < 1e-2, "{e_zoh}");
            assert!(e_held > 1e-2, "{e_held}");
        }
    }
}
