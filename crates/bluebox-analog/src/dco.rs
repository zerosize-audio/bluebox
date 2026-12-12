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
//! * Between reset pulses the CT node obeys `C·v̇ = I₀(1 + v/V_A) + I_os` (mirror output
//!   conductance), which is integrated in closed form. Events (timer and range edges)
//!   are applied at their exact sub-sample time.
//! * While the reset transistor conducts (from the rising timer edge until its stored
//!   charge has gone after the falling edge) the collector and base nodes are integrated
//!   with adaptive backward Euler on the full Gummel–Poon equations, so the finite
//!   discharge current (β·I_B, high-injection droop), the saturation voltage and the
//!   storage time after the pulse are all physical.
//! * The waveform leaves this block as exact per-sample moments (∫w dt and ∫t·w dt)
//!   rather than point samples: split at every breakpoint and event, integrated with
//!   3-point Gauss–Legendre on the smooth pieces. The voice turns the moments into a
//!   triangular-kernel (linear B-spline) average, which band-limits the reset
//!   discontinuity with a sinc² response.

use crate::bjt::{BjtCharge, BjtModel, BjtOp, Junctions, Q2N3904};
use crate::physics::{ELEMENTARY_CHARGE, exprel, softplus};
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
struct Shaper {
    v_peak: f64,
    v_zero: f64,
    /// Corner half-width in units of `v_peak`.
    e: f64,
    /// `v_zero − v_peak`.
    fall_span: f64,
}

impl Shaper {
    fn new(p: &ConverterParams) -> Self {
        Self {
            v_peak: p.v_peak,
            v_zero: p.v_zero,
            e: p.corner / p.v_peak,
            fall_span: p.v_zero - p.v_peak,
        }
    }

    #[inline]
    fn eval(&self, v: f64) -> f64 {
        let rise = v / self.v_peak;
        let fall = (self.v_zero - v) / self.fall_span;
        let tri = rise - soft_ramp(rise - fall, self.e);
        soft_ramp(tri, self.e)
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
    /// ∫ s dt and ∫ (t − t₀) s dt of the normalised sloped waveform.
    pub slope: [f64; 2],
    /// Same for the pulse (0/1).
    pub pulse: [f64; 2],
}

impl Moments {
    fn add_const(&mut self, level_s: f64, level_p: f64, a: f64, b: f64) {
        let (dt, dm) = (b - a, 0.5 * (b * b - a * a));
        self.slope[0] += level_s * dt;
        self.slope[1] += level_s * dm;
        self.pulse[0] += level_p * dt;
        self.pulse[1] += level_p * dm;
    }
}

/// One waveform converter with its timing network.
#[derive(Debug, Clone)]
pub struct WaveConverter {
    p: ConverterParams,
    shaper: Shaper,
    /// `C_T + C_stray`.
    c_fixed: f64,
    vt: f64,
    q: BjtModel,
    /// `q`'s depletion laws with their constant terms precomputed.
    jn: Junctions,
    /// Range switch large-signal equivalent (r_on, v_off).
    range_sw: (f64, f64),
    v: f64,
    vb: f64,
    active: bool,
    drive: bool,
    range: bool,
    dt_active: f64,
    /// State rate (dv/dt, dv_b/dt) of the last accepted active step, for predictors.
    rate: (f64, f64),
    i0: f64,
    v_ws: f64,
}

impl WaveConverter {
    /// A converter at external-part temperature `t_k`.
    #[must_use]
    pub fn new(p: ConverterParams, t_k: f64) -> Self {
        let mut c = Self {
            p,
            shaper: Shaper::new(&p),
            c_fixed: p.ct + p.c_stray,
            vt: 0.0,
            q: p.q_reset,
            jn: p.q_reset.junctions(),
            range_sw: (0.0, 0.0),
            v: 0.0,
            vb: 0.0,
            active: false,
            drive: false,
            range: false,
            dt_active: 1e-9,
            rate: (0.0, 0.0),
            i0: 0.0,
            v_ws: f64::NAN,
        };
        c.set_temperature(t_k);
        c
    }

    /// Re-derives the temperature-dependent device parameters.
    pub fn set_temperature(&mut self, t_k: f64) {
        self.vt = crate::physics::thermal_voltage(t_k);
        self.q = self.p.q_reset.at_temperature(t_k);
        self.jn = self.q.junctions();
        let qr = self.p.q_range.at_temperature(t_k);
        self.range_sw =
            qr.inverted_switch(self.p.v_range_high, self.p.r_base_range, 200e-6, self.vt);
        self.v_ws = f64::NAN;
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

    /// Whether the reset transistor is currently being integrated (conducting or
    /// holding stored charge).
    #[must_use]
    pub const fn resetting(&self) -> bool {
        self.active
    }

    /// Charging current at `v = 0`, A (mirror output, without the offset current).
    #[must_use]
    pub const fn charge_current(&self) -> f64 {
        self.i0
    }

    /// Effective capacitance of the CT node in free run.
    fn c_free(&self) -> f64 {
        // The reset transistor's collector junction (base near 0 V) adds its depletion
        // capacitance at the present reverse bias.
        let q = &self.q;
        let vbc = -self.v.max(0.0);
        let cj = q.cjc * (1.0 - vbc / q.vjc).powf(-q.mjc);
        self.c_fixed + cj
    }

    fn update_current(&mut self, v_ws: f64) {
        if v_ws.to_bits() == self.v_ws.to_bits() {
            return;
        }
        // The V/I converter is one-quadrant: below its offset the output transistor
        // cuts off (soft over ~1 mV).
        self.v_ws = v_ws;
        let v_ra = VI_SOFT * softplus((v_ws - self.p.vi_offset) / VI_SOFT);
        let mut i = v_ra / self.p.rt;
        if self.range {
            let (r_on, v_off) = self.range_sw;
            i += ((v_ra - v_off) / (self.p.rt_switched + r_on)).max(0.0);
        }
        self.i0 = self.p.mirror_gain * i;
    }

    fn i_src(&self, v: f64) -> (f64, f64) {
        // Mirror output conductance and the soft compliance limit near the rail.
        let k = 1.0 + v / self.p.mirror_va;
        let x = (self.p.v_compliance - v) / 0.05;
        let comp = crate::physics::logistic(x);
        let dcomp = -comp * (1.0 - comp) / 0.05;
        let i = self.i0 * k * comp + self.p.i_offset;
        let di = self.i0 * (comp / self.p.mirror_va + k * dcomp);
        (i, di)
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
        self.update_current(v_ws);
        let v_pw = v_pw + self.p.pw_offset;
        let mut m = Moments::default();
        let mut t = 0.0;
        for &(te, ev) in events {
            let te = te.clamp(t, h);
            self.integrate(t, te, v_pw, &mut m);
            t = te;
            match ev {
                ConverterEvent::Timer(level) => {
                    self.drive = level;
                    if level && !self.active {
                        self.active = true;
                        self.dt_active = 1e-9;
                        self.rate = (0.0, 0.0);
                    }
                }
                ConverterEvent::Range(level) => {
                    self.range = level;
                    self.v_ws = f64::NAN;
                    self.update_current(v_ws);
                }
            }
        }
        self.integrate(t, h, v_pw, &mut m);
        m
    }

    /// Adds shot noise of the charging current over a step `h` (charge variance 2qIh).
    pub fn add_shot_noise(&mut self, h: f64, z: f64) {
        if !self.active {
            let i = self.i0.abs() + self.p.i_offset.abs();
            self.v += z * (2.0 * ELEMENTARY_CHARGE * i * h).sqrt() / self.c_free();
        }
    }

    fn integrate(&mut self, a: f64, b: f64, v_pw: f64, m: &mut Moments) {
        let mut t = a;
        if self.active && t < b {
            t = self.integrate_active(t, b, v_pw, m);
        }
        if t < b {
            self.integrate_free(t, b, v_pw, m);
        }
    }

    /// Closed-form free run from `a` to `b`.
    fn integrate_free(&mut self, a: f64, b: f64, v_pw: f64, m: &mut Moments) {
        let c = self.c_free();
        let alpha = (self.i0 + self.p.i_offset) / c;
        let beta = self.i0 / (self.p.mirror_va * c);
        let v0 = self.v;
        let slope0 = beta.mul_add(v0, alpha);
        let v_at = |t: f64| {
            let dt = t - a;
            v0 + slope0 * dt * exprel(beta * dt)
        };
        let v_end = v_at(b);
        if v_end.max(v0) > self.p.v_compliance - 0.5 {
            self.integrate_numeric(a, b, v_pw, m);
            return;
        }
        if slope0.abs() < 1e-3 || (v_end - v0).abs() < 1e-9 {
            // Effectively constant over the interval.
            let vm = 0.5 * (v0 + v_end);
            m.add_const(self.shaper.eval(vm), f64::from(u8::from(vm < v_pw)), a, b);
            self.v = v_end;
            return;
        }
        // Times at which the ramp crosses a breakpoint (monotonic within the segment).
        let t_of = |level: f64| {
            let x = beta * (level - v0) / slope0;
            if x.abs() < 1e-8 {
                a + (level - v0) / slope0
            } else {
                a + x.ln_1p() / beta
            }
        };
        let (lo, hi) = if v0 <= v_end {
            (v0, v_end)
        } else {
            (v_end, v0)
        };
        let mut cuts = [0.0f64; 4];
        let mut n = 0;
        for level in [0.0, self.p.v_peak, self.p.v_zero, v_pw] {
            if level > lo && level < hi {
                cuts[n] = t_of(level).clamp(a, b);
                n += 1;
            }
        }
        let cuts = &mut cuts[..n];
        cuts.sort_unstable_by(f64::total_cmp);
        let mut ta = a;
        for &tb in cuts.iter().chain(std::iter::once(&b)) {
            if tb > ta {
                self.gauss(ta, tb, &v_at, v_pw, m);
            }
            ta = tb;
        }
        self.v = v_end;
    }

    fn gauss(&self, a: f64, b: f64, v_at: &impl Fn(f64) -> f64, v_pw: f64, m: &mut Moments) {
        const X: f64 = 0.774_596_669_241_483_4; // √(3/5)
        let c = 0.5 * (a + b);
        let r = 0.5 * (b - a);
        let mut sb = 0.0;
        let mut sm = 0.0;
        // The middle node sits exactly on `c` (r·0 + c), whose voltage the pulse also
        // needs.
        let v_mid = v_at(c);
        for (x, w) in [(-X, 5.0 / 9.0), (0.0, 8.0 / 9.0), (X, 5.0 / 9.0)] {
            let t = r.mul_add(x, c);
            let s = self.shaper.eval(if x == 0.0 { v_mid } else { v_at(t) });
            sb += w * s;
            sm += w * s * t;
        }
        m.slope[0] += r * sb;
        m.slope[1] += r * sm;
        let p = f64::from(u8::from(v_mid < v_pw));
        m.pulse[0] += p * (b - a);
        m.pulse[1] += p * 0.5 * (b * b - a * a);
    }

    /// Sub-stepped trapezoidal free run (only near the current source's compliance,
    /// i.e. when no reset arrives for a long time).
    fn integrate_numeric(&mut self, a: f64, b: f64, v_pw: f64, m: &mut Moments) {
        const SUB: usize = 16;
        let c = self.c_free();
        let hs = (b - a) / SUB as f64;
        for k in 0..SUB {
            let t0 = (k as f64).mul_add(hs, a);
            let v0 = self.v;
            let (i0, _) = self.i_src(v0);
            let vp = v0 + hs * i0 / c;
            let (i1, _) = self.i_src(vp);
            self.v = v0 + 0.5 * hs * (i0 + i1) / c;
            self.trap(t0, t0 + hs, v0, self.v, v_pw, m);
        }
    }

    /// Trapezoidal moments of a step from (t0, v0) to (t1, v1), with the pulse edge
    /// placed by linear interpolation.
    fn trap(&self, t0: f64, t1: f64, v0: f64, v1: f64, v_pw: f64, m: &mut Moments) {
        let (s0, s1) = (self.shaper.eval(v0), self.shaper.eval(v1));
        let dt = t1 - t0;
        m.slope[0] += 0.5 * dt * (s0 + s1);
        m.slope[1] += 0.5 * dt * (s0 * t0 + s1 * t1);
        let (p0, p1) = (v0 < v_pw, v1 < v_pw);
        if p0 == p1 {
            let p = f64::from(u8::from(p0));
            m.pulse[0] += p * dt;
            m.pulse[1] += p * 0.5 * (t1 * t1 - t0 * t0);
        } else {
            let tc = t0 + dt * ((v_pw - v0) / (v1 - v0)).clamp(0.0, 1.0);
            let (ta, tb) = if p0 { (t0, tc) } else { (tc, t1) };
            m.pulse[0] += tb - ta;
            m.pulse[1] += 0.5 * (tb * tb - ta * ta);
        }
    }

    /// Adaptive backward Euler on the reset transistor's collector and base nodes.
    /// Returns the time at which the integration stopped (`b`, or earlier when the
    /// transistor has turned fully off).
    fn integrate_active(&mut self, a: f64, b: f64, v_pw: f64, m: &mut Moments) -> f64 {
        // TR-BDF2 (L-stable, second order) on the charge form
        //   d(C·v − q_bc)/dt = I_src − i_C,   d(q_be + q_bc)/dt = (V_drive − v_b)/R_b − i_B,
        // with step control from the scheme's embedded error estimate.
        const GAMMA: f64 = 2.0 - std::f64::consts::SQRT_2;
        const RTOL_V: f64 = 1e-2;
        const RTOL_B: f64 = 3e-3;
        // Absolute floors: 0.2 mV on the capacitor (≈ 0.01 % of the ramp), 2 mV on the
        // base.
        const ATOL_V: f64 = 1e-3;
        const ATOL_B: f64 = 2e-3;
        let mut t = a;
        let c = self.p.ct + self.p.c_stray;
        let rb = self.p.r_base_reset + self.q.rb;
        let vd = if self.drive { self.p.v_timer_high } else { 0.0 };
        let sys = ActiveSystem { c, rb, vd };
        // The device at the start of the step (the previous step's end point).
        let mut n0 = self.node(&sys, (self.v, self.vb));
        while t < b {
            let dt = self.dt_active.min(b - t);
            let x0 = (self.v, self.vb);
            let (q0, f0) = (n0.q, n0.f);
            // Trapezoidal stage to t + γh.
            let k1 = 0.5 * GAMMA * dt;
            let r1 = (q0.0 + k1 * f0.0, q0.1 + k1 * f0.1);
            // Predictors: extrapolate the last step's rate, then the first stage.
            let pg = (
                (GAMMA * dt).mul_add(self.rate.0, x0.0),
                (GAMMA * dt).mul_add(self.rate.1, x0.1),
            );
            let Some(xg) = self.implicit_solve(&sys, pg, r1, k1) else {
                self.dt_active = (dt * 0.25).max(1e-13);
                continue;
            };
            let ng = self.node(&sys, xg);
            let (qg, fg) = (ng.q, ng.f);
            // BDF2 stage to t + h.
            let w = 1.0 / (GAMMA * (2.0 - GAMMA));
            let w0 = (1.0 - GAMMA).powi(2) * w;
            let k2 = (1.0 - GAMMA) / (2.0 - GAMMA) * dt;
            let r2 = (w.mul_add(qg.0, -(w0 * q0.0)), w.mul_add(qg.1, -(w0 * q0.1)));
            let p1 = (x0.0 + (xg.0 - x0.0) / GAMMA, x0.1 + (xg.1 - x0.1) / GAMMA);
            let Some(x1) = self.implicit_solve(&sys, p1, r2, k2) else {
                self.dt_active = (dt * 0.25).max(1e-13);
                continue;
            };
            let n1 = self.node(&sys, x1);
            let f1 = n1.f;
            // Embedded error estimate (Hosea & Shampine 1996), in charge units, scaled to
            // volts by the node capacitances.
            let ke = (-3.0 * GAMMA).mul_add(GAMMA, 4.0 * GAMMA - 2.0) / (6.0 * (2.0 - GAMMA)) * dt;
            let e0 = ke * (f0.0 / GAMMA - fg.0 / (GAMMA * (1.0 - GAMMA)) + f1.0 / (1.0 - GAMMA));
            let e1 = ke * (f0.1 / GAMMA - fg.1 / (GAMMA * (1.0 - GAMMA)) + f1.1 / (1.0 - GAMMA));
            let (op, ch) = (n1.op, n1.ch);
            let ev = (e0 / c).abs() / RTOL_V.mul_add(x1.0.abs(), ATOL_V);
            let eb = (e1 / (ch.cbe + ch.cbc + 1e-12)).abs() / RTOL_B.mul_add(x1.1.abs(), ATOL_B);
            let err = ev.max(eb);
            if err > 1.0 && dt > 1e-12 {
                self.dt_active = dt * (0.9 / err.cbrt()).clamp(0.1, 0.5);
                continue;
            }
            self.trap(t, t + dt, x0.0, x1.0, v_pw, m);
            (self.v, self.vb) = x1;
            self.rate = ((x1.0 - x0.0) / dt, (x1.1 - x0.1) / dt);
            t += dt;
            self.dt_active = (dt * (0.8 / err.max(1e-6).cbrt()).min(2.0)).min(1e-5);
            // Turned off: drive low, base discharged, collector current negligible.
            if !self.drive && self.vb < 0.35 && op.ic.abs() < 1e-4 * n1.i_src.abs().max(1e-7) {
                self.active = false;
                self.vb = 0.0;
                break;
            }
            n0 = n1;
        }
        t
    }

    /// The device, the source and the node charges and flows at `(v, v_b)`.
    #[inline]
    fn node(&self, s: &ActiveSystem, (v, vb): (f64, f64)) -> Node {
        let op = self.q.eval(vb, vb - v, self.vt);
        let ch = self.q.charges_with(&self.jn, vb, vb - v, &op);
        let (is, _) = self.i_src(v);
        Node {
            q: (s.c.mul_add(v, -ch.qbc), ch.qbe + ch.qbc),
            f: (is - op.ic, (s.vd - vb) / s.rb - op.ib),
            op,
            ch,
            i_src: is,
        }
    }

    /// Solves `Q(x) − k·F(x) = r` by Newton from `x`.
    fn implicit_solve(
        &self,
        s: &ActiveSystem,
        (mut v, mut vb): (f64, f64),
        r: (f64, f64),
        k: f64,
    ) -> Option<(f64, f64)> {
        for _ in 0..40 {
            let (vbe, vbc) = (vb, vb - v);
            let op = self.q.eval(vbe, vbc, self.vt);
            let ch = self.q.charges_with(&self.jn, vbe, vbc, &op);
            let (is, dis) = self.i_src(v);
            let [g0, g1, g2, g3] = op.gcc;
            // Residuals divided by k (currents), as in a backward-Euler step.
            let f1 = (s.c.mul_add(v, -ch.qbc) - r.0) / k + op.ic - is;
            let f2 = (vd_term(s, vb) - op.ib) - (ch.qbe + ch.qbc - r.1) / k;
            let j11 = s.c / k - g1 + ch.cbc / k - dis;
            let j12 = g0 + g1 - ch.cbc / k;
            let j21 = g3 + ch.cbc / k;
            let j22 = -1.0 / s.rb - (g2 + g3) - ch.cbe / k - ch.cbc / k;
            let det = j11.mul_add(j22, -(j12 * j21));
            if !det.is_finite() || det == 0.0 {
                return None;
            }
            let dv = (-f1 * j22 + f2 * j12) / det;
            let dvb = (-f2 * j11 + f1 * j21) / det;
            if !dv.is_finite() || !dvb.is_finite() {
                return None;
            }
            v += dv.clamp(-0.5, 0.5);
            vb += dvb.clamp(-0.1, 0.1);
            // Quadratic convergence: the next correction would be ~1e-12 V.
            if dv.abs() < 1e-6 && dvb.abs() < 1e-6 {
                return Some((v, vb));
            }
        }
        None
    }
}

/// The reset network evaluated at one state.
#[derive(Debug, Clone, Copy)]
struct Node {
    /// Node charges `(C·v − q_bc, q_be + q_bc)`.
    q: (f64, f64),
    /// Their rates of change.
    f: (f64, f64),
    op: BjtOp,
    ch: BjtCharge,
    /// Charging current into the node.
    i_src: f64,
}

/// Fixed quantities of the reset network during one active stretch.
#[derive(Debug, Clone, Copy)]
struct ActiveSystem {
    c: f64,
    rb: f64,
    vd: f64,
}

#[inline]
fn vd_term(s: &ActiveSystem, vb: f64) -> f64 {
    (s.vd - vb) / s.rb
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
        let want = i * (1.0 + 0.5 * (v1 + v2) / 60.0) / c.c_free();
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
}
