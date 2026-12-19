//! The waveform converter's reset network: the 2N3904 whose collector discharges the
//! timing capacitor, its base driven from a DSP timer pin through 8.2 k, and the mirror
//! current that keeps charging the capacitor meanwhile.
//!
//! State `x = (v, v_b)` (collector = capacitor voltage, base voltage); charge form
//!
//! ```text
//! d(C·v − q_bc)/dt      = I_src(v) − i_C
//! d(q_be + q_bc)/dt     = (V_drive − v_b)/R_b − i_B
//! ```
//!
//! with the Gummel–Poon currents and charges of [`crate::bjt`].
//!
//! This module holds the equations and an accurate adaptive integrator (Radau IIA,
//! order 5, step-doubling error control, dense cubic output through the stage points):
//! run at tight tolerances it gives the converged trajectory from which the reset tables
//! of [`crate::reset_table`] are built and against which they are checked.

use crate::bjt::{BjtCharge, BjtModel, BjtOp, Junctions};
use crate::physics::logistic;
use bluebox_math::Det as _;

/// The reset network of one converter at one temperature.
#[derive(Debug, Clone, Copy)]
pub struct ResetNetwork {
    q: BjtModel,
    jn: Junctions,
    vt: f64,
    /// `C_T + C_stray`, F.
    c: f64,
    /// External plus internal base resistance, Ω.
    rb: f64,
    /// Timer pin high level, V.
    v_high: f64,
    /// Mirror Early voltage, V.
    va: f64,
    /// Upper compliance of the CT current source, V.
    v_comp: f64,
    /// CT current with R_T open, A.
    i_os: f64,
}

/// Network state: collector (capacitor) and base voltages, V.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    /// Collector voltage, V.
    pub v: f64,
    /// Base voltage, V.
    pub vb: f64,
}

/// The network evaluated at one state.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Node {
    /// Their rates of change.
    pub f: (f64, f64),
    pub op: BjtOp,
    pub ch: BjtCharge,
    /// Charging current into the collector node.
    pub i_src: f64,
}

impl Node {
    /// `(dv/dt, dv_b/dt)`: the charge rates through the node capacitance matrix.
    pub fn rates(&self, c: f64) -> (f64, f64) {
        let (cbe, cbc) = (self.ch.cbe, self.ch.cbc);
        // dq0 = (C + cbc)·dv − cbc·dvb;  dq1 = −cbc·dv + (cbe + cbc)·dvb.
        let (a, b, d) = (c + cbc, -cbc, cbe + cbc);
        let det = a.mul_add(d, -(b * b));
        (
            d.mul_add(self.f.0, -(b * self.f.1)) / det,
            a.mul_add(self.f.1, -(b * self.f.0)) / det,
        )
    }
}

/// Radau IIA (3 stages) abscissae.
pub(crate) const RADAU_C: [f64; 3] = [
    0.155_051_025_721_682_2, // (4 − √6)/10
    0.644_948_974_278_317_8, // (4 + √6)/10
    1.0,
];

/// One accepted step with dense output (cubic through the step's ends and two interior
/// nodes at the Radau abscissae).
#[derive(Debug, Clone, Copy)]
pub struct Step {
    /// Start and end time, s.
    pub t: (f64, f64),
    /// States at the ends.
    pub x: (State, State),
    /// States at the interior nodes `t0 + c·h`, `c` = (4 ∓ √6)/10.
    pub mid: (State, State),
    /// `dv/dt` at the end, V/s.
    pub dv1: f64,
    /// Collector current at the end, A.
    pub ic: f64,
    /// Charging current at the end, A.
    pub i_src: f64,
}

impl Step {
    /// Lagrange weights of the four nodes at relative position `s`.
    fn weights(s: f64) -> [f64; 4] {
        let [c1, c2, _] = RADAU_C;
        [
            -(s - c1) * (s - c2) * (s - 1.0) / (c1 * c2),
            s * (s - c2) * (s - 1.0) / (c1 * (c1 - c2) * (c1 - 1.0)),
            s * (s - c1) * (s - 1.0) / (c2 * (c2 - c1) * (c2 - 1.0)),
            s * (s - c1) * (s - c2) / ((1.0 - c1) * (1.0 - c2)),
        ]
    }

    /// State at `t` inside the step.
    #[must_use]
    pub fn at(&self, t: f64) -> State {
        let s = (t - self.t.0) / (self.t.1 - self.t.0);
        let w = Self::weights(s);
        let n = [self.x.0, self.mid.0, self.mid.1, self.x.1];
        State {
            v: w.iter().zip(&n).map(|(w, n)| w * n.v).sum(),
            vb: w.iter().zip(&n).map(|(w, n)| w * n.vb).sum(),
        }
    }

    /// Collector voltage at `t` inside the step.
    #[must_use]
    pub fn v_at(&self, t: f64) -> f64 {
        self.at(t).v
    }
}

/// Error tolerances of the Radau oracle (absolute, per step).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OracleTolerance {
    /// Collector voltage, V.
    pub v: f64,
    /// Base voltage, V.
    pub vb: f64,
}

/// Radau IIA coefficient matrix.
#[allow(clippy::unreadable_literal)]
const RADAU_A: [[f64; 3]; 3] = [
    [
        0.19681547722366044,
        -0.06553542585019839,
        0.02377097434822015,
    ],
    [
        0.394_424_314_739_087_3,
        0.29207341166522846,
        -0.04154875212599793,
    ],
    [
        0.37640306270046725,
        0.512_485_826_188_421_6,
        0.1111111111111111,
    ],
];

/// Solves the dense system `a·x = b` (in place) by Gaussian elimination with partial
/// pivoting. Returns `false` if singular.
fn solve6(a: &mut [[f64; 6]; 6], b: &mut [f64; 6]) -> bool {
    for k in 0..6 {
        let p = (k..6)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap_or(k);
        if a[p][k] == 0.0 || !a[p][k].is_finite() {
            return false;
        }
        a.swap(k, p);
        b.swap(k, p);
        for i in k + 1..6 {
            let f = a[i][k] / a[k][k];
            let pivot_row = a[k];
            for (aij, akj) in a[i][k..].iter_mut().zip(&pivot_row[k..]) {
                *aij -= f * akj;
            }
            b[i] -= f * b[k];
        }
    }
    for k in (0..6).rev() {
        let s: f64 = (k + 1..6).map(|j| a[k][j] * b[j]).sum();
        b[k] = (b[k] - s) / a[k][k];
    }
    true
}

impl ResetNetwork {
    /// The network of a converter with timing capacitance `c` (C_T + stray), base
    /// resistor `r_base`, timer high level `v_high`, mirror Early voltage `va`, source
    /// compliance `v_comp` and offset current `i_os`, with transistor `q` (already at
    /// temperature) at thermal voltage `vt`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q: BjtModel,
        vt: f64,
        c: f64,
        r_base: f64,
        v_high: f64,
        va: f64,
        v_comp: f64,
        i_os: f64,
    ) -> Self {
        Self {
            q,
            jn: q.junctions(),
            vt,
            c,
            rb: r_base + q.rb,
            v_high,
            va,
            v_comp,
            i_os,
        }
    }

    /// The transistor model (at temperature).
    #[must_use]
    pub const fn transistor(&self) -> &BjtModel {
        &self.q
    }

    /// `C_T + C_stray`, F.
    #[must_use]
    pub const fn capacitance(&self) -> f64 {
        self.c
    }

    /// Thermal voltage, V.
    #[must_use]
    pub const fn vt(&self) -> f64 {
        self.vt
    }

    /// Charging current and its derivative at `v` for mirror current `i0` (at `v = 0`).
    #[inline]
    #[must_use]
    pub fn i_src(&self, i0: f64, v: f64) -> (f64, f64) {
        let k = 1.0 + v / self.va;
        let x = (self.v_comp - v) / 0.05;
        let comp = logistic(x);
        let dcomp = -comp * (1.0 - comp) / 0.05;
        let i = i0 * k * comp + self.i_os;
        let di = i0 * (comp / self.va + k * dcomp);
        (i, di)
    }

    /// Fast charging current at `v` for [`crate::precision::Precision::Fast`] (uses
    /// [`crate::physics::fast_logistic`] with no `libm::exp` call).
    #[inline]
    #[must_use]
    pub(crate) fn i_src_fast(&self, i0: f64, v: f64) -> f64 {
        let k = 1.0 + v / self.va;
        let comp = crate::physics::fast_logistic((self.v_comp - v) * 20.0);
        (i0 * k).mul_add(comp, self.i_os)
    }

    /// Base–collector depletion charge at junction voltage `vbc`, C.
    #[must_use]
    pub fn q_bc_depletion(&self, vbc: f64) -> f64 {
        self.jn.bc.depletion(vbc).0
    }

    /// Collector-node charge `C·v − q_bc(−v)` and capacitance with the base at 0 V and
    /// the collector at `v` (the free-run state), C and F.
    #[must_use]
    pub fn collector_charge(&self, v: f64) -> (f64, f64) {
        let (q, c) = self.jn.bc.depletion(-v);
        (self.c.mul_add(v, -q), self.c + c)
    }

    /// Base voltage at which the base resistor carries the collector junction's
    /// displacement current while the collector moves at `dv` (transistor off), V.
    #[must_use]
    pub fn base_quasi_static(&self, v: f64, dv: f64) -> f64 {
        self.rb * self.jn.bc.depletion(-v).1 * dv
    }

    /// Collector voltage with the base at 0 V that holds the same collector-node charge
    /// `C·v − q_bc` as `x` (the hand-off to the free-run model), V.
    #[must_use]
    pub fn handoff(&self, x: State) -> f64 {
        // Solve C·u − q_bc(−u) = C·v − q_bc(v_b − v) by Newton (two steps suffice: the
        // junction is a 4e-4 perturbation of C).
        let target = self.c.mul_add(x.v, -self.jn.bc.depletion(x.vb - x.v).0);
        let mut u = x.v;
        for _ in 0..3 {
            let (q, c) = self.jn.bc.depletion(-u);
            u -= (self.c.mul_add(u, -q) - target) / (self.c + c);
        }
        u
    }

    /// The device, source, charges and flows at `x`.
    #[inline]
    pub(crate) fn node(&self, i0: f64, vd: f64, x: State) -> Node {
        let op = self.q.eval(x.vb, x.vb - x.v, self.vt);
        let ch = self.q.charges_with(&self.jn, x.vb, x.vb - x.v, &op);
        let (is, _) = self.i_src(i0, x.v);
        Node {
            f: (is - op.ic, (vd - x.vb) / self.rb - op.ib),
            op,
            ch,
            i_src: is,
        }
    }

    /// Drive level for timer state `high`, V.
    #[must_use]
    pub const fn drive(&self, high: bool) -> f64 {
        if high { self.v_high } else { 0.0 }
    }

    /// Capacitance matrix `∂Q/∂x` and flow Jacobian `∂F/∂x` at `x`, with `Q` and `F`.
    #[allow(clippy::type_complexity)]
    fn jacobians(
        &self,
        i0: f64,
        vd: f64,
        x: State,
    ) -> ([f64; 2], [f64; 2], [[f64; 2]; 2], [[f64; 2]; 2]) {
        let (vbe, vbc) = (x.vb, x.vb - x.v);
        let op = self.q.eval(vbe, vbc, self.vt);
        let ch = self.q.charges_with(&self.jn, vbe, vbc, &op);
        let (is, dis) = self.i_src(i0, x.v);
        let [g0, g1, g2, g3] = op.gcc;
        let q = [self.c.mul_add(x.v, -ch.qbc), ch.qbe + ch.qbc];
        let f = [is - op.ic, (vd - x.vb) / self.rb - op.ib];
        let m = [[self.c + ch.cbc, -ch.cbc], [-ch.cbc, ch.cbe + ch.cbc]];
        let g = [[dis + g1, -(g0 + g1)], [g3, -1.0 / self.rb - g2 - g3]];
        (q, f, m, g)
    }

    /// One Radau IIA step of length `h` from `x0`: the three stage states (the last is
    /// the end point), or `None` if Newton fails.
    fn radau_step(&self, i0: f64, vd: f64, x0: State, h: f64) -> Option<[State; 3]> {
        let (q0, f0, _, _) = self.jacobians(i0, vd, x0);
        // Start from the explicit Euler predictor in charge space mapped through the
        // initial capacitance matrix (cheap and adequate for the small oracle steps).
        let mut xs = [x0; 3];
        for it in 0..50 {
            let ev = xs.map(|x| self.jacobians(i0, vd, x));
            let mut jac = [[0.0; 6]; 6];
            let mut r = [0.0; 6];
            for i in 0..3 {
                for k in 0..2 {
                    let mut acc = ev[i].0[k] - q0[k];
                    for j in 0..3 {
                        acc -= h * RADAU_A[i][j] * ev[j].1[k];
                    }
                    r[2 * i + k] = -acc;
                    for j in 0..3 {
                        for l in 0..2 {
                            let mut v = -h * RADAU_A[i][j] * ev[j].3[k][l];
                            if i == j {
                                v += ev[i].2[k][l];
                            }
                            jac[2 * i + k][2 * j + l] = v;
                        }
                    }
                }
            }
            let _ = f0;
            if !solve6(&mut jac, &mut r) {
                return None;
            }
            let mut big = 0.0f64;
            for i in 0..3 {
                let (dv, dvb) = (r[2 * i], r[2 * i + 1]);
                if !dv.is_finite() || !dvb.is_finite() {
                    return None;
                }
                xs[i].v += dv.clamp(-0.5, 0.5);
                xs[i].vb += dvb.clamp(-0.1, 0.1);
                big = big.max(dv.abs()).max(dvb.abs());
            }
            if big < 1e-15 || (it > 3 && big < 4e-15) {
                return Some(xs);
            }
        }
        None
    }

    /// Adaptive Radau IIA (order 5, step-doubling error control) from `t0` to `t1`
    /// with constant drive `high` and mirror current `i0`, starting from `x` with trial
    /// step `dt` (both updated). Every accepted step goes to `sink` with its dense
    /// output; integration stops early when `sink` returns `false`. Returns the time
    /// reached.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_oracle(
        &self,
        i0: f64,
        high: bool,
        x: &mut State,
        t0: f64,
        t1: f64,
        dt: &mut f64,
        tol: &OracleTolerance,
        mut sink: impl FnMut(&Step) -> bool,
    ) -> f64 {
        let vd = self.drive(high);
        let mut t = t0;
        while t < t1 {
            let h = dt.min(t1 - t);
            let x0 = *x;
            let big = self.radau_step(i0, vd, x0, h);
            let a = self.radau_step(i0, vd, x0, 0.5 * h);
            let b = a.and_then(|a| self.radau_step(i0, vd, a[2], 0.5 * h).map(|b| (a, b)));
            let (Some(big), Some((a, b))) = (big, b) else {
                *dt = 0.25 * h;
                continue;
            };
            let ev = ((b[2].v - big[2].v) / 31.0).abs() / tol.v;
            let eb = ((b[2].vb - big[2].vb) / 31.0).abs() / tol.vb;
            let err = ev.max(eb);
            if err > 1.0 && h > 1e-15 {
                *dt = h * (0.9 * err.det_powf(-1.0 / 6.0)).clamp(0.2, 0.7);
                continue;
            }
            for (s0, st) in [(x0, a), (a[2], b)] {
                let tt = t;
                let n1 = self.node(i0, vd, st[2]);
                let step = Step {
                    t: (tt, tt + 0.5 * h),
                    x: (s0, st[2]),
                    mid: (st[0], st[1]),
                    dv1: n1.rates(self.c).0,
                    ic: n1.op.ic,
                    i_src: n1.i_src,
                };
                t += 0.5 * h;
                *x = st[2];
                if !sink(&step) {
                    return t;
                }
            }
            // The last half step must land exactly on the target.
            if (t1 - t).abs() < 1e-18 {
                t = t1;
            }
            *dt = h * (0.9 * err.max(1e-12).det_powf(-1.0 / 6.0)).min(3.0);
        }
        t
    }
}

#[cfg(test)]
// Exact comparisons check values that are copied, not computed.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::bjt::Q2N3904;
    use crate::physics::{T_NOM_SPICE, thermal_voltage};

    const C: f64 = 10.1e-9;

    fn net() -> ResetNetwork {
        ResetNetwork::new(
            Q2N3904,
            thermal_voltage(T_NOM_SPICE),
            C,
            8200.0,
            3.3,
            100.0,
            9.0,
            1e-9,
        )
    }

    fn tol() -> OracleTolerance {
        OracleTolerance { v: 1e-10, vb: 1e-8 }
    }

    #[test]
    fn accessors_and_drive() {
        let n = net();
        assert_eq!(n.capacitance(), C);
        assert_eq!(n.vt(), thermal_voltage(T_NOM_SPICE));
        assert_eq!(*n.transistor(), Q2N3904);
        assert_eq!(n.drive(true), 3.3);
        assert_eq!(n.drive(false), 0.0);
    }

    #[test]
    fn source_current_has_early_slope_and_compliance() {
        let n = net();
        let i0 = 1e-4;
        let (i, di) = n.i_src(i0, 0.0);
        assert!((i - (i0 + 1e-9)).abs() < 1e-15, "{i}");
        assert!((di - i0 / 100.0).abs() < 1e-12, "Early slope at 0 V: {di}");
        for v in [0.5, 2.0, 5.0, 8.9, 9.0, 9.1] {
            let h = 1e-6;
            let fd = (n.i_src(i0, v + h).0 - n.i_src(i0, v - h).0) / (2.0 * h);
            assert!(
                (fd - n.i_src(i0, v).1).abs() <= 1e-6 * fd.abs().max(1e-9),
                "{v}"
            );
        }
        // Well above the compliance only the offset current is left.
        assert!((n.i_src(i0, 10.0).0 - 1e-9).abs() < 1e-12);
        assert!((n.i_src(i0, 9.0).0 - (0.5 * i0 * 1.09 + 1e-9)).abs() < 1e-12);
    }

    #[test]
    fn handoff_is_the_identity_with_the_base_at_ground() {
        let n = net();
        for v in [0.05, 1.0, 2.5, 7.0] {
            let u = n.handoff(State { v, vb: 0.0 });
            assert!((u - v).abs() < 1e-14, "{v}: {u}");
            // Collector charge is the integral of the node capacitance.
            let h = 1e-6;
            let fd = (n.collector_charge(v + h).0 - n.collector_charge(v - h).0) / (2.0 * h);
            assert!((fd - n.collector_charge(v).1).abs() < 1e-9 * fd);
            assert!(n.collector_charge(v).1 > C, "junction adds capacitance");
        }
        // A raised base stores charge on the collector junction: the hand-off moves.
        let raised = n.handoff(State { v: 1.0, vb: 0.6 });
        assert!(raised != 1.0 && (raised - 1.0).abs() < 1e-3, "{raised}");
        assert!((n.q_bc_depletion(0.0)).abs() < 1e-18);
        assert!(n.q_bc_depletion(-5.0) < 0.0);
        // Base voltage carrying the junction's displacement current through R_b.
        let vb = n.base_quasi_static(2.0, 1e5);
        let cj = n.collector_charge(2.0).1 - C;
        assert!(
            (vb - (8200.0 + Q2N3904.rb) * cj * 1e5).abs() < 1e-15,
            "{vb}"
        );
    }

    #[test]
    fn free_run_charges_at_i_over_c() {
        let n = net();
        let i0 = 2e-5;
        let mut x = State { v: 0.2, vb: 0.0 };
        let mut dt = 1e-8;
        let mut steps = Vec::new();
        let t = n.integrate_oracle(i0, false, &mut x, 0.0, 50e-6, &mut dt, &tol(), |s| {
            steps.push(*s);
            true
        });
        assert_eq!(t, 50e-6);
        let dv = x.v - 0.2;
        let want = i0 * 50e-6 / C;
        assert!((dv / want - 1.0).abs() < 0.02, "{dv} vs {want}");
        // Dense output passes through the step ends and is continuous across steps.
        for w in steps.windows(2) {
            assert_eq!(w[0].t.1, w[1].t.0);
            assert_eq!(w[0].x.1, w[1].x.0);
        }
        for s in &steps {
            let a = s.at(s.t.0);
            let b = s.at(s.t.1);
            assert!((a.v - s.x.0.v).abs() < 1e-12 && (b.v - s.x.1.v).abs() < 1e-12);
            let tm = 0.5 * (s.t.0 + s.t.1);
            let vm = s.v_at(tm);
            assert!(vm >= s.x.0.v.min(s.x.1.v) - 1e-9 && vm <= s.x.0.v.max(s.x.1.v) + 1e-9);
            assert!(s.ic.abs() < 1e-9, "transistor off: {}", s.ic);
            assert!((s.dv1 - s.i_src / C).abs() < 0.01 * s.dv1);
        }
    }

    #[test]
    fn driven_base_discharges_the_capacitor() {
        let n = net();
        let mut x = State { v: 2.5, vb: 0.0 };
        let mut dt = 1e-10;
        let mut peak_ic = 0.0f64;
        n.integrate_oracle(1e-5, true, &mut x, 0.0, 2e-6, &mut dt, &tol(), |s| {
            peak_ic = peak_ic.max(s.ic);
            true
        });
        assert!(
            x.v < 0.05,
            "saturated switch holds the capacitor low: {}",
            x.v
        );
        assert!(
            x.vb > 0.5 && x.vb < 0.9,
            "base clamps at a junction drop: {}",
            x.vb
        );
        assert!(peak_ic > 1e-3, "{peak_ic}");
        // Release: the base discharges and the ramp starts again.
        let v_low = x.v;
        n.integrate_oracle(1e-5, false, &mut x, 2e-6, 12e-6, &mut dt, &tol(), |_| true);
        assert!(x.v > v_low, "{} vs {v_low}", x.v);
        assert!(x.vb.abs() < 0.1, "{}", x.vb);
    }

    #[test]
    fn sink_can_stop_the_integration() {
        let n = net();
        let mut x = State { v: 1.0, vb: 0.0 };
        let mut dt = 1e-9;
        let mut count = 0;
        let t = n.integrate_oracle(1e-5, false, &mut x, 0.0, 1e-3, &mut dt, &tol(), |_| {
            count += 1;
            count < 3
        });
        assert_eq!(count, 3);
        assert!(t > 0.0 && t < 1e-3);
    }

    #[test]
    fn node_rates_solve_the_capacitance_matrix() {
        let n = net();
        let x = State { v: 1.5, vb: 0.7 };
        let node = n.node(1e-4, 3.3, x);
        let (dv, dvb) = node.rates(C);
        let (cbe, cbc) = (node.ch.cbe, node.ch.cbc);
        // M·[dv, dvb] = f.
        let r0 = (C + cbc).mul_add(dv, -cbc * dvb) - node.f.0;
        let r1 = (-cbc).mul_add(dv, (cbe + cbc) * dvb) - node.f.1;
        assert!(r0.abs() < 1e-12 * node.f.0.abs().max(1e-9), "{r0}");
        assert!(r1.abs() < 1e-12 * node.f.1.abs().max(1e-9), "{r1}");
    }

    #[test]
    fn dense_solver() {
        let mut a = [[0.0; 6]; 6];
        for (i, row) in a.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = if i == j {
                    4.0
                } else {
                    1.0 / (1.0 + (i + j) as f64)
                };
            }
        }
        let x = [1.0, -2.0, 3.0, 0.5, -0.25, 2.0];
        let mut b = [0.0; 6];
        for i in 0..6 {
            b[i] = (0..6).map(|j| a[i][j] * x[j]).sum();
        }
        let mut m = a;
        assert!(solve6(&mut m, &mut b));
        for (got, want) in b.iter().zip(x) {
            assert!((got - want).abs() < 1e-13);
        }
        let mut singular = [[1.0; 6]; 6];
        assert!(!solve6(&mut singular, &mut [1.0; 6]));
        let mut nan = a;
        nan[0][0] = f64::NAN;
        nan[1][0] = f64::NAN;
        assert!(!solve6(&mut nan, &mut [0.0; 6]));
    }
}
