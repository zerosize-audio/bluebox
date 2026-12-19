//! The reset map of one waveform converter, tabulated from converged integrations.
//!
//! A reset is a pure function of three numbers: the capacitor voltage `v₀` at the
//! rising timer edge, the charging current `i₀` and the pulse width `w`. The tables
//! hold, for one unit at one temperature and one pulse width, everything the converter
//! needs from the interval between the rising edge and the hand-off `w + T_HOLD`:
//!
//! * the hand-off voltage `v_h` (the free-run voltage holding the same collector-node
//!   charge) and `∂v_h/∂w`;
//! * the hand-off's response to a step of the charging current at any time during the
//!   reset (the transistor absorbs part of a change until it lets go), for drifting
//!   control voltages;
//! * the collector voltage `v(τ)`, to place the pulse comparator's edges and the
//!   shaper's corners, and the running moments `∫₀^τ v dτ'`, `∫₀^τ τ'·v dτ'` and
//!   `∫₀^τ τ'²·v dτ'`, from which the shaped waveform's moments follow exactly on the
//!   shaper's linear pieces (the rounded corners are integrated by Gauss–Legendre on
//!   `v(τ)`).
//!
//! Every quantity is a tensor Chebyshev interpolant over cells of the `(v₀, i₀)` plane
//! (8 × 8 Chebyshev–Gauss nodes per cell), each node a Radau IIA integration of the
//! full Gummel–Poon network at 1e-13 V per step. The waveforms are stored per node in a
//! warped time: the trajectory is cut at knees that every reset has (base turn-on,
//! end of the fast discharge, the falling edge, the end of the storage time) and the
//! pieces between them are fixed fractions of the spans between knees, each a 16-term
//! Chebyshev series. Interpolating in the warped time keeps the fast features of
//! neighbouring nodes aligned, so the interpolants converge spectrally and the result
//! is a smooth (analytic) function of `v₀`, `i₀` and `w`: the same inputs give the same
//! output to the last bit, and a tiny change of the inputs makes a tiny change of the
//! output (no adaptive step sequence, no event detection in the loop).
//!
//! Cells are built lazily, the first time a reset lands in them, on all cores, and are
//! cached for the life of the process (keyed by the unit's parameters, so voices with
//! the same draw share them). Resets outside the tabulated domain go to the direct
//! integrator.

use bluebox_math::Det as _;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use crate::dco::{Shaper, Threshold};
use crate::reset::{OracleTolerance, ResetNetwork, State, Step};

/// Delay from the falling timer edge to the hand-off to the free-run model, s. The
/// transistor has stopped conducting (collector current below 1e-10 A, base relaxed)
/// about 1.2 µs after the falling edge.
pub const T_HOLD: f64 = 2e-6;
/// Pulse widths within half of this of a table's width use that table (with the
/// first-order correction `∂v_h/∂w`), s.
pub const W_QUANTUM: f64 = 1e-10;
/// Finite-difference step for `∂v_h/∂w`, s.
const DW: f64 = 1e-10;
/// Per-step error tolerance of the node integrations.
const BUILD_TOL: OracleTolerance = OracleTolerance {
    v: 1e-13,
    vb: 1e-10,
};

/// Cell edges in `v₀` (narrow at low voltage, where the transistor goes from
/// saturating at once to discharging the capacitor in the active region first), V.
const V0_EDGES: [f64; 21] = [
    0.2, 0.27, 0.36, 0.48, 0.64, 0.85, 1.1, 1.4, 1.75, 2.15, 2.6, 3.1, 3.6, 4.1, 4.6, 5.1, 5.6,
    6.1, 6.6, 7.1, 7.6,
];
/// Cell edges in `i₀`, A.
const I0_EDGES: [f64; 3] = [0.0, 4e-5, 6e-4];

/// Chebyshev nodes per cell axis.
const N: usize = 8;
const NN: usize = N * N;
/// Chebyshev terms per waveform segment.
const NC: usize = 16;
/// Waveform segments, and their boundaries.
const NSEG: usize = 21;
const NB: usize = NSEG + 1;

// Scalars per node.
const S_TA: usize = 0;
const S_TB: usize = 1;
const S_TR: usize = 2;
const S_VH: usize = 3;
const S_DVDW: usize = 4;
const S_TMAX: usize = 5;
const S_VMAX: usize = 6;
const S_TMIN: usize = 7;
const S_VMIN: usize = 8;
const S_VEND: usize = 9;
const S_VSLOW: usize = 10;
const NSCAL: usize = 11;

/// Chebyshev terms of the current-step response before the falling edge, and after it.
const NK0: usize = 8;
const NK1: usize = 6;
/// Span after the falling edge over which a current step's effect differs from plain
/// charging (the transistor's storage time and turn-off), s.
pub(crate) const T_KERNEL: f64 = 0.5e-6;
/// Relative finite-difference step of the charging current for the step response.
const DI_REL: f64 = 1e-3;

/// Layout of a node's components: scalars, the voltage at the segment boundaries, the
/// current-step response, `∫ v dτ`, `∫ τ·v dτ`, `∫ τ²·v dτ` and `∫ τ³·v dτ` up to each
/// segment, the voltage series.
const F_BOUNDS: usize = NSCAL;
const F_K: usize = F_BOUNDS + NB;
const F_P: usize = F_K + NK0 + NK1;
const F_V: usize = F_P + 4 * NB;
const NFULL: usize = F_V + NSEG * NC;

/// Collector voltage that marks the end of the fast discharge (fraction of `v₀`,
/// saturating at 0.2 V), V.
fn discharge_mark(v0: f64) -> f64 {
    0.2 * v0 / (0.4 + v0)
}

/// Segment boundaries for knees `(t_a, t_b, t_r)` and pulse width `w`.
fn breakpoints(ta: f64, tb: f64, tr: f64, w: f64) -> [f64; NB] {
    let mut bp = [0.0; NB];
    let mut n = 0;
    let mut push = |t: f64| {
        bp[n] = t;
        n += 1;
    };
    push(0.0);
    push(0.5 * ta);
    for f in [0.0f64, 0.03, 0.1, 0.3, 0.55, 0.75, 0.9] {
        push(f.mul_add(tb - ta, ta));
    }
    for f in [0.0f64, 0.01, 0.04, 0.12, 0.35] {
        push(f.mul_add(w - tb, tb));
    }
    for f in [0.0f64, 0.5, 0.9] {
        push(f.mul_add(tr - w, w));
    }
    for o in [0.0, 30e-9, 100e-9, 300e-9] {
        push(tr + o);
    }
    push(w + T_HOLD);
    bp
}

/// Chebyshev–Gauss node `k` of `n` on [−1, 1].
fn cheb_node(k: usize, n: usize) -> f64 {
    (PI * (k as f64 + 0.5) / n as f64).det_cos()
}

/// Chebyshev coefficients from values at the `n` Chebyshev–Gauss nodes.
fn cheb_coeffs(vals: &[f64], out: &mut [f64]) {
    let n = vals.len();
    for (j, o) in out.iter_mut().enumerate() {
        let s: f64 = vals
            .iter()
            .enumerate()
            .map(|(k, v)| v * (PI * j as f64 * (k as f64 + 0.5) / n as f64).det_cos())
            .sum();
        *o = s * 2.0 / n as f64 * if j == 0 { 0.5 } else { 1.0 };
    }
}

/// Clenshaw evaluation of a Chebyshev series at `x`.
fn clenshaw(c: &[f64], x: f64) -> f64 {
    let (mut b1, mut b2) = (0.0, 0.0);
    for &ck in c[1..].iter().rev() {
        let t = (2.0 * x).mul_add(b1, ck - b2);
        b2 = b1;
        b1 = t;
    }
    x.mul_add(b1, c[0] - b2)
}

/// Chebyshev coefficients of the derivative (in `x`) of a series, by the standard
/// backward recurrence.
fn derivative(c: &[f64; NC]) -> [f64; NC - 1] {
    let mut d = [0.0; NC];
    for k in (1..NC).rev() {
        let next = if k + 1 < NC { d[k + 1] } else { 0.0 };
        d[k - 1] = (2.0 * k as f64).mul_add(c[k], next);
    }
    d[0] *= 0.5;
    std::array::from_fn(|k| d[k])
}

/// Antiderivatives of a segment's series `p(x)`, `x·p(x)`, `x²·p(x)` and `x³·p(x)`, zero
/// at `x = −1`.
fn antiderivatives(c: &[f64; NC]) -> Antiderivatives {
    let xc: [f64; NC + 1] = times_x(c);
    let x2c: [f64; NC + 2] = times_x(&xc);
    let x3c: [f64; NC + 3] = times_x(&x2c);
    (
        integrate_series(c),
        integrate_series(&xc),
        integrate_series(&x2c),
        integrate_series(&x3c),
    )
}

/// The antiderivatives of `p`, `x·p`, `x²·p` and `x³·p` (see [`antiderivatives`]).
type Antiderivatives = ([f64; NC + 1], [f64; NC + 2], [f64; NC + 3], [f64; NC + 4]);

/// Running or segment moments `(∫ w, ∫ τ·w, ∫ τ²·w, ∫ τ³·w)`.
type MomentQuad = (f64, f64, f64, f64);

/// Chebyshev coefficients of `x·Σ c_k T_k`, one term longer than `c`.
fn times_x<const M: usize, const L: usize>(c: &[f64; M]) -> [f64; L] {
    debug_assert_eq!(L, M + 1);
    // x·T_k = (T_{k+1} + T_{|k−1|}) / 2.
    let mut xc = [0.0; L];
    for (k, &ck) in c.iter().enumerate() {
        xc[k + 1] += 0.5 * ck;
        xc[k.abs_diff(1)] += 0.5 * ck;
    }
    xc
}

/// Chebyshev coefficients of `∫₋₁ˣ Σ c_k T_k`, one term longer than `c`.
fn integrate_series<const M: usize, const L: usize>(c: &[f64; M]) -> [f64; L] {
    debug_assert_eq!(L, M + 1);
    let at = |k: usize| if k < M { c[k] } else { 0.0 };
    let mut out = [0.0; L];
    for (k, o) in out.iter_mut().enumerate().skip(1) {
        let lower = if k == 1 { 2.0 * at(0) } else { at(k - 1) };
        *o = (lower - at(k + 1)) / (2.0 * k as f64);
    }
    // Zero at x = −1, where T_k = (−1)^k.
    out[0] = -out
        .iter()
        .enumerate()
        .skip(1)
        .map(|(k, o)| if k % 2 == 0 { *o } else { -*o })
        .sum::<f64>();
    out
}

/// `∫ v dτ`, `∫ τ·v dτ`, `∫ τ²·v dτ` and `∫ τ³·v dτ` over `[a, τ(x)]` of a segment
/// `[a, b]` with the series' antiderivatives `ad` (τ = m + h·x).
fn segment_moments(ad: &Antiderivatives, a: f64, b: f64, x: f64) -> (f64, f64, f64, f64) {
    let (m, h) = (0.5 * (a + b), 0.5 * (b - a));
    let (j0, j1, j2, j3) = (
        clenshaw(&ad.0, x),
        clenshaw(&ad.1, x),
        clenshaw(&ad.2, x),
        clenshaw(&ad.3, x),
    );
    let m2 = m * m;
    (
        h * j0,
        h * (m * j0).mul_add(1.0, h * j1),
        h * m2.mul_add(j0, h * (2.0 * m).mul_add(j1, h * j2)),
        h * (m2 * m).mul_add(
            j0,
            h * (3.0 * m2).mul_add(j1, h * (3.0 * m).mul_add(j2, h * j3)),
        ),
    )
}

/// Component `q` of a cell's tensor coefficients contracted with the tensor
/// Chebyshev basis `p` of one point (eight partial sums, so that the reduction is not
/// one long dependency chain).
fn contract(full: &[f64], p: &[f64; NN], q: usize) -> f64 {
    let c = &full[q * NN..(q + 1) * NN];
    let mut acc = [0.0; 8];
    for (cc, pc) in c.as_chunks::<8>().0.iter().zip(p.as_chunks::<8>().0) {
        for k in 0..8 {
            acc[k] = cc[k].mul_add(pc[k], acc[k]);
        }
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// `T_0(x) … T_{n−1}(x)`.
fn cheb_t(x: f64) -> [f64; N] {
    let mut t = [0.0; N];
    t[0] = 1.0;
    t[1] = x;
    for k in 2..N {
        t[k] = (2.0 * x).mul_add(t[k - 1], -t[k - 2]);
    }
    t
}

/// A converged trajectory with dense output.
struct Trajectory {
    steps: Vec<Step>,
}

impl Trajectory {
    const fn new(steps: Vec<Step>) -> Self {
        Self { steps }
    }

    fn index(&self, t: f64) -> usize {
        self.steps
            .partition_point(|s| s.t.1 < t)
            .min(self.steps.len() - 1)
    }

    fn at(&self, t: f64) -> State {
        self.steps[self.index(t)].at(t)
    }

    /// First time in `[a, b]` at which `f(state)` changes sign from its value at `a`
    /// (bisection on the dense output within the first step where it does).
    fn first_crossing(&self, a: f64, b: f64, f: impl Fn(State) -> f64) -> Option<f64> {
        let s0 = f(self.at(a)) > 0.0;
        let start = self.index(a);
        for s in &self.steps[start..] {
            if s.t.0 > b {
                break;
            }
            if (f(s.x.1) > 0.0) != s0 || (f(s.mid.0) > 0.0) != s0 || (f(s.mid.1) > 0.0) != s0 {
                let (mut lo, mut hi) = (s.t.0.max(a), s.t.1.min(b));
                if (f(s.at(hi)) > 0.0) == s0 {
                    // Crossed and came back within the step: find a point past it.
                    let mut found = None;
                    for k in 1..64 {
                        let t = lo + (hi - lo) * f64::from(k) / 64.0;
                        if (f(s.at(t)) > 0.0) != s0 {
                            found = Some(t);
                            break;
                        }
                    }
                    hi = found?;
                }
                for _ in 0..100 {
                    let m = 0.5 * (lo + hi);
                    if (f(s.at(m)) > 0.0) == s0 {
                        lo = m;
                    } else {
                        hi = m;
                    }
                }
                return Some(0.5 * (lo + hi));
            }
        }
        None
    }

    /// Extremum of `v` (maximum if `max`) on `[a, b]`: the best step node, refined by
    /// golden-section search on the neighbouring steps.
    fn extremum(&self, a: f64, b: f64, max: bool) -> (f64, f64) {
        let sign = if max { -1.0 } else { 1.0 };
        let mut best = (a, sign * self.at(a).v);
        for s in &self.steps[self.index(a)..] {
            if s.t.0 > b {
                break;
            }
            {
                let (t, x) = (s.t.1, s.x.1);
                if t <= b && sign * x.v < best.1 {
                    best = (t, sign * x.v);
                }
            }
        }
        let i = self.index(best.0);
        let lo = self.steps[i.saturating_sub(1)].t.0.max(a);
        let hi = self.steps[(i + 1).min(self.steps.len() - 1)].t.1.min(b);
        let g = |t: f64| sign * self.at(t).v;
        let (mut x0, mut x3) = (lo, hi);
        let r = 0.5 * (5f64.sqrt() - 1.0);
        let mut x1 = x3 - r * (x3 - x0);
        let mut x2 = x0 + r * (x3 - x0);
        let (mut f1, mut f2) = (g(x1), g(x2));
        for _ in 0..80 {
            if f1 < f2 {
                x3 = x2;
                x2 = x1;
                f2 = f1;
                x1 = x3 - r * (x3 - x0);
                f1 = g(x1);
            } else {
                x0 = x1;
                x1 = x2;
                f1 = f2;
                x2 = x0 + r * (x3 - x0);
                f2 = g(x2);
            }
        }
        let t = 0.5 * (x0 + x3);
        let v = self.at(t).v;
        if sign * v < best.1 {
            (t, v)
        } else {
            (best.0, sign * best.1)
        }
    }
}

/// Integrates one node and extracts its table entries, or `None` if the reset does
/// not have the expected shape (no complete discharge within the pulse, or a storage
/// time that does not end well before the hand-off).
/// Time `k` of the current-step response: Chebyshev nodes on [0, w] and on
/// [w, w + T_KERNEL], in the order of their coefficients' inputs.
fn response_time(k: usize, w: f64) -> f64 {
    let (a, b, x) = if k < NK0 {
        (0.0, w, cheb_node(k, NK0))
    } else {
        (w, w + T_KERNEL, cheb_node(k - NK0, NK1))
    };
    (0.5 * (b - a)).mul_add(x, 0.5 * (a + b))
}

/// The hand-off charge's response to a step of the current at each response time,
/// less plain charging, from the states `snaps` there (finite differences).
fn step_response(
    net: &ResetNetwork,
    i0: f64,
    w: f64,
    vh: f64,
    snaps: &[(State, f64); NK0 + NK1],
) -> [f64; NK0 + NK1] {
    let tol = BUILD_TOL;
    let end = w + T_HOLD;
    let di = DI_REL * i0.max(1e-6);
    let c_h = net.collector_charge(vh).1;
    let gain = net.i_src(1.0, vh).0 - net.i_src(0.0, vh).0;
    std::array::from_fn(|k| {
        let s = response_time(k, w);
        let (mut xp, mut dtp) = snaps[k];
        if s < w {
            net.integrate_oracle(i0 + di, true, &mut xp, s, w, &mut dtp, &tol, |_| true);
        }
        net.integrate_oracle(
            i0 + di,
            false,
            &mut xp,
            s.max(w),
            end,
            &mut dtp,
            &tol,
            |_| true,
        );
        let g = (net.handoff(xp) - vh) / di;
        g.mul_add(c_h, -(end - s) * gain)
    })
}

/// The voltage series of every segment and the running moments at the segment
/// boundaries (computed from the series themselves, so that they are consistent with
/// the within-segment moments a plan computes).
fn fill_waveform(traj: &Trajectory, bp: &[f64; NB], out: &mut [f64]) {
    let mut vv = [0.0; NC];
    let mut acc = (0.0, 0.0, 0.0, 0.0);
    for seg in 0..NSEG {
        let (a, b) = (bp[seg], bp[seg + 1]);
        for (k, v) in vv.iter_mut().enumerate() {
            *v = traj
                .at((0.5 * (b - a)).mul_add(cheb_node(k, NC), 0.5 * (a + b)))
                .v;
        }
        let o = F_V + seg * NC;
        cheb_coeffs(&vv, &mut out[o..o + NC]);
        out[F_P + seg] = acc.0;
        out[F_P + NB + seg] = acc.1;
        out[F_P + 2 * NB + seg] = acc.2;
        out[F_P + 3 * NB + seg] = acc.3;
        let c: [f64; NC] = out[o..o + NC].try_into().expect("NC coefficients");
        let m = segment_moments(&antiderivatives(&c), a, b, 1.0);
        acc = (acc.0 + m.0, acc.1 + m.1, acc.2 + m.2, acc.3 + m.3);
    }
    out[F_P + NSEG] = acc.0;
    out[F_P + NB + NSEG] = acc.1;
    out[F_P + 2 * NB + NSEG] = acc.2;
    out[F_P + 3 * NB + NSEG] = acc.3;
}

fn build_node(net: &ResetNetwork, v0: f64, i0: f64, w: f64) -> Option<Vec<f64>> {
    let tol = BUILD_TOL;
    let end = w + T_HOLD;
    let node = |k: usize| response_time(k, w);
    let mut order: [usize; NK0 + NK1] = std::array::from_fn(|k| k);
    order.sort_unstable_by(|&a, &b| node(a).total_cmp(&node(b)));
    // The base trajectory, stopping at each response time to keep the state.
    let mut x = State { v: v0, vb: 0.0 };
    let mut dt = 1e-10;
    let mut steps = Vec::with_capacity(2048);
    let mut snaps = [(State { v: 0.0, vb: 0.0 }, 0.0); NK0 + NK1];
    let mut t = 0.0;
    let mut xw = None;
    for &k in order.iter().chain(std::iter::once(&usize::MAX)) {
        let stop = if k == usize::MAX { end } else { node(k) };
        if t < w && stop >= w {
            net.integrate_oracle(i0, true, &mut x, t, w, &mut dt, &tol, |s| {
                steps.push(*s);
                true
            });
            xw = Some((x, dt));
            t = w;
        }
        let high = t < w;
        net.integrate_oracle(i0, high, &mut x, t, stop, &mut dt, &tol, |s| {
            steps.push(*s);
            true
        });
        t = stop;
        if k != usize::MAX {
            snaps[k] = (x, dt);
        }
    }
    let (xw, dtw) = xw?;
    // The falling edge a little later, for ∂v_h/∂w.
    let (mut xd, mut dtd) = (xw, dtw);
    net.integrate_oracle(i0, true, &mut xd, w, w + DW, &mut dtd, &tol, |_| true);
    net.integrate_oracle(
        i0,
        false,
        &mut xd,
        w + DW,
        w + DW + T_HOLD,
        &mut dtd,
        &tol,
        |_| true,
    );
    let tr_ok = steps.last().is_some_and(|s| (s.t.1 - end).abs() < 1e-15);
    if !tr_ok || !x.v.is_finite() || !xd.v.is_finite() {
        return None;
    }
    let vh = net.handoff(x);
    let dvdw = (net.handoff(xd) - vh) / DW;
    let resp = step_response(net, i0, w, vh, &snaps);
    let traj = Trajectory::new(steps);

    let ta = traj.first_crossing(0.0, w, |x| x.vb - 0.5)?;
    let mark = discharge_mark(v0);
    let tb = traj.first_crossing(ta, w, |x| x.v - mark)?;
    let tr = traj.first_crossing(w, end, |x| x.vb - 0.45)?;
    if !(ta < tb && tb < w - 0.05e-6 && tr > w + 0.05e-6 && tr + 0.6e-6 < end) {
        return None;
    }
    let (tmax, vmax) = traj.extremum(0.0, tb, true);
    let (tmin, vmin) = traj.extremum(tb, end, false);
    let (_, vslow) = traj.extremum(tb, end, true);
    let mut out = vec![0.0; NFULL];
    out[S_TA] = ta;
    out[S_TB] = tb;
    out[S_TR] = tr;
    out[S_VH] = vh;
    out[S_DVDW] = dvdw;
    out[S_TMAX] = tmax;
    out[S_VMAX] = vmax;
    out[S_TMIN] = tmin;
    out[S_VMIN] = vmin;
    out[S_VEND] = x.v;
    out[S_VSLOW] = vslow;
    cheb_coeffs(&resp[..NK0], &mut out[F_K..F_K + NK0]);
    cheb_coeffs(&resp[NK0..], &mut out[F_K + NK0..F_P]);
    let bp = breakpoints(ta, tb, tr, w);
    for (k, &t) in bp.iter().enumerate() {
        out[F_BOUNDS + k] = traj.at(t).v;
    }
    fill_waveform(&traj, &bp, &mut out);
    Some(out)
}

/// One cell: tensor Chebyshev coefficients of every node quantity.
#[derive(Debug)]
pub(crate) struct Cell {
    v0: (f64, f64),
    i0: (f64, f64),
    /// `NFULL` components × `NN` coefficients.
    full: Vec<f64>,
}

impl Cell {
    fn build(net: &ResetNetwork, w: f64, v0: (f64, f64), i0: (f64, f64)) -> Option<Self> {
        let at = |lo: f64, hi: f64, k: usize| {
            (0.5 * (hi - lo)).mul_add(cheb_node(k, N), 0.5 * (lo + hi))
        };
        let jobs: Vec<(usize, f64, f64)> = (0..NN)
            .map(|n| (n, at(v0.0, v0.1, n / N), at(i0.0, i0.1, n % N)))
            .collect();
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let chunk = jobs.len().div_ceil(threads);
        let mut nodes: Vec<Option<Vec<f64>>> = vec![None; NN];
        std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .chunks(chunk)
                .map(|part| {
                    scope.spawn(move || {
                        part.iter()
                            .map(|&(n, v, i)| (n, build_node(net, v, i, w)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for h in handles {
                for (n, d) in h.join().expect("reset table worker panicked") {
                    nodes[n] = d;
                }
            }
        });
        let nodes: Vec<Vec<f64>> = nodes.into_iter().collect::<Option<_>>()?;
        // Tensor transform, one component at a time.
        let transform = |q: usize, keep: usize, out: &mut [f64]| {
            let mut rows = [[0.0; N]; N];
            for (a, row) in rows.iter_mut().enumerate() {
                let vals: [f64; N] = std::array::from_fn(|b| nodes[a * N + b][q]);
                cheb_coeffs(&vals, row);
            }
            for k in 0..keep {
                let col: [f64; N] = std::array::from_fn(|a| rows[a][k]);
                let mut c = [0.0; N];
                cheb_coeffs(&col, &mut c);
                for j in 0..keep {
                    out[j * keep + k] = c[j];
                }
            }
        };
        let mut full = vec![0.0; NFULL * NN];
        for q in 0..NFULL {
            transform(q, N, &mut full[q * NN..(q + 1) * NN]);
        }
        Some(Self { v0, i0, full })
    }
}

/// The tables of one unit at one temperature and pulse width.
#[derive(Debug)]
pub(crate) struct UnitTables {
    net: ResetNetwork,
    w: f64,
    cells: Vec<OnceLock<Option<Arc<Cell>>>>,
}

/// Every unit's tables built so far.
static CACHE: LazyLock<Mutex<HashMap<String, Arc<UnitTables>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

impl UnitTables {
    /// The (shared, lazily filled) tables of the network `net` for pulse width `w`.
    pub(crate) fn get(net: &ResetNetwork, w: f64) -> Arc<Self> {
        // The parameters' shortest round-trip representations identify them exactly.
        let key = format!("{net:?}|{w:?}");
        let mut cache = CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(cache.entry(key).or_insert_with(|| {
            Arc::new(Self {
                net: *net,
                w,
                cells: (0..(V0_EDGES.len() - 1) * (I0_EDGES.len() - 1))
                    .map(|_| OnceLock::new())
                    .collect(),
            })
        }))
    }

    /// The pulse width the tables are for, s.
    pub(crate) const fn width(&self) -> f64 {
        self.w
    }

    /// The tabulated reset from `v0` at charging current `i0`, or `None` outside the
    /// tables' domain.
    pub(crate) fn plan(&self, v0: f64, i0: f64) -> Option<Plan> {
        let iv = V0_EDGES.windows(2).position(|e| v0 >= e[0] && v0 <= e[1])?;
        let ii = I0_EDGES.windows(2).position(|e| i0 >= e[0] && i0 <= e[1])?;
        let slot = &self.cells[iv * (I0_EDGES.len() - 1) + ii];
        let cell = slot
            .get_or_init(|| {
                Cell::build(
                    &self.net,
                    self.w,
                    (V0_EDGES[iv], V0_EDGES[iv + 1]),
                    (I0_EDGES[ii], I0_EDGES[ii + 1]),
                )
                .map(Arc::new)
            })
            .as_ref()?;
        Some(Plan::new(Arc::clone(cell), v0, i0, self.w))
    }

    /// Returns a plan only if the cell is already built in cache; never builds or blocks.
    pub(crate) fn plan_cached(&self, v0: f64, i0: f64) -> Option<Plan> {
        let iv = V0_EDGES.windows(2).position(|e| v0 >= e[0] && v0 <= e[1])?;
        let ii = I0_EDGES.windows(2).position(|e| i0 >= e[0] && i0 <= e[1])?;
        let cell = self.cells[iv * (I0_EDGES.len() - 1) + ii].get()?.as_ref()?;
        Some(Plan::new(Arc::clone(cell), v0, i0, self.w))
    }
}

/// Most crossings of the shaper's corner edges within one reset.
const MAX_CROSS: usize = 12;

/// Segments a plan keeps contracted.
const NCACHE: usize = 4;

/// One waveform segment of a plan, contracted.
#[derive(Debug, Clone)]
struct Segment {
    index: usize,
    v: [f64; NC],
    ad: Antiderivatives,
    prefix: (f64, f64, f64, f64),
}

/// One reset evaluated from the tables.
#[derive(Debug, Clone)]
pub(crate) struct Plan {
    cell: Arc<Cell>,
    p: [f64; NN],
    s: [f64; NSCAL],
    bp: [f64; NB],
    /// Voltage at the segment boundaries, evaluated on demand (`have` marks them).
    bounds: [f64; NB],
    have: u32,
    v0: f64,
    w: f64,
    /// The segments contracted so far (round robin).
    cache: [Option<Segment>; NCACHE],
    next_slot: usize,
    /// The current-step response's coefficients, once needed.
    kernel: Option<[f64; NK0 + NK1]>,
    /// The last moments of `v` evaluated (time, value).
    last_vm: (f64, MomentQuad),
    /// Crossings of the shaper's corner edges: time, region after it, and the running
    /// moments of `v` there.
    cross: [(f64, usize, MomentQuad); MAX_CROSS],
    n_cross: usize,
    /// Region at the rising edge.
    region0: usize,
}

impl Plan {
    fn new(cell: Arc<Cell>, v0: f64, i0: f64, w: f64) -> Self {
        let map = |x: f64, (lo, hi): (f64, f64)| ((2.0 * x - lo - hi) / (hi - lo)).clamp(-1.0, 1.0);
        let tx = cheb_t(map(v0, cell.v0));
        let ty = cheb_t(map(i0, cell.i0));
        let p: [f64; NN] = std::array::from_fn(|n| tx[n / N] * ty[n % N]);
        let s: [f64; NSCAL] = std::array::from_fn(|q| contract(&cell.full, &p, q));
        let bp = breakpoints(s[S_TA], s[S_TB], s[S_TR], w);
        Self {
            cell,
            p,
            s,
            bp,
            bounds: [0.0; NB],
            have: 0,
            v0,
            w,
            cache: Default::default(),
            next_slot: 0,
            kernel: None,
            last_vm: (f64::NAN, (0.0, 0.0, 0.0, 0.0)),
            cross: [(0.0, 0, (0.0, 0.0, 0.0, 0.0)); MAX_CROSS],
            n_cross: 0,
            region0: usize::MAX,
        }
    }

    /// The pulse width the plan is for, s.
    pub(crate) const fn width(&self) -> f64 {
        self.w
    }

    /// Hand-off voltage for the actual pulse width `w`, V.
    pub(crate) fn v_handoff(&self, w: f64) -> f64 {
        self.s[S_DVDW].mul_add(w - self.w, self.s[S_VH])
    }

    /// Hand-off time after the rising edge, s.
    pub(crate) fn t_handoff(&self) -> f64 {
        self.bp[NB - 1]
    }

    /// The hand-off charge's response to a unit step of the charging current at `s`
    /// after the rising edge, beyond plain charging `(τ_h − s)·∂I/∂i₀` (the
    /// transistor absorbs part of it until it lets go), s.
    pub(crate) fn current_response(&mut self, s: f64) -> f64 {
        let w = self.w;
        if s >= w + T_KERNEL {
            return 0.0;
        }
        let k = *self.kernel.get_or_insert_with(|| {
            std::array::from_fn(|j| contract(&self.cell.full, &self.p, F_K + j))
        });
        let (c, a, b) = if s < w {
            (&k[..NK0], 0.0, w)
        } else {
            (&k[NK0..], w, w + T_KERNEL)
        };
        clenshaw(c, ((2.0 * s.max(0.0) - a - b) / (b - a)).clamp(-1.0, 1.0))
    }

    /// Lowest collector voltage, and the highest one between the end of the fast
    /// discharge and the hand-off, V: the band in which the pulse comparator's
    /// threshold makes its edge depend on the slow parts of the waveform.
    pub(crate) fn slow_band(&self) -> (f64, f64) {
        (self.s[S_VMIN], self.s[S_VSLOW])
    }

    /// Voltage at segment boundary `k`.
    fn bound(&mut self, k: usize) -> f64 {
        if self.have & (1 << k) == 0 {
            self.bounds[k] = self.dot(F_BOUNDS + k);
            self.have |= 1 << k;
        }
        self.bounds[k]
    }

    fn segment(&self, tau: f64) -> usize {
        self.bp[1..NB - 1].partition_point(|&b| b <= tau)
    }

    fn local(&self, s: usize, tau: f64) -> f64 {
        let (a, b) = (self.bp[s], self.bp[s + 1]);
        ((2.0 * tau - a - b) / (b - a)).clamp(-1.0, 1.0)
    }

    fn dot(&self, q: usize) -> f64 {
        contract(&self.cell.full, &self.p, q)
    }

    /// Segment `s`, contracted.
    fn seg(&mut self, s: usize) -> &Segment {
        let cached = self
            .cache
            .iter()
            .position(|c| c.as_ref().is_some_and(|c| c.index == s));
        let slot = cached.unwrap_or_else(|| {
            let v: [f64; NC] = std::array::from_fn(|k| self.dot(F_V + s * NC + k));
            let ad = antiderivatives(&v);
            let prefix = (
                self.dot(F_P + s),
                self.dot(F_P + NB + s),
                self.dot(F_P + 2 * NB + s),
                self.dot(F_P + 3 * NB + s),
            );
            let k = self.next_slot;
            self.next_slot = (k + 1) % NCACHE;
            self.cache[k] = Some(Segment {
                index: s,
                v,
                ad,
                prefix,
            });
            k
        });
        self.cache[slot].as_ref().expect("filled above")
    }

    /// The voltage series of segment `s`.
    fn series(&mut self, s: usize) -> [f64; NC] {
        self.seg(s).v
    }

    /// Collector voltage `tau` after the rising edge, V.
    pub(crate) fn v_at(&mut self, tau: f64) -> f64 {
        let s = self.segment(tau);
        let x = self.local(s, tau);
        clenshaw(&self.seg(s).v, x)
    }

    /// `∫₀^τ v dτ'`, `∫₀^τ τ'·v dτ'`, `∫₀^τ τ'²·v dτ'` and `∫₀^τ τ'³·v dτ'`.
    fn v_moments(&mut self, tau: f64) -> (f64, f64, f64, f64) {
        if tau <= 0.0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        if tau.to_bits() == self.last_vm.0.to_bits() {
            return self.last_vm.1;
        }
        if tau >= self.t_handoff() {
            // The whole reset (the hand-off sample needs no waveform segment).
            return (
                self.dot(F_P + NSEG),
                self.dot(F_P + NB + NSEG),
                self.dot(F_P + 2 * NB + NSEG),
                self.dot(F_P + 3 * NB + NSEG),
            );
        }
        let s = self.segment(tau);
        let x = self.local(s, tau);
        let (a, b) = (self.bp[s], self.bp[s + 1]);
        let g = self.seg(s);
        let m = segment_moments(&g.ad, a, b, x);
        let m = (
            g.prefix.0 + m.0,
            g.prefix.1 + m.1,
            g.prefix.2 + m.2,
            g.prefix.3 + m.3,
        );
        self.last_vm = (tau, m);
        m
    }

    /// The time in `[a, b]` (a monotonic stretch starting at `v_a`) at which `v`
    /// crosses `level`.
    fn crossing(&mut self, level: f64, a: f64, b: f64, v_a: f64) -> f64 {
        self.crossing_moving(&Threshold::constant(level), a, b, v_a)
    }

    /// The time in `[a, b]` (a monotonic stretch starting at `v_a`, below or above the
    /// level throughout up to the crossing) at which `v` meets the moving `level`
    /// (`τ` from the rising edge).
    fn crossing_moving(&mut self, level: &Threshold, a: f64, b: f64, v_a: f64) -> f64 {
        let below_a = v_a < level.at(a);
        let last = self.segment(b);
        let mut seg = self.segment(a);
        while seg < last && (self.bound(seg + 1) < level.at(self.bp[seg + 1])) == below_a {
            seg += 1;
        }
        let c = self.series(seg);
        let (a0, b0) = (self.bp[seg], self.bp[seg + 1]);
        // The level in the segment's local coordinate `x ∈ [−1, 1]`.
        let half = 0.5 * (b0 - a0);
        let lvl = Threshold {
            c: level.at(0.5 * (a0 + b0)),
            s: level.s * half,
        };
        let (mut lo, mut hi) = (
            self.local(seg, self.bp[seg].max(a)),
            self.local(seg, self.bp[seg + 1].min(b)),
        );
        // Safeguarded Newton from the secant guess: `lo` stays on the side of `v_a`.
        let d = derivative(&c);
        let (f_lo, f_hi) = (clenshaw(&c, lo) - lvl.at(lo), clenshaw(&c, hi) - lvl.at(hi));
        let mut x = if (f_lo < 0.0) ^ (f_hi < 0.0) {
            (lo - f_lo * (hi - lo) / (f_hi - f_lo)).clamp(lo.min(hi), lo.max(hi))
        } else {
            0.5 * (lo + hi)
        };
        for _ in 0..60 {
            let f = clenshaw(&c, x) - lvl.at(x);
            if (f < 0.0) == below_a {
                lo = x;
            } else {
                hi = x;
            }
            let step = f / (clenshaw(&d, x) - lvl.s);
            if step.abs() < 1e-15 || (hi - lo).abs() < 1e-15 {
                x -= if step.is_finite() { step } else { 0.0 };
                break;
            }
            let xn = x - step;
            x = if xn.is_finite() && xn > lo.min(hi) && xn < lo.max(hi) {
                xn
            } else {
                0.5 * (lo + hi)
            };
        }
        half.mul_add(x, 0.5 * (a0 + b0))
    }

    /// The monotonic stretches of `v`: rising to the maximum (before the transistor
    /// turns on), falling to the minimum, rising to the hand-off; with the voltages at
    /// their ends.
    fn stretches(&self) -> [(f64, f64, f64, f64); 3] {
        let (tmax, tmin, th) = (self.s[S_TMAX], self.s[S_TMIN], self.t_handoff());
        [
            (0.0, tmax, self.v0, self.s[S_VMAX]),
            (tmax, tmin, self.s[S_VMAX], self.s[S_VMIN]),
            (tmin, th, self.s[S_VMIN], self.s[S_VEND]),
        ]
    }

    /// `(∫ p dτ, ∫ τ·p dτ, ∫ τ²·p dτ, ∫ τ³·p dτ)` over `[a, b]` of the pulse output
    /// `p = [v < level]` (`level` with `τ` from the rising edge).
    pub(crate) fn pulse(&mut self, level: &Threshold, a: f64, b: f64) -> (f64, f64, f64, f64) {
        let mut m = (0.0, 0.0, 0.0, 0.0);
        let mut add = |lo: f64, hi: f64| {
            let (lo, hi) = (lo.max(a), hi.min(b));
            if hi > lo {
                m.0 += hi - lo;
                m.1 += 0.5 * (hi * hi - lo * lo);
                m.2 += crate::dco::cube_span(lo, hi);
                m.3 += crate::dco::quartic_span(lo, hi);
            }
        };
        for (sa, sb, va, vb) in self.stretches() {
            if sb <= a || sa >= b || sb <= sa {
                continue;
            }
            match (va < level.at(sa), vb < level.at(sb)) {
                (true, true) => add(sa, sb),
                (false, false) => {}
                (below_a, _) => {
                    let tc = self.crossing_moving(level, sa, sb, va);
                    if below_a { add(sa, tc) } else { add(tc, sb) }
                }
            }
        }
        m
    }

    /// Finds where the waveform crosses the shaper's corner edges.
    fn find_corners(&mut self, sh: &Shaper) {
        let edges = sh.edges();
        self.region0 = sh.region(self.v0);
        let mut n = 0;
        for (sa, sb, va, vb) in self.stretches() {
            if sb <= sa {
                continue;
            }
            let mut found = [(0.0, 0); 6];
            let mut k = 0;
            for (i, &e) in edges.iter().enumerate() {
                if (va < e) != (vb < e) {
                    // Rising through edge i enters region i + 1; falling, region i.
                    found[k] = (self.crossing(e, sa, sb, va), if va < e { i + 1 } else { i });
                    k += 1;
                }
            }
            let found = &mut found[..k];
            found.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
            for &(t, r) in found.iter() {
                if n < MAX_CROSS {
                    self.cross[n] = (t, r, self.v_moments(t));
                    n += 1;
                }
            }
        }
        self.n_cross = n;
    }

    /// `(∫ s dτ, ∫ τ·s dτ, ∫ τ²·s dτ, ∫ τ³·s dτ)` over `[a, b]` of the shaped waveform
    /// `s(v)`: linear in `v` between the corners (from the tabulated moments of `v`),
    /// integrated by Gauss–Legendre on the interpolated voltage inside them.
    pub(crate) fn slope(&mut self, sh: &Shaper, a: f64, b: f64) -> (f64, f64, f64, f64) {
        if self.region0 == usize::MAX {
            self.find_corners(sh);
        }
        let mut m = (0.0, 0.0, 0.0, 0.0);
        let (mut t, mut region) = (a, self.region0);
        let mut mv = self.v_moments(a);
        for k in 0..=self.n_cross {
            let (tc, r_next, mv_c) = if k < self.n_cross {
                self.cross[k]
            } else {
                (f64::INFINITY, region, (0.0, 0.0, 0.0, 0.0))
            };
            if tc <= t {
                region = r_next;
                continue;
            }
            let end = tc.min(b);
            let mv_end = if end < b { mv_c } else { self.v_moments(end) };
            if let Some((ca, cb)) = sh.linear(region) {
                m.0 += ca.mul_add(end - t, cb * (mv_end.0 - mv.0));
                m.1 += (0.5 * ca).mul_add((end - t) * (end + t), cb * (mv_end.1 - mv.1));
                m.2 += ca.mul_add(crate::dco::cube_span(t, end), cb * (mv_end.2 - mv.2));
                m.3 += ca.mul_add(crate::dco::quartic_span(t, end), cb * (mv_end.3 - mv.3));
            } else {
                // Inside a corner: quadrature, piecewise over the table's segments.
                let mut lo = t;
                while lo < end {
                    let s = self.segment(lo);
                    let hi = self.bp[s + 1].min(end);
                    let hi = if hi <= lo { end } else { hi };
                    let (c, r) = (0.5 * (lo + hi), 0.5 * (hi - lo));
                    for (x, w) in crate::dco::GAUSS5 {
                        let tt = r.mul_add(x, c);
                        let y = r * w * sh.eval(self.v_at(tt));
                        let yt = y * tt;
                        let yt2 = yt * tt;
                        m.0 += y;
                        m.1 += yt;
                        m.2 += yt2;
                        m.3 += yt2 * tt;
                    }
                    lo = hi;
                }
            }
            if end >= b {
                break;
            }
            (t, region, mv) = (end, r_next, mv_end);
        }
        m
    }
}

#[cfg(test)]
// Exact comparisons check values that are copied, not computed.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::dco::ConverterParams;
    use crate::rng::Rng;
    use crate::tolerance::{Draw, Tolerances};

    fn unit(seed: u64, vcc: f64) -> (ResetNetwork, Shaper) {
        let mut d = Draw::new(Rng::new(seed), Tolerances::typical());
        let p = ConverterParams::draw(&mut d, vcc);
        let t = 298.15;
        let net = ResetNetwork::new(
            p.q_reset.at_temperature(t),
            crate::physics::thermal_voltage(t),
            p.ct + p.c_stray,
            p.r_base_reset,
            p.v_timer_high,
            p.mirror_va,
            p.v_compliance,
            p.i_offset,
        );
        (net, Shaper::new(&p))
    }

    /// A converged direct integration of one reset.
    fn direct(net: &ResetNetwork, v0: f64, i0: f64, w: f64) -> Trajectory {
        let tol = OracleTolerance {
            v: 1e-14,
            vb: 1e-11,
        };
        let mut x = State { v: v0, vb: 0.0 };
        let mut dt = 1e-10;
        let mut steps = Vec::new();
        net.integrate_oracle(i0, true, &mut x, 0.0, w, &mut dt, &tol, |s| {
            steps.push(*s);
            true
        });
        net.integrate_oracle(i0, false, &mut x, w, w + T_HOLD, &mut dt, &tol, |s| {
            steps.push(*s);
            true
        });
        Trajectory::new(steps)
    }

    /// Hand-off voltage of a direct integration with the current stepped by `di` at `s`.
    fn stepped(net: &ResetNetwork, v0: f64, i0: f64, w: f64, s: f64, di: f64) -> f64 {
        let tol = OracleTolerance {
            v: 1e-14,
            vb: 1e-11,
        };
        let mut x = State { v: v0, vb: 0.0 };
        let mut dt = 1e-10;
        let pieces = [
            (0.0, s.min(w), true, i0),
            (s.min(w), w, true, i0 + di),
            (w, s.max(w), false, i0),
            (s.max(w), w + T_HOLD, false, i0 + di),
        ];
        for (a, b, high, i) in pieces {
            if b > a {
                net.integrate_oracle(i, high, &mut x, a, b, &mut dt, &tol, |_| true);
            }
        }
        net.handoff(x)
    }

    /// `∫ s dτ`, `∫ τ·s dτ`, `∫ τ²·s dτ` and `∫ τ³·s dτ` over `[0, τ]` from the direct
    /// trajectory (fine Gauss–Legendre).
    fn direct_slope(tr: &Trajectory, sh: &Shaper, tau: f64) -> [f64; 4] {
        let mut acc = [0.0; 4];
        for s in &tr.steps {
            let (a, b) = (s.t.0, s.t.1.min(tau));
            if b <= a {
                break;
            }
            let n = 16;
            for j in 0..n {
                let (lo, hi) = (
                    a + (b - a) * f64::from(j) / f64::from(n),
                    a + (b - a) * f64::from(j + 1) / f64::from(n),
                );
                let (c, r) = (0.5 * (lo + hi), 0.5 * (hi - lo));
                for (x, w) in crate::dco::GAUSS5 {
                    let t = r.mul_add(x, c);
                    let y = r * w * sh.eval(s.v_at(t));
                    acc[0] += y;
                    acc[1] += y * t;
                    acc[2] += y * t * t;
                    acc[3] += y * t * t * t;
                }
            }
        }
        acc
    }

    #[test]
    #[ignore = "builds tables: run with --release -- --ignored"]
    fn table_matches_direct_integration() {
        let mut worst = [0.0f64; 5];
        for (seed, vcc, w) in [(1, 12.0, 2e-6), (2, 12.0, 3e-6), (3, 15.0, 3e-6)] {
            let (net, sh) = unit(seed, vcc);
            let tables = UnitTables::get(&net, w);
            let mut rng = Rng::new(seed + 100);
            for k in 0..12 {
                let v0 = match k % 3 {
                    0 => 0.3 + 2.3 * rng.uniform(),
                    1 => sh.edges()[2] + 0.04 * (rng.uniform() - 0.5),
                    _ => 2.2 + 0.6 * rng.uniform(),
                };
                let i0 = if k % 2 == 0 {
                    4e-5 * rng.uniform()
                } else {
                    4e-5 + 5.6e-4 * rng.uniform()
                };
                let Some(mut plan) = tables.plan(v0, i0) else {
                    println!("v0 {v0:.4} i0 {i0:.3e}: outside");
                    continue;
                };
                let tr = direct(&net, v0, i0, w);
                let x_end = tr.steps.last().unwrap().x.1;
                let evh = plan.v_handoff(w) - net.handoff(x_end);
                let (mut em, mut ev) = (0.0f64, 0.0f64);
                for j in 1..=40 {
                    let tau = plan.t_handoff() * f64::from(j) / 40.0;
                    // The higher moments as the time-weighted errors they are (their
                    // weights reach τ and τ²), so all three read in seconds.
                    let (a0, a1, a2, a3) = plan.slope(&sh, 0.0, tau);
                    let d = direct_slope(&tr, &sh, tau);
                    em = em
                        .max((a0 - d[0]).abs())
                        .max((a1 - d[1]).abs() / tau)
                        .max((a2 - d[2]).abs() / (tau * tau))
                        .max((a3 - d[3]).abs() / (tau * tau * tau));
                    ev = ev.max((plan.v_at(tau) - tr.at(tau).v).abs());
                }
                let level = 0.5 * v0;
                let (p0, _, _, _) = plan.pulse(&Threshold::constant(level), 0.0, plan.t_handoff());
                let tc = tr.first_crossing(0.0, w, |x| x.v - level).unwrap();
                let ep = (plan.t_handoff() - p0) - tc;
                // Current-step response before and after the falling edge, against a
                // direct integration with a 1e-3 step, as an error of the hand-off
                // charge's effective charging time.
                let mut ek = 0.0f64;
                for s in [0.4 * w, 0.9 * w, w + 0.1e-6] {
                    let di = 1e-3 * i0.max(1e-6);
                    let g = (stepped(&net, v0, i0, w, s, di) - net.handoff(x_end)) / di;
                    let vh = plan.v_handoff(w);
                    let gain = net.i_src(1.0, vh).0 - net.i_src(0.0, vh).0;
                    let want = g * net.collector_charge(vh).1 - (w + T_HOLD - s) * gain;
                    ek = ek.max((plan.current_response(s) - want).abs());
                }
                println!(
                    "seed {seed} v0 {v0:.4} i0 {i0:.3e}: vh {evh:+.2e} V  slope {em:.2e} s  v {ev:.2e} V  edge {ep:+.2e} s  step {ek:.2e} s"
                );
                worst[0] = worst[0].max(evh.abs() / (i0 / net.capacitance()).max(1e2));
                worst[1] = worst[1].max(em);
                worst[2] = worst[2].max(ev);
                worst[3] = worst[3].max(ep.abs());
                worst[4] = worst[4].max(ek);
            }
        }
        println!(
            "worst: vh/slope {:.2e} s, slope moments {:.2e} s, v {:.2e} V, edge {:.2e} s, step response {:.2e} s",
            worst[0], worst[1], worst[2], worst[3], worst[4]
        );
        assert!(
            worst[0] < 1e-13,
            "hand-off voltage error, as a time shift of the ramp"
        );
        assert!(worst[1] < 1e-12, "waveform moments");
        assert!(worst[3] < 1e-13, "pulse edge");
        // Accepted current steps are below 1e-3 relative: 1e-9 s keeps them below
        // 1e-12 s of ramp time.
        assert!(worst[4] < 1e-9, "current-step response");
    }

    /// Coefficients of a polynomial given as a function, from `NC` Chebyshev nodes.
    fn series(f: impl Fn(f64) -> f64) -> [f64; NC] {
        let vals: Vec<f64> = (0..NC).map(|k| f(cheb_node(k, NC))).collect();
        let mut c = [0.0; NC];
        cheb_coeffs(&vals, &mut c);
        c
    }

    #[test]
    fn chebyshev_series_round_trip_polynomials() {
        let p = |x: f64| 0.3 - 1.2 * x + 0.7 * x * x * x - 0.05 * x.powi(9);
        let c = series(p);
        for i in 0..=20 {
            let x = -1.0 + 0.1 * f64::from(i);
            assert!((clenshaw(&c, x) - p(x)).abs() < 1e-14, "{x}");
        }
        // T_0..T_7 by the recurrence agree with cos(k·acos x).
        for x in [-1.0, -0.3, 0.0, 0.71, 1.0] {
            let t = cheb_t(x);
            for (k, tk) in t.iter().enumerate() {
                let want = (k as f64 * f64::acos(x)).det_cos();
                assert!((tk - want).abs() < 1e-13, "T{k}({x})");
            }
        }
    }

    #[test]
    fn series_calculus_matches_the_polynomial() {
        let p = |x: f64| 2.0 + x - 3.0 * x * x + 0.5 * x.powi(5);
        let dp = |x: f64| 1.0 - 6.0 * x + 2.5 * x.powi(4);
        // ∫₋₁ˣ of p, x·p and x²·p.
        let ip = |x: f64| {
            let f = |x: f64| 2.0 * x + 0.5 * x * x - x.powi(3) + x.powi(6) / 12.0;
            f(x) - f(-1.0)
        };
        let ixp = |x: f64| {
            let f = |x: f64| x * x + x.powi(3) / 3.0 - 0.75 * x.powi(4) + x.powi(7) / 14.0;
            f(x) - f(-1.0)
        };
        let ix2p = |x: f64| {
            let f = |x: f64| {
                2.0 * x.powi(3) / 3.0 + 0.25 * x.powi(4) - 0.6 * x.powi(5) + x.powi(8) / 16.0
            };
            f(x) - f(-1.0)
        };
        let ix3p = |x: f64| {
            let f = |x: f64| 0.5 * x.powi(4) + 0.2 * x.powi(5) - 0.5 * x.powi(6) + x.powi(9) / 18.0;
            f(x) - f(-1.0)
        };
        let c = series(p);
        let d = derivative(&c);
        let (a0, a1, a2, a3) = antiderivatives(&c);
        for i in 0..=16 {
            let x = -1.0 + 0.125 * f64::from(i);
            assert!((clenshaw(&d, x) - dp(x)).abs() < 1e-12, "d {x}");
            assert!((clenshaw(&a0, x) - ip(x)).abs() < 1e-13, "∫p {x}");
            assert!((clenshaw(&a1, x) - ixp(x)).abs() < 1e-13, "∫xp {x}");
            assert!((clenshaw(&a2, x) - ix2p(x)).abs() < 1e-13, "∫x²p {x}");
            assert!((clenshaw(&a3, x) - ix3p(x)).abs() < 1e-13, "∫x³p {x}");
        }
        let xc: [f64; NC + 1] = times_x(&c);
        assert!((clenshaw(&xc, 0.4) - 0.4 * p(0.4)).abs() < 1e-14);
        // Moments over a segment [a, b] mapped onto [−1, 1].
        let (a, b) = (1e-6, 3e-6);
        let ad = antiderivatives(&c);
        let (m0, m1, m2, m3) = segment_moments(&ad, a, b, 1.0);
        let (mid, h) = (0.5 * (a + b), 0.5 * (b - a));
        let (mut q0, mut q1, mut q2, mut q3) = (0.0, 0.0, 0.0, 0.0);
        for (x, w) in crate::dco::GAUSS5 {
            let tau = h.mul_add(x, mid);
            let v = p(x) * w * h;
            q0 += v;
            q1 += v * tau;
            q2 += v * tau * tau;
            q3 += v * tau * tau * tau;
        }
        assert!((m0 - q0).abs() < 1e-12 * q0.abs());
        assert!((m1 - q1).abs() < 1e-12 * q1.abs());
        assert!((m2 - q2).abs() < 1e-12 * q2.abs());
        assert!((m3 - q3).abs() < 1e-12 * q3.abs());
        // Nothing accumulated at the segment start (up to rounding of the series).
        let (z0, z1, z2, z3) = segment_moments(&ad, a, b, -1.0);
        assert!(
            z0.abs() < 1e-20 && z1.abs() < 1e-26 && z2.abs() < 1e-32 && z3.abs() < 1e-38,
            "{z0} {z1} {z2} {z3}"
        );
    }

    #[test]
    fn contraction_is_a_dot_product() {
        let full: Vec<f64> = (0..3 * NN).map(|i| (i as f64 * 0.37).det_sin()).collect();
        let p: [f64; NN] = std::array::from_fn(|i| 1.0 / (1.0 + i as f64));
        for q in 0..3 {
            let want: f64 = (0..NN).map(|i| full[q * NN + i] * p[i]).sum();
            assert!((contract(&full, &p, q) - want).abs() < 1e-14);
        }
    }

    #[test]
    fn breakpoints_are_ordered_and_end_at_the_hand_off() {
        let (ta, tb, tr, w) = (50e-9, 400e-9, 2.3e-6, 2e-6);
        let bp = breakpoints(ta, tb, tr, w);
        assert_eq!(bp[0], 0.0);
        assert_eq!(bp[NB - 1], w + T_HOLD);
        for pair in bp[..NB - 1].windows(2) {
            assert!(pair[1] > pair[0], "{bp:?}");
        }
        assert!(bp.contains(&ta) && bp.contains(&tb) && bp.contains(&w) && bp.contains(&tr));
        // The fast-discharge mark: a fraction of v0, saturating at 0.2 V.
        assert!((discharge_mark(0.4) - 0.1).abs() < 1e-15);
        assert!(discharge_mark(1e6) < 0.2 && discharge_mark(1e6) > 0.199_99);
        assert_eq!(discharge_mark(0.0), 0.0);
    }

    #[test]
    fn trajectory_crossings_and_extrema() {
        // A discharge from 2.5 V and its recovery, integrated by the oracle.
        let (net, _) = unit(4, 12.0);
        let tr = direct(&net, 2.5, 1e-4, 2e-6);
        let end = tr.steps.last().unwrap().t.1;
        assert!((end - (2e-6 + T_HOLD)).abs() < 1e-15);
        let t1 = tr.first_crossing(0.0, end, |x| x.v - 1.0).unwrap();
        assert!(t1 > 0.0 && t1 < 2e-6, "{t1}");
        assert!((tr.at(t1).v - 1.0).abs() < 1e-9);
        // No crossing of a level the trajectory never reaches.
        assert!(tr.first_crossing(0.0, end, |x| x.v - 10.0).is_none());
        let (t_min, v_min) = tr.extremum(0.0, end, false);
        let (t_max, v_max) = tr.extremum(0.0, end, true);
        assert!(v_min < 0.2 && t_min > t1, "{t_min} {v_min}");
        assert!((v_max - 2.5).abs() < 1e-3 && t_max < t1, "{t_max} {v_max}");
        assert_eq!(tr.index(-1.0), 0);
        assert_eq!(tr.index(1.0), tr.steps.len() - 1);
    }
}
