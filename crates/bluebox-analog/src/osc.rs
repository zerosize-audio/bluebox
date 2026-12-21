//! Converter A's oscillator on the CB-SPMP v3 engine
//! (<https://github.com/zerosize-audio/cb-spmp>).
//!
//! One tick of the engine is one voice sample. Over each tick the oscillator's phase `Θ`
//! (cycles) is a polynomial of degree ≤ 7 in the tick coordinate `u ∈ [0, 1]`, built by
//! CB-SPMP's [`PhaseClock`] (Gauss collocation of `Θ' = ω(u)`, exact for laws of degree
//! ≤ 6) when the rate law does not depend on the oscillators' own outputs, and by its
//! Gauss–Legendre collocation ([`collocate_warm`], the integrator of its `OdeOsc` network)
//! when it does (self modulation and the cross path between the two oscillators). Every
//! event of the waveform — the wrap, the shaper's corners, the pulse comparator's edges
//! (against a level moving linearly over the tick), hard sync and the timer's resets — is
//! located on that polynomial, and the tick's 16 Legendre moments of the exact piecewise
//! waveform are taken in closed form ([`poly_piece`]). The moments go through the v3
//! projection ring (a 32-tick Kaiser-windowed sinc, cut-off at half the tick rate), whose
//! output is the band-limited waveform at the voice rate. The ring delays it by
//! [`OSC_DELAY`] samples.
//!
//! # The waveform
//!
//! The chip's ramp is `V(x) = V_pk·g(x)` for the position `x ∈ [0, 1)` in the cycle,
//! `g(x) = expm1(κx)/expm1(κ)` (`g(x) = x` for `κ = 0`): the mirror's Early effect bends
//! the ramp (`κ = βT/C_T`, `β = I₀/V_A`) exactly as the time integral of
//! `dV/dt = (α + βV)/C_T` does. The shaper is linear in `V` between its corners
//! (`v_peak`, `v_zero`), the comparator is high while `V < v_pw`. Between events the
//! sloped waveform is a polynomial in `u` when `κ = 0`; with the Early effect it is the
//! degree-6 interpolant of `V(x(u))` at the piece's 7 Gauss nodes (CB-SPMP's
//! [`PhasePoly::interp`]; the interpolation error of the smooth ramp over one piece is
//! at rounding level), whose moments are again exact.
//!
//! As a modulator (the cross path, self modulation, the filter's FM input and `osc_a`)
//! the waveform is one formula: `2·s − 1` for the sloped waveform, the pulse
//! `(p − duty)/max(duty, 1 − duty)` about its real duty (the cycle fraction below
//! `v_pw`).

use cb_spmp_handover::exact::{
    COLLOCATION_STAGES, ColWarm, MOMENTS, Moments, PhaseClock, PhasePoly, RING_TICKS, V3Filter,
    collocate_warm, poly_piece,
};
use cb_spmp_handover::simd::ring_dot;
use cb_spmp_handover::verify_targets::v3_next_level;

use crate::tzfm::Tzfm;
use bluebox_math::Det as _;

/// Delay of the oscillator's band-limited output, voice samples: the v3 ring's kernel is
/// centred 16 ticks after the end of the tick it is pushed with, that is 15.5 samples
/// after the centre of the sample whose mean it reproduces. The filter's FM input and the
/// `osc_a` output are delayed by the same amount so that they stay aligned with it.
pub const OSC_DELAY: f64 = 15.5;

/// Time constant of the converter's output wire (output buffer and the add-on's V/I
/// stage) through which self modulation and the other voice's cross path read it, s.
///
/// ASSUMPTION: ~80 kHz bandwidth (as the earlier model's cross path).
pub const WIRE_TAU: f64 = 2e-6;

/// The v3 projection filter (built once).
fn v3() -> &'static V3Filter {
    static F: std::sync::OnceLock<V3Filter> = std::sync::OnceLock::new();
    F.get_or_init(V3Filter::new)
}

/// The v3 projection ring of one waveform.
#[derive(Debug, Clone)]
pub(crate) struct Ring {
    mom: Vec<Moments>,
    pos: usize,
}

impl Ring {
    pub(crate) fn new() -> Self {
        Self {
            mom: vec![[0.0; MOMENTS]; RING_TICKS],
            pos: 0,
        }
    }

    /// Pushes one tick's moments; returns the band-limited output for the tick.
    pub(crate) fn push(&mut self, mu: &Moments) -> f64 {
        self.mom[self.pos] = *mu;
        let r = ring_dot(&v3().b, &self.mom, self.pos);
        self.pos = (self.pos + 1) % RING_TICKS;
        r
    }
}

/// Delays per-sample values by [`OSC_DELAY`] (the mean of the values 15 and 16 samples
/// back).
#[derive(Debug, Clone)]
pub(crate) struct Align {
    buf: [[f64; 2]; 32],
    pos: usize,
}

impl Align {
    pub(crate) const fn new() -> Self {
        Self {
            buf: [[0.0; 2]; 32],
            pos: 0,
        }
    }

    pub(crate) fn push(&mut self, v: [f64; 2]) -> [f64; 2] {
        self.buf[self.pos] = v;
        let a = self.buf[(self.pos + 32 - 15) % 32];
        let b = self.buf[(self.pos + 32 - 16) % 32];
        self.pos = (self.pos + 1) % 32;
        [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]
    }
}

/// Converter A's waveform over one tick.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Wave {
    /// The phase wraps in `[0, 1)` (a running thru-zero core); otherwise the ramp runs on
    /// past the top until the timer resets it.
    pub wrap: bool,
    v_pk: f64,
    kappa: f64,
    em1: f64,
    x1: f64,
    x2: f64,
    xp0: f64,
    dxp: f64,
    inv_v_peak: f64,
    v_zero: f64,
    inv_fall: f64,
    /// The pulse is the modulator (and `osc_a`).
    pub pulse_mode: bool,
    duty: f64,
    inv_dev: f64,
    /// Width (cycles) of the wire's edges ([`edge_width`]): the saw's reset ramps down
    /// from `m_fly` over `[1 − eps, 1)`, the pulse's edges over `eps` (`ep`).
    eps: f64,
    ep: f64,
    m_fly: f64,
}

/// Width (cycles) of the edges of the wire's drive for self-modulation depth `beta`
/// (cycles): 0 without self modulation (the hard waveform), growing with the depth up to
/// the earlier model's 0.1 cycle.
///
/// Phase modulation of an oscillator by its own hard-edged output has no classical
/// solution: at the saw's reset (or a pulse edge) the feedback pushes the phase back
/// across the edge it just crossed (a sliding mode). A finite edge makes the feedback
/// loop well posed; its gain across the edge, `β·(2/eps)`, is then the same at every
/// depth.
///
/// ASSUMPTION: a width of `0.4·|β|` (`0.1` at `|β| ≥ 0.25`).
#[must_use]
pub fn edge_width(beta: f64) -> f64 {
    (0.4 * beta.abs()).min(0.1)
}

/// Where a phase is: the cycle (`n`), the shaper segment (rising, falling, flat) and the
/// comparator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Cell {
    n: f64,
    /// Sloped waveform: rising, falling, flat, the wire's reset edge.
    seg: u8,
    /// Pulse: rising edge, high, falling edge, low.
    pc: u8,
}

impl Wave {
    /// The waveform of span `v_pk` (V, > 0) and curvature `kappa`, shaper corners
    /// `v_peak`/`v_zero`, comparator level `v_pw` at the tick's ends, `pulse_mode` as the
    /// mixer selects it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        wrap: bool,
        v_pk: f64,
        kappa: f64,
        v_peak: f64,
        v_zero: f64,
        v_pw: [f64; 2],
        pulse_mode: bool,
        eps: f64,
    ) -> Self {
        let kappa = if kappa.abs() < 1e-12 { 0.0 } else { kappa };
        let mut w = Self {
            wrap,
            v_pk,
            kappa,
            em1: if kappa == 0.0 {
                1.0
            } else {
                kappa.det_exp_m1()
            },
            x1: 0.0,
            x2: 0.0,
            xp0: 0.0,
            dxp: 0.0,
            inv_v_peak: 1.0 / v_peak,
            v_zero,
            inv_fall: 1.0 / (v_zero - v_peak),
            pulse_mode,
            duty: 0.5,
            inv_dev: 2.0,
            eps: if wrap { eps.clamp(0.0, 0.5) } else { 0.0 },
            ep: 0.0,
            m_fly: -1.0,
        };
        w.x1 = w.x_of(v_peak);
        w.x2 = w.x_of(v_zero);
        let (a, b) = (w.x_of(v_pw[0]), w.x_of(v_pw[1]));
        w.xp0 = a;
        w.dxp = b - a;
        w.duty = w.x_of(0.5 * (v_pw[0] + v_pw[1])).clamp(0.01, 0.99);
        w.inv_dev = 1.0 / w.duty.max(1.0 - w.duty);
        w.ep = w.eps.min(0.45 * w.duty).min(0.45 * (1.0 - w.duty));
        if w.eps > 0.0 {
            let f = 1.0 - w.eps;
            w.m_fly = w.m_hard(f);
        }
        w
    }

    /// The sloped waveform's modulator `2·s − 1` at position `x`.
    fn m_hard(&self, x: f64) -> f64 {
        if x < self.x1 {
            (2.0 * self.inv_v_peak).mul_add(self.v_of(x), -1.0)
        } else if x < self.x2 {
            (2.0 * self.inv_fall).mul_add(self.v_zero - self.v_of(x), -1.0)
        } else {
            -1.0
        }
    }

    /// Start of the wire's reset edge.
    fn fly(&self) -> f64 {
        if self.eps > 0.0 {
            1.0 - self.eps
        } else {
            f64::INFINITY
        }
    }

    /// Ramp voltage at position `x`.
    #[inline]
    pub(crate) fn v_of(&self, x: f64) -> f64 {
        if self.kappa == 0.0 {
            self.v_pk * x
        } else {
            self.v_pk * (self.kappa * x).det_exp_m1() / self.em1
        }
    }

    /// Position at ramp voltage `v`.
    #[inline]
    pub(crate) fn x_of(&self, v: f64) -> f64 {
        if self.kappa == 0.0 {
            v / self.v_pk
        } else {
            (v / self.v_pk * self.em1).max(-0.999_999).det_ln_1p() / self.kappa
        }
    }

    /// The cell of phase `theta` at `u`, approached from the direction `dir`.
    pub(crate) fn cell(&self, theta: f64, u: f64, dir: f64) -> Cell {
        let th = (1e-13 * theta.abs().max(1.0)).mul_add(dir.signum(), theta);
        let n = if self.wrap { th.floor() } else { 0.0 };
        let x = th - n;
        let xp = self.dxp.mul_add(u, self.xp0);
        Cell {
            n,
            seg: if x >= self.fly() {
                3
            } else if x < self.x1 {
                0
            } else if x < self.x2 {
                1
            } else {
                2
            },
            pc: if x < self.ep {
                0
            } else if x < xp {
                1
            } else if x < xp + self.ep {
                2
            } else {
                3
            },
        }
    }

    /// The wire's drive in cell `c` at phase `theta` and time `u` (extended past the
    /// cell's ends).
    #[inline]
    pub(crate) fn m_cell(&self, c: Cell, theta: f64, u: f64) -> f64 {
        let x = theta - c.n;
        if self.pulse_mode {
            let p = match c.pc {
                0 => x / self.ep,
                1 => 1.0,
                2 => 1.0 - (x - self.dxp.mul_add(u, self.xp0)) / self.ep,
                _ => 0.0,
            };
            (p - self.duty) * self.inv_dev
        } else {
            match c.seg {
                0 => (2.0 * self.inv_v_peak).mul_add(self.v_of(x), -1.0),
                1 => (2.0 * self.inv_fall).mul_add(self.v_zero - self.v_of(x), -1.0),
                2 => -1.0,
                _ => (-1.0 - self.m_fly).mul_add((x - (1.0 - self.eps)) / self.eps, self.m_fly),
            }
        }
    }

    /// The wire's drive at phase `theta` (start of the tick).
    pub(crate) fn m_at(&self, theta: f64) -> f64 {
        self.m_cell(self.cell(theta, 0.0, 1.0), theta, 0.0)
    }

    /// The per-tick modulator from the tick's mean slope and pulse.
    pub(crate) fn mod_out(&self, mean_s: f64, mean_p: f64) -> f64 {
        if self.pulse_mode {
            (mean_p - self.duty) * self.inv_dev
        } else {
            mean_s.mul_add(2.0, -1.0)
        }
    }

    /// The boundaries of cell `c` the wire's drive changes at, as levels `n + l + d·u`
    /// of the phase.
    fn cell_levels(&self, c: Cell, out: &mut Vec<(f64, f64)>) {
        out.clear();
        let top = if self.wrap { 1.0 } else { f64::INFINITY };
        let (lo, hi, dl, dh) = if self.pulse_mode {
            let (p0, dp) = (self.xp0, self.dxp);
            match c.pc {
                0 => (0.0, self.ep, 0.0, 0.0),
                1 => (self.ep, p0, 0.0, dp),
                2 => (p0, p0 + self.ep, dp, dp),
                _ => (p0 + self.ep, top, dp, 0.0),
            }
        } else {
            let f = self.fly().min(top);
            match c.seg {
                0 => (0.0, self.x1.min(f), 0.0, 0.0),
                1 => (self.x1, self.x2.min(f), 0.0, 0.0),
                2 => (self.x2, f, 0.0, 0.0),
                _ => (f, top, 0.0, 0.0),
            }
        };
        if self.wrap || lo > 0.0 || dl != 0.0 {
            out.push((c.n + lo, dl));
        }
        if hi.is_finite() {
            out.push((c.n + hi, dh));
        }
    }

    /// Every level the waveform changes at, within one cycle (offsets in `[0, 1)` for a
    /// wrapping phase).
    fn all_levels(&self, out: &mut Vec<(f64, f64)>) {
        out.clear();
        if self.wrap {
            out.push((0.0, 0.0));
        }
        for x in [self.x1, self.x2] {
            if x > 0.0 && (!self.wrap || x < 1.0) {
                out.push((x, 0.0));
            }
        }
        out.push((self.xp0, self.dxp));
    }

    /// Adds the moments of the waveform over `[lo, hi]` on the phase piece `p`: the
    /// sloped waveform to `mu_s`, the pulse to `mu_p`. `brk` is scratch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project(
        &self,
        p: &PhasePoly,
        lo: f64,
        hi: f64,
        mu_s: &mut Moments,
        mu_p: &mut Moments,
        brk: &mut Vec<f64>,
        lv: &mut Vec<(f64, f64)>,
    ) {
        if hi <= lo {
            return;
        }
        self.all_levels(lv);
        brk.clear();
        brk.push(lo);
        roots(p, lo, hi, lv, self.wrap, brk);
        brk.push(hi);
        brk.sort_unstable_by(f64::total_cmp);
        for k in 0..brk.len() - 1 {
            let (a, b) = (brk[k], brk[k + 1]);
            if b - a <= 1e-14 {
                continue;
            }
            let um = 0.5 * (a + b);
            let y = p.eval(um);
            let n = if self.wrap { y.floor() } else { 0.0 };
            let x = y - n;
            if x < self.dxp.mul_add(um, self.xp0) {
                poly_piece(mu_p, a, b, &[1.0], 0.0, 1.0);
            }
            let seg = if x < self.x1 {
                0
            } else if x < self.x2 {
                1
            } else {
                continue;
            };
            let (mut f, a0, inv_l) = if self.kappa == 0.0 {
                let mut f = p.c.map(|c| c * self.v_pk);
                f[0] = (p.c[0] - n) * self.v_pk;
                (f, p.a, p.inv_l)
            } else {
                let q = PhasePoly::interp(&|u: f64| self.v_of(p.eval(u) - n), a, b);
                (q.c, q.a, q.inv_l)
            };
            if seg == 0 {
                for c in &mut f {
                    *c *= self.inv_v_peak;
                }
            } else {
                f[0] = (self.v_zero - f[0]) * self.inv_fall;
                for c in &mut f[1..] {
                    *c *= -self.inv_fall;
                }
            }
            poly_piece(mu_s, a, b, &f, a0, inv_l);
        }
    }
}

/// `P(u) − d·u` (tick coordinate `u`).
#[inline]
fn g_at(p: &PhasePoly, d: f64, u: f64) -> f64 {
    (-d).mul_add(u, p.eval(u))
}

/// Whether `p` is linear in `u`.
fn linear(p: &PhasePoly) -> bool {
    p.c[2..].iter().all(|&c| c == 0.0)
}

/// Appends to `out` the times in `(lo, hi)` at which `p` meets a level `l + d·u` of
/// `levels` (each repeated at every integer offset when `wrap`).
fn roots(p: &PhasePoly, lo: f64, hi: f64, levels: &[(f64, f64)], wrap: bool, out: &mut Vec<f64>) {
    let mut ds = [0.0f64; 4];
    let mut nd = 0;
    for &(_, d) in levels {
        if nd < ds.len() && !ds[..nd].iter().any(|x| x.to_bits() == d.to_bits()) {
            ds[nd] = d;
            nd += 1;
        }
    }
    for &d in &ds[..nd] {
        // monotone arcs of P − d·u: between the zeros of P' − d
        let mut arcs = [0.0f64; 18];
        let mut na = 0;
        arcs[na] = lo;
        na += 1;
        if !linear(p) {
            const K: usize = 8;
            #[allow(clippy::cast_precision_loss)]
            let at = |k: usize| (hi - lo).mul_add(k as f64 / K as f64, lo);
            let mut r0 = p.rate(lo) - d;
            for k in 1..=K {
                let (u0, u1) = (at(k - 1), at(k));
                let r1 = p.rate(u1) - d;
                if (r0 < 0.0) != (r1 < 0.0) && r0 != 0.0 && r1 != 0.0 {
                    let (mut a, mut b, mut ra) = (u0, u1, r0);
                    for _ in 0..48 {
                        let m = 0.5 * (a + b);
                        let rm = p.rate(m) - d;
                        if (rm < 0.0) == (ra < 0.0) {
                            a = m;
                            ra = rm;
                        } else {
                            b = m;
                        }
                    }
                    arcs[na] = 0.5 * (a + b);
                    na += 1;
                }
                r0 = r1;
            }
        }
        arcs[na] = hi;
        na += 1;
        for w in arcs[..na].windows(2) {
            let (s, t) = (w[0], w[1]);
            if t <= s {
                continue;
            }
            let (gs, gt) = (g_at(p, d, s), g_at(p, d, t));
            let (vmin, vmax) = if gs < gt { (gs, gt) } else { (gt, gs) };
            for &(l, dl) in levels {
                if dl.to_bits() != d.to_bits() {
                    continue;
                }
                let (k0, k1) = if wrap {
                    ((vmin - l).ceil(), (vmax - l).floor())
                } else if l >= vmin && l <= vmax {
                    (0.0, 0.0)
                } else {
                    (1.0, 0.0)
                };
                // a piece crosses a level a bounded number of times (the network bounds
                // its pieces' phase travel); more means a corrupt piece, skipped
                if k1 - k0 > MAX_CROSSINGS {
                    continue;
                }
                let mut k = k0;
                while k <= k1 {
                    let y = l + k;
                    if let Some(r) = solve(p, d, s, t, gs, gt, y)
                        && r > lo + 1e-13
                        && r < hi - 1e-13
                    {
                        out.push(r);
                    }
                    k += 1.0;
                }
            }
        }
    }
}

/// The time in `[s, t]` at which the monotone `P − d·u` (values `gs`, `gt` at the ends)
/// equals `y`: safeguarded Newton from the linear interpolant (exact for a linear `P`).
fn solve(p: &PhasePoly, d: f64, s: f64, t: f64, gs: f64, gt: f64, y: f64) -> Option<f64> {
    let (fs, ft) = (gs - y, gt - y);
    if (fs > 0.0 && ft > 0.0) || (fs < 0.0 && ft < 0.0) {
        return None;
    }
    if fs == 0.0 {
        return Some(s);
    }
    if ft == 0.0 {
        return Some(t);
    }
    let (mut a, mut b) = (s, t);
    let up = ft > 0.0;
    let mut u = (t - s).mul_add(fs / (fs - ft), s);
    let tol = 1e-15 * (1.0 + y.abs());
    for _ in 0..60 {
        let f = g_at(p, d, u) - y;
        if f.abs() <= tol {
            return Some(u);
        }
        if (f > 0.0) == up {
            b = u;
        } else {
            a = u;
        }
        let dfu = p.rate(u) - d;
        let nu = u - f / dfu;
        u = if dfu != 0.0 && nu > a && nu < b {
            nu
        } else {
            0.5 * (a + b)
        };
        if b - a <= 1e-15 {
            return Some(u);
        }
    }
    Some(u)
}

/// An event inside a tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Event {
    /// The phase restarts at 0 (hard sync, or a timer reset of the plain converter).
    Reset,
    /// The timer's reset pulse starts: the plain converter's ramp is held at 0.
    HoldOn,
    /// The reset pulse ends.
    HoldOff,
}

/// The rate law of one oscillator over a tick.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Law<'a> {
    /// Cycles per tick at rate scale 1.
    pub omega: f64,
    /// The add-on drives the oscillator (otherwise the plain converter at `omega`).
    pub core: Option<&'a Tzfm>,
    /// The external FM drive `depth·samples` at the ends of the three previous samples
    /// and this one's (its causal cubic is the drive inside the tick).
    pub drive: [f64; 4],
    /// Weight of the other oscillator's wire (`depth·other`).
    pub cross: f64,
    /// Self modulation depth (cycles per unit of the wire) at the tick's start and end.
    pub beta: [f64; 2],
}

impl Law<'_> {
    /// The external drive at `u`.
    #[inline]
    fn drive_at(&self, u: f64) -> f64 {
        let [x3, x2, x1, x] = self.drive;
        // Lagrange weights of the nodes −3, −2, 0 (sample ends) at `v = u − 1`
        let v = u - 1.0;
        let l3 = -(v + 2.0) * (v + 1.0) * v / 6.0;
        let l2 = 0.5 * (v + 3.0) * (v + 1.0) * v;
        let l0 = (v + 3.0) * (v + 2.0) * (v + 1.0) / 6.0;
        l0.mul_add(x - x1, l3.mul_add(x3 - x1, l2 * (x2 - x1))) + x1
    }

    /// The phase rate at `u` (cycles per tick) for the other oscillator's wire `q_other`,
    /// this one's wire `q` and its rate `dq`.
    #[inline]
    pub(crate) fn rate(&self, u: f64, q_other: f64, q: f64, dq: f64) -> f64 {
        let Some(core) = self.core else {
            return self.omega;
        };
        let x = self.cross.mul_add(q_other, self.drive_at(u));
        let db = self.beta[1] - self.beta[0];
        let beta = db.mul_add(u, self.beta[0]);
        let self_rate = db.mul_add(q, beta * dq) / self.omega;
        self.omega * core.rate_scale(x, self_rate, 1.0)
    }
}

/// One oscillator's tick.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tick<'a> {
    pub wave: Wave,
    pub law: Law<'a>,
    /// Held at the tick start (inside a timer reset pulse).
    pub hold: bool,
    /// The tick's events, sorted by time (at most 8).
    pub events: [(f64, Event); 8],
    pub n_events: usize,
}

/// The moments of one oscillator's tick.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TickOut {
    pub mu_s: Moments,
    pub mu_p: Moments,
}

/// Per-voice scratch of the projector.
#[derive(Debug, Clone, Default)]
pub(crate) struct Scratch {
    brk: Vec<f64>,
    lv: Vec<(f64, f64)>,
    spans: Vec<(f64, f64)>,
    polys: Vec<PhasePoly>,
}

/// An open-loop tick (the rate law does not read the oscillators' outputs): the phase by
/// [`PhaseClock`] over the spans between events, each split into `n_sub` pieces.
pub(crate) fn tick_open(t: &Tick<'_>, theta: &mut f64, n_sub: usize, sc: &mut Scratch) -> TickOut {
    let mut out = TickOut {
        mu_s: [0.0; MOMENTS],
        mu_p: [0.0; MOMENTS],
    };
    let mut hold = t.hold;
    let mut u0 = 0.0;
    let mut th = *theta;
    let n_sub = n_sub.max(1);
    for k in 0..=t.n_events {
        let (ue, ev) = if k < t.n_events {
            let (u, e) = t.events[k];
            (u.clamp(u0, 1.0), Some(e))
        } else {
            (1.0, None)
        };
        if ue > u0 {
            sc.spans.clear();
            #[allow(clippy::cast_precision_loss)]
            for j in 0..n_sub {
                let a = (ue - u0).mul_add(j as f64 / n_sub as f64, u0);
                let b = if j + 1 == n_sub {
                    ue
                } else {
                    (ue - u0).mul_add((j + 1) as f64 / n_sub as f64, u0)
                };
                sc.spans.push((a, b));
            }
            let mut clock = PhaseClock { phi: th, comp: 0.0 };
            let law = |u: f64| {
                if hold {
                    0.0
                } else {
                    t.law.rate(u, 0.0, 0.0, 0.0)
                }
            };
            clock.pieces_into(0.0, &sc.spans, &law, &mut sc.polys);
            for (p, &(a, b)) in sc.polys.iter().zip(&sc.spans) {
                t.wave.project(
                    p,
                    a,
                    b,
                    &mut out.mu_s,
                    &mut out.mu_p,
                    &mut sc.brk,
                    &mut sc.lv,
                );
            }
            if let (Some(p), Some(&(_, b))) = (sc.polys.last(), sc.spans.last()) {
                th = p.eval(b);
            }
        }
        match ev {
            Some(Event::Reset) => th = 0.0,
            Some(Event::HoldOn) => hold = true,
            Some(Event::HoldOff) => hold = false,
            None => {}
        }
        u0 = ue;
    }
    *theta = finish_phase(&t.wave, th);
    out
}

/// The phase at a tick's end: wrapped for a running core; the plain converter's ramp
/// bounded far past the shaper's end.
fn finish_phase(w: &Wave, th: f64) -> f64 {
    if !th.is_finite() {
        0.0
    } else if w.wrap {
        th - th.floor()
    } else {
        th.clamp(0.0, 64.0)
    }
}

/// The collocation network of `K` oscillators (state `[Θ_1 … Θ_K, q_1 … q_K]`, `N = 2K`):
/// each oscillator's phase and its output wire `q` (one pole, [`WIRE_TAU`]), which the
/// other's cross path and its own self modulation read.
#[derive(Debug, Clone)]
pub(crate) struct Net<const K: usize, const N: usize> {
    /// One warm start per piece length `2^-i` (the last for any other length).
    slots: Vec<Slot<N>>,
    level: u32,
    pieces: usize,
    /// Pieces per tick ([`Self::fixed`]), or the defect control up to `max_level`.
    pub max_level: u32,
    pub fixed: Option<usize>,
    /// The defect control's tolerance in units of [`DEFECT_BOUND`] (1: rounding level).
    pub tol: f64,
    /// Redo a tick one level finer while its defect exceeds the tolerance (else the
    /// next tick is refined).
    pub redo: bool,

    /// Ticks on which the solve failed and the state was held.
    pub recoveries: u64,
    pcs: [Vec<(PhasePoly, f64, f64)>; K],
    lv: Vec<(f64, f64)>,
    brk: Vec<f64>,
}

/// Bound on a phase's collocation defect in units of its rounding (CB-SPMP's
/// `OdeOsc::DEFECT_BOUND`).
const DEFECT_BOUND: f64 = 1600.0;
/// Most pieces per tick that look for cell exits (bounds the work when an oscillator
/// dwells on a cell edge: the rest of the tick keeps its cells).
const MAX_PIECES: usize = 256;
/// Most phase travel of one piece, in cycles: more is a solve that ran away (an unstable
/// transient extrapolated past its cell), retried shorter.
const MAX_TRAVEL: f64 = 8.0;
/// Most crossings of one level [`roots`] looks for in one piece.
const MAX_CROSSINGS: f64 = 4096.0;
/// Piece lengths with their own warm start (`2^0 … 2^-(SLOTS-2)` ticks).
const SLOTS: usize = 24;

/// A warm start of the collocation for one piece length. Each runs its own clock: a piece
/// is solved where the slot's previous piece ended, so that the predictor (the previous
/// piece's continuation) and the Newton matrix carry over even when the length was not
/// used for a while.
#[derive(Debug, Clone)]
struct Slot<const N: usize> {
    warm: ColWarm<N>,
    /// End of the slot's last piece on its clock (restarted at 64 to keep it exact).
    end: f64,
    /// Piece length of the slot's last piece.
    len: f64,
}

impl<const N: usize> Slot<N> {
    fn new() -> Self {
        Self {
            warm: ColWarm::default(),
            end: 0.0,
            len: f64::NAN,
        }
    }
}

/// The slot of piece length `lc`.
fn slot_of(lc: f64) -> usize {
    let (m, e) = frexp(lc);
    #[allow(clippy::cast_possible_wrap)]
    // exact: a power of two is the mantissa 0.5
    #[allow(clippy::float_cmp)]
    if m == 0.5 && e <= 1 && 1 - e < (SLOTS - 1) as i32 {
        #[allow(clippy::cast_sign_loss)]
        return (1 - e) as usize;
    }
    SLOTS - 1
}

/// `x = m·2^e` with `m ∈ [0.5, 1)` (positive normal `x`).
fn frexp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    #[allow(clippy::cast_possible_truncation)]
    let e = ((bits >> 52) & 0x7ff) as i32 - 1022;
    (f64::from_bits((bits & !(0x7ff << 52)) | (1022 << 52)), e)
}

impl<const K: usize, const N: usize> Default for Net<K, N> {
    fn default() -> Self {
        assert!(N == 2 * K, "N = 2K");
        Self {
            slots: (0..SLOTS).map(|_| Slot::new()).collect(),
            level: 0,
            pieces: 1,
            max_level: 2,
            fixed: None,
            tol: 1.0,
            redo: false,
            recoveries: 0,
            pcs: std::array::from_fn(|_| Vec::with_capacity(16)),
            lv: Vec::with_capacity(4),
            brk: Vec::with_capacity(16),
        }
    }
}

impl<const K: usize, const N: usize> Net<K, N> {
    /// One tick: advances `y` (`τ` the wire's time constant in ticks); returns each
    /// oscillator's moments.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn tick(
        &mut self,
        ticks: &[Tick<'_>; K],
        y: &mut [f64; N],
        tau: f64,
    ) -> [TickOut; K] {
        let y0 = *y;
        let mut fails = 0;
        while fails < 2 {
            if let Some(excess) = self.solve(ticks, y, tau) {
                if self.fixed.is_none() {
                    let (finer, coarser) = (excess > 1.0, excess < 0.001_953_125);
                    let level = self.level;
                    (self.level, self.pieces) =
                        v3_next_level(self.level, self.max_level, finer, coarser);
                    if self.redo && finer && self.level > level {
                        *y = y0;
                        continue;
                    }
                }
                return self.project(ticks);
            }
            fails += 1;
            self.recoveries += 1;
            *y = y0;
            for s in &mut self.slots {
                s.warm = ColWarm::default();
            }
        }
        // hold the state for this tick
        for (k, pc) in self.pcs.iter_mut().enumerate() {
            pc.clear();
            let mut c = [0.0; 8];
            c[0] = y0[k];
            pc.push((PhasePoly::unit(c), 0.0, 1.0));
        }
        self.project(ticks)
    }

    fn project(&mut self, ticks: &[Tick<'_>; K]) -> [TickOut; K] {
        std::array::from_fn(|k| {
            let mut o = TickOut {
                mu_s: [0.0; MOMENTS],
                mu_p: [0.0; MOMENTS],
            };
            for &(p, a, b) in &self.pcs[k] {
                ticks[k].wave.project(
                    &p,
                    a,
                    b,
                    &mut o.mu_s,
                    &mut o.mu_p,
                    &mut self.brk,
                    &mut self.lv,
                );
            }
            o
        })
    }

    #[allow(clippy::too_many_lines)]
    fn solve(&mut self, ticks: &[Tick<'_>; K], y: &mut [f64; N], tau: f64) -> Option<f64> {
        for pc in &mut self.pcs {
            pc.clear();
        }
        let inv_tau = 1.0 / tau;
        let mut hold: [bool; K] = std::array::from_fn(|k| ticks[k].hold);
        let mut ei = [0usize; K];
        let field = |cells: &[Cell; K], hold: &[bool; K], u: f64, s: &[f64; N]| -> [f64; N] {
            let mut f = [0.0; N];
            for k in 0..K {
                let t = &ticks[k];
                let q = s[K + k];
                let m = t.wave.m_cell(cells[k], s[k], u);
                let dq = (m - q) * inv_tau;
                let q_other = if K == 2 { s[K + 1 - k] } else { 0.0 };
                f[k] = if hold[k] {
                    0.0
                } else {
                    t.law.rate(u, q_other, q, dq)
                };
                f[K + k] = dq;
            }
            f
        };
        let cell_dir = |k: usize, cells: &[Cell; K], hold: &[bool; K], u: f64, s: &[f64; N]| {
            let r = field(cells, hold, u, s)[k];
            ticks[k]
                .wave
                .cell(s[k], u, if r < 0.0 { -1.0 } else { 1.0 })
        };
        let mut cells: [Cell; K] = std::array::from_fn(|k| ticks[k].wave.cell(y[k], 0.0, 1.0));
        for k in 0..K {
            cells[k] = cell_dir(k, &cells, &hold, 0.0, y);
        }
        let mut excess = 0.0f64;
        let mut u = 0.0;
        let mut n_pieces = 0usize;
        loop {
            // next event of any oscillator
            let mut next = (1.0, None);
            for (k, t) in ticks.iter().enumerate() {
                if ei[k] < t.n_events && t.events[ei[k]].0 < next.0 {
                    next = (t.events[ei[k]].0.max(u), Some(k));
                }
            }
            let ub = next.0;
            if ub > u {
                let m = self.fixed.unwrap_or(self.pieces).max(1);
                let span0 = u;
                #[allow(clippy::cast_precision_loss)]
                let grid = |j: usize| (ub - span0).mul_add(j as f64 / m as f64, span0);
                let mut j = 1;
                while u < ub {
                    while j < m && grid(j) <= u + 1e-12 {
                        j += 1;
                    }
                    let e = if j >= m { ub } else { grid(j) };
                    let fz = |uu: f64, s: &[f64; N]| field(&cells, &hold, uu, s);
                    // Solve the piece and use it up to `e` or the first cell exit of
                    // any oscillator (the polynomial restricted to that part). A solve
                    // that fails (a fast transient, such as self-modulation running
                    // through an edge) is retried shorter.
                    let mut lc = e - u;
                    let mut tries = 0;
                    let (pt, ux, yn) = loop {
                        let slot = &mut self.slots[slot_of(lc)];
                        // exact: the slot's clock continues only at the very same length
                        #[allow(clippy::float_cmp)]
                        let other_len = slot.len != lc;
                        if slot.end >= 64.0 || other_len {
                            slot.end = 0.0;
                            slot.len = lc;
                        }
                        let a = slot.end;
                        let sh = a - u;
                        let fo = |uu: f64, s: &[f64; N]| field(&cells, &hold, uu - sh, s);
                        let p = collocate_warm(&fo, *y, a, a + lc, &mut slot.warm).map(|mut q| {
                            q.a -= sh;
                            q
                        });
                        let end = e.min(u + lc);
                        let mut ux = end;
                        if n_pieces < MAX_PIECES {
                            for k in 0..K {
                                ticks[k].wave.cell_levels(cells[k], &mut self.lv);
                                self.brk.clear();
                                roots(&p[k], u, end, &self.lv, false, &mut self.brk);
                                for &r in &self.brk {
                                    ux = ux.min(r);
                                }
                            }
                        }
                        let whole = ux >= end;
                        let pt = if whole {
                            p
                        } else {
                            let inv = 1.0 / (ux - u);
                            p.map(|q| q.on_domain(u, inv))
                        };
                        let yn: [f64; N] = std::array::from_fn(|v| pt[v].eval(ux));
                        slot.end = a + (ux - u);
                        tries += 1;
                        if yn.iter().all(|v| v.is_finite())
                            && (0..K).all(|k| (yn[k] - y[k]).abs() <= MAX_TRAVEL)
                        {
                            // the defect at the end of a whole piece (where the collocation
                            // is superconvergent), in units of the tolerance
                            if whole {
                                let fb = fz(ux, &yn);
                                for v in 0..K {
                                    let rate = pt[v].rate(ux);
                                    let bound = self.tol
                                        * DEFECT_BOUND
                                        * f64::EPSILON
                                        * (rate.abs() + 1.0 / 64.0);
                                    let x = (rate - fb[v]).abs() / bound;
                                    excess = if x > excess || x.is_nan() { x } else { excess };
                                }
                            }
                            break (pt, ux, yn);
                        }
                        if tries > MAX_REFITS {
                            return None;
                        }
                        slot.warm = ColWarm::default();
                        lc *= 0.125;
                    };
                    for k in 0..K {
                        self.pcs[k].push((pt[k], u, ux));
                    }
                    n_pieces += 1;

                    *y = yn;
                    u = ux;
                    if ux < e {
                        // past the exit, from the solution's continuation
                        let ua = (e - ux).mul_add(1e-6, ux);
                        for k in 0..K {
                            let th = pt[k].eval(ua);
                            cells[k] = ticks[k].wave.cell(th, ua, th - y[k]);
                        }
                    } else {
                        for k in 0..K {
                            cells[k] = cell_dir(k, &cells, &hold, u, y);
                        }
                    }
                }
            }
            let Some(k) = next.1 else { break };
            match ticks[k].events[ei[k]].1 {
                Event::Reset => y[k] = 0.0,
                Event::HoldOn => hold[k] = true,
                Event::HoldOff => hold[k] = false,
            }
            ei[k] += 1;
            u = ub;
            for kk in 0..K {
                cells[kk] = cell_dir(kk, &cells, &hold, u, y);
            }
        }
        for k in 0..K {
            y[k] = finish_phase(&ticks[k].wave, y[k]);
        }
        if excess.is_nan() {
            return None;
        }
        Some(excess)
    }
}

const _: () = assert!(COLLOCATION_STAGES == 7);

/// Refits of one piece (shortened to its cell exit, or after a failed solve).
const MAX_REFITS: usize = 12;
