//! The trivial waveform and its discontinuities, shared by every competitor method.
//!
//! Per sample interval `[n, n+1)` (time in samples), the control inputs are taken the way
//! a practical phase-accumulator oscillator takes them:
//!
//! * the phase increment `inc = f(t)/f_s` is **held** over the interval, sampled at its
//!   midpoint `t = (n + ½)/f_s` (the midpoint rule: the best a held increment can do) —
//!   or, as a variant ([`RateHold::Linear`]), interpolated linearly between its values at
//!   the sample instants, so the phase is quadratic within the interval;
//! * the pulse width moves **linearly** from `w(n/f_s)` to `w((n+1)/f_s)`;
//! * the sync master runs at its constant increment.
//!
//! On that per-interval polynomial trajectory every breakpoint crossing — the wrap at the
//! period boundary in either direction, the pulse edge, the triangle's peak, the sync
//! reset — is located at its exact sub-sample time and reported as an [`Event`] with its
//! jump in value and in slope. The trivial samples `W(φ(n))` and the events are all a
//! BLEP-family method needs: it adds a correction kernel scaled by each event's jumps.
//! Slope changes caused by the increment itself changing from one interval to the next
//! are *not* events (practical BLEP oscillators do not correct them).

use crate::scenario::{MASTER_PHASE0, SLAVE_PHASE0, Scenario, Wave};

/// A discontinuity of the trivial waveform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Event {
    /// Time, samples (between sample `⌊t⌋` and the next).
    pub t: f64,
    /// Jump in value (after − before).
    pub dv: f64,
    /// Jump in slope, value per sample (after − before).
    pub ds: f64,
}

/// A rendered trivial waveform and its discontinuities.
#[derive(Debug, Clone, Default)]
pub struct Trivial {
    /// `W(φ)` at every sample instant.
    pub y: Vec<f64>,
    /// Discontinuities in time order.
    pub events: Vec<Event>,
}

/// Waveform value at phase `p ∈ [0, 1]` with width `w` (`p = 1` is the limit from
/// below, `p = 0` from above).
#[must_use]
pub fn value(wave: Wave, p: f64, w: f64) -> f64 {
    match wave {
        Wave::Saw => 2.0f64.mul_add(p, -1.0),
        Wave::Pulse => {
            if p < w {
                1.0
            } else {
                -1.0
            }
        }
        Wave::Tri => {
            if p < 0.5 {
                4.0f64.mul_add(p, -1.0)
            } else {
                4.0f64.mul_add(-p, 3.0)
            }
        }
    }
}

/// `dW/dφ` of the segment the phase is in when moving in direction `dir` (sign of the
/// increment) from `p`.
#[must_use]
pub fn slope(wave: Wave, p: f64, dir: f64) -> f64 {
    match wave {
        Wave::Saw => 2.0,
        Wave::Pulse => 0.0,
        Wave::Tri => {
            let lower = if dir >= 0.0 { p < 0.5 } else { p <= 0.5 };
            if lower { 4.0 } else { -4.0 }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    End,
    Wrap,
    Edge,
    Half,
    Sync,
}

/// How the phase increment is reconstructed within a sample interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RateHold {
    /// Held at its value at the interval's midpoint (phase linear in the interval): the
    /// classic phase accumulator.
    Held,
    /// Linear between its values at the interval's ends (phase quadratic): the first-order
    /// hold the Bluebox TZFM core uses (there with the modulator's value at each sample's
    /// end, i.e. one sample of latency).
    Linear,
}

/// Smallest root of `c0 + c1·x + c2·x²` in `(0, hi]`.
fn first_root(c0: f64, c1: f64, c2: f64, hi: f64) -> Option<f64> {
    let ok = |x: f64| (x > 0.0 && x <= hi).then_some(x);
    if c2 == 0.0 || c2.abs() * hi < 1e-14 * c1.abs() {
        return if c1 == 0.0 { None } else { ok(-c0 / c1) };
    }
    let disc = c1.mul_add(c1, -4.0 * c2 * c0);
    if disc < 0.0 {
        return None;
    }
    let q = -0.5 * (c1 + c1.signum() * disc.sqrt());
    let (a, b) = if q == 0.0 {
        let r = (-c0 / c2).max(0.0).sqrt();
        (r, -r)
    } else {
        (q / c2, c0 / q)
    };
    match (ok(a), ok(b)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Oscillator state.
#[derive(Debug, Clone)]
pub struct Osc {
    wave: Wave,
    /// Slave phase, `[0, 1]`.
    p: f64,
    /// Master phase, `[0, 1)`.
    pm: f64,
}

impl Osc {
    /// A new oscillator at the scenario's initial phases.
    #[must_use]
    pub const fn new(wave: Wave) -> Self {
        Self {
            wave,
            p: SLAVE_PHASE0,
            pm: MASTER_PHASE0,
        }
    }

    /// Advances over the interval starting at sample `n`, the increment moving linearly
    /// from `i0` to `i1` (equal for a held increment), the width from `w0` to `w1`, the
    /// master at increment `minc` (0: no sync); pushes the interval's events and returns
    /// the trivial value at its end.
    ///
    /// # Panics
    ///
    /// If the interval holds an absurd number of events (a bug).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn interval(
        &mut self,
        n: usize,
        i0: f64,
        i1: f64,
        w0: f64,
        w1: f64,
        minc: f64,
        ev: &mut Vec<Event>,
    ) -> f64 {
        let wave = self.wave;
        let dw = w1 - w0;
        let c2 = 0.5 * (i1 - i0);
        let rate = |tau: f64| (i1 - i0).mul_add(tau, i0);
        let mut tau = 0.0;
        for _ in 0..100_000 {
            let rem = 1.0 - tau;
            let r = rate(tau);
            let w = dw.mul_add(tau, w0);
            let mut dt = rem;
            let mut kind = Kind::End;
            // Wrap: the phase reaches 1 from below or 0 from above.
            let wrap = if (self.p >= 1.0 && r > 0.0) || (self.p <= 0.0 && r < 0.0) {
                Some(0.0)
            } else {
                let up = first_root(self.p - 1.0, r, c2, rem);
                let down = first_root(self.p, r, c2, rem);
                match (up, down) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                }
            };
            if let Some(t) = wrap
                && t <= dt
            {
                dt = t;
                kind = Kind::Wrap;
            }
            match wave {
                Wave::Pulse => {
                    if let Some(t) = first_root(self.p - w, r - dw, c2, rem)
                        && t < dt
                    {
                        dt = t;
                        kind = Kind::Edge;
                    }
                }
                Wave::Tri => {
                    if let Some(t) = first_root(self.p - 0.5, r, c2, rem)
                        && t < dt
                    {
                        dt = t;
                        kind = Kind::Half;
                    }
                }
                Wave::Saw => {}
            }
            if minc > 0.0 {
                let t = (1.0 - self.pm) / minc;
                if t < dt {
                    dt = t;
                    kind = Kind::Sync;
                }
            }
            let dt = dt.max(0.0);
            self.p = c2.mul_add(dt * dt, r.mul_add(dt, self.p));
            self.pm = minc.mul_add(dt, self.pm);
            tau += dt;
            let r = rate(tau);
            let dir = r.signum();
            let t_abs = n as f64 + tau.max(1e-9);
            let w = dw.mul_add(tau, w0);
            match kind {
                Kind::End => {
                    self.p = self.p.clamp(0.0, 1.0);
                    return value(wave, self.p, w1);
                }
                Kind::Wrap => {
                    // Direction of the wrap: the side the phase left from.
                    let upward = self.p > 0.5;
                    let (from, to) = if upward { (1.0, 0.0) } else { (0.0, 1.0) };
                    let dv = value(wave, to, w) - value(wave, from, w);
                    let ds = (slope(wave, to, dir) - slope(wave, from, dir)) * r;
                    self.p = to;
                    push(ev, t_abs, dv, ds);
                }
                Kind::Edge => {
                    // Direction from the relative rate; a tangency is no crossing.
                    let rel = r - dw;
                    self.p = w;
                    if rel != 0.0 {
                        push(ev, t_abs, if rel > 0.0 { -2.0 } else { 2.0 }, 0.0);
                    }
                }
                Kind::Half => {
                    self.p = 0.5;
                    push(ev, t_abs, 0.0, -8.0 * r.abs());
                }
                Kind::Sync => {
                    self.pm -= 1.0;
                    let from = self.p.clamp(0.0, 1.0);
                    let to = if r >= 0.0 { 0.0 } else { 1.0 };
                    let dv = value(wave, to, w) - value(wave, from, w);
                    let ds = (slope(wave, to, dir) - slope(wave, from, dir)) * r;
                    self.p = to;
                    push(ev, t_abs, dv, ds);
                }
            }
        }
        panic!("runaway event loop at sample {n}");
    }
}

fn push(ev: &mut Vec<Event>, t: f64, dv: f64, ds: f64) {
    if dv != 0.0 || ds != 0.0 {
        ev.push(Event { t, dv, ds });
    }
}

/// Renders `n` trivial samples of `s` at `fs` Hz, with every discontinuity.
#[must_use]
pub fn trivial(s: &Scenario, fs: f64, n: usize, hold: RateHold) -> Trivial {
    let h = 1.0 / fs;
    let mut osc = Osc::new(s.wave);
    let minc = s.master.map_or(0.0, |m| m * h);
    let mut out = Trivial {
        y: Vec::with_capacity(n),
        events: Vec::new(),
    };
    let mut w0 = s.width_at(0.0);
    let mut r0 = s.rate_at(0.0) * h;
    out.y.push(value(s.wave, osc.p, w0));
    for i in 0..n.saturating_sub(1) {
        let w1 = s.width_at((i + 1) as f64 * h);
        let r1 = s.rate_at((i + 1) as f64 * h) * h;
        let (a, b) = match hold {
            RateHold::Held => {
                let m = s.rate_at((i as f64 + 0.5) * h) * h;
                (m, m)
            }
            RateHold::Linear => (r0, r1),
        };
        let y = osc.interval(i, a, b, w0, w1, minc, &mut out.events);
        out.y.push(y);
        w0 = w1;
        r0 = r1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::{Fm, Group, Width};

    fn sc(wave: Wave, f0: f64) -> Scenario {
        Scenario {
            id: "t".into(),
            group: Group::Static,
            wave,
            f0,
            spacing: f0,
            width: Width::Const(0.3),
            fm: None,
            master: None,
        }
    }

    /// The events account for every jump: integrating the slope between samples and adding
    /// the jumps reproduces the trivial samples (saw, pulse, thru-zero, sync).
    #[test]
    fn events_explain_the_trivial_waveform() {
        let mut cases = vec![sc(Wave::Saw, 3000.0), sc(Wave::Pulse, 3000.0)];
        let mut tz = sc(Wave::Saw, 2000.0);
        tz.fm = Some(Fm {
            fm: 2820.0,
            index: 4.0,
        });
        cases.push(tz.clone());
        tz.wave = Wave::Pulse;
        tz.width = Width::Sine(740.0);
        tz.master = Some(1000.0);
        cases.push(tz);
        for (s, hold) in cases
            .iter()
            .flat_map(|s| [(s, RateHold::Held), (s, RateHold::Linear)])
        {
            let fs = 48_000.0;
            let r = trivial(s, fs, 4000, hold);
            let mut k = 0;
            for i in 0..r.y.len() - 1 {
                let mut jump = 0.0;
                while k < r.events.len() && r.events[k].t <= (i + 1) as f64 {
                    jump += r.events[k].dv;
                    k += 1;
                }
                let inc = match hold {
                    RateHold::Held => s.rate_at((i as f64 + 0.5) / fs) / fs,
                    RateHold::Linear => {
                        0.5 * (s.rate_at(i as f64 / fs) + s.rate_at((i + 1) as f64 / fs)) / fs
                    }
                };
                let smooth = if s.wave == Wave::Saw { 2.0 * inc } else { 0.0 };
                let d = r.y[i + 1] - r.y[i] - jump - smooth;
                assert!(
                    d.abs() < 1e-9,
                    "{:?} {hold:?} sample {i}: residual {d}",
                    s.wave
                );
            }
        }
    }

    /// Ten periods from the peak: 10 troughs and 9 more peaks, each a pure slope jump.
    #[test]
    fn triangle_corners() {
        let r = trivial(&sc(Wave::Tri, 1000.0), 48_000.0, 480, RateHold::Held);
        assert_eq!(r.events.len(), 19);
        for e in &r.events {
            assert!(e.dv.abs() < 1e-12);
            assert!((e.ds.abs() - 8.0 / 48.0).abs() < 1e-12);
        }
    }
}
