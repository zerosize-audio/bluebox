//! The CV path: DAC8531 output, the bipolar scaler, two 8-channel 74HC4051
//! de-multiplexers and sixteen hold capacitors.
//!
//! The PIC writes a 16-bit code to the DAC8531 (VDD = VREF = 5.000 V). An op-amp turns
//! its output into `VDAC = 2·Vdac − Vref` (−5 V … +5 V). Each 74HC4051 (VDD = Vref,
//! VEE = −5 V) connects `VDAC` to one of eight 0.01 µF hold capacitors while its enable
//! is low; the capacitors feed the voice chips' CV inputs directly.
//!
//! Every voltage here is a piecewise closed-form function of time,
//! `v(t) = a + b·(t − t0) + Σ cᵢ·e^{−(t − t0)/τᵢ}` ([`Segment`]):
//!
//! * the DAC output slews at its slew rate, then settles exponentially (the knee is
//!   where the exponential's slope equals the slew rate, so the slope is continuous);
//! * a connected capacitor charges through the switch's on-resistance (and its load)
//!   towards `VDAC`, which is a ramp or an exponential: the response is again a ramp
//!   plus two exponentials;
//! * a held capacitor decays through its load (Thevenin resistance and voltage, set
//!   per channel by the analog voice model) plus any leakage current;
//! * opening the switch injects a fixed charge into the capacitor.
//!
//! [`CvBank::voltage_at`] evaluates any channel at any time at or after its last event,
//! and [`CvBank::take_events`] hands out the new segments as they start.

use bluebox_math::Det as _;
use std::collections::VecDeque;

use crate::dac8531::{DacFrame, PowerMode};
use crate::time::Time;

/// Voice side: 0 = left voice chip (first 4051), 1 = right.
pub type Side = usize;

/// What hangs on one hold capacitor, as a Thevenin equivalent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvLoad {
    /// Load resistance in ohms.
    pub r_ohms: f64,
    /// Open-circuit voltage of the load.
    pub v_th: f64,
}

impl Default for CvLoad {
    // ASSUMPTION: until the voice model sets it, each CV input is a 1 GΩ load to 0 V.
    fn default() -> Self {
        Self {
            r_ohms: 1e9,
            v_th: 0.0,
        }
    }
}

/// Typical 74HC4051 on-resistance for a total supply `VCC − VEE` (TI CD74HC4051
/// typical values over the input range: 90 Ω at 4.5 V, 45 Ω at 9 V), interpolated
/// linearly in conductance and clamped outside that range.
///
/// ```
/// use bluebox_board::cv::hc4051_ron;
/// assert!((hc4051_ron(4.5) - 90.0).abs() < 1e-9);
/// assert!((hc4051_ron(10.0) - 45.0).abs() < 1e-9);
/// ```
#[must_use]
pub fn hc4051_ron(supply_v: f64) -> f64 {
    let (v0, g0, v1, g1) = (4.5, 1.0 / 90.0, 9.0, 1.0 / 45.0);
    let s = supply_v.clamp(v0, v1);
    1.0 / (g0 + (g1 - g0) * (s - v0) / (v1 - v0))
}

/// CV path parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvParams {
    /// Reference voltage (12 V × 10.0k / 24.0k from the reference op-amp).
    pub vref: f64,
    /// DAC8531 slew rate in V/s (1 V/µs typ).
    pub dac_slew: f64,
    // ASSUMPTION: 0.45 µs gives the data sheet's 8 µs typical settling to ±0.003 % FSR
    // for the 0200h → FD00h step at 1 V/µs (see the `dac_settling_matches_data_sheet`
    // test); the data sheet gives no small-signal figure.
    /// Time constant of the DAC's final exponential settling, in seconds.
    pub dac_tau: f64,
    /// 4051 on-resistance in ohms (VCC − VEE = 10 V here).
    pub ron_ohms: f64,
    /// Hold capacitor in farads.
    pub hold_cap: f64,
    // ASSUMPTION: the 74HC4051 data sheets do not specify charge injection; 1 pC.
    /// Charge removed from the hold capacitor when its switch opens, in coulombs.
    pub charge_injection: f64,
    // ASSUMPTION: typical leakage of a few pA is negligible; 0 by default (the data
    // sheets give only the ±0.4 µA maximum at ±5 V).
    /// Leakage current into each held capacitor, in amperes.
    pub leakage: f64,
    /// Address/enable change to the old channel opening (typ 27 ns at 5 V).
    pub t_off: Time,
    /// Address/enable change to a new channel closing when nothing was open
    /// (typ 19 ns at 5 V).
    pub t_on: Time,
    // ASSUMPTION: the data sheets only list break-before-make as a feature; the new
    // channel closes 8 ns after the old one opens.
    /// Break-before-make gap.
    pub bbm_gap: Time,
}

impl Default for CvParams {
    fn default() -> Self {
        Self {
            vref: 5.0,
            dac_slew: 1.0e6,
            dac_tau: 0.45e-6,
            ron_ohms: hc4051_ron(10.0),
            hold_cap: 0.01e-6,
            charge_injection: 1e-12,
            leakage: 0.0,
            t_off: Time::from_ns(27.0),
            t_on: Time::from_ns(19.0),
            bbm_gap: Time::from_ns(8.0),
        }
    }
}

/// `v(t) = a + b·(t − t0) + Σ cᵢ·e^{−(t − t0)/τᵢ}` for `t ≥ t0` (seconds, volts).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    /// Start.
    pub t0: Time,
    /// Constant term.
    pub a: f64,
    /// Slope in V/s.
    pub b: f64,
    /// `(cᵢ, τᵢ)` exponential terms (τ in seconds; unused terms have c = 0).
    pub terms: [(f64, f64); 2],
}

impl Segment {
    /// A constant voltage from `t0`.
    #[must_use]
    pub const fn constant(t0: Time, v: f64) -> Self {
        Self {
            t0,
            a: v,
            b: 0.0,
            terms: [(0.0, 1.0); 2],
        }
    }

    /// The voltage at `t` (times before `t0` read the value at `t0`).
    #[inline]
    #[must_use]
    pub fn at(&self, t: Time) -> f64 {
        let dt = t.saturating_sub(self.t0).as_secs();
        let mut v = self.a + self.b * dt;
        for &(c, tau) in &self.terms {
            if c != 0.0 {
                let x = dt / tau;
                if x < 750.0 {
                    v += c * (-x).det_exp();
                }
            }
        }
        v
    }

    /// The same function re-expressed from a later start `t1`.
    #[inline]
    #[must_use]
    pub fn rebased(&self, t1: Time) -> Self {
        let d = t1.saturating_sub(self.t0).as_secs();
        Self {
            t0: t1.max(self.t0),
            a: self.a + self.b * d,
            b: self.b,
            terms: self.terms.map(|(c, tau)| {
                if c == 0.0 {
                    (0.0, tau)
                } else {
                    let x = d / tau;
                    (if x < 750.0 { c * (-x).det_exp() } else { 0.0 }, tau)
                }
            }),
        }
    }

    /// `k·self + offset`.
    #[must_use]
    pub fn affine(&self, k: f64, offset: f64) -> Self {
        Self {
            t0: self.t0,
            a: k * self.a + offset,
            b: k * self.b,
            terms: self.terms.map(|(c, tau)| (k * c, tau)),
        }
    }

    /// Response of a first-order low-pass (time constant `tau`) whose input is this
    /// segment (at most one exponential term), starting from `v0` at `t0`.
    #[must_use]
    pub fn first_order_response(&self, v0: f64, tau: f64) -> Self {
        // u = U + S·dt + D·e^{−dt/τd}  →  v = (U − S·τ) + S·dt + A·e^{−dt/τd} + B·e^{−dt/τ}
        let (d, tau_d) = self
            .terms
            .iter()
            .copied()
            .find(|&(c, _)| c != 0.0)
            .unwrap_or((0.0, 1.0));
        let tau_d = if ((tau_d - tau) / tau).abs() < 1e-9 {
            tau_d * (1.0 + 1e-6)
        } else {
            tau_d
        };
        let p = self.a - self.b * tau;
        let a = d * tau_d / (tau_d - tau);
        Self {
            t0: self.t0,
            a: p,
            b: self.b,
            terms: [(a, tau_d), (v0 - p - a, tau)],
        }
    }
}

/// Why a channel's segment changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CvCause {
    /// The switch closed.
    Connect,
    /// The switch opened (charge injected).
    Disconnect,
    /// `VDAC` changed while connected (new code or the DAC's slew knee).
    Source,
    /// The load was changed.
    Load,
}

/// A channel's new voltage segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvEvent {
    /// Side (0 = left voice).
    pub side: Side,
    /// Channel 0–7.
    pub ch: u8,
    /// Cause.
    pub cause: CvCause,
    /// The voltage from `segment.t0` until the next event of this channel.
    pub segment: Segment,
}

/// A sample taken: the switch of `(side, ch)` opened at `t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvSample {
    /// Time the switch opened.
    pub t: Time,
    /// Side.
    pub side: Side,
    /// Channel.
    pub ch: u8,
    /// Last DAC code loaded.
    pub code: u16,
    /// Capacitor voltage just after opening (charge injection included).
    pub held: f64,
    /// `VDAC` the code asks for.
    pub target: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Channel {
    seg: Segment,
    connected: bool,
    load: CvLoad,
}

/// A mux switch action scheduled by an address or enable change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MuxAction {
    /// Open channel `ch`.
    Open(u8),
    /// Close channel `ch`.
    Close(u8),
}

/// One 74HC4051's control state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mux {
    enable_n: bool,
    addr: u8,
    /// Channel currently conducting.
    closed: Option<u8>,
    /// Channel the inputs select (after the switching delay).
    target: Option<u8>,
    /// Bumped on every input change; stale scheduled actions are dropped.
    generation: u64,
}

impl Default for Mux {
    fn default() -> Self {
        Self {
            enable_n: true,
            addr: 0,
            closed: None,
            target: None,
            generation: 0,
        }
    }
}

impl Mux {
    /// The channel conducting now.
    #[must_use]
    pub const fn closed(&self) -> Option<u8> {
        self.closed
    }

    /// Whether the mux is disabled with no target channel selected.
    #[inline]
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        self.target.is_none()
    }

    /// New control inputs at `t`; invokes `emit` for each switch action to schedule (at
    /// most two: an open then a close), tagged with the mux generation.
    pub(crate) fn inputs_into(
        &mut self,
        t: Time,
        enable_n: bool,
        addr: u8,
        p: &CvParams,
        mut emit: impl FnMut(Time, MuxAction, u64),
    ) {
        self.enable_n = enable_n;
        self.addr = addr & 7;
        let want = (!enable_n).then_some(self.addr);
        if want == self.target {
            return;
        }
        self.target = want;
        self.generation += 1;
        let g = self.generation;
        let mut close_at = t + p.t_on;
        if let Some(c) = self.closed
            && Some(c) != want
        {
            emit(t + p.t_off, MuxAction::Open(c), g);
            close_at = close_at.max(t + p.t_off + p.bbm_gap);
        }
        if let Some(c) = want
            && Some(c) != self.closed
        {
            emit(close_at, MuxAction::Close(c), g);
        }
    }

    /// New control inputs at `t`; returns the switch actions to schedule, tagged with
    /// the mux generation.
    pub fn inputs(
        &mut self,
        t: Time,
        enable_n: bool,
        addr: u8,
        p: &CvParams,
    ) -> Vec<(Time, MuxAction, u64)> {
        let mut out = Vec::new();
        self.inputs_into(t, enable_n, addr, p, |ta, a, g| out.push((ta, a, g)));
        out
    }

    /// Applies a scheduled action if it is still current. Returns whether it applied.
    pub const fn apply(&mut self, action: MuxAction, generation: u64) -> bool {
        match action {
            MuxAction::Open(c) => {
                let still_wanted = matches!(self.target, Some(x) if x == c);
                if matches!(self.closed, Some(x) if x == c) && !still_wanted {
                    self.closed = None;
                    true
                } else {
                    false
                }
            }
            MuxAction::Close(c) => {
                if generation == self.generation && self.closed.is_none() {
                    self.closed = Some(c);
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// The DAC, the scaler and the sixteen hold capacitors.
#[derive(Debug, Clone)]
pub struct CvBank {
    p: CvParams,
    /// DAC8531 output (0 … Vref).
    dac: Segment,
    dac_gen: u64,
    code: u16,
    ch: [[Channel; 8]; 2],
    /// Bitmask of currently connected channels (`bit = side * 8 + ch`).
    connected_mask: u16,
    events: VecDeque<CvEvent>,
    /// Second copy of the event stream for the analog voice link (unbounded while on).
    tap: Option<Vec<CvEvent>>,
    samples: Vec<CvSample>,
    log_limit: usize,
}

impl CvBank {
    /// Everything at 0 V at power-on (the DAC resets to code 0, so `VDAC` = −Vref
    /// once the reference is up).
    #[must_use]
    pub fn new(p: CvParams) -> Self {
        let ch = Channel {
            seg: Segment::constant(Time::ZERO, 0.0),
            connected: false,
            load: CvLoad::default(),
        };
        Self {
            p,
            dac: Segment::constant(Time::ZERO, 0.0),
            dac_gen: 0,
            code: 0,
            ch: [[ch; 8]; 2],
            connected_mask: 0,
            events: VecDeque::new(),
            tap: None,
            samples: Vec::new(),
            log_limit: 1 << 20,
        }
    }

    /// Sets how many events and samples are kept.
    pub const fn set_log_limit(&mut self, n: usize) {
        self.log_limit = n;
    }

    /// Parameters.
    #[must_use]
    pub const fn params(&self) -> &CvParams {
        &self.p
    }

    /// DAC8531 output voltage at `t`.
    #[must_use]
    pub fn dac_at(&self, t: Time) -> f64 {
        self.dac.at(t)
    }

    /// `VDAC` (the scaler output feeding both muxes) at `t`.
    #[must_use]
    pub fn vdac_at(&self, t: Time) -> f64 {
        2.0 * self.dac.at(t) - self.p.vref
    }

    fn vdac_segment(&self) -> Segment {
        self.dac.affine(2.0, -self.p.vref)
    }

    /// Hold-capacitor voltage of `(side, ch)` at `t`.
    #[must_use]
    pub fn voltage_at(&self, side: Side, ch: u8, t: Time) -> f64 {
        self.ch[side][usize::from(ch)].seg.at(t)
    }

    /// The current segment of `(side, ch)`.
    #[must_use]
    pub fn segment(&self, side: Side, ch: u8) -> Segment {
        self.ch[side][usize::from(ch)].seg
    }

    /// Whether `(side, ch)` is connected to `VDAC`.
    #[must_use]
    pub fn connected(&self, side: Side, ch: u8) -> bool {
        self.ch[side][usize::from(ch)].connected
    }

    /// Takes the segment changes since the last call.
    pub fn take_events(&mut self) -> Vec<CvEvent> {
        self.events.drain(..).collect()
    }

    /// Every sample taken (switch openings), oldest first.
    #[must_use]
    pub fn samples(&self) -> &[CvSample] {
        &self.samples
    }

    /// Sets the load of `(side, ch)` from `t` on.
    pub fn set_load(&mut self, t: Time, side: Side, ch: u8, load: CvLoad) {
        self.ch[side][usize::from(ch)].load = load;
        self.resegment(t, side, ch, CvCause::Load);
    }

    /// Starts or stops copying every new segment into the tap ([`Self::take_tap`]),
    /// which, unlike [`Self::take_events`], is never truncated.
    pub fn set_tap(&mut self, on: bool) {
        self.tap = on.then(Vec::new);
    }

    /// Takes the tapped segment changes since the last call (empty while the tap is off).
    pub fn take_tap(&mut self) -> Vec<CvEvent> {
        self.tap.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Whether the event tap is enabled and currently non-empty.
    #[inline]
    #[must_use]
    pub fn has_tap_events(&self) -> bool {
        self.tap.as_ref().is_some_and(|t| !t.is_empty())
    }

    /// Drains any tapped segment changes into `f` while preserving buffer capacity.
    #[inline]
    pub fn drain_tap(&mut self, mut f: impl FnMut(CvEvent)) {
        if let Some(tap) = &mut self.tap
            && !tap.is_empty()
        {
            for ev in tap.drain(..) {
                f(ev);
            }
        }
    }

    fn push_event(&mut self, ev: CvEvent) {
        if let Some(tap) = &mut self.tap {
            tap.push(ev);
        }
        if self.events.len() >= self.log_limit {
            self.events.pop_front();
        }
        self.events.push_back(ev);
    }

    /// Recomputes the segment of `(side, ch)` from `t` with its current connection.
    fn resegment(&mut self, t: Time, side: Side, ch: u8, cause: CvCause) {
        let params = self.p;
        let connected = self.ch[side][usize::from(ch)].connected;
        let vdac = connected.then(|| self.vdac_segment().rebased(t));
        let chan = &mut self.ch[side][usize::from(ch)];
        let v0 = chan.seg.at(t);
        let load = chan.load.r_ohms;
        let v_open = chan.load.v_th + params.leakage * load;
        chan.seg = if let Some(vdac) = vdac {
            let r_par = params.ron_ohms * load / (params.ron_ohms + load);
            let gain = load / (params.ron_ohms + load);
            vdac.affine(gain, (1.0 - gain) * v_open)
                .first_order_response(v0, r_par * params.hold_cap)
        } else {
            Segment::constant(t, v_open).first_order_response(v0, load * params.hold_cap)
        };
        chan.seg.t0 = t;
        let segment = chan.seg;
        self.push_event(CvEvent {
            side,
            ch,
            cause,
            segment,
        });
    }

    #[inline]
    fn resegment_connected(&mut self, t: Time) {
        let mut m = self.connected_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            #[allow(clippy::cast_possible_truncation)]
            self.resegment(t, idx >> 3, (idx & 7) as u8, CvCause::Source);
        }
    }

    /// A DAC frame loaded at `t`. Returns the time of the slew knee to report back
    /// through [`Self::dac_knee`] with the returned generation.
    pub fn dac_write(&mut self, t: Time, f: DacFrame) -> Option<(Time, u64)> {
        let p = self.p;
        self.code = f.code;
        let v0 = self.dac.at(t);
        let vf = if f.mode == PowerMode::Normal {
            p.vref * f64::from(f.code) / 65_536.0
        } else {
            // ASSUMPTION: in every power-down mode the scaler sees 0 V.
            0.0
        };
        self.dac_gen += 1;
        let delta = vf - v0;
        let knee = p.dac_slew * p.dac_tau;
        let ret = if delta.abs() > knee {
            let s = delta.signum();
            self.dac = Segment {
                t0: t,
                a: v0,
                b: s * p.dac_slew,
                terms: [(0.0, 1.0); 2],
            };
            let tk = t + Time::from_secs((delta.abs() - knee) / p.dac_slew);
            Some((tk, self.dac_gen))
        } else {
            self.dac = Segment {
                t0: t,
                a: vf,
                b: 0.0,
                terms: [(v0 - vf, p.dac_tau), (0.0, 1.0)],
            };
            None
        };
        self.resegment_connected(t);
        ret
    }

    /// The DAC's slew ramp of generation `generation` reached its knee at `t`.
    pub fn dac_knee(&mut self, t: Time, generation: u64) {
        if generation != self.dac_gen {
            return;
        }
        let p = self.p;
        let v = self.dac.at(t);
        let s = self.dac.b.signum();
        let vf = v + s * p.dac_slew * p.dac_tau;
        self.dac = Segment {
            t0: t,
            a: vf,
            b: 0.0,
            terms: [(v - vf, p.dac_tau), (0.0, 1.0)],
        };
        self.resegment_connected(t);
    }

    /// Switch `(side, ch)` closes at `t`.
    pub fn connect(&mut self, t: Time, side: Side, ch: u8) {
        self.ch[side][usize::from(ch)].connected = true;
        self.connected_mask |= 1u16 << (side * 8 + usize::from(ch));
        self.resegment(t, side, ch, CvCause::Connect);
    }

    /// Switch `(side, ch)` opens at `t`: charge injection, then hold.
    #[allow(clippy::many_single_char_names)]
    pub fn disconnect(&mut self, t: Time, side: Side, ch: u8) {
        let p = self.p;
        let target = 2.0 * p.vref * f64::from(self.code) / 65_536.0 - p.vref;
        let c = &mut self.ch[side][usize::from(ch)];
        let v = c.seg.at(t) - p.charge_injection / p.hold_cap;
        c.connected = false;
        self.connected_mask &= !(1u16 << (side * 8 + usize::from(ch)));
        let load = c.load.r_ohms;
        let v_open = c.load.v_th + p.leakage * load;
        let tau = load * p.hold_cap;
        let tau_d = if ((1.0 - tau) / tau).abs() < 1e-9 {
            1.0 + 1e-6
        } else {
            1.0
        };
        let a = 0.0 / (tau_d - tau);
        let segment = Segment {
            t0: t,
            a: v_open,
            b: 0.0,
            terms: [(a, tau_d), (v - v_open - a, tau)],
        };
        c.seg = segment;
        self.push_event(CvEvent {
            side,
            ch,
            cause: CvCause::Disconnect,
            segment,
        });
        if self.samples.len() < self.log_limit {
            self.samples.push(CvSample {
                t,
                side,
                ch,
                code: self.code,
                held: v,
                target,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_order_response_solves_the_ode() {
        // Input: ramp then check numerically against Euler integration.
        let u = Segment {
            t0: Time::ZERO,
            a: 1.0,
            b: 2e5,
            terms: [(0.5, 3e-7), (0.0, 1.0)],
        };
        let tau = 4.5e-7;
        let v = u.first_order_response(-2.0, tau);
        let (mut x, dt) = (-2.0, 1e-11);
        for i in 0..200_000u32 {
            let t = f64::from(i) * dt;
            let ut = u.at(Time::from_secs(t));
            x += (ut - x) / tau * dt;
        }
        let end = v.at(Time::from_secs(200_000.0 * 1e-11));
        assert!((x - end).abs() < 1e-3, "{x} vs {end}");
    }
}
