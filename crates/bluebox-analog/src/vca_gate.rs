//! Zero-cross VCA gate (an emulator add-on, not part of the stock instrument).
//!
//! A fast VCA envelope that opens while the signal at the VCA input is far from zero
//! steps the output: the familiar attack click (and with release 0 the same at note-off).
//! The gate sits between the firmware's gain CV and the VCA of one voice and makes every
//! opening and closing of the VCA happen where the VCA's input crosses zero:
//!
//! * **Onset.** While the VCA is closed, a gain CV that rises above the closed threshold
//!   ([`CLOSED_GAIN`], −90 dB) is not passed on: the gate buffers it and keeps the gain
//!   at zero until the next zero crossing of the VCA input. From there on the VCA plays
//!   the buffered CV, so the whole envelope keeps its shape, a constant lag behind the
//!   firmware (at most [`MAX_WAIT_S`]).
//! * **Closing.** When the (lagged) CV falls below the threshold, the gate holds the last
//!   open CV until the next zero crossing and closes there. A release of 0 therefore ends
//!   on a crossing too; a slow release has already faded to −90 dB and the hold is
//!   inaudible. Once closed, the lag is dropped (the gain is zero, so nothing jumps); a
//!   CV that opened again meanwhile waits for the next crossing.
//! * **Timeout.** A signal that does not cross within [`MAX_WAIT_S`] (a very low note, DC,
//!   a near-silent input) is opened or closed with a raised-cosine fade of [`FADE_S`]
//!   instead.
//! * **True zero.** While closed the VCA's gain is exactly zero: neither its residual
//!   signal feedthrough (−100 dB) nor its control feedthrough reaches the output. Output
//!   noise of the VCA's output stage remains (it does not depend on the gain).
//!
//! "Zero" is the VCA's input current: the filter output through the 10 µF coupling
//! capacitor, which removes the DC (≈ 2 Hz high-pass), so the crossings are those of the
//! audio signal itself, and the VCA's output is zero exactly where its input current is.
//! Each voice (left and right channel) has its own gate and finds its own crossing.
//!
//! The envelope's other users (the firmware's filter envelope, mod-matrix routes from
//! the VCA envelope) stay on firmware time, so they lead the audible VCA by the lag.

use std::collections::VecDeque;

/// The VCA gate mode of a voice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VcaGate {
    /// Stock: the firmware's gain CV drives the VCA directly.
    #[default]
    Off,
    /// The zero-cross gate (see the module docs).
    ZeroCross,
}

/// Longest wait for a zero crossing before the gate fades instead, s.
pub const MAX_WAIT_S: f64 = 10e-3;
/// Length of the fallback fade, s.
pub const FADE_S: f64 = 1e-3;
/// Current gain below which the VCA counts as closed (−90 dB, the CEM3396's specified
/// off attenuation).
pub const CLOSED_GAIN: f64 = 3.162_277_660_168_379_4e-5;

/// What the gate passes to the VCA for one sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateOut {
    /// Gain CV, V.
    pub cv: f64,
    /// Factor on the VCA's gain: 0 is true zero, 1 the CV's own gain, in between a fade.
    pub scale: f64,
}

impl GateOut {
    const CLOSED: Self = Self {
        cv: 0.0,
        scale: 0.0,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// VCA closed, CV below the threshold.
    Closed,
    /// CV open, VCA closed until the next crossing.
    Waiting,
    /// VCA following the buffered CV.
    Running,
    /// Lagged CV closed, VCA held at its last open CV until the next crossing.
    Holding,
}

/// The zero-cross gate of one voice.
#[derive(Debug, Clone)]
pub struct ZeroCrossGate {
    state: State,
    /// Firmware CV not yet passed to the VCA (the lag).
    buf: VecDeque<f64>,
    /// Samples spent waiting (or holding).
    wait: usize,
    max_wait: usize,
    fade_len: usize,
    /// Fade position: `Some(k)` while fading (in when running, out when holding).
    fade: Option<usize>,
    /// Last open CV passed on.
    last_open: f64,
    prev_i: f64,
    crossings: u64,
    timeouts: u64,
}

impl ZeroCrossGate {
    /// A closed gate at sample rate `fs`.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "short positive durations in samples"
    )]
    pub fn new(fs: f64) -> Self {
        let max_wait = (MAX_WAIT_S * fs).round().max(1.0) as usize;
        Self {
            state: State::Closed,
            buf: VecDeque::with_capacity(4 * max_wait),
            wait: 0,
            max_wait,
            fade_len: (FADE_S * fs).round().max(1.0) as usize,
            fade: None,
            last_open: 0.0,
            prev_i: 0.0,
            crossings: 0,
            timeouts: 0,
        }
    }

    /// Current lag of the VCA behind the firmware's CV, samples.
    #[must_use]
    pub fn lag(&self) -> usize {
        self.buf.len()
    }

    /// Whether the VCA is closed (true zero gain).
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        matches!(self.state, State::Closed | State::Waiting)
    }

    /// Openings and closings on a zero crossing, and by the timeout fade.
    #[must_use]
    pub const fn counts(&self) -> (u64, u64) {
        (self.crossings, self.timeouts)
    }

    /// Raised-cosine fade-in factor at position `k`.
    fn ramp(&self, k: usize) -> f64 {
        #[allow(clippy::cast_precision_loss, reason = "small sample counts")]
        let x = (k + 1) as f64 / self.fade_len as f64;
        0.5f64.mul_add(-(std::f64::consts::PI * x.min(1.0)).cos(), 0.5)
    }

    /// One sample: firmware gain CV `cv`, VCA input current `i_in` of this sample, and
    /// the CV `v_closed` below which the VCA counts as closed.
    pub fn step(&mut self, cv: f64, i_in: f64, v_closed: f64) -> GateOut {
        let crossed = i_in == 0.0 || (i_in < 0.0) != (self.prev_i < 0.0);
        self.prev_i = i_in;
        if self.state == State::Closed {
            if cv < v_closed {
                return GateOut::CLOSED;
            }
            self.state = State::Waiting;
            self.wait = 0;
        }
        self.buf.push_back(cv);
        match self.state {
            State::Waiting => {
                self.wait += 1;
                if crossed {
                    self.crossings += 1;
                    self.fade = None;
                } else if self.wait >= self.max_wait {
                    self.timeouts += 1;
                    self.fade = Some(0);
                } else {
                    return GateOut::CLOSED;
                }
                self.state = State::Running;
                self.run(v_closed, crossed)
            }
            State::Running => self.run(v_closed, crossed),
            State::Holding => self.hold(v_closed, crossed),
            State::Closed => unreachable!("left above"),
        }
    }

    /// Running: the lagged CV, unless it has closed.
    fn run(&mut self, v_closed: f64, crossed: bool) -> GateOut {
        let v = self.buf.pop_front().expect("buffer holds this sample");
        if v < v_closed {
            self.state = State::Holding;
            self.wait = 0;
            self.fade = None;
            return self.hold(v_closed, crossed);
        }
        self.last_open = v;
        let scale = match self.fade {
            Some(k) => {
                let s = self.ramp(k);
                self.fade = (k + 1 < self.fade_len).then_some(k + 1);
                s
            }
            None => 1.0,
        };
        GateOut { cv: v, scale }
    }

    /// Holding the last open CV until a crossing (or the fade-out ends).
    fn hold(&mut self, v_closed: f64, crossed: bool) -> GateOut {
        if crossed {
            self.crossings += 1;
            return self.close(v_closed);
        }
        self.wait += 1;
        let scale = match self.fade {
            Some(k) if k + 1 >= self.fade_len => return self.close(v_closed),
            Some(k) => {
                self.fade = Some(k + 1);
                1.0 - self.ramp(k)
            }
            None if self.wait >= self.max_wait => {
                self.timeouts += 1;
                self.fade = Some(0);
                1.0
            }
            None => 1.0,
        };
        GateOut {
            cv: self.last_open,
            scale,
        }
    }

    /// Closes the VCA and drops the lag; CV that opened meanwhile waits again.
    fn close(&mut self, v_closed: f64) -> GateOut {
        self.fade = None;
        while self.buf.front().is_some_and(|&v| v < v_closed) {
            self.buf.pop_front();
        }
        if self.buf.is_empty() {
            self.state = State::Closed;
        } else {
            self.state = State::Waiting;
            self.wait = self.buf.len();
        }
        GateOut::CLOSED
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 384_000.0;
    const THR: f64 = 0.2;

    #[allow(clippy::cast_precision_loss)]
    fn sine(f: f64, k: usize) -> f64 {
        (std::f64::consts::TAU * f * k as f64 / FS + 0.7).sin()
    }

    /// The gate over a CV step to 5 V at `on` and back at `off`, with a sine of
    /// frequency `f` at the VCA input.
    fn run(f: f64, on: usize, off: usize, n: usize) -> Vec<GateOut> {
        let mut g = ZeroCrossGate::new(FS);
        (0..n)
            .map(|k| {
                let cv = if (on..off).contains(&k) { 5.0 } else { 0.0 };
                g.step(cv, sine(f, k), THR)
            })
            .collect()
    }

    #[test]
    fn opens_and_closes_on_crossings() {
        let f = 440.0;
        let out = run(f, 1000, 40_000, 60_000);
        let first = out.iter().position(|o| o.scale > 0.0).unwrap();
        let last = out.iter().rposition(|o| o.scale > 0.0).unwrap();
        let step = std::f64::consts::TAU * f / FS;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let half = (FS / f / 2.0) as usize;
        assert!(first > 1000 && first - 1000 <= half + 1, "onset at {first}");
        assert!(
            sine(f, first).abs() <= step,
            "onset value {}",
            sine(f, first)
        );
        assert!(
            sine(f, last + 1).abs() <= step,
            "close value {}",
            sine(f, last + 1)
        );
        assert!((out[first].scale - 1.0).abs() < f64::EPSILON);
        // The whole note is shifted by the onset lag.
        assert!(last + 1 >= 40_000 + (first - 1000));
    }

    #[test]
    fn times_out_with_a_fade() {
        // No crossing at all (DC at the input).
        let mut g = ZeroCrossGate::new(FS);
        let first = (0..20_000)
            .map(|_| g.step(5.0, 1.0, THR))
            .position(|o| o.scale > 0.0)
            .unwrap();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let wait = (MAX_WAIT_S * FS) as usize;
        assert_eq!(first + 1, wait);
        assert_eq!(g.counts(), (0, 1));
        let mut g = ZeroCrossGate::new(FS);
        let out: Vec<_> = (0..wait + 1000).map(|_| g.step(5.0, 1.0, THR)).collect();
        assert!(out[first].scale < 1e-3);
        assert!(out[first..].windows(2).all(|w| w[1].scale >= w[0].scale));
        assert!((out[wait + 999].scale - 1.0).abs() < 1e-12);
    }

    #[test]
    fn closed_is_true_zero() {
        let out = run(440.0, 1000, 2000, 10_000);
        assert!(out[..1000].iter().all(|o| *o == GateOut::CLOSED));
        assert!(out[9000..].iter().all(|o| *o == GateOut::CLOSED));
    }

    #[test]
    fn retrigger_while_holding_waits_for_the_next_crossing() {
        // Close at 20 000 and reopen 10 samples later, inside the hold.
        let f = 100.0;
        let mut g = ZeroCrossGate::new(FS);
        let out: Vec<_> = (0..60_000)
            .map(|k| {
                let cv = if (1000..20_000).contains(&k) || k >= 20_010 {
                    5.0
                } else {
                    0.0
                };
                g.step(cv, sine(f, k), THR)
            })
            .collect();
        let step = std::f64::consts::TAU * f / FS;
        for k in 1..out.len() {
            let (a, b) = (out[k - 1].scale > 0.0, out[k].scale > 0.0);
            if a != b {
                assert!(sine(f, k).abs() <= step * 1.01, "edge at {k}");
            }
        }
        assert!(out[59_999].scale > 0.0);
        assert!(g.lag() <= 4 * (MAX_WAIT_S * FS) as usize);
    }
}
