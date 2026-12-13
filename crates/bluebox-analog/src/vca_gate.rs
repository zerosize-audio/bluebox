//! Zero-cross VCA gate (an emulator add-on, not part of the stock instrument).
//!
//! A fast VCA envelope that opens while the signal at the VCA input is far from zero
//! steps the output: the familiar attack click (and with release 0 the same at note-off).
//! The gate sits between the firmware's gain CV and the VCA of one voice and makes every
//! opening and closing of the VCA happen where the VCA's input is at zero:
//!
//! * **Onset.** While the VCA is closed, a gain CV that rises above the closed threshold
//!   ([`CLOSED_GAIN`], −90 dB) is not passed on: the gate buffers it and keeps the gain
//!   at zero until the VCA input is at zero (see below). From there on the VCA plays the
//!   buffered CV, so the whole envelope keeps its shape, a constant lag behind the
//!   firmware.
//! * **Closing.** When the (lagged) CV falls below the threshold, the gate holds the last
//!   open CV until the input is at zero and closes there. A release of 0 therefore ends
//!   at zero too; a slow release has already faded to −90 dB and the hold is inaudible.
//!   Once closed, the lag is dropped (the gain is zero, so nothing jumps); a CV that
//!   opened again meanwhile waits for the next zero.
//! * **No fallback.** The gate waits as long as it takes. The input is "at zero" at a
//!   sign change or while its magnitude is below [`ZERO_CURRENT`] (−100 dB re a
//!   full-scale signal), so a silent input (oscillators off, nothing at the filter) opens
//!   at once, and an input left with a DC step gets there as the coupling capacitor
//!   discharges. A periodic signal crosses at least twice a period, so the wait is at
//!   most one period of its lowest component.
//! * **x-gate VCA** ([`VcaGate::XGate`]): the gate with every oscillator restarted at
//!   note onset: the instrument restarts the digital oscillators (osc 3/4) where the
//!   firmware's VCA word opens and the voices restart their analog oscillators when the
//!   restarted digital ones reach them (see [`crate::phase_reset`]). The gate ignores
//!   zeros for [`SETTLE_S`] after its onset and after each restart: a restart steps the
//!   oscillators while the filter still carries the old waveform, and that transient
//!   can swing the input through zero at a point that depends on where the old waveform
//!   was. After it the input is the restarted waveform, so every note opens at the same
//!   point of it.
//! * **True zero.** While closed the VCA's gain is exactly zero: neither its residual
//!   signal feedthrough (−100 dB) nor its control feedthrough reaches the output. Output
//!   noise of the VCA's output stage remains (it does not depend on the gain).
//!
//! "Zero" is the VCA's input current: the filter output through the 10 µF coupling
//! capacitor, which removes the DC (≈ 2 Hz high-pass), so the crossings are those of the
//! audio signal itself, and the VCA's output is zero exactly where its input current is.
//! Each voice (left and right channel) has its own gate and finds its own zero.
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
    /// The x-gate VCA: the zero-cross gate with every oscillator restarted at note
    /// onset (see the module docs).
    XGate,
}

impl VcaGate {
    /// Whether the gate is in the path.
    #[must_use]
    pub const fn gates(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether onsets restart the oscillators.
    #[must_use]
    pub const fn resets_phase(self) -> bool {
        matches!(self, Self::XGate)
    }
}

/// Current gain below which the VCA counts as closed (−90 dB, the CEM3396's specified
/// off attenuation).
pub const CLOSED_GAIN: f64 = 3.162_277_660_168_379_4e-5;
/// x-gate VCA: time after the onset and after each oscillator restart during which the
/// gate ignores zeros, s.
pub const SETTLE_S: f64 = 1.5e-3;
/// VCA input current below which the input counts as at zero, A: −100 dB re the
/// ≈ 100 µA of a full-scale filter output.
pub const ZERO_CURRENT: f64 = 1e-9;

/// What the gate passes to the VCA for one sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateOut {
    /// Gain CV, V.
    pub cv: f64,
    /// Factor on the VCA's gain: 0 is true zero, 1 the CV's own gain.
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
    /// CV open, VCA closed until the input is at zero.
    Waiting,
    /// VCA following the buffered CV.
    Running,
    /// Lagged CV closed, VCA held at its last open CV until the input is at zero.
    Holding,
}

/// Gate statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GateCounts {
    /// Openings and closings at a sign change of the input.
    pub crossings: u64,
    /// Openings and closings on an input below [`ZERO_CURRENT`].
    pub silent: u64,
    /// Longest wait for a zero, samples.
    pub longest_wait: usize,
}

/// The zero-cross gate of one voice.
#[derive(Debug, Clone)]
pub struct ZeroCrossGate {
    state: State,
    /// Firmware CV not yet passed to the VCA (the lag).
    buf: VecDeque<f64>,
    /// Samples spent waiting (or holding).
    wait: usize,
    /// Last open CV passed on.
    last_open: f64,
    prev_i: f64,
    /// Samples to ignore zeros for after an onset or restart, and those left.
    settle: usize,
    quiet: usize,
    counts: GateCounts,
}

impl ZeroCrossGate {
    /// A closed gate at sample rate `fs`.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a short positive duration in samples"
    )]
    pub fn new(fs: f64) -> Self {
        Self {
            state: State::Closed,
            // A 50 Hz period; it grows when a lower note needs more.
            buf: VecDeque::with_capacity((0.02 * fs) as usize),
            wait: 0,
            last_open: 0.0,
            prev_i: 0.0,
            settle: 0,
            quiet: 0,
            counts: GateCounts::default(),
        }
    }

    /// A closed gate at sample rate `fs` for a voice whose oscillators restart at each
    /// onset (x-gate VCA): it ignores zeros for [`SETTLE_S`] after its onset and after
    /// each [`Self::restart`].
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a short positive duration in samples"
    )]
    pub fn with_settle(fs: f64) -> Self {
        Self {
            settle: (SETTLE_S * fs).round() as usize,
            ..Self::new(fs)
        }
    }

    /// The oscillators restart at this sample (x-gate VCA): zeros are ignored for the
    /// settling time from here.
    pub const fn restart(&mut self) {
        self.quiet = self.settle;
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

    /// Statistics so far.
    #[must_use]
    pub const fn counts(&self) -> GateCounts {
        self.counts
    }

    /// Records an opening or closing at zero.
    fn at_zero(&mut self, crossed: bool) {
        if crossed {
            self.counts.crossings += 1;
        } else {
            self.counts.silent += 1;
        }
        self.counts.longest_wait = self.counts.longest_wait.max(self.wait);
    }

    /// One sample: firmware gain CV `cv`, VCA input current `i_in` of this sample, and
    /// the CV `v_closed` below which the VCA counts as closed.
    pub fn step(&mut self, cv: f64, i_in: f64, v_closed: f64) -> GateOut {
        let crossed = (i_in < 0.0) != (self.prev_i < 0.0);
        let zero = crossed || i_in.abs() < ZERO_CURRENT;
        self.prev_i = i_in;
        let quiet = self.quiet > 0;
        self.quiet = self.quiet.saturating_sub(1);
        if self.state == State::Closed {
            if cv < v_closed {
                return GateOut::CLOSED;
            }
            self.state = State::Waiting;
            self.wait = 0;
            self.quiet = self.quiet.max(self.settle);
        }
        self.buf.push_back(cv);
        match self.state {
            State::Waiting => {
                if !zero || quiet || self.wait < self.settle {
                    self.wait += 1;
                    return GateOut::CLOSED;
                }
                self.at_zero(crossed);
                self.state = State::Running;
                self.run(v_closed, zero, crossed)
            }
            State::Running => self.run(v_closed, zero, crossed),
            State::Holding => self.hold(v_closed, zero, crossed),
            State::Closed => unreachable!("left above"),
        }
    }

    /// Running: the lagged CV, unless it has closed.
    fn run(&mut self, v_closed: f64, zero: bool, crossed: bool) -> GateOut {
        let v = self.buf.pop_front().expect("buffer holds this sample");
        if v < v_closed {
            self.state = State::Holding;
            self.wait = 0;
            return self.hold(v_closed, zero, crossed);
        }
        self.last_open = v;
        GateOut { cv: v, scale: 1.0 }
    }

    /// Holding the last open CV until the input is at zero.
    fn hold(&mut self, v_closed: f64, zero: bool, crossed: bool) -> GateOut {
        if zero {
            self.at_zero(crossed);
            return self.close(v_closed);
        }
        self.wait += 1;
        GateOut {
            cv: self.last_open,
            scale: 1.0,
        }
    }

    /// Closes the VCA and drops the lag; CV that opened meanwhile waits again.
    fn close(&mut self, v_closed: f64) -> GateOut {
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
    /// Input amplitude, A.
    const AMP: f64 = 1e-4;

    #[allow(clippy::cast_precision_loss)]
    fn sine(f: f64, k: usize) -> f64 {
        AMP * (std::f64::consts::TAU * f * k as f64 / FS + 0.7).sin()
    }

    /// Largest sample-to-sample change of the sine.
    fn step(f: f64) -> f64 {
        AMP * std::f64::consts::TAU * f / FS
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
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let half = (FS / f / 2.0) as usize;
        assert!(first > 1000 && first - 1000 <= half + 1, "onset at {first}");
        assert!(sine(f, first).abs() <= step(f), "onset value");
        assert!(sine(f, last + 1).abs() <= step(f), "close value");
        // The whole note is shifted by the onset lag.
        assert!(last + 1 >= 40_000 + (first - 1000));
    }

    #[test]
    fn waits_as_long_as_it_takes() {
        // 20 Hz from phase 0.7: the first crossing is 19.4 ms on, past the old 10 ms
        // fallback.
        let f = 20.0;
        let mut g = ZeroCrossGate::new(FS);
        let out: Vec<_> = (0..40_000).map(|k| g.step(5.0, sine(f, k), THR)).collect();
        let first = out.iter().position(|o| o.scale > 0.0).unwrap();
        assert!(first > 3840, "opened after {first} samples");
        assert!(sine(f, first).abs() <= step(f));
        assert!(out[..first].iter().all(|o| *o == GateOut::CLOSED));
        assert_eq!(g.counts().crossings, 1);
        assert_eq!(g.counts().longest_wait, first);
    }

    #[test]
    fn silent_input_opens_at_once() {
        let mut g = ZeroCrossGate::new(FS);
        assert!(g.step(5.0, 0.0, THR).scale > 0.0);
        assert_eq!(g.counts().silent, 1);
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
        for k in 1..out.len() {
            if (out[k - 1].scale > 0.0) != (out[k].scale > 0.0) {
                assert!(sine(f, k).abs() <= step(f) * 1.01, "edge at {k}");
            }
        }
        assert!(out[59_999].scale > 0.0);
    }
}
