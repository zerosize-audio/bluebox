//! Oscillator phase reset at note onset (part of the zero-cross gate add-on,
//! [`crate::vca_gate::VcaGate::ZeroCrossReset`]; not part of the stock instrument).
//!
//! The analog oscillator of a voice is a ramp that the DSP's timer discharges through
//! the reset transistor once a period; the firmware runs the timer freely, so a note
//! starts wherever the ramp happens to be. With the phase reset, the voice restarts the
//! ramp itself when the gain CV rises above the VCA's closed threshold (the onset), and
//! from then on delays every reset pulse from the DSP by a constant, chosen so that the
//! next pulse comes one full period after the onset. The oscillator therefore keeps the
//! firmware's period (pitch, glide, modulation and the pulse width all come through
//! unchanged, only later) and starts every note at the same point of its cycle. The DSP
//! and its timers are not touched.
//!
//! The delay is at most one period of the oscillator before the onset. Thru-zero FM
//! sync instants of the voice are delayed alike. Hard sync between the two voices'
//! oscillators is not kept exact: each voice is reset and delayed on its own, so the
//! slave's restarts move against the master by the difference of the two delays.

use std::collections::VecDeque;

use crate::comparator::LogicEdge;

/// Reset pulse width used before the DSP has sent a pulse, s.
const DEFAULT_WIDTH: f64 = 2e-6;

/// The phase reset of one voice's oscillator.
#[derive(Debug, Clone)]
pub struct PhaseReset {
    /// Delay applied to the DSP's reset pulses, s.
    delay: f64,
    /// Time of the DSP's last rising (discharging) edge, undelayed.
    last_rise: Option<f64>,
    /// The DSP's last pulse width.
    width: f64,
    /// Delayed reset edges not yet due.
    pending: VecDeque<LogicEdge>,
    /// Delayed thru-zero FM sync instants not yet due.
    pending_sync: VecDeque<f64>,
    /// Whether the gain CV was below the threshold at the last sample.
    was_closed: bool,
    resets: u64,
}

impl Default for PhaseReset {
    fn default() -> Self {
        Self::new()
    }
}

impl PhaseReset {
    /// At rest: no delay, gain closed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            delay: 0.0,
            last_rise: None,
            width: DEFAULT_WIDTH,
            pending: VecDeque::new(),
            pending_sync: VecDeque::new(),
            was_closed: true,
            resets: 0,
        }
    }

    /// Onsets so far.
    #[must_use]
    pub const fn resets(&self) -> u64 {
        self.resets
    }

    /// Current delay of the DSP's reset pulses, s.
    #[must_use]
    pub const fn delay(&self) -> f64 {
        self.delay
    }

    fn onset(&mut self, t0: f64) {
        self.pending.retain(|e| e.time < t0);
        self.pending_sync.retain(|&t| t < t0);
        self.pending.push_back(LogicEdge::new(t0, true));
        self.pending
            .push_back(LogicEdge::new(t0 + self.width, false));
        if let Some(r) = self.last_rise {
            self.delay = t0 - r;
        }
        self.resets += 1;
    }

    /// One block of `n` samples of period `h` from time `t_start`: the DSP's reset edges
    /// `edges` and sync instants `sync` of the block, the gain CV at each sample (`gain`)
    /// and the closed threshold `v_closed`. Writes the edges and instants due in the block
    /// (before `t_start + n·h`) to `out` and `out_sync`.
    #[allow(clippy::too_many_arguments)]
    pub fn block(
        &mut self,
        t_start: f64,
        h: f64,
        n: usize,
        edges: &[LogicEdge],
        sync: &[f64],
        gain: impl Fn(usize) -> f64,
        v_closed: f64,
        out: &mut Vec<LogicEdge>,
        out_sync: &mut Vec<f64>,
    ) {
        let (mut ei, mut si) = (0, 0);
        for i in 0..n {
            #[allow(clippy::cast_precision_loss)]
            let t = (i as f64).mul_add(h, t_start);
            let t_next = t + h;
            let closed = gain(i) < v_closed;
            if self.was_closed && !closed {
                // Edges and instants before the onset first, at the old delay.
                while let Some(e) = edges.get(ei).filter(|e| e.time < t) {
                    self.edge(*e);
                    ei += 1;
                }
                while let Some(&s) = sync.get(si).filter(|&&s| s < t) {
                    self.pending_sync.push_back(s + self.delay);
                    si += 1;
                }
                self.onset(t);
            }
            self.was_closed = closed;
            while let Some(e) = edges.get(ei).filter(|e| e.time < t_next) {
                self.edge(*e);
                ei += 1;
            }
            while let Some(&s) = sync.get(si).filter(|&&s| s < t_next) {
                self.pending_sync.push_back(s + self.delay);
                si += 1;
            }
        }
        for e in &edges[ei..] {
            self.edge(*e);
        }
        for &s in &sync[si..] {
            self.pending_sync.push_back(s + self.delay);
        }
        #[allow(clippy::cast_precision_loss)]
        let end = (n as f64).mul_add(h, t_start);
        out.clear();
        while let Some(e) = self.pending.front().filter(|e| e.time < end) {
            out.push(*e);
            self.pending.pop_front();
        }
        out.sort_by(|a, b| a.time.total_cmp(&b.time));
        out_sync.clear();
        while let Some(&s) = self.pending_sync.front().filter(|&&s| s < end) {
            out_sync.push(s);
            self.pending_sync.pop_front();
        }
        out_sync.sort_by(f64::total_cmp);
    }

    fn edge(&mut self, e: LogicEdge) {
        if e.high {
            self.last_rise = Some(e.time);
        } else if let Some(r) = self.last_rise {
            let w = e.time - r;
            if w > 0.0 && w < 1e-3 {
                self.width = w;
            }
        }
        self.pending
            .push_back(LogicEdge::new(e.time + self.delay, e.high));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: f64 = 1.0 / 384_000.0;

    /// Reset pulses of period `p` from `t0`, width 2 µs, until `t_end`.
    fn train(t0: f64, p: f64, t_end: f64) -> Vec<LogicEdge> {
        let mut v = Vec::new();
        let mut t = t0;
        while t < t_end {
            v.push(LogicEdge::new(t, true));
            v.push(LogicEdge::new(t + 2e-6, false));
            t += p;
        }
        v
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn restarts_at_onset_and_keeps_the_period() {
        let p = 1.0 / 110.0;
        let edges = train(0.000_37, p, 0.2);
        let n = (0.2 / H) as usize;
        let on = 30_011;
        let mut r = PhaseReset::new();
        let (mut out, mut os) = (Vec::new(), Vec::new());
        let mut all = Vec::new();
        for b in (0..n).step_by(1000) {
            let t0 = b as f64 * H;
            let t1 = t0 + 1000.0 * H;
            let blk: Vec<_> = edges
                .iter()
                .copied()
                .filter(|e| e.time >= t0 && e.time < t1)
                .collect();
            r.block(
                t0,
                H,
                1000,
                &blk,
                &[],
                |i| if b + i >= on { 5.0 } else { 0.0 },
                0.2,
                &mut out,
                &mut os,
            );
            all.extend_from_slice(&out);
        }
        let rises: Vec<f64> = all.iter().filter(|e| e.high).map(|e| e.time).collect();
        let t_on = on as f64 * H;
        let k = rises
            .iter()
            .position(|&t| (t - t_on).abs() < 1e-12)
            .unwrap();
        // Before: the DSP's own phase; after: the period, from the onset.
        for w in rises[k..].windows(2) {
            assert!((w[1] - w[0] - p).abs() < 1e-9, "{}", w[1] - w[0]);
        }
        for w in rises[..k].windows(2) {
            assert!((w[1] - w[0] - p).abs() < 1e-9);
        }
        assert_eq!(r.resets(), 1);
    }
}
