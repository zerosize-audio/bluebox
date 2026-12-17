//! Oscillator phase reset at note onset (part of the x-gate VCA add-on,
//! [`crate::vca_gate::VcaGate::XGate`]; not part of the stock instrument).
//!
//! The analog oscillator of a voice is a ramp that the DSP's timer discharges through
//! the reset transistor once a period; the firmware runs the timer freely, so a note
//! starts wherever the ramp happens to be. With the phase reset, the voice restarts the
//! ramp itself at each note onset it is given, and from then on delays every reset pulse
//! from the DSP by a constant, chosen so that the next pulse comes one full period after
//! the onset. The oscillator therefore keeps the firmware's period (pitch, glide,
//! modulation and the pulse width all come through unchanged, only later) and starts
//! every note at the same point of its cycle. The DSP and its timers are not touched.
//!
//! The onsets come from the instrument: it watches the firmware's VCA word, restarts the
//! digital oscillators there and passes the onset on, timed to when the restarted
//! digital oscillators reach the voice, so that all four oscillators start together.
//!
//! The delay is at most one period of the oscillator before the onset. Thru-zero FM
//! sync instants of the voice are delayed alike. Hard sync between the two voices'
//! oscillators is not kept exact: each voice is delayed on its own, so the slave's
//! restarts move against the master by the difference of the two delays.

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
    resets: u64,
}

impl Default for PhaseReset {
    fn default() -> Self {
        Self::new()
    }
}

impl PhaseReset {
    /// At rest: no delay.
    #[must_use]
    pub fn new() -> Self {
        Self {
            delay: 0.0,
            last_rise: None,
            width: DEFAULT_WIDTH,
            pending: VecDeque::new(),
            pending_sync: VecDeque::new(),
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

    /// One block ending at `t_end`: the DSP's reset edges `edges`, sync instants `sync`
    /// and the note onsets `onsets` of the block (each sorted). Writes the edges and
    /// instants due in the block (before `t_end`) to `out` and `out_sync`.
    pub fn block(
        &mut self,
        t_end: f64,
        edges: &[LogicEdge],
        sync: &[f64],
        onsets: &[f64],
        out: &mut Vec<LogicEdge>,
        out_sync: &mut Vec<f64>,
    ) {
        let (mut ei, mut si) = (0, 0);
        for &t0 in onsets {
            // Edges and instants before the onset first, at the old delay.
            while let Some(e) = edges.get(ei).filter(|e| e.time < t0) {
                self.edge(*e);
                ei += 1;
            }
            while let Some(&s) = sync.get(si).filter(|&&s| s < t0) {
                self.pending_sync.push_back(s + self.delay);
                si += 1;
            }
            self.onset(t0);
        }
        for e in &edges[ei..] {
            self.edge(*e);
        }
        for &s in &sync[si..] {
            self.pending_sync.push_back(s + self.delay);
        }
        out.clear();
        while let Some(e) = self.pending.front().filter(|e| e.time < t_end) {
            out.push(*e);
            self.pending.pop_front();
        }
        out.sort_by(|a, b| a.time.total_cmp(&b.time));
        out_sync.clear();
        while let Some(&s) = self.pending_sync.front().filter(|&&s| s < t_end) {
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
        let on: usize = 30_011;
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
            let t_on = on as f64 * H;
            let onsets: Vec<f64> = [t_on].into_iter().filter(|&t| t >= t0 && t < t1).collect();
            r.block(t1, &blk, &[], &onsets, &mut out, &mut os);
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

    #[test]
    fn at_rest_edges_pass_unchanged() {
        let mut r = PhaseReset::default();
        assert_eq!(r.resets(), 0);
        assert!(r.delay().abs() < f64::EPSILON);
        let edges = train(1e-3, 2e-3, 9e-3);
        let (mut out, mut os) = (Vec::new(), Vec::new());
        r.block(1e-2, &edges, &[2e-3, 4e-3], &[], &mut out, &mut os);
        assert_eq!(out, edges);
        assert_eq!(os, vec![2e-3, 4e-3]);
    }

    #[test]
    fn onset_delays_later_pulses_and_sync_instants() {
        let mut r = PhaseReset::new();
        let (mut out, mut os) = (Vec::new(), Vec::new());
        // A 3 µs DSP pulse at 1 ms sets the width; the onset at 1.5 ms restarts the ramp.
        let edges = [LogicEdge::new(1e-3, true), LogicEdge::new(1.003e-3, false)];
        r.block(1.2e-3, &edges, &[1.1e-3], &[], &mut out, &mut os);
        assert_eq!(out, edges.to_vec());
        assert_eq!(os, vec![1.1e-3]);
        // In the next block: a sync instant before the onset (old delay 0), the onset,
        // then a DSP pulse and a sync instant after it (new delay 0.5 ms).
        let edges = [LogicEdge::new(3e-3, true), LogicEdge::new(3.002e-3, false)];
        r.block(
            4e-3,
            &edges,
            &[1.4e-3, 3.1e-3],
            &[1.5e-3],
            &mut out,
            &mut os,
        );
        assert_eq!(r.resets(), 1);
        assert!((r.delay() - 0.5e-3).abs() < 1e-15);
        // The restart pulse carries the DSP's last width (3 µs); the delayed pulse is due
        // at 3.5 ms; its width is learned as 2 µs.
        assert_eq!(out.len(), 4);
        assert!(out[0].high && (out[0].time - 1.5e-3).abs() < 1e-15);
        assert!(!out[1].high && (out[1].time - 1.503e-3).abs() < 1e-15);
        assert!(out[2].high && (out[2].time - 3.5e-3).abs() < 1e-15);
        assert!(!out[3].high && (out[3].time - 3.502e-3).abs() < 1e-15);
        assert_eq!(os.len(), 2);
        assert!((os[0] - 1.4e-3).abs() < 1e-15 && (os[1] - 3.6e-3).abs() < 1e-15);
        // Edges not yet due stay pending to the next block.
        let edges = [
            LogicEdge::new(4.9e-3, true),
            LogicEdge::new(4.902e-3, false),
        ];
        r.block(5e-3, &edges, &[], &[], &mut out, &mut os);
        assert!(out.is_empty() && os.is_empty());
        r.block(5.5e-3, &[], &[], &[], &mut out, &mut os);
        assert_eq!(out.len(), 2);
        assert!((out[0].time - 5.4e-3).abs() < 1e-15);
    }

    #[test]
    fn a_new_onset_drops_pending_edges_after_it() {
        let mut r = PhaseReset::new();
        let (mut out, mut os) = (Vec::new(), Vec::new());
        r.block(
            1e-3,
            &[LogicEdge::new(0.5e-3, true)],
            &[],
            &[],
            &mut out,
            &mut os,
        );
        // Onset at 2 ms: delay 1.5 ms; the 3 ms pulse is pending for 4.5 ms.
        let late = [LogicEdge::new(3e-3, true), LogicEdge::new(3.002e-3, false)];
        r.block(3.5e-3, &late, &[3.1e-3], &[2e-3], &mut out, &mut os);
        assert_eq!(out.len(), 2, "only the restart pulse is due");
        // A second onset at 4 ms cancels the pending 4.5 ms pulse and sync instant.
        r.block(10e-3, &[], &[], &[4e-3], &mut out, &mut os);
        assert_eq!(r.resets(), 2);
        assert_eq!(out.len(), 2);
        assert!((out[0].time - 4e-3).abs() < 1e-15 && out[0].high);
        assert_eq!(os, [] as [f64; 0]);
        // The default width is used when no falling edge was seen.
        assert!((out[1].time - out[0].time - DEFAULT_WIDTH).abs() < 1e-15);
    }
}
