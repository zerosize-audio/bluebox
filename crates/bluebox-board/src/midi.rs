//! MIDI at bit level: the input current loop through the optocoupler into the PIC's RX
//! pin, and a decoder for the waveform the PIC's TX pin sends out through the two
//! open-collector stages.
//!
//! The input path does not invert: current flowing (a 0 bit) lights the opto's LED and
//! pulls RX low.

use std::collections::VecDeque;

use crate::time::{TICK_HZ, Time};

/// MIDI bit rate.
pub const BAUD: u64 = 31_250;
/// Ticks per MIDI bit (exact).
pub const BIT: Time = Time(TICK_HZ / BAUD);

/// The RX line as the PIC sees it: queued level changes (opto delay included).
#[derive(Debug, Clone)]
pub struct MidiIn {
    changes: VecDeque<(Time, bool)>,
    level: bool,
    last: bool,
    end: Time,
    delay: Time,
    bit: Time,
    /// Bytes queued so far.
    pub bytes: u64,
}

impl MidiIn {
    /// An idle line; `delay` is the opto's propagation delay, `bit` the bit time.
    #[must_use]
    pub const fn new(delay: Time, bit: Time) -> Self {
        Self {
            changes: VecDeque::new(),
            level: true,
            last: true,
            end: Time::ZERO,
            delay,
            bit,
            bytes: 0,
        }
    }

    /// Queues `data` on the line back to back, the first start bit at `max(t, end of
    /// queued data)` (at the connector). Returns when the last stop bit ends.
    pub fn send(&mut self, t: Time, data: &[u8]) -> Time {
        let mut t = t.max(self.end);
        for &b in data {
            let frame = (u16::from(b) << 1) | 0x200;
            for i in 0..10u64 {
                let level = frame >> i & 1 != 0;
                if level != self.last {
                    self.last = level;
                    self.changes
                        .push_back((t + Time(self.bit.0 * i) + self.delay, level));
                }
            }
            t += Time(self.bit.0 * 10);
            self.bytes += 1;
        }
        self.end = t;
        t
    }

    /// When the queued data has been sent.
    #[must_use]
    pub const fn end(&self) -> Time {
        self.end
    }

    /// RX level at `t` (at or after the last [`Self::prune`] time).
    #[inline]
    #[must_use]
    pub fn level_at(&self, t: Time) -> bool {
        let Some(&(first_t, _)) = self.changes.front() else {
            return self.level;
        };
        if t < first_t {
            return self.level;
        }
        let n = self.changes.partition_point(|&(tc, _)| tc <= t);
        n.checked_sub(1).map_or(self.level, |i| self.changes[i].1)
    }

    /// Forgets changes at or before `t` (the reader will not look further back).
    pub fn prune(&mut self, t: Time) {
        while let Some(&(tc, l)) = self.changes.front() {
            if tc > t {
                break;
            }
            self.level = l;
            self.changes.pop_front();
        }
    }

    /// First queued change, if any.
    #[must_use]
    pub fn first_change(&self) -> Option<Time> {
        self.changes.front().map(|&(tc, _)| tc)
    }

    /// First change after `t`.
    #[must_use]
    pub fn next_change_after(&self, t: Time) -> Option<Time> {
        self.changes.iter().map(|&(tc, _)| tc).find(|&tc| tc > t)
    }
}

/// A byte decoded from the MIDI output waveform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MidiByte {
    /// Start-bit edge at the connector.
    pub t: Time,
    /// The byte.
    pub data: u8,
    /// Stop bit was high.
    pub framed: bool,
}

/// Decodes the TX waveform (8N1, bit centres sampled from the start-bit edge).
#[derive(Debug, Clone)]
pub struct MidiOutDecoder {
    level: bool,
    since: Time,
    start: Option<Time>,
    bits: u16,
    got: u8,
    bit: Time,
    /// Decoded bytes, oldest first.
    pub bytes: Vec<MidiByte>,
}

impl MidiOutDecoder {
    /// An idle (high) line.
    #[must_use]
    pub const fn new(bit: Time) -> Self {
        Self {
            level: true,
            since: Time::ZERO,
            start: None,
            bits: 0,
            got: 0,
            bit,
            bytes: Vec::new(),
        }
    }

    /// Takes samples at bit centres before `t` with the current level.
    pub fn flush(&mut self, t: Time) {
        while let Some(s) = self.start {
            let centre = s + Time(self.bit.0 * u64::from(self.got) + self.bit.0 / 2);
            if centre >= t {
                break;
            }
            self.bits |= u16::from(self.level) << self.got;
            self.got += 1;
            if self.got == 10 {
                self.bytes.push(MidiByte {
                    t: s,
                    data: (self.bits >> 1).to_le_bytes()[0],
                    framed: self.bits >> 9 & 1 != 0,
                });
                self.start = None;
            }
        }
    }

    /// The line changes to `level` at `t`.
    pub fn edge(&mut self, t: Time, level: bool) {
        self.flush(t);
        if level == self.level {
            return;
        }
        self.level = level;
        self.since = t;
        if !level && self.start.is_none() {
            self.start = Some(t);
            self.bits = 0;
            self.got = 0;
        }
    }

    /// The line level.
    #[must_use]
    pub const fn level(&self) -> bool {
        self.level
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_through_decoder() {
        let mut tx = MidiIn::new(Time::ZERO, BIT);
        let end = tx.send(Time(1000), &[0x90, 0x3C, 0x64]);
        let mut dec = MidiOutDecoder::new(BIT);
        while let Some(t) = tx.next_change_after(Time::ZERO) {
            let l = tx.level_at(t);
            tx.prune(t);
            dec.edge(t, l);
        }
        dec.flush(end + BIT);
        let got: Vec<u8> = dec.bytes.iter().map(|b| b.data).collect();
        assert_eq!(got, [0x90, 0x3C, 0x64]);
        assert!(dec.bytes.iter().all(|b| b.framed));
    }
}
