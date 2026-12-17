//! Polyphonic voice allocator and click-free voice-stealing crossfade envelope.
//!
//! Each voice in Bluebox's polyphonic mode is a complete independent emulated board.
//! [`PolyRouter`] assigns incoming MIDI Note On/Off messages across `N` voices (`1`, `4`,
//! or `8`), manages sustain pedal (`CC 64`) and All Notes/Sound Off (`CC 120`/`123`), and
//! broadcasts global controllers, pitch bend, aftertouch, clock, and `SysEx` to every voice.
//!
//! When a live voice must be stolen, [`PolyRouter`] schedules a raised-cosine anti-click
//! fade-out ([`StealEnvelope`]) before delaying the replacement Note On until the old
//! voice has smoothly reached zero, holds silence across the UART + PIC retrigger window,
//! and smoothly fades the new note in.

use std::f32::consts::PI;

use crate::engine::MidiEvent;

/// Raised-cosine fade-out duration before a stolen voice is retriggered (2.67 ms at 48 kHz).
pub const STEAL_FADE_OUT: u32 = 128;
/// Silent floor held after the delayed Note On while UART clocks in and PIC retriggers (2.33 ms).
pub const STEAL_MUTE_HOLD: u32 = 112;
/// Raised-cosine fade-in duration as the newly stolen note emerges (2.0 ms at 48 kHz).
pub const STEAL_FADE_IN: u32 = 96;

/// RMS threshold (~−72 dBFS) below which a releasing voice is considered silent.
pub const SILENCE_RMS: f32 = 2.5e-4;
/// Consecutive quiet chunks (~42 ms at 128 samples / 48 kHz) before a releasing voice
/// transitions automatically to [`VoiceState::Free`].
const QUIET_CHUNKS_TO_FREE: u16 = 16;
/// Consecutive quiet chunks (~170 ms at 128 samples / 48 kHz) while [`VoiceState::Free`]
/// before an idle polyphonic voice may enter sleep mode.
pub const SLEEP_QUIET_CHUNKS: u16 = 64;

/// Allocation state of a single synth voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceState {
    /// Silent and idle; stealing this voice adds zero latency and no crossfade.
    Free,
    /// Received Note Off and decaying through its release tail.
    Releasing,
    /// Key lifted while sustain pedal (`CC 64`) is held.
    Sustained,
    /// Physically held by an active Note On.
    Held,
}

/// One MIDI message routed to a specific voice slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedMidi {
    /// Target voice index (`0..voices`).
    pub voice: usize,
    /// Codec-sample timestamp at which the board should receive the bytes.
    pub stamp: u64,
    /// Raw MIDI bytes.
    pub data: [u8; 3],
    /// Number of valid bytes in `data` (`1..=3`).
    pub len: u8,
    /// When `Some(t)`, triggers an anti-click voice-stealing envelope at codec sample `t`
    /// and supersedes any earlier unsent Note On queued for this voice.
    pub steal_fade_at: Option<u64>,
}

#[derive(Debug, Clone, Copy)]
struct VoiceAlloc {
    state: VoiceState,
    note: Option<u8>,
    channel: u8,
    note_on_seq: u64,
    release_seq: u64,
    last_note_on_stamp: u64,
    rms: f32,
    quiet_chunks: u16,
    free_quiet_chunks: u16,
    /// True if the backing voice worker panicked and was taken offline.
    dead: bool,
}

impl Default for VoiceAlloc {
    fn default() -> Self {
        Self {
            state: VoiceState::Free,
            note: None,
            channel: 0,
            note_on_seq: 0,
            release_seq: 0,
            last_note_on_stamp: 0,
            rms: 0.0,
            quiet_chunks: 0,
            free_quiet_chunks: 0,
            dead: false,
        }
    }
}

/// Polyphonic MIDI voice allocator across `N` full synth boards.
#[derive(Debug, Clone)]
pub struct PolyRouter {
    voices: Vec<VoiceAlloc>,
    sustain: bool,
    seq: u64,
}

impl PolyRouter {
    /// Creates a router managing `voice_count` voices (clamped to at least 1).
    #[must_use]
    pub fn new(voice_count: usize) -> Self {
        Self {
            voices: vec![VoiceAlloc::default(); voice_count.max(1)],
            sustain: false,
            seq: 0,
        }
    }

    /// Number of managed voices.
    #[must_use]
    pub fn len(&self) -> usize {
        self.voices.len()
    }

    /// Whether the router has no voices (always false; at least 1 voice exists).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.voices.is_empty()
    }

    /// Resets all voices to [`VoiceState::Free`] and clears sustain state.
    pub fn reset(&mut self) {
        for v in &mut self.voices {
            *v = VoiceAlloc::default();
        }
        self.sustain = false;
        self.seq = 0;
    }

    /// Marks voices whose backing worker threads died so future notes avoid them.
    pub fn sync_dead(&mut self, dead_mask: u16) {
        for (i, v) in self.voices.iter_mut().enumerate() {
            let is_dead = i < 16 && (dead_mask & (1u16 << i)) != 0;
            if is_dead && !v.dead {
                v.dead = true;
                v.state = VoiceState::Free;
                v.note = None;
                v.rms = 0.0;
                v.quiet_chunks = 0;
                v.free_quiet_chunks = 0;
            }
        }
    }

    /// Updates each voice's smoothed output RMS so releasing voices that have decayed to
    /// silence become [`VoiceState::Free`], sustained-silent [`VoiceState::Free`] voices
    /// become eligible to sleep, and voice stealing prefers the quietest tail.
    pub fn update_rms(&mut self, rms_per_voice: &[f32]) {
        for (alloc, &rms) in self.voices.iter_mut().zip(rms_per_voice) {
            if alloc.dead {
                alloc.rms = 0.0;
                alloc.free_quiet_chunks = 0;
                continue;
            }
            alloc.rms = rms;
            match alloc.state {
                VoiceState::Releasing => {
                    alloc.free_quiet_chunks = 0;
                    if rms < SILENCE_RMS {
                        alloc.quiet_chunks = alloc.quiet_chunks.saturating_add(1);
                        if alloc.quiet_chunks >= QUIET_CHUNKS_TO_FREE {
                            alloc.state = VoiceState::Free;
                            alloc.note = None;
                            alloc.quiet_chunks = 0;
                        }
                    } else {
                        alloc.quiet_chunks = 0;
                    }
                }
                VoiceState::Free => {
                    if rms < SILENCE_RMS {
                        alloc.free_quiet_chunks = alloc.free_quiet_chunks.saturating_add(1);
                    } else {
                        alloc.free_quiet_chunks = 0;
                    }
                }
                VoiceState::Held | VoiceState::Sustained => {
                    alloc.free_quiet_chunks = 0;
                }
            }
        }
    }

    /// Whether `voice` has been [`VoiceState::Free`] and silent for at least
    /// [`SLEEP_QUIET_CHUNKS`] consecutive chunks and can safely be put to sleep.
    #[must_use]
    pub fn is_sleepable(&self, voice: usize) -> bool {
        self.voices.get(voice).is_some_and(|v| {
            !v.dead && v.state == VoiceState::Free && v.free_quiet_chunks >= SLEEP_QUIET_CHUNKS
        })
    }

    /// Resets `voice`'s idle-silence counter so it stays awake.
    pub fn wake_voice(&mut self, voice: usize) {
        if let Some(v) = self.voices.get_mut(voice) {
            v.free_quiet_chunks = 0;
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    /// Routes one stamped MIDI message into `out`.
    pub fn route(&mut self, ev: MidiEvent, out: &mut Vec<RoutedMidi>) {
        if ev.len == 0 {
            return;
        }
        if self.voices.len() == 1 {
            out.push(RoutedMidi {
                voice: 0,
                stamp: ev.stamp,
                data: ev.data,
                len: ev.len,
                steal_fade_at: None,
            });
            return;
        }

        let status_byte = ev.data[0];
        if status_byte >= 0xF0 {
            self.broadcast(ev, out);
            return;
        }

        let status = status_byte & 0xF0;
        let ch = status_byte & 0x0F;
        match status {
            0x90 if ev.len >= 3 && ev.data[2] > 0 => {
                self.route_note_on(ev.stamp, ch, ev.data[1] & 0x7F, ev.data[2] & 0x7F, out);
            }
            0x80 | 0x90 if ev.len >= 2 => {
                let vel = if status == 0x80 && ev.len >= 3 {
                    ev.data[2] & 0x7F
                } else {
                    0
                };
                self.route_note_off(ev.stamp, ch, ev.data[1] & 0x7F, vel, out);
            }
            0xB0 if ev.len >= 3 => {
                let cc = ev.data[1] & 0x7F;
                let val = ev.data[2] & 0x7F;
                match cc {
                    64 => self.route_sustain(ev.stamp, val >= 64, out),
                    120 | 123 => self.route_all_notes_off(ev, out),
                    _ => self.broadcast(ev, out),
                }
            }
            0xA0 if ev.len >= 3 => {
                let note = ev.data[1] & 0x7F;
                let mut matched = false;
                for (i, v) in self.voices.iter().enumerate() {
                    if v.note == Some(note) && v.state != VoiceState::Free {
                        out.push(RoutedMidi {
                            voice: i,
                            stamp: ev.stamp,
                            data: ev.data,
                            len: ev.len,
                            steal_fade_at: None,
                        });
                        matched = true;
                    }
                }
                if !matched {
                    self.broadcast(ev, out);
                }
            }
            _ => self.broadcast(ev, out),
        }
    }

    fn broadcast(&self, ev: MidiEvent, out: &mut Vec<RoutedMidi>) {
        for (voice, v) in self.voices.iter().enumerate() {
            if v.dead {
                continue;
            }
            out.push(RoutedMidi {
                voice,
                stamp: ev.stamp,
                data: ev.data,
                len: ev.len,
                steal_fade_at: None,
            });
        }
    }

    fn pick_voice(&self, note: u8) -> (usize, bool) {
        // 1. Retrigger same note if currently Held or Sustained.
        if let Some((i, v)) = self.voices.iter().enumerate().find(|(_, v)| {
            !v.dead
                && v.note == Some(note)
                && matches!(v.state, VoiceState::Held | VoiceState::Sustained)
        }) {
            return (i, v.rms >= SILENCE_RMS || v.state != VoiceState::Free);
        }

        // 2. Least-recently-used Free voice (round-robin across idle voices, zero latency).
        if let Some((i, _)) = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.dead && v.state == VoiceState::Free)
            .min_by_key(|(_, v)| (v.release_seq, v.note_on_seq))
        {
            return (i, false);
        }

        // 3. Quietest Releasing voice (least audible tail steal).
        if let Some((i, v)) = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.dead && v.state == VoiceState::Releasing)
            .min_by(|(_, a), (_, b)| {
                a.rms
                    .total_cmp(&b.rms)
                    .then_with(|| a.release_seq.cmp(&b.release_seq))
            })
        {
            return (i, v.rms >= SILENCE_RMS);
        }

        // 4. Oldest Sustained voice (key already lifted, held only by damper pedal).
        if let Some((i, _)) = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.dead && v.state == VoiceState::Sustained)
            .min_by_key(|(_, v)| v.note_on_seq)
        {
            return (i, true);
        }

        // 5. Oldest physically Held voice.
        let i = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.dead)
            .min_by_key(|(_, v)| v.note_on_seq)
            .map_or(0, |(i, _)| i);
        (i, true)
    }

    fn route_note_on(&mut self, stamp: u64, ch: u8, note: u8, vel: u8, out: &mut Vec<RoutedMidi>) {
        let (idx, mut needs_steal_fade) = self.pick_voice(note);
        let prev = self.voices[idx];
        if prev.state != VoiceState::Free && stamp <= prev.last_note_on_stamp {
            needs_steal_fade = true;
        }
        let seq = self.next_seq();

        let (on_stamp, steal_fade_at) = if needs_steal_fade {
            // Release the previous active note right away while the output fades to zero.
            if matches!(prev.state, VoiceState::Held | VoiceState::Sustained)
                && let Some(old_note) = prev.note
            {
                let off_stamp = stamp.max(prev.last_note_on_stamp.saturating_add(1));
                out.push(RoutedMidi {
                    voice: idx,
                    stamp: off_stamp,
                    data: [0x80 | prev.channel, old_note, 0],
                    len: 3,
                    steal_fade_at: None,
                });
            }
            let delayed = stamp
                .saturating_add(u64::from(STEAL_FADE_OUT))
                .max(prev.last_note_on_stamp.saturating_add(2));
            (delayed, Some(stamp))
        } else {
            (stamp, None)
        };

        out.push(RoutedMidi {
            voice: idx,
            stamp: on_stamp,
            data: [0x90 | ch, note, vel],
            len: 3,
            steal_fade_at,
        });

        self.voices[idx] = VoiceAlloc {
            state: VoiceState::Held,
            note: Some(note),
            channel: ch,
            note_on_seq: seq,
            release_seq: prev.release_seq,
            last_note_on_stamp: on_stamp,
            rms: prev.rms,
            quiet_chunks: 0,
            free_quiet_chunks: 0,
            dead: prev.dead,
        };
    }

    fn route_note_off(&mut self, stamp: u64, ch: u8, note: u8, vel: u8, out: &mut Vec<RoutedMidi>) {
        let mut matched = false;
        for idx in 0..self.voices.len() {
            if self.voices[idx].state == VoiceState::Held
                && self.voices[idx].note == Some(note)
                && self.voices[idx].channel == ch
            {
                self.release_voice(idx, stamp, vel, out);
                matched = true;
            }
        }
        if !matched {
            // Fallback: match regardless of channel (the firmware receives omni by default).
            for idx in 0..self.voices.len() {
                if self.voices[idx].state == VoiceState::Held && self.voices[idx].note == Some(note)
                {
                    self.release_voice(idx, stamp, vel, out);
                }
            }
        }
    }

    fn release_voice(&mut self, idx: usize, stamp: u64, vel: u8, out: &mut Vec<RoutedMidi>) {
        if self.sustain {
            self.voices[idx].state = VoiceState::Sustained;
            return;
        }
        let seq = self.next_seq();
        let v = &mut self.voices[idx];
        v.state = VoiceState::Releasing;
        v.release_seq = seq;
        v.quiet_chunks = 0;
        if let Some(note) = v.note {
            let off_stamp = stamp.max(v.last_note_on_stamp.saturating_add(1));
            out.push(RoutedMidi {
                voice: idx,
                stamp: off_stamp,
                data: [0x80 | v.channel, note, vel],
                len: 3,
                steal_fade_at: None,
            });
        }
    }

    fn route_sustain(&mut self, stamp: u64, down: bool, out: &mut Vec<RoutedMidi>) {
        self.sustain = down;
        if down {
            return;
        }
        for idx in 0..self.voices.len() {
            if self.voices[idx].state == VoiceState::Sustained {
                let seq = self.next_seq();
                let v = &mut self.voices[idx];
                v.state = VoiceState::Releasing;
                v.release_seq = seq;
                v.quiet_chunks = 0;
                if let Some(note) = v.note {
                    let off_stamp = stamp.max(v.last_note_on_stamp.saturating_add(1));
                    out.push(RoutedMidi {
                        voice: idx,
                        stamp: off_stamp,
                        data: [0x80 | v.channel, note, 0],
                        len: 3,
                        steal_fade_at: None,
                    });
                }
            }
        }
    }

    fn route_all_notes_off(&mut self, ev: MidiEvent, out: &mut Vec<RoutedMidi>) {
        self.sustain = false;
        for idx in 0..self.voices.len() {
            let seq = self.next_seq();
            let v = &mut self.voices[idx];
            if matches!(v.state, VoiceState::Held | VoiceState::Sustained) {
                v.state = VoiceState::Releasing;
                v.release_seq = seq;
                v.quiet_chunks = 0;
            }
            let stamp = ev.stamp.max(v.last_note_on_stamp.saturating_add(1));
            out.push(RoutedMidi {
                voice: idx,
                stamp,
                data: ev.data,
                len: ev.len,
                steal_fade_at: None,
            });
        }
    }
}

/// Per-voice smooth raised-cosine anti-click envelope for voice stealing.
#[derive(Debug, Clone, Copy)]
pub struct StealEnvelope {
    phase: StealPhase,
    gain: f32,
    pending_start: Option<u64>,
}

#[derive(Debug, Clone, Copy)]
enum StealPhase {
    Open,
    FadeOut { start_gain: f32, pos: u32 },
    MuteHold { pos: u32 },
    FadeIn { pos: u32 },
}

impl Default for StealEnvelope {
    fn default() -> Self {
        Self {
            phase: StealPhase::Open,
            gain: 1.0,
            pending_start: None,
        }
    }
}

impl StealEnvelope {
    /// Schedules a click-free fade-out -> mute-hold -> fade-in cycle starting at
    /// output codec sample `at_sample`.
    pub fn schedule(&mut self, at_sample: u64) {
        self.pending_start = Some(at_sample);
    }

    /// Resets to open unity gain (e.g. on reboot or panic).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Advances one codec sample at `sample_idx` and returns the smooth scalar gain in `[0, 1]`.
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    pub fn next_gain(&mut self, sample_idx: u64) -> f32 {
        if let Some(start) = self.pending_start
            && sample_idx >= start
        {
            self.pending_start = None;
            self.phase = StealPhase::FadeOut {
                start_gain: self.gain,
                pos: 0,
            };
        }

        match self.phase {
            StealPhase::Open => {
                self.gain = 1.0;
            }
            StealPhase::FadeOut { start_gain, pos } => {
                let next_pos = pos + 1;
                let u = next_pos as f32 / STEAL_FADE_OUT as f32;
                self.gain = start_gain * 0.5 * (1.0 + (u * PI).cos());
                if next_pos >= STEAL_FADE_OUT {
                    self.gain = 0.0;
                    self.phase = StealPhase::MuteHold { pos: 0 };
                } else {
                    self.phase = StealPhase::FadeOut {
                        start_gain,
                        pos: next_pos,
                    };
                }
            }
            StealPhase::MuteHold { pos } => {
                self.gain = 0.0;
                let next_pos = pos + 1;
                if next_pos >= STEAL_MUTE_HOLD {
                    self.phase = StealPhase::FadeIn { pos: 0 };
                } else {
                    self.phase = StealPhase::MuteHold { pos: next_pos };
                }
            }
            StealPhase::FadeIn { pos } => {
                let next_pos = pos + 1;
                let u = next_pos as f32 / STEAL_FADE_IN as f32;
                self.gain = 0.5 * (1.0 - (u * PI).cos());
                if next_pos >= STEAL_FADE_IN {
                    self.gain = 1.0;
                    self.phase = StealPhase::Open;
                } else {
                    self.phase = StealPhase::FadeIn { pos: next_pos };
                }
            }
        }
        self.gain
    }
}

/// Symmetric interleaved stereo pan position in `[-1.0, +1.0]` for voice `v` out of `voices`.
///
/// Interleaves voices from the center outward in balanced L/R pairs so even 2- or 3-note
/// intervals sit symmetrically across the stereo field (`N = 4`: `-1/3, +1/3, -1, +1`;
/// `N = 8`: `-1/7, +1/7, -3/7, +3/7, -5/7, +5/7, -1, +1`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn voice_pan_position(voice: usize, voices: usize) -> f32 {
    if voices <= 1 {
        return 0.0;
    }
    let pair = voice / 2;
    let sign = if voice.is_multiple_of(2) { -1.0 } else { 1.0 };
    (sign * (2 * pair + 1) as f32 / (voices - 1) as f32).clamp(-1.0, 1.0)
}

/// Constant-power true-stereo panner preserving full stereo image at `pan == 0.0` and
/// cross-feeding the attenuated side into the target side so single-channel content
/// (e.g. L/R filter split or stereo delay taps) is never lost at hard pan.
#[inline]
#[must_use]
pub fn pan_stereo(sample: [f32; 2], pan: f32) -> [f32; 2] {
    let pan = pan.clamp(-1.0, 1.0);
    if pan.abs() < 1e-6 {
        return sample;
    }
    let amt = pan.abs();
    let (sin_a, cos_a) = (amt * std::f32::consts::FRAC_PI_2).sin_cos();
    let mix = (1.0 + sin_a * sin_a).sqrt();
    let blend = amt * 0.5;
    let [left, right] = sample;
    if pan > 0.0 {
        [cos_a * left, mix * ((1.0 - blend) * right + blend * left)]
    } else {
        [mix * ((1.0 - blend) * left + blend * right), cos_a * right]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note_on(stamp: u64, note: u8, vel: u8) -> MidiEvent {
        MidiEvent {
            stamp,
            data: [0x90, note, vel],
            len: 3,
        }
    }

    fn note_off(stamp: u64, note: u8) -> MidiEvent {
        MidiEvent {
            stamp,
            data: [0x80, note, 0],
            len: 3,
        }
    }

    fn cc(stamp: u64, num: u8, val: u8) -> MidiEvent {
        MidiEvent {
            stamp,
            data: [0xB0, num, val],
            len: 3,
        }
    }

    #[test]
    fn allocates_free_voices_without_steal_delay() {
        let mut r = PolyRouter::new(4);
        let mut out = Vec::new();
        for (i, note) in [60, 64, 67, 72].into_iter().enumerate() {
            out.clear();
            r.route(note_on(100 + i as u64 * 10, note, 100), &mut out);
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].voice, i);
            assert_eq!(out[0].stamp, 100 + i as u64 * 10);
            assert_eq!(out[0].steal_fade_at, None);
        }
    }

    #[test]
    fn steals_oldest_held_voice_with_anti_click_delay_and_release() {
        let mut r = PolyRouter::new(4);
        let mut out = Vec::new();
        for (i, note) in [60, 64, 67, 72].into_iter().enumerate() {
            r.route(note_on(100 + i as u64 * 10, note, 100), &mut out);
        }
        out.clear();
        // 5th note steals voice 0 (oldest held: note 60).
        r.route(note_on(200, 76, 110), &mut out);
        assert_eq!(out.len(), 2);
        // Immediate Note Off for old note 60 on voice 0.
        assert_eq!(out[0].voice, 0);
        assert_eq!(out[0].stamp, 200);
        assert_eq!(out[0].data, [0x80, 60, 0]);
        assert_eq!(out[0].steal_fade_at, None);
        // Delayed Note On for new note 76 on voice 0 with anti-click fade scheduled at 200.
        assert_eq!(out[1].voice, 0);
        assert_eq!(out[1].stamp, 200 + u64::from(STEAL_FADE_OUT));
        assert_eq!(out[1].data, [0x90, 76, 110]);
        assert_eq!(out[1].steal_fade_at, Some(200));
    }

    #[test]
    fn prefers_quietest_releasing_voice_over_held_voices() {
        let mut r = PolyRouter::new(4);
        let mut out = Vec::new();
        for note in [60, 64, 67, 72] {
            r.route(note_on(100, note, 100), &mut out);
        }
        // Release voices 1 (note 64) and 2 (note 67); voice 2 is quieter.
        r.route(note_off(150, 64), &mut out);
        r.route(note_off(150, 67), &mut out);
        r.update_rms(&[0.5, 0.20, 0.04, 0.5]);

        out.clear();
        r.route(note_on(200, 76, 100), &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].voice, 2);
        assert_eq!(out[0].steal_fade_at, Some(200));
    }

    #[test]
    fn sustain_pedal_holds_until_released_and_broadcasts_other_ccs() {
        let mut r = PolyRouter::new(4);
        let mut out = Vec::new();
        r.route(note_on(100, 60, 100), &mut out);
        r.route(cc(110, 64, 127), &mut out);
        out.clear();
        // Note Off while sustain is down must NOT release the board yet.
        r.route(note_off(120, 60), &mut out);
        assert_eq!(out, [] as [RoutedMidi; 0]);

        // Mod wheel CC 1 broadcasts to all 4 voices.
        r.route(cc(130, 1, 80), &mut out);
        assert_eq!(out.len(), 4);
        out.clear();

        // Lifting sustain pedal releases voice 0.
        r.route(cc(140, 64, 0), &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].voice, 0);
        assert_eq!(out[0].data, [0x80, 60, 0]);
    }

    #[test]
    fn note_off_never_precedes_delayed_stolen_note_on() {
        let mut r = PolyRouter::new(4);
        let mut out = Vec::new();
        for note in [60, 64, 67, 72] {
            r.route(note_on(100, note, 100), &mut out);
        }
        out.clear();
        // Steal voice 0 at 200 -> Note On lands at 200 + 128 = 328.
        r.route(note_on(200, 76, 100), &mut out);
        let on_stamp = out.last().unwrap().stamp;
        out.clear();
        // Ultra-short Note Off at 210 must be clamped after `on_stamp`.
        r.route(note_off(210, 76), &mut out);
        assert_eq!(out.len(), 1);
        assert!(out[0].stamp > on_stamp);
    }

    #[test]
    fn steal_envelope_masks_worst_case_step_discontinuity_click_free() {
        let mut env = StealEnvelope::default();
        let steal_at = 50_u64;
        env.schedule(steal_at);

        let mut prev = 1.0_f32;
        let mut max_step = 0.0_f32;
        let jump_sample = steal_at + u64::from(STEAL_FADE_OUT) + 40;
        for s in 0..500_u64 {
            // Worst-case hard polarity flip (+1.0 -> -1.0) right inside the retrigger window.
            let raw = if s < jump_sample { 1.0_f32 } else { -1.0_f32 };
            let g = env.next_gain(s);
            let y = raw * g;
            if s > 0 {
                max_step = max_step.max((y - prev).abs());
            }
            if s == jump_sample {
                assert!(g.abs() < 1e-6, "polarity jump must occur at zero gain");
            }
            prev = y;
        }
        // Maximum sample-to-sample delta stays < 0.02 (completely click-free).
        assert!(max_step < 0.02, "max sample jump was {max_step}");
        assert!((env.next_gain(600) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn double_steal_remains_continuous_without_gain_jump() {
        let mut env = StealEnvelope::default();
        env.schedule(10);
        let mut prev = 1.0_f32;
        let mut max_delta = 0.0_f32;
        for s in 0..650_u64 {
            // Re-steal halfway through the first fade-in.
            if s == 10 + u64::from(STEAL_FADE_OUT + STEAL_MUTE_HOLD) + 40 {
                env.schedule(s);
            }
            let g = env.next_gain(s);
            if s > 0 {
                max_delta = max_delta.max((g - prev).abs());
            }
            prev = g;
        }
        assert!(max_delta < 0.02, "double steal jumped by {max_delta}");
        assert!((env.next_gain(650) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn voice_pan_positions_are_symmetric_and_center_outward() {
        assert!((voice_pan_position(0, 1)).abs() < 1e-6);
        let p4: Vec<f32> = (0..4).map(|v| voice_pan_position(v, 4)).collect();
        assert!((p4[0] + 1.0 / 3.0).abs() < 1e-6);
        assert!((p4[1] - 1.0 / 3.0).abs() < 1e-6);
        assert!((p4[2] + 1.0).abs() < 1e-6);
        assert!((p4[3] - 1.0).abs() < 1e-6);
        assert!(p4.iter().sum::<f32>().abs() < 1e-6);

        let p8: Vec<f32> = (0..8).map(|v| voice_pan_position(v, 8)).collect();
        assert!(p8.iter().sum::<f32>().abs() < 1e-6);
        assert!((p8[0] + p8[1]).abs() < 1e-6);
        assert!((p8[6] + 1.0).abs() < 1e-6);
        assert!((p8[7] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn pan_stereo_is_identity_at_center_constant_power_and_preserves_split_channels() {
        // Exact identity at center.
        let s = [0.35_f32, -0.72_f32];
        let centered = pan_stereo(s, 0.0);
        assert_eq!(centered[0].to_bits(), s[0].to_bits());
        assert_eq!(centered[1].to_bits(), s[1].to_bits());

        // Constant power across all pan angles for equal L=R signal.
        for step in -10_i16..=10 {
            let pan = f32::from(step) / 10.0;
            let [l, r] = pan_stereo([1.0, 1.0], pan);
            let power = l * l + r * r;
            assert!(
                (power - 2.0).abs() < 1e-5,
                "non-constant power {power} at pan={pan}"
            );
        }

        // Left-only audio still appears on right channel when panned hard right (no dropped signal).
        let [l, r] = pan_stereo([1.0, 0.0], 1.0);
        assert!(l.abs() < 1e-6);
        assert!((r - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    }

    #[test]
    fn sleepable_transitions_and_wakes_on_note_on_or_explicit_wake() {
        let mut r = PolyRouter::new(4);
        let mut out = Vec::new();
        for v in 0..4 {
            assert!(!r.is_sleepable(v));
        }

        // 63 quiet chunks while Free -> not yet sleepable.
        for _ in 0..(SLEEP_QUIET_CHUNKS - 1) {
            r.update_rms(&[0.0; 4]);
        }
        assert!(!r.is_sleepable(0));

        // 64th quiet chunk -> all 4 voices become sleepable.
        r.update_rms(&[0.0; 4]);
        for v in 0..4 {
            assert!(r.is_sleepable(v), "voice {v} should be sleepable");
        }

        // Explicit wake clears sleepable on voice 2 only.
        r.wake_voice(2);
        assert!(!r.is_sleepable(2));
        assert!(r.is_sleepable(0));

        // Note On wakes allocated voice 0 immediately.
        r.route(note_on(100, 60, 100), &mut out);
        assert_eq!(out[0].voice, 0);
        assert!(!r.is_sleepable(0));
        assert!(r.is_sleepable(1));

        // Held voice never becomes sleepable even if RMS is zero.
        for _ in 0..(SLEEP_QUIET_CHUNKS * 2) {
            r.update_rms(&[0.0; 4]);
        }
        assert!(!r.is_sleepable(0));

        // Release voice 0: needs QUIET_CHUNKS_TO_FREE to become Free, then SLEEP_QUIET_CHUNKS.
        r.route(note_off(200, 60), &mut out);
        for _ in 0..QUIET_CHUNKS_TO_FREE {
            r.update_rms(&[0.0; 4]);
        }
        assert!(!r.is_sleepable(0));
        for _ in 0..(SLEEP_QUIET_CHUNKS - 1) {
            r.update_rms(&[0.0; 4]);
        }
        assert!(!r.is_sleepable(0));
        // A loud RMS spike resets the idle timer.
        r.update_rms(&[SILENCE_RMS * 2.0, 0.0, 0.0, 0.0]);
        assert!(!r.is_sleepable(0));
        for _ in 0..SLEEP_QUIET_CHUNKS {
            r.update_rms(&[0.0; 4]);
        }
        assert!(r.is_sleepable(0));
    }
}
