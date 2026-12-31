//! Bluebox: the synthesizer emulator as a CLAP / VST3 (and, through a CLAP wrapper, AU)
//! instrument plugin.
//!
//! The plugin ships no vendor firmware. It loads the user's OS files from a folder they
//! choose (or the standard data folder) and stays silent until it finds them.

pub mod analyzer;
mod banks;
pub mod bg3d;
pub mod editor;
pub mod engine;
pub mod igfx;
pub mod igfx_map;
pub mod igfx_volume;
pub mod os_files;
pub mod params;
pub mod poly;
pub mod resampler;
pub mod scale;
pub mod settings;
pub mod table;
#[cfg(all(test, target_os = "linux"))]
mod vst3_host_tests;
mod waves;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use nih_plug::midi::MidiResult;
use nih_plug::prelude::*;

use engine::{CODEC_RATE, Engine, LATENCY, MidiEvent, Shared, Status};
use params::BlueboxParams;
use resampler::HostResampler;
use settings::{OversamplingMode, SeqMode};

/// Safety cap for blocking waits in offline mode (including 16× board boot) so a
/// stopped/failed worker can never hang the host.
const OFFLINE_WAIT_LIMIT: Duration = Duration::from_secs(30);

/// The plugin.
pub struct Bluebox {
    params: Arc<BlueboxParams>,
    shared: Arc<Shared>,
    engine: Option<Engine>,
    host_rate: f64,
    /// Codec samples per host sample.
    step: f64,
    /// High-quality stereo host output resampler (48 kHz passthrough, 96/192 kHz half-band,
    /// 44.1/88.2/arbitrary polyphase Kaiser-sinc).
    resampler: HostResampler,
    /// Last total PDC latency reported to the host in host samples.
    last_reported_latency: u32,
    /// Host transport state at the end of the last block (for MIDI clock & seq sync).
    was_playing: bool,
    next_tick: f64,
    /// Free-running 24 PPQN accumulator used for manual `SEQ START` / Note-mode audition
    /// while the DAW is stopped, or when a host reports tempo without a beat position.
    free_tick_phase: f64,
    /// Per-note held counts (0..127) and total held notes, for `SeqMode::Note` (counts
    /// instead of a bitmask so overlapping same-pitch notes across DAW loop wraps do not
    /// prematurely stop the sequencer).
    held_counts: [u8; 128],
    held_total: u16,
    last_boot_gen: u32,
    last_panic_gen: u32,
    last_midi_stamp: u64,
    last_host_sync: bool,
    last_seq_mode: SeqMode,
    /// Whether the host is rendering offline (pull waits for the engine instead of
    /// returning silence on underrun).
    offline: bool,
}

impl Default for Bluebox {
    fn default() -> Self {
        let shared = engine::shared();
        Self {
            params: Arc::new(BlueboxParams::new(&shared)),
            shared,
            engine: None,
            host_rate: CODEC_RATE,
            step: 1.0,
            resampler: HostResampler::new(CODEC_RATE),
            last_reported_latency: 0,
            was_playing: false,
            next_tick: 0.0,
            free_tick_phase: 0.0,
            held_counts: [0; 128],
            held_total: 0,
            last_boot_gen: 0,
            last_panic_gen: 0,
            last_midi_stamp: 0,
            last_host_sync: false,
            last_seq_mode: SeqMode::default(),
            offline: false,
        }
    }
}

/// Fixed-capacity stack buffer for MIDI events sharing one sample offset, so Note Off /
/// All Notes Off are processed before Note On at the same timestamp (e.g. DAW loop wraps).
struct SameTickMidi {
    timing: u32,
    events: [([u8; 3], u8); 32],
    len: usize,
}

impl SameTickMidi {
    const fn new() -> Self {
        Self {
            timing: 0,
            events: [([0; 3], 0); 32],
            len: 0,
        }
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&mut self, timing: u32, bytes: &[u8]) {
        if self.len == 0 {
            self.timing = timing;
        }
        let mut data = [0u8; 3];
        let n = bytes.len().min(3);
        data[..n].copy_from_slice(&bytes[..n]);
        #[allow(clippy::cast_possible_truncation)]
        {
            self.events[self.len] = (data, n as u8);
        }
        self.len += 1;
    }

    const fn clear(&mut self) {
        self.len = 0;
    }
}

/// How 24 PPQN `0xF8` clock ticks are generated across sub-intervals of one audio block.
#[derive(Clone, Copy)]
enum ClockPlan {
    None,
    BeatLocked {
        start_tick: f64,
        samples_per_tick: f64,
    },
    Free {
        tempo: f64,
        /// If `false`, emit ticks only while `held_notes != 0 || seq_running`.
        always: bool,
    },
}

impl Bluebox {
    /// Replaces the in-memory settings read by [`Plugin::initialize`].
    pub fn set_settings(&self, settings: settings::Settings) {
        if let Ok(mut guard) = self.params.settings.write() {
            *guard = settings;
        }
    }

    /// Updates whether the host is rendering offline and notifies the engine thread.
    fn set_offline(&mut self, offline: bool) {
        if self.offline != offline {
            self.offline = offline;
            self.shared.offline.store(offline, Ordering::Release);
            if let Some(e) = &self.engine {
                e.wake();
            }
        }
    }

    /// Whether offline rendering still needs to wait for the engine to finish booting
    /// (or finish switching oversampling to the configured offline ratio).
    fn needs_offline_wait(&self) -> bool {
        if !self.offline {
            return false;
        }
        if self.engine.as_ref().is_some_and(|e| e.audio.is_abandoned()) {
            return false;
        }
        match self.shared.status() {
            Status::NoFirmware | Status::Failed | Status::WrongOs => false,
            Status::Idle | Status::Booting => true,
            Status::Running => {
                self.shared.active_oversampling() != Some(self.shared.desired_oversampling(true))
                    || self.shared.active_polyphony() != Some(self.shared.polyphony())
            }
        }
    }

    /// Blocks (allocation-free) until the engine finishes booting at the configured
    /// offline oversampling ratio, fails, or times out.
    fn wait_for_ready(&self) {
        let start = Instant::now();
        while self.needs_offline_wait() {
            if let Some(e) = &self.engine {
                e.wake();
            }
            if start.elapsed() >= OFFLINE_WAIT_LIMIT {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Queues one MIDI message `offset` host samples into the current block.
    fn queue_midi(&mut self, offset: u32, bytes: &[u8]) {
        let Some(e) = self.engine.as_mut() else {
            return;
        };
        let mut data = [0u8; 3];
        let len = bytes.len().min(3);
        data[..len].copy_from_slice(&bytes[..len]);
        let consumed = self.shared.consumed.load(Ordering::Relaxed);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let raw_stamp = consumed + (f64::from(offset) * self.step) as u64 + LATENCY;
        let stamp = raw_stamp.max(self.last_midi_stamp);
        self.last_midi_stamp = stamp;
        #[allow(clippy::cast_possible_truncation)]
        let mut ev = MidiEvent {
            stamp,
            data,
            len: len as u8,
        };
        if !self.offline {
            let _ = e.midi.push(ev);
            return;
        }
        let mut spins = 0u32;
        let start = Instant::now();
        while let Err(rtrb::PushError::Full(returned)) = e.midi.push(ev) {
            ev = returned;
            if e.midi.is_abandoned()
                || self.shared.status().needs_files()
                || start.elapsed() >= OFFLINE_WAIT_LIMIT
            {
                break;
            }
            e.wake();
            if spins < 8 {
                spins += 1;
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }

    /// MIDI clock from the host transport, 24 ticks per quarter note.
    #[cfg(test)]
    fn host_clock(&mut self, playing: bool, tempo: Option<f64>, beats: Option<f64>, frames: usize) {
        self.last_midi_stamp = 0;
        if playing != self.was_playing {
            self.queue_midi(0, if playing { &[0xFA] } else { &[0xFC] });
            self.was_playing = playing;
            if playing {
                self.next_tick = beats.map_or(0.0, |b| (b * 24.0).ceil());
            }
        }
        if let Some((start_tick, samples_per_tick)) = self.prepare_beat_clock(playing, tempo, beats)
        {
            self.beat_clock_slice(start_tick, samples_per_tick, frames);
        }
    }

    /// Prepares beat-locked 24 PPQN clock parameters for the current block, resyncing on
    /// transport jumps.
    fn prepare_beat_clock(
        &mut self,
        playing: bool,
        tempo: Option<f64>,
        beats: Option<f64>,
    ) -> Option<(f64, f64)> {
        let (Some(tempo), Some(beats)) = (tempo, beats) else {
            return None;
        };
        if !playing || !tempo.is_finite() || tempo <= 0.0 || !beats.is_finite() {
            return None;
        }
        let samples_per_tick = self.host_rate * 60.0 / tempo / 24.0;
        let start_tick = beats * 24.0;
        if self.next_tick < start_tick - 1.0 || self.next_tick > start_tick + 1.5 {
            // The host jumped or wrapped a loop: pick up the clock from here (with a tiny
            // epsilon so floating-point drift like 0.000001 at loop start keeps the downbeat).
            self.next_tick = (start_tick - 1e-4).ceil();
        }
        Some((start_tick, samples_per_tick))
    }

    /// Emits beat-locked `0xF8` ticks whose integer host sample offset is strictly `< to`.
    fn beat_clock_slice(&mut self, start_tick: f64, samples_per_tick: f64, to: usize) {
        #[allow(clippy::cast_precision_loss)]
        let max_tick = start_tick + to as f64 / samples_per_tick;
        while self.next_tick < max_tick + 1e-9 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let off = ((self.next_tick - start_tick).max(0.0) * samples_per_tick) as usize;
            if off >= to {
                break;
            }
            #[allow(clippy::cast_possible_truncation)]
            self.queue_midi(off as u32, &[0xF8]);
            self.next_tick += 1.0;
        }
    }

    /// Emits free-running 24 PPQN `0xF8` MIDI clock ticks at `tempo` BPM across `[from, to)`.
    fn free_clock_slice(&mut self, tempo: f64, from: usize, to: usize) {
        let frames = to.saturating_sub(from);
        if !tempo.is_finite() || tempo <= 0.0 || frames == 0 {
            return;
        }
        let ticks_per_sample = tempo * 24.0 / (60.0 * self.host_rate);
        let phase = self.free_tick_phase;
        #[allow(clippy::cast_precision_loss)]
        let end = phase + frames as f64 * ticks_per_sample;
        let mut next = phase.ceil();
        while next < end {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let rel = ((next - phase).max(0.0) / ticks_per_sample) as usize;
            if rel >= frames {
                break;
            }
            #[allow(clippy::cast_possible_truncation)]
            self.queue_midi((from + rel) as u32, &[0xF8]);
            next += 1.0;
        }
        self.free_tick_phase = end - end.floor();
    }

    /// Advances the block's `0xF8` clock plan across `[from, to)`.
    fn advance_clock(&mut self, plan: &ClockPlan, from: usize, to: usize) {
        if from >= to {
            return;
        }
        match *plan {
            ClockPlan::None => {}
            ClockPlan::BeatLocked {
                start_tick,
                samples_per_tick,
            } => self.beat_clock_slice(start_tick, samples_per_tick, to),
            ClockPlan::Free { tempo, always } => {
                if always || self.held_total > 0 || self.shared.seq_running.load(Ordering::Relaxed)
                {
                    self.free_clock_slice(tempo, from, to);
                } else {
                    self.free_tick_phase = 0.0;
                }
            }
        }
    }

    /// Clears all tracked held notes.
    fn clear_held_notes(&mut self) {
        self.held_counts = [0; 128];
        self.held_total = 0;
    }

    /// Flushes a batch of MIDI events sharing one sample offset, ordering Note Off /
    /// All Notes Off before Note On so loop-boundary collisions restart cleanly without
    /// a spurious stop.
    fn flush_midi_batch(&mut self, batch: &SameTickMidi, host_sync: bool, seq_mode: SeqMode) {
        if batch.is_empty() {
            return;
        }
        let timing = batch.timing;
        let was_held = self.held_total > 0;
        let mut any_release = false;

        // Pass 1: Note Off and CC 120/123 (All Sound/Notes Off).
        for &(data, raw_len) in &batch.events[..batch.len] {
            let status = data[0] & 0xF0;
            let len = usize::from(raw_len).min(3);
            if status == 0x80 || (status == 0x90 && data[2] == 0) {
                let note = usize::from(data[1] & 0x7F);
                if self.held_counts[note] > 0 {
                    self.held_counts[note] -= 1;
                    self.held_total -= 1;
                    any_release = true;
                    if self.held_counts[note] == 0 {
                        self.queue_midi(timing, &data[..len]);
                    }
                } else {
                    self.queue_midi(timing, &data[..len]);
                }
            } else if status == 0xB0 && matches!(data[1], 120 | 123) {
                self.queue_midi(timing, &data[..len]);
                if self.held_total > 0 {
                    any_release = true;
                }
                self.clear_held_notes();
            }
        }

        // Pass 2: Start/restart sequencer once before any Note On(s) at this timestamp.
        let any_note_on = batch.events[..batch.len]
            .iter()
            .any(|&(d, _)| (d[0] & 0xF0) == 0x90 && d[2] > 0);
        if any_note_on && seq_mode == SeqMode::Note {
            if host_sync {
                self.queue_midi(timing, &[0xFA]);
                if !self.was_playing {
                    self.free_tick_phase = 0.0;
                }
            } else {
                self.queue_midi(timing, &[engine::INTERNAL_SEQ_RESTART]);
            }
        }

        // Pass 3: Note On and all remaining MIDI messages (program changes ignored).
        for &(data, raw_len) in &batch.events[..batch.len] {
            let status = data[0] & 0xF0;
            if status == 0xC0
                || status == 0x80
                || (status == 0x90 && data[2] == 0)
                || (status == 0xB0 && matches!(data[1], 120 | 123))
            {
                continue;
            }
            let len = match status {
                0xD0 => 2,
                _ => usize::from(raw_len).min(3),
            };
            if status == 0x90 && data[2] > 0 {
                let note = usize::from(data[1] & 0x7F);
                if self.held_counts[note] < u8::MAX {
                    self.held_counts[note] += 1;
                    self.held_total += 1;
                }
            }
            self.queue_midi(timing, &data[..len]);
        }

        // Pass 4: Stop sequencer only if all notes released and no Note On arrived here.
        if was_held
            && any_release
            && self.held_total == 0
            && !any_note_on
            && seq_mode == SeqMode::Note
        {
            self.stop_sequencer(timing, host_sync);
        }
    }

    /// Stops the sequencer immediately at `offset` via MIDI Stop (`0xFC`) or `SeqSet(false)`.
    fn stop_sequencer(&mut self, offset: u32, host_sync: bool) {
        if host_sync {
            self.queue_midi(offset, &[0xFC]);
        } else {
            self.queue_midi(offset, &[engine::INTERNAL_SEQ_STOP]);
        }
    }

    /// Returns the `0xF8` clock plan while the DAW transport is playing.
    fn playing_clock_plan(
        &mut self,
        started_now: bool,
        tempo: Option<f64>,
        beats: Option<f64>,
    ) -> ClockPlan {
        if started_now {
            self.next_tick = beats.map_or(0.0, |b| (b * 24.0).ceil());
        }
        if let Some((start_tick, samples_per_tick)) = self.prepare_beat_clock(true, tempo, beats) {
            ClockPlan::BeatLocked {
                start_tick,
                samples_per_tick,
            }
        } else if let Some(bpm) = tempo
            && bpm.is_finite()
            && bpm > 0.0
        {
            if started_now {
                self.free_tick_phase = 0.0;
            }
            ClockPlan::Free {
                tempo: bpm,
                always: true,
            }
        } else {
            ClockPlan::None
        }
    }

    /// Synchronises sequencer start/stop at the start of an audio block and returns the
    /// [`ClockPlan`] used to interleave `0xF8` ticks with the block's MIDI events.
    fn begin_block_transport(
        &mut self,
        host_sync: bool,
        seq_mode: SeqMode,
        playing: bool,
        tempo: Option<f64>,
        beats: Option<f64>,
    ) -> ClockPlan {
        let boot_gen = self.shared.boot_gen.load(Ordering::Acquire);
        if boot_gen != self.last_boot_gen {
            self.last_boot_gen = boot_gen;
            self.was_playing = false;
            self.free_tick_phase = 0.0;
            self.last_midi_stamp = 0;
        }
        let panic_gen = self.shared.panic_gen.load(Ordering::Acquire);
        if panic_gen != self.last_panic_gen {
            self.last_panic_gen = panic_gen;
            self.clear_held_notes();
        }
        if seq_mode != self.last_seq_mode {
            self.last_seq_mode = seq_mode;
            match seq_mode {
                SeqMode::Disabled => self.stop_sequencer(0, host_sync),
                SeqMode::Note if self.held_total == 0 => self.stop_sequencer(0, host_sync),
                SeqMode::Note => {}
                SeqMode::Enabled => self.was_playing = false,
            }
        }
        let free_tempo = tempo.filter(|&t| t.is_finite() && t > 0.0).unwrap_or(120.0);
        match seq_mode {
            SeqMode::Enabled => {
                if !host_sync {
                    self.last_host_sync = false;
                    self.free_tick_phase = 0.0;
                    if playing != self.was_playing {
                        self.was_playing = playing;
                        self.shared.send(engine::Control::SeqSet(playing));
                    }
                    return ClockPlan::None;
                }
                if !self.last_host_sync {
                    self.was_playing = false;
                    self.free_tick_phase = 0.0;
                }
                self.last_host_sync = true;
                let started_now = playing && !self.was_playing;
                if playing != self.was_playing {
                    self.queue_midi(0, if playing { &[0xFA] } else { &[0xFC] });
                    self.was_playing = playing;
                }
                if playing {
                    self.playing_clock_plan(started_now, tempo, beats)
                } else if self.shared.seq_running.load(Ordering::Relaxed) {
                    ClockPlan::Free {
                        tempo: free_tempo,
                        always: true,
                    }
                } else {
                    self.free_tick_phase = 0.0;
                    ClockPlan::None
                }
            }
            SeqMode::Note => {
                self.last_host_sync = host_sync;
                let stopped_now = self.was_playing && !playing;
                let started_now = !self.was_playing && playing;
                self.was_playing = playing;
                if stopped_now {
                    self.clear_held_notes();
                    self.stop_sequencer(0, host_sync);
                }
                if !host_sync {
                    self.free_tick_phase = 0.0;
                    ClockPlan::None
                } else if playing {
                    self.playing_clock_plan(started_now, tempo, beats)
                } else {
                    ClockPlan::Free {
                        tempo: free_tempo,
                        always: false,
                    }
                }
            }
            SeqMode::Disabled => {
                self.last_host_sync = host_sync;
                let started_now = !self.was_playing && playing;
                self.was_playing = playing;
                if host_sync && playing {
                    self.playing_clock_plan(started_now, tempo, beats)
                } else {
                    self.free_tick_phase = 0.0;
                    ClockPlan::None
                }
            }
        }
    }

    /// Runs transport sync + interleaved MIDI events + clock ticks for one block.
    #[cfg(test)]
    fn sync_block(
        &mut self,
        cfg: (bool, SeqMode),
        transport: (bool, Option<f64>, Option<f64>),
        frames: usize,
        midi: &[(u32, &[u8])],
    ) {
        self.last_midi_stamp = 0;
        let (host_sync, seq_mode) = cfg;
        let (playing, tempo, beats) = transport;
        let plan = self.begin_block_transport(host_sync, seq_mode, playing, tempo, beats);
        let mut cursor = 0usize;
        let mut batch = SameTickMidi::new();
        for &(timing, bytes) in midi {
            let at = (timing as usize).min(frames);
            #[allow(clippy::cast_possible_truncation)]
            let at_u32 = at as u32;
            if !batch.is_empty() && (at_u32 != batch.timing || batch.len == batch.events.len()) {
                self.flush_midi_batch(&batch, host_sync, seq_mode);
                batch.clear();
            }
            if batch.is_empty() && at > cursor {
                self.advance_clock(&plan, cursor, at);
                cursor = at;
            }
            batch.push(at_u32, bytes);
        }
        if !batch.is_empty() {
            self.flush_midi_batch(&batch, host_sync, seq_mode);
        }
        if cursor < frames {
            self.advance_clock(&plan, cursor, frames);
        }
    }

    /// Exact end-to-end latency in host samples for DAW Plugin Delay Compensation (PDC):
    /// scheduling buffer (`LATENCY`) + voice pipeline (`VOICE_DELAY = 48`) + the analog
    /// oscillators' projection ring (`OSC_DELAY = 15.5 / os_factor`) + VCA limiter
    /// (`LIMIT_DELAY = 14 / os_factor`) + active output resampler group delay.
    #[must_use]
    fn total_latency_host_samples(&self, os: OversamplingMode) -> u32 {
        #[allow(clippy::cast_precision_loss)]
        let codec_delay = LATENCY as f64
            + bluebox_board::pipeline::VOICE_DELAY as f64
            + (bluebox_analog::osc::OSC_DELAY + bluebox_analog::vca::LIMIT_DELAY as f64)
                / os.factor() as f64
            + self.resampler.delay_48k();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (codec_delay / self.step).round() as u32
        }
    }

    /// Reports updated end-to-end latency to the host whenever the active oversampling changes.
    fn sync_dynamic_latency(&mut self, context: &mut impl ProcessContext<Self>) {
        let active_os = self
            .shared
            .active_oversampling()
            .unwrap_or_else(|| self.shared.desired_oversampling(self.offline));
        let latency = self.total_latency_host_samples(active_os);
        if latency != self.last_reported_latency {
            self.last_reported_latency = latency;
            context.set_latency_samples(latency);
        }
    }

    /// The next codec sample, or silence when the engine is late (in realtime mode).
    /// In offline mode, waits (allocation-free) for the engine thread to produce the
    /// next sample so faster-than-realtime DAW renders never drop audio.
    #[cfg(test)]
    fn pull(&mut self) -> [f32; 2] {
        pull_sample(self.engine.as_mut(), &self.shared, self.offline)
    }
}

/// Pulls the next 48 kHz stereo codec sample from `engine`, blocking allocation-free in
/// offline mode so faster-than-realtime DAW renders never drop audio.
fn pull_sample(engine: Option<&mut Engine>, shared: &Shared, offline: bool) -> [f32; 2] {
    let Some(e) = engine else {
        return [0.0; 2];
    };
    if let Ok(s) = e.audio.pop() {
        let consumed = shared.consumed.fetch_add(1, Ordering::Release) + 1;
        if offline && consumed.is_multiple_of(128) {
            e.wake();
        }
        return s;
    }
    if !offline {
        if shared.status() != Status::Booting {
            shared.dropouts.fetch_add(1, Ordering::Relaxed);
        }
        return [0.0; 2];
    }
    pull_offline(e, shared)
}

/// Blocking (allocation-free) sample pull used during offline rendering.
fn pull_offline(e: &mut Engine, shared: &Shared) -> [f32; 2] {
    let mut spins = 0u32;
    let start = Instant::now();
    loop {
        e.wake();
        if let Ok(s) = e.audio.pop() {
            shared.consumed.fetch_add(1, Ordering::Release);
            return s;
        }
        if e.audio.is_abandoned() || shared.status().needs_files() {
            return [0.0; 2];
        }
        if start.elapsed() >= OFFLINE_WAIT_LIMIT {
            shared.dropouts.fetch_add(1, Ordering::Relaxed);
            return [0.0; 2];
        }
        if spins < 8 {
            spins += 1;
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

impl Plugin for Bluebox {
    const NAME: &'static str = "Bluebox";
    const VENDOR: &'static str = "Zerosize Audio";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: None,
        main_output_channels: NonZeroU32::new(2),
        aux_input_ports: &[],
        aux_output_ports: &[],
        names: PortNames::const_default(),
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        editor::create(self.params.clone(), self.shared.clone())
    }

    fn initialize(
        &mut self,
        _layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl InitContext<Self>,
    ) -> bool {
        self.host_rate = f64::from(buffer_config.sample_rate);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        self.shared
            .tap
            .rate
            .store(buffer_config.sample_rate.round() as u32, Ordering::Relaxed);
        self.step = CODEC_RATE / self.host_rate;
        self.resampler = HostResampler::new(self.host_rate);
        self.last_midi_stamp = 0;
        let settings = self.params.settings();
        let offline = buffer_config.process_mode == ProcessMode::Offline;
        let initial_os = settings.effective_oversampling(offline);
        let latency = self.total_latency_host_samples(initial_os);
        self.last_reported_latency = latency;
        context.set_latency_samples(latency);
        self.shared
            .host_sync
            .store(settings.host_sync, Ordering::Relaxed);
        self.shared.set_seq_mode(self.params.seq_mode());
        self.shared
            .set_oversampling(settings.oversampling, settings.offline_oversampling);
        self.shared.set_polyphony(self.params.polyphony());
        self.shared.set_voice_spread(self.params.voice_spread());
        self.shared.set_filter_type(self.params.filter_type());
        self.shared.automation_stamp.store(0, Ordering::Release);
        self.last_seq_mode = self.params.seq_mode();
        self.offline = offline;
        self.shared.offline.store(offline, Ordering::Release);
        if self.engine.is_none() {
            // Parameter callbacks from the state restore are already queued; the engine
            // boots with the whole program, so they are dropped.
            while self.shared.controls.pop().is_some() {}
            self.engine = Some(Engine::start(
                self.shared.clone(),
                settings,
                self.params.program(),
            ));
        } else if let Some(e) = &self.engine {
            e.wake();
        }
        if self.offline {
            self.wait_for_ready();
        }
        true
    }

    fn reset(&mut self) {
        self.resampler.reset();
        self.shared.automation_stamp.store(0, Ordering::Release);
        self.clear_held_notes();
        self.was_playing = false;
        self.free_tick_phase = 0.0;
        self.last_midi_stamp = 0;
        if self.offline
            && let Some(e) = self.engine.as_mut()
        {
            let mut drained = 0u64;
            while e.audio.pop().is_ok() {
                drained += 1;
            }
            if drained > 0 {
                self.shared.consumed.fetch_add(drained, Ordering::Release);
                e.wake();
            }
        }
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        engine::mark_audio_thread();
        let frames = buffer.samples();
        self.set_offline(context.process_mode() == ProcessMode::Offline);
        if self.needs_offline_wait() {
            // Wait for boot or realtime->offline oversampling switch before stamping
            // block 0's MIDI so Worker::boot's stale-MIDI flush cannot discard it.
            self.wait_for_ready();
        }
        self.sync_dynamic_latency(context);
        let mut woke = !self.shared.controls.is_empty();
        let start_consumed = self.shared.consumed.load(Ordering::Relaxed);
        self.shared
            .automation_stamp
            .store(start_consumed + LATENCY, Ordering::Release);
        let host_sync = self.shared.host_sync.load(Ordering::Relaxed);
        let seq_mode = self.shared.seq_mode();
        let t = context.transport();
        let (playing, tempo, beats) = (t.playing, t.tempo, t.pos_beats());
        if let Some(bpm) = tempo
            && bpm.is_finite()
            && bpm > 0.0
        {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let milli = (bpm * 1000.0).clamp(0.0, 999_000.0) as u32;
            self.shared.host_bpm_milli.store(milli, Ordering::Relaxed);
        } else {
            self.shared.host_bpm_milli.store(0, Ordering::Relaxed);
        }
        let plan = self.begin_block_transport(host_sync, seq_mode, playing, tempo, beats);
        let mut cursor = 0usize;
        let mut batch = SameTickMidi::new();
        while let Some(event) = context.next_event() {
            let Some(MidiResult::Basic(bytes)) = event.as_midi() else {
                continue;
            };
            let at = (event.timing() as usize).min(frames);
            #[allow(clippy::cast_possible_truncation)]
            let at_u32 = at as u32;
            if !batch.is_empty() && (at_u32 != batch.timing || batch.len == batch.events.len()) {
                self.flush_midi_batch(&batch, host_sync, seq_mode);
                batch.clear();
            }
            if batch.is_empty() && at > cursor {
                self.advance_clock(&plan, cursor, at);
                cursor = at;
            }
            batch.push(at_u32, &bytes);
            woke = true;
        }
        if !batch.is_empty() {
            self.flush_midi_batch(&batch, host_sync, seq_mode);
        }
        if cursor < frames {
            self.advance_clock(&plan, cursor, frames);
        }

        if frames > 0
            && let Some(e) = &self.engine
            && (self.offline || e.audio.slots() < frames)
        {
            e.wake();
        }
        let mut sum_sq = 0.0_f32;
        let engine_opt = &mut self.engine;
        let shared = &self.shared;
        let offline = self.offline;
        let resampler = &mut self.resampler;
        // The analyzer page reads the output only while it is showing.
        let tap = shared.tap.on.load(Ordering::Relaxed).then_some(&shared.tap);
        for mut frame in buffer.iter_samples() {
            let sample = resampler.next_frame(|| {
                woke = true;
                pull_sample(engine_opt.as_mut(), shared, offline)
            });
            for (ch, out) in frame.iter_mut().enumerate().take(2) {
                let s = sample[ch];
                *out = s;
                sum_sq += s * s;
            }
            if let Some(tap) = tap {
                tap.push(sample[0], sample[1]);
            }
        }
        let end_consumed = self.shared.consumed.load(Ordering::Relaxed);
        self.shared
            .automation_stamp
            .store(end_consumed + LATENCY, Ordering::Release);
        if frames > 0 {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let rms = (sum_sq / (frames as f32 * 2.0)).sqrt();
            // Map musical RMS (~0.0..0.35) smoothly onto 0..=1000.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let level = ((rms * 3.0).clamp(0.0, 1.0) * 1000.0) as u32;
            self.shared.level_milli.store(level, Ordering::Relaxed);
        }
        if woke && let Some(e) = &self.engine {
            e.wake();
        }
        ProcessStatus::KeepAlive
    }
}

impl ClapPlugin for Bluebox {
    const CLAP_ID: &'static str = "audio.bluebox.synth";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Hybrid analog/digital synthesizer emulator");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::Instrument,
        ClapFeature::Synthesizer,
        ClapFeature::Stereo,
    ];
}

impl Vst3Plugin for Bluebox {
    const VST3_CLASS_ID: [u8; 16] = *b"BlueboxSynthEmu1";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Instrument,
        Vst3SubCategory::Synth,
        Vst3SubCategory::Stereo,
    ];
}

nih_export_clap!(Bluebox);
// vst3_com's `#[VST3]` attribute, inside this export, emits a trailing semicolon in
// expression position.
#[allow(semicolon_in_expressions_from_non_local_macros)]
mod vst3_export {
    use super::Bluebox;
    use nih_plug::nih_export_vst3;
    nih_export_vst3!(Bluebox);
}

#[cfg(test)]
// Samples pass through the queues unchanged, so they compare exactly.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn exact_pdc_latency_tracks_oversampling_and_resampler_delay() {
        let mut b = Bluebox::default();
        // 48 kHz: resampler delay = 0.0; LATENCY (1536) + VOICE_DELAY (48)
        // + (OSC_DELAY (15.5) + LIMIT_DELAY (14)) / os
        assert_eq!(b.total_latency_host_samples(OversamplingMode::X2), 1599);
        assert_eq!(b.total_latency_host_samples(OversamplingMode::X4), 1591);
        assert_eq!(b.total_latency_host_samples(OversamplingMode::X8), 1588);
        assert_eq!(b.total_latency_host_samples(OversamplingMode::X16), 1586);

        // 96 kHz: 2× host samples, resampler delay = 23.5 codec samples
        b.host_rate = 96_000.0;
        b.step = CODEC_RATE / b.host_rate;
        b.resampler = HostResampler::new(96_000.0);
        // (1536 + 48 + 7 + 7.75 + 23.5) * 2 = 3244.5 → 3245 (rounded half away)
        assert_eq!(b.total_latency_host_samples(OversamplingMode::X2), 3245);

        // 44.1 kHz: resampler delay = 32.0 codec samples
        b.host_rate = 44_100.0;
        b.step = CODEC_RATE / b.host_rate;
        b.resampler = HostResampler::new(44_100.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let want_44k1 =
            ((1536.0_f64 + 48.0 + 7.0 + 7.75 + 32.0) * 44_100.0 / 48_000.0).round() as u32;
        assert_eq!(
            b.total_latency_host_samples(OversamplingMode::X2),
            want_44k1
        );
    }

    #[test]
    fn plugin_identity_is_unchanged() {
        // Hosts identify the plugin (and find saved projects' instances) by these.
        assert_eq!(Bluebox::NAME, "Bluebox");
        assert_eq!(Bluebox::VENDOR, "Zerosize Audio");
        assert_eq!(Bluebox::VERSION, env!("CARGO_PKG_VERSION"));
        assert_eq!(Bluebox::CLAP_ID, "audio.bluebox.synth");
        assert_eq!(
            Bluebox::CLAP_DESCRIPTION,
            Some("Hybrid analog/digital synthesizer emulator")
        );
        assert_eq!(&Bluebox::VST3_CLASS_ID, b"BlueboxSynthEmu1");
        assert_eq!(
            Bluebox::CLAP_FEATURES,
            [
                ClapFeature::Instrument,
                ClapFeature::Synthesizer,
                ClapFeature::Stereo
            ]
        );
        assert_eq!(
            Bluebox::VST3_SUBCATEGORIES,
            [
                Vst3SubCategory::Instrument,
                Vst3SubCategory::Synth,
                Vst3SubCategory::Stereo
            ]
        );
    }

    #[test]
    fn the_only_layout_is_stereo_out_with_no_input() {
        assert_eq!(Bluebox::AUDIO_IO_LAYOUTS.len(), 1);
        let l = &Bluebox::AUDIO_IO_LAYOUTS[0];
        assert_eq!(l.main_input_channels, None);
        assert_eq!(l.main_output_channels, NonZeroU32::new(2));
        assert!(l.aux_input_ports.is_empty() && l.aux_output_ports.is_empty());
        assert_eq!(Bluebox::MIDI_INPUT, MidiConfig::MidiCCs);
        const { assert!(Bluebox::SAMPLE_ACCURATE_AUTOMATION) };
    }

    #[test]
    fn a_new_instance_has_no_engine_and_the_init_program() {
        let b = Bluebox::default();
        assert!(b.engine.is_none());
        assert!((b.host_rate - CODEC_RATE).abs() < f64::EPSILON);
        assert!((b.step - 1.0).abs() < f64::EPSILON);
        assert_eq!(b.params.program(), table::init_program());
        assert_eq!(b.params.param_map().len(), 193);
    }

    /// A plugin with a detached engine whose ends of the queues the test holds.
    fn wired() -> (Bluebox, rtrb::Consumer<MidiEvent>, rtrb::Producer<[f32; 2]>) {
        let mut b = Bluebox::default();
        let (e, midi, audio) = Engine::detached(b.shared.clone());
        b.engine = Some(e);
        (b, midi, audio)
    }

    fn drain(midi: &mut rtrb::Consumer<MidiEvent>) -> Vec<(u64, Vec<u8>)> {
        let mut out = Vec::new();
        while let Ok(ev) = midi.pop() {
            out.push((ev.stamp, ev.data[..usize::from(ev.len)].to_vec()));
        }
        out
    }

    #[test]
    fn midi_without_an_engine_is_dropped() {
        let mut b = Bluebox::default();
        b.queue_midi(0, &[0x90, 60, 100]);
        b.host_clock(true, Some(120.0), Some(0.0), 512);
        assert_eq!(b.pull(), [0.0; 2]);
        assert_eq!(b.shared.dropouts.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn midi_is_stamped_a_latency_ahead_of_the_samples_consumed() {
        let (mut b, mut midi, _audio) = wired();
        b.shared.consumed.store(1000, Ordering::Relaxed);
        b.queue_midi(0, &[0x90, 60, 100]);
        b.queue_midi(10, &[0xC0, 5]);
        // Longer messages keep their first three bytes.
        b.queue_midi(20, &[0xB0, 1, 2, 3, 4]);
        // Host samples convert to codec samples (new sample rate resets stamp floor as in initialize).
        b.step = 0.5;
        b.last_midi_stamp = 0;
        b.queue_midi(11, &[0x80, 60, 0]);
        assert_eq!(
            drain(&mut midi),
            [
                (1000 + LATENCY, vec![0x90, 60, 100]),
                (1010 + LATENCY, vec![0xC0, 5]),
                (1020 + LATENCY, vec![0xB0, 1, 2]),
                (1005 + LATENCY, vec![0x80, 60, 0]),
            ]
        );
    }

    #[test]
    fn pulling_counts_samples_and_dropouts() {
        let (mut b, _midi, mut audio) = wired();
        audio.push([0.25, -0.5]).unwrap();
        audio.push([0.5, 0.75]).unwrap();
        assert_eq!(b.pull(), [0.25, -0.5]);
        assert_eq!(b.pull(), [0.5, 0.75]);
        assert_eq!(b.shared.consumed.load(Ordering::Relaxed), 2);
        assert_eq!(b.pull(), [0.0; 2]);
        assert_eq!(b.pull(), [0.0; 2]);
        assert_eq!(b.shared.consumed.load(Ordering::Relaxed), 2);
        assert_eq!(b.shared.dropouts.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn host_transport_becomes_start_clock_and_stop() {
        let (mut b, mut midi, _audio) = wired();
        // 120 BPM at 48 kHz: 1000 host samples per tick.
        b.host_clock(true, Some(120.0), Some(0.0), 2500);
        let ev = drain(&mut midi);
        let bytes: Vec<u8> = ev.iter().map(|(_, d)| d[0]).collect();
        assert_eq!(bytes, [0xFA, 0xF8, 0xF8, 0xF8]);
        let stamps: Vec<u64> = ev.iter().map(|(s, _)| *s - LATENCY).collect();
        assert_eq!(stamps, [0, 0, 1000, 2000]);
        // The next block continues the count.
        b.host_clock(true, Some(120.0), Some(2500.0 / 24_000.0), 1000);
        let ev = drain(&mut midi);
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].1, [0xF8]);
        assert_eq!(ev[0].0 - LATENCY, 500);
        // Stopping sends a stop and no clock.
        b.host_clock(false, Some(120.0), Some(0.15), 1000);
        assert_eq!(drain(&mut midi), [(LATENCY, vec![0xFC])]);
        // Staying stopped sends nothing.
        b.host_clock(false, Some(120.0), Some(0.15), 1000);
        assert_eq!(drain(&mut midi), [] as [(u64, Vec<u8>); 0]);
    }

    #[test]
    fn starting_mid_song_picks_up_at_the_next_tick() {
        let (mut b, mut midi, _audio) = wired();
        // Beat 1.01: tick 24.24, the next is 25, 0.76 ticks (760 samples) away; the offset
        // is truncated, and 0.76 in binary falls just short.
        b.host_clock(true, Some(120.0), Some(1.01), 1000);
        let ev = drain(&mut midi);
        let got: Vec<(u64, u8)> = ev.iter().map(|(s, d)| (*s - LATENCY, d[0])).collect();
        assert_eq!(got, [(0, 0xFA), (759, 0xF8)]);
        assert!((b.next_tick - 26.0).abs() < 1e-9);
    }

    #[test]
    fn a_transport_jump_restarts_the_clock_there() {
        let (mut b, mut midi, _audio) = wired();
        b.host_clock(true, Some(120.0), Some(0.0), 100);
        let _ = drain(&mut midi);
        // Jump to beat 10 (tick 240): no burst of the skipped ticks.
        b.host_clock(true, Some(120.0), Some(10.0), 1500);
        let ev = drain(&mut midi);
        assert_eq!(ev.len(), 2, "{ev:?}");
        assert!((b.next_tick - 242.0).abs() < 1e-9);
    }

    #[test]
    fn no_clock_without_tempo_or_position() {
        let (mut b, mut midi, _audio) = wired();
        b.host_clock(true, None, Some(0.0), 5000);
        assert_eq!(drain(&mut midi), [(LATENCY, vec![0xFA])]);
        b.host_clock(true, Some(120.0), None, 5000);
        b.host_clock(true, Some(0.0), Some(0.0), 5000);
        b.host_clock(true, Some(-5.0), Some(0.0), 5000);
        assert_eq!(drain(&mut midi), [] as [(u64, Vec<u8>); 0]);
        assert!(b.was_playing);
    }

    #[test]
    fn sync_transport_drives_seq_in_enabled_mode_and_resyncs_after_boot() {
        let (mut b, mut midi, _audio) = wired();
        let internal = (false, SeqMode::Enabled);
        let synced = (true, SeqMode::Enabled);
        // Internal clock (host_sync = false) in Enabled mode: DAW play/stop emits Control::SeqSet.
        b.sync_block(internal, (true, Some(120.0), Some(0.0)), 512, &[]);
        assert!(matches!(
            b.shared.controls.pop(),
            Some(engine::Control::SeqSet(true))
        ));
        assert!(b.shared.controls.pop().is_none());
        // Staying playing sends nothing extra.
        b.sync_block(internal, (true, Some(120.0), Some(0.1)), 512, &[]);
        assert!(b.shared.controls.pop().is_none());
        // DAW stop emits Control::SeqSet(false).
        b.sync_block(internal, (false, Some(120.0), Some(0.2)), 512, &[]);
        assert!(matches!(
            b.shared.controls.pop(),
            Some(engine::Control::SeqSet(false))
        ));
        assert_eq!(drain(&mut midi), [] as [(u64, Vec<u8>); 0]);

        // Switching to host_sync while playing sends 0xFA + clocks.
        b.sync_block(synced, (true, Some(120.0), Some(0.0)), 1500, &[]);
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFA]);
        assert!(ev.iter().skip(1).all(|(_, d)| d == &[0xF8]));

        // After a reboot while still playing, transport re-sends 0xFA.
        b.shared.boot_gen.fetch_add(1, Ordering::Release);
        b.sync_block(synced, (true, Some(120.0), Some(1.0)), 1500, &[]);
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFA]);

        // DAW stop sends 0xFC; manual SEQ START while stopped still gets DAW-tempo 0xF8 ticks.
        b.sync_block(synced, (false, Some(120.0), Some(1.5)), 500, &[]);
        assert_eq!(drain(&mut midi), [(LATENCY, vec![0xFC])]);
        b.shared.seq_running.store(true, Ordering::Relaxed);
        b.sync_block(synced, (false, Some(120.0), Some(1.5)), 2500, &[]);
        let ev = drain(&mut midi);
        assert_eq!(ev.len(), 3);
        assert!(ev.iter().all(|(_, d)| d == &[0xF8]));

        // Playing with tempo but no beat position still sends 0xFA + 0xF8 ticks.
        b.shared.seq_running.store(false, Ordering::Relaxed);
        b.sync_block(synced, (true, Some(120.0), None), 2500, &[]);
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFA]);
        assert!(ev.len() >= 3);
        assert!(ev.iter().skip(1).all(|(_, d)| d == &[0xF8]));
    }

    #[test]
    fn note_mode_restarts_on_each_note_and_stops_on_release() {
        let (mut b, mut midi, _audio) = wired();
        let note = (true, SeqMode::Note);
        // DAW playing with no notes held: emits 0xF8 clocks only, never 0xFA.
        b.sync_block(note, (true, Some(120.0), Some(0.0)), 1500, &[]);
        let ev = drain(&mut midi);
        assert_eq!(ev.len(), 2);
        assert!(ev.iter().all(|(_, d)| d == &[0xF8]));

        // Note On on beat 1 (exact sample 0 of block): 0xFA -> NoteOn -> 0xF8 in order!
        b.sync_block(
            note,
            (true, Some(120.0), Some(1.0)),
            2500,
            &[(0, &[0x90, 60, 100])],
        );
        let got: Vec<(u64, Vec<u8>)> = drain(&mut midi)
            .into_iter()
            .map(|(s, d)| (s - LATENCY, d))
            .collect();
        assert_eq!(
            got,
            [
                (0, vec![0xFA]),
                (0, vec![0x90, 60, 100]),
                (0, vec![0xF8]),
                (1000, vec![0xF8]),
                (2000, vec![0xF8]),
            ]
        );

        // Second overlapping Note On at offset 500 restarts seq (0xFA) with monotonic stamps.
        b.sync_block(
            note,
            (true, Some(120.0), Some(1.0 + 2500.0 / 24_000.0)),
            1500,
            &[(500, &[0x90, 64, 90])],
        );
        let got: Vec<(u64, Vec<u8>)> = drain(&mut midi)
            .into_iter()
            .map(|(s, d)| (s - LATENCY, d))
            .collect();
        assert_eq!(
            got,
            [
                (500, vec![0xFA]),
                (500, vec![0x90, 64, 90]),
                (500, vec![0xF8]),
            ]
        );

        // Releasing the first note while second is still held does NOT stop the sequencer.
        b.sync_block(
            note,
            (true, Some(120.0), Some(1.0 + 4000.0 / 24_000.0)),
            500,
            &[(100, &[0x80, 60, 0])],
        );
        assert!(drain(&mut midi).iter().all(|(_, d)| d[0] != 0xFC));

        // Releasing the last note sends Note Off then 0xFC.
        b.sync_block(
            note,
            (true, Some(120.0), Some(1.0 + 4500.0 / 24_000.0)),
            1000,
            &[(200, &[0x90, 64, 0])],
        );
        let got: Vec<(u64, Vec<u8>)> = drain(&mut midi)
            .into_iter()
            .map(|(s, d)| (s - LATENCY, d))
            .collect();
        assert_eq!(
            got,
            [
                (200, vec![0x90, 64, 0]),
                (200, vec![0xFC]),
                (500, vec![0xF8]),
            ]
        );
    }

    #[test]
    fn note_mode_auditions_while_daw_stopped_and_stops_on_daw_stop_or_cc123() {
        let (mut b, mut midi, _audio) = wired();
        let note = (true, SeqMode::Note);
        // Holding a note while DAW stops clears held notes and emits 0xFC.
        b.sync_block(
            note,
            (true, Some(120.0), Some(0.0)),
            500,
            &[(0, &[0x90, 60, 100])],
        );
        let _ = drain(&mut midi);
        b.sync_block(note, (false, Some(120.0), Some(0.1)), 500, &[]);
        assert_eq!(drain(&mut midi), [(LATENCY, vec![0xFC])]);

        // Auditioning a key while DAW is stopped: 0xFA -> NoteOn -> immediate 0xF8 at same sample.
        b.sync_block(
            note,
            (false, Some(120.0), Some(2.0)),
            1500,
            &[(200, &[0x90, 60, 100])],
        );
        let got: Vec<(u64, Vec<u8>)> = drain(&mut midi)
            .into_iter()
            .map(|(s, d)| (s - LATENCY, d))
            .collect();
        assert_eq!(
            got,
            [
                (200, vec![0xFA]),
                (200, vec![0x90, 60, 100]),
                (200, vec![0xF8]),
                (1200, vec![0xF8]),
            ]
        );

        // CC 123 (All Notes Off) stops the sequencer.
        b.sync_block(
            note,
            (false, Some(120.0), Some(2.0)),
            500,
            &[(50, &[0xB0, 123, 0])],
        );
        let got: Vec<(u64, Vec<u8>)> = drain(&mut midi)
            .into_iter()
            .map(|(s, d)| (s - LATENCY, d))
            .collect();
        assert_eq!(got, [(50, vec![0xB0, 123, 0]), (50, vec![0xFC])]);
    }

    #[test]
    fn disabled_mode_never_starts_sequencer_and_mode_switches_stop_immediately() {
        let (mut b, mut midi, _audio) = wired();
        // Start in Enabled mode while DAW is playing.
        b.sync_block(
            (true, SeqMode::Enabled),
            (true, Some(120.0), Some(0.0)),
            1000,
            &[],
        );
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFA]);

        // Switch live to Disabled: immediately sends 0xFC, never sends 0xFA on notes.
        b.sync_block(
            (true, SeqMode::Disabled),
            (true, Some(120.0), Some(1000.0 / 24_000.0)),
            1000,
            &[(100, &[0x90, 60, 100]), (400, &[0x80, 60, 0])],
        );
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFC]);
        assert!(ev.iter().all(|(_, d)| d[0] != 0xFA));
        assert!(ev.iter().any(|(_, d)| d == &[0x90, 60, 100]));

        // Switch live back to Enabled while DAW is still playing: re-sends 0xFA.
        b.sync_block(
            (true, SeqMode::Enabled),
            (true, Some(120.0), Some(2000.0 / 24_000.0)),
            1000,
            &[],
        );
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFA]);

        // Switch live to Note mode with no held notes: immediately stops (0xFC).
        b.sync_block(
            (true, SeqMode::Note),
            (true, Some(120.0), Some(3000.0 / 24_000.0)),
            500,
            &[],
        );
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFC]);
    }

    #[test]
    fn daw_loop_wrap_keeps_clock_and_sequencer_running_in_all_event_orders() {
        let (mut b, mut midi, _audio) = wired();
        let note = (true, SeqMode::Note);
        // Play a 2-beat (48-tick) loop with Note 60 held.
        b.sync_block(
            note,
            (true, Some(120.0), Some(0.0)),
            1000,
            &[(0, &[0x90, 60, 100])],
        );
        let _ = drain(&mut midi);
        // Near end of 2-beat loop (tick 47.5 -> next_tick is 48.0, right at the old 48-tick boundary).
        b.sync_block(note, (true, Some(120.0), Some(47.5 / 24.0)), 400, &[]);
        let _ = drain(&mut midi);
        assert!((b.next_tick - 48.0).abs() < 1e-6);

        // Loop wraps back to beat 0.0 (with tiny float drift 1e-6), and DAW sends
        // Note On BEFORE Note Off at offset 0: must emit NoteOff -> 0xFA -> NoteOn -> 0xF8
        // with NO 0xFC and NO frozen clock!
        b.sync_block(
            note,
            (true, Some(120.0), Some(1e-6)),
            1500,
            &[(0, &[0x90, 60, 100]), (0, &[0x80, 60, 0])],
        );
        let got: Vec<(u64, Vec<u8>)> = drain(&mut midi)
            .into_iter()
            .map(|(s, d)| (s - LATENCY, d))
            .collect();
        assert_eq!(
            got,
            [
                (0, vec![0x80, 60, 0]),
                (0, vec![0xFA]),
                (0, vec![0x90, 60, 100]),
                (0, vec![0xF8]),
                (999, vec![0xF8]),
            ]
        );

        // Loop wrap with Note On + CC 123 at offset 0: CC 123 runs first, then 0xFA + Note On.
        b.sync_block(
            note,
            (true, Some(120.0), Some(0.0)),
            500,
            &[(0, &[0x90, 60, 100]), (0, &[0xB0, 123, 0])],
        );
        let got: Vec<(u64, Vec<u8>)> = drain(&mut midi)
            .into_iter()
            .map(|(s, d)| (s - LATENCY, d))
            .collect();
        assert_eq!(
            got,
            [
                (0, vec![0xB0, 123, 0]),
                (0, vec![0xFA]),
                (0, vec![0x90, 60, 100]),
                (0, vec![0xF8]),
            ]
        );

        // Cross-block overlapping loop wrap: Note On(60) at offset 0, stale Note Off(60) at offset 5.
        b.sync_block(
            note,
            (true, Some(120.0), Some(0.0)),
            500,
            &[(0, &[0x90, 60, 100]), (5, &[0x80, 60, 0])],
        );
        let ev = drain(&mut midi);
        assert!(
            ev.iter().all(|(_, d)| d[0] != 0xFC && d[0] != 0x80),
            "overlapping loop Note Off must not stop sequencer or kill new note: {ev:?}"
        );
        // Final release stops cleanly.
        b.sync_block(
            note,
            (true, Some(120.0), Some(500.0 / 24_000.0)),
            200,
            &[(10, &[0x80, 60, 0])],
        );
        let got: Vec<(u64, Vec<u8>)> = drain(&mut midi)
            .into_iter()
            .map(|(s, d)| (s - LATENCY, d))
            .collect();
        assert_eq!(got, [(10, vec![0x80, 60, 0]), (10, vec![0xFC])]);
    }

    #[test]
    fn reset_clears_the_resampler_and_automation_stamp() {
        let mut b = Bluebox::default();
        b.host_rate = 96_000.0;
        b.step = CODEC_RATE / b.host_rate;
        b.resampler = HostResampler::new(96_000.0);
        b.shared.automation_stamp.store(9999, Ordering::Release);
        // Feed a non-zero impulse into the 96 kHz half-band delay line.
        let _ = b.resampler.next_frame(|| [1.0, -1.0]);
        b.reset();
        assert_eq!(b.shared.automation_stamp.load(Ordering::Acquire), 0);
        // After reset, feeding zeros must produce exact zeros.
        for _ in 0..64 {
            assert_eq!(b.resampler.next_frame(|| [0.0, 0.0]), [0.0, 0.0]);
        }
    }

    #[test]
    fn offline_pull_waits_for_slow_producer_without_dropouts() {
        let (mut b, _midi, mut audio_tx) = wired();
        b.shared.set_status(Status::Running);
        b.set_offline(true);
        assert!(b.shared.offline.load(Ordering::Acquire));

        let producer = std::thread::spawn(move || {
            for chunk in 0..8usize {
                std::thread::sleep(Duration::from_millis(2));
                for j in 0..64usize {
                    #[allow(clippy::cast_precision_loss)]
                    let v = (chunk * 64 + j + 1) as f32;
                    audio_tx.push([v, -v]).expect("room in ring");
                }
            }
        });

        for i in 0..512usize {
            #[allow(clippy::cast_precision_loss)]
            let want = (i + 1) as f32;
            assert_eq!(b.pull(), [want, -want]);
        }
        producer.join().expect("producer thread");
        assert_eq!(b.shared.dropouts.load(Ordering::Relaxed), 0);
        assert_eq!(b.shared.consumed.load(Ordering::Acquire), 512);

        // Missing/failed firmware must bail immediately instead of stalling offline renders.
        b.shared.set_status(Status::NoFirmware);
        let t0 = Instant::now();
        assert_eq!(b.pull(), [0.0; 2]);
        assert!(t0.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn offline_queue_midi_waits_instead_of_dropping() {
        let (mut b, mut midi_rx, _audio_tx) = wired();
        b.shared.set_status(Status::Running);
        b.set_offline(true);
        for i in 0..4096u16 {
            b.queue_midi(0, &[0x90, (i & 0x7F) as u8, 100]);
        }
        let consumer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(2));
            let mut count = 0usize;
            while count < 4097 {
                if midi_rx.pop().is_ok() {
                    count += 1;
                } else {
                    std::thread::yield_now();
                }
            }
            count
        });
        b.queue_midi(0, &[0x90, 60, 127]);
        assert_eq!(consumer.join().expect("consumer thread"), 4097);
    }
}
