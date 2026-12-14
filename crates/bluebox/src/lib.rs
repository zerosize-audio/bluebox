//! Bluebox: the synthesizer emulator as a CLAP / VST3 (and, through a CLAP wrapper, AU)
//! instrument plugin.
//!
//! The plugin ships no vendor firmware. It loads the user's OS files from a folder they
//! choose (or the standard data folder) and stays silent until it finds them.

pub mod editor;
pub mod engine;
pub mod os_files;
pub mod params;
pub mod scale;
pub mod settings;
pub mod table;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use nih_plug::midi::MidiResult;
use nih_plug::prelude::*;

use engine::{CODEC_RATE, Engine, LATENCY, MidiEvent, Shared};
use params::BlueboxParams;

/// The plugin.
pub struct Bluebox {
    params: Arc<BlueboxParams>,
    shared: Arc<Shared>,
    engine: Option<Engine>,
    host_rate: f64,
    /// Codec samples per host sample.
    step: f64,
    /// Read position between `hist[1]` and `hist[2]`.
    phase: f64,
    hist: [[f32; 2]; 4],
    /// Host transport state at the end of the last block (for MIDI clock & seq sync).
    was_playing: bool,
    next_tick: f64,
    /// Free-running 24 PPQN accumulator used for manual `SEQ START` while the DAW is
    /// stopped, or when a host reports tempo without a beat position.
    free_tick_phase: f64,
    last_boot_gen: u32,
    last_host_sync: bool,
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
            phase: 0.0,
            hist: [[0.0; 2]; 4],
            was_playing: false,
            next_tick: 0.0,
            free_tick_phase: 0.0,
            last_boot_gen: 0,
            last_host_sync: false,
        }
    }
}

impl Bluebox {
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
        let stamp = consumed + (f64::from(offset) * self.step) as u64 + LATENCY;
        #[allow(clippy::cast_possible_truncation)]
        let _ = e.midi.push(MidiEvent {
            stamp,
            data,
            len: len as u8,
        });
    }

    /// MIDI clock from the host transport, 24 ticks per quarter note.
    fn host_clock(&mut self, playing: bool, tempo: Option<f64>, beats: Option<f64>, frames: usize) {
        if playing != self.was_playing {
            self.queue_midi(0, if playing { &[0xFA] } else { &[0xFC] });
            self.was_playing = playing;
            if playing {
                self.next_tick = beats.map_or(0.0, |b| (b * 24.0).ceil());
            }
        }
        let (Some(tempo), Some(beats)) = (tempo, beats) else {
            return;
        };
        if !playing || tempo <= 0.0 {
            return;
        }
        let samples_per_tick = self.host_rate * 60.0 / tempo / 24.0;
        let start = beats * 24.0;
        if self.next_tick < start - 1.0 || self.next_tick > start + 48.0 {
            // The host jumped: pick up the clock from here.
            self.next_tick = start.ceil();
        }
        #[allow(clippy::cast_precision_loss)]
        let end = start + frames as f64 / samples_per_tick;
        while self.next_tick < end {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let off = ((self.next_tick - start).max(0.0) * samples_per_tick) as u32;
            self.queue_midi(off, &[0xF8]);
            self.next_tick += 1.0;
        }
    }

    /// Emits free-running 24 PPQN `0xF8` MIDI clock ticks at `tempo` BPM across `frames`
    /// host samples (used when the host omits `pos_beats()` or when the user manually
    /// runs `SEQ START` while the DAW transport is stopped).
    fn free_clock(&mut self, tempo: f64, frames: usize) {
        if tempo <= 0.0 || frames == 0 {
            return;
        }
        let ticks_per_sample = tempo * 24.0 / (60.0 * self.host_rate);
        let mut phase = self.free_tick_phase;
        #[allow(clippy::cast_precision_loss)]
        let end = phase + frames as f64 * ticks_per_sample;
        let mut next = phase.ceil();
        while next < end {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let off = ((next - phase).max(0.0) / ticks_per_sample) as u32;
            self.queue_midi(off, &[0xF8]);
            next += 1.0;
        }
        phase = end - end.floor();
        self.free_tick_phase = phase;
    }

    /// Synchronises the emulator's sequencer start/stop (and MIDI clock when `host_sync`
    /// is enabled) with the host DAW transport.
    fn sync_transport(
        &mut self,
        host_sync: bool,
        playing: bool,
        tempo: Option<f64>,
        beats: Option<f64>,
        frames: usize,
    ) {
        let boot_gen = self.shared.boot_gen.load(Ordering::Acquire);
        if boot_gen != self.last_boot_gen {
            self.last_boot_gen = boot_gen;
            self.was_playing = false;
            self.free_tick_phase = 0.0;
        }
        if host_sync {
            if !self.last_host_sync {
                self.was_playing = false;
                self.free_tick_phase = 0.0;
            }
            self.last_host_sync = true;
            let started_now = playing && !self.was_playing;
            self.host_clock(playing, tempo, beats, frames);
            if playing {
                if beats.is_none()
                    && let Some(bpm) = tempo
                    && bpm > 0.0
                {
                    if started_now {
                        self.free_tick_phase = 0.0;
                    }
                    self.free_clock(bpm, frames);
                }
            } else if self.shared.seq_running.load(Ordering::Relaxed) {
                // Keep manual SEQ START moving at the DAW's current tempo while stopped.
                let bpm = tempo.filter(|&t| t > 0.0).unwrap_or(120.0);
                self.free_clock(bpm, frames);
            } else {
                self.free_tick_phase = 0.0;
            }
        } else {
            self.last_host_sync = false;
            self.free_tick_phase = 0.0;
            if playing != self.was_playing {
                self.was_playing = playing;
                self.shared.send(engine::Control::SeqSet(playing));
            }
        }
    }

    /// The next codec sample, or silence when the engine is late.
    fn pull(&mut self) -> [f32; 2] {
        match self.engine.as_mut().map(|e| e.audio.pop()) {
            Some(Ok(s)) => {
                self.shared.consumed.fetch_add(1, Ordering::Release);
                s
            }
            Some(Err(_)) => {
                self.shared.dropouts.fetch_add(1, Ordering::Relaxed);
                [0.0; 2]
            }
            None => [0.0; 2],
        }
    }
}

/// Cubic Hermite interpolation at `t` in `[0, 1)` between `y[1]` and `y[2]`.
fn hermite(y: [f32; 4], t: f32) -> f32 {
    let c1 = 0.5 * (y[2] - y[0]);
    let c2 = y[0] - 2.5 * y[1] + 2.0 * y[2] - 0.5 * y[3];
    let c3 = 0.5 * (y[3] - y[0]) + 1.5 * (y[1] - y[2]);
    ((c3 * t + c2) * t + c1) * t + y[1]
}

impl Plugin for Bluebox {
    const NAME: &'static str = "Bluebox";
    const VENDOR: &'static str = "Bluebox";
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
    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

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
        self.step = CODEC_RATE / self.host_rate;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        context.set_latency_samples((LATENCY as f64 / self.step) as u32 + 2);
        let settings = self.params.settings();
        self.shared
            .host_sync
            .store(settings.host_sync, Ordering::Relaxed);
        if self.engine.is_none() {
            // Parameter callbacks from the state restore are already queued; the engine
            // boots with the whole program, so they are dropped.
            while self.shared.controls.pop().is_some() {}
            self.engine = Some(Engine::start(
                self.shared.clone(),
                settings,
                self.params.program(),
            ));
        }
        true
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.hist = [[0.0; 2]; 4];
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let frames = buffer.samples();
        let mut woke = false;
        while let Some(event) = context.next_event() {
            let timing = event.timing();
            if let Some(MidiResult::Basic(bytes)) = event.as_midi() {
                let len = match bytes[0] & 0xF0 {
                    0xC0 | 0xD0 => 2,
                    _ => 3,
                };
                // Program changes would switch away from the plugin's own edit buffer.
                if bytes[0] & 0xF0 != 0xC0 {
                    self.queue_midi(timing, &bytes[..len]);
                    woke = true;
                }
            }
        }
        let t = context.transport();
        let (playing, tempo, beats) = (t.playing, t.tempo, t.pos_beats());
        let host_sync = self.shared.host_sync.load(Ordering::Relaxed);
        self.sync_transport(host_sync, playing, tempo, beats, frames);

        for mut frame in buffer.iter_samples() {
            self.phase += self.step;
            while self.phase >= 1.0 {
                self.phase -= 1.0;
                let s = self.pull();
                self.hist.rotate_left(1);
                self.hist[3] = s;
                woke = true;
            }
            #[allow(clippy::cast_possible_truncation)]
            let t = self.phase as f32;
            for (ch, out) in frame.iter_mut().enumerate().take(2) {
                *out = hermite(
                    [
                        self.hist[0][ch],
                        self.hist[1][ch],
                        self.hist[2][ch],
                        self.hist[3][ch],
                    ],
                    t,
                );
            }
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
nih_export_vst3!(Bluebox);

#[cfg(test)]
// Samples pass through the queues unchanged, so they compare exactly.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn hermite_passes_through_samples() {
        let y = [0.1, 0.4, -0.3, 0.8];
        assert!((hermite(y, 0.0) - 0.4).abs() < 1e-6);
        assert!((hermite(y, 1.0) + 0.3).abs() < 1e-6);
    }

    #[test]
    fn hermite_reproduces_lines_and_constants() {
        for t in [0.0, 0.25, 0.5, 0.75, 0.99] {
            assert!((hermite([0.3; 4], t) - 0.3).abs() < 1e-6);
            // y = 2x − 1 sampled at x = −1, 0, 1, 2.
            let line = hermite([-3.0, -1.0, 1.0, 3.0], t);
            assert!((line - (2.0 * t - 1.0)).abs() < 1e-5, "{t} {line}");
        }
    }

    #[test]
    fn hermite_midpoint_is_unchanged() {
        let y = [0.1, 0.4, -0.3, 0.8];
        // c1 = −0.2, c2 = 0.1 − 1.0 − 0.6 − 0.4 = −1.9, c3 = 0.35 + 1.05 = 1.4.
        let want = ((1.4 * 0.5 - 1.9) * 0.5 - 0.2) * 0.5 + 0.4;
        assert!((hermite(y, 0.5) - want).abs() < 1e-6);
    }

    #[test]
    fn plugin_identity_is_unchanged() {
        // Hosts identify the plugin (and find saved projects' instances) by these.
        assert_eq!(Bluebox::NAME, "Bluebox");
        assert_eq!(Bluebox::VENDOR, "Bluebox");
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
        const { assert!(!Bluebox::SAMPLE_ACCURATE_AUTOMATION) };
    }

    #[test]
    fn a_new_instance_has_no_engine_and_the_init_program() {
        let b = Bluebox::default();
        assert!(b.engine.is_none());
        assert!((b.host_rate - CODEC_RATE).abs() < f64::EPSILON);
        assert!((b.step - 1.0).abs() < f64::EPSILON);
        assert_eq!(b.params.program(), table::init_program());
        assert_eq!(b.params.param_map().len(), 192);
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
        // Host samples convert to codec samples.
        b.step = 0.5;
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
        assert!(drain(&mut midi).is_empty());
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
        assert!(drain(&mut midi).is_empty());
        assert!(b.was_playing);
    }

    #[test]
    fn sync_transport_drives_seq_in_both_modes_and_resyncs_after_boot() {
        let (mut b, mut midi, _audio) = wired();
        // Internal clock (host_sync = false): DAW play/stop emits Control::SeqSet.
        b.sync_transport(false, true, Some(120.0), Some(0.0), 512);
        assert!(matches!(
            b.shared.controls.pop(),
            Some(engine::Control::SeqSet(true))
        ));
        assert!(b.shared.controls.pop().is_none());
        // Staying playing sends nothing extra.
        b.sync_transport(false, true, Some(120.0), Some(0.1), 512);
        assert!(b.shared.controls.pop().is_none());
        // DAW stop emits Control::SeqSet(false).
        b.sync_transport(false, false, Some(120.0), Some(0.2), 512);
        assert!(matches!(
            b.shared.controls.pop(),
            Some(engine::Control::SeqSet(false))
        ));
        assert!(drain(&mut midi).is_empty());

        // Switching to host_sync while playing sends 0xFA + clocks.
        b.sync_transport(true, true, Some(120.0), Some(0.0), 1500);
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFA]);
        assert!(ev.iter().skip(1).all(|(_, d)| d == &[0xF8]));

        // After a reboot while still playing, transport re-sends 0xFA.
        b.shared.boot_gen.fetch_add(1, Ordering::Release);
        b.sync_transport(true, true, Some(120.0), Some(1.0), 1500);
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFA]);

        // DAW stop sends 0xFC; manual SEQ START while stopped still gets DAW-tempo 0xF8 ticks.
        b.sync_transport(true, false, Some(120.0), Some(1.5), 500);
        assert_eq!(drain(&mut midi), [(LATENCY, vec![0xFC])]);
        b.shared.seq_running.store(true, Ordering::Relaxed);
        b.sync_transport(true, false, Some(120.0), Some(1.5), 2500);
        let ev = drain(&mut midi);
        assert_eq!(ev.len(), 3);
        assert!(ev.iter().all(|(_, d)| d == &[0xF8]));

        // Playing with tempo but no beat position still sends 0xFA + 0xF8 ticks.
        b.shared.seq_running.store(false, Ordering::Relaxed);
        b.sync_transport(true, true, Some(120.0), None, 2500);
        let ev = drain(&mut midi);
        assert_eq!(ev[0].1, [0xFA]);
        assert!(ev.len() >= 3);
        assert!(ev.iter().skip(1).all(|(_, d)| d == &[0xF8]));
    }

    #[test]
    fn reset_clears_the_interpolator() {
        let mut b = Bluebox {
            phase: 0.7,
            hist: [[1.0; 2]; 4],
            ..Bluebox::default()
        };
        b.reset();
        assert!(b.phase.abs() < f64::EPSILON);
        assert_eq!(b.hist, [[0.0; 2]; 4]);
    }
}
