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
    /// Host transport state at the end of the last block (for MIDI clock).
    was_playing: bool,
    next_tick: f64,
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
                }
            }
        }
        if self.shared.host_sync.load(Ordering::Relaxed) {
            let t = context.transport();
            let (playing, tempo, beats) = (t.playing, t.tempo, t.pos_beats());
            self.host_clock(playing, tempo, beats, frames);
        }

        for mut frame in buffer.iter_samples() {
            self.phase += self.step;
            while self.phase >= 1.0 {
                self.phase -= 1.0;
                let s = self.pull();
                self.hist.rotate_left(1);
                self.hist[3] = s;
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
mod tests {
    use super::hermite;

    #[test]
    fn hermite_passes_through_samples() {
        let y = [0.1, 0.4, -0.3, 0.8];
        assert!((hermite(y, 0.0) - 0.4).abs() < 1e-6);
        assert!((hermite(y, 1.0) + 0.3).abs() < 1e-6);
    }
}
