//! The emulator on its own thread.
//!
//! The board runs ahead of the host by a fixed latency. The audio thread sends MIDI
//! with a stamp in 48 kHz samples (the codec's rate) and reads the board's audio from a
//! ring buffer; the engine never schedules the board past `consumed + latency`, so a
//! stamped event always lands in the board's future and plays sample-accurately.
//!
//! Control changes (parameters, program loads, settings) come through a lock-free
//! queue that both the GUI and the audio thread (automation) may push to.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ad1836::dsp::{Decimator, Oversampling};
use bluebox_analog::tzfm::TzCore;
use bluebox_analog::vca_gate::VcaGate;
use bluebox_board::{
    BoardParams, Engine as BoardEngine, Extensions, Machine, Time, VoiceLinkParams, files,
};
use crossbeam_queue::ArrayQueue;

use crate::settings::{GateMode, Settings};

/// The codec's sample rate.
pub const CODEC_RATE: f64 = 48_000.0;
/// How far the board runs ahead of the host, in codec samples (32 ms).
pub const LATENCY: u64 = 1536;
/// Board time simulated per scheduling step, in codec samples.
const CHUNK: u64 = 64;
/// AD1836 DAC full scale: 2.0 V rms differential.
const DAC_FULL_SCALE_PEAK: f64 = 2.0 * std::f64::consts::SQRT_2;
/// Main parameter: MIDI clock select (0 internal, 2 MIDI clock in).
pub const MAIN_MIDI_CLOCK: u8 = 7;
/// Main parameter: MIDI channel (0 = all).
pub const MAIN_MIDI_CHANNEL: u8 = 14;
/// More changed parameters than this in one pass are sent as a whole program.
const BURST: usize = 12;
/// Board time to boot before the first program load.
const BOOT_MS: f64 = 1500.0;

/// A MIDI message from the host, stamped in codec samples.
#[derive(Debug, Clone, Copy)]
pub struct MidiEvent {
    /// When it is due, in codec samples since the stream started.
    pub stamp: u64,
    /// The message bytes.
    pub data: [u8; 3],
    /// How many of them are used.
    pub len: u8,
}

/// A control change.
#[derive(Debug, Clone)]
pub enum Control {
    /// Program parameter `n` (0–127) or sequencer step `n − 128` (128–191) to `v`.
    Param(u8, u8),
    /// A whole program (parameters and sequence) into the edit buffer.
    Load(Box<[u8; 192]>),
    /// Start or stop the sequencer (the panel's START/STOP button).
    StartStop,
    /// The VCA gate mode (takes effect at once).
    Gate(GateMode),
    /// Main (global) parameter `n` to `v`.
    Main(u8, u8),
    /// All notes off.
    Panic,
    /// Rebuild the board with new settings (firmware folder, extensions).
    Restart(Box<Settings>),
}

/// Engine state, shown in the GUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Status {
    /// Not started.
    Idle = 0,
    /// Booting the firmware.
    Booting = 1,
    /// Playing.
    Running = 2,
    /// The firmware files were not found.
    NoFirmware = 3,
    /// The firmware files did not load.
    Failed = 4,
}

impl Status {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Booting,
            2 => Self::Running,
            3 => Self::NoFirmware,
            4 => Self::Failed,
            _ => Self::Idle,
        }
    }
}

/// State shared between the engine, the audio thread and the GUI.
pub struct Shared {
    /// Codec samples the audio thread has consumed.
    pub consumed: AtomicU64,
    status: AtomicU8,
    /// Audio blocks the engine could not fill in time.
    pub dropouts: AtomicU32,
    /// Real-time factor × 1000 over the last second.
    pub speed_milli: AtomicU32,
    /// Whether the sequencer is (believed to be) running.
    pub seq_running: AtomicBool,
    /// Whether host transport is sent to the board as MIDI clock.
    pub host_sync: AtomicBool,
    /// Control changes for the engine.
    pub controls: ArrayQueue<Control>,
    stop: AtomicBool,
}

impl Shared {
    fn new() -> Self {
        Self {
            consumed: AtomicU64::new(0),
            status: AtomicU8::new(Status::Idle as u8),
            dropouts: AtomicU32::new(0),
            speed_milli: AtomicU32::new(0),
            seq_running: AtomicBool::new(false),
            host_sync: AtomicBool::new(false),
            controls: ArrayQueue::new(4096),
            stop: AtomicBool::new(false),
        }
    }

    /// Engine state.
    #[must_use]
    pub fn status(&self) -> Status {
        Status::from_u8(self.status.load(Ordering::Acquire))
    }

    fn set_status(&self, s: Status) {
        self.status.store(s as u8, Ordering::Release);
    }

    /// Queues a control change; drops it if the queue is full.
    pub fn send(&self, c: Control) {
        let _ = self.controls.push(c);
    }
}

/// The running engine: the thread and the audio thread's ends of its queues.
pub struct Engine {
    /// Shared state.
    pub shared: Arc<Shared>,
    /// MIDI to the engine.
    pub midi: rtrb::Producer<MidiEvent>,
    /// Stereo audio from the engine at the codec rate.
    pub audio: rtrb::Consumer<[f32; 2]>,
    thread: Option<JoinHandle<()>>,
}

impl Engine {
    /// Starts the engine thread with `settings` and `program`.
    ///
    /// # Panics
    /// If the thread cannot be spawned.
    #[must_use]
    pub fn start(shared: Arc<Shared>, settings: Settings, program: [u8; 192]) -> Self {
        shared.stop.store(false, Ordering::Release);
        shared.consumed.store(0, Ordering::Release);
        let (midi_tx, midi_rx) = rtrb::RingBuffer::new(4096);
        let (audio_tx, audio_rx) =
            rtrb::RingBuffer::new(usize::try_from(4 * LATENCY).expect("small"));
        let sh = shared.clone();
        let thread = std::thread::Builder::new()
            .name("bluebox-engine".into())
            .spawn(move || Worker::new(sh, midi_rx, audio_tx).run(settings, program))
            .expect("spawn the engine thread");
        Self {
            shared,
            midi: midi_tx,
            audio: audio_rx,
            thread: Some(thread),
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Builds `shared` once per plugin instance.
#[must_use]
pub fn shared() -> Arc<Shared> {
    Arc::new(Shared::new())
}

/// The firmware files in `dir`, if both are there.
#[must_use]
pub fn firmware_in(dir: &Path) -> bool {
    dir.join(files::PIC_HEX).is_file() && dir.join(files::DSP_SYX).is_file()
}

/// The folder to load the firmware from: the configured one, else the first standard
/// place that holds the files.
#[must_use]
pub fn firmware_dir(settings: &Settings) -> Option<PathBuf> {
    settings
        .firmware_dir
        .iter()
        .cloned()
        .chain(crate::settings::default_dirs())
        .find(|d| firmware_in(d))
}

/// Packs bytes 7 to 8 (a byte of high bits, then seven data bytes with bit 7 clear).
#[must_use]
pub fn pack_7to8(data: &[u8]) -> Vec<u8> {
    data.chunks(7)
        .flat_map(|c| {
            let msbs = c
                .iter()
                .enumerate()
                .fold(0u8, |m, (j, &b)| m | ((b >> 7) << j));
            std::iter::once(msbs).chain(c.iter().map(|b| b & 0x7F))
        })
        .collect()
}

/// A program parameter message.
#[must_use]
pub fn param_message(n: u8, v: u8) -> [u8; 9] {
    [0xF0, 0x01, 0x20, 0x01, 0x01, n, v & 0x0F, v >> 4, 0xF7]
}

/// A sequencer step message (step 0–63).
#[must_use]
pub fn step_message(step: u8, v: u8) -> [u8; 9] {
    [0xF0, 0x01, 0x20, 0x01, 0x08, step, v & 0x0F, v >> 4, 0xF7]
}

/// The panel's START/STOP button, sent as `SysEx`.
pub const START_STOP: [u8; 6] = [0xF0, 0x01, 0x20, 0x01, 0x12, 0xF7];

/// An edit-buffer dump: the program plays at once and no flash is written.
#[must_use]
pub fn program_message(p: &[u8; 192]) -> Vec<u8> {
    let mut m = vec![0xF0, 0x01, 0x20, 0x01, 0x03];
    m.extend(pack_7to8(p));
    m.push(0xF7);
    m
}

struct Worker {
    shared: Arc<Shared>,
    midi: rtrb::Consumer<MidiEvent>,
    audio: rtrb::Producer<[f32; 2]>,
    board: Option<Machine>,
    /// Board time of codec sample `base`.
    t0: Time,
    /// The codec sample at board time `t0`.
    base: u64,
    /// Codec samples of board time scheduled.
    sched: u64,
    dec: [Decimator; 2],
}

impl Worker {
    fn new(
        shared: Arc<Shared>,
        midi: rtrb::Consumer<MidiEvent>,
        audio: rtrb::Producer<[f32; 2]>,
    ) -> Self {
        Self {
            shared,
            midi,
            audio,
            board: None,
            t0: Time::ZERO,
            base: 0,
            sched: 0,
            dec: [
                Decimator::new(Oversampling::X8),
                Decimator::new(Oversampling::X8),
            ],
        }
    }

    fn stopping(&self) -> bool {
        self.shared.stop.load(Ordering::Acquire)
    }

    fn run(mut self, mut settings: Settings, program: [u8; 192]) {
        let mut program = program;
        self.boot(&settings, &program);
        let mut window = (Instant::now(), 0u64);
        while !self.stopping() {
            // Parameter changes are gathered: a burst (a program loaded, a randomise) goes to
            // the board as one edit-buffer dump instead of a parameter message each.
            let mut dirty = [false; 192];
            let mut load = false;
            while let Some(c) = self.shared.controls.pop() {
                match c {
                    Control::Restart(s) => {
                        settings = *s;
                        self.boot(&settings, &program);
                        dirty = [false; 192];
                        load = false;
                    }
                    Control::Load(p) => {
                        program = *p;
                        load = true;
                    }
                    Control::Param(n, v) => {
                        if let Some(slot) = program.get_mut(usize::from(n)) {
                            *slot = v;
                            dirty[usize::from(n)] = true;
                        }
                    }
                    c => self.apply(c),
                }
            }
            let changed = dirty.iter().filter(|d| **d).count();
            if load || changed > BURST {
                self.apply(Control::Load(Box::new(program)));
            } else if changed > 0 {
                for n in (0..192u8).filter(|&n| dirty[usize::from(n)]) {
                    self.apply(Control::Param(n, program[usize::from(n)]));
                }
            }
            if self.board.is_none() {
                // No firmware: keep the host fed with silence.
                let limit = self.shared.consumed.load(Ordering::Acquire) + LATENCY;
                while self.sched < limit && self.audio.push([0.0; 2]).is_ok() {
                    self.sched += 1;
                }
                while self.midi.pop().is_ok() {}
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            if !self.step() {
                std::thread::sleep(Duration::from_micros(300));
            }
            let elapsed = window.0.elapsed();
            if elapsed >= Duration::from_secs(1) {
                #[allow(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let speed = ((self.sched - window.1) as f64 / CODEC_RATE / elapsed.as_secs_f64()
                    * 1000.0) as u32;
                self.shared.speed_milli.store(speed, Ordering::Relaxed);
                window = (Instant::now(), self.sched);
            }
        }
    }

    /// Builds and boots the board, then loads `program`.
    fn boot(&mut self, settings: &Settings, program: &[u8; 192]) {
        self.board = None;
        self.shared.set_status(Status::Booting);
        let Some(dir) = firmware_dir(settings) else {
            self.shared.set_status(Status::NoFirmware);
            return;
        };
        let board = (|| -> Result<Machine, String> {
            let hex = std::fs::read(dir.join(files::PIC_HEX)).map_err(|e| e.to_string())?;
            let syx = std::fs::read(dir.join(files::DSP_SYX)).map_err(|e| e.to_string())?;
            let fw = pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(&hex))
                .map_err(|e| format!("{e:?}"))?;
            let os = bluebox_os::DspOs::parse(&syx).map_err(|e| format!("{e:?}"))?;
            let params = BoardParams {
                engine: BoardEngine::Fast,
                extensions: Extensions {
                    tzfm: settings.tzfm,
                    math_osc: settings.math_osc,
                },
                // Diagnostic logs are not needed and would grow.
                log_limit: 0,
                ..BoardParams::default()
            };
            let mut b = Machine::new(&fw, &os.image, params);
            let link = VoiceLinkParams::default();
            b.connect_voices(VoiceLinkParams {
                tz_core: if settings.ideal_tz_core {
                    TzCore::Ideal
                } else {
                    TzCore::Circuit
                },
                ..link
            });
            Ok(b)
        })();
        let Ok(mut b) = board else {
            self.shared.set_status(Status::Failed);
            return;
        };
        b.set_vca_gate(gate(settings.gate));
        // Receive on every MIDI channel; take the clock from the host when synced.
        for (n, v) in [
            (MAIN_MIDI_CHANNEL, 0),
            (MAIN_MIDI_CLOCK, if settings.host_sync { 2 } else { 0 }),
        ] {
            b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, n, v & 0x0F, v >> 4, 0xF7]);
        }
        // Boot in slices so a stop request is not held up.
        let boot_end = Time::from_ms(BOOT_MS);
        while b.now() < boot_end {
            if self.stopping() {
                return;
            }
            b.run_until((b.now() + Time::from_ms(50.0)).min(boot_end));
        }
        let end = b.midi_send(&program_message(program));
        b.run_until(end + Time::from_ms(300.0));
        let _ = b.take_audio();
        self.dec = [
            Decimator::new(Oversampling::X8),
            Decimator::new(Oversampling::X8),
        ];
        // Continue the host's sample count where it is now, with the latency's worth of
        // silence ahead of it.
        let consumed = self.shared.consumed.load(Ordering::Acquire);
        let ahead = self
            .audio
            .slots()
            .min(usize::try_from(LATENCY).expect("small"));
        for _ in 0..ahead {
            let _ = self.audio.push([0.0; 2]);
        }
        self.sched = consumed + ahead as u64;
        self.base = self.sched;
        self.t0 = b.now();
        while self.midi.pop().is_ok() {}
        self.shared.seq_running.store(false, Ordering::Relaxed);
        self.board = Some(b);
        self.shared.set_status(Status::Running);
    }

    fn apply(&mut self, c: Control) {
        let Some(b) = self.board.as_mut() else { return };
        match c {
            Control::Param(n, v) if n < 128 => {
                b.midi_send(&param_message(n, v));
            }
            Control::Param(n, v) => {
                b.midi_send(&step_message(n - 128, v));
            }
            Control::Load(p) => {
                b.midi_send(&program_message(&p));
            }
            Control::StartStop => {
                b.midi_send(&START_STOP);
                self.shared.seq_running.fetch_xor(true, Ordering::Relaxed);
            }
            Control::Gate(g) => b.set_vca_gate(gate(g)),
            Control::Panic => {
                b.midi_send(&[0xB0, 123, 0]);
                for n in 0..128u8 {
                    b.midi_send(&[0x80, n, 0]);
                }
            }
            Control::Main(n, v) => {
                b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, n, v & 0x0F, v >> 4, 0xF7]);
            }
            Control::Restart(_) => {}
        }
    }

    /// Runs one chunk if the host leaves room; false if there was nothing to do.
    fn step(&mut self) -> bool {
        let limit = self.shared.consumed.load(Ordering::Acquire) + LATENCY;
        if self.sched >= limit {
            return false;
        }
        let Some(board) = self.board.as_mut() else {
            return false;
        };
        // Events due now.
        while let Ok(ev) = self.midi.peek().copied() {
            if ev.stamp > self.sched {
                break;
            }
            let _ = self.midi.pop();
            board.midi_send(&ev.data[..usize::from(ev.len)]);
        }
        let mut target = (self.sched + CHUNK).min(limit);
        if let Ok(ev) = self.midi.peek() {
            target = target.min(ev.stamp.max(self.sched + 1));
        }
        #[allow(clippy::cast_precision_loss)]
        let t = self.t0 + Time::from_secs((target - self.base) as f64 / CODEC_RATE);
        board.run_until(t);
        self.sched = target;
        for f in board.take_audio() {
            let l = self.dec[0].push(f.main[0]);
            let r = self.dec[1].push(f.main[1]);
            if let (Some(l), Some(r)) = (l, r) {
                #[allow(clippy::cast_possible_truncation)]
                let s = [
                    (l / DAC_FULL_SCALE_PEAK) as f32,
                    (r / DAC_FULL_SCALE_PEAK) as f32,
                ];
                if self.audio.push(s).is_err() {
                    break;
                }
            }
        }
        true
    }
}

const fn gate(g: GateMode) -> VcaGate {
    match g {
        GateMode::Off => VcaGate::Off,
        GateMode::ZeroCross => VcaGate::ZeroCross,
        GateMode::XGate => VcaGate::XGate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_inverts_unpack() {
        let data: Vec<u8> = (0..192u16)
            .map(|i| u8::try_from((i * 37) % 256).unwrap())
            .collect();
        let packed = pack_7to8(&data);
        assert_eq!(packed.len(), 220);
        assert!(packed.iter().all(|b| b & 0x80 == 0));
        assert_eq!(bluebox_os::unpack_8to7(&packed), data);
    }
}
