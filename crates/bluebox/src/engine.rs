//! The emulator on its own thread.
//!
//! The board runs ahead of the host by a fixed latency. The audio thread sends MIDI
//! with a stamp in 48 kHz samples (the codec's rate) and reads the board's audio from a
//! ring buffer; the engine never schedules the board past `consumed + latency`, so a
//! stamped event always lands in the board's future and plays sample-accurately.
//!
//! Control changes (parameters, program loads, settings) come through a lock-free
//! queue that both the GUI and the audio thread (automation) may push to.

use std::cell::Cell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use bluebox_analog::filter::FilterType;
use bluebox_analog::precision::Precision;
use bluebox_analog::vca_gate::VcaGate;
use bluebox_board::mathosc::WavetableBank;
use bluebox_board::{
    AudioFrame, BoardParams, Engine as BoardEngine, Extensions, Machine, Time, VoiceLinkParams,
    files,
};
use crossbeam_queue::ArrayQueue;

use crate::os_files::{self, Fit};
use crate::poly::{PolyRouter, RoutedMidi, StealEnvelope, voice_pan_position};
use crate::settings::{DigitalOsc, GateMode, OversamplingMode, PolyphonyMode, SeqMode, Settings};
use crate::waves::Waves;

thread_local! {
    static IN_AUDIO_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// Marks the calling thread as an audio processing thread so sample-accurate parameter
/// callbacks skip per-parameter `unpark` syscalls and let `Bluebox::process` coalesce wakeups.
pub(crate) fn mark_audio_thread() {
    IN_AUDIO_THREAD.with(|flag| flag.set(true));
}

/// Whether the calling thread has been marked as an audio processing thread.
pub(crate) fn is_audio_thread() -> bool {
    IN_AUDIO_THREAD.with(Cell::get)
}

/// The codec's sample rate.
pub const CODEC_RATE: f64 = 48_000.0;
/// How far the board runs ahead of the host, in codec samples (32 ms).
pub const LATENCY: u64 = 1536;
/// Board time simulated per scheduling step, in codec samples.
const CHUNK: u64 = 128;
/// Capacity of the engine-to-audio ring buffer, in codec samples.
#[allow(clippy::cast_possible_truncation)]
const AUDIO_RING_CAPACITY: usize = 4 * LATENCY as usize;
/// AD1836 DAC full scale: 2.0 V rms differential.
const DAC_FULL_SCALE_PEAK: f64 = 2.0 * std::f64::consts::SQRT_2;
/// Output AC-coupling corner frequency (Hz), matching the hardware's DC-blocking output caps.
const DC_BLOCK_HZ: f64 = 2.0;
/// Main parameter: MIDI clock select (0 internal, 2 MIDI clock in).
pub const MAIN_MIDI_CLOCK: u8 = 7;
/// Main parameter: MIDI channel (0 = all).
pub const MAIN_MIDI_CHANNEL: u8 = 14;
/// Internal stamped pseudo-MIDI status byte (undefined in MIDI 1.0) for sample-accurate
/// internal-clock sequencer restart in `SeqMode::Note`.
pub const INTERNAL_SEQ_RESTART: u8 = 0xF4;
/// Internal stamped pseudo-MIDI status byte (undefined in MIDI 1.0) for sample-accurate
/// internal-clock sequencer stop in `SeqMode::Note`.
pub const INTERNAL_SEQ_STOP: u8 = 0xF5;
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
    /// Program parameter `n` (0–127) or sequencer step `n − 128` (128–191) to `v` (immediate).
    Param(u8, u8),
    /// Program parameter `n` (0–127) or sequencer step `n − 128` (128–191) to `v` at codec
    /// sample timestamp `at_sample` (sample-accurate host automation).
    ParamAt(u8, u8, u64),
    /// A whole program (parameters and sequence) into the edit buffer.
    Load(Box<[u8; 192]>),
    /// Start or stop the sequencer (the panel's START/STOP button).
    StartStop,
    /// Ensure the sequencer is running (`true`) or stopped (`false`).
    SeqSet(bool),
    /// Restart the sequencer from step 1 (used in internal-clock Note mode).
    SeqRestart,
    /// The VCA gate mode (takes effect at once).
    Gate(GateMode),
    /// The analog filter topology / multimode response (takes effect at once).
    FilterType(FilterType),
    /// The analog filter topology / multimode response at codec sample timestamp `at_sample`.
    FilterTypeAt(FilterType, u64),
    /// Main (global) parameter `n` to `v`.
    Main(u8, u8),
    /// All notes off.
    Panic,
    /// Rebuild the board with new settings (firmware folder, extensions).
    Restart(Box<Settings>),
    /// Rebuild this plugin instance's voice pool for a new project-level polyphony mode.
    Polyphony(PolyphonyMode),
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
    /// The DSP OS is the one for early hardware, which plays noise here: it is not run.
    WrongOs = 5,
}

impl Status {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Booting,
            2 => Self::Running,
            3 => Self::NoFirmware,
            4 => Self::Failed,
            5 => Self::WrongOs,
            _ => Self::Idle,
        }
    }

    /// Whether the engine stays silent until other OS files are chosen.
    #[must_use]
    pub const fn needs_files(self) -> bool {
        matches!(self, Self::NoFirmware | Self::Failed | Self::WrongOs)
    }
}

/// State shared between the engine, the audio thread and the GUI.
pub struct Shared {
    /// Codec samples the audio thread has consumed.
    pub consumed: AtomicU64,
    status: AtomicU8,
    /// Whether the OS files are versions Bluebox has not been tried with.
    pub untested_os: AtomicBool,
    /// Audio blocks the engine could not fill in time.
    pub dropouts: AtomicU32,
    /// Real-time factor × 1000 over the last second.
    pub speed_milli: AtomicU32,
    /// Instantaneous stereo output RMS mapped to `0..=1000` (for UI animation).
    pub level_milli: AtomicU32,
    /// The output as the ANALYZER page sees it.
    pub tap: crate::analyzer::Tap,
    /// Host transport tempo × 1000 (`0` when host does not provide a tempo).
    pub host_bpm_milli: AtomicU32,
    /// Whether the sequencer is (believed to be) running.
    pub seq_running: AtomicBool,
    /// Whether host transport is sent to the board as MIDI clock.
    pub host_sync: AtomicBool,
    /// Sequencer run mode (`SeqMode` as `u8`).
    seq_mode: AtomicU8,
    /// Incremented each time the board finishes booting (lets the audio thread re-sync
    /// transport state after a boot or restart).
    pub boot_gen: AtomicU32,
    /// Incremented whenever `Control::Panic` is queued so the audio thread clears its
    /// held-note counters immediately.
    pub panic_gen: AtomicU32,
    /// Whether the host is currently rendering offline (faster than real time).
    pub offline: AtomicBool,
    /// Configured realtime oversampling (`OversamplingMode` as `u8`).
    realtime_oversampling: AtomicU8,
    /// Configured offline-render oversampling (`OversamplingMode` as `u8`).
    offline_oversampling: AtomicU8,
    /// Oversampling mode of the currently running board (`u8::MAX` if not booted).
    active_oversampling: AtomicU8,
    /// Configured per-instance polyphony mode (`PolyphonyMode` as `u8`).
    polyphony: AtomicU8,
    /// Polyphony mode of the currently running voice pool (`u8::MAX` if not booted).
    active_polyphony: AtomicU8,
    /// Polyphonic voice stereo spread percentage (`0..=100`, saved per project).
    voice_spread: AtomicU8,
    /// Active analog filter topology (`FilterType` as `u8`, live / no restart).
    filter_type: AtomicU8,
    /// Current codec-sample automation stamp (`0` = immediate / UI outside audio streaming).
    pub automation_stamp: AtomicU64,
    /// Control changes for the engine.
    pub controls: ArrayQueue<Control>,
    stop: AtomicBool,
    parked: AtomicBool,
    worker: Mutex<Option<Thread>>,
}

impl Shared {
    fn new() -> Self {
        Self {
            consumed: AtomicU64::new(0),
            status: AtomicU8::new(Status::Idle as u8),
            untested_os: AtomicBool::new(false),
            dropouts: AtomicU32::new(0),
            speed_milli: AtomicU32::new(0),
            level_milli: AtomicU32::new(0),
            tap: crate::analyzer::Tap::new(),
            host_bpm_milli: AtomicU32::new(0),
            seq_running: AtomicBool::new(false),
            host_sync: AtomicBool::new(false),
            seq_mode: AtomicU8::new(SeqMode::default() as u8),
            boot_gen: AtomicU32::new(0),
            panic_gen: AtomicU32::new(0),
            offline: AtomicBool::new(false),
            realtime_oversampling: AtomicU8::new(OversamplingMode::X2 as u8),
            offline_oversampling: AtomicU8::new(OversamplingMode::X16 as u8),
            active_oversampling: AtomicU8::new(u8::MAX),
            polyphony: AtomicU8::new(PolyphonyMode::default() as u8),
            active_polyphony: AtomicU8::new(u8::MAX),
            voice_spread: AtomicU8::new(0),
            filter_type: AtomicU8::new(FilterType::default() as u8),
            automation_stamp: AtomicU64::new(0),
            controls: ArrayQueue::new(4096),
            stop: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            worker: Mutex::new(None),
        }
    }

    /// Engine state.
    #[must_use]
    pub fn status(&self) -> Status {
        Status::from_u8(self.status.load(Ordering::Acquire))
    }

    pub(crate) fn set_status(&self, s: Status) {
        self.status.store(s as u8, Ordering::Release);
    }

    /// Current sequencer run mode.
    #[must_use]
    pub fn seq_mode(&self) -> SeqMode {
        SeqMode::from_u8(self.seq_mode.load(Ordering::Relaxed))
    }

    /// Updates the sequencer run mode (lock-free).
    pub fn set_seq_mode(&self, mode: SeqMode) {
        self.seq_mode.store(mode as u8, Ordering::Relaxed);
    }

    /// Updates the configured realtime and offline oversampling ratios (lock-free).
    pub fn set_oversampling(&self, realtime: OversamplingMode, offline: OversamplingMode) {
        self.realtime_oversampling
            .store(realtime as u8, Ordering::Release);
        self.offline_oversampling
            .store(offline as u8, Ordering::Release);
    }

    /// Desired oversampling ratio for realtime (`offline == false`) or offline rendering.
    #[must_use]
    pub fn desired_oversampling(&self, offline: bool) -> OversamplingMode {
        let raw = if offline {
            self.offline_oversampling.load(Ordering::Acquire)
        } else {
            self.realtime_oversampling.load(Ordering::Acquire)
        };
        OversamplingMode::from_u8(raw)
    }

    /// Oversampling ratio the currently booted board is running at, if any.
    #[must_use]
    pub fn active_oversampling(&self) -> Option<OversamplingMode> {
        let raw = self.active_oversampling.load(Ordering::Acquire);
        (raw != u8::MAX).then(|| OversamplingMode::from_u8(raw))
    }

    fn set_active_oversampling(&self, mode: Option<OversamplingMode>) {
        self.active_oversampling
            .store(mode.map_or(u8::MAX, |m| m as u8), Ordering::Release);
    }

    /// Configured per-instance polyphony mode (saved per DAW project).
    #[must_use]
    pub fn polyphony(&self) -> PolyphonyMode {
        PolyphonyMode::from_u8(self.polyphony.load(Ordering::Acquire))
    }

    /// Updates the configured per-instance polyphony mode (lock-free).
    pub fn set_polyphony(&self, mode: PolyphonyMode) {
        self.polyphony.store(mode as u8, Ordering::Release);
    }

    /// Polyphony mode of the currently booted voice pool, if any.
    #[must_use]
    pub fn active_polyphony(&self) -> Option<PolyphonyMode> {
        let raw = self.active_polyphony.load(Ordering::Acquire);
        (raw != u8::MAX).then(|| PolyphonyMode::from_u8(raw))
    }

    fn set_active_polyphony(&self, mode: Option<PolyphonyMode>) {
        self.active_polyphony
            .store(mode.map_or(u8::MAX, |m| m as u8), Ordering::Release);
    }

    /// Configured polyphonic voice stereo spread (`0..=100`%, lock-free).
    #[must_use]
    pub fn voice_spread(&self) -> u8 {
        self.voice_spread.load(Ordering::Relaxed).min(100)
    }

    /// Updates polyphonic voice stereo spread (`0..=100`%, lock-free).
    pub fn set_voice_spread(&self, pct: u8) {
        self.voice_spread.store(pct.min(100), Ordering::Relaxed);
    }

    /// Configured per-instance analog filter topology (saved per DAW project).
    #[must_use]
    pub fn filter_type(&self) -> FilterType {
        FilterType::from_u8(self.filter_type.load(Ordering::Acquire))
    }

    /// Updates the configured per-instance analog filter topology (lock-free).
    pub fn set_filter_type(&self, ty: FilterType) {
        self.filter_type.store(ty as u8, Ordering::Release);
    }

    /// Wakes the engine thread if it is parked (lock-free, allocation-free).
    pub fn wake(&self) {
        fence(Ordering::SeqCst);
        if self.parked.load(Ordering::Relaxed)
            && let Ok(guard) = self.worker.try_lock()
            && let Some(t) = guard.as_ref()
        {
            t.unpark();
        }
    }

    /// Queues a control change without waking the engine thread (used on the audio thread
    /// during sample-accurate automation so `process()` coalesces wakeups); drops it if full.
    pub fn send_quiet(&self, c: Control) {
        if matches!(c, Control::Panic) {
            self.panic_gen.fetch_add(1, Ordering::Release);
        }
        let _ = self.controls.push(c);
    }

    /// Queues a control change and wakes the engine thread; drops it if the queue is full.
    pub fn send(&self, c: Control) {
        self.send_quiet(c);
        self.wake();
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
        shared.set_oversampling(settings.oversampling, settings.offline_oversampling);
        shared.set_active_oversampling(None);
        shared.set_active_polyphony(None);
        let (midi_tx, midi_rx) = rtrb::RingBuffer::new(4096);
        let (audio_tx, audio_rx) = rtrb::RingBuffer::new(AUDIO_RING_CAPACITY);
        let sh = shared.clone();
        let thread = std::thread::Builder::new()
            .name("bluebox-engine".into())
            .spawn(move || {
                struct PanicGuard(Arc<Shared>);
                impl Drop for PanicGuard {
                    fn drop(&mut self) {
                        if std::thread::panicking() {
                            self.0.set_status(Status::Failed);
                        }
                    }
                }
                let _guard = PanicGuard(sh.clone());
                Worker::new(sh, midi_rx, audio_tx).run(settings, program);
            })
            .expect("spawn the engine thread");
        *shared
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(thread.thread().clone());
        Self {
            shared,
            midi: midi_tx,
            audio: audio_rx,
            thread: Some(thread),
        }
    }

    /// Wakes the engine thread if it is parked (lock-free, allocation-free).
    pub fn wake(&self) {
        fence(Ordering::SeqCst);
        if self.shared.parked.load(Ordering::Relaxed)
            && let Some(t) = &self.thread
        {
            t.thread().unpark();
        }
    }
}

#[cfg(test)]
impl Engine {
    /// An engine with no thread: the test holds the thread's ends of the queues.
    pub(crate) fn detached(
        shared: Arc<Shared>,
    ) -> (Self, rtrb::Consumer<MidiEvent>, rtrb::Producer<[f32; 2]>) {
        let (midi_tx, midi_rx) = rtrb::RingBuffer::new(4096);
        let (audio_tx, audio_rx) = rtrb::RingBuffer::new(AUDIO_RING_CAPACITY);
        let e = Self {
            shared,
            midi: midi_tx,
            audio: audio_rx,
            thread: None,
        };
        (e, midi_rx, audio_tx)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
        *self
            .shared
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

/// The plugin's engine without its thread and queues: one voice that plays when it is asked,
/// all of it on the caller's thread. For tools that render many sounds.
pub struct Offline(VoiceSlot);

impl Offline {
    /// Boots a voice on the OS files of `settings`. `None` without them.
    #[must_use]
    pub fn boot(settings: &Settings) -> Option<Self> {
        let dir = firmware_dir(settings)?;
        let hex = std::fs::read(dir.join(files::PIC_HEX)).ok()?;
        let syx = std::fs::read(dir.join(files::DSP_SYX)).ok()?;
        let fw = pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(&hex)).ok()?;
        let os = bluebox_os::DspOs::parse(&syx).ok()?;
        let dsp = Waves::installed().for_engine(&os.image, settings.digital_osc);
        // Two voices or more run without threads of their own.
        let slot = Worker::boot_one(
            &shared(),
            &fw,
            &dsp,
            settings,
            &crate::table::init_program(),
            settings.oversampling,
            2,
        );
        slot.map(Self)
    }

    /// Loads `program` and lets it settle.
    pub fn load(&mut self, program: &[u8; 192]) {
        self.0.board.midi_send(&load_messages(program));
        let mut settling = vec![[0.0; 2]; 14_400];
        self.render(&mut settling);
    }

    /// Sends a MIDI message now.
    pub fn midi(&mut self, message: &[u8]) {
        self.0.board.midi_send(message);
    }

    /// The next audio, at [`CODEC_RATE`].
    pub fn render(&mut self, out: &mut [[f32; 2]]) {
        while self.0.out_buf.len() < out.len() {
            let missing = out.len() - self.0.out_buf.len();
            self.0.step_to(self.0.sched + missing as u64, true);
        }
        for o in out {
            *o = self.0.out_buf.pop_front().unwrap_or_default();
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

/// The program tempo's parameter number.
const TEMPO: u8 = 66;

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

/// The messages that make the engine play program `p`: its edit-buffer dump, then its tempo.
/// The firmware does not take up the tempo of a dump: its own clock would go on at the tempo
/// it had. The tempo's own message sets it. With the host's clock it has no effect.
fn load_messages(p: &[u8; 192]) -> Vec<u8> {
    let mut m = program_message(p);
    m.extend(param_message(TEMPO, p[usize::from(TEMPO)]));
    m
}

/// A program data dump: the program is stored into `bank` (0–3) and `program` (0–127),
/// written to flash on the instrument.
#[must_use]
pub fn program_dump_message(bank: u8, program: u8, p: &[u8; 192]) -> Vec<u8> {
    let mut m = vec![0xF0, 0x01, 0x20, 0x01, 0x02, bank & 0x03, program & 0x7F];
    m.extend(pack_7to8(p));
    m.push(0xF7);
    m
}

/// A program name message: the 16 characters of `name` (see [`hardware_name`]) for the
/// program in `bank` (0–3) and `program` (0–127).
#[must_use]
pub fn program_name_message(bank: u8, program: u8, name: &str) -> Vec<u8> {
    let mut m = vec![0xF0, 0x01, 0x20, 0x01, 0x11, bank & 0x03, program & 0x7F];
    m.extend(hardware_name(name));
    m.push(0xF7);
    m
}

/// Length of a program name on the instrument, in characters.
pub const HARDWARE_NAME_LEN: usize = 16;

/// `name` as the instrument takes it: 16 printable ASCII characters, cut after 16 and padded
/// with spaces. Each character becomes one: printable ASCII is kept, accented Latin letters
/// lose their accents, typographic quotes, dashes and the like become their ASCII forms
/// (see [`ascii_char`]), and anything else becomes a space.
#[must_use]
pub fn hardware_name(name: &str) -> [u8; HARDWARE_NAME_LEN] {
    let mut out = [b' '; HARDWARE_NAME_LEN];
    for (o, c) in out.iter_mut().zip(name.chars()) {
        *o = ascii_char(c);
    }
    out
}

/// The printable ASCII character closest to `c`; a space when none is close.
#[must_use]
pub const fn ascii_char(c: char) -> u8 {
    match c {
        ' '..='~' => c as u8,
        'À'..='Æ' | 'Ā' | 'Ă' | 'Ą' => b'A',
        'à'..='æ' | 'ā' | 'ă' | 'ą' => b'a',
        'Ç' | 'Ć' | 'Č' => b'C',
        'ç' | 'ć' | 'č' => b'c',
        'Ð' | 'Ď' | 'Đ' => b'D',
        'ð' | 'ď' | 'đ' => b'd',
        'È'..='Ë' | 'Ē' | 'Ė' | 'Ę' | 'Ě' => b'E',
        'è'..='ë' | 'ē' | 'ė' | 'ę' | 'ě' => b'e',
        'Ì'..='Ï' | 'Ī' | 'İ' => b'I',
        'ì'..='ï' | 'ī' | 'ı' => b'i',
        'Ł' => b'L',
        'ł' => b'l',
        'Ñ' | 'Ń' | 'Ň' => b'N',
        'ñ' | 'ń' | 'ň' => b'n',
        'Ò'..='Ö' | 'Ø' | 'Ō' | 'Ő' | 'Œ' => b'O',
        'ò'..='ö' | 'ø' | 'ō' | 'ő' | 'œ' => b'o',
        'Ř' => b'R',
        'ř' => b'r',
        'Ś' | 'Š' | 'Ş' => b'S',
        'ś' | 'š' | 'ş' | 'ß' => b's',
        'Ť' => b'T',
        'ť' => b't',
        'Ù'..='Ü' | 'Ū' | 'Ů' | 'Ű' => b'U',
        'ù'..='ü' | 'ū' | 'ů' | 'ű' => b'u',
        'Ý' | 'Ÿ' => b'Y',
        'ý' | 'ÿ' => b'y',
        'Ź' | 'Ż' | 'Ž' => b'Z',
        'ź' | 'ż' | 'ž' => b'z',
        '‘' | '’' | '‚' | '′' | '´' => b'\'',
        '“' | '”' | '„' | '″' | '«' | '»' => b'"',
        '‐' | '‑' | '‒' | '–' | '—' | '−' => b'-',
        '·' | '•' | '…' => b'.',
        '×' => b'x',
        '÷' => b'/',
        _ => b' ',
    }
}

/// First-order AC-coupling DC blocker removing the AD1836 DAC's ~55 mV differential
/// offset (and any residual analog bias) before the plugin's stereo output.
#[derive(Debug, Clone, Copy)]
struct DcBlocker {
    r: f64,
    x_prev: f64,
    y_prev: f64,
    primed: bool,
}

impl DcBlocker {
    fn new(cutoff_hz: f64, rate_hz: f64) -> Self {
        Self {
            r: (-std::f64::consts::TAU * cutoff_hz / rate_hz).exp(),
            x_prev: 0.0,
            y_prev: 0.0,
            primed: false,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        if !self.primed {
            self.primed = true;
            self.x_prev = x;
            self.y_prev = 0.0;
            return 0.0;
        }
        let y = self.r.mul_add(self.y_prev, x - self.x_prev);
        self.x_prev = x;
        self.y_prev = y;
        y
    }
}

#[derive(Debug, Clone, Copy)]
struct ScheduledMidi {
    stamp: u64,
    data: [u8; 3],
    len: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScheduledControlKind {
    Param(u8, u8),
    FilterType(FilterType),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScheduledControl {
    stamp: u64,
    kind: ScheduledControlKind,
}

/// Inserts `item` into `queue` keeping timestamps non-decreasing.
fn insert_sorted_control(queue: &mut VecDeque<ScheduledControl>, item: ScheduledControl) {
    if queue.back().is_none_or(|b| b.stamp <= item.stamp) {
        queue.push_back(item);
    } else {
        let pos = queue
            .iter()
            .position(|c| c.stamp > item.stamp)
            .unwrap_or(queue.len());
        queue.insert(pos, item);
    }
}

/// How long a START/STOP sent by a voice outranks the panel's (lagging) state.
const SEQ_SETTLE_MS: f64 = 150.0;

/// The sequencer state to decide from: the voice's recent intent, else the panel.
fn seq_state(intent: &mut Option<(bool, Time)>, panel: bool, now: Time) -> bool {
    match *intent {
        Some((want, until)) if now < until => want,
        _ => {
            *intent = None;
            panel
        }
    }
}

/// One full emulated synth voice (digital board + analog voices + DC blocker + anti-click
/// voice-stealing envelope). With `dac1_passthrough == true`, the board emits 48 kHz
/// differential volts directly without a redundant oversampled DAC1 + decimator round-trip.
struct VoiceSlot {
    board: Machine,
    t0: Time,
    base: u64,
    sched: u64,
    out_sample_idx: u64,
    dc: [DcBlocker; 2],
    steal_env: StealEnvelope,
    pending_midi: VecDeque<ScheduledMidi>,
    pending_controls: VecDeque<ScheduledControl>,
    audio_scratch: Vec<AudioFrame>,
    out_buf: VecDeque<[f32; 2]>,
    rms: f32,
    /// The sequencer state this slot last asked for, and the board time until which it
    /// is trusted over the panel: the firmware takes tens of ms to act on START/STOP, and
    /// deciding from the stale panel would toggle a second time.
    seq_intent: Option<(bool, Time)>,
}

impl VoiceSlot {
    /// Rebases this voice's scheduling timeline to `sched` at its current `board.now()` so
    /// waking from sleep never fast-forwards elapsed wall time.
    fn rebase(&mut self, sched: u64) {
        self.base = sched;
        self.sched = sched;
        self.out_sample_idx = sched;
        self.t0 = self.board.now();
        self.out_buf.clear();
    }

    fn enqueue_control(&mut self, item: ScheduledControl) {
        insert_sorted_control(&mut self.pending_controls, item);
    }

    fn enqueue_routed(&mut self, msg: RoutedMidi) {
        if let Some(at) = msg.steal_fade_at {
            self.steal_env.schedule(at);
            // Cancel any superseded unsent Note On queued from an earlier steal, plus any
            // future Note Off belonging to that superseded note.
            self.pending_midi.retain(|m| {
                let status = m.data[0] & 0xF0;
                let is_note_on = status == 0x90 && m.len >= 3 && m.data[2] > 0;
                let is_future_note_off = m.stamp > at
                    && (status == 0x80 || (status == 0x90 && m.len >= 3 && m.data[2] == 0));
                !is_note_on && !is_future_note_off
            });
        }
        let item = ScheduledMidi {
            stamp: msg.stamp,
            data: msg.data,
            len: msg.len,
        };
        if self
            .pending_midi
            .back()
            .is_none_or(|b| b.stamp <= item.stamp)
        {
            self.pending_midi.push_back(item);
        } else {
            let pos = self
                .pending_midi
                .iter()
                .position(|m| m.stamp > item.stamp)
                .unwrap_or(self.pending_midi.len());
            self.pending_midi.insert(pos, item);
        }
    }

    fn apply_scheduled_control(&mut self, kind: ScheduledControlKind) {
        match kind {
            ScheduledControlKind::Param(n, v) if n < 128 => {
                self.board.midi_send(&param_message(n, v));
            }
            ScheduledControlKind::Param(n, v) => {
                self.board.midi_send(&step_message(n - 128, v));
            }
            ScheduledControlKind::FilterType(ty) => {
                self.board.set_filter_type(ty);
            }
        }
    }

    fn apply_control(&mut self, c: &Control, seq_mode: SeqMode) -> Option<bool> {
        let b = &mut self.board;
        match c {
            Control::Param(n, v) | Control::ParamAt(n, v, _) if *n < 128 => {
                b.midi_send(&param_message(*n, *v));
                None
            }
            Control::Param(n, v) | Control::ParamAt(n, v, _) => {
                b.midi_send(&step_message(*n - 128, *v));
                None
            }
            Control::Load(p) => {
                self.pending_controls
                    .retain(|sc| !matches!(sc.kind, ScheduledControlKind::Param(_, _)));
                b.midi_send(&load_messages(p));
                None
            }
            Control::StartStop | Control::SeqSet(_) | Control::SeqRestart => {
                let now = b.now();
                let running = seq_state(&mut self.seq_intent, b.panel().start_stop, now);
                let want = match c {
                    Control::StartStop if seq_mode == SeqMode::Disabled => false,
                    Control::StartStop => !running,
                    Control::SeqSet(want) => *want,
                    _ => true,
                };
                // A restart stops a running sequencer first, so it starts again at step 1.
                let toggles = match c {
                    Control::SeqRestart => 1 + usize::from(running),
                    _ => usize::from(running != want),
                };
                if toggles > 0 {
                    for _ in 0..toggles {
                        b.midi_send(&START_STOP);
                    }
                    self.seq_intent = Some((want, now + Time::from_ms(SEQ_SETTLE_MS)));
                    Some(want)
                } else {
                    None
                }
            }
            Control::Gate(g) => {
                b.set_vca_gate(gate(*g));
                None
            }
            Control::FilterType(ty) | Control::FilterTypeAt(ty, _) => {
                b.set_filter_type(*ty);
                None
            }
            Control::Panic => {
                self.pending_midi.clear();
                self.steal_env.reset();
                let now = b.now();
                let stopped = if seq_state(&mut self.seq_intent, b.panel().start_stop, now) {
                    b.midi_send(&START_STOP);
                    self.seq_intent = Some((false, now + Time::from_ms(SEQ_SETTLE_MS)));
                    Some(false)
                } else {
                    None
                };
                b.midi_send(&[0xB0, 64, 0]);
                b.midi_send(&[0xB0, 123, 0]);
                for n in 0..128u8 {
                    b.midi_send(&[0x80, n, 0]);
                }
                stopped
            }
            Control::Main(n, v) => {
                b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, *n, *v & 0x0F, *v >> 4, 0xF7]);
                None
            }
            Control::Restart(_) | Control::Polyphony(_) => None,
        }
    }

    fn seq_running(&mut self) -> bool {
        seq_state(
            &mut self.seq_intent,
            self.board.panel().start_stop,
            self.board.now(),
        )
    }

    fn step_to(&mut self, target_sched: u64, flush: bool) {
        while self.sched < target_sched {
            // Parameter changes at `self.sched` precede MIDI notes at the same sample.
            while let Some(sc) = self.pending_controls.front().copied() {
                if sc.stamp > self.sched {
                    break;
                }
                self.pending_controls.pop_front();
                self.apply_scheduled_control(sc.kind);
            }
            while let Some(ev) = self.pending_midi.front().copied() {
                if ev.stamp > self.sched {
                    break;
                }
                self.pending_midi.pop_front();
                if ev.len == 1 && ev.data[0] == INTERNAL_SEQ_RESTART {
                    let _ = self.apply_control(&Control::SeqRestart, SeqMode::Note);
                } else if ev.len == 1 && ev.data[0] == INTERNAL_SEQ_STOP {
                    let _ = self.apply_control(&Control::SeqSet(false), SeqMode::Note);
                } else {
                    self.board.midi_send(&ev.data[..usize::from(ev.len)]);
                }
            }
            let mut next = target_sched;
            if let Some(sc) = self.pending_controls.front() {
                next = next.min(sc.stamp.max(self.sched + 1));
            }
            if let Some(ev) = self.pending_midi.front() {
                next = next.min(ev.stamp.max(self.sched + 1));
            }
            #[allow(clippy::cast_precision_loss)]
            let t = self.t0 + Time::from_secs((next - self.base) as f64 / CODEC_RATE);
            self.board.run_until(t);
            self.sched = next;
        }
        self.drain_frames(flush);
    }

    fn drain_frames(&mut self, flush: bool) {
        if flush {
            self.board.take_audio_into(&mut self.audio_scratch);
        } else {
            self.board.poll_audio_into(&mut self.audio_scratch);
        }
        for f in &self.audio_scratch {
            let l = self.dc[0].process(f.main[0]);
            let r = self.dc[1].process(f.main[1]);
            #[allow(clippy::cast_possible_truncation)]
            let raw_l = (l / DAC_FULL_SCALE_PEAK) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let raw_r = (r / DAC_FULL_SCALE_PEAK) as f32;
            let g = self.steal_env.next_gain(self.out_sample_idx);
            self.out_sample_idx += 1;
            let out_l = raw_l * g;
            let out_r = raw_r * g;
            let amp = out_l.abs().max(out_r.abs());
            self.rms = self.rms * 0.996 + amp * 0.004;
            self.out_buf.push_back([out_l, out_r]);
        }
    }
}

/// Spin budget before parking on polyphonic voice barrier synchronization.
const VOICE_SPIN_LIMIT: u32 = 128;

#[inline]
fn spin_until(limit: u32, mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..limit {
        if cond() {
            return true;
        }
        std::hint::spin_loop();
    }
    cond()
}

struct VoiceWorkerShared {
    slot: Mutex<VoiceSlot>,
    target_sched: AtomicU64,
    flush: AtomicBool,
    posted: AtomicU64,
    done: AtomicU64,
    exit: AtomicBool,
    /// Set once stepping this voice panicked: it stays silent, but the worker keeps
    /// acknowledging steps so the engine thread (and the host) never waits forever.
    dead: AtomicBool,
    worker_parked: AtomicBool,
    coord_parked: AtomicBool,
    coord_thread: Thread,
}

/// Locks a voice slot, also after a panic on its worker poisoned the lock.
fn lock_slot(slot: &Mutex<VoiceSlot>) -> std::sync::MutexGuard<'_, VoiceSlot> {
    slot.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Persistent worker thread owning one extra polyphonic voice (`1..N`).
struct VoiceWorker {
    shared: Arc<VoiceWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

impl VoiceWorker {
    fn spawn(idx: usize, slot: VoiceSlot) -> Self {
        let shared = Arc::new(VoiceWorkerShared {
            slot: Mutex::new(slot),
            target_sched: AtomicU64::new(0),
            flush: AtomicBool::new(false),
            posted: AtomicU64::new(0),
            done: AtomicU64::new(0),
            exit: AtomicBool::new(false),
            dead: AtomicBool::new(false),
            worker_parked: AtomicBool::new(false),
            coord_parked: AtomicBool::new(false),
            coord_thread: std::thread::current(),
        });
        let sh = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name(format!("bluebox-voice-{idx}"))
            .spawn(move || Self::worker_loop(&sh))
            .expect("spawn polyphony voice thread");
        Self {
            shared,
            handle: Some(handle),
        }
    }

    fn worker_loop(sh: &VoiceWorkerShared) {
        bluebox_board::pipeline::promote_thread();
        let mut seen = 0u64;
        loop {
            if !spin_until(VOICE_SPIN_LIMIT, || {
                sh.posted.load(Ordering::Acquire) != seen || sh.exit.load(Ordering::Acquire)
            }) {
                sh.worker_parked.store(true, Ordering::SeqCst);
                while sh.posted.load(Ordering::SeqCst) == seen && !sh.exit.load(Ordering::SeqCst) {
                    std::thread::park();
                }
                sh.worker_parked.store(false, Ordering::Release);
            }
            if sh.exit.load(Ordering::Acquire) {
                return;
            }
            seen = sh.posted.load(Ordering::Acquire);
            let target_sched = sh.target_sched.load(Ordering::Relaxed);
            let flush = sh.flush.load(Ordering::Relaxed);
            if !sh.dead.load(Ordering::Acquire) {
                let stepped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    lock_slot(&sh.slot).step_to(target_sched, flush);
                }));
                if stepped.is_err() {
                    let mut slot = lock_slot(&sh.slot);
                    slot.out_buf.clear();
                    slot.pending_midi.clear();
                    slot.rms = 0.0;
                    drop(slot);
                    sh.dead.store(true, Ordering::Release);
                }
            }
            sh.done.store(seen, Ordering::SeqCst);
            if sh.coord_parked.load(Ordering::SeqCst) {
                sh.coord_thread.unpark();
            }
        }
    }

    fn post(&self, target_sched: u64, flush: bool) -> u64 {
        let sh = &self.shared;
        sh.target_sched.store(target_sched, Ordering::Relaxed);
        sh.flush.store(flush, Ordering::Relaxed);
        let seq = sh.posted.fetch_add(1, Ordering::SeqCst) + 1;
        if sh.worker_parked.load(Ordering::SeqCst)
            && let Some(h) = &self.handle
        {
            h.thread().unpark();
        }
        seq
    }

    fn wait(&self, expected: u64) {
        let sh = &self.shared;
        if !spin_until(VOICE_SPIN_LIMIT, || {
            sh.done.load(Ordering::Acquire) >= expected
        }) {
            sh.coord_parked.store(true, Ordering::SeqCst);
            while sh.done.load(Ordering::SeqCst) < expected {
                std::thread::park();
            }
            sh.coord_parked.store(false, Ordering::Release);
        }
    }
}

impl Drop for VoiceWorker {
    fn drop(&mut self) {
        self.shared.exit.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

/// Cached per-voice constant-power true-stereo panner gains (`[cos_a, mix_self, mix_cross]`).
#[derive(Debug, Clone, Copy)]
struct CachedPan {
    positive: bool,
    centered: bool,
    cos_a: f32,
    mix_self: f32,
    mix_cross: f32,
}

impl CachedPan {
    const IDENTITY: Self = Self {
        positive: false,
        centered: true,
        cos_a: 1.0,
        mix_self: 1.0,
        mix_cross: 0.0,
    };

    fn from_pan(pan: f32) -> Self {
        let pan = pan.clamp(-1.0, 1.0);
        if pan.abs() < 1e-6 {
            return Self::IDENTITY;
        }
        let amt = pan.abs();
        let (sin_a, cos_a) = (amt * std::f32::consts::FRAC_PI_2).sin_cos();
        let mix = (1.0 + sin_a * sin_a).sqrt();
        let blend = amt * 0.5;
        Self {
            positive: pan > 0.0,
            centered: false,
            cos_a,
            mix_self: mix * (1.0 - blend),
            mix_cross: mix * blend,
        }
    }

    #[inline]
    fn apply(self, sample: [f32; 2]) -> [f32; 2] {
        if self.centered {
            return sample;
        }
        let [left, right] = sample;
        if self.positive {
            [
                self.cos_a * left,
                self.mix_self * right + self.mix_cross * left,
            ]
        } else {
            [
                self.mix_self * left + self.mix_cross * right,
                self.cos_a * right,
            ]
        }
    }
}

/// Snapshot of live voice settings used to bring a waking voice up to date.
struct WakeSync<'a> {
    program: &'a [u8; 192],
    filter_type: FilterType,
    gate_mode: GateMode,
    host_sync: bool,
    seq_mode: SeqMode,
}

/// Recomputes cached stereo panner gains for `n` voices at `spread`.
fn recompute_pan(pan_positions: &[f32; 8], cached_pan: &mut [CachedPan; 8], n: usize, spread: f32) {
    if spread <= 1e-5 {
        for slot in cached_pan.iter_mut().take(n) {
            *slot = CachedPan::IDENTITY;
        }
        return;
    }
    for v in 0..n {
        cached_pan[v] = CachedPan::from_pan(pan_positions[v] * spread);
    }
}

/// Manages `N` full emulated voices (`1` mono inline, or `4`/`8` in parallel across cores).
struct VoicePool {
    primary: VoiceSlot,
    helpers: Vec<VoiceWorker>,
    pan_positions: [f32; 8],
    cached_pan: [CachedPan; 8],
    smoothed_spread: f32,
    mix_gain: f32,
    /// Per-voice sleep state (`true` => idle voice skipped in `step_all` and `drain_mixed`).
    sleeping: [bool; 8],
    /// Dirty state accumulated while a voice was sleeping, flushed on wake.
    dirty_load: [bool; 8],
    dirty_params: [[bool; 192]; 8],
    dirty_filter: [bool; 8],
    dirty_gate: [bool; 8],
    dirty_host_sync: [bool; 8],
    dirty_cc_mask: [[u64; 2]; 8],
    last_cc: [Option<[u8; 3]>; 128],
    dirty_pitch_bend: [bool; 8],
    last_pitch_bend: Option<[u8; 3]>,
    dirty_pressure: [bool; 8],
    last_pressure: Option<[u8; 2]>,
    /// Last `target_sched` stepped by `step_all`, for exact silence accounting when all
    /// voices are sleeping simultaneously.
    last_sched: u64,
    /// Zero frames owed to the audio ring buffer from chunks stepped while all voices slept.
    silent_pending: usize,
}

impl VoicePool {
    fn new(mut slots: Vec<VoiceSlot>, initial_spread: f32, initial_sched: u64) -> Self {
        assert!(!slots.is_empty(), "VoicePool requires at least one voice");
        assert!(slots.len() <= 8, "VoicePool supports at most 8 voices");
        let n = slots.len();
        #[allow(clippy::cast_precision_loss)]
        let mix_gain = if n == 1 { 1.0 } else { 1.0 / (n as f32).sqrt() };
        let mut pan_positions = [0.0_f32; 8];
        for (v, slot) in pan_positions.iter_mut().enumerate().take(n) {
            *slot = voice_pan_position(v, n);
        }
        let primary = slots.remove(0);
        let helpers = slots
            .into_iter()
            .enumerate()
            .map(|(i, slot)| VoiceWorker::spawn(i + 1, slot))
            .collect();
        let spread = initial_spread.clamp(0.0, 1.0);
        let mut pool = Self {
            primary,
            helpers,
            pan_positions,
            cached_pan: [CachedPan::IDENTITY; 8],
            smoothed_spread: spread,
            mix_gain,
            sleeping: [false; 8],
            dirty_load: [false; 8],
            dirty_params: [[false; 192]; 8],
            dirty_filter: [false; 8],
            dirty_gate: [false; 8],
            dirty_host_sync: [false; 8],
            dirty_cc_mask: [[0; 2]; 8],
            last_cc: [None; 128],
            dirty_pitch_bend: [false; 8],
            last_pitch_bend: None,
            dirty_pressure: [false; 8],
            last_pressure: None,
            last_sched: initial_sched,
            silent_pending: 0,
        };
        pool.recompute_pan();
        pool
    }

    fn recompute_pan(&mut self) {
        let n = self.len();
        recompute_pan(
            &self.pan_positions,
            &mut self.cached_pan,
            n,
            self.smoothed_spread,
        );
    }

    fn len(&self) -> usize {
        1 + self.helpers.len()
    }

    fn is_sleeping(&self, voice: usize) -> bool {
        voice < self.len() && self.sleeping[voice]
    }

    fn dead_mask(&self) -> u16 {
        let mut mask = 0u16;
        for (i, h) in self.helpers.iter().enumerate() {
            if i + 1 < 16 && h.shared.dead.load(Ordering::Acquire) {
                mask |= 1u16 << (i + 1);
            }
        }
        mask
    }

    /// Returns the buffered `out_buf` frame count of the first currently-awake voice (`0`
    /// when all voices are asleep) so a newly woken voice pads identically and stays
    /// sample-aligned in [`Self::drain_mixed`].
    fn awake_out_buf_len(&self) -> usize {
        if !self.sleeping[0] {
            return self.primary.out_buf.len();
        }
        for (i, h) in self.helpers.iter().enumerate() {
            let v = i + 1;
            if !self.sleeping[v] && !h.shared.dead.load(Ordering::Acquire) {
                return lock_slot(&h.shared.slot).out_buf.len();
            }
        }
        0
    }

    /// Synchronizes all dirty state accumulated while voice `voice` was sleeping, advances
    /// the sleeping board past any queued SysEx/CC bytes so an immediately following Note-On
    /// is never delayed behind 31,250-baud MIDI serialization, and rebases its timeline to
    /// `sched` with `pad_frames` leading silence for sample-aligned polyphonic mixing.
    fn flush_dirty_to_slot(
        &mut self,
        voice: usize,
        slot: &mut VoiceSlot,
        sched: u64,
        pad_frames: usize,
        sync: &WakeSync<'_>,
    ) {
        if self.dirty_gate[voice] {
            slot.board.set_vca_gate(gate(sync.gate_mode));
            self.dirty_gate[voice] = false;
        }
        if self.dirty_filter[voice] {
            slot.board.set_filter_type(sync.filter_type);
            self.dirty_filter[voice] = false;
        }
        let mut last_midi_end: Option<Time> = None;
        let mut note_end = |t: Time| {
            last_midi_end = Some(last_midi_end.map_or(t, |cur| cur.max(t)));
        };
        if self.dirty_host_sync[voice] {
            let v = if sync.host_sync { 2 } else { 0 };
            let _ = slot.apply_control(&Control::Main(MAIN_MIDI_CLOCK, v), sync.seq_mode);
            self.dirty_host_sync[voice] = false;
            note_end(slot.board.now() + Time::from_ms(3.5));
        }
        let changed = self.dirty_params[voice].iter().filter(|&&d| d).count();
        if self.dirty_load[voice] || changed > BURST {
            slot.pending_controls
                .retain(|sc| !matches!(sc.kind, ScheduledControlKind::Param(_, _)));
            note_end(slot.board.midi_send(&load_messages(sync.program)));
        } else if changed > 0 {
            for n in 0..192u8 {
                if self.dirty_params[voice][usize::from(n)] {
                    let v = sync.program[usize::from(n)];
                    let end = if n < 128 {
                        slot.board.midi_send(&param_message(n, v))
                    } else {
                        slot.board.midi_send(&step_message(n - 128, v))
                    };
                    note_end(end);
                }
            }
        }
        self.dirty_load[voice] = false;
        self.dirty_params[voice].fill(false);

        for word in 0..2 {
            let mut bits = self.dirty_cc_mask[voice][word];
            self.dirty_cc_mask[voice][word] = 0;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let cc = word * 64 + bit;
                if let Some(msg) = self.last_cc[cc] {
                    note_end(slot.board.midi_send(&msg));
                }
            }
        }
        if self.dirty_pitch_bend[voice] {
            self.dirty_pitch_bend[voice] = false;
            if let Some(msg) = self.last_pitch_bend {
                note_end(slot.board.midi_send(&msg));
            }
        }
        if self.dirty_pressure[voice] {
            self.dirty_pressure[voice] = false;
            if let Some(msg) = self.last_pressure {
                note_end(slot.board.midi_send(&msg));
            }
        }
        if let Some(end) = last_midi_end {
            slot.board.run_until(end + Time::from_ms(5.0));
            slot.board.take_audio_into(&mut slot.audio_scratch);
            slot.audio_scratch.clear();
        }
        slot.rebase(sched);
        if pad_frames > 0 {
            slot.out_buf.resize(pad_frames, [0.0; 2]);
        }
    }

    fn wake_voice(&mut self, voice: usize, sched: u64, sync: &WakeSync<'_>) {
        if voice >= self.len() || !self.sleeping[voice] {
            return;
        }
        let pad_frames = self.awake_out_buf_len();
        if voice == 0 {
            let dirty_gate = std::mem::take(&mut self.dirty_gate[0]);
            let dirty_filter = std::mem::take(&mut self.dirty_filter[0]);
            let dirty_host_sync = std::mem::take(&mut self.dirty_host_sync[0]);
            let dirty_load = std::mem::take(&mut self.dirty_load[0]);
            let dirty_params = std::mem::replace(&mut self.dirty_params[0], [false; 192]);
            let dirty_cc_mask = std::mem::take(&mut self.dirty_cc_mask[0]);
            let dirty_bend = std::mem::take(&mut self.dirty_pitch_bend[0]);
            let dirty_aftertouch = std::mem::take(&mut self.dirty_pressure[0]);

            let slot = &mut self.primary;
            if dirty_gate {
                slot.board.set_vca_gate(gate(sync.gate_mode));
            }
            if dirty_filter {
                slot.board.set_filter_type(sync.filter_type);
            }
            let mut last_midi_end: Option<Time> = None;
            let mut note_end = |t: Time| {
                last_midi_end = Some(last_midi_end.map_or(t, |cur| cur.max(t)));
            };
            if dirty_host_sync {
                let v = if sync.host_sync { 2 } else { 0 };
                let _ = slot.apply_control(&Control::Main(MAIN_MIDI_CLOCK, v), sync.seq_mode);
                note_end(slot.board.now() + Time::from_ms(3.5));
            }
            let changed = dirty_params.iter().filter(|&&d| d).count();
            if dirty_load || changed > BURST {
                slot.pending_controls
                    .retain(|sc| !matches!(sc.kind, ScheduledControlKind::Param(_, _)));
                note_end(slot.board.midi_send(&load_messages(sync.program)));
            } else if changed > 0 {
                for n in 0..192u8 {
                    if dirty_params[usize::from(n)] {
                        let v = sync.program[usize::from(n)];
                        let end = if n < 128 {
                            slot.board.midi_send(&param_message(n, v))
                        } else {
                            slot.board.midi_send(&step_message(n - 128, v))
                        };
                        note_end(end);
                    }
                }
            }
            for (word, mut bits) in dirty_cc_mask.into_iter().enumerate() {
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let cc = word * 64 + bit;
                    if let Some(msg) = self.last_cc[cc] {
                        note_end(slot.board.midi_send(&msg));
                    }
                }
            }
            if dirty_bend && let Some(msg) = self.last_pitch_bend {
                note_end(slot.board.midi_send(&msg));
            }
            if dirty_aftertouch && let Some(msg) = self.last_pressure {
                note_end(slot.board.midi_send(&msg));
            }
            if let Some(end) = last_midi_end {
                slot.board.run_until(end + Time::from_ms(5.0));
                slot.board.take_audio_into(&mut slot.audio_scratch);
                slot.audio_scratch.clear();
            }
            slot.rebase(sched);
            if pad_frames > 0 {
                slot.out_buf.resize(pad_frames, [0.0; 2]);
            }
        } else if let Some(h) = self.helpers.get(voice - 1) {
            if h.shared.dead.load(Ordering::Acquire) {
                return;
            }
            let sh = Arc::clone(&h.shared);
            let mut slot = lock_slot(&sh.slot);
            self.flush_dirty_to_slot(voice, &mut slot, sched, pad_frames, sync);
        }
        self.sleeping[voice] = false;
    }

    fn wake_all(&mut self, sched: u64, sync: &WakeSync<'_>) {
        for v in 0..self.len() {
            self.wake_voice(v, sched, sync);
        }
    }

    fn try_sleep_voices(&mut self, router: &PolyRouter, seq_running: bool) {
        if self.helpers.is_empty() || seq_running {
            return;
        }
        if !self.sleeping[0]
            && router.is_sleepable(0)
            && self.primary.pending_midi.is_empty()
            && self.primary.pending_controls.is_empty()
        {
            self.sleeping[0] = true;
            self.primary.out_buf.clear();
            self.primary.rms = 0.0;
        }
        for (i, h) in self.helpers.iter().enumerate() {
            let v = i + 1;
            if self.sleeping[v] || h.shared.dead.load(Ordering::Acquire) || !router.is_sleepable(v)
            {
                continue;
            }
            let mut slot = lock_slot(&h.shared.slot);
            if slot.pending_midi.is_empty() && slot.pending_controls.is_empty() {
                self.sleeping[v] = true;
                slot.out_buf.clear();
                slot.rms = 0.0;
            }
        }
    }

    fn mark_dirty_control(&mut self, voice: usize, c: &Control) {
        match c {
            Control::Param(n, _) | Control::ParamAt(n, _, _) => {
                if let Some(flag) = self.dirty_params[voice].get_mut(usize::from(*n)) {
                    *flag = true;
                }
            }
            Control::Load(_) => {
                self.dirty_load[voice] = true;
                self.dirty_params[voice].fill(false);
            }
            Control::FilterType(_) | Control::FilterTypeAt(_, _) => {
                self.dirty_filter[voice] = true;
            }
            Control::Gate(_) => {
                self.dirty_gate[voice] = true;
            }
            Control::Main(MAIN_MIDI_CLOCK, _) => {
                self.dirty_host_sync[voice] = true;
            }
            _ => {}
        }
    }

    fn apply_control(&mut self, c: &Control, sched: u64, sync: &WakeSync<'_>) -> Option<bool> {
        let needs_wake_all = match c {
            Control::StartStop => sync.seq_mode != SeqMode::Disabled,
            Control::SeqSet(true) | Control::SeqRestart => true,
            Control::Main(n, _) => *n != MAIN_MIDI_CLOCK,
            _ => false,
        };
        if needs_wake_all {
            self.wake_all(sched, sync);
        }

        let seq = if self.sleeping[0] {
            self.mark_dirty_control(0, c);
            None
        } else {
            self.primary.apply_control(c, sync.seq_mode)
        };
        for i in 0..self.helpers.len() {
            let v = i + 1;
            if self.helpers[i].shared.dead.load(Ordering::Acquire) {
                continue;
            }
            if self.sleeping[v] {
                self.mark_dirty_control(v, c);
                continue;
            }
            let mut slot = lock_slot(&self.helpers[i].shared.slot);
            let _ = slot.apply_control(c, sync.seq_mode);
        }
        seq
    }

    fn enqueue_control(&mut self, sc: ScheduledControl) {
        if self.sleeping[0] {
            match sc.kind {
                ScheduledControlKind::Param(n, _) => {
                    if let Some(flag) = self.dirty_params[0].get_mut(usize::from(n)) {
                        *flag = true;
                    }
                }
                ScheduledControlKind::FilterType(_) => {
                    self.dirty_filter[0] = true;
                }
            }
        } else {
            self.primary.enqueue_control(sc);
        }
        for i in 0..self.helpers.len() {
            let v = i + 1;
            if self.helpers[i].shared.dead.load(Ordering::Acquire) {
                continue;
            }
            if self.sleeping[v] {
                match sc.kind {
                    ScheduledControlKind::Param(n, _) => {
                        if let Some(flag) = self.dirty_params[v].get_mut(usize::from(n)) {
                            *flag = true;
                        }
                    }
                    ScheduledControlKind::FilterType(_) => {
                        self.dirty_filter[v] = true;
                    }
                }
                continue;
            }
            let mut slot = lock_slot(&self.helpers[i].shared.slot);
            slot.enqueue_control(sc);
        }
    }

    fn enqueue_routed(&mut self, routed: &[RoutedMidi], sched: u64, sync: &WakeSync<'_>) {
        for &msg in routed {
            if msg.voice >= self.len() {
                continue;
            }
            let status_byte = msg.data[0];
            let status = status_byte & 0xF0;

            // Track global continuous controller values so sleeping voices inherit them on wake.
            if status == 0xB0 && msg.len >= 3 {
                let cc = usize::from(msg.data[1] & 0x7F);
                if !matches!(cc, 64 | 120 | 123) {
                    self.last_cc[cc] = Some(msg.data);
                }
            } else if status == 0xE0 && msg.len >= 3 {
                self.last_pitch_bend = Some(msg.data);
            } else if status == 0xD0 && msg.len >= 2 {
                self.last_pressure = Some([msg.data[0], msg.data[1]]);
            }

            if self.sleeping[msg.voice] {
                // Idle sleeping voices ignore clock/stop/note-off and defer CC/pitch-bend/pressure.
                if matches!(status_byte, 0xF8 | 0xFC | INTERNAL_SEQ_STOP)
                    || status == 0x80
                    || (status == 0x90 && msg.len >= 3 && msg.data[2] == 0)
                {
                    continue;
                }
                if status == 0xB0 && msg.len >= 3 {
                    let cc = usize::from(msg.data[1] & 0x7F);
                    if !matches!(cc, 64 | 120 | 123) {
                        self.dirty_cc_mask[msg.voice][cc / 64] |= 1u64 << (cc % 64);
                    }
                    continue;
                }
                if status == 0xE0 && msg.len >= 3 {
                    self.dirty_pitch_bend[msg.voice] = true;
                    continue;
                }
                if status == 0xD0 && msg.len >= 2 {
                    self.dirty_pressure[msg.voice] = true;
                    continue;
                }
                self.wake_voice(msg.voice, sched, sync);
            }

            if msg.voice == 0 {
                self.primary.enqueue_routed(msg);
            } else if let Some(h) = self.helpers.get(msg.voice - 1)
                && !h.shared.dead.load(Ordering::Acquire)
            {
                let mut slot = lock_slot(&h.shared.slot);
                slot.enqueue_routed(msg);
            }
        }
    }

    fn step_all(&mut self, target_sched: u64, flush: bool) {
        let delta = usize::try_from(target_sched.saturating_sub(self.last_sched)).unwrap_or(0);
        self.last_sched = target_sched;

        if self.helpers.is_empty() {
            self.primary.step_to(target_sched, flush);
            return;
        }

        let mut gens = [0u64; 7];
        let mut posted = [false; 7];
        let mut any_awake = !self.sleeping[0];
        for (i, h) in self.helpers.iter().enumerate() {
            let v = i + 1;
            if self.sleeping[v] || h.shared.dead.load(Ordering::Acquire) {
                continue;
            }
            any_awake = true;
            gens[i] = h.post(target_sched, flush);
            posted[i] = true;
        }
        if !self.sleeping[0] {
            self.primary.step_to(target_sched, flush);
        }
        for (i, h) in self.helpers.iter().enumerate() {
            if posted[i] {
                h.wait(gens[i]);
            }
        }
        if !any_awake {
            self.silent_pending = self.silent_pending.saturating_add(delta);
        }
    }

    fn drain_mixed(
        &mut self,
        audio: &mut rtrb::Producer<[f32; 2]>,
        rms_out: &mut Vec<f32>,
        target_spread: f32,
        flush_pad: bool,
    ) {
        rms_out.clear();
        if self.helpers.is_empty() {
            rms_out.push(self.primary.rms);
            while let Some(s) = self.primary.out_buf.front().copied() {
                if audio.push(s).is_err() {
                    break;
                }
                self.primary.out_buf.pop_front();
            }
            return;
        }

        let primary_awake = !self.sleeping[0];
        rms_out.push(if primary_awake { self.primary.rms } else { 0.0 });

        let mut guards: [Option<std::sync::MutexGuard<'_, VoiceSlot>>; 7] =
            std::array::from_fn(|_| None);
        let mut any_awake = primary_awake;
        for (i, h) in self.helpers.iter().enumerate() {
            let v = i + 1;
            if self.sleeping[v] || h.shared.dead.load(Ordering::Acquire) {
                rms_out.push(0.0);
            } else {
                let g = lock_slot(&h.shared.slot);
                rms_out.push(g.rms);
                guards[i] = Some(g);
                any_awake = true;
            }
        }

        // Flush any pending silence owed from earlier all-sleeping steps first.
        while self.silent_pending > 0 && audio.push([0.0; 2]).is_ok() {
            self.silent_pending -= 1;
        }
        if !any_awake {
            return;
        }

        let helper_count = self.helpers.len();
        let avail = Self::available_mix_frames(
            primary_awake,
            self.primary.out_buf.len(),
            &guards[..helper_count],
            flush_pad,
        )
        .min(audio.slots());

        let gain = self.mix_gain;
        let n_voices = 1 + helper_count;
        let target_spread = target_spread.clamp(0.0, 1.0);
        let spread_moving = (target_spread - self.smoothed_spread).abs() > 1e-6;
        if !spread_moving && (self.smoothed_spread - target_spread).abs() > 0.0 {
            self.smoothed_spread = target_spread;
            recompute_pan(
                &self.pan_positions,
                &mut self.cached_pan,
                n_voices,
                self.smoothed_spread,
            );
        }
        let apply_pan = spread_moving || self.smoothed_spread > 1e-5;

        for _ in 0..avail {
            if spread_moving {
                self.smoothed_spread += (target_spread - self.smoothed_spread) * 0.002;
                if (target_spread - self.smoothed_spread).abs() <= 1e-6 {
                    self.smoothed_spread = target_spread;
                }
                recompute_pan(
                    &self.pan_positions,
                    &mut self.cached_pan,
                    n_voices,
                    self.smoothed_spread,
                );
            }
            let mut sum = if primary_awake {
                let p0 = self.primary.out_buf.pop_front().unwrap_or([0.0; 2]);
                if apply_pan {
                    self.cached_pan[0].apply(p0)
                } else {
                    p0
                }
            } else {
                [0.0; 2]
            };
            for (idx, g) in guards[..helper_count].iter_mut().enumerate() {
                if let Some(g) = g.as_mut()
                    && let Some(s) = g.out_buf.pop_front()
                {
                    let s = if apply_pan {
                        self.cached_pan[idx + 1].apply(s)
                    } else {
                        s
                    };
                    sum[0] += s[0];
                    sum[1] += s[1];
                }
            }
            let mixed = [sum[0] * gain, sum[1] * gain];
            if audio.push(mixed).is_err() {
                break;
            }
        }
    }

    fn available_mix_frames(
        primary_awake: bool,
        primary_len: usize,
        guards: &[Option<std::sync::MutexGuard<'_, VoiceSlot>>],
        flush_pad: bool,
    ) -> usize {
        if flush_pad {
            let mut max_len = if primary_awake { primary_len } else { 0 };
            for g in guards.iter().flatten() {
                max_len = max_len.max(g.out_buf.len());
            }
            max_len
        } else {
            let mut min_len = if primary_awake {
                primary_len
            } else {
                usize::MAX
            };
            for g in guards.iter().flatten() {
                min_len = min_len.min(g.out_buf.len());
            }
            if min_len == usize::MAX { 0 } else { min_len }
        }
    }
}

struct Worker {
    shared: Arc<Shared>,
    midi: rtrb::Consumer<MidiEvent>,
    audio: rtrb::Producer<[f32; 2]>,
    pool: Option<VoicePool>,
    router: PolyRouter,
    routed_scratch: Vec<RoutedMidi>,
    rms_scratch: Vec<f32>,
    scheduled_controls: VecDeque<ScheduledControl>,
    filter_type: FilterType,
    /// Codec samples of board time scheduled.
    sched: u64,
    /// Highest MIDI event stamp routed so far (keeps stamps monotonic across underruns).
    last_ev_stamp: u64,
    active_os: Option<OversamplingMode>,
    active_poly: Option<PolyphonyMode>,
}

impl Worker {
    fn new(
        shared: Arc<Shared>,
        midi: rtrb::Consumer<MidiEvent>,
        audio: rtrb::Producer<[f32; 2]>,
    ) -> Self {
        let filter_type = shared.filter_type();
        Self {
            shared,
            midi,
            audio,
            pool: None,
            router: PolyRouter::new(1),
            routed_scratch: Vec::with_capacity(64),
            rms_scratch: Vec::with_capacity(8),
            scheduled_controls: VecDeque::with_capacity(64),
            filter_type,
            sched: 0,
            last_ev_stamp: 0,
            active_os: None,
            active_poly: None,
        }
    }

    fn stopping(&self) -> bool {
        self.shared.stop.load(Ordering::Acquire)
    }

    fn desired_os(&self) -> OversamplingMode {
        let offline = self.shared.offline.load(Ordering::Acquire);
        self.shared.desired_oversampling(offline)
    }

    fn wake_sync<'a>(&self, program: &'a [u8; 192], settings: &Settings) -> WakeSync<'a> {
        WakeSync {
            program,
            filter_type: self.filter_type,
            gate_mode: settings.gate,
            host_sync: settings.host_sync,
            seq_mode: self.shared.seq_mode(),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run(mut self, mut settings: Settings, program: [u8; 192]) {
        bluebox_board::pipeline::promote_thread();
        let mut program = program;
        let initial_os = self.desired_os();
        let initial_poly = self.shared.polyphony();
        self.boot(&settings, &program, initial_os, initial_poly);
        let mut window = (Instant::now(), self.sched, Duration::ZERO);
        while !self.stopping() {
            // Parameter changes are gathered: a burst (a program loaded, a randomise) goes to
            // the board as one edit-buffer dump instead of a parameter message each.
            let mut dirty = [false; 192];
            let mut load = false;
            let mut seq_cmd: Option<Option<bool>> = None; // Some(None) = Restart, Some(Some(b)) = Set(b)
            let mut pending_restart = false;
            let mut restart_os: Option<(OversamplingMode, OversamplingMode)> = None;
            while let Some(c) = self.shared.controls.pop() {
                match c {
                    Control::Restart(s) => {
                        settings = *s;
                        restart_os = Some((settings.oversampling, settings.offline_oversampling));
                        pending_restart = true;
                        dirty = [false; 192];
                        load = false;
                        seq_cmd = None;
                        self.scheduled_controls.clear();
                    }
                    Control::Polyphony(_) => {}
                    Control::Load(p) => {
                        program = *p;
                        load = true;
                        self.scheduled_controls
                            .retain(|sc| !matches!(sc.kind, ScheduledControlKind::Param(_, _)));
                    }
                    Control::Param(n, v) => {
                        if let Some(slot) = program.get_mut(usize::from(n)) {
                            *slot = v;
                            dirty[usize::from(n)] = true;
                        }
                    }
                    Control::ParamAt(n, v, stamp) => {
                        if usize::from(n) < program.len() {
                            if stamp <= self.sched || pending_restart {
                                program[usize::from(n)] = v;
                                if stamp <= self.sched {
                                    dirty[usize::from(n)] = true;
                                }
                            } else {
                                insert_sorted_control(
                                    &mut self.scheduled_controls,
                                    ScheduledControl {
                                        stamp,
                                        kind: ScheduledControlKind::Param(n, v),
                                    },
                                );
                            }
                        }
                    }
                    Control::SeqSet(want) => seq_cmd = Some(Some(want)),
                    Control::SeqRestart => seq_cmd = Some(None),
                    Control::Gate(g) => {
                        settings.gate = g;
                        if !pending_restart {
                            self.apply(&Control::Gate(g), &program, &settings);
                        }
                    }
                    Control::FilterType(ty) => {
                        self.filter_type = ty;
                        if !pending_restart {
                            self.apply(&Control::FilterType(ty), &program, &settings);
                        }
                    }
                    Control::FilterTypeAt(ty, stamp) => {
                        if pending_restart {
                            self.filter_type = ty;
                        } else if stamp <= self.sched {
                            self.filter_type = ty;
                            self.apply(&Control::FilterType(ty), &program, &settings);
                        } else {
                            insert_sorted_control(
                                &mut self.scheduled_controls,
                                ScheduledControl {
                                    stamp,
                                    kind: ScheduledControlKind::FilterType(ty),
                                },
                            );
                        }
                    }
                    Control::Main(n, v) => {
                        if n == MAIN_MIDI_CLOCK {
                            settings.host_sync = v == 2;
                        }
                        if !pending_restart {
                            self.apply(&Control::Main(n, v), &program, &settings);
                        }
                    }
                    Control::Panic => {
                        seq_cmd = None;
                        self.router.reset();
                        if !pending_restart {
                            self.apply(&Control::Panic, &program, &settings);
                        }
                    }
                    c @ Control::StartStop => {
                        if !pending_restart {
                            self.apply(&c, &program, &settings);
                        }
                    }
                }
            }
            if let Some((rt, off)) = restart_os {
                self.shared.set_oversampling(rt, off);
            }
            let want_os = self.desired_os();
            let want_poly = self.shared.polyphony();
            if pending_restart
                || (self.pool.is_some()
                    && (self.active_os != Some(want_os) || self.active_poly != Some(want_poly)))
            {
                // Fold any still-pending future automation into `program` / `filter_type`
                // before rebooting so the restarted engine reflects the latest state.
                while let Some(sc) = self.scheduled_controls.pop_front() {
                    match sc.kind {
                        ScheduledControlKind::Param(n, v) => {
                            if let Some(slot) = program.get_mut(usize::from(n)) {
                                *slot = v;
                            }
                        }
                        ScheduledControlKind::FilterType(ty) => {
                            self.filter_type = ty;
                        }
                    }
                }
                settings.oversampling = self.shared.desired_oversampling(false);
                settings.offline_oversampling = self.shared.desired_oversampling(true);
                self.boot(&settings, &program, want_os, want_poly);
                window = (Instant::now(), self.sched, Duration::ZERO);
                continue;
            }
            if let Some(cmd) = seq_cmd {
                match cmd {
                    Some(want) => self.apply(&Control::SeqSet(want), &program, &settings),
                    None => self.apply(&Control::SeqRestart, &program, &settings),
                }
            }
            let changed = dirty.iter().filter(|d| **d).count();
            if load || changed > BURST {
                self.apply(&Control::Load(Box::new(program)), &program, &settings);
            } else if changed > 0 {
                for n in (0..192u8).filter(|&n| dirty[usize::from(n)]) {
                    self.apply(
                        &Control::Param(n, program[usize::from(n)]),
                        &program,
                        &settings,
                    );
                }
            }
            if self.pool.is_none() {
                // No firmware: keep the host fed with silence.
                let limit = self.shared.consumed.load(Ordering::Acquire) + LATENCY;
                while self.sched < limit && self.audio.push([0.0; 2]).is_ok() {
                    self.sched += 1;
                }
                while self.midi.pop().is_ok() {}
                self.scheduled_controls.clear();
                self.wait(Duration::from_millis(2));
                continue;
            }
            let t_step = Instant::now();
            if self.step(&mut program, &settings) {
                window.2 += t_step.elapsed();
            } else {
                self.wait(Duration::from_millis(1));
            }
            let elapsed = window.0.elapsed();
            if elapsed >= Duration::from_secs(1) {
                let produced = self.sched.saturating_sub(window.1);
                let busy = window.2.as_secs_f64();
                #[allow(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let speed = if produced > 0 && busy > 0.0 {
                    (produced as f64 / CODEC_RATE / busy * 1000.0).min(99_990.0) as u32
                } else {
                    0
                };
                self.shared.speed_milli.store(speed, Ordering::Relaxed);
                window = (Instant::now(), self.sched, Duration::ZERO);
            }
        }
    }

    /// Parks until woken by the audio thread / GUI or until `timeout` elapses (the
    /// timeout keeps external callers that update `consumed` directly without `wake()`
    /// moving promptly).
    fn wait(&self, timeout: Duration) {
        self.shared.parked.store(true, Ordering::SeqCst);
        let offline_starved = self.shared.offline.load(Ordering::Acquire)
            && self.pool.is_some()
            && self.queued_audio() == 0;
        let os_changed = self.pool.is_some() && self.active_os != Some(self.desired_os());
        let poly_changed = self.pool.is_some() && self.active_poly != Some(self.shared.polyphony());
        let more_work = self.stopping()
            || !self.shared.controls.is_empty()
            || offline_starved
            || os_changed
            || poly_changed
            || self.sched < self.shared.consumed.load(Ordering::Acquire) + LATENCY;
        if !more_work {
            std::thread::park_timeout(timeout);
        }
        self.shared.parked.store(false, Ordering::Relaxed);
    }

    /// Builds and boots one full emulated voice slot.
    fn boot_one(
        shared: &Shared,
        fw: &pic18::FirmwareImage,
        (dsp_image, bank): &(Vec<u8>, Option<Arc<WavetableBank>>),
        settings: &Settings,
        program: &[u8; 192],
        os_mode: OversamplingMode,
        n_voices: usize,
    ) -> Option<VoiceSlot> {
        let oversampling = os_mode.to_codec();
        let mut params = BoardParams {
            engine: BoardEngine::Fast,
            extensions: Extensions {
                // Always keep FM destinations 69–74 active; `settings.tzfm` selects
                // thru-zero vs non-thru-zero linear FM (and osc->osc freq redirect).
                tzfm: true,
                math_osc: settings.digital_osc != DigitalOsc::Stock,
            },
            inline_pipeline: n_voices > 1,
            dac1_passthrough: true,
            hq_dsp_fx: settings.hq_dsp_fx,
            // Diagnostic logs are not needed and would grow.
            log_limit: 0,
            ..BoardParams::default()
        };
        params.codec.oversampling = oversampling;
        params.dsp.lean_jit = true;
        params.dsp.pc_sample_cycles = 0;
        let mut b = Machine::new(fw, dsp_image, params);
        if let Some(tap) = &b.codec().tz_tap {
            tap.set_thru_zero(settings.tzfm);
        }
        if let Some(m) = &b.codec().math_osc {
            let mut m = m.lock().expect("math osc");
            m.fast = true;
            if let Some(bank) = bank {
                m.bank = Arc::clone(bank);
            }
        }
        let mut link = VoiceLinkParams::default();
        link.analog.precision = Precision::Fast;
        link.tz_thru_zero = settings.tzfm;
        link.parallel = n_voices == 1;
        b.connect_voices(link);
        b.set_vca_gate(gate(settings.gate));

        // Boot in slices so a stop request is not held up.
        let boot_end = Time::from_ms(BOOT_MS);
        while b.now() < boot_end {
            if shared.stop.load(Ordering::Acquire) {
                return None;
            }
            b.run_until((b.now() + Time::from_ms(50.0)).min(boot_end));
        }
        // Apply the project's filter topology after firmware boot/calibration finishes so
        // calibration always runs on the stock CEM3396 hardware path.
        b.set_filter_type(shared.filter_type());
        // Receive on every MIDI channel; take the clock from the host when synced.
        // Sent after boot so the PIC's MIDI receiver is already running.
        for (n, v) in [
            (MAIN_MIDI_CHANNEL, 0),
            (MAIN_MIDI_CLOCK, if settings.host_sync { 2 } else { 0 }),
        ] {
            b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, n, v & 0x0F, v >> 4, 0xF7]);
        }
        let end = b.midi_send(&load_messages(program));
        // Drop pre-boot power-up audio, then prime the DC blockers on the 300 ms post-boot
        // settle window so the AD1836 DAC's 55 mV offset starts at 0.
        let mut audio_scratch = Vec::with_capacity(256);
        b.take_audio_into(&mut audio_scratch);
        b.run_until(end + Time::from_ms(300.0));
        let mut dc = [
            DcBlocker::new(DC_BLOCK_HZ, CODEC_RATE),
            DcBlocker::new(DC_BLOCK_HZ, CODEC_RATE),
        ];
        b.take_audio_into(&mut audio_scratch);
        for f in &audio_scratch {
            let _ = dc[0].process(f.main[0]);
            let _ = dc[1].process(f.main[1]);
        }
        audio_scratch.clear();
        let t0 = b.now();
        Some(VoiceSlot {
            board: b,
            t0,
            base: 0,
            sched: 0,
            out_sample_idx: 0,
            dc,
            steal_env: StealEnvelope::default(),
            pending_midi: VecDeque::with_capacity(32),
            pending_controls: VecDeque::with_capacity(16),
            audio_scratch,
            out_buf: VecDeque::with_capacity(512),
            rms: 0.0,
            seq_intent: None,
        })
    }

    /// Builds and boots all configured voices (`1`, `4`, or `8`) in parallel at `os_mode`,
    /// then loads `program`.
    fn boot(
        &mut self,
        settings: &Settings,
        program: &[u8; 192],
        os_mode: OversamplingMode,
        poly_mode: PolyphonyMode,
    ) {
        self.pool = None;
        self.active_os = None;
        self.active_poly = None;
        self.scheduled_controls.clear();
        self.filter_type = self.shared.filter_type();
        self.shared.set_active_oversampling(None);
        self.shared.set_active_polyphony(None);
        self.shared.set_status(Status::Booting);
        let Some(dir) = firmware_dir(settings) else {
            self.shared.set_status(Status::NoFirmware);
            return;
        };
        let parsed = (|| -> Result<(pic18::FirmwareImage, bluebox_os::DspOs), String> {
            let hex = std::fs::read(dir.join(files::PIC_HEX)).map_err(|e| e.to_string())?;
            let syx = std::fs::read(dir.join(files::DSP_SYX)).map_err(|e| e.to_string())?;
            let fw = pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(&hex))
                .map_err(|e| format!("{e:?}"))?;
            let os = bluebox_os::DspOs::parse(&syx).map_err(|e| format!("{e:?}"))?;
            Ok((fw, os))
        })();
        let Ok((fw, os)) = parsed else {
            self.shared.set_status(Status::Failed);
            return;
        };

        let (main, dsp) = (os_files::main_fit(&fw), os_files::dsp_fit(&os));
        self.shared
            .untested_os
            .store(main.max(dsp) == Fit::Untested, Ordering::Relaxed);
        if dsp == Fit::Wrong {
            self.shared.set_status(Status::WrongOs);
            return;
        }

        let dsp = &Waves::installed().for_engine(&os.image, settings.digital_osc);
        let n_voices = poly_mode.voices();
        let slots: Vec<Option<VoiceSlot>> = if n_voices == 1 {
            vec![Self::boot_one(
                &self.shared,
                &fw,
                dsp,
                settings,
                program,
                os_mode,
                n_voices,
            )]
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..n_voices)
                    .map(|_| {
                        let shared = &self.shared;
                        let fw_ref = &fw;
                        s.spawn(move || {
                            bluebox_board::pipeline::promote_thread();
                            Self::boot_one(
                                shared, fw_ref, dsp, settings, program, os_mode, n_voices,
                            )
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().ok().flatten())
                    .collect()
            })
        };
        if self.stopping() {
            return;
        }
        if slots.iter().any(Option::is_none) {
            self.shared.set_status(Status::Failed);
            return;
        }
        let mut slots: Vec<VoiceSlot> = slots.into_iter().flatten().collect();

        // Continue the host's sample count where it is now, topping the ring buffer up to
        // one latency window of audio ahead of `consumed` so PDC stays exact across reboots.
        let consumed = self.shared.consumed.load(Ordering::Acquire);
        let target = usize::try_from(LATENCY).expect("small");
        let need = target.saturating_sub(self.queued_audio());
        for _ in 0..need {
            let _ = self.audio.push([0.0; 2]);
        }
        self.sched = consumed + self.queued_audio() as u64;
        self.last_ev_stamp = self.sched;
        for slot in &mut slots {
            slot.base = self.sched;
            slot.sched = self.sched;
            slot.out_sample_idx = self.sched;
        }
        while self.midi.pop().is_ok() {}
        self.router = PolyRouter::new(n_voices);
        let seq_running = slots[0].board.panel().start_stop;
        self.shared
            .seq_running
            .store(seq_running, Ordering::Relaxed);
        let initial_spread = f32::from(self.shared.voice_spread()) / 100.0;
        self.pool = Some(VoicePool::new(slots, initial_spread, self.sched));
        self.active_os = Some(os_mode);
        self.active_poly = Some(poly_mode);
        self.shared.set_active_oversampling(Some(os_mode));
        self.shared.set_active_polyphony(Some(poly_mode));
        self.shared.dropouts.store(0, Ordering::Relaxed);
        self.shared.boot_gen.fetch_add(1, Ordering::Release);
        self.shared.set_status(Status::Running);
    }

    fn apply(&mut self, c: &Control, program: &[u8; 192], settings: &Settings) {
        let sync = self.wake_sync(program, settings);
        let sched = self.sched;
        let Some(pool) = self.pool.as_mut() else {
            return;
        };
        if let Some(running) = pool.apply_control(c, sched, &sync) {
            self.shared.seq_running.store(running, Ordering::Relaxed);
            if running {
                for v in 0..self.router.len() {
                    self.router.wake_voice(v);
                }
            }
        }
    }

    /// Codec samples currently waiting in the audio ring buffer for the host to pop.
    fn queued_audio(&self) -> usize {
        AUDIO_RING_CAPACITY.saturating_sub(self.audio.slots())
    }

    /// Drains codec output into the audio ring buffer, flushing any partial DAC batch
    /// when `flush` is set.
    fn drain_audio(&mut self, flush: bool) {
        let Some(pool) = self.pool.as_mut() else {
            return;
        };
        if flush {
            pool.step_all(self.sched, true);
        }
        let target_spread = f32::from(self.shared.voice_spread()) / 100.0;
        pool.drain_mixed(&mut self.audio, &mut self.rms_scratch, target_spread, flush);
        if pool.len() > 1 {
            self.router.sync_dead(pool.dead_mask());
            self.router.update_rms(&self.rms_scratch);
        }
    }

    /// Runs one chunk if the host leaves room; false if there was nothing to do.
    fn step(&mut self, program: &mut [u8; 192], settings: &Settings) -> bool {
        let limit = self.shared.consumed.load(Ordering::Acquire) + LATENCY;
        if self.sched >= limit {
            if self.shared.offline.load(Ordering::Acquire)
                && self.pool.is_some()
                && self.queued_audio() < usize::try_from(CHUNK).expect("small")
            {
                // Offline render: flush any in-flight DAC worker frames before parking
                // so a blocking host pull can never stall on a partial DAC batch.
                self.drain_audio(true);
                if self.queued_audio() == 0 {
                    let _ = self.audio.push([0.0; 2]);
                }
            }
            return false;
        }
        let cur_sched = self.sched;
        let chunk_end = (cur_sched + CHUNK).min(limit);

        // Drain sample-accurate stamped parameter/filter automation due within this chunk,
        // updating live `program` / `filter_type` at the moment each event enters the chunk
        // so future automation never leaks prematurely into waking voices or program loads.
        let mut due_controls = Vec::new();
        while let Some(mut sc) = self.scheduled_controls.front().copied() {
            if sc.stamp >= chunk_end {
                break;
            }
            self.scheduled_controls.pop_front();
            match sc.kind {
                ScheduledControlKind::Param(n, v) => {
                    if let Some(slot) = program.get_mut(usize::from(n)) {
                        *slot = v;
                    }
                }
                ScheduledControlKind::FilterType(ty) => {
                    self.filter_type = ty;
                }
            }
            sc.stamp = sc.stamp.max(cur_sched);
            due_controls.push(sc);
        }

        let sync = self.wake_sync(program, settings);
        let Some(pool) = self.pool.as_mut() else {
            return false;
        };
        if pool.len() > 1 {
            self.router.sync_dead(pool.dead_mask());
        }
        for sc in due_controls {
            pool.enqueue_control(sc);
        }

        self.routed_scratch.clear();
        while let Ok(mut ev) = self.midi.peek().copied() {
            if ev.stamp >= chunk_end {
                break;
            }
            let _ = self.midi.pop();
            ev.stamp = ev.stamp.max(cur_sched).max(self.last_ev_stamp);
            self.last_ev_stamp = ev.stamp;
            self.router.route(ev, &mut self.routed_scratch);
        }
        if !self.routed_scratch.is_empty() {
            pool.enqueue_routed(&self.routed_scratch, cur_sched, &sync);
        }
        pool.step_all(chunk_end, false);
        self.sched = chunk_end;
        let running = if pool.is_sleeping(0) {
            false
        } else {
            pool.primary.seq_running()
        };
        self.shared.seq_running.store(running, Ordering::Relaxed);
        if running && pool.len() > 1 {
            pool.wake_all(chunk_end, &sync);
            for v in 0..self.router.len() {
                self.router.wake_voice(v);
            }
        }
        let target_spread = f32::from(self.shared.voice_spread()) / 100.0;
        pool.drain_mixed(&mut self.audio, &mut self.rms_scratch, target_spread, false);
        if pool.len() > 1 {
            self.router.sync_dead(pool.dead_mask());
            self.router.update_rms(&self.rms_scratch);
            pool.try_sleep_voices(&self.router, running);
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
// The engine's silence is exactly zero.
#[allow(clippy::float_cmp)]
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

    #[test]
    fn dc_blocker_removes_constant_offset_and_passes_audio() {
        let mut dc = DcBlocker::new(DC_BLOCK_HZ, CODEC_RATE);
        for _ in 0..4800 {
            assert_eq!(dc.process(0.055), 0.0);
        }
        // 100 Hz sine on top of 55 mV DC passes with > 99.9% amplitude and ~0 mean.
        let mut dc = DcBlocker::new(DC_BLOCK_HZ, CODEC_RATE);
        let mut peak = 0.0f64;
        let mut sum = 0.0f64;
        let n = 48_000;
        for i in 0..n {
            let x = 0.055 + (std::f64::consts::TAU * 100.0 * f64::from(i) / CODEC_RATE).sin();
            let y = dc.process(x);
            if i >= n / 2 {
                peak = peak.max(y.abs());
                sum += y;
            }
        }
        assert!(peak > 0.998 && peak < 1.002, "peak={peak}");
        assert!(
            (sum / f64::from(n / 2)).abs() < 1e-3,
            "mean={}",
            sum / f64::from(n / 2)
        );
    }

    /// A unique scratch folder for one test.
    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bluebox-engine-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A folder with both firmware files present but unloadable: the main firmware is a
    /// valid (empty) HEX file, the DSP OS is junk.
    fn junk_firmware(name: &str) -> PathBuf {
        let d = scratch(name);
        std::fs::write(d.join(files::PIC_HEX), b":00000001FF\n").unwrap();
        std::fs::write(d.join(files::DSP_SYX), b"junk").unwrap();
        d
    }

    /// Waits (briefly) for `f` to hold.
    fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !f() {
            assert!(t0.elapsed() < Duration::from_secs(10), "timed out: {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn constants_are_unchanged() {
        assert!((CODEC_RATE - 48_000.0).abs() < f64::EPSILON);
        assert_eq!(LATENCY, 1536);
        assert_eq!(CHUNK, 128);
        assert_eq!(MAIN_MIDI_CLOCK, 7);
        assert_eq!(MAIN_MIDI_CHANNEL, 14);
        assert_eq!(BURST, 12);
        assert!((BOOT_MS - 1500.0).abs() < f64::EPSILON);
        assert!((DAC_FULL_SCALE_PEAK - 2.828_427_124_746_19).abs() < 1e-12);
    }

    #[test]
    fn status_round_trips_through_its_byte() {
        for s in [
            Status::Idle,
            Status::Booting,
            Status::Running,
            Status::NoFirmware,
            Status::Failed,
            Status::WrongOs,
        ] {
            assert_eq!(Status::from_u8(s as u8), s);
        }
        assert_eq!(
            [
                Status::Idle as u8,
                Status::Booting as u8,
                Status::Running as u8,
                Status::NoFirmware as u8,
                Status::Failed as u8,
                Status::WrongOs as u8
            ],
            [0, 1, 2, 3, 4, 5]
        );
        assert_eq!(Status::from_u8(6), Status::Idle);
        assert_eq!(Status::from_u8(255), Status::Idle);
    }

    #[test]
    fn shared_state_starts_idle_and_empty() {
        let sh = shared();
        assert_eq!(sh.status(), Status::Idle);
        assert_eq!(sh.consumed.load(Ordering::Relaxed), 0);
        assert_eq!(sh.dropouts.load(Ordering::Relaxed), 0);
        assert_eq!(sh.speed_milli.load(Ordering::Relaxed), 0);
        assert!(!sh.seq_running.load(Ordering::Relaxed));
        assert!(!sh.host_sync.load(Ordering::Relaxed));
        assert!(sh.controls.is_empty());
        assert_eq!(sh.controls.capacity(), 4096);
        sh.set_status(Status::Running);
        assert_eq!(sh.status(), Status::Running);
    }

    #[test]
    fn controls_queue_in_order_and_drop_when_full() {
        let sh = shared();
        for n in 0..5000u32 {
            sh.send(Control::Param((n % 192) as u8, (n % 100) as u8));
        }
        assert_eq!(sh.controls.len(), 4096);
        for n in 0..4096u32 {
            match sh.controls.pop() {
                Some(Control::Param(p, v)) => {
                    assert_eq!((u32::from(p), u32::from(v)), (n % 192, n % 100));
                }
                other => panic!("{other:?}"),
            }
        }
        assert!(sh.controls.pop().is_none());
    }

    #[test]
    fn packing_7_to_8_puts_the_high_bits_first() {
        assert_eq!(pack_7to8(&[]), [] as [u8; 0]);
        assert_eq!(pack_7to8(&[0x80]), [0x01, 0x00]);
        assert_eq!(pack_7to8(&[0x7F, 0xFF]), [0x02, 0x7F, 0x7F]);
        assert_eq!(
            pack_7to8(&[0x81, 0, 0, 0, 0, 0, 0x82, 0x83]),
            [0x41, 0x01, 0, 0, 0, 0, 0, 0x02, 0x01, 0x03]
        );
        assert_eq!(pack_7to8(&[0; 7]).len(), 8);
        assert_eq!(pack_7to8(&[0; 8]).len(), 10);
    }

    #[test]
    fn parameter_and_step_messages_split_the_value_into_nibbles() {
        assert_eq!(
            param_message(16, 0xAB),
            [0xF0, 0x01, 0x20, 0x01, 0x01, 16, 0x0B, 0x0A, 0xF7]
        );
        assert_eq!(
            param_message(127, 0),
            [0xF0, 0x01, 0x20, 0x01, 0x01, 127, 0, 0, 0xF7]
        );
        assert_eq!(
            step_message(63, 102),
            [0xF0, 0x01, 0x20, 0x01, 0x08, 63, 0x06, 0x06, 0xF7]
        );
        assert_eq!(START_STOP, [0xF0, 0x01, 0x20, 0x01, 0x12, 0xF7]);
    }

    #[test]
    fn a_program_dump_is_the_packed_edit_buffer() {
        let p = crate::table::init_program();
        let m = program_message(&p);
        assert_eq!(m.len(), 5 + 220 + 1);
        assert_eq!(m[..5], [0xF0, 0x01, 0x20, 0x01, 0x03]);
        assert_eq!(m.last(), Some(&0xF7));
        assert!(m[1..m.len() - 1].iter().all(|b| b & 0x80 == 0));
        assert_eq!(bluebox_os::unpack_8to7(&m[5..m.len() - 1])[..192], p);
    }

    #[test]
    fn a_stored_program_dump_names_its_bank_and_program() {
        let mut p = crate::table::init_program();
        p[7] = 0x7F;
        let m = program_dump_message(3, 127, &p);
        assert_eq!(m.len(), 7 + 220 + 1);
        assert_eq!(m[..7], [0xF0, 0x01, 0x20, 0x01, 0x02, 3, 127]);
        assert_eq!(m.last(), Some(&0xF7));
        assert!(m[1..m.len() - 1].iter().all(|b| b & 0x80 == 0));
        // The same packed data as the edit-buffer dump.
        assert_eq!(m[7..], program_message(&p)[5..]);
        assert_eq!(bluebox_os::unpack_8to7(&m[7..m.len() - 1])[..192], p);
        assert_eq!(program_dump_message(0, 0, &p)[5..7], [0, 0]);
    }

    #[test]
    fn a_program_name_message_carries_sixteen_characters() {
        let m = program_name_message(1, 42, "Glass Bells");
        let mut want = vec![0xF0, 0x01, 0x20, 0x01, 0x11, 1, 42];
        want.extend(b"Glass Bells     ");
        want.push(0xF7);
        assert_eq!(m, want);
        assert_eq!(m.len(), 7 + HARDWARE_NAME_LEN + 1);
    }

    #[test]
    fn names_are_brought_to_the_instruments_characters() {
        // Cut after 16, padded with spaces.
        assert_eq!(
            &hardware_name("A very long program name"),
            b"A very long prog"
        );
        assert_eq!(&hardware_name(""), b"                ");
        assert_eq!(&hardware_name("~Pad!"), b"~Pad!           ");
        // Accents go, typographic punctuation becomes ASCII, one character for one.
        assert_eq!(&hardware_name("Crème Brûlée"), b"Creme Brulee    ");
        assert_eq!(&hardware_name("Łódź – “Bass”"), b"Lodz - \"Bass\"   ");
        // Anything else, and control characters, become spaces.
        assert_eq!(&hardware_name("Pad\t\u{7}🎹ü"), b"Pad   u         ");
        assert_eq!(&hardware_name("日本"), b"                ");
        assert!(
            hardware_name("\u{0}\u{7f}\u{80}\u{a0}é")
                .iter()
                .all(|c| (0x20..0x7F).contains(c))
        );
    }

    #[test]
    fn gate_modes_map_to_the_vca_gate() {
        assert!(matches!(gate(GateMode::Off), VcaGate::Off));
        assert!(matches!(gate(GateMode::ZeroCross), VcaGate::ZeroCross));
        assert!(matches!(gate(GateMode::XGate), VcaGate::XGate));
    }

    #[test]
    fn firmware_needs_both_files() {
        let d = scratch("both-files");
        assert!(!firmware_in(&d));
        std::fs::write(d.join(files::PIC_HEX), b"").unwrap();
        assert!(!firmware_in(&d));
        std::fs::write(d.join(files::DSP_SYX), b"").unwrap();
        assert!(firmware_in(&d));
        std::fs::remove_file(d.join(files::PIC_HEX)).unwrap();
        std::fs::create_dir(d.join(files::PIC_HEX)).unwrap();
        assert!(!firmware_in(&d), "a folder is not a file");
        assert!(!firmware_in(&d.join("missing")));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn the_configured_firmware_folder_comes_first() {
        let d = junk_firmware("configured");
        let s = Settings {
            firmware_dir: Some(d.clone()),
            ..Settings::default()
        };
        assert_eq!(firmware_dir(&s), Some(d.clone()));
        // A configured folder without the files is passed over for the standard places.
        let empty = scratch("configured-empty");
        let s = Settings {
            firmware_dir: Some(empty.clone()),
            ..Settings::default()
        };
        assert_ne!(firmware_dir(&s), Some(empty.clone()));
        assert_eq!(
            firmware_dir(&s),
            crate::settings::default_dirs().find(|d| firmware_in(d))
        );
        std::fs::remove_dir_all(d).unwrap();
        std::fs::remove_dir_all(empty).unwrap();
    }

    #[test]
    fn the_wrong_dsp_os_is_not_run() {
        let os = bluebox_os::locate::private_dir();
        if !os.join(files::DSP_SYX_34).is_file() {
            eprintln!("skipping: no OS files");
            return;
        }
        let d = scratch("wrong-os");
        std::fs::copy(os.join(files::PIC_HEX), d.join(files::PIC_HEX)).unwrap();
        std::fs::copy(os.join(files::DSP_SYX_34), d.join(files::DSP_SYX)).unwrap();
        let settings = Settings {
            firmware_dir: Some(d.clone()),
            ..Settings::default()
        };
        let sh = shared();
        let mut e = Engine::start(sh.clone(), settings, crate::table::init_program());
        wait_for("wrong OS", || sh.status() == Status::WrongOs);
        wait_for("silence", || e.audio.pop() == Ok([0.0; 2]));
        drop(e);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn firmware_that_does_not_load_fails_and_plays_silence() {
        let d = junk_firmware("fails");
        let settings = Settings {
            firmware_dir: Some(d.clone()),
            ..Settings::default()
        };
        let sh = shared();
        sh.consumed.store(999, Ordering::Relaxed);
        let mut e = Engine::start(sh.clone(), settings.clone(), crate::table::init_program());
        // Starting resets the host's sample count.
        assert!(sh.consumed.load(Ordering::Relaxed) < 999);
        wait_for("failed status", || sh.status() == Status::Failed);
        // The host is kept fed with silence, a latency's worth ahead.
        let mut got = 0u64;
        wait_for("silence", || {
            while let Ok(s) = e.audio.pop() {
                assert_eq!(s, [0.0; 2]);
                got += 1;
                sh.consumed.fetch_add(1, Ordering::Release);
            }
            got >= 3 * LATENCY
        });
        // MIDI is drained, not queued forever.
        for _ in 0..4096 {
            let _ = e.midi.push(MidiEvent {
                stamp: 0,
                data: [0x90, 60, 100],
                len: 3,
            });
        }
        wait_for("midi drained", || e.midi.slots() == 4096);
        // Controls are taken (and do nothing without a board).
        sh.send(Control::StartStop);
        sh.send(Control::Param(3, 7));
        sh.send(Control::Panic);
        wait_for("controls taken", || sh.controls.is_empty());
        assert!(!sh.seq_running.load(Ordering::Relaxed));
        // A restart boots again with the new settings.
        sh.set_status(Status::Idle);
        sh.send(Control::Restart(Box::new(settings)));
        wait_for("failed again", || sh.status() == Status::Failed);
        drop(e);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn daw_transport_starts_and_stops_firmware_sequencer() {
        let Some(mut b) = Machine::from_private(BoardParams {
            engine: BoardEngine::Fast,
            log_limit: 0,
            ..BoardParams::default()
        })
        .expect("parse firmware") else {
            return;
        };
        b.run_until(Time::from_ms(BOOT_MS));
        // Send Main MIDI Clock = 0 (internal) and Init program (Trigger = ALL so seq runs).
        let mut prog = crate::table::init_program();
        prog[54] = 0; // Trigger Select = ALL
        b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, MAIN_MIDI_CHANNEL, 0, 0, 0xF7]);
        b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, MAIN_MIDI_CLOCK, 0, 0, 0xF7]);
        let end = b.midi_send(&program_message(&prog));
        b.run_until(end + Time::from_ms(300.0));
        assert!(!b.panel().start_stop, "sequencer starts stopped");

        // Internal-clock mode: START_STOP SysEx starts and stops the sequencer LED.
        let end = b.midi_send(&START_STOP);
        b.run_until(end + Time::from_ms(80.0));
        assert!(b.panel().start_stop, "START_STOP starts sequencer");
        let end = b.midi_send(&START_STOP);
        b.run_until(end + Time::from_ms(80.0));
        assert!(!b.panel().start_stop, "START_STOP stops sequencer");

        // Host-clock mode (MAIN_MIDI_CLOCK = 2): 0xFA + 0xF8 starts, 0xFC stops.
        let end = b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, MAIN_MIDI_CLOCK, 2, 0, 0xF7]);
        b.run_until(end + Time::from_ms(80.0));
        let end = b.midi_send(&[0xFA, 0xF8]);
        b.run_until(end + Time::from_ms(80.0));
        assert!(b.panel().start_stop, "MIDI Start (0xFA) starts sequencer");
        let end = b.midi_send(&[0xFC]);
        b.run_until(end + Time::from_ms(80.0));
        assert!(!b.panel().start_stop, "MIDI Stop (0xFC) stops sequencer");

        // Manual SEQ START while DAW is stopped in host-clock mode (with free 0xF8 ticks).
        let end = b.midi_send(&START_STOP);
        b.run_until(end + Time::from_ms(40.0));
        let end = b.midi_send(&[0xF8, 0xF8]);
        b.run_until(end + Time::from_ms(80.0));
        assert!(
            b.panel().start_stop,
            "manual START_STOP works in host-clock mode"
        );
        let end = b.midi_send(&[0xFC]);
        b.run_until(end + Time::from_ms(80.0));
        assert!(
            !b.panel().start_stop,
            "DAW stop (0xFC) stops manual sequencer"
        );

        // SeqMode::Note pattern: 0xFA + Note On + 0xF8 starts, second 0xFA + Note On keeps
        // running (restarts at step 1), Note Off + 0xFC stops cleanly.
        let end = b.midi_send(&[0xFA, 0x90, 60, 100, 0xF8]);
        b.run_until(end + Time::from_ms(80.0));
        assert!(b.panel().start_stop, "Note-mode 0xFA + NoteOn starts seq");
        let end = b.midi_send(&[0xFA, 0x90, 64, 100, 0xF8]);
        b.run_until(end + Time::from_ms(80.0));
        assert!(
            b.panel().start_stop,
            "second Note-mode 0xFA + NoteOn keeps seq running"
        );
        let end = b.midi_send(&[0x80, 60, 0, 0x80, 64, 0, 0xFC]);
        b.run_until(end + Time::from_ms(80.0));
        assert!(!b.panel().start_stop, "NoteOff + 0xFC stops seq");
    }

    /// START/STOP is a toggle the firmware takes tens of ms to act on. Controls that
    /// arrive before it has must not decide from the stale panel: two quick restarts keep
    /// the sequencer running, and a stop right after a start stops it.
    #[test]
    fn quick_sequencer_controls_do_not_undo_each_other() {
        let Some(mut b) = Machine::from_private(BoardParams {
            engine: BoardEngine::Fast,
            log_limit: 0,
            ..BoardParams::default()
        })
        .expect("parse firmware") else {
            return;
        };
        b.run_until(Time::from_ms(BOOT_MS));
        let mut prog = crate::table::init_program();
        prog[54] = 0; // Trigger Select = ALL
        b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, MAIN_MIDI_CHANNEL, 0, 0, 0xF7]);
        b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, MAIN_MIDI_CLOCK, 0, 0, 0xF7]);
        let end = b.midi_send(&program_message(&prog));
        b.run_until(end + Time::from_ms(300.0));

        let sh = Arc::new(Shared::new());
        let (_tx, midi) = rtrb::RingBuffer::new(16);
        let (audio, _rx) = rtrb::RingBuffer::new(16);
        let mut w = Worker::new(sh.clone(), midi, audio);
        let t0 = b.now();
        let slot = VoiceSlot {
            board: b,
            t0,
            base: 0,
            sched: 0,
            out_sample_idx: 0,
            dc: [
                DcBlocker::new(DC_BLOCK_HZ, CODEC_RATE),
                DcBlocker::new(DC_BLOCK_HZ, CODEC_RATE),
            ],
            steal_env: StealEnvelope::default(),
            pending_midi: VecDeque::new(),
            pending_controls: VecDeque::new(),
            audio_scratch: Vec::new(),
            out_buf: VecDeque::new(),
            rms: 0.0,
            seq_intent: None,
        };
        let settings = Settings::default();
        w.pool = Some(VoicePool::new(vec![slot], 0.0, 0));
        let settle = |w: &mut Worker, ms: f64| {
            let b = &mut w.pool.as_mut().expect("pool").primary.board;
            let t = b.now() + Time::from_ms(ms);
            b.run_until(t);
        };
        let running = |w: &Worker| {
            w.pool
                .as_ref()
                .expect("pool")
                .primary
                .board
                .panel()
                .start_stop
        };

        // Two restarts 10 ms apart (an arpeggio in Note mode).
        w.apply(&Control::SeqRestart, &prog, &settings);
        settle(&mut w, 10.0);
        w.apply(&Control::SeqRestart, &prog, &settings);
        settle(&mut w, 300.0);
        assert!(
            running(&w),
            "the second restart must not stop the sequencer"
        );

        // A stop 10 ms after a start.
        w.apply(&Control::SeqSet(false), &prog, &settings);
        settle(&mut w, 300.0);
        assert!(!running(&w));
        w.apply(&Control::SeqRestart, &prog, &settings);
        settle(&mut w, 10.0);
        w.apply(&Control::SeqSet(false), &prog, &settings);
        settle(&mut w, 300.0);
        assert!(!running(&w), "a quick stop after a start must stop it");
        assert!(!sh.seq_running.load(Ordering::Relaxed));
    }

    /// A program at `tempo` whose sequencer opens the filter on every other eighth note.
    fn stepping_program(tempo: u8) -> [u8; 192] {
        let mut p = crate::table::init_program();
        p[54] = 0; // Trigger Select = ALL
        p[16] = 20;
        p[56] = 20; // SEQ 1 DEST = FILTER CUTOFF
        p[usize::from(TEMPO)] = tempo;
        p[67] = 2; // Clock Div = 8N
        for (i, v) in p[128..144].iter_mut().enumerate() {
            *v = if i % 2 == 0 { 100 } else { 0 };
        }
        p
    }

    /// A worker booted on [`stepping_program`] at 60 BPM, if the OS files are there.
    fn stepping_worker(host_sync: bool) -> Option<(Worker, Settings)> {
        let dir = bluebox_os::locate::private_dir();
        if !firmware_in(&dir) {
            return None;
        }
        let settings = Settings {
            firmware_dir: Some(dir),
            host_sync,
            ..Settings::default()
        };
        let (_tx, midi) = rtrb::RingBuffer::new(16);
        let (audio, _rx) = rtrb::RingBuffer::new(16);
        let mut w = Worker::new(Arc::new(Shared::new()), midi, audio);
        w.boot(
            &settings,
            &stepping_program(60),
            OversamplingMode::X2,
            PolyphonyMode::default(),
        );
        Some((w, settings))
    }

    /// The sequencer steps in three seconds after `start`, with `tick` sent 24 times per
    /// beat at 120 BPM; then `stop`.
    fn count_steps(w: &mut Worker, start: &[u8], tick: &[u8], stop: &[u8]) -> u32 {
        let b = &mut w.pool.as_mut().expect("pool").primary.board;
        b.midi_send(start);
        let (mut n, mut open) = (0, None);
        for i in 0..154 {
            b.midi_send(tick);
            b.run_until(b.now() + Time::from_ms(500.0 / 24.0));
            let now = b.cv_voltage(0, 4, b.now()) < 0.0;
            // The first ticks are the start's own delay.
            if i >= 10 {
                n += u32::from(open.is_some_and(|was| was != now));
                open = Some(now);
            }
        }
        b.midi_send(stop);
        b.run_until(b.now() + Time::from_ms(300.0));
        n
    }

    /// The sequencer on its own clock runs at the program's tempo, both for the program the
    /// engine starts with and for one loaded later.
    #[test]
    fn a_loaded_program_plays_at_its_own_tempo() {
        let Some((mut w, settings)) = stepping_worker(false) else {
            return;
        };
        let booted = count_steps(&mut w, &START_STOP, &[], &START_STOP);
        assert!(booted.abs_diff(6) <= 1, "60 BPM: {booted} steps, not 6");
        for (tempo, want) in [(200, 20), (60, 6)] {
            let p = stepping_program(tempo);
            w.apply(&Control::Load(Box::new(p)), &p, &settings);
            let n = count_steps(&mut w, &START_STOP, &[], &START_STOP);
            assert!(n.abs_diff(want) <= 1, "{tempo} BPM: {n} steps, not {want}");
        }
    }

    /// On the host's clock (here 120 BPM) the program's tempo changes nothing.
    #[test]
    fn the_hosts_clock_overrules_the_programs_tempo() {
        let Some((mut w, settings)) = stepping_worker(true) else {
            return;
        };
        for tempo in [60, 200] {
            let p = stepping_program(tempo);
            w.apply(&Control::Load(Box::new(p)), &p, &settings);
            let n = count_steps(&mut w, &[0xFA], &[0xF8], &[0xFC]);
            assert!(n.abs_diff(12) <= 1, "{tempo} BPM: {n} steps, not 12");
        }
    }

    #[test]
    fn firmware_sequencer_resets_to_step_one_on_start_and_combo_reset_ignores_clock_alone() {
        let Some(mut b) = Machine::from_private(BoardParams {
            engine: BoardEngine::Fast,
            log_limit: 0,
            ..BoardParams::default()
        })
        .expect("parse firmware") else {
            return;
        };
        b.run_until(Time::from_ms(BOOT_MS));
        b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, MAIN_MIDI_CHANNEL, 0, 0, 0xF7]);
        b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x09, MAIN_MIDI_CLOCK, 2, 0, 0xF7]);
        // Route Seq Track 1 -> Filter Cutoff (dest 20) with step 1 = 100, steps 2..16 = 0.
        let mut seq_prog = crate::table::init_program();
        seq_prog[54] = 0; // Trigger = ALL
        seq_prog[16] = 20; // Low LPF cutoff so step 1's +100 boost is obvious on CV
        seq_prog[56] = 20; // SEQ 1 DEST = FILTER CUTOFF
        seq_prog[67] = 6; // Clock Div = 16N (6 MIDI clocks per step)
        seq_prog[128] = 100;
        let end = b.midi_send(&program_message(&seq_prog));
        b.run_until(end + Time::from_ms(300.0));
        let cutoff_cv = |b: &Machine| b.cv_voltage(0, 4, b.now());

        // 0xFA + NoteOn + 0xF8 -> step 1 (high cutoff => negative CV).
        let end = b.midi_send(&[0xFA, 0x90, 60, 100, 0xF8]);
        b.run_until(end + Time::from_ms(40.0));
        let step1 = cutoff_cv(&b);
        // Advance 6 clocks -> step 2 (val=0 => positive CV).
        for _ in 0..6 {
            let end = b.midi_send(&[0xF8]);
            b.run_until(end + Time::from_ms(20.0));
        }
        let step2 = cutoff_cv(&b);
        // Second 0xFA + NoteOn + 0xF8 while running -> resets to step 1.
        let end = b.midi_send(&[0xFA, 0x90, 64, 100, 0xF8]);
        b.run_until(end + Time::from_ms(40.0));
        let restart = cutoff_cv(&b);
        let end = b.midi_send(&[0x80, 60, 0, 0x80, 64, 0, 0xFC]);
        b.run_until(end + Time::from_ms(60.0));
        assert!(step1 < 0.0 && step2 > 1.0, "step1={step1} step2={step2}");
        assert!(restart < 0.0, "second 0xFA resets to step 1: {restart}");

        // Even on COMBO RESET (Trigger = 5), 0xF8 + NoteOn without 0xFA stays stopped.
        seq_prog[54] = 5;
        let end = b.midi_send(&program_message(&seq_prog));
        b.run_until(end + Time::from_ms(120.0));
        let end = b.midi_send(&[0x90, 60, 100]);
        b.run_until(end + Time::from_ms(20.0));
        for _ in 0..2 {
            let end = b.midi_send(&[0xF8]);
            b.run_until(end + Time::from_ms(20.0));
        }
        let combo1 = cutoff_cv(&b);
        for _ in 0..6 {
            let end = b.midi_send(&[0xF8]);
            b.run_until(end + Time::from_ms(20.0));
        }
        let combo2 = cutoff_cv(&b);
        assert!(
            !b.panel().start_stop && (combo1 - combo2).abs() < 0.05,
            "COMBO RESET stays stopped without 0xFA: {combo1} vs {combo2}"
        );

        // Loop boundary: back-to-back NoteOff + 0xFC + 0xFA + NoteOn + 0xF8 keeps
        // the sequencer running and restarts step 1 cleanly.
        seq_prog[54] = 0;
        let end = b.midi_send(&program_message(&seq_prog));
        b.run_until(end + Time::from_ms(120.0));
        let end = b.midi_send(&[0xFA, 0x90, 60, 100, 0xF8]);
        b.run_until(end + Time::from_ms(40.0));
        for _ in 0..6 {
            let end = b.midi_send(&[0xF8]);
            b.run_until(end + Time::from_ms(20.0));
        }
        assert!(cutoff_cv(&b) > 1.0, "at step 2 before loop wrap");
        let end = b.midi_send(&[0x80, 60, 0, 0xFC, 0xFA, 0x90, 60, 100, 0xF8]);
        b.run_until(end + Time::from_ms(40.0));
        assert!(
            b.panel().start_stop && cutoff_cv(&b) < 0.0,
            "loop wrap restarts step 1 cleanly: running={} cv={}",
            b.panel().start_stop,
            cutoff_cv(&b)
        );
    }

    #[test]
    fn no_firmware_anywhere_reports_it() {
        if std::env::var_os(bluebox_os::locate::ENV).is_some() {
            eprintln!("skipping: {} is set", bluebox_os::locate::ENV);
            return;
        }
        let empty = scratch("nowhere");
        let sh = shared();
        let e = Engine::start(
            sh.clone(),
            Settings {
                firmware_dir: Some(empty.clone()),
                ..Settings::default()
            },
            crate::table::init_program(),
        );
        wait_for("no firmware", || sh.status() == Status::NoFirmware);
        drop(e);
        std::fs::remove_dir_all(empty).unwrap();
    }

    #[test]
    fn cached_pan_matches_pan_stereo_across_range() {
        let sample = [0.35_f32, -0.72_f32];
        for step in -20_i16..=20 {
            let pan = f32::from(step) / 20.0;
            let expected = crate::poly::pan_stereo(sample, pan);
            let got = CachedPan::from_pan(pan).apply(sample);
            assert!(
                (got[0] - expected[0]).abs() < 1e-6 && (got[1] - expected[1]).abs() < 1e-6,
                "pan={pan}: got={got:?} expected={expected:?}"
            );
        }
    }

    #[test]
    fn scheduled_controls_order_by_stamp_and_send_quiet_enqueues() {
        let sh = shared();
        sh.send_quiet(Control::ParamAt(16, 42, 2000));
        sh.send_quiet(Control::FilterTypeAt(FilterType::CemBandPass, 1800));
        assert!(matches!(
            sh.controls.pop(),
            Some(Control::ParamAt(16, 42, 2000))
        ));
        assert!(matches!(
            sh.controls.pop(),
            Some(Control::FilterTypeAt(FilterType::CemBandPass, 1800))
        ));

        let mut q = VecDeque::new();
        insert_sorted_control(
            &mut q,
            ScheduledControl {
                stamp: 300,
                kind: ScheduledControlKind::Param(16, 10),
            },
        );
        insert_sorted_control(
            &mut q,
            ScheduledControl {
                stamp: 100,
                kind: ScheduledControlKind::FilterType(FilterType::Ladder),
            },
        );
        insert_sorted_control(
            &mut q,
            ScheduledControl {
                stamp: 200,
                kind: ScheduledControlKind::Param(16, 20),
            },
        );
        insert_sorted_control(
            &mut q,
            ScheduledControl {
                stamp: 200,
                kind: ScheduledControlKind::Param(17, 30),
            },
        );
        let stamps: Vec<u64> = q.iter().map(|c| c.stamp).collect();
        assert_eq!(stamps, [100, 200, 200, 300]);
        assert_eq!(q[1].kind, ScheduledControlKind::Param(16, 20));
        assert_eq!(q[2].kind, ScheduledControlKind::Param(17, 30));
    }

    fn make_dummy_slot(fw: &pic18::FirmwareImage) -> VoiceSlot {
        let b = Machine::new(
            fw,
            &[],
            BoardParams {
                engine: BoardEngine::Fast,
                inline_pipeline: true,
                dac1_passthrough: true,
                log_limit: 0,
                ..BoardParams::default()
            },
        );
        let t0 = b.now();
        VoiceSlot {
            board: b,
            t0,
            base: 0,
            sched: 0,
            out_sample_idx: 0,
            dc: [
                DcBlocker::new(DC_BLOCK_HZ, CODEC_RATE),
                DcBlocker::new(DC_BLOCK_HZ, CODEC_RATE),
            ],
            steal_env: StealEnvelope::default(),
            pending_midi: VecDeque::new(),
            pending_controls: VecDeque::new(),
            audio_scratch: Vec::new(),
            out_buf: VecDeque::new(),
            rms: 0.0,
            seq_intent: None,
        }
    }

    #[test]
    fn poly_voice_sleeps_tracks_dirty_state_and_rebases_on_note_on_wake() {
        let fw = pic18::FirmwareImage::from_hex(":00000001FF\n").expect("empty hex");
        let mut pool = VoicePool::new(vec![make_dummy_slot(&fw), make_dummy_slot(&fw)], 0.5, 0);
        let mut router = PolyRouter::new(2);
        let (mut audio_tx, mut audio_rx) = rtrb::RingBuffer::new(1024);
        let mut rms_scratch = Vec::with_capacity(2);
        let mut program = crate::table::init_program();

        // Drive router past SLEEP_QUIET_CHUNKS of silence -> both voices enter sleep.
        for _ in 0..crate::poly::SLEEP_QUIET_CHUNKS {
            router.update_rms(&[0.0, 0.0]);
        }
        pool.try_sleep_voices(&router, false);
        assert!(pool.is_sleeping(0));
        assert!(pool.is_sleeping(1));

        // While sleeping, stepping emits silence without advancing board time.
        let t0_before = pool.primary.board.now();
        let t1_before = lock_slot(&pool.helpers[0].shared.slot).board.now();
        pool.step_all(10_000, false);
        assert_eq!(pool.primary.board.now(), t0_before);
        assert_eq!(
            lock_slot(&pool.helpers[0].shared.slot).board.now(),
            t1_before
        );
        pool.drain_mixed(&mut audio_tx, &mut rms_scratch, 0.5, false);
        assert_eq!(rms_scratch, [0.0, 0.0]);
        let mut drained = 0usize;
        while let Ok(s) = audio_rx.pop() {
            assert_eq!(s, [0.0, 0.0]);
            drained += 1;
        }
        assert!(drained > 0);

        // Knob turns & filter type changes mark dirty without waking sleeping voices.
        program[16] = 77;
        let sync_dirty = WakeSync {
            program: &program,
            filter_type: FilterType::CemHighPass,
            gate_mode: GateMode::ZeroCross,
            host_sync: true,
            seq_mode: SeqMode::Note,
        };
        let _ = pool.apply_control(&Control::Param(16, 77), 10_000, &sync_dirty);
        let _ = pool.apply_control(
            &Control::FilterType(FilterType::CemHighPass),
            10_000,
            &sync_dirty,
        );
        assert!(pool.is_sleeping(0) && pool.is_sleeping(1));
        assert!(pool.dirty_params[0][16] && pool.dirty_filter[0]);
        assert!(pool.dirty_params[1][16] && pool.dirty_filter[1]);

        // MIDI clock (0xF8) does NOT wake sleeping voices.
        let mut events = Vec::new();
        router.route(
            MidiEvent {
                stamp: 10_000,
                data: [0xF8, 0, 0],
                len: 1,
            },
            &mut events,
        );
        pool.enqueue_routed(&events, 10_000, &sync_dirty);
        assert!(pool.is_sleeping(0) && pool.is_sleeping(1));

        // Note On wakes ONLY the allocated voice (voice 0), syncs dirty state, and rebases.
        events.clear();
        router.route(
            MidiEvent {
                stamp: 10_020,
                data: [0x90, 60, 100],
                len: 3,
            },
            &mut events,
        );
        pool.enqueue_routed(&events, 10_000, &sync_dirty);
        assert!(!pool.is_sleeping(0) && pool.is_sleeping(1));
        assert!(!pool.dirty_params[0][16] && !pool.dirty_filter[0]);
        assert!(pool.dirty_params[1][16]);
        assert_eq!((pool.primary.base, pool.primary.sched), (10_000, 10_000));
        // Dirty SysEx was flushed and digested before rebasing so the Note-On lands with
        // zero 31,250-baud MIDI serialization delay.
        let t0_after_wake = pool.primary.t0;
        assert!(
            t0_after_wake > t0_before,
            "dirty param SysEx should advance sleeping board before rebase"
        );
        assert_eq!(pool.primary.board.now(), t0_after_wake);

        pool.step_all(10_128, false);
        let elapsed_secs = (pool.primary.board.now() - t0_after_wake).as_secs();
        let want_secs = 128.0 / CODEC_RATE;
        assert!(
            (elapsed_secs - want_secs).abs() < 1e-5,
            "woken voice must advance by 128 samples ({want_secs:.6} s), got {elapsed_secs:.6} s"
        );
        assert_eq!(
            lock_slot(&pool.helpers[0].shared.slot).board.now(),
            t1_before
        );
    }
}
