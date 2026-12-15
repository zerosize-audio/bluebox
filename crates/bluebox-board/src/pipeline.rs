//! The codec's converters and the analog voice board on worker threads (fast engine).
//!
//! While the codec runs packed-AUX frames, the digital side only needs the serial
//! words: the DAC path, the ADC path and the analog voices are sample-level models
//! that can run beside it. The digital side hands them a block of frames at a time:
//!
//! * the **DAC worker** turns each frame's TDM words into the codec's output samples
//!   (main outputs for the audio stream, DAC2 for the voices);
//! * the **voice worker** (when the voice board is connected) runs the
//!   [`VoiceLink`](crate::voices::VoiceLink) on the codec's sample grid with the CV,
//!   timer, range and pole-switch events of the block and the DAC2 samples;
//! * the **ADC worker** converts each frame's analog input samples (the analog source,
//!   with ADC1 from the voices) into ADC words and evaluates the source's comparator.
//!
//! # Determinism
//!
//! Every worker sees the same inputs in the same order whatever the threads' timing,
//! so the results never depend on it. Two rules make the hand-off possible:
//!
//! * ADC frame *h* may be converted once the digital side has started frame
//!   *h* − [`ADC_LEAD`]; ADC-side register changes (gain, filter, power) therefore
//!   take effect [`ADC_LEAD`] frames late.
//! * With the voices connected, the voice return (ADC1 and the comparator into TMR2)
//!   reaches the digital side [`VOICE_DELAY`] frames late, so the voices of one block
//!   compute while the digital side runs the next ones.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use ad1836::{Ad1836, Registers};

/// Cache-line-padded lock-free SPSC ring channel that spins briefly before parking,
/// eliminating ~10–30 µs OS kernel semaphore wakeups on every 16-frame pipeline hop.
mod spsc {
    use super::{
        Arc, AtomicBool, AtomicUsize, Duration, Instant, MaybeUninit, Mutex, Ordering, Thread,
        UnsafeCell,
    };

    const SPIN_LIMIT: Duration = Duration::from_micros(45);

    #[repr(align(128))]
    struct CachePadded<T>(T);

    struct Inner<T> {
        buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
        mask: usize,
        head: CachePadded<AtomicUsize>,
        tail: CachePadded<AtomicUsize>,
        closed: AtomicBool,
        rx_parked: AtomicBool,
        tx_parked: AtomicBool,
        rx_waiter: Mutex<Option<Thread>>,
        tx_waiter: Mutex<Option<Thread>>,
    }

    // SAFETY: Single producer writes only slots in `[tail, head + cap)` and owns `tail`;
    // single consumer reads only slots in `[head, tail)` and owns `head`; `T: Send`.
    unsafe impl<T: Send> Sync for Inner<T> {}
    unsafe impl<T: Send> Send for Inner<T> {}

    impl<T> Drop for Inner<T> {
        fn drop(&mut self) {
            let mut h = *self.head.0.get_mut();
            let t = *self.tail.0.get_mut();
            while h != t {
                // SAFETY: Every slot in `[head, tail)` holds an initialized `T`.
                unsafe {
                    (*self.buf[h & self.mask].get()).assume_init_drop();
                }
                h = h.wrapping_add(1);
            }
        }
    }

    pub struct SpscTx<T>(Arc<Inner<T>>);
    pub struct SpscRx<T>(Arc<Inner<T>>);

    pub fn channel<T>(cap: usize) -> (SpscTx<T>, SpscRx<T>) {
        let cap = cap.max(2).next_power_of_two();
        let buf = (0..cap)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let inner = Arc::new(Inner {
            buf,
            mask: cap - 1,
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            closed: AtomicBool::new(false),
            rx_parked: AtomicBool::new(false),
            tx_parked: AtomicBool::new(false),
            rx_waiter: Mutex::new(None),
            tx_waiter: Mutex::new(None),
        });
        (SpscTx(Arc::clone(&inner)), SpscRx(inner))
    }

    #[inline]
    fn spin_until(ready: impl Fn() -> bool) -> bool {
        if ready() {
            return true;
        }
        for _ in 0..128 {
            if ready() {
                return true;
            }
            std::hint::spin_loop();
        }
        let start = Instant::now();
        loop {
            for _ in 0..256 {
                if ready() {
                    return true;
                }
                std::hint::spin_loop();
            }
            if start.elapsed() > SPIN_LIMIT {
                return ready();
            }
        }
    }

    impl<T> SpscTx<T> {
        pub fn send(&self, val: T) -> Result<(), T> {
            let s = &*self.0;
            let cap = s.mask + 1;
            let t = s.tail.0.load(Ordering::Relaxed);
            loop {
                if s.closed.load(Ordering::Acquire) {
                    return Err(val);
                }
                let h = s.head.0.load(Ordering::Acquire);
                if t.wrapping_sub(h) < cap {
                    break;
                }
                if spin_until(|| {
                    t.wrapping_sub(s.head.0.load(Ordering::Acquire)) < cap
                        || s.closed.load(Ordering::Acquire)
                }) {
                    continue;
                }
                *s.tx_waiter.lock().expect("spsc tx waiter") = Some(std::thread::current());
                s.tx_parked.store(true, Ordering::SeqCst);
                while t.wrapping_sub(s.head.0.load(Ordering::SeqCst)) >= cap
                    && !s.closed.load(Ordering::SeqCst)
                {
                    std::thread::park();
                }
                s.tx_parked.store(false, Ordering::Release);
                *s.tx_waiter.lock().expect("spsc tx waiter") = None;
            }
            // SAFETY: Single producer owns slot `t & mask`, which is currently vacant.
            unsafe {
                (*s.buf[t & s.mask].get()).write(val);
            }
            s.tail.0.store(t.wrapping_add(1), Ordering::SeqCst);
            if s.rx_parked.load(Ordering::SeqCst)
                && let Some(th) = s.rx_waiter.lock().expect("spsc rx waiter").as_ref()
            {
                th.unpark();
            }
            Ok(())
        }
    }

    impl<T> Drop for SpscTx<T> {
        fn drop(&mut self) {
            let s = &*self.0;
            s.closed.store(true, Ordering::SeqCst);
            if let Some(th) = s.rx_waiter.lock().expect("spsc rx waiter").as_ref() {
                th.unpark();
            }
        }
    }

    impl<T> SpscRx<T> {
        pub fn recv(&self) -> Result<T, ()> {
            let s = &*self.0;
            let h = s.head.0.load(Ordering::Relaxed);
            loop {
                if h != s.tail.0.load(Ordering::Acquire) {
                    break;
                }
                if s.closed.load(Ordering::Acquire) {
                    if h != s.tail.0.load(Ordering::Acquire) {
                        break;
                    }
                    return Err(());
                }
                if spin_until(|| {
                    h != s.tail.0.load(Ordering::Acquire) || s.closed.load(Ordering::Acquire)
                }) {
                    continue;
                }
                *s.rx_waiter.lock().expect("spsc rx waiter") = Some(std::thread::current());
                s.rx_parked.store(true, Ordering::SeqCst);
                while h == s.tail.0.load(Ordering::SeqCst) && !s.closed.load(Ordering::SeqCst) {
                    std::thread::park();
                }
                s.rx_parked.store(false, Ordering::Release);
                *s.rx_waiter.lock().expect("spsc rx waiter") = None;
            }
            // SAFETY: Producer published slot `h & mask` before advancing `tail`.
            let val = unsafe { (*s.buf[h & s.mask].get()).assume_init_read() };
            s.head.0.store(h.wrapping_add(1), Ordering::SeqCst);
            if s.tx_parked.load(Ordering::SeqCst)
                && let Some(th) = s.tx_waiter.lock().expect("spsc tx waiter").as_ref()
            {
                th.unpark();
            }
            Ok(val)
        }
    }

    impl<T> Drop for SpscRx<T> {
        fn drop(&mut self) {
            let s = &*self.0;
            s.closed.store(true, Ordering::SeqCst);
            if let Some(th) = s.tx_waiter.lock().expect("spsc tx waiter").as_ref() {
                th.unpark();
            }
        }
    }
}

use spsc::{SpscRx, SpscTx};

use crate::analog::{AnalogSource, Comparator};
use crate::cv::CvEvent;
use crate::time::{ClockDomain, Time};
use crate::voices::VoiceLink;

/// Frames per block handed to the workers.
pub const BLOCK: u64 = 16;
/// [`BLOCK`] as a length.
#[allow(clippy::cast_possible_truncation)]
const BLOCK_FRAMES: usize = BLOCK as usize;
/// Frames the ADC worker may run ahead of the digital side.
pub const ADC_LEAD: u64 = 2 * BLOCK;
/// Frames by which the voice return is delayed with the voices connected.
pub const VOICE_DELAY: u64 = 3 * BLOCK;
/// Frames by which the voice worker trails the DAC worker. The analog samples of frame
/// *h* run up to the start of frame *h* + 1, while the digital side starts frame *h*
/// (and may send it) as soon as it reaches that frame's start: the DSP's timer and flag
/// edges up to the end of a frame are only known once it has run past it.
pub const VOICE_LAG: u64 = 2;
/// Frames past the time asked for up to which [`Pipeline::comparator_until`] reports
/// the voice return complete. The voice return's delay would allow up to
/// [`VOICE_DELAY`] less a block and [`VOICE_LAG`] (a block the voice worker may not
/// have been sent yet), but the digital side then needs each voice block one frame
/// after sending it and waits for it in step; a block less leaves the voice worker a
/// whole block of digital-side time for each block. (The results do not depend on it.)
pub const VOICE_LEAD: u64 = VOICE_DELAY - 2 * BLOCK - VOICE_LAG - 1;
/// MCLK half periods per frame.
pub const FRAME_EDGES: u64 = 512;
/// MCLK half periods per analog sample instant (8× oversampling).
pub const INSTANT_EDGES: u64 = 64;
/// Analog samples per frame.
pub const PER_FRAME: usize = (FRAME_EDGES / INSTANT_EDGES) as usize;

/// The codec's frame grid: MCLK half period `i` (0 = the first) starts at
/// `origin + half.time_of(i)`; frame `h` starts at half period `e0 + 512·h`.
#[derive(Debug, Clone, Copy)]
pub struct FrameClock {
    /// Time of half period 0.
    pub origin: Time,
    /// MCLK half periods.
    pub half: ClockDomain,
    /// Half-period index of the start of frame 0.
    pub e0: u64,
}

impl FrameClock {
    /// The time of MCLK half period `i`.
    #[must_use]
    pub fn edge_time(&self, i: u64) -> Time {
        self.origin + self.half.time_of(i)
    }

    /// The half-period index of the start of frame `h`.
    #[must_use]
    pub const fn frame_edge(&self, h: u64) -> u64 {
        self.e0 + FRAME_EDGES * h
    }

    /// The start of frame `h`.
    #[must_use]
    pub fn frame_time(&self, h: u64) -> Time {
        self.edge_time(self.frame_edge(h))
    }

    /// The analog sample instants converted by the ADC at the start of frame `h`
    /// (`h` ≥ 1): the half periods `i` in `[start(h − 1), start(h))` that complete an
    /// instant (`(i + 1)` a multiple of [`INSTANT_EDGES`]), as times.
    pub fn instants(&self, h: u64) -> impl Iterator<Item = Time> + '_ {
        self.instants_for(h, PER_FRAME)
    }

    /// The analog sample instants converted by the ADC at the start of frame `h`
    /// (`h` ≥ 1) for `per_frame` (2, 4 or 8) oversampled samples per frame.
    pub fn instants_for(&self, h: u64, per_frame: usize) -> impl Iterator<Item = Time> + '_ {
        let step = FRAME_EDGES / per_frame as u64;
        let lo = self.frame_edge(h - 1);
        let first = (lo + 1).next_multiple_of(step) - 1;
        (0..per_frame as u64).map(move |k| self.edge_time(first + k * step))
    }
}

/// One frame for the DAC worker.
#[derive(Debug, Clone, Copy)]
struct DacFrame {
    words: [i32; 6],
    regs: Option<Registers>,
}

const EMPTY_DAC_FRAME: DacFrame = DacFrame {
    words: [0; 6],
    regs: None,
};

/// Inline batch of frames handed to the DAC worker (avoids per-block heap allocation).
struct DacBatch {
    frames: [DacFrame; MAX_DAC_BATCH],
    len: usize,
}

impl DacBatch {
    const fn new() -> Self {
        Self {
            frames: [EMPTY_DAC_FRAME; MAX_DAC_BATCH],
            len: 0,
        }
    }
}

/// Promotes the current thread to high-priority interactive `QoS` on macOS so Apple
/// Silicon schedules real-time audio/emulation workers on performance cores rather than
/// demoting them to efficiency cores. No-op on other platforms.
#[cfg(target_os = "macos")]
pub fn promote_thread() {
    // QOS_CLASS_USER_INTERACTIVE (0x21) from <sys/qos.h>.
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // SAFETY: `pthread_set_qos_class_self_np` only adjusts the calling thread's QoS
    // class and returns an error code if rejected.
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

/// Promotes the current thread for real-time audio/emulation work (no-op on this OS).
#[cfg(not(target_os = "macos"))]
pub fn promote_thread() {}

/// Maximum frames per batch sent to the DAC worker (`ADC_LEAD` when no voices are attached).
#[allow(clippy::cast_possible_truncation)]
const MAX_DAC_BATCH: usize = ADC_LEAD as usize;

/// Output of the DAC worker for a block: all frames' output samples packed into one flat
/// buffer with per-frame sample counts.
struct DacDone {
    samples: Vec<[f64; 6]>,
    counts: [u16; MAX_DAC_BATCH],
    frames: usize,
}

/// DAC2 samples forwarded from the DAC worker to the voice worker for a block, packed
/// into a single flat buffer.
struct Dac2Block {
    samples: Vec<[f64; 2]>,
    counts: [u16; MAX_DAC_BATCH],
    frames: usize,
}

/// An event for the voice board.
#[derive(Debug, Clone, Copy)]
pub enum VoiceEvent {
    /// A hold-capacitor segment.
    Cv(CvEvent),
    /// Timer pin `k` level change.
    Timer(u8, Time, bool),
    /// Range-switch drive of a side.
    Range(usize, Time, bool),
    /// Pole-switch drive.
    FourPole(Time, bool),
    /// The thru-zero FM record of the next frame started.
    Tz(crate::tzfm::TzFrame),
    /// An x-gate VCA onset ([`crate::xgate`]).
    Onset(Time),
}

/// A block for the voice worker: frames `[first, first + n)`.
struct VoiceBlock {
    first: u64,
    n: u64,
    events: Vec<VoiceEvent>,
}

/// A commitment to the ADC worker.
enum AdcJob {
    /// Frames below `upto` may be converted; frames from `from` on use `regs`.
    Commit {
        upto: u64,
        regs: Option<(u64, Registers)>,
    },
    /// A new analog source from frame `from` on.
    Source(u64, Box<dyn AnalogSource + Send>),
}

/// Per-block analog outputs sent from the voice worker to the ADC worker.
struct VoiceSamples {
    adc1: Vec<[f64; 2]>,
    /// One averaged `[osc 1, osc 2]` sample (±32767) per codec frame in the block.
    osc_a: Vec<[i16; 2]>,
}

/// Output of the ADC worker for a run of frames (up to [`BLOCK_FRAMES`]).
struct AdcDone {
    first: u64,
    len: usize,
    /// Per frame: the words and the peak detectors' magnitudes over the frame.
    words: [([i32; 4], [f64; 4]); BLOCK_FRAMES],
    /// Per frame: averaged `[osc 1, osc 2]` samples (±32767) for analog mod sources.
    osc_a: [[i16; 2]; BLOCK_FRAMES],
    /// Comparator edges of the source (`time`, level), with the time up to which the
    /// source has been evaluated.
    comparator: Vec<(Time, bool)>,
    covered: Time,
}

/// What the ADC worker hands back: its codec, the analog source and the source
/// comparator.
type AdcState = (Ad1836, Box<dyn AnalogSource + Send>, Comparator);

/// Output samples of the frames: `(frame, the frame's eight samples of the six
/// DAC channels)`.
pub type FrameOutput = Vec<(u64, Vec<[f64; 6]>)>;

/// What the workers hand back when the pipeline ends.
pub struct Finished {
    /// The codec instance that ran the DAC path.
    pub dac: Ad1836,
    /// The codec instance that ran the ADC path.
    pub adc: Ad1836,
    /// The analog source.
    pub source: Box<dyn AnalogSource + Send>,
    /// The source comparator.
    pub comparator: Comparator,
    /// The voice board, if it was connected.
    pub voices: Option<Box<VoiceLink>>,
}

/// The worker threads and the digital side's end of their queues.
pub struct Pipeline {
    clock: FrameClock,
    dac_tx: Option<SpscTx<DacBatch>>,
    dac_rx: Receiver<DacDone>,
    dac_handle: Option<JoinHandle<Ad1836>>,
    dac_batch: DacBatch,
    /// Frames sent to / received from the DAC worker.
    dac_sent: u64,
    dac_recv: u64,
    adc_tx: Option<SpscTx<AdcJob>>,
    adc_rx: SpscRx<AdcDone>,
    adc_handle: Option<JoinHandle<AdcState>>,
    adc_words: VecDeque<([i32; 4], [f64; 4])>,
    adc_osc: VecDeque<[i16; 2]>,
    last_osc: [i16; 2],
    adc_base: u64,
    adc_committed: u64,
    adc_regs: Option<(u64, Registers)>,
    source_comparator: VecDeque<(Time, bool)>,
    source_covered: Time,
    voice: Option<VoiceSide>,
    /// Main-output blocks received and not yet taken, with the first frame index of each.
    out: VecDeque<(u64, DacDone)>,
}

/// The digital side's end of the voice worker.
struct VoiceSide {
    tx: Option<SpscTx<VoiceBlock>>,
    rx_cmp: Receiver<(u64, Vec<(Time, bool)>)>,
    handle: Option<JoinHandle<()>>,
    link: Arc<Mutex<Box<VoiceLink>>>,
    events: Vec<VoiceEvent>,
    /// Frames sent to the worker.
    sent: u64,
    /// Comparator edges received (delayed) and the blocks received.
    comparator: VecDeque<(Time, bool)>,
    recv: u64,
    delay: Time,
}

impl std::fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pipeline")
            .field("dac_sent", &self.dac_sent)
            .field("adc_committed", &self.adc_committed)
            .field("voices", &self.voice.is_some())
            .finish_non_exhaustive()
    }
}

/// Queue depth (blocks) between the threads.
const DEPTH: usize = 16;

impl Pipeline {
    /// Starts the workers. `codec` is the codec as it stands at the start of frame 0
    /// (its converter state is copied to the workers); `source` supplies the analog
    /// inputs and `comparator` is the source comparator's state; with `voices` the
    /// voice board takes ADC1 and the comparator.
    ///
    /// # Panics
    /// If a worker thread cannot be spawned.
    #[must_use]
    pub fn start(
        clock: FrameClock,
        codec: &Ad1836,
        source: Box<dyn AnalogSource + Send>,
        comparator: Comparator,
        voices: Option<Box<VoiceLink>>,
    ) -> Self {
        // DAC worker.
        let (dac_tx, dac_jobs) = spsc::channel::<DacBatch>(DEPTH);
        let (dac_out, dac_rx) = channel::<DacDone>();
        let (dac2_tx, dac2_rx) = if voices.is_some() {
            let (a, b) = spsc::channel::<Dac2Block>(DEPTH * 2);
            (Some(a), Some(b))
        } else {
            (None, None)
        };
        let per_frame = codec.config().oversampling.factor();
        let mut dac = codec.clone();
        let dac_handle = std::thread::Builder::new()
            .name("codec-dac".into())
            .spawn(move || {
                promote_thread();
                while let Ok(block) = dac_jobs.recv() {
                    let frames = block.len;
                    debug_assert!(frames <= MAX_DAC_BATCH);
                    let mut samples = Vec::with_capacity(frames * per_frame);
                    let mut counts = [0u16; MAX_DAC_BATCH];
                    for (idx, &f) in block.frames[..frames].iter().enumerate() {
                        if let Some(r) = f.regs {
                            dac.set_registers(&r);
                        }
                        dac.dac_frame(f.words);
                        let before = samples.len();
                        samples.extend(dac.dac_out());
                        #[allow(clippy::cast_possible_truncation)]
                        let n = (samples.len() - before) as u16;
                        counts[idx] = n;
                    }
                    if let Some(tx) = &dac2_tx {
                        let mut d2 = Vec::with_capacity(samples.len());
                        d2.extend(samples.iter().map(|s| [s[2], s[3]]));
                        if tx
                            .send(Dac2Block {
                                samples: d2,
                                counts,
                                frames,
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                    if dac_out
                        .send(DacDone {
                            samples,
                            counts,
                            frames,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                dac
            })
            .expect("spawning the DAC worker");

        // Voice worker.
        let (voice, voice_adc1) = match voices {
            Some(link) => {
                let (s, a) = VoiceSide::start(clock, per_frame, link, dac2_rx.expect("DAC2 queue"));
                (Some(s), Some(a))
            }
            None => (None, None),
        };

        // ADC worker.
        let (adc_tx, adc_jobs) = spsc::channel::<AdcJob>(64);
        let (adc_out, adc_rx) = spsc::channel::<AdcDone>(64);
        let mut adc = codec.clone();
        // The detectors' state so far stays with the caller's instance.
        adc.take_peaks();
        let adc_handle = std::thread::Builder::new()
            .name("codec-adc".into())
            .spawn(move || {
                promote_thread();
                adc_worker(
                    clock, adc, source, comparator, &adc_jobs, &adc_out, voice_adc1,
                )
            })
            .expect("spawning the ADC worker");

        Self {
            clock,
            dac_tx: Some(dac_tx),
            dac_rx,
            dac_handle: Some(dac_handle),
            dac_batch: DacBatch::new(),
            dac_sent: 0,
            dac_recv: 0,
            adc_tx: Some(adc_tx),
            adc_rx,
            adc_handle: Some(adc_handle),
            adc_words: VecDeque::new(),
            adc_osc: VecDeque::new(),
            last_osc: [0; 2],
            adc_base: 0,
            adc_committed: 0,
            adc_regs: None,
            source_comparator: VecDeque::new(),
            source_covered: Time::ZERO,
            voice,
            out: VecDeque::new(),
        }
    }

    /// The frame grid.
    #[must_use]
    pub const fn clock(&self) -> &FrameClock {
        &self.clock
    }

    /// Whether the voice board runs in the pipeline.
    #[must_use]
    pub const fn has_voices(&self) -> bool {
        self.voice.is_some()
    }

    /// Frame `h` starts: its DAC words, and the register file if it changed since the
    /// last frame. Frames must come in order from 0.
    pub fn frame(&mut self, h: u64, words: [i32; 6], regs: Option<Registers>) {
        debug_assert_eq!(h, self.dac_sent + self.dac_batch.len as u64);
        let idx = self.dac_batch.len;
        self.dac_batch.frames[idx] = DacFrame { words, regs };
        self.dac_batch.len = idx + 1;
        if let Some(r) = regs {
            // ASSUMPTION: ADC-side register changes apply ADC_LEAD frames late (see
            // the module documentation).
            self.adc_regs = Some((self.adc_committed.max(h + 1), r));
        }
        // The ADC worker may run ahead to frame h + ADC_LEAD.
        let upto = h + 1 + ADC_LEAD;
        if upto >= self.adc_committed + BLOCK || self.adc_regs.is_some() {
            self.commit_adc(upto);
        }
        let dac_stride = if self.voice.is_some() {
            BLOCK
        } else {
            ADC_LEAD
        };
        if self.dac_batch.len as u64 >= dac_stride {
            self.send_dac();
        }
    }

    fn commit_adc(&mut self, upto: u64) {
        self.adc_committed = upto;
        let regs = self.adc_regs.take();
        if let Some(tx) = &self.adc_tx {
            let _ = tx.send(AdcJob::Commit { upto, regs });
        }
    }

    fn send_dac(&mut self) {
        if self.dac_batch.len == 0 {
            return;
        }
        let block = std::mem::replace(&mut self.dac_batch, DacBatch::new());
        let n = block.len as u64;
        if let Some(tx) = &self.dac_tx {
            let _ = tx.send(block);
        }
        self.dac_sent += n;
        if let Some(v) = &mut self.voice {
            v.send(self.dac_sent.saturating_sub(VOICE_LAG));
        }
    }

    /// Replaces the analog source from the next frame not yet committed.
    pub fn set_source(&mut self, s: Box<dyn AnalogSource + Send>) {
        if let Some(tx) = &self.adc_tx {
            let _ = tx.send(AdcJob::Source(self.adc_committed, s));
        }
    }

    /// The ADC words `[1L, 1R, 2L, 2R]` sent in frame `h` and the peak detectors'
    /// magnitudes over the samples converted for it (waits for the worker).
    pub fn adc_words(&mut self, h: u64) -> ([i32; 4], [f64; 4]) {
        if h >= self.adc_committed {
            // The digital side needs a frame it has not committed yet (it is about to
            // start it): commit up to it.
            self.commit_adc(h + 1);
        }
        while h >= self.adc_base + self.adc_words.len() as u64 {
            self.recv_adc();
        }
        while self.adc_base + 1 < h && self.adc_words.len() > 1 {
            self.adc_words.pop_front();
            let _ = self.adc_osc.pop_front();
            self.adc_base += 1;
        }
        let idx = usize::try_from(h - self.adc_base).unwrap_or(usize::MAX);
        self.last_osc = self.adc_osc.get(idx).copied().unwrap_or([0; 2]);
        self.adc_words[idx]
    }

    /// The `[osc 1, osc 2]` analog oscillator samples (±32767) aligned with the last
    /// [`Pipeline::adc_words`] frame.
    #[must_use]
    pub const fn analog_osc(&self) -> [i16; 2] {
        self.last_osc
    }

    fn recv_adc(&mut self) {
        let d = self.adc_rx.recv().expect("ADC worker alive");
        if self.adc_words.is_empty() {
            self.adc_base = d.first;
        }
        debug_assert_eq!(d.first, self.adc_base + self.adc_words.len() as u64);
        self.adc_words.extend(d.words[..d.len].iter().copied());
        self.adc_osc.extend(d.osc_a[..d.len].iter().copied());
        self.source_comparator.extend(d.comparator);
        self.source_covered = d.covered;
    }

    /// Takes the comparator edges into TMR2 (`time`, level) received so far, waiting
    /// for the workers until every edge up to `t` is known (as far as the frames
    /// already committed allow). Also returns a time up to which every edge is known
    /// (at or after `t` whenever the frames started allow it); the edges returned may
    /// run past it.
    ///
    /// The returned time depends only on the frames started, never on how far the
    /// workers have got, so that callers may stop on it deterministically: with the
    /// voices, it reaches [`VOICE_LEAD`] frames ahead of `t`. The edges go to `edge` in
    /// order.
    pub fn comparator_until(&mut self, t: Time, mut edge: impl FnMut(Time, bool)) -> Time {
        if let Some(vs) = &mut self.voice {
            let lead = self.clock.half.time_of(FRAME_EDGES * VOICE_LEAD);
            let want = t + lead;
            while vs.covered(&self.clock) <= want && vs.recv < vs.sent {
                vs.recv_one();
            }
            let known = vs.covered(&self.clock).min(want);
            for (tc, level) in vs.comparator.drain(..) {
                edge(tc, level);
            }
            known
        } else {
            while self.source_covered < t && self.adc_committed > self.adc_base {
                // The source is evaluated as the worker converts frames.
                let want = self.adc_base + self.adc_words.len() as u64;
                if want >= self.adc_committed {
                    break;
                }
                self.recv_adc();
            }
            for (tc, level) in self.source_comparator.drain(..) {
                edge(tc, level);
            }
            self.source_covered.min(t)
        }
    }

    /// Queues an event for the voice board.
    pub fn voice_event(&mut self, e: VoiceEvent) {
        if let Some(v) = &mut self.voice {
            v.events.push(e);
        }
    }

    /// Takes the DAC output samples of every frame started so far (waits for the
    /// worker): `(frame, eight samples)`.
    pub fn take_output(&mut self) -> FrameOutput {
        let mut out = Vec::new();
        self.drain_take_output(|h, s| out.push((h, s.to_vec())));
        out
    }

    /// Waits for every frame started so far and passes each frame's output slice to `f`,
    /// avoiding per-frame allocations.
    pub(crate) fn drain_take_output(&mut self, f: impl FnMut(u64, &[[f64; 6]])) {
        self.send_dac();
        while self.dac_recv < self.dac_sent {
            self.recv_dac();
        }
        self.drain_out(f);
    }

    fn recv_dac(&mut self) {
        let d = self.dac_rx.recv().expect("DAC worker alive");
        self.accept_dac(d);
    }

    fn accept_dac(&mut self, d: DacDone) {
        let first = self.dac_recv;
        self.dac_recv += d.frames as u64;
        self.out.push_back((first, d));
    }

    fn drain_out(&mut self, mut f: impl FnMut(u64, &[[f64; 6]])) {
        while let Some((first, d)) = self.out.pop_front() {
            let mut off = 0usize;
            for (idx, &len) in d.counts[..d.frames].iter().enumerate() {
                let len = usize::from(len);
                f(first + idx as u64, &d.samples[off..off + len]);
                off += len;
            }
        }
    }

    /// Takes whatever DAC output has arrived without waiting.
    pub fn poll_output(&mut self) -> FrameOutput {
        let mut out = Vec::new();
        self.drain_poll_output(|h, s| out.push((h, s.to_vec())));
        out
    }

    /// Drains whatever DAC output has arrived without waiting into `f`, avoiding
    /// per-frame allocations.
    pub(crate) fn drain_poll_output(&mut self, f: impl FnMut(u64, &[[f64; 6]])) {
        while let Ok(d) = self.dac_rx.try_recv() {
            self.accept_dac(d);
        }
        self.drain_out(f);
    }

    /// Waits for every frame sent to the voice worker (all started so far but the last
    /// [`VOICE_LAG`]) to go through the voice board and returns it, locked.
    ///
    /// # Panics
    /// If the voice worker panicked.
    pub fn voices(&mut self) -> Option<MutexGuard<'_, Box<VoiceLink>>> {
        self.send_dac();
        let v = self.voice.as_mut()?;
        while v.recv < v.sent {
            v.recv_one();
        }
        Some(v.link.lock().expect("voice worker healthy"))
    }

    /// Stops the workers after everything sent so far and takes their state back.
    /// Undelivered output is returned with it.
    ///
    /// # Panics
    /// If a worker panicked.
    #[must_use]
    pub fn finish(self) -> (Finished, FrameOutput) {
        let mut out = Vec::new();
        let done = self.finish_with(|h, s| out.push((h, s.to_vec())));
        (done, out)
    }

    /// Stops the workers after everything sent so far, passing any undelivered output to
    /// `f`, and returns the workers' state.
    pub(crate) fn finish_with(mut self, f: impl FnMut(u64, &[[f64; 6]])) -> Finished {
        self.drain_take_output(f);
        if let Some(v) = &mut self.voice {
            // The frames the voice worker trails by.
            v.send(self.dac_sent);
        }
        self.dac_tx = None;
        self.adc_tx = None;
        let dac = self
            .dac_handle
            .take()
            .expect("DAC worker")
            .join()
            .expect("DAC worker finished");
        let voices = self.voice.take().map(VoiceSide::finish);
        // Release the ADC worker if it waits for voice samples.
        let (adc, source, comparator) = self
            .adc_handle
            .take()
            .expect("ADC worker")
            .join()
            .expect("ADC worker finished");
        Finished {
            dac,
            adc,
            source,
            comparator,
            voices,
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.dac_tx = None;
        self.adc_tx = None;
        if let Some(v) = &mut self.voice {
            v.tx = None;
        }
        // Workers exit when their queues close; detached handles are fine.
    }
}

impl VoiceSide {
    fn start(
        clock: FrameClock,
        per_frame: usize,
        link: Box<VoiceLink>,
        dac2: SpscRx<Dac2Block>,
    ) -> (Self, SpscRx<VoiceSamples>) {
        let (tx, jobs) = spsc::channel::<VoiceBlock>(DEPTH);
        let (adc1_tx, adc1_rx) = spsc::channel::<VoiceSamples>(DEPTH * 2);
        let (cmp_tx, rx_cmp) = channel::<(u64, Vec<(Time, bool)>)>();
        let link = Arc::new(Mutex::new(link));
        let shared = Arc::clone(&link);
        let handle = std::thread::Builder::new()
            .name("voices".into())
            .spawn(move || {
                promote_thread();
                let mut cur: Option<(Dac2Block, usize, usize)> = None;
                while let Ok(block) = jobs.recv() {
                    let mut v = shared.lock().expect("voice link");
                    v.apply_events(&block.events);
                    for h in block.first..block.first + block.n {
                        let (slice_start, slice_end) = loop {
                            if let Some((b, fi, off)) = &mut cur
                                && *fi < b.frames
                            {
                                let len = usize::from(b.counts[*fi]);
                                let start = *off;
                                let end = start + len;
                                *fi += 1;
                                *off = end;
                                break (start, end);
                            }
                            match dac2.recv() {
                                Ok(b) => cur = Some((b, 0, 0)),
                                Err(()) => return,
                            }
                        };
                        // As on the board: the frame's DAC2 samples arrive after the
                        // first sample instant of the frame.
                        let mut it = clock.instants_for(h + 1, per_frame);
                        if let Some(t) = it.next() {
                            v.instant(t);
                        }
                        v.next_tz_frame();
                        if let Some((b, _, _)) = &cur {
                            for &d in &b.samples[slice_start..slice_end] {
                                v.push_dac2(d);
                            }
                        }
                        for t in it {
                            v.instant(t);
                        }
                    }
                    v.flush();
                    let adc1: Vec<[f64; 2]> = v.take_adc1().collect();
                    let osc_raw = v.osc_a_slice();
                    #[allow(clippy::cast_precision_loss)]
                    let inv = 1.0 / (per_frame as f64);
                    let mut osc_a = Vec::with_capacity(osc_raw.len() / per_frame.max(1));
                    for chunk in osc_raw.chunks_exact(per_frame) {
                        let (mut l, mut r) = (0.0, 0.0);
                        for s in chunk {
                            l += s[0];
                            r += s[1];
                        }
                        osc_a.push([
                            crate::analog_mod::norm_to_i16(l * inv),
                            crate::analog_mod::norm_to_i16(r * inv),
                        ]);
                    }
                    v.clear_osc_a();
                    let cmp: Vec<(Time, bool)> = v.take_comparator().collect();
                    drop(v);
                    let upto = block.first + block.n;
                    if adc1_tx.send(VoiceSamples { adc1, osc_a }).is_err()
                        || cmp_tx.send((upto, cmp)).is_err()
                    {
                        return;
                    }
                }
            })
            .expect("spawning the voice worker");
        (
            Self {
                tx: Some(tx),
                rx_cmp,
                handle: Some(handle),
                link,
                events: Vec::with_capacity(64),
                sent: 0,
                comparator: VecDeque::new(),
                recv: 0,
                delay: clock.half.time_of(FRAME_EDGES * VOICE_DELAY),
            },
            adc1_rx,
        )
    }

    /// Sends the frames up to `upto` (exclusive) with the events queued so far.
    fn send(&mut self, upto: u64) {
        if upto <= self.sent {
            return;
        }
        let cap = self.events.capacity().max(64);
        let block = VoiceBlock {
            first: self.sent,
            n: upto - self.sent,
            events: std::mem::replace(&mut self.events, Vec::with_capacity(cap)),
        };
        if let Some(tx) = &self.tx {
            let _ = tx.send(block);
        }
        self.sent = upto;
    }

    /// The time up to which the delayed comparator stream is complete.
    fn covered(&self, clock: &FrameClock) -> Time {
        clock.frame_time(self.recv) + self.delay
    }

    fn recv_one(&mut self) {
        let (upto, cmp) = self.rx_cmp.recv().expect("voice worker alive");
        let d = self.delay;
        self.comparator
            .extend(cmp.into_iter().map(|(t, l)| (t + d, l)));
        self.recv = upto;
    }

    fn finish(mut self) -> Box<VoiceLink> {
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let link = Arc::try_unwrap(self.link)
            .map_err(|_| ())
            .expect("voice link no longer shared");
        link.into_inner().expect("voice link healthy")
    }
}

/// The ADC worker: converts committed frames in order.
#[allow(clippy::too_many_lines)]
fn adc_worker(
    clock: FrameClock,
    mut codec: Ad1836,
    mut source: Box<dyn AnalogSource + Send>,
    mut comparator: Comparator,
    jobs: &SpscRx<AdcJob>,
    out: &SpscTx<AdcDone>,
    voice_adc1: Option<SpscRx<VoiceSamples>>,
) -> (Ad1836, Box<dyn AnalogSource + Send>, Comparator) {
    let mut committed = 0u64;
    let mut h = 0u64;
    let mut regs: VecDeque<(u64, Registers)> = VecDeque::new();
    let mut sources: VecDeque<(u64, Box<dyn AnalogSource + Send>)> = VecDeque::new();
    let mut words = [([0i32; 4], [0.0f64; 4]); BLOCK_FRAMES];
    let mut osc_frames = [[0i16; 2]; BLOCK_FRAMES];
    let mut count = 0usize;
    let mut edges = Vec::new();
    let mut first = 0u64;
    let l = codec.config().oversampling.factor();
    // Voice ADC1 samples, after VOICE_DELAY frames of the source's own.
    let mut adc1: VecDeque<[f64; 2]> = VecDeque::new();
    let mut osc_q: VecDeque<[i16; 2]> = VecDeque::new();
    let mut voice_rx = voice_adc1;
    let voice_from = VOICE_DELAY + 1;
    loop {
        while h < committed {
            while regs.front().is_some_and(|&(f, _)| f <= h) {
                if let Some((_, r)) = regs.pop_front() {
                    codec.set_registers(&r);
                }
            }
            while sources.front().is_some_and(|(f, _)| *f <= h) {
                if let Some((_, s)) = sources.pop_front() {
                    source = s;
                }
            }
            let mut covered = Time::ZERO;
            let mut frame_osc = [0i16; 2];
            if h > 0 {
                let mut batch = [ad1836::AnalogIn::default(); 16];
                let mut n_batch = 0usize;
                let mut backlog = codec.adc_backlog();
                for t in clock.instants_for(h, l) {
                    let inp = source.sample(t);
                    let mut ci = inp.codec_in();
                    if let Some(rx) = &voice_rx {
                        if h >= voice_from {
                            while adc1.is_empty() {
                                if let Ok(v) = rx.recv() {
                                    adc1.extend(v.adc1);
                                    osc_q.extend(v.osc_a);
                                } else {
                                    voice_rx = None;
                                    break;
                                }
                            }
                            if let Some(a) = adc1.pop_front() {
                                ci.adc1 = a;
                            }
                        }
                    } else if let Some(tc) = comparator.eval(t, inp.voice_iv) {
                        edges.push((tc, comparator.out));
                    }
                    if backlog < l {
                        batch[n_batch] = ci;
                        n_batch += 1;
                        backlog += 1;
                    }
                    covered = t;
                }
                if n_batch > 0 {
                    codec.adc_in(batch[..n_batch].iter().copied());
                }
                if h >= voice_from
                    && let Some(o) = osc_q.pop_front()
                {
                    frame_osc = o;
                }
            }
            if count == 0 {
                first = h;
            }
            let w = codec.adc_frame();
            words[count] = (w, codec.take_peaks());
            osc_frames[count] = frame_osc;
            count += 1;
            h += 1;
            if count >= BLOCK_FRAMES || h == committed {
                let done = AdcDone {
                    first,
                    len: count,
                    words,
                    osc_a: osc_frames,
                    comparator: std::mem::take(&mut edges),
                    covered,
                };
                count = 0;
                if out.send(done).is_err() {
                    return (codec, source, comparator);
                }
            }
        }
        match jobs.recv() {
            Ok(AdcJob::Commit { upto, regs: r }) => {
                committed = committed.max(upto);
                if let Some(r) = r {
                    regs.push_back(r);
                }
            }
            Ok(AdcJob::Source(f, s)) => sources.push_back((f, s)),
            Err(()) => return (codec, source, comparator),
        }
    }
}
