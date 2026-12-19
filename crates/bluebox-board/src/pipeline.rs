//! The codec's converters and the analog voice board on worker threads (fast engine),
//! or inline on the calling thread for polyphonic voice pools.
//!
//! While the codec runs packed-AUX frames, the digital side only needs the serial
//! words: the DAC path, the ADC path and the analog voices are sample-level models
//! that can run beside it. The digital side hands them a block of frames at a time:
//!
//! * the **DAC stage** turns each frame's TDM words into the codec's output samples
//!   (main outputs for the audio stream, DAC2 for the voices);
//! * the **voice stage** (when the voice board is connected) runs the
//!   [`VoiceLink`](crate::voices::VoiceLink) on the codec's sample grid with the CV,
//!   timer, range and pole-switch events of the block and the DAC2 samples;
//! * the **ADC stage** converts each frame's analog input samples (the analog source,
//!   with ADC1 from the voices) into ADC words and evaluates the source's comparator.
//!
//! # Determinism
//!
//! Every stage sees the same inputs in the same order whatever the threads' timing (and
//! identically in inline mode), so the results never depend on it. Two rules make the
//! hand-off possible:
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
use std::sync::{Arc, Mutex};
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

        #[inline]
        pub fn try_send(&self, val: T) -> Result<(), T> {
            let s = &*self.0;
            let cap = s.mask + 1;
            let t = s.tail.0.load(Ordering::Relaxed);
            if s.closed.load(Ordering::Acquire) {
                return Err(val);
            }
            let h = s.head.0.load(Ordering::Acquire);
            if t.wrapping_sub(h) >= cap {
                return Err(val);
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

        #[inline]
        pub fn try_recv(&self) -> Result<T, ()> {
            let s = &*self.0;
            let h = s.head.0.load(Ordering::Relaxed);
            if h == s.tail.0.load(Ordering::Acquire) {
                return Err(());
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
use crate::voices::{VoiceLink, VoicesGuard};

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

/// Maximum frames per batch sent to the DAC stage.
const MAX_DAC_BATCH: usize = BLOCK_FRAMES;

/// Compact inline batch of frames handed to the DAC stage (~416 bytes; register changes
/// are stored sparsely so steady-state frames carry only 6 `i32` words and allocate 0 bytes).
struct DacBatch {
    words: [[i32; 6]; MAX_DAC_BATCH],
    reg_changes: Vec<(u8, Registers)>,
    len: usize,
}

impl DacBatch {
    const fn new() -> Self {
        Self {
            words: [[0; 6]; MAX_DAC_BATCH],
            reg_changes: Vec::new(),
            len: 0,
        }
    }
}

/// Runs one [`DacBatch`] through `dac`, writing packed output samples and per-frame counts.
fn run_dac_block(
    dac: &mut Ad1836,
    block: &DacBatch,
    samples: &mut Vec<[f64; 6]>,
    counts: &mut [u16; MAX_DAC_BATCH],
) {
    samples.clear();
    let mut reg_i = 0usize;
    for (idx, &words) in block.words[..block.len].iter().enumerate() {
        while let Some(&(f_idx, r)) = block.reg_changes.get(reg_i)
            && usize::from(f_idx) == idx
        {
            dac.set_registers(&r);
            reg_i += 1;
        }
        dac.dac_frame(words);
        let before = samples.len();
        samples.extend(dac.dac_out());
        #[allow(clippy::cast_possible_truncation)]
        let n = (samples.len() - before) as u16;
        counts[idx] = n;
    }
}

/// Runs one [`DacBatch`] through `dac` in 48 kHz DAC1 passthrough mode: emits 1 sample
/// (`[main_l, main_r, 0.0, 0.0, 0.0, 0.0]`) per frame from [`Ad1836::last_dac1_48k`] with
/// `counts[idx] = 1`, while passing each frame's oversampled [`Ad1836::dac_out`] drain to
/// `on_dac_out` so DAC2 samples still reach the voice board at the full oversampled rate.
fn run_dac_block_passthrough(
    dac: &mut Ad1836,
    block: &DacBatch,
    samples: &mut Vec<[f64; 6]>,
    counts: &mut [u16; MAX_DAC_BATCH],
    mut on_dac_out: impl FnMut(usize, std::collections::vec_deque::Drain<'_, [f64; 6]>),
) {
    samples.clear();
    let mut reg_i = 0usize;
    for (idx, &words) in block.words[..block.len].iter().enumerate() {
        while let Some(&(f_idx, r)) = block.reg_changes.get(reg_i)
            && usize::from(f_idx) == idx
        {
            dac.set_registers(&r);
            reg_i += 1;
        }
        dac.dac_frame(words);
        on_dac_out(idx, dac.dac_out());
        let m = dac.last_dac1_48k();
        samples.push([m[0], m[1], 0.0, 0.0, 0.0, 0.0]);
        counts[idx] = 1;
    }
}

/// Averages `per_frame` oversampled analog oscillator samples into one 48 kHz `i16` pair per frame.
fn average_osc_a(osc_raw: &[[f64; 2]], per_frame: usize, out: &mut Vec<[i16; 2]>) {
    #[allow(clippy::cast_precision_loss)]
    let inv = 1.0 / (per_frame as f64);
    for chunk in osc_raw.chunks_exact(per_frame) {
        let (mut l, mut r) = (0.0, 0.0);
        for s in chunk {
            l += s[0];
            r += s[1];
        }
        out.push([
            crate::analog_mod::norm_to_i16(l * inv),
            crate::analog_mod::norm_to_i16(r * inv),
        ]);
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

/// Output of the DAC stage for a block: all frames' output samples packed into one flat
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

/// Threaded worker backend (3 real-time-promoted OS threads connected via lock-free SPSC
/// rings with zero-alloc recycled buffer back-edges).
struct ThreadedBackend {
    dac_tx: Option<SpscTx<DacBatch>>,
    dac_rx: SpscRx<DacDone>,
    dac_recycle: SpscTx<Vec<[f64; 6]>>,
    dac_handle: Option<JoinHandle<Ad1836>>,
    adc_tx: Option<SpscTx<AdcJob>>,
    adc_rx: SpscRx<AdcDone>,
    adc_edges_recycle: SpscTx<Vec<(Time, bool)>>,
    adc_handle: Option<JoinHandle<AdcState>>,
    voice: Option<VoiceSide>,
}

/// Inline single-threaded voice state (0 threads, 0 mutexes, 0 channels).
struct InlineVoice {
    link: Box<VoiceLink>,
    events: Vec<VoiceEvent>,
    sent: u64,
    comparator: VecDeque<(Time, bool)>,
    delay: Time,
    dac2_samples: VecDeque<[f64; 2]>,
    dac2_counts: VecDeque<u16>,
    adc1: VecDeque<[f64; 2]>,
    osc_q: VecDeque<[i16; 2]>,
    osc_scratch: Vec<[i16; 2]>,
    finished: bool,
}

impl InlineVoice {
    fn new(clock: FrameClock, link: Box<VoiceLink>) -> Self {
        Self {
            link,
            events: Vec::with_capacity(64),
            sent: 0,
            comparator: VecDeque::new(),
            delay: clock.half.time_of(FRAME_EDGES * VOICE_DELAY),
            dac2_samples: VecDeque::new(),
            dac2_counts: VecDeque::new(),
            adc1: VecDeque::new(),
            osc_q: VecDeque::new(),
            osc_scratch: Vec::with_capacity(BLOCK_FRAMES),
            finished: false,
        }
    }

    fn run_until(&mut self, clock: &FrameClock, per_frame: usize, upto: u64) {
        if upto <= self.sent {
            return;
        }
        self.link.apply_events(&self.events);
        self.events.clear();
        for h in self.sent..upto {
            let len = usize::from(self.dac2_counts.pop_front().expect("DAC2 frame queued"));
            // As on the board: the frame's DAC2 samples arrive after the first sample
            // instant of the frame.
            let mut it = clock.instants_for(h + 1, per_frame);
            if let Some(t) = it.next() {
                self.link.instant(t);
            }
            self.link.next_tz_frame();
            for _ in 0..len {
                if let Some(d) = self.dac2_samples.pop_front() {
                    self.link.push_dac2(d);
                }
            }
            for t in it {
                self.link.instant(t);
            }
        }
        self.link.flush();
        self.adc1.extend(self.link.take_adc1());
        self.osc_scratch.clear();
        average_osc_a(self.link.osc_a_slice(), per_frame, &mut self.osc_scratch);
        self.link.clear_osc_a();
        self.osc_q.extend(self.osc_scratch.drain(..));
        let d = self.delay;
        self.comparator
            .extend(self.link.take_comparator().map(|(t, l)| (t + d, l)));
        self.sent = upto;
    }

    fn covered(&self, clock: &FrameClock) -> Time {
        clock.frame_time(self.sent) + self.delay
    }
}

/// Inline single-threaded backend executing `dac → voices → adc` synchronously on the
/// caller thread with reusable scratch buffers and exact `VOICE_DELAY`/`ADC_LEAD` semantics.
struct InlineBackend {
    per_frame: usize,
    dac: Ad1836,
    adc: Ad1836,
    source: Box<dyn AnalogSource + Send>,
    comparator: Comparator,
    adc_h: u64,
    adc_regs_q: VecDeque<(u64, Registers)>,
    adc_sources_q: VecDeque<(u64, Box<dyn AnalogSource + Send>)>,
    voice: Option<InlineVoice>,
    voice_rx_open: bool,
    dac_free: Vec<Vec<[f64; 6]>>,
}

impl InlineBackend {
    fn step_adc_one(
        &mut self,
        clock: &FrameClock,
        adc_words: &mut VecDeque<([i32; 4], [f64; 4])>,
        adc_osc: &mut VecDeque<[i16; 2]>,
        adc_base: &mut u64,
        source_comparator: &mut VecDeque<(Time, bool)>,
        source_covered: &mut Time,
    ) {
        let h = self.adc_h;
        let l = self.per_frame;
        while self.adc_regs_q.front().is_some_and(|&(f, _)| f <= h) {
            if let Some((_, r)) = self.adc_regs_q.pop_front() {
                self.adc.set_registers(&r);
            }
        }
        while self.adc_sources_q.front().is_some_and(|(f, _)| *f <= h) {
            if let Some((_, s)) = self.adc_sources_q.pop_front() {
                self.source = s;
                self.adc.set_adc_mask(0x0F);
            }
        }
        let mut covered = Time::ZERO;
        let mut frame_osc = [0i16; 2];
        let voice_from = VOICE_DELAY + 1;
        if h > 0 {
            let mut batch = [ad1836::AnalogIn::default(); 16];
            let mut n_batch = 0usize;
            let mut backlog = self.adc.adc_backlog();
            for t in clock.instants_for(h, l) {
                let inp = self.source.sample(t);
                let mut ci = inp.codec_in();
                if self.voice_rx_open {
                    if h >= voice_from
                        && let Some(v) = &mut self.voice
                    {
                        if let Some(a) = v.adc1.pop_front() {
                            ci.adc1 = a;
                        } else if v.finished {
                            self.voice_rx_open = false;
                        }
                    }
                } else if let Some(tc) = self.comparator.eval(t, inp.voice_iv) {
                    source_comparator.push_back((tc, self.comparator.out));
                }
                if backlog < l {
                    batch[n_batch] = ci;
                    n_batch += 1;
                    backlog += 1;
                }
                covered = t;
            }
            if n_batch > 0 {
                self.adc.adc_in(batch[..n_batch].iter().copied());
            }
            if h >= voice_from
                && let Some(v) = &mut self.voice
                && let Some(o) = v.osc_q.pop_front()
            {
                frame_osc = o;
            }
        }
        if adc_words.is_empty() {
            *adc_base = h;
        }
        debug_assert_eq!(h, *adc_base + adc_words.len() as u64);
        let w = self.adc.adc_frame();
        adc_words.push_back((w, self.adc.take_peaks()));
        adc_osc.push_back(frame_osc);
        *source_covered = covered;
        self.adc_h = h + 1;
    }
}

enum Backend {
    Threaded(Box<ThreadedBackend>),
    Inline(Box<InlineBackend>),
}

/// Configuration options for [`Pipeline::start_with`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineOptions {
    /// Run the pipeline inline on the calling thread (0 worker threads).
    pub inline: bool,
    /// Bypass DAC1 L/R oversampling interpolation and emit 1 sample per 48 kHz frame
    /// (`[main_l, main_r, 0.0, 0.0, 0.0, 0.0]`) from [`Ad1836::last_dac1_48k`], while
    /// still forwarding all `L` oversampled DAC2 samples to the voice board.
    pub dac1_passthrough: bool,
}

/// The converter/voice pipeline (threaded workers or inline single-threaded backend) and
/// the digital side's end of its queues.
pub struct Pipeline {
    clock: FrameClock,
    dac1_passthrough: bool,
    dac_batch: DacBatch,
    /// Frames sent to / received from the DAC stage.
    dac_sent: u64,
    dac_recv: u64,
    adc_words: VecDeque<([i32; 4], [f64; 4])>,
    adc_osc: VecDeque<[i16; 2]>,
    last_osc: [i16; 2],
    adc_base: u64,
    adc_committed: u64,
    adc_regs: Option<(u64, Registers)>,
    source_comparator: VecDeque<(Time, bool)>,
    source_covered: Time,
    /// Main-output blocks received and not yet taken, with the first frame index of each.
    out: VecDeque<(u64, DacDone)>,
    backend: Backend,
}

/// The digital side's end of the voice worker.
struct VoiceSide {
    tx: Option<SpscTx<VoiceBlock>>,
    events_free: SpscRx<Vec<VoiceEvent>>,
    rx_cmp: SpscRx<(u64, Vec<(Time, bool)>)>,
    cmp_recycle: SpscTx<Vec<(Time, bool)>>,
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
            .field("voices", &self.has_voices())
            .field("inline", &self.is_inline())
            .field("dac1_passthrough", &self.dac1_passthrough)
            .finish_non_exhaustive()
    }
}

/// Queue depth (blocks) between the threads.
const DEPTH: usize = 16;

impl Pipeline {
    /// Starts the threaded workers. `codec` is the codec as it stands at the start of frame 0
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
        Self::start_with(
            clock,
            codec,
            source,
            comparator,
            voices,
            PipelineOptions::default(),
        )
    }

    /// Starts an inline single-threaded pipeline executing `dac → voices → adc`
    /// synchronously on the caller thread (spawns **0** OS threads, no SPSC spin loops),
    /// preserving the exact [`VOICE_DELAY`] / [`ADC_LEAD`] semantics and sample output of
    /// [`Self::start`].
    #[must_use]
    pub fn start_inline(
        clock: FrameClock,
        codec: &Ad1836,
        source: Box<dyn AnalogSource + Send>,
        comparator: Comparator,
        voices: Option<Box<VoiceLink>>,
    ) -> Self {
        Self::start_with(
            clock,
            codec,
            source,
            comparator,
            voices,
            PipelineOptions {
                inline: true,
                dac1_passthrough: false,
            },
        )
    }

    /// Starts a pipeline (threaded or inline, with optional 48 kHz DAC1 passthrough)
    /// according to `opts`.
    ///
    /// # Panics
    /// If a worker thread cannot be spawned in threaded mode.
    #[must_use]
    pub fn start_with(
        clock: FrameClock,
        codec: &Ad1836,
        source: Box<dyn AnalogSource + Send>,
        comparator: Comparator,
        voices: Option<Box<VoiceLink>>,
        opts: PipelineOptions,
    ) -> Self {
        if opts.inline {
            Self::start_inline_impl(
                clock,
                codec,
                source,
                comparator,
                voices,
                opts.dac1_passthrough,
            )
        } else {
            Self::start_threaded_impl(
                clock,
                codec,
                source,
                comparator,
                voices,
                opts.dac1_passthrough,
            )
        }
    }

    #[allow(clippy::too_many_lines)]
    fn start_threaded_impl(
        clock: FrameClock,
        codec: &Ad1836,
        source: Box<dyn AnalogSource + Send>,
        comparator: Comparator,
        voices: Option<Box<VoiceLink>>,
        dac1_passthrough: bool,
    ) -> Self {
        // DAC worker + recycled sample buffer back-edges.
        let (dac_tx, dac_jobs) = spsc::channel::<DacBatch>(DEPTH);
        let (dac_out, dac_rx) = spsc::channel::<DacDone>(DEPTH * 2);
        let (dac_recycle, dac_free) = spsc::channel::<Vec<[f64; 6]>>(DEPTH * 2);
        let (dac2_tx, dac2_rx, voice_dac2_recycle, voice_dac2_free) = if voices.is_some() {
            let (a, b) = spsc::channel::<Dac2Block>(DEPTH * 2);
            let (r_tx, r_rx) = spsc::channel::<Vec<[f64; 2]>>(DEPTH * 2);
            (Some(a), Some(b), Some(r_tx), Some(r_rx))
        } else {
            (None, None, None, None)
        };
        let per_frame = codec.config().oversampling.factor();
        let mut dac = codec.clone();
        dac.set_dac1_passthrough(dac1_passthrough);
        let dac_handle = std::thread::Builder::new()
            .name("codec-dac".into())
            .spawn(move || {
                promote_thread();
                while let Ok(block) = dac_jobs.recv() {
                    let frames = block.len;
                    debug_assert!(frames <= MAX_DAC_BATCH);
                    let cap = if dac1_passthrough {
                        frames
                    } else {
                        frames * per_frame
                    };
                    let mut samples = dac_free
                        .try_recv()
                        .unwrap_or_else(|()| Vec::with_capacity(cap));
                    let mut counts = [0u16; MAX_DAC_BATCH];
                    if dac1_passthrough {
                        if let Some(tx) = &dac2_tx {
                            let mut d2 = voice_dac2_free
                                .as_ref()
                                .and_then(|rx| rx.try_recv().ok())
                                .unwrap_or_else(|| Vec::with_capacity(frames * per_frame));
                            d2.clear();
                            let mut d2_counts = [0u16; MAX_DAC_BATCH];
                            run_dac_block_passthrough(
                                &mut dac,
                                &block,
                                &mut samples,
                                &mut counts,
                                |idx, drain| {
                                    let before = d2.len();
                                    d2.extend(drain.map(|s| [s[2], s[3]]));
                                    #[allow(clippy::cast_possible_truncation)]
                                    let n = (d2.len() - before) as u16;
                                    d2_counts[idx] = n;
                                },
                            );
                            if tx
                                .send(Dac2Block {
                                    samples: d2,
                                    counts: d2_counts,
                                    frames,
                                })
                                .is_err()
                            {
                                break;
                            }
                        } else {
                            run_dac_block_passthrough(
                                &mut dac,
                                &block,
                                &mut samples,
                                &mut counts,
                                |_, drain| {
                                    drop(drain);
                                },
                            );
                        }
                    } else {
                        run_dac_block(&mut dac, &block, &mut samples, &mut counts);
                        if let Some(tx) = &dac2_tx {
                            let mut d2 = voice_dac2_free
                                .as_ref()
                                .and_then(|rx| rx.try_recv().ok())
                                .unwrap_or_else(|| Vec::with_capacity(samples.len()));
                            d2.clear();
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
        let (voice, voice_adc1, voice_samples_recycle) = match voices {
            Some(link) => {
                let (s, a, recycle) = VoiceSide::start(
                    clock,
                    per_frame,
                    link,
                    dac2_rx.expect("DAC2 queue"),
                    voice_dac2_recycle.expect("DAC2 recycle queue"),
                );
                (Some(s), Some(a), Some(recycle))
            }
            None => (None, None, None),
        };

        // ADC worker + recycled comparator-edge buffer back-edge.
        let (adc_tx, adc_jobs) = spsc::channel::<AdcJob>(64);
        let (adc_out, adc_rx) = spsc::channel::<AdcDone>(64);
        let (adc_edges_recycle, adc_edges_free) = spsc::channel::<Vec<(Time, bool)>>(64);
        let mut adc = codec.clone();
        // The detectors' state so far stays with the caller's instance.
        adc.take_peaks();
        let adc_handle = std::thread::Builder::new()
            .name("codec-adc".into())
            .spawn(move || {
                promote_thread();
                adc_worker(
                    clock,
                    adc,
                    source,
                    comparator,
                    &adc_jobs,
                    &adc_out,
                    &adc_edges_free,
                    voice_adc1,
                    voice_samples_recycle.as_ref(),
                )
            })
            .expect("spawning the ADC worker");

        Self {
            clock,
            dac1_passthrough,
            dac_batch: DacBatch::new(),
            dac_sent: 0,
            dac_recv: 0,
            adc_words: VecDeque::new(),
            adc_osc: VecDeque::new(),
            last_osc: [0; 2],
            adc_base: 0,
            adc_committed: 0,
            adc_regs: None,
            source_comparator: VecDeque::new(),
            source_covered: Time::ZERO,
            out: VecDeque::new(),
            backend: Backend::Threaded(Box::new(ThreadedBackend {
                dac_tx: Some(dac_tx),
                dac_rx,
                dac_recycle,
                dac_handle: Some(dac_handle),
                adc_tx: Some(adc_tx),
                adc_rx,
                adc_edges_recycle,
                adc_handle: Some(adc_handle),
                voice,
            })),
        }
    }

    fn start_inline_impl(
        clock: FrameClock,
        codec: &Ad1836,
        source: Box<dyn AnalogSource + Send>,
        comparator: Comparator,
        voices: Option<Box<VoiceLink>>,
        dac1_passthrough: bool,
    ) -> Self {
        let per_frame = codec.config().oversampling.factor();
        let mut dac = codec.clone();
        dac.set_dac1_passthrough(dac1_passthrough);
        let mut adc = codec.clone();
        // The detectors' state so far stays with the caller's instance.
        adc.take_peaks();
        let voice_rx_open = voices.is_some();
        let voice = voices.map(|link| InlineVoice::new(clock, link));
        Self {
            clock,
            dac1_passthrough,
            dac_batch: DacBatch::new(),
            dac_sent: 0,
            dac_recv: 0,
            adc_words: VecDeque::new(),
            adc_osc: VecDeque::new(),
            last_osc: [0; 2],
            adc_base: 0,
            adc_committed: 0,
            adc_regs: None,
            source_comparator: VecDeque::new(),
            source_covered: Time::ZERO,
            out: VecDeque::new(),
            backend: Backend::Inline(Box::new(InlineBackend {
                per_frame,
                dac,
                adc,
                source,
                comparator,
                adc_h: 0,
                adc_regs_q: VecDeque::new(),
                adc_sources_q: VecDeque::new(),
                voice,
                voice_rx_open,
                dac_free: Vec::with_capacity(4),
            })),
        }
    }

    /// The frame grid.
    #[must_use]
    pub const fn clock(&self) -> &FrameClock {
        &self.clock
    }

    /// Whether the pipeline runs inline on the caller thread rather than on worker threads.
    #[must_use]
    pub const fn is_inline(&self) -> bool {
        matches!(self.backend, Backend::Inline(_))
    }

    /// Whether 48 kHz DAC1 passthrough is enabled.
    #[must_use]
    pub const fn dac1_passthrough(&self) -> bool {
        self.dac1_passthrough
    }

    /// Whether the voice board runs in the pipeline.
    #[must_use]
    pub fn has_voices(&self) -> bool {
        match &self.backend {
            Backend::Threaded(t) => t.voice.is_some(),
            Backend::Inline(inline) => inline.voice.is_some(),
        }
    }

    /// Frame `h` starts: its DAC words, and the register file if it changed since the
    /// last frame. Frames must come in order from 0.
    pub fn frame(&mut self, h: u64, words: [i32; 6], regs: Option<Registers>) {
        debug_assert_eq!(h, self.dac_sent + self.dac_batch.len as u64);
        let idx = self.dac_batch.len;
        self.dac_batch.words[idx] = words;
        if let Some(r) = regs {
            #[allow(clippy::cast_possible_truncation)]
            self.dac_batch.reg_changes.push((idx as u8, r));
            // ASSUMPTION: ADC-side register changes apply ADC_LEAD frames late (see
            // the module documentation).
            self.adc_regs = Some((self.adc_committed.max(h + 1), r));
        }
        self.dac_batch.len = idx + 1;
        // The ADC stage may run ahead to frame h + ADC_LEAD.
        let upto = h + 1 + ADC_LEAD;
        if upto >= self.adc_committed + BLOCK || self.adc_regs.is_some() {
            self.commit_adc(upto);
        }
        if self.dac_batch.len >= BLOCK_FRAMES {
            self.send_dac();
        }
    }

    fn commit_adc(&mut self, upto: u64) {
        self.adc_committed = upto;
        let regs = self.adc_regs.take();
        match &mut self.backend {
            Backend::Threaded(t) => {
                if let Some(tx) = &t.adc_tx {
                    let _ = tx.send(AdcJob::Commit { upto, regs });
                }
            }
            Backend::Inline(inline) => {
                if let Some(r) = regs {
                    inline.adc_regs_q.push_back(r);
                }
            }
        }
    }

    fn send_dac(&mut self) {
        if self.dac_batch.len == 0 {
            return;
        }
        let block = std::mem::replace(&mut self.dac_batch, DacBatch::new());
        let n = block.len as u64;
        match &mut self.backend {
            Backend::Threaded(t) => {
                // Drain ready DAC output into `self.out` before sending so the bounded
                // `dac_rx` SPSC can never back-pressure even if a caller does not poll.
                while let Ok(d) = t.dac_rx.try_recv() {
                    let first = self.dac_recv;
                    self.dac_recv += d.frames as u64;
                    self.out.push_back((first, d));
                }
                if let Some(tx) = &t.dac_tx {
                    let _ = tx.send(block);
                }
                self.dac_sent += n;
                if let Some(v) = &mut t.voice {
                    v.send(self.dac_sent.saturating_sub(VOICE_LAG));
                }
            }
            Backend::Inline(inline) => {
                let cap = if self.dac1_passthrough {
                    block.len
                } else {
                    block.len * inline.per_frame
                };
                let mut samples = inline
                    .dac_free
                    .pop()
                    .unwrap_or_else(|| Vec::with_capacity(cap));
                let mut counts = [0u16; MAX_DAC_BATCH];
                if self.dac1_passthrough {
                    if let Some(v) = &mut inline.voice {
                        run_dac_block_passthrough(
                            &mut inline.dac,
                            &block,
                            &mut samples,
                            &mut counts,
                            |_, drain| {
                                let before = v.dac2_samples.len();
                                v.dac2_samples.extend(drain.map(|s| [s[2], s[3]]));
                                #[allow(clippy::cast_possible_truncation)]
                                let n = (v.dac2_samples.len() - before) as u16;
                                v.dac2_counts.push_back(n);
                            },
                        );
                    } else {
                        run_dac_block_passthrough(
                            &mut inline.dac,
                            &block,
                            &mut samples,
                            &mut counts,
                            |_, drain| {
                                drop(drain);
                            },
                        );
                    }
                } else {
                    run_dac_block(&mut inline.dac, &block, &mut samples, &mut counts);
                    if let Some(v) = &mut inline.voice {
                        v.dac2_samples.extend(samples.iter().map(|s| [s[2], s[3]]));
                        v.dac2_counts.extend(counts[..block.len].iter().copied());
                    }
                }
                let done = DacDone {
                    samples,
                    counts,
                    frames: block.len,
                };
                let first = self.dac_recv;
                self.dac_recv += done.frames as u64;
                self.out.push_back((first, done));
                self.dac_sent += n;
                if let Some(v) = &mut inline.voice {
                    v.run_until(
                        &self.clock,
                        inline.per_frame,
                        self.dac_sent.saturating_sub(VOICE_LAG),
                    );
                }
            }
        }
    }

    /// Replaces the analog source from the next frame not yet committed.
    pub fn set_source(&mut self, s: Box<dyn AnalogSource + Send>) {
        match &mut self.backend {
            Backend::Threaded(t) => {
                if let Some(tx) = &t.adc_tx {
                    let _ = tx.send(AdcJob::Source(self.adc_committed, s));
                }
            }
            Backend::Inline(inline) => {
                inline.adc_sources_q.push_back((self.adc_committed, s));
            }
        }
    }

    /// The ADC words `[1L, 1R, 2L, 2R]` sent in frame `h` and the peak detectors'
    /// magnitudes over the samples converted for it (waits for the worker in threaded mode).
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
        match &mut self.backend {
            Backend::Threaded(t) => {
                let mut d = t.adc_rx.recv().expect("ADC worker alive");
                if self.adc_words.is_empty() {
                    self.adc_base = d.first;
                }
                debug_assert_eq!(d.first, self.adc_base + self.adc_words.len() as u64);
                self.adc_words.extend(d.words[..d.len].iter().copied());
                self.adc_osc.extend(d.osc_a[..d.len].iter().copied());
                self.source_comparator.extend(d.comparator.drain(..));
                if d.comparator.capacity() > 0 {
                    let _ = t.adc_edges_recycle.try_send(d.comparator);
                }
                self.source_covered = d.covered;
            }
            Backend::Inline(inline) => {
                inline.step_adc_one(
                    &self.clock,
                    &mut self.adc_words,
                    &mut self.adc_osc,
                    &mut self.adc_base,
                    &mut self.source_comparator,
                    &mut self.source_covered,
                );
            }
        }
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
        match &mut self.backend {
            Backend::Threaded(t_be) => {
                if let Some(vs) = &mut t_be.voice {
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
            Backend::Inline(inline) => {
                if let Some(vs) = &mut inline.voice {
                    let lead = self.clock.half.time_of(FRAME_EDGES * VOICE_LEAD);
                    let want = t + lead;
                    let known = vs.covered(&self.clock).min(want);
                    for (tc, level) in vs.comparator.drain(..) {
                        edge(tc, level);
                    }
                    known
                } else {
                    while self.source_covered < t && inline.adc_h < self.adc_committed {
                        inline.step_adc_one(
                            &self.clock,
                            &mut self.adc_words,
                            &mut self.adc_osc,
                            &mut self.adc_base,
                            &mut self.source_comparator,
                            &mut self.source_covered,
                        );
                    }
                    for (tc, level) in self.source_comparator.drain(..) {
                        edge(tc, level);
                    }
                    self.source_covered.min(t)
                }
            }
        }
    }

    /// Queues an event for the voice board.
    pub fn voice_event(&mut self, e: VoiceEvent) {
        match &mut self.backend {
            Backend::Threaded(t) => {
                if let Some(v) = &mut t.voice {
                    v.events.push(e);
                }
            }
            Backend::Inline(inline) => {
                if let Some(v) = &mut inline.voice {
                    v.events.push(e);
                }
            }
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
        if let Backend::Threaded(t) = &mut self.backend {
            while self.dac_recv < self.dac_sent {
                let d = t.dac_rx.recv().expect("DAC worker alive");
                let first = self.dac_recv;
                self.dac_recv += d.frames as u64;
                self.out.push_back((first, d));
            }
        }
        self.drain_out(f);
    }

    fn drain_out(&mut self, mut f: impl FnMut(u64, &[[f64; 6]])) {
        while let Some((first, d)) = self.out.pop_front() {
            let mut off = 0usize;
            for (idx, &len) in d.counts[..d.frames].iter().enumerate() {
                let len = usize::from(len);
                f(first + idx as u64, &d.samples[off..off + len]);
                off += len;
            }
            let mut samples = d.samples;
            samples.clear();
            match &mut self.backend {
                Backend::Threaded(t) => {
                    let _ = t.dac_recycle.try_send(samples);
                }
                Backend::Inline(inline) => {
                    if inline.dac_free.len() < 8 {
                        inline.dac_free.push(samples);
                    }
                }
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
        if let Backend::Threaded(t) = &mut self.backend {
            while let Ok(d) = t.dac_rx.try_recv() {
                let first = self.dac_recv;
                self.dac_recv += d.frames as u64;
                self.out.push_back((first, d));
            }
        }
        self.drain_out(f);
    }

    /// Waits for every frame sent to the voice stage (all started so far but the last
    /// [`VOICE_LAG`]) to go through the voice board and returns a guard to it.
    ///
    /// # Panics
    /// If the voice worker panicked.
    pub fn voices(&mut self) -> Option<VoicesGuard<'_>> {
        self.send_dac();
        match &mut self.backend {
            Backend::Threaded(t) => {
                let v = t.voice.as_mut()?;
                while v.recv < v.sent {
                    v.recv_one();
                }
                Some(VoicesGuard::Shared(
                    v.link.lock().expect("voice worker healthy"),
                ))
            }
            Backend::Inline(inline) => {
                let v = inline.voice.as_mut()?;
                Some(VoicesGuard::Owned(&mut v.link))
            }
        }
    }

    /// Stops the pipeline after everything sent so far and takes its state back.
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

    /// Stops the pipeline after everything sent so far, passing any undelivered output to
    /// `f`, and returns the workers' state.
    pub(crate) fn finish_with(mut self, f: impl FnMut(u64, &[[f64; 6]])) -> Finished {
        self.drain_take_output(f);
        // Move the backend out by replacing with a dummy — we consume `self` cleanly.
        let dac_sent = self.dac_sent;
        let adc_committed = self.adc_committed;
        let clock = self.clock;
        match &mut self.backend {
            Backend::Threaded(t) => {
                if let Some(v) = &mut t.voice {
                    // The frames the voice worker trails by.
                    v.send(dac_sent);
                }
                t.dac_tx = None;
                t.adc_tx = None;
                let dac = t
                    .dac_handle
                    .take()
                    .expect("DAC worker")
                    .join()
                    .expect("DAC worker finished");
                let voices = t.voice.take().map(VoiceSide::finish);
                // Release the ADC worker if it waits for voice samples.
                let (adc, source, comparator) = t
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
            Backend::Inline(inline) => {
                if let Some(v) = &mut inline.voice {
                    v.run_until(&clock, inline.per_frame, dac_sent);
                    v.finished = true;
                }
                while inline.adc_h < adc_committed {
                    inline.step_adc_one(
                        &clock,
                        &mut self.adc_words,
                        &mut self.adc_osc,
                        &mut self.adc_base,
                        &mut self.source_comparator,
                        &mut self.source_covered,
                    );
                }
                let dac =
                    std::mem::replace(&mut inline.dac, Ad1836::new(ad1836::Config::default()));
                let adc =
                    std::mem::replace(&mut inline.adc, Ad1836::new(ad1836::Config::default()));
                let source =
                    std::mem::replace(&mut inline.source, Box::new(crate::analog::Silence));
                let comparator = inline.comparator;
                let voices = inline.voice.take().map(|v| v.link);
                Finished {
                    dac,
                    adc,
                    source,
                    comparator,
                    voices,
                }
            }
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        if let Backend::Threaded(t) = &mut self.backend {
            t.dac_tx = None;
            t.adc_tx = None;
            if let Some(v) = &mut t.voice {
                v.tx = None;
            }
            // Workers exit when their queues close; detached handles are fine.
        }
    }
}

impl VoiceSide {
    fn start(
        clock: FrameClock,
        per_frame: usize,
        link: Box<VoiceLink>,
        dac2: SpscRx<Dac2Block>,
        dac2_recycle: SpscTx<Vec<[f64; 2]>>,
    ) -> (Self, SpscRx<VoiceSamples>, SpscTx<VoiceSamples>) {
        let (tx, jobs) = spsc::channel::<VoiceBlock>(DEPTH);
        let (events_recycle, events_free) = spsc::channel::<Vec<VoiceEvent>>(DEPTH * 2);
        let (adc1_tx, adc1_rx) = spsc::channel::<VoiceSamples>(DEPTH * 2);
        let (samples_recycle, samples_free) = spsc::channel::<VoiceSamples>(DEPTH * 2);
        let (cmp_tx, rx_cmp) = spsc::channel::<(u64, Vec<(Time, bool)>)>(DEPTH * 2);
        let (cmp_recycle, cmp_free) = spsc::channel::<Vec<(Time, bool)>>(DEPTH * 2);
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
                    let mut events = block.events;
                    events.clear();
                    let _ = events_recycle.try_send(events);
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
                            if let Some((mut old, _, _)) = cur.take() {
                                old.samples.clear();
                                let _ = dac2_recycle.try_send(old.samples);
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
                    let mut vs = samples_free.try_recv().unwrap_or_else(|()| VoiceSamples {
                        adc1: Vec::with_capacity(BLOCK_FRAMES * per_frame),
                        osc_a: Vec::with_capacity(BLOCK_FRAMES),
                    });
                    vs.adc1.clear();
                    vs.adc1.extend(v.take_adc1());
                    vs.osc_a.clear();
                    average_osc_a(v.osc_a_slice(), per_frame, &mut vs.osc_a);
                    v.clear_osc_a();
                    let mut cmp = cmp_free.try_recv().unwrap_or_default();
                    cmp.clear();
                    cmp.extend(v.take_comparator());
                    drop(v);
                    let upto = block.first + block.n;
                    if adc1_tx.send(vs).is_err() || cmp_tx.send((upto, cmp)).is_err() {
                        return;
                    }
                }
            })
            .expect("spawning the voice worker");
        (
            Self {
                tx: Some(tx),
                events_free,
                rx_cmp,
                cmp_recycle,
                handle: Some(handle),
                link,
                events: Vec::with_capacity(64),
                sent: 0,
                comparator: VecDeque::new(),
                recv: 0,
                delay: clock.half.time_of(FRAME_EDGES * VOICE_DELAY),
            },
            adc1_rx,
            samples_recycle,
        )
    }

    /// Sends the frames up to `upto` (exclusive) with the events queued so far.
    fn send(&mut self, upto: u64) {
        self.drain_cmp();
        if upto <= self.sent {
            return;
        }
        let next_events = self
            .events_free
            .try_recv()
            .unwrap_or_else(|()| Vec::with_capacity(self.events.capacity().max(64)));
        let events = std::mem::replace(&mut self.events, next_events);
        self.events.clear();
        let block = VoiceBlock {
            first: self.sent,
            n: upto - self.sent,
            events,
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

    fn accept_cmp(&mut self, upto: u64, mut cmp: Vec<(Time, bool)>) {
        let d = self.delay;
        self.comparator
            .extend(cmp.drain(..).map(|(t, l)| (t + d, l)));
        self.recv = upto;
        if cmp.capacity() > 0 {
            let _ = self.cmp_recycle.try_send(cmp);
        }
    }

    fn drain_cmp(&mut self) {
        while let Ok((upto, cmp)) = self.rx_cmp.try_recv() {
            self.accept_cmp(upto, cmp);
        }
    }

    fn recv_one(&mut self) {
        let (upto, cmp) = self.rx_cmp.recv().expect("voice worker alive");
        self.accept_cmp(upto, cmp);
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
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn adc_worker(
    clock: FrameClock,
    mut codec: Ad1836,
    mut source: Box<dyn AnalogSource + Send>,
    mut comparator: Comparator,
    jobs: &SpscRx<AdcJob>,
    out: &SpscTx<AdcDone>,
    edges_free: &SpscRx<Vec<(Time, bool)>>,
    voice_adc1: Option<SpscRx<VoiceSamples>>,
    voice_samples_recycle: Option<&SpscTx<VoiceSamples>>,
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
                    codec.set_adc_mask(0x0F);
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
                                if let Ok(mut v) = rx.recv() {
                                    adc1.extend(v.adc1.drain(..));
                                    osc_q.extend(v.osc_a.drain(..));
                                    if let Some(rec) = &voice_samples_recycle {
                                        let _ = rec.try_send(v);
                                    }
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
                let next_edges = edges_free.try_recv().unwrap_or_default();
                let send_edges = std::mem::replace(&mut edges, next_edges);
                edges.clear();
                let done = AdcDone {
                    first,
                    len: count,
                    words,
                    osc_a: osc_frames,
                    comparator: send_edges,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analog::{AnalogInputs, VBIAS};
    use crate::cv::{CvCause, Segment};
    use crate::voices::{AnalogParams, VoiceLinkParams};

    #[derive(Debug, Clone, Copy)]
    struct TestTones {
        dc: f64,
    }

    impl AnalogSource for TestTones {
        fn sample(&mut self, t: Time) -> AnalogInputs {
            let s = t.as_secs();
            let w = |f: f64| (std::f64::consts::TAU * f * s).sin();
            AnalogInputs {
                voice_iv: [0.6f64.mul_add(w(3000.0), VBIAS + self.dc); 2],
                ext_in: [0.5 * w(1000.0) + self.dc, 0.25 * w(5000.0)],
            }
        }
    }

    fn test_clock() -> FrameClock {
        FrameClock {
            origin: Time::from_us(3.0),
            half: ClockDomain::from_hz(12_288_000, 0.0).scaled(2, 1),
            e0: 37,
        }
    }

    fn test_words(h: u64) -> [i32; 6] {
        let h = i32::try_from(h).expect("small");
        std::array::from_fn(|c| {
            let c = i32::try_from(c).expect("small");
            ((h * 9_731 * (c + 1)) % 0x7F_FFFF) - 0x40_0000
        })
    }

    #[test]
    fn dac_batch_is_compact() {
        // Previously ~1928 bytes with per-frame `Option<Registers>`; factored sparsely it is ~416 bytes.
        assert!(
            std::mem::size_of::<DacBatch>() <= 448,
            "DacBatch grew to {} bytes",
            std::mem::size_of::<DacBatch>()
        );
    }

    #[test]
    fn inline_pipeline_matches_threaded_without_voices() {
        use ad1836::{Config, Oversampling, Reg};
        let clock = test_clock();
        for os in [
            Oversampling::X2,
            Oversampling::X4,
            Oversampling::X8,
            Oversampling::X16,
        ] {
            let cfg = Config {
                oversampling: os,
                ..Config::default()
            };
            let codec = Ad1836::new(cfg);
            let mut quiet = *codec.registers();
            quiet.set(Reg::Dac1LVol, 0);
            let n = 5 * BLOCK + 5;

            let run = |inline: bool| {
                let mut p = if inline {
                    Pipeline::start_inline(
                        clock,
                        &codec,
                        Box::new(TestTones { dc: 0.0 }),
                        Comparator::default(),
                        None,
                    )
                } else {
                    Pipeline::start(
                        clock,
                        &codec,
                        Box::new(TestTones { dc: 0.0 }),
                        Comparator::default(),
                        None,
                    )
                };
                assert_eq!(p.is_inline(), inline);
                assert!(!p.has_voices());
                let mut adc = Vec::new();
                let mut out = Vec::new();
                let mut edges = Vec::new();
                for h in 0..n {
                    adc.push(p.adc_words(h));
                    let regs = (h == 5 || h == 21).then_some(quiet);
                    p.frame(h, test_words(h), regs);
                    if h == 20 {
                        p.set_source(Box::new(TestTones { dc: 0.25 }));
                    }
                    if h % BLOCK == 0 {
                        out.extend(p.poll_output());
                    }
                }
                out.extend(p.take_output());
                let known = p.comparator_until(clock.frame_time(n), |t, l| edges.push((t, l)));
                let (done, rest) = p.finish();
                assert_eq!(rest, [] as [(u64, std::vec::Vec<[f64; 6]>); 0]);
                (
                    adc,
                    out,
                    edges,
                    known,
                    done.dac.dac_words(),
                    *done.dac.registers(),
                )
            };

            let threaded = run(false);
            let inline = run(true);
            assert_eq!(inline.0, threaded.0, "adc words {os:?}");
            assert_eq!(inline.1, threaded.1, "dac output {os:?}");
            assert_eq!(inline.3, threaded.3, "comparator known horizon {os:?}");
            let n_known = threaded.2.iter().filter(|e| e.0 <= threaded.3).count();
            assert_eq!(
                &inline.2[..n_known],
                &threaded.2[..n_known],
                "comparator edges {os:?}"
            );
            assert_eq!(inline.4, threaded.4, "final dac words {os:?}");
            assert_eq!(inline.5, threaded.5, "final dac regs {os:?}");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn inline_pipeline_matches_threaded_with_voices() {
        use ad1836::{Config, Reg};
        let clock = test_clock();
        let codec = Ad1836::new(Config::default());
        let mut quiet = *codec.registers();
        quiet.set(Reg::Dac1LVol, 512);
        let os_factor = codec.config().oversampling.factor();
        #[allow(clippy::cast_precision_loss)]
        let fs = clock.half.hz() / (FRAME_EDGES / os_factor as u64) as f64;
        let start = clock.frame_time(0);
        #[allow(clippy::cast_precision_loss)]
        let origin = start.0 as f64;
        let volts = [2.5, 2.0, 4.0, 5.0, -3.0, 0.0, 0.0, 4.5];
        let make_voices = || {
            Box::new(VoiceLink::new(
                VoiceLinkParams {
                    analog: AnalogParams {
                        seed: 11,
                        precision: bluebox_analog::precision::Precision::Fast,
                        ..AnalogParams::default()
                    },
                    block: 128,
                    parallel: false,
                    ..VoiceLinkParams::default()
                },
                origin,
                fs,
                start,
                |_, ch| (Segment::constant(start, volts[usize::from(ch)]), false),
                10e-9,
            ))
        };

        let total_frames = VOICE_DELAY + 4 * BLOCK + 3; // exercises pre-VOICE_DELAY and post-VOICE_DELAY voice return
        let run = |inline: bool| {
            let mut pipe = if inline {
                Pipeline::start_inline(
                    clock,
                    &codec,
                    Box::new(TestTones { dc: 0.0 }),
                    Comparator::default(),
                    Some(make_voices()),
                )
            } else {
                Pipeline::start(
                    clock,
                    &codec,
                    Box::new(TestTones { dc: 0.0 }),
                    Comparator::default(),
                    Some(make_voices()),
                )
            };
            assert!(pipe.has_voices());
            let mut adc = Vec::new();
            let mut osc = Vec::new();
            let mut out = Vec::new();
            let mut cmp = Vec::new();
            let mut horizons = Vec::new();
            for frame_idx in 0..total_frames {
                adc.push(pipe.adc_words(frame_idx));
                osc.push(pipe.analog_osc());
                let now = clock.frame_time(frame_idx);
                if frame_idx == 10 {
                    pipe.voice_event(VoiceEvent::Cv(CvEvent {
                        side: 0,
                        ch: 7,
                        cause: CvCause::Connect,
                        segment: Segment::constant(now, 3.2),
                    }));
                }
                if frame_idx == 11 {
                    pipe.voice_event(VoiceEvent::Cv(CvEvent {
                        side: 0,
                        ch: 7,
                        cause: CvCause::Disconnect,
                        segment: Segment::constant(now, 3.2),
                    }));
                }
                if frame_idx % 4 == 0 {
                    pipe.voice_event(VoiceEvent::Timer(0, now + Time::from_us(2.0), true));
                    pipe.voice_event(VoiceEvent::Timer(0, now + Time::from_us(4.0), false));
                }
                if frame_idx == 30 {
                    pipe.voice_event(VoiceEvent::FourPole(now, true));
                    pipe.voice_event(VoiceEvent::Range(1, now, true));
                }
                let tz = crate::tzfm::TzFrame {
                    f0: [440.0, 550.0],
                    ..crate::tzfm::TzFrame::default()
                };
                pipe.voice_event(VoiceEvent::Tz(tz));
                let regs = (frame_idx == 18).then_some(quiet);
                pipe.frame(frame_idx, test_words(frame_idx), regs);
                if frame_idx % BLOCK == 0 {
                    out.extend(pipe.poll_output());
                    let known = pipe.comparator_until(now, |tc, lvl| cmp.push((tc, lvl)));
                    horizons.push(known);
                }
            }
            let mid_samples = pipe.voices().expect("voices present").samples();
            out.extend(pipe.take_output());
            let (done, rest) = pipe.finish();
            assert_eq!(rest, [] as [(u64, std::vec::Vec<[f64; 6]>); 0]);
            let end_samples = done.voices.expect("voices returned").samples();
            (adc, osc, out, cmp, horizons, mid_samples, end_samples)
        };

        let threaded = run(false);
        let inline = run(true);
        assert_eq!(inline.0, threaded.0, "adc words with voices");
        assert_eq!(inline.1, threaded.1, "analog_osc with voices");
        assert_eq!(inline.2, threaded.2, "dac output with voices");
        assert_eq!(inline.4, threaded.4, "comparator horizons with voices");
        // Every comparator edge up to the final known horizon must match bit-for-bit.
        let final_horizon = *threaded.4.last().unwrap();
        let thr_cmp: Vec<_> = threaded
            .3
            .into_iter()
            .filter(|(t, _)| *t <= final_horizon)
            .collect();
        let inl_cmp: Vec<_> = inline
            .3
            .into_iter()
            .filter(|(t, _)| *t <= final_horizon)
            .collect();
        assert_eq!(inl_cmp, thr_cmp, "voice comparator edges");
        assert_eq!(inline.5, threaded.5, "mid voice samples");
        assert_eq!(inline.6, threaded.6, "final voice samples");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dac1_passthrough_emits_48k_main_and_preserves_oversampled_voices() {
        use ad1836::{Config, Reg};
        let clock = test_clock();
        let mut base_codec = Ad1836::new(Config::default());
        base_codec.set_dac_mask(0x0F);
        base_codec.set_adc_mask(0x03);
        let mut quiet = *base_codec.registers();
        quiet.set(Reg::Dac1LVol, 512);
        let os_factor = base_codec.config().oversampling.factor();
        #[allow(clippy::cast_precision_loss)]
        let fs = clock.half.hz() / (FRAME_EDGES / os_factor as u64) as f64;
        let start = clock.frame_time(0);
        #[allow(clippy::cast_precision_loss)]
        let origin = start.0 as f64;
        let volts = [2.5, 2.0, 4.0, 5.0, -3.0, 0.0, 0.0, 4.5];
        let make_voices = || {
            Box::new(VoiceLink::new(
                VoiceLinkParams {
                    analog: AnalogParams {
                        seed: 19,
                        precision: bluebox_analog::precision::Precision::Fast,
                        ..AnalogParams::default()
                    },
                    block: 128,
                    parallel: false,
                    ..VoiceLinkParams::default()
                },
                origin,
                fs,
                start,
                |_, ch| (Segment::constant(start, volts[usize::from(ch)]), false),
                10e-9,
            ))
        };

        let total_frames = VOICE_DELAY + 3 * BLOCK + 3;
        // Reference 48 kHz DAC1 passthrough voltages for every frame.
        let mut ref_dac = base_codec.clone();
        ref_dac.set_dac1_passthrough(true);
        let mut expected_main = Vec::with_capacity(usize::try_from(total_frames).unwrap());
        for h in 0..total_frames {
            if h == 18 {
                ref_dac.set_registers(&quiet);
            }
            ref_dac.dac_frame(test_words(h));
            drop(ref_dac.dac_out());
            expected_main.push(ref_dac.last_dac1_48k());
        }

        let run = |opts: PipelineOptions| {
            let mut codec = base_codec.clone();
            codec.set_dac1_passthrough(opts.dac1_passthrough);
            let mut pipe = Pipeline::start_with(
                clock,
                &codec,
                Box::new(crate::analog::Silence),
                Comparator::default(),
                Some(make_voices()),
                opts,
            );
            assert_eq!(pipe.is_inline(), opts.inline);
            assert_eq!(pipe.dac1_passthrough(), opts.dac1_passthrough);
            let mut adc = Vec::new();
            let mut osc = Vec::new();
            let mut out = Vec::new();
            let mut cmp = Vec::new();
            let mut horizons = Vec::new();
            for frame_idx in 0..total_frames {
                adc.push(pipe.adc_words(frame_idx));
                osc.push(pipe.analog_osc());
                let now = clock.frame_time(frame_idx);
                if frame_idx % 4 == 0 {
                    pipe.voice_event(VoiceEvent::Timer(0, now + Time::from_us(2.0), true));
                    pipe.voice_event(VoiceEvent::Timer(0, now + Time::from_us(4.0), false));
                }
                let tz = crate::tzfm::TzFrame {
                    f0: [440.0, 550.0],
                    ..crate::tzfm::TzFrame::default()
                };
                pipe.voice_event(VoiceEvent::Tz(tz));
                let regs = (frame_idx == 18).then_some(quiet);
                pipe.frame(frame_idx, test_words(frame_idx), regs);
                if frame_idx % BLOCK == 0 {
                    out.extend(pipe.poll_output());
                    let known = pipe.comparator_until(now, |tc, lvl| cmp.push((tc, lvl)));
                    horizons.push(known);
                }
            }
            let mid_samples = pipe.voices().expect("voices present").samples();
            out.extend(pipe.take_output());
            let (done, rest) = pipe.finish();
            assert_eq!(rest, [] as [(u64, std::vec::Vec<[f64; 6]>); 0]);
            let end_samples = done.voices.expect("voices returned").samples();
            (adc, osc, out, cmp, horizons, mid_samples, end_samples)
        };

        let baseline = run(PipelineOptions {
            inline: false,
            dac1_passthrough: false,
        });
        let threaded_pt = run(PipelineOptions {
            inline: false,
            dac1_passthrough: true,
        });
        let inline_pt = run(PipelineOptions {
            inline: true,
            dac1_passthrough: true,
        });

        // Baseline emits L samples per frame; passthrough emits 1 sample per 48 kHz frame.
        assert!(baseline.2.iter().all(|(_, s)| s.len() == os_factor));
        for (label, res) in [("threaded", &threaded_pt), ("inline", &inline_pt)] {
            assert_eq!(res.2.len(), expected_main.len(), "{label} frame count");
            for ((h, samples), &want_m) in res.2.iter().zip(&expected_main) {
                assert_eq!(
                    samples.len(),
                    1,
                    "{label} frame {h} must emit 1 sample, not L={os_factor}"
                );
                assert_eq!(
                    [samples[0][0].to_bits(), samples[0][1].to_bits()],
                    [want_m[0].to_bits(), want_m[1].to_bits()],
                    "{label} frame {h} main voltage mismatch"
                );
                assert_eq!(
                    &samples[0][2..6],
                    &[0.0; 4],
                    "{label} frame {h} non-main slots must be zero"
                );
            }
            // DAC2 fed oversampled analog voices identically: ADC1, analog_osc, comparator
            // edges, and voice sample counts all match the non-passthrough baseline bit-for-bit.
            assert_eq!(res.0, baseline.0, "{label} adc words must match baseline");
            assert_eq!(res.1, baseline.1, "{label} analog_osc must match baseline");
            assert_eq!(res.4, baseline.4, "{label} comparator horizons");
            let final_horizon = *baseline.4.last().unwrap();
            let base_cmp: Vec<_> = baseline
                .3
                .iter()
                .copied()
                .filter(|(t, _)| *t <= final_horizon)
                .collect();
            let got_cmp: Vec<_> = res
                .3
                .iter()
                .copied()
                .filter(|(t, _)| *t <= final_horizon)
                .collect();
            assert_eq!(got_cmp, base_cmp, "{label} voice comparator edges");
            assert_eq!(res.5, baseline.5, "{label} mid voice samples");
            assert_eq!(res.6, baseline.6, "{label} final voice samples");
            // With adc_mask = 0x03 on Silence, ADC2 (ch 2..4) stays strictly zero.
            assert!(
                res.0.iter().all(|(w, _)| w[2] == 0 && w[3] == 0),
                "{label} ADC2 must stay masked to 0 on Silence"
            );
        }
        // Threaded and inline passthrough match each other bit-for-bit.
        assert_eq!(inline_pt.2, threaded_pt.2, "inline vs threaded passthrough");

        // Switching away from Silence via `set_source` restores ADC2 (0x0F) in both backends.
        for inline in [false, true] {
            let mut codec = base_codec.clone();
            codec.set_dac1_passthrough(true);
            let mut pipe = Pipeline::start_with(
                clock,
                &codec,
                Box::new(crate::analog::Silence),
                Comparator::default(),
                None,
                PipelineOptions {
                    inline,
                    dac1_passthrough: true,
                },
            );
            let n = 4 * BLOCK + 4;
            let mut saw_nonzero_adc2 = false;
            for h in 0..n {
                let (w, _) = pipe.adc_words(h);
                if w[2] != 0 || w[3] != 0 {
                    saw_nonzero_adc2 = true;
                }
                pipe.frame(h, test_words(h), None);
                if h == 10 {
                    pipe.set_source(Box::new(TestTones { dc: 0.3 }));
                }
            }
            let _ = pipe.finish();
            assert!(
                saw_nonzero_adc2,
                "set_source must un-mask ADC2 (inline={inline})"
            );
        }
    }
}
