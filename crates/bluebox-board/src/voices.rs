//! The analog voice board connected to the digital board: the component-level model of
//! [`bluebox_analog`] wired to the CV sample-and-holds, the DSP's timer and flag pins, the
//! PIC's pole-switch pin, codec DAC2 and ADC1, and the comparator into TMR2.
//!
//! # Wiring (both voices alike; left = first 4051 and DSP timer 0, right = second 4051
//! and timer 1)
//!
//! | Source | Path | Voice-chip input |
//! |---|---|---|
//! | S/H channel 0 | hold capacitor, direct | wave shape A (pin 3) |
//! | S/H channel 1 | 47 k / 2200 pF | pulse width A (pin 6) |
//! | S/H channel 2 | direct | wave select (pin 7) |
//! | S/H channel 3 | 47 k / 2200 pF | balance (pin 16) |
//! | S/H channel 4 | 47 k / 2200 pF | filter frequency (pin 22) |
//! | S/H channel 5 | direct | filter modulation (pin 13) |
//! | S/H channel 6 | direct | resonance (pin 17) |
//! | S/H channel 7 | 47 k / 2200 pF | VCA gain (pin 25) |
//! | DSP TMR0 / TMR1 | 8.2 k into the reset 2N3904's base (high discharges) | timing capacitor |
//! | DSP PF6 / PF7 | 74AHCT08 (5 V), 8.2 k into the range 2N3904 | 22 k range branch |
//! | PIC RE1 | 1.5 k into the four pole-switch 2N3904s | 2/4-pole (both voices) |
//! | Codec DAC2 L / R | multiple-feedback reconstruction filter ([`ReconstructionFilter`]), then 47 k (in the voice model) | filter input (pin 15) |
//! | — | I/V converter and inverter (in the voice model) | codec ADC1 L / R |
//! | — | both I/V outputs, 100 k each, LMV331 (in the voice model) | DSP TMR2 |
//!
//! Pan and wave shape B are grounded and pulse width B sits on +5 V analog (the voice
//! model's drawn rail).
//!
//! # Hold capacitors and the RC channels
//!
//! The CV bank ([`crate::cv`]) owns the hold capacitors. The link sets each channel's
//! load ([`pin_load`]) from the voice chip's input current law, so the bank's droop is the
//! chip's. On the four RC channels the link also integrates the 47 k / 2200 pF network in
//! closed form: while the switch is closed the hold node follows the bank's segment and
//! charges the 2200 pF; while it is open the two capacitors share charge through the
//! 47 k (and the pin current drains the 2200 pF). The voltage handed to the voice model
//! is the exact average of the pin voltage over each sample.
//!
//! # Timebase
//!
//! The analog model runs on the codec's oversampled grid: analog sample *j* is the
//! interval between the codec's analog sample instants *j* and *j* + 1, and its rate is
//! the codec's exact rate (crystal offset included). Board times convert to analog
//! seconds without rounding to the grid, so a timer edge 0.37 sample into a sample acts
//! 0.37 sample into it.
//!
//! Samples are queued as their end instants pass ([`VoiceLink::instant`]) and computed
//! by [`VoiceLink::flush`] in chunks of at most [`VoiceLinkParams::block`] samples; the
//! result does not depend on the chunking. On the board every instant is flushed at
//! once, because the codec's ADC and the DSP's TMR2 consume the analog outputs
//! immediately. ASSUMPTION: a comparator edge therefore reaches the DSP up to one
//! analog sample late (its time stamp is exact).
//!
//! # Threads
//!
//! Each voice depends only on its own S/H channels, timer, range switch and DAC2
//! channel (and the shared pole switch), so a chunk of [`PARALLEL_MIN`] samples or more
//! computes the right voice, its channels included, on a persistent helper thread while
//! the calling thread computes the left one; the comparator then takes both outputs in
//! sample order. The threads hand chunks over by spinning briefly ([`SPIN`]) before
//! they park, as chunks follow each other closely. The results are those of running
//! everything on one thread.

use bluebox_math::Det as _;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use bluebox_analog::board::AnalogBoard;
use bluebox_analog::comparator::{Comparator, LogicEdge};
use bluebox_analog::cv::CvPin;
use bluebox_analog::linalg::{Discretised, Matrix};
use bluebox_analog::physics::{fast_exp, fast_exp_m1};
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{
    OscQuality, Probes, StagedBlock, Supplies, Voice, VoiceOutput, process_pair_split_with,
    stage_pair_split_with,
};

use crate::cv::{CvCause, CvEvent, CvLoad, Segment, Side};
use crate::time::{TICK_HZ, Time};
use crate::tzfm::{TzFrame, TzSample, TzUpsampler};

/// Analog board parameters (component draw, temperature, noise, self-heating).
///
/// The sample rate is not taken from here: the link always runs the voices at the
/// codec's oversampled rate.
pub use bluebox_analog::board::BoardParams as AnalogParams;

/// Parameters of the link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceLinkParams {
    /// The analog board.
    pub analog: AnalogParams,
    /// Most samples handed to the analog model in one call.
    pub block: usize,
    /// Oscillator core of the FM/TZFM add-on on converter A ([`crate::tzfm`]):
    /// the component-level circuit (default) or the ideal phase core.
    pub tz_core: TzCore,
    /// When `true` (default), FM destinations 69–74 run through zero; when `false`,
    /// frequency clamps at 0 Hz (non-thru-zero linear FM).
    pub tz_thru_zero: bool,
    /// When `true` (default), the right analog voice runs on a helper thread in parallel
    /// with the left voice. Set `false` when multiple boards already run in parallel
    /// (polyphony) to avoid thread oversubscription.
    pub parallel: bool,
    /// How finely the analog oscillators and their modulation are stepped inside each
    /// voice sample ([`OscQuality`]): the realtime setting (default, the plugin's only
    /// one) or the most accurate reference setting, for tests and offline studies.
    pub osc_quality: OscQuality,
}

impl Default for VoiceLinkParams {
    fn default() -> Self {
        Self {
            analog: AnalogParams::default(),
            block: 64,
            tz_core: TzCore::Circuit,
            tz_thru_zero: true,
            parallel: true,
            osc_quality: OscQuality::Standard,
        }
    }
}

/// Voice-chip input fed by each S/H channel, and whether a 47 k / 2200 pF network sits
/// between the hold capacitor and the pin.
pub const CHANNEL_PINS: [(CvPin, bool); 8] = [
    (CvPin::WaveShapeA, false),
    (CvPin::PulseWidthA, true),
    (CvPin::WaveSelect, false),
    (CvPin::Balance, true),
    (CvPin::Frequency, true),
    (CvPin::FilterMod, false),
    (CvPin::Resonance, false),
    (CvPin::Gain, true),
];

/// Series resistor of the CV smoothing networks, Ω. ASSUMPTION: nominal values; the
/// 74HC4051's on-resistance is neglected next to it while the channel is connected.
pub const R_SMOOTH: f64 = 47e3;
/// Shunt capacitor of the CV smoothing networks, F.
pub const C_SMOOTH: f64 = 2200e-12;

/// A hold-capacitor load equivalent to a pin whose input current is
/// `i(v) = i0 + g·v` (the voice model's law is affine in the pin voltage away from the
/// clamp diodes). Pins with zero or negative slope are loaded with the current at 2.5 V
/// through 10 TΩ, which is the same current to within 3 % per volt.
#[must_use]
pub fn pin_load(current: impl Fn(f64) -> f64) -> CvLoad {
    let i0 = current(0.0);
    let g = current(1.0) - i0;
    if g > 1e-15 {
        CvLoad {
            r_ohms: 1.0 / g,
            v_th: -i0 / g,
        }
    } else {
        let r = 1e13;
        CvLoad {
            r_ohms: r,
            v_th: 2.5 - current(2.5) * r,
        }
    }
}

/// `(eˣ, eˣ − 1)` for the few exponents a channel meets sample after sample (the
/// sample length over its time constants), remembered: the values are exactly those of
/// `x.det_exp()` and `x.det_exp_m1()`.
#[derive(Debug, Clone, Default)]
struct ExpMemo {
    keys: [u64; MEMO],
    vals: [(f64, f64); MEMO],
    len: usize,
    next: usize,
    fast: bool,
}

/// Exponents an [`ExpMemo`] remembers.
const MEMO: usize = 8;

impl ExpMemo {
    #[inline]
    fn get(&mut self, x: f64) -> (f64, f64) {
        if self.fast {
            return fast_exp_pair(x);
        }
        let key = x.to_bits();
        if let Some(i) = self.keys[..self.len].iter().position(|&k| k == key) {
            return self.vals[i];
        }
        let v = (x.det_exp(), x.det_exp_m1());
        let i = if self.len < MEMO {
            self.len += 1;
            self.len - 1
        } else {
            self.next = (self.next + 1) % MEMO;
            self.next
        };
        self.keys[i] = key;
        self.vals[i] = v;
        v
    }

    fn exp(&mut self, x: f64) -> f64 {
        self.get(x).0
    }

    fn exp_m1(&mut self, x: f64) -> f64 {
        self.get(x).1
    }
}

/// Fast `(eˣ, eˣ − 1)` without `libm` calls or memo lookup, for `Precision::Fast`.
#[inline]
fn fast_exp_pair(x: f64) -> (f64, f64) {
    let em1 = fast_exp_m1(x);
    (1.0 + em1, em1)
}

/// [`Segment::rebased`] using [`fast_exp`] for `Precision::Fast`.
#[inline]
fn rebased_fast(s: &Segment, t1: Time) -> Segment {
    if t1 <= s.t0 {
        return *s;
    }
    let d = (t1 - s.t0).as_secs();
    Segment {
        t0: t1,
        a: s.a + s.b * d,
        b: s.b,
        terms: s.terms.map(|(c, tau)| {
            if c == 0.0 && tau > 0.0 {
                (c, tau)
            } else {
                (c * fast_exp(-d / tau), tau)
            }
        }),
    }
}

/// [`Segment::rebased`] using `m` for exponentials, skipping absent terms (`c = 0`).
fn rebased_memo(s: &Segment, t1: Time, m: &mut ExpMemo) -> Segment {
    if t1 <= s.t0 {
        return *s;
    }
    let d = (t1 - s.t0).as_secs();
    Segment {
        t0: t1,
        a: s.a + s.b * d,
        b: s.b,
        terms: s.terms.map(|(c, tau)| {
            if c == 0.0 && tau > 0.0 {
                (c, tau)
            } else {
                (c * m.exp(-d / tau), tau)
            }
        }),
    }
}

/// [`Segment::at`] `d` seconds after the segment's start.
fn value_after(s: &Segment, d: f64, m: &mut ExpMemo) -> f64 {
    s.terms
        .iter()
        .filter(|&&(c, _)| c != 0.0)
        .fold(s.a + s.b * d, |v, &(c, tau)| v + c * m.exp(-d / tau))
}

/// `∫₀ᵈ s(σ) dσ` for a segment rebased to the start of the interval (σ in seconds).
fn integral(s: &Segment, d: f64, m: &mut ExpMemo) -> f64 {
    s.terms
        .iter()
        .filter(|&&(c, _)| c != 0.0)
        .fold(s.a * d + 0.5 * s.b * d * d, |acc, &(c, tau)| {
            acc - c * tau * m.exp_m1(-d / tau)
        })
}

#[allow(clippy::many_single_char_names)]
/// First-order low-pass `v̇ = (w − v)/τ` driven by `w = s + offset` (segment rebased to
/// the interval start) from `v0` over `d` seconds: `(v(d), ∫₀ᵈ v)`.
fn lowpass(s: &Segment, offset: f64, v0: f64, tau: f64, d: f64, m: &mut ExpMemo) -> (f64, f64) {
    let a = s.a + offset;
    let b = s.b;
    let mut p0 = a - b * tau;
    let mut end = b.mul_add(d - tau, a);
    let mut area = a * d + b * (0.5 * d * d - tau * d);
    for &(c, ti) in s.terms.iter().filter(|&&(c, _)| c != 0.0) {
        let ti = if ((ti - tau) / tau).abs() < 1e-9 {
            ti * (1.0 + 1e-6)
        } else {
            ti
        };
        let k = c * ti / (ti - tau);
        let (e, em1) = m.get(-d / ti);
        p0 += k;
        end += k * e;
        area -= k * ti * em1;
    }
    let hom = v0 - p0;
    let (e, em1) = m.get(-d / tau);
    (hom.mul_add(e, end), area - hom * tau * em1)
}

#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
/// Two capacitors `c_h` (at `v_h`) and `c_f` (at `v_f`) joined by `r`, with a constant
/// current `i` drawn from the `c_f` node, after `d` seconds: `(v_h, v_f, ∫₀ᵈ v_f)`.
fn share(
    v_h: f64,
    v_f: f64,
    i: f64,
    c_h: f64,
    c_f: f64,
    r: f64,
    d: f64,
    m: &mut ExpMemo,
) -> (f64, f64, f64) {
    let ct = c_h + c_f;
    let tau = r * c_h * c_f / ct;
    let q0 = c_h.mul_add(v_h, c_f * v_f);
    let d0 = v_h - v_f;
    let d_inf = i * tau / c_f;
    let (e, em1) = m.get(-d / tau);
    let dd = (d0 - d_inf).mul_add(e, d_inf);
    let q = i.mul_add(-d, q0);
    let vf = c_h.mul_add(-dd, q) / ct;
    let q_area = q0 * d - 0.5 * i * d * d;
    let d_area = d_inf * d - (d0 - d_inf) * tau * em1;
    (vf + dd, vf, c_h.mul_add(-d_area, q_area) / ct)
}

/// One S/H channel as the voice chip sees it.
#[derive(Debug, Clone)]
struct PinChannel {
    pin: CvPin,
    rc: bool,
    /// The hold capacitor's current segment (from the CV bank).
    seg: Segment,
    connected: bool,
    pending: VecDeque<CvEvent>,
    /// RC channels: hold-node voltage while the switch is open.
    v_h: f64,
    /// RC channels: pin-node (2200 pF) voltage.
    v_f: f64,
    /// Average pin voltage over the last sample.
    last: f64,
    memo: ExpMemo,
}

impl PinChannel {
    fn new(pin: CvPin, rc: bool, seg: Segment, connected: bool, t: Time) -> Self {
        let v = seg.at(t);
        Self {
            pin,
            rc,
            seg,
            connected,
            pending: VecDeque::new(),
            v_h: v,
            v_f: v,
            last: v,
            memo: ExpMemo::default(),
        }
    }

    fn apply(&mut self, e: &CvEvent) {
        self.seg = e.segment;
        match e.cause {
            CvCause::Connect => self.connected = true,
            CvCause::Disconnect => {
                self.connected = false;
                self.v_h = e.segment.at(e.segment.t0);
            }
            CvCause::Source | CvCause::Load => {}
        }
    }

    /// `∫ v_pin` over `[s0, s1)`.
    fn integrate(&mut self, s0: Time, s1: Time, current: &impl Fn(f64) -> f64, c_h: f64) -> f64 {
        let d = (s1 - s0).as_secs();
        if !self.rc {
            let seg = rebased_memo(&self.seg, s0, &mut self.memo);
            self.seg = seg;
            return integral(&seg, d, &mut self.memo);
        }
        let i = current(self.v_f);
        if self.connected {
            let seg = rebased_memo(&self.seg, s0, &mut self.memo);
            self.seg = seg;
            let tau = R_SMOOTH * C_SMOOTH;
            let (v, area) = lowpass(&seg, -i * R_SMOOTH, self.v_f, tau, d, &mut self.memo);
            self.v_f = v;
            self.v_h = value_after(&seg, d, &mut self.memo);
            area
        } else {
            let m = &mut self.memo;
            let (vh, vf, area) = share(self.v_h, self.v_f, i, c_h, C_SMOOTH, R_SMOOTH, d, m);
            self.v_h = vh;
            self.v_f = vf;
            area
        }
    }

    /// Average pin voltage over `[ta, tb)`.
    fn sample(&mut self, ta: Time, tb: Time, current: &impl Fn(f64) -> f64, c_h: f64) -> f64 {
        let mut s0 = ta;
        let mut area = 0.0;
        loop {
            while let Some(e) = self.pending.front().filter(|e| e.segment.t0 <= s0) {
                let e = *e;
                self.pending.pop_front();
                self.apply(&e);
            }
            let s1 = self.pending.front().map_or(tb, |e| e.segment.t0.min(tb));
            if s1 > s0 {
                area += self.integrate(s0, s1, current, c_h);
            }
            if s1 >= tb {
                break;
            }
            s0 = s1;
        }
        let d = (tb - ta).as_secs();
        self.last = if d > 0.0 { area / d } else { self.value(tb) };
        self.last
    }

    /// Samples all spans in `spans` into `out`, splitting around queued CV events so every
    /// event-free run uses the fast hoisted path. When `fast_stride > 1` (`Precision::Fast`),
    /// smooth exponential/RC runs advance at frame rate (`fast_stride` spans per closed-form
    /// step) with exact integral-conserving linear interpolation across each macro-span.
    ///
    /// Returns `Some(v)` when the entire chunk is constant at `v` (skipping writes to `out`
    /// so the caller can pass `Signal::Const(v)`), or `None` when `out` has been populated
    /// with `spans.len()` per-sample values.
    fn sample_chunk(
        &mut self,
        spans: &[(Time, Time)],
        voice: &Voice,
        c_h: f64,
        fast_stride: usize,
        out: &mut Vec<f64>,
    ) -> Option<f64> {
        out.clear();
        let n = spans.len();
        if n == 0 {
            return Some(self.last);
        }
        let ta0 = spans[0].0;
        while let Some(e) = self.pending.front().filter(|e| e.segment.t0 <= ta0) {
            let e = *e;
            self.pending.pop_front();
            self.apply(&e);
        }
        let next_ev = self.pending.front().map_or(Time::MAX, |e| e.segment.t0);
        if spans[n - 1].1 <= next_ev {
            return self.sample_event_free(spans, voice, c_h, fast_stride, true, out);
        }
        let mut idx = 0;
        let pin = self.pin;
        while idx < n {
            if idx > 0 {
                let ta = spans[idx].0;
                while let Some(e) = self.pending.front().filter(|e| e.segment.t0 <= ta) {
                    let e = *e;
                    self.pending.pop_front();
                    self.apply(&e);
                }
            }
            let next_ev = self.pending.front().map_or(Time::MAX, |e| e.segment.t0);
            // Count consecutive spans strictly before `next_ev` (their end <= next_ev).
            let mut run_end = idx;
            while run_end < n && spans[run_end].1 <= next_ev {
                run_end += 1;
            }
            if run_end > idx {
                let _ = self.sample_event_free(
                    &spans[idx..run_end],
                    voice,
                    c_h,
                    fast_stride,
                    false,
                    out,
                );
                idx = run_end;
            } else {
                // Single straddling span where an event lands inside `(ta, tb)`.
                let (sa, sb) = spans[idx];
                let v = self.sample(sa, sb, &|v| voice.cv_pin_current(pin, v), c_h);
                out.push(v);
                idx += 1;
            }
        }
        None
    }

    /// Fast hoisted sampling over a non-empty slice of spans containing no CV events.
    ///
    /// When `whole_chunk` is `true` and the voltage is constant across the entire slice,
    /// returns `Some(v)` without writing to `out`.
    #[allow(clippy::many_single_char_names, clippy::too_many_lines)]
    fn sample_event_free(
        &mut self,
        spans: &[(Time, Time)],
        voice: &Voice,
        c_h: f64,
        fast_stride: usize,
        whole_chunk: bool,
        out: &mut Vec<f64>,
    ) -> Option<f64> {
        type RcExpStep = ((f64, f64), [(f64, f64); 2], [(f64, f64); 2]);
        let t0 = spans[0].0;
        let pin = self.pin;
        let stride = fast_stride.max(1);
        // Fast path: no events during the entire slice!
        if !self.rc {
            let mut seg = if stride > 1 {
                rebased_fast(&self.seg, t0)
            } else {
                rebased_memo(&self.seg, t0, &mut self.memo)
            };
            let t_active = [seg.terms[0].0 != 0.0, seg.terms[1].0 != 0.0];
            if !t_active[0] && !t_active[1] {
                // Pure constant / linear ramp: zero exponentials or memo lookups.
                let a = seg.a;
                let b = seg.b;
                let base_t0 = seg.t0;
                if b == 0.0 {
                    self.last = a;
                    if let Some(&(ta, _)) = spans.last()
                        && ta > base_t0
                    {
                        seg.t0 = ta;
                    }
                    self.seg = seg;
                    if whole_chunk {
                        return Some(a);
                    }
                    out.resize(out.len() + spans.len(), a);
                    return None;
                }
                for &(ta, tb) in spans {
                    let d = (tb - ta).as_secs();
                    let off = (ta - base_t0).as_secs();
                    self.last = if d > 0.0 {
                        b.mul_add(0.5f64.mul_add(d, off), a)
                    } else {
                        b.mul_add((tb - base_t0).as_secs(), a)
                    };
                    out.push(self.last);
                }
                if let Some(&(ta, _)) = spans.last()
                    && ta > base_t0
                {
                    seg.a = b.mul_add((ta - base_t0).as_secs(), a);
                    seg.t0 = ta;
                }
                self.seg = seg;
                return None;
            }
            if stride > 1 {
                // Event-free direct hold-cap droop (`tau ~ seconds`): step the entire slice
                // in one closed-form fast-exp macro-span with exact integral-conserving ramp.
                let m = spans.len();
                let mut a = seg.a;
                let b = seg.b;
                let mut c0 = seg.terms[0].0;
                let tau0 = seg.terms[0].1;
                let mut c1 = seg.terms[1].0;
                let tau1 = seg.terms[1].1;
                let mut cur_t = seg.t0;
                let ta = spans[0].0;
                let tb = spans[m - 1].1;
                let d = (tb - ta).as_secs();
                let mut const_out = None;
                if d > 0.0 {
                    if ta > cur_t {
                        let step = (ta - cur_t).as_secs();
                        a = b.mul_add(step, a);
                        if t_active[0] {
                            c0 *= fast_exp(-step / tau0);
                        }
                        if t_active[1] {
                            c1 *= fast_exp(-step / tau1);
                        }
                        cur_t = ta;
                    }
                    let v0 = a + c0 + c1;
                    let mut area = d * (0.5 * b).mul_add(d, a);
                    let mut v1 = b.mul_add(d, a);
                    if t_active[0] {
                        let (e, em1) = fast_exp_pair(-d / tau0);
                        area -= c0 * tau0 * em1;
                        v1 += c0 * e;
                    }
                    if t_active[1] {
                        let (e, em1) = fast_exp_pair(-d / tau1);
                        area -= c1 * tau1 * em1;
                        v1 += c1 * e;
                    }
                    let avg = area / d;
                    if m == 1 || (v1 - v0).abs() < 1e-10 {
                        self.last = avg;
                        if whole_chunk {
                            const_out = Some(avg);
                        } else {
                            out.resize(out.len() + m, avg);
                        }
                    } else {
                        #[allow(clippy::cast_precision_loss)]
                        let mf = m as f64;
                        let dv = (v1 - v0) / mf;
                        let base = avg - 0.5 * (mf - 1.0) * dv;
                        out.reserve(m);
                        for j in 0..m {
                            #[allow(clippy::cast_precision_loss)]
                            out.push((j as f64).mul_add(dv, base));
                        }
                        self.last = *out.last().unwrap_or(&avg);
                    }
                } else {
                    let off = (tb - cur_t).as_secs();
                    let mut v = b.mul_add(off, a);
                    if t_active[0] {
                        v += c0 * fast_exp(-off / tau0);
                    }
                    if t_active[1] {
                        v += c1 * fast_exp(-off / tau1);
                    }
                    self.last = v;
                    if whole_chunk {
                        const_out = Some(v);
                    } else {
                        out.resize(out.len() + m, v);
                    }
                }
                seg.t0 = cur_t;
                seg.a = a;
                seg.terms[0].0 = c0;
                seg.terms[1].0 = c1;
                self.seg = seg;
                return const_out;
            }
            // Active exponential terms: a rational ClockDomain produces at most two
            // adjacent integer tick counts per chunk, so a 2-slot register cache keeps
            // the entire 64-sample chunk free of `ExpMemo` searches and `exp` calls.
            let mut a = seg.a;
            let b = seg.b;
            let mut c0 = seg.terms[0].0;
            let tau0 = seg.terms[0].1;
            let mut c1 = seg.terms[1].0;
            let tau1 = seg.terms[1].1;
            let mut cur_t = seg.t0;
            let mut d_bits = [u64::MAX; 2];
            let mut e_c = [[(1.0, 0.0); 2]; 2];
            let mut slot_next = 0usize;
            for &(ta, tb) in spans {
                let d = (tb - ta).as_secs();
                if d > 0.0 {
                    if ta > cur_t {
                        let step = (ta - cur_t).as_secs();
                        let sb = step.to_bits();
                        let sidx = if sb == d_bits[0] {
                            0
                        } else if sb == d_bits[1] {
                            1
                        } else {
                            let k = slot_next;
                            slot_next ^= 1;
                            d_bits[k] = sb;
                            if t_active[0] {
                                e_c[k][0] = self.memo.get(-step / tau0);
                            }
                            if t_active[1] {
                                e_c[k][1] = self.memo.get(-step / tau1);
                            }
                            k
                        };
                        a = b.mul_add(step, a);
                        if t_active[0] {
                            c0 *= e_c[sidx][0].0;
                        }
                        if t_active[1] {
                            c1 *= e_c[sidx][1].0;
                        }
                        cur_t = ta;
                    }
                    let db = d.to_bits();
                    let didx = if db == d_bits[0] {
                        0
                    } else if db == d_bits[1] {
                        1
                    } else {
                        let k = slot_next;
                        slot_next ^= 1;
                        d_bits[k] = db;
                        if t_active[0] {
                            e_c[k][0] = self.memo.get(-d / tau0);
                        }
                        if t_active[1] {
                            e_c[k][1] = self.memo.get(-d / tau1);
                        }
                        k
                    };
                    let mut area = d * (0.5 * b).mul_add(d, a);
                    if t_active[0] {
                        area -= c0 * tau0 * e_c[didx][0].1;
                    }
                    if t_active[1] {
                        area -= c1 * tau1 * e_c[didx][1].1;
                    }
                    self.last = area / d;
                } else {
                    let off = (tb - cur_t).as_secs();
                    let mut v = b.mul_add(off, a);
                    if t_active[0] {
                        v += c0 * self.memo.exp(-off / tau0);
                    }
                    if t_active[1] {
                        v += c1 * self.memo.exp(-off / tau1);
                    }
                    self.last = v;
                }
                out.push(self.last);
            }
            seg.t0 = cur_t;
            seg.a = a;
            seg.terms[0].0 = c0;
            seg.terms[1].0 = c1;
            self.seg = seg;
            return None;
        }
        if !self.connected {
            let ct = c_h + C_SMOOTH;
            let tau = R_SMOOTH * c_h * C_SMOOTH / ct;
            let mut v_h = self.v_h;
            let mut v_f = self.v_f;
            if stride > 1 {
                // Once hold and smoothing caps have equilibrated (`|v_h - v_f - d_inf| < 1e-5`),
                // the voltage moves almost purely linearly with the slow pin-current droop, so the
                // whole slice can advance in one closed-form step instead of 8 macro-steps.
                let cur0 = voice.cv_pin_current(pin, v_f);
                let d_inf0 = cur0 * tau / C_SMOOTH;
                let step_stride = if (v_h - v_f - d_inf0).abs() < 1e-5 {
                    spans.len()
                } else {
                    (stride * 2).max(16)
                };
                let mut i = 0;
                while i < spans.len() {
                    let end = (i + step_stride).min(spans.len());
                    let m = end - i;
                    let whole_step = whole_chunk && i == 0 && end == spans.len();
                    let d = (spans[end - 1].1 - spans[i].0).as_secs();
                    if d > 0.0 {
                        let v0 = v_f;
                        let (e, em1) = fast_exp_pair(-d / tau);
                        let cur = voice.cv_pin_current(pin, v_f);
                        let q0 = c_h.mul_add(v_h, C_SMOOTH * v_f);
                        let d0 = v_h - v_f;
                        let d_inf = cur * tau / C_SMOOTH;
                        let dd = (d0 - d_inf).mul_add(e, d_inf);
                        let q = cur.mul_add(-d, q0);
                        let vf = c_h.mul_add(-dd, q) / ct;
                        let q_area = q0 * d - 0.5 * cur * d * d;
                        let d_area = d_inf * d - (d0 - d_inf) * tau * em1;
                        let avg = (c_h.mul_add(-d_area, q_area) / ct) / d;
                        v_h = vf + dd;
                        v_f = vf;
                        if m == 1 || (vf - v0).abs() < 1e-10 {
                            self.last = avg;
                            if whole_step {
                                self.v_h = v_h;
                                self.v_f = v_f;
                                return Some(avg);
                            }
                            out.resize(out.len() + m, avg);
                        } else {
                            #[allow(clippy::cast_precision_loss)]
                            let mf = m as f64;
                            let dv = (vf - v0) / mf;
                            let base = avg - 0.5 * (mf - 1.0) * dv;
                            out.reserve(m);
                            for j in 0..m {
                                #[allow(clippy::cast_precision_loss)]
                                out.push((j as f64).mul_add(dv, base));
                            }
                            self.last = *out.last().unwrap_or(&avg);
                        }
                    } else {
                        self.last = v_f;
                        if whole_step {
                            self.v_h = v_h;
                            self.v_f = v_f;
                            return Some(v_f);
                        }
                        out.resize(out.len() + m, v_f);
                    }
                    i = end;
                }
                self.v_h = v_h;
                self.v_f = v_f;
                return None;
            }
            let mut d_bits = [u64::MAX; 2];
            let mut e_c = [(1.0, 0.0); 2];
            let mut slot_next = 0usize;
            for &(ta, tb) in spans {
                let d = (tb - ta).as_secs();
                if d > 0.0 {
                    let bits = d.to_bits();
                    let (e, em1) = if bits == d_bits[0] {
                        e_c[0]
                    } else if bits == d_bits[1] {
                        e_c[1]
                    } else {
                        let k = slot_next;
                        slot_next ^= 1;
                        d_bits[k] = bits;
                        e_c[k] = self.memo.get(-d / tau);
                        e_c[k]
                    };
                    let i = voice.cv_pin_current(pin, v_f);
                    let q0 = c_h.mul_add(v_h, C_SMOOTH * v_f);
                    let d0 = v_h - v_f;
                    let d_inf = i * tau / C_SMOOTH;
                    let dd = (d0 - d_inf).mul_add(e, d_inf);
                    let q = i.mul_add(-d, q0);
                    let vf = c_h.mul_add(-dd, q) / ct;
                    let q_area = q0 * d - 0.5 * i * d * d;
                    let d_area = d_inf * d - (d0 - d_inf) * tau * em1;
                    let area = c_h.mul_add(-d_area, q_area) / ct;
                    v_h = vf + dd;
                    v_f = vf;
                    self.last = area / d;
                } else {
                    self.last = v_f;
                }
                out.push(self.last);
            }
            self.v_h = v_h;
            self.v_f = v_f;
            return None;
        }
        // Connected RC channel with no mid-chunk events.
        let tau = R_SMOOTH * C_SMOOTH;
        let mut seg = if stride > 1 {
            rebased_fast(&self.seg, t0)
        } else {
            rebased_memo(&self.seg, t0, &mut self.memo)
        };
        let t_active = [seg.terms[0].0 != 0.0, seg.terms[1].0 != 0.0];
        let mut a_seg = seg.a;
        let b = seg.b;
        let mut c0 = seg.terms[0].0;
        let tau0_raw = seg.terms[0].1;
        let tau0_lp = if ((tau0_raw - tau) / tau).abs() < 1e-9 {
            tau0_raw * (1.0 + 1e-6)
        } else {
            tau0_raw
        };
        let mut c1 = seg.terms[1].0;
        let tau1_raw = seg.terms[1].1;
        let tau1_lp = if ((tau1_raw - tau) / tau).abs() < 1e-9 {
            tau1_raw * (1.0 + 1e-6)
        } else {
            tau1_raw
        };
        let mut cur_t = seg.t0;
        if stride > 1 {
            let step_stride = (stride * 2).max(16);
            let mut i = 0;
            let mut const_out = None;
            while i < spans.len() {
                let end = (i + step_stride).min(spans.len());
                let m = end - i;
                let whole_step = whole_chunk && i == 0 && end == spans.len();
                let ta = spans[i].0;
                let tb = spans[end - 1].1;
                let d = (tb - ta).as_secs();
                if d > 0.0 {
                    if ta > cur_t {
                        let step = (ta - cur_t).as_secs();
                        a_seg = b.mul_add(step, a_seg);
                        if t_active[0] {
                            c0 *= fast_exp(-step / tau0_raw);
                        }
                        if t_active[1] {
                            c1 *= fast_exp(-step / tau1_raw);
                        }
                        cur_t = ta;
                    }
                    let v0 = self.v_f;
                    let (e_tau, em1_tau) = fast_exp_pair(-d / tau);
                    let cur = voice.cv_pin_current(pin, self.v_f);
                    let a = a_seg - cur * R_SMOOTH;
                    let mut p0 = a - b * tau;
                    let mut end_v = b.mul_add(d - tau, a);
                    let mut area = a * d + b * (0.5 * d * d - tau * d);
                    let mut vh = b.mul_add(d, a_seg);
                    if t_active[0] {
                        let k = c0 * tau0_lp / (tau0_lp - tau);
                        let (e_raw0, em1_raw0) = fast_exp_pair(-d / tau0_raw);
                        let (et, em1t) = if tau0_lp.to_bits() == tau0_raw.to_bits() {
                            (e_raw0, em1_raw0)
                        } else {
                            fast_exp_pair(-d / tau0_lp)
                        };
                        p0 += k;
                        end_v += k * et;
                        area -= k * tau0_lp * em1t;
                        vh += c0 * e_raw0;
                    }
                    if t_active[1] {
                        let k = c1 * tau1_lp / (tau1_lp - tau);
                        let (e_raw1, em1_raw1) = fast_exp_pair(-d / tau1_raw);
                        let (et, em1t) = if tau1_lp.to_bits() == tau1_raw.to_bits() {
                            (e_raw1, em1_raw1)
                        } else {
                            fast_exp_pair(-d / tau1_lp)
                        };
                        p0 += k;
                        end_v += k * et;
                        area -= k * tau1_lp * em1t;
                        vh += c1 * e_raw1;
                    }
                    let hom = self.v_f - p0;
                    let vf = hom.mul_add(e_tau, end_v);
                    self.v_f = vf;
                    self.v_h = vh;
                    let avg = (area - hom * tau * em1_tau) / d;
                    if m == 1 || (vf - v0).abs() < 1e-10 {
                        self.last = avg;
                        if whole_step {
                            const_out = Some(avg);
                            break;
                        }
                        out.resize(out.len() + m, avg);
                    } else {
                        #[allow(clippy::cast_precision_loss)]
                        let mf = m as f64;
                        let dv = (vf - v0) / mf;
                        let base = avg - 0.5 * (mf - 1.0) * dv;
                        out.reserve(m);
                        for j in 0..m {
                            #[allow(clippy::cast_precision_loss)]
                            out.push((j as f64).mul_add(dv, base));
                        }
                        self.last = *out.last().unwrap_or(&avg);
                    }
                } else {
                    self.last = self.v_f;
                    if whole_step {
                        const_out = Some(self.v_f);
                        break;
                    }
                    out.resize(out.len() + m, self.v_f);
                }
                i = end;
            }
            seg.t0 = cur_t;
            seg.a = a_seg;
            seg.terms[0].0 = c0;
            seg.terms[1].0 = c1;
            self.seg = seg;
            return const_out;
        }
        let mut d_bits = [u64::MAX; 2];
        let mut e_tau_c = [(1.0, 0.0); 2];
        let mut e_raw_c = [[(1.0, 0.0); 2]; 2];
        let mut e_lp_c = [[(1.0, 0.0); 2]; 2];
        let mut slot_next = 0usize;
        let mut lookup = |memo: &mut ExpMemo, step: f64| -> RcExpStep {
            let bits = step.to_bits();
            let k = if bits == d_bits[0] {
                0
            } else if bits == d_bits[1] {
                1
            } else {
                let k = slot_next;
                slot_next ^= 1;
                d_bits[k] = bits;
                e_tau_c[k] = memo.get(-step / tau);
                if t_active[0] {
                    e_raw_c[k][0] = memo.get(-step / tau0_raw);
                    e_lp_c[k][0] = if tau0_lp.to_bits() == tau0_raw.to_bits() {
                        e_raw_c[k][0]
                    } else {
                        memo.get(-step / tau0_lp)
                    };
                }
                if t_active[1] {
                    e_raw_c[k][1] = memo.get(-step / tau1_raw);
                    e_lp_c[k][1] = if tau1_lp.to_bits() == tau1_raw.to_bits() {
                        e_raw_c[k][1]
                    } else {
                        memo.get(-step / tau1_lp)
                    };
                }
                k
            };
            (e_tau_c[k], e_raw_c[k], e_lp_c[k])
        };
        for &(ta, tb) in spans {
            let d = (tb - ta).as_secs();
            if d > 0.0 {
                if ta > cur_t {
                    let step = (ta - cur_t).as_secs();
                    let (_, e_raw, _) = lookup(&mut self.memo, step);
                    a_seg = b.mul_add(step, a_seg);
                    if t_active[0] {
                        c0 *= e_raw[0].0;
                    }
                    if t_active[1] {
                        c1 *= e_raw[1].0;
                    }
                    cur_t = ta;
                }
                let ((e_tau, em1_tau), e_raw, e_lp) = lookup(&mut self.memo, d);
                let i = voice.cv_pin_current(pin, self.v_f);
                let a = a_seg - i * R_SMOOTH;
                let mut p0 = a - b * tau;
                let mut end = b.mul_add(d - tau, a);
                let mut area = a * d + b * (0.5 * d * d - tau * d);
                let mut vh = b.mul_add(d, a_seg);
                if t_active[0] {
                    let k = c0 * tau0_lp / (tau0_lp - tau);
                    let (et, em1t) = e_lp[0];
                    p0 += k;
                    end += k * et;
                    area -= k * tau0_lp * em1t;
                    vh += c0 * e_raw[0].0;
                }
                if t_active[1] {
                    let k = c1 * tau1_lp / (tau1_lp - tau);
                    let (et, em1t) = e_lp[1];
                    p0 += k;
                    end += k * et;
                    area -= k * tau1_lp * em1t;
                    vh += c1 * e_raw[1].0;
                }
                let hom = self.v_f - p0;
                self.v_f = hom.mul_add(e_tau, end);
                self.v_h = vh;
                let total_area = area - hom * tau * em1_tau;
                self.last = total_area / d;
            } else {
                self.last = self.v_f;
            }
            out.push(self.last);
        }
        seg.t0 = cur_t;
        seg.a = a_seg;
        seg.terms[0].0 = c0;
        seg.terms[1].0 = c1;
        self.seg = seg;
        None
    }

    fn value(&self, t: Time) -> f64 {
        if self.rc { self.v_f } else { self.seg.at(t) }
    }
}

/// The multiple-feedback filter between a codec DAC2 output pair and the voice's 47 k
/// (an OP275 section, taken as ideal): 5.62 k from the + output and 5.62 k to ground with
/// 560 pF, 1.5 k and 150 pF into the non-inverting input; 11 k from the − output with
/// 270 pF, 3.01 k into the inverting input, 11 k feedback to the output node and 68 pF
/// from the inverting input to the output. Its DC gain from the differential DAC voltage
/// is exactly 1; the codec's common mode does not reach the output.
///
/// The four capacitor voltages are advanced with the exact discretisation for an input
/// that is linear between samples. ASSUMPTION: nominal parts and an ideal op-amp.
#[derive(Debug, Clone)]
pub struct ReconstructionFilter {
    phi: [[f64; 4]; 4],
    /// Column-major transition matrix (`phi_t[j][i] = phi[i][j]`) for vectorised stepping.
    phi_t: [[f64; 4]; 4],
    g0: [f64; 4],
    g1: [f64; 4],
    x: [f64; 4],
    u: f64,
}

impl ReconstructionFilter {
    /// The filter for sample period `h` seconds, at rest.
    #[must_use]
    pub fn new(h: f64) -> Self {
        let (r1, r2, c1, r3, c2) = (5.62e3, 5.62e3, 560e-12, 1.5e3, 150e-12);
        let (r4, c3, r5, r6, c4) = (11.0e3, 270e-12, 3.01e3, 11.0e3, 68e-12);
        // States: node A, + input, node B, and the 68 pF voltage (output − input).
        let mut a = Matrix::zeros(4, 4);
        a[(0, 0)] = -(1.0 / r1 + 1.0 / r2 + 1.0 / r3) / c1;
        a[(0, 1)] = 1.0 / (r3 * c1);
        a[(1, 0)] = 1.0 / (r3 * c2);
        a[(1, 1)] = -1.0 / (r3 * c2);
        a[(2, 1)] = (1.0 / r5 + 1.0 / r6) / c3;
        a[(2, 2)] = -(1.0 / r4 + 1.0 / r5 + 1.0 / r6) / c3;
        a[(2, 3)] = 1.0 / (r6 * c3);
        a[(3, 1)] = 1.0 / (r5 * c4);
        a[(3, 2)] = -1.0 / (r5 * c4);
        // Differential input d: + output at d/2, − output at −d/2.
        let mut b = Matrix::zeros(4, 1);
        b[(0, 0)] = 0.5 / (r1 * c1);
        b[(2, 0)] = -0.5 / (r4 * c3);
        let dz = Discretised::new(&a, &b, h);
        let phi = std::array::from_fn(|i| std::array::from_fn(|j| dz.phi[(i, j)]));
        let phi_t = std::array::from_fn(|j| std::array::from_fn(|i| dz.phi[(i, j)]));
        Self {
            phi,
            phi_t,
            g0: std::array::from_fn(|i| dz.gamma0[(i, 0)]),
            g1: std::array::from_fn(|i| dz.gamma1[(i, 0)]),
            x: [0.0; 4],
            u: 0.0,
        }
    }

    /// Advances a whole chunk of DAC2 samples into `out` using column-major vectorised
    /// updates, bypassing all work on dead-silent blocks (`x == 0`, `u == 0`).
    pub fn step_slice(&mut self, input: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.reserve(input.len());
        #[allow(clippy::float_cmp)]
        if self.u == 0.0 && self.x == [0.0; 4] && input.iter().all(|&v| v == 0.0) {
            out.resize(input.len(), 0.0);
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{
                vdupq_n_f64, vfmaq_f64, vfmaq_laneq_f64, vgetq_lane_f64, vld1q_f64, vmulq_f64,
                vst1q_f64,
            };
            let mut prev_u = self.u;
            let pt = &self.phi_t;
            // SAFETY: NEON (`float64x2_t`) is mandatory on aarch64; all arrays have length 4.
            unsafe {
                let mut x01 = vld1q_f64(self.x.as_ptr());
                let mut x23 = vld1q_f64(self.x.as_ptr().add(2));
                let p0_01 = vld1q_f64(pt[0].as_ptr());
                let p0_23 = vld1q_f64(pt[0].as_ptr().add(2));
                let p1_01 = vld1q_f64(pt[1].as_ptr());
                let p1_23 = vld1q_f64(pt[1].as_ptr().add(2));
                let p2_01 = vld1q_f64(pt[2].as_ptr());
                let p2_23 = vld1q_f64(pt[2].as_ptr().add(2));
                let p3_01 = vld1q_f64(pt[3].as_ptr());
                let p3_23 = vld1q_f64(pt[3].as_ptr().add(2));
                let g0_01 = vld1q_f64(self.g0.as_ptr());
                let g0_23 = vld1q_f64(self.g0.as_ptr().add(2));
                let g1_01 = vld1q_f64(self.g1.as_ptr());
                let g1_23 = vld1q_f64(self.g1.as_ptr().add(2));
                for &u in input {
                    let du = vdupq_n_f64(u - prev_u);
                    let pu = vdupq_n_f64(prev_u);
                    let mut n01 = vfmaq_f64(vmulq_f64(g0_01, pu), g1_01, du);
                    let mut n23 = vfmaq_f64(vmulq_f64(g0_23, pu), g1_23, du);
                    n01 = vfmaq_laneq_f64::<0>(n01, p0_01, x01);
                    n23 = vfmaq_laneq_f64::<0>(n23, p0_23, x01);
                    n01 = vfmaq_laneq_f64::<1>(n01, p1_01, x01);
                    n23 = vfmaq_laneq_f64::<1>(n23, p1_23, x01);
                    n01 = vfmaq_laneq_f64::<0>(n01, p2_01, x23);
                    n23 = vfmaq_laneq_f64::<0>(n23, p2_23, x23);
                    n01 = vfmaq_laneq_f64::<1>(n01, p3_01, x23);
                    n23 = vfmaq_laneq_f64::<1>(n23, p3_23, x23);
                    x01 = n01;
                    x23 = n23;
                    prev_u = u;
                    out.push(vgetq_lane_f64::<1>(x01) + vgetq_lane_f64::<1>(x23));
                }
                vst1q_f64(self.x.as_mut_ptr(), x01);
                vst1q_f64(self.x.as_mut_ptr().add(2), x23);
            }
            self.u = prev_u;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut x = self.x;
            let mut prev_u = self.u;
            let pt = self.phi_t;
            let g0 = self.g0;
            let g1 = self.g1;
            for &u in input {
                let du = u - prev_u;
                let mut nx = [0.0; 4];
                for i in 0..4 {
                    nx[i] = g1[i].mul_add(du, g0[i] * prev_u);
                }
                for i in 0..4 {
                    nx[i] = pt[0][i].mul_add(x[0], nx[i]);
                }
                for i in 0..4 {
                    nx[i] = pt[1][i].mul_add(x[1], nx[i]);
                }
                for i in 0..4 {
                    nx[i] = pt[2][i].mul_add(x[2], nx[i]);
                }
                for i in 0..4 {
                    nx[i] = pt[3][i].mul_add(x[3], nx[i]);
                }
                x = nx;
                prev_u = u;
                out.push(x[1] + x[3]);
            }
            self.x = x;
            self.u = prev_u;
        }
    }

    /// Advances one sample with the differential DAC voltage moving linearly to `u`;
    /// returns the output at the end of the sample.
    pub fn step(&mut self, u: f64) -> f64 {
        let du = u - self.u;
        let x = self.x;
        self.x = std::array::from_fn(|i| {
            let row = &self.phi[i];
            row[3].mul_add(
                x[3],
                row[2].mul_add(
                    x[2],
                    row[1].mul_add(x[1], row[0].mul_add(x[0], self.g0[i] * self.u)),
                ),
            ) + self.g1[i] * du
        });
        self.u = u;
        self.output()
    }

    /// Output voltage now.
    #[must_use]
    pub fn output(&self) -> f64 {
        self.x[1] + self.x[3]
    }
}

/// Most DAC2 samples kept beyond the samples already queued.
const DAC2_QUEUE: usize = 64;

/// Chunks shorter than this (samples) run both voices on the calling thread.
const PARALLEL_MIN: usize = 32;

/// What both voices share in a chunk.
#[derive(Debug, Clone, Copy, Default)]
struct Window {
    /// Samples.
    n: usize,
    /// Analog time of the chunk's start and end, s.
    t_start: f64,
    t_end: f64,
    /// +5 V analog rail (pulse width B).
    v5a: f64,
    /// Hold capacitance, F.
    hold_cap: f64,
}

/// One voice with what feeds it: its eight S/H channels, its timer and range-switch
/// edges and its DAC2 reconstruction filter. Each half depends only on its own inputs,
/// so the two run on two threads.
struct Half {
    voice: Voice,
    ch: [PinChannel; 8],
    reset: VecDeque<LogicEdge>,
    range: VecDeque<LogicEdge>,
    filter: ReconstructionFilter,
    // Chunk inputs: the samples' board-time spans, this voice's DAC2 values and the
    // pole-switch edges.
    window: Window,
    spans: Vec<(Time, Time)>,
    dac2_in: Vec<f64>,
    four_pole: Vec<LogicEdge>,
    // Per-chunk buffers and outputs.
    cv_buf: [Vec<f64>; 8],
    /// When `Some(v)`, channel `k` is constant at `v` over the entire chunk and `cv_buf[k]`
    /// was not filled (handed to the voice model as `Signal::Const(v)`).
    cv_const: [Option<f64>; 8],
    dac2_buf: Vec<f64>,
    reset_buf: Vec<LogicEdge>,
    range_buf: Vec<LogicEdge>,
    /// x-gate VCA onsets not yet taken (analog s), and those of the chunk.
    onset: VecDeque<f64>,
    onset_buf: Vec<f64>,
    out: VoiceOutput,
    probes: Option<Box<Probes>>,
    /// Late timer and range edges of the last chunk.
    late: u64,
    /// Thru-zero FM of the chunk.
    tz: HalfTz,
    /// Pending staged filter/VCA/output block during parallel cross-TZFM chunks.
    staged: Option<StagedBlock>,
}

/// One voice's thru-zero FM inputs for a chunk.
#[derive(Default)]
struct HalfTz {
    /// The add-on runs this chunk.
    active: bool,
    /// The modulator includes the other voice (both voices then run together).
    cross: bool,
    /// The modulator includes this voice's own output (audio-rate self-FM).
    has_self: bool,
    /// Per sample: gate (1 while a depth is non-zero), the sample-stream term
    /// (depth × osc 3/4), the other voice's weight (its depth), own self-FM weight,
    /// `f₀` (the firmware's timer period).
    gate: Vec<f64>,
    samples: Vec<f64>,
    other: Vec<f64>,
    own: Vec<f64>,
    f0: Vec<f64>,
    /// Hard-sync events not yet taken, and those of the chunk (analog s).
    sync_queue: VecDeque<f64>,
    sync: Vec<f64>,
}

impl HalfTz {
    /// Moves the sync events before `until` into the chunk (those before `t_start`
    /// moved up to it; dropped while the add-on is off).
    fn take_sync(&mut self, t_start: f64, until: f64) {
        self.sync.clear();
        while let Some(t) = self.sync_queue.front().copied().filter(|&t| t < until) {
            self.sync_queue.pop_front();
            if self.active {
                self.sync.push(t.max(t_start));
            }
        }
    }

    fn inputs(&self) -> Option<TzfmInputs<'_>> {
        self.active.then(|| TzfmInputs {
            depth: Signal::Samples(&self.gate),
            modulator: if self.has_self {
                Modulator::MixWithSelf {
                    samples: Signal::Samples(&self.samples),
                    other: if self.cross {
                        Signal::Samples(&self.other)
                    } else {
                        Signal::Const(0.0)
                    },
                    own: Signal::Samples(&self.own),
                }
            } else if self.cross {
                Modulator::Mix {
                    samples: Signal::Samples(&self.samples),
                    other: Signal::Samples(&self.other),
                }
            } else {
                Modulator::Samples(Signal::Samples(&self.samples))
            },
            f0: Some(Signal::Samples(&self.f0)),
            sync: &self.sync,
        })
    }
}

impl Half {
    fn new(voice: Voice, ch: [PinChannel; 8], h: f64) -> Self {
        Self {
            voice,
            ch,
            reset: VecDeque::new(),
            range: VecDeque::new(),
            filter: ReconstructionFilter::new(h),
            window: Window::default(),
            spans: Vec::new(),
            dac2_in: Vec::new(),
            four_pole: Vec::new(),
            cv_buf: Default::default(),
            cv_const: [None; 8],
            dac2_buf: Vec::new(),
            reset_buf: Vec::new(),
            range_buf: Vec::new(),
            onset: VecDeque::new(),
            onset_buf: Vec::new(),
            out: VoiceOutput::default(),
            probes: None,
            late: 0,
            tz: HalfTz::default(),
            staged: None,
        }
    }

    /// Copies the chunk inputs of `other` (the shared parts) with this voice's DAC2.
    fn take_inputs(&mut self, other: &Self, dac2: &[f64]) {
        self.window = other.window;
        self.spans.clone_from(&other.spans);
        self.four_pole.clone_from(&other.four_pole);
        self.dac2_in.clear();
        self.dac2_in.extend_from_slice(dac2);
    }

    /// Runs the filter, VCA and output stage for a block staged by [`stage_pair`].
    fn finish_staged(&mut self) {
        let Some(staged) = self.staged.take() else {
            return;
        };
        let inputs = voice_inputs(
            &self.cv_buf,
            &self.cv_const,
            &self.dac2_buf,
            self.window.v5a,
            &self.reset_buf,
            &self.range_buf,
            &self.four_pole,
            &self.onset_buf,
        );
        self.voice.finish_staged_block(
            self.window.n,
            &inputs,
            staged,
            &mut self.out,
            self.probes.as_deref_mut(),
        );
    }

    /// Computes the chunk set up in the inputs.
    fn run(&mut self) {
        self.prepare();
        let inputs = voice_inputs(
            &self.cv_buf,
            &self.cv_const,
            &self.dac2_buf,
            self.window.v5a,
            &self.reset_buf,
            &self.range_buf,
            &self.four_pole,
            &self.onset_buf,
        );
        let n = self.window.n;
        let probes = self.probes.as_deref_mut();
        match self.tz.inputs() {
            Some(tz) if !tz.modulator.uses_other_voice() => {
                self.voice
                    .process_tzfm(n, &inputs, &tz, &mut self.out, probes);
            }
            _ => self.voice.process(n, &inputs, &mut self.out, probes),
        }
    }

    /// The chunk's pin voltages, DAC2 samples and logic edges.
    fn prepare(&mut self) {
        let w = self.window;
        let voice = &self.voice;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let fast_stride = if voice.params().precision == bluebox_analog::precision::Precision::Fast
        {
            (voice.sample_rate() / 48_000.0).round().max(1.0) as usize
        } else {
            1
        };
        for ((c, buf), c_const) in self
            .ch
            .iter_mut()
            .zip(&mut self.cv_buf)
            .zip(&mut self.cv_const)
        {
            *c_const = c.sample_chunk(&self.spans, voice, w.hold_cap, fast_stride, buf);
        }
        if fast_stride > 1 {
            self.filter.step_slice(&self.dac2_in, &mut self.dac2_buf);
        } else {
            self.dac2_buf.clear();
            for &u in &self.dac2_in {
                // DAC2: the reconstruction filter moves linearly to this sample's value.
                self.dac2_buf.push(self.filter.step(u));
            }
        }
        self.late = take_edges(&mut self.reset, &mut self.reset_buf, w.t_start, w.t_end)
            + take_edges(&mut self.range, &mut self.range_buf, w.t_start, w.t_end);
        self.tz.take_sync(w.t_start, w.t_end);
        self.onset_buf.clear();
        while let Some(t) = self.onset.front().copied().filter(|&t| t < w.t_end) {
            self.onset.pop_front();
            self.onset_buf.push(t.max(w.t_start));
        }
    }

    /// Fast idle path when every sample in the chunk has zero TZFM depth. Returns
    /// `true` if TZFM is completely disengaged (nothing further needed), or `false` if
    /// the add-on is still engaged (ramping out) and needs the full `set_tz` path.
    #[inline]
    fn set_tz_idle(&mut self) -> bool {
        if self
            .voice
            .tzfm()
            .is_some_and(bluebox_analog::tzfm::Tzfm::engaged)
        {
            return false;
        }
        let t = &mut self.tz;
        t.active = false;
        t.cross = false;
        t.has_self = false;
        true
    }

    /// Sets up the chunk's thru-zero FM from `tz` (one per sample) with this voice's
    /// destinations (`own` with the sample stream `m`, `cross` with the other voice);
    /// `m` is also the voice's index for `f₀` and `self_fm`.
    fn set_tz(&mut self, tz: &[TzSample], m: usize, own: usize, cross: usize) {
        let t = &mut self.tz;
        let engaged = self
            .voice
            .tzfm()
            .is_some_and(bluebox_analog::tzfm::Tzfm::engaged);
        t.cross = tz.iter().any(|s| s.d[cross] != 0.0);
        t.has_self = tz.iter().any(|s| s.self_fm[m] != 0.0);
        t.active = engaged
            || t.cross
            || t.has_self
            || tz.iter().any(|s| s.d[own] != 0.0 || s.cross_dig[m] != 0.0);
        t.gate.clear();
        t.samples.clear();
        t.other.clear();
        t.own.clear();
        t.f0.clear();
        if !t.active {
            return;
        }
        // Keep TZFM engaged while the VCA is open so LFOs, envelopes, or automation
        // sweeping FM depth through 0 never trigger an audible phase-reset hand-back
        // click at the next timer edge; hand back cleanly once the VCA closes (< -90 dB).
        let vca_open = self.ch[7].last >= self.voice.vca_closed_below();
        let mut eng = engaged;
        for s in tz {
            let (a, c_dig, b, sf) = (s.d[own], s.cross_dig[m], s.d[cross], s.self_fm[m]);
            let nonzero = a != 0.0 || c_dig != 0.0 || b != 0.0 || sf != 0.0;
            if nonzero {
                eng = true;
            }
            t.gate.push(if nonzero || (eng && vca_open) {
                1.0
            } else {
                0.0
            });
            t.samples.push(a.mul_add(s.m[m], c_dig * s.m[1 - m]));
            t.other.push(b);
            t.own.push(sf);
            t.f0.push(s.f0[m]);
        }
    }
}

/// Runs the coupled oscillator staging pass after both halves have been prepared.
fn stage_pair(l: &mut Half, r: &mut Half, quality: OscQuality) {
    let n = l.window.n;
    let il = voice_inputs(
        &l.cv_buf,
        &l.cv_const,
        &l.dac2_buf,
        l.window.v5a,
        &l.reset_buf,
        &l.range_buf,
        &l.four_pole,
        &l.onset_buf,
    );
    let ir = voice_inputs(
        &r.cv_buf,
        &r.cv_const,
        &r.dac2_buf,
        r.window.v5a,
        &r.reset_buf,
        &r.range_buf,
        &r.four_pole,
        &r.onset_buf,
    );
    let (tl, tr) = (l.tz.inputs(), r.tz.inputs());
    let [sl, sr] = stage_pair_split_with(
        [&mut l.voice, &mut r.voice],
        n,
        [&il, &ir],
        [tl.as_ref(), tr.as_ref()],
        [&mut l.out, &mut r.out],
        [l.probes.as_deref_mut(), r.probes.as_deref_mut()],
        quality,
    );
    l.staged = Some(sl);
    r.staged = Some(sr);
}

/// Runs both voices' chunks together (one takes the other's output as its modulator, or
/// the oscillators are stepped at the reference quality).
fn run_pair(l: &mut Half, r: &mut Half, quality: OscQuality) {
    l.prepare();
    r.prepare();
    let n = l.window.n;
    let il = voice_inputs(
        &l.cv_buf,
        &l.cv_const,
        &l.dac2_buf,
        l.window.v5a,
        &l.reset_buf,
        &l.range_buf,
        &l.four_pole,
        &l.onset_buf,
    );
    let ir = voice_inputs(
        &r.cv_buf,
        &r.cv_const,
        &r.dac2_buf,
        r.window.v5a,
        &r.reset_buf,
        &r.range_buf,
        &r.four_pole,
        &r.onset_buf,
    );
    let (tl, tr) = (l.tz.inputs(), r.tz.inputs());
    process_pair_split_with(
        [&mut l.voice, &mut r.voice],
        n,
        [&il, &ir],
        [tl.as_ref(), tr.as_ref()],
        [&mut l.out, &mut r.out],
        [l.probes.as_deref_mut(), r.probes.as_deref_mut()],
        quality,
    );
}

/// Moves the edges of `q` before `until` into `buf` (cleared first), those before
/// `t_start` moved up to it; returns how many were late.
fn take_edges(
    q: &mut VecDeque<LogicEdge>,
    buf: &mut Vec<LogicEdge>,
    t_start: f64,
    until: f64,
) -> u64 {
    let mut late = 0;
    buf.clear();
    while let Some(e) = q.front().filter(|e| e.time < until) {
        // (Within a nanosecond: board-time rounding.)
        if e.time < t_start - 1e-9 {
            late += 1;
        }
        buf.push(LogicEdge::new(e.time.max(t_start), e.high));
        q.pop_front();
    }
    late
}

const JOB_RUN: u8 = 0;
const JOB_PREPARE: u8 = 1;
const JOB_FINISH: u8 = 2;

/// The right voice's half, shared with the helper thread that computes it.
struct Shared {
    half: Mutex<Half>,
    /// Job kind for the next posted chunk (`JOB_RUN`, `JOB_PREPARE`, or `JOB_FINISH`).
    job: AtomicU8,
    /// Chunks posted to the helper / completed by it.
    posted: AtomicU64,
    done: AtomicU64,
    exit: AtomicBool,
    /// Whether the helper thread is currently parked (avoids kernel `unpark` syscalls while spinning).
    parked: AtomicBool,
    /// Whether the caller thread is parked inside `wait()` (avoids `waiter.lock()` on every chunk).
    waiter_parked: AtomicBool,
    /// The thread waiting for the helper, if it parked.
    waiter: Mutex<Option<Thread>>,
}

impl Shared {
    fn half(&self) -> MutexGuard<'_, Half> {
        self.half.lock().expect("right voice healthy")
    }
}

/// Brief spin when the left voice waits for a right-voice chunk already in flight.
const SPIN_WAIT: Duration = Duration::from_micros(40);
/// Brief spin on the right-voice helper between consecutive blocks before parking.
const WORKER_SPIN: Duration = Duration::from_micros(45);

/// Spins on `ready` for up to `limit`; whether it became true.
#[inline]
fn spin_until(limit: Duration, ready: impl Fn() -> bool) -> bool {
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
        if start.elapsed() > limit {
            return ready();
        }
    }
}

/// A persistent thread computing the right voice's chunks while the caller computes
/// the left one's (started with the first chunk long enough to share).
struct Helper {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

/// Marks the helper's chunk done (also when it panics, so that the caller does not
/// wait forever: it finds the half poisoned instead).
struct DoneGuard<'a>(&'a Shared, u64);

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        self.0.done.store(self.1, Ordering::SeqCst);
        if self.0.waiter_parked.load(Ordering::SeqCst) {
            let waiter = self
                .0
                .waiter
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(t) = waiter.as_ref() {
                t.unpark();
            }
        }
    }
}

impl Helper {
    fn new(half: Half) -> Self {
        Self {
            shared: Arc::new(Shared {
                half: Mutex::new(half),
                job: AtomicU8::new(JOB_RUN),
                posted: AtomicU64::new(0),
                done: AtomicU64::new(0),
                exit: AtomicBool::new(false),
                parked: AtomicBool::new(false),
                waiter_parked: AtomicBool::new(false),
                waiter: Mutex::new(None),
            }),
            thread: None,
        }
    }

    fn worker(shared: &Shared) {
        crate::pipeline::promote_thread();
        let mut seen = 0;
        loop {
            let posted = || shared.posted.load(Ordering::Acquire);
            let exit = || shared.exit.load(Ordering::Acquire);
            if !spin_until(WORKER_SPIN, || posted() != seen || exit()) {
                shared.parked.store(true, Ordering::SeqCst);
                while shared.posted.load(Ordering::SeqCst) == seen
                    && !shared.exit.load(Ordering::SeqCst)
                {
                    std::thread::park();
                }
                shared.parked.store(false, Ordering::Release);
            }
            if exit() {
                return;
            }
            seen = posted();
            let _done = DoneGuard(shared, seen);
            match shared.job.load(Ordering::Acquire) {
                JOB_PREPARE => shared.half().prepare(),
                JOB_FINISH => shared.half().finish_staged(),
                _ => shared.half().run(),
            }
        }
    }

    /// Starts the right voice's chunk (its inputs set up in the half).
    ///
    /// # Panics
    /// If the thread cannot be spawned.
    fn post(&mut self) {
        self.post_job(JOB_RUN);
    }

    /// Starts a specific phase (`JOB_RUN`, `JOB_PREPARE`, `JOB_FINISH`) on the helper thread.
    fn post_job(&mut self, job: u8) {
        let thread = self.thread.get_or_insert_with(|| {
            let shared = Arc::clone(&self.shared);
            std::thread::Builder::new()
                .name("voice-right".into())
                .spawn(move || Self::worker(&shared))
                .expect("spawning the right voice's thread")
        });
        self.shared.job.store(job, Ordering::Release);
        self.shared.posted.fetch_add(1, Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) {
            thread.thread().unpark();
        }
    }

    /// Waits for the chunk posted last.
    fn wait(&self) {
        let s = &*self.shared;
        let target = s.posted.load(Ordering::Relaxed);
        let done = || s.done.load(Ordering::Acquire) == target;
        if spin_until(SPIN_WAIT, done) {
            return;
        }
        *s.waiter.lock().expect("waiter slot") = Some(std::thread::current());
        s.waiter_parked.store(true, Ordering::SeqCst);
        while s.done.load(Ordering::SeqCst) != target {
            std::thread::park();
        }
        s.waiter_parked.store(false, Ordering::Release);
        *s.waiter.lock().expect("waiter slot") = None;
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        self.shared.exit.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

/// Where the right voice's [`Half`] lives: inline on the calling thread when
/// `parallel == false` (zero `Arc`/`Mutex` locks per chunk, for polyphonic voice pools)
/// or behind a [`Helper`] thread when `parallel == true`.
enum RightSlot {
    Inline(Box<Half>),
    Threaded(Helper),
}

enum RightRef<'a> {
    Inline(&'a Half),
    Threaded(MutexGuard<'a, Half>),
}

impl std::ops::Deref for RightRef<'_> {
    type Target = Half;

    #[inline]
    fn deref(&self) -> &Half {
        match self {
            Self::Inline(h) => h,
            Self::Threaded(g) => g,
        }
    }
}

enum RightGuard<'a> {
    Inline(&'a mut Half),
    Threaded(MutexGuard<'a, Half>),
}

impl std::ops::Deref for RightGuard<'_> {
    type Target = Half;

    #[inline]
    fn deref(&self) -> &Half {
        match self {
            Self::Inline(h) => h,
            Self::Threaded(g) => g,
        }
    }
}

impl std::ops::DerefMut for RightGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Half {
        match self {
            Self::Inline(h) => h,
            Self::Threaded(g) => g,
        }
    }
}

impl RightSlot {
    fn new(half: Half, parallel: bool) -> Self {
        if parallel {
            Self::Threaded(Helper::new(half))
        } else {
            Self::Inline(Box::new(half))
        }
    }

    #[inline]
    fn get_ref(&self) -> RightRef<'_> {
        match self {
            Self::Inline(h) => RightRef::Inline(h),
            Self::Threaded(helper) => RightRef::Threaded(helper.shared.half()),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> RightGuard<'_> {
        match self {
            Self::Inline(h) => RightGuard::Inline(h),
            Self::Threaded(helper) => RightGuard::Threaded(helper.shared.half()),
        }
    }
}

/// The analog voice board on the codec's sample grid.
pub struct VoiceLink {
    left: Half,
    right: RightSlot,
    /// Cached `right.voice.tzfm().is_some_and(Tzfm::engaged)` refreshed on every chunk so
    /// [`Self::next_tz_frame`] never acquires the right-voice mutex at 48 kHz.
    right_tz_engaged: bool,
    /// The board's comparator on both I/V outputs.
    comparator_model: Comparator,
    supplies: Supplies,
    block: usize,
    /// Board tick (fractional) of analog time zero.
    origin: f64,
    /// Analog sample period, s (as the voices compute it).
    h: f64,
    /// Analog samples computed.
    index: u64,
    /// Board time of the start of the next sample.
    start: Time,
    /// End instants of samples waiting to be computed.
    pending: VecDeque<Time>,
    hold_cap: f64,
    four_pole: VecDeque<LogicEdge>,
    dac2: VecDeque<[f64; 2]>,
    dac2_last: [f64; 2],
    dac2_right: Vec<f64>,
    adc1: Vec<[f64; 2]>,
    osc_a: Vec<[f64; 2]>,
    comparator: Vec<(Time, bool)>,
    cmp_buf: Vec<LogicEdge>,
    capture: Option<Vec<[f64; 2]>>,
    ct: [Vec<f64>; 2],
    stages: Option<Box<[Probes; 2]>>,
    /// Thru-zero FM: frame records waiting, the upsampler, the present frame's samples
    /// and the samples queued with the DAC2 values.
    tz_records: VecDeque<TzFrame>,
    tz_up: TzUpsampler,
    tz_frame: Vec<TzSample>,
    tz_frame_idle: bool,
    tz_last_f0: [f64; 2],
    tz_pos: usize,
    tz_pad: usize,
    tz: VecDeque<TzSample>,
    tz_last: TzSample,
    tz_chunk: Vec<TzSample>,
    /// Hard sync is on (from the latest record), and the last rising TMR1 edge
    /// (analog s).
    tz_sync: bool,
    tmr1_rise: f64,
    /// How finely the oscillators are stepped ([`VoiceLinkParams::osc_quality`]).
    osc_quality: OscQuality,
    /// Chunks computed with both voices on one thread for cross-voice FM.
    pub tz_pair_chunks: u64,
    /// Comparator edges produced so far.
    pub comparator_edges: u64,
    /// Logic edges (timer, range, pole switch) that arrived after the sample holding
    /// them had been computed, and were applied at the start of the next one instead.
    pub late_edges: u64,
}

impl std::fmt::Debug for VoiceLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceLink")
            .field("index", &self.index)
            .field("start", &self.start)
            .field("block", &self.block)
            .finish_non_exhaustive()
    }
}

impl VoiceLink {
    /// A link whose analog time zero is board tick `origin` (fractional), running at
    /// `fs` Hz, whose first sample starts at board time `start`. `cv` gives each
    /// channel's hold segment and switch state at `start`; `hold_cap` is the hold
    /// capacitance.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(
        p: VoiceLinkParams,
        origin: f64,
        fs: f64,
        start: Time,
        cv: impl Fn(Side, u8) -> (Segment, bool),
        hold_cap: f64,
    ) -> Self {
        let ap = AnalogParams {
            sample_rate_hz: fs,
            ..p.analog
        };
        let (voices, comparator_model, supplies) = AnalogBoard::new(ap).into_parts();
        let h = 1.0 / fs;
        let [mut left, mut right] = voices;
        for v in [&mut left, &mut right] {
            let vp = *v.params();
            v.set_tzfm(Some(TzfmConfig {
                core: p.tz_core,
                params: TzfmParams::draw(vp.seed, vp.tolerances),
                thru_zero: p.tz_thru_zero,
            }));
        }
        let is_fast = p.analog.precision == bluebox_analog::precision::Precision::Fast;
        let channels = |side: Side| {
            std::array::from_fn(|k| {
                let (pin, rc) = CHANNEL_PINS[k];
                let (seg, connected) = cv(side, k as u8);
                let mut ch = PinChannel::new(pin, rc, seg, connected, start);
                ch.memo.fast = is_fast;
                ch
            })
        };
        let block = if is_fast {
            p.block.max(128)
        } else {
            p.block.max(1)
        };
        let right_tz_engaged = right
            .tzfm()
            .is_some_and(bluebox_analog::tzfm::Tzfm::engaged);
        Self {
            left: Half::new(left, channels(0), h),
            right: RightSlot::new(Half::new(right, channels(1), h), p.parallel),
            right_tz_engaged,
            comparator_model,
            supplies,
            block,
            origin,
            h,
            index: 0,
            start,
            pending: VecDeque::new(),
            hold_cap,
            four_pole: VecDeque::new(),
            dac2: VecDeque::new(),
            dac2_last: [0.0; 2],
            dac2_right: Vec::new(),
            adc1: Vec::new(),
            osc_a: Vec::new(),
            comparator: Vec::new(),
            cmp_buf: Vec::new(),
            capture: None,
            ct: Default::default(),
            stages: None,
            tz_records: VecDeque::new(),
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            tz_up: TzUpsampler::new((fs / 48_000.0).round() as usize),
            tz_frame: Vec::new(),
            tz_frame_idle: true,
            tz_last_f0: [0.0; 2],
            tz_pos: 0,
            tz_pad: 0,
            tz: VecDeque::new(),
            tz_last: TzSample::default(),
            tz_chunk: Vec::new(),
            tz_sync: false,
            tmr1_rise: f64::NAN,
            osc_quality: p.osc_quality,
            tz_pair_chunks: 0,
            comparator_edges: 0,
            late_edges: 0,
        }
    }

    /// The board's supply rails.
    #[must_use]
    pub const fn supplies(&self) -> &Supplies {
        &self.supplies
    }

    /// Runs `f` on the voice of `side`.
    pub fn with_voice<R>(&self, side: Side, f: impl FnOnce(&Voice) -> R) -> R {
        if side == 0 {
            f(&self.left.voice)
        } else {
            f(&self.right.get_ref().voice)
        }
    }

    /// Changes the ambient temperature of both voices, °C.
    pub fn set_ambient_temperature(&mut self, t_c: f64) {
        self.left.voice.set_ambient_temperature(t_c);
        self.right.get_mut().voice.set_ambient_temperature(t_c);
    }

    /// Switches both voices' active analog filter topology live with a ~2 ms crossfade.
    pub fn set_filter_type(&mut self, ty: bluebox_analog::filter::FilterType) {
        self.left.voice.set_filter_type(ty);
        self.right.get_mut().voice.set_filter_type(ty);
    }

    /// Switches both voices' VCA gate mode (see
    /// [`bluebox_analog::voice::Voice::set_vca_gate`]).
    pub fn set_vca_gate(&mut self, mode: bluebox_analog::vca_gate::VcaGate) {
        self.left.voice.set_vca_gate(mode);
        self.right.get_mut().voice.set_vca_gate(mode);
    }

    /// Switches how finely the analog oscillators are stepped ([`OscQuality`]) from the
    /// next chunk on, without restarting.
    pub fn set_osc_quality(&mut self, quality: OscQuality) {
        self.osc_quality = quality;
    }

    /// How finely the analog oscillators are stepped ([`OscQuality`]).
    #[must_use]
    pub const fn osc_quality(&self) -> OscQuality {
        self.osc_quality
    }

    /// Toggles thru-zero frequency reversal on both analog voices without resetting phase.
    pub fn set_thru_zero(&mut self, on: bool) {
        self.left.voice.set_tzfm_thru_zero(on);
        self.right.get_mut().voice.set_tzfm_thru_zero(on);
    }

    /// Gain CV below which both voices' VCAs count as closed, V.
    #[must_use]
    pub fn vca_closed_below(&self) -> f64 {
        (0..2)
            .map(|side| self.with_voice(side, bluebox_analog::voice::Voice::vca_closed_below))
            .fold(f64::INFINITY, f64::min)
    }

    /// Analog sample rate, Hz.
    #[must_use]
    pub fn sample_rate(&self) -> f64 {
        1.0 / self.h
    }

    /// Analog samples computed so far.
    #[must_use]
    pub const fn samples(&self) -> u64 {
        self.index
    }

    /// Analog seconds of board time `t`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn analog_time(&self, t: Time) -> f64 {
        (t.0 as f64 - self.origin) / TICK_HZ as f64
    }

    /// Board time of analog time `s` (nearest tick, never negative).
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn board_time(&self, s: f64) -> Time {
        Time(s.mul_add(TICK_HZ as f64, self.origin).round().max(0.0) as u64)
    }

    /// Average voltage at the voice-chip pin fed by `(side, ch)` over the last sample.
    #[must_use]
    pub fn pin_voltage(&self, side: Side, ch: u8) -> f64 {
        let k = usize::from(ch);
        if side == 0 {
            self.left.ch[k].last
        } else {
            self.right.get_ref().ch[k].last
        }
    }

    /// The hold-capacitor load matching the voice chip's input on `(side, ch)`.
    #[must_use]
    pub fn load(&self, side: Side, ch: u8) -> CvLoad {
        let pin = CHANNEL_PINS[usize::from(ch)].0;
        self.with_voice(side, |voice| pin_load(|v| voice.cv_pin_current(pin, v)))
    }

    /// Starts or stops recording every ADC1 input sample (`[left, right]`, V).
    pub fn set_capture(&mut self, on: bool) {
        self.capture = on.then(Vec::new);
    }

    /// Takes the recorded ADC1 input samples.
    pub fn take_capture(&mut self) -> Vec<[f64; 2]> {
        self.capture
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    fn set_probes(&mut self, on: bool) {
        self.left.probes = on.then(Box::default);
        self.right.get_mut().probes = on.then(Box::default);
    }

    /// Starts or stops recording each voice's timing-capacitor voltage at the end of
    /// every sample.
    pub fn set_ct_capture(&mut self, on: bool) {
        self.set_probes(on);
        self.ct = Default::default();
    }

    /// Takes the recorded timing-capacitor voltages `[left, right]`.
    pub fn take_ct(&mut self) -> [Vec<f64>; 2] {
        std::mem::take(&mut self.ct)
    }

    /// Starts or stops recording every internal signal of both voices (mixer, pin 15,
    /// filter output, VCA, I/V, ADC1 and the control pins) at the analog rate.
    pub fn set_stage_capture(&mut self, on: bool) {
        if on && self.left.probes.is_none() {
            self.set_probes(true);
        }
        self.stages = on.then(Box::default);
    }

    /// Takes the recorded internal signals `[left, right]`.
    pub fn take_stages(&mut self) -> [Probes; 2] {
        self.stages
            .as_deref_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    // ---- inputs ------------------------------------------------------------------

    /// A new hold-capacitor segment from the CV bank.
    pub fn cv_event(&mut self, e: CvEvent) {
        let k = usize::from(e.ch);
        if e.side == 0 {
            self.left.ch[k].pending.push_back(e);
        } else {
            self.right.get_mut().ch[k].pending.push_back(e);
        }
    }

    /// DSP timer `timer` (0 = left, 1 = right) pin level change at `t`.
    /// With hard sync on, a rising TMR0 edge shortly after a rising TMR1 edge is a sync
    /// restart and also goes to osc 1's thru-zero FM add-on (see [`crate::tzfm`]).
    pub fn timer_edge(&mut self, timer: u8, t: Time, level: bool) {
        let ta = self.analog_time(t);
        let e = LogicEdge::new(ta, level);
        if timer & 1 == 0 {
            if level && self.tz_sync && ta - self.tmr1_rise < crate::tzfm::SYNC_WINDOW {
                self.left.tz.sync_queue.push_back(ta);
            }
            self.left.reset.push_back(e);
        } else {
            if level {
                self.tmr1_rise = ta;
            }
            self.right.get_mut().reset.push_back(e);
        }
    }

    /// An x-gate VCA onset at `t` (both voices: the VCA word is shared).
    pub fn onset(&mut self, t: Time) {
        let ta = self.analog_time(t);
        self.left.onset.push_back(ta);
        self.right.get_mut().onset.push_back(ta);
    }

    /// Range-switch drive of `side` changes at `t` (buffer delay included).
    pub fn range_edge(&mut self, side: Side, t: Time, level: bool) {
        let e = LogicEdge::new(self.analog_time(t), level);
        if side == 0 {
            self.left.range.push_back(e);
        } else {
            self.right.get_mut().range.push_back(e);
        }
    }

    /// The pole-switch drive changes at `t` (high = four-pole).
    pub fn four_pole_edge(&mut self, t: Time, level: bool) {
        let e = LogicEdge::new(self.analog_time(t), level);
        self.four_pole.push_back(e);
    }

    /// Applies a batch of pipeline events, acquiring the right-voice lock at most once
    /// (and zero times when running with [`RightSlot::Inline`]).
    pub(crate) fn apply_events(&mut self, events: &[crate::pipeline::VoiceEvent]) {
        use crate::pipeline::VoiceEvent;
        let origin = self.origin;
        #[allow(clippy::cast_precision_loss)]
        let analog_time = |t: Time| (t.0 as f64 - origin) / TICK_HZ as f64;
        let left = &mut self.left;
        let four_pole = &mut self.four_pole;
        let tz_sync = &mut self.tz_sync;
        let tz_records = &mut self.tz_records;
        let tmr1_rise = &mut self.tmr1_rise;

        macro_rules! dispatch {
            ($right:expr) => {
                for &ev in events {
                    match ev {
                        VoiceEvent::Cv(e) => {
                            let k = usize::from(e.ch);
                            if e.side == 0 {
                                left.ch[k].pending.push_back(e);
                            } else {
                                $right.ch[k].pending.push_back(e);
                            }
                        }
                        VoiceEvent::Timer(timer, t, level) => {
                            let ta = analog_time(t);
                            let e = LogicEdge::new(ta, level);
                            if timer & 1 == 0 {
                                if level && *tz_sync && ta - *tmr1_rise < crate::tzfm::SYNC_WINDOW {
                                    left.tz.sync_queue.push_back(ta);
                                }
                                left.reset.push_back(e);
                            } else {
                                if level {
                                    *tmr1_rise = ta;
                                }
                                $right.reset.push_back(e);
                            }
                        }
                        VoiceEvent::Range(side, t, level) => {
                            let e = LogicEdge::new(analog_time(t), level);
                            if side == 0 {
                                left.range.push_back(e);
                            } else {
                                $right.range.push_back(e);
                            }
                        }
                        VoiceEvent::FourPole(t, level) => {
                            four_pole.push_back(LogicEdge::new(analog_time(t), level));
                        }
                        VoiceEvent::Tz(rec) => {
                            *tz_sync = rec.sync;
                            tz_records.push_back(rec);
                        }
                        VoiceEvent::Onset(t) => {
                            let ta = analog_time(t);
                            left.onset.push_back(ta);
                            $right.onset.push_back(ta);
                        }
                    }
                }
            };
        }

        match &mut self.right {
            RightSlot::Inline(r) => {
                dispatch!(r);
            }
            RightSlot::Threaded(helper) => {
                let mut right_guard = None;
                dispatch!(right_guard.get_or_insert_with(|| helper.shared.half()));
            }
        }
    }

    /// The next oversampled DAC2 output `[left, right]` (differential volts). Samples
    /// are applied in order, one per analog sample, starting with the next sample to
    /// be queued. ASSUMPTION: the codec's interpolator delay is not modelled, so DAC2
    /// reaches the voices one frame after the DSP wrote it.
    pub fn push_dac2(&mut self, v: [f64; 2]) {
        if self.dac2.len() >= self.pending.len() + DAC2_QUEUE {
            self.dac2.pop_front();
            if self.tz_pad > 0 {
                self.tz_pad -= 1;
            } else {
                self.tz.pop_front();
            }
        }
        self.dac2.push_back(v);
        // The thru-zero FM inputs ride with the DAC2 samples of the same frame.
        if self.tz_frame_idle {
            if self.tz.is_empty() {
                self.tz_pad += 1;
            } else {
                self.tz.push_back(TzSample {
                    f0: self.tz_last_f0,
                    ..TzSample::default()
                });
            }
        } else {
            let k = self.tz_pos.min(self.tz_frame.len().saturating_sub(1));
            let s = self.tz_frame.get(k).copied().unwrap_or_default();
            self.tz_pos += 1;
            self.tz.push_back(s);
        }
    }

    /// Queues the thru-zero FM record of a frame started (see [`crate::tzfm`]).
    pub fn queue_tz(&mut self, rec: TzFrame) {
        self.tz_sync = rec.sync;
        self.tz_records.push_back(rec);
    }

    /// The next frame's DAC2 samples follow: their thru-zero FM inputs come from the
    /// oldest queued record (nothing changes without one).
    pub fn next_tz_frame(&mut self) {
        if let Some(rec) = self.tz_records.pop_front() {
            let f0_changed = rec.f0[0].to_bits() != self.tz_last_f0[0].to_bits()
                || rec.f0[1].to_bits() != self.tz_last_f0[1].to_bits();
            let any_engaged = f0_changed
                && (self.right_tz_engaged
                    || self
                        .left
                        .voice
                        .tzfm()
                        .is_some_and(bluebox_analog::tzfm::Tzfm::engaged));
            if any_engaged && self.tz_pad > 0 {
                let prev = TzSample {
                    f0: self.tz_last_f0,
                    ..TzSample::default()
                };
                self.tz.reserve(self.tz_pad);
                for _ in 0..self.tz_pad {
                    self.tz.push_back(prev);
                }
                self.tz_pad = 0;
            }
            self.tz_last_f0 = rec.f0;
            if !any_engaged && self.tz_up.try_idle_frame(&rec) {
                self.tz_frame_idle = true;
            } else {
                self.tz_frame_idle = false;
                self.tz_up.frame(&rec, &mut self.tz_frame);
                self.tz_pos = 0;
            }
        }
    }

    /// The sample ending at board time `t` is due.
    pub fn instant(&mut self, t: Time) {
        self.pending.push_back(t);
    }

    /// Samples queued but not computed.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    // ---- outputs -----------------------------------------------------------------

    /// Takes the ADC1 input voltages `[left, right]` of the samples computed since the
    /// last call.
    pub fn take_adc1(&mut self) -> std::vec::Drain<'_, [f64; 2]> {
        self.adc1.drain(..)
    }

    /// Takes the pre-level analog oscillator outputs `[osc 1, osc 2]` (normalised `−1..=1`)
    /// of the samples computed since the last call.
    pub fn take_osc_a(&mut self) -> std::vec::Drain<'_, [f64; 2]> {
        self.osc_a.drain(..)
    }

    /// Borrows the queued pre-level analog oscillator outputs without allocating.
    #[must_use]
    pub fn osc_a_slice(&self) -> &[[f64; 2]] {
        &self.osc_a
    }

    /// Clears the queued pre-level analog oscillator outputs after reading [`Self::osc_a_slice`].
    pub fn clear_osc_a(&mut self) {
        self.osc_a.clear();
    }

    /// Takes the comparator output edges `(time, level)` produced since the last call.
    pub fn take_comparator(&mut self) -> std::vec::Drain<'_, (Time, bool)> {
        self.comparator.drain(..)
    }

    /// Computes every queued sample.
    pub fn flush(&mut self) {
        while !self.pending.is_empty() {
            let n = self.pending.len().min(self.block);
            self.chunk(n);
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    #[allow(clippy::too_many_lines)]
    fn chunk(&mut self, n: usize) {
        // The samples' spans and DAC2 values (one per sample, the last one held).
        let left = &mut self.left;
        left.spans.clear();
        left.dac2_in.clear();
        self.dac2_right.clear();
        for &t in self.pending.iter().take(n) {
            let ta = self.start;
            let tb = t.max(ta);
            left.spans.push((ta, tb));
            self.start = tb;
            let u = self.dac2.pop_front().unwrap_or(self.dac2_last);
            self.dac2_last = u;
            left.dac2_in.push(u[0]);
            self.dac2_right.push(u[1]);
        }
        self.pending.drain(..n);
        let tz_all_idle = self.tz.is_empty() && self.tz_last.idle();
        if tz_all_idle {
            self.tz_pad = self.tz_pad.saturating_sub(n);
        } else {
            self.tz_chunk.clear();
            let pad_take = self.tz_pad.min(n);
            self.tz_pad -= pad_take;
            if pad_take > 0 {
                let idle = TzSample {
                    f0: self.tz_last_f0,
                    ..TzSample::default()
                };
                self.tz_last = idle;
                self.tz_chunk.resize(pad_take, idle);
            }
            for _ in pad_take..n {
                let s = self.tz.pop_front().unwrap_or(self.tz_last);
                self.tz_last = s;
                self.tz_chunk.push(s);
            }
        }

        // Logic edges inside the chunk, with the voices' own sample arithmetic.
        let h = self.h;
        let t_start = self.index as f64 * h;
        let t_last = (self.index + n as u64 - 1) as f64 * h;
        let t_end = t_last + h;
        let t_pole = 0.5f64.mul_add(h, t_last);
        let late = take_edges(&mut self.four_pole, &mut left.four_pole, t_start, t_pole);
        left.window = Window {
            n,
            t_start,
            t_end,
            v5a: self.supplies.v5a,
            hold_cap: self.hold_cap,
        };

        // The voices: the right one on the helper thread (unless inline, short, or
        // one voice modulates the other), the left one here.
        let t0 = left.voice.time();
        // Osc 1: dest 69 (osc 3) and 73 (osc 2); osc 2: dest 70 (osc 4) and 74 (osc 1).
        // The reference stepping integrates every running core in the pair's solver.
        let quality = self.osc_quality;
        let reference = quality.substeps(1.0 / h).is_some();
        match &mut self.right {
            RightSlot::Inline(r) => {
                let pair = if tz_all_idle {
                    let l_idle = left.set_tz_idle();
                    r.take_inputs(left, &self.dac2_right);
                    let r_idle = r.set_tz_idle();
                    if !l_idle || !r_idle {
                        self.tz_chunk.clear();
                        self.tz_chunk.resize(
                            n,
                            TzSample {
                                f0: self.tz_last_f0,
                                ..TzSample::default()
                            },
                        );
                        if !l_idle {
                            left.set_tz(&self.tz_chunk, 0, 0, 4);
                        }
                        if !r_idle {
                            r.set_tz(&self.tz_chunk, 1, 1, 5);
                        }
                    }
                    r.tz.cross
                        || left.tz.cross
                        || r.tz.has_self
                        || left.tz.has_self
                        || (reference && (r.tz.active || left.tz.active))
                } else {
                    left.set_tz(&self.tz_chunk, 0, 0, 4);
                    r.take_inputs(left, &self.dac2_right);
                    r.set_tz(&self.tz_chunk, 1, 1, 5);
                    r.tz.cross
                        || left.tz.cross
                        || r.tz.has_self
                        || left.tz.has_self
                        || (reference && (r.tz.active || left.tz.active))
                };
                if pair {
                    run_pair(left, r, quality);
                    self.tz_pair_chunks += 1;
                } else {
                    left.run();
                    r.run();
                }
            }
            RightSlot::Threaded(helper) => {
                let pair = if tz_all_idle {
                    let l_idle = left.set_tz_idle();
                    let mut r = helper.shared.half();
                    r.take_inputs(left, &self.dac2_right);
                    let r_idle = r.set_tz_idle();
                    if !l_idle || !r_idle {
                        self.tz_chunk.clear();
                        self.tz_chunk.resize(
                            n,
                            TzSample {
                                f0: self.tz_last_f0,
                                ..TzSample::default()
                            },
                        );
                        if !l_idle {
                            left.set_tz(&self.tz_chunk, 0, 0, 4);
                        }
                        if !r_idle {
                            r.set_tz(&self.tz_chunk, 1, 1, 5);
                        }
                    }
                    r.tz.cross
                        || left.tz.cross
                        || r.tz.has_self
                        || left.tz.has_self
                        || (reference && (r.tz.active || left.tz.active))
                } else {
                    left.set_tz(&self.tz_chunk, 0, 0, 4);
                    let mut r = helper.shared.half();
                    r.take_inputs(left, &self.dac2_right);
                    r.set_tz(&self.tz_chunk, 1, 1, 5);
                    r.tz.cross
                        || left.tz.cross
                        || r.tz.has_self
                        || left.tz.has_self
                        || (reference && (r.tz.active || left.tz.active))
                };
                if pair {
                    let parallel = n >= PARALLEL_MIN;
                    if parallel {
                        helper.post_job(JOB_PREPARE);
                        left.prepare();
                        helper.wait();
                        stage_pair(left, &mut helper.shared.half(), quality);
                        helper.post_job(JOB_FINISH);
                        left.finish_staged();
                        helper.wait();
                    } else {
                        run_pair(left, &mut helper.shared.half(), quality);
                    }
                    self.tz_pair_chunks += 1;
                } else {
                    let parallel = n >= PARALLEL_MIN;
                    if parallel {
                        helper.post();
                    }
                    left.run();
                    if parallel {
                        helper.wait();
                    } else {
                        helper.shared.half().run();
                    }
                }
            }
        }
        let right = self.right.get_ref();
        self.right_tz_engaged = right
            .voice
            .tzfm()
            .is_some_and(bluebox_analog::tzfm::Tzfm::engaged);
        let left = &self.left;
        self.late_edges += late + left.late + right.late;

        // The comparator sees both outputs in sample order, as on the board.
        let (sl, sr) = (&left.out, &right.out);
        self.cmp_buf.clear();
        for (i, (&a, &b)) in (1u32..).zip(sl.iv_out.iter().zip(&sr.iv_out)) {
            // (As the board computes it: sample i ends at t0 + i·h.)
            let t_end = f64::from(i).mul_add(h, t0);
            self.comparator_model.step(t_end, a, b, &mut self.cmp_buf);
        }
        let adc1 = sl.adc1.iter().zip(&sr.adc1).map(|(&l, &r)| [l, r]);
        if let Some(c) = &mut self.capture {
            c.extend(adc1.clone());
        }
        self.adc1.extend(adc1);
        self.osc_a
            .extend(sl.osc_a.iter().zip(&sr.osc_a).map(|(&l, &r)| [l, r]));
        if let Some(pl) = &left.probes {
            let pr = right.probes.as_deref().expect("probes on both voices");
            for (ct, p) in self.ct.iter_mut().zip([&**pl, pr]) {
                ct.extend_from_slice(&p.ct);
            }
            if let Some(st) = &mut self.stages {
                for (s, p) in st.iter_mut().zip([&**pl, pr]) {
                    s.extend_from(p);
                }
            }
        }
        drop(right);

        self.comparator_edges += self.cmp_buf.len() as u64;
        for e in &self.cmp_buf {
            let t = Time(e.time.mul_add(TICK_HZ as f64, self.origin).round().max(0.0) as u64);
            self.comparator.push((t, e.high));
        }
        self.index += n as u64;
    }
}

/// Access to the voice board wherever it runs: owned by the codec side, or shared with
/// the voice worker thread of the fast engine (locked, with every frame started so far
/// computed but the last [`crate::pipeline::VOICE_LAG`]).
pub enum VoicesGuard<'a> {
    /// The board on the calling thread.
    Owned(&'a mut VoiceLink),
    /// The board of the voice worker, locked.
    Shared(std::sync::MutexGuard<'a, Box<VoiceLink>>),
}

impl std::ops::Deref for VoicesGuard<'_> {
    type Target = VoiceLink;

    fn deref(&self) -> &VoiceLink {
        match self {
            Self::Owned(v) => v,
            Self::Shared(g) => g,
        }
    }
}

impl std::ops::DerefMut for VoicesGuard<'_> {
    fn deref_mut(&mut self) -> &mut VoiceLink {
        match self {
            Self::Owned(v) => v,
            Self::Shared(g) => g,
        }
    }
}

/// The inputs of one voice for a chunk.
#[allow(clippy::too_many_arguments)]
fn voice_inputs<'a>(
    cv: &'a [Vec<f64>; 8],
    cv_const: &[Option<f64>; 8],
    dac2: &'a [f64],
    v5a: f64,
    reset: &'a [LogicEdge],
    range: &'a [LogicEdge],
    four_pole: &'a [LogicEdge],
    onset: &'a [f64],
) -> VoiceInputs<'a> {
    let sig = |k: usize| match cv_const[k] {
        Some(v) => Signal::Const(v),
        None => Signal::Samples(&cv[k]),
    };
    VoiceInputs {
        cv: CvInputs {
            wave_shape_a: sig(0),
            pulse_width_a: sig(1),
            wave_select: sig(2),
            balance: sig(3),
            frequency: sig(4),
            filter_mod: sig(5),
            resonance: sig(6),
            gain: sig(7),
            pulse_width_b: Signal::Const(v5a),
            ..CvInputs::stock()
        },
        reset,
        range,
        four_pole,
        dac2: Signal::Samples(dac2),
        onset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstruction_filter_has_unity_dc_gain_and_rolls_off() {
        let h = 1.0 / 384_000.0;
        let mut f = ReconstructionFilter::new(h);
        let mut y = 0.0;
        for _ in 0..2000 {
            y = f.step(1.0);
        }
        assert!((y - 1.0).abs() < 1e-9, "DC gain {y}");
        // Amplitude at 1 kHz (passband) and at 150 kHz (stopband).
        let gain = |hz: f64| {
            let mut f = ReconstructionFilter::new(h);
            let mut peak: f64 = 0.0;
            for i in 0..20_000 {
                let t = f64::from(i) * h;
                let y = f.step((std::f64::consts::TAU * hz * t).det_sin());
                if i > 15_000 {
                    peak = peak.max(y.abs());
                }
            }
            peak
        };
        let g1k = gain(1000.0);
        let g20k = gain(20_000.0);
        let g150k = gain(150_000.0);
        assert!((g1k - 1.0).abs() < 0.01, "1 kHz gain {g1k}");
        assert!(g20k > 0.9, "20 kHz gain {g20k}");
        assert!(g150k < 0.5, "150 kHz gain {g150k}");
    }

    #[test]
    fn lowpass_matches_euler_on_a_hold_cap_segment() {
        // A connected-channel segment: ramp plus two exponentials.
        let seg = Segment {
            t0: Time::ZERO,
            a: 2.0,
            b: 3e3,
            terms: [(-1.5, 0.45e-6), (0.7, 20e-6)],
        };
        let tau = R_SMOOTH * C_SMOOTH;
        let d = 40e-6;
        let (end, area) = lowpass(&seg, -0.01, 0.3, tau, d, &mut ExpMemo::default());
        let (mut v, mut acc) = (0.3, 0.0);
        let steps = 400_000;
        let dt = d / f64::from(steps);
        for i in 0..steps {
            let t = (f64::from(i) + 0.5) * dt;
            let w = seg.at(Time::from_secs(t)) - 0.01;
            let v_mid = v + (w - v) / tau * dt * 0.5;
            acc += v_mid * dt;
            v += (w - v_mid) / tau * dt;
        }
        assert!((end - v).abs() < 1e-6, "{end} vs {v}");
        assert!((area - acc).abs() < 1e-10, "{area} vs {acc}");
    }

    #[test]
    fn charge_sharing_conserves_charge_and_settles() {
        let (c_h, c_f) = (10e-9, C_SMOOTH);
        let m = &mut ExpMemo::default();
        let (vh, vf, _) = share(1.0, 0.0, 0.0, c_h, c_f, R_SMOOTH, 1.0, m);
        let want = c_h / (c_h + c_f);
        assert!((vh - want).abs() < 1e-12 && (vf - want).abs() < 1e-12);
        // A constant pin current drains the total charge.
        let i = 1e-9;
        let d = 1e-3;
        let (vh, vf, area) = share(2.0, 2.0, i, c_h, c_f, R_SMOOTH, d, m);
        let q = c_h * vh + c_f * vf;
        assert!((q - ((c_h + c_f) * 2.0 - i * d)).abs() < 1e-20);
        assert!(vf < vh && area < 2.0 * d);
    }

    #[test]
    fn pin_load_reproduces_an_affine_current() {
        let law = |v: f64| -50e-9 * (1.0 - v / 30.0);
        let l = pin_load(law);
        for v in [-3.0, 0.0, 4.0] {
            assert!(((v - l.v_th) / l.r_ohms - law(v)).abs() < 1e-18);
        }
        // Falling law: constant current at 2.5 V.
        let law = |v: f64| 0.5e-9 * (1.0 - v / 30.0);
        let l = pin_load(law);
        assert!(((2.5 - l.v_th) / l.r_ohms - law(2.5)).abs() < 1e-20);
    }

    /// Runs a link on synthetic inputs, computing the samples in chunks of `block`.
    /// ADC1 samples, comparator edges and final gain-pin voltages of a run.
    type Run = (Vec<[f64; 2]>, Vec<(Time, bool)>, [f64; 2]);

    fn run_link(block: usize, samples: u64) -> Run {
        let fs = 384_000.0;
        let period = Time(20_000);
        // Converter A only, filter open (FREQ −3 V), so the output is a tone the comparator
        // follows rather than a settling transient.
        let volts = [2.5, 2.0, 4.0, 5.0, -3.0, 0.0, 0.0, 4.5];
        let mut link = VoiceLink::new(
            VoiceLinkParams {
                analog: AnalogParams {
                    seed: 7,
                    ..AnalogParams::default()
                },
                block,
                ..VoiceLinkParams::default()
            },
            0.0,
            fs,
            Time::ZERO,
            |_, ch| (Segment::constant(Time::ZERO, volts[usize::from(ch)]), false),
            10e-9,
        );
        // A gain step on the left voice through its RC network, a pole switch, 500 Hz
        // reset pulses at sub-sample times, and a DAC2 sine.
        link.cv_event(CvEvent {
            side: 0,
            ch: 7,
            cause: CvCause::Connect,
            segment: Segment::constant(Time::from_us(500.0), 2.0),
        });
        link.cv_event(CvEvent {
            side: 0,
            ch: 7,
            cause: CvCause::Disconnect,
            segment: Segment::constant(Time::from_us(503.0), 2.0),
        });
        link.four_pole_edge(Time::from_us(700.3), true);
        let mut edges: Vec<(u8, Time, bool)> = (0..20u32)
            .flat_map(|k| {
                let t = Time::from_us(f64::from(k).mul_add(2000.0, 101.37));
                [(0, t, true), (0, t + Time::from_us(2.0), false)]
            })
            .chain((0..10u32).flat_map(|k| {
                let t = Time::from_us(f64::from(k).mul_add(3000.0, 55.5));
                [(1, t, true), (1, t + Time::from_us(2.0), false)]
            }))
            .collect();
        edges.sort_by_key(|e| e.1);
        let mut adc = Vec::new();
        let mut comp = Vec::new();
        let mut next = edges.iter().peekable();
        for k in 1..=samples {
            let t = Time(period.0 * k);
            // Inputs arrive before the sample that contains them is due.
            while let Some(&&(timer, te, level)) = next.peek().filter(|e| e.1 < t) {
                link.timer_edge(timer, te, level);
                next.next();
            }
            #[allow(clippy::cast_precision_loss)]
            let s = (k as f64 * 1e3 / fs * std::f64::consts::TAU).det_sin();
            link.push_dac2([0.5 * s, -0.5 * s]);
            link.instant(t);
            if link.pending() >= block {
                link.flush();
                adc.extend(link.take_adc1());
                comp.extend(link.take_comparator());
            }
        }
        link.flush();
        adc.extend(link.take_adc1());
        comp.extend(link.take_comparator());
        (adc, comp, [link.pin_voltage(0, 7), link.pin_voltage(1, 7)])
    }

    #[test]
    #[allow(clippy::float_cmp)] // bitwise identity is the point
    fn results_do_not_depend_on_the_block_size() {
        let n = 16_000;
        let (a1, c1, p1) = run_link(1, n);
        assert_eq!(a1.len(), 16_000);
        assert!(a1.iter().flatten().all(|v| v.is_finite()));
        let swing = a1.iter().map(|s| s[0]).fold(f64::NEG_INFINITY, f64::max)
            - a1.iter().map(|s| s[0]).fold(f64::INFINITY, f64::min);
        assert!(swing > 0.1, "the left voice sounds: {swing} V");
        assert!(c1.len() > 4, "the comparator switches: {}", c1.len());
        // The RC network smooths the gain step (τ ≈ 103 µs, then charge sharing).
        assert!(p1[0] < 4.5 && p1[0] > 2.0, "{p1:?}");
        for block in [7, 64, 1000] {
            let (a, c, p) = run_link(block, n);
            assert_eq!(a, a1, "block {block}");
            assert_eq!(c, c1, "block {block}");
            assert_eq!(p, p1, "block {block}");
        }
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn inline_right_slot_matches_threaded_bit_for_bit() {
        let fs = 384_000.0;
        let period = Time(20_000);
        let volts = [2.5, 2.0, 4.0, 5.0, -3.0, 0.0, 0.0, 4.5];
        let run = |parallel: bool, cross_tz: bool| {
            let mut link = VoiceLink::new(
                VoiceLinkParams {
                    analog: AnalogParams {
                        seed: 13,
                        precision: bluebox_analog::precision::Precision::Fast,
                        ..AnalogParams::default()
                    },
                    block: 128,
                    parallel,
                    ..VoiceLinkParams::default()
                },
                0.0,
                fs,
                Time::ZERO,
                |_, ch| (Segment::constant(Time::ZERO, volts[usize::from(ch)]), false),
                10e-9,
            );
            assert_eq!(matches!(link.right, RightSlot::Inline(_)), !parallel);
            link.cv_event(CvEvent {
                side: 1,
                ch: 7,
                cause: CvCause::Connect,
                segment: Segment::constant(Time::from_us(200.0), 3.0),
            });
            link.cv_event(CvEvent {
                side: 1,
                ch: 7,
                cause: CvCause::Disconnect,
                segment: Segment::constant(Time::from_us(205.0), 3.0),
            });
            link.four_pole_edge(Time::from_us(300.0), true);
            let mut adc = Vec::new();
            let mut comp = Vec::new();
            for k in 1..=1024u64 {
                if k % 8 == 1 {
                    let mut rec = TzFrame {
                        f0: [440.0, 660.0],
                        ..TzFrame::default()
                    };
                    if cross_tz && (256..640).contains(&k) {
                        rec.depth[5] = 13_107;
                        rec.osc = [8_192, -8_192];
                    }
                    link.queue_tz(rec);
                    link.next_tz_frame();
                }
                let t = Time(period.0 * k);
                #[allow(clippy::cast_precision_loss)]
                let s = (k as f64 * 1e3 / fs * std::f64::consts::TAU).det_sin();
                link.push_dac2([0.4 * s, -0.4 * s]);
                link.instant(t);
                if link.pending() >= 128 {
                    link.flush();
                    adc.extend(link.take_adc1());
                    comp.extend(link.take_comparator());
                }
            }
            link.flush();
            adc.extend(link.take_adc1());
            comp.extend(link.take_comparator());
            (adc, comp, link.right_tz_engaged)
        };
        for cross_tz in [false, true] {
            let (a_par, c_par, tz_par) = run(true, cross_tz);
            let (a_inl, c_inl, tz_inl) = run(false, cross_tz);
            assert_eq!(a_inl, a_par, "cross_tz={cross_tz}");
            assert_eq!(c_inl, c_par, "cross_tz={cross_tz}");
            assert_eq!(tz_inl, tz_par, "cross_tz={cross_tz}");
        }
    }

    #[test]
    fn fast_precision_const_cv_and_single_span() {
        let fs = 384_000.0;
        let period = Time(20_000);
        let volts = [2.5, 2.0, 4.0, 5.0, -3.0, 0.0, 0.0, 4.5];
        let mut link = VoiceLink::new(
            VoiceLinkParams {
                analog: AnalogParams {
                    seed: 5,
                    precision: bluebox_analog::precision::Precision::Fast,
                    ..AnalogParams::default()
                },
                block: 64,
                parallel: false,
                ..VoiceLinkParams::default()
            },
            0.0,
            fs,
            Time::ZERO,
            |_, ch| (Segment::constant(Time::ZERO, volts[usize::from(ch)]), false),
            10e-9,
        );
        // Single-span chunk (len == 1) in Precision::Fast must use fast_exp_pair cleanly
        // and detect constant channels via Signal::Const.
        link.push_dac2([0.0, 0.0]);
        link.instant(period);
        link.flush();
        // Direct constant channels (0, 2, 5, 6) must be flagged as Signal::Const without filling cv_buf.
        for ch in [0, 2, 5, 6] {
            assert_eq!(link.left.cv_const[ch], Some(volts[ch]), "ch {ch}");
            assert!(link.left.cv_buf[ch].is_empty(), "ch {ch} skipped fill");
        }
        // Multi-span event-free chunk should also detect constant direct channels and settled RC channels.
        for k in 2..=129u64 {
            link.push_dac2([0.0, 0.0]);
            link.instant(Time(period.0 * k));
        }
        link.flush();
        for ch in [0, 2, 5, 6] {
            assert_eq!(link.left.cv_const[ch], Some(volts[ch]), "multi ch {ch}");
            assert!(
                link.left.cv_buf[ch].is_empty(),
                "multi ch {ch} skipped fill"
            );
        }
        assert!(
            link.take_adc1()
                .all(|s| s[0].is_finite() && s[1].is_finite()),
            "outputs finite"
        );
    }

    #[test]
    fn next_tz_frame_tracks_right_engaged_cache() {
        let fs = 384_000.0;
        let period = Time(20_000);
        let volts = [2.5, 2.0, 4.0, 5.0, -3.0, 0.0, 0.0, 4.5];
        let mut link = VoiceLink::new(
            VoiceLinkParams {
                analog: AnalogParams {
                    seed: 9,
                    ..AnalogParams::default()
                },
                block: 64,
                parallel: false,
                ..VoiceLinkParams::default()
            },
            0.0,
            fs,
            Time::ZERO,
            |_, ch| (Segment::constant(Time::ZERO, volts[usize::from(ch)]), false),
            10e-9,
        );
        assert!(!link.right_tz_engaged);
        // Engage right voice TZFM (dest 1 = osc 4 -> osc 2).
        for frame in 0..8u64 {
            #[allow(clippy::cast_precision_loss)]
            let rec = TzFrame {
                f0: [440.0, 550.0 + frame as f64],
                depth: [0, 16_384, 0, 0, 0, 0],
                osc: [3_277, 6_554],
                ..TzFrame::default()
            };
            link.queue_tz(rec);
            link.next_tz_frame();
            for s in 0..8u64 {
                link.push_dac2([0.0, 0.0]);
                link.instant(Time(period.0 * (frame * 8 + s + 1)));
            }
        }
        link.flush();
        assert!(
            link.right_tz_engaged,
            "right voice TZFM engaged after chunk"
        );
        // Verify subsequent f0 change with idle depth sees right_tz_engaged == true and does not stay idle.
        let rec = TzFrame {
            f0: [440.0, 880.0],
            ..TzFrame::default()
        };
        link.queue_tz(rec);
        link.next_tz_frame();
        assert!(
            !link.tz_frame_idle,
            "f0 change while right engaged must upsample"
        );
    }
}
