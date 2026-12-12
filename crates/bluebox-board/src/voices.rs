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

use std::collections::VecDeque;

use bluebox_analog::board::{AnalogBoard, BoardOutput};
use bluebox_analog::comparator::{Comparator, ComparatorParams, LogicEdge};
use bluebox_analog::cv::CvPin;
use bluebox_analog::linalg::{Discretised, Matrix};
use bluebox_analog::rng::Rng;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Draw;
use bluebox_analog::voice::{Probes, VoiceOutput};

use crate::cv::{CvCause, CvEvent, CvLoad, Segment, Side};
use crate::time::{TICK_HZ, Time};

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
}

impl Default for VoiceLinkParams {
    fn default() -> Self {
        Self {
            analog: AnalogParams::default(),
            block: 64,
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

/// `∫₀ᵈ s(σ) dσ` for a segment rebased to the start of the interval (σ in seconds).
fn integral(s: &Segment, d: f64) -> f64 {
    s.terms
        .iter()
        .filter(|&&(c, _)| c != 0.0)
        .fold(s.a * d + 0.5 * s.b * d * d, |acc, &(c, tau)| {
            acc - c * tau * (-d / tau).exp_m1()
        })
}

#[allow(clippy::many_single_char_names)]
/// First-order low-pass `v̇ = (w − v)/τ` driven by `w = s + offset` (segment rebased to
/// the interval start) from `v0` over `d` seconds: `(v(d), ∫₀ᵈ v)`.
fn lowpass(s: &Segment, offset: f64, v0: f64, tau: f64, d: f64) -> (f64, f64) {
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
        p0 += k;
        end += k * (-d / ti).exp();
        area -= k * ti * (-d / ti).exp_m1();
    }
    let hom = v0 - p0;
    (
        hom.mul_add((-d / tau).exp(), end),
        area - hom * tau * (-d / tau).exp_m1(),
    )
}

#[allow(clippy::many_single_char_names)]
/// Two capacitors `c_h` (at `v_h`) and `c_f` (at `v_f`) joined by `r`, with a constant
/// current `i` drawn from the `c_f` node, after `d` seconds: `(v_h, v_f, ∫₀ᵈ v_f)`.
fn share(v_h: f64, v_f: f64, i: f64, c_h: f64, c_f: f64, r: f64, d: f64) -> (f64, f64, f64) {
    let ct = c_h + c_f;
    let tau = r * c_h * c_f / ct;
    let q0 = c_h.mul_add(v_h, c_f * v_f);
    let d0 = v_h - v_f;
    let d_inf = i * tau / c_f;
    let dd = (d0 - d_inf).mul_add((-d / tau).exp(), d_inf);
    let q = i.mul_add(-d, q0);
    let vf = c_h.mul_add(-dd, q) / ct;
    let q_area = q0 * d - 0.5 * i * d * d;
    let d_area = d_inf * d - (d0 - d_inf) * tau * (-d / tau).exp_m1();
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
        let seg = self.seg.rebased(s0);
        if !self.rc {
            return integral(&seg, d);
        }
        let i = current(self.v_f);
        if self.connected {
            let tau = R_SMOOTH * C_SMOOTH;
            let (v, area) = lowpass(&seg, -i * R_SMOOTH, self.v_f, tau, d);
            self.v_f = v;
            self.v_h = seg.at(seg.t0 + (s1 - s0));
            area
        } else {
            let (vh, vf, area) = share(self.v_h, self.v_f, i, c_h, C_SMOOTH, R_SMOOTH, d);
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
        Self {
            phi: std::array::from_fn(|i| std::array::from_fn(|j| dz.phi[(i, j)])),
            g0: std::array::from_fn(|i| dz.gamma0[(i, 0)]),
            g1: std::array::from_fn(|i| dz.gamma1[(i, 0)]),
            x: [0.0; 4],
            u: 0.0,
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

/// The comparator [`AnalogBoard::new`] builds for parameters `p` (same random stream,
/// same reference supply), for running it outside the board.
fn board_comparator(p: &AnalogParams, board: &AnalogBoard) -> Comparator {
    let mut d = Draw::new(Rng::stream(p.seed, "board.comparator"), p.tolerances);
    let mut cp = ComparatorParams::draw(&mut d);
    cp.v_ref_supply = board.supplies().v5a;
    Comparator::new(
        cp,
        p.sample_rate_hz,
        bluebox_analog::physics::kelvin(p.temperature_c),
        p.noise.then_some(p.seed),
    )
}

/// The analog voice board on the codec's sample grid.
pub struct VoiceLink {
    analog: AnalogBoard,
    /// The board's comparator, run here (the voices are processed on two threads,
    /// outside [`AnalogBoard::process`]; see [`process_voices`]).
    comparator_model: Comparator,
    scratch: [VoiceOutput; 2],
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
    ch: [[PinChannel; 8]; 2],
    reset: [VecDeque<LogicEdge>; 2],
    range: [VecDeque<LogicEdge>; 2],
    four_pole: VecDeque<LogicEdge>,
    dac2: VecDeque<[f64; 2]>,
    dac2_last: [f64; 2],
    filters: [ReconstructionFilter; 2],
    // Per-chunk buffers.
    cv_buf: [[Vec<f64>; 8]; 2],
    dac2_buf: [Vec<f64>; 2],
    edge_buf: [Vec<LogicEdge>; 5],
    out: BoardOutput,
    adc1: Vec<[f64; 2]>,
    comparator: Vec<(Time, bool)>,
    capture: Option<Vec<[f64; 2]>>,
    probes: Option<Box<[Probes; 2]>>,
    ct: [Vec<f64>; 2],
    stages: Option<Box<[Probes; 2]>>,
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
        let analog = AnalogBoard::new(ap);
        let comparator_model = board_comparator(&ap, &analog);
        let h = 1.0 / fs;
        let ch = std::array::from_fn(|side| {
            std::array::from_fn(|k| {
                let (pin, rc) = CHANNEL_PINS[k];
                let (seg, connected) = cv(side, k as u8);
                PinChannel::new(pin, rc, seg, connected, start)
            })
        });
        Self {
            analog,
            comparator_model,
            scratch: Default::default(),
            block: p.block.max(1),
            origin,
            h,
            index: 0,
            start,
            pending: VecDeque::new(),
            hold_cap,
            ch,
            reset: Default::default(),
            range: Default::default(),
            four_pole: VecDeque::new(),
            dac2: VecDeque::new(),
            dac2_last: [0.0; 2],
            filters: [ReconstructionFilter::new(h), ReconstructionFilter::new(h)],
            cv_buf: Default::default(),
            dac2_buf: Default::default(),
            edge_buf: Default::default(),
            out: BoardOutput::default(),
            adc1: Vec::new(),
            comparator: Vec::new(),
            capture: None,
            probes: None,
            ct: Default::default(),
            stages: None,
            comparator_edges: 0,
            late_edges: 0,
        }
    }

    /// The analog board.
    #[must_use]
    pub const fn analog(&self) -> &AnalogBoard {
        &self.analog
    }

    /// The analog board, mutably (temperature changes).
    pub const fn analog_mut(&mut self) -> &mut AnalogBoard {
        &mut self.analog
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
        self.ch[side][usize::from(ch)].last
    }

    /// The hold-capacitor load matching the voice chip's input on `(side, ch)`.
    #[must_use]
    pub fn load(&self, side: Side, ch: u8) -> CvLoad {
        let voice = &self.analog.voices()[side];
        let pin = CHANNEL_PINS[usize::from(ch)].0;
        pin_load(|v| voice.cv_pin_current(pin, v))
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

    /// Starts or stops recording each voice's timing-capacitor voltage at the end of
    /// every sample.
    pub fn set_ct_capture(&mut self, on: bool) {
        self.probes = on.then(Box::default);
        self.ct = Default::default();
    }

    /// Takes the recorded timing-capacitor voltages `[left, right]`.
    pub fn take_ct(&mut self) -> [Vec<f64>; 2] {
        std::mem::take(&mut self.ct)
    }

    /// Starts or stops recording every internal signal of both voices (mixer, pin 15,
    /// filter output, VCA, I/V, ADC1 and the control pins) at the analog rate.
    pub fn set_stage_capture(&mut self, on: bool) {
        if on && self.probes.is_none() {
            self.probes = Some(Box::default());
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
        self.ch[e.side][usize::from(e.ch)].pending.push_back(e);
    }

    /// DSP timer `timer` (0 = left, 1 = right) pin level change at `t`.
    pub fn timer_edge(&mut self, timer: u8, t: Time, level: bool) {
        let e = LogicEdge::new(self.analog_time(t), level);
        self.reset[usize::from(timer & 1)].push_back(e);
    }

    /// Range-switch drive of `side` changes at `t` (buffer delay included).
    pub fn range_edge(&mut self, side: Side, t: Time, level: bool) {
        let e = LogicEdge::new(self.analog_time(t), level);
        self.range[side].push_back(e);
    }

    /// The pole-switch drive changes at `t` (high = four-pole).
    pub fn four_pole_edge(&mut self, t: Time, level: bool) {
        let e = LogicEdge::new(self.analog_time(t), level);
        self.four_pole.push_back(e);
    }

    /// The next oversampled DAC2 output `[left, right]` (differential volts). Samples
    /// are applied in order, one per analog sample, starting with the next sample to
    /// be queued. ASSUMPTION: the codec's interpolator delay is not modelled, so DAC2
    /// reaches the voices one frame after the DSP wrote it.
    pub fn push_dac2(&mut self, v: [f64; 2]) {
        if self.dac2.len() >= self.pending.len() + DAC2_QUEUE {
            self.dac2.pop_front();
        }
        self.dac2.push_back(v);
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
    fn chunk(&mut self, n: usize) {
        for side in 0..2 {
            for b in &mut self.cv_buf[side] {
                b.clear();
            }
            self.dac2_buf[side].clear();
        }
        for k in 0..n {
            let ta = self.start;
            let tb = self.pending[k].max(ta);
            for (side, chans) in self.ch.iter_mut().enumerate() {
                let voice = &self.analog.voices()[side];
                for (c, buf) in chans.iter_mut().zip(&mut self.cv_buf[side]) {
                    let pin = c.pin;
                    let v = c.sample(ta, tb, &|v| voice.cv_pin_current(pin, v), self.hold_cap);
                    buf.push(v);
                }
            }
            // DAC2: the reconstruction filter moves linearly to this sample's value.
            let u = self.dac2.pop_front().unwrap_or(self.dac2_last);
            self.dac2_last = u;
            for ((f, buf), u) in self.filters.iter_mut().zip(&mut self.dac2_buf).zip(u) {
                buf.push(f.step(u));
            }
            self.start = tb;
        }
        self.pending.drain(..n);

        // Logic edges inside the chunk, with the voices' own sample arithmetic.
        let h = self.h;
        let t_start = self.index as f64 * h;
        let t_last = (self.index + n as u64 - 1) as f64 * h;
        let t_end = t_last + h;
        let t_pole = 0.5f64.mul_add(h, t_last);
        let mut late = 0;
        let mut take = |q: &mut VecDeque<LogicEdge>, buf: &mut Vec<LogicEdge>, until: f64| {
            buf.clear();
            while let Some(e) = q.front().filter(|e| e.time < until) {
                // (Within a nanosecond: board-time rounding.)
                if e.time < t_start - 1e-9 {
                    late += 1;
                }
                buf.push(LogicEdge::new(e.time.max(t_start), e.high));
                q.pop_front();
            }
        };
        let [r0, r1, g0, g1, fp] = &mut self.edge_buf;
        take(&mut self.reset[0], r0, t_end);
        take(&mut self.reset[1], r1, t_end);
        take(&mut self.range[0], g0, t_end);
        take(&mut self.range[1], g1, t_end);
        take(&mut self.four_pole, fp, t_pole);
        self.late_edges += late;

        let v5a = self.analog.supplies().v5a;
        let left = voice_inputs(&self.cv_buf[0], &self.dac2_buf[0], v5a, r0, g0, fp);
        let right = voice_inputs(&self.cv_buf[1], &self.dac2_buf[1], v5a, r1, g1, fp);
        process_voices(
            &mut self.analog,
            &mut self.comparator_model,
            &mut self.scratch,
            self.probes.as_deref_mut(),
            &mut self.out,
            n,
            [&left, &right],
        );
        if let Some(p) = &self.probes {
            for (ct, p) in self.ct.iter_mut().zip(p.iter()) {
                ct.extend_from_slice(&p.ct);
            }
            if let Some(st) = &mut self.stages {
                for (s, p) in st.iter_mut().zip(p.iter()) {
                    s.extend_from(p);
                }
            }
        }

        self.adc1.extend_from_slice(&self.out.adc1);
        if let Some(c) = &mut self.capture {
            c.extend_from_slice(&self.out.adc1);
        }
        self.comparator_edges += self.out.comparator.len() as u64;
        for e in &self.out.comparator {
            let t = Time(e.time.mul_add(TICK_HZ as f64, self.origin).round().max(0.0) as u64);
            self.comparator.push((t, e.high));
        }
        self.index += n as u64;
    }
}

/// [`AnalogBoard::process`] with the two voices on two threads: each voice depends only
/// on its own inputs, and the comparator `cmp` then sees both outputs in sample order,
/// exactly as there.
fn process_voices(
    analog: &mut AnalogBoard,
    cmp: &mut Comparator,
    scratch: &mut [VoiceOutput; 2],
    probes: Option<&mut [Probes; 2]>,
    out: &mut BoardOutput,
    n: usize,
    inputs: [&VoiceInputs<'_>; 2],
) {
    let t0 = analog.voices()[0].time();
    let h = 1.0 / analog.voices()[0].sample_rate();
    let [pl, pr] = probes.map_or([None, None], |[a, b]| [Some(a), Some(b)]);
    let [vl, vr] = analog.voices_mut();
    let [sl, sr] = scratch;
    // Short chunks are not worth a thread.
    if n >= PARALLEL_MIN {
        std::thread::scope(|s| {
            let right = s.spawn(|| vr.process(n, inputs[1], sr, pr));
            vl.process(n, inputs[0], sl, pl);
            right.join().expect("right voice");
        });
    } else {
        vl.process(n, inputs[0], sl, pl);
        vr.process(n, inputs[1], sr, pr);
    }
    out.adc1.clear();
    out.comparator.clear();
    out.adc1
        .extend(sl.adc1.iter().zip(&sr.adc1).map(|(&l, &r)| [l, r]));
    for (i, (&a, &b)) in (1u32..).zip(sl.iv_out.iter().zip(&sr.iv_out)) {
        // (As the board computes it: sample i ends at t0 + i·h.)
        let t_end = f64::from(i).mul_add(h, t0);
        cmp.step(t_end, a, b, &mut out.comparator);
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
fn voice_inputs<'a>(
    cv: &'a [Vec<f64>; 8],
    dac2: &'a [f64],
    v5a: f64,
    reset: &'a [LogicEdge],
    range: &'a [LogicEdge],
    four_pole: &'a [LogicEdge],
) -> VoiceInputs<'a> {
    VoiceInputs {
        cv: CvInputs {
            wave_shape_a: Signal::Samples(&cv[0]),
            pulse_width_a: Signal::Samples(&cv[1]),
            wave_select: Signal::Samples(&cv[2]),
            balance: Signal::Samples(&cv[3]),
            frequency: Signal::Samples(&cv[4]),
            filter_mod: Signal::Samples(&cv[5]),
            resonance: Signal::Samples(&cv[6]),
            gain: Signal::Samples(&cv[7]),
            pulse_width_b: Signal::Const(v5a),
            ..CvInputs::stock()
        },
        reset,
        range,
        four_pole,
        dac2: Signal::Samples(dac2),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two-thread voice processing gives exactly what the board's own `process`
    /// gives (voice outputs and comparator edges), for chunks above and below the
    /// threading threshold.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn parallel_voices_match_the_board() {
        let p = AnalogParams {
            sample_rate_hz: 384_000.0,
            ..AnalogParams::default()
        };
        let mut board = AnalogBoard::new(p);
        let mut split = AnalogBoard::new(p);
        let mut cmp = board_comparator(&p, &split);
        let mut scratch: [VoiceOutput; 2] = Default::default();
        let (mut a, mut b) = (BoardOutput::default(), BoardOutput::default());
        let v5a = board.supplies().v5a;
        let mut k = 0usize;
        for n in [PARALLEL_MIN * 4, 7, PARALLEL_MIN, 300] {
            // Mid-scale CVs with a slow sweep on the first ones, a tone on DAC2.
            let cv: [Vec<f64>; 8] = std::array::from_fn(|c| {
                (0..n)
                    .map(|i| 2.5 + 0.5 * ((k + i) as f64 * 1e-3 * (c + 1) as f64).sin())
                    .collect()
            });
            let dac2: Vec<f64> = (0..n)
                .map(|i| 0.8 * ((k + i) as f64 * 0.02).sin())
                .collect();
            let inp = voice_inputs(&cv, &dac2, v5a, &[], &[], &[]);
            board.process(n, [&inp, &inp], &mut a, None);
            process_voices(
                &mut split,
                &mut cmp,
                &mut scratch,
                None,
                &mut b,
                n,
                [&inp, &inp],
            );
            assert_eq!(a.adc1, b.adc1, "chunk of {n}");
            assert_eq!(a.comparator, b.comparator, "chunk of {n}");
            k += n;
        }
    }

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
                let y = f.step((std::f64::consts::TAU * hz * t).sin());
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
        let (end, area) = lowpass(&seg, -0.01, 0.3, tau, d);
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
        let (vh, vf, _) = share(1.0, 0.0, 0.0, c_h, c_f, R_SMOOTH, 1.0);
        let want = c_h / (c_h + c_f);
        assert!((vh - want).abs() < 1e-12 && (vf - want).abs() < 1e-12);
        // A constant pin current drains the total charge.
        let i = 1e-9;
        let d = 1e-3;
        let (vh, vf, area) = share(2.0, 2.0, i, c_h, c_f, R_SMOOTH, d);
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
            let s = (k as f64 * 1e3 / fs * std::f64::consts::TAU).sin();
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
}
