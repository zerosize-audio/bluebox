//! Real-time benchmark of one voice at the default 8 × 48 kHz rate, swept over pitch,
//! oscillator range, resonance and pole count, plus the two-voice board at one pitch.
//!
//! ```text
//! cargo run --release -p bluebox-analog --example realtime [quiet] [HZ] [options]
//! ```
//!
//! * `quiet` — noise off;
//! * `HZ` — sweep only this pitch (default: 30 Hz … 8 kHz);
//! * `--seconds S` — simulated time per configuration (default 1);
//! * `--repeat N` — run each configuration N times and keep the fastest (default 1);
//! * `--res V` — resonance CV of the "resonance on" configurations (default 3.6 V; the
//!   filter self-oscillates above ≈ 4 V);
//! * `--fast` — [`Precision::Fast`] numerics (default: the reference);
//! * `--const-cv` — constant control voltages (default: per-sample drift, as the board's
//!   sample-and-holds deliver them);
//! * `--pulse US` — width of the oscillator-reset pulses, µs (default 2; the firmware's
//!   factory calibration uses 3);
//! * `--seed N` — the voice's tolerance draw (default 1);
//! * `--temp C` — ambient temperature, °C (default: the voice's default);
//! * `--reset-direct TOL` — integrate every reset directly at per-step tolerance `TOL` V
//!   (the reference the reset tables are checked against; very slow);
//! * `--dump DIR` — write each configuration's ADC1 samples (little-endian f64) to `DIR`;
//! * `--compare DIR` — compare each configuration's ADC1 with a dump in `DIR` and report
//!   the largest deviation in dB relative to the codec full scale (3.1 V peak);
//! * `--tzfm CORE` — thru-zero FM on (`circuit` or `ideal`): a sine modulator at 1.41 ×
//!   the pitch, depth swept 0.05 … 1 … 0.05 over each run (through zero for depth > ¼),
//!   `f₀` given per block; the board benchmark then runs osc 2 → osc 1 cross
//!   modulation in lock-step.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use bluebox_analog::board::{AnalogBoard, BoardOutput, BoardParams};
use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::dco::ResetSolver;
use bluebox_analog::precision::Precision;
use bluebox_analog::reset::OracleTolerance;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{Voice, VoiceOutput, VoiceParams};

const BLOCK: usize = 384;
/// Codec ADC full scale (peak, differential), V.
const FULL_SCALE: f64 = 3.1;

#[derive(Debug, Clone, Copy)]
struct Config {
    pitch: f64,
    high_range: bool,
    resonance: f64,
    four_pole: bool,
}

impl Config {
    fn name(self) -> String {
        format!(
            "{}Hz_{}_{}_{}",
            self.pitch,
            if self.high_range { "hi" } else { "lo" },
            if self.resonance > 0.0 { "res" } else { "nores" },
            if self.four_pole { "4p" } else { "2p" },
        )
    }
}

/// Block-wise stimulus: reset train, drifting CVs and the first block's switch edges.
struct Stimulus {
    cfg: Config,
    pulse: f64,
    drift: bool,
    fs: f64,
    next_reset: f64,
    carry: Vec<LogicEdge>,
    resets: Vec<LogicEdge>,
    cv: [Vec<f64>; 8],
}

impl Stimulus {
    fn new(cfg: Config, drift: bool, fs: f64, pulse: f64) -> Self {
        Self {
            cfg,
            pulse,
            drift,
            fs,
            next_reset: 1.0 / cfg.pitch,
            carry: Vec::new(),
            resets: Vec::new(),
            cv: Default::default(),
        }
    }

    /// Fills block `b` and returns its inputs.
    fn block(&mut self, b: usize) -> VoiceInputs<'_> {
        const FOUR_POLE: [LogicEdge; 1] = [LogicEdge::new(0.0, true)];
        const RANGE: [LogicEdge; 1] = [LogicEdge::new(0.0, true)];
        let c = self.cfg;
        let t0 = (b * BLOCK) as f64 / self.fs;
        let t1 = ((b + 1) * BLOCK) as f64 / self.fs;
        // Reset pulses from the timer, split across blocks where they straddle.
        self.resets.clear();
        self.resets.append(&mut self.carry);
        while self.next_reset < t1 {
            for e in [
                LogicEdge::new(self.next_reset, true),
                LogicEdge::new(self.next_reset + self.pulse, false),
            ] {
                if e.time < t1 {
                    self.resets.push(e);
                } else {
                    self.carry.push(e);
                }
            }
            self.next_reset += 1.0 / c.pitch;
        }
        // Saw peak 2.5 V: V_WS = 2.5 V·R_T·C_T·f (the converter's input tops out at 5 V).
        let r_t = if c.high_range { 18.2e3 } else { 100e3 };
        let v_ws = (2.5 * r_t * 10e-9 * c.pitch).min(5.0);
        let d = f64::from(u8::from(self.drift));
        for v in &mut self.cv {
            v.clear();
        }
        for i in 0..BLOCK {
            let t = t0 + i as f64 / self.fs;
            // Sample-and-hold droop: a 1 mV sawtooth at 37 Hz on every pin.
            let droop = d * 1e-3 * (t * 37.0).fract();
            // Filter sweep ≈ 3 kHz … 50 kHz (a higher FREQ voltage lowers the cutoff).
            let sweep = (-1.5f64).mul_add((std::f64::consts::TAU * 0.5 * t).sin(), -1.9);
            self.cv[0].push(v_ws - droop);
            self.cv[1].push(2.4 - droop);
            self.cv[2].push(1.8 + droop);
            self.cv[3].push(2.0 - droop);
            self.cv[4].push(sweep);
            self.cv[5].push(c.resonance + droop);
            self.cv[6].push(3.0 - droop);
            self.cv[7].push(0.5 + droop);
        }
        let [ws, pw, wsel, bal, freq, res, gain, fmod] = &self.cv;
        VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Samples(ws),
                pulse_width_a: Signal::Samples(pw),
                wave_select: Signal::Samples(wsel),
                balance: Signal::Samples(bal),
                frequency: Signal::Samples(freq),
                resonance: Signal::Samples(res),
                gain: Signal::Samples(gain),
                filter_mod: Signal::Samples(fmod),
                ..CvInputs::stock()
            },
            reset: &self.resets,
            four_pole: if b == 0 && c.four_pole {
                &FOUR_POLE
            } else {
                &[]
            },
            range: if b == 0 && c.high_range { &RANGE } else { &[] },
            ..VoiceInputs::default()
        }
    }
}

struct Options {
    noise: bool,
    seed: u64,
    temp: Option<f64>,
    pulse: f64,
    reset: ResetSolver,
    precision: Precision,
    drift: bool,
    seconds: f64,
    resonance: f64,
    repeat: usize,
    pitch: Option<f64>,
    dump: Option<PathBuf>,
    compare: Option<PathBuf>,
    tzfm: Option<TzCore>,
}

fn options() -> Options {
    let mut o = Options {
        noise: true,
        seed: 1,
        temp: None,
        pulse: 2e-6,
        reset: ResetSolver::Tabulated,
        precision: Precision::Reference,
        drift: true,
        seconds: 1.0,
        resonance: 3.6,
        repeat: 1,
        pitch: None,
        dump: None,
        compare: None,
        tzfm: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "quiet" => o.noise = false,
            "--const-cv" => o.drift = false,
            "--fast" => o.precision = Precision::Fast,
            "--seconds" => o.seconds = args.next().and_then(|s| s.parse().ok()).unwrap_or(1.0),
            "--res" => o.resonance = args.next().and_then(|s| s.parse().ok()).unwrap_or(3.6),
            "--repeat" => o.repeat = args.next().and_then(|s| s.parse().ok()).unwrap_or(1),
            "--seed" => o.seed = args.next().and_then(|s| s.parse().ok()).unwrap_or(1),
            "--temp" => o.temp = args.next().and_then(|s| s.parse().ok()),
            "--pulse" => o.pulse = args.next().and_then(|s| s.parse().ok()).unwrap_or(2.0) * 1e-6,
            "--reset-direct" => {
                let tol: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(1e-13);
                o.reset = ResetSolver::Direct(OracleTolerance {
                    v: tol,
                    vb: tol * 1e3,
                });
            }
            "--dump" => o.dump = args.next().map(PathBuf::from),
            "--compare" => o.compare = args.next().map(PathBuf::from),
            "--tzfm" => {
                o.tzfm = match args.next().as_deref() {
                    Some("ideal") => Some(TzCore::Ideal),
                    Some("naive") => Some(TzCore::Naive),
                    _ => Some(TzCore::Circuit),
                }
            }
            other => o.pitch = other.parse().ok(),
        }
    }
    o
}

/// Thru-zero FM inputs: a sine modulator at 1.41 × the pitch, depth swept
/// 0.05 → 1 → 0.05 over `seconds`.
#[derive(Default)]
struct TzStim {
    depth: Vec<f64>,
    m: Vec<f64>,
}

impl TzStim {
    fn block(&mut self, b: usize, pitch: f64, fs: f64, seconds: f64) -> TzfmInputs<'_> {
        self.depth.clear();
        self.m.clear();
        for i in 0..BLOCK {
            let t = (b * BLOCK + i + 1) as f64 / fs;
            let u = (t / seconds).min(1.0);
            self.depth
                .push(0.95f64.mul_add(1.0 - 2.0f64.mul_add(u, -1.0).abs(), 0.05));
            self.m
                .push((std::f64::consts::TAU * 1.41 * pitch * t).sin());
        }
        TzfmInputs {
            depth: Signal::Samples(&self.depth),
            modulator: Modulator::Samples(Signal::Samples(&self.m)),
            f0: Some(Signal::Const(pitch)),
            sync: &[],
        }
    }
}

/// One voice over one configuration, `o.repeat` times: returns the best real-time factor
/// and the ADC1 samples.
fn run_voice(o: &Options, cfg: Config) -> (f64, Vec<f64>) {
    let mut best = (0.0, Vec::new());
    for _ in 0..o.repeat.max(1) {
        let (rt, adc) = run_voice_once(o, cfg);
        if rt > best.0 {
            best = (rt, adc);
        }
    }
    best
}

fn run_voice_once(o: &Options, cfg: Config) -> (f64, Vec<f64>) {
    let mut voice = Voice::new(VoiceParams {
        seed: o.seed,
        noise: o.noise,
        precision: o.precision,
        ..VoiceParams::default()
    });
    if let Some(t) = o.temp {
        voice.set_ambient_temperature(t);
    }
    voice.set_reset_solver(o.reset);
    voice.set_tzfm(o.tzfm.map(|core| TzfmConfig {
        core,
        params: TzfmParams::draw(o.seed, Tolerances::typical()),
        thru_zero: true,
    }));
    let fs = voice.sample_rate();
    let blocks = (o.seconds * fs / BLOCK as f64) as usize;
    let mut stim = Stimulus::new(cfg, o.drift, fs, o.pulse);
    let mut out = VoiceOutput::default();
    let mut adc = Vec::with_capacity(blocks * BLOCK);
    let mut busy = 0.0;
    let mut tz = TzStim::default();
    for b in 0..blocks {
        let inputs = stim.block(b);
        let tz_inputs = o.tzfm.map(|_| tz.block(b, cfg.pitch, fs, o.seconds));
        let start = Instant::now();
        match &tz_inputs {
            Some(t) => voice.process_tzfm(BLOCK, &inputs, t, &mut out, None),
            None => voice.process(BLOCK, &inputs, &mut out, None),
        }
        busy += start.elapsed().as_secs_f64();
        adc.extend_from_slice(&out.adc1);
    }
    (o.seconds / busy, adc)
}

/// Largest deviation between `a` and the dump `path`, dB re full scale.
fn deviation_db(a: &[f64], path: &PathBuf) -> f64 {
    let bytes = std::fs::read(path).expect("reference dump");
    let max = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .zip(a)
        .fold(0.0f64, |m, (r, x)| m.max((r - x).abs()));
    if max == 0.0 {
        f64::NEG_INFINITY
    } else {
        20.0 * (max / FULL_SCALE).log10()
    }
}

/// The two-voice board with the comparator at `pitch` (the original benchmark).
fn run_board(o: &Options, pitch: f64) -> f64 {
    let mut board = AnalogBoard::new(BoardParams {
        noise: o.noise,
        precision: o.precision,
        ..BoardParams::default()
    });
    let fs = board.voices()[0].sample_rate();
    let cfg = Config {
        pitch,
        high_range: pitch > 1000.0,
        resonance: 1.5,
        four_pole: true,
    };
    let mut stim = Stimulus::new(cfg, o.drift, fs, o.pulse);
    let blocks = (o.seconds * fs / BLOCK as f64) as usize;
    let mut out = BoardOutput::default();
    if let Some(core) = o.tzfm {
        board.voices_mut()[0].set_tzfm(Some(TzfmConfig {
            core,
            params: TzfmParams::draw(o.seed, Tolerances::typical()),
            thru_zero: true,
        }));
    }
    let start = Instant::now();
    for b in 0..blocks {
        let inputs = stim.block(b);
        if o.tzfm.is_some() {
            let depth = 0.95f64.mul_add(
                1.0 - 2.0f64.mul_add(b as f64 / blocks as f64, -1.0).abs(),
                0.05,
            );
            let tz = TzfmInputs {
                depth: Signal::Const(depth),
                modulator: Modulator::OtherVoice,
                f0: Some(Signal::Const(pitch)),
                sync: &[],
            };
            board.process_tzfm(BLOCK, [&inputs, &inputs], [Some(&tz), None], &mut out, None);
        } else {
            board.process(BLOCK, [&inputs, &inputs], &mut out, None);
        }
    }
    o.seconds / start.elapsed().as_secs_f64()
}

fn main() {
    let o = options();
    let pitches = o.pitch.map_or_else(
        || vec![30.0, 110.0, 440.0, 1760.0, 4000.0, 8000.0],
        |p| vec![p],
    );
    if let Some(d) = &o.dump {
        std::fs::create_dir_all(d).expect("dump directory");
    }
    let mut factors = Vec::new();
    let mut worst_dev = f64::NEG_INFINITY;
    for &pitch in &pitches {
        for high_range in [false, true] {
            for resonance in [0.0, o.resonance] {
                for four_pole in [false, true] {
                    let cfg = Config {
                        pitch,
                        high_range,
                        resonance,
                        four_pole,
                    };
                    let (rt, adc) = run_voice(&o, cfg);
                    let mut line = format!("{:<24} {rt:7.2}x", cfg.name());
                    if let Some(d) = &o.dump {
                        let bytes: Vec<u8> = adc.iter().flat_map(|v| v.to_le_bytes()).collect();
                        std::fs::write(d.join(cfg.name()), bytes).expect("dump");
                    }
                    if let Some(d) = &o.compare {
                        let dev = deviation_db(&adc, &d.join(cfg.name()));
                        worst_dev = worst_dev.max(dev);
                        let _ = write!(line, "   max dev {dev:8.1} dBFS");
                    }
                    println!("{line}");
                    factors.push(rt);
                }
            }
        }
    }
    factors.sort_by(f64::total_cmp);
    println!(
        "one voice, {:?}, {} configurations, noise {}, {} CVs: worst {:.2}x, median {:.2}x, best {:.2}x real time",
        o.precision,
        factors.len(),
        if o.noise { "on" } else { "off" },
        if o.drift { "drifting" } else { "constant" },
        factors[0],
        factors[factors.len() / 2],
        factors[factors.len() - 1],
    );
    if o.compare.is_some() {
        println!("largest deviation from the reference dump: {worst_dev:.1} dBFS");
    }
    let pitch = o.pitch.unwrap_or(220.0);
    println!(
        "two voices + comparator at {pitch} Hz: {:.2}x real time",
        run_board(&o, pitch)
    );
}
