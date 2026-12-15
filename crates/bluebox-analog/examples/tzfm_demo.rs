//! Thru-zero FM demos: renders the analog voice (converter → mixer → filter → VCA →
//! output stage → codec input) with the TZFM add-on on oscillator 1, decimated to 48 kHz
//! by the AD1836's own decimation filter, as 24-bit stereo WAV files.
//!
//! ```text
//! cargo run --release -p bluebox-analog --example tzfm_demo -- OUT_DIR [circuit|ideal|naive|all]
//! ```
//!
//! Per core (`circuit`, `ideal`; `naive` renders only the saw sweep):
//!
//! * `<core>_saw_sweeps.wav` — saw at 220 Hz modulated by a sine digital oscillator
//!   (`bluebox_mathosc::band_limited`, computed at the voice rate), depth swept 0 → 1 over
//!   20 s at carrier:modulator 1:1, 1:2 and 3.7:1;
//! * `<core>_tri_pulse_sweeps.wav` — the same three sweeps (10 s each) with the
//!   triangle, then with a 25 % pulse;
//! * `<core>_cross.wav` — oscillator 2 of the other voice (saw) modulating oscillator 1,
//!   both voices processed in lock-step: 1:1.003, 1:1.5 and 3.7:1, 20 s sweeps each;
//! * `<core>_phrase.wav` — a short phrase with a per-note depth envelope and a moving
//!   filter.
//!
//! The first 0.25 s (power-up settling) are dropped and each file is normalised to a
//! −1 dBFS peak (the gain is printed).
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::f64::consts::TAU;
use std::path::{Path, PathBuf};

use ad1836::dsp::{Decimator, Oversampling};
use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{Voice, VoiceOutput, VoiceParams, process_pair};
use bluebox_mathosc::{BandLimit, MAX_HARMONIC, band_limited_with};

const FS: f64 = 384_000.0;
const BLOCK: usize = 384;
/// Timer reset pulse width, s.
const PULSE: f64 = 2e-6;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Wave {
    Saw,
    Tri,
    /// Pulse only, high for the first `w` of the cycle.
    Pulse(f64),
}

/// What every block of a render needs, as functions of time (s).
struct Score {
    seconds: f64,
    /// Carrier pitch (the timer frequency).
    pitch: Box<dyn Fn(f64) -> f64>,
    depth: Box<dyn Fn(f64) -> f64>,
    /// Modulator frequency (digital oscillator, or the other voice's pitch).
    mod_freq: Box<dyn Fn(f64) -> f64>,
    wave: Box<dyn Fn(f64) -> Wave>,
    /// Filter FREQUENCY pin voltage (higher = lower cutoff).
    cutoff: Box<dyn Fn(f64) -> f64>,
    resonance: f64,
}

/// One oscillator's timer and control voltages, block by block.
struct Osc {
    next_reset: f64,
    carry: Vec<LogicEdge>,
    resets: Vec<LogicEdge>,
    ws: Vec<f64>,
    pw: Vec<f64>,
    wsel: Vec<f64>,
    freq: Vec<f64>,
}

impl Osc {
    fn new() -> Self {
        Self {
            next_reset: 1e-3,
            carry: Vec::new(),
            resets: Vec::new(),
            ws: Vec::new(),
            pw: Vec::new(),
            wsel: Vec::new(),
            freq: Vec::new(),
        }
    }

    /// Fills block `b` for an oscillator at `pitch(t)` with `wave(t)`.
    fn block(
        &mut self,
        voice: &Voice,
        b: usize,
        pitch: &dyn Fn(f64) -> f64,
        wave: &dyn Fn(f64) -> Wave,
        cutoff: &dyn Fn(f64) -> f64,
        resonance: f64,
    ) -> VoiceInputs<'_> {
        let t0 = (b * BLOCK) as f64 / FS;
        let t1 = ((b + 1) * BLOCK) as f64 / FS;
        self.resets.clear();
        self.resets.append(&mut self.carry);
        while self.next_reset < t1 {
            let t = self.next_reset;
            for e in [LogicEdge::new(t, true), LogicEdge::new(t + PULSE, false)] {
                if e.time < t1 {
                    self.resets.push(e);
                } else {
                    self.carry.push(e);
                }
            }
            self.next_reset += 1.0 / pitch(t);
        }
        let p = &voice.components().converter_a;
        self.ws.clear();
        self.pw.clear();
        self.wsel.clear();
        self.freq.clear();
        for i in 0..BLOCK {
            let t = (i as f64).mul_add(1.0 / FS, t0);
            let (span, wsel, pw) = match wave(t) {
                Wave::Saw => (2.5, 4.0, -1.0),
                Wave::Tri => (5.0, 4.0, -1.0),
                Wave::Pulse(w) => (2.5, 2.0, w * 2.5),
            };
            // Wave-shape CV for the span at this pitch (low range).
            let i_ct = span * (p.ct + p.c_stray) * pitch(t) / p.mirror_gain;
            self.ws.push(i_ct * p.rt + p.vi_offset);
            self.pw.push(pw);
            self.wsel.push(wsel);
            self.freq.push(cutoff(t));
        }
        VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Samples(&self.ws),
                pulse_width_a: Signal::Samples(&self.pw),
                wave_select: Signal::Samples(&self.wsel),
                balance: Signal::Const(5.0),
                frequency: Signal::Samples(&self.freq),
                resonance: Signal::Const(resonance),
                gain: Signal::Const(4.0),
                ..CvInputs::stock()
            },
            reset: &self.resets,
            ..VoiceInputs::default()
        }
    }
}

/// Depth, modulator and `f₀` streams of one block.
#[derive(Default)]
struct TzStreams {
    depth: Vec<f64>,
    m: Vec<f64>,
    f0: Vec<f64>,
    phase: f64,
}

impl TzStreams {
    /// Fills block `b`; with `digital` the modulator is the sine digital oscillator,
    /// knot values at the sample ends.
    fn block(&mut self, b: usize, score: &Score, digital: bool) {
        let limit = BandLimit {
            pass: 18_000.0 / FS,
            stop: 20_000.0 / FS,
            max_harmonic: MAX_HARMONIC,
        };
        self.depth.clear();
        self.m.clear();
        self.f0.clear();
        for i in 0..BLOCK {
            let t = (b * BLOCK + i + 1) as f64 / FS;
            self.depth.push((score.depth)(t));
            self.f0.push((score.pitch)(t));
            if digital {
                let inc = (score.mod_freq)(t) / FS;
                self.phase = (self.phase + inc).fract();
                self.m.push(band_limited_with(0, self.phase, inc, &limit));
            }
        }
    }

    fn inputs(&self, digital: bool) -> TzfmInputs<'_> {
        TzfmInputs {
            depth: Signal::Samples(&self.depth),
            modulator: if digital {
                Modulator::Samples(Signal::Samples(&self.m))
            } else {
                Modulator::OtherVoice
            },
            f0: Some(Signal::Samples(&self.f0)),
            sync: &[],
        }
    }
}

fn voice(seed: u64, core: TzCore) -> Voice {
    let mut v = Voice::new(VoiceParams {
        seed,
        ..VoiceParams::default()
    });
    let params = match core {
        TzCore::Circuit => TzfmParams::draw(seed, Tolerances::typical()),
        _ => TzfmParams::ideal(),
    };
    v.set_tzfm(Some(TzfmConfig {
        core,
        params,
        thru_zero: true,
    }));
    v
}

/// Renders a score with the digital oscillator as modulator; returns ADC1 at 384 kHz.
fn render(core: TzCore, score: &Score) -> Vec<f64> {
    let mut v = voice(1, core);
    let mut osc = Osc::new();
    let mut tz = TzStreams::default();
    let mut out = VoiceOutput::default();
    let blocks = (score.seconds * FS / BLOCK as f64) as usize;
    let mut adc = Vec::with_capacity(blocks * BLOCK);
    for b in 0..blocks {
        tz.block(b, score, true);
        let inputs = osc.block(
            &v,
            b,
            &*score.pitch,
            &*score.wave,
            &*score.cutoff,
            score.resonance,
        );
        v.process_tzfm(BLOCK, &inputs, &tz.inputs(true), &mut out, None);
        adc.extend_from_slice(&out.adc1);
    }
    adc
}

/// Renders voice 1 cross-modulated by voice 2 (pitch `mod_freq`, saw); returns voice 1's
/// ADC1 at 384 kHz.
fn render_cross(core: TzCore, score: &Score) -> Vec<f64> {
    #[allow(clippy::large_stack_arrays)]
    let mut voices = [voice(1, core), voice(2, core)];
    voices[1].set_tzfm(None);
    let [mut o1, mut o2] = [Osc::new(), Osc::new()];
    let mut tz = TzStreams::default();
    let mut outs = [VoiceOutput::default(), VoiceOutput::default()];
    let blocks = (score.seconds * FS / BLOCK as f64) as usize;
    let mut adc = Vec::with_capacity(blocks * BLOCK);
    let saw = |_: f64| Wave::Saw;
    for b in 0..blocks {
        tz.block(b, score, false);
        let i1 = o1.block(
            &voices[0],
            b,
            &*score.pitch,
            &*score.wave,
            &*score.cutoff,
            score.resonance,
        );
        let i2 = o2.block(
            &voices[1],
            b,
            &*score.mod_freq,
            &saw,
            &*score.cutoff,
            score.resonance,
        );
        let t = tz.inputs(false);
        process_pair(
            &mut voices,
            BLOCK,
            [&i1, &i2],
            [Some(&t), None],
            &mut outs,
            None,
        );
        adc.extend_from_slice(&outs[0].adc1);
    }
    adc
}

/// Decimates to 48 kHz with the codec's filter, normalises to −1 dBFS and writes a
/// 24-bit stereo WAV (same signal on both channels).
fn write(dir: &Path, name: &str, adc: &[f64]) {
    let mut dec = Decimator::new(Oversampling::X8);
    // The first 0.25 s (power-up settling of the output stage's coupling) are dropped.
    let y: Vec<f64> = adc
        .iter()
        .filter_map(|&x| dec.push(x))
        .skip(12_000)
        .collect();
    let peak = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let gain = 10f64.powf(-1.0 / 20.0) / peak.max(1e-12);
    let n = y.len();
    let data_len = u32::try_from(n * 6).expect("fits a WAV");
    let mut out = Vec::with_capacity(44 + n * 6);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&48_000u32.to_le_bytes());
    out.extend_from_slice(&(48_000u32 * 6).to_le_bytes());
    out.extend_from_slice(&6u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for v in &y {
        let s = (v * gain * 8_388_607.0)
            .round()
            .clamp(-8_388_608.0, 8_388_607.0) as i32;
        for _ in 0..2 {
            out.extend_from_slice(&s.to_le_bytes()[..3]);
        }
    }
    let path = dir.join(name);
    std::fs::write(&path, out).expect("write WAV");
    println!(
        "{}: {:.1} s, ADC1 peak {:.3} V, gain {:+.1} dB",
        path.display(),
        n as f64 / 48_000.0,
        peak,
        20.0 * gain.log10()
    );
}

/// Three depth sweeps 0 → 1 of `seg` seconds at the given carrier:modulator ratios
/// (modulator = carrier / ratio), with 1 s at depth 0 before each.
fn sweeps(seg: f64, ratios: &'static [f64], wave: Box<dyn Fn(f64) -> Wave>) -> Score {
    let slot = seg + 1.0;
    let fc = 220.0;
    Score {
        seconds: slot * ratios.len() as f64,
        pitch: Box::new(move |_| fc),
        depth: Box::new(move |t| ((t % slot - 1.0) / seg).clamp(0.0, 1.0)),
        mod_freq: Box::new(move |t| {
            let k = ((t / slot) as usize).min(ratios.len() - 1);
            fc / ratios[k]
        }),
        wave,
        cutoff: Box::new(|_| -3.0),
        resonance: 0.0,
    }
}

const RATIOS: &[f64] = &[1.0, 0.5, 3.7];

fn phrase() -> Score {
    // Note pitches (Hz) and lengths (s): a slow line in A minor.
    const NOTES: [(f64, f64); 12] = [
        (110.0, 1.5),
        (130.81, 1.0),
        (164.81, 1.0),
        (146.83, 2.0),
        (110.0, 1.0),
        (98.0, 1.0),
        (110.0, 1.5),
        (164.81, 1.0),
        (196.0, 1.0),
        (174.61, 2.0),
        (146.83, 1.5),
        (110.0, 3.5),
    ];
    let starts: Vec<f64> = NOTES
        .iter()
        .scan(0.0, |t, &(_, d)| {
            let s = *t;
            *t += d;
            Some(s)
        })
        .collect();
    let total: f64 = NOTES.iter().map(|n| n.1).sum();
    let s1 = starts.clone();
    let note = move |t: f64| {
        let k = s1.iter().rposition(|&s| s <= t).unwrap_or(0);
        (k, t - s1[k])
    };
    let note2 = note.clone();
    let note3 = note.clone();
    // Two passes: modulator 1:1 (plus a slight detune), then 3.7:1.
    Score {
        seconds: 2.0 * total + 1.0,
        pitch: Box::new(move |t| NOTES[note(t % total).0].0),
        depth: Box::new(move |t| {
            if t >= 2.0 * total {
                return 0.0;
            }
            let (k, dt) = note2(t % total);
            // Fast attack to a per-note peak, exponential decay.
            let peak = [0.9, 0.5, 0.7, 1.0, 0.6, 0.8][k % 6];
            peak * (dt / 0.01).min(1.0) * (-dt / 0.45).exp()
        }),
        mod_freq: Box::new(move |t| {
            let f = NOTES[note3(t % total).0].0;
            if t < total { f * 1.002 } else { f / 3.7 }
        }),
        wave: Box::new(|_| Wave::Saw),
        // Slow filter sweep 2 → 30 kHz and back.
        cutoff: Box::new(|t| (-1.3f64).mul_add((TAU * t / 9.0).cos(), -1.6)),
        resonance: 2.0,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: tzfm_demo OUT_DIR [core]"));
    std::fs::create_dir_all(&dir).expect("output directory");
    let which = args.next().unwrap_or_else(|| "all".into());
    bluebox_mathosc::prepare();
    let cores: Vec<(&str, TzCore)> = [
        ("circuit", TzCore::Circuit),
        ("ideal", TzCore::Ideal),
        ("naive", TzCore::Naive),
    ]
    .into_iter()
    .filter(|(n, _)| which == "all" || which == *n)
    .collect();
    for (name, core) in cores {
        write(
            &dir,
            &format!("{name}_saw_sweeps.wav"),
            &render(core, &sweeps(20.0, RATIOS, Box::new(|_| Wave::Saw))),
        );
        if core == TzCore::Naive {
            continue;
        }
        let slot = 11.0;
        let tri_pulse = Score {
            seconds: 2.0 * slot * 3.0,
            ..sweeps(
                10.0,
                &[1.0, 0.5, 3.7, 1.0, 0.5, 3.7],
                Box::new(move |t| {
                    if t < 3.0 * slot {
                        Wave::Tri
                    } else {
                        Wave::Pulse(0.25)
                    }
                }),
            )
        };
        write(
            &dir,
            &format!("{name}_tri_pulse_sweeps.wav"),
            &render(core, &tri_pulse),
        );
        let cross = sweeps(
            20.0,
            &[1.0 / 1.003, 1.0 / 1.5, 3.7],
            Box::new(|_| Wave::Saw),
        );
        write(
            &dir,
            &format!("{name}_cross.wav"),
            &render_cross(core, &cross),
        );
        write(
            &dir,
            &format!("{name}_phrase.wav"),
            &render(core, &phrase()),
        );
    }
}
