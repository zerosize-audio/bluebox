//! Runs the same phrase on the fast engine and on the cycle-exact reference engine (the
//! test oracle) and compares what the digital board produces.
//!
//! ```text
//! cargo run --release -p bluebox-board --example compare -- \
//!     [<program> <phrase> [--tail <seconds>]] [--voices]
//! ```
//!
//! Without arguments the five reference phrases are compared. The analog voice board is
//! left out unless `--voices` is given: both engines then see the same analog input, a
//! fixed pair of test tones on the voice returns (ADC1), so their digital outputs can
//! be compared sample by sample. Reported per phrase:
//!
//! * DAC1 (main) and DAC2 (to the voices) null depth after aligning the two outputs
//!   (−inf dB = identical samples);
//! * the SPI byte stream between PIC and DSP/codec/CV DAC (bytes and their timing);
//! * the CV sequence (every DAC code sampled onto a hold capacitor);
//! * MIDI → CV latency of each note-on (end of the message to the first new CV);
//! * the oscillator-reset timer periods;
//! * wall time of each engine.
//!
//! Needs the private firmware and factory programs (`BLUEBOX_OS_DIR`).

use std::process::ExitCode;
use std::time::Instant;

use bluebox_board::analog::{AnalogInputs, AnalogSource, VBIAS};
use bluebox_board::cv::CvSample;
use bluebox_board::{
    AudioFrame, BoardParams, Engine, Machine, SpiRecord, Time, TimerEdge, VoiceLinkParams, files,
};

/// The five reference phrases: program, phrase, tail (s).
const CASES: [(&str, &str, f64); 5] = [
    ("1-81", "40:300,43:300,45:600,40:300,47:300", 1.0),
    ("2-9", "64:400,67:400,69:400,71:600", 1.0),
    ("2-52", "48:1200,55:1200", 0.8),
    (
        "1-102",
        "36:250,36:250,48:250,36:250,39:250,41:250,43:500",
        1.0,
    ),
    ("1-82", "72:1500", 1.5),
];

/// A fixed analog input: two test tones on the voice returns.
#[derive(Debug, Clone, Copy)]
struct TestTones;

impl AnalogSource for TestTones {
    fn sample(&mut self, t: Time) -> AnalogInputs {
        let s = t.as_secs();
        let tone = |f: f64, a: f64| a.mul_add((std::f64::consts::TAU * f * s).sin(), VBIAS);
        AnalogInputs {
            voice_iv: [tone(220.0, 0.4), tone(331.0, 0.25)],
            ext_in: [0.0; 2],
        }
    }
}

/// What one engine produced.
struct Record {
    audio: Vec<AudioFrame>,
    spi: Vec<SpiRecord>,
    cv: Vec<CvSample>,
    timers: Vec<TimerEdge>,
    /// End of each note-on message.
    note_ons: Vec<Time>,
    wall: f64,
    emulated: f64,
}

fn parse_program(s: &str) -> Option<usize> {
    let (b, n) = s.split_once('-')?;
    let (b, n): (usize, usize) = (b.parse().ok()?, n.parse().ok()?);
    ((1..=4).contains(&b) && (1..=128).contains(&n)).then(|| (b - 1) * 128 + n - 1)
}

fn parse_phrase(s: &str) -> Option<Vec<(Option<u8>, f64)>> {
    s.split(',')
        .map(|step| {
            let (n, ms) = step.split_once(':')?;
            let note = if n == "-" {
                None
            } else {
                Some(n.parse().ok()?)
            };
            Some((note, ms.parse::<f64>().ok()? / 1e3))
        })
        .collect()
}

fn factory_program(k: usize) -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(files::PROGRAMS_SYX)?;
    syx.split_inclusive(|&x| x == 0xF7)
        .nth(k)
        .map(<[u8]>::to_vec)
}

fn run(
    engine: Engine,
    dump: &[u8],
    phrase: &[(Option<u8>, f64)],
    tail: f64,
    voices: bool,
) -> Record {
    let p = BoardParams {
        engine,
        ..BoardParams::default()
    };
    let mut b = Machine::from_private(p)
        .expect("firmware parses")
        .expect("firmware available");
    if voices {
        b.connect_voices(VoiceLinkParams::default());
    } else {
        b.set_analog_source(Box::new(TestTones));
    }
    let wall = Instant::now();
    let mut audio = Vec::new();
    let mut note_ons = Vec::new();
    b.run_until(Time::from_ms(1500.0));
    let end = b.midi_send(dump);
    b.run_until(end + Time::from_ms(400.0));
    let _ = b.take_audio();
    let mut advance = |b: &mut Machine, until: Time| {
        while b.now() < until {
            let step = (b.now() + Time::from_ms(250.0)).min(until);
            b.run_until(step);
            audio.extend(b.take_audio());
        }
    };
    for &(note, len) in phrase {
        let t0 = b.now();
        if let Some(n) = note {
            note_ons.push(b.midi_send(&[0x90, n, 100]));
            advance(&mut b, t0 + Time::from_secs(0.9 * len));
            b.midi_send(&[0x80, n, 0]);
        }
        advance(&mut b, t0 + Time::from_secs(len));
    }
    let end = b.now() + Time::from_secs(tail);
    advance(&mut b, end);
    Record {
        audio,
        spi: b.spi_log().to_vec(),
        cv: b.cv().samples().to_vec(),
        timers: b.timer_edges().to_vec(),
        note_ons,
        wall: wall.elapsed().as_secs_f64(),
        emulated: b.now().as_secs(),
    }
}

/// Null depth (dB) of `b` against `a` after the best integer alignment within ±`span`
/// samples, and that lag.
fn null_db(a: &[f64], b: &[f64], span: isize) -> (f64, isize) {
    let energy: f64 = a.iter().map(|x| x * x).sum();
    let mut best = (f64::INFINITY, 0);
    for lag in -span..=span {
        let pairs = a.iter().enumerate().filter_map(|(i, &x)| {
            let j = isize::try_from(i).ok()? + lag;
            usize::try_from(j)
                .ok()
                .and_then(|j| b.get(j))
                .map(|&y| (x, y))
        });
        let err: f64 = pairs.map(|(x, y)| (x - y) * (x - y)).sum();
        if err < best.0 {
            best = (err, lag);
        }
    }
    let db = if best.0 == 0.0 {
        f64::NEG_INFINITY
    } else {
        10.0 * (best.0 / energy.max(1e-30)).log10()
    };
    (db, best.1)
}

/// First CV sample at or after `t` that changes its channel's code.
fn first_new_cv(cv: &[CvSample], t: Time) -> Option<Time> {
    let mut last = std::collections::HashMap::new();
    for s in cv {
        let prev = last.insert((s.side, s.ch), s.code);
        if s.t >= t && prev.is_some_and(|p| p != s.code) {
            return Some(s.t);
        }
    }
    None
}

/// Median rising-edge period of timer `k` (µs).
fn timer_period(edges: &[TimerEdge], k: u8) -> Option<f64> {
    let rises: Vec<Time> = edges
        .iter()
        .filter(|e| e.timer == k && e.level)
        .map(|e| e.t)
        .collect();
    let mut d: Vec<f64> = rises
        .windows(2)
        .map(|w| (w[1] - w[0]).as_secs() * 1e6)
        .collect();
    d.sort_by(f64::total_cmp);
    d.get(d.len() / 2).copied()
}

/// Index of the first difference of two sequences (`None` if equal).
fn first_difference<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .or_else(|| (a.len() != b.len()).then(|| a.len().min(b.len())))
}

#[allow(clippy::too_many_lines)]
fn compare(name: &str, phrase: &str, tail: f64, voices: bool) -> Result<(), String> {
    let k = parse_program(name).ok_or("bad program")?;
    let dump = factory_program(k).ok_or("factory programs not available")?;
    let steps = parse_phrase(phrase).ok_or("bad phrase")?;
    let (exact, fast) = std::thread::scope(|s| {
        let e = s.spawn(|| run(Engine::Exact, &dump, &steps, tail, voices));
        let f = run(Engine::Fast, &dump, &steps, tail, voices);
        (e.join().expect("exact run"), f)
    });
    println!(
        "{name} {phrase} (tail {tail} s, {}):",
        if voices { "voices" } else { "test tones" }
    );
    println!(
        "  wall: exact {:.2} s, fast {:.2} s for {:.2} s emulated (real-time factor {:.2} / {:.2})",
        exact.wall,
        fast.wall,
        fast.emulated,
        exact.emulated / exact.wall,
        fast.emulated / fast.wall
    );
    let chan = |r: &Record, f: fn(&AudioFrame) -> [f64; 2], c: usize| -> Vec<f64> {
        r.audio.iter().map(|a| f(a)[c]).collect()
    };
    for (label, f) in [
        (
            "DAC1",
            (|a: &AudioFrame| a.main) as fn(&AudioFrame) -> [f64; 2],
        ),
        ("DAC2", |a: &AudioFrame| a.to_filter),
    ] {
        for (c, side) in ["L", "R"].iter().enumerate() {
            let (a, b) = (chan(&exact, f, c), chan(&fast, f, c));
            let (db, lag) = null_db(&a, &b, 64);
            println!(
                "  {label} {side} null {db:.1} dB at lag {lag} samples ({} / {} samples)",
                a.len(),
                b.len()
            );
        }
    }
    let bytes = |r: &Record| -> Vec<(String, u8, u8)> {
        r.spi
            .iter()
            .map(|s| (format!("{:?}", s.device), s.mosi, s.miso))
            .collect()
    };
    let (se, sf) = (bytes(&exact), bytes(&fast));
    let dt = exact
        .spi
        .iter()
        .zip(&fast.spi)
        .map(|(a, b)| (a.t.as_secs() - b.t.as_secs()).abs())
        .fold(0.0, f64::max);
    let differing = se.iter().zip(&sf).filter(|(a, b)| a != b).count();
    match first_difference(&se, &sf) {
        None => println!(
            "  SPI: {} bytes identical; timing differs by at most {:.3} µs",
            se.len(),
            dt * 1e6
        ),
        Some(i) => println!(
            "  SPI: {} / {} bytes, {differing} differ (first at byte {i}, {:.3} ms: exact {:?}, \
             fast {:?}); timing differs by at most {:.3} µs",
            se.len(),
            sf.len(),
            exact.spi.get(i).map_or(f64::NAN, |s| s.t.as_ms()),
            se.get(i),
            sf.get(i),
            dt * 1e6
        ),
    }
    let codes = |r: &Record| -> Vec<(usize, u8, u16)> {
        r.cv.iter().map(|s| (s.side, s.ch, s.code)).collect()
    };
    let (ce, cf) = (codes(&exact), codes(&fast));
    let (n_cv, max_cv) =
        ce.iter()
            .zip(&cf)
            .filter(|(a, b)| a != b)
            .fold((0, 0), |(n, m), (a, b)| {
                let d = if (a.0, a.1) == (b.0, b.1) {
                    a.2.abs_diff(b.2)
                } else {
                    u16::MAX
                };
                (n + 1, m.max(d))
            });
    match first_difference(&ce, &cf) {
        None => println!("  CV: {} samples identical", ce.len()),
        Some(i) => println!(
            "  CV: {} / {} samples, {n_cv} differ by at most {max_cv} LSB (first at {i}, \
             {:.3} ms: exact {:?}, fast {:?})",
            ce.len(),
            cf.len(),
            exact.cv.get(i).map_or(f64::NAN, |s| s.t.as_ms()),
            ce.get(i),
            cf.get(i)
        ),
    }
    let lat: Vec<String> = exact
        .note_ons
        .iter()
        .zip(&fast.note_ons)
        .map(|(&te, &tf)| {
            let l = |r: &Record, t: Time| first_new_cv(&r.cv, t).map(|x| (x - t).as_secs() * 1e3);
            match (l(&exact, te), l(&fast, tf)) {
                (Some(a), Some(b)) => format!("{a:.3}/{b:.3}"),
                (a, b) => format!("{a:?}/{b:?}"),
            }
        })
        .collect();
    println!(
        "  MIDI note-on → first new CV (ms, exact/fast): {}",
        lat.join(" ")
    );
    for k in 0..2 {
        let (a, b) = (
            timer_period(&exact.timers, k),
            timer_period(&fast.timers, k),
        );
        let periods = |r: &Record| -> Vec<f64> {
            let rises: Vec<Time> = r
                .timers
                .iter()
                .filter(|e| e.timer == k && e.level)
                .map(|e| e.t)
                .collect();
            rises.windows(2).map(|w| (w[1] - w[0]).as_secs()).collect()
        };
        let worst = periods(&exact)
            .iter()
            .zip(&periods(&fast))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        println!(
            "  timer {k}: median period exact {a:.3?} µs, fast {b:.3?} µs; {} / {} edges; \
             periods differ by at most {:.1} ns",
            exact.timers.iter().filter(|e| e.timer == k).count(),
            fast.timers.iter().filter(|e| e.timer == k).count(),
            worst * 1e9
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let voices = args.iter().any(|a| a == "--voices");
    let mut pos: Vec<&String> = Vec::new();
    let mut tail = 1.0;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--voices" => {}
            "--tail" => tail = it.next().and_then(|v| v.parse().ok()).unwrap_or(tail),
            _ => pos.push(a),
        }
    }
    let cases: Vec<(String, String, f64)> = match pos.as_slice() {
        [p, ph] => vec![((*p).clone(), (*ph).clone(), tail)],
        [] => CASES
            .iter()
            .map(|&(p, ph, t)| (p.to_owned(), ph.to_owned(), t))
            .collect(),
        _ => {
            eprintln!("usage: compare [<program> <phrase> [--tail <s>]] [--voices]");
            return ExitCode::FAILURE;
        }
    };
    for (p, ph, t) in cases {
        if let Err(e) = compare(&p, &ph, t, voices) {
            eprintln!("{p}: {e}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
