//! Renders the README's audio demos through the plugin's engine, the same path the plugin
//! plays, with the user's own OS files (`BLUEBOX_OS_DIR`).
//!
//! ```text
//! cargo run --release -p bluebox --example demos -- <out-dir> [--only <name>] [--set <n>=<v>]...
//! ```
//!
//! `--only` renders one demo; `--set` changes a program parameter of the demos rendered (for
//! comparisons, e.g. `--set 86=99` turns the TZFM lead's modulation off).
//!
//! Writes `<name>.wav` (48 kHz, 16-bit stereo, peak-normalised to -1 dBFS) for each demo in
//! `common::DEMOS`. The patches are programmed in `common` from the init program.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use bluebox::engine::{self, CODEC_RATE, Engine, LATENCY, MidiEvent};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(
        args.first()
            .expect("usage: demos <out-dir> [--only <name>] [--set n=v]..."),
    );
    let mut only = None;
    let mut set = Vec::new();
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let v = it.next().expect("a value after the option");
        match a.as_str() {
            "--only" => only = Some(v.clone()),
            "--set" => {
                let (n, x) = v.split_once('=').expect("--set n=v");
                set.push((n.parse::<usize>().expect("n"), x.parse::<u8>().expect("v")));
            }
            _ => panic!("unknown option {a}"),
        }
    }
    std::fs::create_dir_all(&out).expect("create the output folder");
    let Some(settings) = common::settings() else {
        eprintln!("the OS files are not in the private directory; set BLUEBOX_OS_DIR");
        std::process::exit(1);
    };
    for demo in common::DEMOS
        .iter()
        .filter(|d| only.as_deref().is_none_or(|o| o == d.name))
    {
        let shared = engine::shared();
        let t0 = Instant::now();
        let mut program = demo.program();
        for &(n, v) in &set {
            program[n] = v;
        }
        let mut e = common::boot(&shared, settings.clone(), program);
        // Let the program settle, then schedule the phrase.
        let _ = read(&mut e, 9600);
        let base = shared.consumed.load(Ordering::Acquire) + LATENCY;
        let spb = 60.0 / demo.bpm * CODEC_RATE;
        let mut beat = 0.0;
        let mut events = Vec::new();
        for &(note, held, next) in demo.phrase {
            let on = base + (beat * spb) as u64;
            events.push(MidiEvent {
                stamp: on,
                data: [0x90, note, 100],
                len: 3,
            });
            events.push(MidiEvent {
                stamp: on + (held * spb) as u64,
                data: [0x80, note, 0],
                len: 3,
            });
            beat += next;
        }
        events.sort_by_key(|m| m.stamp);
        for m in events {
            e.midi.push(m).expect("MIDI queue");
        }
        let tail = 2.5 * CODEC_RATE;
        let total = (beat * spb + tail) as usize + LATENCY as usize;
        let audio = read(&mut e, total);
        let audio = &audio[LATENCY as usize..];
        let path = out.join(format!("{}.wav", demo.name));
        write_wav(&path, audio);
        eprintln!(
            "{}: {:.1} s of audio in {:.1} s",
            path.display(),
            audio.len() as f64 / CODEC_RATE,
            t0.elapsed().as_secs_f64()
        );
    }
}

/// Plays the audio thread's part as fast as the engine goes.
fn read(e: &mut Engine, n: usize) -> Vec<[f32; 2]> {
    let deadline = Instant::now() + Duration::from_mins(5);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        if let Ok(s) = e.audio.pop() {
            out.push(s);
            e.shared.consumed.fetch_add(1, Ordering::Release);
        } else {
            assert!(Instant::now() < deadline, "engine too slow");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    out
}

/// 16-bit stereo WAV, DC removed and peak-normalised to -1 dBFS.
fn write_wav(path: &std::path::Path, x: &[[f32; 2]]) {
    let n = x.len().max(1) as f32;
    let dc = [0, 1].map(|c| x.iter().map(|s| s[c]).sum::<f32>() / n);
    let peak = x
        .iter()
        .flat_map(|s| [(s[0] - dc[0]).abs(), (s[1] - dc[1]).abs()])
        .fold(1e-9_f32, f32::max);
    let gain = 0.891 / peak;
    let data_len = (x.len() * 4) as u32;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).expect("create the WAV"));
    let mut w = |b: &[u8]| f.write_all(b).expect("write the WAV");
    w(b"RIFF");
    w(&(36 + data_len).to_le_bytes());
    w(b"WAVEfmt ");
    w(&16u32.to_le_bytes());
    w(&1u16.to_le_bytes());
    w(&2u16.to_le_bytes());
    w(&48_000u32.to_le_bytes());
    w(&(48_000u32 * 4).to_le_bytes());
    w(&4u16.to_le_bytes());
    w(&16u16.to_le_bytes());
    w(b"data");
    w(&data_len.to_le_bytes());
    for s in x {
        for c in 0..2 {
            let v = ((s[c] - dc[c]) * gain * 32767.0)
                .round()
                .clamp(-32768.0, 32767.0) as i16;
            w(&v.to_le_bytes());
        }
    }
}
