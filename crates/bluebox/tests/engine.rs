//! The engine thread with the user's firmware: boots, plays a note sent as stamped MIDI,
//! and takes parameter changes. Skips when the firmware files are not available.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::single_match_else
)]

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use bluebox::engine::{self, Control, Engine, LATENCY, MidiEvent, Status};
use bluebox::settings::Settings;
use bluebox::table;

/// RMS of the left channel with its mean removed (the output carries a small DC offset).
fn rms(x: &[[f32; 2]]) -> f64 {
    let n = x.len().max(1) as f64;
    let mean = x.iter().map(|s| f64::from(s[0])).sum::<f64>() / n;
    (x.iter()
        .map(|s| (f64::from(s[0]) - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt()
}

fn mean(x: &[[f32; 2]]) -> f64 {
    x.iter().map(|s| f64::from(s[0])).sum::<f64>() / x.len().max(1) as f64
}

/// Plays the audio thread's part: reads `n` samples as they become available.
fn read(e: &mut Engine, n: usize, deadline: Instant) -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        match e.audio.pop() {
            Ok(s) => {
                out.push(s);
                e.shared.consumed.fetch_add(1, Ordering::Release);
            }
            Err(_) => {
                assert!(Instant::now() < deadline, "engine too slow");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    out
}

#[test]
fn boots_plays_a_note_and_follows_parameters() {
    let dir = bluebox_os::locate::private_dir();
    if !engine::firmware_in(&dir) {
        eprintln!("skipping: firmware not found in {}", dir.display());
        return;
    }
    let settings = Settings {
        firmware_dir: Some(dir),
        ..Settings::default()
    };
    let shared = engine::shared();
    let mut e = Engine::start(shared.clone(), settings, table::init_program());
    let t0 = Instant::now();
    while shared.status() != Status::Running {
        assert!(
            t0.elapsed() < Duration::from_mins(1),
            "boot timed out: {:?}",
            shared.status()
        );
        assert!(!matches!(
            shared.status(),
            Status::Failed | Status::NoFirmware
        ));
        std::thread::sleep(Duration::from_millis(20));
    }
    eprintln!("booted in {:.2} s", t0.elapsed().as_secs_f64());
    let deadline = Instant::now() + Duration::from_mins(2);
    let quiet = read(&mut e, 4800, deadline);
    let consumed = shared.consumed.load(Ordering::Acquire);
    e.midi
        .push(MidiEvent {
            stamp: consumed + LATENCY,
            data: [0x90, 48, 100],
            len: 3,
        })
        .expect("queue");
    let note = read(&mut e, 48_000, deadline);
    let (q, n) = (rms(&quiet), rms(&note[LATENCY as usize..]));
    eprintln!(
        "rms before {q:.5} (mean {:.5}), during note {n:.5}",
        mean(&quiet)
    );
    assert!(
        mean(&quiet).abs() < 1e-4,
        "idle output leaks DC: mean={}",
        mean(&quiet)
    );
    assert!(n > 0.01 && n > 10.0 * q, "no note: {q} {n}");
    // Close the filter: the note gets much quieter.
    shared.send(Control::Param(16, 0));
    shared.send(Control::Param(17, 99));
    let _ = read(&mut e, 9600, deadline);
    let closed = rms(&read(&mut e, 24_000, deadline));
    eprintln!("rms with the filter closed {closed:.5}");
    assert!(closed < 0.5 * n, "filter change not heard: {n} -> {closed}");
    // A whole program as an edit-buffer dump: all sources off is silence; back on is sound.
    let mut silent = table::init_program();
    for o in 0..4 {
        silent[o * 4 + 3] = 0;
    }
    shared.send(Control::Load(Box::new(silent)));
    let _ = read(&mut e, 14_400, deadline);
    let consumed = shared.consumed.load(Ordering::Acquire);
    e.midi
        .push(MidiEvent {
            stamp: consumed + LATENCY,
            data: [0x90, 50, 100],
            len: 3,
        })
        .expect("queue");
    let off = rms(&read(&mut e, 24_000, deadline)[LATENCY as usize..]);
    shared.send(Control::Load(Box::new(table::init_program())));
    let _ = read(&mut e, 14_400, deadline);
    let consumed = shared.consumed.load(Ordering::Acquire);
    e.midi
        .push(MidiEvent {
            stamp: consumed + LATENCY,
            data: [0x90, 52, 100],
            len: 3,
        })
        .expect("queue");
    let on = rms(&read(&mut e, 24_000, deadline)[LATENCY as usize..]);
    eprintln!("edit buffer: sources off {off:.5}, back on {on:.5}");
    assert!(off < 0.25 * on, "edit-buffer dump not applied: {off} {on}");
    let speed = f64::from(shared.speed_milli.load(Ordering::Relaxed)) / 1000.0;
    eprintln!("speed {speed:.2}x real time");
}
