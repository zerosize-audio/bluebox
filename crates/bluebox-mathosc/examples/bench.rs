//! Measures the band-limited oscillator's cost in ns/sample (single thread), per pitch and
//! shape, the way the emulator calls it: one call per sample, phase advancing by `inc`.
//!
//! Usage: `cargo run --release -p bluebox-mathosc --example bench`

// Sample counters converted here are far below 2^52 (and position indices below 128).
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::hint::black_box;
use std::time::Instant;

use bluebox_mathosc::{band_limited, prepare, spectrum};

const FS: f64 = 48_000.0;
const PITCHES: [f64; 6] = [8.2, 30.0, 110.0, 440.0, 1760.0, 7040.0];
/// Family starts and ends plus classic landmarks (≈ triangle, saw, square) and midpoints.
const SHAPES: [(u8, &str); 12] = [
    (0, "sine"),
    (8, "~tri"),
    (16, "~saw"),
    (23, "~square"),
    (31, "pulse 5%"),
    (47, "harm mid"),
    (63, "harm 32"),
    (79, "sync mid"),
    (95, "sync 16"),
    (111, "fold mid"),
    (127, "fold 8"),
    (64, "sync 1"),
];

fn time(n: usize, mut f: impl FnMut(usize) -> f64) -> f64 {
    let mut acc = 0.0;
    // Warm up, then take the best of five runs.
    for i in 0..n / 10 {
        acc += f(i);
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for i in 0..n {
            acc += f(i);
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    black_box(acc);
    best * 1e9 / n as f64
}

fn main() {
    let t = Instant::now();
    prepare();
    let bytes: usize = (0..128u8).map(|n| spectrum(n).memory()).sum();
    println!(
        "prepare(): {:.1} ms, spectra hold {:.2} MB",
        t.elapsed().as_secs_f64() * 1e3,
        bytes as f64 / 1e6
    );
    print!("{:<10}{:>7}", "shape", "terms");
    for p in PITCHES {
        print!("{:>9}", format!("{p} Hz"));
    }
    println!();
    for (pos, name) in SHAPES {
        print!("{name:<10}{:>7}", spectrum(pos).top_harmonic());
        for hz in PITCHES {
            let inc = hz / FS;
            let ns = time(100_000, |i| {
                let phase = (i as f64 * inc).fract();
                band_limited(black_box(pos), phase, black_box(inc))
            });
            print!("{ns:>9.1}");
        }
        println!();
    }
    // Shape modulated every sample across all 128 positions, and audio-rate FM.
    for hz in PITCHES {
        let inc0 = hz / FS;
        let ns = time(100_000, |i| {
            let fm = 1.0 + 0.5 * (i as f64 * 0.013).sin();
            let pos = (i % 128) as u8;
            band_limited(pos, (i as f64 * inc0).fract(), inc0 * fm)
        });
        println!("all shapes, FM ±50% @ {hz} Hz: {ns:.1} ns/sample");
    }
}
