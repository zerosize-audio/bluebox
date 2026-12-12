//! Renders 48 kHz mono WAVs (and spectrogram BMPs of the sweeps) into `<out_dir>`:
//!
//! - `positions_110hz.wav`: every shape position for 0.25 s at 110 Hz, band-limited;
//! - `morph_110hz.wav`: a 16 s continuous morph through all 128 positions, band-limited;
//! - `sweep_<shape>.wav`: an exponential sweep 20 Hz → 12 kHz, first the naive waveform,
//!   then the band-limited one, for the classic square, the full harmonic shape, sync at
//!   ratio ≈ 15.5 and fold at drive 8; `sweep_<shape>.bmp` is its spectrogram (time →,
//!   0–24 kHz ↑, −150…0 dBFS black → white, Kaiser-windowed), where aliasing shows as the lines folding
//!   back down from the top in the naive half.
//!
//! The sync sweep uses position 94 (ratio 15.52) rather than 95: at exactly 16 the synced
//! sine completes whole cycles, so it is a pure 16th harmonic with nothing to alias.
//!
//! Usage: `sweep <out_dir>`

// Sample counts converted here are far below 2^52; the FFT uses the short names of its
// formulas.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use std::f64::consts::TAU;
use std::io::Write;
use std::path::Path;

use bluebox_mathosc::{Family, Shape, Spectrum, band_limited, band_limited_morph, prepare, value};

const FS: u32 = 48_000;
/// Output gain: keeps the band-limited ringing (up to ±1.65) clear of 16-bit full scale.
const GAIN: f64 = 0.5;

fn to_i16(v: f64) -> i16 {
    // In range by construction: clamped before scaling.
    #[allow(clippy::cast_possible_truncation)]
    let s = ((v * GAIN).clamp(-1.0, 1.0) * f64::from(i16::MAX)).round() as i16;
    s
}

fn write_wav(path: &Path, samples: &[f64]) -> std::io::Result<()> {
    let data_len = u32::try_from(samples.len() * 2).expect("WAV under 4 GiB");
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&FS.to_le_bytes())?;
    f.write_all(&(FS * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for &s in samples {
        f.write_all(&to_i16(s).to_le_bytes())?;
    }
    f.flush()
}

/// In-place radix-2 FFT.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (-TAU * k as f64 / len as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-20 * sum {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

/// Spectrogram as a grayscale 24-bit BMP: 4096-point Kaiser (β = 20, sidelobes ≈ −190 dB,
/// so the window leaks nothing visible) frames, `width` columns, 512 rows (0–24 kHz),
/// −150…0 dBFS.
fn write_spectrogram(path: &Path, x: &[f64], width: usize) -> std::io::Result<()> {
    const N: usize = 4096;
    const ROWS: usize = 512;
    let win: Vec<f64> = (0..N)
        .map(|i| {
            let t = 2.0 * i as f64 / (N - 1) as f64 - 1.0;
            bessel_i0(20.0 * (1.0 - t * t).max(0.0).sqrt()) / bessel_i0(20.0)
        })
        .collect();
    let gain: f64 = win.iter().sum();
    let hop = (x.len() - N) / (width - 1);
    let mut cols = Vec::with_capacity(width);
    for c in 0..width {
        let seg = &x[c * hop..c * hop + N];
        let mut re: Vec<f64> = seg.iter().zip(&win).map(|(a, w)| a * w).collect();
        let mut im = vec![0.0; N];
        fft(&mut re, &mut im);
        let col: Vec<u8> = (0..ROWS)
            .map(|r| {
                let bins = N / 2 / ROWS;
                let peak = (r * bins..(r + 1) * bins)
                    .map(|b| 2.0 * re[b].hypot(im[b]) / gain)
                    .fold(0.0, f64::max);
                let db = 20.0 * peak.max(1e-300).log10();
                // In range by construction: clamped to 0..=255.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let px = ((db + 150.0) / 150.0 * 255.0).clamp(0.0, 255.0) as u8;
                px
            })
            .collect();
        cols.push(col);
    }
    let row_bytes = (width * 3).div_ceil(4) * 4;
    let size = u32::try_from(54 + row_bytes * ROWS).expect("small image");
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"BM")?;
    f.write_all(&size.to_le_bytes())?;
    f.write_all(&0u32.to_le_bytes())?;
    f.write_all(&54u32.to_le_bytes())?;
    f.write_all(&40u32.to_le_bytes())?;
    f.write_all(&u32::try_from(width).expect("small").to_le_bytes())?;
    f.write_all(&u32::try_from(ROWS).expect("small").to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&24u16.to_le_bytes())?;
    f.write_all(&[0; 24])?;
    // Bottom-up rows: row 0 is 0 Hz.
    for r in 0..ROWS {
        let mut line = vec![0u8; row_bytes];
        for (c, col) in cols.iter().enumerate() {
            line[3 * c..3 * c + 3].fill(col[r]);
        }
        f.write_all(&line)?;
    }
    f.flush()
}

/// Exponential sweep 20 Hz → 12 kHz over `secs`, as `(phase, inc)` per sample.
fn sweep(secs: f64) -> Vec<(f64, f64)> {
    let n = (secs * f64::from(FS)) as usize;
    let mut phase = 0.0_f64;
    (0..n)
        .map(|s| {
            let hz = 20.0 * 600.0_f64.powf(s as f64 / n as f64);
            let inc = hz / f64::from(FS);
            let out = (phase, inc);
            phase = (phase + inc).fract();
            out
        })
        .collect()
}

fn main() -> std::io::Result<()> {
    let dir = std::env::args().nth(1).expect("usage: sweep <out_dir>");
    let dir = Path::new(&dir);
    std::fs::create_dir_all(dir)?;
    prepare();
    let fs = f64::from(FS);

    // (a) Every position, 0.25 s each, 110 Hz.
    let inc = 110.0 / fs;
    let mut out = Vec::new();
    let mut phase = 0.0_f64;
    for n in 0..128u8 {
        for _ in 0..FS / 4 {
            out.push(band_limited(n, phase, inc));
            phase = (phase + inc).fract();
        }
    }
    write_wav(&dir.join("positions_110hz.wav"), &out)?;

    // (b) Continuous morph across all positions in 16 s.
    out.clear();
    let total = 16 * FS;
    for i in 0..total {
        let pos = 127.0 * f64::from(i) / f64::from(total);
        out.push(band_limited_morph(pos, phase, inc));
        phase = (phase + inc).fract();
    }
    write_wav(&dir.join("morph_110hz.wav"), &out)?;

    // (c) Naive, then band-limited, sweeps.
    let shapes = [
        (
            "classic_square",
            Shape {
                family: Family::Classic,
                morph: 0.75,
            },
        ),
        ("harmonic_full", Shape::from_index(63)),
        ("sync_15_5", Shape::from_index(94)),
        ("fold_8", Shape::from_index(127)),
    ];
    let path = sweep(8.0);
    for (name, shape) in shapes {
        let sp = Spectrum::new(shape);
        let mut x: Vec<f64> = path.iter().map(|&(p, _)| value(shape, p)).collect();
        x.extend(path.iter().map(|&(p, i)| sp.eval(p, i)));
        write_wav(&dir.join(format!("sweep_{name}.wav")), &x)?;
        write_spectrogram(&dir.join(format!("sweep_{name}.bmp")), &x, 800)?;
    }
    Ok(())
}
