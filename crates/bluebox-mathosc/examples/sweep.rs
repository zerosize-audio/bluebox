//! Writes a 48 kHz mono WAV that plays every shape position for a moment, then a slow
//! continuous morph through all four families.
//!
//! Usage: `sweep <out.wav> [freq_hz]`

use std::io::Write;

use bluebox_mathosc::{Shape, sample_i16};

const FS: u32 = 48_000;

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("usage: sweep <out.wav> [freq_hz]");
    let freq: f64 = args
        .next()
        .map_or(110.0, |s| s.parse().expect("frequency in Hz"));
    let inc = freq / f64::from(FS);
    let mut samples = Vec::new();
    let mut phase = 0.0_f64;
    let mut push = |shape: Shape, n: u32, samples: &mut Vec<i16>| {
        for _ in 0..n {
            samples.push(sample_i16(shape, phase) / 2);
            phase = (phase + inc).fract();
        }
    };
    // Stepped: 0.25 s per position.
    for n in 0..128u8 {
        push(Shape::from_index(n), FS / 4, &mut samples);
    }
    // Continuous morph: 16 s across 0..=127.
    let total = 16 * FS;
    for i in 0..total {
        let pos = 127.0 * f64::from(i) / f64::from(total);
        push(Shape::from_position(pos), 1, &mut samples);
    }
    let data_len = u32::try_from(samples.len() * 2).expect("WAV under 4 GiB");
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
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
    for s in samples {
        f.write_all(&s.to_le_bytes())?;
    }
    f.flush()
}
