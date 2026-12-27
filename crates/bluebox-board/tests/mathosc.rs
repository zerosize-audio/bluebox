//! The math oscillators (osc 3/4) on the whole board: the firmware's pitch, level and
//! mixing drive them, their output reaches DAC2, runs are deterministic, and with the
//! extension off osc 3/4 play the waves in the flash, and are silent when it has none.
//! Needs the private firmware and skips without it; release-mode tests:
//!
//! ```text
//! cargo test --release -p bluebox-board --test mathosc -- --nocapture
//! ```

#![allow(clippy::many_single_char_names)]

use bluebox_board::{BoardParams, Extensions, Machine, Time};

fn first_program() -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(bluebox_board::files::PROGRAMS_SYX)?;
    let end = syx.iter().position(|&x| x == 0xF7)?;
    Some(syx[..=end].to_vec())
}

fn dump_with(prog: &[u8], p: &[u8]) -> Vec<u8> {
    let mut dump = prog[..7].to_vec();
    for chunk in p.chunks(7) {
        let msbs = chunk
            .iter()
            .enumerate()
            .fold(0u8, |m, (j, &x)| m | ((x >> 7) << j));
        dump.push(msbs);
        dump.extend(chunk.iter().map(|&x| x & 0x7F));
    }
    dump.push(0xF7);
    dump
}

/// Program 1 keyed (key on, glide and slop off), analog oscillators off, osc 3 a sine
/// at level 100 (`wave` as given), osc 4 off; returns the dump and its parameters.
fn osc3_program(prog: &[u8], wave: u8) -> (Vec<u8>, Vec<u8>) {
    let mut p = bluebox_os::unpack_8to7(&prog[7..prog.len() - 1]);
    p[55] = 1;
    p[64] = 0;
    p[69] = 0;
    p[3] = 0;
    p[7] = 0;
    p[9] = 50;
    p[10] = wave;
    p[11] = 100;
    p[15] = 0;
    (dump_with(prog, &p), p)
}

/// Boots, loads `dump`, holds note 48 and returns DAC2 left (384 kHz) over `secs`.
fn dac2_left(math_osc: bool, dump: &[u8], secs: f64) -> Option<Vec<f64>> {
    let b = Machine::from_private(params(math_osc)).expect("firmware parses")?;
    Some(play(b, dump, secs))
}

fn params(math_osc: bool) -> BoardParams {
    BoardParams {
        extensions: Extensions {
            tzfm: true,
            math_osc,
        },
        ..BoardParams::default()
    }
}

/// [`dac2_left`] on the board `b`.
fn play(mut b: Machine, dump: &[u8], secs: f64) -> Vec<f64> {
    b.run_until(Time::from_ms(1500.0));
    let end = b.midi_send(dump);
    b.run_until(end + Time::from_ms(300.0));
    b.midi_send(&[0x90, 48, 100]);
    b.run_for(Time::from_ms(300.0));
    let _ = b.take_audio();
    b.run_for(Time::from_secs(secs));
    b.take_audio().iter().map(|f| f.to_filter[0]).collect()
}

/// Frequency from the mean spacing of rising zero crossings (linear interpolation).
#[allow(clippy::cast_precision_loss)]
fn zero_cross_hz(x: &[f64], fs: f64) -> f64 {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let mut t = Vec::new();
    for i in 1..x.len() {
        let (a, b) = (x[i - 1] - mean, x[i] - mean);
        if a < 0.0 && b >= 0.0 {
            t.push((i - 1) as f64 + a / (a - b));
        }
    }
    (t.len() - 1) as f64 * fs / (t[t.len() - 1] - t[0])
}

/// Amplitude at `f` (Hann-windowed single-bin DFT).
#[allow(clippy::cast_precision_loss)]
fn amplitude(x: &[f64], fs: f64, f: f64) -> f64 {
    let n = x.len();
    let mean = x.iter().sum::<f64>() / n as f64;
    let (mut re, mut im) = (0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let w = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos();
        let a = std::f64::consts::TAU * f / fs * i as f64;
        re += (v - mean) * w * a.cos();
        im += (v - mean) * w * a.sin();
    }
    4.0 * (re * re + im * im).sqrt() / n as f64
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn osc3_sine_plays_at_the_firmware_pitch_on_dac2() {
    let Some(prog) = first_program() else {
        return;
    };
    let (dump, p) = osc3_program(&prog, 0);
    let x = dac2_left(true, &dump, 0.25).expect("firmware");
    let fs = 384_000.0;
    // Semitone index = freq + note + key offset − 37 (fine at its centre).
    let m = i32::from(p[8]) + 48 + i32::from(p[55]) - 37;
    let want = 440.0 * 2f64.powf(f64::from(m - 69) / 12.0);
    let f = zero_cross_hz(&x, fs);
    let cents = 1200.0 * (f / want).log2();
    let (a1, a2, a3) = (
        amplitude(&x, fs, f),
        amplitude(&x, fs, 2.0 * f),
        amplitude(&x, fs, 3.0 * f),
    );
    let h = 20.0 * (a2.hypot(a3) / a1).log10();
    println!(
        "osc 3 sine: {f:.3} Hz (firmware {want:.3} Hz, {cents:+.2} cents), {a1:.3} V, harmonics {h:.1} dB"
    );
    assert!(cents.abs() < 2.0, "{cents} cents");
    assert!(a1 > 0.5, "audible on DAC2 ({a1} V)");
    assert!(h < -60.0, "a clean sine ({h} dB)");
    // Deterministic.
    let again = dac2_left(true, &dump, 0.25).expect("firmware");
    assert!(
        x.len() == again.len()
            && x.iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn without_the_extension_osc3_is_silent() {
    let Some(prog) = first_program() else {
        return;
    };
    let (dump, _) = osc3_program(&prog, 0);
    let x = dac2_left(false, &dump, 0.1).expect("firmware");
    let (lo, hi) = x
        .iter()
        .fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
    println!("DAC2 L without math oscillators: {lo:.6} … {hi:.6} V");
    assert!(hi - lo < 1e-3, "constant (erased wavetable)");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn osc3_plays_the_waveshapes_from_the_flash_and_from_a_bank() {
    let read = bluebox_os::locate::read_private;
    let (Some(prog), Some(hex), Some(syx)) = (
        first_program(),
        read(bluebox_board::files::PIC_HEX),
        read(bluebox_board::files::DSP_SYX),
    ) else {
        return;
    };
    let fw = pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(&hex)).expect("hex");
    let os = bluebox_os::DspOs::parse(&syx).expect("syx");
    // Wave `n` is harmonic `n % 5 + 1` alone, so the pitch heard tells which wave played.
    let harmonic = |n: u8| n % 5 + 1;
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let wave = |n: u8| {
        std::array::from_fn(|i| {
            let phase = f64::from(harmonic(n)) * i as f64 / 128.0;
            (30_000.0 * (std::f64::consts::TAU * phase).sin()) as i16
        })
    };
    let image = bluebox_board::flash::with_waves(&os.image, wave);
    let bank = bluebox_board::mathosc::WavetableBank::waves(wave);
    let heard = |n: u8, math: bool| {
        let (dump, p) = osc3_program(&prog, n);
        let b = Machine::new(&fw, &image, params(math));
        if let Some(m) = &b.codec().math_osc {
            m.lock().expect("math osc").bank = bank.clone();
        }
        let x = play(b, &dump, 0.1);
        let m = i32::from(p[8]) + 48 + i32::from(p[55]) - 37;
        let f = 440.0 * 2f64.powf(f64::from(m - 69) / 12.0);
        (1..=5)
            .map(|k| amplitude(&x, 384_000.0, f * f64::from(k)))
            .collect::<Vec<_>>()
    };
    std::thread::scope(|s| {
        let heard = &heard;
        let runs =
            [0u8, 3, 96, 127].map(|n| (n, [false, true].map(|m| s.spawn(move || heard(n, m)))));
        for (n, both) in runs {
            let [flash, bank] = both.map(|run| run.join().expect("run"));
            println!("wave {n}: harmonics {flash:.3?} V, from the bank {bank:.3?} V");
            for (k, (&v, &w)) in (1..=5u8).zip(flash.iter().zip(&bank)) {
                if k == harmonic(n) {
                    assert!(v > 0.5, "wave {n} is audible ({v} V)");
                    // The bank plays it as loud.
                    assert!((w / v - 1.0).abs() < 0.01, "wave {n}: {w} V for {v} V");
                } else {
                    assert!(
                        v < 0.02 && w < 0.02,
                        "wave {n} has harmonic {k} ({v}, {w} V)"
                    );
                }
            }
        }
    });
}
