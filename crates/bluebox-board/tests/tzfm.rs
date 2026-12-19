//! Thru-zero FM destinations (69–74) on the whole board: the mod matrix reaches the
//! analog oscillators' TZFM add-on, and programs that do not use the new destinations
//! sound exactly as without the extension. Needs the private firmware and skips without
//! it; release-mode tests:
//!
//! ```text
//! cargo test --release -p bluebox-board --test tzfm -- --nocapture
//! ```

use bluebox_board::tzfm::{self, FINGERPRINT_35};
use bluebox_board::{AudioFrame, BoardParams, Extensions, Machine, Time, VoiceLinkParams};

fn board(p: BoardParams) -> Option<Machine> {
    Machine::from_private(p).expect("firmware parses")
}

/// The first factory program as a program dump.
fn first_program() -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(bluebox_board::files::PROGRAMS_SYX)?;
    let end = syx.iter().position(|&x| x == 0xF7)?;
    Some(syx[..=end].to_vec())
}

fn program_params(dump: &[u8]) -> Vec<u8> {
    bluebox_os::unpack_8to7(&dump[7..dump.len() - 1])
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

/// The board with a synthetic sine (peak 30000) as wave `n` in the DSP flash, so the
/// digital oscillators have something to play (the flash image has no waves).
fn board_with_sine(p: BoardParams, n: usize) -> Option<Machine> {
    let read = bluebox_os::locate::read_private;
    let (hex, syx) = (
        read(bluebox_board::files::PIC_HEX)?,
        read(bluebox_board::files::DSP_SYX)?,
    );
    let fw = pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(&hex)).expect("hex");
    let mut image = bluebox_os::DspOs::parse(&syx).expect("syx").image;
    image.resize(0x20000, 0xFF);
    for i in 0..128u32 {
        #[allow(clippy::cast_possible_truncation)]
        let v = (30000.0 * (std::f64::consts::TAU * f64::from(i) / 128.0).sin()) as i16;
        let a = 0x10000 + n * 0x100 + 2 * i as usize;
        image[a..a + 2].copy_from_slice(&v.to_le_bytes());
    }
    Some(Machine::new(&fw, &image, p))
}

/// Program 1 with the key on, glide and slop off, both analog oscillators at level
/// 100, osc 2 a tritone above osc 1 (an inharmonic ratio) and
/// mod slot 1 set to `slot` = (source, amount, destination).
fn program(prog: &[u8], slot: Option<(u8, u8, u8)>) -> Vec<u8> {
    let mut p = program_params(prog);
    p[55] = 1;
    p[64] = 0;
    p[69] = 0;
    p[4] = p[0] + 6;
    p[3] = 100;
    p[7] = 100;
    // Osc 3/4 out of the audio mix (DAC2 reaches pin 15 at about an analog oscillator's
    // level, and they are not tuned to osc 1): the spectrum is osc 1's alone. The TZFM
    // modulators read the oscillators before their level.
    p[11] = 0;
    p[15] = 0;
    if let Some((s, a, d)) = slot {
        p[85] = s;
        p[86] = a;
        p[87] = d;
    }
    dump_with(prog, &p)
}

/// Boots, loads `dump`, holds note 48 and returns the left voice's ADC1 input (384 kHz)
/// over `secs` after `settle`, with osc 1's frequency from timer 0.
fn play(b: &mut Machine, dump: &[u8], settle: f64, secs: f64) -> (Vec<f64>, f64, Vec<AudioFrame>) {
    b.run_until(Time::from_ms(1500.0));
    let end = b.midi_send(dump);
    b.run_until(end + Time::from_ms(300.0));
    b.midi_send(&[0x90, 48, 100]);
    b.run_for(Time::from_secs(settle));
    let _ = b.take_audio();
    let t0 = b.now();
    if let Some(mut v) = b.voices_mut() {
        v.set_capture(true);
    }
    b.run_for(Time::from_secs(secs));
    let audio = b.take_audio();
    let cap = b
        .voices_mut()
        .map(|mut v| v.take_capture())
        .unwrap_or_default();
    let rises: Vec<Time> = b
        .timer_edges()
        .iter()
        .filter(|e| e.timer == 0 && e.level && e.t >= t0)
        .map(|e| e.t)
        .collect();
    let f1 = if rises.len() > 2 {
        #[allow(clippy::cast_precision_loss)]
        let n = (rises.len() - 1) as f64;
        n / (rises[rises.len() - 1].as_secs() - rises[0].as_secs())
    } else {
        0.0
    };
    (cap.iter().map(|s| s[0]).collect(), f1, audio)
}

/// Fraction of the signal's AC power at the harmonics of `f1` (below 20 kHz), by
/// Hann-windowed single-bin DFTs.
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
fn harmonic_fraction(x: &[f64], fs: f64, f1: f64) -> f64 {
    let n = x.len();
    let mean = x.iter().sum::<f64>() / n as f64;
    let w: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos())
        .collect();
    let total: f64 = x
        .iter()
        .zip(&w)
        .map(|(v, w)| ((v - mean) * w).powi(2))
        .sum::<f64>()
        / (w.iter().map(|w| w * w).sum::<f64>());
    let mut harm = 0.0;
    let mut k = 1.0;
    while k * f1 < 20e3 {
        let om = std::f64::consts::TAU * k * f1 / fs;
        let (mut re, mut im) = (0.0, 0.0);
        for (i, (v, w)) in x.iter().zip(&w).enumerate() {
            let a = om * i as f64;
            re += (v - mean) * w * a.cos();
            im -= (v - mean) * w * a.sin();
        }
        // A sine of amplitude A gives |X| = A·N/4 through the Hann window.
        let amp = 4.0 * (re * re + im * im).sqrt() / n as f64;
        harm += amp * amp / 2.0;
        k += 1.0;
    }
    harm / total
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn dsp_35_fingerprint_matches() {
    let Some(mut b) = board(BoardParams::default()) else {
        return;
    };
    b.run_until(Time::from_ms(1500.0));
    let fp = tzfm::firmware_fingerprint(b.dsp().chip.core.mem());
    println!("fingerprint {fp:#018x}");
    assert_eq!(fp, FINGERPRINT_35);
}

/// A static slot (source Off, amount +99) on destination 73 (osc 1 modulated by osc 2)
/// publishes depth 1 and turns osc 1's harmonic spectrum into thru-zero FM sidebands;
/// the same program without the slot keeps a harmonic spectrum.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn static_slot_on_dest_73_modulates_osc1_by_osc2() {
    let Some(prog) = first_program() else {
        return;
    };
    let mut fr = [0.0; 2];
    for (k, slot) in [None, Some((0, 198, 73))].into_iter().enumerate() {
        let mut b = board(BoardParams::default()).expect("firmware");
        b.connect_voices(VoiceLinkParams::default());
        let (x, f1, _) = play(&mut b, &program(&prog, slot), 0.4, 0.25);
        let tap = b.codec().tz_tap.clone().expect("extension on");
        let depth: Vec<i32> = (0..6).map(|d| tap.depth(d)).collect();
        let pairs = b.voices_mut().expect("voices").tz_pair_chunks;
        fr[k] = harmonic_fraction(&x, 384_000.0, f1);
        println!(
            "slot {slot:?}: osc 1 {f1:.2} Hz, depths {depth:?}, pair chunks {pairs}, harmonic fraction {:.4}",
            fr[k]
        );
        if slot.is_some() {
            assert_eq!(depth, [0, 0, 0, 0, 32767, 0]);
            assert!(pairs > 0, "both voices ran together");
        } else {
            assert_eq!(depth, [0; 6]);
            assert_eq!(pairs, 0);
        }
    }
    // Not 1: osc 2 runs a tritone above (its line is off osc 1's harmonics), and DAC2
    // carries the program's osc 3/4 level modulation of the empty flash's constant wave
    // into the filter at about an analog oscillator's scale (≈ 4 % of the power).
    assert!(fr[0] > 0.9, "stock: harmonic spectrum ({:.3})", fr[0]);
    assert!(
        fr[1] < 0.5,
        "TZFM: sidebands off the harmonics ({:.3})",
        fr[1]
    );
}

/// LFO 1 routed to destination 69 through mod slot 1 of a loaded program: the program
/// keeps the destination and the dispatcher hook collects the routing.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn lfo_slot_on_dest_69_is_collected() {
    let Some(prog) = first_program() else {
        return;
    };
    let mut b = board(BoardParams::default()).expect("firmware");
    b.connect_voices(VoiceLinkParams::default());
    // Source 5 = LFO 1, amount +50.
    let _ = play(&mut b, &program(&prog, Some((5, 149, 69))), 0.2, 0.2);
    // The loaded program keeps destination 69 (both processors' limits raised).
    assert_eq!(b.dsp().chip.core.mem()[0xF622 + 87], 69);
    let tap = b.codec().tz_tap.clone().expect("extension on");
    let routed = tap.routed.load(std::sync::atomic::Ordering::Relaxed);
    println!("routings collected {routed}, depth 69 now {}", tap.depth(0));
    assert!(routed > 2000, "the slot reaches the dispatcher at 12 kHz");
}

/// With the extension on and no program using destinations 69–74 the board's output
/// (DAC1 and both voices' ADC1 inputs) is bit-identical to the board without it (math
/// oscillators off in both).
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn extension_is_transparent_for_stock_programs() {
    let Some(prog) = first_program() else {
        return;
    };
    let run = |tzfm: bool| {
        let mut b = board(BoardParams {
            extensions: Extensions {
                tzfm,
                math_osc: false,
            },
            ..BoardParams::default()
        })
        .expect("firmware");
        b.connect_voices(VoiceLinkParams::default());
        let (x, _, audio) = play(&mut b, &program(&prog, None), 0.2, 0.2);
        let main: Vec<[f64; 2]> = audio.iter().map(|f| f.main).collect();
        (x, main)
    };
    let (a, b) = (run(true), run(false));
    assert!(!a.0.is_empty() && !a.1.is_empty());
    assert!(a == b, "the extension changed a stock program's output");
}

/// Osc 3 playing a sine (wave 1, a tritone above osc 1, level 0 so only the modulator
/// path hears it) modulates osc 1 through a static slot on destination 69.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn static_slot_on_dest_69_modulates_osc1_by_osc3() {
    let Some(prog) = first_program() else {
        return;
    };
    let mut fr = [0.0; 2];
    for (k, slot) in [None, Some((0, 198, 69))].into_iter().enumerate() {
        let mut b = board_with_sine(BoardParams::default(), 1).expect("firmware");
        b.connect_voices(VoiceLinkParams::default());
        let mut p = program_params(&program(&prog, slot));
        // Osc 3: frequency as osc 1's + 6 semitones, fine centre, wave 1, level 0.
        p[8] = p[0] + 6;
        p[9] = 50;
        p[10] = 1;
        p[11] = 0;
        let (x, f1, _) = play(&mut b, &dump_with(&prog, &p), 0.4, 0.25);
        let tap = b.codec().tz_tap.clone().expect("extension on");
        let depth: Vec<i32> = (0..6).map(|d| tap.depth(d)).collect();
        fr[k] = harmonic_fraction(&x, 384_000.0, f1);
        println!(
            "slot {slot:?}: osc 1 {f1:.2} Hz, depths {depth:?}, osc 3/4 now {:?}, harmonic fraction {:.4}",
            tap.record().osc,
            fr[k]
        );
    }
    // Not 1: osc 2 runs a tritone above (its line is off osc 1's harmonics), and DAC2
    // carries the program's osc 3/4 level modulation of the empty flash's constant wave
    // into the filter at about an analog oscillator's scale (≈ 4 % of the power).
    assert!(fr[0] > 0.9, "stock: harmonic spectrum ({:.3})", fr[0]);
    assert!(
        fr[1] < 0.5,
        "TZFM: sidebands off the harmonics ({:.3})",
        fr[1]
    );
}

/// Rate of rising edges of timer `k` at or after `t0`, Hz.
fn timer_rate(b: &Machine, k: u8, t0: Time) -> f64 {
    let rises: Vec<f64> = b
        .timer_edges()
        .iter()
        .filter(|e| e.timer == k && e.level && e.t >= t0)
        .map(|e| e.t.as_secs())
        .collect();
    if rises.len() < 3 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let n = (rises.len() - 1) as f64;
    n / (rises[rises.len() - 1] - rises[0])
}

/// In-place radix-2 FFT (`re.len()` a power of two).
#[allow(clippy::cast_precision_loss)]
#[allow(clippy::many_single_char_names)]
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
        let ang = -std::f64::consts::TAU / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// Fraction of the audio-band (below 20 kHz) power of `x` within ±3 bins of the
/// harmonics of `f`: how periodic at `f` the signal is, with room for slow jitter.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
#[allow(clippy::many_single_char_names)]
fn periodic_fraction(x: &[f64], fs: f64, f: f64) -> f64 {
    let n = x.len().next_power_of_two();
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let mut re: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let w = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / x.len() as f64).cos();
            (v - mean) * w
        })
        .collect();
    re.resize(n, 0.0);
    let mut im = vec![0.0; n];
    fft(&mut re, &mut im);
    let df = fs / n as f64;
    let top = (20e3 / df) as usize;
    let (mut harm, mut total) = (0.0, 0.0);
    for k in 1..top {
        let p = re[k].mul_add(re[k], im[k] * im[k]);
        total += p;
        let fk = k as f64 * df;
        let h = (fk / f).round();
        if h >= 1.0 && (fk - h * f).abs() <= 3.0 * fs / x.len() as f64 {
            harm += p;
        }
    }
    harm / total
}

/// Program 1 with hard sync (p65) on or off: osc 1 (the slave) 7 semitones and 30 cents
/// above osc 2 (the master), osc 3 at osc 2's pitch (wave 1, level 0: a modulator
/// only), mod slot 1 = `slot`.
fn sync_program(prog: &[u8], slot: Option<(u8, u8, u8)>, sync: bool) -> Vec<u8> {
    let mut p = program_params(&program(prog, slot));
    p[4] = p[0] - 7;
    p[5] = 50;
    p[1] = 80;
    p[8] = p[4];
    p[9] = 50;
    p[10] = 1;
    p[11] = 0;
    p[65] = u8::from(sync);
    dump_with(prog, &p)
}

/// Relative RMS difference of `a` from `b`.
#[allow(clippy::many_single_char_names)]
fn rms_diff(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let d: f64 = a[..n]
        .iter()
        .zip(&b[..n])
        .map(|(x, y)| (x - y).powi(2))
        .sum();
    let e: f64 = b[..n].iter().map(|y| y * y).sum();
    (d / e).sqrt()
}

/// Hard sync (p65) with thru-zero FM on osc 1. `f₀` comes from the firmware's timer
/// period, not from the reset edges (which the sync restarts crowd), and the add-on
/// restarts its phase at each sync restart: a tiny depth sounds like stock sync, full
/// depth (osc 2 or osc 3 modulating) stays periodic at osc 2's frequency (no missed or
/// extra restarts), and with no TZFM destination the extension is transparent with sync
/// on.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
#[allow(clippy::type_complexity)]
fn hard_sync_with_tzfm_on_osc1() {
    let Some(prog) = first_program() else {
        return;
    };
    let run = |slot: Option<(u8, u8, u8)>, sync: bool, tzfm: bool| {
        let mut b = board_with_sine(
            BoardParams {
                extensions: Extensions {
                    tzfm,
                    math_osc: false,
                },
                ..BoardParams::default()
            },
            1,
        )
        .expect("firmware");
        b.connect_voices(VoiceLinkParams::default());
        let (x, _, audio) = play(&mut b, &sync_program(&prog, slot, sync), 0.4, 0.25);
        let t0 = b.now() - Time::from_secs(0.25);
        let (f1, f2) = (timer_rate(&b, 0, t0), timer_rate(&b, 1, t0));
        let f0 = b
            .codec()
            .tz_tap
            .as_ref()
            .map_or(f64::NAN, |t| t.record().f0[0]);
        let main: Vec<[f64; 2]> = audio.iter().map(|f| f.main).collect();
        (x, f1, f2, f0, main)
    };
    let (_, f1_free, _, f0_free, _) = run(None, false, true);
    let stock = run(None, true, true);
    let off = run(None, true, false);
    println!(
        "osc 1 free {f1_free:.3} Hz, f0 {f0_free:.3}; synced: osc 1 resets {:.2}/s, \
         osc 2 {:.3} Hz, f0 {:.3}",
        stock.1, stock.2, stock.3
    );
    assert!(
        stock.0 == off.0 && stock.4 == off.4,
        "depth 0 with sync is stock"
    );
    assert!((f0_free / f1_free - 1.0).abs() < 1e-6, "f0 is the timer's");
    assert!(
        (stock.3 / f1_free - 1.0).abs() < 1e-6,
        "f0 is unaffected by sync"
    );
    assert!(
        stock.1 > 2.5 * stock.2,
        "two sync resets and one own reset per cycle"
    );
    let fs = 384_000.0;
    let f2 = stock.2;
    let h_stock = periodic_fraction(&stock.0, fs, f2);
    println!("stock sync: periodic fraction at osc 2 {h_stock:.5}");
    assert!(h_stock > 0.99);
    // Amount 100 is the smallest positive one (depth 255/32768).
    for (slot, close) in [
        ((0, 100, 73), true),
        ((0, 198, 73), false),
        ((0, 0, 73), false),
        ((0, 100, 69), true),
        ((0, 198, 69), false),
    ] {
        let r = run(Some(slot), true, true);
        let h = periodic_fraction(&r.0, fs, f2);
        let d = rms_diff(&r.0, &stock.0);
        println!(
            "slot {slot:?}: periodic fraction at osc 2 {h:.5}, rms difference from stock {d:.4}"
        );
        assert!(r.0.iter().all(|v| v.is_finite()));
        if close {
            // Tiny depth (+1 = 255/32768) keeps stock sync's periodicity; a square/pulse
            // modulator (Osc 2 in Program 1) shifts the sawtooth reset edge slightly (~1.5%
            // of a cycle), giving rms_diff ~0.39 vs ~0.14 for a sine modulator.
            assert!(d < 0.45, "a tiny depth sounds like stock sync (d={d:.4})");
            assert!(h > h_stock - 0.005);
        } else {
            assert!(d > 0.3, "full depth changes the sound");
            assert!(h > 0.96, "periodic at osc 2");
        }
    }
}

/// End-to-end firmware + board regression guard for envelope- and LFO-modulated analog
/// cross-TZFM (`Env 3 -> Mod 1 Amt`, `LFO 1 -> Mod 2 Amt`, `Osc 2 -> Osc 1`, `Osc 1 -> Osc 2`):
/// verifies both 2× OS (`96 kHz Fast`) and 8× OS (`384 kHz Fast`) dynamically sweep
/// cross-FM depths, produce finite click-free audio, and agree in free-running level and
/// 4th-diff high-frequency smoothness.
///
/// The level compared is the median RMS of the free-running 100 ms blocks, not the RMS of
/// the whole capture: this low (33 Hz / 49 Hz) mutual pair is multistable, as the analog
/// circuit is.
/// Both cores can lock into a reversing orbit short of their wraps (Osc 1 near the bottom
/// of its saw, Osc 2 past its triangle peak) and stay there until the LFO frees them. An
/// RK4 integration of the circuit ODE enters that orbit from about 15% of start phases,
/// and over 0.35 s its RMS spreads 0.51..0.86 with the start phase alone. 2× and 8× round
/// differently, so when they lock is theirs to differ on (each of 2×, 4×, 8× and 16×
/// locks in none to four of the 10 blocks, by chance); how loud they run free is not. An
/// upper quartile mixed the two and moved by 10% with the last bit of rounding.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn envelope_modulated_cross_tzfm_2x_and_8x_regression_guard() {
    let Some(prog) = first_program() else {
        return;
    };
    let mut p = program_params(&prog);
    p[0] = 24;
    p[1] = 50;
    p[2] = 0; // Osc 1 Saw
    p[3] = 100;
    p[4] = 31; // Osc 2 +7 st
    p[5] = 50;
    p[6] = 1; // Osc 2 Tri
    p[7] = 100;
    p[11] = 0; // Osc 3 off
    p[15] = 0; // Osc 4 off
    p[16] = 150; // Filter open
    p[17] = 0;
    p[25] = 100;
    p[26] = 0;
    p[28] = 100;
    p[29] = 30;
    p[40] = 70; // LFO 1
    p[41] = 0;
    p[42] = 180;
    p[43] = 76; // LFO 1 -> Mod 2 Amt
    p[48] = 198; // Env 3 +99
    p[49] = 75; // Env 3 -> Mod 1 Amt
    p[50] = 10;
    p[51] = 55;
    p[52] = 70;
    p[85] = 26; // Mod 1: Osc 2 -> Osc 1
    p[86] = 165;
    p[87] = 1;
    p[90] = 25; // Mod 2: Osc 1 -> Osc 2
    p[91] = 160;
    p[92] = 2;
    let dump = dump_with(&prog, &p);

    let run_os = |os: ad1836::Oversampling| -> (Vec<f64>, i32, i32) {
        let mut params = BoardParams {
            engine: bluebox_board::Engine::Fast,
            extensions: Extensions {
                tzfm: true,
                math_osc: true,
            },
            log_limit: 0,
            ..BoardParams::default()
        };
        params.codec.oversampling = os;
        params.dsp.lean_jit = true;
        params.dsp.pc_sample_cycles = 0;
        let mut b = Machine::from_private(params)
            .expect("firmware")
            .expect("present");
        if let Some(tap) = &b.codec().tz_tap {
            tap.set_thru_zero(true);
        }
        if let Some(m) = &b.codec().math_osc {
            m.lock().expect("math osc").fast = true;
        }
        let mut link = VoiceLinkParams::default();
        link.analog.precision = bluebox_analog::precision::Precision::Fast;
        link.analog.noise = false;
        link.tz_core = bluebox_analog::tzfm::TzCore::Ideal;
        link.tz_thru_zero = true;
        link.parallel = false;
        b.connect_voices(link);

        let (_, _, audio) = play(&mut b, &dump, 0.30, 1.0);
        let tap = b.codec().tz_tap.as_ref().expect("tz tap");
        let (c0, c1) = (tap.depth(4), tap.depth(5));
        let factor = os.factor();
        let mut y48 = Vec::with_capacity(audio.len() / factor);
        for ch in audio.chunks_exact(factor) {
            y48.push(ch.iter().map(|f| f.main[0]).sum::<f64>() / factor as f64);
        }
        (y48, c0, c1)
    };

    let (y2, c0_2, c1_2) = run_os(ad1836::Oversampling::X2);
    let (y8, c0_8, c1_8) = run_os(ad1836::Oversampling::X8);
    assert!(
        c0_2 != 0 && c1_2 != 0,
        "2x cross depths stayed zero: ({c0_2},{c1_2})"
    );
    assert!(
        c0_8 != 0 && c1_8 != 0,
        "8x cross depths stayed zero: ({c0_8},{c1_8})"
    );
    assert!(y2.iter().all(|v| v.is_finite()));
    assert!(y8.iter().all(|v| v.is_finite()));

    let stats = |xs: &[f64]| {
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        let rms = (xs.iter().map(|&v| (v - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt();
        let d4 = (xs
            .windows(5)
            .map(|w| (w[4] - 4.0 * w[3] + 6.0 * w[2] - 4.0 * w[1] + w[0]).powi(2))
            .sum::<f64>()
            / (xs.len() - 4) as f64)
            .sqrt()
            / 16.0;
        (rms, d4)
    };
    let free_level = |xs: &[f64]| {
        let mut blocks: Vec<f64> = xs
            .as_chunks::<4800>()
            .0
            .iter()
            .map(|b| stats(b).0)
            .collect();
        blocks.sort_by(f64::total_cmp);
        // Locked blocks run at a quarter of the free level or less: leave out those under
        // half the median, then take the median of the rest.
        let half = 0.5 * blocks[blocks.len() / 2];
        let free: Vec<f64> = blocks.into_iter().filter(|&r| r >= half).collect();
        let n = free.len();
        0.5 * (free[(n - 1) / 2] + free[n / 2])
    };
    let (r2, r8) = (free_level(&y2), free_level(&y8));
    let (_, d2) = stats(&y2);
    let (_, d8) = stats(&y8);
    assert!(
        (r2 / r8 - 1.0).abs() < 0.08,
        "2x vs 8x board envelope cross-TZFM free-running RMS mismatch: r2={r2:.4} vs r8={r8:.4}"
    );
    assert!(
        d2 < d8 * 1.15,
        "2x vs 8x board envelope cross-TZFM d4 regression: d2={d2:.5} vs d8={d8:.5}"
    );
}
