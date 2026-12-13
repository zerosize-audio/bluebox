//! Thru-zero FM destinations (69–74) on the whole board: the mod matrix reaches the
//! analog oscillators' TZFM add-on, and programs that do not use the new destinations
//! sound exactly as without the extension. Needs the private firmware and skips without
//! it; release-mode tests:
//!
//! ```text
//! cargo test --release -p bluebox-board --test tzfm -- --nocapture
//! ```

use bluebox_board::tzfm::{self, FINGERPRINT_35};
use bluebox_board::{AudioFrame, BoardParams, Machine, Extensions, Time, VoiceLinkParams};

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
    assert!(fr[0] > 0.95, "stock: harmonic spectrum ({:.3})", fr[0]);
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
    assert!(fr[0] > 0.95, "stock: harmonic spectrum ({:.3})", fr[0]);
    assert!(
        fr[1] < 0.5,
        "TZFM: sidebands off the harmonics ({:.3})",
        fr[1]
    );
}
