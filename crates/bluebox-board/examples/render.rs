//! Renders a factory program playing a monophonic phrase to a WAV file (48 kHz, 24-bit
//! stereo: the DAC1 main outputs), with the analog voice board connected.
//!
//! ```text
//! cargo run --release -p bluebox-board --example render -- \
//!     <program> <phrase> <out.wav> [--tail <seconds>] [--no-voices] [--velocity <1-127>]
//!     [--exact] [--no-jit] [--set <n>=<v>]... [--sweep <n>=<from>:<to>] [--sine-wave <w>]
//!     [--no-tz] [--no-math-osc] [--tz-core circuit|ideal] [--stock-headroom]
//!     [--voice-wav <voice.wav>] [--voice-raw <voice.f64>] [--dac2-wav <dac2.wav>] [--no-noise]
//!     [--zero-cross-gate] [--x-gate] [--reference-osc] [--osc-substeps <n>]
//! ```
//!
//! * `<program>`: `bank-number` (both 1-based, e.g. `2-15`) or a 1-based index into the
//!   factory program file (1–512).
//! * `<phrase>`: comma-separated `note:ms` steps (MIDI note number and step length in
//!   milliseconds; the key is held for 90 % of the step), `-:ms` for a rest, e.g.
//!   `48:400,55:400,-:200,60:800`.
//! * `--tail`: seconds rendered after the last note-off (default 2).
//! * `--no-voices`: leaves the analog voice board disconnected (for timing comparisons).
//! * `--exact`: runs the cycle-exact reference engine instead of the fast one (the test
//!   oracle; about 25 times slower).
//! * `--no-jit`: the fast engine interprets the DSP program instead of translating it to
//!   native code (identical results; for comparisons).
//!
//! * `--set n=v`: after the program has loaded, sets program parameter `n` to `v` with a
//!   `SysEx` parameter message (repeatable; e.g. `--set 87=69 --set 86=180` routes mod
//!   slot 1 to the thru-zero FM destination 69).
//! * `--sweep n=from:to`: moves parameter `n` linearly from `from` to `to` across the
//!   phrase (a parameter message whenever the value changes, checked every 20 ms).
//! * `--sine-wave w`: writes a synthetic sine as wave `w` into the emulator's copy of
//!   the DSP flash (whose wave area is empty), for osc 3/4 to play.
//! * `--no-tz`: turns the thru-zero FM extension off (stock behaviour; destinations
//!   69–74 then cannot be set).
//! * `--no-math-osc`: osc 3/4 play the firmware's wavetables (silent: the flash has
//!   none) instead of the math oscillators; with `--no-tz` this is the stock board.
//! * `--tz-core`: the TZFM add-on's oscillator core (default `circuit`).
//! * `--stock-headroom`: the voices' stock output staging, where a hot voice clips the
//!   codec's ADC1 (default: the soft analog limit below full scale, see
//!   `bluebox_analog::vca`).
//! * `--voice-wav`: also writes the analog voices as the codec's ADC1 sees them (left
//!   and right voice), through the AD1836 decimation filter to 48 kHz, 24-bit, ADC1 full
//!   scale = file full scale (before the firmware's processing).
//! * `--voice-raw`: also writes the same voice signals at the voice rate (8 × 48 kHz),
//!   interleaved little-endian `f64` volts, for analysis.
//! * `--dac2-wav`: also writes the DAC2 outputs (the firmware's signal into the voice
//!   filters: osc 3/4, noise, external input and feedback) at 48 kHz, DAC full scale.
//! * `--no-noise`: turns the analog voices' noise sources off (for measurements).
//! * `--zero-cross-gate`: the zero-cross VCA gate add-on (see `bluebox_analog::vca_gate`):
//!   each voice's VCA opens and closes only where its input is at zero.
//! * `--x-gate`: the x-gate VCA: the gate with all four oscillators restarted at note
//!   onset (`bluebox_board::xgate`).
//! * `--reference-osc`: solves the analog oscillators and the modulation between them
//!   with the most accurate settings (`bluebox_analog::voice::OscQuality::Reference`, a
//!   test and offline-study tool; the plugin always uses the standard setting); many
//!   times slower.
//! * `--osc-substeps <n>`: the reference stepping with exactly `n` sub-steps per voice
//!   sample (for convergence studies).
//!
//! Besides the WAV, it prints digests of the SPI byte stream, the CV samples and the
//! DAC1 output, so runs can be compared for identity.
//!
//! The firmware and the factory programs come from the private directory
//! (`BLUEBOX_OS_DIR`). The output file must lie outside the repository.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ad1836::dsp::{Decimator, Oversampling};
use bluebox_analog::phase_reset::PhaseReset;
use bluebox_analog::precision::Precision;
use bluebox_analog::tzfm::TzCore;
use bluebox_analog::vca::Headroom;
use bluebox_analog::vca_gate::VcaGate;
use bluebox_analog::voice::OscQuality;
use bluebox_board::{
    AnalogParams, AudioFrame, BoardParams, Engine, Extensions, Machine, Time, VoiceLinkParams,
    files,
};

/// AD1836 ADC full scale: 2.18 V rms differential.
const ADC_FULL_SCALE_PEAK: f64 = 2.18 * std::f64::consts::SQRT_2;
/// AD1836 DAC full scale: 2.0 V rms differential.
const DAC_FULL_SCALE_PEAK: f64 = 2.0 * std::f64::consts::SQRT_2;

#[allow(clippy::struct_excessive_bools)]
struct Args {
    program: usize,
    phrase: Vec<(Option<u8>, f64)>,
    out: PathBuf,
    tail: f64,
    voices: bool,
    velocity: u8,
    engine: Engine,
    jit: bool,
    fast: bool,
    set: Vec<(u8, u8)>,
    sweep: Option<(u8, u8, u8)>,
    sine_wave: Option<usize>,
    tzfm: bool,
    math_osc: bool,
    tz_core: TzCore,
    headroom: Headroom,
    voice_wav: Option<PathBuf>,
    voice_raw: Option<PathBuf>,
    dac2_wav: Option<PathBuf>,
    noise: bool,
    vca_gate: VcaGate,
    os: Oversampling,
    hist: bool,
    osc_quality: OscQuality,
}

fn usage() -> String {
    "usage: render <bank-number | index> <note:ms,...> <out.wav> [--tail <s>] [--no-voices] \
     [--velocity <1-127>] [--exact] [--no-jit] [--fast] [--set <n>=<v>]... [--sweep <n>=<from>:<to>] \
     [--sine-wave <w>] [--no-tz] [--no-math-osc] [--tz-core circuit|ideal] [--stock-headroom] \
     [--voice-wav <voice.wav>] [--voice-raw <voice.f64>] \
     [--dac2-wav <dac2.wav>] [--no-noise] [--zero-cross-gate] [--x-gate] [--reference-osc] \
     [--osc-substeps <n>]"
        .to_owned()
}

fn parse_program(s: &str) -> Result<usize, String> {
    let bad = || format!("bad program {s:?}");
    if let Some((b, n)) = s.split_once('-') {
        let b: usize = b.parse().map_err(|_| bad())?;
        let n: usize = n.parse().map_err(|_| bad())?;
        if !(1..=4).contains(&b) || !(1..=128).contains(&n) {
            return Err(bad());
        }
        Ok((b - 1) * 128 + n - 1)
    } else {
        let k: usize = s.parse().map_err(|_| bad())?;
        if !(1..=512).contains(&k) {
            return Err(bad());
        }
        Ok(k - 1)
    }
}

fn parse_phrase(s: &str) -> Result<Vec<(Option<u8>, f64)>, String> {
    s.split(',')
        .map(|step| {
            let (n, ms) = step
                .trim()
                .split_once(':')
                .ok_or_else(|| format!("bad step {step:?}"))?;
            let ms: f64 = ms.parse().map_err(|_| format!("bad length in {step:?}"))?;
            let note = if n == "-" {
                None
            } else {
                Some(
                    n.parse::<u8>()
                        .ok()
                        .filter(|&n| n < 128)
                        .ok_or_else(|| format!("bad note in {step:?}"))?,
                )
            };
            Ok((note, ms / 1e3))
        })
        .collect()
}

fn parse_byte(s: &str) -> Result<u8, String> {
    s.parse().map_err(|_| format!("bad value {s:?}"))
}

fn parse_set(s: &str) -> Result<(u8, u8), String> {
    let (n, v) = s
        .split_once('=')
        .ok_or_else(|| format!("bad --set {s:?}"))?;
    Ok((parse_byte(n)?, parse_byte(v)?))
}

#[allow(clippy::many_single_char_names)]
fn parse_sweep(s: &str) -> Result<(u8, u8, u8), String> {
    let (n, r) = s
        .split_once('=')
        .ok_or_else(|| format!("bad --sweep {s:?}"))?;
    let (a, b) = r
        .split_once(':')
        .ok_or_else(|| format!("bad --sweep {s:?}"))?;
    Ok((parse_byte(n)?, parse_byte(a)?, parse_byte(b)?))
}

#[allow(clippy::too_many_lines)]
fn parse_args() -> Result<Args, String> {
    let mut pos = Vec::new();
    let mut tail = 2.0;
    let mut voices = true;
    let mut velocity = 100;
    let mut engine = Engine::Fast;
    let mut jit = true;
    let mut fast = false;
    let mut set = Vec::new();
    let mut sweep = None;
    let mut sine_wave = None;
    let mut tzfm = true;
    let mut math_osc = true;
    let mut tz_core = TzCore::Circuit;
    let mut headroom = Headroom::Analog;
    let mut voice_wav = None;
    let mut voice_raw = None;
    let mut noise = true;
    let mut vca_gate = VcaGate::Off;
    let mut dac2_wav = None;
    let mut os = Oversampling::X8;
    let mut hist = false;
    let mut osc_quality = OscQuality::Standard;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--tail" => {
                tail = it.next().and_then(|v| v.parse().ok()).ok_or_else(usage)?;
            }
            "--velocity" => {
                velocity = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|v| (1..128).contains(v))
                    .ok_or_else(usage)?;
            }
            "--no-voices" => voices = false,
            "--exact" => engine = Engine::Exact,
            "--no-jit" => jit = false,
            "--fast" => fast = true,
            "--set" => set.push(parse_set(&it.next().ok_or_else(usage)?)?),
            "--sweep" => sweep = Some(parse_sweep(&it.next().ok_or_else(usage)?)?),
            "--sine-wave" => {
                sine_wave = Some(
                    it.next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&w| w < 128)
                        .ok_or_else(usage)?,
                );
            }
            "--no-tz" => tzfm = false,
            "--no-math-osc" => math_osc = false,
            "--stock-headroom" => headroom = Headroom::Stock,
            "--voice-wav" => voice_wav = Some(PathBuf::from(it.next().ok_or_else(usage)?)),
            "--no-noise" => noise = false,
            "--zero-cross-gate" => vca_gate = VcaGate::ZeroCross,
            "--x-gate" => vca_gate = VcaGate::XGate,
            "--dac2-wav" => dac2_wav = Some(PathBuf::from(it.next().ok_or_else(usage)?)),
            "--voice-raw" => voice_raw = Some(PathBuf::from(it.next().ok_or_else(usage)?)),
            "--tz-core" => {
                tz_core = match it.next().as_deref() {
                    Some("circuit") => TzCore::Circuit,
                    Some("ideal") => TzCore::Ideal,
                    _ => return Err(usage()),
                };
            }
            "--os" => {
                os = match it.next().as_deref() {
                    Some("2") => Oversampling::X2,
                    Some("4") => Oversampling::X4,
                    Some("8") => Oversampling::X8,
                    Some("16") => Oversampling::X16,
                    _ => return Err(usage()),
                };
            }
            "--hist" => hist = true,
            "--reference-osc" => osc_quality = OscQuality::Reference,
            "--osc-substeps" => {
                osc_quality = OscQuality::ReferenceSubsteps(
                    it.next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&n| n >= 1)
                        .ok_or_else(usage)?,
                );
            }
            _ => pos.push(a),
        }
    }
    let [program, phrase, out] = <[String; 3]>::try_from(pos).map_err(|_| usage())?;
    Ok(Args {
        program: parse_program(&program)?,
        phrase: parse_phrase(&phrase)?,
        out: PathBuf::from(out),
        tail,
        voices,
        velocity,
        engine,
        jit,
        fast,
        set,
        sweep,
        sine_wave,
        tzfm,
        math_osc,
        tz_core,
        headroom,
        voice_wav,
        voice_raw,
        dac2_wav,
        noise,
        vca_gate,
        os,
        hist,
        osc_quality,
    })
}

/// A parameter-change `SysEx` message (value as two nibbles, low first).
fn param_message(n: u8, v: u8) -> [u8; 9] {
    [0xF0, 0x01, 0x20, 0x01, 0x01, n, v & 0x0F, v >> 4, 0xF7]
}

/// The board from the private firmware, with a synthetic sine as wave `wave` in the
/// DSP flash if asked.
fn build_board(p: BoardParams, wave: Option<usize>) -> Result<Machine, String> {
    let Some(w) = wave else {
        return Machine::from_private(p)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "firmware not available".to_owned());
    };
    let read = bluebox_os::locate::read_private;
    let (Some(hex), Some(syx)) = (read(files::PIC_HEX), read(files::DSP_SYX)) else {
        return Err("firmware not available".to_owned());
    };
    let fw = pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(&hex))
        .map_err(|e| format!("{e:?}"))?;
    let mut image = bluebox_os::DspOs::parse(&syx)
        .map_err(|e| format!("{e:?}"))?
        .image;
    image.resize(image.len().max(0x18000), 0xFF);
    for i in 0..128u32 {
        #[allow(clippy::cast_possible_truncation)]
        let v = (30000.0 * (std::f64::consts::TAU * f64::from(i) / 128.0).sin()) as i16;
        let a = 0x10000 + w * 0x100 + 2 * i as usize;
        image[a..a + 2].copy_from_slice(&v.to_le_bytes());
    }
    Ok(Machine::new(&fw, &image, p))
}

/// Refuses output paths inside the repository (no audio derived from the firmware may
/// end up in it).
fn check_outside_repo(out: &Path) -> Result<(), String> {
    let repo = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let parent = out.parent().filter(|p| !p.as_os_str().is_empty());
    let dir = parent.unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let dir = dir.canonicalize().map_err(|e| e.to_string())?;
    if dir.starts_with(&repo) {
        return Err(format!(
            "{} is inside the repository; write the WAV elsewhere",
            out.display()
        ));
    }
    Ok(())
}

fn write_wav(path: &Path, ch: &[Vec<f64>; 2], full_scale: f64) -> std::io::Result<()> {
    let n = ch[0].len().min(ch[1].len());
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
    for i in 0..n {
        for c in ch {
            // Full scale of the converter = full scale of the file.
            #[allow(clippy::cast_possible_truncation)]
            let s = (c[i] / full_scale * 8_388_607.0)
                .round()
                .clamp(-8_388_608.0, 8_388_607.0) as i32;
            out.extend_from_slice(&s.to_le_bytes()[..3]);
        }
    }
    std::fs::write(path, out)
}

#[allow(clippy::cast_precision_loss)]
fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

fn peak(x: &[f64]) -> f64 {
    x.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

fn db(x: f64, fs: f64) -> f64 {
    20.0 * (x / fs).log10()
}

/// Factory program `k` (0-based) as a program dump message.
fn factory_program(k: usize) -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(files::PROGRAMS_SYX)?;
    syx.split_inclusive(|&x| x == 0xF7)
        .nth(k)
        .map(<[u8]>::to_vec)
}

#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn run(a: &Args) -> Result<(), String> {
    check_outside_repo(&a.out)?;
    for p in a.voice_wav.iter().chain(&a.voice_raw).chain(&a.dac2_wav) {
        check_outside_repo(p)?;
    }
    let dump = factory_program(a.program).ok_or("factory programs not available")?;
    let params = bluebox_os::unpack_8to7(&dump[7..dump.len() - 1]);
    let mut board_params = BoardParams {
        engine: a.engine,
        extensions: Extensions {
            tzfm: a.tzfm,
            math_osc: a.math_osc,
        },
        ..BoardParams::default()
    };
    board_params.codec.oversampling = a.os;
    board_params.dsp.jit = a.jit;
    board_params.dsp.lean_jit = a.fast;
    if a.fast && !a.hist {
        board_params.dsp.pc_sample_cycles = 0;
    }
    let mut b = build_board(board_params, a.sine_wave)?;
    if a.voices {
        let link = VoiceLinkParams::default();
        b.connect_voices(VoiceLinkParams {
            tz_core: a.tz_core,
            analog: AnalogParams {
                headroom: a.headroom,
                noise: a.noise,
                precision: if a.fast {
                    Precision::Fast
                } else {
                    link.analog.precision
                },
                ..link.analog
            },
            osc_quality: a.osc_quality,
            ..link
        });
    }
    // The VCA gate is a global setting, switched at run time like a UI toggle.
    b.set_vca_gate(a.vca_gate);
    if let Some(m) = &b.codec().math_osc {
        let mut m = m.lock().expect("math osc");
        m.timing = a.hist;
        m.fast = a.fast;
    }
    let wall = Instant::now();
    b.run_until(Time::from_ms(1500.0));
    let end = b.midi_send(&dump);
    b.run_until(end + Time::from_ms(400.0));
    let mut params = params;
    for (n, v) in a.set.iter().copied().chain(a.sweep.map(|(n, v, _)| (n, v))) {
        let t = b.midi_send(&param_message(n, v));
        b.run_until(t + Time::from_ms(5.0));
        if let Some(p) = params.get_mut(usize::from(n)) {
            *p = v;
        }
    }
    if !a.set.is_empty() || a.sweep.is_some() {
        b.run_until(b.now() + Time::from_ms(100.0));
    }
    // The program's name, if the DSP has one stored for this slot.
    let (bank, prog) = (dump[5], dump[6]);
    let asked = b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x10, bank, prog, 0xF7]);
    b.run_until(asked + Time::from_ms(100.0));
    let out: Vec<u8> = b
        .midi_out()
        .iter()
        .filter(|m| m.t >= asked)
        .map(|m| m.data)
        .collect();
    let name = out
        .windows(5)
        .position(|w| w == [0xF0, 0x01, 0x20, 0x01, 0x11])
        .and_then(|i| out.get(i + 7..i + 23))
        // Erased flash reads back as 0x7F after the 7-bit reply: no name stored.
        .filter(|s| s.iter().any(|&c| (0x20..0x7F).contains(&c)))
        .map(|s| String::from_utf8_lossy(s).trim_end().to_owned());
    let t_setup = b.now();
    let wall_setup = wall.elapsed().as_secs_f64();
    let _ = b.take_audio();
    if let Some(mut v) = b.voices_mut() {
        v.set_capture(true);
    }

    // The codec keeps only the last 2^20 frames (2.7 s at 384 kHz): drain as we go.
    let mut frames: Vec<AudioFrame> = Vec::new();
    let phrase_len: f64 = a.phrase.iter().map(|s| s.1).sum();
    let t_phrase = b.now();
    let mut swept = a.sweep.map(|s| s.1);
    let mut advance = |b: &mut Machine, until: Time| {
        while b.now() < until {
            let quantum = if a.sweep.is_some() { 20.0 } else { 250.0 };
            let step = b.now() + Time::from_ms(quantum);
            b.run_until(if step < until { step } else { until });
            frames.extend(b.take_audio());
            if let Some((n, from, to)) = a.sweep {
                let x = ((b.now() - t_phrase).as_secs() / phrase_len).clamp(0.0, 1.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let v = (f64::from(to) - f64::from(from))
                    .mul_add(x, f64::from(from))
                    .round() as u8;
                if swept != Some(v) {
                    b.midi_send(&param_message(n, v));
                    swept = Some(v);
                }
            }
        }
    };
    for &(note, len) in &a.phrase {
        let t0 = b.now();
        if let Some(n) = note {
            b.midi_send(&[0x90, n, a.velocity]);
            advance(&mut b, t0 + Time::from_secs(0.9 * len));
            b.midi_send(&[0x80, n, 0]);
        }
        advance(&mut b, t0 + Time::from_secs(len));
    }
    let end = b.now() + Time::from_secs(a.tail);
    advance(&mut b, end);
    let wall_total = wall.elapsed().as_secs_f64();
    let emulated = b.now().as_secs();
    let phrase_s = emulated - t_setup.as_secs();
    // The DAC1 stream runs at 8 × 48 kHz: down to 48 kHz through the codec's own
    // decimation filter (picking every 8th sample would fold the DAC's ultrasonic
    // distortion products and noise into the audio band). The file starts the filter's
    // group delay (≈ 1 ms) late.
    let main: [Vec<f64>; 2] = [0, 1].map(|c| {
        let mut dec = Decimator::new(a.os);
        frames.iter().filter_map(|f| dec.push(f.main[c])).collect()
    });
    write_wav(&a.out, &main, DAC_FULL_SCALE_PEAK)
        .map_err(|e| format!("{}: {e}", a.out.display()))?;
    if let Some(p) = &a.dac2_wav {
        let ch: [Vec<f64>; 2] = [0, 1].map(|c| {
            let mut dec = Decimator::new(a.os);
            frames
                .iter()
                .filter_map(|f| dec.push(f.to_filter[c]))
                .collect()
        });
        for (c, name) in ["L", "R"].iter().enumerate() {
            let pk = peak(&ch[c]);
            println!(
                "  DAC2 {name}: {:.3} V rms, peak {pk:.3} V ({:+.1} dBFS)",
                rms(&ch[c]),
                db(pk, DAC_FULL_SCALE_PEAK)
            );
        }
        write_wav(p, &ch, DAC_FULL_SCALE_PEAK).map_err(|e| format!("{}: {e}", p.display()))?;
    }

    println!(
        "program {}-{} (file index {}){}",
        bank + 1,
        prog + 1,
        a.program + 1,
        name.map_or_else(String::new, |n| format!(", name {n:?}"))
    );
    println!(
        "  osc 1–4 levels {:?}, shapes {:?}; filter {} env {} res {}; VCA attack/decay/sustain/release {:?}; key {}",
        [params[3], params[7], params[11], params[15]],
        [params[2], params[6], params[10], params[14]],
        params[16],
        params[17],
        params[22],
        &params[26..30],
        params[55]
    );
    let mut clipped = false;
    for (c, name) in ["L", "R"].iter().enumerate() {
        let (r, p) = (rms(&main[c]), peak(&main[c]));
        clipped |= p >= 0.999 * DAC_FULL_SCALE_PEAK;
        println!(
            "  DAC1 {name}: {r:.3} V rms ({:+.1} dBFS), peak {p:.3} V ({:+.1} dBFS)",
            db(r * std::f64::consts::SQRT_2, DAC_FULL_SCALE_PEAK),
            db(p, DAC_FULL_SCALE_PEAK)
        );
    }
    if let Some(mut v) = b.voices_mut() {
        let cap = v.take_capture();
        if let Some(p) = &a.voice_wav {
            let ch: [Vec<f64>; 2] = [0, 1].map(|c| {
                let mut dec = Decimator::new(a.os);
                cap.iter().filter_map(|s| dec.push(s[c])).collect()
            });
            write_wav(p, &ch, ADC_FULL_SCALE_PEAK).map_err(|e| format!("{}: {e}", p.display()))?;
            println!("  wrote {}", p.display());
        }
        if let Some(p) = &a.voice_raw {
            let raw: Vec<u8> = cap.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(p, raw).map_err(|e| format!("{}: {e}", p.display()))?;
            println!("  wrote {}", p.display());
        }
        for (c, name) in ["left", "right"].iter().enumerate() {
            let x: Vec<f64> = cap.iter().map(|s| s[c]).collect();
            let (r, p) = (rms(&x), peak(&x));
            clipped |= p >= ADC_FULL_SCALE_PEAK;
            println!(
                "  ADC1 {name} voice: {r:.3} V rms, peak {p:.3} V ({:+.1} dBFS)",
                db(p, ADC_FULL_SCALE_PEAK)
            );
        }
    }
    println!(
        "  {}",
        if clipped {
            "CLIPS"
        } else {
            "no clipping (ADC1 and DAC1 below full scale)"
        }
    );
    println!("  wrote {}", a.out.display());
    let spi: Vec<String> = b.spi_log().iter().map(|r| format!("{r:?}")).collect();
    let cv: Vec<String> = b
        .take_cv_events()
        .iter()
        .map(|e| format!("{e:?}"))
        .collect();
    let dac: Vec<String> = frames.iter().map(|f| format!("{:?}", f.main)).collect();
    println!(
        "  digests: spi {:016x} ({} records), cv {:016x} ({} events), dac {:016x}",
        digest(&spi),
        spi.len(),
        digest(&cv),
        cv.len(),
        digest(&dac)
    );
    if a.vca_gate.gates()
        && let Some(v) = b.voices()
    {
        for (side, name) in [(0, "left"), (1, "right")] {
            let c = v.with_voice(side, |vo| {
                vo.vca_gate()
                    .map(|g| (g.counts(), vo.phase_reset().map(PhaseReset::resets)))
            });
            if let Some((c, resets)) = c {
                #[allow(clippy::cast_precision_loss)]
                let ms = c.longest_wait as f64 / 384.0;
                println!(
                    "  zero-cross gate {name}: {} edges at a crossing, {} on silence, longest wait {ms:.1} ms{}",
                    c.crossings,
                    c.silent,
                    resets.map_or_else(String::new, |r| format!(", {r} phase resets"))
                );
            }
        }
    }
    if let Some(m) = &b.codec().math_osc {
        let m = m.lock().expect("math osc");
        #[allow(clippy::cast_precision_loss)]
        let us = m.busy_ns as f64 / 1e3 / m.samples.max(1) as f64;
        println!(
            "  math oscillators: {} samples, {us:.3} µs per sample in the synthesis hook",
            m.samples
        );
    }
    if let Some(f) = b.dsp().fast_stats() {
        println!(
            "  fast engine: {} runs; stops for SPORT0 tx {}, rx {}, timers {}, select {}, \
             comparator {}, PLL {}, run end {}; {} bus syncs, {} mask changes",
            f.runs,
            f.sport_tx,
            f.sport_rx,
            f.timer,
            f.select,
            f.comparator,
            f.lock,
            f.other,
            f.syncs,
            f.masks
        );
    }
    let js = b.dsp_mut().chip.core.jit_stats();
    if js.calls > 0 {
        #[allow(clippy::cast_precision_loss)]
        let ms = js.compile_ns as f64 / 1e6;
        println!(
            "  jit: {} regions, {} words ({} KiB, {ms:.0} ms), {} invalidated, {} resets; {} calls ({} chained), {} instructions",
            js.compiled,
            js.translated,
            js.code_bytes / 1024,
            js.invalidated,
            js.resets,
            js.calls,
            js.chained,
            js.instructions
        );
    }
    if a.hist {
        let cs = b.dsp().chip.core.stats();
        let ps = b.pic().stats();
        println!(
            "  dsp core: cycles={}, instr={}, idle={}, irqs={}",
            b.dsp().chip.core.cycles(),
            cs.instructions,
            cs.idle,
            cs.interrupts
        );
        println!(
            "  pic core: fosc={}, tcy={}, instr={}, irq_hi={}, irq_lo={}",
            b.pic().now(),
            b.pic().tcy(),
            ps.instructions,
            ps.irq_high,
            ps.irq_low
        );
        let mut dpc: Vec<_> = b.dsp_pc_histogram().iter().map(|(&k, &v)| (v, k)).collect();
        dpc.sort_unstable_by_key(|b| std::cmp::Reverse(b.0));
        let dtotal: u64 = dpc.iter().map(|x| x.0).sum();
        println!("  top DSP PCs (total {dtotal} samples):");
        for &(cnt, pc) in dpc.iter().take(20) {
            #[allow(clippy::cast_precision_loss)]
            let pct = 100.0 * cnt as f64 / dtotal.max(1) as f64;
            println!("    0x{pc:04X}: {cnt} ({pct:.1}%)");
        }
        let mut ppc: Vec<_> = b.pic_pc_histogram().iter().map(|(&k, &v)| (v, k)).collect();
        ppc.sort_unstable_by_key(|b| std::cmp::Reverse(b.0));
        let ptotal: u64 = ppc.iter().map(|x| x.0).sum();
        println!("  top PIC PCs (total {ptotal} samples):");
        for &(cnt, pc) in ppc.iter().take(20) {
            #[allow(clippy::cast_precision_loss)]
            let pct = 100.0 * cnt as f64 / ptotal.max(1) as f64;
            println!("    0x{pc:04X}: {cnt} ({pct:.1}%)");
        }
    }
    println!(
        "  speed ({}): {emulated:.2} s emulated in {wall_total:.2} s wall, real-time factor {:.3}; \
         phrase only {phrase_s:.2} s in {:.2} s, factor {:.3}",
        if a.voices {
            "analog voices connected"
        } else {
            "no analog voices"
        },
        emulated / wall_total,
        wall_total - wall_setup,
        phrase_s / (wall_total - wall_setup)
    );
    Ok(())
}

/// FNV-1a over the lines.
fn digest(lines: &[String]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for l in lines {
        for &b in l.as_bytes().iter().chain(b"\n") {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn main() -> ExitCode {
    match parse_args().and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
