//! End-to-end runs of the real firmware with the analog voice board connected. They need
//! the private firmware files and skip without them; they are release-mode tests:
//!
//! ```text
//! cargo test --release -p bluebox-board --test voices -- --include-ignored --nocapture
//! ```
//!
//! Set `BLUEBOX_AUDIO_DIR` to a directory outside the repository to also get WAV files
//! (48 kHz, 24-bit) of the main outputs.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use bluebox_board::{AudioFrame, BoardParams, Machine, Time, VoiceLinkParams};

/// AD1836 ADC full scale: 2.18 V rms differential, i.e. ±3.08 V.
const ADC_FULL_SCALE_PEAK: f64 = 2.18 * std::f64::consts::SQRT_2;

// ---- set-up ------------------------------------------------------------------------

fn voiced(p: BoardParams, link: VoiceLinkParams) -> Option<Machine> {
    let mut b = Machine::from_private(p).expect("firmware parses")?;
    b.connect_voices(link);
    Some(b)
}

/// The first factory program (bank 1, program 1) as a program dump message.
fn first_program() -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(bluebox_board::files::PROGRAMS_SYX)?;
    let end = syx.iter().position(|&x| x == 0xF7)?;
    Some(syx[..=end].to_vec())
}

/// Program parameters 0–127 of a program dump.
fn program_params(dump: &[u8]) -> Vec<u8> {
    bluebox_os::unpack_8to7(&dump[7..dump.len() - 1])
}

/// Boots, stores program 1 over `SysEx` (which makes the PIC load it) and settles.
fn boot_program1(b: &mut Machine, prog: &[u8]) {
    b.run_until(Time::from_ms(1500.0));
    let end = b.midi_send(prog);
    b.run_until(end + Time::from_ms(400.0));
}

// ---- analysis ----------------------------------------------------------------------

/// The 8× DAC1 stream decimated to 48 kHz (every 8th sample of the codec's
/// interpolated output), per channel.
fn main_48k(frames: &[AudioFrame]) -> [Vec<f64>; 2] {
    let pick = |c: usize| frames.iter().step_by(8).map(|f| f.main[c]).collect();
    [pick(0), pick(1)]
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

/// Fundamental by the YIN difference function (threshold 0.15), with parabolic
/// refinement of the lag.
fn yin(x: &[f64], fs: f64, fmin: f64, fmax: f64) -> Option<f64> {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let x: Vec<f64> = x.iter().map(|v| v - mean).collect();
    let max_lag = (fs / fmin) as usize;
    let min_lag = (fs / fmax).max(2.0) as usize;
    let w = x.len().checked_sub(max_lag + 2)?;
    if w < max_lag {
        return None;
    }
    let mut d = vec![0.0; max_lag + 2];
    for (tau, dv) in d.iter_mut().enumerate().skip(1) {
        *dv = (0..w).map(|i| (x[i] - x[i + tau]).powi(2)).sum();
    }
    let mut cum = 0.0;
    let mut dn = vec![1.0; max_lag + 2];
    for tau in 1..d.len() {
        cum += d[tau];
        dn[tau] = if cum > 0.0 {
            d[tau] * tau as f64 / cum
        } else {
            1.0
        };
    }
    let mut best = None;
    for tau in min_lag..=max_lag {
        if dn[tau] < 0.15 {
            let mut t = tau;
            while t < max_lag && dn[t + 1] < dn[t] {
                t += 1;
            }
            best = Some(t);
            break;
        }
    }
    let t = best.unwrap_or_else(|| {
        (min_lag..=max_lag)
            .min_by(|&a, &b| dn[a].total_cmp(&dn[b]))
            .unwrap_or(min_lag)
    });
    let (a, b, c) = (dn[t - 1], dn[t], dn[t + 1]);
    let den = a - 2.0 * b + c;
    let shift = if den.abs() > 1e-12 {
        0.5 * (a - c) / den
    } else {
        0.0
    };
    Some(fs / (t as f64 + shift))
}

/// Frequency of the largest Hann-windowed DFT bin between `fmin` and `fmax` (Goertzel
/// scan at `step` Hz, refined parabolically), and its amplitude in volts.
fn spectrum_peak(x: &[f64], fs: f64, fmin: f64, fmax: f64, step: f64) -> (f64, f64) {
    let n = x.len();
    let win: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos())
        .collect();
    let mag = |f: f64| {
        let w = std::f64::consts::TAU * f / fs;
        let (c, s) = (w.cos(), w.sin());
        let (mut re, mut im) = (0.0, 0.0);
        // Rotating phasor, renormalised implicitly by the short length.
        let (mut pc, mut ps) = (1.0f64, 0.0f64);
        for (v, wv) in x.iter().zip(&win) {
            re += v * wv * pc;
            im -= v * wv * ps;
            let npc = pc * c - ps * s;
            ps = pc * s + ps * c;
            pc = npc;
        }
        2.0 * (re * re + im * im).sqrt() / (n as f64 * 0.5)
    };
    let steps = ((fmax - fmin) / step) as usize;
    let mags: Vec<f64> = (0..=steps).map(|k| mag(fmin + k as f64 * step)).collect();
    let k = (1..steps)
        .max_by(|&a, &b| mags[a].total_cmp(&mags[b]))
        .unwrap_or(0);
    let (a, b, c) = (mags[k - 1], mags[k], mags[k + 1]);
    let den = a - 2.0 * b + c;
    let shift = if den.abs() > 1e-15 {
        0.5 * (a - c) / den
    } else {
        0.0
    };
    (fmin + (k as f64 + shift) * step, b)
}

/// Rising edges of DSP timer `k` in `[from, to)`.
fn timer_rises(b: &Machine, k: u8, from: Time, to: Time) -> Vec<Time> {
    b.timer_edges()
        .iter()
        .filter(|e| e.timer == k && e.level && e.t >= from && e.t < to)
        .map(|e| e.t)
        .collect()
}

/// Median period of a list of rising edges, in seconds.
fn median_period(r: &[Time]) -> Option<f64> {
    let mut p: Vec<u64> = r.windows(2).map(|w| w[1].0 - w[0].0).collect();
    if p.is_empty() {
        return None;
    }
    p.sort_unstable();
    Some(Time(p[p.len() / 2]).as_secs())
}

/// Resets of a timing-capacitor capture (drops of more than 0.3 V per sample) and
/// the mean period between the first and the last, in seconds.
fn ct_period(ct: &[f64], fs: f64) -> (usize, Option<f64>) {
    // A discharge can span two samples: count only the first falling sample.
    let resets: Vec<usize> = ct
        .windows(3)
        .enumerate()
        .filter(|(_, w)| w[1] - w[2] > 0.3 && w[0] - w[1] <= 0.3)
        .map(|(i, _)| i)
        .collect();
    let p = (resets.len() > 1)
        .then(|| (resets[resets.len() - 1] - resets[0]) as f64 / (resets.len() - 1) as f64 / fs);
    (resets.len(), p)
}

/// Equal-tempered frequency of MIDI note `m` plus `cents` (A440).
fn midi_hz(m: f64, cents: f64) -> f64 {
    440.0 * 2f64.powf((m - 69.0) / 12.0 + cents / 1200.0)
}

fn cents(f: f64, reference: f64) -> f64 {
    1200.0 * (f / reference).log2()
}

/// Writes 48 kHz 24-bit stereo, scaled so that the codec's DAC full scale
/// (2.0 V rms differential) is 0 dBFS.
fn write_wav(name: &str, ch: &[Vec<f64>; 2]) {
    let Some(dir) = std::env::var_os("BLUEBOX_AUDIO_DIR").map(PathBuf::from) else {
        return;
    };
    std::fs::create_dir_all(&dir).expect("audio dir");
    let fs_peak = 2.0 * std::f64::consts::SQRT_2;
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
            #[allow(clippy::cast_possible_truncation)]
            let s = (c[i] / fs_peak * 8_388_607.0)
                .round()
                .clamp(-8_388_608.0, 8_388_607.0) as i32;
            out.extend_from_slice(&s.to_le_bytes()[..3]);
        }
    }
    let path = dir.join(name);
    std::fs::write(&path, out).expect("write wav");
    eprintln!("wrote {}", path.display());
}

// ---- tests -------------------------------------------------------------------------

/// TMR2 (the comparator's capture timer) as the DSP has it configured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Tmr2 {
    enabled: bool,
    cfg: u16,
    period: u32,
    width: u32,
}

fn tmr2(b: &Machine) -> Tmr2 {
    let t = &b.dsp().chip.io.periph.timers;
    let word = |lo: u16| u32::from(t.read(lo)) | (u32::from(t.read(lo + 1)) << 16);
    Tmr2 {
        enabled: t.enabled(2),
        cfg: t.read(0x211),
        period: word(0x214),
        width: word(0x216),
    }
}

/// Runs to `until` in 1 ms steps, recording every distinct TMR2 state.
fn run_watching_tmr2(b: &mut Machine, until: Time, seen: &mut BTreeMap<Tmr2, Time>) {
    while b.now() < until {
        let t = (b.now() + Time::from_ms(1.0)).min(until);
        b.run_until(t);
        seen.entry(tmr2(b)).or_insert(t);
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
#[allow(clippy::too_many_lines)]
fn program1_note_with_analog_voices() {
    let (Some(mut b), Some(prog)) = (
        voiced(BoardParams::default(), VoiceLinkParams::default()),
        first_program(),
    ) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    let params = program_params(&prog);
    eprintln!(
        "program 1: osc1 freq {} fine {} shape {} level {}; osc2 freq {} fine {} shape {} level {}",
        params[0], params[1], params[2], params[3], params[4], params[5], params[6], params[7]
    );
    let wall = Instant::now();
    let mut seen = BTreeMap::new();
    run_watching_tmr2(&mut b, Time::from_ms(1500.0), &mut seen);
    let end = b.midi_send(&prog);
    run_watching_tmr2(&mut b, end + Time::from_ms(400.0), &mut seen);
    let boot_edges = b.voices().map_or(0, |v| v.comparator_edges);
    let t_boot = b.now();
    let _ = b.take_audio();
    b.voices_mut().expect("connected").set_capture(true);
    b.voices_mut().expect("connected").set_ct_capture(true);
    b.voices_mut().expect("connected").set_stage_capture(true);
    let cv_before: Vec<u16> = last_codes(&b);
    let idle_from = t_boot - Time::from_ms(300.0);
    let idle_codes: Vec<usize> = (0..2)
        .flat_map(|side| (0..8u8).map(move |ch| (side, ch)))
        .map(|(side, ch)| {
            let mut c: Vec<u16> = b
                .cv()
                .samples()
                .iter()
                .filter(|s| s.t >= idle_from && s.side == side && s.ch == ch)
                .map(|s| s.code)
                .collect();
            c.sort_unstable();
            c.dedup();
            c.len()
        })
        .collect();
    let idle_periods: Vec<Option<f64>> = (0..2)
        .map(|k| median_period(&timer_rises(&b, k, idle_from, t_boot)))
        .collect();
    let rises_idle = [0, 1].map(|k| timer_rises(&b, k, Time::from_ms(1000.0), t_boot).len());

    // Note on for 1 s, then 0.5 s of release.
    let t_on = b.midi_send(&[0x90, 60, 100]);
    run_watching_tmr2(&mut b, t_on + Time::from_secs(1.0), &mut seen);
    let t_off_sent = b.now();
    let t_off = b.midi_send(&[0x80, 60, 0]);
    let held = b.take_audio();
    let capture = b.voices_mut().expect("connected").take_capture();
    let ct = b.voices_mut().expect("connected").take_ct();
    let stages = b.voices_mut().expect("connected").take_stages();
    b.voices_mut().expect("connected").set_stage_capture(false);
    run_watching_tmr2(&mut b, t_off + Time::from_ms(500.0), &mut seen);
    let release = b.take_audio();
    let emulated = b.now().as_secs();
    let secs = wall.elapsed().as_secs_f64();
    eprintln!(
        "{emulated:.2} s emulated in {secs:.1} s wall: real-time factor {:.3}",
        emulated / secs
    );

    // (a) Main outputs during the held note (skipping the first 100 ms of attack).
    let main = main_48k(&held);
    let skip = 4800.min(main[0].len());
    let fs = 48_000.0;
    for (c, name) in [(0, "left"), (1, "right")] {
        let x = &main[c][skip..];
        let f0 = yin(x, fs, 20.0, 2000.0);
        let (fp, ap) = spectrum_peak(x, fs, 20.0, 4000.0, 0.5);
        let r = rms(x);
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let ac: Vec<f64> = x.iter().map(|v| v - mean).collect();
        eprintln!(
            "DAC1 {name}: fundamental {:?} Hz, level {:.4} V rms ({:.1} dBFS; DC {mean:+.4} V, AC {:.4} V rms), spectrum peak {fp:.2} Hz at {ap:.4} V",
            f0.map(|f| (f * 100.0).round() / 100.0),
            r,
            20.0 * (r / 2.0).log10(),
            rms(&ac)
        );
    }
    // The voices themselves (ADC1 inputs, 384 kHz).
    let fs_a = b.voices().expect("connected").sample_rate();
    let skip_a = (0.1 * fs_a) as usize;
    let mut voice_f0 = [None; 2];
    for (c, name) in [(0, "left"), (1, "right")] {
        let x: Vec<f64> = capture[skip_a..].iter().step_by(8).map(|s| s[c]).collect();
        voice_f0[c] = yin(&x, fs_a / 8.0, 8.0, 2000.0);
        eprintln!(
            "ADC1 {name} (voice output): fundamental {:?} Hz, level {:.4} V rms, peak {:.3} V",
            voice_f0[c],
            rms(&x),
            x.iter().fold(0.0f64, |m, v| m.max(v.abs()))
        );
    }
    // Every stage of both voices (DC and AC separately).
    let mut adc1_level = [(0.0, 0.0); 2];
    for (c, name) in [(0, "left"), (1, "right")] {
        let p = &stages[c];
        eprintln!("{name} voice stages (held note, after 100 ms):");
        let show = |label: &str, x: &[f64], scale: f64, unit: &str| {
            let x = &x[skip_a.min(x.len())..];
            let n = x.len().max(1) as f64;
            let dc = x.iter().sum::<f64>() / n;
            let ac = (x.iter().map(|v| (v - dc).powi(2)).sum::<f64>() / n).sqrt();
            let (lo, hi) = x
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                    (a.min(v), b.max(v))
                });
            eprintln!(
                "  {label:<22} DC {:+9.3} AC {:8.3} rms  range {:+9.3} .. {:+9.3} {unit}",
                dc * scale,
                ac * scale,
                lo * scale,
                hi * scale
            );
        };
        show("mix (normalised)", &p.mix, 1.0, "");
        show("DAC2 filter out", &p.dac2, 1.0, "V");
        show("pin 15", &p.pin15, 1.0, "V");
        show("filter out (pin 23)", &p.vcf_out, 1.0, "V");
        show("gain-set input current", &p.vca_in, 1e6, "uA");
        show("VCA output current", &p.vca_out, 1e6, "uA");
        show("I/V output", &p.iv_out, 1.0, "V");
        show("ADC1 (differential)", &p.adc1, 1.0, "V");
        for (j, label) in ["balance CV", "frequency CV", "resonance CV", "gain CV"]
            .iter()
            .enumerate()
        {
            let x: Vec<f64> = p.cv.iter().map(|v| v[j]).collect();
            show(label, &x, 1.0, "V");
        }
        let x = &p.adc1[skip_a.min(p.adc1.len())..];
        adc1_level[c] = (rms(x), x.iter().fold(0.0f64, |m, v| m.max(v.abs())));
    }
    // DSP timer periods during the note.
    let from = t_on + Time::from_ms(100.0);
    for k in 0..2u8 {
        let r = timer_rises(&b, k, from, t_off_sent);
        let p = median_period(&r);
        let osc = (params[usize::from(4 * k)], params[usize::from(4 * k + 1)]);
        let want = midi_hz(f64::from(osc.0), f64::from(osc.1) - 50.0);
        eprintln!(
            "timer {k}: {} rises, median period {:?} s = {:?} Hz; program expects {want:.3} Hz \
             (osc freq {} fine {}); voice measured {:?} Hz",
            r.len(),
            p,
            p.map(|p| 1.0 / p),
            osc.0,
            osc.1,
            voice_f0[usize::from(k)]
        );
        let c = &ct[usize::from(k)];
        let (n, pc) = ct_period(&c[skip_a.min(c.len())..], fs_a);
        let lo = c.iter().fold(f64::INFINITY, |m, &v| m.min(v));
        let hi = c.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        eprintln!(
            "voice {k} timing capacitor: {n} resets, mean period {pc:?} s, range {lo:.3}..{hi:.3} V"
        );
        if let (Some(p), Some(pc)) = (p, pc) {
            eprintln!(
                "voice {k}: oscillator period / timer period = {:.6} ({:+.3} cents)",
                pc / p,
                cents(p, pc)
            );
        }
    }
    let cv_after = last_codes(&b);
    eprintln!(
        "pin voltages at the end: {:?}",
        (0..2)
            .map(|s| (0..8u8)
                .map(|ch| format!("{:+.3}", b.voices().expect("connected").pin_voltage(s, ch)))
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    eprintln!("CV codes before/after: {cv_before:04X?} / {cv_after:04X?}");
    eprintln!("timer rises in the idle second before the note: {rises_idle:?}");
    eprintln!(
        "300 ms before the note: distinct codes per channel {idle_codes:?}, timer periods {idle_periods:?} s"
    );
    let rel = main_48k(&release);
    eprintln!(
        "release: DAC1 rms {:.4} / {:.4} V",
        rms(&rel[0]),
        rms(&rel[1])
    );

    // (b) Comparator and TMR2.
    let v = b.voices().expect("connected");
    eprintln!(
        "comparator edges: {} by the end of boot, {} in total; analog samples {}",
        boot_edges,
        v.comparator_edges,
        v.samples()
    );
    drop(v);
    for (s, t) in &seen {
        eprintln!("TMR2 state {s:04X?} first seen at {:.1} ms", t.as_ms());
    }
    eprintln!("DSP IRQs first taken: {:?}", b.dsp().first_irq);

    let mut wav = main_48k(&held);
    wav[0].extend(&rel[0]);
    wav[1].extend(&rel[1]);
    write_wav("program1_note60.wav", &wav);

    assert!(rms(&main[0][skip..]) > 0.01, "the note sounds on the left");
    // Regression: DAC1 used to carry misaligned TDM slots (white noise at ~1.2 V rms)
    // because the SPORT0 service routine never saw its frame boundary. The main output
    // must be the voices, processed: periodic at one of the voices' fundamentals (the
    // lower oscillator sets the fundamental of the mix) and smooth from sample to sample.
    let main_f0 = yin(&main[0][skip..], fs, 20.0, 2000.0);
    let Some(fm) = main_f0 else {
        panic!("DAC1 left has no fundamental; voices {voice_f0:?}");
    };
    assert!(
        voice_f0
            .iter()
            .flatten()
            .any(|&fv| cents(fm, fv).abs() < 20.0),
        "DAC1 left at {fm:.2} Hz, voices at {voice_f0:?}"
    );
    let x = &main[0][skip..];
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let (num, den) = x.windows(2).fold((0.0, 0.0), |(n, d), w| {
        (n + (w[0] - mean) * (w[1] - mean), d + (w[0] - mean).powi(2))
    });
    assert!(
        num / den > 0.9,
        "DAC1 is smooth, not noise (lag-1 {:.3})",
        num / den
    );
    assert!(
        voice_f0.iter().all(Option::is_some),
        "both voices oscillate"
    );

    // Regression: with unity current gain in the VCA the right voice drove ADC1 to
    // ±5.4 V (3.2 V rms) against the codec's ±3.08 V. Both voices must stay inside the
    // codec's range, as the real instrument's ADC1 clip LED says they do.
    for (c, (r, pk)) in adc1_level.iter().enumerate() {
        assert!(
            *pk < ADC_FULL_SCALE_PEAK && *r < 2.18,
            "voice {c} overloads ADC1: {r:.3} V rms, {pk:.3} V peak"
        );
    }
    // The voices may differ only as much as the firmware's CVs make them differ. The
    // gain CVs are equal, so the oscillator levels differ by the balance CVs alone
    // (osc 1 level 39 → −0.99 V, osc 2 level 99 → +2.0 V): the chip's balance law
    // (80 dB at ±2 V, exponential between) puts converter A ≈ 40 dB lower on the left.
    // The left voice also carries the DSP's DAC2 signal, which does not depend on the
    // balance, so the measured gap may be smaller but not larger than that, plus 3 dB
    // for the filter (different cutoff CVs) and tolerances. With equal balance CVs the
    // bound is the 10 dB of the specification.
    let v = b.voices().expect("connected");
    let share = |s| {
        let x = v.pin_voltage(s, 3) * 10_000f64.ln() / 2.0;
        1.0 / (1.0 + (-x).exp())
    };
    let cv_gap = (20.0 * (share(1) / share(0)).log10()).abs().max(10.0);
    let gap = (20.0 * (adc1_level[1].0 / adc1_level[0].0).log10()).abs();
    eprintln!("ADC1 level gap {gap:.1} dB; the balance CVs allow {cv_gap:.1} dB");
    assert!(
        gap < cv_gap + 3.0,
        "ADC1 gap {gap:.1} dB, CVs allow {cv_gap:.1} dB"
    );
}

fn last_codes(b: &Machine) -> Vec<u16> {
    (0..2)
        .flat_map(|side| (0..8u8).map(move |ch| (side, ch)))
        .map(|(side, ch)| {
            b.cv()
                .samples()
                .iter()
                .rev()
                .find(|s| s.side == side && s.ch == ch)
                .map_or(0, |s| s.code)
        })
        .collect()
}

/// Program 1 with the key on. Its Key Off/Transpose (parameter 55) is 0, "key off": the
/// PIC then sends zero key pitch and the oscillators ignore the note (it is a sequencer
/// program). This sets it to 1 (key on, three octaves down, as most factory programs
/// have it) and turns glide (64) and slop (69) off so the pitch settles at once.
fn keyed_program1(prog: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut p = program_params(prog);
    assert_eq!(p[55], 0, "program 1 is a key-off program");
    p[55] = 1;
    p[64] = 0;
    p[69] = 0;
    (dump_with(prog, &p), p)
}

/// Oscillator `osc`'s frequency by the firmware's pitch law for a key-on program (DSP
/// semitone index = freq + note + p55 − 37 with the master transpose at its centre; the
/// index is a MIDI note number; fine tune adds `min(fine × 256 / 100, 255) − 128` in
/// 1/256 semitone).
fn firmware_hz(p: &[u8], osc: usize, note: u8) -> f64 {
    let m = i32::from(p[4 * osc]) + i32::from(note) + i32::from(p[55]) - 37;
    let fine = (i32::from(p[4 * osc + 1]) * 256 / 100).min(255) - 128;
    midi_hz(f64::from(m), f64::from(fine) * 100.0 / 256.0)
}

#[test]
#[ignore = "about 2 minutes of wall time: run with --release -- --ignored"]
fn chromatic_run_c2_to_c6() {
    let (Some(mut b), Some(prog)) = (
        voiced(BoardParams::default(), VoiceLinkParams::default()),
        first_program(),
    ) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    let (prog, params) = keyed_program1(&prog);
    boot_program1(&mut b, &prog);
    let _ = b.take_audio();
    b.voices_mut().expect("connected").set_ct_capture(true);
    let (on, gap) = (Time::from_ms(300.0), Time::from_ms(20.0));
    let mut wav: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    let fs_a = b.voices().expect("connected").sample_rate();
    let mut report = Vec::new();
    for note in 36u8..=84 {
        let t_on = b.midi_send(&[0x90, note, 100]);
        b.run_until(t_on + on);
        let audio = b.take_audio();
        let [ct, _] = b.voices_mut().expect("connected").take_ct();
        let t_off = b.midi_send(&[0x80, note, 0]);
        b.run_until(t_off + gap);
        let tail = b.take_audio();
        let _ = b.voices_mut().expect("connected").take_ct();
        // Measure over the last 250 ms of the note.
        let keep = (0.25 * fs_a) as usize;
        let want = firmware_hz(&params, 0, note);
        let fv = ct_period(&ct[ct.len().saturating_sub(keep)..], fs_a)
            .1
            .map(|p| 1.0 / p);
        let r = timer_rises(&b, 0, t_on + Time::from_ms(80.0), t_off);
        let ft = median_period(&r).map(|p| 1.0 / p);
        let main = main_48k(&audio);
        let n = main[0].len();
        let fm = yin(
            &main[0][n.saturating_sub(10_560)..],
            48_000.0,
            (want * 0.7).max(8.0),
            want * 1.4,
        );
        report.push((note, want, ft, fv, fm));
        for (w, (a, t)) in wav.iter_mut().zip(main.iter().zip(main_48k(&tail))) {
            w.extend(a);
            w.extend(t);
        }
    }
    eprintln!("note  expected Hz   timer cents   osc (CT) cents   DAC1 cents");
    let mut worst: f64 = 0.0;
    for (note, want, ft, fv, fm) in &report {
        let c =
            |f: &Option<f64>| f.map_or("      -".into(), |f| format!("{:+7.2}", cents(f, *want)));
        eprintln!(
            "{note:4}  {want:11.3}   {}       {}       {}",
            c(ft),
            c(fv),
            c(fm)
        );
        if let Some(f) = fv {
            worst = worst.max(cents(*f, *want).abs());
        }
    }
    eprintln!("worst voice error {worst:.2} cents");
    write_wav("program1_chromatic_c2_c6.wav", &wav);
    for (note, want, ft, ..) in &report {
        let ft = ft.unwrap_or_else(|| panic!("note {note}: timer 0 does not run"));
        assert!(
            cents(ft, *want).abs() < 1.0,
            "note {note}: timer 0 at {ft:.3} Hz, the firmware's pitch law gives {want:.3} Hz"
        );
    }
    assert!(report.iter().filter(|r| r.3.is_some()).count() > 40);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn analog_results_do_not_depend_on_the_scheduler_quantum() {
    let run = |quantum_us: f64, block: usize| {
        let p = BoardParams {
            quantum: Time::from_us(quantum_us),
            ..BoardParams::default()
        };
        let mut b = voiced(
            p,
            VoiceLinkParams {
                block,
                ..VoiceLinkParams::default()
            },
        )?;
        b.run_until(Time::from_ms(1300.0));
        let audio: Vec<[f64; 2]> = b.take_audio().iter().map(|f| f.main).collect();
        let v = b.voices().expect("connected");
        let pins: Vec<f64> = (0..2)
            .flat_map(|s| (0..8u8).map(move |ch| (s, ch)))
            .map(|(s, ch)| v.pin_voltage(s, ch))
            .collect();
        let (edges, samples) = (v.comparator_edges, v.samples());
        drop(v);
        Some((audio, edges, samples, pins, b.timer_edges().to_vec()))
    };
    let Some(a) = run(20.0, 64) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    let b = run(137.0, 1).expect("firmware");
    eprintln!(
        "{} audio samples, {} comparator edges, {} analog samples, {} timer edges",
        a.0.len(),
        a.1,
        a.2,
        a.4.len()
    );
    assert!(a.2 > 400_000, "the voices ran");
    assert!(a == b, "the quantum and block size changed the result");
}

/// The program dump `prog` with its parameters replaced by `p`.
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

/// Factory program `k` (0-based, bank 1 first) as a program dump message.
fn factory_program(k: usize) -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(bluebox_board::files::PROGRAMS_SYX)?;
    syx.split_inclusive(|&x| x == 0xF7)
        .nth(k)
        .map(<[u8]>::to_vec)
}

/// Level survey: factory programs (bank 1 programs 1–8, or the 1-based list in
/// `BLUEBOX_PROGRAMS`), note 60 held for 1 s, as stored or with the key on
/// (`BLUEBOX_KEYED=1`: parameter 55 = 1, glide and slop off). Prints each voice's ADC1
/// input level and peak and the main output level, and fails if a voice overloads the
/// codec's ADC1.
#[test]
#[ignore = "about 4 minutes of wall time: run with --release -- --ignored"]
fn factory_program_levels() {
    let list: Vec<usize> = std::env::var("BLUEBOX_PROGRAMS").map_or_else(
        |_| (0..8).collect(),
        |s| {
            s.split(',')
                .map(|x| x.trim().parse::<usize>().expect("program number") - 1)
                .collect()
        },
    );
    let keyed = std::env::var("BLUEBOX_KEYED").is_ok_and(|v| v == "1");
    let mut clipped = Vec::new();
    for k in list {
        let (Some(mut b), Some(stored)) = (
            voiced(BoardParams::default(), VoiceLinkParams::default()),
            factory_program(k),
        ) else {
            eprintln!("firmware not available; skipped");
            return;
        };
        let mut p = program_params(&stored);
        if keyed {
            p[55] = 1;
            p[64] = 0;
            p[69] = 0;
        }
        let prog = dump_with(&stored, &p);
        boot_program1(&mut b, &prog);
        let _ = b.take_audio();
        b.voices_mut().expect("connected").set_capture(true);
        let t_on = b.midi_send(&[0x90, 60, 100]);
        b.run_until(t_on + Time::from_secs(1.0));
        let held = b.take_audio();
        let capture = b.voices_mut().expect("connected").take_capture();
        let skip = (0.1 * b.voices().expect("connected").sample_rate()) as usize;
        let main = main_48k(&held);
        let mut line = format!(
            "program {:3}{}: osc levels {:3}/{:3}",
            k + 1,
            if keyed { " keyed" } else { "" },
            p[3],
            p[7]
        );
        for c in 0..2 {
            let x: Vec<f64> = capture[skip..].iter().map(|s| s[c]).collect();
            let pk = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let d = &main[c][4800.min(main[c].len())..];
            let clip = pk >= ADC_FULL_SCALE_PEAK;
            if clip {
                clipped.push((k + 1, c));
            }
            let _ = write!(
                line,
                " | {} ADC1 {:.3} V rms, {:.3} V pk ({:+.1} dBFS){} DAC1 {:.3} V rms",
                ["L", "R"][c],
                rms(&x),
                pk,
                20.0 * (pk / ADC_FULL_SCALE_PEAK).log10(),
                if clip { " CLIP" } else { "" },
                rms(d),
            );
        }
        let v = b.voices().expect("connected");
        let pins = |s| {
            (0..8u8)
                .map(|ch| format!("{:+.2}", v.pin_voltage(s, ch)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        eprintln!("{line}\n    pins L [{}] R [{}]", pins(0), pins(1));
    }
    assert!(
        clipped.is_empty(),
        "ADC1 overload (program, voice): {clipped:?}"
    );
}
