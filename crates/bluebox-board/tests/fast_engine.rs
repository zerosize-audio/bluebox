//! The transaction-level engine ([`Engine::Fast`], the default) against the cycle-exact
//! reference engine ([`Engine::Exact`], the test oracle), and the fast engine's
//! determinism. Release-mode tests; they need the private firmware and factory programs
//! and skip without them.
//!
//! The fast engine exchanges whole codec frames and whole SPI bytes and charges each DSP
//! instruction an approximate cost (see `adsp219x::core::Core::run_fast`), so the DSP's
//! background tasks can drift by an instruction or two against the audio frames. That
//! shows as rare ±1–2 step differences in slowly computed control values (and, through
//! them, tiny differences in the DSP's outputs); the message timing is identical. The
//! bounds below are those observed on the reference phrases with margin (see the
//! `compare` example for the full report).
//!
//! The fast engine stops the DSP only where an interrupt it can take may be requested:
//! with this firmware, at the SPORT0 transmit words (the receive interrupt is masked),
//! at the rare timer interrupts and where a run returns to the board.

#![allow(clippy::cast_precision_loss)]

use bluebox_board::analog::{AnalogInputs, AnalogSource, VBIAS};
use bluebox_board::cv::CvSample;
use bluebox_board::dsp_side::FastStats;
use bluebox_board::{
    AudioFrame, BoardParams, Engine, Machine, SpiRecord, Time, TimerEdge, VoiceLinkParams, files,
};

/// Two test tones on the voice returns (ADC1), the same for both engines.
#[derive(Debug, Clone, Copy)]
struct TestTones;

impl AnalogSource for TestTones {
    fn sample(&mut self, t: Time) -> AnalogInputs {
        let s = t.as_secs();
        let tone = |f: f64, a: f64| a.mul_add((std::f64::consts::TAU * f * s).sin(), VBIAS);
        AnalogInputs {
            voice_iv: [tone(220.0, 0.4), tone(331.0, 0.25)],
            ext_in: [0.0; 2],
        }
    }
}

struct Run {
    audio: Vec<AudioFrame>,
    spi: Vec<SpiRecord>,
    cv: Vec<CvSample>,
    timers: Vec<TimerEdge>,
    note_on: Time,
    stops: Option<FastStats>,
    emulated: f64,
}

/// Factory program 1-81 (file index 80).
fn program() -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(files::PROGRAMS_SYX)?;
    syx.split_inclusive(|&x| x == 0xF7)
        .nth(80)
        .map(<[u8]>::to_vec)
}

/// Boots, loads the program, plays one note and its release.
fn play(engine: Engine, dump: &[u8], voices: bool) -> Option<Run> {
    let mut b = Machine::from_private(BoardParams {
        engine,
        ..BoardParams::default()
    })
    .expect("firmware parses")?;
    if voices {
        b.connect_voices(VoiceLinkParams::default());
    } else {
        b.set_analog_source(Box::new(TestTones));
    }
    b.run_until(Time::from_ms(1500.0));
    let end = b.midi_send(dump);
    b.run_until(end + Time::from_ms(300.0));
    // While the program is stored, the DSP copies data out of the flash between
    // frames; how far each pass gets depends on instruction timing, which can change
    // DAC2 a little while it lasts. The comparison starts after it.
    let _ = b.take_audio();
    let note_on = b.midi_send(&[0x90, 45, 100]);
    b.run_for(Time::from_ms(400.0));
    b.midi_send(&[0x80, 45, 0]);
    b.run_for(Time::from_ms(300.0));
    let audio = b.take_audio();
    Some(Run {
        audio,
        spi: b.spi_log().to_vec(),
        cv: b.cv().samples().to_vec(),
        timers: b.timer_edges().to_vec(),
        note_on,
        stops: b.dsp().fast_stats(),
        emulated: b.now().as_secs(),
    })
}

/// First CV sample at or after `t` that changes its channel's code.
fn first_new_cv(cv: &[CvSample], t: Time) -> Option<Time> {
    let mut last = std::collections::HashMap::new();
    cv.iter()
        .find(|s| {
            let prev = last.insert((s.side, s.ch), s.code);
            s.t >= t && prev.is_some_and(|p| p != s.code)
        })
        .map(|s| s.t)
}

fn rises(edges: &[TimerEdge], k: u8) -> Vec<Time> {
    edges
        .iter()
        .filter(|e| e.timer == k && e.level)
        .map(|e| e.t)
        .collect()
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "about 15 seconds of wall time in release: run with --release"
)]
fn fast_engine_matches_the_exact_engine() {
    let Some(dump) = program() else {
        eprintln!("factory programs not available; skipped");
        return;
    };
    let (exact, fast) = std::thread::scope(|s| {
        let e = s.spawn(|| play(Engine::Exact, &dump, false));
        (
            e.join().expect("exact run"),
            play(Engine::Fast, &dump, false),
        )
    });
    let (Some(exact), Some(fast)) = (exact, fast) else {
        eprintln!("firmware not available; skipped");
        return;
    };

    // The audio path (DAC1 and the DAC2 feed to the voices): the same sample times, and
    // the outputs null to far below the signal (they are mostly sample-identical).
    assert_eq!(exact.audio.len(), fast.audio.len());
    assert!(exact.audio.iter().zip(&fast.audio).all(|(a, b)| a.t == b.t));
    for (name, f) in [
        (
            "DAC1",
            (|a: &AudioFrame| a.main) as fn(&AudioFrame) -> [f64; 2],
        ),
        ("DAC2", |a: &AudioFrame| a.to_filter),
    ] {
        for c in 0..2 {
            let (sig, err) =
                exact
                    .audio
                    .iter()
                    .zip(&fast.audio)
                    .fold((0.0, 0.0), |(s, e), (a, b)| {
                        let (x, y) = (f(a)[c], f(b)[c]);
                        (x.mul_add(x, s), (x - y).mul_add(x - y, e))
                    });
            let null = 10.0 * (err / sig).log10();
            eprintln!("{name} {c}: null {null:.1} dB");
            assert!(
                null < -90.0,
                "{name} channel {c} nulls to only {null:.1} dB"
            );
        }
    }

    // The SPI byte stream: the same transfers at the same times to the same devices,
    // with the same bytes but for rare small differences in slowly computed control
    // values (bytes the DSP returns, and the PIC's copies of them to the CV DAC).
    assert_eq!(exact.spi.len(), fast.spi.len());
    let mut differ = 0;
    for (a, b) in exact.spi.iter().zip(&fast.spi) {
        assert_eq!((a.t, a.device), (b.t, b.device));
        if (a.mosi, a.miso) != (b.mosi, b.miso) {
            differ += 1;
        }
    }
    eprintln!("SPI: {differ} of {} bytes differ", exact.spi.len());
    assert!(
        differ * 50_000 < exact.spi.len(),
        "{differ} SPI bytes differ"
    );

    // The CV sequence: the same channels in the same order with codes within a few
    // steps.
    assert_eq!(exact.cv.len(), fast.cv.len());
    let mut cv_differ = 0;
    for (a, b) in exact.cv.iter().zip(&fast.cv) {
        assert_eq!((a.side, a.ch), (b.side, b.ch));
        if a.code != b.code {
            cv_differ += 1;
            assert!(
                a.code.abs_diff(b.code) <= 16,
                "CV {}/{} at {:.3} ms: exact {}, fast {}",
                a.side,
                a.ch,
                a.t.as_ms(),
                a.code,
                b.code
            );
        }
    }
    eprintln!("CV: {cv_differ} of {} samples differ", exact.cv.len());
    assert!(
        cv_differ * 10_000 < exact.cv.len(),
        "{cv_differ} CV samples differ"
    );

    // MIDI note-on → first new CV.
    let latency = |r: &Run| first_new_cv(&r.cv, r.note_on).map(|t| (t - r.note_on).as_secs());
    let (le, lf) = (latency(&exact), latency(&fast));
    eprintln!("note-on latency: exact {le:?} s, fast {lf:?} s");
    let (Some(le), Some(lf)) = (le, lf) else {
        panic!("no CV after the note-on");
    };
    assert!((le - lf).abs() < 5e-6, "latency {le} vs {lf}");

    // Oscillator-reset timer periods.
    for k in 0..2 {
        let (re, rf) = (rises(&exact.timers, k), rises(&fast.timers, k));
        assert_eq!(re.len(), rf.len(), "timer {k} edges");
        let worst = re
            .windows(2)
            .zip(rf.windows(2))
            .map(|(a, b)| ((a[1] - a[0]).as_secs() - (b[1] - b[0]).as_secs()).abs())
            .fold(0.0, f64::max);
        eprintln!("timer {k}: periods differ by at most {:.1} ns", worst * 1e9);
        assert!(worst < 1e-6, "timer {k} period differs by {worst} s");
    }

    check_stops(&fast, exact.spi.len());
}

/// Where the fast engine stopped the DSP in `fast` (a run with `spi_bytes` SPI bytes).
fn check_stops(fast: &Run, spi_bytes: usize) {
    // Where the fast engine stopped the DSP: no received words (their interrupt is
    // masked), no slave-select or comparator edges, hardly any timer edges; the
    // transmit words (48 kHz × 8 channels at most) and the returns to the board (one
    // per SPI byte at most) make nearly all of them.
    let st = fast.stops.expect("fast engine statistics");
    eprintln!("fast engine: {st:?}");
    assert_eq!((st.sport_rx, st.select, st.comparator), (0, 0, 0));
    assert!(st.timer < 1000, "{} timer stops", st.timer);
    assert!(
        (st.sport_tx as f64) < 48_000.0 * 8.0 * fast.emulated,
        "{} transmit stops",
        st.sport_tx
    );
    assert!(st.runs <= spi_bytes as u64 + 100_000, "{} runs", st.runs);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "about 10 seconds of wall time in release: run with --release"
)]
fn fast_engine_is_deterministic() {
    let Some(dump) = program() else {
        eprintln!("factory programs not available; skipped");
        return;
    };
    let runs: Vec<Option<Run>> = std::thread::scope(|s| {
        let h: Vec<_> = (0..2)
            .map(|_| s.spawn(|| play(Engine::Fast, &dump, true)))
            .collect();
        h.into_iter().map(|h| h.join().expect("run")).collect()
    });
    let [Some(a), Some(b)] = <[Option<Run>; 2]>::try_from(runs).ok().expect("two runs") else {
        eprintln!("firmware not available; skipped");
        return;
    };
    assert_eq!(a.audio.len(), b.audio.len());
    let same = a.audio.iter().zip(&b.audio).all(|(x, y)| {
        x.main.map(f64::to_bits) == y.main.map(f64::to_bits)
            && x.to_filter.map(f64::to_bits) == y.to_filter.map(f64::to_bits)
    });
    assert!(same, "two runs with the analog voices differ");
    assert_eq!(a.spi, b.spi);
    assert_eq!(a.cv, b.cv);
    assert_eq!(a.timers, b.timers);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "about 10 seconds of wall time in release: run with --release"
)]
fn hq_dsp_fx_has_no_fallback_glitches() {
    let Some(progs_raw) = bluebox_os::locate::read_private(files::PROGRAMS_SYX) else {
        eprintln!("factory programs not available; skipped");
        return;
    };
    let dumps: Vec<&[u8]> = progs_raw.split_inclusive(|&x| x == 0xF7).collect();
    let d4 = |v: &[f64]| -> f64 {
        let mut s = 0.0;
        for w in v.windows(5) {
            let x = w[4] - 4.0 * w[3] + 6.0 * w[2] - 4.0 * w[1] + w[0];
            s += x * x;
        }
        (s / v.len().max(1) as f64).sqrt() / 16.0
    };
    let peak_d2 = |v: &[f64]| -> f64 {
        v.windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .fold(0.0, f64::max)
    };

    // Presets 1-06 (3-tap stereo delay + dist=1), 1-10 (stereo delay, previously 71x d4
    // explosion with -0.87 single-sample spikes on fallback frames), and 1-13 (dist=3 +
    // 3-tap delay), covering both MathOsc and Stock Osc 3/4 paths.
    for (idx, math_osc) in [(5usize, true), (9, true), (9, false), (12, true)] {
        let dump = dumps[idx];
        let mut pair = Vec::with_capacity(2);
        for hq in [false, true] {
            let mut bp = BoardParams {
                engine: Engine::Fast,
                hq_dsp_fx: hq,
                dac1_passthrough: true,
                log_limit: 0,
                ..BoardParams::default()
            };
            bp.extensions.math_osc = math_osc;
            bp.codec.oversampling = ad1836::Oversampling::X2;
            bp.dsp.lean_jit = true;
            let Some(mut m) = Machine::from_private(bp).expect("firmware parses") else {
                eprintln!("firmware not available; skipped");
                return;
            };
            if let Some(mo) = &m.codec().math_osc {
                mo.lock().expect("math osc").fast = true;
            }
            let mut link = VoiceLinkParams::default();
            link.analog.precision = bluebox_analog::precision::Precision::Fast;
            m.connect_voices(link);
            m.run_until(Time::from_ms(1200.0));
            let mut edit = vec![0xF0, 0x01, 0x20, 0x01, 0x03];
            edit.extend_from_slice(&dump[7..]);
            let end = m.midi_send(&edit);
            m.run_until(end + Time::from_ms(100.0));
            let _ = m.take_audio();
            let t0 = m.now();
            m.midi_send(&[0x90, 48, 100]);
            m.run_until(t0 + Time::from_ms(300.0));
            let audio: Vec<f64> = m.take_audio().iter().map(|f| f.main[0]).collect();
            pair.push(audio);
        }
        let d4_stock = d4(&pair[0]);
        let d4_hq = d4(&pair[1]);
        let pk_stock = peak_d2(&pair[0]);
        let pk_hq = peak_d2(&pair[1]);
        assert!(
            d4_hq <= d4_stock * 1.4 + 1e-4,
            "1-{:02} (math_osc={math_osc}) HQ d4 spike: stock={d4_stock:.5} vs hq={d4_hq:.5}",
            idx + 1,
        );
        assert!(
            pk_hq <= pk_stock * 2.0 + 0.05,
            "1-{:02} (math_osc={math_osc}) HQ peak_d2 impulse spike: stock={pk_stock:.4} vs hq={pk_hq:.4}",
            idx + 1,
        );
    }
}
