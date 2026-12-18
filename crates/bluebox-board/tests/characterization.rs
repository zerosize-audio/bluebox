//! Characterization of whole-board runs of the real firmware: a fixed phrase (factory
//! program, one note and its release) is reduced to digests of everything observable
//! (audio, SPI traffic, CV samples, timer edges, MIDI out, panel), and the digests are
//! pinned. A change anywhere in the board, the chips or the analog models that alters
//! the output fails here; if the change is intended, update the constants (the test
//! prints the new ones).
//!
//! They need the private firmware and factory programs (`$BLUEBOX_OS_DIR`) and skip
//! without them. Release only; the exact engine and the analog voices take a few
//! seconds each and are ignored by default:
//!
//! ```text
//! cargo test --release -p bluebox-board --test characterization -- --include-ignored
//! ```

use bluebox_analog::vca_gate::VcaGate;
use bluebox_board::{BoardParams, Engine, Machine, Time, VoiceLinkParams, files};

/// FNV-1a over a byte stream.
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xCBF2_9CE4_8422_2325)
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0100_0000_01B3);
        }
    }

    fn u64(&mut self, x: u64) {
        self.bytes(&x.to_le_bytes());
    }

    fn f64(&mut self, x: f64) {
        self.u64(x.to_bits());
    }
}

/// Digests of one run.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Digest {
    audio_frames: usize,
    audio: u64,
    spi_bytes: usize,
    spi: u64,
    cv: u64,
    timers: u64,
    midi_out: u64,
    panel: String,
}

/// Factory program 1-81 (file index 80), as in the engine comparison.
fn program() -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(files::PROGRAMS_SYX)?;
    syx.split_inclusive(|&x| x == 0xF7)
        .nth(80)
        .map(<[u8]>::to_vec)
}

#[derive(Clone, Copy)]
struct Setup {
    engine: Engine,
    quantum: Time,
    voices: Option<VcaGate>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            engine: Engine::Fast,
            quantum: BoardParams::default().quantum,
            voices: None,
        }
    }
}

/// Boots, loads the program, plays note 57 for 250 ms and releases it; digests
/// everything from the note on.
fn play(s: Setup) -> Option<(Digest, Machine)> {
    let dump = program()?;
    let mut b = Machine::from_private(BoardParams {
        engine: s.engine,
        quantum: s.quantum,
        ..BoardParams::default()
    })
    .expect("firmware parses")?;
    if let Some(gate) = s.voices {
        b.connect_voices(VoiceLinkParams::default());
        b.set_vca_gate(gate);
    }
    b.run_until(Time::from_ms(1200.0));
    let end = b.midi_send(&dump);
    b.run_until(end + Time::from_ms(300.0));
    let _ = b.take_audio();
    let _ = b.take_cv_events();
    let spi_from = b.spi_log().len();
    let cv_from = b.cv().samples().len();
    let timers_from = b.timer_edges().len();
    let t_on = b.midi_send(&[0x90, 57, 100]);
    b.run_until(t_on + Time::from_ms(250.0));
    b.midi_send(&[0x80, 57, 0]);
    b.run_for(Time::from_ms(150.0));

    let audio = b.take_audio();
    let mut h = Fnv::new();
    for a in &audio {
        h.u64(a.t.ticks());
        for v in a.main.iter().chain(&a.to_filter) {
            h.f64(*v);
        }
    }
    let spi = &b.spi_log()[spi_from..];
    let mut hs = Fnv::new();
    for r in spi {
        hs.u64(r.t.ticks());
        hs.bytes(&[r.mosi, r.miso]);
        hs.bytes(format!("{:?}", r.device).as_bytes());
    }
    let mut hc = Fnv::new();
    for c in &b.cv().samples()[cv_from..] {
        hc.bytes(format!("{c:?}").as_bytes());
    }
    let mut ht = Fnv::new();
    for e in &b.timer_edges()[timers_from..] {
        ht.bytes(format!("{e:?}").as_bytes());
    }
    let mut hm = Fnv::new();
    for m in b.midi_out() {
        hm.bytes(format!("{m:?}").as_bytes());
    }
    let d = Digest {
        audio_frames: audio.len(),
        audio: h.0,
        spi_bytes: spi.len(),
        spi: hs.0,
        cv: hc.0,
        timers: ht.0,
        midi_out: hm.0,
        panel: b.panel().to_string(),
    };
    Some((d, b))
}

fn check(name: &str, got: &Digest, want: &Digest) {
    if got != want {
        eprintln!("{name}: new digest\n{got:#x?}");
    }
    assert_eq!(got, want, "{name}");
}

/// The panel after the phrase: program 81 shown.
const PANEL: &str = "[ 81] rows ........ cols **...... main 1 main2 0 seq 0 start/stop 1 clip 0";
/// The digest of an empty stream (nothing at the MIDI out jack).
const NO_MIDI_OUT: u64 = 0xCBF2_9CE4_8422_2325;

/// Main-output energy of the audio taken from the note on.
fn energy(b: &Machine) -> [f64; 2] {
    b.codec().main_energy
}

/// The fast engine's audio digest. The analog voices' samples differ in the last bits
/// between platforms (aarch64 runs NEON paths with their own operation order, and each
/// platform's libm rounds some functions differently), so it is kept per platform; the
/// digital digests (SPI, timers, MIDI, panel) are the same everywhere, and CV on all but
/// Windows.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
const FAST_ENGINE_AUDIO: Option<u64> = Some(0xe104_fe3d_1eee_ed65);
/// As above, x86-64 Linux.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const FAST_ENGINE_AUDIO: Option<u64> = Some(0xa45d_3d10_e9e5_52f7);
/// As above, x86-64 Windows.
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
const FAST_ENGINE_AUDIO: Option<u64> = Some(0x9dba_a9fb_9a61_4b3a);
/// As above: none recorded for this platform yet; the test prints it.
#[cfg(not(any(
    all(target_arch = "aarch64", target_os = "macos"),
    all(target_arch = "x86_64", target_os = "linux"),
    all(target_arch = "x86_64", target_os = "windows")
)))]
const FAST_ENGINE_AUDIO: Option<u64> = None;
/// The CV digest goes through the C runtime's maths functions, which differ on Windows.
#[cfg(target_os = "windows")]
const FAST_ENGINE_CV: u64 = 0x66a1_78d9_344b_74cb;
#[cfg(not(target_os = "windows"))]
const FAST_ENGINE_CV: u64 = 0x17d4_abd1_dd49_d52f;

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn fast_engine_phrase_is_pinned() {
    let Some((d, b)) = play(Setup::default()) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    assert!(energy(&b).iter().all(|&e| e > 0.0), "the note sounds");
    let audio = FAST_ENGINE_AUDIO.unwrap_or_else(|| {
        eprintln!(
            "fast engine: no audio digest for this platform; this run gives {:#x}",
            d.audio
        );
        d.audio
    });
    check(
        "fast engine",
        &d,
        &Digest {
            audio_frames: 0x25970,
            audio,
            spi_bytes: 0x19c26,
            spi: 0xf38d_a782_dd6d_a28b,
            cv: FAST_ENGINE_CV,
            timers: 0x0c14_9872_d772_8143,
            midi_out: NO_MIDI_OUT,
            panel: PANEL.into(),
        },
    );
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn fast_engine_does_not_depend_on_the_quantum() {
    let runs = std::thread::scope(|s| {
        let a = s.spawn(|| {
            play(Setup {
                quantum: Time::from_us(137.0),
                ..Setup::default()
            })
        });
        let b = play(Setup {
            quantum: Time::from_ms(2.0),
            ..Setup::default()
        });
        (a.join().expect("first run"), b)
    });
    let (Some((a, _)), Some((b, _))) = runs else {
        eprintln!("firmware not available; skipped");
        return;
    };
    assert_eq!(a, b);
}

#[test]
#[ignore = "a few seconds of wall time: run with --release -- --ignored"]
fn exact_engine_phrase_is_pinned() {
    let Some((d, _)) = play(Setup {
        engine: Engine::Exact,
        ..Setup::default()
    }) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    check(
        "exact engine",
        &d,
        &Digest {
            audio_frames: 0x25970,
            audio: 0xe104_fe3d_1eee_ed65,
            spi_bytes: 0x19c26,
            spi: 0xcbca_5d2a_67a1_6ba3,
            cv: 0x668b_645e_dddc_4439,
            timers: 0xc157_8c94_625a_65f3,
            midi_out: NO_MIDI_OUT,
            panel: PANEL.into(),
        },
    );
}

#[test]
#[ignore = "a few seconds of wall time: run with --release -- --ignored"]
fn analog_voices_phrase_is_pinned() {
    let Some((d, mut b)) = play(Setup {
        voices: Some(VcaGate::default()),
        ..Setup::default()
    }) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    assert!(b.voices().is_some());
    assert!(b.codec().xgate.is_none());
    check(
        "analog voices",
        &d,
        &Digest {
            audio_frames: 0x25970,
            audio: 0xb150_f965_a91b_1a08,
            spi_bytes: 0x19c26,
            spi: 0xd2a8_72c5_467f_41df,
            cv: 0x6128_f0b0_23f2_6a46,
            timers: 0x0c14_9872_d772_8143,
            midi_out: NO_MIDI_OUT,
            panel: PANEL.into(),
        },
    );
}

#[test]
#[ignore = "a few seconds of wall time: run with --release -- --ignored"]
fn x_gate_vca_sees_one_onset_per_note() {
    let Some((d, b)) = play(Setup {
        voices: Some(VcaGate::XGate),
        ..Setup::default()
    }) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    let tap = b.codec().xgate.clone().expect("x-gate tap");
    assert_eq!(tap.onsets(), 1);
    check(
        "x-gate VCA",
        &d,
        &Digest {
            audio_frames: 0x25970,
            audio: 0x686f_6497_956c_e244,
            spi_bytes: 0x19c26,
            spi: 0x1715_8bc6_1530_8fde,
            cv: 0x6128_f0b0_23f2_6a46,
            timers: 0x0c14_9872_d772_8143,
            midi_out: NO_MIDI_OUT,
            panel: PANEL.into(),
        },
    );
}
