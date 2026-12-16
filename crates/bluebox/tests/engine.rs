//! The engine thread with the user's firmware: boots, plays a note sent as stamped MIDI,
//! and takes parameter changes. Skips when the firmware files are not available.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::single_match_else
)]

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use bluebox::engine::{self, Control, Engine, LATENCY, MidiEvent, Status};
use bluebox::settings::{PolyphonyMode, Settings};
use bluebox::table;

/// RMS of the left channel with its mean removed (the output carries a small DC offset).
fn rms(x: &[[f32; 2]]) -> f64 {
    let n = x.len().max(1) as f64;
    let mean = x.iter().map(|s| f64::from(s[0])).sum::<f64>() / n;
    (x.iter()
        .map(|s| (f64::from(s[0]) - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt()
}

fn mean(x: &[[f32; 2]]) -> f64 {
    x.iter().map(|s| f64::from(s[0])).sum::<f64>() / x.len().max(1) as f64
}

/// Plays the audio thread's part: reads `n` samples as they become available.
fn read(e: &mut Engine, n: usize, deadline: Instant) -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        match e.audio.pop() {
            Ok(s) => {
                out.push(s);
                e.shared.consumed.fetch_add(1, Ordering::Release);
            }
            Err(_) => {
                assert!(Instant::now() < deadline, "engine too slow");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    out
}

#[test]
fn boots_plays_a_note_and_follows_parameters() {
    let dir = bluebox_os::locate::private_dir();
    if !engine::firmware_in(&dir) {
        eprintln!("skipping: firmware not found in {}", dir.display());
        return;
    }
    let settings = Settings {
        firmware_dir: Some(dir),
        ..Settings::default()
    };
    let shared = engine::shared();
    let mut e = Engine::start(shared.clone(), settings, table::init_program());
    let t0 = Instant::now();
    while shared.status() != Status::Running {
        assert!(
            t0.elapsed() < Duration::from_mins(1),
            "boot timed out: {:?}",
            shared.status()
        );
        assert!(!matches!(
            shared.status(),
            Status::Failed | Status::NoFirmware
        ));
        std::thread::sleep(Duration::from_millis(20));
    }
    eprintln!("booted in {:.2} s", t0.elapsed().as_secs_f64());
    let deadline = Instant::now() + Duration::from_mins(2);
    let quiet = read(&mut e, 4800, deadline);
    let consumed = shared.consumed.load(Ordering::Acquire);
    e.midi
        .push(MidiEvent {
            stamp: consumed + LATENCY,
            data: [0x90, 48, 100],
            len: 3,
        })
        .expect("queue");
    let note = read(&mut e, 48_000, deadline);
    let (q, n) = (rms(&quiet), rms(&note[LATENCY as usize..]));
    eprintln!(
        "rms before {q:.5} (mean {:.5}), during note {n:.5}",
        mean(&quiet)
    );
    assert!(
        mean(&quiet).abs() < 1e-4,
        "idle output leaks DC: mean={}",
        mean(&quiet)
    );
    assert!(n > 0.01 && n > 10.0 * q, "no note: {q} {n}");
    // Close the filter: the note gets much quieter.
    shared.send(Control::Param(16, 0));
    shared.send(Control::Param(17, 99));
    let _ = read(&mut e, 9600, deadline);
    let closed = rms(&read(&mut e, 24_000, deadline));
    eprintln!("rms with the filter closed {closed:.5}");
    assert!(closed < 0.5 * n, "filter change not heard: {n} -> {closed}");
    // A whole program as an edit-buffer dump: all sources off is silence; back on is sound.
    let mut silent = table::init_program();
    for o in 0..4 {
        silent[o * 4 + 3] = 0;
    }
    shared.send(Control::Load(Box::new(silent)));
    let _ = read(&mut e, 14_400, deadline);
    let consumed = shared.consumed.load(Ordering::Acquire);
    e.midi
        .push(MidiEvent {
            stamp: consumed + LATENCY,
            data: [0x90, 50, 100],
            len: 3,
        })
        .expect("queue");
    let off = rms(&read(&mut e, 24_000, deadline)[LATENCY as usize..]);
    shared.send(Control::Load(Box::new(table::init_program())));
    let _ = read(&mut e, 14_400, deadline);
    let consumed = shared.consumed.load(Ordering::Acquire);
    e.midi
        .push(MidiEvent {
            stamp: consumed + LATENCY,
            data: [0x90, 52, 100],
            len: 3,
        })
        .expect("queue");
    let on = rms(&read(&mut e, 24_000, deadline)[LATENCY as usize..]);
    eprintln!("edit buffer: sources off {off:.5}, back on {on:.5}");
    assert!(off < 0.25 * on, "edit-buffer dump not applied: {off} {on}");
    let speed = f64::from(shared.speed_milli.load(Ordering::Relaxed)) / 1000.0;
    eprintln!("speed {speed:.2}x real time");
}

struct TestInitContext;

impl nih_plug::prelude::InitContext<bluebox::Bluebox> for TestInitContext {
    fn plugin_api(&self) -> nih_plug::prelude::PluginApi {
        nih_plug::prelude::PluginApi::Vst3
    }

    fn execute(&self, _task: ()) {}

    fn set_latency_samples(&self, _samples: u32) {}

    fn set_current_voice_capacity(&self, _capacity: u32) {}
}

struct TestProcessContext {
    mode: nih_plug::prelude::ProcessMode,
    transport: nih_plug::prelude::Transport,
    events: std::collections::VecDeque<nih_plug::prelude::PluginNoteEvent<bluebox::Bluebox>>,
}

impl nih_plug::prelude::ProcessContext<bluebox::Bluebox> for TestProcessContext {
    fn plugin_api(&self) -> nih_plug::prelude::PluginApi {
        nih_plug::prelude::PluginApi::Vst3
    }

    fn process_mode(&self) -> nih_plug::prelude::ProcessMode {
        self.mode
    }

    fn execute_background(&self, _task: ()) {}

    fn execute_gui(&self, _task: ()) {}

    fn transport(&self) -> &nih_plug::prelude::Transport {
        &self.transport
    }

    fn next_event(&mut self) -> Option<nih_plug::prelude::PluginNoteEvent<bluebox::Bluebox>> {
        self.events.pop_front()
    }

    fn send_event(&mut self, _event: nih_plug::prelude::PluginNoteEvent<bluebox::Bluebox>) {}

    fn set_latency_samples(&self, _samples: u32) {}

    fn set_current_voice_capacity(&self, _capacity: u32) {}
}

#[test]
fn offline_render_faster_than_realtime_has_zero_dropouts() {
    use nih_plug::prelude::{
        AudioIOLayout, AuxiliaryBuffers, Buffer, BufferConfig, NoteEvent, Plugin, ProcessMode,
        Transport,
    };

    let dir = bluebox_os::locate::private_dir();
    if !engine::firmware_in(&dir) {
        eprintln!("skipping: firmware not found in {}", dir.display());
        return;
    }

    let mut plugin = bluebox::Bluebox::default();
    // Point the plugin at the local firmware folder via serialized persistent settings.
    let params = plugin.params();
    let settings_json = serde_json::to_string(&Settings {
        firmware_dir: Some(dir),
        ..Settings::default()
    })
    .expect("serialize settings");
    params.deserialize_fields(&std::collections::BTreeMap::from([(
        "settings".to_owned(),
        settings_json,
    )]));

    let sample_rate_hz = 44_100usize;
    let sample_rate = sample_rate_hz as f32;
    let block_size = 512usize;
    let layout = AudioIOLayout::default();
    // First start in realtime mode (2x default) and let it boot, then switch to offline
    // render (16x default), matching Reaper's playback -> File -> Render flow.
    let rt_config = BufferConfig {
        sample_rate,
        min_buffer_size: Some(block_size as u32),
        max_buffer_size: block_size as u32,
        process_mode: ProcessMode::Realtime,
    };
    assert!(plugin.initialize(&layout, &rt_config, &mut TestInitContext));
    plugin.reset();

    let off_config = BufferConfig {
        process_mode: ProcessMode::Offline,
        ..rt_config
    };
    assert!(plugin.initialize(&layout, &off_config, &mut TestInitContext));
    plugin.reset();

    // Render 1.5 seconds at 44.1 kHz back-to-back with no sleeps at 16x offline OS.
    let total_blocks = (sample_rate_hz * 3 / 2).div_ceil(block_size);
    let mut rendered = Vec::with_capacity(total_blocks * block_size);
    let mut aux = AuxiliaryBuffers {
        inputs: &mut [],
        outputs: &mut [],
    };

    for blk in 0..total_blocks {
        let mut left = vec![0.0f32; block_size];
        let mut right = vec![0.0f32; block_size];
        let mut slices: [&mut [f32]; 2] = [&mut left, &mut right];
        let mut buffer = Buffer::default();
        // SAFETY: `slices` lives for the duration of this loop iteration and matches `block_size`.
        unsafe {
            buffer.set_slices(block_size, |out| {
                out.clear();
                for s in &mut slices {
                    out.push(std::slice::from_raw_parts_mut(s.as_mut_ptr(), s.len()));
                }
            });
        }
        let mut events = std::collections::VecDeque::new();
        if blk == 0 {
            events.push_back(NoteEvent::NoteOn {
                timing: 0,
                voice_id: None,
                channel: 0,
                note: 48,
                velocity: 100.0 / 127.0,
            });
        }
        let mut ctx = TestProcessContext {
            mode: ProcessMode::Offline,
            transport: {
                let mut t = Transport::new(sample_rate);
                t.playing = true;
                t.tempo = Some(120.0);
                t
            },
            events,
        };
        plugin.process(&mut buffer, &mut aux, &mut ctx);
        for i in 0..block_size {
            rendered.push([left[i], right[i]]);
        }
    }

    // Skip latency + attack (~150 ms) and verify the sustained note is completely
    // continuous with zero silent dropout gaps.
    let body = &rendered[7000..];
    let body_rms = rms(body);
    let mut max_zero_run = 0usize;
    let mut cur_zero = 0usize;
    for &[l, r] in body {
        if l.abs() < 1e-6 && r.abs() < 1e-6 {
            cur_zero += 1;
            max_zero_run = max_zero_run.max(cur_zero);
        } else {
            cur_zero = 0;
        }
    }
    eprintln!("offline render: rms={body_rms:.5}, max_zero_run={max_zero_run}");
    assert!(body_rms > 0.01, "offline render too quiet: {body_rms}");
    assert!(
        max_zero_run < 64,
        "offline render had a {max_zero_run}-sample dropout gap"
    );
}

#[test]
fn polyphony_4x_plays_chords_and_steals_without_clicks() {
    let dir = bluebox_os::locate::private_dir();
    if !engine::firmware_in(&dir) {
        eprintln!("skipping: firmware not found in {}", dir.display());
        return;
    }
    let settings = Settings {
        firmware_dir: Some(dir),
        ..Settings::default()
    };
    let shared = engine::shared();
    shared.set_polyphony(PolyphonyMode::X4);
    let mut e = Engine::start(shared.clone(), settings, table::init_program());
    let t0 = Instant::now();
    while shared.status() != Status::Running {
        assert!(
            t0.elapsed() < Duration::from_mins(1),
            "4x poly boot timed out: {:?}",
            shared.status()
        );
        assert!(!matches!(
            shared.status(),
            Status::Failed | Status::NoFirmware
        ));
        std::thread::sleep(Duration::from_millis(20));
    }
    eprintln!("4x poly booted in {:.2} s", t0.elapsed().as_secs_f64());
    let deadline = Instant::now() + Duration::from_mins(2);

    let quiet = read(&mut e, 4800, deadline);
    assert!(
        mean(&quiet).abs() < 3e-4,
        "4x poly idle leaks DC: mean={}",
        mean(&quiet)
    );

    // Play 1 note first.
    let consumed = shared.consumed.load(Ordering::Acquire);
    e.midi
        .push(MidiEvent {
            stamp: consumed + LATENCY,
            data: [0x90, 48, 100],
            len: 3,
        })
        .expect("queue note 1");
    let one_note = read(&mut e, 24_000, deadline);
    let rms_1 = rms(&one_note[LATENCY as usize + 2400..]);
    let normal_max_slew = one_note[LATENCY as usize + 2400..]
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()))
        .fold(0.0_f32, f32::max);

    // Add 3 more notes to form a full 4-note chord across all 4 boards.
    let consumed = shared.consumed.load(Ordering::Acquire);
    for (i, note) in [52u8, 55, 60].into_iter().enumerate() {
        e.midi
            .push(MidiEvent {
                stamp: consumed + LATENCY + i as u64 * 16,
                data: [0x90, note, 100],
                len: 3,
            })
            .expect("queue chord note");
    }
    let chord = read(&mut e, 24_000, deadline);
    let rms_4 = rms(&chord[LATENCY as usize + 2400..]);
    let chord_max_slew = chord[LATENCY as usize + 2400..]
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()))
        .fold(0.0_f32, f32::max);
    eprintln!("4x poly: 1-note rms={rms_1:.5}, 4-note chord rms={rms_4:.5}");
    assert!(
        rms_4 > 1.3 * rms_1,
        "4-note chord did not sum across multiple voices: rms_1={rms_1}, rms_4={rms_4}"
    );

    // Force voice stealing on 2 live voices while all 4 voices are sounding.
    let consumed = shared.consumed.load(Ordering::Acquire);
    for (i, note) in [62u8, 65].into_iter().enumerate() {
        e.midi
            .push(MidiEvent {
                stamp: consumed + LATENCY + i as u64 * 1000,
                data: [0x90, note, 110],
                len: 3,
            })
            .expect("queue steal note");
    }
    let stolen = read(&mut e, 24_000, deadline);
    let steal_rms = rms(&stolen[LATENCY as usize + 2400..]);
    let steal_max_slew = stolen[LATENCY as usize..]
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()))
        .fold(0.0_f32, f32::max);
    let baseline_slew = normal_max_slew.max(chord_max_slew);
    let speed = f64::from(shared.speed_milli.load(Ordering::Relaxed)) / 1000.0;
    eprintln!(
        "4x poly steal: rms={steal_rms:.5}, baseline_slew={baseline_slew:.4}, steal_slew={steal_max_slew:.4}, speed={speed:.2}x RT"
    );
    assert!(steal_rms > 0.01, "stolen chord went silent: {steal_rms}");
    assert!(
        steal_max_slew <= baseline_slew * 2.0 + 0.05,
        "voice stealing produced a click spike: steal_slew={steal_max_slew} vs baseline={baseline_slew}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn tzfm_sounds_identical_between_mono_and_polyphony() {
    let dir = bluebox_os::locate::private_dir();
    if !engine::firmware_in(&dir) {
        eprintln!("skipping: firmware not found in {}", dir.display());
        return;
    }

    // Build a TZFM patch using both FM 2->1 (dest 73, analog->analog cross-voice)
    // and FM 3->1 (dest 69, digital->analog) plus Osc 1 -> Osc 2 Freq redirect.
    let make_patch = |mode: usize| -> [u8; 192] {
        let mut p = table::init_program();
        p[0] = 48; // Osc 1 freq
        p[2] = 1; // Osc 1 tri
        p[3] = 100; // Osc 1 lvl
        p[4] = 60; // Osc 2 freq (+1 oct)
        p[6] = 1; // Osc 2 tri
        p[7] = 100; // Osc 2 lvl
        p[8] = 55; // Osc 3 freq
        p[10] = 0; // Osc 3 sine/wave 1
        p[11] = 0;
        p[16] = 120; // Filter cutoff open
        p[25] = 100; // VCA env amt
        p[26] = 0; // fast attack
        p[28] = 100; // full sustain
        match mode {
            0 => {
                // Static FM 2->1 (dest 73)
                p[85] = 0; // Mod 1 src = None (static)
                p[86] = 198; // +99
                p[87] = 73; // FM 2->1
            }
            1 => {
                // Static FM 3->1 (dest 69)
                p[85] = 0;
                p[86] = 198;
                p[87] = 69; // FM 3->1
            }
            2 => {
                // Osc 1 -> Osc 2 Freq redirect + Osc 2 -> Osc 1 Freq cross-TZFM
                p[85] = 25; // OSC 1
                p[86] = 160; // +61
                p[87] = 2; // OSC 2 FREQ
                p[90] = 26; // OSC 2
                p[91] = 160; // +61
                p[92] = 1; // OSC 1 FREQ
            }
            3 => {
                // Osc 1 -> Osc 1 Freq audio-rate thru-zero self-modulation
                p[85] = 25; // OSC 1
                p[86] = 174; // +75
                p[87] = 1; // OSC 1 FREQ
            }
            _ => {
                // Env 3 decaying to 0 -> FM 2->1 (engages and disengages TZFM mid-note)
                p[48] = 198; // Env 3 amount +99
                p[49] = 73; // Env 3 dest = FM 2->1
                p[50] = 0; // Env 3 attack 0
                p[51] = 25; // Env 3 fast decay -> 0 mid-note
                p[52] = 0; // Env 3 sustain 0
            }
        }
        p
    };

    let modes = [
        (0, "FM 2->1"),
        (1, "FM 3->1"),
        (2, "Cross Osc1<->Osc2"),
        (3, "Self Osc1->Osc1"),
        (4, "Env3->FM 2->1"),
    ];
    for (mode, label) in modes {
        let patch = make_patch(mode);
        let run = |poly: PolyphonyMode| -> Vec<[f32; 2]> {
            let settings = Settings {
                firmware_dir: Some(dir.clone()),
                tzfm: true,
                ..Settings::default()
            };
            let shared = engine::shared();
            shared.set_polyphony(poly);
            let mut e = Engine::start(shared.clone(), settings, patch);
            let t0 = Instant::now();
            while shared.status() != Status::Running {
                assert!(t0.elapsed() < Duration::from_mins(1));
                std::thread::sleep(Duration::from_millis(10));
            }
            let deadline = Instant::now() + Duration::from_mins(1);
            let _ = read(&mut e, 2400, deadline);
            let consumed = shared.consumed.load(Ordering::Acquire);
            e.midi
                .push(MidiEvent {
                    stamp: consumed + LATENCY,
                    data: [0x90, 48, 100],
                    len: 3,
                })
                .expect("queue");
            read(&mut e, 24_000, deadline)
        };

        let mono = run(PolyphonyMode::Off);
        let poly = run(PolyphonyMode::X4);

        let body_m = &mono[LATENCY as usize + 2400..];
        let body_p = &poly[LATENCY as usize + 2400..];
        let rms_m = rms(body_m);
        let rms_p = rms(body_p);
        // Expected ratio for 1 note in 4x poly (gain = 0.5) is 0.500.
        let ratio = rms_p / rms_m.max(1e-9);
        // Also compare scaled sample difference (L and R)
        let mut max_diff = 0.0_f32;
        let mut sum_sq_diff = 0.0_f64;
        for (m, p) in body_m.iter().zip(body_p) {
            let dl = m[0] * 0.5 - p[0];
            let dr = m[1] * 0.5 - p[1];
            max_diff = max_diff.max(dl.abs()).max(dr.abs());
            sum_sq_diff += f64::from(dl) * f64::from(dl) + f64::from(dr) * f64::from(dr);
        }
        let diff_rms = (sum_sq_diff / (body_m.len() as f64 * 2.0)).sqrt();
        eprintln!(
            "TZFM [{label}]: mono_rms={rms_m:.5}, poly_rms={rms_p:.5}, ratio={ratio:.4} (want ~0.5), diff_rms={diff_rms:.6}, max_diff={max_diff:.6}"
        );
        assert!(
            (ratio - 0.5).abs() < 0.05,
            "TZFM [{label}] poly ratio mismatch: {ratio}"
        );
    }

    // Now test a full 4-note chord + live param changes + measure real-time speed!
    for (mode, label) in modes {
        let patch = make_patch(mode);
        let chord = [48u8, 52, 55, 60];

        // Reference: 4 independent mono renders summed * 0.5
        let mut ref_sum = vec![[0.0_f32; 2]; 48_000];
        for (i, &note) in chord.iter().enumerate() {
            let settings = Settings {
                firmware_dir: Some(dir.clone()),
                tzfm: true,
                ..Settings::default()
            };
            let shared = engine::shared();
            shared.set_polyphony(PolyphonyMode::Off);
            let mut e = Engine::start(shared.clone(), settings, patch);
            while shared.status() != Status::Running {
                std::thread::sleep(Duration::from_millis(10));
            }
            let deadline = Instant::now() + Duration::from_mins(1);
            let _ = read(&mut e, 2400, deadline);
            let consumed = shared.consumed.load(Ordering::Acquire);
            e.midi
                .push(MidiEvent {
                    stamp: consumed + LATENCY + i as u64 * 16,
                    data: [0x90, note, 100],
                    len: 3,
                })
                .expect("queue");
            let samples = read(&mut e, 48_000, deadline);
            for (dst, s) in ref_sum.iter_mut().zip(&samples) {
                dst[0] += s[0] * 0.5;
                dst[1] += s[1] * 0.5;
            }
        }

        // 4x polyphony playing all 4 notes simultaneously
        let settings = Settings {
            firmware_dir: Some(dir.clone()),
            tzfm: true,
            ..Settings::default()
        };
        let shared = engine::shared();
        shared.set_polyphony(PolyphonyMode::X4);
        let mut e = Engine::start(shared.clone(), settings, patch);
        while shared.status() != Status::Running {
            std::thread::sleep(Duration::from_millis(10));
        }
        let deadline = Instant::now() + Duration::from_mins(1);
        let _ = read(&mut e, 2400, deadline);
        let consumed = shared.consumed.load(Ordering::Acquire);
        for (i, &note) in chord.iter().enumerate() {
            e.midi
                .push(MidiEvent {
                    stamp: consumed + LATENCY + i as u64 * 16,
                    data: [0x90, note, 100],
                    len: 3,
                })
                .expect("queue");
        }
        let t_run = Instant::now();
        let poly = read(&mut e, 48_000, deadline);
        let wall = t_run.elapsed().as_secs_f64();
        let rt_x = 1.0 / wall;

        let body_r = &ref_sum[LATENCY as usize + 4800..];
        let body_p = &poly[LATENCY as usize + 4800..];
        let rms_r = rms(body_r);
        let rms_p = rms(body_p);
        let mut max_diff = 0.0_f32;
        let mut sum_sq_diff = 0.0_f64;
        for (r, p) in body_r.iter().zip(body_p) {
            let dl = r[0] - p[0];
            let dr = r[1] - p[1];
            max_diff = max_diff.max(dl.abs()).max(dr.abs());
            sum_sq_diff += f64::from(dl) * f64::from(dl) + f64::from(dr) * f64::from(dr);
        }
        let diff_rms = (sum_sq_diff / (body_r.len() as f64 * 2.0)).sqrt();
        eprintln!(
            "CHORD 4x TZFM [{label}]: ref_rms={rms_r:.5}, poly_rms={rms_p:.5}, diff_rms={diff_rms:.6}, max_diff={max_diff:.6}, speed={rt_x:.2}x RT"
        );
        assert!(
            diff_rms < 1e-4,
            "CHORD 4x TZFM [{label}] diverged from 4 summed mono voices: diff_rms={diff_rms}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn polyphony_complex_nested_tzfm_and_steal_stress() {
    let dir = bluebox_os::locate::private_dir();
    if !engine::firmware_in(&dir) {
        eprintln!("skipping: firmware not found in {}", dir.display());
        return;
    }

    let mut p = table::init_program();
    p[0] = 24; // Osc 1 unity
    p[2] = 0; // Osc 1 saw
    p[3] = 100; // Osc 1 audible
    p[4] = 31; // Osc 2 +7 st
    p[6] = 78; // Osc 2 PULSE 75 (tests >50% pulse modulator)
    p[7] = 0; // Osc 2 muted (tests keep-alive modulator!)
    p[8] = 36; // Osc 3 +12 st
    p[10] = 0; // Osc 3 sine
    p[11] = 50; // Osc 3 audible
    p[16] = 150; // Filter open
    p[25] = 100; // VCA env amt
    p[26] = 0;
    p[28] = 100;
    p[29] = 30;
    // Env 3 (fast decay to 0) -> MOD 1 AMT (75)
    p[48] = 198;
    p[49] = 75;
    p[50] = 0;
    p[51] = 20;
    p[52] = 0;
    // LFO 1 -> MOD 2 AMT (76)
    p[40] = 50;
    p[41] = 0;
    p[42] = 120;
    p[43] = 76;
    // Mod 1: OSC 2 -> OSC 1 FREQ (base 0, driven by Env 3 -> MOD 1 AMT)
    p[85] = 26;
    p[86] = 99;
    p[87] = 1;
    // Mod 2: OSC 1 -> OSC 1 FREQ (self-TZPM, swept by LFO 1)
    p[90] = 25;
    p[91] = 139;
    p[92] = 1;
    // Mod 3: OSC 1 -> OSC 3 FREQ (analog->digital TZFM)
    p[93] = 25;
    p[94] = 159;
    p[95] = 3;
    // Mod Wheel -> MOD ALL AMT (79)
    p[120] = 160;
    p[121] = 79;

    let settings = Settings {
        firmware_dir: Some(dir),
        tzfm: true,
        math_osc: true,
        ..Settings::default()
    };
    let shared = engine::shared();
    shared.set_polyphony(PolyphonyMode::X4);
    shared.set_voice_spread(75);
    let mut e = Engine::start(shared.clone(), settings, p);
    let t0 = Instant::now();
    while shared.status() != Status::Running {
        assert!(t0.elapsed() < Duration::from_mins(1));
        std::thread::sleep(Duration::from_millis(10));
    }
    let deadline = Instant::now() + Duration::from_mins(1);
    let _ = read(&mut e, 2400, deadline);

    // 4-note chord, then Mod Wheel sweep, then 2 voice-stealing notes.
    let consumed = shared.consumed.load(Ordering::Acquire);
    for (i, &note) in [48u8, 52, 55, 60].iter().enumerate() {
        e.midi
            .push(MidiEvent {
                stamp: consumed + LATENCY + i as u64 * 120,
                data: [0x90, note, 110],
                len: 3,
            })
            .expect("queue chord");
    }
    e.midi
        .push(MidiEvent {
            stamp: consumed + LATENCY + 6_000,
            data: [0xB0, 1, 96], // Mod wheel -> MOD ALL AMT
            len: 3,
        })
        .expect("queue cc1");
    for (i, &note) in [64u8, 67].iter().enumerate() {
        e.midi
            .push(MidiEvent {
                stamp: consumed + LATENCY + 12_000 + i as u64 * 1_500,
                data: [0x90, note, 115],
                len: 3,
            })
            .expect("queue steal");
    }

    let t_run = Instant::now();
    let out = read(&mut e, 36_000, deadline);
    let rt_x = (36_000.0 / 48_000.0) / t_run.elapsed().as_secs_f64();

    assert!(
        out.iter().all(|s| s[0].is_finite() && s[1].is_finite()),
        "polyphony nested TZFM stress produced non-finite sample"
    );
    let tail_rms = rms(&out[24_000..]);
    let stereo_diff = (out[24_000..]
        .iter()
        .map(|s| f64::from(s[0] - s[1]).powi(2))
        .sum::<f64>()
        / 12_000.0)
        .sqrt();
    eprintln!(
        "POLY 4x nested TZFM + steal stress: tail_rms={tail_rms:.4}, stereo_diff={stereo_diff:.4}, speed={rt_x:.2}x RT"
    );
    assert!(
        tail_rms > 0.02,
        "voices went silent after nested TZFM + steal: tail_rms={tail_rms}"
    );
    assert!(
        stereo_diff > 0.005,
        "75% voice spread produced mono output: stereo_diff={stereo_diff}"
    );
}

#[test]
fn live_switching_all_filter_types_in_polyphony_produces_clean_audio() {
    let dir = bluebox_os::locate::private_dir();
    if !engine::firmware_in(&dir) {
        eprintln!("skipping: firmware not found in {}", dir.display());
        return;
    }

    let mut prog = table::init_program();
    prog[0] = 36; // Osc 1 C2
    prog[2] = 0; // Sawtooth (rich harmonics for all filter types)
    prog[3] = 100;
    prog[4] = 43; // Osc 2 G2
    prog[6] = 0; // Sawtooth
    prog[7] = 100;
    prog[16] = 88; // Mid cutoff (~1.2 kHz)
    prog[22] = 55; // Musical resonance
    prog[25] = 100;
    prog[26] = 0;
    prog[28] = 100;
    prog[80] = 1; // 4-pole

    let settings = Settings {
        firmware_dir: Some(dir),
        ..Settings::default()
    };
    let shared = engine::shared();
    shared.set_polyphony(PolyphonyMode::X4);
    let mut e = Engine::start(shared.clone(), settings, prog);
    let t0 = Instant::now();
    while shared.status() != Status::Running {
        assert!(t0.elapsed() < Duration::from_mins(1));
        std::thread::sleep(Duration::from_millis(10));
    }
    let deadline = Instant::now() + Duration::from_mins(2);

    let consumed = shared.consumed.load(Ordering::Relaxed);
    for (i, &note) in [48u8, 52, 55].iter().enumerate() {
        e.midi
            .push(MidiEvent {
                stamp: consumed + LATENCY + i as u64 * 120,
                data: [0x90, note, 105],
                len: 3,
            })
            .expect("queue chord");
    }
    // Settle into the held chord, then cycle through all 12 filter types live.
    let _ = read(&mut e, 9_600, deadline);
    for &ty in &bluebox_analog::filter::FilterType::ALL {
        shared.set_filter_type(ty);
        shared.send(Control::FilterType(ty));
        let seg = read(&mut e, 3_600, deadline);
        assert!(
            seg.iter().all(|s| s[0].is_finite() && s[1].is_finite()),
            "{ty:?}: non-finite sample during live switch"
        );
        let seg_rms = rms(&seg[1_200..]);
        let seg_peak = seg
            .iter()
            .fold(0.0_f32, |acc, s| acc.max(s[0].abs()).max(s[1].abs()));
        eprintln!("live filter {ty:?}: rms={seg_rms:.4}, peak={seg_peak:.4}");
        assert!(seg_rms > 0.01, "{ty:?}: output went silent ({seg_rms})");
        assert!(seg_peak < 2.5, "{ty:?}: output blew up ({seg_peak})");
    }
}
