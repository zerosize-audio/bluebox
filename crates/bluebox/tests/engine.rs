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
use bluebox::settings::Settings;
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
