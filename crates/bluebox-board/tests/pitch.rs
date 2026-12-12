//! Oscillator pitch with both firmwares running: the PIC's key pitch words and the DSP
//! timers that reset the analog oscillators. Release-mode tests; they need the private
//! firmware files and skip without them.
//!
//! The pitch law the firmware implements (PIC `send_pitches`, DSP oscillator update):
//!
//! - The PIC sends the key pitch of each oscillator as an 8.8 word (`CA/CB` for oscillator
//!   1, `D5/D6` for 2). It sends 0 when program parameter 55 (Key Off/Transpose) is 0 —
//!   the oscillators then ignore the keyboard.
//! - The DSP's semitone index is `freq + transpose + p55 + key - 73`, or
//!   `freq + transpose - 36` with the key off, where `transpose` is the master transpose
//!   (`D4`, 36 = none). The index is a MIDI note number: the DSP's period table holds
//!   HCLK / f(MIDI n).
//! - Fine tune adds `floor(fine × 256 / 100)` (at most 255) − 128 in 1/256 semitone (with
//!   the master fine tune at its centre).

#![allow(clippy::cast_precision_loss)]

use bluebox_board::{BoardParams, Machine, SpiDevice, Time};

/// Program parameter: Key Off/Transpose (0 = key off, 37 = no transpose).
const KEY_OFF_TRANSPOSE: usize = 55;
/// Program parameter: oscillator 1 glide.
const OSC1_GLIDE: usize = 64;
/// Program parameter: oscillator slop.
const OSC_SLOP: usize = 69;

fn first_program() -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(bluebox_board::files::PROGRAMS_SYX)?;
    let end = syx.iter().position(|&x| x == 0xF7)?;
    Some(syx[..=end].to_vec())
}

/// Program parameters and sequence steps of a program dump.
fn unpack(dump: &[u8]) -> Vec<u8> {
    bluebox_os::unpack_8to7(&dump[7..dump.len() - 1])
}

/// A program dump with the same header and new data.
fn repack(dump: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = dump[..7].to_vec();
    for chunk in data.chunks(7) {
        let msbs = chunk
            .iter()
            .enumerate()
            .fold(0u8, |m, (j, &b)| m | ((b >> 7) << j));
        out.push(msbs);
        out.extend(chunk.iter().map(|&b| b & 0x7F));
    }
    out.push(0xF7);
    out
}

/// The oscillator frequency the firmware's pitch law gives (master transpose and fine
/// tune at their centres, no modulation).
fn firmware_hz(p: &[u8], osc: usize, note: u8) -> f64 {
    let (freq, fine) = (i32::from(p[4 * osc]), i32::from(p[4 * osc + 1]));
    let key = i32::from(p[KEY_OFF_TRANSPOSE]);
    let index = if key == 0 {
        freq
    } else {
        freq + i32::from(note) + key - 37
    };
    let fine = (fine * 256 / 100).min(255) - 128;
    let midi = f64::from(index) + f64::from(fine) / 256.0;
    440.0 * 2f64.powf((midi - 69.0) / 12.0)
}

fn cents(f: f64, reference: f64) -> f64 {
    1200.0 * (f / reference).log2()
}

/// Median frequency of DSP timer `k` between `from` and `to`.
fn timer_hz(b: &Machine, k: u8, from: Time, to: Time) -> Option<f64> {
    let r: Vec<Time> = b
        .timer_edges()
        .iter()
        .filter(|e| e.timer == k && e.level && e.t >= from && e.t < to)
        .map(|e| e.t)
        .collect();
    let mut p: Vec<u64> = r.windows(2).map(|w| w[1].0 - w[0].0).collect();
    p.sort_unstable();
    p.get(p.len() / 2).map(|&p| 1.0 / Time(p).as_secs())
}

/// The last oscillator 1 key pitch word the PIC sent to the DSP since `from`.
fn last_osc1_word(b: &Machine, from: usize) -> Option<u16> {
    let bytes: Vec<u8> = b.spi_log()[from..]
        .iter()
        .filter(|r| r.device == SpiDevice::Dsp)
        .map(bluebox_board::SpiRecord::mosi_at_slave)
        .collect();
    let lo = bytes
        .windows(4)
        .rev()
        .find(|w| w[0] == 0xCA && w[2] == 0xCB)?;
    Some(u16::from_le_bytes([lo[1], lo[3]]))
}

/// Plays `note` for 250 ms; returns the PIC's oscillator 1 pitch word and the timer 0 / 1
/// frequencies over the last 150 ms.
fn play(b: &mut Machine, note: u8) -> (Option<u16>, [Option<f64>; 2]) {
    let n0 = b.spi_log().len();
    let t_on = b.midi_send(&[0x90, note, 100]);
    b.run_until(t_on + Time::from_ms(250.0));
    let word = last_osc1_word(b, n0);
    let from = t_on + Time::from_ms(100.0);
    let hz = [0, 1].map(|k| timer_hz(b, k, from, b.now()));
    let t_off = b.midi_send(&[0x80, note, 0]);
    b.run_until(t_off + Time::from_ms(30.0));
    (word, hz)
}

/// Factory program 1 has Key Off/Transpose = 0: the PIC sends zero key pitch and the
/// oscillators stay at their programmed pitch whatever the note (it is a sequencer
/// program). With the key on, the oscillator timers follow the note to the firmware's
/// pitch law.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn oscillator_timers_follow_the_firmware_pitch_law() {
    let (Some(mut b), Some(prog)) = (
        Machine::from_private(BoardParams::default()).expect("firmware parses"),
        first_program(),
    ) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    let factory = unpack(&prog);
    assert_eq!(
        factory[KEY_OFF_TRANSPOSE], 0,
        "program 1 is a key-off program"
    );
    b.run_until(Time::from_ms(1500.0));
    let end = b.midi_send(&prog);
    b.run_until(end + Time::from_ms(400.0));

    for note in [36, 84] {
        let (word, hz) = play(&mut b, note);
        eprintln!("program 1 (key off), note {note}: CA/CB {word:04X?}, timers {hz:?} Hz");
        assert_eq!(word, Some(0), "key off: zero key pitch");
        for (k, f) in hz.iter().enumerate() {
            let f = f.expect("timer runs");
            let want = firmware_hz(&factory, k, note);
            assert!(
                cents(f, want).abs() < 1.0,
                "timer {k}: {f} Hz, want {want} Hz"
            );
        }
    }

    // Key on, transposed down three octaves (as most factory programs are), without
    // glide or slop so the pitch settles at once.
    let mut keyed = factory.clone();
    keyed[KEY_OFF_TRANSPOSE] = 1;
    keyed[OSC1_GLIDE] = 0;
    keyed[OSC_SLOP] = 0;
    let end = b.midi_send(&repack(&prog, &keyed));
    b.run_until(end + Time::from_ms(400.0));
    for note in [36, 60, 84] {
        let (word, hz) = play(&mut b, note);
        eprintln!("key on, note {note}: CA/CB {word:04X?}, timers {hz:?} Hz");
        assert_eq!(word, Some(u16::from(note) << 8), "key pitch = note << 8");
        for (k, f) in hz.iter().enumerate() {
            let f = f.expect("timer runs");
            let want = firmware_hz(&keyed, k, note);
            assert!(
                cents(f, want).abs() < 1.0,
                "timer {k}, note {note}: {f} Hz, want {want} Hz"
            );
        }
    }
}
