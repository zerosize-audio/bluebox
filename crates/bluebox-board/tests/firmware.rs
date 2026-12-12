//! End-to-end runs of the real PIC and DSP firmware on the board. They need the private
//! firmware files and skip without them; they are slow in debug builds, so the long
//! ones are ignored there:
//!
//! ```text
//! cargo test --release -p bluebox-board -- --include-ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::time::Instant;

use bluebox_board::{BoardParams, Machine, SpiDevice, Time};

fn board() -> Option<Machine> {
    Machine::from_private(BoardParams::default()).expect("firmware parses")
}

fn top(hist: &std::collections::HashMap<u32, u64>, n: usize) -> Vec<(u32, u64)> {
    let mut v: Vec<(u32, u64)> = hist.iter().map(|(&a, &b)| (a, b)).collect();
    v.sort_by_key(|&(a, n)| (std::cmp::Reverse(n), a));
    v.truncate(n);
    v
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
#[allow(clippy::too_many_lines)]
fn boot_report() {
    let Some(mut b) = board() else {
        eprintln!("firmware not available; skipped");
        return;
    };
    let wall = Instant::now();
    let mut step = 0;
    while b.now() < Time::from_ms(2000.0) {
        b.run_for(Time::from_ms(100.0));
        step += 1;
        if step % 5 == 0 {
            eprintln!(
                "t={:.0} ms pic_pc={:#06x} dsp={:?} dsp_pc={:#08x} panel {}",
                b.now().as_ms(),
                b.pic().pc(),
                b.dsp().state,
                b.dsp().chip.core.pc(),
                b.panel()
            );
        }
    }
    let secs = wall.elapsed().as_secs_f64();
    eprintln!(
        "2 s emulated in {secs:.2} s wall: real-time factor {:.3}",
        2.0 / secs
    );

    // Reset / boot.
    for r in &b.dsp().boots {
        eprintln!(
            "DSP reset released at {:.3} ms straps {:?} reads {} result {:?} running at {:?}",
            r.released.as_ms(),
            r.straps,
            r.reads,
            r.result,
            r.running_at.map(Time::as_ms)
        );
    }
    let codec = b.codec();
    eprintln!(
        "codec first frame {:?} ms, frames {}",
        codec.first_frame.map(Time::as_ms),
        codec.frames
    );
    for (i, t) in b.dsp().first_irq.iter().enumerate() {
        if let Some(t) = t {
            eprintln!("DSP IRQ {i} first taken by {:.3} ms", t.as_ms());
        }
    }

    // SPI traffic summary.
    let mut by_dev: BTreeMap<String, usize> = BTreeMap::new();
    for r in b.spi_log() {
        *by_dev.entry(format!("{:?}", r.device)).or_default() += 1;
    }
    eprintln!("SPI bytes per device: {by_dev:?}");
    let dsp: Vec<_> = b
        .spi_log()
        .iter()
        .filter(|r| r.device == SpiDevice::Dsp)
        .collect();
    // The DSP answers in the byte after the poll.
    let f0 = dsp
        .windows(2)
        .position(|w| w[0].mosi_at_slave() == 0xF0 && w[1].miso == 0xF0)
        .map(|i| dsp[i + 1].t.as_ms());
    eprintln!(
        "first DSP bytes (slave view mosi/miso): {:?}",
        dsp.iter()
            .take(48)
            .map(|r| format!(
                "{:.2}ms {:02X}/{:02X}",
                r.t.as_ms(),
                r.mosi_at_slave(),
                r.miso
            ))
            .collect::<Vec<_>>()
    );
    eprintln!("F0 handshake completed at {f0:?} ms");

    // CVs.
    let samples = b.cv().samples();
    eprintln!("CV samples taken: {}", samples.len());
    for side in 0..2 {
        for ch in 0..8u8 {
            let n = samples
                .iter()
                .filter(|s| s.side == side && s.ch == ch)
                .count();
            let v = b.cv_voltage(side, ch, b.now());
            eprintln!("  side {side} ch {ch}: {n} samples, now {v:+.4} V");
        }
    }
    // Timers.
    let edges = b.timer_edges();
    for k in 0..2u8 {
        let rises: Vec<Time> = edges
            .iter()
            .filter(|e| e.timer == k && e.level)
            .map(|e| e.t)
            .collect();
        if rises.len() > 2 {
            let p = rises[rises.len() - 1].0 - rises[rises.len() - 2].0;
            eprintln!(
                "timer {k}: {} rises, last period {:.3} µs = {:.2} Hz",
                rises.len(),
                Time(p).as_us(),
                1.0 / Time(p).as_secs()
            );
        } else {
            eprintln!("timer {k}: {} rises", rises.len());
        }
    }
    eprintln!("panel: {}", b.panel());
    eprintln!("flash stats {:?}", b.flash().stats);
    eprintln!("PIC PC top: {:x?}", top(b.pic_pc_histogram(), 8));
    eprintln!("DSP PC top: {:x?}", top(b.dsp_pc_histogram(), 8));
    assert!(!b.dsp().boots.is_empty(), "the PIC released the DSP reset");
    assert!(f0.is_some(), "F0 handshake completed");
    assert!(
        b.dsp().boots.iter().any(|r| r.result.is_ok()),
        "the DSP booted"
    );
    assert!(samples.len() > 1000, "the PIC refreshes the CVs");
}

/// Runs until the PIC has loaded the first program into the DSP.
fn booted() -> Option<Machine> {
    let mut b = board()?;
    b.run_until(Time::from_ms(1500.0));
    Some(b)
}

fn rises(b: &Machine, k: u8, after: Time) -> Vec<Time> {
    b.timer_edges()
        .iter()
        .filter(|e| e.timer == k && e.level && e.t >= after)
        .map(|e| e.t)
        .collect()
}

fn report_window(b: &mut Machine, from: Time, label: &str) {
    let energy0 = b.codec().main_energy;
    let n0 = b.codec().dac_samples;
    let _ = (energy0, n0);
    for k in 0..2u8 {
        let r = rises(b, k, from);
        let period = r.windows(2).last().map(|w| w[1].0 - w[0].0);
        eprintln!(
            "{label}: timer {k}: {} rises since {:.1} ms, last period {:?}",
            r.len(),
            from.as_ms(),
            period.map(|p| format!(
                "{:.3} µs = {:.3} Hz",
                Time(p).as_us(),
                1.0 / Time(p).as_secs()
            ))
        );
    }
    let mut changed = Vec::new();
    for s in b.cv().samples().iter().filter(|s| s.t >= from) {
        changed.push((s.side, s.ch, s.code));
    }
    changed.sort_unstable();
    changed.dedup();
    eprintln!(
        "{label}: distinct (side, ch, code) CV samples since {:.1} ms: {}",
        from.as_ms(),
        changed.len()
    );
    for side in 0..2 {
        let v: Vec<String> = (0..8u8)
            .map(|ch| format!("{:+.3}", b.cv_voltage(side, ch, b.now())))
            .collect();
        eprintln!("{label}: side {side} CVs now {v:?}");
    }
    let logic: Vec<_> = b
        .logic_events()
        .into_iter()
        .filter(|e| e.t >= from)
        .collect();
    eprintln!("{label}: logic events {logic:?}");
}

#[allow(clippy::cast_precision_loss)]
fn audio_rms(frames: &[bluebox_board::AudioFrame]) -> [f64; 2] {
    let n = frames.len().max(1) as f64;
    let mut e = [0.0; 2];
    for f in frames {
        e[0] += f.main[0] * f.main[0];
        e[1] += f.main[1] * f.main[1];
    }
    e.map(|x| (x / n).sqrt())
}

/// The first factory program (bank 1, program 1) as a program dump message.
fn first_program() -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(bluebox_board::files::PROGRAMS_SYX)?;
    let end = syx.iter().position(|&x| x == 0xF7)?;
    Some(syx[..=end].to_vec())
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn midi_note_on_off() {
    let (Some(mut b), Some(prog)) = (booted(), first_program()) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    // The flash holds only the OS: store the first factory program over SysEx, which
    // also makes the PIC reload it.
    let end = b.midi_send(&prog);
    b.run_until(end + Time::from_ms(400.0));
    eprintln!(
        "program stored: {} pages; panel {}",
        b.flash().stats.pages,
        b.panel()
    );
    let _ = b.take_audio();
    let t0 = b.now();
    let samples_before = b.cv().samples().len();
    let before: Vec<(usize, u8, u16)> = last_codes(&b);
    let end = b.midi_send(&[0x90, 60, 100]);
    eprintln!("note on sent {:.3}..{:.3} ms", t0.as_ms(), end.as_ms());
    b.run_until(end + Time::from_ms(300.0));
    let on_audio = b.take_audio();
    report_window(&mut b, t0, "note on");
    let after = last_codes(&b);
    let diff: Vec<_> = before
        .iter()
        .zip(&after)
        .filter(|(a, b)| a != b)
        .map(|(a, b)| format!("side {} ch {}: {:04X} -> {:04X}", a.0, a.1, a.2, b.2))
        .collect();
    eprintln!("CV codes changed by the note: {diff:?}");
    eprintln!(
        "DAC1 RMS during note: {:?} V over {} samples; CV samples {}",
        audio_rms(&on_audio),
        on_audio.len(),
        b.cv().samples().len() - samples_before
    );
    let t1 = b.now();
    let end = b.midi_send(&[0x80, 60, 0]);
    b.run_until(end + Time::from_ms(500.0));
    let off_audio = b.take_audio();
    report_window(&mut b, t1, "note off");
    eprintln!("DAC1 RMS after note off: {:?} V", audio_rms(&off_audio));
    eprintln!("MIDI out bytes: {:?}", b.midi_out().len());
    assert!(!diff.is_empty(), "the note changed at least one CV");
}

fn last_codes(b: &Machine) -> Vec<(usize, u8, u16)> {
    (0..2)
        .flat_map(|side| (0..8u8).map(move |ch| (side, ch)))
        .map(|(side, ch)| {
            let code = b
                .cv()
                .samples()
                .iter()
                .rev()
                .find(|s| s.side == side && s.ch == ch)
                .map_or(0, |s| s.code);
            (side, ch, code)
        })
        .collect()
}

fn send_programs(count: Option<usize>) {
    let Some(syx) = bluebox_os::locate::read_private(bluebox_board::files::PROGRAMS_SYX)
    else {
        eprintln!("programs not available; skipped");
        return;
    };
    let Some(mut b) = booted() else { return };
    let msgs: Vec<&[u8]> = syx
        .split_inclusive(|&x| x == 0xF7)
        .filter(|m| m.first() == Some(&0xF0))
        .collect();
    let n = count.unwrap_or(msgs.len()).min(msgs.len());
    let wall = Instant::now();
    let t0 = b.now();
    let ops0 = b.flash().ops().len();
    let mut end = t0;
    for m in &msgs[..n] {
        end = b.midi_send(m);
        // Keep the emulation close behind the queued data.
        b.run_until(end);
    }
    b.run_until(end + Time::from_ms(500.0));
    let secs = wall.elapsed().as_secs_f64();
    let ops = &b.flash().ops()[ops0..];
    let programs = ops
        .iter()
        .filter(|o| {
            !matches!(
                o.kind,
                bluebox_board::FlashOpKind::Erase { .. } | bluebox_board::FlashOpKind::ChipErase
            )
        })
        .count();
    let erases: Vec<_> = ops
        .iter()
        .filter(|o| {
            matches!(
                o.kind,
                bluebox_board::FlashOpKind::Erase { .. } | bluebox_board::FlashOpKind::ChipErase
            )
        })
        .collect();
    eprintln!(
        "{n} program messages ({:.1} s emulated) in {secs:.1} s wall; flash: {programs} bytes programmed, {} erases; stats {:?}",
        (b.now() - t0).as_secs(),
        erases.len(),
        b.flash().stats
    );
    for e in erases.iter().take(8) {
        eprintln!("  erase {:?} at {:.3} ms", e.kind, e.t.as_ms());
    }
    let w = b.flash().writes();
    eprintln!(
        "first flash write cycles: {:?}",
        w.iter()
            .take(12)
            .map(|x| format!("{:05X}/{:02X}", x.addr, x.data))
            .collect::<Vec<_>>()
    );
    for o in ops.iter().take(6) {
        eprintln!(
            "flash op {:?} at {:.3} ms, done {:.3} ms",
            o.kind,
            o.t.as_ms(),
            o.done.as_ms()
        );
    }
    eprintln!("panel: {}", b.panel());
    assert!(programs > 0, "the DSP programmed the flash");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn sysex_first_programs_are_stored() {
    send_programs(Some(4));
}

#[test]
#[ignore = "about 4 minutes of wall time: run with --release -- --ignored"]
fn sysex_all_programs_are_stored() {
    send_programs(None);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
fn dsp_os_3_4_boots() {
    let read = bluebox_os::locate::read_private;
    let (Some(hex), Some(syx)) = (
        read(bluebox_board::files::PIC_HEX),
        read(bluebox_board::files::DSP_SYX_34),
    ) else {
        return;
    };
    let fw = pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(&hex)).expect("hex");
    let os = bluebox_os::DspOs::parse(&syx).expect("syx");
    let mut b = Machine::new(&fw, &os.image, BoardParams::default());
    b.run_until(Time::from_ms(2000.0));
    let ok = b.dsp().boots.iter().find(|r| r.result.is_ok());
    let dsp: Vec<_> = b
        .spi_log()
        .iter()
        .filter(|r| r.device == SpiDevice::Dsp)
        .collect();
    let f0 = dsp
        .windows(2)
        .position(|w| w[0].mosi_at_slave() == 0xF0 && w[1].miso == 0xF0)
        .map(|i| dsp[i + 1].t.as_ms());
    let first_cv = b.cv().samples().first().map(|s| s.t.as_ms());
    eprintln!(
        "3.4 boot: {:?}; F0 at {f0:?} ms; first CV sample {first_cv:?} ms; {} DSP bytes; panel {}; PIC pc {:#x}",
        ok.map(|r| (r.released.as_ms(), r.running_at.map(Time::as_ms))),
        dsp.len(),
        b.panel(),
        b.pic().pc()
    );
    assert!(ok.is_some());
    assert!(b.cv().samples().len() > 100);
}
