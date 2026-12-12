//! Bit-exactness check for the whole board: runs a set of reference cases (boot and
//! program load, and five factory programs playing short phrases with the analog voice
//! board connected) and hashes everything observable.
//!
//! ```text
//! cargo run --release -p bluebox-board --example golden -- --record <hashes.txt>
//! cargo run --release -p bluebox-board --example golden -- --check <hashes.txt>
//! ```
//!
//! Per case it hashes (FNV-1a, 64 bit):
//!
//! * `dac`: every DAC frame word the codec receives, and the DAC1 output samples;
//! * `spi`: every SPI byte the PIC exchanged (time, device, MOSI, MISO, clock);
//! * `ckpt`: every 5 ms of board time, the DSP's cycle counters, PC, registers, internal
//!   memory and visible IO registers, and the PIC's cycle counter, PC, registers and
//!   data memory;
//! * `adc1`: every ADC1 input sample from the voice board (f64 bits);
//! * `timer`: every DSP timer pin edge;
//! * `misc`: CV events, logic events, MIDI out, panel and USART logs, boot records.
//!
//! Cases run on parallel threads (each board is independent); `--jobs 1` runs them one
//! after the other. `--case <name>` runs only the named cases. `--quantum-us` changes the
//! board scheduler quantum (results must not depend on it). The hash file holds
//! hashes only and must lie outside the repository.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use bluebox_board::{BoardParams, Machine, Time, VoiceLinkParams, files};

/// Checkpoint spacing.
const CHECKPOINT_MS: f64 = 5.0;

/// A case's stream hashes, emulated seconds and wall seconds, or why it failed.
type CaseResult = Result<(Hashes, f64, f64), String>;

/// FNV-1a, 64 bit: stable across Rust releases and platforms.
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= u64::from(x);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }

    fn dbg(&mut self, v: &impl std::fmt::Debug) {
        let mut s = String::new();
        let _ = write!(s, "{v:?}");
        self.bytes(s.as_bytes());
    }
}

/// One stream of observations: a hash and a count.
#[derive(Clone, Copy)]
struct Stream {
    h: Fnv,
    n: u64,
}

impl Stream {
    const fn new() -> Self {
        Self {
            h: Fnv::new(),
            n: 0,
        }
    }
}

const STREAMS: [&str; 6] = ["dac", "spi", "ckpt", "adc1", "timer", "misc"];

struct Hashes {
    s: [Stream; 6],
    spi_seen: usize,
    timer_seen: usize,
}

impl Hashes {
    const fn new() -> Self {
        Self {
            s: [Stream::new(); 6],
            spi_seen: 0,
            timer_seen: 0,
        }
    }

    fn stream(&mut self, name: &str) -> &mut Stream {
        let i = STREAMS
            .iter()
            .position(|&s| s == name)
            .expect("invariant: known stream");
        &mut self.s[i]
    }
}

/// One reference case.
struct Case {
    name: &'static str,
    /// `bank-number`, or `None` for boot and program load only (program 1-1).
    program: (usize, usize),
    phrase: &'static str,
    tail_s: f64,
    voices: bool,
}

const CASES: [Case; 6] = [
    Case {
        name: "boot",
        program: (1, 1),
        phrase: "",
        tail_s: 0.0,
        voices: false,
    },
    Case {
        name: "bass-1-81",
        program: (1, 81),
        phrase: "40:300,43:300,45:600,40:300,47:300",
        tail_s: 1.0,
        voices: true,
    },
    Case {
        name: "lead-2-9",
        program: (2, 9),
        phrase: "64:400,67:400,69:400,71:600",
        tail_s: 1.0,
        voices: true,
    },
    Case {
        name: "pad-2-52",
        program: (2, 52),
        phrase: "48:1200,55:1200",
        tail_s: 0.8,
        voices: true,
    },
    Case {
        name: "res-1-102",
        program: (1, 102),
        phrase: "36:250,36:250,48:250,36:250,39:250,41:250,43:500",
        tail_s: 1.0,
        voices: true,
    },
    Case {
        name: "arp-1-82",
        program: (1, 82),
        phrase: "72:1500",
        tail_s: 1.5,
        voices: true,
    },
];

fn parse_phrase(s: &str) -> Vec<(u8, f64)> {
    s.split(',')
        .filter(|x| !x.is_empty())
        .map(|step| {
            let (n, ms) = step.split_once(':').expect("invariant: note:ms");
            (
                n.parse().expect("invariant: note"),
                ms.parse::<f64>().expect("invariant: ms") / 1e3,
            )
        })
        .collect()
}

/// IO registers visible to the DSP core (pages 0–7), peeked at every checkpoint.
fn io_map() -> Vec<(u8, u16)> {
    let mut v = Vec::new();
    let mut range = |page: u8, lo: u16, hi: u16| v.extend((lo..=hi).map(|a| (page, a)));
    range(0, 0x080, 0x080);
    range(0, 0x200, 0x204);
    range(1, 0x200, 0x20F);
    range(2, 0x200, 0x21A);
    range(3, 0x000, 0x01A);
    range(3, 0x200, 0x21A);
    range(4, 0x000, 0x006);
    range(4, 0x200, 0x206);
    range(5, 0x000, 0x007);
    range(5, 0x200, 0x217);
    range(6, 0x000, 0x00D);
    range(6, 0x201, 0x20A);
    for (page, base) in adsp2191::dma::CHANNEL_BASE {
        range(page, base, base + 7);
    }
    v
}

fn checkpoint(b: &mut Machine, h: &mut Hashes, io: &[(u8, u16)]) {
    let mut f = Fnv::new();
    f.u64(b.now().ticks());
    let dsp = b.dsp();
    f.dbg(&dsp.state);
    f.u64(dsp.steps);
    f.u64(dsp.time().ticks());
    let chip = &dsp.chip;
    f.u64(chip.cycle());
    f.dbg(&chip.stats);
    let core = &chip.core;
    f.u64(core.cycles());
    f.u32(core.pc());
    f.dbg(core.stats());
    f.dbg(core.regs_bank(false));
    f.dbg(core.regs_bank(true));
    f.dbg(core.dag_bank(false));
    f.dbg(core.dag_bank(true));
    f.dbg(&core.pc_stack());
    f.dbg(&core.loop_stack());
    f.dbg(&core.status_stack());
    f.u32(u32::from(core.in_service()));
    f.u32(u32::from(core.is_idle()));
    for &w in core.mem() {
        f.u32(w);
    }
    let now = chip.cycle();
    for &(page, addr) in io {
        f.u32(u32::from(chip.periph().io_peek(page, addr, now)));
    }
    f.dbg(&dsp.timer_pins());
    f.dbg(&dsp.range_pins());
    let codec = b.codec();
    f.u64(codec.edges());
    f.u64(codec.frames);
    f.u64(codec.dac_samples);
    f.dbg(&codec.codec.registers());
    f.dbg(&codec.codec.dac_words());
    f.dbg(&codec.codec.adc_words());
    let pic = b.pic();
    f.u64(pic.now());
    f.u32(pic.pc());
    f.u32(u32::from(pic.w()));
    f.u32(u32::from(pic.status()));
    f.u32(u32::from(pic.bsr()));
    f.u32(u32::from(pic.stack_pointer()));
    f.dbg(pic.stats());
    for a in 0..0x1000u16 {
        f.u32(u32::from(pic.peek_data(a)));
    }
    if let Some(v) = b.voices() {
        f.u64(v.samples());
        for side in 0..2 {
            for ch in 0..8 {
                f.f64(v.pin_voltage(side, ch));
            }
        }
    }
    let s = h.stream("ckpt");
    s.h.u64(f.0);
    s.n += 1;
}

/// Hashes everything produced since the last call.
fn drain(b: &mut Machine, h: &mut Hashes) {
    let dac = b.dsp_mut().side_mut().codec.codec.take_dac_tap();
    let audio = b.take_audio();
    {
        let s = h.stream("dac");
        for w in &dac {
            for &x in w {
                s.h.u32(x.cast_unsigned());
            }
        }
        for a in &audio {
            s.h.u64(a.t.ticks());
            for x in a.main.iter().chain(&a.to_filter) {
                s.h.f64(*x);
            }
        }
        s.n += (dac.len() + audio.len()) as u64;
    }
    let spi = &b.spi_log()[h.spi_seen..];
    let mut f = h.s[1];
    for r in spi {
        f.h.u64(r.t.ticks());
        f.h.dbg(&r.device);
        f.h.bytes(&[r.mosi, r.miso]);
        f.h.u64(r.half_period);
    }
    f.n += spi.len() as u64;
    h.s[1] = f;
    h.spi_seen = b.spi_log().len();
    let edges = &b.timer_edges()[h.timer_seen..];
    let mut f = h.s[4];
    for e in edges {
        f.h.u64(e.t.ticks());
        f.h.bytes(&[e.timer, u8::from(e.level)]);
    }
    f.n += edges.len() as u64;
    h.s[4] = f;
    h.timer_seen = b.timer_edges().len();
    if let Some(mut v) = b.voices_mut() {
        let cap = v.take_capture();
        let s = h.stream("adc1");
        for x in &cap {
            s.h.f64(x[0]);
            s.h.f64(x[1]);
        }
        s.n += cap.len() as u64;
    }
    let cv = b.take_cv_events();
    let s = h.stream("misc");
    for e in &cv {
        s.h.dbg(e);
    }
    s.n += cv.len() as u64;
}

/// Runs to `t` in checkpoint steps, hashing as it goes.
fn advance(b: &mut Machine, t: Time, h: &mut Hashes, io: &[(u8, u16)]) {
    let step = Time::from_ms(CHECKPOINT_MS);
    while b.now() < t {
        // Checkpoints on the board-time grid, independent of where the caller stops.
        let next = Time((b.now().ticks() / step.ticks() + 1) * step.ticks());
        let until = next.min(t);
        b.run_until(until);
        if until == next {
            checkpoint(b, h, io);
        }
        drain(b, h);
    }
}

fn factory_program(k: usize) -> Option<Vec<u8>> {
    let syx = bluebox_os::locate::read_private(files::PROGRAMS_SYX)?;
    syx.split_inclusive(|&x| x == 0xF7)
        .nth(k)
        .map(<[u8]>::to_vec)
}

fn run_case(c: &Case, params: BoardParams) -> Result<(Hashes, f64, f64), String> {
    let (bank, num) = c.program;
    let dump = factory_program((bank - 1) * 128 + num - 1).ok_or("programs not available")?;
    let mut b = Machine::from_private(params)
        .map_err(|e| e.to_string())?
        .ok_or("firmware not available")?;
    if c.voices {
        b.connect_voices(VoiceLinkParams::default());
        if let Some(mut v) = b.voices_mut() {
            v.set_capture(true);
        }
    }
    b.dsp_mut().side_mut().codec.codec.set_dac_tap(true);
    let io = io_map();
    let mut h = Hashes::new();
    let wall = Instant::now();
    advance(&mut b, Time::from_ms(1500.0), &mut h, &io);
    let end = b.midi_send(&dump);
    advance(&mut b, end + Time::from_ms(400.0), &mut h, &io);
    let (bk, pg) = (dump[5], dump[6]);
    let asked = b.midi_send(&[0xF0, 0x01, 0x20, 0x01, 0x10, bk, pg, 0xF7]);
    advance(&mut b, asked + Time::from_ms(100.0), &mut h, &io);
    for (note, len) in parse_phrase(c.phrase) {
        let t0 = b.now();
        b.midi_send(&[0x90, note, 100]);
        advance(&mut b, t0 + Time::from_secs(0.9 * len), &mut h, &io);
        b.midi_send(&[0x80, note, 0]);
        advance(&mut b, t0 + Time::from_secs(len), &mut h, &io);
    }
    let end = b.now() + Time::from_secs(c.tail_s);
    advance(&mut b, end, &mut h, &io);
    let wall = wall.elapsed().as_secs_f64();
    let s = h.stream("misc");
    s.h.dbg(&b.logic_events());
    s.h.dbg(&b.midi_out());
    s.h.dbg(&b.board().panel_log);
    s.h.dbg(&b.board().usart_log);
    s.h.dbg(&b.dsp().boots);
    s.h.dbg(&b.dsp().first_irq);
    s.h.dbg(&b.codec().audio_dropped);
    s.h.dbg(&b.codec().first_frame);
    s.n += 1;
    Ok((h, b.now().as_secs(), wall))
}

fn format_case(name: &str, h: &Hashes) -> String {
    STREAMS
        .iter()
        .zip(&h.s)
        .fold(String::new(), |mut out, (s, st)| {
            let _ = writeln!(out, "{name} {s} {:016x} {}", st.h.0, st.n);
            out
        })
}

fn check_outside_repo(p: &Path) -> Result<(), String> {
    let repo = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let dir = p
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if dir
        .canonicalize()
        .map_err(|e| e.to_string())?
        .starts_with(&repo)
    {
        return Err(format!("{} is inside the repository", p.display()));
    }
    Ok(())
}

enum Mode {
    Record(PathBuf),
    Check(PathBuf),
    Print,
}

#[allow(clippy::too_many_lines)]
fn main() -> ExitCode {
    let mut mode = Mode::Print;
    let mut jobs = usize::MAX;
    let mut only: Vec<String> = Vec::new();
    // The golden records are of the cycle-exact reference engine (the test oracle).
    let mut params = BoardParams {
        engine: bluebox_board::Engine::Exact,
        ..BoardParams::default()
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--record" => mode = Mode::Record(it.next().unwrap_or_default().into()),
            "--check" => mode = Mode::Check(it.next().unwrap_or_default().into()),
            "--jobs" => jobs = it.next().and_then(|v| v.parse().ok()).unwrap_or(1),
            "--case" => only.push(it.next().unwrap_or_default()),
            "--quantum-us" => {
                params.quantum =
                    Time::from_us(it.next().and_then(|v| v.parse().ok()).unwrap_or(20.0));
            }
            _ => {
                eprintln!(
                    "usage: golden [--record <file> | --check <file>] [--jobs <n>] [--case <name>]... [--quantum-us <us>]"
                );
                return ExitCode::FAILURE;
            }
        }
    }
    if let Mode::Record(p) | Mode::Check(p) = &mode
        && let Err(e) = check_outside_repo(p)
    {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    let cases: Vec<&Case> = CASES
        .iter()
        .filter(|c| only.is_empty() || only.iter().any(|o| o == c.name))
        .collect();
    let jobs = jobs.clamp(1, cases.len().max(1));
    let wall = Instant::now();
    let mut results: Vec<Option<CaseResult>> = cases.iter().map(|_| None).collect();
    for (chunk_cases, chunk_res) in cases.chunks(jobs).zip(results.chunks_mut(jobs)) {
        std::thread::scope(|s| {
            let handles: Vec<_> = chunk_cases
                .iter()
                .map(|c| s.spawn(|| run_case(c, params.clone())))
                .collect();
            for (slot, hd) in chunk_res.iter_mut().zip(handles) {
                *slot = Some(hd.join().unwrap_or_else(|_| Err("panicked".into())));
            }
        });
    }
    let mut out = String::new();
    for (c, r) in cases.iter().zip(results) {
        match r.expect("invariant: every case ran") {
            Ok((h, emulated, wall)) => {
                eprintln!(
                    "{:<10} {emulated:.2} s emulated in {wall:.1} s wall, factor {:.3}",
                    c.name,
                    emulated / wall
                );
                out.push_str(&format_case(c.name, &h));
            }
            Err(e) => {
                eprintln!("{}: {e}", c.name);
                return ExitCode::FAILURE;
            }
        }
    }
    eprintln!("total wall {:.1} s", wall.elapsed().as_secs_f64());
    match mode {
        Mode::Print => {
            print!("{out}");
            ExitCode::SUCCESS
        }
        Mode::Record(p) => match std::fs::write(&p, &out) {
            Ok(()) => {
                print!("{out}");
                eprintln!("recorded {}", p.display());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{}: {e}", p.display());
                ExitCode::FAILURE
            }
        },
        Mode::Check(p) => {
            let Ok(golden) = std::fs::read_to_string(&p) else {
                eprintln!("{}: cannot read", p.display());
                return ExitCode::FAILURE;
            };
            let mut bad = 0;
            for line in out.lines() {
                let key: Vec<&str> = line.split(' ').take(2).collect();
                let want = golden
                    .lines()
                    .find(|g| g.split(' ').take(2).eq(key.iter().copied()));
                match want {
                    Some(g) if g == line => println!("OK   {line}"),
                    Some(g) => {
                        bad += 1;
                        println!("DIFF {line}\n     golden {g}");
                    }
                    None => {
                        bad += 1;
                        println!("NEW  {line}");
                    }
                }
            }
            if bad == 0 {
                println!("golden check: all hashes identical");
                ExitCode::SUCCESS
            } else {
                println!("golden check: {bad} hashes differ");
                ExitCode::FAILURE
            }
        }
    }
}
