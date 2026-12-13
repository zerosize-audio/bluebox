//! The native-code translator against the fast interpreter: random programs, a
//! synthetic program with PC hooks, self-modifying code, and the firmware, each run in
//! lock-step by a core with translation and one without, comparing the whole state.

#![cfg(feature = "jit")]
// Random words and bus values are cut from a 64-bit generator.
#![allow(clippy::cast_possible_truncation)]
// Program images are boxed arrays of the core's memory size.
#![allow(clippy::large_stack_arrays)]

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use adsp219x::core::{
    Access, Bus, Core, ExtRead, FastExit, HookAction, INTERNAL_WORDS, JitConfig, NullBus, names,
};

/// The few instruction encodings the hand-written programs use (ISR ch. 8).
mod asm {
    use adsp219x::Reg;

    pub const TRUE: u8 = 0xF;
    pub const NOT_CE: u8 = 0xE;

    /// Types 6, 7, 33: register = immediate.
    pub fn imm(r: Reg, v: u16) -> u32 {
        let (g, c, v) = (u32::from(r.group), u32::from(r.code), u32::from(v));
        match g {
            0 => 0x40_0000 | v << 4 | c,
            1 => 0x50_0000 | v << 4 | c,
            2 => 0x30_0000 | v << 4 | c,
            _ => 0x10_0000 | (v & 0xFFF) << 4 | c,
        }
    }

    /// Type 17: register move.
    pub fn mv(dst: Reg, src: Reg) -> u32 {
        0x0D_0000
            | u32::from(dst.group) << 10
            | u32::from(src.group) << 8
            | u32::from(dst.code) << 4
            | u32::from(src.code)
    }

    /// Type 10: `[IF cond] JUMP pc+off`.
    #[allow(clippy::cast_sign_loss)]
    pub fn jump(off: i32, cond: u8) -> u32 {
        0x10_0000 | 0b100 << 17 | (off as u32 & 0x1FFF) << 4 | u32::from(cond)
    }

    /// Type 34: `dreg = IO(addr)` / `IO(addr) = dreg`.
    pub fn io(dreg: Reg, addr: u16, write: bool) -> u32 {
        let a = u32::from(addr);
        0x06_8000
            | (a >> 8 & 3) << 13
            | u32::from(write) << 12
            | (a & 0xFF) << 4
            | u32::from(dreg.code)
    }

    /// Type 35: `dreg = REG(addr)` / `REG(addr) = dreg`.
    pub fn sysreg(dreg: Reg, addr: u8, write: bool) -> u32 {
        0x06_0000 | u32::from(write) << 12 | u32::from(addr) << 4 | u32::from(dreg.code)
    }

    /// Type 20: `RTI`.
    pub const RTI: u32 = 0x0A_40F0;

    /// Type 9: `AR = AR + AY0`.
    pub fn inc_ar() -> u32 {
        0x20_0000 | 0x13 << 13 | 2 << 8 | u32::from(TRUE)
    }
}

/// `SplitMix64`.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A bus whose answers are a deterministic function of the order of the requests, so
/// two cores that behave identically see identical buses. Everything written is
/// logged.
#[derive(Debug, Clone)]
struct TestBus {
    rng: Rng,
    log: Vec<(u8, u32, u32)>,
    cycle: u64,
}

impl TestBus {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng(seed ^ 0x5EED),
            log: Vec::new(),
            cycle: 0,
        }
    }
}

impl Bus for TestBus {
    fn ext_read(&mut self, addr: u32, access: Access) -> ExtRead {
        self.log.push((0, addr, access as u32));
        ExtRead {
            value: self.rng.next() as u32 & 0xFF_FFFF,
            waits: self.rng.below(3) as u32,
        }
    }

    fn ext_write(&mut self, addr: u32, value: u32, _: Access) -> u32 {
        self.log.push((1, addr, value));
        self.rng.below(2) as u32
    }

    fn io_read(&mut self, page: u8, addr: u16) -> u16 {
        self.log
            .push((2, u32::from(page) << 16 | u32::from(addr), 0));
        self.rng.next() as u16
    }

    fn io_write(&mut self, page: u8, addr: u16, value: u16) {
        self.log
            .push((3, u32::from(page) << 16 | u32::from(addr), u32::from(value)));
    }

    fn sysreg_read(&mut self, addr: u8) -> u16 {
        self.log.push((4, u32::from(addr), 0));
        self.rng.next() as u16
    }

    fn sysreg_write(&mut self, addr: u8, value: u16) {
        self.log.push((5, u32::from(addr), u32::from(value)));
    }

    fn pf_inputs(&mut self) -> u16 {
        self.rng.next() as u16
    }

    fn fast_at(&mut self, cycle: u64) {
        self.cycle = cycle;
        self.log.push((6, 0, cycle as u32));
    }

    fn fast_sync(&mut self) -> (u16, u64) {
        let bits = if self.rng.below(4) == 0 {
            (1u16 << (4 + self.rng.below(12))) & 0xFFF0
        } else {
            0
        };
        let lim = if self.rng.below(2) == 0 {
            u64::MAX
        } else {
            self.cycle + 1 + self.rng.below(200)
        };
        (bits, lim)
    }
}

fn translating(image: &[u32; INTERNAL_WORDS]) -> Core {
    let mut c = Core::new(image);
    c.set_jit(true);
    c.set_jit_config(JitConfig { hot: 1, sync: true });
    c
}

fn interpreting(image: &[u32; INTERNAL_WORDS]) -> Core {
    let mut c = Core::new(image);
    c.set_jit(false);
    c
}

/// Runs both cores in lock-step for `runs` calls of `run_fast` with random limits,
/// comparing the results, the buses and (every `check` runs and at the end) the
/// whole state. Returns the instructions the translating core ran in compiled code.
fn lockstep(a: &mut Core, b: &mut Core, seed: u64, runs: usize, check: usize) -> u64 {
    let mut rng = Rng(seed);
    let (mut bus_a, mut bus_b) = (TestBus::new(seed), TestBus::new(seed));
    for i in 0..runs {
        let lim = a.cycles() + 1 + rng.below(600);
        let start = (a.cycles(), a.pc());
        let ea = a.run_fast(&mut bus_a, lim);
        let eb = b.run_fast(&mut bus_b, lim);
        assert_eq!(ea, eb, "seed {seed}: run {i} ended differently");
        assert_eq!(
            bus_a.log, bus_b.log,
            "seed {seed}: run {i}: bus traffic differs"
        );
        if (i + 1) % check == 0 || i + 1 == runs {
            let (fa, fb) = (a.state_fingerprint(), b.state_fingerprint());
            assert!(
                fa == fb,
                "seed {seed}: run {i} from {start:?} to {lim} ({ea:?}): state differs: {}",
                first_difference(&fa, &fb)
            );
        }
        if ea == FastExit::Idle {
            // Wake both with the same interrupt.
            let bit = 1u16 << (4 + rng.below(12));
            a.raise_irq(bit);
            b.raise_irq(bit);
        }
    }
    b.jit_stats().instructions
}

/// A random image: random words everywhere, with the code area biased towards the
/// instruction types the translator implements.
fn random_image(seed: u64) -> Box<[u32; INTERNAL_WORDS]> {
    let mut rng = Rng(seed.wrapping_mul(7919));
    let mut image = Box::new([0u32; INTERNAL_WORDS]);
    for w in image.iter_mut() {
        *w = rng.next() as u32 & 0xFF_FFFF;
    }
    // Common shapes: register loads, moves, ALU/MAC, DM accesses through DAGs and
    // direct addresses, conditional jumps backwards and forwards, I/O and
    // system-register accesses (compiled as calls into the interpreter's bus path).
    for a in 0..0x400 {
        let r = rng.next() as u32;
        image[a] = match rng.below(10) {
            0 => 0x40_0000 | (r & 0xFFFF) << 4 | (r >> 16) & 0xF, // dreg = imm16
            1 => 0x30_0000 | (r & 0xFFFF) << 4 | (r >> 16) & 0xF, // DAG reg = imm16
            2 => 0x0D_0000 | (r & 0xFFF),                         // reg = reg
            3 => 0x20_0000 | (r & 0x1F_FFFF),                     // compute / multifunction
            4 => 0x60_0000 | (r & 0x1F_FFFF),                     // DM ↔ dreg via DAG
            5 => 0x80_0000 | (r & 0x7F_FFFF),                     // dual reads / multifunction
            6 => 0x18_0000 | (r & 0x3FFF) << 4 | 0xF,             // conditional jumps
            7 => 0x06_0000 | (r & 0xFFFF),                        // I/O, system registers
            _ => r & 0xFF_FFFF,
        };
    }
    image
}

/// Random programs: translated execution leaves exactly the interpreter's state.
#[test]
fn random_programs_match_the_interpreter() {
    let seeds = if cfg!(debug_assertions) { 12 } else { 200 };
    let mut compiled = 0;
    for seed in 0..seeds {
        let image = random_image(seed);
        let (mut a, mut b) = (interpreting(&image), translating(&image));
        compiled += lockstep(&mut a, &mut b, seed, 60, 10);
    }
    eprintln!("compiled instructions: {compiled}");
    assert!(compiled > 0, "no compiled code ran");
}

/// The same with registers that make loops, delayed branches and memory traffic
/// likelier (DAG lengths 0, modifiers ±1).
#[test]
fn random_programs_with_tame_dags_match_the_interpreter() {
    let seeds = if cfg!(debug_assertions) { 8 } else { 100 };
    let mut compiled = 0;
    for seed in 1000..1000 + seeds {
        let image = random_image(seed);
        let (mut a, mut b) = (interpreting(&image), translating(&image));
        for c in [&mut a, &mut b] {
            let d = c.dag_mut();
            for n in 0..8 {
                d.l[n] = 0;
                d.m[n] = if n % 2 == 0 { 1 } else { 0xFFFF };
                d.i[n] = 0xC000 + 0x100 * n as u16;
            }
        }
        compiled += lockstep(&mut a, &mut b, seed, 60, 10);
    }
    eprintln!("compiled instructions: {compiled}");
    assert!(compiled > 0, "no compiled code ran");
}

/// A PC hook acts identically in the exact engine, the fast interpreter and compiled
/// code: here one rewrites AX1 before the instruction that copies it, and another
/// skips an instruction outright.
#[test]
fn pc_hooks_act_identically_in_every_engine() {
    let mut image = Box::new([0u32; INTERNAL_WORDS]);
    let prog = [
        asm::imm(names::AY0, 1),         // 0
        asm::imm(names::AR, 0),          // 1
        asm::imm(names::CNTR, 50),       // 2
        asm::imm(names::AX1, 7),         // 3
        asm::mv(names::AY1, names::AX1), // 4  hooked: AX1 = AR + 0x100 first
        asm::inc_ar(),                   // 5  AR = AR + AY0
        asm::imm(names::AX0, 0x55),      // 6  hooked: skipped
        asm::jump(-4, asm::NOT_CE),      // 7  IF NOT CE JUMP 3
        asm::jump(0, asm::TRUE),         // 8  spin
    ];
    image[..prog.len()].copy_from_slice(&prog);

    let install = |c: &mut Core| {
        let calls = Arc::new(AtomicU32::new(0));
        let skips = Arc::new(AtomicU32::new(0));
        let n = Arc::clone(&calls);
        c.add_hook(
            4,
            Box::new(move |core: &mut Core| {
                n.fetch_add(1, Ordering::Relaxed);
                let ar = core.reg(names::AR);
                core.set_reg(names::AX1, ar.wrapping_add(0x100));
                HookAction::Continue
            }),
        );
        let s = Arc::clone(&skips);
        c.add_hook(
            6,
            Box::new(move |_: &mut Core| {
                s.fetch_add(1, Ordering::Relaxed);
                HookAction::Skip
            }),
        );
        (calls, skips)
    };

    let mut a = interpreting(&image);
    let mut b = translating(&image);
    let mut exact = Core::new(&image);
    let counts = [install(&mut a), install(&mut b), install(&mut exact)];

    let (mut bus_a, mut bus_b) = (TestBus::new(1), TestBus::new(1));
    for _ in 0..40 {
        let lim = a.cycles() + 37;
        assert_eq!(a.run_fast(&mut bus_a, lim), b.run_fast(&mut bus_b, lim));
        assert_eq!(a.state_fingerprint(), b.state_fingerprint());
    }
    exact.run(&mut NullBus, 1500);

    for c in [&a, &b, &exact] {
        assert_eq!(c.pc(), 8, "every engine reached the spin");
        // The hook's value went through AY1; the skipped load never happened.
        assert_eq!(c.reg(names::AR), 50);
        assert_eq!(c.reg(names::AY1), 49 + 0x100);
        assert_eq!(c.reg(names::AX0), 0);
    }
    for (calls, skips) in &counts {
        assert_eq!(calls.load(Ordering::Relaxed), 50);
        assert_eq!(skips.load(Ordering::Relaxed), 50);
    }
    assert!(b.jit_stats().instructions > 0, "no compiled code ran");

    // Removing a hook takes effect in compiled code too.
    assert!(a.remove_hook(6));
    assert!(b.remove_hook(6));
    a.set_pc(0);
    b.set_pc(0);
    for _ in 0..40 {
        let lim = a.cycles() + 37;
        assert_eq!(a.run_fast(&mut bus_a, lim), b.run_fast(&mut bus_b, lim));
        assert_eq!(a.state_fingerprint(), b.state_fingerprint());
    }
    assert_eq!(b.reg(names::AX0), 0x55);
    assert_eq!(b.pc(), 8);
}

/// I/O and system-register accesses in compiled code go through the interpreter's bus
/// path: the same traffic, the same cycles, and an interrupt the bus raises during the
/// access is taken right after it, as by the interpreter.
#[test]
fn bus_accesses_in_compiled_code_match_the_interpreter() {
    let mut image = Box::new([0u32; INTERNAL_WORDS]);
    let prog = [
        asm::imm(names::IMASK, 0xFFF0),       // 0
        asm::imm(names::ICNTL, 1 << 5),       // 1  GIE
        asm::imm(names::IOPG, 2),             // 2
        asm::imm(names::AY0, 1),              // 3
        asm::io(names::AR, 0x203, false),     // 4  AR = IO(0x203)
        asm::io(names::AR, 0x005, true),      // 5  IO(0x005) = AR
        asm::inc_ar(),                        // 6
        asm::sysreg(names::AX0, 0x30, false), // 7  AX0 = REG(0x30)
        asm::sysreg(names::AX0, 0x31, true),  // 8  REG(0x31) = AX0
        asm::sysreg(names::AX1, 0x0F, true),  // 9  CACTL = AX1
        asm::imm(names::AX1, 0),              // 10
        asm::sysreg(names::AX1, 0x02, true),  // 11 B2 = AX1
        asm::jump(-8, asm::TRUE),             // 12 to 4
    ];
    image[..prog.len()].copy_from_slice(&prog);
    // Interrupts 4–15 return at once.
    for n in 4..16 {
        image[0x20 * n] = asm::RTI;
    }
    for seed in 0..16 {
        let (mut a, mut b) = (interpreting(&image), translating(&image));
        lockstep(&mut a, &mut b, seed, 200, 1);
        assert!(b.jit_stats().instructions > 0, "no compiled code ran");
        assert!(a.stats().interrupts > 0, "no interrupt was taken");
    }
}

/// Stores into code discard the compiled code built from it.
#[test]
fn self_modifying_code_is_retranslated() {
    let mut image = Box::new([0u32; INTERNAL_WORDS]);
    let prog = [
        asm::imm(names::AX0, 1),
        asm::imm(names::AX1, 2),
        asm::imm(names::AX0, 3),
        asm::jump(-3, asm::TRUE),
    ];
    image[..prog.len()].copy_from_slice(&prog);
    let mut a = interpreting(&image);
    let mut b = translating(&image);
    let (mut bus_a, mut bus_b) = (TestBus::new(2), TestBus::new(2));
    for i in 0..40u16 {
        let lim = a.cycles() + 50;
        assert_eq!(a.run_fast(&mut bus_a, lim), b.run_fast(&mut bus_b, lim));
        assert!(a.state_fingerprint() == b.state_fingerprint(), "run {i}");
        let w = asm::imm(names::AX0, 0x10 + i);
        a.write_mem(2, w);
        b.write_mem(2, w);
    }
    assert!(b.jit_stats().invalidated > 0);
    assert!(b.jit_stats().instructions > 0);
}

/// The DSP firmware on a bus of random answers and interrupts: compiled code ends every
/// run where the interpreter does. Skipped without the private firmware files.
#[test]
fn firmware_matches_the_interpreter() {
    let Some(bytes) = bluebox_os::locate::read_private("dsp.syx") else {
        return;
    };
    let os = bluebox_os::DspOs::parse(&bytes).expect("syx");
    let image = bluebox_os::boot::BootImage::parse(&os.image).expect("boot stream");
    let runs = if cfg!(debug_assertions) { 300 } else { 6000 };
    for seed in [1, 2] {
        let (mut a, mut b) = (interpreting(&image.memory), translating(&image.memory));
        let compiled = lockstep(&mut a, &mut b, seed, runs, 5);
        eprintln!("seed {seed}: compiled instructions {compiled}");
        assert!(compiled > 0, "no compiled code ran");
    }
}

/// Where two state dumps part: every differing field, with some context.
fn first_difference(a: &str, b: &str) -> String {
    let (ta, tb): (Vec<&str>, Vec<&str>) = (a.split(", ").collect(), b.split(", ").collect());
    let mut out = String::new();
    for (k, (x, y)) in ta.iter().zip(&tb).enumerate() {
        if x != y {
            let ctx = ta[k.saturating_sub(2)..k].join(", ");
            let _ = write!(out, "\n  [{ctx}] interpreter {x} / translated {y}");
            if out.len() > 3000 {
                break;
            }
        }
    }
    out
}
