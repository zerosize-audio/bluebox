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

    /// Type 9: `AR = AR - AY0` (sets the flags the conditions below test).
    pub fn dec_ar() -> u32 {
        0x20_0000 | 0x17 << 13 | 2 << 8 | u32::from(TRUE)
    }

    pub const EQ: u8 = 0x0;
    pub const NE: u8 = 0x1;
    pub const LT: u8 = 0x4;

    /// Type 10a: `CALL pc+off` (`delayed`: with two delay slots).
    #[allow(clippy::cast_sign_loss)]
    pub fn call(off: i32, delayed: bool) -> u32 {
        let o = off as u32 & 0xFFFF;
        0x10_0000 | 0b11 << 18 | (o & 0x3FFF) << 4 | (o >> 14) | 1 << 2 | u32::from(delayed) << 3
    }

    /// Type 20: `[IF cond] RTS`.
    pub fn rts(cond: u8) -> u32 {
        0x0A_0000 | u32::from(cond) << 4
    }

    /// Type 19: `[IF cond] JUMP (Ii)` / `CALL (Ii)`.
    pub fn jump_i(i: u8, cond: u8, call: bool) -> u32 {
        0x0B_0000
            | u32::from(i >> 2) << 13
            | u32::from(i & 3) << 2
            | u32::from(cond) << 4
            | u32::from(call) << 14
    }

    /// Type 18: `ENA`/`DIS` of the mode bit at `k` (5 = `SEC_REG`).
    pub fn mode(k: u32, on: bool) -> u32 {
        0x0C_0000 | (0b10 | u32::from(on)) << (14 - 2 * k)
    }

    /// Type 30: `NOP`.
    pub const NOP: u32 = 0;

    /// Type 20: `IF cond RTI`.
    pub fn rti(cond: u8) -> u32 {
        0x0A_4000 | u32::from(cond) << 4
    }

    /// Type 11: `DO pc+off UNTIL term` (the loop's last instruction at pc+off).
    pub fn do_until(off: u16, term: u8) -> u32 {
        0x16_0000 | u32::from(off & 0xFFF) << 4 | u32::from(term)
    }

    pub const FOREVER: u8 = 0xF;
    pub const GE: u8 = 0x5;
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

/// The offset of a relative branch at `from` to `to`.
fn rel(to: usize, from: usize) -> i32 {
    i32::try_from(to).expect("address") - i32::try_from(from).expect("address")
}

/// A random program made of subroutines: relative CALLs (some delayed), CALLs and
/// JUMPs through I registers, conditional and unconditional RTS, nesting deeper than
/// the translator's return prediction, a recursion that overflows the PC stack now and
/// then, register-bank switches, I/O whose bus sync raises interrupts in the middle of
/// compiled code, and service routines that call subroutines and return with RTI.
fn call_image(seed: u64) -> Box<[u32; INTERNAL_WORDS]> {
    const SUBS: usize = 14;
    const SUB0: usize = 0x400;
    const SUB_LEN: usize = 0x30;
    let mut rng = Rng(seed.wrapping_mul(0x2545_F491) ^ 0xCA11);
    let mut image = Box::new([0u32; INTERNAL_WORDS]);
    let sub = |k: usize| SUB0 + k * SUB_LEN;
    let filler = |rng: &mut Rng| -> u32 {
        let r = rng.next() as u16;
        match rng.below(8) {
            0 => asm::imm(names::AY0, r & 3 | 1),
            1 => asm::inc_ar(),
            2 => asm::dec_ar(),
            3 => asm::imm(names::AX0, r),
            4 => asm::mv(names::AX1, names::AR),
            5 => asm::io(names::AX0, 0x200 | (r & 0xFF), r & 0x100 != 0),
            6 => asm::imm(names::AR, r & 7),
            _ => asm::NOP,
        }
    };
    // One routine body from `start` up to `end` (exclusive): random statements, calls
    // to later subroutines only (so every call returns), forward jumps.
    let body =
        |rng: &mut Rng, image: &mut [u32; INTERNAL_WORDS], start: usize, end: usize, k: usize| {
            let mut a = start;
            while a + 4 < end {
                let callee = k + 1 + rng.below(4) as usize;
                let w = match rng.below(16) {
                    0 | 1 if callee < SUBS => asm::call(rel(sub(callee), a), rng.below(4) == 0),
                    2 if callee < SUBS => {
                        image[a] = asm::imm(names::I1, sub(callee) as u16);
                        a += 1;
                        asm::jump_i(1, asm::TRUE, true)
                    }
                    3 => {
                        // Computed forward jump within the routine.
                        let t = (a + 2 + rng.below(3) as usize).min(end - 2);
                        image[a] = asm::imm(names::I2, t as u16);
                        a += 1;
                        asm::jump_i(2, asm::TRUE, false)
                    }
                    4 if k < SUBS => asm::rts([asm::EQ, asm::NE, asm::LT][rng.below(3) as usize]),
                    5 => asm::jump(
                        1 + rng.below(3) as i32,
                        [asm::EQ, asm::NE][rng.below(2) as usize],
                    ),
                    6 if k < SUBS && rng.below(4) == 0 => {
                        // Recursion until AR < 0 (deep enough to overflow the stack
                        // when AR starts large).
                        image[a] = asm::dec_ar();
                        image[a + 1] = asm::jump(2, asm::LT);
                        a += 2;
                        asm::call(rel(sub(k), a), false)
                    }
                    7 => asm::mode(5, rng.below(2) == 0),
                    _ => filler(rng),
                };
                image[a] = w;
                a += 1;
            }
            a
        };
    // Main program: set-up, then a loop of random statements.
    // GIE, INE for odd seeds, and the PC stack level interrupt for every other pair.
    let icntl = 1 << 5 | u16::from(seed % 2 == 1) << 4 | u16::from(seed % 4 >= 2) << 10;
    let setup = [
        asm::imm(names::IMASK, 0xFFF0),
        asm::imm(names::ICNTL, icntl),
        asm::imm(names::IOPG, 2),
        asm::imm(names::AY0, 1),
    ];
    image[..setup.len()].copy_from_slice(&setup);
    let head = setup.len();
    let end = body(&mut rng, &mut image, head, 0x7E, SUBS);
    image[end] = asm::jump(rel(head, end), asm::TRUE);
    // Interrupt vectors 4–15: a few statements, maybe a call, then RTI.
    for n in 4..16 {
        let v = 0x20 * n;
        let mut a = v;
        if rng.below(2) == 0 {
            image[a] = asm::mode(5, true);
            a += 1;
        }
        if rng.below(2) == 0 {
            image[a] = asm::call(rel(sub(rng.below(SUBS as u64) as usize), a), false);
            a += 1;
        }
        image[a] = filler(&mut rng);
        // Sometimes a conditional RTI first (not taken: one more cycle, then on).
        if rng.below(2) == 0 {
            image[a + 1] = asm::rti([asm::EQ, asm::NE, asm::LT][rng.below(3) as usize]);
            a += 1;
        }
        image[a + 1] = asm::RTI;
    }
    for k in 0..SUBS {
        let end = body(&mut rng, &mut image, sub(k), sub(k + 1) - 1, k);
        image[end] = asm::rts(asm::TRUE);
    }
    image
}

/// Calls and returns in every pattern [`call_image`] makes: exits chained through
/// inline caches (static targets, returns, computed jumps) leave exactly the
/// interpreter's state.
#[test]
fn random_call_patterns_match_the_interpreter() {
    let seeds = if cfg!(debug_assertions) { 6 } else { 80 };
    let (mut compiled, mut chained, mut interrupts) = (0, 0, 0);
    for seed in 0..seeds {
        let image = call_image(seed);
        let (mut a, mut b) = (interpreting(&image), translating(&image));
        compiled += lockstep(&mut a, &mut b, seed, 120, 6);
        chained += b.jit_stats().chained;
        interrupts += a.stats().interrupts;
    }
    eprintln!("compiled {compiled}, chained {chained}, interrupts {interrupts}");
    assert!(compiled > 0 && chained > 0 && interrupts > 0);
}

/// A subroutine called from compiled code (through a chained exit) is rewritten, from
/// outside and by the program itself: no exit may chain into the discarded code.
#[test]
fn chained_targets_are_invalidated_with_their_code() {
    let mut image = Box::new([0u32; INTERNAL_WORDS]);
    // The main loop calls the subroutine at 0x100 (on a page of its own), which loads
    // AX0 and returns; every 8th pass the loop stores `AX0 = n` over it (AX1 << 8,
    // with AX1 = 0x40xx, is such a load).
    let prog = [
        asm::imm(names::AY0, 1),                         // 0
        asm::imm(names::AR, 0x4000),                     // 1
        asm::call(0x100 - 2, false),                     // 2
        asm::inc_ar(),                                   // 3
        asm::mv(names::AX1, names::AR),                  // 4
        asm::imm(names::AY1, 7),                         // 5
        0x20_0000 | 0x1C << 13 | 1 << 11 | 2 << 8 | 0xF, // 6  AR = AR AND AY1
        asm::jump(2, asm::NE),                           // 7
        0x90_1001,                                       // 8  DM(0x100) = AX1
        asm::mv(names::AR, names::AX1),                  // 9
        asm::jump(-8, asm::TRUE),                        // 10 to 2
    ];
    image[..prog.len()].copy_from_slice(&prog);
    image[0x100] = asm::imm(names::AX0, 0x11);
    image[0x101] = asm::rts(asm::TRUE);
    let mut a = interpreting(&image);
    let mut b = translating(&image);
    let (mut bus_a, mut bus_b) = (TestBus::new(3), TestBus::new(3));
    for i in 0..60u16 {
        let lim = a.cycles() + 40 + u64::from(i % 7) * 13;
        assert_eq!(a.run_fast(&mut bus_a, lim), b.run_fast(&mut bus_b, lim));
        assert!(
            a.state_fingerprint() == b.state_fingerprint(),
            "run {i}: {}",
            first_difference(&a.state_fingerprint(), &b.state_fingerprint())
        );
        if i % 3 == 0 {
            let w = asm::imm(names::AX0, 0x20 + i);
            a.write_mem(0x100, w);
            b.write_mem(0x100, w);
        }
    }
    assert!(b.jit_stats().invalidated > 0);
    assert!(b.jit_stats().chained > 0, "no exit chained");
    assert_eq!(b.reg(names::AX0), a.reg(names::AX0));
}

/// Instructions the interpreter executes for compiled code that go elsewhere (RTI from
/// service routines that switch register banks, possibly nested; `ASTAT` writes with
/// their latency read by the next condition) hand back to compiled code exactly where
/// the dispatcher would: computed jumps to many targets (through the per-address entry
/// table), returns into either bank, pending flag writes never stored over.
fn handback_image(seed: u64) -> Box<[u32; INTERNAL_WORDS]> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9) ^ 0x4A11);
    let mut image = Box::new([0u32; INTERNAL_WORDS]);
    let prog = [
        asm::imm(names::IMASK, 0xFFF0),
        asm::imm(
            names::ICNTL,
            if seed.is_multiple_of(2) {
                1 << 5
            } else {
                1 << 5 | 1 << 4
            },
        ),
        asm::imm(names::IOPG, 2),
        asm::imm(names::AY0, 1),
    ];
    image[..prog.len()].copy_from_slice(&prog);
    let head = prog.len();
    let mut a = head;
    // The loop: flags, a flag write with latency and its reader, a bank switch, I/O
    // (its bus sync raises interrupts), a computed jump to one of eight stubs that
    // come back.
    for k in 0..6u16 {
        image[a] = asm::inc_ar();
        image[a + 1] = asm::imm(names::ASTAT, rng.next() as u16 & 0xFF);
        image[a + 2] = asm::jump(2, [asm::EQ, asm::NE, asm::LT][usize::from(k % 3)]);
        image[a + 3] = asm::mv(names::AX1, names::AR);
        image[a + 4] = asm::mode(5, k % 2 == 0);
        image[a + 5] = asm::io(names::AX0, 0x200 | k, k % 2 == 1);
        // The stub comes back through I2 to the next group.
        image[a + 6] = asm::imm(names::I2, (a + 9) as u16);
        image[a + 7] = asm::imm(names::I1, 0x600 + 0x10 * (rng.below(8) as u16));
        image[a + 8] = asm::jump_i(1, asm::TRUE, false);
        a += 9;
    }
    image[a] = asm::jump(rel(head, a), asm::TRUE);
    for t in 0..8 {
        let b = 0x600 + 0x10 * t;
        image[b] = asm::dec_ar();
        image[b + 1] = if t % 2 == 0 {
            asm::mode(5, true)
        } else {
            asm::NOP
        };
        image[b + 2] = asm::jump_i(2, asm::TRUE, false);
    }
    // Interrupt vectors 4–15: switch banks, touch AR (and maybe the flags), RTI.
    for n in 4..16 {
        let v = 0x20 * n;
        image[v] = asm::mode(5, rng.below(2) == 0);
        image[v + 1] = asm::inc_ar();
        image[v + 2] = if rng.below(2) == 0 {
            asm::imm(names::ASTAT, rng.next() as u16 & 0xFF)
        } else {
            asm::NOP
        };
        image[v + 3] = asm::RTI;
    }
    image
}

#[test]
fn interpreted_transfers_hand_back_to_compiled_code_exactly() {
    let seeds = if cfg!(debug_assertions) { 6 } else { 60 };
    let (mut compiled, mut chained, mut interrupts) = (0, 0, 0);
    for seed in 0..seeds {
        let image = handback_image(seed);
        let (mut a, mut b) = (interpreting(&image), translating(&image));
        compiled += lockstep(&mut a, &mut b, seed, 150, 5);
        chained += b.jit_stats().chained;
        interrupts += a.stats().interrupts;
    }
    eprintln!("compiled {compiled}, chained {chained}, interrupts {interrupts}");
    assert!(compiled > 0 && chained > 0 && interrupts > 0);
}

/// The programs of [`call_image`] with PC hooks at random addresses (main loop,
/// service routines, subroutines) that let their instruction run or skip it, write
/// registers (`MSTAT` too, switching banks and modes), raise interrupts and store over
/// code (the same words: the compiled code is discarded): compiled code runs every hook where the interpreter does, leaves
/// after it when an interrupt can be taken, and hands the instruction to the
/// interpreter when a hook changed what the code was compiled for.
#[test]
#[allow(clippy::many_single_char_names)]
fn random_hooks_match_the_interpreter() {
    let seeds = if cfg!(debug_assertions) { 8 } else { 120 };
    let mut compiled = 0;
    let mut calls = 0;
    for seed in 0..seeds {
        let image = call_image(seed + 5000);
        let (mut a, mut b) = (interpreting(&image), translating(&image));
        let count = [Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0))];
        let mut rng = Rng(seed ^ 0x400C);
        for _ in 0..48 {
            let pc = match rng.below(3) {
                0 => 4 + rng.below(0x7A),
                1 => 0x80 + 0x20 * rng.below(12) + rng.below(4),
                _ => 0x400 + rng.below(0x2A0),
            } as u32;
            let key = rng.next();
            for (c, n) in [(&mut a, &count[0]), (&mut b, &count[1])] {
                let mut r = Rng(key);
                let n = Arc::clone(n);
                c.add_hook(
                    pc,
                    Box::new(move |core: &mut Core| {
                        n.fetch_add(1, Ordering::Relaxed);
                        let x = r.next();
                        let v = (x >> 8) as u16;
                        match x % 16 {
                            0 | 1 => core.set_reg(names::AR, v),
                            2 => core.raise_irq(1 << (4 + v % 12)),
                            3 => core.set_reg(names::MSTAT, v & 0x7F),
                            4 => {
                                let a = usize::from(v % 0x700);
                                let w = core.mem()[a];
                                core.write_mem(a as u16, w);
                            }
                            5 => core.regs_mut().ax0 = v,
                            6 => core.dag_mut().i[usize::from(v % 8)] = v,
                            7 => core.set_reg(names::ASTAT, v & 0xFF),
                            _ => {}
                        }
                        if x >> 60 < 5 {
                            HookAction::Skip
                        } else {
                            HookAction::Continue
                        }
                    }),
                );
            }
        }
        compiled += lockstep(&mut a, &mut b, seed, 60, 5);
        let (ca, cb) = (
            count[0].load(Ordering::Relaxed),
            count[1].load(Ordering::Relaxed),
        );
        assert_eq!(ca, cb, "seed {seed}: hook calls differ");
        calls += cb;
    }
    eprintln!("compiled instructions: {compiled}, hook calls {calls}");
    assert!(compiled > 0 && calls > 0);
}

/// Nested DO loops of every kind: counted (counts 0, 1 and more), endless,
/// condition-terminated, short ones with their first-pass refill, ending on a jump.
fn loop_image(seed: u64) -> Box<[u32; INTERNAL_WORDS]> {
    let mut rng = Rng(seed.wrapping_mul(0x51_7CC1) ^ 0x100F);
    let mut image = Box::new([0u32; INTERNAL_WORDS]);
    let mut code: Vec<u32> = vec![
        asm::imm(names::AY0, 1),
        asm::imm(names::AR, rng.below(40) as u16),
    ];
    let head = code.len();
    // A body statement (flags for the conditions).
    let stmt = |rng: &mut Rng| match rng.below(6) {
        0 => asm::inc_ar(),
        1 => asm::dec_ar(),
        2 => asm::NOP,
        3 => asm::imm(names::AX0, rng.next() as u16),
        _ => asm::mv(names::AX1, names::AR),
    };
    for _ in 0..6 {
        code.push(asm::imm(names::CNTR, rng.below(3) as u16 + 2));
        let start = code.len();
        code.push(0);
        code.push(stmt(&mut rng));
        // The inner loop: counted, condition-terminated or (rarely) endless.
        let len = 1 + rng.below(4) as u16;
        let term = match rng.below(8) {
            0 => asm::GE,
            1 => asm::EQ,
            2 if seed.is_multiple_of(3) => asm::FOREVER,
            _ => asm::NOT_CE,
        };
        code.push(asm::imm(
            names::CNTR,
            [0, 1, 2, 3, 7][rng.below(5) as usize],
        ));
        code.push(asm::do_until(len, term));
        for _ in 0..len {
            code.push(stmt(&mut rng));
        }
        if rng.below(3) == 0 {
            // The outer loop ends on a conditional jump.
            code.push(asm::jump(1, asm::EQ));
        } else {
            code.push(stmt(&mut rng));
        }
        let end = code.len() - 1;
        code[start] = asm::do_until(u16::try_from(end - start).expect("short"), asm::NOT_CE);
    }
    let end = code.len();
    code.push(asm::jump(rel(head, end), asm::TRUE));
    image[..code.len()].copy_from_slice(&code);
    image
}

/// [`loop_image`]: the loop-end test in compiled code matches the interpreter's.
#[test]
fn do_loops_match_the_interpreter() {
    let seeds = if cfg!(debug_assertions) { 10 } else { 150 };
    let mut compiled = 0;
    for seed in 0..seeds {
        let image = loop_image(seed);
        let (mut a, mut b) = (interpreting(&image), translating(&image));
        compiled += lockstep(&mut a, &mut b, seed, 80, 4);
    }
    eprintln!("compiled instructions: {compiled}");
    assert!(compiled > 0, "no compiled code ran");
}

/// Compiling on the worker thread changes when compiled code starts running, never what
/// it computes: the loop programs, run until the background compiler has delivered
/// code, end in the interpreter's state.
#[test]
fn background_compilation_matches_the_interpreter() {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    for seed in 0..3 {
        let image = loop_image(seed);
        let mut a = interpreting(&image);
        let mut b = Core::new(&image);
        b.set_jit_config(JitConfig {
            hot: 1,
            sync: false,
        });
        assert!(b.jit_enabled());
        let mut rng = Rng(seed);
        let (mut bus_a, mut bus_b) = (TestBus::new(seed), TestBus::new(seed));
        let mut runs = 0;
        while runs < 50 || (b.jit_stats().instructions == 0 && std::time::Instant::now() < deadline)
        {
            let lim = a.cycles() + 1 + rng.below(600);
            assert_eq!(a.run_fast(&mut bus_a, lim), b.run_fast(&mut bus_b, lim));
            runs += 1;
        }
        assert_eq!(bus_a.log, bus_b.log, "seed {seed}: bus traffic differs");
        let (fa, fb) = (a.state_fingerprint(), b.state_fingerprint());
        assert!(fa == fb, "seed {seed}: {}", first_difference(&fa, &fb));
        let st = b.jit_stats();
        assert!(
            st.compiled > 0 && st.instructions > 0,
            "seed {seed}: {st:?}"
        );
    }
}

/// Turning translation off, reconfiguring it or replacing memory drops compiled code.
#[test]
fn jit_switches_and_statistics() {
    let image = loop_image(3);
    let mut c = translating(&image);
    assert!(c.jit_enabled());
    let mut bus = TestBus::new(3);
    for _ in 0..20 {
        let lim = c.cycles() + 500;
        c.run_fast(&mut bus, lim);
    }
    let st = c.jit_stats();
    assert!(st.compiled > 0 && st.calls > 0 && st.instructions > 0);
    assert!(st.code_bytes > 0 && st.translated > 0);
    assert_eq!(st.resets, 0);

    // New memory: everything compiled goes.
    c.load_internal(&image);
    assert_eq!(c.jit_stats().resets, 1);
    // Nothing compiled since: a second load has nothing to drop.
    c.load_internal(&image);
    assert_eq!(c.jit_stats().resets, 1);

    c.set_jit(false);
    assert!(!c.jit_enabled());
    let before = c.jit_stats();
    c.set_pc(0);
    for _ in 0..5 {
        let lim = c.cycles() + 500;
        c.run_fast(&mut bus, lim);
    }
    assert_eq!(c.jit_stats(), before, "no compiled code runs while off");
    c.set_jit(true);
    assert!(c.jit_enabled());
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
