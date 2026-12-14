//! The three engines (cycle-exact [`Core::step`], the fast interpreter and compiled code)
//! must agree on what straight-line code computes. Random blocks of computations,
//! shifts, divisions and internal data-memory traffic (fixed seeds) end in IDLE; every
//! engine runs them to the IDLE and the architectural state is compared.

// Random fields are cut from a 64-bit generator.
#![allow(clippy::cast_possible_truncation)]

use adsp219x::core::{Core, FastExit, INTERNAL_WORDS, JitConfig, NullBus, names};

/// `SplitMix64`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

const IDLE: u32 = 0x02_0000;
const LEN: usize = 96;

fn block(seed: u64) -> Box<[u32; INTERNAL_WORDS]> {
    let mut rng = Rng(seed ^ 0xB10C);
    let mut image: Box<[u32; INTERNAL_WORDS]> = vec![0u32; INTERNAL_WORDS]
        .into_boxed_slice()
        .try_into()
        .expect("invariant: the vector has INTERNAL_WORDS elements");
    // Data in the 16-bit blocks.
    for w in &mut image[0x8000..] {
        *w = rng.next() as u32 & 0xFFFF;
    }
    let mut code = Vec::new();
    // DAG set-up: I in the 16-bit blocks, small modifiers, linear buffers.
    for k in 0..8u32 {
        let (g, c) = if k < 4 {
            (0x50_0000, k)
        } else {
            (0x30_0000, k - 4)
        };
        code.push(g | (0x9000 + 0x400 * k) << 4 | c); // Ik
        code.push(g | ((rng.next() as u32 % 5).wrapping_sub(2) & 0xFFFF) << 4 | (c + 4)); // Mk
    }
    while code.len() < LEN {
        let r = rng.next() as u32;
        code.push(match rng.next() % 12 {
            0 | 1 => 0x40_0000 | (r & 0xFFFF) << 4 | (r >> 16) & 0xF, // dreg = imm
            2..=4 => 0x20_0000 | (r & 0x0F_FFFF),                     // type 8/9 compute
            5 => 0x14_0000 | (r & 0xFFFF),                            // shift, dreg = dreg
            6 => 0x0F_0000 | (r & 0x7FFF),                            // immediate shift
            7 => 0x0E_0000 | (r & 0xFFFF),                            // conditional shift
            8 => 0x60_0000 | (r & 0x1F_FFFF),                         // compute, DM via DAG
            9 => 0xC0_0000 | (r & 0x3F_FFFF),                         // dual read
            10 => {
                [0x03_D000, 0x03_8000, 0x03_0000, 0x03_4000][(r & 3) as usize]
                    | (r >> 8 & 0x1F) << 8
            } // DIVQ/DIVS/SAT
            _ => 0x12_0000 | (r & 0x1_FFFF),                          // shift, DM via DAG
        });
    }
    code.push(IDLE);
    image[..code.len()].copy_from_slice(&code);
    image
}

fn state(c: &Core) -> String {
    format!(
        "pc {:#x} astat {:#x} mstat {:#x} instr {}\n{:?}\n{:?}\n{:?}\n{:?}\n{:?}",
        c.pc(),
        c.reg(names::ASTAT),
        c.reg(names::MSTAT),
        c.stats().instructions,
        c.regs_bank(false),
        c.regs_bank(true),
        c.dag_bank(false),
        c.reg(names::PX),
        &c.mem()[0x8000..],
    )
}

#[test]
fn straight_line_blocks_agree_in_every_engine() {
    let seeds = if cfg!(debug_assertions) { 2 } else { 150 };
    for seed in 0..seeds {
        let image = block(seed);

        let mut exact = Core::new(&image);
        while !exact.is_idle() {
            exact.step(&mut NullBus);
            assert!(exact.cycles() < 10_000, "seed {seed}: no IDLE");
        }

        let mut fast = Core::new(&image);
        fast.set_jit(false);
        assert_eq!(fast.run_fast(&mut NullBus, 10_000), FastExit::Idle);

        let mut jit = Core::new(&image);
        jit.set_jit_config(JitConfig { hot: 1, sync: true });
        assert_eq!(jit.run_fast(&mut NullBus, 10_000), FastExit::Idle);

        let want = state(&exact);
        assert_eq!(state(&fast), want, "seed {seed}: fast interpreter differs");
        assert_eq!(state(&jit), want, "seed {seed}: compiled code differs");
    }
}

/// The blocks are not trivial: they compute, and they write memory.
#[test]
fn straight_line_blocks_do_work() {
    let image = block(1);
    let mut c = Core::new(&image);
    c.run_fast(&mut NullBus, 10_000);
    assert_eq!(c.stats().instructions, LEN as u64 + 1);
    let changed = (0x8000..INTERNAL_WORDS)
        .filter(|&a| c.mem()[a] != image[a])
        .count();
    assert!(changed > 0);
    assert_ne!(c.regs_bank(false).ar, 0);
}
