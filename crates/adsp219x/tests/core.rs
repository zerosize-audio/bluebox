//! Core execution tests: hand-assembled micro-programs checking sequencing, cycle counts,
//! addressing, register banking, effect latencies and interrupts against the ISR/HWR.

// Instruction words are assembled from bit fields; narrowing casts are the point.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use std::collections::HashMap;
use std::time::Instant;

use adsp219x::core::{
    Bus, Core, Event, INTERNAL_WORDS, IrqLines, NullBus, cactl, icntl, names::*, sstat,
};
use adsp219x::units::{Astat, Mstat};
use bluebox_os::{DspOs, boot::BootImage};

/// A tiny assembler: one function per instruction type used here (ISR ch. 8).
mod asm {
    use adsp219x::Reg;

    pub const NOP: u32 = 0;
    pub const TRUE: u8 = 0xF;
    pub const EQ: u8 = 0x0;
    pub const CE: u8 = 0xE;
    pub const NOT_CE: u8 = 0xE;
    pub const FOREVER: u8 = 0xF;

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

    /// Type 10: `[IF cond] JUMP pc+off [(DB)]`.
    pub fn jump(off: i32, cond: u8, db: bool) -> u32 {
        0x10_0000 | (0b100 | u32::from(db)) << 17 | (off as u32 & 0x1FFF) << 4 | u32::from(cond)
    }

    /// Type 10a: `CALL pc+off [(DB)]`.
    pub fn call(off: i32, db: bool) -> u32 {
        let o = off as u32 & 0xFFFF;
        0x10_0000 | 0b11 << 18 | (o & 0x3FFF) << 4 | o >> 14 | 1 << 2 | u32::from(db) << 3
    }

    /// Type 36: `[IF cond] LJUMP/LCALL addr24` (two words).
    pub fn long(addr: u32, cond: u8, call: bool) -> [u32; 2] {
        [
            0x05_0000 | u32::from(call) << 12 | (addr >> 16 & 0xFF) << 4 | u32::from(cond),
            (addr & 0xFFFF) << 4,
        ]
    }

    /// Type 19: `[IF cond] JUMP/CALL (Ii) [(DB)]`.
    pub fn jump_ind(i: u8, cond: u8, call: bool, db: bool) -> u32 {
        0x0B_0000
            | u32::from(db) << 15
            | u32::from(call) << 14
            | u32::from(i >= 4) << 13
            | u32::from(cond) << 4
            | u32::from(i & 3) << 2
    }

    /// Type 20: `[IF cond] RTS/RTI [(DB)]`.
    pub fn ret(rti: bool, cond: u8, db: bool) -> u32 {
        0x0A_0000 | u32::from(db) << 15 | u32::from(rti) << 14 | u32::from(cond) << 4
    }

    /// Type 11: `DO pc+off UNTIL term`.
    pub fn do_until(off: u16, term: u8) -> u32 {
        0x16_0000 | u32::from(off) << 4 | u32::from(term)
    }

    /// Type 9: `[IF cond] AR|AF = <alu amf> xop, yop`.
    pub fn alu(amf: u8, af: bool, xop: u8, yop: u8, cond: u8) -> u32 {
        0x20_0000
            | u32::from(af) << 18
            | u32::from(amf) << 13
            | u32::from(yop) << 11
            | u32::from(xop) << 8
            | u32::from(cond)
    }

    /// `[IF cond] AR = AR + AY0`.
    pub fn inc_ar(cond: u8) -> u32 {
        alu(0x13, false, 2, 0, cond)
    }

    /// Type 18: ENA/DIS. Fields: 0 TI, 1 MM, 2 AS, 3 OL, 4 BR, 5 SR, 6 SD, 7 INT.
    pub fn mode(fields: &[(usize, bool)]) -> u32 {
        fields.iter().fold(0x0C_0000, |w, &(k, on)| {
            w | (0b10 | u32::from(on)) << (14 - 2 * k)
        })
    }

    /// Type 4 without computation: `dreg = DM(Ii += Mm)` or `DM(Ii += Mm) = dreg`.
    pub fn dm(dreg: u8, write: bool, i: u8, m: u8) -> u32 {
        0x60_0000
            | u32::from(i >= 4) << 20
            | u32::from(write) << 19
            | u32::from(dreg) << 4
            | u32::from(i & 3) << 2
            | u32::from(m & 3)
    }

    /// Type 32: any register ↔ `DM|PM(Ii += Mm)` (`update`) or `(Ii + Mm)`.
    pub fn reg_mem(r: Reg, i: u8, m: u8, pm: bool, write: bool, update: bool) -> u32 {
        0x15_0000
            | u32::from(pm) << 15
            | u32::from(update) << 14
            | u32::from(i >= 4) << 13
            | u32::from(write) << 12
            | u32::from(r.group) << 8
            | u32::from(r.code) << 4
            | u32::from(i & 3) << 2
            | u32::from(m & 3)
    }

    /// Type 1: `AX0|AX1|MX0|MX1 = DM(I0-3 += M0-3), AY0|AY1|MY0|MY1 = PM(I4-7 += M4-7)`.
    pub fn dual(dm_dst: u8, pm_dst: u8, dm_i: u8, dm_m: u8, pm_i: u8, pm_m: u8) -> u32 {
        0xC0_0000
            | u32::from(pm_dst) << 20
            | u32::from(dm_dst) << 18
            | u32::from(pm_i & 3) << 6
            | u32::from(pm_m & 3) << 4
            | u32::from(dm_i & 3) << 2
            | u32::from(dm_m & 3)
    }

    /// Type 3: `DM(addr16) = dreg` or `dreg = DM(addr16)`.
    pub fn dm_direct(dreg: u8, addr: u16, write: bool) -> u32 {
        0x80_0000 | u32::from(write) << 20 | u32::from(addr) << 4 | u32::from(dreg)
    }

    /// Type 35: `REG(addr) = dreg` / `dreg = REG(addr)`.
    pub fn sysreg(dreg: u8, addr: u8, write: bool) -> u32 {
        0x06_0000 | u32::from(write) << 12 | u32::from(addr) << 4 | u32::from(dreg)
    }

    /// Type 26: PUSH/POP (`Some(true)` = push) and FLUSH CACHE.
    pub fn stack(flush: bool, pc: Option<bool>, lp: Option<bool>, sts: Option<bool>) -> u32 {
        let t = |t: Option<bool>| t.map_or(0, |on| 0b10 | u32::from(on));
        0x04_0000 | u32::from(flush) << 7 | t(pc) << 5 | t(lp) << 3 | t(sts)
    }

    pub const IDLE: u32 = 0x02_0000;

    /// Type 37: SETINT n / CLRINT n.
    pub fn intctl(clear: bool, bit: u8) -> u32 {
        0x07_0000 | u32::from(clear) << 5 | u32::from(bit)
    }
}

use asm::*;

/// Builds a core from `(address, words)` chunks.
fn load(chunks: &[(u32, &[u32])]) -> Core {
    let mut image = vec![0u32; INTERNAL_WORDS]
        .into_boxed_slice()
        .try_into()
        .expect("invariant: the vector has INTERNAL_WORDS elements");
    let image: &mut Box<[u32; INTERNAL_WORDS]> = &mut image;
    for &(at, words) in chunks {
        for (k, &w) in words.iter().enumerate() {
            image[at as usize + k] = w;
        }
    }
    Core::new(image)
}

/// One cycle, compactly: `Some(pc)` for an executed instruction, else `None`.
fn trace<B: Bus>(core: &mut Core, bus: &mut B, cycles: usize) -> Vec<Option<u32>> {
    (0..cycles)
        .map(|_| match core.step(bus).event {
            Event::Exec { pc, .. } => Some(pc),
            _ => None,
        })
        .collect()
}

/// Steps until the instruction at `pc` has executed; returns the cycle it executed in.
fn run_to<B: Bus>(core: &mut Core, bus: &mut B, pc: u32, max: u64) -> u64 {
    for _ in 0..max {
        let s = core.step(bus);
        if let Event::Exec { pc: p, .. } = s.event
            && p == pc
        {
            return s.cycle;
        }
    }
    panic!(
        "pc {pc:#x} not reached in {max} cycles (now at {:#x})",
        core.pc()
    );
}

const X: fn(u32) -> Option<u32> = Some;
const B: Option<u32> = None;

// ---------------------------------------------------------------- branches

#[test]
fn immediate_jump_costs_four_bubbles() {
    let mut c = load(&[(0, &[jump(5, TRUE, false), imm(AX0, 1)]), (5, &[NOP, NOP])]);
    let t = trace(&mut c, &mut NullBus, 7);
    assert_eq!(t, [X(0), B, B, B, B, X(5), X(6)]);
    assert_eq!(c.reg(AX0), 0, "instruction after the jump must not execute");
}

#[test]
fn delayed_jump_executes_two_slots_then_two_bubbles() {
    let prog = [jump(10, TRUE, true), imm(AX0, 1), imm(MX0, 2), imm(AY0, 3)];
    let mut c = load(&[(0, &prog), (10, &[NOP])]);
    let t = trace(&mut c, &mut NullBus, 6);
    assert_eq!(t, [X(0), X(1), X(2), B, B, X(10)]);
    assert_eq!((c.reg(AX0), c.reg(MX0), c.reg(AY0)), (1, 2, 0));
}

#[test]
fn not_taken_branches_cost_one_cycle_but_db_slots_still_run() {
    // AZ clear: IF EQ is false.
    let mut c = load(&[(
        0,
        &[jump(10, EQ, false), NOP, jump(10, EQ, true), NOP, NOP, NOP],
    )]);
    let t = trace(&mut c, &mut NullBus, 6);
    assert_eq!(t, [X(0), X(1), X(2), X(3), X(4), X(5)]);
}

#[test]
fn call_returns_to_next_instruction() {
    let mut c = load(&[
        (0, &[call(10, false), NOP]),
        (10, &[NOP, ret(false, TRUE, false)]),
    ]);
    let t = trace(&mut c, &mut NullBus, 6);
    assert_eq!(t, [X(0), B, B, B, B, X(10)]);
    assert_eq!(c.pc_stack(), [1]);
    let t = trace(&mut c, &mut NullBus, 6);
    assert_eq!(t, [X(11), B, B, B, B, X(1)]);
    assert!(c.pc_stack().is_empty());
}

#[test]
fn delayed_call_returns_to_n_plus_3() {
    let mut c = load(&[
        (0, &[call(10, true), NOP, NOP, NOP]),
        (10, &[NOP, ret(false, TRUE, true), NOP, NOP]),
    ]);
    let t = trace(&mut c, &mut NullBus, 6);
    assert_eq!(t, [X(0), X(1), X(2), B, B, X(10)]);
    assert_eq!(c.pc_stack(), [3]);
    // RTS (DB): its two slots run, then two bubbles.
    let t = trace(&mut c, &mut NullBus, 6);
    assert_eq!(t, [X(11), X(12), X(13), B, B, X(3)]);
}

#[test]
fn lcall_costs_six_cycles_and_returns_to_n_plus_2() {
    let lc = long(0x40, TRUE, true);
    let mut c = load(&[
        (0, &[lc[0], lc[1], NOP]),
        (0x40, &[NOP, ret(false, TRUE, false)]),
    ]);
    let t = trace(&mut c, &mut NullBus, 7);
    assert_eq!(t, [X(0), B, B, B, B, B, X(0x40)]);
    assert_eq!(c.pc_stack(), [2]);
    // Not-taken LJUMP: two cycles.
    let lj = long(0x40, EQ, false);
    let mut c = load(&[(0, &[lj[0], lj[1], NOP])]);
    assert_eq!(trace(&mut c, &mut NullBus, 3), [X(0), B, X(2)]);
}

#[test]
fn indirect_jump_uses_ijpg_and_index() {
    let prog = [
        imm(I5, 0x30),
        imm(IJPG, 0),
        NOP,
        NOP,
        jump_ind(5, TRUE, true, false),
    ];
    let mut c = load(&[(0, &prog), (0x30, &[NOP, ret(false, TRUE, false)])]);
    run_to(&mut c, &mut NullBus, 0x30, 20);
    assert_eq!(c.pc_stack(), [5]);
}

#[test]
fn conditional_rti_not_taken_costs_two_cycles() {
    let mut c = load(&[(0, &[ret(true, EQ, false), NOP])]);
    assert_eq!(trace(&mut c, &mut NullBus, 3), [X(0), B, X(1)]);
}

// ---------------------------------------------------------------- loops

/// `AY0 = 1; CNTR = n; DO end UNTIL CE; <len × AR += AY0>; NOP`. Returns (AR, cycles from
/// the DO to the instruction after the loop).
fn counted_loop(n: u16, len: u16) -> (u16, u64) {
    let mut prog = vec![imm(AY0, 1), imm(CNTR, n), do_until(len, CE)];
    prog.extend((0..len).map(|_| inc_ar(TRUE)));
    prog.push(NOP);
    let mut c = load(&[(0, &prog)]);
    let start = run_to(&mut c, &mut NullBus, 2, 10);
    let end = run_to(&mut c, &mut NullBus, 3 + u32::from(len), 10_000);
    assert!(c.loop_stack().is_empty(), "loop stacks popped at loop exit");
    (c.reg(AR), end - start)
}

/// A lone CALL as the loop-end instruction: the loop test runs at the CALL and the RTS
/// returns into the loop until it ends. The DSP OS builds tables this way.
#[test]
fn call_at_loop_end_keeps_looping() {
    let mut c = load(&[
        (
            0,
            &[
                imm(AY0, 1),
                imm(CNTR, 5),
                do_until(1, CE),
                call(7, false),
                NOP,
            ],
        ),
        (10, &[inc_ar(TRUE), ret(false, TRUE, false)]),
    ]);
    run_to(&mut c, &mut NullBus, 4, 1_000);
    assert_eq!(c.reg(AR), 5, "five passes through the called routine");
    assert!(c.loop_stack().is_empty(), "loop popped when it ends");
    assert!(c.pc_stack().is_empty(), "every CALL returned");
}

#[test]
fn do_until_ce_runs_cntr_passes_with_zero_overhead() {
    // Body ≥ 5 instructions: no short-loop penalty (HWR Table 3-9).
    assert_eq!(counted_loop(4, 5), (20, 1 + 20));
    assert_eq!(counted_loop(1, 6), (6, 1 + 6));
}

#[test]
fn short_loops_pay_four_cycles_once() {
    for len in 1..=3u16 {
        let (ar, cycles) = counted_loop(5, len);
        assert_eq!(ar, 5 * len, "{len}-instruction loop");
        assert_eq!(cycles, 1 + 5 * u64::from(len) + 4, "{len}-instruction loop");
    }
}

#[test]
fn nested_loops() {
    let prog = [
        imm(AY0, 1),     // 0
        imm(CNTR, 3),    // 1
        do_until(8, CE), // 2: outer, end = 10
        imm(CNTR, 4),    // 3
        do_until(5, CE), // 4: inner, end = 9
        inc_ar(TRUE),    // 5
        inc_ar(TRUE),    // 6
        inc_ar(TRUE),    // 7
        inc_ar(TRUE),    // 8
        inc_ar(TRUE),    // 9: inner end
        NOP,             // 10: outer end
        NOP,             // 11
    ];
    let mut c = load(&[(0, &prog)]);
    run_to(&mut c, &mut NullBus, 11, 10_000);
    assert_eq!(c.reg(AR), 3 * 4 * 5);
    assert!(c.loop_stack().is_empty());
    assert_ne!(c.reg(SSTAT) & sstat::LPSTKEMPTY, 0);
}

#[test]
fn forever_loop_exits_by_jump_and_pop_loop() {
    let prog = [
        imm(AY0, 1),                 // 0
        imm(AY1, 7),                 // 1
        do_until(5, FOREVER),        // 2: end = 7
        inc_ar(TRUE),                // 3
        alu(0x17, true, 2, 1, TRUE), // 4: AF = AR - AY1
        jump(16, EQ, false),         // 5: → 21
        NOP,                         // 6
        NOP,                         // 7
    ];
    let mut c = load(&[
        (0, &prog),
        (21, &[NOP, stack(false, None, Some(false), None)]),
    ]);
    run_to(&mut c, &mut NullBus, 21, 1000);
    assert_eq!(c.reg(AR), 7);
    assert_eq!(c.loop_stack().len(), 1);
    assert_eq!(c.reg(LPSTACKP) & 0x8000, 0x8000, "FOREVER bit mirrored");
    c.step(&mut NullBus);
    assert!(c.loop_stack().is_empty());
    assert_eq!(c.reg(STACKA), 3, "POP LOOP returns the loop start");
    assert_eq!(c.reg(LPSTACKA), 7, "POP LOOP returns the loop end");
}

#[test]
fn if_not_ce_decrements_cntr() {
    // CNTR = 3; AR += 1; IF NOT CE JUMP -1  → body runs 3 times.
    let prog = [
        imm(AY0, 1),
        imm(CNTR, 3),
        inc_ar(TRUE),
        jump(-1, NOT_CE, false),
        NOP,
    ];
    let mut c = load(&[(0, &prog)]);
    run_to(&mut c, &mut NullBus, 4, 1000);
    assert_eq!(c.reg(AR), 3);
    assert_eq!(c.reg(CNTR), 0);
}

// ---------------------------------------------------------------- DAGs

#[test]
fn circular_buffer_wraps_both_ways() {
    let mut prog = vec![
        imm(AX0, 0x8000),
        sysreg(0, 0x00, true), // B0 = 0x8000
        sysreg(0, 0x01, true), // B1 = 0x8000
        imm(I0, 0x8002),
        imm(L0, 4),
        imm(M0, 3),
        imm(I1, 0x8000),
        imm(L1, 4),
        imm(M1, 0xFFFF), // -1
    ];
    for k in 0..5u16 {
        prog.push(dm(1, false, 0, 0)); // AX1 = DM(I0 += M0)
        prog.push(dm_direct(1, 0xC000 + k, true));
        prog.push(dm(1, false, 1, 1)); // AX1 = DM(I1 += M1)
        prog.push(dm_direct(1, 0xC010 + k, true));
    }
    let end = prog.len() as u32;
    prog.push(NOP);
    let data: Vec<u32> = (0..4).map(|k| 0x100 + k).collect();
    let mut c = load(&[(0, &prog), (0x8000, &data)]);
    run_to(&mut c, &mut NullBus, end, 1000);
    let got = |base: usize| -> Vec<u32> { c.mem()[base..base + 5].to_vec() };
    // I0: 8002 → 8001 → 8000 → 8003 → 8002 (M = +3, L = 4).
    assert_eq!(got(0xC000), [0x102, 0x101, 0x100, 0x103, 0x102]);
    // I1: 8000 → 8003 → 8002 → 8001 → 8000 (M = -1).
    assert_eq!(got(0xC010), [0x100, 0x103, 0x102, 0x101, 0x100]);
    assert_eq!(c.dag().i[0], 0x8001);
}

#[test]
fn bit_reverse_applies_to_dag1_outputs_only() {
    let prog = [
        imm(AX0, 0x55),
        imm(I0, 0x8003),
        imm(M0, 0),
        imm(I4, 0xC003),
        imm(M4, 0),
        mode(&[(4, true)]), // ENA BIT_REV (latency 0)
        dm(0, true, 0, 0),  // DM(I0 += M0) = AX0 → 0xC001
        dm(0, true, 4, 4),  // DM(I4 += M4) = AX0 → 0xC003 (DAG2 never reversed)
        NOP,
    ];
    let mut c = load(&[(0, &prog)]);
    run_to(&mut c, &mut NullBus, 8, 100);
    assert_eq!(c.mem()[0xC001], 0x55);
    assert_eq!(c.mem()[0xC003], 0x55);
    assert_eq!(c.mem()[0x8003], 0);
    assert_eq!(
        c.dag().i[0],
        0x8003,
        "the index register itself is not reversed"
    );
}

#[test]
fn dag_load_then_use_interlocks() {
    // Use in the next instruction: 2 stalls; one instruction later: 1 stall.
    let mut c = load(&[(0, &[imm(I0, 0x8000), dm(0, false, 0, 0)])]);
    assert_eq!(trace(&mut c, &mut NullBus, 4), [X(0), B, B, X(1)]);
    let mut c = load(&[(0, &[imm(I0, 0x8000), NOP, dm(0, false, 0, 0)])]);
    assert_eq!(trace(&mut c, &mut NullBus, 4), [X(0), X(1), B, X(2)]);
    let mut c = load(&[(0, &[imm(DMPG1, 0), NOP, NOP, dm(0, false, 0, 0)])]);
    assert_eq!(trace(&mut c, &mut NullBus, 4), [X(0), X(1), X(2), X(3)]);
    assert_eq!(c.stats().interlock_stalls, 0);
}

// ---------------------------------------------------------------- registers and PX

#[test]
fn secondary_registers_bank_on_sec_reg() {
    let prog = [
        imm(AX0, 1),
        imm(MR0, 0x11),
        mode(&[(5, true)]), // ENA SEC_REG
        imm(AX0, 2),
        mode(&[(5, false)]),
        imm(SR0, 3),
    ];
    let mut c = load(&[(0, &prog)]);
    c.run(&mut NullBus, 6);
    assert_eq!(c.regs_bank(false).ax0, 1);
    assert_eq!(c.regs_bank(true).ax0, 2);
    assert_eq!(c.regs_bank(false).mr.r0(), 0x11);
    assert_eq!(c.regs_bank(false).sr.r0(), 3);
    assert_eq!(c.reg(AX0), 1);
}

#[test]
fn secondary_dag_registers_bank_on_sec_dag() {
    let prog = [
        imm(I2, 0x10),
        mode(&[(6, true)]),
        imm(I2, 0x20),
        mode(&[(6, false)]),
    ];
    let mut c = load(&[(0, &prog)]);
    c.run(&mut NullBus, 4);
    assert_eq!(c.dag_bank(false).i[2], 0x10);
    assert_eq!(c.dag_bank(true).i[2], 0x20);
}

#[test]
fn px_follows_the_internal_bus_exchange_rules() {
    let prog = [
        imm(I4, 0x0100),
        imm(M4, 0),
        imm(I5, 0x0200),
        imm(I6, 0x8000),
        imm(I0, 0x0100),
        imm(M0, 0),
        imm(I1, 0x0300),
        imm(AY0, 0xCDEF),
        imm(MX1, 0x7777),
        reg_mem(AX0, 4, 4, true, false, true), // 9: AX0 = PM(I4 += M4)
        mv(AR, PX),                            // 10: AR = PX
        imm(PX, 0xAB),                         // 11
        reg_mem(AY0, 5, 4, true, true, true),  // 12: PM(I5 += M4) = AY0
        reg_mem(MX0, 0, 0, false, false, true), // 13: MX0 = DM(I0 += M0)
        mv(SI, PX),                            // 14: SI = PX (DM read left PX alone)
        reg_mem(MX1, 1, 0, false, true, true), // 15: DM(I1 += M0) = MX1
        reg_mem(AX1, 6, 4, true, false, true), // 16: AX1 = PM(I6 += M4), 16-bit block
        mv(SR0, PX),                           // 17
        NOP,
    ];
    let mut c = load(&[(0, &prog), (0x100, &[0x12_3456]), (0x8000, &[0x4321])]);
    run_to(&mut c, &mut NullBus, 18, 200);
    assert_eq!(c.reg(AX0), 0x1234);
    assert_eq!(c.reg(AR), 0x56);
    assert_eq!(c.mem()[0x200], 0xCD_EFAB);
    assert_eq!(c.reg(MX0), 0x1234);
    assert_eq!(c.reg(SI), 0xAB);
    assert_eq!(c.mem()[0x300], 0x77_7700);
    assert_eq!(c.reg(AX1), 0x4321);
    assert_eq!(c.reg(SR0), 0, "PM read of a 16-bit block clears PX");
}

#[test]
fn dual_read_loads_after_compute() {
    // AR = AX0 + AY0 uses the old AX0/AY0 even though the same instruction reloads them.
    let compute = 0x13 << 13; // AR = AX0 + AY0
    let prog = [
        imm(AX0, 1),
        imm(AY0, 2),
        imm(I0, 0x8000),
        imm(I4, 0xC000),
        NOP,
        NOP,
        dual(0, 0, 0, 0, 0, 0) | compute,
        NOP,
    ];
    let mut c = load(&[(0, &prog), (0x8000, &[10]), (0xC000, &[20])]);
    run_to(&mut c, &mut NullBus, 7, 100);
    assert_eq!(c.reg(AR), 3);
    assert_eq!((c.reg(AX0), c.reg(AY0)), (10, 20));
}

// ---------------------------------------------------------------- effect latencies

#[test]
fn mstat_load_latencies_follow_table_6_2() {
    // SEC_REG: latency 1 — the next instruction still writes the primary bank.
    let prog = [imm(MSTAT, Mstat::SEC_REG), imm(AX0, 7), imm(AX0, 9)];
    let mut c = load(&[(0, &prog)]);
    c.run(&mut NullBus, 3);
    assert_eq!((c.regs_bank(false).ax0, c.regs_bank(true).ax0), (7, 9));

    // ENA SEC_REG: latency 0.
    let mut c = load(&[(0, &[mode(&[(5, true)]), imm(AX0, 7)])]);
    c.run(&mut NullBus, 2);
    assert_eq!((c.regs_bank(false).ax0, c.regs_bank(true).ax0), (0, 7));

    // BIT_REV: latency 3 — stores at +1..+3 unreversed, at +4 reversed.
    let prog = [
        imm(AX0, 0x10),
        imm(AX1, 0x11),
        imm(MX0, 0x12),
        imm(MX1, 0x13),
        imm(I0, 0x8003),
        imm(M0, 0),
        NOP,
        NOP,
        imm(MSTAT, Mstat::BIT_REV), // 8
        dm(0, true, 0, 0),          // 9: +1
        dm(1, true, 0, 0),          // 10: +2
        dm(2, true, 0, 0),          // 11: +3
        dm(3, true, 0, 0),          // 12: +4
        NOP,
    ];
    let mut c = load(&[(0, &prog)]);
    run_to(&mut c, &mut NullBus, 13, 100);
    assert_eq!(c.mem()[0x8003], 0x12);
    assert_eq!(c.mem()[0xC001], 0x13);
}

#[test]
fn astat_load_affects_conditions_after_one_cycle() {
    // ASTAT = AZ; IF EQ AR += AY0 (still old flags); IF EQ AR += AY0 (new flags).
    let prog = [imm(AY0, 1), imm(ASTAT, Astat::AZ), inc_ar(EQ), NOP, NOP];
    let mut c = load(&[(0, &prog)]);
    c.run(&mut NullBus, 3);
    assert_eq!(c.reg(AR), 0);
    let prog = [imm(AY0, 1), imm(ASTAT, Astat::AZ), NOP, inc_ar(EQ)];
    let mut c = load(&[(0, &prog)]);
    c.run(&mut NullBus, 4);
    assert_eq!(c.reg(AR), 1);
}

#[test]
fn cactl_resets_to_cpe_cde() {
    let mut c = load(&[(0, &[sysreg(0, 0x0F, false)])]);
    c.step(&mut NullBus);
    assert_eq!(c.reg(AX0), cactl::CPE | cactl::CDE);
}

// ---------------------------------------------------------------- conditions

/// Reference truth table (ISR Table 8-3).
fn expect(code: u8, a: u16, cntr: u16, sw: bool) -> bool {
    let f = |m| a & m != 0;
    let (az, an, av, ac, mv) = (
        f(Astat::AZ),
        f(Astat::AN),
        f(Astat::AV),
        f(Astat::AC),
        f(Astat::MV),
    );
    match code {
        0 => az,
        1 => !az,
        2 => !(an ^ av) && !az,
        3 => (an ^ av) || az,
        4 => an ^ av,
        5 => !(an ^ av),
        6 => av,
        7 => !av,
        8 => ac,
        9 => !ac,
        10 => sw,
        11 => !sw,
        12 => mv,
        13 => !mv,
        14 => cntr != 1,
        _ => true,
    }
}

struct PfBus(u16);

impl Bus for PfBus {
    fn pf_inputs(&mut self) -> u16 {
        self.0
    }
}

#[test]
fn every_condition_code() {
    let mut c = load(&[]);
    let flags = [
        Astat::AZ,
        Astat::AN,
        Astat::AV,
        Astat::AC,
        Astat::MV,
        Astat::AS,
        Astat::SV,
    ];
    for code in 0..16u8 {
        for bits in 0..1u16 << flags.len() {
            let a = flags
                .iter()
                .enumerate()
                .filter(|(k, _)| bits >> k & 1 != 0)
                .fold(0, |a, (_, &m)| a | m);
            for (ccode, pins, cntr) in [
                (3, 0b1000, 5),
                (3, 0, 1),
                (8, 0, 2),
                (9, 0, 1),
                (0xA, 1 << 8, 0),
            ] {
                c.write_mem(0, inc_ar(code));
                c.set_pc(0);
                c.set_reg(AR, 0);
                c.set_reg(AY0, 1);
                c.set_reg(ASTAT, a);
                c.set_reg(CCODE, ccode);
                c.set_reg(CNTR, cntr);
                let sw = match ccode {
                    8 => a & Astat::AS != 0,
                    9 => a & Astat::SV != 0,
                    n if n < 8 => pins >> n & 1 != 0,
                    n => pins >> (n - 2) & 1 != 0,
                };
                c.step(&mut PfBus(pins));
                assert_eq!(
                    c.reg(AR) == 1,
                    expect(code, a, cntr, sw),
                    "cond {code:#x} astat {a:#05x} ccode {ccode} pins {pins:#x} cntr {cntr}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------- interrupts

/// Raises IRPTL bits at given cycles.
#[derive(Default)]
struct IrqBus {
    at: Vec<(u64, u16)>,
}

impl Bus for IrqBus {
    fn tick(&mut self, cycle: u64) -> IrqLines {
        let raise = self
            .at
            .iter()
            .filter(|&&(c, _)| c == cycle)
            .fold(0, |a, &(_, b)| a | b);
        IrqLines { raise, clear: 0 }
    }
}

fn isr_program(main: &[u32]) -> Core {
    let nops = [NOP; 0x40];
    load(&[
        (0, main),
        (main.len() as u32, &nops),
        (0xA0, &[imm(AX1, 0x55), NOP, NOP, ret(true, TRUE, false)]), // IRQ 5
        (
            0xC0,
            &[
                NOP,
                NOP,
                NOP,
                NOP,
                NOP,
                NOP,
                NOP,
                NOP,
                imm(MX1, 0x66),
                ret(true, TRUE, false),
            ],
        ), // IRQ 6
    ])
}

#[test]
fn interrupt_latency_push_and_rti() {
    let mut c = isr_program(&[imm(IMASK, 1 << 5), mode(&[(7, true)])]);
    let mut bus = IrqBus {
        at: vec![(9, 1 << 5)],
    };
    c.run(&mut bus, 10); // cycles 0..=9; latched at the end of cycle 9
    let s = c.step(&mut bus); // cycle 10: recognition, NOP at 10 completes
    assert_eq!(s.interrupt, Some(5));
    assert!(matches!(s.event, Event::Exec { pc: 10, .. }));
    assert_eq!(trace(&mut c, &mut bus, 5), [B, B, B, B, X(0xA0)]); // vector at k+6
    assert_eq!(c.pc_stack(), [11]);
    assert_eq!(c.status_stack().len(), 1);
    assert_eq!(c.in_service(), 1 << 5);
    assert_eq!(c.reg(IRPTL), 0);
    run_to(&mut c, &mut bus, 11, 20);
    assert_eq!(c.reg(AX1), 0x55);
    assert!(c.pc_stack().is_empty() && c.status_stack().is_empty());
    assert_eq!(c.in_service(), 0);
}

#[test]
fn masked_or_disabled_interrupts_stay_latched() {
    let mut c = isr_program(&[imm(IMASK, 1 << 6)]);
    let mut bus = IrqBus {
        at: vec![(3, 1 << 5 | 1 << 6)],
    };
    c.run(&mut bus, 30);
    assert_eq!(c.stats().interrupts, 0, "GIE is clear after reset");
    assert_eq!(c.reg(IRPTL), 1 << 5 | 1 << 6);
}

#[test]
fn nesting_requires_ine_and_higher_priority() {
    // INE = 1: IRQ 5 preempts IRQ 6's routine.
    let main = [
        imm(IMASK, 3 << 5),
        imm(ICNTL, icntl::INE),
        mode(&[(7, true)]),
    ];
    let mut c = isr_program(&main);
    let mut bus = IrqBus {
        at: vec![(9, 1 << 6), (20, 1 << 5)],
    };
    run_to(&mut c, &mut bus, 0xC0, 40);
    run_to(&mut c, &mut bus, 0xA0, 40);
    assert_eq!(c.in_service(), 3 << 5);
    assert_eq!(c.pc_stack().len(), 2);
    assert_eq!(
        c.reg(MX1),
        0,
        "IRQ 6 routine was interrupted before finishing"
    );
    run_to(&mut c, &mut bus, 0xC9, 60);
    assert_eq!(c.in_service(), 0);

    // INE = 0: IRQ 5 waits for IRQ 6's RTI.
    let main = [imm(IMASK, 3 << 5), NOP, mode(&[(7, true)])];
    let mut c = isr_program(&main);
    let mut bus = IrqBus {
        at: vec![(9, 1 << 6), (20, 1 << 5)],
    };
    run_to(&mut c, &mut bus, 0xC0, 40);
    run_to(&mut c, &mut bus, 0xA0, 60);
    assert_eq!(c.reg(MX1), 0x66, "IRQ 6 routine finished first");
    assert_eq!(c.pc_stack().len(), 1);

    // A lower-priority request never preempts.
    let main = [
        imm(IMASK, 3 << 5),
        imm(ICNTL, icntl::INE),
        mode(&[(7, true)]),
    ];
    let mut c = isr_program(&main);
    let mut bus = IrqBus {
        at: vec![(9, 1 << 5), (15, 1 << 6)],
    };
    run_to(&mut c, &mut bus, 0xA0, 40);
    run_to(&mut c, &mut bus, 0xC0, 60);
    assert_eq!(
        c.pc_stack().len(),
        1,
        "IRQ 6 entered only after IRQ 5 returned"
    );
}

#[test]
fn idle_waits_for_an_interrupt() {
    let main = [imm(IMASK, 1 << 5), mode(&[(7, true)]), IDLE, imm(AX0, 1)];
    let mut c = isr_program(&main);
    let mut bus = IrqBus {
        at: vec![(30, 1 << 5)],
    };
    let t = trace(&mut c, &mut bus, 30);
    assert_eq!(t[..3], [X(0), X(1), X(2)]);
    assert!(c.is_idle());
    assert_eq!(c.stats().idle, 27);
    // Cycle 31 recognises, 32–33 fetch/decode, 34 executes the vector.
    let at = run_to(&mut c, &mut bus, 0xA0, 10);
    assert_eq!(at, 34);
    assert_eq!(c.pc_stack(), [3]);
    run_to(&mut c, &mut bus, 3, 20);
    assert_eq!(c.reg(AX0), 1);
}

#[test]
fn setint_and_clrint() {
    let main = [
        imm(IMASK, 1 << 5),
        mode(&[(7, true)]),
        intctl(false, 5),
        NOP,
        NOP,
    ];
    let mut c = isr_program(&main);
    let at = run_to(&mut c, &mut NullBus, 0xA0, 20);
    assert_eq!(
        at,
        3 + 5,
        "SETINT at 2, recognised at 3, vector 5 cycles later"
    );

    let main = [
        imm(IMASK, 1 << 5),
        intctl(false, 5),
        intctl(true, 5),
        mode(&[(7, true)]),
    ];
    let mut c = isr_program(&main);
    c.run(&mut NullBus, 30);
    assert_eq!(c.stats().interrupts, 0);
}

#[test]
fn interrupts_wait_for_delayed_branch_slots() {
    // The request arrives as JUMP (DB) executes; the return address is the target j.
    let main = [
        imm(IMASK, 1 << 5),
        mode(&[(7, true)]),
        NOP,
        jump(10, TRUE, true),
        NOP,
        NOP,
    ];
    let mut c = isr_program(&main);
    let mut bus = IrqBus {
        at: vec![(2, 1 << 5)],
    };
    run_to(&mut c, &mut bus, 0xA0, 40);
    assert_eq!(c.pc_stack(), [13]);
}

#[test]
fn push_pop_status_and_pc() {
    let prog = [
        imm(ASTAT, 0x12),
        imm(MSTAT, Mstat::AR_SAT),
        stack(false, None, None, Some(true)), // PUSH STS
        imm(ASTAT, 0),
        imm(MSTAT, 0),
        stack(false, None, None, Some(false)), // POP STS
        imm(STACKA, 0x1234),
        imm(STACKP, 0x56),
        stack(false, Some(true), None, None), // PUSH PC
        imm(STACKA, 0),
        stack(false, Some(false), None, None), // POP PC
        NOP,
    ];
    let mut c = load(&[(0, &prog)]);
    run_to(&mut c, &mut NullBus, 11, 50);
    assert_eq!((c.reg(ASTAT), c.reg(MSTAT)), (0x12, Mstat::AR_SAT));
    assert_eq!((c.reg(STACKA), c.reg(STACKP)), (0x1234, 0x56));
    assert!(c.pc_stack().is_empty());
    assert_eq!(
        c.reg(SSTAT) & 0xFF,
        0x55,
        "all stacks empty, PCSTKLVL at the low watermark"
    );
}

#[test]
fn pc_stack_overflow_is_sticky_and_requests_irq3() {
    let mut prog = vec![imm(STACKA, 1)];
    prog.extend([stack(false, Some(true), None, None); 34]);
    prog.push(NOP);
    let mut c = load(&[(0, &prog)]);
    run_to(&mut c, &mut NullBus, 35, 100);
    assert_eq!(c.pc_stack().len(), 33);
    assert_ne!(c.reg(SSTAT) & sstat::STKOVERFLOW, 0);
    assert_ne!(c.reg(SSTAT) & sstat::PCSTKFULL, 0);
    assert_ne!(c.reg(IRPTL) & 1 << 3, 0);
}

// ---------------------------------------------------------------- cache and conflicts

#[test]
fn pm_data_access_misses_once_then_hits_the_cache() {
    let prog = [
        imm(I4, 0x0500),
        imm(M4, 0),
        imm(CNTR, 10),
        do_until(5, CE),
        reg_mem(AX0, 4, 4, true, false, true), // 4: AX0 = PM(I4 += M4)
        NOP,
        NOP,
        NOP,
        NOP, // 8: end
        NOP, // 9
    ];
    let mut c = load(&[(0, &prog)]);
    let start = run_to(&mut c, &mut NullBus, 3, 20);
    let end = run_to(&mut c, &mut NullBus, 9, 200);
    assert_eq!(end - start, 1 + 50 + 1);
    assert_eq!((c.cache().misses, c.cache().hits), (1, 9));
    assert_eq!(c.stats().conflict_stalls, 1);
}

#[test]
fn same_block_dual_access_costs_a_cycle() {
    // DM and PM reads both from block 2: block conflict (+1) and PM-bus fetch conflict
    // (+1 on the first, uncached fetch).
    let prog = [
        imm(I0, 0x8000),
        imm(I4, 0x8100),
        NOP,
        NOP,
        dual(0, 0, 0, 0, 0, 0),
        NOP,
    ];
    let mut c = load(&[(0, &prog)]);
    let t = trace(&mut c, &mut NullBus, 8);
    assert_eq!(t, [X(0), X(1), X(2), X(3), X(4), B, B, X(5)]);
    assert_eq!(c.stats().conflict_stalls, 2);
}

// ---------------------------------------------------------------- firmware smoke test

fn boot(name: &str) -> Option<BootImage> {
    let bytes = bluebox_os::locate::read_private(name)?;
    let os = DspOs::parse(&bytes).expect("syx");
    Some(BootImage::parse(&os.image).expect("boot stream"))
}

#[test]
fn boots_dsp_3_5_firmware() {
    const CYCLES: u64 = 200_000;
    let Some(image) = boot("dsp.syx") else {
        return;
    };
    let mut core = Core::new(&image.memory);
    let mut hist: HashMap<u32, u64> = HashMap::new();
    let t0 = Instant::now();
    for _ in 0..CYCLES {
        let s = core.step(&mut NullBus);
        if let Event::Exec { pc, instr } = s.event {
            assert!(
                !matches!(instr, adsp219x::Instr::Undefined(_)),
                "undefined instruction {instr:?} at {pc:#08x}"
            );
            *hist.entry(pc).or_default() += 1;
        }
    }
    let dt = t0.elapsed();

    // Timing without the histogram, over a longer run in optimised builds.
    let timed = if cfg!(debug_assertions) {
        CYCLES
    } else {
        50 * CYCLES
    };
    let mut fast = Core::new(&image.memory);
    let t1 = Instant::now();
    fast.run(&mut NullBus, timed);
    let dt_fast = t1.elapsed();

    let mut top: Vec<_> = hist.into_iter().collect();
    top.sort_by_key(|&(pc, n)| (std::cmp::Reverse(n), pc));
    let st = core.stats();
    println!(
        "{CYCLES} cycles: {} instructions, {} bubbles, {} interlock, {} conflict, {} idle",
        st.instructions, st.bubbles, st.interlock_stalls, st.conflict_stalls, st.idle
    );
    println!(
        "throughput over {timed} cycles: {:.1} M cycles/s, {:.1} MIPS (with histogram: {:.1} MIPS)",
        timed as f64 / dt_fast.as_secs_f64() / 1e6,
        fast.stats().instructions as f64 / dt_fast.as_secs_f64() / 1e6,
        st.instructions as f64 / dt.as_secs_f64() / 1e6,
    );
    println!("final pc {:#08x}; hottest addresses:", core.pc());
    for (pc, n) in top.iter().take(12) {
        let ins = adsp219x::decode(image.memory[*pc as usize], image.memory[*pc as usize + 1]);
        println!("  {pc:#06x} {n:>7}  {ins}");
    }
    assert!(
        core.pc() < 0x8000,
        "still executing from internal program memory"
    );
}

/// [`IrqBus`] that also lets [`Core::run_until`] skip repeating loop passes up to its
/// next interrupt.
struct QuietIrqBus {
    irq: IrqBus,
    now: u64,
}

impl Bus for QuietIrqBus {
    fn tick(&mut self, cycle: u64) -> IrqLines {
        self.now = cycle + 1;
        self.irq.tick(cycle)
    }

    fn run_limit(&self) -> u64 {
        self.irq
            .at
            .iter()
            .map(|&(c, _)| c)
            .filter(|&c| c >= self.now)
            .min()
            .unwrap_or(u64::MAX)
    }

    fn skip_quiet(&mut self, cycles: u64) {
        self.now += cycles;
    }
}

#[test]
fn polling_loop_fast_forward_matches_stepping() {
    // Poll a flag in a loop; IRQ 6 at irregular times runs its routine and returns.
    let main = [
        imm(IMASK, 1 << 6),
        mode(&[(7, true)]),
        dm_direct(1, 0x0100, false),
        NOP,
        jump(-2, TRUE, false),
    ];
    let at: Vec<(u64, u16)> = [500, 1_733, 1_734, 9_001, 20_000, 20_013, 47_777]
        .into_iter()
        .map(|c| (c, 1 << 6))
        .collect();
    let end = 60_000;
    let mut stepped = isr_program(&main);
    let mut bus = IrqBus { at: at.clone() };
    stepped.run(&mut bus, end);
    let mut fast = isr_program(&main);
    let mut qbus = QuietIrqBus {
        irq: IrqBus { at },
        now: 0,
    };
    fast.run_until(&mut qbus, end);
    assert!(fast.passes_skipped() > 1_000, "{}", fast.passes_skipped());
    assert_eq!(fast.cycles(), stepped.cycles());
    assert_eq!(fast.pc(), stepped.pc());
    assert_eq!(fast.stats(), stepped.stats());
    assert_eq!(fast.interrupts_by_bit(), stepped.interrupts_by_bit());
    assert_eq!(fast.regs_bank(false), stepped.regs_bank(false));
    assert_eq!(fast.cache().hits, stepped.cache().hits);
    assert_eq!(fast.cache().misses, stepped.cache().misses);
}
