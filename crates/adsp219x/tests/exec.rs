//! Per-instruction semantics in the cycle-exact engine: operand order of multifunction
//! instructions, DAG forms, division steps, saturation, stack and mode instructions,
//! software interrupts and conditional forms that do nothing.

use adsp219x::core::{Core, Event, INTERNAL_WORDS, NullBus, names::*, sstat, term};
use adsp219x::decode;
use adsp219x::units::{Acc40, Astat, divq, divs, sat};

fn core() -> Core {
    let image: Box<[u32; INTERNAL_WORDS]> = vec![0u32; INTERNAL_WORDS]
        .into_boxed_slice()
        .try_into()
        .expect("invariant: the vector has INTERNAL_WORDS elements");
    Core::new(&image)
}

/// Puts `words` at 0 followed by a NOP and runs them, stalls included, up to that NOP.
fn run(c: &mut Core, words: &[u32]) {
    let mut end = 0u16;
    for &w in words {
        c.write_mem(end, w);
        end += 1;
    }
    c.write_mem(end, 0);
    c.set_pc(0);
    let start = c.cycles();
    loop {
        let e = c.step(&mut NullBus).event;
        if matches!(e, Event::Exec { pc, .. } if pc == u32::from(end)) {
            break;
        }
        assert!(c.cycles() - start < 100, "program did not finish");
    }
}

#[track_caller]
fn is(w: u32, text: &str) -> u32 {
    assert_eq!(decode(w, 0).to_string(), text);
    w
}

#[test]
fn compute_with_move_reads_the_source_before_the_compute() {
    let mut c = core();
    c.set_reg(AX0, 1);
    c.set_reg(AY0, 2);
    c.set_reg(AR, 100);
    c.set_reg(SI, 9);
    run(&mut c, &[is(0x2A_600A, "AR = AX0 + AY0, AX0 = AR")]);
    assert_eq!((c.reg(AR), c.reg(AX0)), (3, 100));
    // When both write AR, the move wins.
    run(&mut c, &[is(0x2A_60AB, "AR = AX0 + AY0, AR = SI")]);
    assert_eq!(c.reg(AR), 9);
}

#[test]
fn compute_with_store_writes_the_old_register() {
    let mut c = core();
    c.set_reg(AX0, 1);
    c.set_reg(AY0, 2);
    c.set_reg(AR, 0x0777);
    c.set_reg(I0, 0x8010);
    run(
        &mut c,
        &[is(0x6A_60A0, "AR = AX0 + AY0, DM(I0 += M0) = AR")],
    );
    assert_eq!(c.mem()[0x8010], 0x0777);
    assert_eq!(c.reg(AR), 3);
}

#[test]
fn dual_read_computes_with_the_old_operands() {
    let mut c = core();
    c.write_mem(0x8020, 50); // DM
    c.write_mem(0x0030, 0x00_6000); // PM: 0x0060 with PX = 0
    c.set_reg(I0, 0x8020);
    c.set_reg(M0, 1);
    c.set_reg(I4, 0x0030);
    c.set_reg(M4, 2);
    c.set_reg(AX0, 4);
    c.set_reg(AY0, 5);
    run(
        &mut c,
        &[is(
            0xC2_6000,
            "AR = AX0 + AY0, AX0 = DM(I0 += M0), AY0 = PM(I4 += M4)",
        )],
    );
    assert_eq!(c.reg(AR), 9);
    assert_eq!((c.reg(AX0), c.reg(AY0)), (50, 0x60));
    assert_eq!((c.reg(I0), c.reg(I4)), (0x8021, 0x0032));
}

#[test]
fn alu_status_sets_flags_without_a_result() {
    let mut c = core();
    c.set_reg(AX0, 5);
    c.set_reg(AY0, 5);
    c.set_reg(AR, 0x1234);
    run(&mut c, &[is(0x2A_E0AA, "NONE = AR = AX0 - AY0")]);
    assert_eq!(c.reg(AR), 0x1234);
    assert!(Astat(c.reg(ASTAT)).has(Astat::AZ));
}

#[test]
fn immediate_offset_forms_pre_and_post_modify() {
    let mut c = core();
    c.write_mem(0x8040, 0x00AA);
    c.set_reg(I5, 0x8042);
    run(&mut c, &[is(0x08_AFE6, "AR = DM(I5 + -2)")]);
    assert_eq!(c.reg(AR), 0x00AA);
    assert_eq!(c.reg(I5), 0x8042, "pre-modify leaves I alone");
    c.set_reg(AR, 0x00BB);
    run(&mut c, &[is(0x09_BFE6, "DM(I5 += -2) = AR")]);
    assert_eq!(c.mem()[0x8042], 0x00BB, "post-modify writes at I");
    assert_eq!(c.reg(I5), 0x8040);
}

#[test]
fn dag_store_writes_the_register_then_loads_it_with_i() {
    let mut c = core();
    c.set_reg(I2, 0x8050);
    c.set_reg(M1, 3);
    c.set_reg(M0, 0x0123);
    run(&mut c, &[is(0x15_5949, "DM(I2 += M1) = M0, M0 = I2")]);
    assert_eq!(c.mem()[0x8050], 0x0123);
    assert_eq!(c.reg(M0), 0x8050, "the index before the post-modify");
    assert_eq!(c.reg(I2), 0x8053);
}

#[test]
fn modify_wraps_circular_buffers() {
    let mut c = core();
    c.set_reg(I1, 0x0100);
    c.set_reg(L1, 4);
    c.set_reg(AR, 0x0100);
    run(&mut c, &[is(0x06_101A, "REG(0x01) = AR")]);
    assert_eq!(c.dag().b[1], 0x0100);
    run(&mut c, &[is(0x01_0FF4, "MODIFY(I1 += -1)")]);
    assert_eq!(c.reg(I1), 0x0103, "below the base wraps up by L");
    c.set_reg(I5, 0x10);
    c.set_reg(M6, 0xFFF0);
    run(&mut c, &[is(0x01_A006, "MODIFY(I5 += M6)")]);
    assert_eq!(c.reg(I5), 0, "linear with L = 0");
}

#[test]
fn division_steps_match_the_unit_functions() {
    let mut c = core();
    let (af, ay0, ax0) = (0x0000u16, 0x0064u16, 0x0007u16);
    c.set_reg(AX0, ax0);
    c.set_reg(AY0, ay0);
    // AF = AY1 (pass): load AF through the ALU.
    c.set_reg(AY1, af);
    run(&mut c, &[0x26_080F]);
    assert_eq!(decode(0x26_080F, 0).to_string(), "AF = AY1");
    let mut prog = vec![is(0x03_9000, "DIVS AF, AX0")];
    prog.extend([is(0x03_D000, "DIVQ AX0"); 15]);
    run(&mut c, &prog);

    let mut st = divs(af, ax0, ay0, Astat(c.reg(ASTAT) & !Astat::AQ));
    for _ in 0..15 {
        st = divq(ax0, st.af, st.ay0, st.astat);
    }
    assert_eq!(c.reg(AY0), st.ay0);
    assert_eq!(c.regs().af, st.af);
    assert_eq!(c.reg(ASTAT) & Astat::AQ, st.astat.0 & Astat::AQ);
    // Signed division treats AF:AY0 as a fraction: without the usual one-bit
    // pre-shift an integer dividend comes out halved, 100 / 7 / 2 = 7.
    assert_eq!(c.reg(AY0), 7);
}

#[test]
fn saturate_mr_and_sr() {
    let mut c = core();
    c.regs_mut().mr = Acc40::new(0x01_2345_6789);
    c.regs_mut().sr = Acc40::new(-0x01_0000_0000);
    run(&mut c, &[is(0x03_0000, "SAT MR"), is(0x03_4000, "SAT SR")]);
    assert_eq!(c.regs().mr, sat(Acc40::new(0x01_2345_6789)));
    assert_eq!(c.regs().mr.value(), 0x7FFF_FFFF);
    assert_eq!(c.regs().sr.value(), -0x8000_0000);
}

#[test]
fn software_interrupts_set_and_clear_irptl() {
    let mut c = core();
    run(&mut c, &[is(0x07_0005, "SETINT 5")]);
    assert_eq!(c.reg(IRPTL), 1 << 5);
    run(&mut c, &[is(0x07_0025, "CLRINT 5")]);
    assert_eq!(c.reg(IRPTL), 0);
}

#[test]
fn push_and_pop_pc_go_through_stacka_and_stackp() {
    let mut c = core();
    c.set_reg(STACKA, 0x1234);
    c.set_reg(STACKP, 0x01);
    run(&mut c, &[is(0x04_0060, "PUSH PC")]);
    assert_eq!(c.pc_stack(), [0x01_1234]);
    c.set_reg(STACKA, 0);
    c.set_reg(STACKP, 0);
    run(&mut c, &[is(0x04_0040, "POP PC")]);
    assert!(c.pc_stack().is_empty());
    assert_eq!((c.reg(STACKP), c.reg(STACKA)), (0x01, 0x1234));
}

#[test]
fn push_and_pop_loop_go_through_the_loop_registers() {
    let mut c = core();
    c.set_reg(STACKA, 0x5000);
    c.set_reg(STACKP, 0);
    c.set_reg(LPSTACKA, 0x5010);
    c.set_reg(LPSTACKP, 0x8000); // FOREVER
    c.set_reg(CNTR, 9);
    run(&mut c, &[is(0x04_0018, "PUSH LOOP")]);
    let e = c.loop_stack()[0];
    assert_eq!(
        (e.begin, e.end, e.count, e.term),
        (0x5000, 0x5010, 9, term::FOREVER)
    );
    assert!(!e.short_setup);
    c.set_reg(LPSTACKA, 0);
    c.set_reg(LPSTACKP, 0);
    c.set_reg(CNTR, 0);
    run(&mut c, &[is(0x04_0010, "POP LOOP")]);
    assert!(c.loop_stack().is_empty());
    assert_eq!(c.reg(LPSTACKA), 0x5010);
    assert_eq!(c.reg(LPSTACKP), 0x8000);
    assert_eq!(c.reg(CNTR), 9);
    // Popping an empty loop stack changes nothing.
    run(&mut c, &[0x04_0010]);
    assert_eq!(c.reg(SSTAT) & sstat::STKOVERFLOW, 0);
}

#[test]
fn push_and_pop_status() {
    let mut c = core();
    c.set_reg(ASTAT, 0x0055);
    c.set_reg(MSTAT, 0x0004);
    run(&mut c, &[is(0x04_0003, "PUSH STS")]);
    assert_eq!(c.status_stack(), [(0x0055, 0x0004)]);
    c.set_reg(ASTAT, 0);
    c.set_reg(MSTAT, 0);
    run(&mut c, &[is(0x04_0002, "POP STS"), 0, 0, 0]);
    assert!(c.status_stack().is_empty());
    assert_eq!((c.reg(ASTAT), c.reg(MSTAT)), (0x0055, 0x0004));
    assert_eq!(c.mstat_effective(), 0x0004);
    assert_eq!(c.astat_effective(), 0x0055);
}

#[test]
fn stack_underflow_is_sticky_and_requests_the_stack_interrupt() {
    let mut c = core();
    run(&mut c, &[0x04_0040]); // POP PC on an empty stack
    assert_ne!(c.reg(SSTAT) & sstat::STKOVERFLOW, 0);
    assert_eq!(c.reg(IRPTL), 1 << 3);
    let mut c = core();
    run(&mut c, &[0x04_0002]); // POP STS
    assert_ne!(c.reg(SSTAT) & sstat::STKOVERFLOW, 0);
}

#[test]
fn loop_stack_overflow_is_sticky() {
    let mut c = core();
    c.set_reg(STACKA, 0x5000);
    c.set_reg(LPSTACKA, 0x5010);
    let prog = [0x04_0018; 9];
    run(&mut c, &prog);
    assert_eq!(c.loop_stack().len(), 8);
    let s = c.reg(SSTAT);
    assert_ne!(s & sstat::LPSTKFULL, 0);
    assert_ne!(s & sstat::STKOVERFLOW, 0);
}

#[test]
fn status_stack_overflow_is_sticky() {
    let mut c = core();
    run(&mut c, &[0x04_0003; 17]);
    assert_eq!(c.status_stack().len(), 16);
    assert_ne!(c.reg(SSTAT) & sstat::STKOVERFLOW, 0);
}

#[test]
fn flush_cache_empties_the_instruction_cache() {
    let mut c = core();
    // A PM read from block 0 that conflicts with the fetch fills the cache.
    c.set_reg(I4, 0x0100);
    run(&mut c, &[0x15_E000]);
    let filled = (0..=u32::from(u16::MAX))
        .filter(|&a| c.cache().contains(a))
        .count();
    assert!(filled > 0);
    run(&mut c, &[is(0x04_0080, "FLUSH CACHE")]);
    assert!((0..=u32::from(u16::MAX)).all(|a| !c.cache().contains(a)));
}

#[test]
fn ena_sec_reg_switches_banks_at_once() {
    let mut c = core();
    run(
        &mut c,
        &[
            is(0x0C_0030, "ENA SEC_REG"),
            is(0x40_0070, "AX0 = 0x7"),
            is(0x0C_0020, "DIS SEC_REG"),
            is(0x40_0090, "AX0 = 0x9"),
        ],
    );
    assert_eq!(c.regs_bank(true).ax0, 7);
    assert_eq!(c.regs_bank(false).ax0, 9);
    assert_eq!(c.reg(MSTAT), 0);
}

#[test]
fn ena_int_sets_gie() {
    let mut c = core();
    run(&mut c, &[is(0x0C_0003, "ENA INT")]);
    assert_eq!(c.reg(ICNTL), 1 << 5);
    assert_eq!(c.icntl_effective(), 1 << 5);
    run(&mut c, &[is(0x0C_0002, "DIS INT")]);
    assert_eq!(c.reg(ICNTL), 0);
}

#[test]
fn bit_reverse_mode_reverses_dag1_addresses() {
    let mut c = core();
    c.write_mem(0x8000, 0x4242);
    c.set_reg(I0, 0x0001);
    c.set_reg(M0, 1);
    run(&mut c, &[is(0x0C_00C0, "ENA BIT_REV"), 0x60_0000]);
    assert_eq!(c.reg(AX0), 0x4242);
    assert_eq!(c.reg(I0), 2, "the index itself is not reversed");
}

#[test]
fn false_conditions_do_nothing() {
    let mut c = core();
    c.set_reg(ASTAT, Astat::AZ);
    c.set_reg(AR, 0x0F00);
    run(
        &mut c,
        &[
            is(0x05_1011, "IF NE LCALL 0x010000"),
            0x0_0000,
            is(0x0E_FA01, "IF NE SB = EXPADJ AR"),
            is(0x22_6001, "IF NE AR = AX0 + AY0"),
        ],
    );
    assert!(c.pc_stack().is_empty());
    assert_eq!(c.reg(SB), 0);
    assert_eq!(c.reg(AR), 0x0F00);
}

#[test]
fn immediate_shift_through_the_core() {
    let mut c = core();
    c.set_reg(SI, 0x8000);
    run(&mut c, &[is(0x0F_4BFD, "SR = ASHIFT SI BY -3 (HI)")]);
    assert_eq!((c.reg(SR2), c.reg(SR1), c.reg(SR0)), (0xFFFF, 0xF000, 0));
}

#[test]
fn register_moves_between_groups() {
    let mut c = core();
    c.set_reg(AX0, 0x0321);
    run(
        &mut c,
        &[is(0x0D_0400, "I0 = AX0"), is(0x0D_08E0, "CNTR = AX0")],
    );
    assert_eq!(c.reg(I0), 0x0321);
    assert_eq!(c.reg(CNTR), 0x0321);
}
