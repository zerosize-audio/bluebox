//! The fast engine's public surface: IDLE exits, external interrupt requests, a bus that
//! moves the run limit on, the instruction cache's tag logic and the mode bits.

use adsp219x::core::{Bus, Core, FastExit, ICache, INTERNAL_WORDS, NullBus, icntl, names::*};

const IDLE: u32 = 0x02_0000;
const JUMP_BACK_1: u32 = 0x19_FFFF; // JUMP -1
const RTI: u32 = 0x0A_40F0;
const VECTOR_5: usize = 5 * 32;

fn idle_program() -> Core {
    let mut image: Box<[u32; INTERNAL_WORDS]> = vec![0u32; INTERNAL_WORDS]
        .into_boxed_slice()
        .try_into()
        .expect("invariant: the vector has INTERNAL_WORDS elements");
    image[0] = IDLE;
    image[1] = JUMP_BACK_1;
    image[VECTOR_5] = RTI;
    let mut c = Core::new(&image);
    c.set_reg(IMASK, 1 << 5);
    c.set_reg(ICNTL, icntl::GIE);
    c
}

#[test]
fn idle_ends_the_run_at_the_limit_until_an_interrupt_arrives() {
    let mut c = idle_program();
    assert_eq!(c.run_fast(&mut NullBus, 100), FastExit::Idle);
    assert_eq!(c.cycles(), 100);
    assert!(c.is_idle());
    assert!(!c.irq_ready());

    c.raise_irq(1 << 5);
    assert!(c.irq_ready());
    assert_eq!(c.reg(IRPTL), 1 << 5);
    assert_eq!(c.run_fast(&mut NullBus, 300), FastExit::Idle);
    assert_eq!(c.interrupts_by_bit()[5], 1);
    assert_eq!(c.in_service(), 0, "the RTI ran");
    assert_eq!(c.reg(IRPTL), 0);
    assert_eq!(c.cycles(), 300);
    assert_eq!(c.pc(), 1, "back at the instruction after IDLE");
}

#[test]
fn core_interrupt_bits_are_not_raised_from_outside() {
    let mut c = idle_program();
    c.raise_irq(0x000F);
    assert_eq!(c.reg(IRPTL), 0);
}

#[test]
fn idle_until_only_moves_forward() {
    let mut c = idle_program();
    c.idle_until(50);
    assert_eq!(c.cycles(), 50);
    assert_eq!(c.stats().idle, 50);
    c.idle_until(10);
    assert_eq!(c.cycles(), 50);
}

/// Moves the limit on once, with an interrupt request, then ends the run.
struct Deadline {
    calls: Vec<u64>,
}

impl Bus for Deadline {
    fn fast_deadline(&mut self, cycle: u64) -> Option<(u16, u64)> {
        self.calls.push(cycle);
        (self.calls.len() == 1).then_some((1 << 5, cycle + 150))
    }
}

#[test]
fn a_bus_can_extend_the_run_and_wake_the_core() {
    let mut c = idle_program();
    let mut bus = Deadline { calls: Vec::new() };
    assert_eq!(c.run_fast(&mut bus, 100), FastExit::Idle);
    assert_eq!(bus.calls, [100, 250]);
    assert_eq!(c.cycles(), 250);
    assert_eq!(c.interrupts_by_bit()[5], 1);
}

#[test]
fn run_limit_is_reported_as_limit() {
    let mut image: Box<[u32; INTERNAL_WORDS]> = vec![0u32; INTERNAL_WORDS]
        .into_boxed_slice()
        .try_into()
        .expect("invariant: the vector has INTERNAL_WORDS elements");
    // AR = AR + AY0 forever: changes state every pass, so it is not a polling loop.
    image[0] = 0x22_600F | 2 << 8;
    image[1] = JUMP_BACK_1;
    let mut c = Core::new(&image);
    c.set_reg(AY0, 1);
    assert_eq!(c.run_fast(&mut NullBus, 60), FastExit::Limit);
    assert!(c.cycles() >= 60);
    assert!(c.reg(AR) > 0);
}

#[test]
fn a_loop_waiting_on_nothing_is_skipped_as_polling() {
    let mut image: Box<[u32; INTERNAL_WORDS]> = vec![0u32; INTERNAL_WORDS]
        .into_boxed_slice()
        .try_into()
        .expect("invariant: the vector has INTERNAL_WORDS elements");
    image[0] = 0;
    image[1] = JUMP_BACK_1;
    let mut c = Core::new(&image);
    assert_eq!(c.run_fast(&mut NullBus, 10_000), FastExit::Polling);
    assert_eq!(c.cycles(), 10_000);
}

#[test]
fn mode_bits_follow_ena_and_dis() {
    let mut c = idle_program();
    c.write_mem(0, 0x0C_0030); // ENA SEC_REG
    c.write_mem(1, IDLE);
    assert_eq!(c.mode_bits(), 0);
    c.run_fast(&mut NullBus, 50);
    assert_eq!(c.mode_bits(), 1);
}

#[test]
fn cache_tags_are_two_way_lru() {
    let mut k = ICache::default();
    assert!(!k.contains(0x40));
    assert!(!k.lookup(0x40));
    assert_eq!((k.hits, k.misses), (0, 1));
    // Three addresses of the same set (bits 4:0 equal).
    k.fill(0x40);
    k.fill(0x60);
    assert!(k.contains(0x40) && k.contains(0x60));
    assert!(k.lookup(0x40)); // 0x60 becomes least recently used
    k.fill(0x80);
    assert!(k.contains(0x40) && k.contains(0x80) && !k.contains(0x60));
    assert!(!k.contains(0x41), "other sets are untouched");
    assert_eq!((k.hits, k.misses), (1, 1));
    k.flush();
    assert!(!k.contains(0x40) && !k.contains(0x80));
    assert_eq!((k.hits, k.misses), (1, 1), "flush keeps the counters");
    // After a flush the first fill goes to way 0 again.
    k.fill(0x20);
    k.fill(0x00);
    k.fill(0x40);
    assert!(!k.contains(0x20) && k.contains(0x00) && k.contains(0x40));
}
