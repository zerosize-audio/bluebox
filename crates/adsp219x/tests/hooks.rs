//! PC hook registry: registration, replacement, removal, sharing between clones, and
//! what a skipped instruction still costs.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use adsp219x::core::{Core, Event, HookAction, INTERNAL_WORDS, NullBus, names};

fn core_with(prog: &[u32]) -> Core {
    let mut image: Box<[u32; INTERNAL_WORDS]> = vec![0u32; INTERNAL_WORDS]
        .into_boxed_slice()
        .try_into()
        .expect("invariant: the vector has INTERNAL_WORDS elements");
    image[..prog.len()].copy_from_slice(prog);
    Core::new(&image)
}

fn counter(action: HookAction) -> (Arc<AtomicU32>, Box<adsp219x::core::HookFn>) {
    let n = Arc::new(AtomicU32::new(0));
    let m = Arc::clone(&n);
    (
        n,
        Box::new(move |_: &mut Core| {
            m.fetch_add(1, Ordering::Relaxed);
            action
        }),
    )
}

#[test]
fn hooks_register_replace_and_remove() {
    let mut c = core_with(&[]);
    assert!(!c.has_hook(3));
    let (first, h) = counter(HookAction::Continue);
    c.add_hook(3, h);
    assert!(c.has_hook(3));
    assert!(!c.has_hook(4));
    assert!(
        !c.has_hook(u32::MAX),
        "out-of-range addresses are never hooked"
    );

    let (second, h) = counter(HookAction::Continue);
    c.add_hook(3, h);
    c.run(&mut NullBus, 5);
    assert_eq!(first.load(Ordering::Relaxed), 0, "replaced hook never runs");
    assert_eq!(second.load(Ordering::Relaxed), 1);

    assert!(c.remove_hook(3));
    assert!(!c.remove_hook(3));
    assert!(!c.has_hook(3));

    for pc in [1, 0x7FFF, 0xFFFF] {
        let (_, h) = counter(HookAction::Continue);
        c.add_hook(pc, h);
    }
    let text = format!("{c:?}");
    assert!(
        text.contains("Hooks { pcs: [1, 32767, 65535], .. }"),
        "{text}"
    );
    c.clear_hooks();
    assert!(!c.has_hook(1) && !c.has_hook(0x7FFF) && !c.has_hook(0xFFFF));
    assert!(format!("{c:?}").contains("Hooks { pcs: [], .. }"));
}

#[test]
#[should_panic(expected = "hook address 0x10000 outside internal memory")]
fn hooks_outside_internal_memory_are_rejected() {
    let mut c = core_with(&[]);
    let (_, h) = counter(HookAction::Continue);
    c.add_hook(0x1_0000, h);
}

#[test]
fn clones_share_their_hooks() {
    let mut a = core_with(&[]);
    let (n, h) = counter(HookAction::Continue);
    a.add_hook(0, h);
    let mut b = a.clone();
    a.step(&mut NullBus);
    b.step(&mut NullBus);
    assert_eq!(n.load(Ordering::Relaxed), 2);
    // Removing it from one leaves the other's registration alone.
    assert!(b.remove_hook(0));
    assert!(a.has_hook(0));
}

#[test]
fn a_skipped_two_word_instruction_keeps_its_length_and_cycles() {
    // LJUMP 0x000010 (two words), AX0 = 0x5
    let prog = [0x05_000F, 0x0_0100, 0x40_0050];
    let mut hooked = core_with(&prog);
    let (n, h) = counter(HookAction::Skip);
    hooked.add_hook(0, h);
    let e = hooked.step(&mut NullBus).event;
    assert!(
        matches!(e, Event::Exec { pc: 0, instr } if instr.words() == 2),
        "the event reports the original instruction: {e:?}"
    );
    assert_eq!(hooked.step(&mut NullBus).event, Event::Stall);
    hooked.step(&mut NullBus);
    assert_eq!(
        hooked.pc(),
        3,
        "continued past both words, not to the target"
    );
    assert_eq!(hooked.reg(names::AX0), 5);
    assert_eq!(n.load(Ordering::Relaxed), 1);
    assert_eq!(hooked.stats().two_cycle_stalls, 1);
}

#[test]
fn a_hook_can_rewrite_the_registers_its_instruction_reads() {
    // AR = AX0 + AY0
    let mut c = core_with(&[0x22_600F]);
    c.set_reg(names::AX0, 1);
    c.set_reg(names::AY0, 2);
    c.add_hook(
        0,
        Box::new(|core: &mut Core| {
            core.regs_mut().ax0 = 40;
            HookAction::Continue
        }),
    );
    c.step(&mut NullBus);
    assert_eq!(c.reg(names::AR), 42);
}
