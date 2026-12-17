//! Code discovery on small hand-built programs.

use std::collections::BTreeSet;

use adsp219x::Instr;
use adsp219x::walk::{CodeMap, VECTOR_WORDS, VECTORS};

const NOP: u32 = 0x00_0000;
const RTS: u32 = 0x0A_00F0;
const UNDEFINED: u32 = 0x11_0000;

fn program() -> Vec<u32> {
    vec![
        0x40_0050, // 0: AX0 = 0x5
        0x1C_0034, // 1: CALL +3          -> 4
        0x18_0040, // 2: IF EQ JUMP +4    -> 6
        0x1A_005F, // 3: JUMP +5 (DB)     -> 8, slots 4 and 5
        RTS,       // 4
        NOP,       // 5
        0x0B_00F4, // 6: JUMP (I1)
        UNDEFINED, // 7: unreachable
        0x16_002E, // 8: DO +2 UNTIL CE   -> 10
        NOP,       // 9
        UNDEFINED, // 10
        NOP,       // 11: unreachable
    ]
}

#[test]
fn vector_table_constants() {
    assert_eq!(VECTOR_WORDS * VECTORS, 0x200);
}

#[test]
fn explore_follows_every_kind_of_control_flow() {
    let pm = program();
    let map = CodeMap::explore(&pm, [0]);
    let at: Vec<u32> = map.insns.keys().copied().collect();
    assert_eq!(at, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10]);
    assert_eq!(map.calls, BTreeSet::from([4]));
    assert_eq!(map.labels, BTreeSet::from([6, 8, 10]));
    assert_eq!(map.indirect, [6]);
    assert_eq!(map.undefined, [10]);
    assert_eq!(map.wild, [] as [(u32, u32); 0]);
    assert!(matches!(map.insns[&8], Instr::Do { offset: 2, .. }));
}

#[test]
fn explore_reports_branches_and_fall_through_leaving_memory() {
    // JUMP +100 from 0; the NOP at 1 is never reached.
    let map = CodeMap::explore(&[0x18_064F, NOP], [0]);
    assert_eq!(map.wild, [(0, 100)]);
    assert_eq!(map.insns.len(), 1);
    // Running off the end of the image.
    let map = CodeMap::explore(&[NOP, NOP], [0]);
    assert_eq!(map.wild, [(0, 2)]);
    // An entry point outside memory.
    let map = CodeMap::explore(&[NOP], [5]);
    assert_eq!(map.wild, [(5, 5)]);
    assert!(map.insns.is_empty());
}

#[test]
fn two_word_instructions_take_their_second_word() {
    // LJUMP 0x000003 (two words), then an unreachable word, then the target.
    let pm = [0x05_000F, 0x0_0030, UNDEFINED, RTS];
    let map = CodeMap::explore(&pm, [0]);
    let at: Vec<u32> = map.insns.keys().copied().collect();
    assert_eq!(at, [0, 3]);
    assert_eq!(map.labels, BTreeSet::from([3]));
    assert_eq!(map.undefined, [] as [u32; 0]);
}

#[test]
fn conditional_returns_fall_through_and_unconditional_ones_stop() {
    let pm = [0x0A_0000, NOP, RTS, UNDEFINED]; // IF EQ RTS; NOP; RTS
    let map = CodeMap::explore(&pm, [0]);
    assert_eq!(map.insns.len(), 3);
    assert_eq!(map.undefined, [] as [u32; 0]);
}

#[test]
fn dispatch_variables_lead_to_stored_handlers() {
    let mut pm = vec![NOP; 0x40];
    pm[0] = 0xA0_1001; // I1 = DM(0x0100)
    pm[1] = 0x0B_00F4; // JUMP (I1)
    let setter = [
        0x40_0200, // AX0 = 0x20
        0x90_1000, // DM(0x0100) = AX0
        0x40_0300, // AX0 = 0x30
        0x0D_0001, // AX0 = AX1: the next store's value is not an immediate
        0x90_1000, // DM(0x0100) = AX0
        RTS,
    ];
    pm[2..8].copy_from_slice(&setter);
    pm[0x20] = RTS;
    pm[0x30] = RTS;

    let plain = CodeMap::explore(&pm, [0, 2]);
    assert!(!plain.insns.contains_key(&0x20));

    let (map, vars) = CodeMap::explore_with_dispatch(&pm, [0, 2]);
    assert_eq!(vars, BTreeSet::from([0x0100]));
    assert!(map.insns.contains_key(&0x20));
    assert!(!map.insns.contains_key(&0x30));
    assert_eq!(map.indirect, [1]);
}

#[test]
fn dispatch_ignores_targets_outside_memory() {
    let pm = [
        0xA0_1001, // I1 = DM(0x0100)
        0x0B_00F4, // JUMP (I1)
        0x4F_FF00, // AX0 = 0xfff0
        0x90_1000, // DM(0x0100) = AX0
        RTS,
    ];
    let (map, vars) = CodeMap::explore_with_dispatch(&pm, [0, 2]);
    assert_eq!(vars, BTreeSet::from([0x0100]));
    assert_eq!(map.insns.len(), 5);
}

#[test]
fn listing_marks_subroutines_labels_and_gaps() {
    let pm = program();
    let map = CodeMap::explore(&pm, [0]);
    let want = "  00000: 400050  AX0 = 0x5
  00001: 1c0034  CALL +3
  00002: 180040  IF EQ JUMP +4
  00003: 1a005f  JUMP +5 (DB)

sub_00004:
  00004: 0a00f0  RTS
  00005: 000000  NOP
loc_00006:
  00006: 0b00f4  JUMP (I1)

loc_00008:
  00008: 16002e  DO +2 UNTIL CE
  00009: 000000  NOP
loc_0000a:
  0000a: 110000  .word 0x110000  /* undefined */
";
    assert_eq!(map.listing(&pm), want);
    // Addresses outside the image list a zero word.
    assert!(map.listing(&[]).contains("  00000: 000000  AX0 = 0x5"));
}
