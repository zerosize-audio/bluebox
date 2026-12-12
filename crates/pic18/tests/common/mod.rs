#![allow(dead_code)]

use pic18::asm::Insn;
use pic18::{Board, ConfigWords, NullBoard, Pic18};

/// File register used by the instruction tests (access bank GPR).
pub const REG: u8 = 0x20;

/// A chip with `words` at address 0.
pub fn chip(words: &[u16]) -> Pic18<NullBoard> {
    with_board(NullBoard, words)
}

/// A chip on `board` with `words` at address 0.
pub fn with_board<B: Board>(board: B, words: &[u16]) -> Pic18<B> {
    let mut pic = Pic18::new(board, ConfigWords::default());
    pic.load_words(0, words);
    pic
}

/// Flattens one- and two-word instructions.
pub fn prog(items: &[Insn]) -> Vec<u16> {
    items
        .iter()
        .flat_map(|&i| match i {
            Insn::One(w) => vec![w],
            Insn::Two(w) => w.to_vec(),
        })
        .collect()
}

/// Runs a single instruction placed at 0 after `setup`; returns the chip and the number
/// of instruction cycles it took.
pub fn one(
    insn: impl Into<Insn>,
    setup: impl FnOnce(&mut Pic18<NullBoard>),
) -> (Pic18<NullBoard>, u64) {
    let mut pic = chip(&prog(&[insn.into()]));
    setup(&mut pic);
    let cycles = pic.step().expect("running");
    (pic, cycles)
}

/// Runs until Fosc time `t` (instruction boundary at or after it).
pub fn run_to<B: Board>(pic: &mut Pic18<B>, t: u64) {
    pic.run_until(t);
}
