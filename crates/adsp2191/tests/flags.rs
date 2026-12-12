//! Programmable flags: edge and level interrupts through mask A/B.

mod common;

use adsp2191::Source;
use common::{Inputs, Rig, irq_bit};

const DIR: u16 = 0x000;
const FLAGC: u16 = 0x002;
const FLAGS: u16 = 0x003;
const MASKAS: u16 = 0x005;
const MASKBS: u16 = 0x007;
const FSPR: u16 = 0x008;
const FSSR: u16 = 0x00A;
const FSBER: u16 = 0x00C;

fn ticks(r: &mut Rig<Inputs>, n: usize) -> Vec<u16> {
    (0..n).map(|_| r.tick()).collect()
}

#[test]
fn rising_edge_interrupt_a() {
    let mut r = Rig::new(Inputs::default());
    r.wr(6, FSSR, 1 << 4);
    r.wr(6, MASKAS, 1 << 4);
    let a = irq_bit(Source::FlagA);
    assert!(ticks(&mut r, 3).iter().all(|&b| b & a == 0));
    r.b.pf = 1 << 4;
    // One HCLK of input synchronisation, then the edge latch drives interrupt A.
    assert_eq!(r.tick() & a, 0);
    assert_ne!(r.tick() & a, 0);
    assert_eq!(r.rd(6, FLAGS) & 1 << 4, 1 << 4, "edge latched");
    // The latch holds after the pin falls, until FLAGC.
    r.b.pf = 0;
    assert!(
        ticks(&mut r, 3).iter().all(|&b| b & a == 0),
        "no new request"
    );
    assert_eq!(r.rd(6, FLAGC) & 1 << 4, 1 << 4);
    r.wr(6, FLAGC, 1 << 4);
    assert_eq!(r.rd(6, FLAGC) & 1 << 4, 0);
    r.b.pf = 1 << 4;
    let again = ticks(&mut r, 3);
    assert_eq!(again.iter().filter(|&&b| b & a != 0).count(), 1);
}

#[test]
fn falling_and_both_edges() {
    let mut r = Rig::new(Inputs {
        pf: 0b11,
        ..Inputs::default()
    });
    r.wr(6, FSSR, 0b11);
    r.wr(6, FSPR, 0b01); // PF0 falling edge
    r.wr(6, FSBER, 0b10); // PF1 both edges
    ticks(&mut r, 3);
    r.wr(6, FLAGC, 0b11);
    r.b.pf = 0b00;
    ticks(&mut r, 2);
    assert_eq!(r.rd(6, FLAGS) & 0b11, 0b11, "PF0 fell, PF1 fell");
    r.wr(6, FLAGC, 0b11);
    r.b.pf = 0b11;
    ticks(&mut r, 2);
    assert_eq!(r.rd(6, FLAGS) & 0b11, 0b10, "only PF1 on the rise");
}

#[test]
fn level_interrupt_b_active_low() {
    let mut r = Rig::new(Inputs {
        pf: 1 << 5,
        ..Inputs::default()
    });
    r.wr(6, FSPR, 1 << 5);
    r.wr(6, MASKBS, 1 << 5);
    let b = irq_bit(Source::FlagB);
    assert!(ticks(&mut r, 3).iter().all(|&x| x & b == 0));
    r.b.pf = 0;
    let t = ticks(&mut r, 4);
    assert_eq!(
        t.iter().filter(|&&x| x & b != 0).count(),
        1,
        "one request per assertion"
    );
    assert_eq!(r.rd(6, FLAGS) & 1 << 5, 1 << 5, "reads asserted while low");
    r.b.pf = 1 << 5;
    ticks(&mut r, 2);
    assert_eq!(r.rd(6, FLAGS) & 1 << 5, 0);
}

#[test]
fn outputs_and_software_interrupt() {
    let mut r = Rig::new(Inputs::default());
    r.wr(6, DIR, 0x00F0);
    r.wr(6, FLAGS, 0x0030);
    r.tick();
    assert_eq!(r.p.pins.pf_dir & 0x00F0, 0x00F0);
    assert_eq!(r.p.pins.pf_out & 0x00F0, 0x0030);
    r.wr(6, FLAGC, 0x0010);
    r.tick();
    assert_eq!(r.p.pins.pf_out & 0x00F0, 0x0020);
    // An output flag with its mask bit set raises interrupt A (software interrupt).
    r.wr(6, MASKAS, 0x0020);
    assert_ne!(r.tick() & irq_bit(Source::FlagA), 0);
}
