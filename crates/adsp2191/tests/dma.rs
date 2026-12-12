//! DMA: descriptor chains, write-back, memory DMA through the FIFO, autobuffer.

#![allow(clippy::cast_possible_truncation)]

use adsp2191::dma::{Dma, DmaAddr, DmaMem, DmaPorts, DmaWord, cfg, ch};

struct Mem {
    words: Vec<u32>,
    accesses: usize,
}

impl DmaMem for Mem {
    fn read(&mut self, a: DmaAddr) -> (u32, u32) {
        self.accesses += 1;
        (self.words[usize::from(a.addr)], 1)
    }

    fn write(&mut self, a: DmaAddr, v: u32) -> u32 {
        self.accesses += 1;
        self.words[usize::from(a.addr)] = v;
        1
    }
}

/// A peripheral that produces `rx` words and swallows everything it is sent.
#[derive(Default)]
struct Port {
    rx: Vec<u16>,
    tx: Vec<u16>,
}

impl DmaPorts for Port {
    fn take(&mut self, _ch: usize) -> Option<DmaWord> {
        (!self.rx.is_empty()).then(|| DmaWord::Data(self.rx.remove(0)))
    }

    fn wants(&self, _ch: usize) -> bool {
        true
    }

    fn put(&mut self, _ch: usize, v: u16) {
        self.tx.push(v);
    }
}

fn mem() -> Mem {
    Mem {
        words: vec![0; 0x1_0000],
        accesses: 0,
    }
}

fn descriptor(m: &mut Mem, at: usize, head: u16, sra: u16, cnt: u16, next: u16) {
    for (i, w) in [head, 0, sra, cnt, next].into_iter().enumerate() {
        m.words[at + i] = u32::from(w);
    }
}

#[test]
fn memory_dma_descriptor_chain() {
    let mut m = mem();
    for i in 0..6 {
        m.words[0x1000 + i] = 0xA000 + i as u32;
    }
    descriptor(&mut m, 0x100, cfg::DOWN | cfg::DCOME, 0x1000, 6, 0);
    descriptor(
        &mut m,
        0x110,
        cfg::DOWN | cfg::TRAN | cfg::DCOME,
        0x2000,
        6,
        0,
    );
    let mut d = Dma::new();
    for (n, desc) in [(ch::MEMR, 0x100), (ch::MEMW, 0x110)] {
        d.write(n, 5, desc);
        d.write(n, 6, 1); // DR
    }
    // Software enables the channels after DR (HWR p6-12).
    d.write(ch::MEMR, 1, cfg::DEN);
    d.write(ch::MEMW, 1, cfg::DEN);
    let mut port = Port::default();
    let mut cycles = 0;
    let mut services = 0;
    while services < 200 {
        let c = d.service(&mut port, &mut m);
        if c == 0 {
            break;
        }
        cycles += c;
        services += 1;
    }
    for i in 0..6 {
        assert_eq!(m.words[0x2000 + i], 0xA000 + i as u32, "word {i}");
    }
    // 2 × (5 descriptor reads + 6 data + 1 write-back) accesses, one cycle each.
    assert_eq!(cycles, 24);
    assert_eq!(m.accesses, 24);
    assert_eq!(
        m.words[0x100] & u32::from(cfg::DOWN),
        0,
        "ownership returned"
    );
    assert_eq!(m.words[0x110] & u32::from(cfg::DOWN), 0);
    assert!(d.irq(ch::MEMR) && d.irq(ch::MEMW));
    assert!(!d.enabled(ch::MEMW), "next = 0 ends the chain");
    d.write(ch::MEMW, 7, 1);
    assert!(!d.irq(ch::MEMW));
    assert_eq!(d.words[ch::MEMR], 6);
}

#[test]
fn chain_follows_next_pointer() {
    let mut m = mem();
    descriptor(&mut m, 0x200, cfg::DOWN | cfg::TRAN, 0x3000, 2, 0x208);
    descriptor(
        &mut m,
        0x208,
        cfg::DOWN | cfg::TRAN | cfg::DCOME,
        0x3100,
        3,
        0,
    );
    let mut d = Dma::new();
    d.write(ch::SP0R, 5, 0x200);
    d.write(ch::SP0R, 6, 1);
    d.write(ch::SP0R, 1, cfg::DEN);
    let mut port = Port {
        rx: vec![1, 2, 3, 4, 5],
        tx: Vec::new(),
    };
    while d.service(&mut port, &mut m) > 0 {}
    assert_eq!(&m.words[0x3000..0x3002], &[1, 2]);
    assert_eq!(&m.words[0x3100..0x3103], &[3, 4, 5]);
    assert!(d.irq(ch::SP0R), "second descriptor's completion interrupt");
}

#[test]
fn autobuffer_half_and_full_interrupts() {
    let mut m = mem();
    for i in 0..4 {
        m.words[0x400 + i] = 10 + i as u32;
    }
    let mut d = Dma::new();
    let n = ch::SP0T;
    d.write(n, 3, 0x400);
    d.write(n, 4, 4);
    d.write(n, 1, cfg::DAUTO | cfg::DCOME | cfg::DEN);
    let mut port = Port::default();
    let mut irqs = Vec::new();
    for k in 0..8 {
        d.service(&mut port, &mut m);
        if d.irq(n) {
            irqs.push(k);
            d.write(n, 7, 1);
        }
    }
    assert_eq!(port.tx, [10, 11, 12, 13, 10, 11, 12, 13]);
    assert_eq!(irqs, [1, 3, 5, 7], "half-way and wrap");
}
