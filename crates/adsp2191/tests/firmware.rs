//! Boot equivalence with `bluebox_os::BootImage`, and a smoke run of the real 3.5
//! DSP image through the whole chip.

use adsp219x::core::{DM16_BASE, names};
use adsp2191::{Board, Chip, ChipConfig, Pins, Source, Space};
use bluebox_os::DspOs;
use bluebox_os::boot::{BlockKind, BootImage};

/// An 8-bit EPROM in boot space and idle SPI selects, nothing else.
struct Eprom {
    rom: Vec<u8>,
    boot_writes: usize,
}

impl Board for Eprom {
    fn ext_read(&mut self, space: Space, phys: u32) -> u16 {
        match space {
            Space::Boot => self.rom.get(phys as usize).map_or(0xFF, |&b| u16::from(b)),
            _ => 0xFFFF,
        }
    }

    fn ext_write(&mut self, space: Space, _phys: u32, _value: u16) {
        if space == Space::Boot {
            self.boot_writes += 1;
        }
    }

    /// The SPI slave-select inputs (PF0/PF1) idle high: no master is talking.
    fn hclk(&mut self, pins: &mut Pins) {
        pins.pf_in |= 0b11;
    }
}

fn load(name: &str) -> Option<(Vec<u8>, BootImage)> {
    let bytes = bluebox_os::locate::read_private(name)?;
    let os = DspOs::parse(&bytes).expect("syx");
    let boot = BootImage::parse(&os.image).expect("boot");
    Some((os.image, boot))
}

fn booted() -> Option<(Chip<Eprom>, BootImage)> {
    let (rom, image) = load("dsp.syx")?;
    let mut chip = Chip::new(
        Eprom {
            rom,
            boot_writes: 0,
        },
        ChipConfig::default(),
    );
    let report = chip.boot().expect("boot");
    assert_eq!(report.control, image.control);
    assert_eq!(report.blocks, image.blocks.len());
    assert_eq!(report.end as usize, image.end);
    Some((chip, image))
}

#[test]
fn boot_rom_matches_boot_image() {
    let Some((chip, image)) = booted() else {
        return;
    };
    // 16-bit blocks loaded below DM16_BASE sit in bits 23:8 in the chip (DM-bus
    // convention) but zero-extended in BootImage.
    let mut dm_low = vec![false; 0x1_0000];
    for b in &image.blocks {
        if b.kind == BlockKind::Dm16 {
            for a in b.addr..b.addr + u32::from(b.count) {
                dm_low[a as usize] = a < DM16_BASE;
            }
        } else {
            for a in b.addr..b.addr + u32::from(b.count) {
                dm_low[a as usize] = false;
            }
        }
    }
    let mem = chip.core.mem();
    for (a, (&got, &want)) in mem.iter().zip(image.memory.iter()).enumerate() {
        let want = if dm_low[a] {
            (want & 0xFFFF) << 8
        } else if a < DM16_BASE as usize {
            want & 0xFF_FFFF
        } else {
            want & 0xFFFF
        };
        assert_eq!(got, want, "word {a:#06x}");
    }
    assert_eq!(chip.core.pc(), 0);
    // The kernel leaves the vectors at 0 and the boot-space timing from the control word.
    assert_ne!(chip.periph().clock.syscr() & 0x10, 0);
    assert_eq!(mem[0], 0x10_0009);
}

#[test]
fn firmware_smoke_run() {
    let Some((mut chip, _)) = booted() else {
        return;
    };
    chip.periph_mut().touches = Some(std::collections::BTreeMap::default());
    let mut steps = 0u64;
    while chip.cycle() < 2_000_000 {
        chip.step();
        steps += 1;
    }
    let p = chip.periph();
    let touches = p.touches.as_ref().expect("enabled");
    eprintln!("== IO register touches after {} cycles ==", chip.cycle());
    for (&(page, addr), t) in touches {
        eprintln!(
            "  {page:02X}:{addr:03X}  reads {:>8}  writes {:>6}  now {:#06x}",
            t.reads,
            t.writes,
            p.io_peek(page, addr, chip.cycle())
        );
    }
    let imask = chip.core.reg(names::IMASK);
    let icntl = chip.core.reg(names::ICNTL);
    eprintln!(
        "IMASK {imask:#06x}  ICNTL {icntl:#06x}  IRPTL {:#06x}",
        chip.core.reg(names::IRPTL)
    );
    eprintln!(
        "SYSCR {:#06x}  PLLCTL {:#06x}",
        p.clock.syscr(),
        p.io_peek(0, 0x200, 0)
    );
    for s in Source::ALL {
        if let Some(l) = p.sic.level(s) {
            let bit = l + 4;
            if imask & (1 << bit) != 0 {
                eprintln!("  enabled: {:<11} -> DSPIRQ{l} (IMASK bit {bit})", s.name());
            }
        }
    }
    eprintln!("interrupts taken by IRPTL bit: {:?}", chip.stats.interrupts);
    eprintln!(
        "DMA stolen {}  words per channel {:?}  boot-space writes {}",
        chip.stats.dma_stolen, p.dma.words, chip.io.board.boot_writes
    );
    eprintln!(
        "core: pc {:#08x}  cycles {}  steps {steps}",
        chip.core.pc(),
        chip.core.cycles()
    );
    assert!(chip.core.stats().instructions > 100_000);
    assert!(!touches.is_empty());
}
