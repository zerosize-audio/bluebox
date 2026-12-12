//! I/O register values after hardware reset (HWR Table B-1).

use adsp2191::clock::Straps;
use adsp2191::{Chip, ChipConfig, NullBoard, Peripherals};

#[test]
fn table_b1_reset_values() {
    let p = Peripherals::new(
        16e6,
        Straps {
            msel: 0,
            df: false,
            bypass: false,
            boot_mode: 0,
        },
    );
    let expect: &[(u8, u16, u16, &str)] = &[
        (0x00, 0x080, 0x0200, "E_STAT (see open question)"),
        (0x00, 0x200, 0x0010, "PLLCTL"),
        (0x00, 0x203, 0x0000, "NXTSCR"),
        (0x00, 0x204, 0x0000, "SYSCR"),
        (0x01, 0x200, 0x3210, "IPR0"),
        (0x01, 0x201, 0x7654, "IPR1"),
        (0x01, 0x202, 0xBA98, "IPR2"),
        (0x01, 0x203, 0x0BBB, "IPR3"),
        (0x02, 0x200, 0x0000, "SP0_TCR"),
        (0x02, 0x201, 0x0000, "SP0_RCR"),
        (0x02, 0x208, 0x0000, "SP0_STATR"),
        (0x02, 0x219, 0x0000, "SP0_MCMC1"),
        (0x02, 0x301, 0x0000, "SP0DR_CFG"),
        (0x02, 0x106, 0x0000, "DMACW_CPR"),
        (0x03, 0x000, 0x0000, "SP1_TCR"),
        (0x03, 0x208, 0x0000, "SP2_STATR"),
        (0x04, 0x000, 0x0400, "SPICTL0"),
        (0x04, 0x001, 0xFF00, "SPIFLG0"),
        (0x04, 0x002, 0x0001, "SPIST0"),
        (0x04, 0x005, 0x0000, "SPIBAUD0"),
        (0x04, 0x200, 0x0400, "SPICTL1"),
        (0x04, 0x201, 0xFF00, "SPIFLG1"),
        (0x04, 0x202, 0x0001, "SPIST1"),
        (0x05, 0x001, 0x0000, "IER"),
        (0x05, 0x002, 0x0001, "IIR"),
        (0x05, 0x003, 0x0000, "LCR"),
        (0x05, 0x004, 0x0000, "MCR"),
        (0x05, 0x005, 0x0060, "LSR"),
        (0x05, 0x200, 0x0000, "T_GSR0"),
        (0x05, 0x201, 0x0000, "T_CFGR0"),
        (0x05, 0x217, 0x0000, "T_WHR2"),
        (0x06, 0x000, 0x0000, "DIR"),
        (0x06, 0x004, 0x0000, "MASKAC"),
        (0x06, 0x008, 0x0000, "FSPR"),
        (0x06, 0x201, 0x0070, "EMICTL"),
        (0x06, 0x202, 0x0DFF, "BMSCTL"),
        (0x06, 0x203, 0x0DFF, "MS0CTL"),
        (0x06, 0x204, 0x0DFF, "MS1CTL"),
        (0x06, 0x205, 0x0DFF, "MS2CTL"),
        (0x06, 0x206, 0x0000, "MS3CTL"),
        (0x06, 0x207, 0x0000, "IOMSCTL"),
        (0x06, 0x208, 0x0000, "EMISTAT"),
        (0x07, 0x001, 0x0000, "HPCR"),
        (0x07, 0x0FC, 0x0000, "HPSMPHA"),
    ];
    for &(page, addr, want, name) in expect {
        assert_eq!(
            p.io_peek(page, addr, 0),
            want,
            "{name} at {page:02X}:{addr:03X}"
        );
    }
    // Every DMA channel register is 0.
    for &(page, base) in &adsp2191::dma::CHANNEL_BASE {
        for off in 0..8 {
            assert_eq!(
                p.io_peek(page, base + off, 0),
                0,
                "DMA {page:02X}:{:03X}",
                base + off
            );
        }
    }
}

#[test]
fn straps_are_latched() {
    let straps = Straps {
        msel: 6,
        df: false,
        bypass: false,
        boot_mode: 0b001,
    };
    let p = Peripherals::new(25e6, straps);
    assert_eq!(p.io_peek(0, 0x200, 0), 0x0010 | 6 << 9);
    assert_eq!(p.io_peek(0, 0x204, 0), 0b010, "BMODE0 → SYSCR bit 1");
    assert!(
        (p.clock.cclk_hz() - 150e6).abs() < 1.0,
        "HWR Figure 14-4: 25 MHz × 6"
    );
    assert!((p.clock.hclk_hz() - 75e6).abs() < 1.0);
}

#[test]
fn chip_reset_state() {
    let chip = Chip::new(NullBoard, ChipConfig::default());
    assert_eq!(chip.core.pc(), 0);
    assert_eq!(chip.cycle(), 0);
    assert_eq!(chip.periph().sources(), 0);
}
