//! Configuration words and timing parameters.

use pic18::{ConfigWords, Oscillator, Timing};

const OSCS: [Oscillator; 8] = [
    Oscillator::Lp,
    Oscillator::Xt,
    Oscillator::Hs,
    Oscillator::Rc,
    Oscillator::Ec,
    Oscillator::EcIo,
    Oscillator::HsPll,
    Oscillator::RcIo,
];

#[test]
fn oscillator_modes_round_trip_through_fosc_bits() {
    for (bits, osc) in OSCS.into_iter().enumerate() {
        let cfg = ConfigWords::erased().with_oscillator(osc);
        assert_eq!(cfg.oscillator(), osc);
        assert_eq!(usize::from(cfg.bytes[1] & 7), bits, "{osc:?}");
        // OSCSEN (bit 5) is untouched.
        assert_eq!(cfg.bytes[1] & !7, 0x20, "{osc:?}");
        assert_eq!(
            osc.ra6_is_io(),
            matches!(osc, Oscillator::EcIo | Oscillator::RcIo)
        );
    }
}

#[test]
fn erased_configuration() {
    let cfg = ConfigWords::erased();
    assert_eq!(
        cfg.bytes,
        [
            0x00, 0x27, 0x0F, 0x0F, 0x00, 0x01, 0x85, 0x00, 0x0F, 0xC0, 0x0F, 0xE0, 0x0F, 0x40
        ]
    );
    assert_eq!(cfg.oscillator(), Oscillator::RcIo);
    assert!(cfg.wdt_enabled());
    assert_eq!(cfg.wdt_postscale(), 128);
    assert!(cfg.stvren());
    assert!(cfg.boren());
}

#[test]
fn default_configuration() {
    let cfg = ConfigWords::default();
    assert_eq!(cfg.oscillator(), Oscillator::HsPll);
    assert!(!cfg.wdt_enabled());
    assert_eq!(cfg.wdt_postscale(), 128);
    assert!(cfg.stvren());
    assert!(cfg.boren());
    assert_eq!(cfg.bytes[1], 0x26);
    assert_eq!(cfg.bytes[3], 0x0E);
    assert_eq!(cfg.bytes[6], 0x85);
}

#[test]
fn wdt_postscale_rounds_down_to_a_power_of_two() {
    for (asked, got) in [
        (0, 1),
        (1, 1),
        (2, 2),
        (3, 2),
        (4, 4),
        (5, 4),
        (100, 64),
        (128, 128),
        (255, 128),
    ] {
        let cfg = ConfigWords::erased().with_wdt(false, asked);
        assert_eq!(cfg.wdt_postscale(), got, "asked {asked}");
        assert!(!cfg.wdt_enabled());
    }
    let cfg = ConfigWords::erased().with_wdt(true, 16);
    assert_eq!(cfg.bytes[3], 0x09);
}

#[test]
fn stvren_and_boren_bits() {
    let cfg = ConfigWords::default().with_stvren(false);
    assert!(!cfg.stvren());
    assert_eq!(cfg.bytes[6], 0x84, "LVP and DEBUG bits kept");
    let mut cfg = ConfigWords::default();
    cfg.bytes[2] &= !2;
    assert!(!cfg.boren());
}

#[test]
fn typical_timing_scales_with_the_clock() {
    let t = Timing::typical(40_000_000);
    assert_eq!(
        t,
        Timing {
            fosc_hz: 40_000_000,
            wdt_period: 720_000,
            eeprom_write: 160_000,
            flash_write: 80_000,
            wake_delay: 4096,
            adc_rc_conversion: 1920,
        }
    );
    assert_eq!(Timing::default(), t);
    let slow = Timing::typical(4_000_000);
    assert_eq!(
        (slow.wdt_period, slow.eeprom_write, slow.flash_write),
        (72_000, 16_000, 8_000)
    );
    assert_eq!((slow.wake_delay, slow.adc_rc_conversion), (4096, 192));
}
