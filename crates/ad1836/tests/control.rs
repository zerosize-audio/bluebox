//! Control port: register defaults, SPI frames at pin level, read-back and the
//! documented write quirks.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

use ad1836::{Ad1836, AnalogIn, AnalogParams, Config, ControlWord, Reg};

fn codec(cfg: Config) -> Ad1836 {
    Ad1836::new(cfg)
}

fn write(c: &mut Ad1836, reg: Reg, v: u16) {
    c.spi_transfer(ControlWord::write(reg, v).encode());
}

fn read(c: &mut Ad1836, reg: Reg) -> u16 {
    c.spi_transfer(ControlWord::read(reg).encode())
}

#[test]
fn registers_reset_to_zero() {
    let c = codec(Config::default());
    for reg in Reg::ALL {
        let want = if reg.is_peak() { 60 << 4 } else { 0 };
        assert_eq!(c.register(reg), want, "{reg:?}");
        assert_eq!(reg.reset_value(), 0);
    }
}

#[test]
fn spi_write_and_model_readback() {
    let mut c = codec(Config::default());
    let values = [
        (Reg::DacCtrl1, 0x3FC),
        (Reg::DacCtrl2, 0x03F),
        (Reg::Dac1LVol, 0x3FF),
        (Reg::Dac1RVol, 0x155),
        (Reg::Dac2LVol, 0x2AA),
        (Reg::Dac2RVol, 0x001),
        (Reg::Dac3LVol, 0x200),
        (Reg::Dac3RVol, 0x100),
        (Reg::AdcCtrl1, 0x100),
        (Reg::AdcCtrl2, 0x380),
        (Reg::AdcCtrl3, 0x00A),
    ];
    for (reg, v) in values {
        write(&mut c, reg, v);
    }
    for (reg, v) in values {
        assert_eq!(c.register(reg), v, "{reg:?}");
    }
    // Writes to read-only and reserved addresses are ignored.
    write(&mut c, Reg::Adc1LPeak, 0x3FF);
    write(&mut c, Reg::Reserved, 0x3FF);
    assert_eq!(c.register(Reg::Reserved), 0);
}

#[test]
fn control_registers_are_write_only_unless_configured() {
    let mut c = codec(Config::default());
    write(&mut c, Reg::Dac1LVol, 0x2A5);
    assert_eq!(read(&mut c, Reg::Dac1LVol), 0, "COUT three-stated");
    let mut c = codec(Config {
        control_readback: true,
        ..Config::default()
    });
    write(&mut c, Reg::Dac1LVol, 0x2A5);
    assert_eq!(read(&mut c, Reg::Dac1LVol), 0x2A5);
}

#[test]
fn cout_timing_at_pin_level() {
    let mut c = codec(Config {
        control_readback: true,
        ..Config::default()
    });
    write(&mut c, Reg::Dac2RVol, 0b10_1100_0111);
    let word = ControlWord::read(Reg::Dac2RVol).encode();
    assert_eq!(
        c.set_control(false, true, false),
        None,
        "latch low, COUT idle"
    );
    let mut seen = Vec::new();
    for k in (0..16).rev() {
        let d = (word >> k) & 1 != 0;
        // Falling edge: CDATA changes, COUT updates.
        let after_fall = c.set_control(false, false, d);
        // Rising edge: both sides sample.
        let at_rise = c.set_control(false, true, d);
        assert_eq!(after_fall, at_rise, "COUT only changes on falling CCLK");
        seen.push(at_rise);
    }
    // Bits 15..10: three-state; bits 9..0: the data, MSB first.
    assert!(seen[..6].iter().all(Option::is_none), "{seen:?}");
    let data: u16 = seen[6..]
        .iter()
        .fold(0, |a, b| (a << 1) | u16::from(b.expect("driven")));
    assert_eq!(data, 0b10_1100_0111);
    assert_eq!(
        c.set_control(true, true, false),
        None,
        "latch high three-states COUT"
    );
}

#[test]
fn write_takes_effect_on_latch_rise_and_short_frames_are_ignored() {
    let mut c = codec(Config::default());
    let word = ControlWord::write(Reg::Dac1LVol, 0x123).encode();
    c.set_control(false, true, false);
    for k in (0..16).rev() {
        let d = (word >> k) & 1 != 0;
        c.set_control(false, false, d);
        c.set_control(false, true, d);
    }
    assert_eq!(c.register(Reg::Dac1LVol), 0, "not before CLATCH rises");
    c.set_control(true, true, false);
    assert_eq!(c.register(Reg::Dac1LVol), 0x123);
    // A 15-clock frame is dropped.
    c.set_control(false, true, false);
    for k in (1..16).rev() {
        let d = (ControlWord::write(Reg::Dac1LVol, 0x3FF).encode() >> k) & 1 != 0;
        c.set_control(false, false, d);
        c.set_control(false, true, d);
    }
    c.set_control(true, true, false);
    assert_eq!(c.register(Reg::Dac1LVol), 0x123);
}

#[test]
fn clock_mode_change_drops_other_bits() {
    let mut c = codec(Config::default());
    write(&mut c, Reg::AdcCtrl3, 0x00A);
    write(&mut c, Reg::AdcCtrl3, 0x040 | 0x03F);
    assert_eq!(c.register(Reg::AdcCtrl3), 0x04A, "only bits 7:6 taken");
    write(&mut c, Reg::AdcCtrl3, 0x040 | 0x03F);
    assert_eq!(c.register(Reg::AdcCtrl3), 0x07F);
}

#[test]
fn spi_anomaly_drops_first_dac_write_after_adc_access() {
    let mut c = codec(Config {
        spi_anomaly: true,
        ..Config::default()
    });
    write(&mut c, Reg::AdcCtrl1, 0x100);
    write(&mut c, Reg::DacCtrl2, 0x030);
    assert_eq!(c.register(Reg::DacCtrl2), 0, "first write lost");
    write(&mut c, Reg::DacCtrl2, 0x030);
    assert_eq!(c.register(Reg::DacCtrl2), 0x030, "repeat works");
    let mut c = codec(Config::default());
    write(&mut c, Reg::AdcCtrl1, 0x100);
    write(&mut c, Reg::DacCtrl2, 0x030);
    assert_eq!(c.register(Reg::DacCtrl2), 0x030, "off by default");
}

#[test]
fn peak_registers_hold_until_read_then_clear() {
    let mut c = codec(Config {
        analog: AnalogParams::ideal(),
        oversampling: ad1836::Oversampling::X4,
        ..Config::default()
    });
    let fs = AnalogParams::ideal().adc_full_scale_peak();
    // −20 dB FS DC on ADC1L, −6.5 dB FS on ADC2R; let the decimator settle.
    let s = AnalogIn {
        adc1: [0.099 * fs, 0.0],
        adc2: [0.0, 0.473 * fs],
        ..AnalogIn::default()
    };
    c.adc_in(std::iter::repeat_n(s, 4 * 200));
    for _ in 0..190 {
        c.adc_frame();
    }
    // The step's filter overshoot (Gibbs) is held: ADC1L peaked above −20 dB FS.
    assert_eq!(read(&mut c, Reg::Adc1LPeak), 19 << 4);
    for reg in [Reg::Adc1RPeak, Reg::Adc2LPeak, Reg::Adc2RPeak] {
        read(&mut c, reg);
    }
    for _ in 0..10 {
        c.adc_frame();
    }
    assert_eq!(read(&mut c, Reg::Adc1LPeak), 20 << 4);
    assert_eq!(read(&mut c, Reg::Adc2RPeak), 6 << 4);
    assert_eq!(
        read(&mut c, Reg::Adc1RPeak),
        60 << 4,
        "silent channel: −60 dB"
    );
    // Cleared by the read: no sample since → minimum.
    assert_eq!(read(&mut c, Reg::Adc1LPeak), 60 << 4);
    // Updated at the next sample.
    c.adc_in(std::iter::repeat_n(s, 4));
    c.adc_frame();
    assert_eq!(read(&mut c, Reg::Adc1LPeak), 20 << 4);
}

#[test]
fn reset_pin_restores_defaults() {
    let mut c = codec(Config::default());
    write(&mut c, Reg::Dac1LVol, 0x3FF);
    c.pins.pd_rst = false;
    c.step();
    assert_eq!(c.register(Reg::Dac1LVol), 0);
    c.pins.pd_rst = true;
    c.step();
    write(&mut c, Reg::Dac1LVol, 0x200);
    assert_eq!(c.register(Reg::Dac1LVol), 0x200);
}
