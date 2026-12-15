//! Small public building blocks: register field codecs, word conversions, peak codes,
//! the clock bridge, first-order sections, the Remez designer's error paths and the
//! interpolator/decimator.

// Binary literals are grouped by register field; exact values are expected where compared.
#![allow(
    clippy::float_cmp,
    clippy::unusual_byte_groupings,
    clippy::cast_possible_truncation
)]

use ad1836::analog::{peak_code, unit_to_word, word_to_unit};
use ad1836::dsp::iir::{
    HPF_CORNER, deemphasis_filter, deemphasis_ideal, deemphasis_rate, high_pass,
};
use ad1836::dsp::remez::{Band, RemezError, amplitude, remez};
use ad1836::dsp::{Decimator, FilterKind, FirstOrder, Interpolator, Oversampling};
use ad1836::regs::{Adc2Input, DATA_MASK, Deemphasis};
use ad1836::serial::{adc_frame, adc_std_bit, aux_adc_slot, sext24, word_bit};
use ad1836::{
    AnalogParams, ClockBridge, ClockMode, ControlWord, Reg, Registers, SerialMode, WordWidth,
};

#[test]
fn register_addresses_and_classes() {
    for (i, r) in Reg::ALL.iter().enumerate() {
        assert_eq!(usize::from(r.addr()), i);
        assert_eq!(Reg::from_addr(i as u8), *r);
        assert_eq!(Reg::from_addr(i as u8 | 0xF0), *r, "upper bits ignored");
        assert_eq!(r.is_dac(), i < 8);
        assert_eq!(r.is_peak(), (8..12).contains(&i));
        assert_eq!(r.reset_value(), 0);
    }
    assert_eq!(DATA_MASK, 0x3FF);
}

#[test]
fn control_words_round_trip_for_every_register() {
    for r in Reg::ALL {
        for data in [0, 1, 0x155, 0x2AA, 0x3FF] {
            let w = ControlWord::write(r, data);
            assert_eq!(ControlWord::decode(w.encode()), w);
            assert_eq!(w.encode() >> 12, u16::from(r.addr()));
            assert_eq!(w.encode() & 0x3FF, data);
            assert_eq!(w.encode() & 0x0800, 0, "write: R/W bit clear");
        }
        let rd = ControlWord::read(r);
        assert_eq!(rd.encode(), (u16::from(r.addr()) << 12) | 0x0800);
        assert_eq!(ControlWord::decode(rd.encode()), rd);
    }
}

#[test]
fn serial_mode_codes() {
    let modes = [
        SerialMode::I2s,
        SerialMode::RightJustified,
        SerialMode::Dsp,
        SerialMode::LeftJustified,
        SerialMode::Packed256,
        SerialMode::Packed128,
        SerialMode::PackedAux,
    ];
    for (code, m) in modes.iter().enumerate() {
        assert_eq!(m.bits(), code as u16);
        assert_eq!(SerialMode::from_bits(code as u16, true), *m);
    }
    // The DAC has no Packed AUX code; reserved codes read as I²S.
    assert_eq!(SerialMode::from_bits(6, false), SerialMode::I2s);
    assert_eq!(SerialMode::from_bits(7, false), SerialMode::I2s);
    assert_eq!(SerialMode::from_bits(7, true), SerialMode::I2s);
    assert_eq!(
        SerialMode::from_bits(8 | 2, true),
        SerialMode::Dsp,
        "3-bit field"
    );
    assert_eq!(SerialMode::default(), SerialMode::I2s);
}

#[test]
fn word_width_deemphasis_and_clock_codes() {
    assert_eq!(WordWidth::from_bits(0).bits(), 24);
    assert_eq!(WordWidth::from_bits(1).bits(), 20);
    assert_eq!(WordWidth::from_bits(2).bits(), 16);
    assert_eq!(WordWidth::from_bits(3), WordWidth::W24, "reserved code");
    assert_eq!(Deemphasis::from_bits(0), Deemphasis::None);
    assert_eq!(Deemphasis::from_bits(1), Deemphasis::Fs44k1);
    assert_eq!(Deemphasis::from_bits(2), Deemphasis::Fs32k);
    assert_eq!(Deemphasis::from_bits(3), Deemphasis::Fs48k);
    let clocks = [
        (0, ClockMode::X256, 256, 1),
        (1, ClockMode::X512, 512, 2),
        (2, ClockMode::X768, 768, 3),
        (3, ClockMode::X256, 256, 1),
    ];
    for (code, mode, ratio, edges) in clocks {
        let m = ClockMode::from_bits(code);
        assert_eq!(m, mode);
        assert_eq!(m.ratio(), ratio);
        assert_eq!(m.edges_per_tick(), edges);
        // Internal clock is always 512·fs: 2·ratio edges per 512 ticks.
        assert_eq!(2 * ratio, 512 * edges);
    }
}

#[test]
fn register_field_views() {
    let mut r = Registers::new();
    r.set(Reg::DacCtrl1, 0x3FF);
    assert_eq!(r.deemphasis(), Deemphasis::Fs48k);
    assert_eq!(r.dac_mode(), SerialMode::I2s, "code 7 reserved");
    assert_eq!(r.dac_width(), WordWidth::W24);
    assert!(r.dac_power_down() && r.dac_96k());
    r.set(Reg::DacCtrl1, 0b01_101_10_0_0_0);
    assert_eq!(r.deemphasis(), Deemphasis::Fs44k1);
    assert_eq!(r.dac_mode(), SerialMode::Packed128);
    assert_eq!(r.dac_width(), WordWidth::W16);
    assert!(!r.dac_power_down() && !r.dac_96k());
    assert_eq!(r.effective_dac_mode(), SerialMode::Packed128);

    r.set(Reg::DacCtrl2, 0b10_0101);
    let mutes: Vec<bool> = (0..6).map(|ch| r.dac_mute(ch)).collect();
    assert_eq!(mutes, [true, false, true, false, false, true]);
    for ch in 0..6 {
        r.set(Reg::ALL[2 + ch], 100 * ch as u16 + 1);
        assert_eq!(r.dac_volume(ch), 100 * ch as u16 + 1);
    }
    r.set(Reg::Dac1LVol, 0xFFFF);
    assert_eq!(r.get(Reg::Dac1LVol), 0x3FF, "masked");

    // ADC Control 1: HPF, power-down, 96 kHz, left/right PGA codes.
    r.set(Reg::AdcCtrl1, 0b1_1_1_011_101);
    assert!(r.adc_hpf() && r.adc_power_down() && r.adc_96k());
    assert_eq!(r.pga_gain_db(false), 9);
    assert_eq!(r.pga_gain_db(true), 12, "reserved code 101");
    for code in 0..8u16 {
        r.set(Reg::AdcCtrl1, code);
        assert_eq!(r.pga_gain_db(true), if code > 4 { 12 } else { 3 * code });
    }

    // ADC Control 2: AUX slave, DSP mode, 20 bits, mutes.
    r.set(Reg::AdcCtrl2, 0b0_010_01_1010);
    assert!(!r.aux_master());
    assert_eq!(r.adc_mode(), SerialMode::Dsp);
    assert_eq!(r.adc_width(), WordWidth::W20);
    let mutes: Vec<bool> = (0..4).map(|ch| r.adc_mute(ch)).collect();
    assert_eq!(mutes, [false, true, false, true]);

    // ADC Control 3: each side's input routing.
    let cases = [
        (0b00_0000, Adc2Input::Direct, Adc2Input::Direct),
        (
            0b00_1010,
            Adc2Input::DifferentialPga,
            Adc2Input::DifferentialPga,
        ),
        (
            0b11_1111,
            Adc2Input::Mux { input1: true },
            Adc2Input::Mux { input1: true },
        ),
        (
            0b10_1010,
            Adc2Input::Mux { input1: false },
            Adc2Input::DifferentialPga,
        ),
        (0b11_0101, Adc2Input::Direct, Adc2Input::Direct),
        (
            0b01_0011,
            Adc2Input::Direct,
            Adc2Input::Mux { input1: true },
        ),
    ];
    for (v, left, right) in cases {
        r.set(Reg::AdcCtrl3, v);
        assert_eq!(r.adc2_input(false), left, "{v:#b} left");
        assert_eq!(r.adc2_input(true), right, "{v:#b} right");
    }
    r.set(Reg::AdcCtrl3, 0b10 << 6);
    assert_eq!(r.clock_mode(), ClockMode::X768);
}

#[test]
fn serial_helpers() {
    assert!(word_bit(0x80_0000, 0, 24));
    assert!(!word_bit(0x80_0000, 1, 24));
    assert!(word_bit(0x00_0001, 23, 24));
    assert!(!word_bit(0x00_0001, 23, 20), "truncated to 20 bits");
    assert!(!word_bit(0xFF_FFFF, 24, 32), "past 24 bits");
    assert_eq!(sext24(0x7F_FFFF), 0x7F_FFFF);
    assert_eq!(sext24(0x80_0000), -0x80_0000);
    assert_eq!(sext24(0xFF_FFFF), -1);
    assert_eq!(sext24(0xAB00_0001), 1, "upper byte ignored");
    assert_eq!(adc_frame(SerialMode::I2s, false), (512, 64));
    assert_eq!(adc_frame(SerialMode::I2s, true), (256, 64));
    assert_eq!(adc_frame(SerialMode::Packed128, false), (512, 128));
    assert_eq!(adc_frame(SerialMode::Packed128, true), (256, 128));
    assert_eq!(adc_frame(SerialMode::Packed256, true), (512, 256));
    assert_eq!(adc_frame(SerialMode::PackedAux, true), (512, 256));
    let adc = [10, 11, 12, 13];
    let aux = [20, 21, 22, 23];
    let slots: Vec<u32> = (0..8).map(|s| aux_adc_slot(s, &adc, &aux)).collect();
    assert_eq!(slots, [10, 12, 20, 22, 11, 13, 21, 23]);
    // Packed AUX on the standard ADC pins: only the frame sync, in the last bit.
    let words = [0xFF_FFFF; 4];
    for b in 0..256 {
        let want = (b == 255, false, false);
        assert_eq!(
            adc_std_bit(SerialMode::PackedAux, b, &words, WordWidth::W24),
            want
        );
    }
    // Packed 128: frame sync high for the first half, slots 1L 2L 1R 2R.
    let words = [0x80_0000, 0, 0, 0x00_0001];
    assert_eq!(
        adc_std_bit(SerialMode::Packed128, 0, &words, WordWidth::W24),
        (true, true, false)
    );
    assert_eq!(
        adc_std_bit(SerialMode::Packed128, 64, &words, WordWidth::W24),
        (false, false, false)
    );
    assert_eq!(
        adc_std_bit(SerialMode::Packed128, 96 + 23, &words, WordWidth::W24),
        (false, true, false)
    );
    assert_eq!(
        adc_std_bit(SerialMode::Packed128, 96 + 23, &words, WordWidth::W20),
        (false, false, false)
    );
}

#[test]
fn word_conversions_and_peak_codes() {
    assert_eq!(word_to_unit(0x40_0000), 0.5);
    assert_eq!(word_to_unit(-0x80_0000), -1.0);
    assert_eq!(unit_to_word(0.5), 0x40_0000);
    assert_eq!(unit_to_word(-1.0), -0x80_0000);
    assert_eq!(unit_to_word(1.0), 0x7F_FFFF, "saturates");
    assert_eq!(unit_to_word(-3.0), -0x80_0000);
    for w in [-0x80_0000, -12_345, 0, 1, 0x7F_FFFF] {
        assert_eq!(unit_to_word(word_to_unit(w)), w);
    }
    assert_eq!(peak_code(0.0), 60);
    assert_eq!(peak_code(-1.0), 60);
    assert_eq!(peak_code(2.0), 0);
    assert_eq!(peak_code(1.0), 0);
    assert_eq!(peak_code(0.95), 0);
    assert_eq!(peak_code(0.85), 1);
    assert_eq!(peak_code(0.5), 6);
    assert_eq!(peak_code(1e-4), 60);
    assert_eq!(peak_code(1.1e-3), 59);
}

#[test]
fn analog_params_presets() {
    let t = AnalogParams::typical();
    assert_eq!(AnalogParams::default(), t);
    let i = AnalogParams::ideal();
    assert_eq!(i.dac_full_scale_vrms, t.dac_full_scale_vrms);
    assert_eq!(i.adc_full_scale_vrms, t.adc_full_scale_vrms);
    assert_eq!(i.dac_noise_dbfs, f64::NEG_INFINITY);
    assert_eq!(i.dac_offset_v, 0.0);
    assert!((t.dac_full_scale_peak() - 2.0 * std::f64::consts::SQRT_2).abs() < 1e-15);
    assert!((t.adc_full_scale_peak() - 2.18 * std::f64::consts::SQRT_2).abs() < 1e-15);
}

#[test]
fn clock_bridge_is_exact_and_even() {
    let mut b = ClockBridge::new(12_288_000, 160_000_000);
    let ticks: Vec<u32> = (0..160_000).map(|_| b.tick()).collect();
    assert_eq!(ticks.iter().map(|&t| u64::from(t)).sum::<u64>(), 2 * 12_288);
    assert!(ticks.iter().all(|&t| t <= 1), "at most one edge per tick");
    // Host slower than the edge rate: several edges per tick, never drifting.
    let mut b = ClockBridge::new(12_288_000, 10_000_000);
    let ticks: Vec<u32> = (0..10_000).map(|_| b.tick()).collect();
    assert!(ticks.iter().all(|&t| t == 2 || t == 3));
    assert_eq!(ticks.iter().map(|&t| u64::from(t)).sum::<u64>(), 2 * 12_288);
}

#[test]
#[should_panic(expected = "host clock must be non-zero")]
fn clock_bridge_rejects_zero_host_clock() {
    let _ = ClockBridge::new(1, 0);
}

#[test]
fn first_order_sections() {
    let mut id = FirstOrder::identity();
    for x in [1.0, -0.5, 0.25] {
        assert_eq!(id.process(x), x);
    }
    assert_eq!(id.magnitude(0.1), 1.0);
    assert_eq!(deemphasis_filter(Deemphasis::None), FirstOrder::identity());
    assert_eq!(deemphasis_rate(Deemphasis::None), None);
    // Documented minimax errors over 0 Hz–min(20 kHz, 0.45·fs).
    for (sel, fs, worst_db) in [
        (Deemphasis::Fs32k, 32_000.0, 0.093),
        (Deemphasis::Fs44k1, 44_100.0, 0.073),
        (Deemphasis::Fs48k, 48_000.0, 0.049),
    ] {
        assert_eq!(deemphasis_rate(sel), Some(fs));
        let f = deemphasis_filter(sel);
        assert!((f.magnitude(0.0) - 1.0).abs() < 1e-12, "unity at DC");
        let top = f64::min(20_000.0, 0.45 * fs);
        let err = (0..=400)
            .map(|i| {
                let hz = top * f64::from(i) / 400.0;
                (20.0 * (f.magnitude(hz / fs) / deemphasis_ideal(hz)).log10()).abs()
            })
            .fold(0.0, f64::max);
        assert!(err <= worst_db + 5e-4, "{sel:?}: {err} dB");
        assert!(err > worst_db - 5e-3, "{sel:?}: {err} dB, fit changed");
    }
    // Impulse response of the high-pass: DC gain zero, unity at Nyquist.
    let hp = high_pass();
    assert!(hp.magnitude(0.0) < 1e-12);
    assert!((hp.magnitude(0.5) - 1.0).abs() < 1e-3);
    let corner = hp.magnitude(HPF_CORNER);
    assert!(
        (corner - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01,
        "{corner}"
    );
    let mut hp = high_pass();
    let tail: f64 = (0..200_000).map(|_| hp.process(1.0)).last().unwrap();
    assert!(tail.abs() < 1e-6, "step response settles to zero: {tail}");
}

#[test]
fn remez_errors() {
    let band = |lo, hi, gain| Band {
        lo,
        hi,
        gain,
        weight: 1.0,
    };
    assert_eq!(remez(1, &[band(0.0, 0.5, 1.0)]), Err(RemezError::BadLength));
    assert_eq!(remez(2, &[band(0.0, 0.5, 1.0)]), Err(RemezError::BadLength));
    // A degenerate band gives far too few grid points for 101 taps.
    assert_eq!(
        remez(101, &[band(0.1, 0.1, 1.0)]),
        Err(RemezError::LostAlternation)
    );
    assert_eq!(
        RemezError::BadLength.to_string(),
        "filter length must be odd and at least 3"
    );
    assert_eq!(
        RemezError::LostAlternation.to_string(),
        "Remez exchange lost alternation"
    );
    let e: Box<dyn std::error::Error> = Box::new(RemezError::BadLength);
    assert!(e.source().is_none());
}

#[test]
fn remez_three_tap_and_highpass_designs() {
    let h = remez(
        3,
        &[Band {
            lo: 0.0,
            hi: 0.5,
            gain: 1.0,
            weight: 1.0,
        }],
    )
    .expect("all-pass");
    assert!((amplitude(&h, 0.0) - 1.0).abs() < 1e-9);
    assert!((amplitude(&h, 0.37) - 1.0).abs() < 1e-9);
    let hp = remez(
        41,
        &[
            Band {
                lo: 0.0,
                hi: 0.15,
                gain: 0.0,
                weight: 10.0,
            },
            Band {
                lo: 0.25,
                hi: 0.5,
                gain: 1.0,
                weight: 1.0,
            },
        ],
    )
    .expect("high-pass");
    assert!(amplitude(&hp, 0.05).abs() < 1e-3);
    assert!((amplitude(&hp, 0.4) - 1.0).abs() < 1e-2);
    // Weighted equiripple: stop-band ripple is about a tenth of the pass-band ripple.
    let stop = (0..=150)
        .map(|i| amplitude(&hp, 0.15 * f64::from(i) / 150.0).abs())
        .fold(0.0, f64::max);
    let pass = (0..=250)
        .map(|i| (amplitude(&hp, 0.25 + 0.25 * f64::from(i) / 250.0) - 1.0).abs())
        .fold(0.0, f64::max);
    assert!((pass / stop - 10.0).abs() < 1.0, "{pass} / {stop}");
}

#[test]
fn interpolator_and_decimator_lengths_and_dc_gain() {
    for os in [
        Oversampling::X2,
        Oversampling::X4,
        Oversampling::X8,
        Oversampling::X16,
    ] {
        let l = os.factor();
        let mut i = Interpolator::new(os);
        assert_eq!(i.factor(), l);
        let mut out = vec![0.0; l];
        // DC passes with unity gain once the history is full.
        for _ in 0..200 {
            i.push(0.5, &mut out);
        }
        assert!(out.iter().all(|y| (y - 0.5).abs() < 1e-3), "{os:?} {out:?}");
        let mut d = Decimator::new(os);
        let outs: Vec<f64> = (0..200 * l).filter_map(|_| d.push(-0.25)).collect();
        assert_eq!(outs.len(), 200, "one output per L inputs");
        assert!((outs[199] + 0.25).abs() < 1e-3);
        assert!(FilterKind::Dac.group_delay(os) > 0.0);
        assert_eq!(
            FilterKind::Adc.coefficients(os).len(),
            FilterKind::Adc.taps(os)
        );
    }
    // A custom prototype: zero-order hold by 3.
    let mut zoh = Interpolator::from_taps(&[1.0 / 3.0; 3], 3);
    let mut out = [0.0; 3];
    zoh.push(2.0, &mut out);
    assert_eq!(out, [2.0, 2.0, 2.0]);
    zoh.push(-1.0, &mut out);
    assert_eq!(out, [-1.0, -1.0, -1.0]);
}
