//! Frame-level and bookkeeping operations (`quiet_steps`/`skip_steps`, packed-AUX
//! phase, `skip_frame`, TDM word helpers, DAC tap, converter hand-over, reset) against
//! the step-level model they stand in for.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp
)]

use ad1836::{
    Ad1836, AnalogIn, AnalogParams, Config, ControlWord, Oversampling, Pins, Reg, Registers,
};

/// `[1L, 1R, 2L, 2R]`, 24-bit.
const ADC: [i32; 4] = [0x12_3456, -0x23_4567, 0x7F_FFFF, -0x80_0000];

fn codec(init_mclks: u32) -> Ad1836 {
    Ad1836::new(Config {
        init_mclks,
        oversampling: Oversampling::X2,
        analog: AnalogParams::ideal(),
        ..Config::default()
    })
}

fn write(c: &mut Ad1836, reg: Reg, v: u16) {
    c.spi_transfer(ControlWord::write(reg, v).encode());
}

fn trace(c: &mut Ad1836, edges: usize) -> Vec<Pins> {
    (0..edges)
        .map(|_| {
            c.step();
            c.pins
        })
        .collect()
}

#[test]
fn default_config_values() {
    let c = Config::default();
    assert_eq!(c.oversampling, Oversampling::X8);
    assert_eq!(c.seed, 0x1836);
    assert!((c.mclk_hz - 12_288_000.0).abs() < f64::EPSILON);
    assert_eq!(c.init_mclks, 4500);
    assert!(!c.control_readback);
    assert!(!c.spi_anomaly);
    assert!((c.ramp_lsb_per_sample - 1.0).abs() < f64::EPSILON);
    assert_eq!(
        *codec(7).config(),
        Config {
            init_mclks: 7,
            oversampling: Oversampling::X2,
            analog: AnalogParams::ideal(),
            ..Config::default()
        }
    );
    let p = Pins::default();
    assert!(p.pd_rst, "PD/RST idles released");
    assert!(!p.abclk && !p.alrclk && !p.aux_clk_drive);
}

#[test]
fn quiet_steps_counts_the_initialisation() {
    let mut c = codec(100);
    assert_eq!(c.quiet_steps(), Some(200));
    c.step();
    assert_eq!(c.quiet_steps(), Some(199));
    c.skip_steps(0);
    assert_eq!(c.quiet_steps(), Some(199));
    c.skip_steps(199);
    assert_eq!(c.quiet_steps(), Some(0));

    // PD/RST low: the next step may still change pins (it resets), then the part is
    // held and no count applies.
    c.pins.pd_rst = false;
    assert_eq!(c.quiet_steps(), Some(0));
    c.step();
    assert_eq!(c.quiet_steps(), None);
    c.skip_steps(5); // held in reset: nothing moves
    assert_eq!(c.quiet_steps(), None);
    // Released: a whole initialisation again.
    c.pins.pd_rst = true;
    assert_eq!(c.quiet_steps(), Some(200));
    c.skip_steps(50);
    assert_eq!(c.quiet_steps(), Some(150));
}

#[test]
fn skip_steps_with_reset_pin_low_resets_the_part() {
    let mut c = codec(10);
    write(&mut c, Reg::AdcCtrl2, 0x380);
    c.pins.pd_rst = false;
    c.skip_steps(1);
    assert_eq!(c.quiet_steps(), None);
    assert_eq!(
        c.register(Reg::AdcCtrl2),
        0,
        "registers back at reset values"
    );
}

#[test]
fn skipping_the_initialisation_matches_stepping_through_it() {
    let mut a = codec(300);
    let mut b = codec(300);
    for c in [&mut a, &mut b] {
        write(c, Reg::AdcCtrl2, 0x380);
        c.force_adc_words(Some(ADC));
    }
    for _ in 0..600 {
        a.step();
    }
    let n = b.quiet_steps().unwrap();
    assert_eq!(n, 600);
    b.skip_steps(n);
    assert_eq!(trace(&mut a, 1500), trace(&mut b, 1500));
    assert_eq!(a.adc_words(), b.adc_words());
}

#[test]
fn packed_aux_phase_follows_the_running_frame() {
    let mut c = codec(4);
    assert_eq!(c.packed_aux_phase(), None, "I²S mode, still initialising");
    write(&mut c, Reg::AdcCtrl2, 0x380);
    assert_eq!(c.packed_aux_phase(), None, "still initialising");
    c.tick_mclk(4);
    assert_eq!(c.packed_aux_phase(), Some(0));
    assert!(c.at_frame_start());
    c.step();
    assert_eq!(c.packed_aux_phase(), Some(1));
    assert!(!c.at_frame_start());
    for p in 2..=511 {
        c.step();
        assert_eq!(c.packed_aux_phase(), Some(p));
    }
    c.step();
    assert_eq!(c.packed_aux_phase(), Some(0));
    assert!(c.at_frame_start());

    // Not at 512·fs MCLK (two edges per tick), nor in another serial mode.
    write(&mut c, Reg::AdcCtrl3, 0x40);
    assert_eq!(c.packed_aux_phase(), None);
    assert!(!c.at_frame_start());
    write(&mut c, Reg::AdcCtrl3, 0x00);
    write(&mut c, Reg::AdcCtrl2, 0x000);
    assert_eq!(c.packed_aux_phase(), None);
    // Held in reset.
    write(&mut c, Reg::AdcCtrl2, 0x380);
    c.pins.pd_rst = false;
    c.step();
    assert_eq!(c.packed_aux_phase(), None);
}

#[test]
fn clock_mode_512_takes_two_edges_per_bit_tick() {
    let mut a = codec(0);
    write(&mut a, Reg::AdcCtrl2, 0x380);
    let fast = trace(&mut a, 1024);
    let mut b = codec(0);
    write(&mut b, Reg::AdcCtrl2, 0x380);
    write(&mut b, Reg::AdcCtrl3, 0x40);
    let slow = trace(&mut b, 2048);
    // Each internal tick lasts two edges; the pins are set on the first.
    for (i, p) in fast.iter().enumerate() {
        assert_eq!(slow[2 * i], *p, "tick {i}");
        assert_eq!(slow[2 * i + 1], *p, "tick {i}");
    }
}

/// Steps one whole frame from phase 0 with the DSP sending `slots` (24-bit words)
/// on DSDATA1, and returns the 32-bit slot words captured on ASDATA1.
fn run_frame(c: &mut Ad1836, slots: [u32; 8]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for p in 0..512usize {
        let b = p / 2;
        let (slot, k) = (b / 32, b % 32);
        c.pins.dsdata[0] = k < 24 && (slots[slot] >> (23 - k)) & 1 != 0;
        c.step();
        if p % 2 == 1 {
            out[slot] = (out[slot] << 1) | u32::from(c.pins.asdata[0]);
        }
    }
    out
}

#[test]
fn tdm_helpers_match_the_bit_level_port() {
    for (width_bits, width) in [(0u16, 24u32), (0x10, 20), (0x20, 16)] {
        let mut c = codec(0);
        write(&mut c, Reg::AdcCtrl2, 0x380 | width_bits);
        write(&mut c, Reg::DacCtrl1, width_bits >> 1); // DAC width bits 4:3
        c.force_adc_words(Some(ADC));
        let slots = [
            0x10_0001, 0x20_0002, 0x30_0003, 0x40_0004, 0x8F_0005, 0xA0_0006, 0xC0_0007, 0xFF_FFFF,
        ];
        let sent = run_frame(&mut c, slots);
        let received = c.tdm_words();
        let sent2 = run_frame(&mut c, [0; 8]);
        // ASDATA1 carries the ADC words truncated to the width, MSB first.
        let want = c.tdm_out_words(ADC);
        for f in [sent, sent2] {
            assert_eq!(f.map(|s| s >> 8), want, "width {width}");
        }
        let mask = (0x00FF_FFFFu32 << (24 - width)) & 0x00FF_FFFF;
        assert_eq!(want[0], ADC[0].cast_unsigned() & mask);
        assert_eq!(want[4], ADC[1].cast_unsigned() & 0x00FF_FFFF & mask);
        assert_eq!(
            [want[2], want[3], want[6], want[7]],
            [0; 4],
            "no aux ADC yet"
        );
        // DSDATA1 slots as received equal tdm_in_word of the 32 bits sent.
        assert_eq!(
            received,
            slots.map(|s| c.tdm_in_word(s << 8)),
            "width {width}"
        );
        assert_eq!(received[7], mask);
    }
}

#[test]
fn skip_frame_matches_stepping_a_frame() {
    let mut a = codec(0);
    let mut b = codec(0);
    for c in [&mut a, &mut b] {
        write(c, Reg::AdcCtrl2, 0x380);
        c.force_adc_words(Some(ADC));
    }
    let slots = [
        0x11_1111, 0x22_2222, 0x33_3333, 0x44_4444, 0x85_5555, 0x96_6666, 0xA7_7777, 0xB8_8888,
    ];
    // Frame 1 receives the slots; frame 2's start hands them to the DAC path.
    run_frame(&mut a, slots);
    let prev = a.tdm_words();
    run_frame(&mut a, [0; 8]);
    run_frame(&mut b, slots);
    assert!(b.at_frame_start());
    let words = b.skip_frame(prev, ADC);
    assert_eq!(words, a.dac_words());
    assert_eq!(b.dac_words(), a.dac_words());
    assert_eq!(b.aux_dac_words(), a.aux_dac_words());
    assert_eq!(b.aux_dac_words(), [0x44_4444, 0xB8_8888 - 0x100_0000]);
    assert_eq!(b.adc_words(), a.adc_words());
    assert_eq!(b.tdm_words(), prev);
    assert!(!b.pins.abclk && b.pins.alrclk, "pins as after phase 511");
    assert_eq!(
        words,
        [
            0x11_1111,
            0x85_5555 - 0x100_0000,
            0x22_2222,
            0x96_6666 - 0x100_0000,
            0x33_3333,
            0xA7_7777 - 0x100_0000
        ]
    );
}

#[test]
fn dac_tap_records_frames_until_stopped() {
    let mut c = codec(0);
    assert!(c.take_dac_tap().is_empty(), "off by default");
    c.set_dac_tap(true);
    let f = |k: i32| [k, -k, 2 * k, 0, 1, -1];
    c.dac_frame(f(1));
    c.dac_frame(f(2));
    assert_eq!(c.take_dac_tap(), vec![f(1), f(2)]);
    assert!(c.take_dac_tap().is_empty(), "taken");
    c.dac_frame(f(3));
    // Survives a reset.
    c.pins.pd_rst = false;
    c.step();
    c.dac_frame(f(4));
    assert_eq!(c.take_dac_tap(), vec![f(3), f(4)]);
    assert_eq!(c.dac_words(), f(4));
    c.set_dac_tap(false);
    c.dac_frame(f(5));
    assert_eq!(c.take_dac_tap(), [] as [[i32; 6]; 0]);
}

#[test]
fn dac_frame_produces_oversampled_output_per_frame() {
    for (os, l) in [
        (Oversampling::X2, 2),
        (Oversampling::X4, 4),
        (Oversampling::X8, 8),
        (Oversampling::X16, 16),
    ] {
        assert_eq!(os.factor(), l);
        let mut c = Ad1836::new(Config {
            oversampling: os,
            analog: AnalogParams::ideal(),
            ..Config::default()
        });
        for _ in 0..3 {
            c.dac_frame([0; 6]);
        }
        let v: Vec<[f64; 6]> = c.dac_out().collect();
        assert_eq!(v.len(), 3 * l);
        assert!(v.iter().flatten().all(|&x| x == 0.0), "ideal: silent");
        assert_eq!(c.dac_out().count(), 0, "drained");
    }
}

#[test]
fn adc_frame_consumes_one_frame_of_input() {
    let mut c = codec(0);
    c.adc_in(std::iter::repeat_n(AnalogIn::default(), 5));
    assert_eq!(c.adc_backlog(), 5);
    assert_eq!(c.adc_frame(), [0; 4]);
    assert_eq!(c.adc_backlog(), 3);
    c.adc_frame();
    c.adc_frame(); // one sample left: missing ones read as 0 V
    assert_eq!(c.adc_backlog(), 0);
    c.force_adc_words(Some(ADC));
    assert_eq!(c.adc_frame(), ADC);
    c.force_adc_words(None);
    assert_eq!(c.adc_frame(), [0; 4]);
}

#[test]
fn adopt_converters_takes_queues_and_keeps_own_peaks() {
    let mk = || {
        Ad1836::new(Config {
            oversampling: Oversampling::X2,
            analog: AnalogParams::ideal(),
            ..Config::default()
        })
    };
    let (mut dac, mut adc, mut me) = (mk(), mk(), mk());
    for c in [&mut dac, &mut me] {
        write(c, Reg::Dac1LVol, 1023);
    }
    dac.set_dac_tap(true);
    for _ in 0..1100 {
        dac.dac_frame([0x40_0000, 0, 0, 0, 0, 0]);
    }
    let gain = dac.dac_gain(0);
    assert!((gain - 1.0).abs() < 1e-12, "ramped up: {gain}");
    assert!(me.dac_gain(0).abs() < f64::EPSILON);
    adc.adc_in(std::iter::repeat_n(AnalogIn::default(), 7));
    me.merge_peaks([0.5, 0.0, 0.0, 0.25]);
    me.adopt_converters(&dac, &adc);
    assert!((me.dac_gain(0) - gain).abs() < f64::EPSILON);
    assert_eq!(me.adc_backlog(), 7);
    assert_eq!(me.dac_out().count(), 2 * 1100);
    assert_eq!(me.take_dac_tap().len(), 1100);
    let peaks = me.take_peaks();
    assert!((peaks[0] - 0.5).abs() < f64::EPSILON && (peaks[3] - 0.25).abs() < f64::EPSILON);
    assert_eq!(me.take_peaks(), [0.0; 4], "cleared");
}

#[test]
fn peak_registers_reflect_merged_magnitudes() {
    let mut c = codec(0);
    assert_eq!(
        c.register(Reg::Adc1LPeak),
        60 << 4,
        "cleared detector: −60 dB"
    );
    c.merge_peaks([1.0, 0.5, 0.09, 1e-9]);
    assert_eq!(c.register(Reg::Adc1LPeak), 0);
    assert_eq!(c.register(Reg::Adc1RPeak), 6 << 4);
    assert_eq!(c.register(Reg::Adc2LPeak), 20 << 4);
    assert_eq!(c.register(Reg::Adc2RPeak), 60 << 4);
    // Merging keeps the larger magnitude.
    c.merge_peaks([0.0, 0.9, 0.0, 0.0]);
    assert_eq!(c.register(Reg::Adc1RPeak), 0);
    // A model read does not clear; an SPI read does.
    assert_eq!(c.register(Reg::Adc1LPeak), 0);
    assert_eq!(
        c.spi_transfer(ControlWord::read(Reg::Adc1LPeak).encode()),
        0
    );
    assert_eq!(c.register(Reg::Adc1LPeak), 60 << 4);
}

#[test]
fn writes_to_peak_and_reserved_registers_are_ignored() {
    let mut c = codec(0);
    c.write_register(Reg::Reserved, 0x3FF);
    c.write_register(Reg::Adc1LPeak, 0x3FF);
    assert_eq!(c.register(Reg::Reserved), 0);
    assert_eq!(c.register(Reg::Adc1LPeak), 60 << 4);
    // Values are masked to ten bits.
    c.write_register(Reg::Dac1LVol, 0xFFFF);
    assert_eq!(c.register(Reg::Dac1LVol), 0x3FF);
}

#[test]
fn set_registers_replaces_the_whole_file() {
    let mut src = codec(0);
    write(&mut src, Reg::AdcCtrl2, 0x380);
    write(&mut src, Reg::Dac3RVol, 0x155);
    let mut dst = codec(0);
    dst.set_registers(src.registers());
    assert_eq!(dst.registers(), src.registers());
    assert_eq!(dst.register(Reg::Dac3RVol), 0x155);
    dst.set_registers(&Registers::new());
    assert_eq!(*dst.registers(), Registers::new());
}

#[test]
fn reset_keeps_queues_forced_words_and_control_levels() {
    let mut c = codec(0);
    write(&mut c, Reg::AdcCtrl2, 0x380);
    c.adc_in(std::iter::repeat_n(AnalogIn::default(), 3));
    c.dac_frame([1; 6]);
    c.force_adc_words(Some(ADC));
    c.set_control(true, true, true);
    c.pins.pd_rst = false;
    c.step();
    assert_eq!(c.register(Reg::AdcCtrl2), 0);
    assert_eq!(c.adc_backlog(), 3);
    assert_eq!(c.dac_out().count(), 2);
    let pins = c.control_pins();
    assert!(pins.clatch && pins.cclk && pins.cdata && !pins.cout_en);
    c.pins.pd_rst = true;
    c.step();
    assert_eq!(c.adc_frame(), ADC, "forced words survive the reset");
}
