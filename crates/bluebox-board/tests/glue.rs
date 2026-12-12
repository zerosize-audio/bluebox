//! Unit tests of the glue models: timebase, nets, decoder/inverter timing on a PIC-only
//! board, flash command sequences, DAC8531 frames, S/H droop and charge injection.

#![allow(clippy::many_single_char_names)]

use bluebox_board::cv::{CvBank, CvLoad, CvParams, Mux, MuxAction, Segment};
use bluebox_board::dac8531::{Dac8531, DacFrame, PowerMode};
use bluebox_board::flash::{Flash, FlashFamily, FlashOpKind, FlashParams, SectorMap};
use bluebox_board::net::Net;
use bluebox_board::panel::{Button, Mm5450, PanelInputs};
use bluebox_board::time::{ClockDomain, TICK_HZ, Time};

const fn frame(word: u32) -> [bool; 24] {
    let mut bits = [false; 24];
    let mut i = 0;
    while i < 24 {
        bits[i] = (word >> (23 - i)) & 1 != 0;
        i += 1;
    }
    bits
}

fn clock_dac(dac: &mut Dac8531, bits: &[bool]) -> Option<DacFrame> {
    let mut out = None;
    for &b in bits {
        dac.set_sclk(true, b);
        if let Some(f) = dac.set_sclk(false, b) {
            out = Some(f);
        }
    }
    out
}

#[test]
fn timebase_is_exact_for_every_board_clock() {
    for (hz, ticks) in [
        (10_000_000, 768),
        (40_000_000, 192),
        (160_000_000, 48),
        (12_288_000, 625),
        (31_250, 245_760),
    ] {
        let c = ClockDomain::from_hz(hz, 0.0);
        assert_eq!(c.time_of(1).ticks(), ticks, "{hz} Hz");
        assert_eq!(c.time_of(hz).ticks(), TICK_HZ, "one second of {hz} Hz");
    }
}

#[test]
fn net_delays_reorder_overtaking_edges() {
    // An inverter output (2.5 ns) and a slower path (5.7 ns) driving the same consumer
    // timeline: changes come out in time order.
    let mut n = Net::new(true);
    n.drive(Time::from_ns(105.7), false);
    n.drive(Time::from_ns(102.5), true);
    assert_eq!(n.next_change(), Some(Time::from_ns(102.5)));
    assert!(n.peek(Time::from_ns(104.0)));
    assert!(!n.peek(Time::from_ns(106.0)));
}

#[test]
fn dac8531_frames_and_abort() {
    let mut dac = Dac8531::default();
    assert_eq!(dac.code, 0, "power-on code");
    dac.set_sync(false);
    let f = clock_dac(&mut dac, &frame(0x00_ABCD)).expect("24th falling edge loads");
    assert_eq!((f.code, f.mode), (0xABCD, PowerMode::Normal));
    dac.set_sync(true);

    // Power-down bits.
    dac.set_sync(false);
    let f = clock_dac(&mut dac, &frame(0x03_0000)).expect("frame");
    assert_eq!(f.mode, PowerMode::HighZ);
    dac.set_sync(true);

    // SYNC rising after 16 bits aborts: the register keeps its value.
    dac.set_sync(false);
    assert!(clock_dac(&mut dac, &frame(0x00_1234)[..16]).is_none());
    dac.set_sync(true);
    assert_eq!((dac.code, dac.aborted), (0, 1));

    // Clocks while SYNC is high are ignored.
    assert!(clock_dac(&mut dac, &frame(0x00_5555)).is_none());
}

#[test]
fn dac_settling_matches_data_sheet() {
    // 0200h → FD00h settles to ±0.003 % of full scale in about 8 µs (typ).
    let p = CvParams::default();
    let mut bank = CvBank::new(p);
    let t0 = Time::from_us(10.0);
    bank.dac_write(
        Time::ZERO,
        DacFrame {
            code: 0x0200,
            mode: PowerMode::Normal,
            raw: 0x200,
        },
    );
    let knee = bank
        .dac_write(
            t0,
            DacFrame {
                code: 0xFD00,
                mode: PowerMode::Normal,
                raw: 0xFD00,
            },
        )
        .expect("a large step slews");
    bank.dac_knee(knee.0, knee.1);
    let target = p.vref * f64::from(0xFD00u32) / 65_536.0;
    let tol = 0.000_03 * p.vref;
    let settle = (0..200)
        .map(|i| t0 + Time::from_ns(f64::from(i) * 100.0))
        .find(|&t| (bank.dac_at(t) - target).abs() < tol)
        .expect("settles");
    let us = (settle - t0).as_us();
    assert!((7.0..10.0).contains(&us), "settled after {us} µs");
}

#[test]
fn mux_break_before_make() {
    let p = CvParams::default();
    let mut m = Mux::default();
    let t = Time::from_us(1.0);
    let a = m.inputs(t, false, 3, &p);
    assert_eq!(a.len(), 1);
    let (tc, act, g) = a[0];
    assert_eq!((tc, act), (t + p.t_on, MuxAction::Close(3)));
    assert!(m.apply(act, g));
    // Address change: old opens after t_off, new closes after the gap.
    let t2 = Time::from_us(2.0);
    let b = m.inputs(t2, false, 5, &p);
    assert_eq!(b[0].0, t2 + p.t_off);
    assert_eq!(b[0].1, MuxAction::Open(3));
    assert_eq!(b[1].0, t2 + p.t_off + p.bbm_gap);
    assert_eq!(b[1].1, MuxAction::Close(5));
    assert!(m.apply(b[0].1, b[0].2));
    assert!(m.apply(b[1].1, b[1].2));
    assert_eq!(m.closed(), Some(5));
    // A glitch shorter than the switching time is filtered: the stale close is dropped.
    let c = m.inputs(Time::from_us(3.0), true, 5, &p);
    let d = m.inputs(Time::from_us(3.001), false, 5, &p);
    assert!(m.apply(c[0].1, c[0].2) || d.is_empty());
}

#[test]
fn hold_capacitor_charges_droops_and_takes_charge_injection() {
    let p = CvParams {
        charge_injection: 2e-12,
        ..CvParams::default()
    };
    let mut bank = CvBank::new(p);
    // VDAC = +2.5 V (code 0xC000).
    let (tk, g) = bank
        .dac_write(
            Time::ZERO,
            DacFrame {
                code: 0xC000,
                mode: PowerMode::Normal,
                raw: 0xC000,
            },
        )
        .expect("slews");
    let t_end_slew = Time::from_us(20.0);
    bank.set_load(
        Time::ZERO,
        0,
        2,
        CvLoad {
            r_ohms: 1e6,
            v_th: 0.0,
        },
    );
    bank.dac_knee(tk, g);
    bank.connect(t_end_slew, 0, 2);
    // τ = (Ron ∥ 1 MΩ)·10 nF ≈ 0.45 µs: settled within 10 µs to the divider value.
    let t_open = t_end_slew + Time::from_us(10.0);
    let r = p.ron_ohms;
    let expect = 2.5 * 1e6 / (1e6 + r);
    let v = bank.voltage_at(0, 2, t_open);
    assert!((v - expect).abs() < 1e-3, "charged to {v}");
    bank.disconnect(t_open, 0, 2);
    let after = bank.voltage_at(0, 2, t_open);
    assert!(
        (v - after - 2e-12 / p.hold_cap).abs() < 1e-6,
        "charge injection ΔV = Q/C"
    );
    // Droop through 1 MΩ: τ = 10 ms.
    let later = bank.voltage_at(0, 2, t_open + Time::from_ms(1.0));
    let want = after * (-0.1f64).exp();
    assert!((later - want).abs() < 1e-6, "droop {later} vs {want}");
    let s = bank.samples().last().expect("sample recorded");
    assert_eq!((s.side, s.ch, s.code), (0, 2, 0xC000));
}

#[test]
fn segment_rebase_is_consistent() {
    let s = Segment {
        t0: Time::from_us(1.0),
        a: 1.0,
        b: 1e3,
        terms: [(2.0, 1e-6), (-0.5, 3e-6)],
    };
    let r = s.rebased(Time::from_us(4.0));
    for us in [4.0, 5.0, 9.0] {
        let t = Time::from_us(us);
        assert!((s.at(t) - r.at(t)).abs() < 1e-12);
    }
}

#[test]
fn page_write_flash_programs_a_page() {
    let p = FlashParams::default();
    let mut f = Flash::with_image(&[1, 2, 3], p);
    let mut t = Time::from_us(1.0);
    let mut w = |f: &mut Flash, a: u32, d: u8| {
        f.write(a, d, t);
        t += Time::from_ns(200.0);
    };
    w(&mut f, 0x15555, 0xAA);
    w(&mut f, 0x12AAA, 0x55);
    w(&mut f, 0x15555, 0xA0);
    for (a, d) in (0x18000..).zip(0x10..0x14u8) {
        w(&mut f, a, d);
    }
    assert!(f.busy(t), "still loading");
    // The load ends 150 µs after the last byte; the write takes 10 ms.
    let FlashFamily::PageWrite {
        byte_load_window,
        page_write,
        ..
    } = p.family
    else {
        unreachable!()
    };
    let start = t + byte_load_window + Time::from_us(1.0);
    let status = f.read(0x18003, start);
    assert_eq!(
        status & 0x80,
        0x80 & !0x13 & 0x80,
        "DQ7 = complement of bit 7"
    );
    let toggled = f.read(0x18003, start) ^ status;
    assert_eq!(toggled & 0x40, 0x40, "DQ6 toggles");
    let done = start + page_write;
    assert_eq!(f.read(0x18002, done), 0x12);
    assert_eq!(f.read(0x18004, done), 0xFF, "unloaded bytes erased");
    assert_eq!(f.read(0x00002, done), 3, "other pages untouched");
    assert!(f.data_protection());
    assert!(matches!(
        f.ops()[0].kind,
        FlashOpKind::PageWrite {
            start: 0x18000,
            loaded: 4
        }
    ));
    // With data protection on, a plain write is ignored.
    f.write(0x18000, 0x00, done + Time::from_us(1.0));
    assert_eq!(f.read(0x18000, done + Time::from_ms(20.0)), 0x10);
}

#[test]
fn byte_program_flash_commands() {
    let p = FlashParams {
        family: FlashFamily::ByteProgram,
        sectors: SectorMap::Uniform(0x1000),
        ..FlashParams::default()
    };
    let mut f = Flash::with_image(&[0xFF; 16], p);
    let t = Time::from_us(1.0);
    for (a, d) in [(0x555, 0xAA), (0x2AA, 0x55), (0x555, 0xA0), (0x0010, 0x3C)] {
        f.write(a, d, t);
    }
    assert!(f.busy(t));
    assert_eq!(f.read(0x10, t + p.byte_program), 0x3C);
    // Programming only clears bits.
    for (a, d) in [(0x555, 0xAA), (0x2AA, 0x55), (0x555, 0xA0), (0x0010, 0xC3)] {
        f.write(a, d, t + Time::from_ms(1.0));
    }
    assert_eq!(f.read(0x10, t + Time::from_ms(2.0)), 0x00);
    // Sector erase.
    let te = t + Time::from_ms(3.0);
    for (a, d) in [
        (0x555, 0xAA),
        (0x2AA, 0x55),
        (0x555, 0x80),
        (0x555, 0xAA),
        (0x2AA, 0x55),
        (0x0000, 0x30),
    ] {
        f.write(a, d, te);
    }
    assert_eq!(f.read(0x10, te) & 0x08, 0x08, "DQ3 while erasing");
    assert_eq!(f.read(0x10, te + p.sector_erase), 0xFF);
    // Autoselect.
    for (a, d) in [(0x555, 0xAA), (0x2AA, 0x55), (0x555, 0x90)] {
        f.write(a, d, te + Time::from_ms(30.0));
    }
    assert_eq!(f.read(0, te + Time::from_ms(30.0)), p.id[0]);
    f.write(0, 0xF0, te + Time::from_ms(31.0));
    assert_eq!(f.read(0x10, te + Time::from_ms(31.0)), 0xFF);
}

#[test]
fn mm5450_ignores_clocks_without_data_enable() {
    let mut m = Mm5450::default();
    for _ in 0..40 {
        m.clock(false, true, true);
        assert!(!m.clock(true, true, true));
    }
    assert_eq!(m.frames, 0);
}

#[test]
fn switch_matrix_and_encoders() {
    let mut p = PanelInputs::default();
    p.button(Time::from_ms(1.0), Button::Row(6), true);
    p.button(Time::from_ms(1.0), Button::StartStop, true);
    p.button(Time::from_ms(1.0), Button::Shift, true);
    p.advance(Time::from_ms(2.0));
    // Row 6 is row input 1 on column RD5; Start/Stop is row input 2 on column RD6.
    assert_eq!(p.rows(0b010), 0x0F & !0b0010);
    assert_eq!(p.rows(0b100), 0x0F & !0b0100);
    assert_eq!(p.rows(0b001), 0x0F);
    assert!(!p.shift_pin());
    // One detent clockwise: four quadrature steps back to rest.
    p.turn(Time::from_ms(3.0), 2, 1, Time::from_us(500.0));
    p.advance(Time::from_ms(3.0) + Time::from_us(600.0));
    assert_eq!(p.encoder_pins(2), (false, true));
    p.advance(Time::from_ms(10.0));
    assert_eq!(p.encoder_pins(2), (true, true));
    assert_eq!(p.buffer_byte(0), 0xFF);
}

mod pic_board_helpers {
    use bluebox_board::codec_side::CodecSide;
    use bluebox_board::dsp_side::{DspRunner, DspSide};
    use bluebox_board::flash::{FLASH_SIZE, Flash};
    use bluebox_board::net::Net;
    use bluebox_board::params::BoardParams;
    use bluebox_board::pic_side::PicSide;
    use bluebox_board::time::Time;

    /// A PIC-side board with an erased flash and no codec.
    pub fn board() -> PicSide {
        let p = BoardParams::default();
        let side = DspSide {
            flash: Flash::from_contents(vec![0xFF; FLASH_SIZE], p.flash),
            codec: CodecSide::placeholder(),
            now: Time::ZERO,
            sck: Net::new(true),
            mosi: Net::new(true),
            ss: Net::new(true),
            boot_reads: 0,
        };
        PicSide::new(DspRunner::new(side, &p), Time::ZERO, &p)
    }
}

mod pic_board {
    use bluebox_board::codec_side::CodecSide;
    use bluebox_board::dsp_side::{DspRunner, DspSide};
    use bluebox_board::flash::{FLASH_SIZE, Flash};
    use bluebox_board::net::Net;
    use bluebox_board::params::BoardParams;
    use bluebox_board::pic_side::PicSide;
    use bluebox_board::time::Time;
    use pic18::{Board, PinEvent, Port};

    fn board() -> (PicSide, BoardParams) {
        let p = BoardParams::default();
        let side = DspSide {
            flash: Flash::from_contents(vec![0xFF; FLASH_SIZE], p.flash),
            codec: CodecSide::placeholder(),
            now: Time::ZERO,
            sck: Net::new(true),
            mosi: Net::new(true),
            ss: Net::new(true),
            boot_reads: 0,
        };
        let dsp = DspRunner::new(side, &p);
        (PicSide::new(dsp, Time::ZERO, &p), p)
    }

    fn pins(b: &mut PicSide, t: u64, port: Port, level: u8) {
        b.pin_event(&PinEvent {
            t,
            port,
            level,
            output_enable: 0xFF,
            changed: 0xFF,
        });
    }

    #[test]
    fn spi_clock_reaches_the_dsp_inverted_after_the_inverter_delay() {
        let (mut b, p) = board();
        pins(&mut b, 100, Port::C, 0x00); // SCK low
        pins(&mut b, 104, Port::C, 0x08); // SCK high at Fosc 104 = 2.6 µs
        let t = b.time_of(104);
        let side = b.dsp.side_mut();
        assert!(
            side.sck.peek(t + p.gates.lvc04 - Time(1)),
            "still high (inverted low→high)"
        );
        assert!(
            !side.sck.peek(t + p.gates.lvc04),
            "falls 2.5 ns after the PIC edge"
        );
    }

    #[test]
    fn decoder_selects_opmode_and_dac_sync() {
        let (mut b, p) = board();
        // RA5 low enables the decoder; address 7 selects OPMODE (active low).
        pins(&mut b, 10, Port::C, 0x07);
        pins(&mut b, 20, Port::A, 0x00);
        let t = b.time_of(20);
        b.drain(t + p.gates.ahc138);
        assert!(
            !b.dsp.opmode.peek(t + p.gates.ahc138),
            "Y7 low after 5.7 ns"
        );
        // Address 6: OPMODE released, DAC SYNC low; a 24-bit frame loads the DAC.
        pins(&mut b, 30, Port::C, 0x06);
        let mut f = 40;
        for i in (0..24).rev() {
            let d = if (0x00_8000u32 >> i) & 1 != 0 {
                0x20
            } else {
                0
            };
            pins(&mut b, f, Port::C, 0x06 | 0x08 | d);
            pins(&mut b, f + 2, Port::C, 0x06 | d);
            f += 4;
        }
        assert!(b.dsp.opmode.peek(b.time_of(f)));
        assert_eq!(b.dac.frames, 1);
        assert_eq!(b.dac.code, 0x8000);
    }
}

mod midi_input {
    use super::pic_board_helpers::board;
    use bluebox_board::midi::BIT;
    use bluebox_board::time::Time;
    use pic18::{Board, Port};

    /// Regression: a port C read (the SPI MISO path) between two MIDI edges used to
    /// consume the RX change queue, so the PIC's USART was never told about the
    /// edge and sampled a stale level (framing errors on long system-exclusive messages).
    #[test]
    fn reading_port_c_does_not_hide_the_next_rx_edge() {
        let mut b = board();
        let t0 = Time::from_us(10.0);
        b.midi_in.send(t0, &[0x00]);
        let first = b.next_input_change(0).expect("start bit edge");
        let opto = b.time_of(first) - t0;
        assert!(opto < Time::from_us(1.0), "opto delay {} ns", opto.as_ns());
        let start = first;
        // Start bit seen at `start`; the PIC then reads port C past the stop bit edge.
        let stop = t0 + opto + Time(BIT.0 * 9);
        let late = b.fosc_at_or_after(stop + Time(BIT.0 / 2));
        assert_eq!(
            b.read_port(Port::C, late) & 0x80,
            0x80,
            "idle after stop bit"
        );
        assert_eq!(
            b.next_input_change(start),
            Some(b.fosc_at_or_after(stop)),
            "the stop-bit edge is still reported"
        );
    }
}
