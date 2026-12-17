//! The [`Machine`] API on a board without the private firmware: an erased PIC (it runs
//! NOPs) and a blank DSP boot image. Construction, time, inputs, outputs, the voice
//! board hooks and the non-volatile state.

use bluebox_analog::vca_gate::VcaGate;
use bluebox_board::flash::FLASH_SIZE;
use bluebox_board::panel::Button;
use bluebox_board::{BoardError, BoardParams, Extensions, Machine, Time, VoiceLinkParams, files};
use pic18::FirmwareImage;

fn blank(p: BoardParams) -> Machine {
    Machine::new(&FirmwareImage::erased(), &[0x12, 0x34], p)
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "bluebox-board-machine-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn file_names() {
    assert_eq!(files::PIC_HEX, "main.hex");
    assert_eq!(files::DSP_SYX, "dsp.syx");
    assert_eq!(files::DSP_SYX_34, "dsp-3.4.syx");
    assert_eq!(files::PROGRAMS_SYX, "programs.syx");
}

#[test]
fn board_error_display_and_conversion() {
    let e: BoardError = std::io::Error::other("disk on fire").into();
    assert!(matches!(e, BoardError::Io(_)));
    assert_eq!(e.to_string(), "non-volatile state: disk on fire");
    let h = FirmwareImage::from_hex("not hex").expect_err("bad hex");
    assert!(BoardError::Hex(h).to_string().starts_with("PIC HEX: "));
    let s = bluebox_os::DspOs::parse(&[0xF0, 0xF7]).expect_err("bad syx");
    assert!(BoardError::Syx(s).to_string().starts_with("DSP SysEx: "));
    let dyn_err: &dyn std::error::Error = &e;
    assert!(dyn_err.source().is_none());
}

#[test]
fn a_new_board_starts_at_zero_with_its_image_in_flash() {
    let p = BoardParams::default();
    let b = blank(p.clone());
    assert_eq!(b.now(), Time::ZERO);
    assert_eq!(b.params(), &p);
    assert_eq!(&b.flash().contents()[..3], &[0x12, 0x34, 0xFF]);
    assert_eq!(b.midi_out(), []);
    assert_eq!(b.spi_log(), []);
    assert_eq!(b.timer_edges(), []);
    assert!(b.pic_pc_histogram().is_empty());
    let dbg = format!("{b:?}");
    assert!(dbg.starts_with("Machine {") && dbg.contains("now"));
}

#[test]
fn run_until_advances_in_quanta_and_never_backwards() {
    let p = BoardParams {
        quantum: Time::from_us(250.0),
        ..BoardParams::default()
    };
    let mut b = blank(p);
    b.run_until(Time::from_ms(1.0));
    assert_eq!(b.now(), Time::from_ms(1.0));
    // Asking for an earlier time does nothing.
    b.run_until(Time::from_us(10.0));
    assert_eq!(b.now(), Time::from_ms(1.0));
    b.run_for(Time::from_us(100.0));
    assert_eq!(b.now(), Time::from_us(1100.0));
    // The PIC starts after rail rise, oscillator start-up and PLL lock (3.1 ms).
    assert!(b.pic_pc_histogram().is_empty());
    b.run_until(Time::from_ms(6.0));
    assert!(b.pic().now() > 0, "the PIC runs");
    assert!(
        !b.pic_pc_histogram().is_empty(),
        "one PC sample per quantum"
    );
    let samples: u64 = b.pic_pc_histogram().values().sum();
    assert!(samples <= 24, "{samples} samples in 6 ms of 250 µs quanta");
}

#[test]
fn a_blank_board_lights_nothing_and_sends_nothing() {
    let mut b = blank(BoardParams::default());
    b.run_for(Time::from_ms(8.0));
    let panel = b.panel();
    assert_eq!(panel.driver_outputs, 0);
    assert_eq!(panel.display(), "   ");
    assert_eq!(b.midi_out(), []);
    assert_eq!(b.take_cv_events(), [] as [bluebox_board::CvEvent; 0]);
    assert!(b.take_audio().is_empty(), "the codec is held in reset");
    assert!(b.logic_events().windows(2).all(|w| w[0].t <= w[1].t));
    assert!(
        b.dsp_pc_histogram().is_empty(),
        "the DSP never leaves reset"
    );
}

#[test]
fn inputs_are_queued_from_now() {
    let mut b = blank(BoardParams::default());
    b.run_for(Time::from_ms(1.0));
    // MIDI: back to back after earlier data.
    let end = b.midi_send(&[0xF8]);
    assert_eq!(end, b.now() + Time(10 * bluebox_board::midi::BIT.ticks()));
    let end2 = b.midi_send(&[0xFE, 0xFE]);
    assert_eq!(end2, end + Time(20 * bluebox_board::midi::BIT.ticks()));
    assert_eq!(b.board().midi_in.bytes, 3);
    // Buttons in the past are applied now; turning an encoder schedules its steps.
    b.button_at(Time::ZERO, Button::Row(1), true);
    b.button(Button::Shift, true);
    b.turn(3, 2, Time::from_us(200.0));
    b.run_for(Time::from_ms(3.0));
    let inputs = &b.board().inputs;
    assert!(!inputs.shift_pin());
    assert_eq!(inputs.rows(0b001), 0x0E);
    assert_eq!(inputs.encoder_pins(3), (true, true), "two full detents");
}

#[test]
fn cv_pins_repeat_every_eight_channels() {
    for ch in 0..8u8 {
        assert_eq!(Machine::cv_pin(ch), Machine::cv_pin(ch + 8));
    }
    let pins: std::collections::HashSet<_> = (0..8).map(Machine::cv_pin).collect();
    assert!(pins.len() >= 7, "nearly every channel feeds its own pin");
}

#[test]
fn without_the_voice_board_its_hooks_do_nothing() {
    let mut b = blank(BoardParams::default());
    assert!(b.voices().is_none());
    assert!(b.voices_mut().is_none());
    b.set_vca_gate(VcaGate::XGate);
    assert!(b.codec().xgate.is_none(), "no voices: no x-gate tap");
    assert!(b.disconnect_voices().is_none());
}

#[test]
fn voice_board_connects_and_disconnects() {
    for ext in [
        Extensions::default(),
        Extensions {
            tzfm: false,
            math_osc: false,
        },
    ] {
        let mut b = blank(BoardParams {
            extensions: ext,
            ..BoardParams::default()
        });
        assert_eq!(b.codec().math_osc.is_some(), ext.math_osc);
        assert_eq!(b.codec().tz_tap.is_some(), ext.tzfm);
        b.run_for(Time::from_ms(1.0));
        b.connect_voices(VoiceLinkParams::default());
        assert!(b.codec().has_voices());
        assert!(b.voices().is_some());
        // The x-gate VCA installs the onset tap (on the math oscillators or its own
        // DSP hook); turning it off removes it again.
        b.set_vca_gate(VcaGate::XGate);
        let tap = b.codec().xgate.clone().expect("x-gate tap");
        assert!(tap.closed_code() > bluebox_board::xgate::ZERO_CODE);
        if let Some(m) = &b.codec().math_osc {
            assert!(m.lock().expect("math osc").xgate.is_some());
        }
        // Selecting it again keeps the same tap.
        b.set_vca_gate(VcaGate::XGate);
        assert!(std::sync::Arc::ptr_eq(
            &tap,
            b.codec().xgate.as_ref().expect("still there")
        ));
        b.run_for(Time::from_us(200.0));
        assert_eq!(tap.onsets(), 0, "the VCA word never opens");
        b.set_vca_gate(VcaGate::default());
        assert!(b.codec().xgate.is_none());
        let link = b.disconnect_voices();
        assert!(link.is_some());
        assert!(!b.codec().has_voices());
        assert!(b.codec().xgate.is_none());
    }
}

#[test]
fn save_nvram_without_a_directory_does_nothing() {
    let mut b = blank(BoardParams::default());
    b.save_nvram().expect("nothing to do");
}

#[test]
fn nvram_round_trips_through_its_directory() {
    let dir = temp_dir("nvram");
    let fw = FirmwareImage::erased();
    let p = BoardParams::default();
    let mut b = Machine::with_nvram(&fw, &[0xAB], &dir, p.clone()).expect("fresh dir");
    assert_eq!(b.flash().contents()[0], 0xAB);
    b.pic_mut().eeprom_mut()[5] = 0x5A;
    b.save_nvram().expect("save");
    let flash = std::fs::read(dir.join("dsp_flash.bin")).expect("flash file");
    assert_eq!(flash.len(), FLASH_SIZE);
    let eeprom = std::fs::read(dir.join("pic_eeprom.bin")).expect("eeprom file");
    assert_eq!(eeprom[5], 0x5A);

    // A new board loads both, ignoring the image it is given.
    let c = Machine::with_nvram(&fw, &[0x00], &dir, p.clone()).expect("load");
    assert_eq!(c.flash().contents()[0], 0xAB);
    assert_eq!(c.pic().eeprom()[5], 0x5A);

    // Files of the wrong size are ignored.
    std::fs::write(dir.join("pic_eeprom.bin"), [1, 2, 3]).expect("write");
    std::fs::write(dir.join("dsp_flash.bin"), [1, 2, 3]).expect("write");
    let d = Machine::with_nvram(&fw, &[0x77], &dir, p.clone()).expect("load");
    assert_eq!(d.flash().contents()[0], 0x77);
    assert_ne!(d.pic().eeprom()[..3], [1, 2, 3]);

    // An unreadable EEPROM file is an error.
    std::fs::remove_file(dir.join("pic_eeprom.bin")).expect("remove");
    std::fs::create_dir(dir.join("pic_eeprom.bin")).expect("dir in its place");
    assert!(Machine::with_nvram(&fw, &[], &dir, p).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The native DSP kernels skip the routines they replace with a jump that only the fast
/// engine honours, so the exact engine must never get them, even with the lean JIT on.
#[test]
fn native_kernels_only_with_the_fast_engine() {
    const HPF_KERNEL_PC: u32 = 0x0886;
    let with = |engine| {
        let mut p = BoardParams {
            engine,
            ..BoardParams::default()
        };
        p.dsp.lean_jit = true;
        blank(p).dsp().chip.core.has_hook(HPF_KERNEL_PC)
    };
    assert!(with(bluebox_board::Engine::Fast));
    assert!(!with(bluebox_board::Engine::Exact));
}
