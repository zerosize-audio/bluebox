use bluebox_os::DspOs;

fn load(name: &str) -> Option<DspOs> {
    let bytes = bluebox_os::locate::read_private(name)?;
    Some(DspOs::parse(&bytes).expect("firmware parses"))
}

#[test]
fn dsp_3_5_decodes_to_sixty_blocks() {
    let Some(os) = load("dsp.syx") else {
        return;
    };
    assert_eq!(os.image.len(), 60 * 1024);
    assert_eq!(os.trailer, [0x0F, 0x14]);
}

#[test]
fn pad_byte_is_almost_always_zero() {
    for name in ["dsp.syx", "dsp-3.4.syx"] {
        let Some(os) = load(name) else {
            return;
        };
        let used = &os.image[..0x9820];
        let nonzero_pads = used.iter().step_by(4).filter(|&&b| b != 0).count();
        assert!(
            nonzero_pads <= 80,
            "{name}: {nonzero_pads} non-zero pad bytes"
        );
    }
}

#[test]
fn decay_table_is_monotonic() {
    // Smooth 24-bit table observed at byte offset 0x6000 in DSP 3.5.
    let Some(os) = load("dsp.syx") else {
        return;
    };
    let table: Vec<u32> = os.words24().skip(0x6000 / 4).take(12).collect();
    assert_eq!(table[0], 0x01_BF6A);
    assert!(table.is_sorted_by(|a, b| a > b), "{table:x?}");
}

#[test]
fn boot_stream_replays_into_internal_memory() {
    use bluebox_os::boot::{BlockKind, BootImage};
    for (name, end) in [
        ("dsp.syx", 0x9814),
        ("dsp-3.4.syx", 0x981C),
    ] {
        let Some(os) = load(name) else {
            return;
        };
        let boot = BootImage::parse(&os.image).expect("boot stream parses");
        assert_eq!(boot.control, [0x2F, 0x00], "{name}");
        assert_eq!(boot.blocks.len(), 88, "{name}");
        assert_eq!(boot.end, end, "{name}: stream must end where the data ends");
        assert!(
            os.image[boot.end..].iter().all(|&b| b == 0),
            "{name}: trailing data"
        );
        let last = boot.blocks.last().unwrap();
        assert!(last.is_final && last.kind == BlockKind::Dm16 && last.addr == 0xFEF0);
        // Reset vector: DMPG2 = 0 (Type 33), DMPG1 = 0, then L0 = 0 (Type 7).
        assert_eq!(&boot.memory[..3], &[0x10_0009, 0x10_0008, 0x50_0008]);
    }
}
