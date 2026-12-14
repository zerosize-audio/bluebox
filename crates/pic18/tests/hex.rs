//! Intel HEX and flat-binary loading: record types, address spaces, error paths.

use std::fmt::Write as _;

use pic18::{ConfigWords, FirmwareImage, HexError, NullBoard, Oscillator, Pic18};

/// One HEX record with a correct checksum.
fn rec(addr: u16, kind: u8, data: &[u8]) -> String {
    let mut bytes = vec![u8::try_from(data.len()).unwrap()];
    bytes.extend_from_slice(&addr.to_be_bytes());
    bytes.push(kind);
    bytes.extend_from_slice(data);
    let sum = bytes.iter().fold(0u8, |s, &b| s.wrapping_add(b));
    bytes.push(sum.wrapping_neg());
    let mut line = String::from(":");
    for b in bytes {
        write!(line, "{b:02X}").unwrap();
    }
    line.push('\n');
    line
}

fn ext_linear(upper: u16) -> String {
    rec(0, 4, &upper.to_be_bytes())
}

const EOF: &str = ":00000001FF\n";

#[test]
fn record_builder_matches_a_known_record() {
    assert_eq!(
        rec(0, 0, &[0x0C, 0xEF, 0x00, 0xF0]),
        ":040000000CEF00F011\n"
    );
    assert_eq!(rec(0, 1, &[]), EOF);
}

#[test]
fn erased_image_defaults() {
    let img = FirmwareImage::erased();
    assert_eq!(img.flash.len(), 0x8000);
    assert!(img.flash.iter().all(|&b| b == 0xFF));
    assert_eq!(img.id, [0xFF; 8]);
    assert_eq!(
        (img.config, img.eeprom.as_ref(), img.flash_end),
        (None, None, 0)
    );
    assert_eq!(FirmwareImage::from_hex("").unwrap(), img);
}

#[test]
fn data_only_file_has_no_config_or_eeprom() {
    let text = rec(0x0100, 0, &[1, 2, 3]) + &rec(0x0010, 0, &[9]) + EOF;
    let img = FirmwareImage::from_hex(&text).unwrap();
    assert_eq!(&img.flash[0x100..0x103], &[1, 2, 3]);
    assert_eq!(img.flash[0x10], 9);
    // flash_end is the highest written address + 1, not the last record's end.
    assert_eq!(img.flash_end, 0x103);
    assert!(img.config.is_none() && img.eeprom.is_none());
}

#[test]
fn last_flash_byte_is_accepted_and_the_next_is_not() {
    let img = FirmwareImage::from_hex(&rec(0x7FFF, 0, &[0x42])).unwrap();
    assert_eq!((img.flash[0x7FFF], img.flash_end), (0x42, 0x8000));
    assert_eq!(
        FirmwareImage::from_hex(&rec(0x7FFF, 0, &[0x42, 0x43])),
        Err(HexError::Address {
            line: 1,
            addr: 0x8000
        })
    );
}

#[test]
fn id_config_and_eeprom_regions() {
    let text = ext_linear(0x0020)
        + &rec(0x0000, 0, &[0, 1, 2, 3, 4, 5, 6, 7])
        + &ext_linear(0x0030)
        + &rec(0x0001, 0, &[0x02])
        + &rec(0x000D, 0, &[0xAB])
        + &ext_linear(0x00F0)
        + &rec(0x00FF, 0, &[0x5A])
        + EOF;
    let img = FirmwareImage::from_hex(&text).unwrap();
    assert_eq!(img.id, [0, 1, 2, 3, 4, 5, 6, 7]);
    let cfg = img.config.unwrap();
    assert_eq!(cfg.oscillator(), Oscillator::Hs);
    // Bytes not in the file keep their erased value; HEX bytes are stored unmasked.
    let mut want = pic18::ConfigWords::erased().bytes;
    want[1] = 0x02;
    want[13] = 0xAB;
    assert_eq!(cfg.bytes, want);
    let ee = img.eeprom.unwrap();
    assert_eq!(ee.len(), 256);
    assert_eq!(ee[0xFF], 0x5A);
    assert!(ee[..0xFF].iter().all(|&b| b == 0xFF));
    assert_eq!(img.flash_end, 0);
}

#[test]
fn addresses_just_past_each_region_are_rejected() {
    for (upper, offset, addr) in [
        (0x0020, 0x0008, 0x20_0008),
        (0x0030, 0x000E, 0x30_000E),
        (0x00F0, 0x0100, 0xF0_0100),
        (0x0001, 0x0000, 0x1_0000),
    ] {
        let text = ext_linear(upper) + &rec(offset, 0, &[0]);
        assert_eq!(
            FirmwareImage::from_hex(&text),
            Err(HexError::Address { line: 2, addr }),
            "{addr:#x}"
        );
    }
}

#[test]
fn extended_segment_address_shifts_by_four() {
    // Segment 0x0100 → base 0x1000.
    let text = rec(0, 2, &[0x01, 0x00]) + &rec(0x0004, 0, &[0xEE]) + EOF;
    let img = FirmwareImage::from_hex(&text).unwrap();
    assert_eq!(img.flash[0x1004], 0xEE);
    // A later type 04 replaces the segment base.
    let text = rec(0, 2, &[0x01, 0x00]) + &ext_linear(0) + &rec(0x0004, 0, &[0xEE]);
    assert_eq!(FirmwareImage::from_hex(&text).unwrap().flash[0x0004], 0xEE);
}

#[test]
fn start_address_records_are_ignored() {
    let text = rec(0, 3, &[0x12, 0x34, 0x56, 0x78])
        + &rec(0, 5, &[0x00, 0x00, 0x01, 0x00])
        + &rec(0, 0, &[0x77])
        + EOF;
    let img = FirmwareImage::from_hex(&text).unwrap();
    assert_eq!((img.flash[0], img.flash_end), (0x77, 1));
}

#[test]
fn end_of_file_record_stops_parsing() {
    let text = rec(0, 0, &[1]) + EOF + "garbage that is not a record\n";
    assert_eq!(FirmwareImage::from_hex(&text).unwrap().flash[0], 1);
}

#[test]
fn blank_lines_whitespace_crlf_and_lowercase_are_accepted() {
    let text = format!(
        "\n   \n  {}\r\n{}",
        rec(0, 0, &[0xAB, 0xCD]).trim().to_lowercase(),
        EOF.replace('\n', "\r\n")
    );
    let img = FirmwareImage::from_hex(&text).unwrap();
    assert_eq!(&img.flash[..2], &[0xAB, 0xCD]);
}

#[test]
fn error_lines_count_blank_lines() {
    let text = format!("\n\n{}", ":01000000AB00\n");
    assert_eq!(
        FirmwareImage::from_hex(&text),
        Err(HexError::Checksum { line: 3 })
    );
}

#[test]
fn malformed_records() {
    let cases: [(&str, HexError); 9] = [
        ("0400", HexError::Syntax { line: 1 }),
        (":0", HexError::Syntax { line: 1 }),
        (":0G0000", HexError::Syntax { line: 1 }),
        (":00", HexError::Length { line: 1 }),
        (":00000000", HexError::Length { line: 1 }),
        // Count says 2, only one data byte present.
        (":0200000001FD", HexError::Length { line: 1 }),
        // Count says 0 but a data byte is present.
        (":000000000100", HexError::Length { line: 1 }),
        // Unknown record type 06.
        (":00000006FA", HexError::Syntax { line: 1 }),
        // Type 02 with one data byte.
        (":0100000201FC", HexError::Syntax { line: 1 }),
    ];
    for (text, err) in cases {
        assert_eq!(FirmwareImage::from_hex(text), Err(err.clone()), "{text}");
    }
}

#[test]
fn error_display_texts() {
    let cases = [
        (HexError::Syntax { line: 3 }, "line 3: malformed HEX record"),
        (HexError::Checksum { line: 4 }, "line 4: checksum mismatch"),
        (
            HexError::Length { line: 5 },
            "line 5: byte count does not match record",
        ),
        (
            HexError::Address {
                line: 6,
                addr: 0x8000,
            },
            "line 6: address 0x008000 outside PIC18F452 memory",
        ),
        (
            HexError::TooLarge(40000),
            "binary image of 40000 bytes exceeds 32 KB flash",
        ),
    ];
    for (err, text) in cases {
        assert_eq!(err.to_string(), text);
        let _: &dyn std::error::Error = &err;
    }
}

#[test]
fn flat_binary_bounds() {
    let full = FirmwareImage::from_bin(&vec![0x12; 0x8000]).unwrap();
    assert_eq!(full.flash_end, 0x8000);
    assert!(full.flash.iter().all(|&b| b == 0x12));
    assert_eq!(
        FirmwareImage::from_bin(&vec![0; 0x8001]),
        Err(HexError::TooLarge(0x8001))
    );
    let empty = FirmwareImage::from_bin(&[]).unwrap();
    assert_eq!(empty, FirmwareImage::erased());
}

#[test]
fn load_image_applies_ids_and_config_and_keeps_config_when_absent() {
    let text = ext_linear(0x0020)
        + &rec(0, 0, &[0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7])
        + &ext_linear(0x0030)
        + &rec(0x0006, 0, &[0x80]) // STVREN off
        + EOF;
    let img = FirmwareImage::from_hex(&text).unwrap();
    let mut pic = Pic18::new(NullBoard, ConfigWords::default());
    pic.load_image(&img);
    assert!(!pic.config().stvren());
    assert_eq!(pic.read_program_byte(0x20_0003), 0xA3);
    assert_eq!(pic.read_program_byte(0x30_0006), 0x80);

    let cfg = ConfigWords::default().with_wdt(true, 2);
    let mut pic = Pic18::new(NullBoard, cfg);
    pic.eeprom_mut()[7] = 0x31;
    pic.load_image(&FirmwareImage::from_bin(&[0xAA]).unwrap());
    assert_eq!(*pic.config(), cfg);
    assert_eq!(pic.flash()[0], 0xAA);
    assert_eq!(
        pic.eeprom()[7],
        0x31,
        "no EEPROM in the image: contents kept"
    );
}
