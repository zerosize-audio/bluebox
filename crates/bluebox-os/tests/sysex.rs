//! 8:7 unpacking, the DSP-OS checksum and `SysEx` framing, on synthetic messages built
//! here (no firmware bytes).

use bluebox_os::{
    BLOCK_DATA, BLOCK_PACKED, CMD_DSP_OS, DSI_ID, DspOs, FILE_VERSION, MODEL_ID, SyxError,
    checksum, packed_len, unpack_8to7,
};

/// Inverse of [`unpack_8to7`]: each group of up to 7 bytes is preceded by their high bits.
fn pack_8to7(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(packed_len(data.len()));
    for group in data.chunks(7) {
        let msbs = group
            .iter()
            .enumerate()
            .fold(0u8, |m, (j, &b)| m | (b >> 7) << j);
        out.push(msbs);
        out.extend(group.iter().map(|&b| b & 0x7F));
    }
    out
}

/// Deterministic pseudo-random bytes.
fn noise(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x.to_be_bytes()[0]
        })
        .collect()
}

/// The two trailer bytes carrying a 14-bit checksum, low 7 bits first.
fn trailer(sum: u16) -> [u8; 2] {
    [sum & 0x7F, sum >> 7].map(|v| u8::try_from(v).unwrap())
}

/// A complete DSP-OS message for `image` (a whole number of 1024-byte blocks).
fn message(image: &[u8]) -> Vec<u8> {
    let mut syx = vec![0xF0, DSI_ID, MODEL_ID, FILE_VERSION, CMD_DSP_OS];
    for block in image.chunks(BLOCK_DATA) {
        syx.extend(pack_8to7(block));
    }
    let sum = checksum(image);
    syx.extend(trailer(sum));
    syx.push(0xF7);
    syx
}

#[test]
fn packed_length_formula() {
    for (n, want) in [
        (0, 0),
        (1, 2),
        (6, 7),
        (7, 8),
        (8, 10),
        (13, 15),
        (14, 16),
        (1024, 1171),
    ] {
        assert_eq!(packed_len(n), want, "n = {n}");
        assert_eq!(pack_8to7(&vec![0; n]).len(), want, "n = {n}");
    }
    assert_eq!(BLOCK_PACKED, packed_len(BLOCK_DATA));
}

#[test]
fn unpack_inverts_pack_for_every_partial_length() {
    for (n, seed) in (0..=50).zip(0u32..) {
        let data = noise(n, seed);
        let packed = pack_8to7(&data);
        assert!(packed.iter().all(|&b| b < 0x80));
        assert_eq!(unpack_8to7(&packed), data, "n = {n}");
    }
    let block = noise(BLOCK_DATA, 7);
    assert_eq!(unpack_8to7(&pack_8to7(&block)), block);
}

#[test]
fn unpack_bit_assignment() {
    assert_eq!(unpack_8to7(&[]), [] as [u8; 0]);
    // A lone header byte yields no data.
    assert_eq!(unpack_8to7(&[0x7F]), [] as [u8; 0]);
    // Bit j of the header goes to byte j; bits past the packet are ignored.
    assert_eq!(
        unpack_8to7(&[0b0100_0001, 1, 2, 3, 4, 5, 6, 7]),
        [0x81, 2, 3, 4, 5, 6, 0x87]
    );
    assert_eq!(unpack_8to7(&[0x7F, 0x00, 0x00]), [0x80, 0x80]);
    // The second packet has its own header.
    assert_eq!(
        unpack_8to7(&[0, 1, 2, 3, 4, 5, 6, 7, 0x01, 0x08]),
        [1, 2, 3, 4, 5, 6, 7, 0x88]
    );
}

#[test]
fn checksum_sums_little_endian_words_to_fourteen_bits() {
    assert_eq!(checksum(&[]), 0);
    assert_eq!(checksum(&[0x34, 0x12]), 0x1234);
    // A trailing odd byte is ignored.
    assert_eq!(checksum(&[0x34, 0x12, 0xFF]), 0x1234);
    // Masked to 14 bits.
    assert_eq!(checksum(&[0xFF, 0xFF]), 0x3FFF);
    assert_eq!(checksum(&[0x00, 0x40]), 0);
    // Wrapping 16-bit sum before the mask: 0xFFFF + 0x0002 = 0x0001.
    assert_eq!(checksum(&[0xFF, 0xFF, 0x02, 0x00]), 0x0001);
}

#[test]
fn parses_a_synthetic_multi_block_message() {
    let image = noise(3 * BLOCK_DATA, 99);
    let syx = message(&image);
    assert_eq!(syx.len(), 5 + 3 * BLOCK_PACKED + 3);
    let os = DspOs::parse(&syx).unwrap();
    assert_eq!(os.image, image);
    let sum = checksum(&image);
    assert_eq!(os.trailer, trailer(sum));
}

#[test]
fn empty_payload_is_a_valid_zero_block_message() {
    let os = DspOs::parse(&[0xF0, 0x01, 0x20, 0x01, 0x77, 0x00, 0x00, 0xF7]).unwrap();
    assert_eq!(os.image, [] as [u8; 0]);
    assert_eq!(os.trailer, [0, 0]);
    assert_eq!(os.words24().count(), 0);
}

#[test]
fn blocks_must_be_unpacked_independently() {
    // Decoding two packed blocks as one 8:7 run misaligns every packet of the second.
    let image = noise(2 * BLOCK_DATA, 5);
    let syx = message(&image);
    let payload = &syx[5..5 + 2 * BLOCK_PACKED];
    let one_run = unpack_8to7(payload);
    assert_eq!(one_run[..BLOCK_DATA], image[..BLOCK_DATA]);
    assert_ne!(one_run[BLOCK_DATA..], image[BLOCK_DATA..]);
    assert_eq!(DspOs::parse(&syx).unwrap().image, image);
}

#[test]
fn framing_errors() {
    let good = message(&noise(BLOCK_DATA, 1));
    let mut wrong_cmd = good.clone();
    wrong_cmd[4] = 0x78;
    let mut wrong_maker = good.clone();
    wrong_maker[1] = 0x00;
    let no_f7 = &good[..good.len() - 1];
    for bad in [
        &[][..],
        &[0xF0][..],
        &[0xF0, 0x01, 0x20, 0x01, 0x77][..],
        &[0xF0, 0x01, 0x20, 0x01, 0x77, 0xF7][..],
        &[0xF0, 0x01, 0x20, 0x01, 0x77, 0x00, 0xF7][..],
        &wrong_cmd,
        &wrong_maker,
        no_f7,
    ] {
        assert_eq!(DspOs::parse(bad), Err(SyxError::BadFraming), "{bad:x?}");
    }
}

#[test]
fn high_bit_bytes_are_reported_with_their_body_offset() {
    let mut syx = message(&noise(BLOCK_DATA, 2));
    syx[5 + 10] = 0x80;
    assert_eq!(
        DspOs::parse(&syx),
        Err(SyxError::NotSevenBit {
            offset: 10,
            value: 0x80
        })
    );
    // The trailer is checked too, before the block length.
    let mut syx = message(&noise(BLOCK_DATA, 2));
    let last = syx.len() - 2;
    syx[last] = 0xF0;
    syx.remove(5);
    assert_eq!(
        DspOs::parse(&syx),
        Err(SyxError::NotSevenBit {
            offset: BLOCK_PACKED,
            value: 0xF0
        })
    );
}

#[test]
fn ragged_payload_is_rejected() {
    let mut syx = message(&noise(BLOCK_DATA, 3));
    syx.insert(5, 0x00);
    assert_eq!(
        DspOs::parse(&syx),
        Err(SyxError::RaggedPayload(BLOCK_PACKED + 1))
    );
}

#[test]
fn checksum_mismatch_reports_both_values() {
    let image = noise(BLOCK_DATA, 4);
    let sum = checksum(&image);
    let mut syx = message(&image);
    let lo = syx.len() - 3;
    syx[lo] ^= 0x01;
    assert_eq!(
        DspOs::parse(&syx),
        Err(SyxError::Checksum {
            computed: sum,
            stored: sum ^ 1
        })
    );
}

#[test]
fn words24_reads_padded_little_endian_slots() {
    let mut image = vec![0u8; BLOCK_DATA];
    image[..8].copy_from_slice(&[0xAA, 0x56, 0x34, 0x12, 0x00, 0xFF, 0xFF, 0xFF]);
    let os = DspOs::parse(&message(&image)).unwrap();
    let words: Vec<u32> = os.words24().collect();
    assert_eq!(words.len(), BLOCK_DATA / 4);
    assert_eq!(&words[..3], &[0x12_3456, 0xFF_FFFF, 0]);
}

#[test]
fn error_messages() {
    assert_eq!(
        SyxError::RaggedPayload(5).to_string(),
        "payload of 5 bytes is not a whole number of 1171-byte blocks"
    );
    assert_eq!(
        SyxError::NotSevenBit {
            offset: 3,
            value: 0x9A
        }
        .to_string(),
        "byte 0x9a at payload offset 3 has its high bit set"
    );
    assert_eq!(
        SyxError::Checksum {
            computed: 0x12,
            stored: 0x3FFF
        }
        .to_string(),
        "checksum mismatch: computed 0x0012, stored 0x3fff"
    );
    assert!(SyxError::BadFraming.to_string().contains("F7"));
}
