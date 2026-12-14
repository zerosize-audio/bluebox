//! EPROM boot-stream parsing on synthetic streams built here.

use bluebox_os::boot::{BlockKind, BootError, BootImage, DM16_BASE, INTERNAL_WORDS};

const PM24: u16 = 0;
const DM16: u16 = 1;
const FINAL: u16 = 2;
const ZERO: u16 = 4;

/// Builds a boot stream after the two control bytes.
struct Stream(Vec<u8>);

impl Stream {
    fn new() -> Self {
        Self(vec![0x2F, 0x00])
    }

    fn header(&mut self, flag: u16, addr: u32, count: u16) -> &mut Self {
        let lo = (addr & 0xFFFF) as u16;
        let hi = (addr >> 16) as u16;
        for v in [flag, lo, hi, count] {
            self.0.extend(v.to_le_bytes());
        }
        self
    }

    /// A 24-bit block: header, zero padding to a 4-byte boundary, `[00, lo, mid, hi]`.
    fn pm24(&mut self, flag: u16, addr: u32, words: &[u32]) -> &mut Self {
        self.header(flag | PM24, addr, u16::try_from(words.len()).unwrap());
        while !self.0.len().is_multiple_of(4) {
            self.0.push(0);
        }
        for &w in words {
            let [lo, mid, hi, _] = w.to_le_bytes();
            self.0.extend([0, lo, mid, hi]);
        }
        self
    }

    fn dm16(&mut self, flag: u16, addr: u32, words: &[u16]) -> &mut Self {
        self.header(flag | DM16, addr, u16::try_from(words.len()).unwrap());
        for &w in words {
            self.0.extend(w.to_le_bytes());
        }
        self
    }

    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

#[test]
fn replays_pm24_dm16_and_final_blocks() {
    let mut s = Stream::new();
    s.pm24(0, 0x0000, &[0x12_3456, 0xAB_CDEF])
        .dm16(0, DM16_BASE, &[0xBEEF, 0x0001])
        .dm16(FINAL, 0xFEF0, &[0x7777]);
    let img = BootImage::parse(s.bytes()).unwrap();
    assert_eq!(img.control, [0x2F, 0x00]);
    assert_eq!(&img.memory[..3], &[0x12_3456, 0xAB_CDEF, 0]);
    assert_eq!(&img.memory[DM16_BASE as usize..][..2], &[0xBEEF, 0x0001]);
    assert_eq!(img.memory[0xFEF0], 0x7777);
    assert_eq!(img.end, s.bytes().len());
    let kinds: Vec<(BlockKind, bool, bool, u32, u16)> = img
        .blocks
        .iter()
        .map(|b| (b.kind, b.zero_init, b.is_final, b.addr, b.count))
        .collect();
    assert_eq!(
        kinds,
        [
            (BlockKind::Pm24, false, false, 0, 2),
            (BlockKind::Dm16, false, false, DM16_BASE, 2),
            (BlockKind::Dm16, false, true, 0xFEF0, 1),
        ]
    );
    // Payload offsets: the first PM block is padded from 10 to 12.
    let offsets: Vec<usize> = img.blocks.iter().map(|b| b.offset).collect();
    assert_eq!(offsets, [12, 20 + 8, 32 + 8]);
}

#[test]
fn pm24_payload_ignores_the_pad_byte() {
    let mut s = Stream::new();
    s.pm24(0, 0x10, &[0x00_0001]);
    let pad_at = s.bytes().len() - 4;
    s.0[pad_at] = 0xEE;
    s.dm16(FINAL, 0xFEF0, &[]);
    let img = BootImage::parse(s.bytes()).unwrap();
    assert_eq!(img.memory[0x10], 1);
}

#[test]
fn zero_init_blocks_clear_without_payload() {
    let mut s = Stream::new();
    s.dm16(0, 0x9000, &[1, 2, 3, 4])
        .header(ZERO | DM16, 0x9001, 2)
        .header(ZERO | PM24, 0x0000, 0x10)
        .dm16(FINAL, 0xFEF0, &[9]);
    let img = BootImage::parse(s.bytes()).unwrap();
    assert_eq!(&img.memory[0x9000..0x9004], &[1, 0, 0, 4]);
    let zero: Vec<bool> = img.blocks.iter().map(|b| b.zero_init).collect();
    assert_eq!(zero, [false, true, true, false]);
    // A zero-init block's offset is the end of its header; no padding for zero-init PM.
    assert_eq!(img.blocks[1].offset, 2 + 8 + 8 + 8);
    assert_eq!(img.blocks[2].offset, 2 + 8 + 8 + 8 + 8);
}

#[test]
fn final_pm24_block_does_not_end_the_stream() {
    let mut s = Stream::new();
    s.pm24(FINAL, 0x20, &[5]);
    assert_eq!(
        BootImage::parse(s.bytes()).unwrap_err(),
        BootError::Unterminated
    );
    // A zero-init final DM block: header only.
    s.dm16(FINAL | ZERO, 0xFF00, &[]);
    let img = BootImage::parse(s.bytes()).unwrap();
    assert_eq!(img.blocks.len(), 2);
    assert!(img.blocks[0].is_final && img.blocks[1].is_final);
    assert_eq!(img.end, s.bytes().len());
}

#[test]
fn data_after_the_final_block_is_not_parsed() {
    let mut s = Stream::new();
    s.dm16(FINAL, 0xFEF0, &[1]);
    let end = s.bytes().len();
    s.0.extend([0xFF; 16]);
    let img = BootImage::parse(s.bytes()).unwrap();
    assert_eq!(img.end, end);
}

#[test]
fn address_high_word_uses_only_its_low_byte() {
    let mut s = Stream::new();
    s.header(DM16, 0x0100_0000 | 0x8000, 1);
    s.0.extend(0x4242u16.to_le_bytes());
    s.dm16(FINAL, 0xFEF0, &[]);
    let img = BootImage::parse(s.bytes()).unwrap();
    assert_eq!(img.blocks[0].addr, 0x8000);
    assert_eq!(img.memory[0x8000], 0x4242);
}

#[test]
fn truncated_streams() {
    assert_eq!(BootImage::parse(&[]).unwrap_err(), BootError::Truncated(0));
    assert_eq!(
        BootImage::parse(&[0x2F]).unwrap_err(),
        BootError::Truncated(0)
    );
    // Control bytes only: the first header read fails at byte 2.
    assert_eq!(
        BootImage::parse(&[0x2F, 0]).unwrap_err(),
        BootError::Truncated(2)
    );
    // Header cut inside the count field.
    let mut s = Stream::new();
    s.header(DM16, 0x100, 4);
    let cut = &s.bytes()[..s.bytes().len() - 1];
    assert_eq!(BootImage::parse(cut).unwrap_err(), BootError::Truncated(8));
    // Payload shorter than the count: reported at the payload start.
    let mut s = Stream::new();
    s.dm16(0, 0x100, &[1, 2, 3]);
    let cut = &s.bytes()[..s.bytes().len() - 1];
    assert_eq!(BootImage::parse(cut).unwrap_err(), BootError::Truncated(10));
    let mut s = Stream::new();
    s.pm24(0, 0x100, &[1]);
    let cut = &s.bytes()[..s.bytes().len() - 1];
    assert_eq!(BootImage::parse(cut).unwrap_err(), BootError::Truncated(12));
}

#[test]
fn reserved_flags_are_rejected() {
    for flag in [8u16, 0x10, 0xFFFF] {
        let mut s = Stream::new();
        s.dm16(0, 0x100, &[1]).header(flag, 0, 0);
        assert_eq!(
            BootImage::parse(s.bytes()).unwrap_err(),
            BootError::BadFlag { flag, offset: 12 }
        );
    }
}

#[test]
fn blocks_past_internal_memory_are_rejected() {
    // Exactly reaching the end is fine.
    let mut s = Stream::new();
    s.header(ZERO | DM16 | FINAL, 0xFFF0, 0x10);
    assert!(BootImage::parse(s.bytes()).is_ok());
    for (addr, count) in [(0xFFF0, 0x11), (0x1_0000, 1), (0xFF_0000, 1)] {
        let mut s = Stream::new();
        s.header(ZERO | DM16 | FINAL, addr, count);
        assert_eq!(
            BootImage::parse(s.bytes()).unwrap_err(),
            BootError::OutOfRange { addr, count }
        );
    }
    assert_eq!(INTERNAL_WORDS, 0x1_0000);
}

#[test]
fn stream_without_a_final_block_is_unterminated() {
    let mut s = Stream::new();
    s.dm16(0, 0x100, &[1, 2]);
    assert_eq!(
        BootImage::parse(s.bytes()).unwrap_err(),
        BootError::Unterminated
    );
    // Fewer than 8 bytes left after a block also counts as unterminated.
    s.0.extend([0; 7]);
    assert_eq!(
        BootImage::parse(s.bytes()).unwrap_err(),
        BootError::Unterminated
    );
}

#[test]
fn error_messages() {
    assert_eq!(
        BootError::Truncated(7).to_string(),
        "stream truncated at byte 7"
    );
    assert_eq!(
        BootError::BadFlag {
            flag: 8,
            offset: 12
        }
        .to_string(),
        "reserved block flag 0x0008 at byte 12"
    );
    assert_eq!(
        BootError::OutOfRange {
            addr: 0xFFF0,
            count: 17
        }
        .to_string(),
        "block at 0x00fff0+17 lies outside internal memory"
    );
    assert_eq!(
        BootError::Unterminated.to_string(),
        "stream has no final block"
    );
}
