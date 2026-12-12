//! ADSP-2191 EPROM boot-stream parser (HWR ch. 14, "Booting the Processor").
//!
//! Layout observed in the DSP flash, all fields little-endian:
//!
//! ```text
//! control: u8 wait-state/clock byte, u8 bus-width byte
//! block*:  flag u16 | addr[15:0] u16 | addr[23:16] u16 | count u16 | payload
//! ```
//!
//! 24-bit payload words occupy four bytes `[00, lo, mid, hi]` and start on a 4-byte
//! boundary (the first block is preceded by two zero bytes to get there). 16-bit payload
//! words are two bytes. Zero-init blocks carry no payload. The stream ends after a
//! "final DM" block, which the boot kernel loads last, over its own scratch area.

use thiserror::Error;

/// Words in the ADSP-2191's internal memory (four 16K blocks at 0x0000–0xFFFF).
pub const INTERNAL_WORDS: usize = 0x1_0000;
/// First 16-bit-only internal address (blocks 2 and 3).
pub const DM16_BASE: u32 = 0x8000;

/// What a boot block loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    Pm24,
    Dm16,
}

/// One block of the boot stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootBlock {
    pub kind: BlockKind,
    pub zero_init: bool,
    pub is_final: bool,
    pub addr: u32,
    pub count: u16,
    /// Byte offset of the payload (or of the end of the header for zero-init blocks).
    pub offset: usize,
}

/// Errors raised while parsing a boot stream.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum BootError {
    #[error("stream truncated at byte {0}")]
    Truncated(usize),
    #[error("reserved block flag {flag:#06x} at byte {offset}")]
    BadFlag { flag: u16, offset: usize },
    #[error("block at {addr:#08x}+{count} lies outside internal memory")]
    OutOfRange { addr: u32, count: u16 },
    #[error("stream has no final block")]
    Unterminated,
}

/// A parsed boot stream and the internal-memory image it produces.
#[derive(Debug, Clone)]
pub struct BootImage {
    pub control: [u8; 2],
    pub blocks: Vec<BootBlock>,
    /// Internal memory after boot. 24-bit blocks hold full words; 16-bit blocks hold
    /// zero-extended 16-bit values.
    pub memory: Box<[u32; INTERNAL_WORDS]>,
    /// Byte offset just past the last block.
    pub end: usize,
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u16, BootError> {
    bytes
        .get(at..at + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or(BootError::Truncated(at))
}

impl BootImage {
    /// Parses an EPROM boot stream and replays it into internal memory.
    ///
    /// # Errors
    /// Returns [`BootError`] for truncated input, reserved flags, out-of-range blocks or a
    /// missing final block.
    ///
    /// # Panics
    /// Never: the only `expect` converts a buffer whose length is fixed by construction.
    pub fn parse(stream: &[u8]) -> Result<Self, BootError> {
        let control = *stream.first_chunk::<2>().ok_or(BootError::Truncated(0))?;
        let mut memory: Box<[u32; INTERNAL_WORDS]> = vec![0u32; INTERNAL_WORDS]
            .into_boxed_slice()
            .try_into()
            .expect("invariant: length is INTERNAL_WORDS");
        let mut blocks = Vec::new();
        let mut p = 2;

        let end = loop {
            let header = p;
            let flag = u16_at(stream, p)?;
            let addr =
                u32::from(u16_at(stream, p + 2)?) | u32::from(u16_at(stream, p + 4)? & 0xFF) << 16;
            let count = u16_at(stream, p + 6)?;
            p += 8;

            let (kind, zero_init, is_final) = match flag {
                0..=7 => (
                    if flag & 1 == 0 {
                        BlockKind::Pm24
                    } else {
                        BlockKind::Dm16
                    },
                    flag & 4 != 0,
                    flag & 2 != 0,
                ),
                _ => {
                    return Err(BootError::BadFlag {
                        flag,
                        offset: header,
                    });
                }
            };
            if addr as usize + count as usize > INTERNAL_WORDS {
                return Err(BootError::OutOfRange { addr, count });
            }
            if kind == BlockKind::Pm24 && !zero_init {
                p = p.next_multiple_of(4);
            }

            let target = &mut memory[addr as usize..][..count as usize];
            if zero_init {
                target.fill(0);
            } else {
                let width = if kind == BlockKind::Pm24 { 4 } else { 2 };
                let payload = stream
                    .get(p..p + width * count as usize)
                    .ok_or(BootError::Truncated(p))?;
                for (slot, word) in target.iter_mut().zip(payload.chunks_exact(width)) {
                    *slot = match *word {
                        [_, lo, mid, hi] => u32::from_le_bytes([lo, mid, hi, 0]),
                        [lo, hi] => u32::from(u16::from_le_bytes([lo, hi])),
                        _ => unreachable!("chunks_exact yields 2 or 4 bytes"),
                    };
                }
            }
            blocks.push(BootBlock {
                kind,
                zero_init,
                is_final,
                addr,
                count,
                offset: p,
            });
            if !zero_init {
                p += count as usize * if kind == BlockKind::Pm24 { 4 } else { 2 };
            }
            if is_final && kind == BlockKind::Dm16 {
                break p;
            }
            if p + 8 > stream.len() {
                return Err(BootError::Unterminated);
            }
        };

        Ok(Self {
            control,
            blocks,
            memory,
            end,
        })
    }
}
