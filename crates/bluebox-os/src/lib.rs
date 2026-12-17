//! Decoders for the instrument's `SysEx` payloads.
//!
//! The DSP operating system ships as one `SysEx` message:
//!
//! ```text
//! F0 01 20 01 77 | 60 × block | checksum[2] | F7
//! ```
//!
//! Each block is 1024 data bytes packed with the 8:7 `SysEx` scheme (a leading byte carries the
//! high bits of the next seven bytes, bit `j` → byte `j`), which takes 1171 MIDI bytes
//! because the final packet is partial. Blocks are packed independently, so decoding the
//! whole stream as one 8:7 run corrupts every block after the first.

pub mod boot;
pub mod locate;

use thiserror::Error;

/// Hardware manufacturer ID (`0x01`).
pub const DSI_ID: u8 = 0x01;
/// Device ID.
pub const MODEL_ID: u8 = 0x20;
/// File-version byte seen in all known dumps.
pub const FILE_VERSION: u8 = 0x01;
/// Command byte for a DSP operating-system load.
pub const CMD_DSP_OS: u8 = 0x77;

/// Decoded bytes per DSP-OS block.
pub const BLOCK_DATA: usize = 1024;
/// Packed MIDI bytes per DSP-OS block.
pub const BLOCK_PACKED: usize = packed_len(BLOCK_DATA);

const HEADER: [u8; 5] = [0xF0, DSI_ID, MODEL_ID, FILE_VERSION, CMD_DSP_OS];

/// Errors raised while decoding `SysEx`.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SyxError {
    #[error("not an Machine DSP-OS SysEx message (bad header or missing F7)")]
    BadFraming,
    #[error("payload of {0} bytes is not a whole number of {BLOCK_PACKED}-byte blocks")]
    RaggedPayload(usize),
    #[error("byte {value:#04x} at payload offset {offset} has its high bit set")]
    NotSevenBit { offset: usize, value: u8 },
    #[error("checksum mismatch: computed {computed:#06x}, stored {stored:#06x}")]
    Checksum { computed: u16, stored: u16 },
}

/// Number of MIDI bytes needed to carry `n` data bytes in 8:7 `SysEx` packing.
#[must_use]
pub const fn packed_len(n: usize) -> usize {
    n / 7 * 8 + if n.is_multiple_of(7) { 0 } else { n % 7 + 1 }
}

/// Unpacks 8:7 `SysEx` data. A trailing partial packet is allowed.
///
/// # Examples
/// ```
/// use bluebox_os::unpack_8to7;
/// // high-bit byte 0b0000_0010 sets bit 7 of the second data byte
/// assert_eq!(unpack_8to7(&[0x02, 0x11, 0x22]), vec![0x11, 0xA2]);
/// ```
#[must_use]
pub fn unpack_8to7(packed: &[u8]) -> Vec<u8> {
    packed
        .chunks(8)
        .flat_map(|packet| {
            let [msbs, data @ ..] = packet else {
                unreachable!("chunks are never empty")
            };
            data.iter()
                .enumerate()
                .map(move |(j, &b)| b | (((*msbs >> j) & 1) << 7))
        })
        .collect()
}

/// The DSP-OS checksum: the decoded image summed as little-endian 16-bit words,
/// masked to 14 bits (recovered from the PIC Main OS 3.0 update routine; it matches
/// both published DSP files).
#[must_use]
pub fn checksum(image: &[u8]) -> u16 {
    let sum = image
        .as_chunks::<2>()
        .0
        .iter()
        .fold(0u16, |acc, &w| acc.wrapping_add(u16::from_le_bytes(w)));
    sum & 0x3FFF
}

/// A decoded DSP operating-system image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DspOs {
    /// Raw decoded flash image (`blocks × 1024` bytes).
    pub image: Vec<u8>,
    /// The two bytes before `F7`: the 14-bit [`checksum`], low 7 bits first.
    pub trailer: [u8; 2],
}

impl DspOs {
    /// Parses a complete DSP-OS `SysEx` message.
    ///
    /// # Errors
    /// Returns [`SyxError`] when framing, length, or 7-bit cleanliness is violated.
    pub fn parse(syx: &[u8]) -> Result<Self, SyxError> {
        let body = syx
            .strip_prefix(&HEADER)
            .and_then(|rest| rest.strip_suffix(&[0xF7]))
            .ok_or(SyxError::BadFraming)?;
        let (payload, trailer) = body.split_last_chunk::<2>().ok_or(SyxError::BadFraming)?;
        if let Some((offset, &value)) = body.iter().enumerate().find(|&(_, &b)| b > 0x7F) {
            return Err(SyxError::NotSevenBit { offset, value });
        }
        if !payload.len().is_multiple_of(BLOCK_PACKED) {
            return Err(SyxError::RaggedPayload(payload.len()));
        }
        let image: Vec<u8> = payload.chunks(BLOCK_PACKED).flat_map(unpack_8to7).collect();
        let sum = checksum(&image);
        let expected = u16::from(trailer[0]) | u16::from(trailer[1]) << 7;
        if sum != expected {
            return Err(SyxError::Checksum {
                computed: sum,
                stored: expected,
            });
        }
        Ok(Self {
            image,
            trailer: *trailer,
        })
    }

    /// Iterates the image as 24-bit words stored in 4-byte slots `[pad, lo, mid, hi]`.
    pub fn words24(&self) -> impl Iterator<Item = u32> + '_ {
        self.image
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[_, lo, mid, hi]| u32::from_le_bytes([lo, mid, hi, 0]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_size_matches_observed_framing() {
        assert_eq!(BLOCK_PACKED, 1171);
    }

    #[test]
    fn rejects_foreign_sysex() {
        assert_eq!(DspOs::parse(&[0xF0, 0x41, 0xF7]), Err(SyxError::BadFraming));
    }
}
