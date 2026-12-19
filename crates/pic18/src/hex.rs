//! Intel HEX (INHX32) loader and the firmware image it produces.

use std::fmt;

use crate::config::{CONFIG_ERASED, ConfigWords};

/// Size of the PIC18F452 program flash in bytes.
pub const FLASH_SIZE: usize = 0x8000;
/// Size of the data EEPROM in bytes.
pub const EEPROM_SIZE: usize = 256;

/// Base address of the ID locations in program space.
pub const ID_BASE: u32 = 0x20_0000;
/// Base address of the configuration bytes in program space.
pub const CONFIG_BASE: u32 = 0x30_0000;
/// Conventional HEX-file address of data EEPROM byte 0 (MPLAB `__EEPROM_DATA`).
pub const EEPROM_HEX_BASE: u32 = 0xF0_0000;

/// A program image: flash, ID locations, optional configuration and EEPROM contents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FirmwareImage {
    /// Program flash, erased bytes are `0xFF`.
    pub flash: Vec<u8>,
    /// ID locations `0x200000..=0x200007`.
    pub id: [u8; 8],
    /// Configuration bytes, if the file carried any.
    pub config: Option<ConfigWords>,
    /// Data EEPROM contents, if the file carried any (`0xF00000..`).
    pub eeprom: Option<Vec<u8>>,
    /// Highest flash address written + 1.
    pub flash_end: usize,
}

/// Error from [`FirmwareImage::from_hex`] or [`FirmwareImage::from_bin`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HexError {
    /// A record does not start with `:` or has an odd number of hex digits.
    Syntax {
        /// 1-based line number.
        line: usize,
    },
    /// The record checksum does not match.
    Checksum {
        /// 1-based line number.
        line: usize,
    },
    /// The byte count does not match the record length.
    Length {
        /// 1-based line number.
        line: usize,
    },
    /// A data byte lies outside every PIC18F452 memory region.
    Address {
        /// 1-based line number.
        line: usize,
        /// Absolute address of the byte.
        addr: u32,
    },
    /// A flat binary image is larger than the flash.
    TooLarge(usize),
}

impl fmt::Display for HexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { line } => write!(f, "line {line}: malformed HEX record"),
            Self::Checksum { line } => write!(f, "line {line}: checksum mismatch"),
            Self::Length { line } => write!(f, "line {line}: byte count does not match record"),
            Self::Address { line, addr } => {
                write!(
                    f,
                    "line {line}: address {addr:#08x} outside PIC18F452 memory"
                )
            }
            Self::TooLarge(n) => write!(f, "binary image of {n} bytes exceeds 32 KB flash"),
        }
    }
}

impl std::error::Error for HexError {}

fn hex_bytes(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if !b.len().is_multiple_of(2) {
        return None;
    }
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|p| {
            let hi = char::from(p[0]).to_digit(16)?;
            let lo = char::from(p[1]).to_digit(16)?;
            u8::try_from(hi << 4 | lo).ok()
        })
        .collect()
}

impl FirmwareImage {
    /// An erased image.
    #[must_use]
    pub fn erased() -> Self {
        Self {
            flash: vec![0xFF; FLASH_SIZE],
            id: [0xFF; 8],
            config: None,
            eeprom: None,
            flash_end: 0,
        }
    }

    /// Parses an Intel HEX file (record types 00, 01, 02, 04; 03/05 are ignored).
    ///
    /// # Errors
    ///
    /// Returns [`HexError`] for malformed records, bad checksums or addresses outside
    /// flash, ID, configuration and EEPROM space.
    ///
    /// # Examples
    ///
    /// ```
    /// use pic18::FirmwareImage;
    ///
    /// let img = FirmwareImage::from_hex(":040000000CEF00F011\n:00000001FF\n").unwrap();
    /// assert_eq!(&img.flash[..4], &[0x0C, 0xEF, 0x00, 0xF0]);
    /// assert_eq!(img.flash_end, 4);
    /// ```
    pub fn from_hex(text: &str) -> Result<Self, HexError> {
        let mut img = Self::erased();
        let mut config = CONFIG_ERASED;
        let mut have_config = false;
        let mut eeprom = vec![0xFF; EEPROM_SIZE];
        let mut have_eeprom = false;
        let mut base: u32 = 0;
        for (idx, raw) in text.lines().enumerate() {
            let line = idx + 1;
            let rec = raw.trim();
            if rec.is_empty() {
                continue;
            }
            let body = rec.strip_prefix(':').ok_or(HexError::Syntax { line })?;
            let bytes = hex_bytes(body).ok_or(HexError::Syntax { line })?;
            if bytes.len() < 5 {
                return Err(HexError::Length { line });
            }
            let count = usize::from(bytes[0]);
            if bytes.len() != count + 5 {
                return Err(HexError::Length { line });
            }
            if bytes.iter().fold(0u8, |s, &b| s.wrapping_add(b)) != 0 {
                return Err(HexError::Checksum { line });
            }
            let offset = u32::from(u16::from_be_bytes([bytes[1], bytes[2]]));
            let data = &bytes[4..4 + count];
            match bytes[3] {
                0x00 => {
                    for (i, &b) in data.iter().enumerate() {
                        let addr = base + offset + u32::try_from(i).unwrap_or(0);
                        let a = addr as usize;
                        match addr {
                            _ if a < FLASH_SIZE => {
                                img.flash[a] = b;
                                img.flash_end = img.flash_end.max(a + 1);
                            }
                            ID_BASE..0x20_0008 => img.id[(addr - ID_BASE) as usize] = b,
                            CONFIG_BASE..0x30_000E => {
                                config[(addr - CONFIG_BASE) as usize] = b;
                                have_config = true;
                            }
                            EEPROM_HEX_BASE..0xF0_0100 => {
                                eeprom[(addr - EEPROM_HEX_BASE) as usize] = b;
                                have_eeprom = true;
                            }
                            _ => return Err(HexError::Address { line, addr }),
                        }
                    }
                }
                0x01 => break,
                0x02 if count == 2 => {
                    base = u32::from(u16::from_be_bytes([data[0], data[1]])) << 4;
                }
                0x04 if count == 2 => {
                    base = u32::from(u16::from_be_bytes([data[0], data[1]])) << 16;
                }
                0x03 | 0x05 => {}
                _ => return Err(HexError::Syntax { line }),
            }
        }
        img.config = have_config.then_some(ConfigWords { bytes: config });
        img.eeprom = have_eeprom.then_some(eeprom);
        Ok(img)
    }

    /// Builds an image from a flat program-memory dump starting at address 0.
    ///
    /// # Errors
    ///
    /// [`HexError::TooLarge`] if `bin` is larger than the 32 KB flash.
    pub fn from_bin(bin: &[u8]) -> Result<Self, HexError> {
        if bin.len() > FLASH_SIZE {
            return Err(HexError::TooLarge(bin.len()));
        }
        let mut img = Self::erased();
        img.flash[..bin.len()].copy_from_slice(bin);
        img.flash_end = bin.len();
        Ok(img)
    }
}
