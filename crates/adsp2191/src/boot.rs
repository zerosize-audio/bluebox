//! Functional model of the boot ROM kernel for EPROM boot (BMODE 001, HWR p14-16..14-26).
//!
//! The kernel reads the boot stream from boot memory space (`BMS`) through the board,
//! writes every block into internal memory, configures the EMI and SYSCR from the
//! stream's control word, and jumps to 0x000000 with the vector table at 0 (RMODE = 1).

use std::fmt;

use adsp219x::Core;

use crate::board::{Board, Space};
use crate::clock::{Clock, syscr};
use crate::emi::Emi;

/// Why boot failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BootError {
    /// A boot mode the model does not implement (UART, SPI, host).
    Unsupported(u8),
    /// A reserved block flag (HWR Table 14-6) at a stream byte offset.
    BadFlag {
        /// The flag word.
        flag: u16,
        /// Byte offset of the header.
        offset: u32,
    },
    /// No final DM block within the 4 MB boot space.
    Unterminated,
}

impl fmt::Display for BootError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(m) => write!(f, "boot mode {m:03b} is not modelled"),
            Self::BadFlag { flag, offset } => {
                write!(f, "reserved boot block flag {flag:#06x} at byte {offset}")
            }
            Self::Unterminated => f.write_str("boot stream has no final DM block"),
        }
    }
}

impl std::error::Error for BootError {}

/// What the boot ROM loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootReport {
    /// The control word bytes (wait states/clock/opmode, bus width).
    pub control: [u8; 2],
    /// Number of blocks processed.
    pub blocks: usize,
    /// Internal-memory words written.
    pub words: usize,
    /// Byte offset just past the final block.
    pub end: u32,
}

/// Highest boot-space byte offset the kernel will read before giving up.
const BOOT_SPACE: u32 = 1 << 22;

struct Stream<'a, B> {
    board: &'a mut B,
    bus16: bool,
}

impl<B: Board> Stream<'_, B> {
    /// Byte `i` of the stream.
    ///
    // ASSUMPTION(HWR Table 14-8): on a 16-bit boot device the stream is the
    // little-endian byte sequence of 16-bit words, starting at word 0 (whose low byte
    // holds the wait states), exactly as on the 8-bit device.
    fn byte(&mut self, i: u32) -> u8 {
        if self.bus16 {
            let w = self.board.ext_read(Space::Boot, i / 2);
            (w >> (8 * (i % 2))) as u8
        } else {
            self.board.ext_read(Space::Boot, i) as u8
        }
    }

    fn u16(&mut self, i: u32) -> u16 {
        u16::from(self.byte(i)) | u16::from(self.byte(i + 1)) << 8
    }
}

/// Runs the EPROM boot: loads the stream into `core`, configures `emi` and `clock`,
/// resets the core and points it at 0x000000.
///
/// Block layout (HWR p14-22..14-26, matching the stream in the flash): flag,
/// address bits 15:0, address bits 23:16, word count, all little-endian 16-bit; 24-bit
/// payload words take 4 bytes `[00, lo, mid, hi]` starting on a 4-byte boundary, 16-bit
/// payload words 2 bytes. The final DM block ends the stream.
///
/// # Errors
/// [`BootError::BadFlag`] for a reserved flag, [`BootError::Unterminated`] if no final
/// DM block appears within boot space.
pub fn eprom<B: Board>(
    board: &mut B,
    emi: &mut Emi,
    clock: &mut Clock,
    core: &mut Core,
) -> Result<BootReport, BootError> {
    let mut s = Stream {
        board,
        bus16: false,
    };
    let control = [s.byte(0), s.byte(1)];
    let bus16 = control[1] & 1 != 0;
    s.bus16 = bus16;
    let mut p = 2u32;
    let mut blocks = 0;
    let mut words = 0;
    loop {
        if p + 8 > BOOT_SPACE {
            return Err(BootError::Unterminated);
        }
        let header = p;
        let flag = s.u16(p);
        let addr = u32::from(s.u16(p + 2)) | u32::from(s.u16(p + 4) & 0xFF) << 16;
        let count = s.u16(p + 6);
        p += 8;
        if flag > 7 {
            return Err(BootError::BadFlag {
                flag,
                offset: header,
            });
        }
        let dm = flag & 1 != 0;
        let is_final = flag & 2 != 0;
        let zero = flag & 4 != 0;
        if !dm && !zero {
            p = p.next_multiple_of(4);
        }
        for k in 0..u32::from(count) {
            let a = (addr + k) as u16;
            let v = match (zero, dm) {
                (true, _) => 0,
                (false, true) => {
                    let v = u32::from(s.u16(p));
                    p += 2;
                    v
                }
                (false, false) => {
                    let v = u32::from(s.byte(p + 1))
                        | u32::from(s.byte(p + 2)) << 8
                        | u32::from(s.byte(p + 3)) << 16;
                    p += 4;
                    v
                }
            };
            // ASSUMPTION(HWR p5-7 "Internal Data Bus Exchange"): a 16-bit word loaded
            // into a 24-bit block lands in bits 23:8, as a DM-bus write would put it.
            let v = if dm && u32::from(a) < adsp219x::core::DM16_BASE {
                v << 8
            } else {
                v
            };
            core.write_mem(a, v);
            words += 1;
        }
        blocks += 1;
        if is_final && dm {
            break;
        }
    }
    // Control word (HWR Figures 14-2/14-3): wait states b2:0, clock divider b5:3,
    // OPMODE b6; bus width in the second byte.
    let c0 = u16::from(control[0]);
    emi.configure_boot(c0 & 7, (c0 >> 3) & 7, bus16);
    let mut sc = clock.syscr() | syscr::RMODE;
    if c0 & 0x40 != 0 {
        sc |= syscr::OPMODE;
    } else {
        sc &= !syscr::OPMODE;
    }
    clock.set_syscr(sc);
    core.reset();
    Ok(BootReport {
        control,
        blocks,
        words,
        end: p,
    })
}
