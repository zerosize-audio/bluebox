//! The DSP's 256K × 8 parallel boot flash.
//!
//! The part sits on the DSP's boot-memory select (CE), read strobe (OE) and write
//! strobe (WE), so the DSP can reprogram it in place: the PIC streams OS images and
//! program data to the DSP, and the DSP burns them.
//!
//! The part number is not known. Two command-set families are modelled
//! ([`FlashFamily`]); both use the `AA`/`55` unlock cycles at `5555`/`2AAA`:
//!
//! * **Page write** (Atmel AT29-class, the default): after `AA 55 A0` the bytes of one
//!   page are loaded back to back; when no write follows within the byte-load window
//!   the page is erased and programmed as a whole. `AA 55 80 AA 55 10` erases the chip,
//!   `AA 55 80 AA 55 20` disables software data protection, `AA 55 90` / `AA 55 F0`
//!   enter and leave product identification.
//! * **Byte program** (JEDEC/AMD/SST): `AA 55 A0` then one byte; sector (`… 30`),
//!   block (`… 50`) and chip (`… 10`) erase after `AA 55 80 AA 55`; `F0` resets.
//!
//! ASSUMPTION: the default follows the DSP OS's own command stream: when it stores a
//! program it sends one `AA 55 A0` prefix followed by a run of consecutive bytes,
//! which only the page-write family accepts.
//!
//! Command addresses are compared under [`FlashParams::unlock_mask`] (A10–A0 by
//! default), so the AMD (555/2AA) and SST/Atmel (5555/2AAA) spellings are both
//! accepted. While an operation runs, reads return the status byte: DQ7 = complement
//! of the last written bit 7 (0 while erasing), DQ6 toggles on every read.

use std::io;
use std::path::Path;

use crate::time::Time;

/// Flash size in bytes.
pub const FLASH_SIZE: usize = 256 * 1024;
/// [`FLASH_SIZE`] as an address.
const SIZE32: u32 = 256 * 1024;

/// How the array is divided into erase sectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectorMap {
    /// Equal sectors of the given size in bytes (a power of two).
    Uniform(u32),
    /// AMD bottom-boot layout: 16K, 8K, 8K, 32K, then 64K sectors.
    BottomBoot,
    /// AMD top-boot layout: 64K sectors, then 32K, 8K, 8K, 16K at the top.
    TopBoot,
}

impl SectorMap {
    /// `(start, length)` of the sector holding `addr`.
    #[must_use]
    pub fn sector(self, addr: u32) -> (u32, u32) {
        let a = addr % SIZE32;
        let table: &[(u32, u32)] = match self {
            Self::Uniform(size) => {
                let start = a & !(size - 1);
                return (start, size);
            }
            Self::BottomBoot => &[
                (0x0_0000, 0x4000),
                (0x0_4000, 0x2000),
                (0x0_6000, 0x2000),
                (0x0_8000, 0x8000),
                (0x1_0000, 0x1_0000),
                (0x2_0000, 0x1_0000),
                (0x3_0000, 0x1_0000),
            ],
            Self::TopBoot => &[
                (0x0_0000, 0x1_0000),
                (0x1_0000, 0x1_0000),
                (0x2_0000, 0x1_0000),
                (0x3_0000, 0x8000),
                (0x3_8000, 0x2000),
                (0x3_A000, 0x2000),
                (0x3_C000, 0x4000),
            ],
        };
        table
            .iter()
            .copied()
            .find(|&(s, l)| (s..s + l).contains(&a))
            .unwrap_or((0, SIZE32))
    }
}

/// Command-set family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashFamily {
    /// Page-mode programming with software data protection (AT29-class).
    PageWrite {
        /// Page (sector) size in bytes.
        page: u32,
        /// A page load ends when no write follows within this time.
        byte_load_window: Time,
        /// Erase-and-program time of one page.
        page_write: Time,
    },
    /// Byte programming with separate erase commands (JEDEC/AMD/SST).
    ByteProgram,
}

/// Flash timing and identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashParams {
    /// Command set.
    pub family: FlashFamily,
    /// Byte program time.
    pub byte_program: Time,
    /// Sector erase time.
    pub sector_erase: Time,
    /// Block (64 KB) erase time.
    pub block_erase: Time,
    /// Chip erase time.
    pub chip_erase: Time,
    /// Sector layout.
    pub sectors: SectorMap,
    /// Address bits compared in command cycles.
    pub unlock_mask: u32,
    /// Autoselect manufacturer and device codes.
    pub id: [u8; 2],
}

impl Default for FlashParams {
    // ASSUMPTION: AT29LV020-class page write: 256-byte pages, 150 µs byte-load window
    // (the data sheet maximum), 10 ms page write (half the 20 ms maximum; no typical
    // figure is given), 20 ms chip erase. The byte-program family's figures are
    // SST39VF020 typicals (14 µs byte, 18 ms sector/block, 70 ms chip).
    fn default() -> Self {
        Self {
            family: FlashFamily::PageWrite {
                page: 256,
                byte_load_window: Time::from_us(150.0),
                page_write: Time::from_ms(10.0),
            },
            byte_program: Time::from_us(14.0),
            sector_erase: Time::from_ms(18.0),
            block_erase: Time::from_ms(18.0),
            chip_erase: Time::from_ms(70.0),
            sectors: SectorMap::Uniform(0x1000),
            unlock_mask: 0x7FF,
            id: [0x1F, 0xBA],
        }
    }
}

/// A program or erase operation the flash performed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashOpKind {
    /// One byte programmed: `(address, data written, resulting byte)`.
    Program {
        /// Byte address.
        addr: u32,
        /// Data in the program command.
        data: u8,
    },
    /// A sector or block erase.
    Erase {
        /// First byte.
        start: u32,
        /// Length in bytes.
        len: u32,
    },
    /// A page erased and programmed as a whole.
    PageWrite {
        /// First byte of the page.
        start: u32,
        /// Bytes loaded.
        loaded: u32,
    },
    /// The whole array erased.
    ChipErase,
}

/// A timed flash operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashOp {
    /// Command completion (start of the operation).
    pub t: Time,
    /// When the part became ready again.
    pub done: Time,
    /// What was done.
    pub kind: FlashOpKind,
}

/// One bus write cycle seen by the flash (for protocol analysis).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashWrite {
    /// Time.
    pub t: Time,
    /// Byte address.
    pub addr: u32,
    /// Data.
    pub data: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Read,
    Unlock1,
    Unlock2,
    Program,
    EraseSetup,
    EraseUnlock1,
    EraseUnlock2,
    Autoselect,
    /// Loading the bytes of one page.
    PageLoad {
        last: Time,
    },
    Busy {
        until: Time,
        erase: bool,
    },
}

/// Counters of the flash's activity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlashStats {
    /// Read cycles.
    pub reads: u64,
    /// Write cycles (command or data).
    pub writes: u64,
    /// Bytes programmed.
    pub programs: u64,
    /// Sector/block erases.
    pub erases: u64,
    /// Chip erases.
    pub chip_erases: u64,
    /// Pages written (page-write family).
    pub pages: u64,
    /// Status reads while busy.
    pub status_reads: u64,
    /// Writes that broke a command sequence.
    pub bad_sequences: u64,
    /// Programs that tried to turn a 0 bit into 1.
    pub zero_to_one: u64,
}

/// The flash array and its command state machine.
#[derive(Debug, Clone)]
pub struct Flash {
    mem: Vec<u8>,
    params: FlashParams,
    state: State,
    pending: Option<FlashOpKind>,
    toggle: bool,
    /// Counters.
    pub stats: FlashStats,
    ops: Vec<FlashOp>,
    writes: Vec<FlashWrite>,
    log_limit: usize,
    dirty: bool,
    /// Page being loaded: `(start, bytes)`.
    page: Option<(u32, Vec<Option<u8>>)>,
    /// Software data protection active (page-write family).
    sdp: bool,
    /// Last byte written (for DQ7 polling).
    last_data: u8,
}

/// Where the DSP firmware keeps the waves of oscillators 3 and 4.
const WAVES: usize = 0x1_0000;
/// How many waves there are.
pub const WAVE_COUNT: usize = 128;
/// Bytes of a wave: 128 16-bit samples, low byte first.
pub const WAVE_LEN: usize = 256;

/// The boot image `image`, erased up to the waves, then `samples` of every wave (0–127).
/// An image that reaches into the waves is returned as it is.
#[must_use]
pub fn with_waves(image: &[u8], samples: impl Fn(u8) -> [i16; WAVE_LEN / 2]) -> Vec<u8> {
    let mut mem = image.to_vec();
    if mem.len() > WAVES {
        return mem;
    }
    mem.resize(WAVES, 0xFF);
    for n in (0u8..).take(WAVE_COUNT) {
        mem.extend(samples(n).iter().flat_map(|s| s.to_le_bytes()));
    }
    mem
}

impl Flash {
    /// A flash holding `image` from offset 0, erased (0xFF) elsewhere.
    ///
    /// # Panics
    /// If `image` is larger than the flash.
    #[must_use]
    pub fn with_image(image: &[u8], params: FlashParams) -> Self {
        assert!(image.len() <= FLASH_SIZE, "image larger than the flash");
        let mut mem = vec![0xFF; FLASH_SIZE];
        mem[..image.len()].copy_from_slice(image);
        Self::from_contents(mem, params)
    }

    /// A flash with the given full contents.
    ///
    /// # Panics
    /// If `mem` is not [`FLASH_SIZE`] bytes.
    #[must_use]
    pub fn from_contents(mem: Vec<u8>, params: FlashParams) -> Self {
        assert_eq!(mem.len(), FLASH_SIZE, "flash contents must be 256 KB");
        Self {
            mem,
            params,
            state: State::Read,
            pending: None,
            toggle: false,
            stats: FlashStats::default(),
            ops: Vec::new(),
            writes: Vec::new(),
            log_limit: 1 << 16,
            dirty: false,
            page: None,
            // AT29 parts ship with data protection off; the first `AA 55 A0` enables it.
            sdp: false,
            last_data: 0xFF,
        }
    }

    /// Loads the contents from `path` if it holds a 256 KB image, else uses `image`.
    ///
    /// # Errors
    /// I/O errors other than "not found".
    pub fn load_or(path: &Path, image: &[u8], params: FlashParams) -> io::Result<Self> {
        match std::fs::read(path) {
            Ok(mem) if mem.len() == FLASH_SIZE => Ok(Self::from_contents(mem, params)),
            Ok(_) => Ok(Self::with_image(image, params)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::with_image(image, params)),
            Err(e) => Err(e),
        }
    }

    /// Writes the array to `path`.
    ///
    /// # Errors
    /// I/O errors.
    pub fn save(&mut self, path: &Path) -> io::Result<()> {
        std::fs::write(path, &self.mem)?;
        self.dirty = false;
        Ok(())
    }

    /// Timing and identity.
    #[must_use]
    pub const fn params(&self) -> FlashParams {
        self.params
    }

    /// Sets how many operations and write cycles are kept in the logs.
    pub const fn set_log_limit(&mut self, n: usize) {
        self.log_limit = n;
    }

    /// The array (as stored; an operation in progress is applied when it completes).
    #[must_use]
    pub fn contents(&self) -> &[u8] {
        &self.mem
    }

    /// Whether the array changed since it was loaded or saved.
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Completed and running operations, oldest first.
    #[must_use]
    pub fn ops(&self) -> &[FlashOp] {
        &self.ops
    }

    /// The first write cycles seen (command sequences and data).
    #[must_use]
    pub fn writes(&self) -> &[FlashWrite] {
        &self.writes
    }

    /// Whether an operation is running at `now`.
    pub fn busy(&mut self, now: Time) -> bool {
        self.settle(now);
        matches!(self.state, State::Busy { .. } | State::PageLoad { .. })
    }

    /// Software data protection state (page-write family).
    #[must_use]
    pub const fn data_protection(&self) -> bool {
        self.sdp
    }

    fn page_params(&self) -> Option<(u32, Time, Time)> {
        match self.params.family {
            FlashFamily::PageWrite {
                page,
                byte_load_window,
                page_write,
            } => Some((page, byte_load_window, page_write)),
            FlashFamily::ByteProgram => None,
        }
    }

    fn settle(&mut self, now: Time) {
        if let State::PageLoad { last } = self.state
            && let Some((_, window, write)) = self.page_params()
            && now > last + window
        {
            let (start, bytes) = self.page.take().unwrap_or_default();
            let loaded = u32::try_from(bytes.iter().flatten().count()).unwrap_or(u32::MAX);
            let t = last + window;
            self.page = Some((start, bytes));
            self.start(t, FlashOpKind::PageWrite { start, loaded }, write);
        }
        if let State::Busy { until, .. } = self.state
            && now >= until
        {
            if let Some(op) = self.pending.take() {
                self.apply(op);
            }
            self.state = State::Read;
        }
    }

    fn apply(&mut self, op: FlashOpKind) {
        self.dirty = true;
        match op {
            FlashOpKind::Program { addr, data } => {
                let cell = &mut self.mem[addr as usize % FLASH_SIZE];
                if data & !*cell != 0 {
                    self.stats.zero_to_one += 1;
                }
                *cell &= data;
            }
            FlashOpKind::Erase { start, len } => {
                self.mem[start as usize..(start + len) as usize].fill(0xFF);
            }
            FlashOpKind::PageWrite { start, .. } => {
                // ASSUMPTION: bytes of the page that were not loaded read back erased.
                if let Some((_, bytes)) = self.page.take() {
                    let base = start as usize;
                    for (i, b) in bytes.into_iter().enumerate() {
                        self.mem[(base + i) % FLASH_SIZE] = b.unwrap_or(0xFF);
                    }
                }
            }
            FlashOpKind::ChipErase => self.mem.fill(0xFF),
        }
    }

    /// A read cycle at byte address `addr`.
    pub fn read(&mut self, addr: u32, now: Time) -> u8 {
        self.stats.reads += 1;
        self.settle(now);
        match self.state {
            State::Busy { erase, .. } => {
                self.stats.status_reads += 1;
                self.toggle = !self.toggle;
                let dq7 = !erase && self.last_data & 0x80 == 0;
                u8::from(dq7) << 7 | u8::from(self.toggle) << 6 | u8::from(erase) << 3
            }
            State::Autoselect => match addr & 0xFF {
                0 => self.params.id[0],
                1 => self.params.id[1],
                _ => 0,
            },
            _ => self.mem[addr as usize % FLASH_SIZE],
        }
    }

    fn start(&mut self, now: Time, kind: FlashOpKind, dur: Time) {
        let erase = matches!(kind, FlashOpKind::Erase { .. } | FlashOpKind::ChipErase);
        self.state = State::Busy {
            until: now + dur,
            erase,
        };
        self.pending = Some(kind);
        match kind {
            FlashOpKind::Program { .. } => self.stats.programs += 1,
            FlashOpKind::PageWrite { loaded, .. } => {
                self.stats.programs += u64::from(loaded);
                self.stats.pages += 1;
            }
            FlashOpKind::Erase { .. } => self.stats.erases += 1,
            FlashOpKind::ChipErase => self.stats.chip_erases += 1,
        }
        if self.ops.len() < self.log_limit {
            self.ops.push(FlashOp {
                t: now,
                done: now + dur,
                kind,
            });
        }
    }

    fn load(&mut self, addr: u32, data: u8, now: Time) {
        let Some((page, ..)) = self.page_params() else {
            return;
        };
        let start = addr & !(page - 1);
        match &mut self.page {
            Some((s, bytes)) if *s == start => {
                bytes[(addr - start) as usize] = Some(data);
            }
            Some(_) => {
                // ASSUMPTION: a write outside the page being loaded is ignored.
                self.stats.bad_sequences += 1;
                return;
            }
            None => {
                let mut bytes = vec![None; page as usize];
                bytes[(addr - start) as usize] = Some(data);
                self.page = Some((start, bytes));
            }
        }
        self.last_data = data;
        self.state = State::PageLoad { last: now };
    }

    /// A write cycle of `data` at byte address `addr`.
    pub fn write(&mut self, addr: u32, data: u8, now: Time) {
        self.stats.writes += 1;
        self.settle(now);
        if self.writes.len() < self.log_limit {
            self.writes.push(FlashWrite { t: now, addr, data });
        }
        let a = addr & self.params.unlock_mask;
        let (u1, u2) = (
            0x555 & self.params.unlock_mask,
            0x2AA & self.params.unlock_mask,
        );
        let addr = addr % SIZE32;
        let paged = self.page_params().is_some();
        self.state = match (self.state, a, data) {
            (State::Busy { .. }, ..) => return,
            (State::PageLoad { .. }, ..) => {
                self.load(addr, data, now);
                return;
            }
            (State::Read | State::Autoselect, x, 0xAA) if x == u1 => State::Unlock1,
            (State::Unlock1, x, 0x55) if x == u2 => State::Unlock2,
            (State::Unlock2, x, 0xA0) if x == u1 && paged => {
                self.sdp = true;
                self.page = None;
                State::Program
            }
            (State::Unlock2, x, 0xA0) if x == u1 => State::Program,
            (State::Unlock2, x, 0x80) if x == u1 => State::EraseSetup,
            (State::Unlock2, x, 0x90) if x == u1 => State::Autoselect,
            (State::Unlock2, x, 0xF0) if x == u1 => State::Read,
            (_, _, 0xF0) if !paged => State::Read,
            (State::Program, ..) if paged => {
                self.load(addr, data, now);
                return;
            }
            (State::Program, ..) => {
                self.last_data = data;
                let p = self.params.byte_program;
                self.start(now, FlashOpKind::Program { addr, data }, p);
                return;
            }
            (State::EraseSetup, x, 0xAA) if x == u1 => State::EraseUnlock1,
            (State::EraseUnlock1, x, 0x55) if x == u2 => State::EraseUnlock2,
            (State::EraseUnlock2, x, 0x20) if x == u1 && paged => {
                self.sdp = false;
                State::Read
            }
            (State::EraseUnlock2, _, 0x30) if !paged => {
                let (start, len) = self.params.sectors.sector(addr);
                let d = self.params.sector_erase;
                self.start(now, FlashOpKind::Erase { start, len }, d);
                return;
            }
            (State::EraseUnlock2, _, 0x50) if !paged => {
                let start = addr & !0xFFFF;
                let d = self.params.block_erase;
                self.start(
                    now,
                    FlashOpKind::Erase {
                        start,
                        len: 0x1_0000,
                    },
                    d,
                );
                return;
            }
            (State::EraseUnlock2, x, 0x10) if x == u1 => {
                let d = self.params.chip_erase;
                self.start(now, FlashOpKind::ChipErase, d);
                return;
            }
            (State::Read, ..) if paged && !self.sdp => {
                // Without data protection a plain write starts a page load.
                self.load(addr, data, now);
                return;
            }
            _ => {
                // A stray write or a broken sequence: back to reading the array.
                self.stats.bad_sequences += 1;
                State::Read
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sector_maps() {
        assert_eq!(SectorMap::Uniform(0x1000).sector(0x1234), (0x1000, 0x1000));
        assert_eq!(SectorMap::BottomBoot.sector(0x5000), (0x4000, 0x2000));
        assert_eq!(SectorMap::TopBoot.sector(0x3_B000), (0x3_A000, 0x2000));
    }
}
