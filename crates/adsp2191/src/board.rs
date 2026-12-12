//! The board around the chip: external memory, boot memory and pins.
//!
//! The chip calls [`Board::hclk`] once per HCLK rising edge, before the peripherals
//! sample their inputs, with the [`Pins`] snapshot: the board writes the `*_in` fields
//! and reads the `*_out` fields the chip drove on the previous edge. External memory
//! accesses arrive one bus cycle at a time through [`Board::ext_read`] /
//! [`Board::ext_write`] at physical addresses (after EMI packing, HWR Figure 7-3).
//!
//! Two board-side helpers drive the pins at bit level: [`SpiMaster`] (an external SPI
//! master such as a microcontroller talking to SPI0) and [`TdmCodec`] (an external
//! codec mastering a SPORT's clock and frame sync in TDM).

use std::collections::VecDeque;

use crate::peripherals::Peripherals;

/// An external memory space, selected by `MS3–0`, `BMS` or `IOMS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Space {
    /// External memory bank 0–3 (`MSx`).
    Bank(u8),
    /// Boot memory space (`BMS`).
    Boot,
    /// External I/O space (`IOMS`, IO pages 8–255).
    Io,
}

/// Levels on one SPI port's pins.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct SpiPins {
    /// SCK driven by an external master.
    pub sck_in: bool,
    /// MOSI driven by an external master.
    pub mosi_in: bool,
    /// MISO driven by an external slave.
    pub miso_in: bool,
    /// SCK driven by the chip as master.
    pub sck_out: bool,
    /// MOSI driven by the chip as master.
    pub mosi_out: bool,
    /// MISO driven by the chip as slave.
    pub miso_out: bool,
    /// Whether the chip drives MISO (slave selected, `EMISO`-independent).
    pub miso_en: bool,
}

/// Levels on one SPORT's pins.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct SportPins {
    /// TCLK driven externally.
    pub tclk_in: bool,
    /// RCLK driven externally.
    pub rclk_in: bool,
    /// TFS driven externally.
    pub tfs_in: bool,
    /// RFS driven externally.
    pub rfs_in: bool,
    /// DR (serial data in).
    pub dr_in: bool,
    /// TCLK driven by the chip (internal clock).
    pub tclk_out: bool,
    /// RCLK driven by the chip.
    pub rclk_out: bool,
    /// TFS driven by the chip (internal frame sync, or multichannel data-valid).
    pub tfs_out: bool,
    /// RFS driven by the chip.
    pub rfs_out: bool,
    /// DT (serial data out).
    pub dt_out: bool,
    /// Whether DT is driven (false = three-state, e.g. a disabled TDM slot).
    pub dt_en: bool,
}

/// Every pin the peripherals see, for one HCLK edge.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pins {
    /// Index of this HCLK edge since reset.
    pub hclk: u64,
    /// Core cycle of this edge.
    pub cycle: u64,
    /// Levels driven onto PF0–15 from outside (only input pins are sampled).
    pub pf_in: u16,
    /// PF output levels driven by the chip.
    pub pf_out: u16,
    /// PF direction (1 = chip output).
    pub pf_dir: u16,
    /// Timer pins driven from outside (`WDTH_CAP` / `EXT_CLK` inputs).
    pub tmr_in: [bool; 3],
    /// Timer pins driven by the chip (`PWM_OUT`).
    pub tmr_out: [bool; 3],
    /// UART RXD.
    pub rxd: bool,
    /// UART TXD.
    pub txd: bool,
    /// SPI0 and SPI1.
    pub spi: [SpiPins; 2],
    /// SPORT0–2.
    pub sport: [SportPins; 3],
}

/// What surrounds the chip. Every method has an inert default.
pub trait Board {
    /// One read bus cycle at a physical address. For an 8-bit bus only bits 7:0 count.
    fn ext_read(&mut self, space: Space, phys: u32) -> u16 {
        let _ = (space, phys);
        0xFFFF
    }

    /// One write bus cycle at a physical address.
    fn ext_write(&mut self, space: Space, phys: u32, value: u16) {
        let _ = (space, phys, value);
    }

    /// Called on every HCLK rising edge, before the peripherals sample their inputs.
    fn hclk(&mut self, pins: &mut Pins) {
        let _ = pins;
    }

    /// Called when the chip applies HCLK edges in bulk during a quiet run
    /// ([`crate::Chip::run_quiet`]): `n` edges at core cycles `first`, `first + div`, …
    /// (`hclk` = the HCLK count before the first). A board may change the inputs of
    /// SPORT0 and SPI0 at these edges, ticking those ports itself as
    /// [`Peripherals::tick_hclk`] would; such ticks must not request interrupts (see
    /// [`crate::sport::Sport::quiet_clock_edges`], [`crate::spi::Spi::quiet_slave_edges`]).
    fn skipped_hclks(&mut self, first: u64, n: u64, div: u64, hclk: u64, periph: &mut Peripherals) {
        let _ = (first, n, div, hclk, periph);
    }

    /// Called before an external-memory or external-IO access made while the chip runs
    /// without per-edge work ([`crate::Chip::run_quiet`]): `cycle` is the core cycle of
    /// the access, for boards that keep their own time.
    fn at_cycle(&mut self, cycle: u64) {
        let _ = cycle;
    }
}

/// A board with nothing attached: reads float high, pins idle low.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullBoard;

impl Board for NullBoard {}

/// One chip-select-framed SPI message sent by [`SpiMaster`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpiMessage {
    /// Bytes sent on MOSI.
    pub mosi: Vec<u8>,
    /// Bytes read on MISO (filled in as the message is clocked).
    pub miso: Vec<u8>,
}

/// An external SPI master driving SCK, MOSI and a slave-select PF pin, bit by bit.
///
/// Timing is in HCLK edges: `half` edges per SCK phase, plus `gap` edges of chip
/// select set-up before the first edge and hold after the last.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct SpiMaster {
    /// Which SPI port.
    pub port: usize,
    /// PF pin used as the slave select.
    pub ss_pf: u8,
    /// The master's clock polarity (SCK idle level at the master).
    pub cpol: bool,
    /// The master's clock phase. Inverting SCK on the way does not change which edge
    /// is first, so the chip must use the same CPHA and the opposite CPOL.
    pub cpha: bool,
    /// The board inverts SCK between master and chip.
    pub invert_sck: bool,
    /// The board inverts MOSI between master and chip (the master then sends the
    /// complement of what the chip receives).
    pub invert_mosi: bool,
    /// HCLK edges per SCK half period.
    pub half: u32,
    /// HCLK edges between select and first edge, and after the last edge.
    pub gap: u32,
    queue: VecDeque<SpiMessage>,
    done: Vec<SpiMessage>,
    cur: Option<(SpiMessage, u32)>,
    timer: u32,
}

impl SpiMaster {
    /// An idle master for `port`, selecting through PF`ss_pf`.
    #[must_use]
    pub const fn new(port: usize, ss_pf: u8, half: u32) -> Self {
        Self {
            port,
            ss_pf,
            cpol: false,
            cpha: false,
            invert_sck: false,
            invert_mosi: false,
            half,
            gap: half,
            queue: VecDeque::new(),
            done: Vec::new(),
            cur: None,
            timer: 0,
        }
    }

    /// Queues a message.
    pub fn send(&mut self, bytes: &[u8]) {
        self.queue.push_back(SpiMessage {
            mosi: bytes.to_vec(),
            miso: Vec::new(),
        });
    }

    /// Whether every queued message has been clocked out.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.cur.is_none() && self.queue.is_empty()
    }

    /// Takes the completed messages.
    pub fn take_done(&mut self) -> Vec<SpiMessage> {
        std::mem::take(&mut self.done)
    }

    /// Drives the pins for one HCLK edge.
    ///
    /// # Panics
    /// Never: the `expect`s guard a message known to be in progress.
    ///
    /// A message runs through `phase` steps: 0 = select set-up, then two steps per bit
    /// (leading and trailing SCK edge), then a hold step and deselect.
    pub fn hclk(&mut self, pins: &mut Pins) {
        let ss_bit = 1u16 << self.ss_pf;
        if self.cur.is_none() {
            pins.pf_in |= ss_bit;
            self.set_sck(pins, self.cpol);
            if let Some(m) = self.queue.pop_front() {
                self.cur = Some((m, 0));
                self.timer = self.gap;
                pins.pf_in &= !ss_bit;
                self.drive_first(pins);
            }
            return;
        }
        if self.timer > 0 {
            self.timer -= 1;
            return;
        }
        let Some((msg, step)) = self.cur.as_mut() else {
            return;
        };
        let bits = msg.mosi.len() as u32 * 8;
        let s = *step;
        *step += 1;
        if s >= bits * 2 {
            // Hold done: deselect.
            pins.pf_in |= ss_bit;
            let (m, _) = self.cur.take().expect("invariant: current message");
            self.done.push(m);
            self.timer = self.gap;
            return;
        }
        let bit = s / 2;
        let leading = s % 2 == 0;
        let level = if leading { !self.cpol } else { self.cpol };
        // Sample MISO on the sampling edge: leading for CPHA=0, trailing for CPHA=1.
        let sample = leading != self.cpha;
        let (msg, _) = self.cur.as_mut().expect("invariant: current message");
        if sample {
            let byte = (bit / 8) as usize;
            if msg.miso.len() <= byte {
                msg.miso.push(0);
            }
            let miso = pins.spi[self.port].miso_out;
            msg.miso[byte] = (msg.miso[byte] << 1) | u8::from(miso);
        } else {
            // Drive edge: CPHA=0 drives the next bit on the trailing edge, CPHA=1 drives
            // the current bit on the leading edge.
            let next = if self.cpha { bit } else { bit + 1 };
            if next < bits {
                let b = (msg.mosi[(next / 8) as usize] >> (7 - next % 8)) & 1 != 0;
                pins.spi[self.port].mosi_in = b ^ self.invert_mosi;
            }
        }
        self.set_sck(pins, level);
        self.timer = if s + 1 == bits * 2 {
            self.gap
        } else {
            self.half - 1
        };
    }

    fn drive_first(&self, pins: &mut Pins) {
        if let Some((m, _)) = &self.cur
            && !self.cpha
            && let Some(&b) = m.mosi.first()
        {
            pins.spi[self.port].mosi_in = (b >> 7 != 0) ^ self.invert_mosi;
        }
    }

    const fn set_sck(&self, pins: &mut Pins, level: bool) {
        pins.spi[self.port].sck_in = level ^ self.invert_sck;
    }
}

/// An external codec mastering a SPORT's serial clock and frame sync in TDM.
///
/// Each frame is `slots × slot_bits` serial clocks; the frame sync is one clock wide,
/// asserted for the clock before the first bit (early) or with it (late). Data and
/// frame sync change on the falling SCLK edge and DT is sampled on the rising edge (or
/// the other way round with `drive_rising`), MSB first.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct TdmCodec {
    /// Which SPORT.
    pub port: usize,
    /// Slots per frame.
    pub slots: u32,
    /// Bits per slot.
    pub slot_bits: u32,
    /// HCLK edges per SCLK half period.
    pub half: u32,
    /// Frame sync one clock early.
    pub early_fs: bool,
    /// Drive the frame sync onto TFS as well as RFS.
    pub drive_tfs: bool,
    /// Drive DR/FS on rising SCLK and sample DT on falling.
    pub drive_rising: bool,
    /// Per-frame slot words the codec sends to the chip (DR), right-aligned.
    pub tx_frames: VecDeque<Vec<u32>>,
    /// Frames captured from the chip's DT.
    pub rx_frames: Vec<Vec<u32>>,
    edge: u32,
    level: bool,
    bit: u32,
    cur_tx: Vec<u32>,
    cur_rx: Vec<u32>,
    started: bool,
}

impl TdmCodec {
    /// A codec for `port` with the given frame shape.
    #[must_use]
    pub const fn new(port: usize, slots: u32, slot_bits: u32, half: u32) -> Self {
        Self {
            port,
            slots,
            slot_bits,
            half,
            early_fs: false,
            drive_tfs: true,
            drive_rising: false,
            tx_frames: VecDeque::new(),
            rx_frames: Vec::new(),
            edge: 0,
            level: false,
            bit: 0,
            cur_tx: Vec::new(),
            cur_rx: Vec::new(),
            started: false,
        }
    }

    fn frame_bits(&self) -> u32 {
        self.slots * self.slot_bits
    }

    /// Drives SCLK/FS/DR for one HCLK edge and samples DT on rising SCLK.
    pub fn hclk(&mut self, pins: &mut Pins) {
        if self.edge > 0 {
            self.edge -= 1;
            return;
        }
        self.edge = self.half - 1;
        self.level = !self.level;
        let p = &mut pins.sport[self.port];
        p.tclk_in = self.level;
        p.rclk_in = self.level;
        let n = self.frame_bits();
        // A free-running clock starts low, so the first edge is rising.
        if self.level ^ self.drive_rising {
            // Rising: sample DT for the current bit.
            if self.started {
                let slot = (self.bit / self.slot_bits) as usize;
                let dt = p.dt_en && p.dt_out;
                if let Some(w) = self.cur_rx.get_mut(slot) {
                    *w = (*w << 1) | u32::from(dt);
                }
            }
        } else {
            // Falling: advance to the next bit, drive DR and FS.
            if self.started {
                self.bit += 1;
            }
            if !self.started || self.bit == n {
                if self.started {
                    self.rx_frames.push(std::mem::take(&mut self.cur_rx));
                }
                self.started = true;
                self.bit = 0;
                self.cur_tx = self
                    .tx_frames
                    .pop_front()
                    .unwrap_or_else(|| vec![0; self.slots as usize]);
                self.cur_rx = vec![0; self.slots as usize];
            }
            let slot = (self.bit / self.slot_bits) as usize;
            let k = self.slot_bits - 1 - self.bit % self.slot_bits;
            p.dr_in = self.cur_tx.get(slot).is_some_and(|w| (w >> k) & 1 != 0);
            let fs = if self.early_fs {
                self.bit == n - 1
            } else {
                self.bit == 0
            };
            p.rfs_in = fs;
            if self.drive_tfs {
                p.tfs_in = fs;
            }
        }
    }
}

/// A board consisting of just an SPI master on the chip's pins.
impl Board for SpiMaster {
    fn hclk(&mut self, pins: &mut Pins) {
        Self::hclk(self, pins);
    }
}

/// A board consisting of just a TDM codec on the chip's pins.
impl Board for TdmCodec {
    fn hclk(&mut self, pins: &mut Pins) {
        Self::hclk(self, pins);
    }
}
