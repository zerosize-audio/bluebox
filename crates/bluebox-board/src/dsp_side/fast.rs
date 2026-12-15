//! The DSP at transaction level (fast engine).
//!
//! The core executes whole instructions ([`adsp219x::core::Core::run_fast`]) and the
//! peripherals are brought up to date only when the core touches them or when
//! something must happen at a known time. The core stops only where an interrupt
//! request it can recognise may rise: it reports its interrupt mask (`IMASK`,
//! `ICNTL.GIE`) whenever that changes ([`Bus::fast_mask`]), and requests it cannot
//! recognise are latched at the next stop instead, before the mask widens to cover
//! them or IRPTL is read or written. Every other moment is applied in order when the
//! core next stops or touches the peripheral concerned:
//!
//! * **SPORT0** runs a word at a time ([`WordPort`]) on the codec's frame grid: each
//!   frame drives channel `c` at MCLK phase 32·c, completes its received word at phase
//!   32·c + 31 and raises the next frame sync at phase 511. Words go to and come from
//!   the codec's frame-level model ([`crate::codec_side::CodecSide::tx_channel`]).
//!   The core stops where the transmit shifter may take the buffered word (with the
//!   transmit interrupt), and at received words only while the receive interrupt can
//!   be taken (the firmware masks it and services the port from the transmit
//!   interrupt).
//! * **SPI0** exchanges whole bytes with the PIC ([`DspRunner::spi_word`]); the slave
//!   select is applied before the core touches SPI or the flags, at every stop and at
//!   the end of each run, and stops the core only where its edge may raise an
//!   interrupt request the core hears.
//! * **Timers** count HCLK edges in bulk; the core stops only at an edge where a timer
//!   may request an interrupt the core hears. Pin changes are applied with their exact
//!   times before the codec starts the frame that holds them (the voice board must
//!   have them first) or when the core next stops or touches the timers. While TMR2
//!   captures, the core also stops at each edge that sees a comparator change (the
//!   voice worker's comparator stream, which runs [`crate::pipeline::VOICE_DELAY`]
//!   frames late, is put on `COMPOUT` as it arrives).
//! * **Flags** follow the slave select and register writes; PF6/PF7 drive the range
//!   switches.
//! * The **PLL**: a write that changes the core clock re-anchors the cycle ↔ time map
//!   (at the bypass rate while the PLL locks).
//! * **PC samples** (the DSP's PC histogram) are taken where runs return to the board,
//!   at least [`crate::params::DspParams::pc_sample_cycles`] apart.
//!
//! Interrupt requests reach the core through the system interrupt controller at the
//! instruction boundary after the event (see the core's fast execution model for the
//! approximate cycle costs). DMA, the UART and SPORT1/2 are not followed.

use adsp219x::core::{Access, Bus, ExtRead, FastExit};
use adsp2191::Source;
use adsp2191::peripherals::Peripherals;
use adsp2191::sport::{TxEdge, WordPort};

use super::{DspRunner, DspSide, LogicNet, PF_STRAPS, TimerEdge};
use crate::pipeline::FrameClock;
use crate::time::{ClockDomain, Time};

/// The moments of a frame SPORT0 reacts to, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Moment {
    /// Driving edge starting channel `c`.
    Start(u16),
    /// Sampling edge completing channel `c`.
    Rx(u16),
    /// Sampling edge seeing the frame sync of the next frame.
    Sync,
}

/// MCLK phase (half periods from the frame start) of each moment.
const fn phase(m: Moment) -> u64 {
    match m {
        Moment::Start(c) => 32 * c as u64,
        Moment::Rx(c) => 32 * c as u64 + 31,
        Moment::Sync => 511,
    }
}

/// The moments of one frame, in order (16 channels).
const MOMENTS: [Moment; 33] = {
    let mut m = [Moment::Sync; 33];
    let mut c = 0;
    while c < 16 {
        #[allow(clippy::cast_possible_truncation)] // c < 16
        let ch = c as u16;
        m[2 * c] = Moment::Start(ch);
        m[2 * c + 1] = Moment::Rx(ch);
        c += 1;
    }
    m
};

/// What made the fast engine's DSP runs stop (counts since the engine started).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FastStats {
    /// Calls into the core ([`adsp219x::core::Core::run_fast`]): the run loop came back
    /// to the board (end of a run, a clock change, the PLL lock).
    pub runs: u64,
    /// Limits the core reached and the board moved on in place, by the event they were
    /// set for: a transmit word the SPORT0 interrupt may follow, a received word while
    /// the receive interrupt can be taken, a timer edge that may request an interrupt,
    /// a slave-select change, a comparator edge or the end of the known comparator
    /// stream (timer 2 capturing), the PLL lock; `other` for a limit the core reached
    /// before the planned stop (the end of a run).
    pub sport_tx: u64,
    /// See [`Self::sport_tx`].
    pub sport_rx: u64,
    /// See [`Self::sport_tx`].
    pub timer: u64,
    /// See [`Self::sport_tx`].
    pub select: u64,
    /// See [`Self::sport_tx`].
    pub comparator: u64,
    /// See [`Self::sport_tx`].
    pub lock: u64,
    /// See [`Self::sport_tx`].
    pub other: u64,
    /// Calls back from the core after an instruction that reached the bus.
    pub syncs: u64,
    /// Changes of the core's interrupt mask reported to the board.
    pub masks: u64,
}

/// The event a stop was planned for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cause {
    SportTx,
    SportRx,
    Timer,
    Select,
    Comparator,
    Lock,
    None,
}

/// The fast engine's state beside the chip.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub(super) struct FastDsp {
    pub(super) sport: WordPort,
    /// Core cycle `base` starts at `origin`; cycles run at `cclk`.
    base: u64,
    origin: Time,
    cclk: ClockDomain,
    /// HCLK edge `h0 + n` falls on core cycle `hc0 + n·div`.
    hc0: u64,
    h0: u64,
    div: u64,
    /// HCLK edges applied to the timers (absolute).
    th: u64,
    /// Every comparator edge up to this time is on `COMPOUT` (frame mode).
    cmp_known: Time,
    /// While nothing samples `COMPOUT`, the comparator stream is not waited for: the
    /// changes up to this time are dropped once something may sample it again.
    cmp_drop: Option<Time>,
    /// The codec frame grid followed (by epoch) and the next moment: frame, index.
    epoch: u64,
    grid: Option<FrameClock>,
    frame: u64,
    moment: usize,
    /// Half-period index of the drive edge at which a waiting transmit word is moved
    /// into the idle shifter.
    idle_refill: Option<u64>,
    /// Half-period indices at the transmitter's and receiver's enable.
    tx_en_edge: u64,
    rx_en_edge: u64,
    /// Interrupt source pulses not yet delivered.
    pulses: u16,
    /// Last evaluated peripheral interrupt source levels.
    src_levels: u16,
    /// The interrupt source levels may have changed since they were last delivered.
    src_dirty: bool,
    /// Bitmask of interrupt sources currently heard by `mask` under `periph.sic`.
    heard_mask: u16,
    /// Whether `heard_mask` must be recomputed from `periph.sic` and `mask`.
    heard_dirty: bool,
    /// Cached next core cycle at which a heard timer may raise an IRQ (`u64::MAX`: none).
    timer_stop_cycle: u64,
    /// Whether `timer_stop_cycle` must be recomputed.
    timer_stop_dirty: bool,
    /// Board time of the next SPORT0 moment or idle refill to apply (`Time::ZERO`:
    /// unknown).
    sport_due: Time,
    /// First core cycle at or after [`Self::sport_due`] (`0` when unknown, `u64::MAX`
    /// when `Time::MAX`).
    sport_due_cycle: u64,
    /// The next cycle at which the core must stop (cached), and whether it must be
    /// recomputed.
    stop: u64,
    stale: bool,
    /// The PLL finishes locking at this core cycle.
    lock_end: Option<u64>,
    /// PLLCTL and lock state the map was made for.
    pll: (u16, bool),
    /// Core cycles per drive edge (two MCLK half periods), rounded down.
    cycles_per_edge: u64,
    /// Cycle of the last PC sample.
    sampled_at: u64,
    /// The IRPTL bits the core can recognise ([`Bus::fast_mask`]).
    mask: u16,
    /// What [`Self::stop`] was planned for.
    cause: Cause,
    /// Slave-select changes pending when the last run returned.
    ss_left: usize,
    /// Verified DSP 3.5 SPORT0 TDM ISR at `0x00C0..=0x00D8` and `0x0FFE..=0x1023`.
    sport0_isr_state: u8,
    /// Cached `IRPTL` bit position (4..=15) for `Source::Sport0Tx` when mapped.
    sport0_tx_irq: u8,
    pub(super) stats: FastStats,
}

/// Exact 25-word SPORT0 TDM ISR at `0x00C0..=0x00D8` in DSP OS 3.5.
const SPORT0_ISR_35: [u32; 25] = [
    0x0C_0030, 0x0C_000C, 0x0D_030A, 0x10_002A, 0x40_0F05, 0x06_C031, 0x09_1019, 0x06_C08A,
    0x23_8A0F, 0x26_EA27, 0x18_00A4, 0x8F_790A, 0x2A_7AAA, 0x18_F311, 0xBF_790D, 0x8F_610A,
    0x06_D02A, 0x0D_0CA0, 0x00_0000, 0x0A_40F0, 0x09_0015, 0x06_D021, 0x0D_0CA0, 0x00_0000,
    0x0A_40F0,
];

/// Exact 38-word SPORT0 frame-swap tail at `0x0FFE..=0x1023` in DSP OS 3.5.
const SPORT0_SWAP_35: [u32; 38] = [
    0xBF_790E, 0x8F_611A, 0x06_D02A, 0x5F_6080, 0x8F_612A, 0x09_9012, 0x8F_613A, 0x09_9012,
    0x8F_614A, 0x09_9012, 0x8F_615A, 0x09_9012, 0x8F_616A, 0x09_9012, 0x8F_617A, 0x08_9002,
    0x5F_6081, 0x5F_6003, 0x0D_0CA0, 0x09_801E, 0x9F_618A, 0x09_801E, 0x9F_619A, 0x09_801E,
    0x9F_61AA, 0x09_801E, 0x9F_61BA, 0x09_801E, 0x9F_61CA, 0x09_801E, 0x9F_61DA, 0x09_801E,
    0x9F_61EA, 0x09_800E, 0x9F_61FA, 0x5F_6002, 0xBF_78CD, 0x0A_40F0,
];

#[inline]
const fn dag_inc(i: &mut u16, l: u16, b: u16) -> u16 {
    let cur = *i;
    let mut next = cur.wrapping_add(1);
    if l != 0 && (cur as u32) + 1 >= (b as u32) + (l as u32) {
        next = next.wrapping_sub(l);
    }
    *i = next;
    cur
}

impl FastDsp {
    fn time_of(&self, cycle: u64) -> Time {
        self.origin + self.cclk.time_of(cycle.saturating_sub(self.base))
    }

    fn set_sport_due(&mut self, t: Time) {
        self.sport_due = t;
        self.sport_due_cycle = if t == Time::ZERO {
            0
        } else if t == Time::MAX {
            u64::MAX
        } else {
            self.cycle_at(t)
        };
    }

    fn cycle_at(&self, t: Time) -> u64 {
        self.base
            + self
                .cclk
                .first_cycle_at_or_after(t.saturating_sub(self.origin))
    }

    /// Recomputes [`Self::heard_mask`] if stale.
    fn sync_heard(&mut self, sic: &adsp2191::sic::Sic) {
        if !self.heard_dirty {
            return;
        }
        self.heard_dirty = false;
        self.timer_stop_dirty = true;
        let mut h = 0u16;
        for s in Source::ALL {
            if sic
                .level(s)
                .is_some_and(|l| self.mask & (1 << (l + 4)) != 0)
            {
                h |= s.bit();
            }
        }
        self.heard_mask = h;
        self.sport0_tx_irq = sic.level(Source::Sport0Tx).map_or(0, |l| l + 4);
    }

    /// Whether the core could recognise a request from `src` now (requires
    /// [`Self::sync_heard`] first).
    #[inline]
    const fn heard(&self, src: Source) -> bool {
        self.heard_mask & src.bit() != 0
    }

    fn hclk_at(&self, cycle: u64) -> u64 {
        self.h0 + cycle.saturating_sub(self.hc0) / self.div
    }

    fn hclk_cycle(&self, h: u64) -> u64 {
        self.hc0 + (h - self.h0) * self.div
    }

    /// The first HCLK edge (absolute) whose cycle starts at or after board time `t`:
    /// the edge on which the timers first see an input change made at `t`.
    fn hclk_seeing(&self, t: Time) -> u64 {
        let c = self.cycle_at(t);
        self.h0 + c.saturating_sub(self.hc0).div_ceil(self.div)
    }

    /// Half-period index of moment `j` of frame `k`.
    fn index(grid: &FrameClock, k: u64, j: usize) -> u64 {
        grid.frame_edge(k) + phase(MOMENTS[j])
    }
}

/// The core's view of the board in fast execution.
struct FastBus<'a> {
    periph: &'a mut Peripherals,
    board: &'a mut DspSide,
    f: &'a mut FastDsp,
    cycle: u64,
    /// A register write changed the clock: stop after this instruction.
    pll_write: bool,
    /// The run ends at this cycle.
    end: u64,
}

impl FastBus<'_> {
    fn now(&self) -> Time {
        self.f.time_of(self.cycle)
    }
}

impl Bus for FastBus<'_> {
    fn ext_read(&mut self, addr: u32, access: Access) -> ExtRead {
        self.board.now = self.now();
        let div = self.periph.clock.hclk_div();
        self.periph.emi.read(self.board, addr, access, div)
    }

    fn ext_write(&mut self, addr: u32, value: u32, access: Access) -> u32 {
        self.board.now = self.now();
        let div = self.periph.clock.hclk_div();
        let now = self.cycle;
        self.periph
            .emi
            .write(self.board, addr, value, access, div, now)
    }

    fn io_read(&mut self, page: u8, addr: u16) -> u16 {
        match (page, addr) {
            (2, 0x200..=0x21A) => {
                // Reading a buffer changes nothing the stop depends on; the moments
                // applied on the way do (and mark it stale).
                if self.board.codec.epochs == self.f.epoch && self.cycle < self.f.sport_due_cycle {
                    return self.f.sport.read(addr - 0x200);
                }
                let t = self.now();
                self.board.now = t;
                catch_up_sport(self.f, self.periph, self.board, t);
                self.f.sport.read(addr - 0x200)
            }
            (5, 0x200..=0x217) => {
                timers_to(self.f, self.periph, self.board, self.cycle);
                self.f.src_dirty = true;
                self.f.timer_stop_dirty = true;
                self.periph.io_read(page, addr, self.cycle)
            }
            (8.., _) => self.periph.emi.io_read(self.board, page, addr),
            (4 | 6, _) => {
                // SPI and flags see the slave select, applied lazily only if pending.
                if self.board.ss.pending_len() > 0 {
                    let t = self.now();
                    self.board.now = t;
                    apply_select(self.f, self.periph, self.board, t);
                }
                // Only SPI RDBR reads (page 4, offset 4) clear RXS / alter interrupt sources.
                if page == 4 && matches!(addr, 0x004 | 0x204) {
                    self.f.src_dirty = true;
                }
                self.periph.io_read(page, addr, self.cycle)
            }
            _ => {
                self.f.src_dirty = true;
                self.periph.io_read(page, addr, self.cycle)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn io_write(&mut self, page: u8, addr: u16, value: u16) {
        let cycle = self.cycle;
        match (page, addr) {
            (2, 0x200..=0x21A) => {
                if addr == 0x202
                    && self.board.codec.epochs == self.f.epoch
                    && self.cycle < self.f.sport_due_cycle
                    && !self.f.stale
                    && !self.f.heard_dirty
                    && !self.f.timer_stop_dirty
                    && self.f.idle_refill.is_none()
                    && self.f.sport.tx_enabled()
                    && self.f.sport.tx_busy()
                {
                    let f = &mut *self.f;
                    let was_full = f.sport.tx_buf_full();
                    f.sport.write(2, value, cycle);
                    if !was_full
                        && f.sport.tx_buf_full()
                        && f.heard(Source::Sport0Tx)
                        && let Some(g) = f.grid
                        && let Some(i) = next_tx_refill(f, &g)
                    {
                        let c = f.cycle_at(g.edge_time(i));
                        if c < f.stop {
                            f.stop = c;
                            f.cause = Cause::SportTx;
                        }
                    }
                    return;
                }
                let t = self.now();
                self.board.now = t;
                catch_up_sport(self.f, self.periph, self.board, t);
                let f = &mut *self.f;
                if addr == 0x202
                    && !f.stale
                    && !f.heard_dirty
                    && !f.timer_stop_dirty
                    && f.idle_refill.is_none()
                    && f.sport.tx_enabled()
                {
                    // Steady-state TX FIFO write: only `tx_buf_full` / `idle_refill` can
                    // change, so update the SportTx deadline incrementally instead of
                    // recomputing timers, flags, SPI and comparator in `refresh_stop`.
                    let was_full = f.sport.tx_buf_full();
                    f.sport.write(2, value, cycle);
                    plan_idle_refill(f, t);
                    if (!was_full || f.idle_refill.is_some())
                        && f.sport.tx_buf_full()
                        && f.heard(Source::Sport0Tx)
                        && let Some(g) = f.grid
                    {
                        let edge = match (f.idle_refill, next_tx_refill(f, &g)) {
                            (Some(a), Some(b)) => Some(a.min(b)),
                            (a, b) => a.or(b),
                        };
                        if let Some(i) = edge {
                            let c = f.cycle_at(g.edge_time(i));
                            if c < f.stop {
                                f.stop = c;
                                f.cause = Cause::SportTx;
                            }
                        }
                    }
                    return;
                }
                let (was_tx, was_rx) = (f.sport.tx_enabled(), f.sport.rx_enabled());
                f.sport.write(addr - 0x200, value, cycle);
                let grid_index = |g: &Option<FrameClock>| {
                    g.map_or(0, |g| {
                        g.half.first_cycle_at_or_after(t.saturating_sub(g.origin))
                    })
                };
                if !was_tx && f.sport.tx_enabled() {
                    f.tx_en_edge = grid_index(&f.grid);
                }
                if !was_rx && f.sport.rx_enabled() {
                    f.rx_en_edge = grid_index(&f.grid);
                }
                if f.sport.take_enable_pulse() {
                    f.pulses |= Source::Sport0Tx.bit();
                }
                if addr == 0x202 {
                    plan_idle_refill(f, t);
                }
                f.stale = true;
            }
            (5, 0x200..=0x217) => {
                timers_to(self.f, self.periph, self.board, cycle);
                self.periph.io_write(page, addr, value, cycle);
                self.f.stale = true;
                self.f.src_dirty = true;
                self.f.timer_stop_dirty = true;
            }
            (6, 0x000..=0x00D) => {
                let t = self.now();
                self.board.now = t;
                apply_select(self.f, self.periph, self.board, t);
                self.periph.io_write(page, addr, value, cycle);
                update_flags(self.periph, self.board, t);
                self.f.src_dirty = true;
                self.f.stale = true;
            }
            (4 | 6, _) => {
                // Whether a select edge must stop the core depends on the SPI state.
                let t = self.now();
                self.board.now = t;
                apply_select(self.f, self.periph, self.board, t);
                self.periph.io_write(page, addr, value, cycle);
                self.f.src_dirty = true;
                self.f.stale = true;
            }
            (1, _) => {
                // The interrupt priorities decide which SPORT0 moments must stop the
                // core.
                self.periph.io_write(page, addr, value, cycle);
                self.f.heard_dirty = true;
                self.f.stale = true;
                self.f.src_dirty = true;
            }
            (0, 0x200..=0x204) => {
                self.periph.io_write(page, addr, value, cycle);
                self.f.src_dirty = true;
                let c = &self.periph.clock;
                if (c.read(0x200), c.locking()) != self.f.pll {
                    self.pll_write = true;
                }
            }
            (8.., _) => {
                self.periph.emi.io_write(self.board, page, addr, value);
            }
            _ => {
                self.f.src_dirty = true;
                self.periph.io_write(page, addr, value, cycle);
            }
        }
    }

    fn sysreg_read(&mut self, addr: u8) -> u16 {
        match addr {
            0x62 => {
                // CNT0 latches the 64-bit cycle count; CNT1–3 read the latched value.
                self.board.cnt_latch = self.cycle;
                (self.cycle & 0xFFFF) as u16
            }
            0x63..=0x65 => {
                ((self.board.cnt_latch >> (16 * u32::from(addr - 0x62))) & 0xFFFF) as u16
            }
            _ => 0,
        }
    }

    fn pf_inputs(&mut self) -> u16 {
        self.periph.flags.levels()
    }

    fn rmode(&mut self) -> bool {
        self.periph.clock.syscr() & adsp2191::clock::syscr::RMODE != 0
    }

    fn fast_io_read(&mut self, cycle: u64, page: u8, addr: u16) -> (u16, u16, u64) {
        self.cycle = cycle;
        match (page, addr) {
            (2, 0x200..=0x21A)
                if self.board.codec.epochs == self.f.epoch && cycle < self.f.sport_due_cycle =>
            {
                let v = self.f.sport.read(addr - 0x200);
                (v, 0, u64::MAX)
            }
            (4, 0x004) if self.board.ss.pending_len() == 0 && !self.f.src_dirty => {
                // Reading SPI0 RDBR clears RXS: update `sic` with the falling edge so the
                // next SPI byte raises a fresh rising edge, without a full `sources()` scan
                // or `refresh_stop()`.
                let v = self.periph.io_read(page, addr, cycle);
                if !self.periph.spi[0].irq() {
                    self.f.src_levels &= !Source::Sport2RxSpi0.bit();
                    let _ = self.periph.sic.update(self.f.src_levels);
                }
                (v, 0, u64::MAX)
            }
            _ => {
                let v = self.io_read(page, addr);
                let (bits, l) = self.fast_sync();
                (v, bits, l)
            }
        }
    }

    fn fast_io_write(&mut self, cycle: u64, page: u8, addr: u16, value: u16) -> (u16, u64) {
        self.cycle = cycle;
        if page == 2
            && addr == 0x202
            && self.board.codec.epochs == self.f.epoch
            && cycle < self.f.sport_due_cycle
            && !self.f.stale
            && !self.f.heard_dirty
            && !self.f.timer_stop_dirty
            && self.f.idle_refill.is_none()
            && self.f.sport.tx_enabled()
            && self.f.sport.tx_busy()
            && !self.f.src_dirty
            && self.f.pulses == 0
            && !self.pll_write
        {
            let f = &mut *self.f;
            let was_full = f.sport.tx_buf_full();
            f.sport.write(2, value, cycle);
            if !was_full
                && f.sport.tx_buf_full()
                && f.heard(Source::Sport0Tx)
                && let Some(g) = f.grid
                && let Some(i) = next_tx_refill(f, &g)
            {
                let c = f.cycle_at(g.edge_time(i));
                if c < f.stop {
                    f.stop = c;
                    f.cause = Cause::SportTx;
                }
            }
            return (0, f.stop.max(cycle));
        }
        self.io_write(page, addr, value);
        self.fast_sync()
    }

    fn fast_at(&mut self, cycle: u64) {
        self.cycle = cycle;
    }

    fn fast_sync(&mut self) -> (u16, u64) {
        self.f.stats.syncs += 1;
        let bits = deliver(self.f, self.periph);
        if self.pll_write {
            return (bits, self.cycle + 1);
        }
        if self.f.stale {
            refresh_stop(self.f, self.periph, self.board, self.cycle);
        }
        (bits, self.f.stop.max(self.cycle))
    }

    /// What [`DspRunner::run_fast`]'s loop does at a stop, in place, while nothing needs
    /// the runner itself (the end of the run, a clock change or soft reset, the PLL
    /// lock, a PC sample).
    fn fast_mask(&mut self, cycle: u64, mask: u16) -> (u16, u64) {
        let f = &mut *self.f;
        let wider = mask & !f.mask != 0;
        if mask == f.mask {
            return (0, u64::MAX);
        }
        f.mask = mask;
        f.heard_dirty = true;
        f.stale = true;
        f.stats.masks += 1;
        if !wider {
            // Fewer moments to stop at: the next refresh drops them.
            return (0, u64::MAX);
        }
        // Requests held back while the core could not recognise them are made now, and
        // the moments it now hears become stops.
        self.cycle = cycle;
        let t = f.time_of(cycle);
        self.board.now = t;
        timers_to(f, self.periph, self.board, cycle);
        catch_up_sport(f, self.periph, self.board, t);
        apply_select(f, self.periph, self.board, t);
        let bits = deliver(f, self.periph);
        refresh_stop(f, self.periph, self.board, cycle);
        (bits, f.stop.max(cycle))
    }

    fn fast_deadline(&mut self, cycle: u64) -> Option<(u16, u64)> {
        let f = &mut *self.f;
        let clock = &self.periph.clock;
        if cycle >= self.end
            || self.pll_write
            || clock.soft_reset_pending()
            || (clock.read(0x200), clock.locking()) != f.pll
            || f.lock_end.is_some_and(|l| l <= cycle)
        {
            return None;
        }
        let s = &mut f.stats;
        if cycle < f.stop {
            s.other += 1;
        } else {
            *match f.cause {
                Cause::SportTx => &mut s.sport_tx,
                Cause::SportRx => &mut s.sport_rx,
                Cause::Timer => &mut s.timer,
                Cause::Select => &mut s.select,
                Cause::Comparator => &mut s.comparator,
                Cause::Lock => &mut s.lock,
                Cause::None => &mut s.other,
            } += 1;
        }
        self.cycle = cycle;
        let t = f.time_of(cycle);
        self.board.now = t;
        if f.cause != Cause::SportTx
            || f.timer_stop_dirty
            || cycle >= f.timer_stop_cycle
            || self.periph.timers.may_watch_input(2)
        {
            timers_to(f, self.periph, self.board, cycle);
        }
        catch_up_sport(f, self.periph, self.board, t);
        if self.board.ss.pending_len() > 0 {
            apply_select(f, self.periph, self.board, t);
        }
        let bits = deliver(f, self.periph);
        if f.stale {
            refresh_stop(f, self.periph, self.board, cycle);
        } else {
            f.stop = f.stop.max(cycle);
        }
        Some((bits, self.end.min(f.stop.max(cycle + 1))))
    }

    fn fast_deadline_core(&mut self, core: &mut adsp219x::core::Core) -> Option<(u16, u64)> {
        if !core.jit_lean() {
            return self.fast_deadline(core.cycles());
        }
        loop {
            let cycle = core.cycles();
            let Some((bits, next_lim)) = self.fast_deadline(cycle) else {
                return None;
            };
            let f = &mut *self.f;
            let tx_irq = f.sport0_tx_irq;
            let tx_bit = if tx_irq >= 4 { 1u16 << tx_irq } else { 0 };
            if bits == 0 || !core.can_fast_isr(tx_bit, bits) {
                return Some((bits, next_lim));
            }
            if f.sport0_isr_state == 0 {
                let mem = core.mem();
                let ok = mem[0x00C0..0x00C0 + SPORT0_ISR_35.len()] == SPORT0_ISR_35
                    && mem[0x0FFE..0x0FFE + SPORT0_SWAP_35.len()] == SPORT0_SWAP_35;
                f.sport0_isr_state = if ok { 1 } else { 2 };
            }
            if f.sport0_isr_state != 1
                || f.stale
                || f.heard_dirty
                || f.timer_stop_dirty
                || f.idle_refill.is_some()
                || !f.sport.tx_enabled()
            {
                return Some((bits, next_lim));
            }
            let dag1 = core.dag_bank(true);
            if dag1.i[1] < 0x8000 || dag1.i[2] < 0x8000 {
                return Some((bits, next_lim));
            }
            let stat = f.sport.peek(8);
            let ar = stat & 0x00F0;
            let my1 = core.regs_bank_mut(1).my1;
            #[allow(clippy::cast_possible_wrap)]
            let take_slot = (ar as i16) < (my1 as i16);
            // Latch any masked interrupt bits (e.g. Sport0Rx) that arrived alongside Sport0Tx.
            let masked_other = bits & !tx_bit;
            if masked_other != 0 {
                core.raise_irq(masked_other);
            }
            // Execute the verified SPORT0 TDM ISR (`0x00C0..=0x00D8` + `0x0FFE..=0x1023`) in place.
            let rx = f.sport.read(3);
            let i2_addr = {
                let d = core.dag_bank_mut(1);
                dag_inc(&mut d.i[2], d.l[2], d.b[2])
            };
            core.write_dm16_fast(i2_addr, rx);
            let iopg = core.iopg();
            let (tx_val, tx_write_off, isr_cycles, woke_f78c) = if take_slot {
                let i1_addr = {
                    let d = core.dag_bank_mut(1);
                    dag_inc(&mut d.i[1], d.l[1], d.b[1])
                };
                let ax1 = core.read_dm16_fast(i1_addr);
                let r = core.regs_bank_mut(1);
                r.ax0 = iopg;
                r.ay1 = 0x00F0;
                r.ax1 = ax1;
                r.ar = ar;
                r.af = ar.wrapping_sub(my1);
                (ax1, 21u64, 29u64, false)
            } else if core.read_dm16_fast(0xF790) == 0 {
                let m5 = core.dag_bank(true).m[5];
                core.write_dm16_fast(0xF790, m5);
                let tx_word = core.read_dm16_fast(0xF610);
                let r = core.regs_bank_mut(1);
                r.ax0 = iopg;
                r.ay1 = 0x00F0;
                r.ax1 = rx;
                r.ar = tx_word;
                r.af = ar.wrapping_sub(my1);
                (tx_word, 21u64, 29u64, false)
            } else {
                // `0x00CD: IF NE JUMP 0x0FFE` — frame buffer swap + `DM(0xF78C) = M5`!
                let (m5, m6) = {
                    let d = core.dag_bank(true);
                    (d.m[5], d.m[6])
                };
                core.write_dm16_fast(0xF790, m6);
                let tx_word = core.read_dm16_fast(0xF611);
                // Copy DM(0xF612..=0xF617) -> DM(0xF608..=0xF60D) via I0 = 0xF608 (linear L0=0).
                for k in 0..6u16 {
                    let w = core.read_dm16_fast(0xF612 + k);
                    core.write_dm16_fast(0xF608 + k, w);
                }
                // Copy DM(0xF600..=0xF607) -> DM(0xF618..=0xF61F) via I3 = 0xF600 (linear L3=0).
                let mut last_ar = 0u16;
                for k in 0..8u16 {
                    let w = core.read_dm16_fast(0xF600 + k);
                    core.write_dm16_fast(0xF618 + k, w);
                    last_ar = w;
                }
                {
                    let d = core.dag_bank_mut(1);
                    d.i[0] = 0xF60D;
                    d.i[1] = 0xF608;
                    d.i[2] = 0xF600;
                    d.i[3] = 0xF607;
                }
                core.write_dm16_fast(0xF78C, m5);
                let r = core.regs_bank_mut(1);
                r.ax0 = iopg;
                r.ay1 = 0x00F0;
                r.ax1 = rx;
                r.ar = last_ar;
                r.af = ar.wrapping_sub(my1);
                // 5 (enter) + 14 (0x00C0..0x00CD) + 4 (taken JUMP) + 38 (0x0FFE..0x1023) + 4 (RTI) = 65
                (tx_word, 25u64, 65u64, m5 != 0)
            };
            let tx_write_cycle = cycle + tx_write_off;
            let was_full = f.sport.tx_buf_full();
            f.sport.write(2, tx_val, tx_write_cycle);
            if !f.sport.tx_busy() {
                plan_idle_refill(f, f.time_of(tx_write_cycle));
            }
            if (!was_full || f.idle_refill.is_some())
                && f.sport.tx_buf_full()
                && f.heard(Source::Sport0Tx)
                && let Some(g) = f.grid
            {
                let edge = match (f.idle_refill, next_tx_refill(f, &g)) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                if let Some(i) = edge {
                    let c = f.cycle_at(g.edge_time(i));
                    if c < f.stop {
                        f.stop = c;
                        f.cause = Cause::SportTx;
                    }
                }
            }
            core.finish_fast_isr(isr_cycles, tx_irq);
            let after = core.cycles();
            if after >= self.end {
                return None;
            }
            let new_lim = self.end.min(f.stop.max(after + 1));
            // If the core is spinning in the `0x0B80`/`0x0B8D`/`0x0B99` pure-wait loop
            // on `DM(0xF78C) == 0` and this ISR did not wake it, skip straight to the next
            // deadline right here instead of bouncing back into JIT.
            if !woke_f78c
                && matches!(core.pc(), 0x0B80 | 0x0B8D | 0x0B99)
                && i2_addr != 0xF78C
                && core.read_dm16_fast(0xF78C) == 0
            {
                core.idle_until(new_lim);
                if new_lim >= self.end {
                    return None;
                }
                continue;
            }
            return Some((0, new_lim));
        }
    }
}

/// Interrupt requests from the current source levels and the pulses since the last
/// call (IRPTL bits).
fn deliver(f: &mut FastDsp, periph: &mut Peripherals) -> u16 {
    if !f.src_dirty && f.pulses == 0 {
        // The levels are those of the last call: no rising edge.
        return 0;
    }
    if f.src_dirty {
        f.src_dirty = false;
        f.src_levels = periph.sources();
    }
    let src = f.src_levels;
    let pulses = std::mem::take(&mut f.pulses);
    if pulses == 0 {
        periph.sic.update(src)
    } else {
        periph.sic.update(src | pulses) | periph.sic.update(src)
    }
}

/// After a write to the transmit buffer: if the shifter is idle, the word moves into it
/// on the drive edge after the next one.
fn plan_idle_refill(f: &mut FastDsp, t: Time) {
    let Some(g) = f.grid else {
        f.idle_refill = None;
        return;
    };
    if f.sport.tx_busy() || !f.sport.tx_refill_waiting() {
        if f.idle_refill.take().is_some() {
            f.set_sport_due(Time::ZERO);
        }
        return;
    }
    f.set_sport_due(Time::ZERO);
    let i = g.half.first_cycle_at_or_after(t.saturating_sub(g.origin));
    // Drive edges sit at even phases of the grid.
    let d1 = i + ((i + g.e0) % 2);
    f.idle_refill = Some(d1 + 2);
}

/// Applies every SPORT0 moment up to board time `t` (frames of the codec included).
#[allow(clippy::many_single_char_names)] // f(ast state), g(rid), i(ndex), t(ime), …
fn catch_up_sport(f: &mut FastDsp, periph: &mut Peripherals, board: &mut DspSide, t: Time) {
    if board.codec.epochs == f.epoch && t < f.sport_due {
        return;
    }
    sync_grid(f, board);
    if t < f.sport_due {
        return;
    }
    let Some(g) = f.grid else {
        f.set_sport_due(Time::MAX);
        return;
    };
    loop {
        let i = FastDsp::index(&g, f.frame, f.moment);
        if let Some(r) = f.idle_refill
            && r <= i
        {
            let tr = g.edge_time(r);
            if tr > t {
                f.set_sport_due(tr);
                return;
            }
            f.stale = true;
            f.idle_refill = None;
            let prev = f.cycle_at(tr).saturating_sub(f.cycles_per_edge);
            let (pulse, _) = f.sport.tx_edge(TxEdge::Idle, prev);
            if pulse {
                f.pulses |= Source::Sport0Tx.bit();
            }
            continue;
        }
        let te = g.edge_time(i);
        if te > t {
            f.set_sport_due(te);
            return;
        }
        f.stale = true;
        let m = MOMENTS[f.moment];
        match m {
            Moment::Start(c) => {
                if c == 0 {
                    // The codec starts this frame (and with it the received words);
                    // the voice board must have every pin change before it (the timers
                    // run lazily between their interrupts).
                    timers_to(f, periph, board, f.cycle_at(te));
                    board.forward_voice_pins();
                    board.codec.advance_to(te);
                    if board.codec.epochs != f.epoch {
                        sync_grid(f, board);
                        continue;
                    }
                }
                if f.sport.tx_enabled() {
                    let prev = if f.sport.tx_refill_waiting() {
                        f.cycle_at(te).saturating_sub(f.cycles_per_edge)
                    } else {
                        0
                    };
                    let (pulse, word) = f.sport.tx_edge(TxEdge::Start(c), prev);
                    if pulse {
                        f.pulses |= Source::Sport0Tx.bit();
                    }
                    if let Some(w) = word {
                        board.codec.tx_channel(c, w);
                    }
                }
            }
            Moment::Rx(c) => {
                if f.sport.rx_in_frame() {
                    let raw = board.codec.rx_channel(c);
                    f.sport.rx_word(c, raw);
                    if f.sport.take_rx_pulse() {
                        f.pulses |= Source::Sport0Rx.bit();
                    }
                }
            }
            Moment::Sync => {
                let i = i - 1;
                let tx = i.saturating_sub(f.tx_en_edge) / 2;
                let rx = i.saturating_sub(f.rx_en_edge) / 2;
                f.sport.frame_sync(tx, rx);
            }
        }
        f.moment += 1;
        if f.moment == MOMENTS.len() {
            f.moment = 0;
            f.frame += 1;
        }
    }
}

/// Follows the codec's frame grid (a new one each time the codec enters frame mode).
fn sync_grid(f: &mut FastDsp, board: &DspSide) {
    if board.codec.epochs == f.epoch && f.grid.is_some() == board.codec.in_frames() {
        return;
    }
    f.epoch = board.codec.epochs;
    match board.codec.frame_grid() {
        Some((g, next)) => {
            // Start with the first frame the codec has not started yet (the running
            // frame's moments are lost).
            f.grid = Some(g);
            f.frame = next;
            f.moment = 0;
        }
        None => f.grid = None,
    }
    f.idle_refill = None;
    f.set_sport_due(Time::ZERO);
    f.stale = true;
}

/// Brings the timers to the HCLK edge at or before `cycle`, recording pin changes.
///
/// Between the edges that [`adsp2191::timer::Timers::quiet_edges`] asks for, the
/// timers only count, provided their input pins hold. While timer 2 watches its pin
/// (`TMR2`, the comparator), every HCLK edge that sees a `COMPOUT` change is ticked in
/// full as well, as the cycle-exact engine does.
fn timers_to(f: &mut FastDsp, periph: &mut Peripherals, board: &mut DspSide, cycle: u64) {
    let target = f.hclk_at(cycle);
    if periph.timers.may_watch_input(2) {
        // (Otherwise the comparator stream is not waited for: nothing samples it.)
        if let Some(td) = f.cmp_drop.take() {
            sync_comparator(f, board, td);
            board.codec.comp_out.at(td);
        }
        sync_comparator(f, board, f.time_of(cycle));
    }
    while f.th < target {
        let q = periph.timers.quiet_edges();
        let mut next = f.th.saturating_add(q);
        if periph.timers.watches_input(2)
            && let Some(tc) = board.codec.comp_out.next_change()
        {
            // A change already passed (made while the pin was ignored) is seen on the
            // next edge.
            next = next.min(f.hclk_seeing(tc).max(f.th + 1));
        }
        if next > target {
            periph.timers.advance(target - f.th);
            f.th = target;
            break;
        }
        periph.timers.advance(next - f.th - 1);
        f.th = next;
        let c = f.hclk_cycle(f.th);
        let t = f.time_of(c);
        let comp = board.codec.comp_out.at(t);
        periph.timers.tick([false, false, comp], false, c);
        let pins = periph.timers.pins();
        let last_tmr = board
            .pending_timer_pins
            .last()
            .map_or(board.voice_tmr, |&(_, p)| [p[0], p[1]]);
        if [pins[0], pins[1]] != last_tmr {
            board.pending_timer_pins.push((t, pins));
        }
        f.stale = true;
        f.src_dirty = true;
        f.timer_stop_dirty = true;
    }
    if !periph.timers.watches_input(2) {
        // Nothing samples the pin: let its past changes go (once they are known).
        let t = f.time_of(f.hclk_cycle(f.th));
        if periph.timers.may_watch_input(2) {
            board.codec.comp_out.at(t);
        } else {
            f.cmp_drop = Some(t);
        }
    }
}

/// In frame mode: puts every comparator edge the voice board has delivered on
/// `COMPOUT`, waiting for it as far as needed to know the edges up to `t`.
fn sync_comparator(f: &mut FastDsp, board: &mut DspSide, t: Time) {
    let (known, driven) = board.codec.sync_comparator(t);
    if driven || known != f.cmp_known {
        f.stale = true;
    }
    f.cmp_known = known;
}

impl DspSide {
    /// Queues the timer and PF6/PF7 pin changes noted since the last call for the voice
    /// board (they stay pending for [`DspRunner::flush_fast_pins`] to record). Called
    /// before the codec starts a frame: the voice worker computes a block of frames as
    /// soon as the codec has started them, and an edge arriving after its sample has
    /// been computed would be applied late.
    fn forward_voice_pins(&mut self) {
        let (ft, fp) = self.voice_fwd;
        if ft == self.pending_timer_pins.len() && fp == self.pending_pf.len() {
            return;
        }
        for k in ft..self.pending_timer_pins.len() {
            let (t, pins) = self.pending_timer_pins[k];
            for timer in 0..2u8 {
                let level = pins[usize::from(timer)];
                if level != self.voice_tmr[usize::from(timer)] {
                    self.voice_tmr[usize::from(timer)] = level;
                    self.codec.voice_timer(timer, t, level);
                }
            }
        }
        for k in fp..self.pending_pf.len() {
            let (t, pf) = self.pending_pf[k];
            for (side, bit) in [(0, 0x40), (1, 0x80)] {
                if (pf ^ self.voice_pf) & bit != 0 {
                    self.codec
                        .voice_range(side, t + self.pf_delay, pf & bit != 0);
                }
            }
            self.voice_pf = pf;
        }
        self.voice_fwd = (self.pending_timer_pins.len(), self.pending_pf.len());
    }
}

/// After a flag write or a change of the PF inputs: the flag state and the PF6/PF7
/// outputs.
fn update_flags(periph: &mut Peripherals, board: &mut DspSide, t: Time) {
    let pf_in = PF_STRAPS | u16::from(board.ss.at(t));
    periph.pins.pf_in = pf_in;
    let _ = periph.flags.take_dirty();
    if periph.flags.needs_tick(pf_in) {
        periph.flags.tick(pf_in);
    }
    let dir = periph.flags.dir();
    periph.pins.pf_dir = dir;
    periph.pins.pf_out = periph.flags.out() & dir;
    let pf_val = (dir & periph.flags.out() & 0xC0) as u8;
    let last_pf = board.pending_pf.last().map_or(board.voice_pf, |&(_, v)| v);
    if pf_val != last_pf {
        board.pending_pf.push((t, pf_val));
    }
}

/// Recomputes the next cycle at which the core must stop.
fn refresh_stop(f: &mut FastDsp, periph: &Peripherals, board: &DspSide, now: u64) {
    const TIMERS_MASK: u16 = Source::Timer0.bit() | Source::Timer1.bit() | Source::Timer2.bit();
    f.stale = false;
    f.sync_heard(&periph.sic);
    let mut stop = u64::MAX;
    let mut cause = Cause::None;
    let mut at = |c: u64, why: Cause| {
        if c < stop {
            stop = c;
            cause = why;
        }
    };
    if let Some(g) = f.grid {
        // The transmit shifter can take a word: the next drive edge that may move it,
        // if the request it raises reaches the core (the refill itself is applied
        // whenever the core next touches the port).
        if f.sport.tx_buf_full() && f.heard(Source::Sport0Tx) {
            let edge = match (f.idle_refill, next_tx_refill(f, &g)) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            if let Some(i) = edge {
                at(f.cycle_at(g.edge_time(i)), Cause::SportTx);
            }
        }
        // A received word while the core can take the receive interrupt.
        if f.sport.rx_enabled()
            && f.heard(Source::Sport0Rx)
            && let Some(i) = next_rx_moment(f, &g)
        {
            at(f.cycle_at(g.edge_time(i)), Cause::SportRx);
        }
    }
    // The timers' next possible interrupt request (their pin changes before it are
    // applied when the codec starts the frame that holds them, or earlier).
    if f.timer_stop_dirty {
        f.timer_stop_dirty = false;
        f.timer_stop_cycle = if f.heard_mask & TIMERS_MASK != 0 {
            let want = [Source::Timer0, Source::Timer1, Source::Timer2].map(|s| f.heard(s));
            // (A timer whose request is already up cannot raise another.)
            let want =
                [0, 1, 2].map(|n| want[n] && periph.timers.irq_enabled(n) && !periph.timers.irq(n));
            let q = periph.timers.quiet_edges_of(want);
            if q == u64::MAX {
                u64::MAX
            } else {
                f.hclk_cycle(f.th + q)
            }
        } else {
            u64::MAX
        };
    }
    if f.timer_stop_cycle != u64::MAX {
        at(f.timer_stop_cycle, Cause::Timer);
    }
    // A slave-select edge that may raise a request the core hears: any edge if the flag
    // interrupts can be taken, else the next falling one if it would make SPI0 request
    // its interrupt (the select is applied lazily otherwise: before the core touches
    // SPI or the flags, and wherever the core stops).
    if f.heard(Source::FlagA) || f.heard(Source::FlagB) {
        if let Some(ts) = board.ss.next_change() {
            at(f.cycle_at(ts), Cause::Select);
        }
    } else if periph.clock.spi_mode()
        && f.heard(Source::Sport2RxSpi0)
        && periph.spi[0].select_may_raise()
        && let Some((ts, _)) = board.ss.pending().find(|&(_, level)| !level)
    {
        at(f.cycle_at(ts), Cause::Select);
    }
    if periph.timers.watches_input(2) {
        // The next comparator change, and the end of the edges known so far (the
        // stream must be synced again before the core runs past it).
        if let Some(tc) = board.codec.comp_out.next_change() {
            at(
                f.hclk_cycle(f.hclk_seeing(tc).max(f.th + 1)),
                Cause::Comparator,
            );
        }
        if f.cmp_known < Time::MAX {
            at(f.cycle_at(f.cmp_known), Cause::Comparator);
        }
    }
    if let Some(l) = f.lock_end {
        at(l, Cause::Lock);
    }
    f.cause = cause;
    f.stop = stop.max(now);
}

/// With a word in the transmit buffer: the half-period index of the first channel
/// start (from the current moment, within two frames) at which the shifter may take it,
/// if no other moment intervenes: after the word it holds, if any, has gone out on its
/// channel. Never later than the refill (a frame sync is assumed to start the transmit
/// frame, and the buffer's write to be old enough); a stop that turns out early only
/// costs a refresh.
fn next_tx_refill(f: &FastDsp, grid: &FrameClock) -> Option<u64> {
    let port = &f.sport;
    if !port.tx_enabled() {
        return None;
    }
    let loaded = port.tx_loaded();
    let in_frame = port.tx_in_frame();
    let (frame, moment) = (f.frame, f.moment);
    // MOMENTS layout: Start(c) at 2*c (c=0..16), Rx(c) at 2*c+1, Sync at 32.
    if !loaded {
        let (tf, tm) = if moment <= 30 {
            (frame, (moment + 1) & !1)
        } else {
            (frame + 1, 0)
        };
        return Some(FastDsp::index(grid, tf, tm));
    }
    let mask = port.tx_chan_mask();
    if mask == 0 {
        return None;
    }
    if in_frame && moment <= 30 {
        let c0 = moment.div_ceil(2);
        let rem = mask & (!0u16 << c0);
        if rem != 0 {
            let c = rem.trailing_zeros() as usize;
            let (tf, tm) = if c < 15 {
                (frame, 2 * (c + 1))
            } else {
                (frame + 1, 0)
            };
            return Some(FastDsp::index(grid, tf, tm));
        }
    }
    let c = mask.trailing_zeros() as usize;
    if c < 15 {
        Some(FastDsp::index(grid, frame + 1, 2 * (c + 1)))
    } else if moment >= 1 {
        Some(FastDsp::index(grid, frame + 2, 0))
    } else {
        None
    }
}

/// The half-period index of the next enabled receive-channel completion (within two
/// frames), using the port's cached 16-bit channel mask.
fn next_rx_moment(f: &FastDsp, g: &FrameClock) -> Option<u64> {
    let mask = f.sport.rx_chan_mask();
    if mask == 0 {
        return None;
    }
    // MOMENTS layout: Rx(c) sits at 2*c + 1 for c = 0..16.
    if f.moment <= 31 {
        let c0 = f.moment / 2;
        let rem = mask & (!0u16 << c0);
        if rem != 0 {
            let c = rem.trailing_zeros() as usize;
            return Some(FastDsp::index(g, f.frame, 2 * c + 1));
        }
    }
    let c = mask.trailing_zeros() as usize;
    Some(FastDsp::index(g, f.frame + 1, 2 * c + 1))
}

impl DspRunner {
    /// Sets up the fast engine for a program starting at `t`.
    pub(super) fn start_fast(&mut self, t: Time) {
        let periph = &self.chip.io.periph;
        let clock = &periph.clock;
        let cycle = self.chip.core.cycles();
        let cclk = self.cclk_domain(clock.ratio());
        let lock_end = clock
            .locking()
            .then(|| cycle + u64::from(clock.read(0x201)));
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let cycles_per_edge =
            (cclk.hz() / (2.0 * crate::codec_side::MCLK_HZ as f64)).floor() as u64;
        self.fast_dsp = Some(Box::new(FastDsp {
            sport: WordPort::new(),
            base: cycle,
            origin: t,
            cclk,
            hc0: cycle,
            h0: periph.hclk_count(),
            div: u64::from(clock.hclk_div()),
            th: periph.hclk_count(),
            cmp_known: Time::ZERO,
            cmp_drop: None,
            epoch: u64::MAX,
            grid: None,
            frame: 0,
            moment: 0,
            idle_refill: None,
            tx_en_edge: 0,
            rx_en_edge: 0,
            pulses: 0,
            src_levels: 0,
            src_dirty: true,
            heard_mask: 0,
            heard_dirty: true,
            timer_stop_cycle: u64::MAX,
            timer_stop_dirty: true,
            sport_due: Time::ZERO,
            sport_due_cycle: 0,
            stop: cycle,
            stale: true,
            lock_end,
            pll: (clock.read(0x200), clock.locking()),
            cycles_per_edge: cycles_per_edge.max(1),
            sampled_at: cycle,
            mask: u16::MAX,
            cause: Cause::None,
            ss_left: usize::MAX,
            sport0_isr_state: 0,
            sport0_tx_irq: 0,
            stats: FastStats::default(),
        }));
        let side = &mut self.chip.io.board;
        side.voice_fwd = (0, 0);
        side.voice_tmr = self.tmr_last;
        side.voice_pf = self.pf_last;
        side.pf_delay = self.params.gates.ahct08;
        update_flags(&mut self.chip.io.periph, side, t);
        let ss = side.ss.at(t);
        self.chip.io.periph.spi[0].slave_select(ss);
        self.flush_fast_pins();
    }

    /// Re-anchors the cycle ↔ time map at the current cycle (after a clock change).
    fn reanchor_fast(&mut self) {
        let Some(f) = self.fast_dsp.as_deref_mut() else {
            return;
        };
        let periph = &mut self.chip.io.periph;
        let cycle = self.chip.core.cycles();
        timers_to(f, periph, &mut self.chip.io.board, cycle);
        let t = f.time_of(cycle);
        let clock = &periph.clock;
        let ratio = clock.ratio();
        let rq = (ratio * 4.0).round().max(1.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let cclk = self.clkin.scaled(rq as u64, 4);
        f.cclk = cclk;
        f.timer_stop_dirty = true;
        f.base = cycle;
        f.origin = t;
        f.set_sport_due(f.sport_due);
        f.hc0 = f.hclk_cycle(f.th).max(cycle);
        f.h0 = f.th;
        f.div = u64::from(clock.hclk_div());
        f.pll = (clock.read(0x200), clock.locking());
        f.lock_end = clock
            .locking()
            .then(|| cycle + u64::from(clock.read(0x201)));
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let cpe = (cclk.hz() / (2.0 * crate::codec_side::MCLK_HZ as f64)).floor() as u64;
        f.cycles_per_edge = cpe.max(1);
        f.stale = true;
    }

    /// Runs the program up to board time `until` in the fast engine.
    pub(super) fn run_fast(&mut self, until: Time) {
        let pc_every = u64::from(self.params.dsp.pc_sample_cycles);
        if let Some(f) = self.fast_dsp.as_deref_mut() {
            // The PIC may have driven the slave select, and the comparator stream may
            // have grown, since the last run (the interrupt sources only change through
            // the DSP's own runs and [`Self::spi_word`], which delivers them).
            let board = &self.chip.io.board;
            if board.ss.pending_len() != f.ss_left || self.chip.io.periph.timers.watches_input(2) {
                f.stale = true;
            }
        }
        loop {
            let Some(f) = self.fast_dsp.as_deref_mut() else {
                return;
            };
            let chip = &mut self.chip;
            let end = f.cycle_at(until);
            let now = chip.core.cycles();
            if now >= end && f.lock_end.is_none_or(|l| l > now) && {
                let c = &chip.io.periph.clock;
                (c.read(0x200), c.locking()) == f.pll
            } {
                // Done: what is due by now is applied before the core next runs (the
                // first pass of the next run), or by the catch-up below.
                break;
            }
            // Moments due by now (the core stopped for one of them, or touched nothing
            // since the last stop).
            let t_now = f.time_of(now);
            // Timers first: their pin changes up to now reach the voice board before
            // the codec starts the frames up to now.
            timers_to(f, &mut chip.io.periph, &mut chip.io.board, now);
            catch_up_sport(f, &mut chip.io.periph, &mut chip.io.board, t_now);
            apply_select(f, &mut chip.io.periph, &mut chip.io.board, t_now);
            if f.lock_end.is_some_and(|l| l <= now) {
                let left = u64::from(chip.io.periph.clock.read(0x201));
                chip.io.periph.clock.skip(left.max(1));
                f.lock_end = None;
                f.stale = true;
                f.src_dirty = true;
            }
            let bits = deliver(f, &mut chip.io.periph);
            if bits != 0 {
                chip.core.raise_irq(bits);
            }
            if f.stale {
                refresh_stop(f, &chip.io.periph, &chip.io.board, now);
            } else {
                f.stop = f.stop.max(now);
            }
            if !self.chip.io.board.pending_timer_pins.is_empty()
                || !self.chip.io.board.pending_pf.is_empty()
            {
                self.flush_fast_pins();
            }
            let Some(f) = self.fast_dsp.as_deref_mut() else {
                return;
            };
            if (
                self.chip.io.periph.clock.read(0x200),
                self.chip.io.periph.clock.locking(),
            ) != f.pll
            {
                self.reanchor_fast();
                continue;
            }
            if now >= end {
                break;
            }
            let chip = &mut self.chip;
            let limit = end.min(f.stop.max(now + 1));
            let mut bus = FastBus {
                periph: &mut chip.io.periph,
                board: &mut chip.io.board,
                f,
                cycle: now,
                pll_write: false,
                end,
            };
            bus.f.stats.runs += 1;
            let exit = chip.core.run_fast(&mut bus, limit);
            if matches!(exit, FastExit::Idle) && !chip.core.irq_ready() {
                chip.core.idle_until(limit);
            }
            let ran = chip.core.cycles() - now;
            self.steps += ran;
            if chip.io.periph.clock.take_soft_reset() {
                chip.soft_reset();
                if let Some(f) = self.fast_dsp.as_deref_mut() {
                    f.heard_dirty = true;
                    f.stale = true;
                    f.src_dirty = true;
                }
            }
            if pc_every != 0
                && let Some(f) = self.fast_dsp.as_deref_mut()
                && chip.core.cycles() - f.sampled_at >= pc_every
            {
                f.sampled_at = chip.core.cycles();
                let t = f.time_of(f.sampled_at);
                chip.sync_from_core();
                self.sample_pc(t);
            }
        }
        if !self.chip.core.jit_lean() {
            self.chip.sync_from_core();
        }
        let io = &mut self.chip.io;
        if let Some(f) = self.fast_dsp.as_deref_mut() {
            if io.board.codec.epochs != f.epoch || until >= f.sport_due {
                catch_up_sport(f, &mut io.periph, &mut io.board, until);
            }
            // The PIC clocks SPI0 next, with the select as it is by now.
            if io.board.ss.pending_len() > 0 {
                apply_select(f, &mut io.periph, &mut io.board, until);
            }
            f.ss_left = io.board.ss.pending_len();
        }
        io.board.codec.advance_to(until);
        self.t = until;
    }

    /// Records timer and flag pin changes noted by the fast engine.
    pub(super) fn flush_fast_pins(&mut self) {
        let side = &mut self.chip.io.board;
        side.forward_voice_pins();
        side.voice_fwd = (0, 0);
        let mut timers = std::mem::take(&mut side.pending_timer_pins);
        let mut pf = std::mem::take(&mut side.pending_pf);
        for &(t, pins) in &timers {
            let tmr = [pins[0], pins[1]];
            if tmr != self.tmr_last {
                for ((timer, &level), &last) in (0u8..).zip(&tmr).zip(&self.tmr_last) {
                    if level != last {
                        self.timer_edges.push(TimerEdge { t, timer, level });
                    }
                }
                self.tmr_last = tmr;
            }
        }
        for &(t, pf) in &pf {
            if pf != self.pf_last {
                let d = self.params.gates.ahct08;
                for (bit, net) in [(0x40, LogicNet::OscRaLeft), (0x80, LogicNet::OscRaRight)] {
                    if (pf ^ self.pf_last) & bit != 0 {
                        self.push_logic(t + d, net, pf & bit != 0);
                    }
                }
                self.pf_last = pf;
            }
        }
        // Keep the buffers' capacity.
        timers.clear();
        pf.clear();
        let side = &mut self.chip.io.board;
        side.pending_timer_pins = timers;
        side.pending_pf = pf;
    }

    /// SPI0 as a slave of the PIC: a whole byte has been clocked through. `mosi` holds
    /// the bits as they arrived (first in bit 7) and `sck_rest` is the level SCK rests
    /// at after the byte. `last_edge[l]` is the board time at which the DSP's SCK pin
    /// last went to level `l` (after the inverter): the port receives the word on its
    /// last sampling edge, and the received word reaches RXS and the interrupt
    /// controller a few HCLK edges later, as in the bit-level port. Returns the bits
    /// the DSP drove on MISO, or `None` if it did not drive the line.
    pub fn spi_word(&mut self, last_edge: [Time; 2], mosi: u8, sck_rest: bool) -> Option<u8> {
        let cpol = self.chip.io.periph.spi[0].ctl() & adsp2191::spi::ctl::CPOL != 0;
        // The leading edge (away from CPOL) samples with clock phase 0.
        let edge = last_edge[usize::from(!cpol)];
        let t = self.fast_dsp.as_deref().map_or(edge, |f| {
            // The pin is seen on the next HCLK edge; RXS follows `RXS_LATENCY` edges
            // later and the interrupt one more.
            let h = f.hclk_at(f.cycle_at(edge) + f.div - 1);
            let lat = u64::from(adsp2191::spi::RXS_LATENCY) + 1;
            f.time_of(f.hclk_cycle(h + lat))
        });
        self.advance_to(t);
        if self.state != super::DspState::Running || self.fast_dsp.is_none() {
            return None;
        }
        let chip = &mut self.chip;
        if !chip.io.periph.clock.spi_mode() {
            return None;
        }
        let out = chip.io.periph.spi[0].slave_word(u16::from(mosi), sck_rest);
        if let Some(f) = self.fast_dsp.as_deref_mut() {
            f.src_dirty = true;
            let bits = deliver(f, &mut chip.io.periph);
            if bits != 0 {
                chip.core.raise_irq(bits);
            }
        }
        out.map(|w| (w & 0xFF) as u8)
    }
}

/// Applies slave-select changes up to `t` to SPI0 and the flags.
fn apply_select(f: &mut FastDsp, periph: &mut Peripherals, board: &mut DspSide, t: Time) {
    while let Some(ts) = board.ss.next_change()
        && ts <= t
    {
        let level = board.ss.at(ts);
        periph.spi[0].slave_select(level);
        update_flags(periph, board, ts);
        f.stale = true;
        f.src_dirty = true;
    }
}
