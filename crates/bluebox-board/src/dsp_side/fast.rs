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

/// Auto-serviced `take_slot` (`(stat & 0xF0) < my1`) SPORT0 TDM pulses between
/// frame-swap (`0x0FFE`) and the next buffer-exchange slot (`(stat & 0xF0) >= my1`).
#[derive(Debug, Clone, Default)]
struct SportBatch {
    armed: bool,
    /// True when the armed batch matches the steady-state 16-ch `0x0F0F` TDM frame-swap
    /// invariants (`my1 == 0xB0`, `i1 == 0xF608`, linear `i1..+6`, `i2 == 0xF600`, `l2 == 8`, `b2 == 0xF600`).
    fast_0f0f: bool,
    my1: u16,
    tx_words: [u16; 6],
    tx_pos: u8,
    rx_words: [u16; 6],
    count: u8,
    i1: u16,
    l1: u16,
    b1: u16,
    i2: u16,
    l2: u16,
    b2: u16,
    last_ax1: u16,
    last_ar: u16,
    last_af: u16,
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
    /// Verified DSP 3.5 wait+audio dispatch (`0x0B80..0x0B84` and `0x0E02..0x0E0A`).
    loop_0e02_state: u8,
    /// Verified DSP 3.5 unified 48 kHz audio kernel (`0x0200..=0x03AD`).
    audio_0200_state: u8,
    /// Verified DSP 3.5 12 kHz control-loop phases (`0x0E0A..0x0FFE` + helpers).
    phase_12khz_state: u8,
    /// Cached `IRPTL` bit position (4..=15) for `Source::Sport0Tx` when mapped.
    sport0_tx_irq: u8,
    /// Verified DSP 3.5 SPI0 RXS ISR handlers (`0` = unchecked, `1` = ok, `2` = mismatch).
    spi0_isr_state: u8,
    /// Cached `IRPTL` bit position (4..=15) for `Source::Sport2RxSpi0` when mapped.
    spi0_irq: u8,
    /// Batched `take_slot` SPORT0 TDM state (lean mode).
    batch: SportBatch,
    /// Shared optional high-quality 48 kHz DSP FX state (`BoardParams::hq_dsp_fx`).
    hq_fx: Option<std::sync::Arc<std::sync::Mutex<crate::dsp_kernels::HqFxState>>>,
    pub(super) stats: FastStats,
}

/// Clean-room 64-bit FNV-1a integrity hashes of the verified SPORT0 TDM ISR
/// (`0x00C0..0x00D9`, 25 words) and frame-swap tail (`0x0FFE..0x1024`, 38 words).
const SPORT0_ISR_LEN: usize = 25;
const SPORT0_ISR_HASH: u64 = 0xcf81_9541_be20_19d3;
const SPORT0_SWAP_LEN: usize = 38;
const SPORT0_SWAP_HASH: u64 = 0xa0d1_b86e_aca6_a2c5;
const WAIT_0B80_LEN: usize = 4;
const WAIT_0B80_HASH: u64 = 0x5918_08d9_ae03_8571;
const LOOP_0E02_LEN: usize = 8;
const LOOP_0E02_HASH: u64 = 0xad5c_9a17_6cb5_a4c2;

/// Clean-room 64-bit FNV-1a integrity hashes of the verified SPI0 RXS ISR fast handlers.
const SPI0_HASHES: [(usize, usize, u64); 9] = [
    (0x0120, 7, 0x76ac_cf36_4e5b_36ab),
    (0x13EE, 11, 0x4500_efd2_efb9_04ae),
    (0x1250, 10, 0x04e0_7c09_d9cd_9b91),
    (0x125A, 36, 0x550d_768a_3b88_c77f),
    (0x127E, 95, 0x8583_98a4_4fc5_4e88),
    (0x1431, 7, 0xb734_bce2_6029_b3af),
    (0x1471, 4, 0x2dc9_1f9d_f6e9_7125),
    (0x14C9, 18, 0x17e0_dca9_2d0f_f807),
    (0x14F4, 6, 0x88cb_e021_49fb_549c),
];

#[inline]
fn fnv1a_u32(words: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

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
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn time_of(&self, cycle: u64) -> Time {
        self.origin + self.cclk.time_of(cycle.saturating_sub(self.base))
    }

    #[inline]
    fn deferred_swap_due(&self) -> Option<Time> {
        if !self.batch.fast_0f0f
            || !self.batch.armed
            || self.batch.count != 0
            || self.batch.tx_pos != 0
            || self.idle_refill.is_some()
            || self.heard(Source::Sport0Rx)
            || !self.heard(Source::Sport0Tx)
        {
            return None;
        }
        let g = self.grid?;
        let frame = match self.moment {
            0 => self.frame,
            25 | 32 => self.frame + 1,
            _ => return None,
        };
        Some(g.edge_time(Self::index(&g, frame, 24)))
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

    #[allow(clippy::inline_always)]
    #[inline(always)]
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
        self.spi0_irq = sic.level(Source::Sport2RxSpi0).map_or(0, |l| l + 4);
    }

    /// Whether the core could recognise a request from `src` now (requires
    /// [`Self::sync_heard`] first).
    #[inline]
    const fn heard(&self, src: Source) -> bool {
        self.heard_mask & src.bit() != 0
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn hclk_at(&self, cycle: u64) -> u64 {
        self.h0 + cycle.saturating_sub(self.hc0) / self.div
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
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

    fn fast_deadline_with_core(
        &mut self,
        cycle: u64,
        core: Option<&mut adsp219x::core::Core>,
    ) -> Option<(u16, u64)> {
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
        catch_up_sport(f, self.periph, self.board, core, t);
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
                self.f.batch.armed = false;
                if self.board.codec.epochs == self.f.epoch && self.cycle < self.f.sport_due_cycle {
                    return self.f.sport.read(addr - 0x200);
                }
                let t = self.now();
                self.board.now = t;
                catch_up_sport(self.f, self.periph, self.board, None, t);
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
                self.f.batch.armed = false;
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
                catch_up_sport(self.f, self.periph, self.board, None, t);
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
            (5, 0x200..=0x217) => match self.periph.timers.classify_write(addr, value) {
                Some(true) => {}
                Some(false) => {
                    self.periph.timers.write(addr, value, cycle);
                }
                None => {
                    timers_to(self.f, self.periph, self.board, cycle);
                    self.periph.io_write(page, addr, value, cycle);
                    let n = usize::from((addr - 0x200) / 8);
                    let src = match n {
                        0 => Source::Timer0,
                        1 => Source::Timer1,
                        _ => Source::Timer2,
                    };
                    if (addr & 7) != 6 || self.f.heard(src) || self.periph.timers.irq_enabled(n) {
                        self.f.stale = true;
                        self.f.src_dirty = true;
                        self.f.timer_stop_dirty = true;
                    }
                }
            },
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
                if !self.f.batch.armed
                    && self.board.codec.epochs == self.f.epoch
                    && cycle < self.f.sport_due_cycle =>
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
        if page == 5 && (0x200..=0x217).contains(&addr) {
            match self.periph.timers.classify_write(addr, value) {
                Some(true) => return (0, u64::MAX),
                Some(false) => {
                    self.periph.timers.write(addr, value, cycle);
                    return (0, u64::MAX);
                }
                None => {
                    timers_to(self.f, self.periph, self.board, cycle);
                    self.periph.io_write(page, addr, value, cycle);
                    let n = usize::from((addr - 0x200) / 8);
                    let src = match n {
                        0 => Source::Timer0,
                        1 => Source::Timer1,
                        _ => Source::Timer2,
                    };
                    if (addr & 7) != 6 || self.f.heard(src) || self.periph.timers.irq_enabled(n) {
                        self.f.stale = true;
                        self.f.src_dirty = true;
                        self.f.timer_stop_dirty = true;
                    } else if !self.f.stale
                        && !self.f.src_dirty
                        && self.f.pulses == 0
                        && !self.pll_write
                    {
                        return (0, u64::MAX);
                    }
                    return self.fast_sync();
                }
            }
        }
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
        f.batch.armed = false;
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
        catch_up_sport(f, self.periph, self.board, None, t);
        apply_select(f, self.periph, self.board, t);
        let bits = deliver(f, self.periph);
        refresh_stop(f, self.periph, self.board, cycle);
        (bits, f.stop.max(cycle))
    }

    fn fast_deadline(&mut self, cycle: u64) -> Option<(u16, u64)> {
        self.fast_deadline_with_core(cycle, None)
    }

    #[allow(clippy::too_many_lines)]
    fn fast_deadline_core(&mut self, core: &mut adsp219x::core::Core) -> Option<(u16, u64)> {
        if !core.jit_lean() {
            return self.fast_deadline(core.cycles());
        }
        loop {
            let cycle = core.cycles();
            let Some((bits, next_lim)) = self.fast_deadline_with_core(cycle, Some(core)) else {
                flush_sport_batch(self.f, core);
                return None;
            };
            let f = &mut *self.f;
            if f.batch.count != 0 {
                flush_sport_batch(f, core);
            }
            let tx_irq = f.sport0_tx_irq;
            let tx_bit = if tx_irq >= 4 { 1u16 << tx_irq } else { 0 };
            if bits == 0 || !core.can_fast_isr(tx_bit, bits) {
                return Some((bits, next_lim));
            }
            if f.sport0_isr_state == 0 {
                let mem = core.mem();
                let ok = fnv1a_u32(&mem[0x00C0..0x00C0 + SPORT0_ISR_LEN]) == SPORT0_ISR_HASH
                    && fnv1a_u32(&mem[0x0FFE..0x0FFE + SPORT0_SWAP_LEN]) == SPORT0_SWAP_HASH;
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
                // Arm batched auto-servicing of the next frame's `take_slot` pulses (`0..6`).
                let (l1, b1, l2, b2) = {
                    let d1 = core.dag_bank(true);
                    (d1.l[1], d1.b[1], d1.l[2], d1.b[2])
                };
                if !f.heard(Source::Sport0Rx) && f.heard(Source::Sport0Tx) {
                    let mut ti1 = 0xF608u16;
                    let mut ti2 = 0xF600u16;
                    let mut ok_addrs = true;
                    let mut tx_words = [0u16; 6];
                    for slot in &mut tx_words {
                        let a1 = dag_inc(&mut ti1, l1, b1);
                        let a2 = dag_inc(&mut ti2, l2, b2);
                        if a1 < 0x8000 || a2 < 0x8000 || a2 == 0xF78C {
                            ok_addrs = false;
                            break;
                        }
                        *slot = core.read_dm16_fast(a1);
                    }
                    if ok_addrs {
                        f.batch.armed = true;
                        f.batch.fast_0f0f = f.sport0_isr_state == 1
                            && f.sport.tx_chan_mask() == 0x0F0F
                            && f.sport.rx_chan_mask() == 0x0F0F
                            && my1 == 0x00B0
                            && (l1 == 0 || u32::from(b1) + u32::from(l1) > 0xF60D)
                            && l2 == 8
                            && b2 == 0xF600;
                        f.batch.my1 = my1;
                        f.batch.tx_pos = 0;
                        f.batch.count = 0;
                        f.batch.i1 = 0xF608;
                        f.batch.l1 = l1;
                        f.batch.b1 = b1;
                        f.batch.i2 = 0xF600;
                        f.batch.l2 = l2;
                        f.batch.b2 = b2;
                        f.batch.tx_words = tx_words;
                    }
                }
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
                let stop_t = f
                    .deferred_swap_due()
                    .or_else(|| next_sport_tx_stop(f, &g).map(|i| g.edge_time(i)));
                if let Some(st) = stop_t {
                    let c = f.cycle_at(st);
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

/// Flushes any auto-serviced `take_slot` SPORT0 TDM slots into `core` (private DM
/// RX buffer `0xF600..`, secondary DAG `I1`/`I2`, secondary regs, and IRQ stats).
fn flush_sport_batch(f: &mut FastDsp, core: &mut adsp219x::core::Core) {
    let n = usize::from(f.batch.count);
    if n == 0 {
        return;
    }
    let iopg = core.iopg();
    let mut i1 = f.batch.i1;
    let mut i2 = f.batch.i2;
    let (l1, b1, l2, b2) = (f.batch.l1, f.batch.b1, f.batch.l2, f.batch.b2);
    for &w in &f.batch.rx_words[..n] {
        let a2 = dag_inc(&mut i2, l2, b2);
        let _ = dag_inc(&mut i1, l1, b1);
        core.write_dm16_fast(a2, w);
    }
    {
        let d = core.dag_bank_mut(1);
        d.i[1] = i1;
        d.i[2] = i2;
    }
    if core.mstat_effective() & adsp219x::units::Mstat::SEC_REG == 0 {
        let r = core.regs_bank_mut(1);
        r.ax0 = iopg;
        r.ay1 = 0x00F0;
        r.ax1 = f.batch.last_ax1;
        r.ar = f.batch.last_ar;
        r.af = f.batch.last_af;
    }
    f.batch.i1 = i1;
    f.batch.i2 = i2;
    f.batch.count = 0;
    core.record_batched_isrs(n as u64, f.sport0_tx_irq);
}

/// Applies every SPORT0 moment up to board time `t` (frames of the codec included).
#[inline]
fn catch_up_sport(
    f: &mut FastDsp,
    periph: &mut Peripherals,
    board: &mut DspSide,
    core: Option<&mut adsp219x::core::Core>,
    t: Time,
) {
    let tz = board.codec.tz_tap.clone();
    catch_up_sport_with(f, periph, board, core, None, tz.as_deref(), None, t);
}

#[allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)] // f(ast state), g(rid), i(ndex), t(ime), …
fn catch_up_sport_with(
    f: &mut FastDsp,
    periph: &mut Peripherals,
    board: &mut DspSide,
    mut core: Option<&mut adsp219x::core::Core>,
    mut math: Option<&mut crate::mathosc::MathOsc>,
    tz_tap: Option<&crate::tzfm::TzTap>,
    mut hq: Option<&mut crate::dsp_kernels::HqFxState>,
    t: Time,
) {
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
        // Whole-frame `0x0F0F` TDM fast-path (`Start(0)..=Start(12)`, plus inactive
        // tail `12..=15` -> `Moment::Sync`), executing all 8 active channels and the
        // `0x00CE` + `0x0FFE` buffer swap in one shot when `core` is available.
        if f.moment == 0
            && let Some(te12) = f.deferred_swap_due()
            && te12 <= t
            && let Some(c) = core.as_deref_mut()
            && c.read_dm16_fast(0xF790) == 0
            && f.sport0_tx_irq >= 4
            && c.can_fast_isr(1u16 << f.sport0_tx_irq, 1u16 << f.sport0_tx_irq)
        {
            let i0 = FastDsp::index(&g, f.frame, 0);
            let te0 = g.edge_time(i0);
            let c_te0 = f.cycle_at(te0);
            timers_to(f, periph, board, c_te0);
            board.forward_voice_pins();
            board.codec.advance_to(te0);
            if board.codec.epochs != f.epoch {
                sync_grid(f, board);
                continue;
            }
            let c_te1 = f.cycle_at(g.edge_time(FastDsp::index(&g, f.frame, 2)));
            let prev1 = c_te1.saturating_sub(f.cycles_per_edge);
            let c_te12 = f.cycle_at(te12);
            let rx_raw = [
                board.codec.rx_channel(0),
                board.codec.rx_channel(1),
                board.codec.rx_channel(2),
                board.codec.rx_channel(3),
                board.codec.rx_channel(8),
                board.codec.rx_channel(9),
                board.codec.rx_channel(10),
                board.codec.rx_channel(11),
            ];
            let tx_f610 = c.read_dm16_fast(0xF610);
            let tx_f611 = c.read_dm16_fast(0xF611);
            let batch_tx = f.batch.tx_words;
            if let Some((tx_out, rx_out)) = f
                .sport
                .step_tdm_frame_0f0f(rx_raw, &batch_tx, tx_f610, tx_f611, prev1, c_te12)
            {
                const ACTIVE_CH: [u16; 8] = [0, 1, 2, 3, 8, 9, 10, 11];
                for (&ch, w) in ACTIVE_CH.iter().zip(tx_out) {
                    board.codec.tx_channel(ch, w);
                }
                for (k, w) in rx_out.into_iter().enumerate() {
                    #[allow(clippy::cast_possible_truncation)]
                    let ku = k as u16;
                    c.write_dm16_fast(0xF600 + ku, w);
                    c.write_dm16_fast(0xF618 + ku, w);
                }
                let mut next_tx = [0u16; 6];
                for (k, slot) in next_tx.iter_mut().enumerate() {
                    #[allow(clippy::cast_possible_truncation)]
                    let ku = k as u16;
                    let w = c.read_dm16_fast(0xF612 + ku);
                    c.write_dm16_fast(0xF608 + ku, w);
                    *slot = w;
                }
                f.batch.tx_words = next_tx;
                let (m5, m6) = {
                    let d = c.dag_bank(true);
                    (d.m[5], d.m[6])
                };
                {
                    let d = c.dag_bank_mut(1);
                    d.i[0] = 0xF60D;
                    d.i[1] = 0xF608;
                    d.i[2] = 0xF600;
                    d.i[3] = 0xF607;
                }
                c.write_dm16_fast(0xF790, m6);
                let iopg = c.iopg();
                let r = c.regs_bank_mut(1);
                r.ax0 = iopg;
                r.ay1 = 0x00F0;
                r.ax1 = rx_out[7];
                r.ar = rx_out[7];
                r.af = 0x00C0u16.wrapping_sub(f.batch.my1);
                c.record_batched_isrs(8, f.sport0_tx_irq);
                // Direct `0x0B80 -> RTS(0x0E03) -> DM(0xF78C)=0 -> LCALL 0x0200 -> 12 kHz phase -> 0x0B80`
                // fast-path: runs the verified 48 kHz audio kernel and 12 kHz control phase inline
                // so steady-state frames never bounce through `Core::run_fast` or DSP JIT.
                let mut ran_inline_audio = false;
                if m5 != 0
                    && m6 == 0
                    && matches!(c.pc(), 0x0B80..=0x0B83 | 0x0B8D..=0x0B90 | 0x0B99..=0x0B9C)
                    && c.peek_pc_stack() == Some(0x0E03)
                    && c.dmpg1() == 0
                    && c.dmpg2() == 0
                    && c.eff_mstat()
                        & (adsp219x::units::Mstat::M_MODE
                            | adsp219x::units::Mstat::SEC_REG
                            | adsp219x::units::Mstat::SEC_DAG)
                        == 0
                {
                    if f.loop_0e02_state == 0 {
                        let mem = c.mem();
                        let ok = mem
                            .get(0x0B80..0x0B80 + WAIT_0B80_LEN)
                            .is_some_and(|s| fnv1a_u32(s) == WAIT_0B80_HASH)
                            && mem
                                .get(0x0B8D..0x0B8D + WAIT_0B80_LEN)
                                .is_some_and(|s| fnv1a_u32(s) == WAIT_0B80_HASH)
                            && mem
                                .get(0x0B99..0x0B99 + WAIT_0B80_LEN)
                                .is_some_and(|s| fnv1a_u32(s) == WAIT_0B80_HASH)
                            && mem
                                .get(0x0E02..0x0E02 + LOOP_0E02_LEN)
                                .is_some_and(|s| fnv1a_u32(s) == LOOP_0E02_HASH);
                        f.loop_0e02_state = if ok { 1 } else { 2 };
                    }
                    if f.loop_0e02_state == 1 {
                        c.write_dm16_fast(0xF78C, 0);
                        let f7ac = c.read_dm16_fast(0xF7AC);
                        let run_phase = if f7ac == 0 {
                            let mut hq_fallback = if hq.is_none() {
                                f.hq_fx.as_ref().map(|h| h.lock().expect("hq fx"))
                            } else {
                                None
                            };
                            let hq_ref = hq.as_deref_mut().or(hq_fallback.as_deref_mut());
                            if let Some(m) = math.as_deref_mut() {
                                crate::dsp_kernels::run_audio_0200_direct(
                                    &mut f.audio_0200_state,
                                    c,
                                    Some(m),
                                    tz_tap,
                                    hq_ref,
                                )
                                .is_some()
                            } else if let Some(m_arc) = board.codec.math_osc.as_ref() {
                                let mut m = m_arc.lock().expect("math osc");
                                crate::dsp_kernels::run_audio_0200_direct(
                                    &mut f.audio_0200_state,
                                    c,
                                    Some(&mut m),
                                    tz_tap,
                                    hq_ref,
                                )
                                .is_some()
                            } else {
                                crate::dsp_kernels::run_audio_0200_direct(
                                    &mut f.audio_0200_state,
                                    c,
                                    None,
                                    tz_tap,
                                    hq_ref,
                                )
                                .is_some()
                            }
                        } else {
                            c.regs_mut().ar = f7ac;
                            true
                        };
                        if run_phase {
                            let next_phase = c.read_dm16_fast(0xF7A7);
                            let mut phase_state = f.phase_12khz_state;
                            let outcome = crate::dsp_kernels::run_12khz_phase(
                                &mut phase_state,
                                c,
                                next_phase,
                                tz_tap,
                                |addr, value| match periph.timers.classify_write(addr, value) {
                                    Some(true) => {}
                                    Some(false) => {
                                        periph.timers.write(addr, value, c_te12);
                                    }
                                    None => {
                                        timers_to(f, periph, board, c_te12);
                                        periph.io_write(5, addr, value, c_te12);
                                        let n = usize::from((addr - 0x200) / 8);
                                        let src = match n {
                                            0 => Source::Timer0,
                                            1 => Source::Timer1,
                                            _ => Source::Timer2,
                                        };
                                        if (addr & 7) != 6
                                            || f.heard(src)
                                            || periph.timers.irq_enabled(n)
                                        {
                                            f.stale = true;
                                            f.src_dirty = true;
                                            f.timer_stop_dirty = true;
                                        }
                                    }
                                },
                            );
                            f.phase_12khz_state = phase_state;
                            match outcome {
                                crate::dsp_kernels::PhaseOutcome::StayIdle0B80 => {
                                    c.set_pc_fast(0x0B80);
                                }
                                crate::dsp_kernels::PhaseOutcome::Call0B03 => {
                                    c.set_pc_fast(0x0B03);
                                }
                                crate::dsp_kernels::PhaseOutcome::Jump(pc) => {
                                    let _ = c.pop_pc_stack();
                                    c.set_pc_fast(pc);
                                }
                                crate::dsp_kernels::PhaseOutcome::Fallback => {
                                    let _ = c.pop_pc_stack();
                                    c.dag_mut().i[0] = next_phase;
                                    c.set_pc_fast(u32::from(next_phase));
                                }
                            }
                        } else {
                            let _ = c.pop_pc_stack();
                            c.push_pc_stack(0x0E08);
                            c.set_pc_fast(0x0200);
                        }
                        ran_inline_audio = true;
                    }
                }
                if !ran_inline_audio {
                    c.write_dm16_fast(0xF78C, m5);
                }
                f.pulses |= Source::Sport0Rx.bit();
                f.stale = true;
                f.moment = 32;
                continue;
            }
        }
        // Fast-skip inactive TDM channels 4..=7 (`moments 8..16`) and 12..=15 (`moments 25..32`)
        // for the 16-channel `0x0F0F` TDM mask.
        if f.idle_refill.is_none()
            && f.sport.tx_chan_mask() == 0x0F0F
            && f.sport.rx_chan_mask() == 0x0F0F
        {
            if f.moment == 8 {
                let i16 = FastDsp::index(&g, f.frame, 16);
                if g.edge_time(i16) <= t {
                    f.sport.skip_inactive_rx(8);
                    f.moment = 16;
                    continue;
                }
            } else if f.moment == 25 {
                let i32 = FastDsp::index(&g, f.frame, 32);
                if g.edge_time(i32) <= t {
                    f.sport.skip_inactive_rx(16);
                    f.moment = 32;
                    continue;
                }
            }
        }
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
                    let c_te = if f.sport.tx_refill_waiting() {
                        f.cycle_at(te)
                    } else {
                        0
                    };
                    let prev = c_te.saturating_sub(f.cycles_per_edge);
                    let (pulse, word) = f.sport.tx_edge(TxEdge::Start(c), prev);
                    if pulse {
                        if f.batch.armed
                            && f.batch.tx_pos < 6
                            && f.batch.count < 6
                            && !f.heard(Source::Sport0Rx)
                            && f.heard(Source::Sport0Tx)
                        {
                            let ar = f.sport.peek(8) & 0x00F0;
                            #[allow(clippy::cast_possible_wrap)]
                            let take_slot = (ar as i16) < (f.batch.my1 as i16);
                            if take_slot {
                                let rx = f.sport.read(3);
                                let rx_idx = usize::from(f.batch.count);
                                let tx_idx = usize::from(f.batch.tx_pos);
                                f.batch.rx_words[rx_idx] = rx;
                                let tx = f.batch.tx_words[tx_idx];
                                f.sport.write(2, tx, c_te + 21);
                                f.batch.last_ax1 = tx;
                                f.batch.last_ar = ar;
                                f.batch.last_af = ar.wrapping_sub(f.batch.my1);
                                f.batch.count += 1;
                                f.batch.tx_pos += 1;
                            } else {
                                f.batch.armed = false;
                                f.pulses |= Source::Sport0Tx.bit();
                            }
                        } else {
                            f.batch.armed = false;
                            f.pulses |= Source::Sport0Tx.bit();
                        }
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
    f.batch.armed = false;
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
            if let Some(te12) = f.deferred_swap_due() {
                at(f.cycle_at(te12), Cause::SportTx);
            } else if let Some(i) = next_sport_tx_stop(f, &g) {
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

/// Earliest SPORT0 TX refill edge that must actually stop the core (skipping up to
/// `6 - f.batch.count` private-buffer `take_slot` pulses when `f.batch.armed` is set).
fn next_sport_tx_stop(f: &FastDsp, grid: &FrameClock) -> Option<u64> {
    if !f.batch.armed
        || f.batch.tx_pos >= 6
        || f.batch.count >= 6
        || f.heard(Source::Sport0Rx)
        || f.idle_refill.is_some()
    {
        return match (f.idle_refill, next_tx_refill(f, grid)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }
    let port = &f.sport;
    if !port.tx_enabled() {
        return None;
    }
    let mask = port.tx_chan_mask();
    if mask == 0 {
        return None;
    }
    let mut frame = f.frame;
    let mut moment = f.moment;
    let mut loaded = port.tx_loaded();
    let mut in_frame = port.tx_in_frame();
    let mut rem = 6usize
        .saturating_sub(usize::from(f.batch.tx_pos))
        .min(6usize.saturating_sub(usize::from(f.batch.count)));
    #[allow(clippy::cast_possible_wrap)]
    let my1_i16 = f.batch.my1 as i16;
    loop {
        let (tf, tm) = if !loaded {
            if moment <= 30 {
                (frame, (moment + 1) & !1)
            } else {
                (frame + 1, 0)
            }
        } else if in_frame && moment <= 30 {
            let c0 = moment.div_ceil(2);
            let rem_bits = mask & (!0u16 << c0);
            if rem_bits != 0 {
                let c = rem_bits.trailing_zeros() as usize;
                if c < 15 {
                    (frame, 2 * (c + 1))
                } else {
                    (frame + 1, 0)
                }
            } else {
                let c = mask.trailing_zeros() as usize;
                if c < 15 {
                    (frame + 1, 2 * (c + 1))
                } else if moment >= 1 {
                    (frame + 2, 0)
                } else {
                    return None;
                }
            }
        } else {
            let c = mask.trailing_zeros() as usize;
            if c < 15 {
                (frame + 1, 2 * (c + 1))
            } else if moment >= 1 {
                (frame + 2, 0)
            } else {
                return None;
            }
        };
        #[allow(clippy::cast_possible_truncation)]
        let chan = (tm / 2) as u16;
        let ar = (chan & 0x0F) << 4;
        #[allow(clippy::cast_possible_wrap)]
        let take_slot = (ar as i16) < my1_i16;
        if rem == 0 || !take_slot {
            return Some(FastDsp::index(grid, tf, tm));
        }
        rem -= 1;
        // After auto-servicing this refill at `Start(chan)`, `tx_buf` is immediately
        // refilled; if `chan` is enabled in `mask`, `tx_edge` loads the shifter.
        loaded = (mask & (1u16 << chan)) != 0;
        in_frame = true;
        frame = tf;
        moment = tm + 1;
    }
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
            loop_0e02_state: 0,
            audio_0200_state: 0,
            phase_12khz_state: 0,
            sport0_tx_irq: 0,
            spi0_isr_state: 0,
            spi0_irq: 0,
            batch: SportBatch::default(),
            hq_fx: self.hq_fx.clone(),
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
        self.run_fast_impl(until, true);
    }

    #[allow(clippy::too_many_lines)]
    fn run_fast_impl(&mut self, until: Time, sync_codec_tail: bool) {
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
        let mut deferred_tail = false;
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
            if f.timer_stop_dirty
                || now >= f.timer_stop_cycle
                || chip.io.periph.timers.may_watch_input(2)
            {
                timers_to(f, &mut chip.io.periph, &mut chip.io.board, now);
            }
            if chip.io.board.codec.epochs != f.epoch || t_now >= f.sport_due {
                let defer = chip.core.jit_lean()
                    && !chip.core.irq_ready()
                    && matches!(
                        chip.core.pc(),
                        0x0B80..=0x0B83 | 0x0B8D..=0x0B90 | 0x0B99..=0x0B9C
                    )
                    && chip.core.read_dm16_fast(0xF78C) == 0
                    && f.deferred_swap_due().is_some_and(|te12| t_now < te12);
                if !defer {
                    catch_up_sport(
                        f,
                        &mut chip.io.periph,
                        &mut chip.io.board,
                        Some(&mut chip.core),
                        t_now,
                    );
                }
            }
            if f.batch.count != 0 {
                flush_sport_batch(f, &mut chip.core);
            }
            if chip.io.board.ss.pending_len() > 0 {
                apply_select(f, &mut chip.io.periph, &mut chip.io.board, t_now);
            }
            if f.lock_end.is_some_and(|l| l <= now) {
                let left = u64::from(chip.io.periph.clock.read(0x201));
                chip.io.periph.clock.skip(left.max(1));
                f.lock_end = None;
                f.stale = true;
                f.src_dirty = true;
            }
            if f.src_dirty || f.pulses != 0 {
                let bits = deliver(f, &mut chip.io.periph);
                if bits != 0 {
                    chip.core.raise_irq(bits);
                }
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
            if chip.core.jit_lean()
                && !chip.core.irq_ready()
                && matches!(
                    chip.core.pc(),
                    0x0B80..=0x0B83 | 0x0B8D..=0x0B90 | 0x0B99..=0x0B9C
                )
                && chip.core.read_dm16_fast(0xF78C) == 0
                && matches!(f.cause, Cause::SportTx)
                && !chip.io.periph.timers.may_watch_input(2)
                && f.lock_end.is_none()
                && f.deferred_swap_due().is_some()
            {
                let mut safe_end = end.min(f.timer_stop_cycle);
                if pc_every != 0 {
                    safe_end = safe_end.min(f.sampled_at.saturating_add(pc_every));
                }
                if chip.io.board.ss.pending_len() > 0 {
                    if f.heard(Source::FlagA) || f.heard(Source::FlagB) {
                        if let Some(ts) = chip.io.board.ss.next_change() {
                            safe_end = safe_end.min(f.cycle_at(ts));
                        }
                    } else if chip.io.periph.clock.spi_mode()
                        && f.heard(Source::Sport2RxSpi0)
                        && chip.io.periph.spi[0].select_may_raise()
                        && let Some((ts, _)) = chip.io.board.ss.pending().find(|&(_, level)| !level)
                    {
                        safe_end = safe_end.min(f.cycle_at(ts));
                    }
                }
                let mut advanced = false;
                let math_arc = chip.io.board.codec.math_osc.clone();
                let mut math_guard = math_arc.as_ref().map(|m| m.lock().expect("math osc"));
                let hq_arc = f.hq_fx.clone();
                let mut hq_guard = hq_arc.as_ref().map(|h| h.lock().expect("hq fx"));
                let tz_arc = chip.io.board.codec.tz_tap.clone();
                let tz_ref = tz_arc.as_deref();
                while let Some(te12) = f.deferred_swap_due() {
                    let c12 = f.cycle_at(te12);
                    if end < c12 {
                        let cur = chip.core.cycles();
                        if end > cur {
                            chip.core.idle_until(end);
                            self.steps += end - cur;
                        }
                        deferred_tail = true;
                        advanced = true;
                        break;
                    }
                    if c12 >= safe_end {
                        break;
                    }
                    let cur = chip.core.cycles();
                    if c12 > cur {
                        chip.core.idle_until(c12);
                        self.steps += c12 - cur;
                    }
                    catch_up_sport_with(
                        f,
                        &mut chip.io.periph,
                        &mut chip.io.board,
                        Some(&mut chip.core),
                        math_guard.as_deref_mut(),
                        tz_ref,
                        hq_guard.as_deref_mut(),
                        te12,
                    );
                    advanced = true;
                    if f.timer_stop_dirty
                        || chip.io.periph.timers.may_watch_input(2)
                        || chip.core.irq_ready()
                        || !matches!(
                            chip.core.pc(),
                            0x0B80..=0x0B83 | 0x0B8D..=0x0B90 | 0x0B99..=0x0B9C
                        )
                        || chip.core.read_dm16_fast(0xF78C) != 0
                    {
                        break;
                    }
                }
                drop(hq_guard);
                drop(math_guard);
                if deferred_tail {
                    break;
                }
                if advanced {
                    continue;
                }
            }
            let limit = end.min(f.stop.max(now + 1));
            if chip.core.jit_lean()
                && limit == end
                && end < f.stop
                && !chip.core.irq_ready()
                && matches!(
                    chip.core.pc(),
                    0x0B80..=0x0B83 | 0x0B8D..=0x0B90 | 0x0B99..=0x0B9C
                )
                && chip.core.read_dm16_fast(0xF78C) == 0
            {
                chip.core.idle_until(end);
                self.steps += end - now;
                break;
            }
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
        let chip = &mut self.chip;
        let io = &mut chip.io;
        if let Some(f) = self.fast_dsp.as_deref_mut() {
            let defer_end = deferred_tail
                || (!sync_codec_tail
                    && chip.core.jit_lean()
                    && f.deferred_swap_due().is_some_and(|te12| until < te12));
            if !defer_end && (io.board.codec.epochs != f.epoch || until >= f.sport_due) {
                catch_up_sport(
                    f,
                    &mut io.periph,
                    &mut io.board,
                    Some(&mut chip.core),
                    until,
                );
            }
            if f.batch.count != 0 {
                flush_sport_batch(f, &mut chip.core);
            }
            // The PIC clocks SPI0 next, with the select as it is by now.
            if io.board.ss.pending_len() > 0 {
                apply_select(f, &mut io.periph, &mut io.board, until);
            }
            f.ss_left = io.board.ss.pending_len();
            if sync_codec_tail {
                if defer_end {
                    timers_to(f, &mut io.periph, &mut io.board, f.cycle_at(until));
                    io.board.forward_voice_pins();
                }
                io.board.codec.advance_to(until);
            }
        } else if sync_codec_tail {
            io.board.codec.advance_to(until);
        }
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
    #[allow(clippy::too_many_lines)]
    pub fn spi_word(&mut self, last_edge: [Time; 2], mosi: u8, sck_rest: bool) -> Option<u8> {
        let cpol = self.chip.io.periph.spi[0].ctl() & adsp2191::spi::ctl::CPOL != 0;
        // The leading edge (away from CPOL) samples with clock phase 0.
        let edge = last_edge[usize::from(!cpol)];
        let (t, t_cycle) = self.fast_dsp.as_deref().map_or((edge, None), |f| {
            // The pin is seen on the next HCLK edge; RXS follows `RXS_LATENCY` edges
            // later and the interrupt one more.
            let h = f.hclk_at(f.cycle_at(edge) + f.div - 1);
            let lat = u64::from(adsp2191::spi::RXS_LATENCY) + 1;
            let cyc = f.hclk_cycle(h + lat);
            (f.time_of(cyc), Some(cyc))
        });
        if self.state == super::DspState::Running
            && self.fast_dsp.is_some()
            && self.chip.core.jit_lean()
            && self.reset_n.next_change().is_none()
        {
            if self.t < t {
                let mut fast_idled = false;
                if let Some(f) = self.fast_dsp.as_deref_mut() {
                    let chip = &mut self.chip;
                    let deferred_due = f.deferred_swap_due();
                    let due_t = deferred_due.unwrap_or(f.sport_due);
                    if chip.io.board.codec.epochs == f.epoch
                        && t < due_t
                        && f.lock_end.is_none()
                        && f.batch.count == 0
                        && !chip.io.periph.timers.may_watch_input(2)
                    {
                        if chip.io.board.ss.pending_len() > 0 {
                            apply_select(f, &mut chip.io.periph, &mut chip.io.board, t);
                        }
                        if !f.heard_dirty
                            && !f.src_dirty
                            && (f.pulses & f.heard_mask) == 0
                            && !f.timer_stop_dirty
                            && (!f.stale
                                || (deferred_due.is_some() && chip.io.board.ss.pending_len() == 0))
                        {
                            let end = t_cycle.unwrap_or_else(|| f.cycle_at(t));
                            let now = chip.core.cycles();
                            let stop_ok = end < f.stop
                                || (deferred_due.is_some()
                                    && (matches!(f.cause, Cause::SportTx) || f.stale));
                            if now < end
                                && stop_ok
                                && end < f.timer_stop_cycle
                                && !chip.core.irq_ready()
                                && matches!(
                                    chip.core.pc(),
                                    0x0B80..=0x0B83 | 0x0B8D..=0x0B90 | 0x0B99..=0x0B9C
                                )
                                && chip.core.read_dm16_fast(0xF78C) == 0
                            {
                                chip.core.idle_until(end);
                                self.steps += end - now;
                                f.ss_left = chip.io.board.ss.pending_len();
                                self.t = t;
                                fast_idled = true;
                            }
                        }
                    }
                }
                if !fast_idled {
                    self.run_fast_impl(t, false);
                }
            }
        } else {
            self.advance_to(t);
        }
        if self.state != super::DspState::Running || self.fast_dsp.is_none() {
            return None;
        }
        let chip = &mut self.chip;
        if !chip.io.periph.clock.spi_mode() {
            return None;
        }
        let out = chip.io.periph.spi[0].slave_word(u16::from(mosi), sck_rest);
        if let Some(f) = self.fast_dsp.as_deref_mut() {
            if chip.core.jit_lean()
                && (f.pulses & f.heard_mask) == 0
                && chip.io.periph.spi[0].irq()
                && f.heard(Source::Sport2RxSpi0)
                && f.spi0_irq >= 4
            {
                let fast_bypass = !f.heard_dirty
                    && !f.timer_stop_dirty
                    && !chip.io.periph.timers.may_watch_input(2)
                    && chip.io.board.ss.pending_len() == 0
                    && f.lock_end.is_none()
                    && chip.core.cycles() + 40 < f.timer_stop_cycle
                    && f.deferred_swap_due().is_some_and(|te12| t < te12);
                let can_bypass_stop = if fast_bypass {
                    true
                } else {
                    if f.stale {
                        refresh_stop(f, &chip.io.periph, &chip.io.board, chip.core.cycles());
                    }
                    chip.core.cycles() + 40 < f.stop
                        || (matches!(f.cause, Cause::SportTx)
                            && chip.core.cycles() + 40 < f.timer_stop_cycle
                            && f.deferred_swap_due().is_some_and(|te12| t < te12))
                };
                if can_bypass_stop {
                    if f.src_dirty {
                        f.src_dirty = false;
                        f.src_levels = chip.io.periph.sources();
                    }
                    if f.spi0_isr_state == 0 {
                        let mem = chip.core.mem();
                        let ok = SPI0_HASHES.iter().all(|&(pc, len, hash)| {
                            mem.get(pc..pc + len).is_some_and(|s| fnv1a_u32(s) == hash)
                        });
                        f.spi0_isr_state = if ok { 1 } else { 2 };
                    }
                    let spi_bit = 1u16 << f.spi0_irq;
                    if f.spi0_isr_state == 1 && chip.core.can_fast_isr(spi_bit, spi_bit) {
                        let st = chip.core.read_dm16_fast(0xF78B);
                        let m = u16::from(mosi);
                        #[allow(clippy::type_complexity)]
                        let handled: Option<(
                            Option<u16>,
                            Option<(u16, u16)>,
                            u64,
                        )> = match st {
                            0x13EE => match mosi {
                                0xF2 => {
                                    chip.core.write_dm16_fast(0xF78B, 0x127E);
                                    Some((None, None, 26))
                                }
                                0xFF => Some((None, None, 24)),
                                0xEA => {
                                    let v = u16::from(chip.core.read_dm16_fast(0xF7E4) != 0);
                                    Some((Some(v), None, 29))
                                }
                                0xFD => {
                                    let on = chip.core.read_dm16_fast(0xF7A0) & 1 != 0;
                                    Some((None, Some((if on { 0x003 } else { 0x002 }, 0x0040)), 30))
                                }
                                0xFE => {
                                    let on = chip.core.read_dm16_fast(0xF7A1) & 1 != 0;
                                    Some((None, Some((if on { 0x003 } else { 0x002 }, 0x0080)), 30))
                                }
                                b if b < 0xE3 => {
                                    chip.core.write_dm16_fast(0xF781, m);
                                    chip.core.write_dm16_fast(0xF78B, 0x125A);
                                    Some((None, None, 26))
                                }
                                _ => None,
                            },
                            0x125A => {
                                chip.core.write_dm16_fast(0xF78B, 0x13EE);
                                let p = chip.core.read_dm16_fast(0xF781);
                                if p == 0xCD {
                                    chip.core.write_dm16_fast(0xF7A5, m);
                                } else if p == 0xCE {
                                    let lo = chip.core.read_dm16_fast(0xF7A5);
                                    chip.core.write_dm16_fast(0xF7A6, lo.wrapping_add(m << 8));
                                } else {
                                    chip.core.write_dm16_fast(0xF622u16.wrapping_add(p), m);
                                    let m1 = chip.core.dag_bank(true).m[1];
                                    if p == 0x0A {
                                        chip.core.write_dm16_fast(0xF7AA, m1);
                                        chip.core.write_dm16_fast(0xF7FD, m);
                                    } else if p == 0x0E {
                                        chip.core.write_dm16_fast(0xF7AB, m1);
                                        chip.core.write_dm16_fast(0xF7FE, m);
                                    }
                                }
                                Some((None, None, 28))
                            }
                            0x127E => {
                                chip.core.write_dm16_fast(0xF78B, 0x1254);
                                if mosi == 0 || mosi == 8 {
                                    let osc2 = mosi == 8;
                                    let (
                                        flag_e,
                                        flag_c,
                                        dac_buf,
                                        dac_out,
                                        rng_out,
                                        rng_in,
                                        per_lo_a,
                                        per_hi_a,
                                        io_base,
                                        hooks,
                                    ) = if osc2 {
                                        (
                                            0xF79Fu16,
                                            0xF79Du16,
                                            0xF79Bu16,
                                            0xF70Du16,
                                            0xF7A1u16,
                                            0xF7A4u16,
                                            0xF798u16,
                                            0xF799u16,
                                            0x020Cu16,
                                            [0x12B0u32, 0x12B2, 0x12B4],
                                        )
                                    } else {
                                        (
                                            0xF79Eu16,
                                            0xF79Cu16,
                                            0xF79Au16,
                                            0xF705u16,
                                            0xF7A0u16,
                                            0xF7A3u16,
                                            0xF793u16,
                                            0xF794u16,
                                            0x0204u16,
                                            [0x128Eu32, 0x1290, 0x1292],
                                        )
                                    };
                                    if chip.core.read_dm16_fast(0xF73E) == 0 {
                                        if chip.core.read_dm16_fast(flag_e) != 0 {
                                            chip.core.write_dm16_fast(flag_e, 0);
                                            chip.core.write_dm16_fast(flag_c, 0);
                                            let v = chip.core.read_dm16_fast(dac_buf);
                                            chip.core.write_dm16_fast(dac_out, v);
                                            let r = chip.core.read_dm16_fast(rng_in);
                                            chip.core.write_dm16_fast(rng_out, r);
                                        } else if chip.core.read_dm16_fast(flag_c) == 0 {
                                            let lo = chip.core.read_dm16_fast(per_lo_a);
                                            let hi = chip.core.read_dm16_fast(per_hi_a);
                                            let c_wr = chip.core.cycles() + 26;
                                            let saved_ar = chip.core.regs().ar;
                                            for (k, (io_a, val)) in [
                                                (io_base, lo),
                                                (io_base + 1, hi),
                                                (io_base + 2, 0x00F0),
                                            ]
                                            .into_iter()
                                            .enumerate()
                                            {
                                                chip.core.regs_mut().ar = val;
                                                let _ = chip.core.run_hook(hooks[k]);
                                                match chip
                                                    .io
                                                    .periph
                                                    .timers
                                                    .classify_write(io_a, val)
                                                {
                                                    Some(true) => {}
                                                    Some(false) => {
                                                        chip.io
                                                            .periph
                                                            .timers
                                                            .write(io_a, val, c_wr);
                                                    }
                                                    None => {
                                                        timers_to(
                                                            f,
                                                            &mut chip.io.periph,
                                                            &mut chip.io.board,
                                                            c_wr,
                                                        );
                                                        chip.io.periph.io_write(5, io_a, val, c_wr);
                                                        let n = usize::from((io_a - 0x200) / 8);
                                                        let src = match n {
                                                            0 => Source::Timer0,
                                                            1 => Source::Timer1,
                                                            _ => Source::Timer2,
                                                        };
                                                        if (io_a & 7) != 6
                                                            || f.heard(src)
                                                            || chip.io.periph.timers.irq_enabled(n)
                                                        {
                                                            f.stale = true;
                                                            f.src_dirty = true;
                                                            f.timer_stop_dirty = true;
                                                        }
                                                    }
                                                }
                                            }
                                            chip.core.regs_mut().ar = saved_ar;
                                            let r = chip.core.read_dm16_fast(rng_in);
                                            chip.core.write_dm16_fast(rng_out, r);
                                        }
                                    }
                                    let val = chip.core.read_dm16_fast(dac_out);
                                    chip.core.write_dm16_fast(0xF746, val >> 8);
                                    Some((Some(val & 0xFF), None, 40))
                                } else {
                                    let val = chip.core.read_dm16_fast(0xF705u16.wrapping_add(m));
                                    chip.core.write_dm16_fast(0xF746, val >> 8);
                                    Some((Some(val & 0xFF), None, 35))
                                }
                            }
                            0x1254 => {
                                chip.core.write_dm16_fast(0xF78B, 0x1250);
                                let hi = chip.core.read_dm16_fast(0xF746);
                                Some((Some(hi), None, 24))
                            }
                            0x1250 => {
                                chip.core.write_dm16_fast(0xF78B, 0x13EE);
                                Some((None, None, 22))
                            }
                            _ => None,
                        };
                        if let Some((tdbr, flag_wr, cyc)) = handled {
                            let now = chip.core.cycles();
                            // Consume RDBR (clears RXS, just like `AY0 = IO(4, 0x004)`).
                            let _ = chip.io.periph.spi[0].read(4);
                            if let Some(v) = tdbr {
                                chip.io.periph.spi[0].write(3, v);
                            }
                            if let Some((off, mask)) = flag_wr {
                                chip.io.periph.io_write(6, off, mask, now + 18);
                                let tf = f.time_of(now + 18);
                                update_flags(&mut chip.io.periph, &mut chip.io.board, tf);
                            }
                            let bit = Source::Sport2RxSpi0.bit();
                            if chip.io.periph.spi[0].irq() {
                                f.src_levels |= bit;
                            } else {
                                f.src_levels &= !bit;
                            }
                            let _ = chip.io.periph.sic.update(f.src_levels);
                            chip.core.finish_fast_isr(cyc, f.spi0_irq);
                            self.steps += cyc;
                            return out.map(|w| (w & 0xFF) as u8);
                        }
                    }
                }
            }
            if !f.src_dirty && f.pulses == 0 {
                let bit = Source::Sport2RxSpi0.bit();
                if chip.io.periph.spi[0].irq() {
                    f.src_levels |= bit;
                } else {
                    f.src_levels &= !bit;
                }
                let bits = chip.io.periph.sic.update(f.src_levels);
                if bits != 0 {
                    chip.core.raise_irq(bits);
                }
            } else {
                f.src_dirty = true;
                let bits = deliver(f, &mut chip.io.periph);
                if bits != 0 {
                    chip.core.raise_irq(bits);
                }
            }
        }
        out.map(|w| (w & 0xFF) as u8)
    }
}

/// Applies slave-select changes up to `t` to SPI0 and the flags.
#[inline]
fn apply_select(f: &mut FastDsp, periph: &mut Peripherals, board: &mut DspSide, t: Time) {
    let mut changed = false;
    let watch_flags = f.heard(Source::FlagA) || f.heard(Source::FlagB);
    while let Some((ts, level)) = board.ss.pop_change_before(t) {
        let prev_spi = periph.spi[0].irq();
        periph.spi[0].slave_select(level);
        if watch_flags {
            let prev_flags = (periph.flags.irq_a(), periph.flags.irq_b());
            update_flags(periph, board, ts);
            if (periph.flags.irq_a(), periph.flags.irq_b()) != prev_flags {
                changed = true;
            }
        } else {
            let pf_in = PF_STRAPS | u16::from(level);
            periph.pins.pf_in = pf_in;
            if periph.flags.needs_tick(pf_in) {
                periph.flags.tick(pf_in);
            }
        }
        if periph.spi[0].irq() != prev_spi {
            changed = true;
        }
    }
    if changed || watch_flags {
        f.stale = true;
        f.src_dirty = true;
    }
}
