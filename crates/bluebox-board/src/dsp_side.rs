//! The ADSP-2191 on the board: its pins, the boot flash, the codec on SPORT0, reset
//! and strap latching, and the clock that maps core cycles onto board time.

use std::collections::HashMap;

use adsp2191::peripherals::Peripherals;
use adsp2191::spi::Spi;
use adsp2191::sport::Sport;
use adsp2191::{Board, BootReport, Chip, ChipConfig, Pins, Space, Straps};

use crate::codec_side::CodecSide;
use crate::flash::Flash;
use crate::net::Net;
use crate::params::BoardParams;
use crate::time::{ClockDomain, Ticker, Time};

mod fast;

pub use fast::FastStats;

/// DSP CLKIN crystal.
pub const CLKIN_HZ: u64 = 10_000_000;

/// PF input levels from the straps: PF4 tied to 3.3 V; PF1, PF2, PF5 tied to ground;
/// PF3, PF6, PF7 pulled down (100 kΩ). PF0 comes from the PIC.
const PF_STRAPS: u16 = 1 << 4;

/// Everything on the DSP's pins.
pub struct DspSide {
    /// The boot flash on `BMS`/`RD`/`WR`.
    pub flash: Flash,
    /// The codec on SPORT0.
    pub codec: CodecSide,
    /// Board time of the core cycle being executed.
    pub now: Time,
    /// SCK0 (PIC SCK inverted).
    pub sck: Net,
    /// MOSI0 (PIC SDO inverted).
    pub mosi: Net,
    /// PF0 / SPISS0 / MSEL0 (PIC RA2 inverted).
    pub ss: Net,
    /// Boot-space reads since the last reset (for boot timing).
    pub boot_reads: u64,
    /// Core cycle ↔ board time while running: cycle `base + n` starts at
    /// `origin + domain.time_of(n)`.
    cycle_map: Option<(u64, Time, ClockDomain)>,
    /// Codec edges processed when the chip last sampled the codec's pins.
    seen_edges: u64,
    /// The HCLK count at the last [`Board::hclk`] call.
    seen_hclk: u64,
    /// Whether [`Board::skipped_hclks`] follows SCK and MOSI for SPI0.
    spi_lane: bool,
    /// MISO levels driven at HCLK edges ticked by [`Board::skipped_hclks`], and the
    /// level before the first.
    miso_log: Vec<(Time, Option<bool>)>,
    miso_seen: Option<bool>,
    /// Fast engine: the latched cycle count (`CNT0`–`CNT3`).
    cnt_latch: u64,
    /// Fast engine: timer pin levels and PF6/PF7 output levels noted at the given
    /// times, waiting to be recorded.
    pending_timer_pins: Vec<(Time, [bool; 3])>,
    pending_pf: Vec<(Time, u8)>,
    /// Fast engine: how many of the pending pin changes have gone to the voice board
    /// already, the timer and PF6/PF7 levels it has been given, and the 74AHCT08 delay
    /// of the range-switch drives.
    voice_fwd: (usize, usize),
    voice_tmr: [bool; 2],
    voice_pf: u8,
    pf_delay: Time,
}

impl std::fmt::Debug for DspSide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DspSide")
            .field("now", &self.now)
            .field("codec", &self.codec)
            .finish_non_exhaustive()
    }
}

impl Board for DspSide {
    fn ext_read(&mut self, space: Space, phys: u32) -> u16 {
        match space {
            Space::Boot => {
                self.boot_reads += 1;
                // D8–D15 are not connected: an 8-bit bus.
                0xFF00 | u16::from(self.flash.read(phys, self.now))
            }
            // ASSUMPTION: nothing else is on the bus; an undriven bus reads all ones.
            _ => 0xFFFF,
        }
    }

    fn ext_write(&mut self, space: Space, phys: u32, value: u16) {
        if space == Space::Boot {
            // D8–D15 are not connected.
            self.flash.write(phys, value.to_le_bytes()[0], self.now);
        }
    }

    fn skipped_hclks(&mut self, first: u64, n: u64, div: u64, hclk: u64, periph: &mut Peripherals) {
        let Some((base, origin, domain)) = self.cycle_map else {
            return;
        };
        let saved = self.now;
        // HCLK edge `h` (from `first`, every `div` cycles) starts at `tk.now()`.
        let mut tk = domain.ticker(origin);
        tk.advance_by(first - base);
        let mut h = first;
        let last = first + (n - 1) * div;
        let t_last = origin + domain.time_of(last - base);
        let spi_ss = 1 << periph.spi[0].ss_pf();
        loop {
            // The next change the ports have not seen: a codec edge, or SCK/MOSI when
            // SPI0 follows them here.
            let codec = self.codec.edge_time(self.seen_edges);
            let spi = if self.spi_lane {
                [self.sck.next_change(), self.mosi.next_change()]
                    .into_iter()
                    .flatten()
                    .min()
            } else {
                None
            };
            let te = spi.map_or(codec, |t| t.min(codec));
            if te > t_last {
                break;
            }
            // The HCLK edge that first sees it, and what `hclk` does there for the codec,
            // SPORT0 and SPI0 (nothing else changes within a quiet run).
            while tk.now() < te {
                for _ in 0..div {
                    tk.advance();
                }
                h += div;
            }
            let t = tk.now();
            self.now = t;
            self.seen_hclk = hclk + (h - first) / div + 1;
            let pins = &mut periph.pins;
            if self.spi_lane {
                let (sck, mosi) = (self.sck.at(t), self.mosi.at(t));
                pins.spi[0].sck_in = sck;
                pins.spi[0].mosi_in = mosi;
                pins.sport[2].tclk_in = sck;
                pins.sport[2].tfs_in = mosi;
            }
            let s0 = &mut pins.sport[0];
            self.codec.dt = s0.dt_en && s0.dt_out;
            self.codec.advance_to(t);
            self.seen_edges = self.codec.edges();
            let cp = self.codec.codec.pins;
            s0.tclk_in = cp.abclk;
            s0.rclk_in = cp.abclk;
            s0.rfs_in = cp.alrclk;
            s0.tfs_in = false;
            s0.dr_in = cp.asdata[0];
            let sport = &mut periph.sport[0];
            if sport.needs_tick(s0) {
                sport.tick(s0);
                debug_assert!(
                    !sport.tx_irq() && !sport.rx_irq(),
                    "SPORT0 lane tick at {h}"
                );
            }
            if self.spi_lane {
                let ss = pins.pf_in & spi_ss != 0;
                let (spi, sp) = (&mut periph.spi[0], &mut pins.spi[0]);
                if spi.needs_tick(*sp, ss) {
                    spi.tick(sp, ss);
                    let miso = sp.miso_en.then_some(sp.miso_out);
                    if self.miso_log.last().map_or(self.miso_seen, |&(_, m)| m) != miso {
                        self.miso_log.push((t, miso));
                    }
                }
            }
        }
        self.now = saved;
    }

    fn at_cycle(&mut self, cycle: u64) {
        if let Some((base, origin, domain)) = self.cycle_map {
            self.now = origin + domain.time_of(cycle - base);
        }
    }

    #[inline]
    fn hclk(&mut self, pins: &mut Pins) {
        let t = self.now;
        self.seen_hclk = pins.hclk;
        let sck = self.sck.at(t);
        let mosi = self.mosi.at(t);
        let ss = self.ss.at(t);
        pins.spi[0].sck_in = sck;
        pins.spi[0].mosi_in = mosi;
        // The same pins are TCLK2/TFS2 when SPORT2 owns them.
        pins.sport[2].tclk_in = sck;
        pins.sport[2].tfs_in = mosi;
        pins.pf_in = PF_STRAPS | u16::from(ss);
        pins.tmr_in[2] = self.codec.comp_out.at(t);
        pins.rxd = false;
        let s0 = &mut pins.sport[0];
        self.codec.dt = s0.dt_en && s0.dt_out;
        self.codec.advance_to(t);
        self.seen_edges = self.codec.edges();
        let c = self.codec.codec.pins;
        s0.tclk_in = c.abclk;
        s0.rclk_in = c.abclk;
        s0.rfs_in = c.alrclk;
        s0.tfs_in = false;
        s0.dr_in = c.asdata[0];
    }
}

impl DspSide {
    /// A board around the chip with the given flash and codec, nets at rest.
    #[must_use]
    pub fn new(flash: Flash, codec: CodecSide) -> Self {
        Self {
            flash,
            codec,
            now: Time::ZERO,
            sck: Net::new(true),
            mosi: Net::new(true),
            ss: Net::new(true),
            boot_reads: 0,
            cycle_map: None,
            seen_edges: 0,
            seen_hclk: 0,
            spi_lane: false,
            miso_log: Vec::new(),
            miso_seen: None,
            cnt_latch: 0,
            pending_timer_pins: Vec::new(),
            pending_pf: Vec::new(),
            voice_fwd: (0, 0),
            voice_tmr: [false; 2],
            voice_pf: 0,
            pf_delay: Time::ZERO,
        }
    }

    /// The earliest time after which an input pin the chip samples on its HCLK edges
    /// may change (nets from the PIC, the codec's serial pins, and the comparator when
    /// `comparator` is set). With `lane` the codec's serial clock edges are left to
    /// [`Board::skipped_hclks`] instead, and with `spi_lane` SCK and MOSI.
    fn next_input_change(&self, comparator: bool, lane: bool, spi_lane: bool) -> Option<Time> {
        let c = &self.codec;
        if !lane && c.edges() != self.seen_edges {
            // Edges processed after the last sample (at the end of a run).
            return Some(Time::ZERO);
        }
        let spi = |n: &Net| if spi_lane { None } else { n.next_change() };
        [
            spi(&self.sck),
            spi(&self.mosi),
            self.ss.next_change(),
            if lane {
                c.next_register_change()
            } else {
                c.next_pin_change()
            },
            comparator.then(|| c.next_edge_time()),
            if comparator {
                c.comp_out.next_change()
            } else {
                None
            },
        ]
        .into_iter()
        .flatten()
        .min()
    }

    /// Whether [`Self::skipped_hclks`] can follow SCK and MOSI for SPI0 (`spi`, with
    /// the select at `ss`), and if so up to when. `gap` is an HCLK period: SCK
    /// changes closer than that are left to full edges.
    fn spi_lane(&self, spi: &Spi, ss: bool, gap: Time) -> SpiLane {
        const SCAN: usize = 64;
        if ss {
            return if spi.deaf_while_deselected() {
                SpiLane::Until(None)
            } else {
                SpiLane::Off
            };
        }
        let levels = self.sck.pending().take(SCAN).map(|(_, l)| l);
        let Some(idx) = spi.quiet_slave_edges(levels) else {
            return SpiLane::Off;
        };
        let mut prev: Option<Time> = None;
        for (k, (t, _)) in self.sck.pending().take(SCAN).enumerate() {
            if prev.is_some_and(|p| t.saturating_sub(p) <= gap) {
                return SpiLane::Until(prev);
            }
            if k == idx as usize || k + 1 == SCAN {
                return SpiLane::Until(Some(t));
            }
            prev = Some(t);
        }
        SpiLane::Until(None)
    }

    /// When the codec clocks SPORT0 in a configuration [`Self::skipped_hclks`] can
    /// follow: the time of the first codec edge whose HCLK edge must run in full (one
    /// that may make the port request an interrupt, or end its frame).
    fn lane_limit(&self, sport: &Sport) -> Option<Time> {
        let c = &self.codec;
        let p = u64::from(c.codec.packed_aux_phase()?);
        let (drive, sample) = sport.quiet_clock_edges()?;
        if c.edges() != self.seen_edges {
            // An edge processed at the end of a run: let the port see it in full.
            return Some(c.edge_time(self.seen_edges));
        }
        // The next edge raises ABCLK (drives) at an even phase, lowers it (samples) at
        // an odd one; edges then alternate.
        let off = |k: u32, rising: bool| {
            let k = u64::from(k);
            if (p % 2 == 0) == rising {
                2 * k
            } else {
                2 * k + 1
            }
        };
        Some(c.edge_time(c.edges() + off(drive, true).min(off(sample, false))))
    }
}

/// Whether a quiet run leaves SPI0's inputs to [`DspSide::skipped_hclks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpiLane {
    /// SCK and MOSI changes run their HCLK edges in full.
    Off,
    /// Followed in the quiet run, up to the SCK change at the given time (exclusive).
    Until(Option<Time>),
}

/// DSP execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DspState {
    /// `RESET` held low.
    Reset,
    /// Released; the boot ROM is loading from flash until the given time.
    Booting {
        /// When the loaded program starts.
        until: Time,
    },
    /// Executing.
    Running,
    /// The boot ROM could not load anything (unsupported boot mode or bad stream).
    BootFailed,
}

/// One reset release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootRecord {
    /// Reset released.
    pub released: Time,
    /// Straps latched.
    pub straps: Straps,
    /// Boot result.
    pub result: Result<BootReport, adsp2191::BootError>,
    /// Boot-space bytes read by the boot ROM.
    pub reads: u64,
    /// When the program started.
    pub running_at: Option<Time>,
}

/// A level change on a DSP timer pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimerEdge {
    /// Board time.
    pub t: Time,
    /// Timer 0 (left voice oscillator reset) or 1 (right).
    pub timer: u8,
    /// New level.
    pub level: bool,
}

/// A logic-level change on a board net worth reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogicEvent {
    /// Board time (at the destination, delays included).
    pub t: Time,
    /// Which net.
    pub net: LogicNet,
    /// New level.
    pub level: bool,
}

/// Reported logic nets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogicNet {
    /// DSP PF6 through the 5 V buffer: the left voice's switched RA current.
    OscRaLeft,
    /// DSP PF7 through the 5 V buffer: the right voice's switched RA current.
    OscRaRight,
    /// PIC RE1: high = four-pole filter (CAPA/CAPB grounded).
    FourPole,
    /// The DSP's `RESET` input (low = held).
    DspReset,
    /// The comparator output into TMR2.
    Comparator,
}

/// Set-up applied to each new DSP core.
pub type CoreSetup = Box<dyn Fn(&mut adsp219x::core::Core) + Send>;

/// The DSP chip with its reset logic and clock.
pub struct DspRunner {
    /// The chip.
    pub chip: Chip<DspSide>,
    /// State.
    pub state: DspState,
    /// `RESET` input (PIC RD7 inverted; low = reset).
    pub reset_n: Net,
    /// `OPMODE` input (decoder output 7).
    pub opmode: Net,
    /// MISO0 as driven (`None` = three-state), output delay included.
    pub miso: Net<Option<bool>>,
    t: Time,
    /// Run stretches of cycles that need no peripheral work without per-cycle
    /// overhead (the result is identical either way; off = the reference path).
    pub fast: bool,
    /// `(until, ticker origin, ticker cycle of the first cycle after until)`.
    until_rel: (Time, Time, u64),
    /// Cycles run quietly, and the number of quiet runs (statistics).
    pub quiet_cycles: u64,
    /// See `quiet_cycles`.
    pub quiet_runs: u64,
    clkin: ClockDomain,
    cclk: ClockDomain,
    ticker: Ticker,
    next_t: Time,
    last_hclk: u64,
    last_pll: (u16, bool),
    miso_last: Option<bool>,
    tmr_last: [bool; 2],
    pf_last: u8,
    params: BoardParams,
    sample_count: u32,
    /// Core cycles executed (all resets).
    pub steps: u64,
    /// Timer pin edges (oscillator resets), oldest first.
    pub timer_edges: Vec<TimerEdge>,
    /// Flag-pin and reset events.
    pub logic: Vec<LogicEvent>,
    /// Sampled PC histogram.
    pub pc_hist: HashMap<u32, u64>,
    /// First time each IRPTL bit's interrupt was taken.
    pub first_irq: [Option<Time>; 16],
    /// Every reset release.
    pub boots: Vec<BootRecord>,
    /// The fast engine's state while the program runs in it.
    fast_dsp: Option<Box<fast::FastDsp>>,
    /// Shared optional HQ 48 kHz DSP FX processor state (`BoardParams::hq_dsp_fx`).
    pub(crate) hq_fx: Option<std::sync::Arc<std::sync::Mutex<crate::dsp_kernels::HqFxState>>>,
    /// Applied to every new core (the chip is rebuilt at each reset release), e.g. to
    /// register PC hooks.
    pub core_setup: Option<CoreSetup>,
}

impl std::fmt::Debug for DspRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DspRunner")
            .field("state", &self.state)
            .field("t", &self.t)
            .field("steps", &self.steps)
            .finish_non_exhaustive()
    }
}

impl DspRunner {
    /// A DSP held in reset, with its board.
    #[must_use]
    pub fn new(side: DspSide, params: &BoardParams) -> Self {
        let clkin = ClockDomain::from_hz(CLKIN_HZ, params.crystals.dsp_ppm);
        let mut chip = Chip::new(side, Self::config(clkin, Straps::default()));
        chip.io.periph.timers.record = false;
        chip.core.set_jit(params.dsp.jit);
        chip.core.set_jit_lean(params.dsp.lean_jit);
        Self {
            chip,
            state: DspState::Reset,
            reset_n: Net::new(false),
            opmode: Net::new(true),
            miso: Net::new(None),
            t: Time::ZERO,
            fast: true,
            until_rel: (Time::MAX, Time::MAX, 0),
            quiet_cycles: 0,
            quiet_runs: 0,
            clkin,
            cclk: clkin,
            ticker: clkin.ticker(Time::ZERO),
            next_t: Time::MAX,
            last_hclk: 0,
            last_pll: (0, false),
            miso_last: None,
            tmr_last: [false; 2],
            pf_last: 0,
            params: params.clone(),
            sample_count: 0,
            steps: 0,
            timer_edges: Vec::new(),
            logic: Vec::new(),
            pc_hist: HashMap::new(),
            first_irq: [None; 16],
            boots: Vec::new(),
            fast_dsp: None,
            hq_fx: params.hq_dsp_fx.then(|| {
                std::sync::Arc::new(std::sync::Mutex::new(crate::dsp_kernels::HqFxState::new()))
            }),
            core_setup: None,
        }
    }

    fn config(clkin: ClockDomain, straps: Straps) -> ChipConfig {
        ChipConfig {
            clkin_hz: clkin.hz(),
            straps,
        }
    }

    /// The board around the chip.
    #[must_use]
    pub const fn side(&self) -> &DspSide {
        &self.chip.io.board
    }

    /// The board around the chip, mutably.
    pub const fn side_mut(&mut self) -> &mut DspSide {
        &mut self.chip.io.board
    }

    /// Time processed so far.
    #[must_use]
    pub const fn time(&self) -> Time {
        self.t
    }

    /// Timer 0 and 1 pin levels as last seen.
    #[must_use]
    pub const fn timer_pins(&self) -> [bool; 2] {
        self.tmr_last
    }

    /// Range-switch drives (PF6, PF7) as last seen.
    #[must_use]
    pub const fn range_pins(&self) -> [bool; 2] {
        [self.pf_last & 0x40 != 0, self.pf_last & 0x80 != 0]
    }

    fn push_logic(&mut self, t: Time, net: LogicNet, level: bool) {
        if self.logic.len() < self.params.log_limit {
            self.logic.push(LogicEvent { t, net, level });
        }
    }

    /// Advances the DSP (and the codec) through every cycle at or before `target`.
    pub fn advance_to(&mut self, target: Time) {
        while self.t < target {
            let next_reset = self.reset_n.next_change().filter(|&tr| tr <= target);
            match self.state {
                DspState::Reset | DspState::BootFailed => {
                    let until = next_reset.unwrap_or(target);
                    self.chip.io.board.codec.advance_to(until);
                    self.t = until;
                    if next_reset.is_some() && self.reset_n.at(until) {
                        self.release(until);
                    }
                }
                DspState::Booting { until } => {
                    let stop = next_reset.unwrap_or(Time::MAX).min(until).min(target);
                    self.chip.io.board.codec.advance_to(stop);
                    self.t = stop;
                    if next_reset == Some(stop) && !self.reset_n.at(stop) {
                        self.assert_reset(stop);
                    } else if stop == until {
                        self.start(until);
                    }
                }
                DspState::Running => {
                    let stop = next_reset.unwrap_or(target);
                    self.run(stop);
                    if next_reset.is_some() && !self.reset_n.at(stop) {
                        self.assert_reset(stop);
                    }
                }
            }
        }
    }

    fn assert_reset(&mut self, t: Time) {
        if self.fast_dsp.is_some() {
            self.flush_fast_pins();
        }
        if self.fast_dsp.take().is_some() {
            self.chip.sync_from_core();
        }
        self.state = DspState::Reset;
        self.push_logic(t, LogicNet::DspReset, false);
        // Outputs go three-state; the pull-downs and the base resistors read low.
        self.miso_last = None;
        self.miso.drive(t, None);
        for (timer, last) in (0u8..).zip(&mut self.tmr_last) {
            if std::mem::take(last) {
                self.timer_edges.push(TimerEdge {
                    t,
                    timer,
                    level: false,
                });
                self.chip.io.board.codec.voice_timer(timer, t, false);
            }
        }
        // The flag outputs float and their pull-downs take the range switches off.
        let d = self.params.gates.ahct08;
        let pf = std::mem::take(&mut self.pf_last);
        for (side, bit, net) in [
            (0, 0x40, LogicNet::OscRaLeft),
            (1, 0x80, LogicNet::OscRaRight),
        ] {
            if pf & bit != 0 {
                self.push_logic(t + d, net, false);
                self.chip.io.board.codec.voice_range(side, t + d, false);
            }
        }
        let side = &mut self.chip.io.board;
        side.voice_tmr = [false; 2];
        side.voice_pf = 0;
    }

    fn release(&mut self, t: Time) {
        self.push_logic(t, LogicNet::DspReset, true);
        let side = &mut self.chip.io.board;
        let pf0 = side.ss.at(t);
        let opmode = self.opmode.at(t);
        // MSEL6..0 = PF6..PF0; PF4 high, PF0 from the PIC, the rest low. DF = PF7 = 0.
        let straps = Straps {
            msel: 0x10 | u8::from(pf0),
            df: false,
            bypass: false,
            boot_mode: u8::from(opmode) << 2 | 0b01,
        };
        let mut placeholder = DspSide::new(
            Flash::from_contents(vec![0xFF; crate::flash::FLASH_SIZE], side.flash.params()),
            CodecSide::placeholder(),
        );
        placeholder.now = t;
        placeholder.sck = Net::new(false);
        placeholder.mosi = Net::new(false);
        let mut board = std::mem::replace(&mut self.chip.io.board, placeholder);
        board.boot_reads = 0;
        board.cycle_map = None;
        board.now = t;
        self.chip = Chip::new(board, Self::config(self.clkin, straps));
        self.chip.core.set_jit(self.params.dsp.jit);
        self.chip.core.set_jit_lean(self.params.dsp.lean_jit);
        if let Some(hq) = &self.hq_fx {
            *hq.lock().expect("hq fx") = crate::dsp_kernels::HqFxState::new();
        }
        if let Some(f) = &self.core_setup {
            f(&mut self.chip.core);
        }
        // Pin edges are taken from the pins themselves; do not keep the chip's own log.
        self.chip.io.periph.timers.record = false;
        let result = self.chip.boot();
        let reads = self.chip.io.board.boot_reads;
        let ok = result.is_ok();
        let until = if ok && self.params.dsp.model_boot_time {
            t + self.boot_duration(reads, &result)
        } else {
            t
        };
        self.boots.push(BootRecord {
            released: t,
            straps,
            result,
            reads,
            running_at: None,
        });
        self.state = if ok {
            DspState::Booting { until }
        } else {
            DspState::BootFailed
        };
    }

    /// PLL lock plus the boot ROM's byte reads: the first two at the reset timing of
    /// boot space (7 waitstates, HCLK/32 bus clock), the rest at the timing the stream's
    /// control byte selects; a bus cycle is (2 + waitstates)·2^clkdiv HCLK.
    fn boot_duration(&self, reads: u64, result: &Result<BootReport, adsp2191::BootError>) -> Time {
        let clock = &self.chip.io.periph.clock;
        let ratio = clock.ratio();
        let hclk = self.cclk_domain(ratio).divided(u64::from(clock.hclk_div()));
        let cost = |ws: u64, cds: u64| (2 + ws) << cds;
        let c0 = result.as_ref().map_or(0x3F, |r| u64::from(r.control[0]));
        let hclks =
            reads.min(2) * cost(7, 5) + reads.saturating_sub(2) * cost(c0 & 7, (c0 >> 3) & 7);
        self.clkin
            .time_of(u64::from(self.params.dsp.pll_lock_clkin))
            + hclk.time_of(hclks)
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn cclk_domain(&self, ratio: f64) -> ClockDomain {
        let rq = (ratio * 4.0).round().max(1.0) as u64;
        self.clkin.scaled(rq, 4)
    }

    fn start(&mut self, t: Time) {
        self.state = DspState::Running;
        if let Some(b) = self.boots.last_mut() {
            b.running_at = Some(t);
        }
        self.anchor(t);
        self.next_t = t;
        self.last_hclk = self.chip.io.periph.pins.hclk;
        self.publish_map();
        if self.params.engine == crate::params::Engine::Fast {
            self.start_fast(t);
        }
    }

    /// Whether the program runs in the fast engine.
    #[must_use]
    pub fn is_fast(&self) -> bool {
        self.fast_dsp.is_some()
    }

    /// What made the fast engine's runs stop since it started (`None` outside it).
    #[must_use]
    pub fn fast_stats(&self) -> Option<FastStats> {
        self.fast_dsp.as_deref().map(|f| f.stats)
    }

    fn anchor(&mut self, t: Time) {
        let clock = &self.chip.io.periph.clock;
        self.last_pll = (clock.read(0x200), clock.locking());
        self.cclk = self.cclk_domain(clock.ratio());
        self.ticker = self.cclk.ticker(t);
        self.until_rel = (Time::MAX, Time::MAX, 0);
    }

    /// Records the cycle ↔ time map of the current ticker on the board (`next_t` must
    /// be the start of cycle `chip.cycle()`).
    fn publish_map(&mut self) {
        let base = self.chip.cycle() - self.ticker.cycle();
        self.chip.io.board.cycle_map = Some((base, self.ticker.origin(), self.cclk));
    }

    /// The first core cycle (absolute, at or after the next one) starting at or after
    /// board time `t`.
    fn cycle_at_or_after(&self, t: Time) -> u64 {
        let rel = self
            .cclk
            .first_cycle_at_or_after(t.saturating_sub(self.ticker.origin()));
        self.chip.cycle() + rel.saturating_sub(self.ticker.cycle())
    }

    /// The first cycle whose tick must run in full: the chip's own horizon, or the
    /// first HCLK edge that sees a board input change.
    /// The first cycle whose tick must run in full (the chip's own horizon, or the
    /// first HCLK edge that sees a board input change), and whether SPI0 follows SCK
    /// and MOSI in [`Board::skipped_hclks`] until then.
    fn horizon(&self) -> (u64, bool) {
        let chip = &self.chip;
        let h = chip.quiet_horizon();
        if h <= chip.cycle() {
            return (h, false);
        }
        let side = &chip.io.board;
        let periph = &chip.io.periph;
        let cmp = periph.timers.watches_input(2);
        let lane = side.lane_limit(&periph.sport[0]);
        let spi = &periph.spi[0];
        let spi_lane = if periph.clock.spi_mode() && spi.ss_pf() == 0 {
            let gap = self.cclk.time_of(u64::from(periph.clock.hclk_div()));
            side.spi_lane(spi, periph.pins.pf_in & 1 != 0, gap)
        } else {
            SpiLane::Off
        };
        let (spi_on, spi_limit) = match spi_lane {
            SpiLane::Off => (false, None),
            SpiLane::Until(t) => (true, t),
        };
        let t = [
            side.next_input_change(cmp, lane.is_some(), spi_on),
            lane,
            spi_limit,
        ]
        .into_iter()
        .flatten()
        .min();
        let h = t.map_or(h, |t| {
            h.min(chip.hclk_cycle_at_or_after(self.cycle_at_or_after(t)))
        });
        (h, spi_on)
    }

    fn run(&mut self, until: Time) {
        if self.fast_dsp.is_some() {
            return self.run_fast(until);
        }
        let pc_every = self.params.dsp.pc_sample_cycles.max(1);
        while self.next_t <= until {
            if self.fast && self.run_quiet(until, pc_every) {
                continue;
            }
            let t = self.next_t;
            self.chip.io.board.now = t;
            self.chip.step();
            self.steps += 1;
            self.next_t = self.ticker.advance();
            if self.chip.io.periph.pins.hclk != self.last_hclk {
                self.inspect(t);
            }
            self.sample_count += 1;
            if self.sample_count >= pc_every {
                self.sample_count = 0;
                self.sample_pc(t);
            }
        }
        let p = &self.chip.io.periph.pins;
        let board = &mut self.chip.io.board;
        if p.hclk != board.seen_hclk {
            // HCLK edges skipped since the last call would each have passed the
            // current DT0 level to the codec.
            board.seen_hclk = p.hclk;
            board.codec.dt = p.sport[0].dt_en && p.sport[0].dt_out;
        }
        board.codec.advance_to(until);
        self.t = until;
    }

    /// Runs the cycles up to the next one that needs its tick in full (or to `until`, or
    /// to the next PC sample) without per-cycle work; `false` if there are none.
    fn run_quiet(&mut self, until: Time, pc_every: u32) -> bool {
        let c = self.chip.cycle();
        let origin = self.ticker.origin();
        let end_rel = match self.until_rel {
            (u, o, rel) if u == until && o == origin => rel,
            _ => {
                let rel = self.cclk.first_cycle_after(until.saturating_sub(origin));
                self.until_rel = (until, origin, rel);
                rel
            }
        };
        let window = end_rel.saturating_sub(self.ticker.cycle());
        let to_sample = u64::from(pc_every.saturating_sub(self.sample_count).max(1));
        let (hz, spi_lane) = self.horizon();
        let end = hz.min(c + window).min(c + to_sample);
        if end <= c {
            return false;
        }
        self.chip.io.board.spi_lane = spi_lane;
        self.chip.io.board.miso_seen = self.miso_last;
        let k = self.chip.run_quiet(end);
        let side = &mut self.chip.io.board;
        side.spi_lane = false;
        for (t, m) in side.miso_log.drain(..) {
            if m != self.miso_last {
                self.miso_last = m;
                self.miso.drive(t + self.params.gates.dsp_spi_out, m);
            }
        }
        if k == 0 {
            return false;
        }
        self.steps += k;
        self.quiet_cycles += k;
        self.quiet_runs += 1;
        let t = self.ticker.advance_by(k - 1);
        self.next_t = self.ticker.advance();
        self.chip.io.board.now = t;
        if self.chip.io.periph.pins.hclk != self.last_hclk {
            self.inspect(t);
        }
        self.sample_count += u32::try_from(k).unwrap_or(u32::MAX);
        if self.sample_count >= pc_every {
            self.sample_count = 0;
            self.sample_pc(t);
        }
        true
    }

    fn sample_pc(&mut self, t: Time) {
        *self.pc_hist.entry(self.chip.core.pc()).or_insert(0) += 1;
        for (i, n) in self.chip.stats.interrupts.iter().enumerate() {
            if *n > 0 && self.first_irq[i].is_none() {
                self.first_irq[i] = Some(t);
            }
        }
    }

    fn inspect(&mut self, t: Time) {
        let periph = &self.chip.io.periph;
        let p = &periph.pins;
        self.last_hclk = p.hclk;
        let miso = if periph.clock.spi_mode() {
            p.spi[0].miso_en.then_some(p.spi[0].miso_out)
        } else {
            p.sport[2].dt_en.then_some(p.sport[2].dt_out)
        };
        let tmr = [p.tmr_out[0], p.tmr_out[1]];
        let pf = (p.pf_dir & p.pf_out & 0xC0) as u8;
        let pll = (periph.clock.read(0x200), periph.clock.locking());
        if miso != self.miso_last {
            self.miso_last = miso;
            self.miso.drive(t + self.params.gates.dsp_spi_out, miso);
        }
        if tmr != self.tmr_last {
            for ((timer, &level), &last) in (0u8..).zip(&tmr).zip(&self.tmr_last) {
                if level != last {
                    self.timer_edges.push(TimerEdge { t, timer, level });
                    self.chip.io.board.codec.voice_timer(timer, t, level);
                }
            }
            self.tmr_last = tmr;
        }
        if pf != self.pf_last {
            let d = self.params.gates.ahct08;
            for (side, bit, net) in [
                (0, 0x40, LogicNet::OscRaLeft),
                (1, 0x80, LogicNet::OscRaRight),
            ] {
                if (pf ^ self.pf_last) & bit != 0 {
                    self.push_logic(t + d, net, pf & bit != 0);
                    self.chip
                        .io
                        .board
                        .codec
                        .voice_range(side, t + d, pf & bit != 0);
                }
            }
            self.pf_last = pf;
        }
        if pll != self.last_pll {
            // The cycle just executed ran at the old rate; the next one at the new.
            self.anchor(t);
            self.next_t = self.ticker.advance();
            self.publish_map();
        }
    }
}
