//! The ADSP-2191 on the board: its pins, the boot flash, the codec on SPORT0, reset
//! and strap latching, and the clock that maps core cycles onto board time.

use std::collections::HashMap;

use adsp2191::{Board, BootReport, Chip, ChipConfig, Pins, Space, Straps};

use crate::codec_side::CodecSide;
use crate::flash::Flash;
use crate::net::Net;
use crate::params::BoardParams;
use crate::time::{ClockDomain, Ticker, Time};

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

    #[inline]
    fn hclk(&mut self, pins: &mut Pins) {
        let t = self.now;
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
        let c = self.codec.codec.pins;
        s0.tclk_in = c.abclk;
        s0.rclk_in = c.abclk;
        s0.rfs_in = c.alrclk;
        s0.tfs_in = false;
        s0.dr_in = c.asdata[0];
    }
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
    clkin: ClockDomain,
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
        Self {
            chip,
            state: DspState::Reset,
            reset_n: Net::new(false),
            opmode: Net::new(true),
            miso: Net::new(None),
            t: Time::ZERO,
            clkin,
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
                if let Some(v) = self.chip.io.board.codec.voices.as_deref_mut() {
                    v.timer_edge(timer, t, false);
                }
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
                if let Some(v) = self.chip.io.board.codec.voices.as_deref_mut() {
                    v.range_edge(side, t + d, false);
                }
            }
        }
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
        let placeholder = DspSide {
            flash: Flash::from_contents(vec![0xFF; crate::flash::FLASH_SIZE], side.flash.params()),
            codec: CodecSide::placeholder(),
            now: t,
            sck: Net::new(false),
            mosi: Net::new(false),
            ss: Net::new(true),
            boot_reads: 0,
        };
        let mut board = std::mem::replace(&mut self.chip.io.board, placeholder);
        board.boot_reads = 0;
        board.now = t;
        self.chip = Chip::new(board, Self::config(self.clkin, straps));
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
    }

    fn anchor(&mut self, t: Time) {
        let clock = &self.chip.io.periph.clock;
        self.last_pll = (clock.read(0x200), clock.locking());
        self.ticker = self.cclk_domain(clock.ratio()).ticker(t);
    }

    fn run(&mut self, until: Time) {
        let pc_every = self.params.dsp.pc_sample_cycles.max(1);
        while self.next_t <= until {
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
                *self.pc_hist.entry(self.chip.core.pc()).or_insert(0) += 1;
                for (i, n) in self.chip.stats.interrupts.iter().enumerate() {
                    if *n > 0 && self.first_irq[i].is_none() {
                        self.first_irq[i] = Some(t);
                    }
                }
            }
        }
        self.chip.io.board.codec.advance_to(until);
        self.t = until;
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
                    if let Some(v) = self.chip.io.board.codec.voices.as_deref_mut() {
                        v.timer_edge(timer, t, level);
                    }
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
                    if let Some(v) = self.chip.io.board.codec.voices.as_deref_mut() {
                        v.range_edge(side, t + d, pf & bit != 0);
                    }
                }
            }
            self.pf_last = pf;
        }
        if pll != self.last_pll {
            // The cycle just executed ran at the old rate; the next one at the new.
            self.anchor(t);
            self.next_t = self.ticker.advance();
        }
    }
}
