//! The DSP at transaction level (fast engine).
//!
//! The core executes whole instructions ([`adsp219x::core::Core::run_fast`]) and the
//! peripherals are brought up to date only when the core touches them or when
//! something must happen at a known time:
//!
//! * **SPORT0** runs a word at a time ([`WordPort`]) on the codec's frame grid: each
//!   frame drives channel `c` at MCLK phase 32·c, completes its received word at phase
//!   32·c + 31 and raises the next frame sync at phase 511. Words go to and come from
//!   the codec's frame-level model ([`crate::codec_side::CodecSide::tx_channel`]).
//!   The core stops only where the port may request an interrupt (the transmit
//!   shifter can take a word from the buffer, or a received word arrives while its
//!   interrupt is unmasked); every other moment is applied in order when the core next
//!   stops or touches the port.
//! * **SPI0** exchanges whole bytes with the PIC ([`DspRunner::spi_word`]); the slave
//!   select is applied at its edges.
//! * **Timers** count HCLK edges in bulk; the core stops at each edge where a timer does
//!   more than count (pin changes, interrupts) and, while TMR2 captures, at each edge
//!   that sees a comparator change (the voice worker's comparator stream, which runs
//!   [`crate::pipeline::VOICE_DELAY`] frames late, is put on `COMPOUT` as it arrives).
//!   Timer and flag pin changes reach the voice board before the codec starts the
//!   frame that holds them.
//! * **Flags** follow the slave select and register writes; PF6/PF7 drive the range
//!   switches.
//! * The **PLL**: a write that changes the core clock re-anchors the cycle ↔ time map
//!   (at the bypass rate while the PLL locks).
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

/// The fast engine's state beside the chip.
#[derive(Debug, Clone)]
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
    /// The interrupt source levels may have changed since they were last delivered.
    src_dirty: bool,
    /// Board time of the next SPORT0 moment or idle refill to apply (`Time::ZERO`:
    /// unknown).
    sport_due: Time,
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
}

impl FastDsp {
    fn time_of(&self, cycle: u64) -> Time {
        self.origin + self.cclk.time_of(cycle.saturating_sub(self.base))
    }

    fn cycle_at(&self, t: Time) -> u64 {
        self.base
            + self
                .cclk
                .first_cycle_at_or_after(t.saturating_sub(self.origin))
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
    /// PC samples are due every this many cycles (the run ends for them).
    pc_every: u64,
}

impl FastBus<'_> {
    fn now(&self) -> Time {
        self.f.time_of(self.cycle)
    }
}

impl Bus for FastBus<'_> {
    fn ext_read(&mut self, addr: u32, access: Access) -> ExtRead {
        let div = self.periph.clock.hclk_div();
        self.periph.emi.read(self.board, addr, access, div)
    }

    fn ext_write(&mut self, addr: u32, value: u32, access: Access) -> u32 {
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
                let t = self.now();
                catch_up_sport(self.f, self.board, t);
                self.f.sport.read(addr - 0x200)
            }
            (5, 0x200..=0x217) => {
                timers_to(self.f, self.periph, self.board, self.cycle);
                self.f.src_dirty = true;
                self.periph.io_read(page, addr, self.cycle)
            }
            (8.., _) => {
                self.f.src_dirty = true;
                self.periph.emi.io_read(self.board, page, addr)
            }
            _ => {
                self.f.src_dirty = true;
                self.periph.io_read(page, addr, self.cycle)
            }
        }
    }

    fn io_write(&mut self, page: u8, addr: u16, value: u16) {
        let cycle = self.cycle;
        match (page, addr) {
            (2, 0x200..=0x21A) => {
                let t = self.now();
                catch_up_sport(self.f, self.board, t);
                let f = &mut *self.f;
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
            }
            (6, 0x000..=0x00D) => {
                self.periph.io_write(page, addr, value, cycle);
                let t = self.now();
                update_flags(self.periph, self.board, t);
                self.f.src_dirty = true;
            }
            (1, _) => {
                // The interrupt priorities decide which SPORT0 moments must stop the
                // core.
                self.periph.io_write(page, addr, value, cycle);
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
                self.f.src_dirty = true;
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

    fn fast_at(&mut self, cycle: u64) {
        self.cycle = cycle;
        self.board.now = self.f.time_of(cycle);
    }

    fn fast_sync(&mut self) -> (u16, u64) {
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
    fn fast_deadline(&mut self, cycle: u64) -> Option<(u16, u64)> {
        let f = &mut *self.f;
        let clock = &self.periph.clock;
        if cycle >= self.end
            || self.pll_write
            || clock.soft_reset_pending()
            || (clock.read(0x200), clock.locking()) != f.pll
            || f.lock_end.is_some_and(|l| l <= cycle)
            || cycle - f.sampled_at >= self.pc_every
        {
            return None;
        }
        self.cycle = cycle;
        let t = f.time_of(cycle);
        self.board.now = t;
        timers_to(f, self.periph, self.board, cycle);
        catch_up_sport(f, self.board, t);
        apply_select(f, self.periph, self.board, t);
        let bits = deliver(f, self.periph);
        if f.stale {
            refresh_stop(f, self.periph, self.board, cycle);
        } else {
            f.stop = f.stop.max(cycle);
        }
        Some((bits, self.end.min(f.stop.max(cycle + 1))))
    }
}

/// Interrupt requests from the current source levels and the pulses since the last
/// call (IRPTL bits).
fn deliver(f: &mut FastDsp, periph: &mut Peripherals) -> u16 {
    if !f.src_dirty && f.pulses == 0 {
        // The levels are those of the last call: no rising edge.
        return 0;
    }
    f.src_dirty = false;
    let src = periph.sources();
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
    f.idle_refill = None;
    f.sport_due = Time::ZERO;
    let Some(g) = f.grid else { return };
    if f.sport.tx_busy() || !f.sport.tx_refill_waiting() {
        return;
    }
    let i = g.half.first_cycle_at_or_after(t.saturating_sub(g.origin));
    // Drive edges sit at even phases of the grid.
    let d1 = i + ((i + g.e0) % 2);
    f.idle_refill = Some(d1 + 2);
}

/// Applies every SPORT0 moment up to board time `t` (frames of the codec included).
#[allow(clippy::many_single_char_names)] // f(ast state), g(rid), i(ndex), t(ime), …
fn catch_up_sport(f: &mut FastDsp, board: &mut DspSide, t: Time) {
    sync_grid(f, board);
    if t < f.sport_due {
        return;
    }
    let Some(g) = f.grid else {
        f.sport_due = Time::MAX;
        return;
    };
    loop {
        let i = FastDsp::index(&g, f.frame, f.moment);
        if let Some(r) = f.idle_refill
            && r <= i
        {
            let tr = g.edge_time(r);
            if tr > t {
                f.sport_due = tr;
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
            f.sport_due = te;
            return;
        }
        f.stale = true;
        let m = MOMENTS[f.moment];
        match m {
            Moment::Start(c) => {
                if c == 0 {
                    // The codec starts this frame (and with it the received words);
                    // the voice board must have every pin change before it.
                    board.forward_voice_pins();
                    board.codec.advance_to(te);
                    if board.codec.epochs != f.epoch {
                        sync_grid(f, board);
                        continue;
                    }
                }
                if f.sport.tx_enabled() {
                    let prev = f.cycle_at(te).saturating_sub(f.cycles_per_edge);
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
    f.sport_due = Time::ZERO;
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
    sync_comparator(f, board, f.time_of(cycle));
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
        board.pending_timer_pins.push((t, periph.timers.pins()));
        f.stale = true;
        f.src_dirty = true;
    }
    if !periph.timers.watches_input(2) {
        // Nothing samples the pin: let its past changes go.
        let t = f.time_of(f.hclk_cycle(f.th));
        board.codec.comp_out.at(t);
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
    board
        .pending_pf
        .push((t, (dir & periph.flags.out() & 0xC0) as u8));
}

/// Recomputes the next cycle at which the core must stop.
fn refresh_stop(f: &mut FastDsp, periph: &Peripherals, board: &DspSide, now: u64) {
    f.stale = false;
    let mut stop = u64::MAX;
    if let Some(g) = f.grid {
        // The transmit shifter can take a word: the next drive edge that may move it,
        // if the request it raises reaches the core (the refill itself is applied
        // whenever the core next touches the port).
        if f.sport.tx_refill_waiting() && periph.sic.level(Source::Sport0Tx).is_some() {
            if let Some(r) = f.idle_refill {
                stop = stop.min(f.cycle_at(g.edge_time(r)));
            }
            if let Some(i) = next_moment(f, &g, |m| matches!(m, Moment::Start(_))) {
                stop = stop.min(f.cycle_at(g.edge_time(i)));
            }
        }
        // A received word while the receive interrupt is unmasked.
        if f.sport.rx_enabled()
            && periph.sic.level(Source::Sport0Rx).is_some()
            && let Some(i) = next_moment(f, &g, |m| match m {
                Moment::Rx(c) => f.sport.rx_channel(c),
                _ => false,
            })
        {
            stop = stop.min(f.cycle_at(g.edge_time(i)));
        }
    }
    let q = periph.timers.quiet_edges();
    if q != u64::MAX {
        stop = stop.min(f.hclk_cycle(f.th + q));
    }
    if let Some(ts) = board.ss.next_change() {
        stop = stop.min(f.cycle_at(ts));
    }
    if periph.timers.watches_input(2) {
        // The next comparator change, and the end of the edges known so far (the
        // stream must be synced again before the core runs past it).
        if let Some(tc) = board.codec.comp_out.next_change() {
            stop = stop.min(f.hclk_cycle(f.hclk_seeing(tc).max(f.th + 1)));
        }
        if f.cmp_known < Time::MAX {
            stop = stop.min(f.cycle_at(f.cmp_known));
        }
    }
    if let Some(l) = f.lock_end {
        stop = stop.min(l);
    }
    f.stop = stop.max(now);
}

/// The half-period index of the next moment (from the current one, within two frames)
/// that `want` accepts.
fn next_moment(f: &FastDsp, g: &FrameClock, want: impl Fn(Moment) -> bool) -> Option<u64> {
    let (mut k, mut j) = (f.frame, f.moment);
    for _ in 0..2 * MOMENTS.len() {
        if want(MOMENTS[j]) {
            return Some(FastDsp::index(g, k, j));
        }
        j += 1;
        if j == MOMENTS.len() {
            j = 0;
            k += 1;
        }
    }
    None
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
            epoch: u64::MAX,
            grid: None,
            frame: 0,
            moment: 0,
            idle_refill: None,
            tx_en_edge: 0,
            rx_en_edge: 0,
            pulses: 0,
            src_dirty: true,
            sport_due: Time::ZERO,
            stop: cycle,
            stale: true,
            lock_end,
            pll: (clock.read(0x200), clock.locking()),
            cycles_per_edge: cycles_per_edge.max(1),
            sampled_at: cycle,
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
        f.base = cycle;
        f.origin = t;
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
        let pc_every = u64::from(self.params.dsp.pc_sample_cycles.max(1));
        if let Some(f) = self.fast_dsp.as_deref_mut() {
            // The PIC may have driven the slave select, and the comparator stream may
            // have grown, since the last run.
            f.stale = true;
            f.src_dirty = true;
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
            catch_up_sport(f, &mut chip.io.board, t_now);
            apply_select(f, &mut chip.io.periph, &mut chip.io.board, t_now);
            if f.lock_end.is_some_and(|l| l <= now) {
                let left = u64::from(chip.io.periph.clock.read(0x201));
                chip.io.periph.clock.skip(left.max(1));
                f.lock_end = None;
                f.stale = true;
                f.src_dirty = true;
            }
            let bits = deliver(f, &mut chip.io.periph);
            chip.core.raise_irq(bits);
            if f.stale {
                refresh_stop(f, &chip.io.periph, &chip.io.board, now);
            } else {
                f.stop = f.stop.max(now);
            }
            self.flush_fast_pins();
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
                pc_every,
            };
            let exit = chip.core.run_fast(&mut bus, limit);
            if matches!(exit, FastExit::Idle) && !chip.core.irq_ready() {
                chip.core.idle_until(limit);
            }
            let ran = chip.core.cycles() - now;
            self.steps += ran;
            if chip.io.periph.clock.take_soft_reset() {
                chip.soft_reset();
                if let Some(f) = self.fast_dsp.as_deref_mut() {
                    f.stale = true;
                    f.src_dirty = true;
                }
            }
            if let Some(f) = self.fast_dsp.as_deref_mut()
                && chip.core.cycles() - f.sampled_at >= pc_every
            {
                f.sampled_at = chip.core.cycles();
                let t = f.time_of(f.sampled_at);
                chip.sync_from_core();
                self.sample_pc(t);
            }
        }
        self.chip.sync_from_core();
        let side = &mut self.chip.io.board;
        if let Some(f) = self.fast_dsp.as_deref_mut() {
            catch_up_sport(f, side, until);
        }
        side.codec.advance_to(until);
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
            chip.core.raise_irq(bits);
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
