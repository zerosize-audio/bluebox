//! The whole ADSP-2191: core + peripherals + a [`Board`], stepped one core cycle at a
//! time.

use adsp219x::Core;
use adsp219x::core::{Access, Bus, DM16_BASE, ExtRead, INTERNAL_WORDS, IrqLines, StepInfo};

use crate::board::{Board, Space};
use crate::boot::{self, BootError, BootReport};
use crate::clock::{Straps, syscr};
use crate::dma::{DmaAddr, DmaMem};
use crate::emi::Emi;
use crate::peripherals::Peripherals;

/// Chip-level configuration: input clock and reset straps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChipConfig {
    /// CLKIN frequency in Hz.
    pub clkin_hz: f64,
    /// Pins latched at hardware reset.
    pub straps: Straps,
}

impl Default for ChipConfig {
    /// 16 MHz CLKIN, PLL bypassed, EPROM boot.
    fn default() -> Self {
        Self {
            clkin_hz: 16e6,
            straps: Straps::default(),
        }
    }
}

/// Everything the core reaches through [`Bus`]: peripherals, board and the chip clock.
#[derive(Debug)]
pub struct ChipIo<B> {
    /// The on-chip peripherals.
    pub periph: Peripherals,
    /// The board.
    pub board: B,
    cycle: u64,
    pending: u16,
    cnt_latch: u64,
    /// Cycles before this one have had their clock and peripheral work applied.
    synced: u64,
    /// While set, cycles before `horizon` skip their peripheral work (see
    /// [`Chip::run_quiet`]).
    quiet: bool,
    horizon: u64,
}

impl<B: Board> ChipIo<B> {
    /// Applies the clock and peripheral work of the quiet cycles run since the last
    /// sync (pure counts, see [`Peripherals::quiet_edges`]).
    fn catch_up(&mut self) {
        let n = self.cycle - self.synced;
        if n > 0 {
            let first = self.synced + self.periph.clock.cycles_to_hclk(1) - 1;
            let div = u64::from(self.periph.clock.hclk_div());
            self.synced = self.cycle;
            let edges = self.periph.clock.skip(n);
            if edges > 0 {
                let hclk = self.periph.hclk_count();
                self.board
                    .skipped_hclks(first, edges, div, hclk, &mut self.periph);
            }
            self.periph.skip_hclk(edges);
        }
    }

    /// Advances the clock tree one core cycle; returns the IRPTL bits raised.
    fn advance(&mut self) -> u16 {
        self.catch_up();
        let now = self.cycle;
        self.cycle += 1;
        self.synced = self.cycle;
        if self.periph.clock.tick() {
            self.periph.tick_hclk(&mut self.board, now)
        } else {
            0
        }
    }

    /// Before an access by a quiet cycle: brings the peripherals up to the start of this
    /// cycle and makes the cycle's own tick a full one (the access may need it), after
    /// which the quiet run ends.
    fn before_access(&mut self) {
        if self.quiet {
            self.catch_up();
            self.horizon = self.horizon.min(self.cycle);
            self.board.at_cycle(self.cycle);
        }
    }

    /// Core cycles elapsed (including cycles stolen by DMA).
    #[must_use]
    pub const fn cycle(&self) -> u64 {
        self.cycle
    }
}

impl<B: Board> Bus for ChipIo<B> {
    fn ext_read(&mut self, addr: u32, access: Access) -> ExtRead {
        self.before_access();
        let div = self.periph.clock.hclk_div();
        self.periph.emi.read(&mut self.board, addr, access, div)
    }

    fn ext_write(&mut self, addr: u32, value: u32, access: Access) -> u32 {
        self.before_access();
        let div = self.periph.clock.hclk_div();
        let now = self.cycle;
        self.periph
            .emi
            .write(&mut self.board, addr, value, access, div, now)
    }

    fn io_read(&mut self, page: u8, addr: u16) -> u16 {
        self.before_access();
        if page >= 8 {
            self.periph.emi.io_read(&mut self.board, page, addr)
        } else {
            self.periph.io_read(page, addr, self.cycle)
        }
    }

    fn io_write(&mut self, page: u8, addr: u16, value: u16) {
        self.before_access();
        if page >= 8 {
            self.periph.emi.io_write(&mut self.board, page, addr, value);
        } else {
            self.periph.io_write(page, addr, value, self.cycle);
        }
    }

    /// System control registers beyond B0–B7/CACTL: the cycle counter CNT0–CNT3
    /// (0x62–0x65; reading CNT0 latches all 64 bits, HWR Appendix A "def219x.h").
    // ASSUMPTION(HWR Appendix A): DBGCTRL/DBGSTAT (0x60/0x61) and every other address
    // read 0 and ignore writes.
    fn sysreg_read(&mut self, addr: u8) -> u16 {
        match addr {
            0x62 => {
                self.cnt_latch = self.cycle;
                self.cnt_latch as u16
            }
            0x63..=0x65 => (self.cnt_latch >> (16 * u32::from(addr - 0x62))) as u16,
            _ => 0,
        }
    }

    fn tick(&mut self, _cycle: u64) -> IrqLines {
        if self.quiet && self.cycle < self.horizon {
            self.cycle += 1;
            return IrqLines::NONE;
        }
        let raise = self.advance() | std::mem::take(&mut self.pending);
        IrqLines { raise, clear: 0 }
    }

    fn run_limit(&self) -> u64 {
        if self.quiet { self.horizon } else { 0 }
    }

    fn skip_quiet(&mut self, cycles: u64) {
        debug_assert!(self.quiet && self.cycle + cycles < self.horizon);
        self.cycle += cycles;
    }

    #[inline]
    fn keep_running(&self) -> bool {
        self.cycle < self.horizon
    }

    fn pf_inputs(&mut self) -> u16 {
        self.periph.flags.levels()
    }

    fn rmode(&mut self) -> bool {
        self.periph.clock.syscr() & syscr::RMODE != 0
    }
}

/// DMA access to internal memory (through the core) and external memory (through the
/// EMI and board).
struct ChipMem<'a, B> {
    core: &'a mut Core,
    board: &'a mut B,
    emi: Emi,
    hclk_div: u32,
}

impl<B: Board> ChipMem<'_, B> {
    fn space(&self, a: DmaAddr) -> Space {
        if a.boot {
            Space::Boot
        } else {
            Space::Bank(self.emi.bank_of(u32::from(a.page) << 16))
        }
    }
}

impl<B: Board> DmaMem for ChipMem<'_, B> {
    // ASSUMPTION(HWR p5-7): 16-bit DMA words occupy bits 23:8 of 24-bit internal
    // locations, as DM-bus accesses do.
    fn read(&mut self, a: DmaAddr) -> (u32, u32) {
        if a.page == 0 && !a.boot {
            let w = self.core.mem()[usize::from(a.addr)];
            let v = if a.wide || u32::from(a.addr) >= DM16_BASE {
                w
            } else {
                w >> 8
            };
            return (v, 1);
        }
        let space = self.space(a);
        let addr = u32::from(a.page) << 16 | u32::from(a.addr);
        let v = self.emi.dma_read(self.board, space, addr, a.wide);
        (v, self.emi.dma_cost(space, a.wide, false) * self.hclk_div)
    }

    fn write(&mut self, a: DmaAddr, v: u32) -> u32 {
        if a.page == 0 && !a.boot {
            let v = if a.wide || u32::from(a.addr) >= DM16_BASE {
                v
            } else {
                (v & 0xFFFF) << 8
            };
            self.core.write_mem(a.addr, v);
            return 1;
        }
        let space = self.space(a);
        let addr = u32::from(a.page) << 16 | u32::from(a.addr);
        self.emi.dma_write(self.board, space, addr, v, a.wide);
        self.emi.dma_cost(space, a.wide, true) * self.hclk_div
    }
}

/// Per-run counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChipStats {
    /// Core cycles stolen by DMA.
    pub dma_stolen: u64,
    /// Interrupts taken, by IRPTL bit.
    pub interrupts: [u64; 16],
    /// Software resets performed.
    pub soft_resets: u64,
}

/// An ADSP-2191 on a board.
#[derive(Debug)]
pub struct Chip<B: Board> {
    /// The DSP core.
    pub core: Core,
    /// Peripherals, board and chip clock.
    pub io: ChipIo<B>,
    steal: u32,
    dma_hclk: u64,
    /// Counters.
    pub stats: ChipStats,
    /// The core's per-bit interrupt counts already added to `stats`.
    irq_seen: [u64; 16],
}

impl<B: Board> Chip<B> {
    /// A chip just out of hardware reset, before the boot ROM runs: internal memory is
    /// zero and the core sits at 0x000000.
    #[must_use]
    pub fn new(board: B, config: ChipConfig) -> Self {
        let image = vec![0u32; INTERNAL_WORDS]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("length is INTERNAL_WORDS"));
        let image: Box<[u32; INTERNAL_WORDS]> = image;
        Self {
            core: Core::new(&image),
            io: ChipIo {
                periph: Peripherals::new(config.clkin_hz, config.straps),
                board,
                cycle: 0,
                pending: 0,
                cnt_latch: 0,
                synced: 0,
                quiet: false,
                horizon: u64::MAX,
            },
            steal: 0,
            dma_hclk: 0,
            stats: ChipStats::default(),
            irq_seen: [0; 16],
        }
    }

    /// Runs the boot ROM for the boot mode in SYSCR.
    ///
    /// EPROM boot (001) loads the stream through [`Board::ext_read`] in boot space.
    /// The no-boot modes (000, 100) configure the EMI for 16- or 8-bit packing and jump to
    /// 0x010000.
    ///
    /// # Errors
    /// [`BootError::Unsupported`] for host, UART and SPI boot; stream errors from
    /// [`boot::eprom`].
    pub fn boot(&mut self) -> Result<BootReport, BootError> {
        let sc = self.io.periph.clock.syscr();
        let mode = ((sc & 1) << 2 | (sc >> 1) & 3) as u8;
        let p = &mut self.io.periph;
        match mode {
            0b001 => boot::eprom(&mut self.io.board, &mut p.emi, &mut p.clock, &mut self.core),
            0b000 | 0b100 => {
                // ASSUMPTION(HWR p14-18): no-boot jumps to external memory with default
                // EMI settings except the bus width; vectors stay at 0x010000.
                p.emi.configure_boot(7, 5, mode == 0);
                self.core.reset();
                self.core.set_pc(0x01_0000);
                Ok(BootReport {
                    control: [0, 0],
                    blocks: 0,
                    words: 0,
                    end: 0,
                })
            }
            m => Err(BootError::Unsupported(m)),
        }
    }

    /// Core cycles elapsed, including DMA-stolen cycles.
    #[must_use]
    pub const fn cycle(&self) -> u64 {
        self.io.cycle
    }

    /// The peripherals.
    #[must_use]
    pub const fn periph(&self) -> &Peripherals {
        &self.io.periph
    }

    /// The peripherals, mutably.
    pub const fn periph_mut(&mut self) -> &mut Peripherals {
        &mut self.io.periph
    }

    /// The board.
    pub const fn board(&mut self) -> &mut B {
        &mut self.io.board
    }

    /// Advances one core cycle. Returns `None` when DMA stole the cycle from the core.
    pub fn step(&mut self) -> Option<StepInfo> {
        if self.steal > 0 {
            self.steal -= 1;
            self.stats.dma_stolen += 1;
            let l = self.io.advance();
            self.io.pending |= l;
            return None;
        }
        // ASSUMPTION(HWR p6-4, p9-42): the DMA controller arbitrates once per HCLK and a
        // granted access holds the core off for its whole cost; interrupts raised while
        // the core is held are delivered on its next cycle.
        let hclk = self.io.periph.hclk();
        let new_hclk = std::mem::replace(&mut self.dma_hclk, hclk) != hclk;
        if new_hclk && !self.io.periph.dma.idle() {
            let mut mem = ChipMem {
                core: &mut self.core,
                board: &mut self.io.board,
                emi: self.io.periph.emi.clone(),
                hclk_div: self.io.periph.clock.hclk_div(),
            };
            let cost = self.io.periph.dma_service(&mut mem);
            if cost > 0 {
                self.steal = cost - 1;
                self.stats.dma_stolen += 1;
                let l = self.io.advance();
                self.io.pending |= l;
                return None;
            }
        }
        let info = self.core.step(&mut self.io);
        if info.interrupt.is_some() {
            self.sync_irq_stats();
        }
        if self.io.periph.clock.take_soft_reset() {
            self.soft_reset();
        }
        Some(info)
    }

    fn sync_irq_stats(&mut self) {
        let taken = self.core.interrupts_by_bit();
        for ((s, seen), &n) in self
            .stats
            .interrupts
            .iter_mut()
            .zip(&mut self.irq_seen)
            .zip(taken)
        {
            // (A core swapped in from outside restarts its counts.)
            *s += n.saturating_sub(*seen);
            *seen = n;
        }
    }

    /// Whether the next cycle can run quietly at all: no DMA activity, no stolen cycles
    /// and no interrupt requests waiting for delivery.
    #[must_use]
    pub fn can_run_quiet(&self) -> bool {
        self.steal == 0 && self.io.pending == 0 && self.io.periph.dma.idle()
    }

    /// The first cycle at or after the current one whose HCLK tick must run in full,
    /// as far as the chip itself knows (inputs from the board are the caller's
    /// concern); `u64::MAX` if none is foreseen.
    #[must_use]
    pub fn quiet_horizon(&self) -> u64 {
        if !self.can_run_quiet() {
            return self.io.cycle;
        }
        match self.io.periph.quiet_edges() {
            u64::MAX => u64::MAX,
            e => self.io.cycle + self.io.periph.clock.cycles_to_hclk(e) - 1,
        }
    }

    /// The first HCLK cycle at or after core cycle `c` (≥ the current cycle).
    #[must_use]
    pub fn hclk_cycle_at_or_after(&self, c: u64) -> u64 {
        let first = self.io.cycle + self.io.periph.clock.cycles_to_hclk(1) - 1;
        let div = u64::from(self.io.periph.clock.hclk_div());
        if c <= first {
            first
        } else {
            first + (c - first).div_ceil(div) * div
        }
    }

    /// Runs whole core cycles up to (not including) cycle `horizon` without the
    /// per-cycle clock and peripheral work, which every such cycle must not need (see
    /// [`Self::quiet_horizon`]; the board's inputs must not change before `horizon`
    /// either). An access to anything outside the core ends the run after the
    /// accessing cycle, whose tick then runs in full. Returns the cycles run.
    ///
    /// The result is identical to calling [`Self::step`] for each cycle.
    pub fn run_quiet(&mut self, horizon: u64) -> u64 {
        let start = self.io.cycle;
        if horizon <= start || !self.can_run_quiet() {
            return 0;
        }
        self.io.quiet = true;
        self.io.horizon = horizon;
        self.core.run_until(&mut self.io, u64::MAX);
        self.io.quiet = false;
        self.io.horizon = u64::MAX;
        self.io.catch_up();
        self.sync_irq_stats();
        if self.io.periph.clock.take_soft_reset() {
            self.soft_reset();
        }
        self.io.cycle - start
    }

    /// After the core ran on its own (fast execution, see
    /// [`adsp219x::core::Core::run_fast`]): takes the chip's cycle count from the core
    /// and the interrupt counters from its statistics. The clock tree and the
    /// peripherals are the caller's concern.
    pub fn sync_from_core(&mut self) {
        let c = self.core.cycles();
        self.io.cycle = c;
        self.io.synced = c;
        self.sync_irq_stats();
    }

    /// Runs `cycles` core cycles.
    pub fn run(&mut self, cycles: u64) {
        for _ in 0..cycles {
            self.step();
        }
    }

    /// Software reset (SWRST): peripherals reset, SYSCR ← NXTSCR, the core resets and
    /// either restarts at 0 (RMODE = 1) or reboots (HWR p14-15).
    pub fn soft_reset(&mut self) {
        self.stats.soft_resets += 1;
        self.io.periph.soft_reset();
        self.steal = 0;
        self.io.pending = 0;
        self.core.reset();
        if self.io.periph.clock.syscr() & syscr::RMODE == 0 {
            // A failed reboot leaves the core at 0, as no boot ROM code is modelled.
            let _ = self.boot();
        }
    }
}
