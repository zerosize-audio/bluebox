//! The core's window onto everything it does not own.
//!
//! The core owns the 64K words of internal SRAM (page 0, HWR Figure 5-1), the DAG base
//! registers B0–B7 and the cache control register CACTL (system control registers
//! `REG(0x00)`–`REG(0x07)` and `REG(0x0F)`, HWR Appendix A "def219x.h"). Everything else
//! goes through [`Bus`]:
//!
//! - external memory, boot memory and the boot ROM — any 24-bit address whose page
//!   (bits 23:16) is not 0 (HWR "ADSP-2191 DSP Memory Map", Figure 5-4). Whether an
//!   external access selects an `MSx` bank or boot space (`BMS`) depends on the EMI
//!   configuration (`E_STAT`), which only the bus knows (HWR "Boot Memory Space
//!   Settings", p7-7);
//! - I/O memory space, `IO(IOPG:addr10)` (ISR Type 34, HWR "I/O Memory Space");
//! - the remaining system control registers, `REG(addr8)` (ISR Type 35);
//! - peripheral interrupt requests (IRPTL bits 4–15, HWR Table 3-14) and the PF input
//!   pins tested by `SWCOND` (ISR Table 1-3 / HWR Table A-7).

/// Which bus and word width an external access uses (HWR Table 5-1, p5-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Instruction fetch over the PM bus: one 24-bit word.
    Fetch,
    /// PM-bus data access: one 24-bit word whose 8 LSBs come from / go to PX
    /// (HWR "Internal Data Bus Exchange", p5-7).
    Pm,
    /// DM-bus data access: one 16-bit word.
    Dm,
}

/// Result of an external read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExtRead {
    /// The word read: 24 bits for [`Access::Fetch`] / [`Access::Pm`], 16 bits for
    /// [`Access::Dm`].
    pub value: u32,
    /// Core stall cycles the access costs ("external accesses: reads stall the core",
    /// HWR ch. 7; waitstates delay interrupt servicing, HWR p3-30).
    pub waits: u32,
}

/// Interrupt request lines driven by the bus for one core cycle.
///
/// Only bits 4–15 (the user-assignable `DSPIRQ0`–`DSPIRQ11` levels, HWR Table 3-14) are
/// honoured; bits 0–3 belong to the core and are ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IrqLines {
    /// Bits to latch into IRPTL this cycle.
    pub raise: u16,
    /// Bits to clear from IRPTL this cycle (a de-asserted level request).
    pub clear: u16,
}

impl IrqLines {
    /// No request.
    pub const NONE: Self = Self { raise: 0, clear: 0 };
}

/// Everything outside the core. All methods have inert defaults, so a test bus only
/// overrides what it needs.
///
/// The core calls [`Bus::tick`] exactly once per core clock cycle, after that cycle's
/// work, so a peripheral model advances in lock-step with the core.
pub trait Bus {
    /// Reads external/boot memory at the 24-bit address `addr` (page ≠ 0).
    fn ext_read(&mut self, addr: u32, access: Access) -> ExtRead {
        let _ = (addr, access);
        ExtRead::default()
    }

    /// Writes external/boot memory; returns the stall cycles the write costs (0 for a
    /// posted write).
    fn ext_write(&mut self, addr: u32, value: u32, access: Access) -> u32 {
        let _ = (addr, value, access);
        0
    }

    /// `Dreg = IO(addr10)` with the page from IOPG.
    fn io_read(&mut self, page: u8, addr: u16) -> u16 {
        let _ = (page, addr);
        0
    }

    /// `IO(addr10) = Dreg` with the page from IOPG.
    fn io_write(&mut self, page: u8, addr: u16, value: u16) {
        let _ = (page, addr, value);
    }

    /// `Dreg = REG(addr8)` for every address the core does not own (not B0–B7, CACTL).
    fn sysreg_read(&mut self, addr: u8) -> u16 {
        let _ = addr;
        0
    }

    /// `REG(addr8) = Dreg` for every address the core does not own.
    fn sysreg_write(&mut self, addr: u8, value: u16) {
        let _ = (addr, value);
    }

    /// Advances the outside world by one core cycle (`cycle` is the index of the cycle
    /// that just completed) and returns the interrupt lines for it.
    fn tick(&mut self, cycle: u64) -> IrqLines {
        let _ = cycle;
        IrqLines::NONE
    }

    /// Levels of the PF0–PF15 input pins (bit n = `PFn` high), for `SWCOND`.
    fn pf_inputs(&mut self) -> u16 {
        0
    }

    /// The cycle before which [`crate::core::Core::run_until`] may skip repeating
    /// loop passes (see [`Self::skip_quiet`]); 0 = never.
    fn run_limit(&self) -> u64 {
        0
    }

    /// Accounts for `cycles` cycles before [`Self::run_limit`] whose ticks would each
    /// have done nothing and returned no interrupt lines; only called when
    /// [`Self::run_limit`] allows it.
    fn skip_quiet(&mut self, cycles: u64) {
        let _ = cycles;
    }

    /// Whether [`crate::core::Core::run_until`] may start another cycle.
    fn keep_running(&self) -> bool {
        true
    }

    /// `SYSCR.RMODE`: `true` puts the interrupt vector table at `0x00_0000`, `false` at
    /// `0x01_0000`. See open question 1 in [`crate::core`].
    fn rmode(&mut self) -> bool {
        true
    }

    /// Fast execution ([`crate::core::Core::run_fast`]): the core cycle of the
    /// instruction about to reach the bus (an I/O, system-register or external-memory
    /// access). Called before the access.
    fn fast_at(&mut self, cycle: u64) {
        let _ = cycle;
    }

    /// Fast execution: called after an instruction that reached the bus. Returns the
    /// IRPTL bits (4–15) to latch now and the cycle before which the run must stop
    /// (`u64::MAX` = no new limit).
    fn fast_sync(&mut self) -> (u16, u64) {
        (0, u64::MAX)
    }

    /// Fast execution: combined `fast_at(cycle)` + `io_read(page, addr)` + `fast_sync()`.
    /// Buses whose read cannot raise interrupts or shorten the deadline can return
    /// `(val, 0, u64::MAX)` directly without syncing.
    fn fast_io_read(&mut self, cycle: u64, page: u8, addr: u16) -> (u16, u16, u64) {
        self.fast_at(cycle);
        let v = self.io_read(page, addr);
        let (bits, l) = self.fast_sync();
        (v, bits, l)
    }

    /// Fast execution: combined `fast_at(cycle)` + `io_write(page, addr, value)` + `fast_sync()`.
    fn fast_io_write(&mut self, cycle: u64, page: u8, addr: u16, value: u16) -> (u16, u64) {
        self.fast_at(cycle);
        self.io_write(page, addr, value);
        self.fast_sync()
    }

    /// Fast execution: the run reached its limit at `cycle` (or skipped a polling loop
    /// or an IDLE wait up to it). A bus that can bring everything outside the core up to
    /// `cycle` without ending the run returns the IRPTL bits (4–15) to latch now and the
    /// new limit (later than `cycle`); `None` (the default) ends the run.
    fn fast_deadline(&mut self, cycle: u64) -> Option<(u16, u64)> {
        let _ = cycle;
        None
    }

    /// Fast execution: like [`Self::fast_deadline`], with access to `&mut Core` so a bus
    /// can accelerate verified high-frequency interrupt handlers in place without leaving
    /// the run loop. Defaults to calling [`Self::fast_deadline`].
    fn fast_deadline_core(&mut self, core: &mut crate::core::Core) -> Option<(u16, u64)> {
        self.fast_deadline(core.cycles())
    }

    /// Fast execution: the IRPTL bits the core could recognise if they were latched
    /// (`IMASK` and `ICNTL.GIE`; bits 0 and 1 as in the core's priority logic) are now
    /// `mask`, from the instruction boundary at `cycle` on. The core reports the mask at
    /// the start of each run and whenever it changes, and reports `u16::MAX` just before
    /// an instruction that reads or writes IRPTL itself.
    ///
    /// A bus may then leave out of its limits the moments at which only requests the
    /// core cannot recognise are made, and latch those requests at any later call, as
    /// long as every request made up to `cycle` has been returned once the mask widens
    /// to cover it: a request the core cannot recognise is only observable through
    /// IRPTL. Returns the IRPTL bits (4–15) to latch now and the cycle before which the
    /// run must stop, as [`Self::fast_sync`].
    fn fast_mask(&mut self, cycle: u64, mask: u16) -> (u16, u64) {
        let _ = (cycle, mask);
        (0, u64::MAX)
    }
}

/// A bus with nothing attached: external reads return 0, writes vanish, no interrupts.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullBus;

impl Bus for NullBus {}
