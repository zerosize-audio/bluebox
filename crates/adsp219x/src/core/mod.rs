//! Cycle-counting ADSP-2191 core: executes the [`Instr`] values produced by
//! [`crate::decode`] against the full architectural state.
//!
//! Citations: "ISR" = *ADSP-219x DSP Instruction Set Reference* rev 2.0
//! (`analysis/ref/isr_219x_full.txt`), "HWR" = *ADSP-219x/2191 DSP Hardware Reference*
//! rev 1.1 (`analysis/ref/hwr_2191_full.txt`); `isa_219x.md` §4 and its appendices D, E,
//! G, H, I quote the relevant pages.
//!
//! # Model
//!
//! [`Core::step`] advances exactly one core clock cycle. A cycle either executes one
//! instruction ([`Event::Exec`]) or is a non-executing cycle: a pipeline refill
//! ([`Event::Bubble`]), a stall ([`Event::Stall`]) or [`Event::Idle`]. The functional
//! effect of an instruction happens in its execute cycle; the cycles it costs beyond one
//! follow as bubbles/stalls. [`Bus::tick`] runs once per cycle.
//!
//! Modelled cycle effects:
//!
//! | Effect | Cycles | Source |
//! |---|---|---|
//! | Immediate JUMP/CALL/RTS/RTI taken | 1 + 4 bubbles | ISR Tables 7-1..7-4, HWR Tables 3-5, 3-6 |
//! | Delayed branch (DB) taken | 1 + 2 slots + 2 bubbles | HWR Tables 3-7, 3-8 |
//! | Conditional branch not taken (also DB) | 1 (+ slots) | ISR Table 7-1 |
//! | Conditional RTI not taken | 2 | ISR Table 7-3 |
//! | LJUMP/LCALL taken / not taken | 6 / 2 | ISR p7-40, p7-43 |
//! | Two-word Type 22/22a | 2 | HWR p3-8 |
//! | DAG/page register load → use for addressing | up to 2 stalls | HWR p4-21/22, ISR p6-6 |
//! | Two data accesses to one internal block | +1 | HWR p5-3 |
//! | Fetch conflict (PM-bus data access, or DM access to the fetch block), cache miss | +1 | HWR p3-10, p5-4 |
//! | External memory / boot-space waits | as reported by [`Bus`] | HWR p3-30 |
//! | Loop back / loop exit | 0 | HWR Tables 3-9, 3-10 |
//! | Short loop (body < 5 instructions), first loop-back | +4 | HWR p3-8, Table 3-9 note 3 |
//! | Interrupt: latch, recognise, branch | 1 + 1 + 4 | HWR p3-27, Table 3-11 |
//! | Interrupt during delayed branch | after the slots | HWR p3-20, Table 3-13 |
//! | IDLE wake-up | 1 recognise + 2 | HWR p3-36 |
//! | Effect latencies (ASTAT, MSTAT bits, CCODE, CNTR, ICNTL, IMASK, CACTL) | Table 6-2 values | ISR Table 6-2, HWR Table A-3 |
//!
//! The instruction cache ([`ICache`]) is functionally transparent; it only decides
//! whether a fetch conflict costs a cycle. The shadow write FIFO (HWR p5-17) is
//! functionally transparent for the core and not modelled.
//!
//! # Open questions
//!
//! Places where the manuals are silent or contradict each other, and the reading chosen
//! (each is also marked `ASSUMPTION(ref)` at the code that implements it):
//!
//! 1. **Vector base vs RMODE.** HWR p3-33 says the table is at 0 "unless RMODE is set";
//!    the SYSCR figure (HWR B-20: "RMODE 1 = execute from on-chip SRAM at 0x000000") and
//!    the GPIO example (HWR p14-54: "SETBIT 4 … map interrupt vector table to page 0")
//!    say the opposite. We use RMODE = 1 → base `0x00_0000`, RMODE = 0 → `0x01_0000`.
//! 2. **Latching while GIE = 0.** ISR p7-14: with interrupts globally disabled the DSP
//!    "does not recognize or latch" them; HWR p3-31 treats GIE as a global *mask*
//!    ("latching an interrupt, but not responding to it"). We latch regardless of GIE.
//! 3. **Status stack contents.** ISR p7-8 and HWR p3-26 push ASTAT and MSTAT only, though
//!    the stack is 32 bits wide and Table 6-2 lists a POP STS latency for IMASK. We push
//!    ASTAT and MSTAT only.
//! 4. **ASTAT load vs computation in the latency window.** A computation in the cycle
//!    after `ASTAT = x` reads the old (effective) flags and its result replaces the whole
//!    register, cancelling the pending load.
//! 5. **AF in the secondary bank.** HWR p2-63 lists the banked registers without AF; we
//!    bank AF too (it is a computational result register like AR, as on the 218x).
//! 6. **Counter semantics.** `DO … UNTIL CE` exits at the end of the pass on which the
//!    top-of-stack count is 1, otherwise decrements it (ISR p7-10: "expires (decrements
//!    to 1)"), so CNTR = n runs n passes and CNTR = 0 runs 65536. `IF NOT CE` is true iff
//!    the effective CNTR is not 1 (ISR p7-2; 0 counts as 65536), and decrements CNTR on
//!    every evaluation. DO pushes the CNTR register itself (load latency 0).
//! 7. **Other DO terminators.** Only CE and FOREVER are valid (HWR Table 3-15); any other
//!    code is evaluated like an IF condition at the loop end and exits when true.
//! 8. **Branches at the loop end.** A taken branch (or a delayed-branch target) leaving
//!    the loop-end instruction overrides the loop test; a branch not taken falls through
//!    to the test. Exception: a non-delayed CALL/LCALL there runs the loop test and pushes
//!    its outcome (loop begin, or the next address once the loop ends) as the return
//!    address. The manuals forbid a CALL in that slot; the DSP OS uses it anyway.
//! 9. **Short-loop threshold and penalty.** HWR p3-8 / p3-28 say loops of fewer than five
//!    instructions; Table 3-9 note 3 says fewer than six; ISR p7-10 says three. We charge
//!    the documented 4 bubbles once, at the first loop-back of a loop whose body is
//!    shorter than 5 instructions, and hold off interrupts during them.
//! 10. **Jumps near loop ends** cost "1, 2, or 3 extra cycles" (ISR p7-18/19) depending on
//!     loop ends the pipeline already fetched; not modelled.
//! 11. **Interrupt recognition points.** An interrupt latched in cycle k is recognised in
//!     cycle k + 1; the instruction executing then completes, its successor is pushed,
//!     and 4 bubbles follow. Recognition is deferred while a branch and its following
//!     cycle, delay slots, two-cycle instructions, stalls, short-loop set-up and vector
//!     entry are in progress (HWR p3-28). During later branch bubbles it is allowed and
//!     pushes the branch target.
//! 12. **IDLE wake-up.** Only an interrupt that will be serviced ends IDLE; then 2 cycles
//!     pass before the vector executes (HWR p3-36; ISR p7-74 says "one cycle"). The
//!     IDLE clock-divisor field is ignored.
//! 13. **STACKA/STACKP and LPSTACKA/LPSTACKP.** Explicit PUSH/POP use them as documented
//!     (ISR p7-61). Implicit pushes (CALL, interrupt, DO) load them with the pushed value;
//!     implicit pops (RTS, RTI, loop exit) load them with the new top of stack, if any
//!     (HWR p A-17: they "hold the top entry"). DO does not touch STACKA/STACKP. Popping
//!     an empty PC stack returns STACKP:STACKA.
//! 14. **Stack overflow.** A push onto a full stack sets STKOVERFLOW, requests the stack
//!     interrupt (IRPTL bit 3) and is dropped. PCSTKLVL is set by a push reaching ≥ 28
//!     entries or a pop reaching ≤ 3, cleared by the opposite. The 1-cycle SSTAT latency
//!     is not modelled.
//! 15. **Fetch-conflict address.** The conflicting fetch is taken to be the instruction
//!     three slots after the one accessing memory along sequential flow, wrapping at the
//!     innermost loop end (HWR p3-10: "the instruction fetch (at address n+3)"). Pending
//!     branches are ignored.
//! 16. **Execution from 16-bit blocks** (not allowed, HWR p5-7): the 16-bit word is
//!     fetched as bits 23:8 of the instruction.
//! 17. **Indirect-branch interlock.** ISR p7-50 calls IJPG/Ireg loads "zero effect
//!     latency" for indirect jumps; HWR Table 3-1 and p A-6 list IJPG as interlocked. We
//!     stall like any other DAG/page register use.
//! 18. **`BIT_REV` and pre-modify.** "DAG1 outputs all addresses generated by its index
//!     registers in bit-reversed order" (HWR p4-17): we reverse pre-modify outputs too.
//! 19. **Interlock distance.** A use in the next instruction cycle stalls 2 cycles, two
//!     cycles later 1 (HWR p4-21/22 examples); counted in cycles, so bubbles satisfy it.
//!     Loads are every explicit register write (moves, immediates, memory loads, B
//!     registers via `REG()`), not DAG post-modify updates.
//! 20. **NMI bits.** IRPTL bit 0 ignores IMASK and GIE; bit 1 (power-down) ignores IMASK
//!     only (HWR Table 3-14, p3-31). Nesting priority applies to both.
//! 21. **Re-latching.** An interrupt never re-latches while its own service routine runs
//!     (HWR p3-32), whether or not nesting is enabled.
//! 22. **Type 32a** `DM(Ia += Mb) = reg, reg = Ia`: the register receives Ia before the
//!     post-modify.
//! 23. **`NONE = <MAC op>`** (status-only encoding with a MAC function) updates MV/SV
//!     only.
//! 24. **Latencies are in cycles**, so stall and bubble cycles count toward them; an
//!     effect-latency entry of n means the instruction n + 1 cycles later is the first to
//!     see the new value.
//! 25. **POP LOOP → CNTR** uses the 1-cycle `IF NOT CE` latency of a register load;
//!     `IRPTL = x` takes effect immediately (its listed 1-cycle latency coincides with the
//!     recognition cycle). `MSTAT.TIMER` is stored but has no core effect.
//! 26. **I/O and system-register accesses** complete in one cycle; [`Bus::io_read`] has
//!     no wait-state channel, so peripheral-bus latency is not modelled. Compiled code
//!     performs these accesses through the interpreter's own code (`Core::execute`),
//!     taking whatever stall it reports, so a cost added there applies to every engine.

// Register and word widths are mixed constantly (24-bit memory, 16-bit registers, 8-bit
// pages); every narrowing cast in this module is a deliberate bit-field extraction.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod bus;
mod cache;
mod effects;
mod exec;
mod fast;
mod ff;
mod hooks;
#[cfg(feature = "jit")]
mod jit;
#[cfg(not(feature = "jit"))]
#[path = "jit_off.rs"]
mod jit;
mod mem;
pub mod regs;
mod seq;

pub use bus::{Access, Bus, ExtRead, IrqLines, NullBus};
pub use cache::ICache;
pub use fast::FastExit;
pub use hooks::{HookAction, HookFn};
pub use jit::{JitConfig, JitStats};
pub use regs::{DagRegs, DataRegs, names};

use crate::decode::{Instr, Reg, decode};
use effects::{EffReg, Effects};

/// Words of internal memory (four 16K blocks, HWR Figure 5-1).
pub const INTERNAL_WORDS: usize = 0x1_0000;
/// First address of the 16-bit internal blocks (2 and 3).
pub const DM16_BASE: u32 = 0x8000;
/// PC stack depth (ISR p7-7).
pub const PC_STACK_DEPTH: usize = 33;
/// Loop stack depth.
pub const LOOP_STACK_DEPTH: usize = 8;
/// Status stack depth.
pub const STATUS_STACK_DEPTH: usize = 16;

/// ICNTL bits (HWR Figure A-5).
pub mod icntl {
    /// Interrupt nesting enable.
    pub const INE: u16 = 1 << 4;
    /// Global interrupt enable.
    pub const GIE: u16 = 1 << 5;
    /// Biased rounding.
    pub const BIASRND: u16 = 1 << 7;
    /// PC stack level interrupt enable.
    pub const PCSTKE: u16 = 1 << 10;
}

/// CACTL bits (HWR Figure A-6).
pub mod cactl {
    /// Cache conflicting DM-bus accesses.
    pub const CDE: u16 = 1 << 5;
    /// Freeze the cache.
    pub const CFZ: u16 = 1 << 6;
    /// Cache conflicting PM-bus accesses.
    pub const CPE: u16 = 1 << 7;
    /// Reset value `b#101n nnnn` (HWR Figure A-6): CPE and CDE set, CFZ clear.
    pub const RESET: u16 = CPE | CDE;
}

/// SSTAT bits (HWR Figure A-3).
pub mod sstat {
    /// PC stack empty.
    pub const PCSTKEMPTY: u16 = 1 << 0;
    /// PC stack full.
    pub const PCSTKFULL: u16 = 1 << 1;
    /// PC stack at a high/low watermark.
    pub const PCSTKLVL: u16 = 1 << 2;
    /// Loop stack empty.
    pub const LPSTKEMPTY: u16 = 1 << 4;
    /// Loop stack full.
    pub const LPSTKFULL: u16 = 1 << 5;
    /// Status stack empty.
    pub const STSSTKEMPTY: u16 = 1 << 6;
    /// Sticky stack overflow / underflow.
    pub const STKOVERFLOW: u16 = 1 << 7;
}

/// DO-loop terminator codes as stored in [`LoopEntry::term`] (ISR Table 8-3 in DO context).
pub mod term {
    /// `UNTIL CE`.
    pub const CE: u8 = 0xE;
    /// `UNTIL FOREVER`.
    pub const FOREVER: u8 = 0xF;
}

/// One level of the loop begin/end/counter stacks (ISR p7-7, p7-10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoopEntry {
    /// First instruction of the loop (24-bit).
    pub begin: u32,
    /// Last instruction of the loop (24-bit).
    pub end: u32,
    /// Counter stack entry, decremented at each loop end.
    pub count: u16,
    /// Terminator: [`term::CE`], [`term::FOREVER`] or another condition code.
    pub term: u8,
    /// The loop is short and has not looped back yet (open question 9).
    pub short_setup: bool,
}

/// What one core cycle did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// An instruction executed (an undefined opcode executes as a NOP and is reported).
    Exec {
        /// Its address.
        pc: u32,
        /// The decoded instruction.
        instr: Instr,
    },
    /// Pipeline refill after a branch, loop set-up or interrupt.
    Bubble,
    /// Interlock, wait-state, conflict or second-word cycle.
    Stall,
    /// The core is in IDLE.
    Idle,
}

/// Result of [`Core::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepInfo {
    /// Index of the cycle just executed.
    pub cycle: u64,
    /// What happened in it.
    pub event: Event,
    /// Interrupt recognised in this cycle (its vector executes 4–5 cycles later).
    pub interrupt: Option<u8>,
}

/// Cycle accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stats {
    /// Instructions executed.
    pub instructions: u64,
    /// Refill cycles.
    pub bubbles: u64,
    /// DAG/page register interlock stalls.
    pub interlock_stalls: u64,
    /// External wait-state stalls.
    pub wait_stalls: u64,
    /// Block/fetch conflict stalls.
    pub conflict_stalls: u64,
    /// Second cycles of two-word instructions.
    pub two_cycle_stalls: u64,
    /// Cycles spent in IDLE.
    pub idle: u64,
    /// Interrupts taken.
    pub interrupts: u64,
}

/// A data memory access made by the current instruction, for the conflict model.
#[derive(Debug, Clone, Copy, Default)]
struct MemAcc {
    pm: bool,
    /// Internal block 0–3, or 4 for anything outside page 0.
    block: u8,
}

const EXTERNAL_BLOCK: u8 = 4;
/// Branch refill bubbles (HWR p3-14: "an immediate branch incurs four lost cycles").
const BRANCH_BUBBLES: u32 = 4;
/// Bubbles after the two delay slots (HWR p3-14: "a delayed branch incurs two").
const DB_BUBBLES: u32 = 2;
/// Bubbles between IDLE wake-up and the vector (HWR p3-36).
const IDLE_WAKE_BUBBLES: u32 = 2;
/// Short-loop set-up (HWR Table 3-9 note 3).
const SHORT_LOOP_BUBBLES: u32 = 4;
/// Loop bodies shorter than this are short (open question 9).
const SHORT_LOOP_LEN: u32 = 5;
/// A DAG/page register loaded in cycle c is usable for addressing in cycle c + 3.
const INTERLOCK: u64 = 3;

/// The ADSP-2191 core: registers, stacks, sequencer, DAGs and internal memory.
#[derive(Debug, Clone)]
pub struct Core {
    mem: Box<[u32]>,
    /// 16-bit DM view of all 64K internal words (`mem[a] >> 8` for `a < 0x8000`,
    /// `mem[a] as u16` for `a >= 0x8000`) so lean JIT `dm_read` is a single `uload16`.
    dm16: Box<[u16]>,
    decoded: Box<[Instr]>,
    /// Words whose predecoded instruction must be redone before it is used (stores
    /// by the program mark them; decoding is left to the first fetch).
    stale: Box<[bool]>,
    ext_fetch: Option<(u32, Instr, u32)>,

    d: [DataRegs; 2],
    dag: [DagRegs; 2],
    px: u16,
    dmpg1: u16,
    dmpg2: u16,
    iopg: u16,
    ijpg: u16,
    astat: u16,
    mstat: u16,
    ccode: u16,
    cntr: u16,
    icntl: u16,
    imask: u16,
    irptl: u16,
    cactl: u16,
    eff: Effects,

    stacka: u16,
    stackp: u16,
    lpstacka: u16,
    lpstackp: u16,
    pc_stack: [u32; PC_STACK_DEPTH],
    pc_sp: usize,
    loops: [LoopEntry; LOOP_STACK_DEPTH],
    loop_sp: usize,
    sts: [(u16, u16); STATUS_STACK_DEPTH],
    sts_sp: usize,
    stk_overflow: bool,
    pcstklvl: bool,
    /// Interrupts whose service routine is running (an internal "current level").
    in_service: u16,

    pc: u32,
    cycle: u64,
    stall: u32,
    bubbles: u32,
    irq_ok_at: u64,
    ds_left: u8,
    ds_target: Option<u32>,
    idle: bool,
    /// End address of the innermost loop, or `u32::MAX`.
    loop_end: u32,

    ready_i: [u64; 8],
    ready_m: [u64; 8],
    /// DMPG1, DMPG2, IOPG, IJPG.
    ready_pg: [u64; 4],
    ready_max: u64,

    acc: [MemAcc; 2],
    acc_n: usize,
    cache: ICache,
    stats: Stats,
    /// Interrupts taken, by IRPTL bit (kept apart from [`Stats`]).
    irq_taken: [u64; 16],
    /// Internal memory words changed (for loop fast-forward).
    mem_writes: u64,
    ff: ff::Ff,
    fast: fast::FastState,
    hooks: hooks::Hooks,
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    jit: jit::Jit,
}

impl Core {
    /// A core holding `image` as internal memory (24-bit words in blocks 0–1, zero-extended
    /// 16-bit words in blocks 2–3, the layout of a loaded boot stream), in the state the
    /// boot kernel leaves it: reset, executing from `0x000000` with the vector table at 0
    /// (RMODE = 1).
    ///
    /// # Examples
    /// ```
    /// use adsp219x::core::{Core, INTERNAL_WORDS, NullBus, names};
    /// let mut image = Box::new([0u32; INTERNAL_WORDS]);
    /// image[0] = 0x40_0050; // AX0 = 5
    /// let mut core = Core::new(&image);
    /// core.step(&mut NullBus);
    /// assert_eq!(core.reg(names::AX0), 5);
    /// assert_eq!(core.pc(), 1);
    /// ```
    #[must_use]
    pub fn new(image: &[u32; INTERNAL_WORDS]) -> Self {
        let mut core = Self {
            mem: vec![0; INTERNAL_WORDS].into_boxed_slice(),
            dm16: vec![0; INTERNAL_WORDS].into_boxed_slice(),
            decoded: vec![Instr::Nop; INTERNAL_WORDS].into_boxed_slice(),
            stale: vec![false; INTERNAL_WORDS].into_boxed_slice(),
            ext_fetch: None,
            d: [DataRegs::default(); 2],
            dag: [DagRegs::default(); 2],
            px: 0,
            dmpg1: 0,
            dmpg2: 0,
            iopg: 0,
            ijpg: 0,
            astat: 0,
            mstat: 0,
            ccode: 0,
            cntr: 0,
            icntl: 0,
            imask: 0,
            irptl: 0,
            cactl: cactl::RESET,
            eff: Effects::new(),
            stacka: 0,
            stackp: 0,
            lpstacka: 0,
            lpstackp: 0,
            pc_stack: [0; PC_STACK_DEPTH],
            pc_sp: 0,
            loops: [LoopEntry::default(); LOOP_STACK_DEPTH],
            loop_sp: 0,
            sts: [(0, 0); STATUS_STACK_DEPTH],
            sts_sp: 0,
            stk_overflow: false,
            pcstklvl: false,
            in_service: 0,
            pc: 0,
            cycle: 0,
            stall: 0,
            bubbles: 0,
            irq_ok_at: 0,
            ds_left: 0,
            ds_target: None,
            idle: false,
            loop_end: u32::MAX,
            ready_i: [0; 8],
            ready_m: [0; 8],
            ready_pg: [0; 4],
            ready_max: 0,
            acc: [MemAcc::default(); 2],
            acc_n: 0,
            cache: ICache::new(),
            stats: Stats::default(),
            irq_taken: [0; 16],
            mem_writes: 0,
            ff: ff::Ff::default(),
            fast: fast::FastState::default(),
            hooks: hooks::Hooks::default(),
            jit: jit::Jit::default(),
        };
        core.load_internal(image);
        core.reset();
        core
    }

    /// The whole architectural and timing state as text, without caches that only
    /// speed things up (predecoded instructions, compiled code) or per-instruction
    /// scratch: equal for two cores that behaved identically. For differential tests.
    #[doc(hidden)]
    #[must_use]
    pub fn state_fingerprint(&self) -> String {
        let mut c = self.clone();
        c.dm16 = Box::new([]);
        c.decoded = Box::new([]);
        c.stale = Box::new([]);
        c.acc = [MemAcc::default(); 2];
        c.acc_n = 0;
        c.jit = jit::Jit::default();
        format!("{c:?}")
    }

    /// Replaces internal memory with `image` (masked to 24 bits in blocks 0–1 and 16 bits
    /// in blocks 2–3) and re-predecodes it.
    pub fn load_internal(&mut self, image: &[u32; INTERNAL_WORDS]) {
        for (a, ((dst, dst16), &w)) in self
            .mem
            .iter_mut()
            .zip(self.dm16.iter_mut())
            .zip(image.iter())
            .enumerate()
        {
            if a < DM16_BASE as usize {
                let v = w & 0xFF_FFFF;
                *dst = v;
                *dst16 = (v >> 8) as u16;
            } else {
                let v = w & 0xFFFF;
                *dst = v;
                *dst16 = v as u16;
            }
        }
        for a in 0..INTERNAL_WORDS {
            self.redecode(a);
        }
        self.fast = fast::FastState::default();
        self.jit_reset();
    }

    /// Puts the core in its documented reset state (HWR Tables A-4, A-6, A-8 and
    /// Figure A-6) and starts at 0x000000, as after the boot kernel's final jump.
    ///
    /// Status, mode and interrupt registers clear, page registers are 0, CACTL =
    /// `b#1010_0000`, all stacks empty, cache invalid, IDLE and pending branches
    /// cancelled. Registers documented as undefined after reset (data, DAG, CNTR,
    /// CCODE, PX, `STACKx`) are zeroed. Memory and the cycle counter are kept.
    pub fn reset(&mut self) {
        self.d = [DataRegs::default(); 2];
        self.dag = [DagRegs::default(); 2];
        self.px = 0;
        self.dmpg1 = 0;
        self.dmpg2 = 0;
        self.iopg = 0;
        self.ijpg = 0;
        self.astat = 0;
        self.mstat = 0;
        self.ccode = 0;
        self.cntr = 0;
        self.icntl = 0;
        self.imask = 0;
        self.irptl = 0;
        self.cactl = cactl::RESET;
        self.eff = Effects::new();
        self.eff.force(EffReg::Cactl, cactl::RESET);
        self.stacka = 0;
        self.stackp = 0;
        self.lpstacka = 0;
        self.lpstackp = 0;
        self.pc_sp = 0;
        self.loop_sp = 0;
        self.sts_sp = 0;
        self.stk_overflow = false;
        self.pcstklvl = false;
        self.in_service = 0;
        self.loop_end = u32::MAX;
        self.cache.flush();
        self.ext_fetch = None;
        self.ready_i = [0; 8];
        self.ready_m = [0; 8];
        self.ready_pg = [0; 4];
        self.ready_max = 0;
        self.set_pc(0);
    }

    /// Jumps to `pc` immediately, cancelling bubbles, stalls, delay slots and IDLE.
    pub fn set_pc(&mut self, pc: u32) {
        self.pc = pc & 0xFF_FFFF;
        self.stall = 0;
        self.bubbles = 0;
        self.ds_left = 0;
        self.ds_target = None;
        self.idle = false;
        self.ext_fetch = None;
    }

    /// Address of the next instruction to execute.
    #[must_use]
    pub const fn pc(&self) -> u32 {
        self.pc
    }

    /// I/O page register (`IOPG`).
    #[must_use]
    pub const fn iopg(&self) -> u16 {
        self.iopg
    }

    /// Sets `IOPG` directly (for verified lean-mode native kernels).
    #[inline]
    pub const fn set_iopg_fast(&mut self, v: u16) {
        self.iopg = v;
    }

    /// Data-memory page 1 register (`DMPG1`).
    #[must_use]
    pub const fn dmpg1(&self) -> u16 {
        self.dmpg1
    }

    /// Data-memory page 2 register (`DMPG2`).
    #[must_use]
    pub const fn dmpg2(&self) -> u16 {
        self.dmpg2
    }

    /// Whether the core can be fast-forwarded cleanly via [`Self::idle_until`] without
    /// entering compiled code (no pending interrupt, effects, delay slots or hooks).
    #[inline]
    #[must_use]
    pub fn can_fast_idle(&self) -> bool {
        self.jit_lean()
            && self.eff.is_empty()
            && self.ds_left == 0
            && !self.idle
            && !self.irq_ready()
    }

    /// Direct mutable access to computational register bank `bank` (`0` = primary, `1` = secondary).
    #[inline]
    pub const fn regs_bank_mut(&mut self, bank: usize) -> &mut DataRegs {
        &mut self.d[bank]
    }

    /// Direct mutable access to DAG register bank `bank` (`0` = primary, `1` = secondary).
    #[inline]
    pub const fn dag_bank_mut(&mut self, bank: usize) -> &mut DagRegs {
        &mut self.dag[bank]
    }

    /// Whether `tx_bit` is the sole enabled interrupt in `bits` (in `IRPTL` bit positions
    /// 4..=15) and can be taken immediately in lean fast mode with clean core state.
    #[inline]
    #[must_use]
    pub fn can_fast_isr(&self, tx_bit: u16, bits: u16) -> bool {
        let mask = self.irq_mask();
        self.jit_lean()
            && tx_bit != 0
            && (bits & mask) == tx_bit
            && (self.irptl & mask) == 0
            && self.in_service == 0
            && (self.eff.get(effects::EffReg::Mstat) & crate::units::Mstat::SEC_REG) == 0
            && self.ds_left == 0
            && self.bubbles == 0
            && self.stall == 0
            && self.dmpg1 == 0
            && self.dmpg2 == 0
            && self.eff.is_empty()
            && self.cycle >= self.irq_ok_at
            && !self.idle
    }

    /// Fast read of a 16-bit internal DM word (`addr >= 0x8000`).
    #[inline]
    #[must_use]
    pub fn read_dm16_fast(&self, addr: u16) -> u16 {
        debug_assert!(addr >= 0x8000);
        self.dm16[usize::from(addr)]
    }

    /// Fast read of a 16-bit internal word from any internal address (`0x0000..=0xFFFF`).
    #[inline]
    #[must_use]
    pub fn read_dm16_any(&self, addr: u16) -> u16 {
        self.dm16[usize::from(addr)]
    }

    /// Fast read of a 24-bit internal PM word (`addr < 0x8000`).
    #[inline]
    #[must_use]
    pub fn read_pm24_fast(&self, addr: u16) -> u32 {
        self.mem[usize::from(addr)]
    }

    /// Fast write of a 16-bit internal DM word (`addr >= 0x8000`) in lean mode.
    #[inline]
    pub fn write_dm16_fast(&mut self, addr: u16, val: u16) {
        debug_assert!(addr >= 0x8000);
        let a = usize::from(addr);
        self.mem[a] = u32::from(val);
        self.dm16[a] = val;
    }

    /// Fast write of a 16-bit DM word to any internal address (`0x0000..=0xFFFF`).
    /// For 24-bit PM blocks (`< 0x8000`) stores `val << 8` (matching `Core::dm_write`)
    /// and defers predecode while still invalidating any compiled code on that page.
    #[inline]
    pub fn write_dm16_any(&mut self, addr: u16, val: u16) {
        let a = usize::from(addr);
        if addr >= 0x8000 {
            self.mem[a] = u32::from(val);
            self.dm16[a] = val;
        } else {
            self.mem[a] = u32::from(val) << 8;
            self.dm16[a] = val;
            self.stale[a] = true;
            if let Some(prev) = a.checked_sub(1) {
                self.stale[prev] = true;
            }
            self.jit_invalidate(a);
        }
    }

    /// Pops and returns the top of the PC stack (as `RTS` does).
    #[inline]
    pub fn pop_pc_stack(&mut self) -> u32 {
        self.pc_pop() & 0xFF_FFFF
    }

    /// Peeks the top of the PC stack without modifying it.
    #[inline]
    #[must_use]
    pub fn peek_pc_stack(&self) -> Option<u32> {
        self.pc_sp
            .checked_sub(1)
            .map(|i| self.pc_stack[i] & 0xFF_FFFF)
    }

    /// Pushes a return address onto the PC stack (as `CALL`/`LCALL` does).
    #[inline]
    pub fn push_pc_stack(&mut self, pc: u32) {
        self.pc_push(pc & 0xFF_FFFF);
    }

    /// Sets `PC` directly for lean-mode kernel dispatch.
    #[inline]
    pub fn set_pc_fast(&mut self, pc: u32) {
        self.pc = pc & 0xFF_FFFF;
        self.fast.watch_head = fast::NO_WATCH;
    }

    /// Mutable access to the 64 KiB 16-bit internal DM mirror (`0x0000..=0xFFFF`).
    /// Callers writing to `addr >= 0x8000` must keep `mem[addr]` in sync; use
    /// [`Core::dm16_ref`] for read-only access or `write_dm16_fast` for writes.
    #[inline]
    #[must_use]
    pub fn dm16_ref(&self) -> &[u16] {
        &self.dm16
    }

    /// Simultaneous mutable access to the 64 KiB `dm16` mirror and 64K `mem` array so
    /// verified lean-mode DSP kernels can read/write private DM (`>= 0x8000`) without
    /// per-element bounds checks.
    ///
    /// # Panics
    /// Never panics on a properly constructed `Core` (both buffers have fixed length 65,536).
    #[inline]
    pub fn dm16_and_mem_mut(&mut self) -> (&mut [u16; 65536], &mut [u32; 65536]) {
        let dm: &mut [u16; 65536] = (&mut *self.dm16).try_into().expect("64K dm16");
        let mem: &mut [u32; 65536] = (&mut *self.mem).try_into().expect("64K mem");
        (dm, mem)
    }

    /// Updates `MSTAT` bits immediately (both architectural and effective) when no pending
    /// effects exist.
    #[inline]
    pub fn set_mstat_fast(&mut self, clear_bits: u16, set_bits: u16) {
        let m = (self.mstat & !clear_bits) | set_bits;
        self.mstat = m;
        self.eff.force(effects::EffReg::Mstat, m);
    }

    /// Current loop counter (`CNTR`).
    #[inline]
    #[must_use]
    pub const fn cntr(&self) -> u16 {
        self.cntr
    }

    /// Sets the loop counter (`CNTR`).
    #[inline]
    pub const fn set_cntr(&mut self, v: u16) {
        self.cntr = v;
    }

    /// Current `ASTAT` register.
    #[inline]
    #[must_use]
    pub const fn astat_raw(&self) -> u16 {
        self.astat
    }

    /// Sets `ASTAT` (both architectural and effective) immediately.
    #[inline]
    pub fn set_astat_fast(&mut self, v: u16) {
        self.astat = v;
        self.eff.force(effects::EffReg::Astat, v);
    }

    /// Current effective `MSTAT`.
    #[inline]
    #[must_use]
    pub fn eff_mstat(&self) -> u16 {
        self.eff.get(effects::EffReg::Mstat)
    }

    /// Sets `PX` (program-memory extension byte).
    #[inline]
    pub const fn set_px(&mut self, v: u16) {
        self.px = v & 0xFF;
    }

    /// Accounts for an in-place fast-path ISR that consumed `cycles` core cycles for
    /// interrupt `irq_num` (0..16).
    #[inline]
    pub fn finish_fast_isr(&mut self, cycles: u64, irq_num: u8) {
        self.cycle += cycles;
        self.irq_ok_at = self.cycle;
        self.fast.watch_head = fast::NO_WATCH;
        self.stats.interrupts += 1;
        self.irq_taken[usize::from(irq_num & 15)] += 1;
    }

    /// Accounts for `count` batched in-place fast-path ISRs for interrupt `irq_num`
    /// without advancing `cycle` (used when the slots elapsed concurrently with main-loop
    /// execution or idle wait in lean mode).
    #[inline]
    pub fn record_batched_isrs(&mut self, count: u64, irq_num: u8) {
        self.stats.interrupts += count;
        self.irq_taken[usize::from(irq_num & 15)] += count;
    }

    /// Cycles executed so far.
    #[must_use]
    pub const fn cycles(&self) -> u64 {
        self.cycle
    }

    /// Cycle accounting.
    #[must_use]
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Loop passes skipped by fast-forward so far.
    #[must_use]
    pub const fn passes_skipped(&self) -> u64 {
        self.ff.skipped
    }

    /// Interrupts taken since construction, by IRPTL bit (not cleared by [`Self::reset`]).
    #[must_use]
    pub const fn interrupts_by_bit(&self) -> &[u64; 16] {
        &self.irq_taken
    }

    /// The instruction cache (tags and hit/miss counters).
    #[must_use]
    pub const fn cache(&self) -> &ICache {
        &self.cache
    }

    /// Whether the core is waiting in IDLE.
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        self.idle
    }

    /// Internal memory, one entry per address (24 bits in blocks 0–1, 16 in 2–3).
    #[must_use]
    pub fn mem(&self) -> &[u32] {
        &self.mem
    }

    /// Writes internal memory as a debugger would (no PX, no timing) and re-predecodes.
    pub fn write_mem(&mut self, addr: u16, value: u32) {
        let a = usize::from(addr);
        self.mem_writes += 1;
        if u32::from(addr) < DM16_BASE {
            let v = value & 0xFF_FFFF;
            self.mem[a] = v;
            self.dm16[a] = (v >> 8) as u16;
            self.redecode(a);
            if let Some(prev) = a.checked_sub(1) {
                self.redecode(prev);
            }
            self.fast.invalidate(a);
            self.jit_invalidate(a);
        } else {
            let v = value & 0xFFFF;
            self.mem[a] = v;
            self.dm16[a] = v as u16;
            // Defer decoding of 16-bit data memory until fetched; JIT never compiles
            // addresses >= 0x8000, so only a two-word instruction starting at 0x7FFF
            // can be affected.
            self.stale[a] = true;
            self.stale[a - 1] = true;
            self.fast.invalidate(a);
            if u32::from(addr) == DM16_BASE {
                self.jit_invalidate(a - 1);
            }
        }
    }

    /// The active computational register bank (selected by the effective `SEC_REG`).
    #[must_use]
    pub fn regs(&self) -> &DataRegs {
        self.r()
    }

    /// Mutable access to the active computational register bank (debugger use).
    pub fn regs_mut(&mut self) -> &mut DataRegs {
        self.r_mut()
    }

    /// A computational register bank: `false` = primary, `true` = secondary.
    #[must_use]
    pub const fn regs_bank(&self, secondary: bool) -> &DataRegs {
        &self.d[secondary as usize]
    }

    /// The active DAG register bank (selected by the effective `SEC_DAG`).
    #[must_use]
    pub fn dag(&self) -> &DagRegs {
        self.g()
    }

    /// Mutable access to the active DAG register bank (hooks, debugger use: no
    /// interlock or effect latency).
    pub fn dag_mut(&mut self) -> &mut DagRegs {
        self.g_mut()
    }

    /// A DAG register bank: `false` = primary, `true` = secondary.
    #[must_use]
    pub const fn dag_bank(&self, secondary: bool) -> &DagRegs {
        &self.dag[secondary as usize]
    }

    /// Reads any core register as `Dreg = reg` would.
    #[must_use]
    pub fn reg(&self, r: Reg) -> u16 {
        self.read_reg(r)
    }

    /// Writes any core register as a debugger would: the effect is immediate (no effect
    /// latency, no interlock) and every other pending effect is settled too.
    pub fn set_reg(&mut self, r: Reg, value: u16) {
        self.write_reg(r, value);
        self.eff.settle();
        self.ready_i = [0; 8];
        self.ready_m = [0; 8];
        self.ready_pg = [0; 4];
        self.ready_max = 0;
    }

    /// Effective (latency-delayed) MSTAT, which actually controls the modes.
    #[must_use]
    pub const fn mstat_effective(&self) -> u16 {
        self.eff.get(EffReg::Mstat)
    }

    /// Effective ASTAT, as seen by conditions.
    #[must_use]
    pub const fn astat_effective(&self) -> u16 {
        self.eff.get(EffReg::Astat)
    }

    /// Effective IMASK.
    #[must_use]
    pub const fn imask_effective(&self) -> u16 {
        self.eff.get(EffReg::Imask)
    }

    /// Effective ICNTL.
    #[must_use]
    pub const fn icntl_effective(&self) -> u16 {
        self.eff.get(EffReg::Icntl)
    }

    /// Whether every register write has taken effect.
    #[must_use]
    pub const fn effects_settled(&self) -> bool {
        self.eff.is_settled()
    }

    /// The PC stack, bottom first.
    #[must_use]
    pub fn pc_stack(&self) -> &[u32] {
        &self.pc_stack[..self.pc_sp]
    }

    /// The loop stacks, outermost first.
    #[must_use]
    pub fn loop_stack(&self) -> &[LoopEntry] {
        &self.loops[..self.loop_sp]
    }

    /// The status stack as `(ASTAT, MSTAT)` pairs, bottom first.
    #[must_use]
    pub fn status_stack(&self) -> &[(u16, u16)] {
        &self.sts[..self.sts_sp]
    }

    /// Interrupts whose service routine is running (bit n = interrupt n).
    #[must_use]
    pub const fn in_service(&self) -> u16 {
        self.in_service
    }

    /// Runs `cycles` cycles.
    pub fn run<B: Bus>(&mut self, bus: &mut B, cycles: u64) {
        for _ in 0..cycles {
            self.step(bus);
        }
    }

    /// Steps until the cycle counter reaches `limit` or [`Bus::keep_running`] turns
    /// false (checked before every cycle). Each cycle is exactly a [`Self::step`].
    pub fn run_until<B: Bus>(&mut self, bus: &mut B, limit: u64) {
        while self.cycle < limit && bus.keep_running() {
            self.fast_forward(bus, limit);
            self.step(bus);
        }
    }

    /// Advances one core clock cycle.
    ///
    /// Order within the cycle: pending register effects due now are applied; the cycle is
    /// a stall, a refill bubble, an IDLE cycle or an instruction's execute cycle; then
    /// [`Bus::tick`] runs and its interrupt requests are latched into IRPTL, to be
    /// recognised from the next cycle on.
    ///
    /// # Examples
    /// A taken `JUMP` is followed by four refill cycles (ISR Table 7-1):
    /// ```
    /// use adsp219x::core::{Core, Event, INTERNAL_WORDS, NullBus};
    /// let mut image = Box::new([0u32; INTERNAL_WORDS]);
    /// image[0] = 0x18_005F; // JUMP +5
    /// let mut core = Core::new(&image);
    /// assert!(matches!(core.step(&mut NullBus).event, Event::Exec { pc: 0, .. }));
    /// for _ in 0..4 {
    ///     assert_eq!(core.step(&mut NullBus).event, Event::Bubble);
    /// }
    /// assert!(matches!(core.step(&mut NullBus).event, Event::Exec { pc: 5, .. }));
    /// ```
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> StepInfo {
        let now = self.cycle;
        self.eff.tick(now);
        let mut interrupt = None;
        let event = if self.stall > 0 {
            self.stall -= 1;
            Event::Stall
        } else if self.bubbles > 0 {
            self.stats.bubbles += 1;
            if now >= self.irq_ok_at
                && self.ds_left == 0
                && let Some(n) = self.irq_candidate()
            {
                // ASSUMPTION(HWR p3-28): this bubble is the recognition cycle; the pending
                // fetch of the branch target is abandoned and the target becomes the
                // return address.
                let ret = self.pc;
                self.enter_interrupt(n, ret, bus);
                interrupt = Some(n);
            } else {
                self.bubbles -= 1;
            }
            Event::Bubble
        } else if self.idle {
            self.stats.idle += 1;
            if let Some(n) = self.irq_candidate() {
                // ASSUMPTION(HWR p3-36): "after two cycles used to fetch and decode the
                // first instruction of the interrupt service routine".
                self.idle = false;
                let ret = self.pc;
                self.enter_interrupt(n, ret, bus);
                self.bubbles = IDLE_WAKE_BUBBLES;
                interrupt = Some(n);
            }
            Event::Idle
        } else {
            self.exec_cycle(bus, now, &mut interrupt)
        };
        let lines = bus.tick(now);
        if (lines.raise | lines.clear) & 0xFFF0 != 0 {
            self.latch(lines);
        }
        self.cycle = now + 1;
        StepInfo {
            cycle: now,
            event,
            interrupt,
        }
    }

    /// The predecoded instruction at internal address `a` (decoding it now if a store
    /// changed it or the word after it).
    #[inline]
    pub(super) fn instr_at(&mut self, a: usize) -> Instr {
        if self.stale[a] {
            self.redecode(a);
        }
        self.decoded[a]
    }

    /// Predecodes the instruction at internal address `a`.
    fn redecode(&mut self, a: usize) {
        self.stale[a] = false;
        let w = self.fetch_word(a);
        let next = if a + 1 < INTERNAL_WORDS {
            self.fetch_word(a + 1)
        } else {
            0
        };
        self.decoded[a] = decode(w, next);
    }

    /// The 24-bit word an instruction fetch from internal address `a` sees.
    fn fetch_word(&self, a: usize) -> u32 {
        let w = self.mem[a];
        // ASSUMPTION(HWR p5-7): 16-bit blocks cannot hold instructions; a fetch from one
        // sees the 16-bit word in bits 23:8, like a PM-bus data read.
        if a < DM16_BASE as usize { w } else { w << 8 }
    }
}
