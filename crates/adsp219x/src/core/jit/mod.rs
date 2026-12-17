//! Native-code translation for [`Core::run_fast`] with Cranelift.
//!
//! # Contract
//!
//! Compiled code is a drop-in replacement for the fast interpreter's loop body: after
//! it returns, the architectural state, the cycle counter and every statistic are
//! exactly what the interpreter would have produced executing the same instructions,
//! and the bus sees the same accesses at the same cycles (see the lock-step tests in
//! `tests/jit.rs`). [`Core::set_jit`] turns it off; the interpreter is unchanged.
//!
//! # Regions
//!
//! A region is the code reachable from an entry address along fall-through and static
//! branch targets (up to [`MAX_NODES`] instructions), compiled into one native function
//! `fn(*mut Core, *mut Ctx, limit, entry) -> exit`. Each node is an instruction address
//! plus the static context it is reached with: the effective `MSTAT` (register banks,
//! `BIT_REV`, saturation and multiplier modes are constants in the code; ENA/DIS
//! changes it statically), the delayed-branch slot state and a short predicted return
//! stack: a CALL is followed into the subroutine, and its RTS continues statically
//! when the popped address is the predicted one (otherwise the region exits).
//! Regions are keyed by the entry address, the effective `MSTAT` and the innermost
//! loop's end and start addresses, so the loop-end test and the fetch-conflict address
//! are static too. Every node outside delay slots is also an entry point (the `entry`
//! argument selects it), so one region serves all the addresses it covers.
//!
//! The cycle counter, the instruction count and `ASTAT` (one variable for both its
//! architectural and effective values) live in Cranelift variables;
//! everything else is read and written in the core directly. Core, internal memory and
//! the run context are separate alias regions, so loads are forwarded across stores to
//! the others.
//!
//! # Instructions the translator doesn't implement
//!
//! I/O and system-register accesses on the bus, stack, loop-setup and interrupt-control
//! instructions, RTI, IDLE, `SWCOND`, writes to registers with latency and hooked
//! addresses ([`Core::add_hook`]) are executed by the interpreter's own per-instruction
//! path, called from compiled code (`h_step`): the same function the interpreter uses,
//! with the same bus, so these instructions — including the bus timing of I/O and any
//! wait states the bus charges — behave identically with no cost baked into compiled
//! code. Compiled code then continues only if the instruction went on sequentially and
//! the entry conditions below still hold; otherwise it returns.
//!
//! # When compiled code runs
//!
//! [`Core::jit_dispatch`] enters a region only at an instruction boundary where the
//! interpreter would execute the next instruction with: no register effect pending, no
//! delay slot in progress, no refill cycles owed, no interrupt that could be serviced,
//! `DMPG1 = DMPG2 = 0` (all data accesses internal), `ASTAT` equal to its effective
//! value and the address below 0x8000. Compiled instructions cannot change any of
//! these.
//!
//! Each instruction checks the cycle limit first (the bus can lower it from inside
//! `h_step`) and charges exactly what the interpreter charges: words, interlock stalls
//! (from the same ready times), memory block and fetch conflicts (the cache is
//! consulted through a helper), branch and short-loop refills. Backward transfers
//! leave the polling check to the interpreter unless the loop head is known not to
//! poll.
//!
//! # Chaining
//!
//! An exit that leaves from a state the dispatcher would only look up and enter again
//! (no delay slot, nothing forcing the exit, below the cycle limit, out of the polling
//! check's reach) has an inline cache: a slot holding the target address and the entry
//! the dispatcher used from it last time ([`IcSlot`]). The slot is per exit, so the
//! rest of the key (MSTAT, loop) is static; static targets, returns and computed jumps
//! all go through one. On a hit the region returns [`EXIT_CHAIN`] and the dispatcher
//! calls the cached entry straight away; on a miss the exit names its slot in the
//! context and the dispatcher fills it with the entry it then looks up. All slots are
//! cleared whenever a region is discarded.
//!
//! # Compilation
//!
//! An entry is compiled after [`HOT`] visits. The IR is built on the calling thread
//! (it reads the code and the predecoded instructions); a worker thread compiles it
//! while the interpreter keeps running, and the result is installed at a later
//! dispatch unless the code under it changed meanwhile. [`JitConfig::sync`] compiles
//! on the calling thread instead (deterministic region boundaries, for tests). Either
//! way the state is the same; only the speed differs.
//!
//! # Self-modifying code
//!
//! Every store into the 24-bit blocks (the only ones compiled code runs from) goes
//! through [`Core::jit_invalidate`]: regions are registered per 64-word page of the
//! code (and following word) they were built from and are discarded when such a page
//! is written; a region that discards code stops after the storing instruction.
//! Registering or removing a hook discards the regions covering its address.

mod emit;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::ManuallyDrop;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::isa::{OwnedTargetIsa, TargetFrontendConfig, TargetIsa};
use cranelift_codegen::{Context, ir, settings, settings::Configurable};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use super::fast::{JitRun, Tap};
use super::{Bus, Core, FastExit, effects::EffReg};
use crate::decode::Instr;

/// Addresses that can hold compiled code (the 24-bit internal blocks 0 and 1).
pub(super) const JIT_WORDS: usize = 0x8000;
/// Code invalidation granularity (words, log2).
const PAGE_SHIFT: usize = 6;
const PAGES: usize = JIT_WORDS >> PAGE_SHIFT;
/// Entry visits before a region is compiled.
const HOT: u8 = 3;
/// Higher hotness threshold in real-time lean mode so one-shot boot/calibration code is
/// not compiled into throwaway native regions.
const HOT_LEAN: u8 = 16;
/// Instructions per region.
pub(super) const MAX_NODES: usize = 128;
/// Region cap in real-time lean mode (balanced compile latency vs steady-state throughput).
pub(super) const MAX_NODES_LEAN: usize = 128;
/// Whether a region ends where another one can be entered (less code, more
/// transitions between regions).
const STOP_AT_COVERED: bool = true;
/// Discarded regions after which all code is dropped and memory reclaimed.
const DEAD_LIMIT: usize = 4096;

/// Exit code: stopped before the instruction at `pc` (no completed instruction left
/// unprocessed).
pub(super) const EXIT_STOP: u64 = 0;
/// Exit code: the instruction at the address in the low 32 bits completed and set `pc`;
/// the caller runs the polling-loop check for it.
pub(super) const EXIT_AFTER: u64 = 1 << 32;
/// Inline-cache slots per [`State`] (sites that ran out of slots just leave).
const IC_SLOTS: usize = 1 << 15;
/// [`Ctx::ic`] when no exit asks for its slot to be filled.
pub(super) const NO_IC: u32 = u32::MAX;

/// Translator statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Regions compiled.
    pub compiled: u64,
    /// Calls into compiled code.
    pub calls: u64,
    /// Instructions executed by compiled code.
    pub instructions: u64,
    /// Regions discarded because the code under them changed.
    pub invalidated: u64,
    /// Times all compiled code was dropped.
    pub resets: u64,
    /// Bytes of native code generated.
    pub code_bytes: u64,
    /// Wall time spent compiling, in nanoseconds.
    pub compile_ns: u64,
    /// Instructions translated (an instruction in several regions counts in each).
    pub translated: u64,
    /// Calls made straight from an exit's inline cache (included in `calls`).
    pub chained: u64,
}

/// What a region is specialised on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub pc: u32,
    pub mstat: u16,
    /// Bitmask of non-zero DAG length registers (`L0..L7` primary in bits 0..8,
    /// secondary in bits 8..16); always `0` in exact mode.
    pub l_mask: u16,
    pub loop_end: u32,
    pub loop_begin: u32,
}

impl Key {
    /// Packed `(mstat, l_mask)` tag stored in [`IcSlot::mstat`] and [`GSlot::mstat`].
    #[inline]
    pub(super) const fn tag(self) -> u32 {
        (self.mstat as u32) | ((self.l_mask as u32) << 16)
    }
}

/// Raw pointers compiled code needs besides the core.
#[repr(C)]
pub(super) struct Ctx {
    pub mem: *mut u32,
    pub dm16: *mut u16,
    pub stale: *mut bool,
    pub poll: *const u8,
    /// The run's bus (`Tap<B>`) and the interpreter step for it.
    pub tap: *mut (),
    pub step: StepFn,
    pub bus: BusFn,
    pub hook: StepFn,
    /// The cycle limit, kept current by `step`.
    pub lim: u64,
    /// The innermost loop the region was compiled for.
    pub loop_end: u32,
    pub loop_begin: u32,
    /// Number of direct tail-call chains executed since the last return to `jit_dispatch`.
    pub chained: u64,
    /// Set by an exit whose inline cache missed: its slot, for the dispatcher to fill
    /// with the region it enters next ([`NO_IC`] otherwise).
    pub ic: u32,
    /// Packed `(mstat, l_mask)` tag written by [`Core::step_gone`] for dynamic chains.
    pub tag: u32,
    /// Base address of this core's private [`IcSlot`] array.
    pub ic_base: usize,
    /// Base address of this core's private [`GSlot`] array.
    pub gent_base: usize,
}

/// An exit's inline cache: the entry last used from it (`pc` = `u32::MAX` if none).
/// The region key is the exit's static context with this `pc` (and `mstat`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct IcSlot {
    pub pc: u32,
    pub mstat: u32,
    pub idx: u32,
    pub f: Option<RegionFn>,
}

impl IcSlot {
    const EMPTY: Self = Self {
        pc: u32::MAX,
        mstat: u32::MAX,
        idx: 0,
        f: None,
    };
}

/// The entry the dispatcher last used at an address (mirrors [`State::entry`] for
/// compiled code; `f` is `None` if there is none, or its region was discarded).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GSlot {
    pub f: Option<RegionFn>,
    pub mstat: u32,
    pub loop_end: u32,
    pub loop_begin: u32,
    pub idx: u32,
}

impl GSlot {
    const EMPTY: Self = Self {
        f: None,
        mstat: 0,
        loop_end: 0,
        loop_begin: 0,
        idx: 0,
    };
}

/// Inline-cache slots handed out to the exits of regions being built.
pub(super) struct IcAlloc {
    pub next: u32,
}

impl IcAlloc {
    /// The index of a fresh slot, if any is left.
    pub fn take(&mut self) -> Option<u32> {
        let k = self.next;
        if k as usize >= IC_SLOTS {
            return None;
        }
        self.next += 1;
        Some(k)
    }
}

/// `h_step::<B>`.
pub(super) type StepFn = unsafe extern "C" fn(*mut Core, *mut Ctx, u32, u32) -> u32;
/// `h_bus::<B>`.
pub(super) type BusFn = unsafe extern "C" fn(*mut Core, *mut Ctx, u32, u64) -> u32;

/// Bit of `h_bus`'s result: compiled code must leave after the instruction.
pub(super) const BUS_LEAVE: u32 = 1 << 31;

/// Executes the I/O or system-register access at `pc` in cycle `now` through the
/// interpreter's own code ([`Core::fast_bus_access`]), from compiled code. Returns the
/// stall cycles it cost, with [`BUS_LEAVE`] set if an interrupt can now be taken or a
/// register effect is pending (compiled code then leaves after the instruction).
unsafe extern "C" fn h_bus<B: Bus>(core: *mut Core, ctx: *mut Ctx, pc: u32, now: u64) -> u32 {
    // SAFETY: as for `h_step`.
    let (c, ctx) = unsafe { (&mut *core, &mut *ctx) };
    // SAFETY: as for `h_step`.
    let tap = unsafe { &mut *ctx.tap.cast::<Tap<'_, B>>() };
    let instr = c.instr_at(pc as usize);
    let stall = c.fast_bus_access(tap, instr, pc, now, &mut ctx.lim);
    let leave = !c.eff.is_empty() || (c.irptl != 0 && c.irq_candidate().is_some());
    stall | if leave { BUS_LEAVE } else { 0 }
}

/// Executes the instruction at the current PC through the interpreter (from compiled
/// code, for instructions it doesn't implement). 0: done, and compiled code may go on
/// at `expect_pc` with effective MSTAT `expect_ms` (all dispatch conditions hold and no
/// compiled code was discarded);
/// 1: done, return to the interpreter; 2: the core went idle; 3: a polling loop was
/// skipped (both end the run); [`STEP_GONE`]: done, the PC went elsewhere (or the
/// effective MSTAT changed) and the dispatcher would only look up the region to enter
/// next (see [`Core::step_gone`]).
unsafe extern "C" fn h_step<B: Bus>(
    core: *mut Core,
    ctx: *mut Ctx,
    expect_pc: u32,
    expect_ms: u32,
) -> u32 {
    // SAFETY: called by compiled code with the core it runs on and the context
    // `jit_dispatch` built for this run, whose `tap` is a `Tap<B>`; no other reference
    // to either is live while compiled code runs.
    let (c, ctx) = unsafe { (&mut *core, &mut *ctx) };
    // SAFETY: see above.
    let tap = unsafe { &mut *ctx.tap.cast::<Tap<'_, B>>() };
    let now = c.cycle;
    let before = c.stats.instructions;
    let discarded = c.jit.stats.invalidated;
    let mut step = c.fast_step(tap, now, &mut ctx.lim);
    if step.is_none() && c.stats.instructions == before {
        // Only an interlock stall was taken: the interpreter's loop would come back to
        // the same instruction, which no region can start with, unless the run ends
        // or an interrupt is taken first.
        let now = c.cycle;
        c.eff.tick(now);
        if c.mask_changed() {
            c.report_mask(tap, now, &mut ctx.lim);
        }
        if now < ctx.lim
            && c.eff.is_empty()
            && !(c.irptl != 0
                && c.ds_left == 0
                && now >= c.irq_ok_at
                && c.irq_candidate().is_some())
        {
            step = c.fast_step(tap, now, &mut ctx.lim);
        }
    }
    match step {
        Some(FastExit::Idle) => 2,
        Some(_) => 3,
        None => {
            let ok = c.pc == expect_pc
                && c.ds_left == 0
                && c.bubbles == 0
                && c.eff.is_empty()
                && c.dmpg1 == 0
                && c.dmpg2 == 0
                && c.astat == c.eff.get(EffReg::Astat)
                && (u32::from(c.eff.get(EffReg::Mstat)) | (u32::from(c.jit_l_mask()) << 16))
                    == expect_ms
                && c.loop_end == ctx.loop_end
                && c.loop_sp.checked_sub(1).map_or(0, |k| c.loops[k].begin) == ctx.loop_begin
                && (c.irptl == 0 || c.irq_candidate().is_none())
                // A hook may have rewritten code, this region's included.
                && c.jit.stats.invalidated == discarded;
            if ok {
                0
            } else if c.jit.stats.invalidated == discarded && c.step_gone(ctx) {
                STEP_GONE
            } else {
                1
            }
        }
    }
}

/// [`h_step`]: the instruction went on elsewhere, and compiled code may chain there.
pub(super) const STEP_GONE: u32 = 4;

/// Bits of [`h_hook`]'s result.
pub(super) const HOOK_SKIP: u32 = 1;
pub(super) const HOOK_LEAVE: u32 = 2;
/// [`h_hook`]: the interpreter finished the instruction; the [`h_step`] code (1–3) is
/// in the bits above this shift.
pub(super) const HOOK_DONE_SHIFT: u32 = 8;

/// Runs the hook at `pc` for compiled code, which has counted the instruction and
/// stored its state (the cycle is the instruction's). If compiled code can go on with
/// the instruction (its static context still holds, effective MSTAT `ms`), returns
/// [`HOOK_SKIP`] if the hook skipped it, with [`HOOK_LEAVE`] if compiled code must
/// leave after it (an interrupt can now be taken). Otherwise the interpreter finishes
/// the instruction ([`Core::fast_finish`]) and the result is the [`h_step`] code
/// shifted by [`HOOK_DONE_SHIFT`].
unsafe extern "C" fn h_hook<B: Bus>(core: *mut Core, ctx: *mut Ctx, pc: u32, ms: u32) -> u32 {
    // SAFETY: as for `h_step`.
    let (c, ctx) = unsafe { (&mut *core, &mut *ctx) };
    // SAFETY: as for `h_step`.
    let tap = unsafe { &mut *ctx.tap.cast::<Tap<'_, B>>() };
    let discarded = c.jit.stats.invalidated;
    let instr = c.instr_at(pc as usize);
    // As `fast_step` before the hook (compiled code has counted the instruction).
    let now = c.cycle;
    c.acc_n = 0;
    tap.cycle = now;
    let run = match c.run_hook(pc) {
        super::HookAction::Continue => instr,
        super::HookAction::Skip => Instr::Nop,
        super::HookAction::Jump { pc: target, cycles } => {
            if instr.words() == 2 && !c.jit.lean {
                c.stats.two_cycle_stalls -= 1;
            }
            c.pc = target & 0xFF_FFFF;
            c.cycle = now + cycles.max(1);
            c.irq_ok_at = c.cycle;
            c.fast.watch_head = super::fast::NO_WATCH;
            let status = if c.step_gone(ctx) { STEP_GONE } else { 1 };
            return status << HOOK_DONE_SHIFT;
        }
    };
    let fine = c.ds_left == 0
        && c.bubbles == 0
        && c.eff.is_empty()
        && c.dmpg1 == 0
        && c.dmpg2 == 0
        && c.astat == c.eff.get(EffReg::Astat)
        && (u32::from(c.eff.get(EffReg::Mstat)) | (u32::from(c.jit_l_mask()) << 16)) == ms
        && !c.mask_changed()
        && c.loop_end == ctx.loop_end
        && c.loop_sp.checked_sub(1).map_or(0, |k| c.loops[k].begin) == ctx.loop_begin
        && c.jit.stats.invalidated == discarded;
    if fine {
        let leave = c.irptl != 0 && c.irq_candidate().is_some();
        return (u32::from(matches!(run, Instr::Nop)) * HOOK_SKIP)
            | (u32::from(leave) * HOOK_LEAVE);
    }
    // Compiled hook nodes are never in delay slots. Compiled code has counted the
    // two-word stall too.
    if instr.words() == 2 {
        c.stats.two_cycle_stalls -= 1;
    }
    let done = match c.fast_finish(tap, now, &mut ctx.lim, pc, run, false, instr.words()) {
        Some(FastExit::Idle) => 2,
        Some(_) => 3,
        None => 1,
    };
    done << HOOK_DONE_SHIFT
}

/// RTI for compiled code, executed at cycle `now` (the instruction completes at
/// `next`): pops the PC and status stacks and leaves the service routine. Returns the
/// return address, with bit 32 set if the dispatcher would only look up the region to
/// enter there (the checks of [`Core::step_gone`] at `next` passed; effects due by then
/// have taken effect).
pub(super) unsafe extern "C" fn h_rti(core: *mut Core, ctx: *mut Ctx, now: u64, next: u64) -> u64 {
    // SAFETY: as for `h_step`.
    let (c, ctx) = unsafe { (&mut *core, &mut *ctx) };
    let saved = std::mem::replace(&mut c.cycle, now);
    let t = c.pc_pop() & 0xFF_FFFF;
    if c.jit.lean && c.eff.is_empty() && c.sts_sp > 0 && next >= now + 4 && next < ctx.lim {
        // Fast path: all MSTAT latencies (0, 1, 3) have already matured by `next`
        // (`now + 1 + BRANCH_BUBBLES = now + 5 >= now + 4`), avoiding four `Effects::write`
        // queue operations + `tick_slow` + `apply_one` on every ISR return.
        c.sts_sp -= 1;
        let (a, m) = c.sts[c.sts_sp];
        c.astat = a;
        c.mstat = m;
        c.eff.force(EffReg::Astat, a);
        c.eff.force(EffReg::Mstat, m);
    } else {
        c.sts_pop();
    }
    c.leave_interrupt();
    c.cycle = next;
    c.pc = t;
    let ok = c.step_gone(ctx);
    c.cycle = saved;
    u64::from(t) | u64::from(ok) << 32
}

impl Core {
    /// After an instruction executed by [`h_step`] that didn't go on sequentially in
    /// the same context: makes the checks the dispatcher makes after an exit before
    /// the instruction at the new PC ([`Core::jit_dispatch`], `EXIT_STOP`: the cycle
    /// limit, the effects due, interrupts, the dispatch conditions), and returns
    /// whether all that is left is the lookup of the region to enter (with the same
    /// innermost loop as `ctx`).
    fn step_gone(&mut self, ctx: &mut Ctx) -> bool {
        let now = self.cycle;
        if now >= ctx.lim {
            return false;
        }
        self.eff.tick(now);
        let k = self.jit_key();
        let ok = (self.irptl == 0 || self.irq_candidate().is_none())
            && self.jit_ready()
            && k.loop_end == ctx.loop_end
            && k.loop_begin == ctx.loop_begin;
        if ok {
            ctx.tag = k.tag();
        }
        ok
    }
}

/// Entry address of a compiled region (`CallConv::Tail`:
/// `(*mut Core, *mut Ctx, u64, u32, u64, u32, *mut u16, *mut u32) -> u64`).
/// Stored as a non-zero pointer so `Option<RegionFn>` uses null for `None` and is `Send + Sync`.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub(super) struct RegionFn(std::num::NonZeroUsize);

/// `extern "C"` trampoline that enters a `CallConv::Tail` region from Rust.
type EnterFn = unsafe extern "C" fn(RegionFn, *mut Core, *mut Ctx, u64, u32) -> u64;

/// How regions get compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JitConfig {
    /// Entry visits before a region is compiled.
    pub hot: u8,
    /// Compile on the calling thread (deterministic: the region runs from the visit
    /// that requested it). Otherwise a worker thread compiles and the interpreter runs
    /// meanwhile; the results are identical either way, only the speed differs.
    pub sync: bool,
}

impl Default for JitConfig {
    fn default() -> Self {
        Self {
            hot: HOT,
            sync: false,
        }
    }
}

struct Region {
    /// The keys it is entered with, by entry index (the first is the one it was built
    /// for).
    keys: Vec<Key>,
    f: RegionFn,
    alive: bool,
}

/// Where a key enters compiled code.
#[derive(Clone, Copy)]
struct Entry {
    rid: u32,
    idx: u32,
}

/// Per-address cache of the last entry used there.
#[derive(Clone, Copy)]
struct Cached {
    key: Key,
    f: RegionFn,
    rid: u32,
    idx: u32,
}

/// A region on its way through the compiler.
struct Pending {
    key: Key,
    built: emit::Built,
    /// Versions of the pages it was built from, when it was built.
    vers: Vec<(usize, u32)>,
}

struct SharedJob {
    id: u32,
    hash: u128,
    func: ir::Function,
    reply: Sender<Done>,
}

struct Done {
    id: u32,
    code: Option<(RegionFn, u64)>,
}

// SAFETY: `JITModule` lives inside a process-wide `'static` `Mutex` and is never freed;
// finalized code pointers remain valid for `'static`.
struct SendMod(ManuallyDrop<JITModule>);
unsafe impl Send for SendMod {}

struct SharedModule {
    module: SendMod,
    names: u32,
    cache: HashMap<u128, (RegionFn, u64)>,
}

impl SharedModule {
    fn publish(&mut self, hash: u128, bytes: &[u8], align: u64) -> (RegionFn, u64) {
        if let Some(&hit) = self.cache.get(&hash) {
            return hit;
        }
        self.names += 1;
        let name = format!("r{}", self.names);
        let sig = region_signature(&*self.module.0);
        let fid = self
            .module
            .0
            .declare_function(&name, Linkage::Local, &sig)
            .expect("declare region");
        self.module
            .0
            .define_function_bytes(fid, align, bytes, &[])
            .expect("define region");
        self.module
            .0
            .finalize_definitions()
            .expect("finalize region");
        let code = self.module.0.get_finalized_function(fid);
        let f = RegionFn(
            std::num::NonZeroUsize::new(code as usize).expect("finalized function pointer"),
        );
        let entry = (f, bytes.len() as u64);
        self.cache.insert(hash, entry);
        entry
    }
}

/// Process-wide Cranelift ISA, entry trampoline, executable code cache, and single shared
/// background compiler thread. All polyphonic voices and reboots share compiled machine
/// code while keeping per-core inline-cache tables (`ic`/`gent`) private via `Ctx`.
struct SharedJit {
    isa: OwnedTargetIsa,
    target_cfg: TargetFrontendConfig,
    enter: EnterFn,
    mod_state: Mutex<SharedModule>,
    worker_tx: Mutex<Sender<SharedJob>>,
}

impl SharedJit {
    fn get() -> &'static Self {
        static SHARED: OnceLock<SharedJit> = OnceLock::new();
        SHARED.get_or_init(|| {
            let mut flags = settings::builder();
            flags.set("opt_level", "speed").expect("flag");
            flags.set("use_colocated_libcalls", "false").expect("flag");
            flags.set("is_pic", "false").expect("flag");
            // `CallConv::Tail` regions need frame pointers: Cranelift panics while emitting
            // them without (x86-64 Linux and Windows; they are always on for Apple targets).
            flags.set("preserve_frame_pointers", "true").expect("flag");
            flags
                .set(
                    "enable_verifier",
                    if cfg!(debug_assertions) {
                        "true"
                    } else {
                        "false"
                    },
                )
                .expect("flag");
            let isa = cranelift_native::builder()
                .unwrap_or_else(|e| panic!("host not supported by Cranelift: {e}"))
                .finish(settings::Flags::new(flags))
                .expect("ISA");
            let mut module =
                JITModule::new(JITBuilder::with_isa(isa.clone(), default_libcall_names()));
            let target_cfg = module.target_config();
            let mut ctx = module.make_context();
            let mut fctx = FunctionBuilderContext::new();
            let enter = compile_enter_trampoline(&mut module, &mut ctx, &mut fctx);
            let (tx, jobs) = channel::<SharedJob>();
            let worker_isa = isa.clone();
            std::thread::Builder::new()
                .name("dsp-jit".into())
                .spawn(move || {
                    let mut ctx = Context::new();
                    while let Ok(job) = jobs.recv() {
                        let shared = SharedJit::get();
                        let code = if let Some(hit) = shared.lookup(job.hash) {
                            Some(hit)
                        } else {
                            compile_bytes(&mut ctx, &*worker_isa, job.func)
                                .map(|(bytes, align)| shared.publish(job.hash, &bytes, align))
                        };
                        let _ = job.reply.send(Done { id: job.id, code });
                    }
                })
                .expect("spawn the compiler thread");
            Self {
                isa,
                target_cfg,
                enter,
                mod_state: Mutex::new(SharedModule {
                    module: SendMod(ManuallyDrop::new(module)),
                    names: 0,
                    cache: HashMap::new(),
                }),
                worker_tx: Mutex::new(tx),
            }
        })
    }

    fn lookup(&self, hash: u128) -> Option<(RegionFn, u64)> {
        self.mod_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cache
            .get(&hash)
            .copied()
    }

    fn publish(&self, hash: u128, bytes: &[u8], align: u64) -> (RegionFn, u64) {
        self.mod_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .publish(hash, bytes, align)
    }
}

/// FNV-style hasher for region keys (the default `SipHash` shows up in profiles).
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn write_u16(&mut self, v: u16) {
        self.write_u64(u64::from(v));
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type KeyMap<V> = HashMap<Key, V, BuildHasherDefault<KeyHasher>>;
type KeySet = std::collections::HashSet<Key, BuildHasherDefault<KeyHasher>>;

/// Computes a 128-bit content fingerprint for an emitted region so identical regions
/// across polyphonic voices and reboots share one finalized executable allocation.
fn region_fingerprint(
    core: &Core,
    key: Key,
    lean: bool,
    ic_start: u32,
    ic_end: u32,
    built: &emit::Built,
) -> u128 {
    let mut h1 = 0xcbf2_9ce4_8422_2325_u64;
    let mut h2 = 0x8422_2325_cbf2_9ce4_u64;
    let mut mix = |v: u64| {
        h1 = (h1 ^ v).wrapping_mul(0x0100_0000_01b3);
        h2 = (h2.rotate_left(7) ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_mul(0x517c_c1b7_2722_0a95);
    };
    mix(u64::from(key.pc));
    mix(u64::from(key.tag()));
    mix(u64::from(key.loop_end));
    mix(u64::from(key.loop_begin));
    mix(u64::from(lean));
    mix(u64::from(ic_start));
    mix(u64::from(ic_end));
    mix(built.entries.len() as u64);
    for &(pc, ms, lm) in &built.entries {
        mix(u64::from(pc) | (u64::from(ms) << 32) | (u64::from(lm) << 48));
    }
    mix(built.covered.len() as u64);
    for &a in &built.covered {
        let ai = a as usize;
        let w0 = core.mem.get(ai).copied().unwrap_or(0);
        let w1 = core.mem.get(ai + 1).copied().unwrap_or(0);
        let hk = u64::from(core.has_hook(a));
        mix(u64::from(a) | (u64::from(w0) << 24) | (hk << 56));
        mix(u64::from(w1));
    }
    (u128::from(h1) << 64) | u128::from(h2)
}

/// Compiles `func` to position-independent bytes (regions have no relocations: helper
/// addresses are constants) and their alignment.
fn compile_bytes(
    ctx: &mut Context,
    isa: &dyn TargetIsa,
    func: ir::Function,
) -> Option<(Vec<u8>, u64)> {
    ctx.clear();
    ctx.func = func;
    let code = ctx.compile(isa, &mut ControlPlane::default()).ok()?;
    if !code.buffer.relocs().is_empty() {
        return None;
    }
    let align = u64::from(code.buffer.min_alignment)
        .max(u64::from(isa.function_alignment().minimum))
        .max(isa.symbol_alignment());
    Some((code.code_buffer().to_vec(), align))
}

/// Compiled code and its per-core bookkeeping.
struct State {
    shared: &'static SharedJit,
    /// `extern "C"` trampoline calling into `CallConv::Tail` regions.
    enter: EnterFn,
    /// For synchronous compilation.
    ctx: Context,
    fctx: FunctionBuilderContext,
    /// Reply channel from the shared background compiler (`None` in synchronous mode).
    reply: Option<(Sender<Done>, Receiver<Done>)>,
    regions: Vec<Region>,
    map: KeyMap<Entry>,
    /// Per address: the entry most recently used there.
    entry: Box<[Option<Cached>]>,
    heat: Box<[u8]>,
    /// The instruction at this address can't start a region.
    nojit: Box<[bool]>,
    /// Per page: regions built from it, and a counter bumped on every write.
    pages: Vec<Vec<u32>>,
    page_ver: Box<[u32]>,
    /// Keys being compiled, and the jobs by id.
    queued: KeySet,
    jobs: HashMap<u32, Pending>,
    next_job: u32,
    dead: usize,
    /// The exits' inline caches (private to this core; addressed via `Ctx::ic_base`).
    ic: Box<[IcSlot]>,
    ic_alloc: IcAlloc,
    /// Per address: [`Self::entry`] as compiled code reads it (private to this core).
    gent: Box<[GSlot]>,
}

impl State {
    fn new(sync: bool) -> Self {
        let shared = SharedJit::get();
        Self {
            shared,
            enter: shared.enter,
            ctx: Context::new(),
            fctx: FunctionBuilderContext::new(),
            reply: (!sync).then(channel),
            regions: Vec::new(),
            map: KeyMap::default(),
            entry: vec![None; JIT_WORDS].into_boxed_slice(),
            heat: vec![0; JIT_WORDS].into_boxed_slice(),
            nojit: vec![false; JIT_WORDS].into_boxed_slice(),
            pages: vec![Vec::new(); PAGES],
            page_ver: vec![0; PAGES].into_boxed_slice(),
            queued: KeySet::default(),
            jobs: HashMap::new(),
            next_job: 0,
            dead: 0,
            ic: vec![IcSlot::EMPTY; IC_SLOTS].into_boxed_slice(),
            ic_alloc: IcAlloc { next: 0 },
            gent: vec![GSlot::EMPTY; JIT_WORDS].into_boxed_slice(),
        }
    }

    /// Page `p` was written: discards the regions built from it; returns how many
    /// were alive.
    fn kill_page(&mut self, p: usize) -> usize {
        self.page_ver[p] = self.page_ver[p].wrapping_add(1);
        if self.pages[p].is_empty() {
            return 0;
        }
        let mut n = 0;
        for id in std::mem::take(&mut self.pages[p]) {
            let r = &mut self.regions[id as usize];
            if r.alive {
                r.alive = false;
                for k in &r.keys {
                    if self.map.get(k).is_some_and(|e| e.rid == id) {
                        self.map.remove(k);
                    }
                }
                self.dead += 1;
                n += 1;
            }
        }
        let lo = (p << PAGE_SHIFT).saturating_sub(1);
        let hi = ((p + 1) << PAGE_SHIFT).min(JIT_WORDS);
        for a in lo..hi {
            self.nojit[a] = false;
        }
        if n > 0 {
            // No exit may chain into a discarded region.
            self.ic.fill(IcSlot::EMPTY);
            self.gent.fill(GSlot::EMPTY);
        }
        n
    }

    /// The pages (and their versions) of the words in `covered`.
    fn page_versions(&self, covered: &[u32]) -> Vec<(usize, u32)> {
        let mut pages: Vec<usize> = covered
            .iter()
            .flat_map(|&a| [a as usize >> PAGE_SHIFT, (a as usize + 1) >> PAGE_SHIFT])
            .filter(|&p| p < PAGES)
            .collect();
        pages.sort_unstable();
        pages.dedup();
        pages.into_iter().map(|p| (p, self.page_ver[p])).collect()
    }

    /// Registers a finalized region pointer in this core's tables, unless the code it was
    /// built from changed meanwhile.
    fn install_fn(
        &mut self,
        job: Pending,
        f: RegionFn,
        code_len: u64,
        stats: &mut JitStats,
    ) -> bool {
        self.unqueue(&job);
        if job.vers.iter().any(|&(p, v)| self.page_ver[p] != v) || self.map.contains_key(&job.key) {
            return false;
        }
        stats.compiled += 1;
        stats.code_bytes += code_len;
        stats.translated += job.built.covered.len() as u64;
        let id = u32::try_from(self.regions.len()).expect("region count");
        let keys: Vec<Key> = job
            .built
            .entries
            .iter()
            .map(|&(pc, mstat, l_mask)| Key {
                pc,
                mstat,
                l_mask,
                ..job.key
            })
            .collect();
        for (i, k) in keys.iter().enumerate() {
            let idx = u32::try_from(i).expect("entry count");
            let better = self
                .map
                .get(k)
                .is_none_or(|e| self.regions[e.rid as usize].keys.len() < keys.len());
            if i == 0 || better {
                self.map.insert(*k, Entry { rid: id, idx });
            }
        }
        self.regions.push(Region {
            keys,
            f,
            alive: true,
        });
        for (p, _) in job.vers {
            self.pages[p].push(id);
        }
        true
    }

    /// The keys a queued region will serve.
    fn job_keys(job: &Pending) -> impl Iterator<Item = Key> + '_ {
        job.built.entries.iter().map(|&(pc, mstat, l_mask)| Key {
            pc,
            mstat,
            l_mask,
            ..job.key
        })
    }

    fn unqueue(&mut self, job: &Pending) {
        for k in Self::job_keys(job) {
            self.queued.remove(&k);
        }
    }

    /// Installs what the worker finished.
    fn collect(&mut self, stats: &mut JitStats) {
        if self.jobs.is_empty() {
            return;
        }
        let Some((_, rx)) = &self.reply else {
            return;
        };
        let done: Vec<Done> = rx.try_iter().collect();
        for d in done {
            let Some(job) = self.jobs.remove(&d.id) else {
                continue;
            };
            if let Some((f, code_len)) = d.code {
                self.install_fn(job, f, code_len, stats);
            } else {
                self.unqueue(&job);
                self.nojit[job.key.pc as usize] = true;
            }
        }
    }
}

fn region_signature_cfg(cfg: TargetFrontendConfig) -> ir::Signature {
    let ptr = cfg.pointer_type();
    let mut sig = ir::Signature::new(cranelift_codegen::isa::CallConv::Tail);
    sig.params = vec![
        ir::AbiParam::new(ptr),            // 0: core
        ir::AbiParam::new(ptr),            // 1: ctx
        ir::AbiParam::new(ir::types::I64), // 2: lim
        ir::AbiParam::new(ir::types::I32), // 3: idx
        ir::AbiParam::new(ir::types::I64), // 4: cycle
        ir::AbiParam::new(ir::types::I32), // 5: astat
        ir::AbiParam::new(ptr),            // 6: dm16
        ir::AbiParam::new(ptr),            // 7: mem
    ];
    sig.returns = vec![ir::AbiParam::new(ir::types::I64)];
    sig
}

fn region_signature(m: &dyn Module) -> ir::Signature {
    region_signature_cfg(m.target_config())
}

/// Compiles the tiny `extern "C"` → `CallConv::Tail` entry trampoline once per [`State`].
fn compile_enter_trampoline(
    module: &mut JITModule,
    ctx: &mut Context,
    fctx: &mut FunctionBuilderContext,
) -> EnterFn {
    use cranelift_codegen::ir::{InstBuilder, MemFlagsData};
    use cranelift_frontend::FunctionBuilder;

    let ptr = module.target_config().pointer_type();
    let mut sig = module.make_signature();
    sig.params = vec![
        ir::AbiParam::new(ptr),
        ir::AbiParam::new(ptr),
        ir::AbiParam::new(ptr),
        ir::AbiParam::new(ir::types::I64),
        ir::AbiParam::new(ir::types::I32),
    ];
    sig.returns = vec![ir::AbiParam::new(ir::types::I64)];

    let fid = module
        .declare_function("jit_enter", Linkage::Local, &sig)
        .expect("declare trampoline");
    let target_cfg = module.target_config();
    ctx.clear();
    ctx.func.signature = sig;
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fctx);
        let tail_sig = b.import_signature(region_signature(module));
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let [callee, core, run_ctx, lim, idx] = [
            b.block_params(entry)[0],
            b.block_params(entry)[1],
            b.block_params(entry)[2],
            b.block_params(entry)[3],
            b.block_params(entry)[4],
        ];
        let f = MemFlagsData::trusted();
        let cyc = b.ins().load(
            ir::types::I64,
            f,
            core,
            i32::try_from(std::mem::offset_of!(Core, cycle)).expect("offset"),
        );
        let ast = b.ins().uload16(
            ir::types::I32,
            f,
            core,
            i32::try_from(std::mem::offset_of!(Core, astat)).expect("offset"),
        );
        let dm16 = b.ins().load(
            ptr,
            f,
            run_ctx,
            i32::try_from(std::mem::offset_of!(Ctx, dm16)).expect("offset"),
        );
        let mem = b.ins().load(
            ptr,
            f,
            run_ctx,
            i32::try_from(std::mem::offset_of!(Ctx, mem)).expect("offset"),
        );
        let call = b.ins().call_indirect(
            tail_sig,
            callee,
            &[core, run_ctx, lim, idx, cyc, ast, dm16, mem],
        );
        let r = b.inst_results(call)[0];
        b.ins().return_(&[r]);
        b.finalize(target_cfg);
    }
    module.define_function(fid, ctx).expect("define trampoline");
    module.finalize_definitions().expect("finalize trampoline");
    let code = module.get_finalized_function(fid);
    // SAFETY: compiled with the exact C ABI signature of `EnterFn` for this host.
    unsafe { std::mem::transmute::<*const u8, EnterFn>(code) }
}

/// The translator attached to a core.
pub(super) struct Jit {
    on: bool,
    lean: bool,
    cfg: JitConfig,
    st: Option<Box<State>>,
    stats: JitStats,
}

impl Default for Jit {
    fn default() -> Self {
        Self {
            on: true,
            lean: false,
            cfg: JitConfig::default(),
            st: None,
            stats: JitStats::default(),
        }
    }
}

impl Clone for Jit {
    /// A clone starts without compiled code.
    fn clone(&self) -> Self {
        Self {
            on: self.on,
            lean: self.lean,
            cfg: self.cfg,
            st: None,
            stats: JitStats::default(),
        }
    }
}

impl std::fmt::Debug for Jit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Jit")
            .field("on", &self.on)
            .field("cfg", &self.cfg)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

// SAFETY: the compiled code and the module's memory are owned by this value alone and
// only used through `&mut Core`; nothing in it refers to thread-local state (the
// worker thread only ever sees IR and returns bytes).
unsafe impl Send for Jit {}

impl Core {
    /// Turns native-code translation in [`Core::run_fast`] on (the default) or off.
    /// Results are identical either way; off is for diagnostics and as the oracle of
    /// the translator's tests.
    pub fn set_jit(&mut self, on: bool) {
        self.jit.on = on;
        if !on {
            self.jit.st = None;
        }
    }

    /// Sets how regions get compiled (drops the code compiled so far).
    pub fn set_jit_config(&mut self, cfg: JitConfig) {
        self.jit.cfg = cfg;
        self.jit.st = None;
    }

    /// Enables or disables real-time lean JIT codegen (omits pipeline interlocks,
    /// instruction-cache fetch-conflict stalls, per-instruction limit checks inside
    /// straight-line blocks, and 16-bit DM stale/write tracking; drops compiled code).
    pub fn set_jit_lean(&mut self, lean: bool) {
        if self.jit.lean != lean {
            self.jit.lean = lean;
            if lean && self.jit.cfg.hot == HOT {
                self.jit.cfg.hot = HOT_LEAN;
            } else if !lean && self.jit.cfg.hot == HOT_LEAN {
                self.jit.cfg.hot = HOT;
            }
            self.jit.st = None;
        }
    }

    /// Whether real-time lean JIT codegen is enabled.
    #[must_use]
    pub const fn jit_lean(&self) -> bool {
        self.jit.lean
    }

    /// Whether the fast engine uses native-code translation.
    #[must_use]
    pub const fn jit_enabled(&self) -> bool {
        self.jit.on
    }

    /// Translator statistics.
    #[must_use]
    pub const fn jit_stats(&self) -> JitStats {
        self.jit.stats
    }

    /// Drops all compiled code (internal memory was replaced).
    pub(super) fn jit_reset(&mut self) {
        if self.jit.st.take().is_some() {
            self.jit.stats.resets += 1;
        }
    }

    /// Internal memory word `addr` changed: discards the code built from it. Returns
    /// whether any region was discarded.
    pub(super) fn jit_invalidate(&mut self, addr: usize) -> bool {
        let Some(st) = self.jit.st.as_deref_mut() else {
            return false;
        };
        if addr >= JIT_WORDS {
            return false;
        }
        let n = st.kill_page(addr >> PAGE_SHIFT);
        self.jit.stats.invalidated += n as u64;
        n > 0
    }

    /// Whether compiled code may run from the current state (the dispatch conditions
    /// in the module documentation, interrupts aside).
    fn jit_ready(&self) -> bool {
        // Refill cycles still owed (a short loop set up by a branch at its end) are
        // charged by the next sequential instruction, which the interpreter runs.
        (self.pc as usize) < JIT_WORDS
            && self.ds_left == 0
            && self.bubbles == 0
            && self.eff.is_empty()
            && self.dmpg1 == 0
            && self.dmpg2 == 0
            // One value for both (compiled code keeps the flags once).
            && self.astat == self.eff.get(EffReg::Astat)
    }

    #[inline]
    fn jit_l_mask(&self) -> u16 {
        if !self.jit.lean {
            return 0;
        }
        if self.dag[0].l == [0; 8] && self.dag[1].l == [0; 8] {
            return 0;
        }
        let mut m = 0u16;
        for (bank, dag) in self.dag.iter().enumerate() {
            for (i, &lv) in dag.l.iter().enumerate() {
                if lv != 0 {
                    m |= 1u16 << (bank * 8 + i);
                }
            }
        }
        m
    }

    fn jit_key(&self) -> Key {
        Key {
            pc: self.pc,
            mstat: self.eff.get(EffReg::Mstat),
            l_mask: self.jit_l_mask(),
            loop_end: self.loop_end,
            loop_begin: self
                .loop_sp
                .checked_sub(1)
                .map_or(0, |k| self.loops[k].begin),
        }
    }

    /// Runs compiled code from the current state if possible, going on from region to
    /// region for as long as the interpreter's loop would only dispatch again (see
    /// [`JitRun`]).
    pub(super) fn jit_dispatch<B: Bus>(&mut self, tap: &mut Tap<'_, B>, lim: &mut u64) -> JitRun {
        if !self.jit.on || !self.jit_ready() || (self.irptl != 0 && self.irq_candidate().is_some())
        {
            return JitRun::No;
        }
        let mut key = self.jit_key();
        let Some((mut f, mut idx)) = self.jit_lookup(key) else {
            return JitRun::No;
        };
        let st_ref = self.jit.st.as_deref().expect("state");
        let enter = st_ref.enter;
        let mut ctx = Ctx {
            mem: self.mem.as_mut_ptr(),
            dm16: self.dm16.as_mut_ptr(),
            stale: self.stale.as_mut_ptr(),
            poll: self.fast.poll.as_ptr(),
            tap: std::ptr::from_mut(tap).cast(),
            step: h_step::<B>,
            bus: h_bus::<B>,
            hook: h_hook::<B>,
            lim: *lim,
            loop_end: key.loop_end,
            loop_begin: key.loop_begin,
            chained: 0,
            ic: NO_IC,
            tag: 0,
            ic_base: st_ref.ic.as_ptr() as usize,
            gent_base: st_ref.gent.as_ptr() as usize,
        };
        let before = self.stats.instructions;
        let run = loop {
            ctx.loop_end = key.loop_end;
            ctx.loop_begin = key.loop_begin;
            self.jit.stats.calls += 1;
            // SAFETY: `f` was compiled for this core layout; it accesses the core only
            // through the pointer and the helpers, and `ctx` points into buffers the
            // core owns that are neither moved nor resized while it runs.
            let r = unsafe { enter(f, std::ptr::from_mut(self), &raw mut ctx, ctx.lim, idx) };
            let ch = std::mem::replace(&mut ctx.chained, 0);
            if ch != 0 {
                self.jit.stats.chained += ch;
                self.jit.stats.calls += ch;
            }
            let site = std::mem::replace(&mut ctx.ic, NO_IC);
            match r >> 32 {
                0 => {}
                1 => {
                    if self.poll_after(r as u32, ctx.lim) {
                        break JitRun::Exit(FastExit::Polling);
                    }
                }
                2 => break JitRun::Exit(FastExit::Idle),
                _ => break JitRun::Exit(FastExit::Polling),
            }
            // What the interpreter's loop does next, up to its dispatch.
            let now = self.cycle;
            if now >= ctx.lim {
                break JitRun::Done;
            }
            self.eff.tick(now);
            if self.irptl != 0
                && self.ds_left == 0
                && now >= self.irq_ok_at
                && self.irq_candidate().is_some()
            {
                break JitRun::Done;
            }
            if !self.jit_ready() || (self.irptl != 0 && self.irq_candidate().is_some()) {
                break JitRun::Interpret;
            }
            key = self.jit_key();
            match self.jit_lookup(key) {
                Some((g, i)) => {
                    (f, idx) = (g, i);
                    if site != NO_IC
                        && let Some(st) = self.jit.st.as_deref_mut()
                    {
                        st.ic[site as usize] = IcSlot {
                            pc: key.pc,
                            mstat: key.tag(),
                            idx: i,
                            f: Some(g),
                        };
                    }
                }
                None => break JitRun::Interpret,
            }
        };
        *lim = ctx.lim;
        self.jit.stats.instructions += self.stats.instructions - before;
        run
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn jit_lookup(&mut self, key: Key) -> Option<(RegionFn, u32)> {
        let pc = key.pc as usize;
        if let Some(st) = self.jit.st.as_deref_mut() {
            if st.nojit[pc] {
                return None;
            }
            if let Some(c) = st.entry[pc]
                && c.key == key
                && st.regions[c.rid as usize].alive
            {
                return Some((c.f, c.idx));
            }
            if st.jobs.is_empty()
                && let Some(e) = st.map.get(&key).copied()
            {
                let f = st.regions[e.rid as usize].f;
                st.entry[pc] = Some(Cached {
                    key,
                    f,
                    rid: e.rid,
                    idx: e.idx,
                });
                st.gent[pc] = GSlot {
                    f: Some(f),
                    mstat: key.tag(),
                    loop_end: key.loop_end,
                    loop_begin: key.loop_begin,
                    idx: e.idx,
                };
                return Some((f, e.idx));
            }
        }
        self.jit_lookup_slow(key)
    }

    #[cold]
    fn jit_lookup_slow(&mut self, key: Key) -> Option<(RegionFn, u32)> {
        let pc = key.pc as usize;
        let mut st = match self.jit.st.take() {
            Some(st) if st.dead < DEAD_LIMIT => st,
            Some(_) => {
                self.jit.stats.resets += 1;
                Box::new(State::new(self.jit.cfg.sync))
            }
            None => Box::new(State::new(self.jit.cfg.sync)),
        };
        st.collect(&mut self.jit.stats);
        let found = (|| {
            if let Some(e) = st.map.get(&key).copied() {
                let f = st.regions[e.rid as usize].f;
                st.entry[pc] = Some(Cached {
                    key,
                    f,
                    rid: e.rid,
                    idx: e.idx,
                });
                st.gent[pc] = GSlot {
                    f: Some(f),
                    mstat: key.tag(),
                    loop_end: key.loop_end,
                    loop_begin: key.loop_begin,
                    idx: e.idx,
                };
                return Some((f, e.idx));
            }
            if st.nojit[pc] || st.queued.contains(&key) {
                return None;
            }
            st.heat[pc] = st.heat[pc].saturating_add(1);
            if st.heat[pc] < self.jit.cfg.hot {
                return None;
            }
            st.heat[pc] = 0;
            let t0 = Instant::now();
            self.request(&mut st, key);
            self.jit.stats.compile_ns += u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
            let e = st.map.get(&key).copied()?;
            Some((st.regions[e.rid as usize].f, e.idx))
        })();
        self.jit.st = Some(st);
        found
    }

    /// Builds the region for `key` and compiles it (or reuses it from the process-wide
    /// shared cache).
    fn request(&mut self, st: &mut State, key: Key) {
        let lean = self.jit.lean;
        let cfg = st.shared.target_cfg;
        let mut func = ir::Function::with_name_signature(
            ir::UserFuncName::default(),
            region_signature_cfg(cfg),
        );
        let (map, queued) = (&st.map, &st.queued);
        let elsewhere = |k: Key| STOP_AT_COVERED && (map.contains_key(&k) || queued.contains(&k));
        let ic_start = st.ic_alloc.next;
        let Some(built) = emit::build(
            self,
            &mut func,
            &mut st.fctx,
            key,
            cfg,
            &elsewhere,
            &mut st.ic_alloc,
            lean,
        ) else {
            st.nojit[key.pc as usize] = true;
            return;
        };
        let ic_end = st.ic_alloc.next;
        let hash = region_fingerprint(self, key, lean, ic_start, ic_end, &built);
        let job = Pending {
            key,
            vers: st.page_versions(&built.covered),
            built,
        };
        if let Some((f, code_len)) = st.shared.lookup(hash) {
            st.install_fn(job, f, code_len, &mut self.jit.stats);
            return;
        }
        if let Some((reply_tx, _)) = &st.reply {
            let id = st.next_job;
            st.next_job = st.next_job.wrapping_add(1);
            let sent = st
                .shared
                .worker_tx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .send(SharedJob {
                    id,
                    hash,
                    func,
                    reply: reply_tx.clone(),
                })
                .is_ok();
            if sent {
                for k in State::job_keys(&job) {
                    st.queued.insert(k);
                }
                st.jobs.insert(id, job);
            } else {
                // The compiler thread is gone (it panicked): stop translating.
                self.jit.on = false;
            }
            return;
        }
        let Some((bytes, align)) = compile_bytes(&mut st.ctx, &*st.shared.isa, func) else {
            st.nojit[key.pc as usize] = true;
            return;
        };
        let (f, code_len) = st.shared.publish(hash, &bytes, align);
        st.install_fn(job, f, code_len, &mut self.jit.stats);
    }
}
