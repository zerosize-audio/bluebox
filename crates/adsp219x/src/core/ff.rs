//! Fast-forward of loops that repeat the core state exactly.
//!
//! A loop polling a memory flag that an interrupt service routine sets spends most of a
//! quiet stretch going round with nothing changing but the cycle counter. When two consecutive passes through a
//! loop head find the whole core state the same (time fields taken relative to the
//! current cycle, no internal memory changed), every further pass is the same until
//! something outside the core acts, which [`Bus::run_limit`] bounds: the passes up to
//! that limit are applied at once (cycle counter, statistics and pending time fields
//! moved on), with the same result as stepping them.

use super::cache::SETS;
use super::regs::{DagRegs, DataRegs};
use super::{Bus, Core, LOOP_STACK_DEPTH, LoopEntry, PC_STACK_DEPTH, STATUS_STACK_DEPTH, Stats};

/// Loop-head visits skipped after a pass that did not repeat.
const COOLDOWN: u32 = 64;
/// Longest pass considered (cycles).
const MAX_PERIOD: u64 = 256;

/// Everything that determines the core's future, with times relative to `cycle`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Snap {
    pc: u32,
    d: [DataRegs; 2],
    dag: [DagRegs; 2],
    sys: [u16; 17],
    eff: [u16; 7],
    pc_stack: [u32; PC_STACK_DEPTH],
    loops: [LoopEntry; LOOP_STACK_DEPTH],
    sts: [(u16, u16); STATUS_STACK_DEPTH],
    sps: [usize; 3],
    flags: [bool; 3],
    pipe: [u64; 5],
    ds_target: Option<u32>,
    loop_end: u32,
    ready: [u64; 21],
    tags: [[u32; 2]; SETS],
    lru: [u8; SETS],
    writes: u64,
}

/// A recorded pass start.
#[derive(Debug, Clone)]
struct Mark {
    snap: Snap,
    cycle: u64,
    stats: Stats,
    hits: u64,
    misses: u64,
}

/// Loop detection state.
#[derive(Debug, Clone, Default)]
pub(super) struct Ff {
    last_pc: u32,
    cooldown: u32,
    mark: Option<Mark>,
    /// Passes skipped so far (statistics).
    pub skipped: u64,
}

const fn rel(t: u64, now: u64) -> u64 {
    t.saturating_sub(now)
}

const fn shift(t: &mut u64, now: u64, by: u64) {
    if *t > now && *t != u64::MAX {
        *t += by;
    }
}

impl Core {
    fn snap(&self) -> Option<Snap> {
        if self.ext_fetch.is_some() || !self.eff.is_empty() {
            return None;
        }
        let now = self.cycle;
        let mut ready = [0; 21];
        for (r, &t) in ready.iter_mut().zip(
            self.ready_i
                .iter()
                .chain(&self.ready_m)
                .chain(&self.ready_pg),
        ) {
            *r = rel(t, now);
        }
        ready[20] = rel(self.ready_max, now);
        let (tags, lru) = self.cache.state();
        Some(Snap {
            pc: self.pc,
            d: self.d,
            dag: self.dag,
            sys: [
                self.px,
                self.dmpg1,
                self.dmpg2,
                self.iopg,
                self.ijpg,
                self.astat,
                self.mstat,
                self.ccode,
                self.cntr,
                self.icntl,
                self.imask,
                self.irptl,
                self.cactl,
                self.stacka,
                self.stackp,
                self.lpstacka,
                self.lpstackp,
            ],
            eff: self.eff.current(),
            pc_stack: self.pc_stack,
            loops: self.loops,
            sts: self.sts,
            sps: [self.pc_sp, self.loop_sp, self.sts_sp],
            flags: [self.stk_overflow, self.pcstklvl, self.idle],
            pipe: [
                u64::from(self.stall),
                u64::from(self.bubbles),
                rel(self.irq_ok_at, now),
                u64::from(self.ds_left),
                u64::from(self.in_service),
            ],
            ds_target: self.ds_target,
            loop_end: self.loop_end,
            ready,
            tags: *tags,
            lru: *lru,
            writes: self.mem_writes,
        })
    }

    /// Called before each cycle of [`Core::run_until`]: notes loop heads and skips
    /// repeating passes that end before `limit` and the bus's limit.
    pub(super) fn fast_forward<B: Bus>(&mut self, bus: &mut B, limit: u64) {
        let pc = self.pc;
        let head = pc < self.ff.last_pc;
        self.ff.last_pc = pc;
        if !head {
            return;
        }
        if self.ff.cooldown > 0 {
            self.ff.cooldown -= 1;
            return;
        }
        let Some(snap) = self.snap() else {
            self.ff.mark = None;
            return;
        };
        let now = self.cycle;
        let mark = Mark {
            snap,
            cycle: now,
            stats: self.stats,
            hits: self.cache.hits,
            misses: self.cache.misses,
        };
        let Some(prev) = self.ff.mark.replace(mark) else {
            return;
        };
        let cur = self.ff.mark.as_ref().expect("just set");
        let period = now - prev.cycle;
        if prev.snap != cur.snap || period == 0 || period > MAX_PERIOD {
            if prev.snap.pc == pc {
                self.ff.cooldown = COOLDOWN;
                self.ff.mark = None;
            }
            return;
        }
        // Whole passes that end at least one pass before the limit.
        let limit = bus.run_limit().min(limit);
        let k = limit.saturating_sub(now) / period;
        if k < 2 {
            return;
        }
        let k = k - 1;
        let by = k * period;
        let d = |a: u64, b: u64| (a - b) * k;
        let (s, p) = (cur.stats, prev.stats);
        self.stats.instructions += d(s.instructions, p.instructions);
        self.stats.bubbles += d(s.bubbles, p.bubbles);
        self.stats.interlock_stalls += d(s.interlock_stalls, p.interlock_stalls);
        self.stats.wait_stalls += d(s.wait_stalls, p.wait_stalls);
        self.stats.conflict_stalls += d(s.conflict_stalls, p.conflict_stalls);
        self.stats.two_cycle_stalls += d(s.two_cycle_stalls, p.two_cycle_stalls);
        self.stats.idle += d(s.idle, p.idle);
        self.stats.interrupts += d(s.interrupts, p.interrupts);
        self.cache.hits += d(cur.hits, prev.hits);
        self.cache.misses += d(cur.misses, prev.misses);
        for t in self
            .ready_i
            .iter_mut()
            .chain(&mut self.ready_m)
            .chain(&mut self.ready_pg)
            .chain([&mut self.ready_max, &mut self.irq_ok_at])
        {
            shift(t, now, by);
        }
        self.eff.shift(now, by);
        self.cycle += by;
        bus.skip_quiet(by);
        self.ff.skipped += k;
        // The next pass starts a fresh comparison.
        self.ff.mark = None;
    }
}
