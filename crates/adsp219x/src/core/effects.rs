//! Non-interlocked effect latencies (ISR Table 6-2 p6-9, HWR Table A-3 p A-6).
//!
//! A register load is readable on the very next cycle ("a loaded value is always
//! available to a read access on the next instruction cycle", ISR p6-10), but for
//! ASTAT, MSTAT, CCODE, CNTR (`IF NOT CE` only), ICNTL, IMASK and CACTL the *effect* of
//! the new value — on conditions, modes, interrupt masking, the cache — may lag by up
//! to five cycles. [`Effects`] keeps the currently-effective value of each such
//! register plus a small queue of not-yet-effective writes keyed by core cycle.

/// Registers whose effect can lag behind their contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffReg {
    Mstat,
    Astat,
    Ccode,
    Cntr,
    Icntl,
    Imask,
    Cactl,
}

const REGS: usize = 7;
const CAP: usize = 16;

#[derive(Debug, Clone, Copy, Default)]
struct Pending {
    at: u64,
    reg: u8,
    mask: u16,
    value: u16,
}

/// Effective values and pending writes.
#[derive(Debug, Clone)]
pub struct Effects {
    now: [u16; REGS],
    q: [Pending; CAP],
    len: usize,
    next: u64,
}

impl Effects {
    /// Byte offset of the effective value of `r` inside [`Effects`] (compiled code
    /// reads and writes it directly while no write is pending).
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub const fn now_offset(r: EffReg) -> usize {
        std::mem::offset_of!(Self, now) + 2 * r as usize
    }

    pub const fn new() -> Self {
        Self {
            now: [0; REGS],
            q: [Pending {
                at: 0,
                reg: 0,
                mask: 0,
                value: 0,
            }; CAP],
            len: 0,
            next: u64::MAX,
        }
    }

    /// The value currently in effect.
    #[inline]
    pub const fn get(&self, r: EffReg) -> u16 {
        self.now[r as usize]
    }

    /// Sets a register's effect immediately and drops any write still pending for it.
    pub fn force(&mut self, r: EffReg, value: u16) {
        if self.len != 0 {
            self.cancel(r);
        }
        self.now[r as usize] = value;
    }

    /// Records a write of `value` (bits in `mask`) by the instruction executing at
    /// `cycle`. With `latency` n, the instructions in the next n cycles still see the old
    /// value; the one at `cycle + 1 + n` sees the new value (ISR p6-10: "an n latency
    /// indicates that the effect of the new value is available up to n cycles after the
    /// load instruction executes").
    pub fn write(&mut self, r: EffReg, cycle: u64, latency: u32, mask: u16, value: u16) {
        let at = cycle + 1 + u64::from(latency);
        if self.len != 0 {
            // The newest write wins: strip these bits from older writes that would land later.
            for p in &mut self.q[..self.len] {
                if p.reg == r as u8 && p.at >= at {
                    p.mask &= !mask;
                }
            }
        }
        if latency == 0 {
            let v = &mut self.now[r as usize];
            *v = (*v & !mask) | (value & mask);
            return;
        }
        if self.len == CAP {
            self.apply_one(u64::MAX);
        }
        self.q[self.len] = Pending {
            at,
            reg: r as u8,
            mask,
            value,
        };
        self.len += 1;
        if at < self.next {
            self.next = at;
        }
    }

    /// Whether no write is pending.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The current register values.
    pub const fn current(&self) -> [u16; REGS] {
        self.now
    }

    /// Moves every pending time after `now` on by `by` cycles.
    pub fn shift(&mut self, now: u64, by: u64) {
        for p in &mut self.q[..self.len] {
            if p.at > now {
                p.at += by;
            }
        }
        if self.next > now && self.next != u64::MAX {
            self.next += by;
        }
    }

    /// Applies every write that becomes effective at `cycle`.
    #[inline]
    pub fn tick(&mut self, cycle: u64) {
        if cycle >= self.next {
            if self.len == 1 {
                let p = self.q[0];
                let v = &mut self.now[usize::from(p.reg)];
                *v = (*v & !p.mask) | (p.value & p.mask);
                self.len = 0;
                self.next = u64::MAX;
                return;
            }
            self.tick_slow(cycle);
        }
    }

    #[cold]
    fn tick_slow(&mut self, cycle: u64) {
        while self.apply_one(cycle) {}
        self.next = self.q[..self.len]
            .iter()
            .map(|p| p.at)
            .min()
            .unwrap_or(u64::MAX);
    }

    /// Applies the earliest pending write due by `cycle`; `false` if there is none.
    /// Writes are applied in `at` order; writes due on the same cycle never overlap
    /// (see [`Self::write`]).
    fn apply_one(&mut self, cycle: u64) -> bool {
        let Some((k, p)) = self.q[..self.len]
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, p)| p.at <= cycle)
            .min_by_key(|(_, p)| p.at)
        else {
            return false;
        };
        let v = &mut self.now[usize::from(p.reg)];
        *v = (*v & !p.mask) | (p.value & p.mask);
        self.len -= 1;
        self.q[k] = self.q[self.len];
        true
    }

    /// Drops every pending write to `r`.
    pub fn cancel(&mut self, r: EffReg) {
        let mut k = 0;
        while k < self.len {
            if self.q[k].reg == r as u8 {
                self.len -= 1;
                self.q[k] = self.q[self.len];
            } else {
                k += 1;
            }
        }
        self.next = self.q[..self.len]
            .iter()
            .map(|p| p.at)
            .min()
            .unwrap_or(u64::MAX);
    }

    /// Applies every pending write now (debugger register writes, reset).
    pub fn settle(&mut self) {
        while self.apply_one(u64::MAX) {}
        self.next = u64::MAX;
    }

    /// Whether any write is still pending.
    pub const fn is_settled(&self) -> bool {
        self.len == 0
    }
}
