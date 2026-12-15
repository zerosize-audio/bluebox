//! Timestamped nets between the chips.
//!
//! A [`Net`] carries a level and the changes already decided for its future (a driver's
//! output plus a propagation delay). Its reader moves forward in time only, so changes
//! are applied as the reader passes them.

use std::collections::VecDeque;

use crate::time::Time;

/// A net with one reader that only moves forward in time.
///
/// # Examples
///
/// ```
/// use bluebox_board::net::Net;
/// use bluebox_board::Time;
///
/// let mut n = Net::new(false);
/// n.drive(Time(10), true);
/// n.drive(Time(20), false);
/// assert!(!n.at(Time(9)));
/// assert!(n.at(Time(10)));
/// assert!(!n.at(Time(25)));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Net<T = bool> {
    level: T,
    /// Level the net will have once every pending change has passed.
    last: T,
    pending: VecDeque<(Time, T)>,
}

impl<T: Copy + PartialEq> Net<T> {
    /// A net resting at `level`.
    #[must_use]
    pub const fn new(level: T) -> Self {
        Self {
            level,
            last: level,
            pending: VecDeque::new(),
        }
    }

    /// Schedules the net to take `level` at `t`. Changes that do not change the final
    /// level are dropped. A change scheduled earlier than an already pending one (a
    /// faster path overtaking a slower one) is inserted in time order.
    pub fn drive(&mut self, t: Time, level: T) {
        if level == self.last {
            return;
        }
        self.last = level;
        match self.pending.back() {
            Some(&(tb, _)) if tb > t => {
                let i = self.pending.partition_point(|&(tp, _)| tp <= t);
                self.pending.insert(i, (t, level));
                if let Some(&(_, l)) = self.pending.back() {
                    self.last = l;
                }
            }
            _ => self.pending.push_back((t, level)),
        }
    }

    /// Level at `t`; changes up to `t` are consumed.
    #[inline]
    pub fn at(&mut self, t: Time) -> T {
        while let Some(&(tc, l)) = self.pending.front() {
            if tc > t {
                break;
            }
            self.level = l;
            self.pending.pop_front();
        }
        self.level
    }

    /// Pops and applies the next pending change at or before `t`, if any.
    #[inline]
    pub fn pop_change_before(&mut self, t: Time) -> Option<(Time, T)> {
        let &(tc, l) = self.pending.front()?;
        if tc > t {
            return None;
        }
        self.pending.pop_front();
        self.level = l;
        Some((tc, l))
    }

    /// The level as last consumed.
    #[must_use]
    pub const fn current(&self) -> T {
        self.level
    }

    /// The level after every pending change.
    #[must_use]
    pub const fn last(&self) -> T {
        self.last
    }

    /// The pending changes, oldest first.
    pub fn pending(&self) -> impl Iterator<Item = (Time, T)> + '_ {
        self.pending.iter().copied()
    }

    /// Number of pending changes.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Time of the next pending change.
    #[must_use]
    pub fn next_change(&self) -> Option<Time> {
        self.pending.front().map(|&(t, _)| t)
    }

    /// Time of the first pending change after `t`.
    #[must_use]
    pub fn next_change_after(&self, t: Time) -> Option<Time> {
        self.pending.iter().map(|&(tc, _)| tc).find(|&tc| tc > t)
    }

    /// Level at `t` without consuming anything (for `t` at or after the consumed time).
    #[must_use]
    pub fn peek(&self, t: Time) -> T {
        self.pending
            .iter()
            .take_while(|&&(tc, _)| tc <= t)
            .last()
            .map_or(self.level, |&(_, l)| l)
    }
}
