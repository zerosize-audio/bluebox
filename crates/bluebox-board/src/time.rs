//! The board timebase: one integer tick for every clock on the board.
//!
//! The tick is 1/7.68 GHz (about 130.2 ps). 7.68 GHz is the least common multiple of the
//! board's nominal clocks, so every nominal period is a whole number of ticks:
//!
//! | Clock | Frequency | Ticks per period |
//! |---|---|---|
//! | DSP CLKIN crystal | 10 MHz | 768 |
//! | DSP core (CLKIN × 16) | 160 MHz | 48 |
//! | PIC Fosc (10 MHz × 4 PLL) | 40 MHz | 192 |
//! | Codec MCLK oscillator | 12.288 MHz | 625 |
//! | MIDI bit (31 250 baud) | — | 245 760 |
//!
//! A `u64` of ticks lasts 76 years. Crystal drift turns a period into a fraction of a
//! tick; [`ClockDomain`] keeps it as an exact rational, so cycle `n` of any clock falls
//! on the tick `floor(n · period)` and no rounding error accumulates.

use std::fmt;
use std::ops::{Add, AddAssign, Sub};

/// Ticks per second.
pub const TICK_HZ: u64 = 7_680_000_000;

/// A point in time (or a duration) in board ticks of 1/[`TICK_HZ`] s.
///
/// # Examples
///
/// ```
/// use bluebox_board::Time;
///
/// let t = Time::from_us(1.0);
/// assert_eq!(t.ticks(), 7_680);
/// assert!((t.as_ns() - 1_000.0).abs() < 1e-9);
/// assert_eq!(Time::from_ns(2.5).ticks(), 19); // rounded to the nearest tick
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Time(pub u64);

impl Time {
    /// Power-on.
    pub const ZERO: Self = Self(0);
    /// Never.
    pub const MAX: Self = Self(u64::MAX);

    /// Raw ticks.
    #[must_use]
    pub const fn ticks(self) -> u64 {
        self.0
    }

    /// The nearest tick to `ns` nanoseconds (negative values clamp to zero).
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn from_ns(ns: f64) -> Self {
        Self((ns * (TICK_HZ as f64) * 1e-9).round().max(0.0) as u64)
    }

    /// The nearest tick to `us` microseconds.
    #[must_use]
    pub fn from_us(us: f64) -> Self {
        Self::from_ns(us * 1e3)
    }

    /// The nearest tick to `ms` milliseconds.
    #[must_use]
    pub fn from_ms(ms: f64) -> Self {
        Self::from_ns(ms * 1e6)
    }

    /// The nearest tick to `s` seconds.
    #[must_use]
    pub fn from_secs(s: f64) -> Self {
        Self::from_ns(s * 1e9)
    }

    /// Seconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn as_secs(self) -> f64 {
        self.0 as f64 / TICK_HZ as f64
    }

    /// Milliseconds.
    #[must_use]
    pub fn as_ms(self) -> f64 {
        self.as_secs() * 1e3
    }

    /// Microseconds.
    #[must_use]
    pub fn as_us(self) -> f64 {
        self.as_secs() * 1e6
    }

    /// Nanoseconds.
    #[must_use]
    pub fn as_ns(self) -> f64 {
        self.as_secs() * 1e9
    }

    /// `self − rhs`, or zero if `rhs` is later.
    #[must_use]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl Add for Time {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }
}

impl AddAssign for Time {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Time {
    type Output = Self;
    /// Saturating difference.
    fn sub(self, rhs: Self) -> Self {
        self.saturating_sub(rhs)
    }
}

impl fmt::Display for Time {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.as_secs();
        if s >= 1.0 {
            write!(f, "{s:.6} s")
        } else if s >= 1e-3 {
            write!(f, "{:.3} ms", s * 1e3)
        } else {
            write!(f, "{:.3} µs", s * 1e6)
        }
    }
}

/// `floor(a·b / d)`, in 64-bit arithmetic when every term fits (the usual case: a
/// 128-bit division is many times slower).
#[allow(clippy::cast_possible_truncation)]
const fn mul_div_floor(a: u128, b: u128, d: u128) -> u128 {
    let p = a * b;
    if p <= u64::MAX as u128 && d <= u64::MAX as u128 {
        ((p as u64) / (d as u64)) as u128
    } else {
        p / d
    }
}

/// `ceil(a·b / d)`, as [`mul_div_floor`].
#[allow(clippy::cast_possible_truncation)]
const fn mul_div_ceil(a: u128, b: u128, d: u128) -> u128 {
    let p = a * b;
    if p <= u64::MAX as u128 && d <= u64::MAX as u128 {
        (p as u64).div_ceil(d as u64) as u128
    } else {
        p.div_ceil(d)
    }
}

const fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// A clock with an exact rational period of `num / den` ticks.
///
/// Cycle `n` starts at tick `floor(n · num / den)` after the domain's origin.
///
/// # Examples
///
/// ```
/// use bluebox_board::time::ClockDomain;
///
/// let mclk = ClockDomain::from_hz(12_288_000, 0.0);
/// assert_eq!(mclk.time_of(1).ticks(), 625);
/// // 20 ppm fast: 12 288 000 cycles take 1 s / (1 + 20e-6).
/// let fast = ClockDomain::from_hz(12_288_000, 20.0);
/// let t = fast.time_of(12_288_000).as_secs();
/// assert!((t - 1.0 / 1.000_02).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClockDomain {
    num: u128,
    den: u128,
    period: f64,
    inv_period: f64,
}

impl Eq for ClockDomain {}

impl ClockDomain {
    /// A clock of `hz` (nominal) running `ppm` parts per million fast (negative = slow).
    /// The offset is resolved to 1 part per billion.
    ///
    /// # Panics
    /// If `hz` is zero or `ppm` is −10⁶ or below.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_hz(hz: u64, ppm: f64) -> Self {
        assert!(hz > 0, "clock frequency must be non-zero");
        let ppb = (ppm * 1e3).round() as i64;
        let scale = 1_000_000_000i128 + i128::from(ppb);
        assert!(scale > 0, "drift of {ppm} ppm stops the clock");
        // period = TICK_HZ / (hz · (1 + ppb·1e-9)) = TICK_HZ·1e9 / (hz·(1e9 + ppb))
        Self::ratio(
            u128::from(TICK_HZ) * 1_000_000_000,
            u128::from(hz) * scale.unsigned_abs(),
        )
    }

    /// A clock with a period of `num / den` ticks.
    ///
    /// # Panics
    /// If either term is zero.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn ratio(num: u128, den: u128) -> Self {
        assert!(num > 0 && den > 0, "period must be positive");
        let g = gcd(num, den);
        let num = num / g;
        let den = den / g;
        Self {
            num,
            den,
            period: num as f64 / den as f64,
            inv_period: den as f64 / num as f64,
        }
    }

    /// This clock divided by `k` (period × k).
    #[must_use]
    pub const fn divided(self, k: u64) -> Self {
        Self::ratio(self.num * k as u128, self.den)
    }

    /// This clock multiplied by `m / d` (period × d / m).
    #[must_use]
    pub const fn scaled(self, m: u64, d: u64) -> Self {
        Self::ratio(self.num * d as u128, self.den * m as u128)
    }

    /// Period in (fractional) ticks.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn period_ticks(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Frequency in Hz.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn hz(self) -> f64 {
        TICK_HZ as f64 / self.period_ticks()
    }

    /// Start of cycle `n`, relative to the origin.
    #[allow(clippy::inline_always, clippy::cast_possible_truncation)]
    #[inline(always)]
    #[must_use]
    pub const fn time_of(self, n: u64) -> Time {
        if self.den == 1 {
            return Time(n.wrapping_mul(self.num as u64));
        }
        if self.den == 2 {
            let p = (n as u128) * (self.num as u64 as u128);
            return Time((p >> 1) as u64);
        }
        self.time_of_slow(n)
    }

    #[cold]
    #[inline(never)]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    const fn time_of_slow(self, n: u64) -> Time {
        if n < (1u64 << 52) && self.num < (1u128 << 64) && self.den < (1u128 << 64) {
            let num = self.num as u64 as u128;
            let den = self.den as u64 as u128;
            let est = ((n as f64) * self.period) as u64;
            let rhs = (n as u128) * num;
            let mut t = est;
            while (t as u128) * den > rhs {
                t -= 1;
            }
            while ((t as u128) + 1) * den <= rhs {
                t += 1;
            }
            return Time(t);
        }
        Time(mul_div_floor(n as u128, self.num, self.den) as u64)
    }

    /// The first cycle starting strictly after `t` (relative to the origin).
    #[allow(clippy::inline_always, clippy::cast_possible_truncation)]
    #[inline(always)]
    #[must_use]
    pub const fn first_cycle_after(self, t: Time) -> u64 {
        if self.den == 1 {
            return match self.num {
                48 => t.0 / 48 + 1,
                192 => t.0 / 192 + 1,
                n if n <= u64::MAX as u128 => t.0 / (n as u64) + 1,
                _ => self.first_cycle_after_slow(t),
            };
        }
        if self.den == 2 && t.0 < u64::MAX / 2 {
            let num2 = (t.0 + 1) * 2;
            return match self.num {
                625 => num2.div_ceil(625),
                n if n <= u64::MAX as u128 => num2.div_ceil(n as u64),
                _ => self.first_cycle_after_slow(t),
            };
        }
        self.first_cycle_after_slow(t)
    }

    #[cold]
    #[inline(never)]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    const fn first_cycle_after_slow(self, t: Time) -> u64 {
        if t.0 < (1u64 << 52) && self.num < (1u128 << 64) && self.den < (1u128 << 64) {
            let num = self.num as u64 as u128;
            let den = self.den as u64 as u128;
            let rhs = (t.0 as u128 + 1) * den;
            let mut n = (((t.0 + 1) as f64) * self.inv_period) as u64;
            while (n as u128) * num < rhs {
                n += 1;
            }
            while n > 0 && ((n - 1) as u128) * num >= rhs {
                n -= 1;
            }
            return n;
        }
        // floor(n·num/den) ≥ t+1  ⟺  n ≥ ceil((t+1)·den / num)
        mul_div_ceil(t.0 as u128 + 1, self.den, self.num) as u64
    }

    /// The first cycle starting at or after `t`.
    #[allow(clippy::inline_always, clippy::cast_possible_truncation)]
    #[inline(always)]
    #[must_use]
    pub const fn first_cycle_at_or_after(self, t: Time) -> u64 {
        if self.den == 1 {
            return match self.num {
                48 => t.0.div_ceil(48),
                192 => t.0.div_ceil(192),
                n if n <= u64::MAX as u128 => t.0.div_ceil(n as u64),
                _ => self.first_cycle_at_or_after_slow(t),
            };
        }
        if self.den == 2 && t.0 <= u64::MAX / 2 {
            let num2 = t.0 * 2;
            return match self.num {
                625 => num2.div_ceil(625),
                n if n <= u64::MAX as u128 => num2.div_ceil(n as u64),
                _ => self.first_cycle_at_or_after_slow(t),
            };
        }
        self.first_cycle_at_or_after_slow(t)
    }

    #[cold]
    #[inline(never)]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    const fn first_cycle_at_or_after_slow(self, t: Time) -> u64 {
        if t.0 < (1u64 << 52) && self.num < (1u128 << 64) && self.den < (1u128 << 64) {
            let num = self.num as u64 as u128;
            let den = self.den as u64 as u128;
            let rhs = (t.0 as u128) * den;
            let mut n = ((t.0 as f64) * self.inv_period) as u64;
            while (n as u128) * num < rhs {
                n += 1;
            }
            while n > 0 && ((n - 1) as u128) * num >= rhs {
                n -= 1;
            }
            return n;
        }
        mul_div_ceil(t.0 as u128, self.den, self.num) as u64
    }

    /// An incremental cycle counter starting at cycle 0 at `origin`.
    ///
    /// # Panics
    /// If the period's terms do not fit the fast `u64` stepping (never for the board's
    /// clocks).
    #[must_use]
    pub fn ticker(self, origin: Time) -> Ticker {
        let den = u64::try_from(self.den).expect("invariant: period denominator fits u64");
        let q = u64::try_from(self.num / self.den).expect("invariant: period fits u64");
        let r = u64::try_from(self.num % self.den).expect("invariant: remainder < den");
        Ticker {
            origin,
            n: 0,
            t: origin,
            q,
            r,
            den,
            rem: 0,
        }
    }
}

/// Steps through the cycles of a [`ClockDomain`] with integer (Bresenham) arithmetic,
/// equal to [`ClockDomain::time_of`] at every step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticker {
    origin: Time,
    n: u64,
    t: Time,
    q: u64,
    r: u64,
    den: u64,
    rem: u64,
}

impl Ticker {
    /// Start of the current cycle.
    #[must_use]
    pub const fn now(&self) -> Time {
        self.t
    }

    /// Cycles elapsed since the origin.
    #[must_use]
    pub const fn cycle(&self) -> u64 {
        self.n
    }

    /// The origin.
    #[must_use]
    pub const fn origin(&self) -> Time {
        self.origin
    }

    /// Moves `k` cycles ahead and returns the start of the cycle reached (the same as
    /// `k` calls of [`Self::advance`]).
    #[allow(clippy::cast_possible_truncation)]
    pub const fn advance_by(&mut self, k: u64) -> Time {
        self.n += k;
        let rem = self.rem as u128 + k as u128 * self.r as u128;
        self.t.0 += k * self.q + (rem / self.den as u128) as u64;
        self.rem = (rem % self.den as u128) as u64;
        self.t
    }

    /// Moves to the next cycle and returns its start.
    #[inline]
    pub const fn advance(&mut self) -> Time {
        self.n += 1;
        self.t.0 += self.q;
        self.rem += self.r;
        if self.rem >= self.den {
            self.rem -= self.den;
            self.t.0 += 1;
        }
        self.t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nominal_periods_are_whole_ticks() {
        for (hz, ticks) in [
            (10_000_000, 768),
            (160_000_000, 48),
            (40_000_000, 192),
            (12_288_000, 625),
        ] {
            let d = ClockDomain::from_hz(hz, 0.0);
            assert_eq!(d.time_of(1).ticks(), ticks, "{hz} Hz");
            assert_eq!(d.time_of(1_000_000).ticks(), ticks * 1_000_000);
        }
    }

    #[test]
    fn ticker_matches_closed_form() {
        let d = ClockDomain::from_hz(12_288_000, -37.5)
            .divided(1)
            .scaled(2, 1);
        let mut tk = d.ticker(Time(1000));
        for n in 1..100_000u64 {
            assert_eq!(tk.advance(), Time(1000) + d.time_of(n));
        }
    }

    #[test]
    fn ticker_advance_by_matches_steps() {
        let d = ClockDomain::from_hz(160_000_000, 23.7);
        let mut a = d.ticker(Time(77));
        let mut b = a;
        for k in [0u64, 1, 2, 5, 1000, 3, 123_457] {
            for _ in 0..k {
                a.advance();
            }
            assert_eq!(b.advance_by(k), a.now());
            assert_eq!(b, a);
        }
    }

    #[test]
    fn first_cycle_after_is_exact() {
        let d = ClockDomain::from_hz(12_288_000, 13.0);
        for t in [0u64, 1, 624, 625, 626, 1_000_000, 7_680_000_000] {
            let n = d.first_cycle_after(Time(t));
            assert!(d.time_of(n) > Time(t));
            assert!(n == 0 || d.time_of(n - 1) <= Time(t));
            let m = d.first_cycle_at_or_after(Time(t));
            assert!(d.time_of(m) >= Time(t));
            assert!(m == 0 || d.time_of(m - 1) < Time(t));
        }
    }
}
