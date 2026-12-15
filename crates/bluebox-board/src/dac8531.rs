//! The DAC8531 serial interface (TI SBAS192): a 24-bit frame framed by `SYNC`.
//!
//! `SYNC` falling starts a frame. `DIN` is sampled on every falling `SCLK` edge, MSB
//! first: 6 don't-care bits, the power-down bits PD1 PD0, then D15–D0. The 24th falling
//! edge loads the DAC register and the power-down mode. `SYNC` rising earlier aborts the
//! frame and nothing changes. Clocks while `SYNC` is high are ignored.

/// Output state selected by PD1:PD0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerMode {
    /// Normal operation.
    #[default]
    Normal,
    /// Output 1 kΩ to ground.
    PullDown1k,
    /// Output 100 kΩ to ground.
    PullDown100k,
    /// Output high impedance.
    HighZ,
}

impl PowerMode {
    /// From PD1:PD0.
    #[must_use]
    pub const fn from_bits(pd: u8) -> Self {
        match pd & 3 {
            0 => Self::Normal,
            1 => Self::PullDown1k,
            2 => Self::PullDown100k,
            _ => Self::HighZ,
        }
    }
}

/// A completed frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DacFrame {
    /// The 16-bit code.
    pub code: u16,
    /// Power mode.
    pub mode: PowerMode,
    /// The raw 24-bit frame.
    pub raw: u32,
}

/// The DAC8531's shift register and frame logic.
///
/// # Examples
///
/// ```
/// use bluebox_board::dac8531::{Dac8531, PowerMode};
///
/// let mut dac = Dac8531::default();
/// dac.set_sync(false);
/// let mut last = None;
/// for i in (0..24).rev() {
///     let bit = (0x00_8000u32 >> i) & 1 != 0;
///     dac.set_sclk(true, bit);
///     last = dac.set_sclk(false, bit);
/// }
/// let f = last.expect("24th falling edge loads the DAC");
/// assert_eq!((f.code, f.mode), (0x8000, PowerMode::Normal));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dac8531 {
    sync: bool,
    sclk: bool,
    shift: u32,
    count: u8,
    /// DAC register (power-on reset: 0).
    pub code: u16,
    /// Power mode.
    pub mode: PowerMode,
    /// Frames loaded.
    pub frames: u64,
    /// Frames aborted by `SYNC` rising early.
    pub aborted: u64,
}

impl Default for Dac8531 {
    fn default() -> Self {
        Self {
            sync: true,
            sclk: false,
            shift: 0,
            count: 0,
            code: 0,
            mode: PowerMode::Normal,
            frames: 0,
            aborted: 0,
        }
    }
}

impl Dac8531 {
    /// Whether `SYNC` is currently high (clocks are ignored).
    #[must_use]
    pub const fn sync_high(&self) -> bool {
        self.sync
    }

    /// `SYNC` pin level.
    pub fn set_sync(&mut self, level: bool) {
        if level == self.sync {
            return;
        }
        self.sync = level;
        if level {
            if self.count > 0 && self.count < 24 {
                self.aborted += 1;
            }
        } else {
            self.shift = 0;
            self.count = 0;
        }
    }

    /// `SCLK` pin level with `DIN` at that instant. Returns the frame loaded by the 24th
    /// falling edge.
    pub fn set_sclk(&mut self, level: bool, din: bool) -> Option<DacFrame> {
        let fell = self.sclk && !level;
        self.sclk = level;
        if !fell || self.sync || self.count >= 24 {
            return None;
        }
        self.shift = (self.shift << 1) | u32::from(din);
        self.count += 1;
        if self.count < 24 {
            return None;
        }
        let raw = self.shift & 0xFF_FFFF;
        self.code = (raw & 0xFFFF) as u16;
        self.mode = PowerMode::from_bits((raw >> 16) as u8);
        self.frames += 1;
        Some(DacFrame {
            code: self.code,
            mode: self.mode,
            raw,
        })
    }

    /// Shifts one full SPI byte (MSB-first, eight falling SCLK edges) when `SYNC` is low
    /// and the rest level of `SCLK` is `sclk_rest`. Returns the frame if the 24th bit
    /// completed during this byte (exact match to eight falling [`Self::set_sclk`] calls).
    pub fn shift_byte(&mut self, byte: u8, sclk_rest: bool) -> Option<DacFrame> {
        self.sclk = sclk_rest;
        if self.sync || self.count >= 24 {
            return None;
        }
        let need = 24 - self.count;
        if need > 8 {
            self.shift = (self.shift << 8) | u32::from(byte);
            self.count += 8;
            return None;
        }
        let take = u32::from(need);
        let bits = u32::from(byte >> (8 - need));
        self.shift = (self.shift << take) | bits;
        self.count = 24;
        let raw = self.shift & 0xFF_FFFF;
        self.code = (raw & 0xFFFF) as u16;
        self.mode = PowerMode::from_bits((raw >> 16) as u8);
        self.frames += 1;
        Some(DacFrame {
            code: self.code,
            mode: self.mode,
            raw,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_byte_matches_bit_by_bit_set_sclk() {
        for sclk_rest in [false, true] {
            let mut a = Dac8531::default();
            let mut b = Dac8531::default();
            a.set_sync(false);
            b.set_sync(false);
            let _ = a.set_sclk(sclk_rest, false);
            let _ = b.set_sclk(sclk_rest, false);
            for byte in [0x02u8, 0xA5, 0x3C, 0xFF] {
                let mut bit_frame = None;
                for i in 0..8 {
                    let din = byte >> (7 - i) & 1 != 0;
                    if let Some(f) = a.set_sclk(!sclk_rest, din) {
                        bit_frame = Some(f);
                    }
                    if let Some(f) = a.set_sclk(sclk_rest, din) {
                        bit_frame = Some(f);
                    }
                }
                let fast_frame = b.shift_byte(byte, sclk_rest);
                assert_eq!(fast_frame, bit_frame);
                assert_eq!(a, b);
            }
        }
    }
}
