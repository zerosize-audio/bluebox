//! Serial data formats at bit level (data sheet Figures 4–9).
//!
//! # Frame layouts
//!
//! All edges come from the internal 512·fs clock (256·fs at 96 kHz), one
//! "tick" per [`crate::ClockMode::edges_per_tick`] MCLK half periods. A frame is 512
//! ticks (256 at 96 kHz) starting at phase 0.
//!
//! **ADC port (master: ABCLK, ALRCLK, ASDATA1, ASDATA2).** Except in Packed AUX mode,
//! BCLK falls at the start of each bit (data and LRCLK change) and rises half a bit
//! later (the receiver samples):
//!
//! | mode | BCLK | bits/frame | LRCLK | first data bit | slots |
//! |---|---|---|---|---|---|
//! | I²S | 64·fs | 64 | low = left | bit 1 / 33 | ASDATA1 = ADC1 L/R, ASDATA2 = ADC2 L/R |
//! | LJ | 64·fs | 64 | high = left | bit 0 / 32 | as I²S |
//! | RJ | 64·fs | 64 | high = left | bit 32 − W / 64 − W | as I²S |
//! | DSP | 64·fs | 64 | 1-bit pulse at bit 0 and 32 | bit 1 / 33 | as I²S (left first) |
//! | Packed 128 | 128·fs | 128 | high = bits 0–63 | bit 0 | 4 × 32: 1L 2L 1R 2R |
//! | Packed 256 | 256·fs | 256 | low = bits 0–127 | bit 1 | 8 × 32: 1L 2L – – 1R 2R – – |
//! | Packed AUX | 256·fs | 256 | 1-bit pulse in bit 255 | bit 0 | 8 × 32: 1L 2L A1L A2L 1R 2R A1R A2R |
//!
//! Packed AUX (TDM) is the DSP-port mode (Figure 9): BCLK *rises* at the start of
//! each bit, the codec drives ASDATA1 and the frame sync on the rising edge and samples
//! DSDATA1 on the falling edge; the frame sync is high for the BCLK before the first
//! MSB. DSDATA1 carries 8 × 32-bit slots `1L 2L 3L AUXDAC-L 1R 2R 3R AUXDAC-R`. Words
//! are MSB first, W (16/20/24) bits, zero-filled to the slot.
//!
//! **DAC port in the other modes (slave: DBCLK, DLRCLK, DSDATA1–3 in).** Data is
//! sampled on rising DBCLK with the formats above; Packed 128 has 6 × 20-bit slots
//! (`1L 2L 3L` from bit 0, `1R 2R 3R` from bit 64, LRCLK high = left) and Packed 256
//! has 6 × 32-bit slots (`1L 2L 3L` from bit 1, `1R 2R 3R` from bit 129, LRCLK
//! low = left), both on DSDATA1 (Figures 7 and 8).

use crate::regs::{SerialMode, WordWidth};

/// MSB-first bit `i` of a left-aligned 24-bit word truncated to `w` bits.
#[must_use]
pub const fn word_bit(word: u32, i: u32, w: u32) -> bool {
    i < w && i < 24 && (word >> (23 - i)) & 1 != 0
}

/// Sign-extends a 24-bit word.
#[must_use]
pub const fn sext24(w: u32) -> i32 {
    ((w << 8) as i32) >> 8
}

/// A 24-bit word from `n` bits received MSB first (left-aligned, low bits zero).
const fn left_align(acc: u32, n: u32) -> u32 {
    (acc << (24 - n)) & 0x00FF_FFFF
}

/// Frame geometry of the ADC port: (ticks per frame, bits per frame).
///
// ASSUMPTION(Table 17, Figures 6 and 9): Packed 256 and Packed AUX need 256 BCLKs per
// frame, which do not fit a 96 kHz frame of the 512·fs_48 internal clock; in those
// modes the 96 kHz bit is ignored by the serial port.
#[must_use]
pub const fn adc_frame(mode: SerialMode, rate96: bool) -> (u32, u32) {
    let bits = match mode {
        SerialMode::Packed128 => 128,
        SerialMode::Packed256 | SerialMode::PackedAux => 256,
        _ => 64,
    };
    let ticks = if rate96 && bits < 256 { 256 } else { 512 };
    (ticks, bits)
}

/// Levels the ADC port drives for bit `b` of a frame in a non-AUX mode:
/// `(ALRCLK, ASDATA1, ASDATA2)`. `words` is `[1L, 1R, 2L, 2R]`.
#[must_use]
pub fn adc_std_bit(mode: SerialMode, b: u32, words: &[u32; 4], w: WordWidth) -> (bool, bool, bool) {
    let w = w.bits();
    match mode {
        SerialMode::Packed128 => {
            let slot = (b / 32) as usize;
            let word = [words[0], words[2], words[1], words[3]][slot.min(3)];
            (b < 64, word_bit(word, b % 32, w), false)
        }
        SerialMode::Packed256 => {
            let d = b.checked_sub(1).is_some_and(|q| {
                let word = match q / 32 {
                    0 => Some(words[0]),
                    1 => Some(words[2]),
                    4 => Some(words[1]),
                    5 => Some(words[3]),
                    _ => None,
                };
                word.is_some_and(|x| word_bit(x, q % 32, w))
            });
            (b >= 128, d, false)
        }
        SerialMode::PackedAux => (b == 255, false, false),
        _ => {
            let right = b >= 32;
            let k = b % 32;
            let (lr, i) = match mode {
                SerialMode::LeftJustified => (!right, Some(k)),
                SerialMode::RightJustified => (!right, k.checked_sub(32 - w)),
                SerialMode::Dsp => (k == 0, k.checked_sub(1)),
                _ => (right, k.checked_sub(1)),
            };
            let (w1, w2) = if right {
                (words[1], words[3])
            } else {
                (words[0], words[2])
            };
            let d1 = i.is_some_and(|i| word_bit(w1, i, w));
            let d2 = i.is_some_and(|i| word_bit(w2, i, w));
            (lr, d1, d2)
        }
    }
}

/// TDM slot contents on ASDATA1 in Packed AUX mode for slot `s`: ADC words
/// `[1L, 1R, 2L, 2R]` and auxiliary ADC words `[A1L, A1R, A2L, A2R]`.
#[must_use]
pub const fn aux_adc_slot(s: u32, adc: &[u32; 4], aux: &[u32; 4]) -> u32 {
    match s {
        0 => adc[0],
        1 => adc[2],
        2 => aux[0],
        3 => aux[2],
        4 => adc[1],
        5 => adc[3],
        6 => aux[1],
        _ => aux[3],
    }
}

/// Decoder for the DAC port as a slave of external DBCLK/DLRCLK (all modes except
/// Packed AUX). Fed every MCLK edge; acts on rising DBCLK.
#[derive(Debug, Clone, Default)]
pub(crate) struct SlaveDecoder {
    prev_bclk: bool,
    prev_lr: Option<bool>,
    count: u32,
    acc: [u32; 3],
    shift: [u32; 3],
    words: [u32; 6],
    /// DSP mode: frame-sync pulses seen since reset (odd = left).
    pulses: u32,
}

impl SlaveDecoder {
    /// Stores a received word at channel index `idx`.
    fn commit(&mut self, idx: usize, value: u32) {
        self.words[idx] = value;
    }

    fn frame(&self) -> [i32; 6] {
        self.words.map(sext24)
    }

    /// One MCLK edge with the given input levels. Returns a complete DAC frame
    /// `[1L, 1R, 2L, 2R, 3L, 3R]` when one has just been received.
    pub(crate) fn clock(
        &mut self,
        mode: SerialMode,
        width: WordWidth,
        bclk: bool,
        lr: bool,
        d: [bool; 3],
    ) -> Option<[i32; 6]> {
        let rise = bclk && !self.prev_bclk;
        self.prev_bclk = bclk;
        if !rise {
            return None;
        }
        let w = width.bits();
        let prev = self.prev_lr.replace(lr);
        let done = match mode {
            SerialMode::I2s | SerialMode::LeftJustified | SerialMode::RightJustified => {
                self.stereo(mode, w, prev, lr, d)
            }
            SerialMode::Dsp => self.dsp(w, prev, lr, d),
            SerialMode::Packed128 | SerialMode::Packed256 => self.packed(mode, w, prev, lr, d[0]),
            SerialMode::PackedAux => None,
        };
        self.count = self.count.saturating_add(1);
        done
    }

    /// Shifts in bit `i` of the three lines' words for channel `ch` (0 = left); returns
    /// the frame when the right word completes it.
    fn shift_in(&mut self, d: [bool; 3], i: u32, w: u32, ch: usize) -> Option<[i32; 6]> {
        for (a, b) in self.acc.iter_mut().zip(d) {
            *a = (*a << 1) | u32::from(b);
        }
        if i + 1 < w {
            return None;
        }
        for line in 0..3 {
            self.commit(2 * line + ch, left_align(self.acc[line], w));
        }
        (ch == 1).then(|| self.frame())
    }

    /// I²S, left- and right-justified.
    fn stereo(
        &mut self,
        mode: SerialMode,
        w: u32,
        prev: Option<bool>,
        lr: bool,
        d: [bool; 3],
    ) -> Option<[i32; 6]> {
        let left_level = mode != SerialMode::I2s;
        let mut done = None;
        if prev != Some(lr) {
            if mode == SerialMode::RightJustified
                && let Some(p) = prev
            {
                let ch = usize::from(p != left_level);
                for (line, s) in self.shift.into_iter().enumerate() {
                    self.commit(2 * line + ch, left_align(s, w));
                }
                if ch == 1 {
                    done = Some(self.frame());
                }
            }
            self.count = 0;
            self.acc = [0; 3];
        }
        let ch = usize::from(lr != left_level);
        if mode == SerialMode::RightJustified {
            let mask = (1u32 << w) - 1;
            for (s, b) in self.shift.iter_mut().zip(d) {
                *s = ((*s << 1) | u32::from(b)) & mask;
            }
            return done;
        }
        let i = if mode == SerialMode::I2s {
            self.count.checked_sub(1)
        } else {
            Some(self.count)
        };
        i.filter(|&i| i < w)
            .and_then(|i| self.shift_in(d, i, w, ch))
    }

    /// DSP mode.
    ///
    // ASSUMPTION(Figure 4 note 1 "DSP mode does not identify channel"): the pulses
    // alternate left/right starting with left after reset.
    fn dsp(&mut self, w: u32, prev: Option<bool>, lr: bool, d: [bool; 3]) -> Option<[i32; 6]> {
        if lr && prev != Some(true) {
            self.count = 0;
            self.acc = [0; 3];
            self.pulses = self.pulses.wrapping_add(1);
        }
        if self.pulses == 0 {
            return None;
        }
        let ch = usize::from(self.pulses.is_multiple_of(2));
        self.count
            .checked_sub(1)
            .filter(|&i| i < w)
            .and_then(|i| self.shift_in(d, i, w, ch))
    }

    /// Packed 128 (20-bit slots, LJ timing) and Packed 256 (32-bit slots, I²S timing),
    /// both on DSDATA1.
    fn packed(
        &mut self,
        mode: SerialMode,
        w: u32,
        prev: Option<bool>,
        lr: bool,
        d: bool,
    ) -> Option<[i32; 6]> {
        let p128 = mode == SerialMode::Packed128;
        if prev != Some(lr) {
            self.count = 0;
            self.acc[0] = 0;
        }
        let right = if p128 { !lr } else { lr };
        let (slot_bits, pos) = if p128 {
            (20, Some(self.count))
        } else {
            (32, self.count.checked_sub(1))
        };
        let ws = w.min(slot_bits);
        let q = pos?;
        let (slot, k) = (q / slot_bits, q % slot_bits);
        if slot >= 3 || k >= ws {
            return None;
        }
        if k == 0 {
            self.acc[0] = 0;
        }
        self.acc[0] = (self.acc[0] << 1) | u32::from(d);
        if k + 1 < ws {
            return None;
        }
        self.commit(
            2 * slot as usize + usize::from(right),
            left_align(self.acc[0], ws),
        );
        (right && slot == 2).then(|| self.frame())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_bits_msb_first() {
        let w = 0x00AB_CDEF;
        let bits: u32 = (0..24).fold(0, |a, i| (a << 1) | u32::from(word_bit(w, i, 24)));
        assert_eq!(bits, w);
        assert!(!word_bit(w, 16, 16), "truncated to 16 bits");
        assert_eq!(sext24(0x00FF_FFFF), -1);
        assert_eq!(sext24(0x0080_0000), -8_388_608);
    }

    #[test]
    fn packed256_slot_map() {
        let words = [0x0080_0000, 0, 0x0080_0000, 0];
        // Slot 0 MSB at bit 1, slot 1 (ADC2L) MSB at bit 33.
        assert!(adc_std_bit(SerialMode::Packed256, 1, &words, WordWidth::W24).1);
        assert!(adc_std_bit(SerialMode::Packed256, 33, &words, WordWidth::W24).1);
        assert!(!adc_std_bit(SerialMode::Packed256, 0, &words, WordWidth::W24).1);
        assert!(!adc_std_bit(SerialMode::Packed256, 65, &words, WordWidth::W24).1);
    }
}
