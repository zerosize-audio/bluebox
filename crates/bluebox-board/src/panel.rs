//! The front panel: LED driver, LED latch, switch matrix and encoders.
//!
//! Outputs:
//!
//! * an MM5450 serial LED driver (clock and data on the PIC's SCK/SDO, data enable from
//!   decoder output 3) drives the three-digit common-anode 7-segment display with two
//!   decimal points, the eight row LEDs and the Main, Sequence and Start/Stop LEDs;
//! * a 74AHC273 latch on PORTB, clocked by decoder output 2, drives the eight column
//!   LEDs (active low);
//! * RA0 drives the second Main LED and RE2 the Clip LED (both active low).
//!
//! Inputs: a 4 × 3 switch matrix (rows on RD0–RD3 with pull-ups, columns driven low on
//! RD4–RD6), Shift on RE0 (pull-up, active low), and eight quadrature encoders read
//! through two 74AHC244 buffers onto PORTB (decoder outputs 0 and 1).

use std::collections::VecDeque;
use std::fmt;

use crate::time::Time;

/// MM5450 serial protocol: a start bit (1) and 35 data bits shifted on rising clock
/// edges while data enable is low; the 36th clock loads the outputs and clears the
/// shift register. Data bit `n` (1-based) drives output `n`.
///
/// ASSUMPTION: the data sheet does not say what clocks do while data enable is high;
/// they are ignored and the bit count is kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mm5450 {
    clk: bool,
    started: bool,
    count: u8,
    shift: u64,
    /// Output latch: bit `n` = output `n` sinking (LED on), `n` = 1..=35.
    pub outputs: u64,
    /// Frames loaded.
    pub frames: u64,
}

impl Mm5450 {
    /// Clock pin level with the data pin and data enable (active low) at that instant.
    /// Returns `true` when the outputs were loaded.
    pub fn clock(&mut self, level: bool, data: bool, enable_n: bool) -> bool {
        let rose = level && !self.clk;
        self.clk = level;
        if !rose || enable_n {
            return false;
        }
        if !self.started {
            if data {
                self.started = true;
                self.count = 0;
                self.shift = 0;
            }
            return false;
        }
        self.count += 1;
        if data {
            self.shift |= 1 << self.count;
        }
        if self.count == 35 {
            self.outputs = self.shift;
            self.started = false;
            self.frames += 1;
            return true;
        }
        false
    }

    /// Current clock pin level.
    #[must_use]
    pub const fn clk(&self) -> bool {
        self.clk
    }

    /// Shifts a full SPI byte (MSB first) when data enable is low and every rising edge
    /// samples bits 7..0 of `mosi` (`clk == idle_sck`, and either `CKE = 1` or
    /// `idle_sck = true`). Returns the 0-based bit index (`0..8`) at which a 35-bit frame
    /// completed, if any.
    #[inline]
    pub fn shift_byte(&mut self, mosi: u8, idle_sck: bool) -> Option<u8> {
        self.clk = idle_sck;
        let mut loaded = None;
        for k in 0..8u8 {
            let data = (mosi >> (7 - k)) & 1 != 0;
            if self.started {
                self.count += 1;
                if data {
                    self.shift |= 1 << self.count;
                }
                if self.count == 35 {
                    self.outputs = self.shift;
                    self.started = false;
                    self.frames += 1;
                    loaded = Some(k);
                }
            } else if data {
                self.started = true;
                self.count = 0;
                self.shift = 0;
            }
        }
        loaded
    }

    /// Whether a frame is partly shifted in.
    #[must_use]
    pub const fn in_frame(&self) -> bool {
        self.started
    }
}

/// One 7-segment digit: bit 0 = segment A … bit 6 = G.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Digit {
    /// Lit segments.
    pub segments: u8,
    /// Decimal point lit.
    pub dp: bool,
}

impl Digit {
    /// The character the segments most likely show (`'?'` if unknown, `' '` if dark).
    #[must_use]
    pub fn to_char(self) -> char {
        const FONT: &[(u8, char)] = &[
            (0x00, ' '),
            (0x3F, '0'),
            (0x06, '1'),
            (0x5B, '2'),
            (0x4F, '3'),
            (0x66, '4'),
            (0x6D, '5'),
            (0x7D, '6'),
            (0x07, '7'),
            (0x7F, '8'),
            (0x6F, '9'),
            (0x77, 'A'),
            (0x7C, 'b'),
            (0x39, 'C'),
            (0x58, 'c'),
            (0x5E, 'd'),
            (0x79, 'E'),
            (0x71, 'F'),
            (0x3D, 'G'),
            (0x76, 'H'),
            (0x74, 'h'),
            (0x30, 'I'),
            (0x1E, 'J'),
            (0x38, 'L'),
            (0x54, 'n'),
            (0x5C, 'o'),
            (0x73, 'P'),
            (0x67, 'q'),
            (0x50, 'r'),
            (0x78, 't'),
            (0x3E, 'U'),
            (0x1C, 'u'),
            (0x6E, 'y'),
            (0x40, '-'),
            (0x08, '_'),
            (0x63, '°'),
        ];
        FONT.iter()
            .find(|&&(s, _)| s == self.segments & 0x7F)
            .map_or('?', |&(_, c)| c)
    }
}

/// A snapshot of every panel light.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Panel {
    /// The three display digits, left to right.
    pub digits: [Digit; 3],
    /// Row LEDs 1–8.
    pub row_leds: [bool; 8],
    /// Column LEDs 1–8.
    pub col_leds: [bool; 8],
    /// Main LED (driver).
    pub main: bool,
    /// Second Main LED (RA0).
    pub main2: bool,
    /// Sequence LED.
    pub seq: bool,
    /// Start/Stop LED.
    pub start_stop: bool,
    /// Clip LED (RE2).
    pub clip: bool,
    /// Raw MM5450 outputs (bit n = output n).
    pub driver_outputs: u64,
    /// Raw 74AHC273 outputs.
    pub latch: u8,
}

/// Bits of an output word: digit segments G, F, E, D, C, B, A on consecutive outputs.
const fn digit_from(outputs: u64, first: u32) -> u8 {
    let mut seg = 0u8;
    let mut i = 0;
    while i < 7 {
        // outputs first..first+6 = G, F, E, D, C, B, A → segment bits 6..0
        if outputs >> (first + i) & 1 != 0 {
            seg |= 1 << (6 - i);
        }
        i += 1;
    }
    seg
}

impl Panel {
    /// Decodes the driver outputs, the latch (active-low LEDs) and the two port LEDs.
    #[must_use]
    pub fn from_hw(driver: u64, latch: u8, main2_pin: bool, clip_pin: bool) -> Self {
        let bit = |n: u32| driver >> n & 1 != 0;
        let digits = [
            Digit {
                segments: digit_from(driver, 1),
                dp: bit(16),
            },
            Digit {
                segments: digit_from(driver, 9),
                dp: bit(8),
            },
            Digit {
                segments: digit_from(driver, 17),
                dp: false,
            },
        ];
        // Outputs 24..31 drive row LEDs 8..1.
        let mut row_leds = [false; 8];
        for (led, n) in row_leds.iter_mut().zip((24..32).rev()) {
            *led = bit(n);
        }
        let col_leds = std::array::from_fn(|i| latch >> i & 1 == 0);
        Self {
            digits,
            row_leds,
            col_leds,
            main: bit(32),
            main2: !main2_pin,
            seq: bit(33),
            start_stop: bit(34),
            clip: !clip_pin,
            driver_outputs: driver,
            latch,
        }
    }

    /// The display as text (one character per digit, `.` after a lit decimal point).
    #[must_use]
    pub fn display(&self) -> String {
        let mut s = String::new();
        for d in self.digits {
            s.push(d.to_char());
            if d.dp {
                s.push('.');
            }
        }
        s
    }
}

impl fmt::Display for Panel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let leds = |v: &[bool; 8]| {
            v.iter()
                .map(|&b| if b { '*' } else { '.' })
                .collect::<String>()
        };
        write!(
            f,
            "[{}] rows {} cols {} main {} main2 {} seq {} start/stop {} clip {}",
            self.display(),
            leds(&self.row_leds),
            leds(&self.col_leds),
            u8::from(self.main),
            u8::from(self.main2),
            u8::from(self.seq),
            u8::from(self.start_stop),
            u8::from(self.clip),
        )
    }
}

/// A front-panel button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Button {
    /// Row button 1–8.
    Row(u8),
    /// Main.
    Main,
    /// Sequence.
    Sequence,
    /// Start/Stop.
    StartStop,
    /// Reset.
    Reset,
    /// Shift (on its own input).
    Shift,
}

impl Button {
    /// `(row input 0–3, column output 0–2)` in the switch matrix, `None` for Shift.
    #[must_use]
    pub const fn matrix(self) -> Option<(u8, u8)> {
        match self {
            Self::Row(n @ 1..=4) => Some((n - 1, 0)),
            Self::Row(n @ 5..=8) => Some((n - 5, 1)),
            Self::Row(_) | Self::Shift => None,
            Self::Main => Some((0, 2)),
            Self::Sequence => Some((1, 2)),
            Self::StartStop => Some((2, 2)),
            Self::Reset => Some((3, 2)),
        }
    }
}

/// A scheduled panel input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Input {
    Button(Button, bool),
    /// Encoder 0–7 to quadrature phase 0–3.
    Encoder(usize, u8),
}

/// Contact levels on the panel's input side, changing on a schedule.
#[derive(Debug, Clone, Default)]
pub struct PanelInputs {
    /// Pressed matrix switches: bit `4·col + row`.
    matrix: u16,
    shift: bool,
    /// Quadrature phase of each encoder (0..4, phase 0 = detent, both contacts open).
    phase: [u8; 8],
    queue: VecDeque<(Time, Input)>,
    /// Time of the last scheduled encoder transition per encoder.
    enc_end: [Time; 8],
    /// Change times not yet known to be sampled by the reader (see [`Self::prune`]).
    edges: VecDeque<Time>,
}

impl PanelInputs {
    fn push(&mut self, t: Time, i: Input) {
        let pos = self.queue.partition_point(|&(tq, _)| tq <= t);
        self.queue.insert(pos, (t, i));
        let pos = self.edges.partition_point(|&te| te <= t);
        self.edges.insert(pos, t);
    }

    /// Forgets change times at or before `t`.
    pub fn prune(&mut self, t: Time) {
        while self.edges.front().is_some_and(|&te| te <= t) {
            self.edges.pop_front();
        }
    }

    /// Presses (`true`) or releases a button at `t`.
    pub fn button(&mut self, t: Time, b: Button, pressed: bool) {
        self.push(t, Input::Button(b, pressed));
    }

    /// Turns encoder `n` (0–7) by `detents` (positive = clockwise) starting at `t`, one
    /// quadrature transition every `step`, four transitions per detent.
    ///
    // ASSUMPTION: the encoder part is not known; one detent = one full
    // quadrature cycle with both contacts open at rest.
    pub fn turn(&mut self, t: Time, n: usize, detents: i32, step: Time) {
        let mut t = t.max(self.enc_end[n]);
        let mut phase = self.queued_phase(n);
        for _ in 0..detents.unsigned_abs() * 4 {
            t += step;
            phase = if detents > 0 {
                (phase + 1) % 4
            } else {
                (phase + 3) % 4
            };
            self.push(t, Input::Encoder(n, phase));
        }
        self.enc_end[n] = t;
    }

    fn queued_phase(&self, n: usize) -> u8 {
        self.queue
            .iter()
            .rev()
            .find_map(|&(_, i)| match i {
                Input::Encoder(m, p) if m == n => Some(p),
                _ => None,
            })
            .unwrap_or(self.phase[n])
    }

    /// Applies every input scheduled up to `t`.
    #[inline]
    pub fn advance(&mut self, t: Time) {
        while let Some(&(tq, i)) = self.queue.front() {
            if tq > t {
                break;
            }
            self.queue.pop_front();
            match i {
                Input::Button(Button::Shift, p) => self.shift = p,
                Input::Button(b, p) => {
                    if let Some((r, c)) = b.matrix() {
                        let bit = 1u16 << (4 * c + r);
                        if p {
                            self.matrix |= bit;
                        } else {
                            self.matrix &= !bit;
                        }
                    }
                }
                Input::Encoder(n, p) => self.phase[n] = p,
            }
        }
    }

    /// First queued edge, if any.
    #[must_use]
    pub fn first_change(&self) -> Option<Time> {
        self.edges.front().copied()
    }

    /// Time of the next change after `t` (including changes already applied by
    /// [`Self::advance`] but not yet pruned).
    #[must_use]
    pub fn next_change_after(&self, t: Time) -> Option<Time> {
        self.edges.iter().copied().find(|&te| te > t)
    }

    /// Row inputs RD0–RD3 (pull-ups, active low) given the column outputs RD4–RD6
    /// (`cols_low` bit c = column c driven low).
    #[must_use]
    pub fn rows(&self, cols_low: u8) -> u8 {
        let mut rows = 0x0F;
        for c in 0..3 {
            if cols_low >> c & 1 != 0 {
                rows &= !(self.matrix >> (4 * c)).to_le_bytes()[0] & 0x0F;
            }
        }
        rows
    }

    /// Shift input RE0 (active low).
    #[must_use]
    pub const fn shift_pin(&self) -> bool {
        !self.shift
    }

    /// Contact levels `(A, B)` of encoder `n` (closed contact = low).
    #[must_use]
    pub const fn encoder_pins(&self, n: usize) -> (bool, bool) {
        // Phase sequence of (A, B): (1,1) → (0,1) → (0,0) → (1,0).
        match self.phase[n] {
            0 => (true, true),
            1 => (false, true),
            2 => (false, false),
            _ => (true, false),
        }
    }

    /// The byte buffer `k` (0 = encoders 1–4, 1 = encoders 5–8) drives onto PORTB:
    /// encoder `m` of the group puts A on bit `2m` and B on bit `2m + 1`.
    #[must_use]
    pub fn buffer_byte(&self, k: usize) -> u8 {
        (0..4).fold(0u8, |acc, m| {
            let (a, b) = self.encoder_pins(4 * k + m);
            acc | u8::from(a) << (2 * m) | u8::from(b) << (2 * m + 1)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mm5450_frame() {
        let mut m = Mm5450::default();
        // start bit then 35 bits: only output 2 and output 35 on.
        let mut bits = vec![true];
        bits.extend((1..=35).map(|n| n == 2 || n == 35));
        let mut loaded = false;
        for b in bits {
            m.clock(false, b, false);
            loaded = m.clock(true, b, false);
        }
        assert!(loaded);
        assert_eq!(m.outputs, 1 << 2 | 1 << 35);
    }

    #[test]
    fn mm5450_shift_byte_matches_bit_clock() {
        for idle_sck in [false, true] {
            let mut a = Mm5450::default();
            let mut b = Mm5450::default();
            a.clock(idle_sck, false, true);
            b.clock(idle_sck, false, true);
            let bytes = [0x00u8, 0x01, 0xA5, 0xFF, 0x3C, 0x7E, 0x81, 0x55, 0xF0, 0x0F];
            for &byte in &bytes {
                let mut bit_loaded = None;
                for k in 0..8u8 {
                    let bit = (byte >> (7 - k)) & 1 != 0;
                    if idle_sck {
                        assert!(!a.clock(false, bit, false));
                        if a.clock(true, bit, false) {
                            bit_loaded = Some(k);
                        }
                    } else {
                        if a.clock(true, bit, false) {
                            bit_loaded = Some(k);
                        }
                        assert!(!a.clock(false, bit, false));
                    }
                }
                let byte_loaded = b.shift_byte(byte, idle_sck);
                assert_eq!(byte_loaded, bit_loaded);
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn digit_decoding() {
        // Segments for '8' everywhere: outputs 1..7.
        let p = Panel::from_hw(0x7F << 1 | 1 << 16, 0xFF, true, true);
        assert_eq!(p.display(), "8.  ");
    }
}
