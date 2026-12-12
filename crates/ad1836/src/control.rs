//! The 4-wire SPI control port at bit level (data sheet Figure 3, Table 7 "SPI port").
//!
//! `CLATCH` is active low and frames one 16-bit word. `CDATA` is sampled on the
//! rising edge of `CCLK` (MSB first) and `COUT` changes on the falling edge. The word
//! takes effect on the rising edge of `CLATCH`. A read returns the 10-bit data field
//! on `COUT` in the same frame, bit for bit under `CDATA` D9–D0. The port is
//! asynchronous to MCLK, so it is evaluated whenever its pins change.

use crate::regs::ControlWord;

/// Levels on the control-port pins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ControlPins {
    /// `CLATCH` (active low).
    pub clatch: bool,
    /// `CCLK`.
    pub cclk: bool,
    /// `CDATA`.
    pub cdata: bool,
    /// `COUT` level driven by the codec.
    pub cout: bool,
    /// Whether `COUT` is driven (`false` = three-state).
    pub cout_en: bool,
}

impl Default for ControlPins {
    /// Idle bus: latch high, clock high (Figure 3), `COUT` three-stated.
    fn default() -> Self {
        Self {
            clatch: true,
            cclk: true,
            cdata: false,
            cout: false,
            cout_en: false,
        }
    }
}

/// What the port asks of the register file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlEvent {
    /// Nothing happened.
    None,
    /// The header of a read frame has arrived: supply the data (`None` = three-state).
    ReadHeader(ControlWord),
    /// A complete word was latched by the rising edge of `CLATCH`.
    Latched(ControlWord),
}

/// Bit-level shift logic of the control port.
#[derive(Debug, Clone, Default)]
pub(crate) struct ControlPort {
    prev_clatch: bool,
    prev_cclk: bool,
    shift: u16,
    count: u32,
    /// Data to shift out on `COUT` for the current read frame.
    out: Option<u16>,
    started: bool,
}

/// Bits clocked in before the 10-bit data field (address, R/W, reserved).
const HEADER_BITS: u32 = 6;

impl ControlPort {
    pub(crate) const fn new() -> Self {
        Self {
            prev_clatch: true,
            prev_cclk: true,
            shift: 0,
            count: 0,
            out: None,
            started: false,
        }
    }

    /// Supplies the read data requested by [`ControlEvent::ReadHeader`].
    pub(crate) const fn supply(&mut self, data: Option<u16>) {
        self.out = data;
    }

    /// Evaluates the pins after a change and drives `COUT`.
    ///
    // ASSUMPTION(Figure 3): bits 15–11 (address and R/W) select the register; after the
    // sixth rising edge (bit 10, reserved) the falling edges shift out D9..D0 so that the
    // master samples COUT bit k on the same rising edge as CDATA bit k. COUT is
    // three-stated outside read frames. A frame with more than 16 clocks latches the last
    // 16 bits; one with fewer is ignored.
    pub(crate) fn update(&mut self, pins: &mut ControlPins) -> ControlEvent {
        let mut ev = ControlEvent::None;
        let latch_fall = self.prev_clatch && !pins.clatch;
        let latch_rise = !self.prev_clatch && pins.clatch;
        let rise = !self.prev_cclk && pins.cclk;
        let fall = self.prev_cclk && !pins.cclk;
        self.prev_clatch = pins.clatch;
        self.prev_cclk = pins.cclk;

        if latch_fall {
            self.started = true;
            self.shift = 0;
            self.count = 0;
            self.out = None;
        }
        if self.started && !pins.clatch {
            if rise {
                self.shift = (self.shift << 1) | u16::from(pins.cdata);
                self.count += 1;
                if self.count == HEADER_BITS {
                    let w = ControlWord::decode(self.shift << 10);
                    if w.read {
                        ev = ControlEvent::ReadHeader(w);
                    }
                }
            }
            if fall && (HEADER_BITS..16).contains(&self.count) {
                match self.out {
                    Some(d) => {
                        let bit = 15 - self.count;
                        pins.cout = (d >> bit) & 1 != 0;
                        pins.cout_en = true;
                    }
                    None => pins.cout_en = false,
                }
            }
        }
        if latch_rise {
            if self.started && self.count >= 16 {
                ev = ControlEvent::Latched(ControlWord::decode(self.shift));
            }
            self.started = false;
            self.out = None;
        }
        if pins.clatch {
            pins.cout_en = false;
        }
        ev
    }
}
