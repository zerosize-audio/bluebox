//! The board interface: what the PIC sees on its pins, and what it tells the board.
//!
//! All times are absolute oscillator (Fosc) cycles since power-on; at 40 MHz one Fosc
//! cycle is 25 ns and an instruction cycle (TCY) is 4 Fosc cycles.

use std::collections::VecDeque;

/// One of the five I/O ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Port {
    /// PORTA (RA0–RA5; RA6 only in ECIO/RCIO oscillator modes).
    A,
    /// PORTB.
    B,
    /// PORTC.
    C,
    /// PORTD.
    D,
    /// PORTE (RE0–RE2).
    E,
}

impl Port {
    /// All ports in order.
    pub const ALL: [Self; 5] = [Self::A, Self::B, Self::C, Self::D, Self::E];

    /// Index 0..=4.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// A change of a port's driven output state.
///
/// Emitted whenever the level or the output-enable of any pin of `port` changes, with the
/// exact Fosc time of the change (e.g. every SCK/SDO edge of an SPI transfer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinEvent {
    /// Time in Fosc cycles.
    pub t: u64,
    /// The port.
    pub port: Port,
    /// Output level of each pin (meaningful where `output_enable` is set).
    pub level: u8,
    /// Pins actively driven by the PIC (TRIS = 0, peripheral overrides and RA4 open-drain
    /// applied).
    pub output_enable: u8,
    /// Pins whose level or enable changed.
    pub changed: u8,
}

/// A completed MSSP SPI master transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpiTransfer {
    /// Fosc time at which SDO showed bit 7 (start of the transfer).
    pub t_start: u64,
    /// Fosc time at which the byte landed in SSPBUF (BF set).
    pub t_end: u64,
    /// Byte shifted out on SDO.
    pub mosi: u8,
    /// Byte shifted in from SDI.
    pub miso: u8,
    /// SCK half period in Fosc cycles.
    pub half_period: u64,
    /// `SSPCON1.CKP`, `SSPSTAT.CKE`, `SSPSTAT.SMP` in effect.
    pub ckp: bool,
    /// `SSPSTAT.CKE`.
    pub cke: bool,
    /// `SSPSTAT.SMP`.
    pub smp: bool,
}

/// What surrounds the PIC.
///
/// Every method has a default, so a board only implements what it uses. The emulator
/// calls the board in non-decreasing time order.
pub trait Board {
    /// Levels the board applies to the 8 pins of `port` at Fosc time `t`. Pins the PIC
    /// drives are taken from the PIC, so the board's value matters only for inputs (and
    /// for RA4 when its open-drain output is off). Pull-ups (e.g. PORTB with `RBPU = 0`)
    /// are the board's business. The default reads every input high.
    fn read_port(&mut self, port: Port, t: u64) -> u8 {
        let _ = (port, t);
        0xFF
    }

    /// The earliest Fosc time strictly after `after` at which the board's input levels
    /// change, or `None` if nothing is scheduled. The emulator samples all edge-sensitive
    /// inputs (INT0–2, RB4–7 change, T0CKI, T13CKI, USART RX) at that time. A change that
    /// the board makes in response to a PIC output at time `t` must be reported at a time
    /// `> t`.
    fn next_input_change(&mut self, after: u64) -> Option<u64> {
        let _ = after;
        None
    }

    /// A port's output state changed.
    fn pin_event(&mut self, ev: &PinEvent) {
        let _ = ev;
    }

    /// Handles a port output change and returns whether [`Self::next_input_change`] may
    /// have changed as a result.
    fn pin_event_refresh(&mut self, ev: &PinEvent) -> bool {
        self.pin_event(ev);
        true
    }

    /// An SPI master transfer completed (also visible bit by bit through [`Self::pin_event`]).
    fn spi_transfer(&mut self, xfer: &SpiTransfer) {
        let _ = xfer;
    }

    /// Whether the board takes SPI master transfers a byte at a time through
    /// [`Self::spi_byte`]. The MSSP then does not report SCK and SDO edges through
    /// [`Self::pin_event`] or sample SDI through [`Self::read_port`] during a transfer:
    /// SCK and SDO move to their final levels when the byte ends.
    fn spi_byte_mode(&self) -> bool {
        false
    }

    /// Byte-level SPI master transfer, called when the byte ends (`xfer.t_end`) with
    /// every edge time derivable from `xfer` (see the `mssp` module documentation);
    /// `xfer.miso` is 0. Returns the byte sampled on SDI. Only called in
    /// [`Self::spi_byte_mode`].
    fn spi_byte(&mut self, xfer: &SpiTransfer) -> u8 {
        let _ = xfer;
        0xFF
    }

    /// Like [`Self::spi_byte`], also returning whether [`Self::next_input_change`] may
    /// have changed as a result.
    fn spi_byte_refresh(&mut self, xfer: &SpiTransfer) -> (u8, bool) {
        (self.spi_byte(xfer), true)
    }

    /// The USART started sending a frame at Fosc time `t` (start-bit edge). `data` holds 8
    /// or 9 bits.
    fn usart_tx(&mut self, t: u64, data: u16) {
        let _ = (t, data);
    }

    /// A/D input `channel` (0..=7) sampled at `t`, 10-bit result.
    fn analog_input(&mut self, channel: u8, t: u64) -> u16 {
        let _ = (channel, t);
        0
    }
}

/// A board that drives every input high and ignores all outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NullBoard;

impl Board for NullBoard {}

/// A bit-level asynchronous serial waveform (idle high, 1 start, 8 data LSb first, 1 stop),
/// for driving a USART RX pin from a board.
///
/// # Examples
///
/// ```
/// use pic18::UartWave;
///
/// // 31 250 baud at 40 MHz = 1280 Fosc per bit.
/// let mut wave = UartWave::new(1280);
/// let end = wave.send(1000, &[0x90]);
/// assert_eq!(end, 1000 + 10 * 1280);
/// assert_eq!(wave.next_change_after(0), Some(1000));
/// assert!(wave.level_at(999));
/// assert!(!wave.level_at(1000)); // start bit
/// assert!(wave.level_at(1000 + 5 * 1280)); // data bit 4 of 0x90
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UartWave {
    bit: u64,
    /// `(time, level)` changes, in time order.
    changes: VecDeque<(u64, bool)>,
    level: bool,
    end: u64,
}

impl UartWave {
    /// A waveform with `bit_fosc` Fosc cycles per bit.
    #[must_use]
    pub fn new(bit_fosc: u64) -> Self {
        Self {
            bit: bit_fosc,
            changes: VecDeque::new(),
            level: true,
            end: 0,
        }
    }

    /// Fosc cycles per bit.
    #[must_use]
    pub const fn bit_time(&self) -> u64 {
        self.bit
    }

    /// Queues `bytes` back to back, the first start bit at `max(t, end of queued data)`.
    /// Returns the time the last stop bit ends.
    pub fn send(&mut self, t: u64, bytes: &[u8]) -> u64 {
        let mut t = t.max(self.end);
        for &b in bytes {
            let frame = (u16::from(b) << 1) | 0x200;
            for i in 0..10 {
                self.push(t + i * self.bit, frame >> i & 1 != 0);
            }
            t += 10 * self.bit;
        }
        self.end = t;
        t
    }

    fn push(&mut self, t: u64, level: bool) {
        let last = self.changes.back().map_or(self.level, |&(_, l)| l);
        if last != level {
            self.changes.push_back((t, level));
        }
    }

    /// Line level at `t`. Changes before `t` that are no longer needed are dropped, so
    /// query times must not go backwards by more than one change.
    pub fn level_at(&mut self, t: u64) -> bool {
        while let Some(&(ct, l)) = self.changes.front() {
            if ct > t {
                break;
            }
            self.level = l;
            self.changes.pop_front();
        }
        self.level
    }

    /// First change strictly after `after`.
    #[must_use]
    pub fn next_change_after(&self, after: u64) -> Option<u64> {
        self.changes.iter().map(|&(t, _)| t).find(|&t| t > after)
    }

    /// True when every queued bit has been consumed by `level_at`.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        self.changes.is_empty()
    }
}

/// Test helper: a board whose RC7 (USART RX) input follows the PIC's own RC6 (TX) output
/// one Fosc cycle later, recording every transmitted frame. All other inputs read high.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MidiLoopback {
    /// `(start-bit time, data)` of every frame the USART started.
    pub sent: Vec<(u64, u16)>,
    /// Every pin event seen.
    pub pin_events: Vec<PinEvent>,
    /// Pending RX level changes `(time, level)`.
    rx: VecDeque<(u64, bool)>,
    rx_level: bool,
    tx_level: bool,
}

impl MidiLoopback {
    /// A loopback board with the line idle high.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rx_level: true,
            tx_level: true,
            ..Self::default()
        }
    }

    fn rx_at(&mut self, t: u64) -> bool {
        while let Some(&(ct, l)) = self.rx.front() {
            if ct > t {
                break;
            }
            self.rx_level = l;
            self.rx.pop_front();
        }
        self.rx_level
    }
}

impl Board for MidiLoopback {
    fn read_port(&mut self, port: Port, t: u64) -> u8 {
        if port == Port::C && !self.rx_at(t) {
            0x7F
        } else {
            0xFF
        }
    }

    fn next_input_change(&mut self, after: u64) -> Option<u64> {
        self.rx.iter().map(|&(t, _)| t).find(|&t| t > after)
    }

    fn pin_event(&mut self, ev: &PinEvent) {
        self.pin_events.push(*ev);
        if ev.port == Port::C {
            // An undriven TX pin floats high (idle line).
            let level = ev.output_enable & 0x40 == 0 || ev.level & 0x40 != 0;
            if level != self.tx_level {
                self.tx_level = level;
                self.rx.push_back((ev.t + 1, level));
            }
        }
    }

    fn usart_tx(&mut self, t: u64, data: u16) {
        self.sent.push((t, data));
    }
}
