//! The instrument's digital board: the PIC18F452 panel/MIDI controller, the ADSP-2191 DSP
//! with its boot flash, the AD1836 codec, and the glue between them, on one
//! deterministic timebase.
//!
//! # Architecture
//!
//! * **Time** ([`time`]): integer ticks of 1/7.68 GHz, the least common multiple of
//!   every clock on the board (10 MHz DSP crystal, 40 MHz PIC Fosc, 160 MHz DSP core,
//!   12.288 MHz codec MCLK), so every nominal edge falls on a whole tick. Crystal
//!   offsets ([`params::Crystals`]) are exact rationals.
//! * **Scheduling** ([`Machine::run_until`]): the PIC leads; its pin changes go
//!   through the glue with typical gate delays ([`params::GateDelays`]) into time-stamped
//!   nets. The DSP and the codec lag and are advanced on demand — when the PIC samples
//!   a net they drive (SPI MISO) — and at the end of every quantum. Every input of a
//!   chip is final before the chip reads it, so the result does not depend on the
//!   quantum.
//! * **PIC side** ([`pic_side`]): the '138 chip-select decoder, the inverting buffers
//!   to the 3.3 V parts, the CV DAC ([`dac8531`]), the two 74HC4051 sample-and-hold
//!   de-multiplexers and hold capacitors ([`cv`]), the panel ([`panel`]) and MIDI
//!   ([`midi`]).
//! * **DSP side** ([`dsp_side`]): reset and strap latching (PLL multiplier from the
//!   PF pins, boot mode from the decoder's OPMODE output), the 256 KB flash on the
//!   boot-memory select ([`flash`]), the oscillator-reset timer pins, the switched
//!   RA-current flag pins, and the codec on SPORT0 ([`codec_side`]).
//! * **Analog** ([`analog`]): the board's analog inputs are a pluggable
//!   [`analog::AnalogSource`]; the default, [`analog::Silence`], is the "no analog
//!   board" mode. CVs are piecewise closed-form functions of time; the codec's DAC
//!   outputs are sample streams.
//! * **Voice board** ([`voices`]): optionally ([`Machine::connect_voices`]) the two
//!   analog voices of `bluebox-analog` replace the analog source. They run at the
//!   codec's 8× rate (384 kHz), one sample per codec sample instant, computed just
//!   before the codec needs it; CV-pin, timer, range-switch and pole-switch changes
//!   reach the voices with their exact sub-sample times, and the comparator output goes
//!   back to the DSP's timer 2 pin. Results do not depend on the scheduler quantum or
//!   on how many samples the voices compute per call.
//!
//! Firmware is never part of this crate: [`Machine::from_private`] loads it through
//! [`bluebox_os::locate`].
//!
//! # Example
//!
//! ```no_run
//! use bluebox_board::{BoardParams, Machine, Time};
//!
//! let Some(mut board) = Machine::from_private(BoardParams::default())? else {
//!     return Ok(()); // firmware not available
//! };
//! board.run_for(Time::from_ms(500.0));
//! println!("{}", board.panel());
//! # Ok::<(), bluebox_board::BoardError>(())
//! ```
//!
//! # Open questions
//!
//! Choices made where the available information runs out (each is marked
//! `ASSUMPTION` at the code that implements it):
//!
//! 1. **Flash part.** Only "256K × 8" is known. The DSP OS stores a program with the
//!    `AA`/`55`/`A0` unlock followed directly by consecutive data bytes and then polls
//!    DQ7/DQ6, which is the page-write protocol of AT29-class parts; that is the
//!    default ([`flash::FlashFamily::PageWrite`]: 256-byte pages, 150 µs byte-load
//!    window, 10 ms write, unloaded bytes of the page erased). The JEDEC byte-program
//!    family is kept as [`flash::FlashFamily::ByteProgram`]. The unlock address width
//!    (15 bits) and the erased-fill of unloaded bytes are not confirmed.
//! 2. **PIC configuration words** are not in the HEX file: HS-PLL, WDT off, power-up
//!    timer off are assumed.
//! 3. **Power-up timing**: rail rise (1 ms) and MCLK oscillator start (1 ms) are
//!    guesses.
//! 4. **74HC4051 charge injection and break-before-make** are not specified by the
//!    data sheets (1 pC and 8 ns are used); the DAC8531 small-signal settling
//!    constant (0.45 µs) is derived from its 8 µs settling figure.
//! 5. **Undriven PIC pins** read high (only RA4 and RD7 have pull-ups on the board).
//! 6. **Codec control port**: a clock edge simultaneous with a data change sees the
//!    old data.
//! 7. **MM5450** clocks while data enable is high are ignored.
//! 8. **Encoders**: one detent is one full quadrature cycle.
//! 9. **External bus**: nothing but the flash; other external reads return all ones.
//! 10. **Comparator**: output low level 0.1 V for the hysteresis network.
//! 11. **Reset glitch.** The PIC firmware sets the DSP-reset pin to an output before
//!     writing its latch, and the PIC model's latch powers up as 0, so the DSP sees a
//!     4 ms-long reset release with the boot straps still undriven (boot mode 5, which
//!     the DSP model rejects); the real boot starts at the second release. Whether the
//!     real latch powers up as 0 is unknown.
//! 12. **Oscillator-reset timers.** Answered with the voice board connected: timers 0
//!     and 1 are the hard-reset clocks of the left and right oscillators, one timer
//!     period per oscillator cycle (factory program 1, note 60: timer 0 runs at
//!     65.285 Hz and the left timing capacitor resets at exactly that rate).
//! 13. **Comparator latency.** The voices are computed one 384 kHz sample at a time,
//!     when the codec needs it, so a comparator edge can reach the DSP up to one sample
//!     (2.6 µs) late; its time stamp inside the sample is exact.
//! 14. **DAC2 timing.** The DAC2 samples of a codec frame are applied to the voices
//!     from the instant they leave the codec (one frame of latency after the
//!     interpolator); the codec's own group delay is not modelled.
//! 15. **Voice-board parts.** The CV smoothing networks (47 k, 2200 pF) and the DAC2
//!     reconstruction filter use nominal values; its op-amp is ideal. While a
//!     smoothed channel is connected the 74HC4051's on-resistance is neglected next to
//!     the 47 k. The bank's own voltage for a smoothed channel ignores the charge
//!     shared with the network: [`VoiceLink::pin_voltage`] is the pin voltage.

pub mod analog;
pub mod analog_mod;
pub mod codec_side;
pub mod cv;
pub mod dac8531;
mod dsp_kernels;
pub mod dsp_side;
pub mod flash;
mod machine;
pub mod mathosc;
pub mod midi;
pub mod net;
pub mod panel;
pub mod params;
pub mod pic_side;
pub mod pipeline;
pub mod time;
pub mod tzfm;
pub mod voices;
pub mod xgate;

pub use analog::{AnalogInputs, AnalogSource, AudioFrame, Silence};
pub use cv::{CvBank, CvEvent, CvLoad, CvParams, CvSample, Segment};
pub use dsp_side::{CoreSetup, DspRunner, DspState, LogicEvent, LogicNet, TimerEdge};
pub use flash::{Flash, FlashFamily, FlashOp, FlashOpKind, FlashParams, SectorMap};
pub use machine::{BoardError, Machine, files};
pub use panel::{Button, Digit, Panel};
pub use params::{BoardParams, Crystals, DspParams, Engine, Extensions, GateDelays, PowerParams};
pub use pic_side::{PicSide, SpiDevice, SpiRecord};
pub use time::{ClockDomain, TICK_HZ, Time};
pub use voices::{AnalogParams, VoiceLink, VoiceLinkParams, VoicesGuard};
