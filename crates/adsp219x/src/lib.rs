//! Analog Devices ADSP-219x support: instruction decoding, disassembly and a
//! cycle-counting ADSP-2191 core.
//!
//! The decoder is the single source of truth for instruction semantics; the emulator
//! core ([`core::Core`]) executes the same [`Instr`] values it produces.

pub mod core;
pub mod decode;
mod fmt;
pub mod units;
pub mod walk;

pub use self::core::{Bus, Core, NullBus, StepInfo};
pub use decode::{Compute, Cond, Dag, Instr, Reg, decode};
