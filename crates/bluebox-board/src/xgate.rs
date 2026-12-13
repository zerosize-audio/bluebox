//! The x-gate VCA's note onsets (an emulator add-on; see
//! [`bluebox_analog::vca_gate::VcaGate::XGate`]).
//!
//! The firmware computes one VCA word for both voices (DM `0xF70C`, CV word 7, which
//! the PIC reads with SPI `F2 07` and writes to both voices' gain sample-and-holds;
//! offset binary like the other CV words: 0x8000 is 0 V, 0xFFFF +5 V; it rests at
//! 0x8000 between notes). Once a sample, in the DSP, the tap compares it
//! with the voices' closed threshold: a rise from closed to open is a note onset. At an
//! onset the digital oscillators (osc 3/4, [`crate::mathosc`]) restart at phase 0 in
//! the same sample, and the codec side passes the onset to the analog voices at the
//! next frame start, delayed by the DAC's group delay, which is when the restarted
//! digital oscillators reach them; the voices restart their analog oscillators there
//! ([`bluebox_analog::phase_reset`]). All four oscillators so start together, at the
//! same point of their cycles on every note.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use adsp219x::core::{Core, HookAction};

/// DM address of the firmware's VCA word (`0xF705 + 7`).
pub const VCA_WORD: usize = 0xF70C;
/// Code of 0 V.
pub const ZERO_CODE: u32 = 0x8000;
/// VCA CV per code above [`ZERO_CODE`], V (ASSUMPTION: +5 V at 0xFFFF, the factory
/// test's full level).
pub const VOLTS_PER_CODE: f64 = 5.0 / 32_768.0;

/// Onset detection on the firmware's VCA word, shared by the DSP hooks and the codec
/// side (both on the digital side's thread).
#[derive(Debug, Default)]
pub struct XGateTap {
    /// Largest code at which the VCA counts as closed.
    closed_code: AtomicU32,
    open: AtomicBool,
    onsets: AtomicU32,
}

impl XGateTap {
    /// A tap for VCAs closed below `v_closed` volts of gain CV.
    #[must_use]
    pub fn new(v_closed: f64) -> Arc<Self> {
        // In range: a fraction of a volt in codes (≤ 32 767).
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let code = ZERO_CODE + (v_closed / VOLTS_PER_CODE).floor().clamp(0.0, 32_767.0) as u32;
        Arc::new(Self {
            closed_code: AtomicU32::new(code),
            ..Self::default()
        })
    }

    /// Largest code at which the VCA counts as closed.
    #[must_use]
    pub fn closed_code(&self) -> u32 {
        self.closed_code.load(Ordering::Relaxed)
    }

    /// Looks at the VCA word of this sample; returns whether it is an onset.
    pub fn observe(&self, mem: &[u32]) -> bool {
        let open = (mem[VCA_WORD] & 0xFFFF) > self.closed_code();
        let was = self.open.swap(open, Ordering::Relaxed);
        let onset = open && !was;
        if onset {
            self.onsets.fetch_add(1, Ordering::Relaxed);
        }
        onset
    }

    /// Onsets so far.
    #[must_use]
    pub fn onsets(&self) -> u32 {
        self.onsets.load(Ordering::Relaxed)
    }
}

/// Registers the onset detector on its own, for a board without the math oscillators
/// (which otherwise look at the VCA word themselves, at the same point of the sample).
pub fn install(core: &mut Core, tap: &Arc<XGateTap>) {
    let tap = Arc::clone(tap);
    core.add_hook(
        crate::mathosc::addr::OSC4_RM,
        Box::new(move |c: &mut Core| {
            tap.observe(c.mem());
            HookAction::Continue
        }),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onset_on_rise_from_closed_only() {
        let tap = XGateTap::new(0.01);
        let mut mem = vec![0u32; 0x10000];
        let mut seen = Vec::new();
        for v in [0, 0, 50, 3000, 2000, 50, 0, 0, 20_000, 0] {
            mem[VCA_WORD] = ZERO_CODE + v;
            seen.push(tap.observe(&mem));
        }
        // 0.01 V is 65 codes up: +3000 opens, +20 000 opens again after closing.
        assert_eq!(tap.closed_code(), ZERO_CODE + 65);
        let at: Vec<usize> = (0..seen.len()).filter(|&i| seen[i]).collect();
        assert_eq!(at, [3, 8]);
        assert_eq!(tap.onsets(), 2);
    }
}
