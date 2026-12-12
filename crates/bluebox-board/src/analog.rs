//! Analog interfaces between the digital board and the (future) analog voice model.
//!
//! * **Into the board** ([`AnalogSource`]): the two voice-return current-to-voltage
//!   converter outputs (they feed the codec's ADC1 through a unity inverter, and the
//!   comparator) and the two external input jacks (ADC2 through a gain-of-two
//!   differential driver). The default [`Silence`] is the "no analog board" mode.
//! * **Out of the board**: codec DAC1 (main outputs) and DAC2 (into the voice filters)
//!   as sample streams ([`AudioFrame`]), the CVs ([`crate::cv`]) and logic events.

use crate::time::Time;

/// Codec reference voltage (FILTR), the bias of every op-amp in the audio paths.
pub const VBIAS: f64 = 2.25;

/// Voltages the analog side presents at one instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalogInputs {
    /// Outputs of the left and right voice-return I/V converters (absolute volts; at
    /// rest they sit at [`VBIAS`]).
    pub voice_iv: [f64; 2],
    /// External input jacks, left and right (volts, AC).
    pub ext_in: [f64; 2],
}

impl Default for AnalogInputs {
    fn default() -> Self {
        Self {
            voice_iv: [VBIAS; 2],
            ext_in: [0.0; 2],
        }
    }
}

impl AnalogInputs {
    /// Differential codec inputs: ADC1 = inverter output − I/V output
    /// = 2·(VBIAS − I/V); ADC2 = 2 × jack.
    // ASSUMPTION: ideal op-amps; the external inputs' coupling capacitors are not
    // modelled (DC passes).
    #[must_use]
    pub fn codec_in(&self) -> ad1836::AnalogIn {
        ad1836::AnalogIn {
            adc1: self.voice_iv.map(|v| 2.0 * (VBIAS - v)),
            adc2: self.ext_in.map(|v| 2.0 * v),
            adc2_mux1: [0.0; 2],
        }
    }
}

/// Supplies the analog inputs, sampled at the codec's oversampled rate in time order.
pub trait AnalogSource {
    /// The inputs at `t`. Calls come in non-decreasing time order and never ahead of
    /// the emulation (the board state up to `t` is final).
    fn sample(&mut self, t: Time) -> AnalogInputs;
}

/// No analog board: the voice return rests at the bias and the jacks are silent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Silence;

impl AnalogSource for Silence {
    fn sample(&mut self, _t: Time) -> AnalogInputs {
        AnalogInputs::default()
    }
}

/// The LMV331 comparator squaring the summed voice return into the DSP's TMR2.
///
/// The positive input is the two I/V outputs through 100 kΩ each plus 2 MΩ of
/// hysteresis from the output; the negative input is 2.5 V (two 49.9 kΩ from +5VA). The
/// open-collector output has a 1.5 kΩ pull-up to 3.3 V.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Comparator {
    /// Output level (true = released, pulled up).
    pub out: bool,
    /// Previous evaluation `(t, in+ − in−)` for crossing interpolation.
    prev: Option<(Time, f64)>,
}

impl Comparator {
    const R_IN: f64 = 100e3;
    const R_HYST: f64 = 2e6;
    const V_HIGH: f64 = 3.3;
    // ASSUMPTION: output low level 0.1 V (pulled up through 1.5 kΩ, light load).
    const V_LOW: f64 = 0.1;
    const V_REF: f64 = 2.5;

    /// `in+ − in−` for the given I/V outputs and the current output state.
    #[must_use]
    pub fn differential(&self, iv: [f64; 2]) -> f64 {
        let vo = if self.out { Self::V_HIGH } else { Self::V_LOW };
        let g = 2.0 / Self::R_IN + 1.0 / Self::R_HYST;
        let vp = ((iv[0] + iv[1]) / Self::R_IN + vo / Self::R_HYST) / g;
        vp - Self::V_REF
    }

    /// Evaluates the comparator at `t`. Returns the (input-referred) crossing time if
    /// the output switches, linearly interpolated from the previous evaluation.
    pub fn eval(&mut self, t: Time, iv: [f64; 2]) -> Option<Time> {
        let d = self.differential(iv);
        let prev = self.prev.replace((t, d));
        let switch = if self.out { d < 0.0 } else { d > 0.0 };
        if !switch {
            return None;
        }
        self.out = !self.out;
        // Re-evaluate the stored differential with the new output (hysteresis).
        self.prev = Some((t, self.differential(iv)));
        let tc = match prev {
            Some((tp, dp)) if dp.signum() != d.signum() && t > tp => {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let frac = (dp / (dp - d)).clamp(0.0, 1.0);
                #[allow(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let off = ((t.0 - tp.0) as f64 * frac) as u64;
                Time(tp.0 + off)
            }
            _ => t,
        };
        Some(tc)
    }
}

/// One output sample of the codec's DAC1 and DAC2 (differential volts).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioFrame {
    /// Sample time.
    pub t: Time,
    /// DAC1 left/right: the main outputs.
    pub main: [f64; 2],
    /// DAC2 left/right: into the voice filters.
    pub to_filter: [f64; 2],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparator_idles_low_in_silence() {
        let mut c = Comparator::default();
        assert_eq!(c.eval(Time(0), [VBIAS; 2]), None);
        assert!(!c.out);
        // Driving the sum above 2.5 V switches it, with hysteresis on the way back.
        assert!(c.eval(Time(100), [2.6, 2.6]).is_some());
        assert!(c.out);
        assert_eq!(c.eval(Time(200), [2.49, 2.49]), None, "hysteresis holds");
        assert!(c.eval(Time(300), [2.3, 2.3]).is_some());
    }
}
