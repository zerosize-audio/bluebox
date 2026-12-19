//! Control-voltage pins of the voice chip and their input currents.
//!
//! The chip's control inputs are high-impedance buffers ("B" in the CEM3396 block
//! diagram) designed to sit directly on multiplexer hold capacitors. Their small input
//! currents are what discharges those capacitors between refreshes; the board model
//! integrates the droop from [`CvPins::current`].
//!
//! Data-sheet figures (CEM3396 / AS3397, typ / max): wave-shape, pulse-width and pan
//! ±0.5 / ±3 nA; wave select −50 / −300 nA; balance −0.3 / −2 nA; frequency −0.5 / −3 nA;
//! linear gain −0.5 / 3 nA; modulation amount −0.07 / −0.4 nA per volt. Negative means
//! the current leaves the pin (PNP-input buffers).

use crate::physics::thermal_voltage;
use crate::tolerance::Draw;
use bluebox_math::Det as _;

/// A control input of the voice chip (AS3397/CEM3397 pin numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CvPin {
    /// Pin 2, pan (grounded on the instrument: all current to pin 26).
    Pan,
    /// Pin 3, wave shape of converter A (V/I converter input).
    WaveShapeA,
    /// Pin 6, pulse width of converter A.
    PulseWidthA,
    /// Pin 7, wave select (four-level).
    WaveSelect,
    /// Pin 8, pulse width of converter B (+5 V on the instrument).
    PulseWidthB,
    /// Pin 12, wave shape of converter B (grounded on the instrument).
    WaveShapeB,
    /// Pin 13, filter modulation amount.
    FilterMod,
    /// Pin 16, A/B balance.
    Balance,
    /// Pin 17, resonance.
    Resonance,
    /// Pin 22, filter frequency.
    Frequency,
    /// Pin 25, linear VCA gain.
    Gain,
}

impl CvPin {
    /// All control pins.
    pub const ALL: [Self; 11] = [
        Self::Pan,
        Self::WaveShapeA,
        Self::PulseWidthA,
        Self::WaveSelect,
        Self::PulseWidthB,
        Self::WaveShapeB,
        Self::FilterMod,
        Self::Balance,
        Self::Resonance,
        Self::Frequency,
        Self::Gain,
    ];

    /// Package pin number.
    #[must_use]
    pub const fn number(self) -> u8 {
        match self {
            Self::Pan => 2,
            Self::WaveShapeA => 3,
            Self::PulseWidthA => 6,
            Self::WaveSelect => 7,
            Self::PulseWidthB => 8,
            Self::WaveShapeB => 12,
            Self::FilterMod => 13,
            Self::Balance => 16,
            Self::Resonance => 17,
            Self::Frequency => 22,
            Self::Gain => 25,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// Input capacitance of a control pin (buffer input plus package), F.
pub const CV_PIN_CAPACITANCE: f64 = 5e-12;

/// Per-unit input model of one pin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinModel {
    /// Bias current at 0 V into the pin, A.
    pub bias: f64,
    /// Voltage-proportional current into the pin, A/V.
    pub per_volt: f64,
}

/// The input models of all control pins of one chip.
#[derive(Debug, Clone, PartialEq)]
pub struct CvPins {
    pins: [PinModel; 11],
    vcc: f64,
    vee: f64,
    t_k: f64,
    beta_t: f64,
    inv_vt: f64,
    vcc_safe: f64,
    vee_safe: f64,
}

/// Effective Early voltage modulating the buffers' base current with the pin voltage, V.
// ASSUMPTION: the input buffers' base current changes by ~3 % per volt (V_A ≈ 30 V).
const BUFFER_VA: f64 = 30.0;
const INV_BUFFER_VA: f64 = 1.0 / BUFFER_VA;
/// Saturation current of the ESD clamp diodes, A.
const CLAMP_IS: f64 = 1e-15;

impl CvPins {
    /// Draws a chip's pin models for supplies `vcc`, `vee`.
    #[must_use]
    pub fn draw(d: &mut Draw, vcc: f64, vee: f64) -> Self {
        let mut signed = |typ: f64, max: f64| PinModel {
            bias: d.signed_typ(typ, max),
            per_volt: 0.0,
        };
        let mut pins = [PinModel {
            bias: 0.0,
            per_volt: 0.0,
        }; 11];
        pins[CvPin::Pan.index()] = signed(0.5e-9, 3e-9);
        pins[CvPin::WaveShapeA.index()] = signed(0.5e-9, 3e-9);
        pins[CvPin::PulseWidthA.index()] = signed(0.5e-9, 3e-9);
        pins[CvPin::PulseWidthB.index()] = signed(0.5e-9, 3e-9);
        pins[CvPin::WaveShapeB.index()] = signed(0.5e-9, 3e-9);
        let mut out_of_pin = |typ: f64, max: f64| PinModel {
            bias: -d.lognormal(typ, 0.5).min(max),
            per_volt: 0.0,
        };
        pins[CvPin::WaveSelect.index()] = out_of_pin(50e-9, 300e-9);
        pins[CvPin::Balance.index()] = out_of_pin(0.3e-9, 2e-9);
        pins[CvPin::Frequency.index()] = out_of_pin(0.5e-9, 3e-9);
        // ASSUMPTION: resonance input like the frequency input (not specified).
        pins[CvPin::Resonance.index()] = out_of_pin(0.5e-9, 3e-9);
        pins[CvPin::Gain.index()] = out_of_pin(0.5e-9, 3e-9);
        // ASSUMPTION: the modulation-amount input behaves as a ~14 GΩ resistance to an
        // internal 0 V node (data sheet gives its bias in nA per volt).
        pins[CvPin::FilterMod.index()] = PinModel {
            bias: 0.0,
            per_volt: d.lognormal(0.07e-9, 0.5).min(0.4e-9),
        };
        let mut p = Self {
            pins,
            vcc,
            vee,
            t_k: crate::physics::T_REF_CURTIS,
            beta_t: 1.0,
            inv_vt: 1.0,
            vcc_safe: 0.0,
            vee_safe: 0.0,
        };
        p.set_temperature(crate::physics::T_REF_CURTIS);
        p
    }

    /// Sets the chip temperature (kelvin).
    pub fn set_temperature(&mut self, t_k: f64) {
        self.t_k = t_k;
        // PNP base currents fall as β rises with temperature (≈ +0.5 %/K).
        self.beta_t = 1.0 - 0.005 * (t_k - crate::physics::T_REF_CURTIS);
        let vt = thermal_voltage(t_k);
        self.inv_vt = 1.0 / vt;
        // Outside a 40·Vt margin from either rail, both clamp diodes are reverse-biased
        // below e^-40 (< half an ULP of 1), so `-CLAMP_IS + CLAMP_IS == 0`.
        let margin = 40.0 * vt;
        self.vcc_safe = self.vcc - margin;
        self.vee_safe = self.vee + margin;
    }

    /// Model of `pin`.
    #[must_use]
    pub fn model(&self, pin: CvPin) -> PinModel {
        self.pins[pin.index()]
    }

    /// Current flowing into `pin` at pin voltage `v`, A (negative: out of the pin).
    #[inline]
    #[must_use]
    pub fn current(&self, pin: CvPin, v: f64) -> f64 {
        let m = self.pins[pin.index()];
        let buffer = m.bias * (-v).mul_add(INV_BUFFER_VA, 1.0) * self.beta_t + m.per_volt * v;
        if v > self.vee_safe && v < self.vcc_safe {
            return buffer;
        }
        let up = CLAMP_IS * exp_minus_one(((v - self.vcc) * self.inv_vt).min(80.0));
        let down = -CLAMP_IS * exp_minus_one(((self.vee - v) * self.inv_vt).min(80.0));
        buffer + up + down
    }
}

/// `eˣ − 1` as `x.det_exp() - 1.0` rounds it, without the exponential where that is
/// exactly −1: below x = −40, `eˣ` < 2⁻⁵⁴ (half an ulp of 1), so the difference rounds
/// to −1. (Reverse-biased clamp diodes, the normal case, sit far below that.)
fn exp_minus_one(x: f64) -> f64 {
    if x < -40.0 { -1.0 } else { x.det_exp() - 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::tolerance::Tolerances;

    #[test]
    fn typical_magnitudes() {
        let mut d = Draw::new(Rng::new(9), Tolerances::nominal());
        let p = CvPins::draw(&mut d, 12.0, -5.0);
        let ws = p.current(CvPin::WaveSelect, 0.0);
        assert!((ws + 50e-9).abs() < 1e-12, "{ws}");
        let f = p.current(CvPin::FilterMod, 4.0);
        assert!((f - 0.28e-9).abs() < 1e-12, "{f}");
        // Clamp diode conducts beyond the negative rail.
        assert!(p.current(CvPin::Frequency, -5.8) < -1e-6);
    }

    #[test]
    #[allow(clippy::float_cmp)] // bitwise identity is the point
    fn exp_minus_one_matches_the_plain_expression() {
        for k in -2000..400 {
            let x = f64::from(k) * 0.0625;
            assert_eq!(
                exp_minus_one(x).to_bits(),
                (x.det_exp() - 1.0).to_bits(),
                "{x}"
            );
        }
        for x in [
            -40.0,
            -39.999_999,
            -40.000_001,
            -745.0,
            -1e300,
            f64::NEG_INFINITY,
        ] {
            assert_eq!(
                exp_minus_one(x).to_bits(),
                (x.det_exp() - 1.0).to_bits(),
                "{x}"
            );
        }
    }
}
