//! Output VCA: the external coupling network from the filter-output pin into the
//! gain-set (current) input, the linear-control current-mode VCA, and the pan stage
//! that splits the output current between pins 26 and 27.
//!
//! Evidence (CEM3396 / AS3397): the VCA input is a current set by the external
//! resistance at the gain-set pin (AS3397: ±150 µA at 4.7 k, ±400 µA at 0 Ω, which
//! implies ≈2.8 k on chip); the linear control gives 90 dB attenuation at 0–0.15 V and
//! full gain at 4.5 V; control feedthrough 0.3 µA typ, 2 µA max; S/N −96 dB. The output
//! is a current with compliance from −0.2 V to Vcc − 1.2 V. The core's current gain at
//! full control is not specified anywhere; see [`VcaParams::g_max`].
//!
//! The VCA core is modelled as a predistorted (diode-linearised) current multiplier:
//! exactly linear while the input current stays inside the linearising diodes' bias,
//! limiting beyond it, with an emitter-area mismatch giving a small even-order term.

use crate::physics::{
    ELEMENTARY_CHARGE, T_REF_CURTIS, logistic, sample_sigma, softplus, thermal_voltage,
};
use crate::precision::Precision;
use crate::tolerance::Draw;

/// Drawn VCA parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VcaParams {
    /// Coupling capacitor (10 µF electrolytic, ±20 %), F.
    pub c_couple: f64,
    /// Series resistor (4.7 k), Ω.
    pub r_couple: f64,
    /// On-chip resistance of the gain-set input, Ω.
    pub r_pin: f64,
    /// DC level of the gain-set input, V.
    pub v_pin: f64,
    /// Linear input range (linearising-diode bias), A.
    pub i_lin: f64,
    /// Output current per input current at full gain (the current gain of the core).
    pub g_max: f64,
    /// Emitter-area mismatch of the linearising pair (as an offset in atanh units).
    pub mismatch: f64,
    /// Control onset and full-gain voltages, V.
    pub v_onset: f64,
    /// See `v_onset`.
    pub v_full: f64,
    /// Control feedthrough at full gain (DC output current step), A.
    pub feedthrough: f64,
    /// Residual signal feedthrough at zero gain (relative).
    pub floor: f64,
    /// Pan stage centre voltage, V, and its slope in units of V_T at 20 °C.
    pub pan_center: f64,
    /// See `pan_center`.
    pub pan_slope: f64,
    /// Equivalent core current for output shot noise at full gain, A.
    pub i_noise: f64,
}

impl VcaParams {
    /// Draws a unit.
    #[must_use]
    pub fn draw(d: &mut Draw) -> Self {
        let vt0 = thermal_voltage(T_REF_CURTIS);
        Self {
            c_couple: d.passive(10e-6, 0.2),
            r_couple: d.passive(4.7e3, 0.05),
            r_pin: d.relative(2.8e3, 0.08, Some(0.2)),
            // ASSUMPTION: gain-set input DC level as the CEM3396 gain-set pin (+1.3 V).
            v_pin: d.relative(1.3, 0.05, None),
            // ASSUMPTION: linear range set by the 400 µA maximum output current.
            i_lin: d.relative(450e-6, 0.08, None),
            // ASSUMPTION: the core's current gain at full control is 0.5. No data sheet
            // gives it. The AS3397's two figures (±150 µA at 4.7 k, ±400 µA at 0 Ω) fix
            // only the on-chip resistance (2.8 k) and the product of filter-output swing
            // and gain (1.13 V); with the CEM3396's 2.6 V p-p full-scale swing and a
            // resonant overshoot of ≈ +5 dB on a full-level pulse at mid resonance they
            // give 0.49. Unity gain (the earlier assumption) made the factory programs
            // overload the codec's ADC1 by up to 5 dB, which the real instrument, whose
            // panel clip LED watches ADC1, does not do; with 0.5 the hottest of bank 1
            // programs 1–8 (program 1's right voice) peaks at −0.4 dBFS.
            // Not drawn (spread unknown), so every seed keeps its other components.
            g_max: 0.5,
            mismatch: d.offset(0.01, None),
            v_onset: 0.30 + d.offset(0.04, Some(0.1)),
            v_full: d.relative(4.5, 0.03, Some(0.11)),
            feedthrough: d.signed_typ(0.3e-6, 2e-6),
            floor: 1e-5,
            pan_center: 2.33 + d.offset(0.05, None),
            // 0.15 V → 99 % to VCA_L, 4.5 V → 99 % to VCA_R.
            pan_slope: 4.6 / (2.33 - 0.15) * vt0,
            // −96 dB re a full-scale output (a 2.6 V p-p square through 7.5 k at current
            // gain 0.5: ≈ 87 µA, ≈ 53 µA rms for a sine of that peak) in 20 kHz ⇒
            // 6 pA/√Hz ⇒ 2qI with I ≈ 112 µA.
            i_noise: 112e-6,
        }
    }
}

/// VCA output currents.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VcaOut {
    /// Current out of pin 26 (VCA_L), A.
    pub left: f64,
    /// Current out of pin 27 (VCA_R), A.
    pub right: f64,
    /// Input current into the gain-set pin, A.
    pub input: f64,
}

/// The VCA with its coupling network.
#[derive(Debug, Clone)]
pub struct Vca {
    p: VcaParams,
    vt: f64,
    decay: f64,
    v_c: f64,
    gain_key: u64,
    gain: f64,
    pan_key: u64,
    pan_l: f64,
    norm: f64,
    sigma: f64,
    /// `tanh(mismatch)`: the core's output at zero input.
    core_zero: f64,
    precision: Precision,
}

impl Vca {
    /// A VCA at sample rate `fs`, chip temperature `t_k`; `noise` enables shot noise.
    #[must_use]
    pub fn new(p: VcaParams, fs: f64, t_k: f64, noise: bool) -> Self {
        let tau = p.c_couple * (p.r_couple + p.r_pin);
        let mut v = Self {
            p,
            vt: thermal_voltage(t_k),
            decay: (-1.0 / (fs * tau)).exp(),
            // Start with the coupling capacitor charged to the quiescent difference.
            v_c: 2.6 - p.v_pin,
            gain_key: u64::MAX,
            gain: 0.0,
            pan_key: u64::MAX,
            pan_l: 1.0,
            norm: 1.0,
            sigma: if noise {
                sample_sigma(2.0 * ELEMENTARY_CHARGE, fs)
            } else {
                0.0
            },
            core_zero: p.mismatch.tanh(),
            precision: Precision::Reference,
        };
        v.norm = 1.0 / v.raw_gain(5.0);
        v
    }

    /// Sets the chip temperature.
    pub fn set_temperature(&mut self, t_k: f64) {
        self.vt = thermal_voltage(t_k);
        self.norm = 1.0;
        self.norm = 1.0 / self.raw_gain(5.0);
        self.gain_key = u64::MAX;
        self.pan_key = u64::MAX;
    }

    /// Selects the numerics (see [`Precision`]); the reference by default.
    pub const fn set_precision(&mut self, precision: Precision) {
        self.precision = precision;
    }

    /// Drawn parameters.
    #[must_use]
    pub const fn params(&self) -> &VcaParams {
        &self.p
    }

    fn raw_gain(&self, v: f64) -> f64 {
        let p = &self.p;
        let x = self.vt * softplus((v - p.v_onset) / self.vt) / (p.v_full - p.v_onset);
        self.norm * x / x.powi(16).ln_1p().mul_add(1.0 / 16.0, 0.0).exp()
    }

    /// Current gain at control voltage `v` (0..≈1).
    #[must_use]
    pub fn gain(&self, v: f64) -> f64 {
        self.raw_gain(v) + self.p.floor
    }

    /// Advances one sample with filter-output pin voltage `v_in`, gain CV `v_gain`, pan
    /// CV `v_pan` and a unit noise sample `z`.
    pub fn step(&mut self, v_in: f64, v_gain: f64, v_pan: f64, z: f64) -> VcaOut {
        if v_gain.to_bits() != self.gain_key {
            self.gain_key = v_gain.to_bits();
            self.gain = self.gain(v_gain);
        }
        if v_pan.to_bits() != self.pan_key {
            self.pan_key = v_pan.to_bits();
            self.pan_l = logistic(-(v_pan - self.p.pan_center) * self.p.pan_slope / self.vt);
        }
        let p = &self.p;
        let r = p.r_couple + p.r_pin;
        let target = v_in - p.v_pin;
        let i_in = (target - self.v_c) / r;
        // Coupling capacitor: exact first-order response to the held input.
        self.v_c = target + (self.v_c - target) * self.decay;
        // Predistorted multiplier core.
        let x = i_in / p.i_lin;
        let xs = x / x.abs().powi(6).ln_1p().mul_add(1.0 / 6.0, 0.0).exp();
        let a = xs * 0.999_999;
        let core = if self.precision == Precision::Fast {
            // tanh(atanh(a) + m) = (a + tanh m)/(1 + a·tanh m), without the two
            // transcendental calls.
            (a + self.core_zero) / a.mul_add(self.core_zero, 1.0) - self.core_zero
        } else {
            (a.atanh() + p.mismatch).tanh() - self.core_zero
        };
        let mut i_out = (p.i_lin * p.g_max).mul_add(core, p.feedthrough) * self.gain;
        if self.sigma > 0.0 {
            i_out += z * self.sigma * (p.i_noise * self.gain + 5e-6).sqrt();
        }
        VcaOut {
            left: i_out * self.pan_l,
            right: i_out * (1.0 - self.pan_l),
            input: i_in,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::tolerance::Tolerances;

    fn vca() -> Vca {
        let mut d = Draw::new(Rng::new(4), Tolerances::nominal());
        Vca::new(VcaParams::draw(&mut d), 384_000.0, T_REF_CURTIS, false)
    }

    #[test]
    fn gain_law() {
        let v = vca();
        assert!((v.gain(5.0) - 1.0).abs() < 1e-4);
        assert!(20.0 * v.gain(0.15).log10() < -88.0, "{}", v.gain(0.15));
        let mid = v.gain(2.4) / v.gain(4.0);
        let lin = (2.4 - 0.3) / (4.0 - 0.3);
        assert!((mid / lin - 1.0).abs() < 0.02, "{mid} vs {lin}");
    }

    #[test]
    fn pan_at_zero_volts_routes_to_pin_26() {
        let mut v = vca();
        let o = v.step(2.0, 5.0, 0.0, 0.0);
        assert!(o.right.abs() < 0.01 * o.left.abs(), "{o:?}");
    }
}
