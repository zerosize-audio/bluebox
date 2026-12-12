//! The feedback/autotune comparator: an LMV331 comparing the average of the two I/V
//! converter outputs (100 k each) with 2.5 V (49.9 k / 49.9 k from +5 V), with 2 M of
//! positive feedback from its open-collector output (1.5 k pull-up to 3.3 V) to the
//! non-inverting input. Its output goes to a DSP capture timer, so the model emits
//! time-stamped edges.
//!
//! LMV331 figures (TI SLCS136): V_IO 1.7 mV typ / 7 mV max, I_IB 25 nA typ at 5 V,
//! t_PHL 600 ns at 10 mV overdrive and 200 ns at 100 mV, t_PLH 450 / 300 ns.

use crate::physics::{BOLTZMANN, sample_sigma};
use crate::rng::Rng;
use crate::tolerance::Draw;

/// A logic edge with an absolute time stamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogicEdge {
    /// Time, seconds since the start of the simulation.
    pub time: f64,
    /// New level.
    pub high: bool,
}

impl LogicEdge {
    /// Convenience constructor.
    #[must_use]
    pub const fn new(time: f64, high: bool) -> Self {
        Self { time, high }
    }
}

/// Drawn comparator parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComparatorParams {
    /// Input resistors from the two I/V outputs (100 k), Ω.
    pub r_in: (f64, f64),
    /// Hysteresis resistor (2 M), Ω.
    pub r_fb: f64,
    /// Reference divider (49.9 k 1 % each), Ω, and its supply (+5 V analog), V.
    pub r_ref: (f64, f64),
    /// See `r_ref`.
    pub v_ref_supply: f64,
    /// Input offset voltage, V.
    pub vos: f64,
    /// Input bias current (out of the inputs), A.
    pub i_bias: f64,
    /// Output levels (low: saturated output; high: pull-up rail), V.
    pub v_out: (f64, f64),
}

impl ComparatorParams {
    /// Draws a unit.
    #[must_use]
    pub fn draw(d: &mut Draw) -> Self {
        Self {
            r_in: (d.passive(100e3, 0.05), d.passive(100e3, 0.05)),
            r_fb: d.passive(2e6, 0.05),
            r_ref: (d.passive(49.9e3, 0.01), d.passive(49.9e3, 0.01)),
            v_ref_supply: d.supply(5.0, 0.04),
            vos: d.signed_typ(1.7e-3, 7e-3),
            i_bias: d.relative(25e-9, 0.3, None),
            v_out: (0.15, d.supply(3.3, 0.03)),
        }
    }

    /// Thevenin resistance seen by the non-inverting input, Ω.
    #[must_use]
    pub fn r_plus(&self) -> f64 {
        1.0 / (1.0 / self.r_in.0 + 1.0 / self.r_in.1 + 1.0 / self.r_fb)
    }

    /// Non-inverting input voltage for I/V outputs `a`, `b` and output level `out`.
    #[must_use]
    pub fn v_plus(&self, a: f64, b: f64, out: f64) -> f64 {
        (a / self.r_in.0 + b / self.r_in.1 + out / self.r_fb) * self.r_plus()
    }

    /// Inverting input voltage (reference divider), V.
    #[must_use]
    pub fn v_minus(&self) -> f64 {
        let (top, bot) = self.r_ref;
        self.v_ref_supply * bot / (top + bot)
    }

    /// Propagation delay for output `rising` at input overdrive `od` (V).
    #[must_use]
    pub fn delay(&self, rising: bool, od: f64) -> f64 {
        // Fit t = a + b/√od through the data sheet's 10 mV and 100 mV points.
        let x = 1.0 / od.clamp(1e-3, 1.0).sqrt();
        if rising {
            // Plus the 1.5 k pull-up charging ~15 pF to the DSP input threshold.
            231e-9 + 21.9e-9 * x + 16e-9
        } else {
            15e-9 + 58.5e-9 * x
        }
    }
}

/// Comparator state.
#[derive(Debug, Clone)]
pub struct Comparator {
    p: ComparatorParams,
    high: bool,
    d_prev: f64,
    rng: Rng,
    sigma: f64,
    h: f64,
}

impl Comparator {
    /// A comparator at sample rate `fs` and temperature `t_k`, with input noise if
    /// `noise` is given.
    #[must_use]
    pub fn new(p: ComparatorParams, fs: f64, t_k: f64, noise: Option<u64>) -> Self {
        // Thermal noise of the input network plus the LMV331's input noise (≈ 50 nV/√Hz
        // assumed; not specified), in the comparator's ≈1 MHz input bandwidth.
        let psd = 4.0 * BOLTZMANN * t_k * p.r_plus() + (50e-9f64).powi(2);
        Self {
            p,
            high: false,
            d_prev: f64::NAN,
            rng: Rng::stream(noise.unwrap_or(0), "comparator"),
            sigma: if noise.is_some() {
                sample_sigma(psd, fs.min(2e6))
            } else {
                0.0
            },
            h: 1.0 / fs,
        }
    }

    /// Drawn parameters.
    #[must_use]
    pub const fn params(&self) -> &ComparatorParams {
        &self.p
    }

    /// Present output level.
    #[must_use]
    pub const fn output(&self) -> bool {
        self.high
    }

    /// Processes the sample ending at time `t_end` with I/V outputs `a`, `b`; pushes
    /// an edge if the output switches.
    pub fn step(&mut self, t_end: f64, a: f64, b: f64, edges: &mut Vec<LogicEdge>) {
        let out = if self.high {
            self.p.v_out.1
        } else {
            self.p.v_out.0
        };
        let noise = if self.sigma > 0.0 {
            self.sigma * self.rng.gaussian()
        } else {
            0.0
        };
        // Bias current out of IN+ through its source resistance shifts its voltage down.
        let d = self.p.v_plus(a, b, out)
            - self.p.i_bias * self.p.r_plus()
            - self.p.v_minus()
            - self.p.vos
            + noise;
        let prev = if self.d_prev.is_nan() { d } else { self.d_prev };
        let switch = if self.high { d < 0.0 } else { d > 0.0 };
        if switch {
            let frac = if (prev - d).abs() > 0.0 {
                (prev / (prev - d)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let t_cross = t_end - self.h + frac * self.h;
            self.high = !self.high;
            edges.push(LogicEdge::new(
                t_cross + self.p.delay(self.high, d.abs()),
                self.high,
            ));
            // Re-reference to the new output level (the hysteresis step).
            let new_out = if self.high {
                self.p.v_out.1
            } else {
                self.p.v_out.0
            };
            self.d_prev = d + (new_out - out) / self.p.r_fb * self.p.r_plus();
        } else {
            self.d_prev = d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tolerance::Tolerances;

    #[test]
    fn hysteresis_window() {
        let mut d = Draw::new(Rng::new(1), Tolerances::nominal());
        let p = ComparatorParams::draw(&mut d);
        let mut c = Comparator::new(p, 384_000.0, 300.0, None);
        let mut edges = Vec::new();
        let h = 1.0 / 384_000.0;
        // Slow triangle on both inputs, 2.3 → 2.7 → 2.3 V.
        let n = 4000;
        let mut up_at = None;
        let mut down_at = None;
        for i in 0..2 * n {
            let x = f64::from(if i < n { i } else { 2 * n - i }) / f64::from(n);
            let v = 0.4f64.mul_add(x, 2.3);
            let before = edges.len();
            c.step(f64::from(i + 1) * h, v, v, &mut edges);
            if edges.len() > before {
                if c.output() {
                    up_at = Some(v);
                } else {
                    down_at = Some(v);
                }
            }
        }
        let (u, dn) = (up_at.expect("rising edge"), down_at.expect("falling edge"));
        // Thresholds: v_in such that v+ = 2.5 V with the output at 0.15 V / 3.3 V.
        let rp = p.r_plus();
        let up_want = (2.5 / rp - 0.15 / p.r_fb) / (2.0 / 100e3);
        let dn_want = (2.5 / rp - 3.3 / p.r_fb) / (2.0 / 100e3);
        assert!((u - up_want).abs() < 2e-3, "{u} vs {up_want}");
        assert!((dn - dn_want).abs() < 2e-3, "{dn} vs {dn_want}");
        assert!(u - dn > 0.07, "hysteresis {}", u - dn);
    }
}
