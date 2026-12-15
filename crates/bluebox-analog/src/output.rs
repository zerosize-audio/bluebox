//! Off-chip return path: the I/V converter on the chip's current output, the unity
//! inverter, and the RC network in front of the codec's differential ADC input.
//!
//! Both op-amps are TLC2272 (TI data sheet SLOS190: GBW 2.25 MHz and slew rate
//! 3.6 V/µs at ±5 V, A_VD 35 V/mV, V_IO 300 µV typ / 2.5 mV max, C_i 8 pF, e_n 50 nV/√Hz
//! at 10 Hz and 9 nV/√Hz at 1 kHz, rail-to-rail output). Each is modelled as a
//! single-pole transconductance stage driving its compensation capacitor, whose input
//! pair saturates (slew limiting: `ẏ = SR·tanh(ω_t·v_d/SR)`), followed by a
//! rail-limited output.
//!
//! As long as the input pairs stay linear and the outputs stay off the rails, the
//! six-state network is linear and is advanced with its exact discretisation
//! (`linalg::Discretised`, first-order hold on the chip current). The few samples that
//! violate those conditions are re-integrated with sub-stepped backward Euler on the
//! nonlinear equations.

use crate::linalg::{Discretised, Matrix};
use crate::physics::{logistic, sample_sigma, softplus, thermal_current_psd};
use crate::precision::Precision;
use crate::rng::{FlickerNoise, Rng, Ziggurat};
use crate::tolerance::Draw;

/// Default θ of the nonlinear fallback (see [`OutputStage::set_theta`]).
pub const THETA_DEFAULT: f64 = 0.55;

const N: usize = 6;
const M: usize = 6;
// State indices.
const N1: usize = 0;
const O1: usize = 1;
const N2: usize = 2;
const O2: usize = 3;
const P: usize = 4;
const NN: usize = 5;
// Input indices.
const I_CHIP: usize = 0;
const V_BIAS: usize = 1;
const E1: usize = 2;
const I_RF: usize = 3;
const E2: usize = 4;
const I_R2: usize = 5;

/// One op-amp's drawn parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpAmp {
    /// Unity-gain bandwidth, rad/s.
    pub omega_t: f64,
    /// Open-loop DC gain.
    pub a0: f64,
    /// Slew rate, V/s.
    pub slew: f64,
    /// Input offset voltage, V.
    pub vos: f64,
    /// Input capacitance, F.
    pub c_in: f64,
    /// Output swing limits (low, high), V.
    pub rails: (f64, f64),
}

impl OpAmp {
    /// A TLC2272 section on ±5 V rails.
    #[must_use]
    pub fn tlc2272(d: &mut Draw, v_pos: f64, v_neg: f64) -> Self {
        Self {
            omega_t: std::f64::consts::TAU * d.relative(2.25e6, 0.1, Some(0.3)),
            a0: d.relative(35e3, 0.3, Some(0.6)),
            slew: d.relative(3.6e6, 0.1, Some(0.3)),
            vos: d.signed_typ(300e-6, 2.5e-3),
            c_in: 8e-12,
            // Data sheet V_OH ≈ V+ − 0.15 V, V_OL ≈ V− + 0.15 V at a few hundred µA.
            rails: (v_neg + 0.15, v_pos - 0.15),
        }
    }

    #[inline]
    fn sat(&self, v: f64) -> f64 {
        const W: f64 = 0.02;
        let (lo, hi) = self.rails;
        let (a, b) = ((v - hi) / W, (lo - v) / W);
        // For a, b < -45: W·e^-45 ≈ 5.7e-22 V, strictly below half an ULP of any
        // non-tiny op-amp output voltage, so `v - 0 + 0` is bit-identical to `v`.
        if a < -45.0 && b < -45.0 && v.abs() > 1e-4 {
            return v;
        }
        v - W * softplus(a) + W * softplus(b)
    }

    /// Soft rail limit and its slope.
    fn sat_d(&self, v: f64) -> (f64, f64) {
        const W: f64 = 0.02;
        let (lo, hi) = self.rails;
        let (a, b) = ((v - hi) / W, (lo - v) / W);
        (
            v - W * softplus(a) + W * softplus(b),
            1.0 - logistic(a) - logistic(b),
        )
    }
}

/// Drawn component values of the return path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutputParams {
    /// I/V feedback resistor (8.2 k, 5 %), Ω.
    pub rf: f64,
    /// I/V feedback capacitor (150 pF), F.
    pub cf: f64,
    /// Capacitance on the I/V summing node besides the op-amp input (chip output pin,
    /// trace), F.
    pub c_node: f64,
    /// Inverter input/feedback resistors (5.76 k 1 %) and the 750 k to ground, Ω.
    pub r_inv: (f64, f64, f64),
    /// Series resistors into the ADC (237 Ω 1 %), Ω.
    pub r_adc: (f64, f64),
    /// Differential (100 pF) and per-leg (1000 pF) ADC input capacitors, F.
    pub c_adc: (f64, f64, f64),
    /// I/V op-amp.
    pub u_iv: OpAmp,
    /// Inverter op-amp.
    pub u_inv: OpAmp,
    /// Op-amp bias (codec FILTR reference), V.
    pub v_bias: f64,
}

impl OutputParams {
    /// Draws a unit.
    #[must_use]
    pub fn draw(d: &mut Draw, v_bias: f64, v_pos: f64, v_neg: f64) -> Self {
        Self {
            rf: d.passive(8.2e3, 0.05),
            cf: d.passive(150e-12, 0.05),
            c_node: d.passive(7e-12, 0.3),
            r_inv: (
                d.passive(5.76e3, 0.01),
                d.passive(5.76e3, 0.01),
                d.passive(750e3, 0.05),
            ),
            r_adc: (d.passive(237.0, 0.01), d.passive(237.0, 0.01)),
            c_adc: (
                d.passive(100e-12, 0.1),
                d.passive(1000e-12, 0.1),
                d.passive(1000e-12, 0.1),
            ),
            u_iv: OpAmp::tlc2272(d, v_pos, v_neg),
            u_inv: OpAmp::tlc2272(d, v_pos, v_neg),
            v_bias,
        }
    }

    /// Mass matrix `Mₘ`, and `K`, `L` of `Mₘ ẋ = K x + L u` (linear regime).
    fn system(&self) -> (Matrix, Matrix, Matrix) {
        let mut mm = Matrix::zeros(N, N);
        let mut k = Matrix::zeros(N, N);
        let mut l = Matrix::zeros(N, M);
        let (r1, r2, r3) = self.r_inv;
        let (cd, cp, cn) = self.c_adc;
        // I/V summing node.
        mm[(N1, N1)] = self.c_node + self.u_iv.c_in + self.cf;
        mm[(N1, O1)] = -self.cf;
        k[(N1, N1)] = -1.0 / self.rf;
        k[(N1, O1)] = 1.0 / self.rf;
        l[(N1, I_CHIP)] = 1.0;
        l[(N1, I_RF)] = 1.0;
        // I/V op-amp: ẏ = ωp (A0 (v+ − v−) − y).
        let wp1 = self.u_iv.omega_t / self.u_iv.a0;
        mm[(O1, O1)] = 1.0;
        k[(O1, N1)] = -self.u_iv.omega_t;
        k[(O1, O1)] = -wp1;
        l[(O1, V_BIAS)] = self.u_iv.omega_t;
        l[(O1, E1)] = self.u_iv.omega_t;
        // Inverter summing node.
        mm[(N2, N2)] = self.u_inv.c_in + 2e-12;
        k[(N2, O1)] = 1.0 / r1;
        k[(N2, O2)] = 1.0 / r2;
        k[(N2, N2)] = -(1.0 / r1 + 1.0 / r2 + 1.0 / r3);
        l[(N2, I_R2)] = 1.0;
        let wp2 = self.u_inv.omega_t / self.u_inv.a0;
        mm[(O2, O2)] = 1.0;
        k[(O2, N2)] = -self.u_inv.omega_t;
        k[(O2, O2)] = -wp2;
        l[(O2, V_BIAS)] = self.u_inv.omega_t;
        l[(O2, E2)] = self.u_inv.omega_t;
        // ADC input RC: + leg from the inverter, − leg from the I/V output.
        mm[(P, P)] = cp + cd;
        mm[(P, NN)] = -cd;
        k[(P, P)] = -1.0 / self.r_adc.0;
        k[(P, O2)] = 1.0 / self.r_adc.0;
        mm[(NN, NN)] = cn + cd;
        mm[(NN, P)] = -cd;
        k[(NN, NN)] = -1.0 / self.r_adc.1;
        k[(NN, O1)] = 1.0 / self.r_adc.1;
        (mm, k, l)
    }
}

/// One output sample.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OutputSample {
    /// Differential voltage at the codec ADC pins (ADC+ − ADC−), V.
    pub adc_diff: f64,
    /// I/V converter output (feeds the comparator), V.
    pub v_iv: f64,
}

/// The return path's state and its exact discretisation.
#[derive(Debug, Clone)]
pub struct OutputStage {
    p: OutputParams,
    /// Transition matrix, column-major (`phi_t[j][i] = Φ[i][j]`).
    phi_t: [[f64; N]; N],
    /// Zero-order input matrix, column-major (`g0_t[j][i] = Γ₀[i][j]`).
    g0_t: [[f64; N]; M],
    g1_chip: [f64; N],
    /// Precomputed constant DC input drive `Γ₀[:, V_BIAS]·v_bias + Γ₀[:, E1]·vos1 + Γ₀[:, E2]·vos2`.
    g0_const: [f64; N],
    /// Precomputed linear-regime thresholds for [`Precision::Fast`].
    iv_vref: f64,
    inv_vref: f64,
    iv_vd_lim: f64,
    inv_vd_lim: f64,
    iv_rails_ok: (f64, f64),
    inv_rails_ok: (f64, f64),
    iv_rails_sat_bypass: (f64, f64),
    prev_linear_ok: bool,
    precision: Precision,
    x: [f64; N],
    u_chip: f64,
    h: f64,
    n_e1: FlickerNoise,
    n_e2: FlickerNoise,
    s_rf: f64,
    s_r2: f64,
    noise_rng: Rng,
    /// Noise inputs `[e1, i_rf, e2, i_r2]` drawn ahead for a block, and the next one.
    noise: Vec<[f64; 4]>,
    noise_next: usize,
    /// Mass matrix inverse, for the nonlinear fallback.
    m_inv: [[f64; N]; N],
    k: Matrix,
    l: Matrix,
    nonlinear_steps: u64,
    /// θ of the nonlinear fallback's sub-steps.
    theta: f64,
}

impl OutputStage {
    /// Builds the stage for sample rate `fs` at ambient `t_k`; `noise` enables the
    /// op-amp and resistor noise.
    ///
    /// # Panics
    ///
    /// Panics if the drawn network is singular (non-physical component values).
    #[must_use]
    pub fn new(p: OutputParams, fs: f64, t_k: f64, noise: Option<u64>) -> Self {
        let h = 1.0 / fs;
        let (mm, k, l) = p.system();
        let m_inv_m = mm
            .solve(&Matrix::identity(N))
            .expect("mass matrix is regular");
        let a = m_inv_m.mul(&k);
        let m_inv = std::array::from_fn(|i| std::array::from_fn(|j| m_inv_m[(i, j)]));
        let b = m_inv_m.mul(&l);
        let d = Discretised::new(&a, &b, h);
        let phi_t = std::array::from_fn(|j| std::array::from_fn(|i| d.phi[(i, j)]));
        let g0_t = std::array::from_fn(|j| std::array::from_fn(|i| d.gamma0[(i, j)]));
        let g1_chip = std::array::from_fn(|i| d.gamma1[(i, I_CHIP)]);
        // TLC2272: 9 nV/√Hz white, 50 nV/√Hz at 10 Hz ⇒ 1/f corner ≈ 300 Hz.
        let en2 = 9e-9f64.powi(2);
        let (n_e1, n_e2, s_rf, s_r2, noise_rng) = match noise {
            Some(seed) => (
                FlickerNoise::new(Rng::stream(seed, "out.e1"), en2, 300.0, fs),
                FlickerNoise::new(Rng::stream(seed, "out.e2"), en2, 300.0, fs),
                sample_sigma(thermal_current_psd(p.rf, t_k), fs),
                sample_sigma(
                    thermal_current_psd(p.r_inv.0, t_k)
                        + thermal_current_psd(p.r_inv.1, t_k)
                        + thermal_current_psd(p.r_inv.2, t_k),
                    fs,
                ),
                Rng::stream(seed, "out.r"),
            ),
            None => (
                FlickerNoise::silent(),
                FlickerNoise::silent(),
                0.0,
                0.0,
                Rng::new(0),
            ),
        };
        let g0_const = std::array::from_fn(|i| {
            g0_t[V_BIAS][i] * p.v_bias + g0_t[E1][i] * p.u_iv.vos + g0_t[E2][i] * p.u_inv.vos
        });
        let iv_vref = p.v_bias + p.u_iv.vos;
        let inv_vref = p.v_bias + p.u_inv.vos;
        let iv_vd_lim = 0.2 * p.u_iv.slew / p.u_iv.omega_t;
        let inv_vd_lim = 0.2 * p.u_inv.slew / p.u_inv.omega_t;
        let iv_rails_ok = (p.u_iv.rails.0 + 0.1, p.u_iv.rails.1 - 0.1);
        let inv_rails_ok = (p.u_inv.rails.0 + 0.1, p.u_inv.rails.1 - 0.1);
        let iv_rails_sat_bypass = (p.u_iv.rails.0 + 0.9, p.u_iv.rails.1 - 0.9);
        let mut s = Self {
            p,
            phi_t,
            g0_t,
            g1_chip,
            g0_const,
            iv_vref,
            inv_vref,
            iv_vd_lim,
            inv_vd_lim,
            iv_rails_ok,
            inv_rails_ok,
            iv_rails_sat_bypass,
            prev_linear_ok: false,
            precision: Precision::Reference,
            x: [0.0; N],
            u_chip: 0.0,
            h,
            n_e1,
            n_e2,
            s_rf,
            s_r2,
            noise_rng,
            noise: Vec::new(),
            noise_next: 0,
            m_inv,
            k,
            l,
            nonlinear_steps: 0,
            theta: THETA_DEFAULT,
        };
        s.x = s.dc_state(0.0);
        s
    }

    /// Drawn parameters.
    #[must_use]
    pub const fn params(&self) -> &OutputParams {
        &self.p
    }

    /// Selects the numerics (see [`Precision`]); the reference by default.
    pub const fn set_precision(&mut self, precision: Precision) {
        self.precision = precision;
        self.prev_linear_ok = false;
    }

    /// Sets θ of the nonlinear fallback's four sub-steps per sample: 1 is backward Euler
    /// (the earlier numerics, first order), [`THETA_DEFAULT`] the default.
    ///
    /// A slewing or clipping op-amp is a sharp nonlinearity; backward Euler's first-order
    /// error on it, switched in and out sample by sample, folds into the audio band (a
    /// saw driven 12 dB into the VCA's output limit: −66 dBc after the codec's
    /// decimation, against −100 dBc with θ = 0.55). θ slightly above ½ is second order
    /// to within 0.05·h and still damps the stiff op-amp poles (the trapezoidal rule,
    /// θ = ½, would leave them ringing).
    pub const fn set_theta(&mut self, theta: f64) {
        self.theta = theta;
    }

    /// Number of samples that needed the nonlinear (slewing or clipping) solver.
    #[must_use]
    pub const fn nonlinear_steps(&self) -> u64 {
        self.nonlinear_steps
    }

    /// DC operating point for a constant chip current (no noise).
    fn dc_state(&self, i_chip: f64) -> [f64; N] {
        let mut u = Matrix::zeros(M, 1);
        u[(I_CHIP, 0)] = i_chip;
        u[(V_BIAS, 0)] = self.p.v_bias;
        u[(E1, 0)] = self.p.u_iv.vos;
        u[(E2, 0)] = self.p.u_inv.vos;
        let rhs = self.l.mul(&u).scaled(-1.0);
        let x = self.k.solve(&rhs).expect("network has a DC solution");
        std::array::from_fn(|i| x[(i, 0)])
    }

    /// Draws the noise of the next `n` samples ahead in one pass: the same values the
    /// samples would draw one by one, provided the previous batch has been used up.
    pub fn prepare_noise(&mut self, n: usize) {
        self.prepare_noise_with(n, |_, _| {});
    }

    /// [`OutputStage::prepare_noise`], calling `also(i, tables)` for every sample so a
    /// caller can draw its own streams in the same loop (independent generators then
    /// run side by side instead of one after the other).
    pub(crate) fn prepare_noise_with(&mut self, n: usize, mut also: impl FnMut(usize, &Ziggurat)) {
        let zig = crate::rng::ziggurat();
        let (s_rf, s_r2) = (self.s_rf, self.s_r2);
        self.noise.clear();
        self.noise.reserve(n);
        for i in 0..n {
            also(i, zig);
            // Each generator in the order `step` draws: e1, i_rf, e2, i_r2.
            let e1 = self.n_e1.sample_in(zig);
            let rf = s_rf
                * if s_rf > 0.0 {
                    self.noise_rng.gaussian_in(zig)
                } else {
                    0.0
                };
            let e2 = self.n_e2.sample_in(zig);
            let r2 = s_r2
                * if s_r2 > 0.0 {
                    self.noise_rng.gaussian_in(zig)
                } else {
                    0.0
                };
            self.noise.push([e1, rf, e2, r2]);
        }
        self.noise_next = 0;
    }

    /// Clears any buffered op-amp/resistor noise for [`crate::precision::Precision::Fast`],
    /// where [`OutputStage::step_fast`] skips `-130 dBFS` output-stage noise draws.
    #[inline]
    pub(crate) fn clear_noise(&mut self) {
        self.noise.clear();
        self.noise_next = 0;
    }

    /// One resistor-noise current of rms `s`, as `step` draws it.
    #[inline]
    fn draw_resistor(&mut self, s: f64) -> f64 {
        s * if s > 0.0 {
            self.noise_rng.gaussian()
        } else {
            0.0
        }
    }

    /// The noise inputs of this sample: drawn ahead by [`OutputStage::prepare_noise`],
    /// or now.
    #[inline]
    fn next_noise(&mut self) -> [f64; 4] {
        if let Some(&z) = self.noise.get(self.noise_next) {
            self.noise_next += 1;
            z
        } else {
            let e1 = self.n_e1.sample();
            let rf = self.draw_resistor(self.s_rf);
            let e2 = self.n_e2.sample();
            let r2 = self.draw_resistor(self.s_r2);
            [e1, rf, e2, r2]
        }
    }

    #[inline]
    fn linear_ok_fast(&self, x: &[f64; N]) -> bool {
        (self.iv_vref - x[N1]).abs() < self.iv_vd_lim
            && x[O1] > self.iv_rails_ok.0
            && x[O1] < self.iv_rails_ok.1
            && (self.inv_vref - x[N2]).abs() < self.inv_vd_lim
            && x[O2] > self.inv_rails_ok.0
            && x[O2] < self.inv_rails_ok.1
    }

    #[inline]
    #[allow(clippy::too_many_lines)]
    fn step_fast(&mut self, i_chip: f64) -> OutputSample {
        let u0 = self.u_chip;
        let du = i_chip - u0;
        let mut nx: [f64; N];
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{
                vdupq_n_f64, vfmaq_f64, vfmaq_laneq_f64, vld1q_f64, vst1q_f64,
            };
            let pt = &self.phi_t;
            let g0 = &self.g0_t[I_CHIP];
            let g1 = &self.g1_chip;
            let gc = &self.g0_const;
            // SAFETY: NEON (`float64x2_t`) is mandatory on aarch64; `N == 6`.
            unsafe {
                let x01 = vld1q_f64(self.x.as_ptr());
                let x23 = vld1q_f64(self.x.as_ptr().add(2));
                let x45 = vld1q_f64(self.x.as_ptr().add(4));
                let vu0 = vdupq_n_f64(u0);
                let vdu = vdupq_n_f64(du);
                let mut n01 = vfmaq_f64(
                    vfmaq_f64(vld1q_f64(gc.as_ptr()), vld1q_f64(g0.as_ptr()), vu0),
                    vld1q_f64(g1.as_ptr()),
                    vdu,
                );
                let mut n23 = vfmaq_f64(
                    vfmaq_f64(
                        vld1q_f64(gc.as_ptr().add(2)),
                        vld1q_f64(g0.as_ptr().add(2)),
                        vu0,
                    ),
                    vld1q_f64(g1.as_ptr().add(2)),
                    vdu,
                );
                let mut n45 = vfmaq_f64(
                    vfmaq_f64(
                        vld1q_f64(gc.as_ptr().add(4)),
                        vld1q_f64(g0.as_ptr().add(4)),
                        vu0,
                    ),
                    vld1q_f64(g1.as_ptr().add(4)),
                    vdu,
                );
                n01 = vfmaq_laneq_f64::<0>(n01, vld1q_f64(pt[0].as_ptr()), x01);
                n23 = vfmaq_laneq_f64::<0>(n23, vld1q_f64(pt[0].as_ptr().add(2)), x01);
                n45 = vfmaq_laneq_f64::<0>(n45, vld1q_f64(pt[0].as_ptr().add(4)), x01);
                n01 = vfmaq_laneq_f64::<1>(n01, vld1q_f64(pt[1].as_ptr()), x01);
                n23 = vfmaq_laneq_f64::<1>(n23, vld1q_f64(pt[1].as_ptr().add(2)), x01);
                n45 = vfmaq_laneq_f64::<1>(n45, vld1q_f64(pt[1].as_ptr().add(4)), x01);
                n01 = vfmaq_laneq_f64::<0>(n01, vld1q_f64(pt[2].as_ptr()), x23);
                n23 = vfmaq_laneq_f64::<0>(n23, vld1q_f64(pt[2].as_ptr().add(2)), x23);
                n45 = vfmaq_laneq_f64::<0>(n45, vld1q_f64(pt[2].as_ptr().add(4)), x23);
                n01 = vfmaq_laneq_f64::<1>(n01, vld1q_f64(pt[3].as_ptr()), x23);
                n23 = vfmaq_laneq_f64::<1>(n23, vld1q_f64(pt[3].as_ptr().add(2)), x23);
                n45 = vfmaq_laneq_f64::<1>(n45, vld1q_f64(pt[3].as_ptr().add(4)), x23);
                n01 = vfmaq_laneq_f64::<0>(n01, vld1q_f64(pt[4].as_ptr()), x45);
                n23 = vfmaq_laneq_f64::<0>(n23, vld1q_f64(pt[4].as_ptr().add(2)), x45);
                n45 = vfmaq_laneq_f64::<0>(n45, vld1q_f64(pt[4].as_ptr().add(4)), x45);
                n01 = vfmaq_laneq_f64::<1>(n01, vld1q_f64(pt[5].as_ptr()), x45);
                n23 = vfmaq_laneq_f64::<1>(n23, vld1q_f64(pt[5].as_ptr().add(2)), x45);
                n45 = vfmaq_laneq_f64::<1>(n45, vld1q_f64(pt[5].as_ptr().add(4)), x45);
                nx = [0.0; N];
                vst1q_f64(nx.as_mut_ptr(), n01);
                vst1q_f64(nx.as_mut_ptr().add(2), n23);
                vst1q_f64(nx.as_mut_ptr().add(4), n45);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let x = self.x;
            nx = self.g0_const;
            let c_g0 = &self.g0_t[I_CHIP];
            let c_g1 = &self.g1_chip;
            for i in 0..N {
                nx[i] = c_g1[i].mul_add(du, c_g0[i].mul_add(u0, nx[i]));
            }
            for (col, &xj) in self.phi_t.iter().zip(&x) {
                for i in 0..N {
                    nx[i] = col[i].mul_add(xj, nx[i]);
                }
            }
        }
        let next_ok = self.linear_ok_fast(&nx);
        if !(self.prev_linear_ok && next_ok) {
            let u = [
                u0,
                self.p.v_bias,
                self.p.u_iv.vos,
                0.0,
                self.p.u_inv.vos,
                0.0,
            ];
            if self.linear_ok_fast(&self.x) && next_ok {
                self.prev_linear_ok = true;
            } else {
                self.nonlinear_steps += 1;
                nx = self.step_nonlinear(&u, du);
                self.prev_linear_ok = self.linear_ok_fast(&nx);
            }
        }
        self.x = nx;
        self.u_chip = i_chip;
        let o1 = nx[O1];
        let v_iv = if o1 > self.iv_rails_sat_bypass.0 && o1 < self.iv_rails_sat_bypass.1 {
            o1
        } else {
            self.p.u_iv.sat(o1)
        };
        OutputSample {
            adc_diff: nx[P] - nx[NN],
            v_iv,
        }
    }

    /// Advances one sample with the chip output current `i_chip` (into the summing
    /// node) at the end of the step; the current is taken as linear across the step.
    #[inline]
    pub fn step(&mut self, i_chip: f64) -> OutputSample {
        if self.precision == Precision::Fast {
            return self.step_fast(i_chip);
        }
        let [e1, i_rf, e2, i_r2] = self.next_noise();
        let u = [
            self.u_chip,
            self.p.v_bias,
            self.p.u_iv.vos + e1,
            i_rf,
            self.p.u_inv.vos + e2,
            i_r2,
        ];
        let du = i_chip - self.u_chip;
        // Φ·x and Γ₀·u, each row summed left to right from −0 (as `Iterator::sum`), with
        // the rows side by side so the column updates vectorise.
        let mut lin = [-0.0f64; N];
        for (col, &xj) in self.phi_t.iter().zip(&self.x) {
            for (acc, &a) in lin.iter_mut().zip(col) {
                *acc += a * xj;
            }
        }
        let mut drive = [-0.0f64; N];
        for (col, &uj) in self.g0_t.iter().zip(&u) {
            for (acc, &a) in drive.iter_mut().zip(col) {
                *acc += a * uj;
            }
        }
        let mut nx: [f64; N] =
            std::array::from_fn(|i| self.g1_chip[i].mul_add(du, lin[i] + drive[i]));
        // Both ends of the step must be in the linear region (a clipped or slewing
        // state can extrapolate linearly to a plausible-looking but wrong point).
        if !(self.linear_ok(&self.x, &u) && self.linear_ok(&nx, &u)) {
            self.nonlinear_steps += 1;
            nx = self.step_nonlinear(&u, du);
        }
        self.x = nx;
        self.u_chip = i_chip;
        OutputSample {
            adc_diff: self.x[P] - self.x[NN],
            v_iv: self.p.u_iv.sat(self.x[O1]),
        }
    }

    /// Whether the linear model is valid at `x`: input pairs well inside their linear
    /// range and outputs off the rails.
    fn linear_ok(&self, x: &[f64; N], u: &[f64; M]) -> bool {
        let chk = |amp: &OpAmp, vd: f64, y: f64| {
            (amp.omega_t * vd).abs() < 0.2 * amp.slew
                && y > amp.rails.0 + 0.1
                && y < amp.rails.1 - 0.1
        };
        chk(&self.p.u_iv, u[V_BIAS] + u[E1] - x[N1], x[O1])
            && chk(&self.p.u_inv, u[V_BIAS] + u[E2] - x[N2], x[O2])
    }

    /// `ẋ` of the nonlinear network and its Jacobian.
    fn deriv(&self, x: &[f64; N], u: &[f64; M], i_chip: f64) -> ([f64; N], [[f64; N]; N]) {
        let (a1, a2) = (&self.p.u_iv, &self.p.u_inv);
        let (y1, dy1) = a1.sat_d(x[O1]);
        let (y2, dy2) = a2.sat_d(x[O2]);
        // Node currents (right-hand side of Mₘ ẋ = f) with the op-amp rows replaced by
        // the slew-limited stage, and ∂f/∂x.
        let mut f = [0.0; N];
        let mut jf = [[0.0; N]; N];
        let (r1, r2, r3) = self.p.r_inv;
        let rf = self.p.rf;
        f[N1] = (y1 - x[N1]) / rf + i_chip + u[I_RF];
        jf[N1][N1] = -1.0 / rf;
        jf[N1][O1] = dy1 / rf;
        f[N2] = (y1 - x[N2]) / r1 + (y2 - x[N2]) / r2 - x[N2] / r3 + u[I_R2];
        jf[N2][O1] = dy1 / r1;
        jf[N2][O2] = dy2 / r2;
        jf[N2][N2] = -(1.0 / r1 + 1.0 / r2 + 1.0 / r3);
        f[P] = (y2 - x[P]) / self.p.r_adc.0;
        jf[P][P] = -1.0 / self.p.r_adc.0;
        jf[P][O2] = dy2 / self.p.r_adc.0;
        f[NN] = (y1 - x[NN]) / self.p.r_adc.1;
        jf[NN][NN] = -1.0 / self.p.r_adc.1;
        jf[NN][O1] = dy1 / self.p.r_adc.1;
        // Slew-limited integrator with anti-windup: the compensation node stops
        // (smoothly) 0.3 V beyond a rail when driven further out.
        let stage = |a: &OpAmp, vd: f64, y: f64| {
            const SOFT: f64 = 0.02;
            let t = (a.omega_t * vd / a.slew).tanh();
            let wp = a.omega_t / a.a0;
            let s = a.slew.mul_add(t, -(wp * y));
            let (z, sign) = if s > 0.0 {
                ((y - a.rails.1 - 0.3) / SOFT, 1.0)
            } else {
                ((a.rails.0 - 0.3 - y) / SOFT, -1.0)
            };
            let gate = logistic(z);
            let dgate = sign * gate * (1.0 - gate) / SOFT;
            let open = 1.0 - gate;
            (
                s * open,
                a.omega_t * t.mul_add(-t, 1.0) * open,
                -wp * open - s * dgate,
            )
        };
        let (s1, g1, w1) = stage(a1, u[V_BIAS] + u[E1] - x[N1], x[O1]);
        f[O1] = s1;
        jf[O1][N1] = -g1;
        jf[O1][O1] = w1;
        let (s2, g2, w2) = stage(a2, u[V_BIAS] + u[E2] - x[N2], x[O2]);
        f[O2] = s2;
        jf[O2][N2] = -g2;
        jf[O2][O2] = w2;
        let mut d = [0.0; N];
        let mut jd = [[0.0; N]; N];
        for i in 0..N {
            for k in 0..N {
                let m = self.m_inv[i][k];
                if m != 0.0 {
                    d[i] += m * f[k];
                    for j in 0..N {
                        jd[i][j] += m * jf[k][j];
                    }
                }
            }
        }
        (d, jd)
    }

    /// Sub-stepped θ-method with Newton on the analytic Jacobian (see
    /// [`OutputStage::set_theta`]).
    fn step_nonlinear(&self, u: &[f64; M], du: f64) -> [f64; N] {
        const SUB: usize = 4;
        let th = self.theta;
        let hs = self.h / SUB as f64;
        // Residual of the θ-method equation, in volts.
        let residual = |x: &[f64; N], x0: &[f64; N], f0: &[f64; N], ic: f64| {
            let (f, jd) = self.deriv(x, u, ic);
            let r: [f64; N] = std::array::from_fn(|i| {
                hs.mul_add(th.mul_add(f[i], (1.0 - th) * f0[i]), x0[i]) - x[i]
            });
            (r, jd)
        };
        let norm = |r: &[f64; N]| r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let mut x = self.x;
        for s in 1..=SUB {
            let ic0 = ((s - 1) as f64 / SUB as f64).mul_add(du, self.u_chip);
            let ic = (s as f64 / SUB as f64).mul_add(du, self.u_chip);
            let x0 = x;
            let f0 = if th < 1.0 {
                self.deriv(&x0, u, ic0).0
            } else {
                [0.0; N]
            };
            let (mut r, mut jd) = residual(&x, &x0, &f0, ic);
            for _ in 0..30 {
                let j: [[f64; N]; N] = std::array::from_fn(|i| {
                    std::array::from_fn(|c| f64::from(u8::from(i == c)) - th * hs * jd[i][c])
                });
                let Some(dx) = solve6(j, r) else { break };
                // Backtracking line search: the saturating devices otherwise make
                // Newton cycle between the two sides of a knee.
                let r0 = norm(&r);
                let mut lambda: f64 = 1.0;
                let (xn, rn, jn) = loop {
                    let xn: [f64; N] = std::array::from_fn(|i| lambda.mul_add(dx[i], x[i]));
                    let (rn, jn) = residual(&xn, &x0, &f0, ic);
                    if norm(&rn) < r0 || lambda < 1e-3 {
                        break (xn, rn, jn);
                    }
                    lambda *= 0.5;
                };
                let step = lambda * norm(&dx);
                (x, r, jd) = (xn, rn, jn);
                if step < 1e-9 || norm(&r) < 1e-12 {
                    break;
                }
            }
        }
        x
    }
}

/// Dense solve with partial pivoting on a fixed 6 × 6 system.
fn solve6(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for c in 0..N {
        let p = (c..N).max_by(|&i, &k| a[i][c].abs().total_cmp(&a[k][c].abs()))?;
        if a[p][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..N {
            let m = a[r][c] / a[c][c];
            if m != 0.0 {
                let pivot = a[c];
                for (x, p) in a[r][c..].iter_mut().zip(&pivot[c..]) {
                    *x -= m * p;
                }
                b[r] -= m * b[c];
            }
        }
    }
    let mut x = [0.0; N];
    for r in (0..N).rev() {
        let s: f64 = (r + 1..N).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::tolerance::Tolerances;

    fn stage(fs: f64) -> OutputStage {
        let mut d = Draw::new(Rng::new(1), Tolerances::nominal());
        let p = OutputParams::draw(&mut d, 2.25, 5.0, -5.0);
        OutputStage::new(p, fs, 300.0, None)
    }

    #[test]
    fn dc_transimpedance_is_twice_rf() {
        let mut s = stage(384_000.0);
        let mut o = OutputSample::default();
        for _ in 0..20_000 {
            o = s.step(100e-6);
        }
        // ADC diff = 2·Rf·i (+ a few mV from the 750 k bias term and offsets).
        let want = 2.0 * 8.2e3 * 100e-6;
        assert!((o.adc_diff - want).abs() < 0.03, "{} vs {want}", o.adc_diff);
        assert!((o.v_iv - (2.25 - 0.82)).abs() < 0.01, "{}", o.v_iv);
    }

    #[test]
    fn rails_limit_the_output() {
        let mut s = stage(384_000.0);
        let mut o = OutputSample::default();
        for _ in 0..5_000 {
            o = s.step(-2e-3); // would be +16 V
        }
        assert!(o.v_iv < 4.9 && o.v_iv > 4.7, "{}", o.v_iv);
    }
}
