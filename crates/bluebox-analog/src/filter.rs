//! Four-pole voltage-controlled low-pass filter: an OTA-C cascade with an uncompensated
//! exponential current generator, a resonance VCA feeding the output back to the input,
//! input-level compensation, and the external pole capacitors including the instrument's
//! transistor-switched 2/4-pole arrangement.
//!
//! # Topology and evidence
//!
//! The CEM3396 block diagram shows four "ΔGm" cells, each loading one grounded external
//! capacitor, one exponential generator for all four, and a resonance VCA summing into
//! the input. The data sheet's scale tempco (+3300 ppm/°C) is that of a bare kT/q
//! expo converter, and its external-signal note (coupling capacitor 0.03·Ca per volt
//! p-p) puts the cell signal level at ~30 mV p-p — bare bipolar differential pairs
//! (`i = I·tanh(v_d/2V_T)`). The last cell is marked "70×" and its capacitor is 1/70 of
//! the others (430–560 pF against 33 nF); the model reads it as an integrator with a
//! 1/70 feedback divider (DC gain 70, same pole when `C_D = C_A/70`). Together with a
//! unipolar waveform of 37 mV at the cells this reproduces the data sheet's gain-set DC
//! levels (+2.6 V → 0 V) exactly.
//!
//! The cell model is kept behind [`Cell`] so a ladder or a linearised OTA can be dropped
//! in if better evidence turns up.
//!
//! # Numerics
//!
//! Each node is advanced with the θ-method (trapezoidal, θ = ½, for cells whose pole is
//! below the sample rate; θ → 1 for the stiff floating-capacitor cells of the 2-pole
//! mode, which keeps them L-stable). The switched capacitors' bottom plates are
//! eliminated locally, so every cell becomes `E·v − R = hθ·f(v, x)`. Newton on the
//! whole loop then needs only an O(N) back-substitution per iteration (the classic
//! zero-delay-feedback resolution, but with the exact device Jacobian), typically two
//! iterations per sample.

use crate::bjt::{BjtModel, Q2N3904};
use crate::physics::{ELEMENTARY_CHARGE, T_REF_CURTIS, sample_sigma, softplus, thermal_voltage};
use crate::tolerance::Draw;

/// The transconductance cell law: output current for differential input `vd`, tail
/// current `i_tail`, thermal voltage `vt`. Returns (current, ∂current/∂vd).
pub trait Cell: std::fmt::Debug {
    /// Output current and incremental transconductance.
    fn current(&self, vd: f64, i_tail: f64, vt: f64) -> (f64, f64);
}

/// A bare bipolar differential pair with mirror output: `I·tanh(v_d/2V_T)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BipolarPair;

impl Cell for BipolarPair {
    #[inline]
    fn current(&self, vd: f64, i_tail: f64, vt: f64) -> (f64, f64) {
        let k = 0.5 / vt;
        let t = (vd * k).tanh();
        (i_tail * t, i_tail * k * t.mul_add(-t, 1.0))
    }
}

/// Drawn filter parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterParams {
    /// External pole capacitors A..D (33 n, 33 n, 33 n, 470 p, all 5 %), F.
    pub c_ext: [f64; 4],
    /// On-chip node and pin capacitance of each cell output, F.
    pub c_node: [f64; 4],
    /// Feedback divider of the last cell (nominal 70).
    pub k4: f64,
    /// Relative transconductance of each cell (mismatch).
    pub gm_ratio: [f64; 4],
    /// Expo reference current at 20 °C, A (sets f at 0 V: 500/700/980 Hz with 33 nF).
    pub i_ref: f64,
    /// Tempco of the reference current, 1/K.
    pub i_ref_tc: f64,
    /// Attenuation from the frequency CV pin to the expo pair (0.5 V/oct at 20 °C).
    pub cv_div: f64,
    /// Expo pair offset referred to its base, V.
    pub expo_vos: f64,
    /// Expo transistor bulk (emitter + base/β) resistance, Ω.
    pub r_bulk: f64,
    /// Early voltage of the outputs of cells A–C, V.
    pub v_a: f64,
    /// Effective Early voltage of the last cell's output, V.
    pub v_a4: f64,
    /// Pin-15 network: source resistance of the internal mix (≈800 Ω), resistance into
    /// the filter input divider (≈8.95 k) and the divider ratio to the first cell.
    pub r_src: f64,
    /// See `r_src`.
    pub r_in: f64,
    /// See `r_src`.
    pub in_div: f64,
    /// External resistor from the DAC2 reconstruction filter (47 k), Ω.
    pub r_dac2: f64,
    /// Full-scale open-circuit voltage of the internal mix for a normalised waveform of
    /// 1, V.
    pub v_mix_fs: f64,
    /// Resonance law: control voltage of the loop-gain onset, V, and gain scale.
    pub res_v0: f64,
    /// See `res_v0`.
    pub res_scale: f64,
    /// Input compensation factor (1 = exact constant pass-band level).
    pub comp: f64,
    /// Feedback pair linear range in units of 2V_T.
    pub fb_range: f64,
    /// Filter FM: full-depth modulation at the expo input, V, mod CV for full depth, and
    /// the residual depth at 0 V.
    pub fm_full: f64,
    /// See `fm_full`.
    pub mod_v_full: f64,
    /// See `fm_full`.
    pub mod_floor: f64,
    /// Output buffer quiescent level and gain (inverting).
    pub v_out_q: f64,
    /// See `v_out_q`.
    pub out_gain: f64,
    /// Output swing limits, V.
    pub out_rails: (f64, f64),
    /// Pole-switch transistors (for CAPA, CAPB), their base resistors (1.5 k) and the
    /// port-pin high level.
    pub q_sw: [BjtModel; 2],
    /// See `q_sw`.
    pub r_base_sw: [f64; 2],
    /// See `q_sw`.
    pub v_port_high: f64,
    /// Bottom-plate capacitance besides the switch junction (trace, pad), F.
    pub c_bottom: f64,
    /// Shot-noise factor of a cell (output noise current = n·2qI).
    pub noise_factor: f64,
}

impl FilterParams {
    /// Draws a unit for supplies `vcc`, `vee`.
    #[must_use]
    pub fn draw(d: &mut Draw, vcc: f64, vee: f64) -> Self {
        let vt0 = thermal_voltage(T_REF_CURTIS);
        // On-chip resistors: absolute spread ±20 %, ratios within ~1 %.
        let sheet = d.relative(1.0, 0.08, Some(0.2));
        let mix_gain = d.relative(1.0, 0.03, Some(0.1));
        let r_src = 800.0 * sheet * d.relative(1.0, 0.005, None);
        let r_in = 8950.0 * sheet * d.relative(1.0, 0.005, None);
        Self {
            c_ext: [
                d.passive(33e-9, 0.05),
                d.passive(33e-9, 0.05),
                d.passive(33e-9, 0.05),
                d.passive(470e-12, 0.05),
            ],
            c_node: [3e-12; 4],
            k4: d.relative(70.0, 0.01, None),
            gm_ratio: std::array::from_fn(|_| d.relative(1.0, 0.01, None)),
            // f(0 V) = I/(2 V_T · 2π · 33 nF): 700 Hz typ, 500–980 Hz range.
            i_ref: d.lognormal(2.0 * vt0 * std::f64::consts::TAU * 700.0 * 33e-9, 0.15),
            // Data sheet: tempco of f(0 V) +500 ppm/°C = tc(I_ref) − 1/T.
            i_ref_tc: 500e-6 + 1.0 / T_REF_CURTIS + d.offset(150e-6, None),
            // 0.50 V/oct (0.47–0.53) at 20 °C: V_T·ln2 / 0.5 V.
            cv_div: d.relative(vt0 * std::f64::consts::LN_2 / 0.5, 0.02, Some(0.06)),
            expo_vos: d.offset(0.5e-3, None),
            // ASSUMPTION: ≈3 Ω bulk resistance gives the data sheet's 14-octave sweep (one
            // octave of compression at +5 V).
            r_bulk: d.relative(3.0, 0.2, None),
            v_a: 40.0,
            // ASSUMPTION: the last cell swings volts (×70); its output must be cascoded
            // for the data sheet's gain-set levels to hold, so V_A ≈ 1 kV.
            v_a4: 1000.0,
            r_src,
            r_in,
            in_div: 0.95 / 8.95 * d.relative(1.0, 0.005, None),
            r_dac2: d.passive(47e3, 0.05),
            // 0.35 V at pin 15 (AS3397: ±150–200 mV) for a full-scale waveform.
            v_mix_fs: 0.35 * (1.0 + r_src / r_in + r_src / 47e3) * mix_gain,
            res_v0: d.relative(0.2, 0.25, None),
            // Oscillation at 4.0 V (3.5–4.5): σ ≈ 5 %.
            res_scale: d.relative(1.0, 0.05, Some(0.12)),
            comp: d.relative(1.0, 0.03, None),
            fb_range: 1.0,
            // ASSUMPTION: "2.0×" maximum depth read as ±1 octave at the expo input.
            fm_full: vt0 * std::f64::consts::LN_2,
            mod_v_full: d.relative(4.5, 0.05, Some(0.11)),
            mod_floor: d.relative(0.01, 0.5, Some(0.04)),
            v_out_q: d.relative(2.6, 0.03, None),
            out_gain: d.relative(1.0, 0.01, None),
            out_rails: (vee + 1.6, vcc - 1.0),
            q_sw: [Q2N3904.draw(d), Q2N3904.draw(d)],
            r_base_sw: [d.passive(1.5e3, 0.05), d.passive(1.5e3, 0.05)],
            v_port_high: d.supply(4.9, 0.02),
            c_bottom: d.passive(2e-12, 0.3),
            // ASSUMPTION: tail + mirror shot noise ≈ 2·2qI at the cell output.
            noise_factor: 2.0,
        }
    }
}

/// Switch state of one switched pole capacitor.
#[derive(Debug, Clone, Copy, Default)]
struct Switch {
    r_on: f64,
    v_off: f64,
    c_off: f64,
}

/// The filter's state.
#[derive(Debug, Clone)]
pub struct Filter<C: Cell = BipolarPair> {
    p: FilterParams,
    cell: C,
    vt: f64,
    t_k: f64,
    h: f64,
    fs: f64,
    sw: [Switch; 2],
    v: [f64; 4],
    w: [f64; 2],
    f_prev: [f64; 4],
    u: f64,
    i_f: f64,
    expo_key: (u64, u64),
    noise_scale: f64,
    // Cached control laws.
    res_key: u64,
    k: f64,
    mod_key: u64,
    mod_depth: f64,
}

/// Softness of the output buffer's swing limits, V.
const OUT_SOFT: f64 = 0.05;
/// Newton tolerance on node voltages, V.
const TOL: f64 = 1e-11;
/// Bottom-plate leakage of an open switch, S.
const G_LEAK: f64 = 1e-11;

impl Filter<BipolarPair> {
    /// A filter with bipolar-pair cells at sample rate `fs`, chip temperature `t_chip`
    /// and switch-transistor temperature `t_board` (kelvin). `noise` enables cell shot
    /// noise.
    #[must_use]
    pub fn new(p: FilterParams, fs: f64, t_chip: f64, t_board: f64, noise: bool) -> Self {
        Self::with_cell(p, BipolarPair, fs, t_chip, t_board, noise)
    }
}

impl<C: Cell> Filter<C> {
    /// A filter with a custom cell law.
    #[must_use]
    pub fn with_cell(
        p: FilterParams,
        cell: C,
        fs: f64,
        t_chip: f64,
        t_board: f64,
        noise: bool,
    ) -> Self {
        let mut f = Self {
            p,
            cell,
            vt: 0.0,
            t_k: 0.0,
            h: 1.0 / fs,
            fs,
            sw: [Switch::default(); 2],
            v: [0.0; 4],
            w: [0.0; 2],
            f_prev: [0.0; 4],
            u: 0.0,
            i_f: p.i_ref,
            expo_key: (u64::MAX, u64::MAX),
            noise_scale: f64::from(u8::from(noise)),
            res_key: u64::MAX,
            k: 0.0,
            mod_key: u64::MAX,
            mod_depth: 0.0,
        };
        f.set_temperature(t_chip, t_board);
        f
    }

    /// Sets the chip and board temperatures (kelvin).
    pub fn set_temperature(&mut self, t_chip: f64, t_board: f64) {
        self.t_k = t_chip;
        self.vt = thermal_voltage(t_chip);
        let vtb = thermal_voltage(t_board);
        for (i, s) in self.sw.iter_mut().enumerate() {
            let q = self.p.q_sw[i].at_temperature(t_board);
            let (r_on, v_off) =
                q.inverted_switch(self.p.v_port_high, self.p.r_base_sw[i], 10e-6, vtb);
            // Open switch: emitter–base depletion capacitance at zero bias (base held low
            // through the base resistor) plus pad and trace.
            *s = Switch {
                r_on,
                v_off,
                c_off: q.cje + self.p.c_bottom,
            };
        }
        self.expo_key = (u64::MAX, u64::MAX);
        self.res_key = u64::MAX;
    }

    /// Drawn parameters.
    #[must_use]
    pub const fn params(&self) -> &FilterParams {
        &self.p
    }

    /// Present expo (cell tail) current, A.
    #[must_use]
    pub const fn tail_current(&self) -> f64 {
        self.i_f
    }

    /// Small-signal pole frequency of a 33 nF cell at the present tail current, Hz.
    #[must_use]
    pub fn cutoff_hz(&self) -> f64 {
        self.i_f / (2.0 * self.vt * std::f64::consts::TAU * 33e-9)
    }

    /// Present resonance loop gain.
    #[must_use]
    pub const fn loop_gain(&self) -> f64 {
        self.k
    }

    /// Node voltages of the four cells, V.
    #[must_use]
    pub const fn nodes(&self) -> [f64; 4] {
        self.v
    }

    /// Voltage at pin 15 for internal mix `w_mix` (normalised), DAC2 filter output
    /// `v_dac2` and node noise current `i_n`.
    #[must_use]
    pub fn pin15(&self, w_mix: f64, v_dac2: f64, i_n: f64) -> f64 {
        let p = &self.p;
        let g = 1.0 / p.r_src + 1.0 / p.r_dac2 + 1.0 / p.r_in;
        (w_mix * p.v_mix_fs / p.r_src + v_dac2 / p.r_dac2 + i_n) / g
    }

    /// Thermal noise current density at pin 15 (A²/Hz) at chip temperature.
    #[must_use]
    pub fn pin15_noise_psd(&self) -> f64 {
        let p = &self.p;
        crate::physics::thermal_current_psd(p.r_src, self.t_k)
            + crate::physics::thermal_current_psd(p.r_in, self.t_k)
            + crate::physics::thermal_current_psd(p.r_dac2, self.t_k)
    }

    fn update_expo(&mut self, x_volts: f64) {
        let key = (x_volts.to_bits(), self.t_k.to_bits());
        if key == self.expo_key {
            return;
        }
        self.expo_key = key;
        let p = &self.p;
        let i_ref = p.i_ref * p.i_ref_tc.mul_add(self.t_k - T_REF_CURTIS, 1.0);
        let x = (x_volts + p.expo_vos) / self.vt;
        let rv = p.r_bulk / self.vt;
        // Solve ln(I/I_ref) + (I − I_ref)·r/V_T = x in the log domain.
        let ln_ref = i_ref.ln();
        let mut y = self.i_f.max(1e-15).ln();
        for _ in 0..30 {
            let e = y.exp();
            let g = y - ln_ref + (e - i_ref) * rv - x;
            let dy = g / e.mul_add(rv, 1.0);
            y -= dy.clamp(-2.0, 2.0);
            if dy.abs() < 1e-12 {
                break;
            }
        }
        self.i_f = y.exp();
    }

    fn update_res(&mut self, v_res: f64) {
        if v_res.to_bits() == self.res_key {
            return;
        }
        self.res_key = v_res.to_bits();
        // Linear VCA with a V_T-wide toe at its onset; normalised so that the loop gain
        // is 4 (the oscillation point of four equal poles) at 4.0 V.
        let p = &self.p;
        let law = |v: f64| self.vt * softplus((v - p.res_v0) / self.vt);
        self.k = 4.0 * p.res_scale * law(v_res) / law(4.0);
    }

    fn update_mod(&mut self, v_mod: f64) {
        if v_mod.to_bits() == self.mod_key {
            return;
        }
        self.mod_key = v_mod.to_bits();
        let p = &self.p;
        let x = (v_mod / p.mod_v_full).clamp(0.0, 1.0);
        self.mod_depth = (1.0 - p.mod_floor).mul_add(x, p.mod_floor);
    }

    /// Advances one sample.
    ///
    /// * `v15`: pin-15 node voltage (see [`Filter::pin15`]), V;
    /// * `v_freq`, `v_res`, `v_mod`: frequency, resonance and FM-amount CV pins, V;
    /// * `fm`: modulation source (converter A slope, −1..1);
    /// * `four_pole`: pole switches on;
    /// * `z`: four unit-variance noise samples for the cells.
    ///
    /// Returns the filter-output pin voltage, V.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step(
        &mut self,
        v15: f64,
        v_freq: f64,
        v_res: f64,
        v_mod: f64,
        fm: f64,
        four_pole: bool,
        z: [f64; 4],
    ) -> f64 {
        self.update_res(v_res);
        self.update_mod(v_mod);
        let x_expo = v_freq.mul_add(self.p.cv_div, self.mod_depth * self.p.fm_full * fm);
        self.update_expo(x_expo);
        let h = self.h;
        let k = self.k;
        let k4 = self.p.k4;
        let vt = self.vt;
        let in_g = v15 * self.p.in_div * self.p.comp.mul_add(k, 1.0);
        let i_tail: [f64; 4] = std::array::from_fn(|i| self.i_f * self.p.gm_ratio[i]);
        let g_o: [f64; 4] =
            std::array::from_fn(|i| i_tail[i] / if i == 3 { self.p.v_a4 } else { self.p.v_a });
        let sig = if self.noise_scale > 0.0 {
            sample_sigma(
                2.0 * ELEMENTARY_CHARGE * self.p.noise_factor * self.i_f,
                self.fs,
            )
        } else {
            0.0
        };

        // Per-cell effective capacitance E, history R and θ.
        let mut e = [0.0; 4];
        let mut r = [0.0; 4];
        let mut th = [0.5; 4];
        let mut alpha = [0.0; 2];
        let mut beta = [0.0; 2];
        for i in 0..4 {
            let c = self.p.c_ext[i];
            let cp = self.p.c_node[i];
            let lin_g = i_tail[i] / (2.0 * vt) / if i == 3 { k4 } else { 1.0 };
            let n = sig * z[i] * self.p.gm_ratio[i].sqrt();
            if i < 2 {
                let s = self.sw[i];
                let (gs, vs) = if four_pole {
                    (1.0 / s.r_on, s.v_off)
                } else {
                    (G_LEAK, 0.0)
                };
                let cj = s.c_off;
                let e_est = cp + if four_pole { c } else { c * cj / (c + cj) };
                let a = h * lin_g / e_est;
                th[i] = if a <= 1.0 { 0.5 } else { 1.0 - 0.5 / a };
                let t = th[i];
                let den = cj + c + h * t * gs;
                let (v0, w0) = (self.v[i], self.w[i]);
                alpha[i] = c / den;
                beta[i] = (cj * w0 - c * (v0 - w0) - h * (1.0 - t) * gs * (w0 - vs)
                    + h * t * gs * vs)
                    / den;
                e[i] = c.mul_add(1.0 - alpha[i], cp);
                r[i] =
                    cp * v0 + c * (v0 - w0) + c * beta[i] + h * (1.0 - t) * self.f_prev[i] + h * n;
            } else {
                e[i] = cp + c;
                let a = h * lin_g / e[i];
                th[i] = if a <= 1.0 { 0.5 } else { 1.0 - 0.5 / a };
                r[i] = e[i] * self.v[i] + h * (1.0 - th[i]) * self.f_prev[i] + h * n;
            }
        }

        // Newton on the loop with O(N) resolution.
        let vl = 2.0 * vt * self.p.fb_range;
        let mut v = self.v;
        let mut u = self.u;
        let mut aa = [0.0; 4];
        let mut bb = [0.0; 4];
        for _ in 0..12 {
            for i in 0..4 {
                let x = if i == 0 { u } else { v[i - 1] };
                let (vd, dvd_dv) = if i == 3 {
                    (x - v[i] / k4, 1.0 / k4)
                } else {
                    (x - v[i], 1.0)
                };
                let (ic, g) = self.cell.current(vd, i_tail[i], vt);
                let f0 = ic - g_o[i] * v[i];
                let fv = -g * dvd_dv - g_o[i];
                let ht = h * th[i];
                let den = e[i] - ht * fv;
                aa[i] = (r[i] + ht * (f0 - g * x - fv * v[i])) / den;
                bb[i] = ht * g / den;
            }
            let y = v[3] / k4;
            let tf = (y / vl).tanh();
            let dfb = tf.mul_add(-tf, 1.0);
            let u0 = in_g - k * vl.mul_add(tf, -(dfb * y));
            let kappa = k * dfb / k4;
            let (mut pp, mut qq) = (aa[0], bb[0]);
            for i in 1..4 {
                pp = aa[i] + bb[i] * pp;
                qq *= bb[i];
            }
            let v3 = qq.mul_add(u0, pp) / qq.mul_add(kappa, 1.0);
            let un = kappa.mul_add(-v3, u0);
            let mut nv = [0.0; 4];
            nv[0] = bb[0].mul_add(un, aa[0]);
            for i in 1..4 {
                nv[i] = bb[i].mul_add(nv[i - 1], aa[i]);
            }
            let mut err = (un - u).abs();
            for i in 0..4 {
                err = err.max((nv[i] - v[i]).abs() / if i == 3 { k4 } else { 1.0 });
            }
            v = nv;
            u = un;
            if err < TOL {
                break;
            }
        }
        for i in 0..4 {
            let x = if i == 0 { u } else { v[i - 1] };
            let vd = if i == 3 { x - v[i] / k4 } else { x - v[i] };
            self.f_prev[i] = self.cell.current(vd, i_tail[i], vt).0 - g_o[i] * v[i];
        }
        for i in 0..2 {
            self.w[i] = alpha[i].mul_add(v[i], beta[i]);
        }
        self.v = v;
        self.u = u;
        let out = self.p.out_gain.mul_add(-v[3], self.p.v_out_q);
        let (lo, hi) = self.p.out_rails;
        out - OUT_SOFT * softplus((out - hi) / OUT_SOFT)
            + OUT_SOFT * softplus((lo - out) / OUT_SOFT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::tolerance::Tolerances;

    fn filter() -> Filter {
        let mut d = Draw::new(Rng::new(3), Tolerances::nominal());
        let p = FilterParams::draw(&mut d, 12.0, -5.0);
        Filter::new(p, 384_000.0, T_REF_CURTIS, T_REF_CURTIS, false)
    }

    #[test]
    fn nominal_cutoff_at_zero_volts_is_700_hz() {
        let mut f = filter();
        f.step(0.0, 0.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
        assert!((f.cutoff_hz() - 700.0).abs() < 1.0, "{}", f.cutoff_hz());
    }

    #[test]
    fn dc_levels_match_gain_set_figures() {
        // Full-scale DC (pulse at 100 %) at pin 15 → output ≈ 0 V; none → 2.6 V.
        let mut f = filter();
        let v15 = f.pin15(1.0, 0.0, 0.0);
        let mut out = 0.0;
        for _ in 0..40_000 {
            out = f.step(v15, 2.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
        }
        assert!(out.abs() < 0.03, "{out}");
    }

    #[test]
    fn half_volt_per_octave() {
        let mut f = filter();
        f.step(0.0, 1.0, 0.0, 0.0, 0.0, true, [0.0; 4]);
        let a = f.cutoff_hz();
        f.step(0.0, 1.5, 0.0, 0.0, 0.0, true, [0.0; 4]);
        let b = f.cutoff_hz();
        assert!((b / a - 2.0).abs() < 0.01, "{}", b / a);
    }
}
