//! Bipolar transistor model: SPICE Gummel–Poon (static currents with base-charge
//! modulation by Early effect and high injection, low-current recombination, junction
//! depletion and diffusion charges, temperature scaling).
//!
//! Parameters are the widely published 2N3904 model (Fairchild/ON Semiconductor SPICE
//! library). The transit-time modulation terms (XTF, VTF, ITF) and the series
//! resistances other than RB are left out; they shift the reset transient by a few
//! nanoseconds at most.

use crate::tolerance::Draw;
use bluebox_math::Det as _;

/// Gummel–Poon parameters (SPICE names and units).
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(missing_docs)]
pub struct BjtModel {
    pub is: f64,
    pub bf: f64,
    pub br: f64,
    pub nf: f64,
    pub nr: f64,
    pub ise: f64,
    pub ne: f64,
    pub isc: f64,
    pub nc: f64,
    pub ikf: f64,
    pub ikr: f64,
    pub vaf: f64,
    pub var: f64,
    pub rb: f64,
    pub cje: f64,
    pub vje: f64,
    pub mje: f64,
    pub cjc: f64,
    pub vjc: f64,
    pub mjc: f64,
    pub fc: f64,
    pub tf: f64,
    pub tr: f64,
    pub xti: f64,
    pub eg: f64,
    pub xtb: f64,
}

/// 2N3904 (Fairchild/ON Semiconductor model card):
/// `Is=6.734f Xti=3 Eg=1.11 Vaf=74.03 Bf=416.4 Ne=1.259 Ise=6.734f Ikf=66.78m Xtb=1.5
/// Br=.7371 Nc=2 Isc=0 Ikr=0 Rc=1 Cjc=3.638p Mjc=.3085 Vjc=.75 Fc=.5 Cje=4.493p
/// Mje=.2593 Vje=.75 Tr=239.5n Tf=301.2p Itf=.4 Vtf=4 Xtf=2 Rb=10`, at TNOM = 27 °C.
pub const Q2N3904: BjtModel = BjtModel {
    is: 6.734e-15,
    bf: 416.4,
    br: 0.7371,
    nf: 1.0,
    nr: 1.0,
    ise: 6.734e-15,
    ne: 1.259,
    isc: 0.0,
    nc: 2.0,
    ikf: 66.78e-3,
    ikr: f64::INFINITY,
    vaf: 74.03,
    var: f64::INFINITY,
    rb: 10.0,
    cje: 4.493e-12,
    vje: 0.75,
    mje: 0.2593,
    cjc: 3.638e-12,
    vjc: 0.75,
    mjc: 0.3085,
    fc: 0.5,
    tf: 301.2e-12,
    tr: 239.5e-9,
    xti: 3.0,
    eg: 1.11,
    xtb: 1.5,
};

/// Exponential with linear continuation above `e^40`, as SPICE limits junctions.
fn exp_lim(x: f64) -> (f64, f64) {
    const XMAX: f64 = 40.0;
    if x > XMAX {
        let e = XMAX.det_exp();
        (e * (1.0 + x - XMAX), e)
    } else {
        let e = x.det_exp();
        (e, e)
    }
}

/// Static operating point with its Jacobian.
#[derive(Debug, Clone, Copy, Default)]
pub struct BjtOp {
    /// Collector current (into the collector), A.
    pub ic: f64,
    /// Base current (into the base), A.
    pub ib: f64,
    /// ∂ic/∂vbe, ∂ic/∂vbc, ∂ib/∂vbe, ∂ib/∂vbc.
    pub gcc: [f64; 4],
    /// Forward diffusion current over qb (for the diffusion charge), A.
    pub if_qb: f64,
    /// ∂(if/qb)/∂vbe.
    pub dif_qb: f64,
    /// Reverse diode current and its derivative.
    pub ir: f64,
    /// ∂ir/∂vbc.
    pub dir: f64,
}

/// Junction charges and incremental capacitances.
#[derive(Debug, Clone, Copy, Default)]
pub struct BjtCharge {
    /// Base–emitter charge (depletion + forward diffusion), C.
    pub qbe: f64,
    /// Base–collector charge (depletion + reverse diffusion), C.
    pub qbc: f64,
    /// ∂qbe/∂vbe, F.
    pub cbe: f64,
    /// ∂qbc/∂vbc, F.
    pub cbc: f64,
}

/// Depletion charge and capacitance of a junction (see [`Junction::depletion`]).
fn depletion(v: f64, cj: f64, vj: f64, m: f64, fc: f64) -> (f64, f64) {
    Junction::new(cj, vj, m, fc).depletion(v)
}

/// Width of the smooth transition into the forward-bias continuation, V.
const FWD_SOFT: f64 = 0.025;

/// One junction's depletion law with its bias-independent terms precomputed.
///
/// Below `fc·vj` this is the textbook law `C = cj·(1 − v/vj)^(−m)`. SPICE continues it
/// above `fc·vj` by a linear capacitance whose slope matches the law at `fc·vj`; that
/// continuation has a jump in `dC/dv`, which makes trajectories crossing it only C¹ in
/// time and in their parameters. Here the junction voltage is clamped by a smooth
/// minimum, `v_s = v_f − δ·ln(1 + e^((v_f − v)/δ))` with `δ` = 25 mV, and the same
/// linear continuation is added on `v − v_s`:
///
/// ```text
/// q(v) = q_law(v_s) + C_f·(v − v_s) + ½·C_f′·(v − v_s)²
/// ```
///
/// which is analytic everywhere, equals the law to within `e^((v − v_f)/δ)` relative in
/// reverse bias (below 1e-7 at zero bias; exact in f64 below −0.6 V), and follows
/// SPICE's continuation in forward bias, where the diffusion charge dominates anyway.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Junction {
    cj: f64,
    vj: f64,
    m: f64,
    /// `fc·vj`: centre of the transition.
    vf: f64,
    /// `cj·vj/(1 − m)`.
    q_rev: f64,
    /// Capacitance of the law at `vf`, F.
    c_f: f64,
    /// Its slope there, F/V.
    dc_f: f64,
}

impl Junction {
    /// The junction with zero-bias capacitance `cj`, built-in potential `vj`, grading
    /// `m` and forward-bias coefficient `fc`.
    #[must_use]
    pub fn new(cj: f64, vj: f64, m: f64, fc: f64) -> Self {
        let vf = fc * vj;
        let c_f = cj * (1.0 - fc).det_powf(-m);
        Self {
            cj,
            vj,
            m,
            vf,
            q_rev: cj * vj / (1.0 - m),
            c_f,
            dc_f: c_f * m / (vj - vf),
        }
    }

    /// The law below the transition: charge and capacitance at `v < vj`.
    #[inline]
    fn law(&self, v: f64) -> (f64, f64) {
        let a = 1.0 - v / self.vj;
        let am = a.det_powf(-self.m);
        (self.q_rev * (1.0 - a * am), self.cj * am)
    }

    /// Depletion charge and capacitance at junction voltage `v`.
    #[inline]
    #[must_use]
    pub fn depletion(&self, v: f64) -> (f64, f64) {
        if self.cj == 0.0 {
            return (0.0, 0.0);
        }
        let z = (self.vf - v) / FWD_SOFT;
        if z > 40.0 {
            // e^−40 is below the f64 resolution of every term below.
            return self.law(v);
        }
        // Smooth minimum of v and vf, and its derivative.
        let vs = self.vf - FWD_SOFT * crate::physics::softplus(z);
        let ds = crate::physics::logistic(z);
        let (q, c) = self.law(vs);
        let d = v - vs;
        (
            q + d * self.dc_f.mul_add(0.5 * d, self.c_f),
            c.mul_add(ds, (1.0 - ds) * self.dc_f.mul_add(d, self.c_f)),
        )
    }
}

/// The base–emitter and base–collector depletion laws of a device.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Junctions {
    /// Base–emitter junction.
    pub be: Junction,
    /// Base–collector junction.
    pub bc: Junction,
}

impl BjtModel {
    /// SPICE temperature scaling of the saturation currents and gains from TNOM = 27 °C
    /// to `t_k`.
    #[must_use]
    pub fn at_temperature(&self, t_k: f64) -> Self {
        let tn = crate::physics::T_NOM_SPICE;
        let r = t_k / tn;
        let vt = crate::physics::thermal_voltage(t_k);
        let arg = (r - 1.0) * self.eg / vt;
        let fb = r.det_powf(self.xtb);
        Self {
            is: self.is * r.det_powf(self.xti / self.nf) * (arg / self.nf).det_exp(),
            ise: self.ise / fb * r.det_powf(self.xti / self.ne) * (arg / self.ne).det_exp(),
            isc: self.isc / fb * r.det_powf(self.xti / self.nc) * (arg / self.nc).det_exp(),
            bf: self.bf * fb,
            br: self.br * fb,
            ..*self
        }
    }

    /// A production unit: saturation current, gains, Early voltage, capacitances and
    /// transit times drawn around the model card.
    ///
    /// The spreads follow the data-sheet ranges: hFE 100–300 at 10 mA (σ ≈ 25 %),
    /// VBE(on) ±30 mV (σ_ln(IS) ≈ 0.4), Cobo/Cibo maxima ~10 % over the card.
    #[must_use]
    pub fn draw(&self, d: &mut Draw) -> Self {
        Self {
            is: d.lognormal(self.is, 0.4),
            ise: d.lognormal(self.ise, 0.4),
            bf: d.relative(self.bf, 0.25, Some(0.6)),
            br: d.relative(self.br, 0.25, Some(0.6)),
            vaf: d.relative(self.vaf, 0.15, None),
            cje: d.relative(self.cje, 0.08, None),
            cjc: d.relative(self.cjc, 0.08, None),
            tf: d.relative(self.tf, 0.15, None),
            tr: d.relative(self.tr, 0.2, None),
            ..*self
        }
    }

    /// Static currents and their derivatives at junction voltages `vbe`, `vbc`.
    #[must_use]
    pub fn eval(&self, vbe: f64, vbc: f64, vt: f64) -> BjtOp {
        if self.ikr == f64::INFINITY && self.var == f64::INFINITY && self.isc == 0.0 {
            return self.eval_no_reverse_knee(vbe, vbc, vt);
        }
        let vtf = self.nf * vt;
        let (ef, def) = exp_lim(vbe / vtf);
        let ibf = self.is * (ef - 1.0);
        let dibf = self.is * def / vtf;
        let vtr = self.nr * vt;
        let (er, der) = exp_lim(vbc / vtr);
        let ibr = self.is * (er - 1.0);
        let dibr = self.is * der / vtr;
        let (ile, dile) = if self.ise > 0.0 {
            let v = self.ne * vt;
            let (e, de) = exp_lim(vbe / v);
            (self.ise * (e - 1.0), self.ise * de / v)
        } else {
            (0.0, 0.0)
        };
        let (ilc, dilc) = if self.isc > 0.0 {
            let v = self.nc * vt;
            let (e, de) = exp_lim(vbc / v);
            (self.isc * (e - 1.0), self.isc * de / v)
        } else {
            (0.0, 0.0)
        };
        // Base charge: Early (q1) and high injection (q2).
        let den = (1.0 - vbc / self.vaf - vbe / self.var).max(0.05);
        let q1 = 1.0 / den;
        let dq1_be = q1 * q1 / self.var;
        let dq1_bc = q1 * q1 / self.vaf;
        let q2 = ibf / self.ikf + ibr / self.ikr;
        let sq = 4.0f64.mul_add(q2, 1.0).max(1e-12).sqrt();
        let qb = q1 * (1.0 + sq) / 2.0;
        let dqb_be = dq1_be * (1.0 + sq) / 2.0 + q1 / sq * dibf / self.ikf;
        let dqb_bc = dq1_bc * (1.0 + sq) / 2.0 + q1 / sq * dibr / self.ikr;
        let it = (ibf - ibr) / qb;
        let dit_be = (dibf - it * dqb_be) / qb;
        let dit_bc = (-dibr - it * dqb_bc) / qb;
        BjtOp {
            ic: it - ibr / self.br - ilc,
            ib: ibf / self.bf + ile + ibr / self.br + ilc,
            gcc: [
                dit_be,
                dit_bc - dibr / self.br - dilc,
                dibf / self.bf + dile,
                dibr / self.br + dilc,
            ],
            if_qb: ibf / qb,
            dif_qb: (dibf - ibf / qb * dqb_be) / qb,
            ir: ibr,
            dir: dibr,
        }
    }

    /// [`BjtModel::eval`] for a card without reverse knee current, reverse Early
    /// voltage or base–collector leakage (`IKR = VAR = ∞`, `ISC = 0`, as most small-signal
    /// cards): the terms those parameters scale are exact zeros there, so dropping them
    /// gives the general expression's bits (every dropped term is a +0 added to a value
    /// that is never −0) at a shorter dependency chain.
    #[inline]
    fn eval_no_reverse_knee(&self, vbe: f64, vbc: f64, vt: f64) -> BjtOp {
        let vtf = self.nf * vt;
        let (ef, def) = exp_lim(vbe / vtf);
        let ibf = self.is * (ef - 1.0);
        let dibf = self.is * def / vtf;
        let vtr = self.nr * vt;
        let (er, der) = exp_lim(vbc / vtr);
        let ibr = self.is * (er - 1.0);
        let dibr = self.is * der / vtr;
        let (ile, dile) = if self.ise > 0.0 {
            let v = self.ne * vt;
            let (e, de) = exp_lim(vbe / v);
            (self.ise * (e - 1.0), self.ise * de / v)
        } else {
            (0.0, 0.0)
        };
        let den = (1.0 - vbc / self.vaf).max(0.05);
        let q1 = 1.0 / den;
        let dq1_bc = q1 * q1 / self.vaf;
        let q2 = ibf / self.ikf;
        let sq = 4.0f64.mul_add(q2, 1.0).max(1e-12).sqrt();
        let qb = q1 * (1.0 + sq) / 2.0;
        let dqb_be = q1 / sq * dibf / self.ikf;
        let dqb_bc = dq1_bc * (1.0 + sq) / 2.0;
        let it = (ibf - ibr) / qb;
        let dit_be = (dibf - it * dqb_be) / qb;
        let dit_bc = (-dibr - it * dqb_bc) / qb;
        BjtOp {
            ic: it - ibr / self.br,
            ib: ibf / self.bf + ile + ibr / self.br,
            gcc: [
                dit_be,
                dit_bc - dibr / self.br,
                dibf / self.bf + dile,
                dibr / self.br,
            ],
            if_qb: ibf / qb,
            dif_qb: (dibf - ibf / qb * dqb_be) / qb,
            ir: ibr,
            dir: dibr,
        }
    }

    /// Junction charges at `vbe`, `vbc` for operating point `op`.
    #[must_use]
    pub fn charges(&self, vbe: f64, vbc: f64, op: &BjtOp) -> BjtCharge {
        let (qde, cde) = depletion(vbe, self.cje, self.vje, self.mje, self.fc);
        let (qdc, cdc) = depletion(vbc, self.cjc, self.vjc, self.mjc, self.fc);
        self.charges_from(qde, cde, qdc, cdc, op)
    }

    /// The device's depletion laws with their constant terms precomputed, for
    /// [`BjtModel::charges_with`].
    #[must_use]
    pub fn junctions(&self) -> Junctions {
        Junctions {
            be: Junction::new(self.cje, self.vje, self.mje, self.fc),
            bc: Junction::new(self.cjc, self.vjc, self.mjc, self.fc),
        }
    }

    /// [`BjtModel::charges`] with precomputed junctions `j` (from
    /// [`BjtModel::junctions`] of this model); bit-identical, faster.
    #[inline]
    #[must_use]
    pub fn charges_with(&self, j: &Junctions, vbe: f64, vbc: f64, op: &BjtOp) -> BjtCharge {
        let (qde, cde) = j.be.depletion(vbe);
        let (qdc, cdc) = j.bc.depletion(vbc);
        self.charges_from(qde, cde, qdc, cdc, op)
    }

    #[inline]
    fn charges_from(&self, qde: f64, cde: f64, qdc: f64, cdc: f64, op: &BjtOp) -> BjtCharge {
        BjtCharge {
            qbe: self.tf.mul_add(op.if_qb, qde),
            qbc: self.tr.mul_add(op.ir, qdc),
            cbe: self.tf.mul_add(op.dif_qb, cde),
            cbc: self.tr.mul_add(op.dir, cdc),
        }
    }

    /// Emitter voltage of an inverted-mode switch (collector grounded, base driven from
    /// `v_drive` through `r_base`) when `i_load` flows into the emitter. Returns `None`
    /// if Newton fails.
    #[must_use]
    pub fn inverted_switch_ve(
        &self,
        v_drive: f64,
        r_base: f64,
        i_load: f64,
        vt: f64,
    ) -> Option<f64> {
        let rb = r_base + self.rb;
        let (mut vb, mut ve) = (0.7f64.min(v_drive), 0.0);
        for _ in 0..200 {
            let op = self.eval(vb - ve, vb, vt);
            let [cbe, cbc, bbe, bbc] = op.gcc;
            let f1 = (v_drive - vb) / rb - op.ib;
            let f2 = op.ic + op.ib + i_load;
            let j11 = -1.0 / rb - (bbe + bbc);
            let j12 = bbe;
            let j21 = cbe + cbc + bbe + bbc;
            let j22 = -(cbe + bbe);
            let det = j11.mul_add(j22, -(j12 * j21));
            if det == 0.0 || !det.is_finite() {
                return None;
            }
            let dvb = (-f1 * j22 + f2 * j12) / det;
            let dve = (-f2 * j11 + f1 * j21) / det;
            vb += dvb.clamp(-0.05, 0.05);
            ve += dve.clamp(-0.05, 0.05);
            if dvb.abs() < 1e-13 && dve.abs() < 1e-13 {
                return Some(ve);
            }
        }
        None
    }

    /// Large-signal equivalent of a saturated inverted-mode switch at `vt`:
    /// `(r_on, v_offset)` such that `v_emitter ≈ v_offset + r_on · i_load` around
    /// `i_scale`.
    #[must_use]
    pub fn inverted_switch(&self, v_drive: f64, r_base: f64, i_scale: f64, vt: f64) -> (f64, f64) {
        let v0 = self
            .inverted_switch_ve(v_drive, r_base, 0.0, vt)
            .unwrap_or(0.0);
        let vp = self
            .inverted_switch_ve(v_drive, r_base, i_scale, vt)
            .unwrap_or(v0);
        let vm = self
            .inverted_switch_ve(v_drive, r_base, -i_scale, vt)
            .unwrap_or(v0);
        // Collector series resistance of the card (RC = 1 Ω) adds directly.
        (((vp - vm) / (2.0 * i_scale)).max(0.0) + 1.0, v0)
    }
}

#[cfg(test)]
// Exact comparisons check values that are copied, not computed.
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use crate::physics::{kelvin, thermal_voltage};

    fn vt() -> f64 {
        thermal_voltage(kelvin(27.0))
    }

    /// Solve vbe for a given Ic in forward active (vce = 5 V).
    fn vbe_at(ic: f64) -> (f64, BjtOp) {
        let m = Q2N3904;
        let mut vbe = 0.6;
        for _ in 0..100 {
            let op = m.eval(vbe, vbe - 5.0, vt());
            let d = (op.ic - ic) / (op.gcc[0] + op.gcc[1]);
            vbe -= d.clamp(-0.05, 0.05);
        }
        (vbe, m.eval(vbe, vbe - 5.0, vt()))
    }

    #[test]
    fn forward_active_matches_data_sheet() {
        // 2N3904 data sheet: hFE 100–300 at 10 mA/1 V, VBE(on) 0.65–0.85 V at 10 mA.
        let (vbe, op) = vbe_at(10e-3);
        let hfe = op.ic / op.ib;
        assert!((0.65..0.85).contains(&vbe), "vbe {vbe}");
        assert!((100.0..=420.0).contains(&hfe), "hfe {hfe}");
        // High injection: hFE falls at 100 mA (data sheet min 30).
        let (_, op) = vbe_at(100e-3);
        assert!(op.ic / op.ib < hfe, "beta droop");
    }

    #[test]
    fn jacobian_matches_finite_differences() {
        let m = Q2N3904;
        let (vbe, vbc) = (0.68, 0.3);
        let op = m.eval(vbe, vbc, vt());
        let h = 1e-7;
        let p = m.eval(vbe + h, vbc, vt());
        let q = m.eval(vbe, vbc + h, vt());
        let fd = [
            (p.ic - op.ic) / h,
            (q.ic - op.ic) / h,
            (p.ib - op.ib) / h,
            (q.ib - op.ib) / h,
        ];
        for (a, b) in op.gcc.iter().zip(fd) {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1e-9), "{a} vs {b}");
        }
    }

    #[test]
    fn saturation_voltage_is_low() {
        // Data sheet VCE(sat) ≤ 0.2 V at Ic = 10 mA, Ib = 1 mA. Solve vbc for that.
        let m = Q2N3904;
        let (mut vbe, mut vbc) = (0.75, 0.6);
        for _ in 0..300 {
            let op = m.eval(vbe, vbc, vt());
            let [a, b, c, d] = op.gcc;
            let (f1, f2) = (op.ic - 10e-3, op.ib - 1e-3);
            let det = a * d - b * c;
            vbe -= ((f1 * d - f2 * b) / det).clamp(-0.02, 0.02);
            vbc -= ((a * f2 - c * f1) / det).clamp(-0.02, 0.02);
        }
        let vce = vbe - vbc;
        assert!(vce > 0.0 && vce < 0.2, "vce(sat) {vce}");
    }

    #[test]
    fn inverted_switch_is_a_small_resistance() {
        let (r, v0) = Q2N3904.inverted_switch(5.0, 1500.0, 1e-4, vt());
        assert!(r > 1.0 && r < 50.0, "r_on {r}");
        assert!(v0.abs() < 5e-3, "offset {v0}");
    }

    #[test]
    fn saturation_current_rises_with_temperature() {
        let hot = Q2N3904.at_temperature(kelvin(50.0));
        assert!(hot.is > 5.0 * Q2N3904.is);
        assert!(hot.bf > Q2N3904.bf);
    }

    /// A card that takes the general [`BjtModel::eval`] path (finite IKR and VAR, some
    /// base–collector leakage).
    fn general() -> BjtModel {
        BjtModel {
            ikr: 0.05,
            var: 20.0,
            isc: 1e-14,
            ..Q2N3904
        }
    }

    #[test]
    fn general_path_agrees_with_the_fast_path_for_a_plain_card() {
        // Reverse knee, reverse Early voltage and leakage pushed to no effect: the general
        // expression then reduces to the fast one up to rounding.
        let m = BjtModel {
            ikr: 1e300,
            var: 1e300,
            isc: 0.0,
            ..Q2N3904
        };
        for (vbe, vbc) in [
            (0.65, -4.0),
            (0.7, 0.3),
            (0.2, 0.6),
            (-1.0, -1.0),
            (0.75, 0.65),
        ] {
            let a = m.eval(vbe, vbc, vt());
            let b = Q2N3904.eval(vbe, vbc, vt());
            let close = |x: f64, y: f64| (x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1e-30);
            assert!(close(a.ic, b.ic) && close(a.ib, b.ib), "{vbe} {vbc}");
            for (x, y) in a.gcc.iter().zip(b.gcc) {
                assert!(close(*x, y), "{vbe} {vbc}: {x} vs {y}");
            }
            assert!(close(a.if_qb, b.if_qb) && close(a.ir, b.ir) && close(a.dir, b.dir));
            assert!(close(a.dif_qb, b.dif_qb));
        }
    }

    #[test]
    fn general_path_jacobian_matches_finite_differences() {
        let m = general();
        for (vbe, vbc) in [(0.68, 0.3), (0.7, -2.0), (0.4, 0.62)] {
            let op = m.eval(vbe, vbc, vt());
            let h = 1e-7;
            let p = m.eval(vbe + h, vbc, vt());
            let q = m.eval(vbe, vbc + h, vt());
            let fd = [
                (p.ic - op.ic) / h,
                (q.ic - op.ic) / h,
                (p.ib - op.ib) / h,
                (q.ib - op.ib) / h,
            ];
            for (a, b) in op.gcc.iter().zip(fd) {
                assert!((a - b).abs() <= 1e-4 * b.abs().max(1e-9), "{a} vs {b}");
            }
            assert!(
                (op.dif_qb - (p.if_qb - op.if_qb) / h).abs() <= 1e-4 * op.dif_qb.abs().max(1e-9)
            );
            assert!((op.dir - (q.ir - op.ir) / h).abs() <= 1e-4 * op.dir.abs().max(1e-12));
        }
        // Leakage adds base current in reverse saturation.
        let (a, b) = (m.eval(0.0, 0.5, vt()), Q2N3904.eval(0.0, 0.5, vt()));
        assert!(a.ib > b.ib);
    }

    #[test]
    fn junction_exponential_is_continued_linearly() {
        // exp_lim is exp up to 40 and its tangent above, so currents stay finite and
        // monotonic even at absurd junction voltages.
        let (e, de) = exp_lim(40.0);
        assert!((e - 40f64.det_exp()).abs() < 1e-3 * e && (de - e).abs() < f64::EPSILON * e);
        let (e2, de2) = exp_lim(41.0);
        assert!((e2 - 2.0 * 40f64.det_exp()).abs() < 1e-3 * e2);
        assert!((de2 - 40f64.det_exp()).abs() < f64::EPSILON * de2);
        let lo = Q2N3904.eval(1.5, 0.0, vt());
        let hi = Q2N3904.eval(3.0, 0.0, vt());
        assert!(lo.ic.is_finite() && hi.ic.is_finite() && hi.ic > lo.ic);
        assert!(hi.gcc.iter().all(|g| g.is_finite()));
    }

    #[test]
    fn depletion_charge_is_smooth_and_its_derivative_is_the_capacitance() {
        let j = Junction::new(Q2N3904.cjc, Q2N3904.vjc, Q2N3904.mjc, Q2N3904.fc);
        let (q0, c0) = j.depletion(0.0);
        // Zero bias: charge ~0, capacitance the zero-bias value (to the smoothing's 1e-7).
        assert!(q0.abs() < 1e-18, "{q0}");
        assert!((c0 / Q2N3904.cjc - 1.0).abs() < 1e-6, "{c0}");
        // Reverse bias: exactly the SPICE law.
        let v = -5.0;
        let (q, c) = j.depletion(v);
        let a: f64 = 1.0 - v / Q2N3904.vjc;
        assert!((c - Q2N3904.cjc * a.det_powf(-Q2N3904.mjc)).abs() < 1e-24);
        let q_law =
            Q2N3904.cjc * Q2N3904.vjc / (1.0 - Q2N3904.mjc) * (1.0 - a.det_powf(1.0 - Q2N3904.mjc));
        assert!((q - q_law).abs() < 1e-24);
        // dQ/dV = C everywhere, through the forward-bias continuation.
        let mut prev_c = 0.0;
        for i in 0..=120 {
            let v = -3.0 + 0.035 * f64::from(i);
            let h = 1e-6;
            let (qp, _) = j.depletion(v + h);
            let (qm, _) = j.depletion(v - h);
            let (_, c) = j.depletion(v);
            assert!(((qp - qm) / (2.0 * h) - c).abs() <= 1e-6 * c, "v {v}");
            assert!(c >= prev_c, "capacitance rises with forward bias at {v}");
            prev_c = c;
        }
        // A junction without capacitance has neither charge nor capacitance.
        assert_eq!(
            Junction::new(0.0, 0.75, 0.3, 0.5).depletion(0.4),
            (0.0, 0.0)
        );
    }

    #[test]
    fn precomputed_junctions_give_identical_charges() {
        let m = Q2N3904;
        let j = m.junctions();
        for (vbe, vbc) in [(0.7, -3.0), (0.65, 0.55), (-2.0, -7.0), (0.8, 0.8)] {
            let op = m.eval(vbe, vbc, vt());
            let a = m.charges(vbe, vbc, &op);
            let b = m.charges_with(&j, vbe, vbc, &op);
            assert_eq!(a.qbe.to_bits(), b.qbe.to_bits());
            assert_eq!(a.qbc.to_bits(), b.qbc.to_bits());
            assert_eq!(a.cbe.to_bits(), b.cbe.to_bits());
            assert_eq!(a.cbc.to_bits(), b.cbc.to_bits());
            // Diffusion charge on top of depletion: tf·if/qb and tr·ir.
            assert!(
                (a.qbe - j.be.depletion(vbe).0 - m.tf * op.if_qb).abs()
                    <= 1e-30_f64.max(1e-15 * a.qbe.abs())
            );
            assert!(
                (a.qbc - j.bc.depletion(vbc).0 - m.tr * op.ir).abs()
                    <= 1e-30_f64.max(1e-15 * a.qbc.abs())
            );
        }
    }

    #[test]
    fn temperature_scaling_is_identity_at_tnom() {
        let m = Q2N3904.at_temperature(crate::physics::T_NOM_SPICE);
        assert!((m.is / Q2N3904.is - 1.0).abs() < 1e-15);
        assert!((m.ise / Q2N3904.ise - 1.0).abs() < 1e-15);
        assert!((m.bf / Q2N3904.bf - 1.0).abs() < 1e-15);
        let cold = Q2N3904.at_temperature(kelvin(0.0));
        assert!(cold.is < Q2N3904.is && cold.bf < Q2N3904.bf);
        // Leakage scales too when present.
        let g = general().at_temperature(kelvin(60.0));
        assert!(g.isc > general().isc);
    }

    #[test]
    fn drawn_units_spread_around_the_card_and_are_seeded() {
        use crate::rng::Rng;
        use crate::tolerance::{Draw, Tolerances};
        let draw = |seed| Q2N3904.draw(&mut Draw::new(Rng::new(seed), Tolerances::typical()));
        assert_eq!(draw(5), draw(5));
        assert_ne!(draw(5), draw(6));
        let units: Vec<BjtModel> = (0..200).map(draw).collect();
        let mean_ln_is = units
            .iter()
            .map(|u| (u.is / Q2N3904.is).det_ln())
            .sum::<f64>()
            / 200.0;
        assert!(mean_ln_is.abs() < 0.15, "{mean_ln_is}");
        for u in &units {
            assert!(
                u.bf > 0.4 * Q2N3904.bf && u.bf < 1.6 * Q2N3904.bf,
                "{}",
                u.bf
            );
            assert_eq!(u.vje, Q2N3904.vje, "not drawn");
            assert_eq!(u.ikf, Q2N3904.ikf, "not drawn");
        }
    }

    #[test]
    fn inverted_switch_emitter_follows_the_load() {
        let m = Q2N3904;
        let v0 = m.inverted_switch_ve(5.0, 1500.0, 0.0, vt()).unwrap();
        let vp = m.inverted_switch_ve(5.0, 1500.0, 1e-4, vt()).unwrap();
        let vm = m.inverted_switch_ve(5.0, 1500.0, -1e-4, vt()).unwrap();
        assert!(vm < v0 && v0 < vp, "{vm} {v0} {vp}");
        // An undriven base: the switch is off and Newton still converges or gives up.
        let off = m.inverted_switch_ve(0.0, 1500.0, 0.0, vt());
        assert!(off.is_none_or(f64::is_finite));
    }
}
