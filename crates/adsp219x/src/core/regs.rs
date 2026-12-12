//! Register banks and the group-coded register map (ISR Table 8-5, Table 6-1 p6-2).

use crate::decode::Reg;
use crate::units::Acc40;

/// One bank of computational registers.
///
/// `MSTAT.SEC_REG` selects bank 1 for "the AX0, AX1, AY0, AY1, MX0, MX1, MY0, MY1, SI,
/// SB, SE, AR, MR, and SR registers" (HWR "Secondary (Alternate) Data Registers",
/// p2-63). AF is banked too: see open question 5 in [`crate::core`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct DataRegs {
    pub ax0: u16,
    pub ax1: u16,
    pub ay0: u16,
    pub ay1: u16,
    pub ar: u16,
    pub af: u16,
    pub mx0: u16,
    pub mx1: u16,
    pub my0: u16,
    pub my1: u16,
    pub mr: Acc40,
    pub si: u16,
    pub se: u16,
    pub sb: u16,
    pub sr: Acc40,
}

impl DataRegs {
    /// Reads a REG0 (Dreg) register by its 4-bit code (ISR Table 8-5).
    #[must_use]
    #[inline]
    pub const fn dreg(&self, code: u8) -> u16 {
        match code & 0xF {
            0 => self.ax0,
            1 => self.ax1,
            2 => self.mx0,
            3 => self.mx1,
            4 => self.ay0,
            5 => self.ay1,
            6 => self.my0,
            7 => self.my1,
            8 => self.mr.r2(),
            9 => self.sr.r2(),
            10 => self.ar,
            11 => self.si,
            12 => self.mr.r1(),
            13 => self.sr.r1(),
            14 => self.mr.r0(),
            _ => self.sr.r0(),
        }
    }

    /// Writes a REG0 register. MR1/SR1 loads sign-extend into MR2/SR2 (ISR p6-25), MR2/SR2
    /// keep 8 bits (HWR p2-32).
    #[inline]
    pub const fn set_dreg(&mut self, code: u8, v: u16) {
        match code & 0xF {
            0 => self.ax0 = v,
            1 => self.ax1 = v,
            2 => self.mx0 = v,
            3 => self.mx1 = v,
            4 => self.ay0 = v,
            5 => self.ay1 = v,
            6 => self.my0 = v,
            7 => self.my1 = v,
            8 => self.mr = self.mr.with_r2(v),
            9 => self.sr = self.sr.with_r2(v),
            10 => self.ar = v,
            11 => self.si = v,
            12 => self.mr = self.mr.with_r1(v),
            13 => self.sr = self.sr.with_r1(v),
            14 => self.mr = self.mr.with_r0(v),
            _ => self.sr = self.sr.with_r0(v),
        }
    }
}

/// One bank of DAG address registers; `MSTAT.SEC_DAG` selects bank 1 for all of I, M, L
/// and B (HWR "Secondary (Alternate) DAG Registers", p4-4, Figure 4-2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DagRegs {
    /// Index registers I0–I7.
    pub i: [u16; 8],
    /// Modify registers M0–M7.
    pub m: [u16; 8],
    /// Length registers L0–L7 (0 = linear).
    pub l: [u16; 8],
    /// Base registers B0–B7 (system control registers `REG(0x00)`–`REG(0x07)`).
    pub b: [u16; 8],
}

/// Core registers as [`Reg`] values (ISR Table 8-5), for [`super::Core::reg`] and tests.
#[allow(missing_docs)]
pub mod names {
    use crate::decode::Reg;

    macro_rules! regs {
        ($g:literal: $($name:ident = $code:literal),* $(,)?) => {
            $(pub const $name: Reg = Reg::new($g, $code);)*
        };
    }

    regs!(0: AX0 = 0, AX1 = 1, MX0 = 2, MX1 = 3, AY0 = 4, AY1 = 5, MY0 = 6, MY1 = 7,
        MR2 = 8, SR2 = 9, AR = 10, SI = 11, MR1 = 12, SR1 = 13, MR0 = 14, SR0 = 15);
    regs!(1: I0 = 0, I1 = 1, I2 = 2, I3 = 3, M0 = 4, M1 = 5, M2 = 6, M3 = 7,
        L0 = 8, L1 = 9, L2 = 10, L3 = 11, IMASK = 12, IRPTL = 13, ICNTL = 14, STACKA = 15);
    regs!(2: I4 = 0, I5 = 1, I6 = 2, I7 = 3, M4 = 4, M5 = 5, M6 = 6, M7 = 7,
        L4 = 8, L5 = 9, L6 = 10, L7 = 11, CNTR = 14, LPSTACKA = 15);
    regs!(3: ASTAT = 0, MSTAT = 1, SSTAT = 2, LPSTACKP = 3, CCODE = 4, SE = 5, SB = 6,
        PX = 7, DMPG1 = 8, DMPG2 = 9, IOPG = 10, IJPG = 11, STACKP = 15);
}

/// What a REG1/REG2 code addresses.
pub(super) enum DagSel {
    I(usize),
    M(usize),
    L(usize),
}

/// Decodes the DAG part of groups 1 and 2: codes 0–3 = I, 4–7 = M, 8–11 = L; group 1 is
/// DAG1 (registers 0–3), group 2 is DAG2 (4–7).
pub(super) const fn dag_sel(r: Reg) -> Option<DagSel> {
    let base = if r.group == 2 { 4 } else { 0 };
    let n = base + (r.code & 3) as usize;
    match r.code {
        0..=3 => Some(DagSel::I(n)),
        4..=7 => Some(DagSel::M(n)),
        8..=11 => Some(DagSel::L(n)),
        _ => None,
    }
}
