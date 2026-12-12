//! ADI-style assembly text for decoded instructions.

use std::fmt::{self, Display, Formatter};

use crate::decode::{Compute, Cond, Dag, Instr, Reg, Shift, ShiftSrc, Toggle, XOperand, YOperand};

const REG_NAMES: [[&str; 16]; 4] = [
    [
        "AX0", "AX1", "MX0", "MX1", "AY0", "AY1", "MY0", "MY1", "MR2", "SR2", "AR", "SI", "MR1",
        "SR1", "MR0", "SR0",
    ],
    [
        "I0", "I1", "I2", "I3", "M0", "M1", "M2", "M3", "L0", "L1", "L2", "L3", "IMASK", "IRPTL",
        "ICNTL", "STACKA",
    ],
    [
        "I4", "I5", "I6", "I7", "M4", "M5", "M6", "M7", "L4", "L5", "L6", "L7", "R2_C", "R2_D",
        "CNTR", "LPSTACKA",
    ],
    [
        "ASTAT", "MSTAT", "SSTAT", "LPSTACKP", "CCODE", "SE", "SB", "PX", "DMPG1", "DMPG2", "IOPG",
        "IJPG", "R3_C", "R3_D", "R3_E", "STACKP",
    ],
];

const COND_NAMES: [&str; 16] = [
    "EQ",
    "NE",
    "GT",
    "LE",
    "LT",
    "GE",
    "AV",
    "NOT AV",
    "AC",
    "NOT AC",
    "SWCOND",
    "NOT SWCOND",
    "MV",
    "NOT MV",
    "NOT CE",
    "TRUE",
];

const X_ALU: [&str; 8] = ["AX0", "AX1", "AR", "MR0", "MR1", "MR2", "SR0", "SR1"];
const X_MAC: [&str; 8] = ["MX0", "MX1", "AR", "MR0", "MR1", "MR2", "SR0", "SR1"];
const X_SHIFT: [&str; 8] = ["SI", "SR2", "AR", "MR0", "MR1", "MR2", "SR0", "SR1"];
const Y_ALU: [&str; 4] = ["AY0", "AY1", "AF", "0"];
const Y_MAC: [&str; 4] = ["MY0", "MY1", "SR1", "0"];

impl Display for Reg {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(REG_NAMES[usize::from(self.group)][usize::from(self.code)])
    }
}

fn dreg(code: u8) -> &'static str {
    REG_NAMES[0][usize::from(code & 0xF)]
}

impl Display for Cond {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(COND_NAMES[usize::from(self.0 & 0xF)])
    }
}

/// `IF cond ` prefix, empty for TRUE.
struct If(Cond);

impl Display for If {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.0.is_always() {
            Ok(())
        } else {
            write!(f, "IF {} ", self.0)
        }
    }
}

struct Post(Dag, bool);

impl Display for Post {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let Self(Dag { i, m }, update) = *self;
        write!(f, "I{i} {} M{m}", if update { "+=" } else { "+" })
    }
}

impl Display for Compute {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mac = self.is_mac();
        let x = match self.x {
            XOperand::Xop(c) => (if mac { X_MAC } else { X_ALU })[usize::from(c & 7)],
            XOperand::Reg(c) => dreg(c),
        };
        let y = match self.y {
            YOperand::Yop(c) => (if mac { Y_MAC } else { Y_ALU })[usize::from(c & 3)].to_owned(),
            YOperand::Const(k) => format!("{k:#x}"),
            YOperand::Reg(c) => dreg(c).to_owned(),
            YOperand::Zero => "0".to_owned(),
            YOperand::Square => x.to_owned(),
        };
        let dst = match (mac, self.z) {
            (true, false) => "MR",
            (true, true) => "SR",
            (false, false) => "AR",
            (false, true) => "AF",
        };
        let mode = ["(RND)", "(SS)", "(SU)", "(US)", "(UU)"];
        let m = |amf: u8| {
            if amf < 4 {
                mode[0]
            } else {
                mode[usize::from(amf & 3) + 1]
            }
        };
        match self.amf {
            0x01 | 0x04..=0x07 => write!(f, "{dst} = {x} * {y} {}", m(self.amf)),
            0x02 | 0x08..=0x0B => write!(f, "{dst} = {dst} + {x} * {y} {}", m(self.amf)),
            0x03 | 0x0C..=0x0F => write!(f, "{dst} = {dst} - {x} * {y} {}", m(self.amf)),
            0x10 => write!(f, "{dst} = {y}"),
            0x11 => write!(f, "{dst} = {y} + 1"),
            0x12 => write!(f, "{dst} = {x} + {y} + C"),
            0x13 => write!(f, "{dst} = {x} + {y}"),
            0x14 => write!(f, "{dst} = NOT {y}"),
            0x15 => write!(f, "{dst} = -{y}"),
            0x16 => write!(f, "{dst} = {x} - {y} + C - 1"),
            0x17 => write!(f, "{dst} = {x} - {y}"),
            0x18 => write!(f, "{dst} = {y} - 1"),
            0x19 => write!(f, "{dst} = {y} - {x}"),
            0x1A => write!(f, "{dst} = {y} - {x} + C - 1"),
            0x1B => write!(f, "{dst} = NOT {x}"),
            0x1C => write!(f, "{dst} = {x} AND {y}"),
            0x1D => write!(f, "{dst} = {x} OR {y}"),
            0x1E => write!(f, "{dst} = {x} XOR {y}"),
            0x1F => write!(f, "{dst} = ABS {x}"),
            _ => write!(f, "{dst} = ?amf{:#x}", self.amf),
        }
    }
}

impl Display for Shift {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let x = match self.x {
            ShiftSrc::Xop(c) => X_SHIFT[usize::from(c & 7)],
            ShiftSrc::Reg(c) => dreg(c),
        };
        let (dst, or) = match self.sf {
            0xC..=0xE => ("SE", ""),
            0xF => ("SB", ""),
            sf if sf & 1 == 1 => ("SR", "SR OR "),
            _ => ("SR", ""),
        };
        let op = ["LSHIFT", "ASHIFT", "NORM", "EXP"][usize::from(self.sf >> 2)];
        let hl = match self.sf {
            0xD => "(HIX)",
            0xF => "",
            sf if sf & 2 == 0 => "(HI)",
            _ => "(LO)",
        };
        if self.sf == 0xF {
            write!(f, "{dst} = EXPADJ {x}")
        } else if self.sf >= 0xC {
            write!(f, "{dst} = EXP {x} {hl}")
        } else {
            write!(f, "{dst} = {or}{op} {x} {hl}")
        }
    }
}

fn toggles(f: &mut Formatter<'_>, verb: [&str; 2], names: &[&str], ops: &[Toggle]) -> fmt::Result {
    let parts: Vec<String> = names
        .iter()
        .zip(ops)
        .filter_map(|(n, t)| t.map(|on| format!("{} {n}", verb[usize::from(on)])))
        .collect();
    if parts.is_empty() {
        f.write_str("NOP /* empty mode/stack op */")
    } else {
        f.write_str(&parts.join(", "))
    }
}

impl Display for Instr {
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let c = |c: &Option<Compute>| c.map(|c| format!("{c}, ")).unwrap_or_default();
        match self {
            Self::Nop => f.write_str("NOP"),
            Self::Idle(n) => write!(f, "IDLE {n}"),
            Self::DualRead {
                compute,
                dm_dst,
                pm_dst,
                dm,
                pm,
            } => write!(
                f,
                "{}{} = DM({}), {} = PM({})",
                c(compute),
                ["AX0", "AX1", "MX0", "MX1"][usize::from(*dm_dst)],
                Post(*dm, true),
                ["AY0", "AY1", "MY0", "MY1"][usize::from(*pm_dst)],
                Post(*pm, true)
            ),
            Self::DirectDm {
                reg,
                addr,
                write: true,
            } => write!(f, "DM({addr:#06x}) = {reg}"),
            Self::DirectDm {
                reg,
                addr,
                write: false,
            } => write!(f, "{reg} = DM({addr:#06x})"),
            Self::ComputeDm {
                compute,
                dreg: r,
                write: true,
                dag,
            } => {
                write!(f, "{}DM({}) = {}", c(compute), Post(*dag, true), dreg(*r))
            }
            Self::ComputeDm {
                compute,
                dreg: r,
                write: false,
                dag,
            } => {
                write!(f, "{}{} = DM({})", c(compute), dreg(*r), Post(*dag, true))
            }
            Self::LoadImm { reg, value } => write!(f, "{reg} = {value:#x}"),
            Self::ComputeMove { compute, dst, src } => {
                write!(f, "{}{} = {}", c(compute), dreg(*dst), dreg(*src))
            }
            Self::AluStatus(k) => write!(f, "NONE = {k}"),
            Self::CondCompute { compute, cond } => write!(f, "{}{compute}", If(*cond)),
            Self::BranchRel {
                offset,
                cond,
                call,
                delayed,
            } => write!(
                f,
                "{}{} {offset:+}{}",
                If(*cond),
                if *call { "CALL" } else { "JUMP" },
                if *delayed { " (DB)" } else { "" }
            ),
            Self::Do { offset, term } => {
                if term.0 == 0xF {
                    write!(f, "DO +{offset} UNTIL FOREVER")
                } else if term.0 == 0xE {
                    write!(f, "DO +{offset} UNTIL CE")
                } else {
                    write!(f, "DO +{offset} UNTIL {term}")
                }
            }
            Self::ShiftDm {
                shift,
                dreg: r,
                write: true,
                dag,
            } => write!(f, "{shift}, DM({}) = {}", Post(*dag, true), dreg(*r)),
            Self::ShiftDm {
                shift,
                dreg: r,
                write: false,
                dag,
            } => write!(f, "{shift}, {} = DM({})", dreg(*r), Post(*dag, true)),
            Self::ShiftMove { shift, dst, src } => {
                write!(f, "{shift}, {} = {}", dreg(*dst), dreg(*src))
            }
            Self::ShiftImm { shift, exp } => {
                let s = shift.to_string();
                let (head, tail) = s.rsplit_once(' ').unwrap_or((&s, ""));
                write!(f, "{head} BY {exp} {tail}")
            }
            Self::CondShift { shift, cond } => write!(f, "{}{shift}", If(*cond)),
            Self::Move { dst, src } => write!(f, "{dst} = {src}"),
            Self::Mode(t) => toggles(
                f,
                ["DIS", "ENA"],
                &[
                    "TI", "M_MODE", "AR_SAT", "AV_LATCH", "BIT_REV", "SEC_REG", "SEC_DAG", "INT",
                ],
                t,
            ),
            Self::BranchInd {
                i,
                cond,
                call,
                delayed,
            } => write!(
                f,
                "{}{} (I{i}){}",
                If(*cond),
                if *call { "CALL" } else { "JUMP" },
                if *delayed { " (DB)" } else { "" }
            ),
            Self::Return {
                rti,
                single_step,
                cond,
                delayed,
            } => write!(
                f,
                "{}{}{}{}",
                If(*cond),
                if *rti { "RTI" } else { "RTS" },
                if *single_step { " (SS)" } else { "" },
                if *delayed { " (DB)" } else { "" }
            ),
            Self::Modify { dag } => write!(f, "MODIFY({})", Post(*dag, true)),
            Self::ModifyImm { i, imm } => write!(f, "MODIFY(I{i} += {imm})"),
            Self::StoreDm16 { dag, value } => write!(f, "DM({}) = {value:#06x}", Post(*dag, true)),
            Self::StorePm24 { dag, value } => write!(f, "PM({}) = {value:#08x}", Post(*dag, true)),
            Self::Divq { xop } => write!(f, "DIVQ {}", X_ALU[usize::from(*xop & 7)]),
            Self::Divs { xop, yop } => write!(
                f,
                "DIVS {}, {}",
                Y_ALU[usize::from(*yop & 3)],
                X_ALU[usize::from(*xop & 7)]
            ),
            Self::Sat { sr } => write!(f, "SAT {}", if *sr { "SR" } else { "MR" }),
            Self::Stack {
                flush_cache,
                pc,
                lp,
                sts,
            } => {
                if *flush_cache {
                    f.write_str("FLUSH CACHE")?;
                    if pc.is_none() && lp.is_none() && sts.is_none() {
                        return Ok(());
                    }
                    f.write_str(", ")?;
                }
                toggles(
                    f,
                    ["POP", "PUSH"],
                    &["PC", "LOOP", "STS"],
                    &[*pc, *lp, *sts],
                )
            }
            Self::DmImmOffset {
                dreg: r,
                i,
                imm,
                update,
                write,
            } => {
                let addr = format!("I{i} {} {imm}", if *update { "+=" } else { "+" });
                if *write {
                    write!(f, "DM({addr}) = {}", dreg(*r))
                } else {
                    write!(f, "{} = DM({addr})", dreg(*r))
                }
            }
            Self::RegMem {
                reg,
                dag,
                pm,
                update,
                write,
            } => {
                let mem = format!("{}({})", if *pm { "PM" } else { "DM" }, Post(*dag, *update));
                if *write {
                    write!(f, "{mem} = {reg}")
                } else {
                    write!(f, "{reg} = {mem}")
                }
            }
            Self::DagStore { reg, dag, update } => {
                write!(f, "DM({}) = {reg}, {reg} = I{}", Post(*dag, *update), dag.i)
            }
            Self::Io {
                dreg: r,
                addr,
                write: true,
            } => write!(f, "IO({addr:#05x}) = {}", dreg(*r)),
            Self::Io {
                dreg: r,
                addr,
                write: false,
            } => write!(f, "{} = IO({addr:#05x})", dreg(*r)),
            Self::SysReg {
                dreg: r,
                addr,
                write: true,
            } => write!(f, "REG({addr:#04x}) = {}", dreg(*r)),
            Self::SysReg {
                dreg: r,
                addr,
                write: false,
            } => write!(f, "{} = REG({addr:#04x})", dreg(*r)),
            Self::LongBranch { addr, cond, call } => {
                write!(
                    f,
                    "{}{} {addr:#08x}",
                    If(*cond),
                    if *call { "LCALL" } else { "LJUMP" }
                )
            }
            Self::IntCtl { clear, bit } => {
                write!(f, "{} {bit}", if *clear { "CLRINT" } else { "SETINT" })
            }
            Self::Undefined(w) => write!(f, ".word {w:#08x}  /* undefined */"),
        }
    }
}
