//! Bit-exact decoder for ADSP-219x 24-bit instruction words.
//!
//! Layouts follow the *ADSP-219x DSP Instruction Set Reference* rev 2.0, chapter 8
//! ("Opcode Definitions"); the type numbers below are the manual's. See
//! `analysis/ref/isa_219x.md` for the transcribed tables.
//!
//! Every field is masked with [`bits`] before it is narrowed, so the integer casts in
//! this module cannot lose information; the lints are silenced module-wide for that reason.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

/// Extracts bits `hi..=lo` of `w`.
#[inline]
#[must_use]
pub const fn bits(w: u32, hi: u32, lo: u32) -> u32 {
    (w >> lo) & ((1 << (hi - lo + 1)) - 1)
}

#[inline]
const fn bit(w: u32, n: u32) -> bool {
    (w >> n) & 1 != 0
}

/// Sign-extends the low `width` bits of `v`.
#[inline]
#[must_use]
pub const fn sext(v: u32, width: u32) -> i32 {
    let shift = 32 - width;
    #[allow(clippy::cast_possible_wrap)]
    let v = (v << shift) as i32;
    v >> shift
}

/// A core register: group (RGP 0–3) and 4-bit code within it (ISR Table 8-5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Reg {
    pub group: u8,
    pub code: u8,
}

impl Reg {
    #[must_use]
    pub const fn new(group: u32, code: u32) -> Self {
        Self {
            group: (group & 3) as u8,
            code: (code & 0xF) as u8,
        }
    }
    /// A REG0 (data register) by code.
    #[must_use]
    pub const fn d(code: u32) -> Self {
        Self::new(0, code)
    }
}

/// Condition codes (ISR Table 8-3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cond(pub u8);

impl Cond {
    pub const TRUE: Self = Self(0xF);
    #[must_use]
    pub const fn is_always(self) -> bool {
        self.0 == 0xF
    }
}

/// A DAG index/modify pair: `I` and `M` register numbers (0–7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dag {
    pub i: u8,
    pub m: u8,
}

impl Dag {
    const fn from(g: bool, i: u32, m: u32) -> Self {
        let base = if g { 4 } else { 0 };
        Self {
            i: base + (i & 3) as u8,
            m: base + (m & 3) as u8,
        }
    }
}

/// Second operand of an ALU/MAC operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YOperand {
    /// YOP field (ISR Table 8-10); code 3 means zero.
    Yop(u8),
    /// Type 9 constant, already expanded with `BO` applied.
    Const(u16),
    /// Type 9a: any REG0 register.
    Reg(u8),
    Zero,
    /// MAC squaring: Y = X.
    Square,
}

/// First operand of an ALU/MAC operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XOperand {
    /// XOP field (ISR Table 8-10).
    Xop(u8),
    /// Type 9a: any REG0 register.
    Reg(u8),
}

/// An ALU or multiplier operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Compute {
    /// ALU/MAC function (ISR Table 8-2). `< 0x10` is a MAC op, `>= 0x10` an ALU op.
    pub amf: u8,
    /// Destination: false = AR/MR, true = AF/SR.
    pub z: bool,
    pub x: XOperand,
    pub y: YOperand,
}

impl Compute {
    #[must_use]
    pub const fn is_mac(&self) -> bool {
        self.amf < 0x10
    }
}

/// A shifter operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shift {
    /// Shift function (ISR Table 8-6).
    pub sf: u8,
    pub x: ShiftSrc,
}

/// Shifter input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftSrc {
    /// Type 12 XOP (shifter column of Table 8-10).
    Xop(u8),
    /// REG0 register.
    Reg(u8),
}

/// Two-bit enable/disable or push/pop field: `None` = unchanged, `Some(true)` = enable/push.
///
/// ASSUMPTION (ISR silent, ADSP-218x convention): `0x` = keep, `10` = disable/pop,
/// `11` = enable/push.
pub type Toggle = Option<bool>;

const fn toggle(f: u32) -> Toggle {
    if f & 2 == 0 { None } else { Some(f & 1 != 0) }
}

/// A decoded instruction. Field names follow the ISR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instr {
    /// Type 30.
    Nop,
    /// Type 31.
    Idle(u8),
    /// Type 1: compute with DM read via DAG1 and PM read via DAG2.
    DualRead {
        compute: Option<Compute>,
        dm_dst: u8,
        pm_dst: u8,
        dm: Dag,
        pm: Dag,
    },
    /// Type 3: register ↔ `DM(addr16)`. `reg` is REG0, or an I/M register (groups 1–2).
    DirectDm { reg: Reg, addr: u16, write: bool },
    /// Type 4: compute plus REG0 ↔ `DM(I += M)`.
    ComputeDm {
        compute: Option<Compute>,
        dreg: u8,
        write: bool,
        dag: Dag,
    },
    /// Types 6, 7 and 33: register = immediate (12 bits, zero-extended, for Type 33).
    LoadImm { reg: Reg, value: u16 },
    /// Type 8: compute plus REG0 = REG0.
    ComputeMove {
        compute: Option<Compute>,
        dst: u8,
        src: u8,
    },
    /// Type 8 "generate ALU status only".
    AluStatus(Compute),
    /// Types 9 and 9a: conditional compute.
    CondCompute { compute: Compute, cond: Cond },
    /// Types 10 and 10a: PC-relative jump/call.
    BranchRel {
        offset: i32,
        cond: Cond,
        call: bool,
        delayed: bool,
    },
    /// Type 11: `DO pc+offset UNTIL term`.
    Do { offset: u16, term: Cond },
    /// Type 12: shift plus REG0 ↔ `DM(I += M)`.
    ShiftDm {
        shift: Shift,
        dreg: u8,
        write: bool,
        dag: Dag,
    },
    /// Type 14: shift plus REG0 = REG0.
    ShiftMove { shift: Shift, dst: u8, src: u8 },
    /// Type 15: immediate shift.
    ShiftImm { shift: Shift, exp: i8 },
    /// Type 16: conditional shift.
    CondShift { shift: Shift, cond: Cond },
    /// Type 17: any register = any register.
    Move { dst: Reg, src: Reg },
    /// Type 18: ENA/DIS, fields in order TI, MM, AS, OL, BR, SR, SD, INT.
    Mode([Toggle; 8]),
    /// Type 19: indirect jump/call through `IJPG:I`.
    BranchInd {
        i: u8,
        cond: Cond,
        call: bool,
        delayed: bool,
    },
    /// Type 20: RTS/RTI.
    Return {
        rti: bool,
        single_step: bool,
        cond: Cond,
        delayed: bool,
    },
    /// Type 21: `MODIFY(I += M)`.
    Modify { dag: Dag },
    /// Type 21a: `MODIFY(I += imm8)`.
    ModifyImm { i: u8, imm: i8 },
    /// Type 22: `DM(I += M) = data16` (two words).
    StoreDm16 { dag: Dag, value: u16 },
    /// Type 22a: `PM(I += M) = data24` (two words).
    StorePm24 { dag: Dag, value: u32 },
    /// Type 23.
    Divq { xop: u8 },
    /// Type 24.
    Divs { xop: u8, yop: u8 },
    /// Type 25: SAT MR (`sr == false`) / SR.
    Sat { sr: bool },
    /// Type 26: PUSH/POP PC, LOOP, STS; FLUSH CACHE.
    Stack {
        flush_cache: bool,
        pc: Toggle,
        lp: Toggle,
        sts: Toggle,
    },
    /// Type 29: REG0 ↔ `DM(I ± imm8)`.
    DmImmOffset {
        dreg: u8,
        i: u8,
        imm: i8,
        update: bool,
        write: bool,
    },
    /// Type 32: any register ↔ `DM/PM(I ± M)`.
    RegMem {
        reg: Reg,
        dag: Dag,
        pm: bool,
        update: bool,
        write: bool,
    },
    /// Type 32a: `DM(I += M) = DAG reg`, plus `DAG reg = I`.
    DagStore { reg: Reg, dag: Dag, update: bool },
    /// Type 34: REG0 ↔ `IO(addr10)`.
    Io { dreg: u8, addr: u16, write: bool },
    /// Type 35: REG0 ↔ `REG(addr8)` (system control registers).
    SysReg { dreg: u8, addr: u8, write: bool },
    /// Type 36: long jump/call (two words).
    LongBranch { addr: u32, cond: Cond, call: bool },
    /// Type 37: SETINT / CLRINT.
    IntCtl { clear: bool, bit: u8 },
    /// No defined encoding.
    Undefined(u32),
}

impl Instr {
    /// Instruction length in words.
    #[must_use]
    pub const fn words(&self) -> u32 {
        match self {
            Self::StoreDm16 { .. } | Self::StorePm24 { .. } | Self::LongBranch { .. } => 2,
            _ => 1,
        }
    }
}

const fn compute(amf: u32, z: bool, x: XOperand, y: YOperand) -> Option<Compute> {
    if amf == 0 {
        None
    } else {
        Some(Compute {
            amf: amf as u8,
            z,
            x,
            y,
        })
    }
}

const fn std_compute(w: u32, z: bool) -> Option<Compute> {
    compute(
        bits(w, 17, 13),
        z,
        XOperand::Xop(bits(w, 10, 8) as u8),
        YOperand::Yop(bits(w, 12, 11) as u8),
    )
}

const fn dag(w: u32, g_bit: u32) -> Dag {
    Dag::from(bit(w, g_bit), bits(w, 3, 2), bits(w, 1, 0))
}

/// Decodes one instruction. `next` is the following word, used only by two-word forms.
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn decode(w: u32, next: u32) -> Instr {
    let w = w & 0xFF_FFFF;
    let top = bits(w, 23, 16);
    let i_g = |g_bit| (u8::from(bit(w, g_bit)) << 2) | bits(w, 3, 2) as u8;

    match bits(w, 23, 20) {
        // 11xx: Type 1.
        0xC..=0xF => Instr::DualRead {
            compute: std_compute(w, false),
            dm_dst: bits(w, 19, 18) as u8,
            pm_dst: bits(w, 21, 20) as u8,
            dm: Dag::from(false, bits(w, 3, 2), bits(w, 1, 0)),
            pm: Dag::from(true, bits(w, 7, 6), bits(w, 5, 4)),
        },
        // 10xx: Type 3.
        0x8..=0xB => {
            let code = bits(w, 3, 0);
            let reg = if bit(w, 21) {
                // Table 8-9: 0000-0111 = I0-I7, 1000-1111 = M0-M7.
                let n = code & 7;
                Reg::new(1 + n / 4, (code >> 3) * 4 + n % 4)
            } else {
                Reg::d(code)
            };
            Instr::DirectDm {
                reg,
                addr: bits(w, 19, 4) as u16,
                write: bit(w, 20),
            }
        }
        // 011x: Type 4.
        0x6 | 0x7 => Instr::ComputeDm {
            compute: std_compute(w, bit(w, 18)),
            dreg: bits(w, 7, 4) as u8,
            write: bit(w, 19),
            dag: dag(w, 20),
        },
        // 0101 / 0100 / 0011: Types 7, 6, 7.
        0x3..=0x5 => Instr::LoadImm {
            reg: Reg::new(
                match bits(w, 23, 20) {
                    0x4 => 0,
                    0x5 => 1,
                    _ => 2,
                },
                bits(w, 3, 0),
            ),
            value: bits(w, 19, 4) as u16,
        },
        // 0010: Types 8, 9, 9a.
        0x2 => {
            let z = bit(w, 18);
            let amf = bits(w, 17, 13);
            let xop = XOperand::Xop(bits(w, 10, 8) as u8);
            if bit(w, 19) {
                let c = compute(amf, z, xop, YOperand::Yop(bits(w, 12, 11) as u8));
                return match c {
                    Some(c) if bits(w, 7, 0) == 0b1010_1010 => Instr::AluStatus(c),
                    _ => Instr::ComputeMove {
                        compute: c,
                        dst: bits(w, 7, 4) as u8,
                        src: bits(w, 3, 0) as u8,
                    },
                };
            }
            let cond = Cond(bits(w, 3, 0) as u8);
            let square = amf < 0x10 && bits(w, 12, 11) == 0 && bits(w, 7, 4) == 0b0001;
            let (x, y, cond) = match bits(w, 5, 4) {
                0b10 => (
                    XOperand::Reg(bits(w, 11, 8) as u8),
                    if bit(w, 12) {
                        YOperand::Zero
                    } else {
                        YOperand::Reg(bits(w, 3, 0) as u8)
                    },
                    Cond::TRUE,
                ),
                0b01 if square => (xop, YOperand::Square, cond),
                0b01 | 0b11 => {
                    let k = 1u16 << (bits(w, 12, 11) << 2 | bits(w, 7, 6));
                    (xop, YOperand::Const(if bit(w, 5) { !k } else { k }), cond)
                }
                _ => (
                    xop,
                    match bits(w, 12, 11) {
                        0b11 => YOperand::Zero,
                        y => YOperand::Yop(y as u8),
                    },
                    cond,
                ),
            };
            Instr::CondCompute {
                compute: Compute {
                    amf: amf as u8,
                    z,
                    x,
                    y,
                },
                cond,
            }
        }
        // 0001: Types 10, 10a, 11, 12, 14, 32, 32a, 33.
        0x1 => match bits(w, 19, 17) {
            0b110 | 0b111 => Instr::BranchRel {
                // Type 10a: offset16 = {b1:0, b17:4}.
                offset: sext(bits(w, 1, 0) << 14 | bits(w, 17, 4), 16),
                cond: Cond::TRUE,
                call: bit(w, 2),
                delayed: bit(w, 3),
            },
            0b100 | 0b101 => Instr::BranchRel {
                offset: sext(bits(w, 16, 4), 13),
                cond: Cond(bits(w, 3, 0) as u8),
                call: false,
                delayed: bit(w, 17),
            },
            0b001 => Instr::ShiftDm {
                shift: Shift {
                    sf: bits(w, 15, 12) as u8,
                    x: ShiftSrc::Xop(bits(w, 10, 8) as u8),
                },
                dreg: bits(w, 7, 4) as u8,
                write: bit(w, 11),
                dag: dag(w, 16),
            },
            _ => match top {
                0x16 => Instr::Do {
                    offset: bits(w, 15, 4) as u16,
                    term: Cond(bits(w, 3, 0) as u8),
                },
                0x15 => {
                    let reg = Reg::new(bits(w, 9, 8), bits(w, 7, 4));
                    if !bit(w, 11) {
                        Instr::RegMem {
                            reg,
                            dag: dag(w, 13),
                            pm: bit(w, 15),
                            update: bit(w, 14),
                            write: bit(w, 12),
                        }
                    } else if bits(w, 12, 10) == 0b110 && !bit(w, 15) {
                        Instr::DagStore {
                            reg,
                            dag: dag(w, 13),
                            update: bit(w, 14),
                        }
                    } else {
                        Instr::Undefined(w)
                    }
                }
                0x14 => Instr::ShiftMove {
                    shift: Shift {
                        sf: bits(w, 15, 12) as u8,
                        x: ShiftSrc::Reg(bits(w, 11, 8) as u8),
                    },
                    dst: bits(w, 7, 4) as u8,
                    src: bits(w, 3, 0) as u8,
                },
                0x10 => Instr::LoadImm {
                    reg: Reg::new(3, bits(w, 3, 0)),
                    value: bits(w, 15, 4) as u16,
                },
                // 0x17 is the undocumented "Type 7A"; 0x11 is unassigned.
                _ => Instr::Undefined(w),
            },
        },
        // 0000.
        _ => match top {
            0x0F if bits(w, 15, 12) < 8 => Instr::ShiftImm {
                shift: Shift {
                    sf: bits(w, 15, 12) as u8,
                    x: ShiftSrc::Reg(bits(w, 11, 8) as u8),
                },
                exp: bits(w, 7, 0) as u8 as i8,
            },
            0x0E => Instr::CondShift {
                shift: Shift {
                    sf: bits(w, 15, 12) as u8,
                    x: ShiftSrc::Reg(bits(w, 11, 8) as u8),
                },
                cond: Cond(bits(w, 3, 0) as u8),
            },
            0x0D => Instr::Move {
                dst: Reg::new(bits(w, 11, 10), bits(w, 7, 4)),
                src: Reg::new(bits(w, 9, 8), bits(w, 3, 0)),
            },
            0x0C => Instr::Mode(std::array::from_fn(|k| {
                let hi = 15 - 2 * k as u32;
                toggle(bits(w, hi, hi - 1))
            })),
            0x0B => Instr::BranchInd {
                i: i_g(13),
                cond: Cond(bits(w, 7, 4) as u8),
                call: bit(w, 14),
                delayed: bit(w, 15),
            },
            0x0A => Instr::Return {
                rti: bit(w, 14),
                single_step: bit(w, 13),
                cond: Cond(bits(w, 7, 4) as u8),
                delayed: bit(w, 15),
            },
            // Type 29. ASSUMPTION: DRU (b15:14) holds the upper two bits of the DREG code;
            // the ISR contradicts itself here.
            0x08 | 0x09 => Instr::DmImmOffset {
                dreg: (bits(w, 15, 14) << 2 | bits(w, 1, 0)) as u8,
                i: i_g(13),
                imm: bits(w, 11, 4) as u8 as i8,
                update: bit(w, 16),
                write: bit(w, 12),
            },
            0x07 => match bits(w, 15, 14) {
                0b11 => Instr::StorePm24 {
                    dag: dag(w, 13),
                    value: bits(next, 19, 12) << 16 | bits(w, 11, 4) << 8 | bits(next, 7, 0),
                },
                0b10 => Instr::StoreDm16 {
                    dag: dag(w, 13),
                    value: (bits(next, 19, 12) << 8 | bits(w, 11, 4)) as u16,
                },
                _ => Instr::IntCtl {
                    clear: bit(w, 5),
                    bit: bits(w, 3, 0) as u8,
                },
            },
            0x06 if bit(w, 15) => Instr::Io {
                dreg: bits(w, 3, 0) as u8,
                addr: (bits(w, 14, 13) << 8 | bits(w, 11, 4)) as u16,
                write: bit(w, 12),
            },
            0x06 => Instr::SysReg {
                dreg: bits(w, 3, 0) as u8,
                addr: bits(w, 11, 4) as u8,
                write: bit(w, 12),
            },
            0x05 => Instr::LongBranch {
                addr: bits(w, 11, 4) << 16 | bits(next, 19, 4),
                cond: Cond(bits(w, 3, 0) as u8),
                call: bit(w, 12),
            },
            0x04 => Instr::Stack {
                flush_cache: bit(w, 7),
                pc: toggle(bits(w, 6, 5)),
                lp: toggle(bits(w, 4, 3)),
                sts: toggle(bits(w, 1, 0)),
            },
            0x03 => match bits(w, 15, 13) {
                0b110 if bits(w, 12, 11) == 0b10 => Instr::Divq {
                    xop: bits(w, 10, 8) as u8,
                },
                0b100 => Instr::Divs {
                    xop: bits(w, 10, 8) as u8,
                    yop: bits(w, 12, 11) as u8,
                },
                0b000..=0b011 => Instr::Sat { sr: bit(w, 14) },
                _ => Instr::Undefined(w),
            },
            0x02 if !bit(w, 15) => Instr::Idle(bits(w, 3, 0) as u8),
            0x01 if bit(w, 15) => Instr::Modify { dag: dag(w, 13) },
            0x01 => Instr::ModifyImm {
                i: i_g(13),
                imm: bits(w, 11, 4) as u8 as i8,
            },
            0x00 => Instr::Nop,
            _ => Instr::Undefined(w),
        },
    }
}
