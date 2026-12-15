//! Register file access, DAG address generation and data memory accesses.

use super::effects::EffReg;
use super::regs::{DagRegs, DagSel, DataRegs, dag_sel};
use super::{Access, Bus, Core, DM16_BASE, EXTERNAL_BLOCK, INTERLOCK, MemAcc, cactl, sstat};
use crate::decode::Reg;
use crate::units::Mstat;

/// MSTAT bits by effect latency for `REG = value` and `POP STS` (ISR Table 6-2).
const MSTAT_LAT0: u16 = Mstat::AV_LATCH | 0xFF80;
const MSTAT_LAT1: u16 = Mstat::SEC_REG | Mstat::AR_SAT | Mstat::M_MODE | Mstat::TIMER;
const MSTAT_LAT3: u16 = Mstat::BIT_REV | Mstat::SEC_DAG;

/// Internal block (0–3) of a 24-bit address, or [`EXTERNAL_BLOCK`].
pub(super) const fn block_of(addr: u32) -> u8 {
    if addr >> 16 == 0 {
        ((addr >> 14) & 3) as u8
    } else {
        EXTERNAL_BLOCK
    }
}

impl Core {
    /// Active computational register bank.
    #[inline]
    pub(super) fn r(&self) -> &DataRegs {
        &self.d[usize::from(self.eff.get(EffReg::Mstat) & Mstat::SEC_REG)]
    }

    #[inline]
    pub(super) fn r_mut(&mut self) -> &mut DataRegs {
        &mut self.d[usize::from(self.eff.get(EffReg::Mstat) & Mstat::SEC_REG)]
    }

    /// Active DAG register bank.
    #[inline]
    pub(super) fn g(&self) -> &DagRegs {
        &self.dag[usize::from(self.eff.get(EffReg::Mstat) & Mstat::SEC_DAG != 0)]
    }

    #[inline]
    pub(super) fn g_mut(&mut self) -> &mut DagRegs {
        &mut self.dag[usize::from(self.eff.get(EffReg::Mstat) & Mstat::SEC_DAG != 0)]
    }

    /// SSTAT, assembled from the stack pointers (HWR Figure A-3).
    pub(super) const fn sstat(&self) -> u16 {
        let mut s = 0;
        if self.pc_sp == 0 {
            s |= sstat::PCSTKEMPTY;
        }
        if self.pc_sp == super::PC_STACK_DEPTH {
            s |= sstat::PCSTKFULL;
        }
        if Self::pc_level(self.pc_sp) {
            s |= sstat::PCSTKLVL;
        }
        if self.loop_sp == 0 {
            s |= sstat::LPSTKEMPTY;
        }
        if self.loop_sp == super::LOOP_STACK_DEPTH {
            s |= sstat::LPSTKFULL;
        }
        if self.sts_sp == 0 {
            s |= sstat::STSSTKEMPTY;
        }
        if self.stk_overflow {
            s |= sstat::STKOVERFLOW;
        }
        s
    }

    /// Reads any register (ISR Table 8-5). Reserved codes read 0.
    pub(super) fn read_reg(&self, r: Reg) -> u16 {
        match r.group & 3 {
            0 => self.r().dreg(r.code),
            g @ (1 | 2) => match dag_sel(r) {
                Some(DagSel::I(n)) => self.g().i[n],
                Some(DagSel::M(n)) => self.g().m[n],
                Some(DagSel::L(n)) => self.g().l[n],
                None => match (g, r.code) {
                    (1, 12) => self.imask,
                    (1, 13) => self.irptl,
                    (1, 14) => self.icntl,
                    (1, _) => self.stacka,
                    (_, 14) => self.cntr,
                    (_, 15) => self.lpstacka,
                    _ => 0,
                },
            },
            _ => match r.code {
                0 => self.astat,
                1 => self.mstat,
                2 => self.sstat(),
                3 => self.lpstackp,
                4 => self.ccode,
                5 => self.r().se,
                6 => self.r().sb,
                7 => self.px,
                8 => self.dmpg1,
                9 => self.dmpg2,
                10 => self.iopg,
                11 => self.ijpg,
                15 => self.stackp,
                _ => 0,
            },
        }
    }

    /// Writes any register as an instruction executing in the current cycle would:
    /// effect latencies (ISR Table 6-2) and DAG interlocks (HWR p4-21) are recorded.
    pub(super) fn write_reg(&mut self, r: Reg, v: u16) {
        let now = self.cycle;
        let ready = now + INTERLOCK;
        match r.group & 3 {
            0 => self.r_mut().set_dreg(r.code, v),
            g @ (1 | 2) => match dag_sel(r) {
                Some(DagSel::I(n)) => {
                    self.g_mut().i[n] = v;
                    self.ready_i[n] = ready;
                    self.ready_max = ready;
                }
                Some(DagSel::M(n)) => {
                    self.g_mut().m[n] = v;
                    self.ready_m[n] = ready;
                    self.ready_max = ready;
                }
                Some(DagSel::L(n)) => {
                    self.g_mut().l[n] = v;
                    self.ready_i[n] = ready;
                    self.ready_max = ready;
                }
                None => match (g, r.code) {
                    (1, 12) => {
                        self.imask = v;
                        self.eff.write(EffReg::Imask, now, 1, 0xFFFF, v);
                    }
                    // ASSUMPTION(HWR Table 3-2): IRPTL's listed latency of 1 is the
                    // latch-to-recognition cycle, so the register itself changes now.
                    (1, 13) => self.irptl = v,
                    (1, 14) => {
                        self.icntl = v;
                        self.eff.write(EffReg::Icntl, now, 1, 0xFFFF, v);
                    }
                    (1, _) => self.stacka = v,
                    (_, 14) => {
                        self.cntr = v;
                        self.eff.write(EffReg::Cntr, now, 1, 0xFFFF, v);
                    }
                    (_, 15) => self.lpstacka = v,
                    _ => {}
                },
            },
            _ => match r.code {
                0 => {
                    self.astat = v;
                    self.eff.write(EffReg::Astat, now, 1, 0xFFFF, v);
                }
                1 => self.write_mstat(v),
                3 => self.lpstackp = v & 0x80FF,
                4 => {
                    self.ccode = v;
                    self.eff.write(EffReg::Ccode, now, 1, 0xFFFF, v);
                }
                5 => self.r_mut().se = v,
                6 => self.r_mut().sb = v,
                7 => self.px = v & 0xFF,
                c @ 8..=11 => {
                    let v = v & 0xFF;
                    match c {
                        8 => self.dmpg1 = v,
                        9 => self.dmpg2 = v,
                        10 => self.iopg = v,
                        _ => self.ijpg = v,
                    }
                    self.ready_pg[usize::from(c - 8)] = ready;
                    self.ready_max = ready;
                }
                15 => self.stackp = v & 0xFF,
                // SSTAT is read-only; codes 12–14 are reserved.
                _ => {}
            },
        }
    }

    /// `MSTAT = v` or `POP STS`: per-bit latencies of ISR Table 6-2.
    pub(super) fn write_mstat(&mut self, v: u16) {
        let now = self.cycle;
        self.mstat = v;
        self.eff.write(EffReg::Mstat, now, 0, MSTAT_LAT0, v);
        self.eff.write(EffReg::Mstat, now, 1, MSTAT_LAT1, v);
        self.eff.write(EffReg::Mstat, now, 3, MSTAT_LAT3, v);
    }

    /// Computation result flags: visible to the next instruction, and they replace any
    /// pending `ASTAT = x` load (open question 4).
    #[inline]
    pub(super) fn set_astat(&mut self, v: u16) {
        self.astat = v;
        self.eff.force(EffReg::Astat, v);
    }

    /// `REG(addr8)`: B0–B7 and CACTL live in the core, the rest on the bus.
    pub(super) fn sysreg_read<B: Bus>(&mut self, addr: u8, bus: &mut B) -> u16 {
        match addr {
            0..=7 => self.g().b[usize::from(addr)],
            0x0F => self.cactl,
            _ => bus.sysreg_read(addr),
        }
    }

    pub(super) fn sysreg_write<B: Bus>(&mut self, addr: u8, v: u16, bus: &mut B) {
        match addr {
            0..=7 => {
                let n = usize::from(addr);
                self.g_mut().b[n] = v;
                let ready = self.cycle + INTERLOCK;
                self.ready_i[n] = ready;
                self.ready_max = ready;
            }
            0x0F => {
                // HWR Table A-3: CPE/CDE take effect after 5 cycles, CFZ after 4.
                self.cactl = v;
                let now = self.cycle;
                self.eff
                    .write(EffReg::Cactl, now, 5, cactl::CPE | cactl::CDE, v);
                self.eff.write(EffReg::Cactl, now, 4, cactl::CFZ, v);
            }
            _ => bus.sysreg_write(addr, v),
        }
    }

    /// Page register for DAG register `i` (ISR p6-5: DAG1 → DMPG1, DAG2 → DMPG2).
    #[inline]
    const fn page(&self, i: usize) -> u32 {
        (if i < 4 { self.dmpg1 } else { self.dmpg2 }) as u32
    }

    /// Circular-buffer modify (HWR "Circular Buffer Addressing", p4-14..4-16): with
    /// L ≠ 0, a post-modified index leaving `[B, B+L)` wraps by L.
    #[inline]
    pub(super) fn modify(&mut self, i: usize, m: i32) {
        let g = self.g_mut();
        let iv = i32::from(g.i[i]);
        let l = i32::from(g.l[i]);
        let t = iv + m;
        let t = if l == 0 {
            t
        } else {
            let b = i32::from(g.b[i]);
            if m >= 0 && t >= b + l {
                t - l
            } else if m < 0 && t < b {
                t + l
            } else {
                t
            }
        };
        g.i[i] = t as u16;
    }

    /// Generates a data address with DAG register `i` and modify value `m`
    /// (ISR p6-5..6-7): post-modify (`update`) outputs I then updates it with circular
    /// wrap; pre-modify outputs I + M without updating or wrapping. DAG1 outputs are
    /// bit-reversed when `MSTAT.BIT_REV` is in effect (HWR p4-17; open question 18).
    #[inline]
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    pub(super) fn dag_addr(&mut self, i: usize, m: i32, update: bool) -> u32 {
        let iv = self.g().i[i];
        let out = if update {
            self.modify(i, m);
            iv
        } else {
            (i32::from(iv) + m) as u16
        };
        let out = if i < 4 && self.eff.get(EffReg::Mstat) & Mstat::BIT_REV != 0 {
            out.reverse_bits()
        } else {
            out
        };
        self.page(i) << 16 | u32::from(out)
    }

    /// The signed value of modify register M`m`.
    #[inline]
    pub(super) fn mreg(&self, m: u8) -> i32 {
        i32::from(self.g().m[usize::from(m)].cast_signed())
    }

    #[inline]
    fn note_access(&mut self, addr: u32, pm: bool) {
        if self.acc_n < 2 {
            self.acc[self.acc_n] = MemAcc {
                pm,
                block: block_of(addr),
            };
            self.acc_n += 1;
        }
    }

    /// DM-bus read: 16-bit blocks give the word, 24-bit blocks bits 23:8, PX untouched
    /// (HWR "Internal Data Bus Exchange", p5-7).
    pub(super) fn dm_read<B: Bus>(&mut self, addr: u32, bus: &mut B) -> u16 {
        self.note_access(addr, false);
        if addr >> 16 == 0 {
            let w = self.mem[addr as usize];
            (if addr < DM16_BASE { w >> 8 } else { w }) as u16
        } else {
            let r = bus.ext_read(addr, Access::Dm);
            self.add_waits(r.waits);
            r.value as u16
        }
    }

    /// DM-bus write: a 24-bit block receives the value in bits 23:8 with zeros below.
    pub(super) fn dm_write<B: Bus>(&mut self, addr: u32, v: u16, bus: &mut B) {
        self.note_access(addr, false);
        if addr >> 16 == 0 {
            let w = if addr < DM16_BASE {
                u32::from(v) << 8
            } else {
                u32::from(v)
            };
            self.store_internal(addr, w);
        } else {
            let waits = bus.ext_write(addr, u32::from(v), Access::Dm);
            self.add_waits(waits);
        }
    }

    /// PM-bus read into a 16-bit register: bits 23:8 to the register, 7:0 to PX; from a
    /// 16-bit block the word itself, PX cleared (HWR p5-7).
    pub(super) fn pm_read<B: Bus>(&mut self, addr: u32, bus: &mut B) -> u16 {
        self.note_access(addr, true);
        let w = if addr >> 16 == 0 {
            let w = self.mem[addr as usize];
            if addr >= DM16_BASE {
                self.px = 0;
                return w as u16;
            }
            w
        } else {
            let r = bus.ext_read(addr, Access::Pm);
            self.add_waits(r.waits);
            r.value
        };
        self.px = (w & 0xFF) as u16;
        (w >> 8) as u16
    }

    /// PM-bus write of a 16-bit register: `reg:PX` to a 24-bit block, `reg` alone to a
    /// 16-bit block.
    pub(super) fn pm_write<B: Bus>(&mut self, addr: u32, v: u16, bus: &mut B) {
        let w = u32::from(v) << 8 | u32::from(self.px);
        self.pm_write24(addr, w, bus);
    }

    /// PM-bus write of a full 24-bit word (Type 22a, or `reg:PX`).
    pub(super) fn pm_write24<B: Bus>(&mut self, addr: u32, w: u32, bus: &mut B) {
        self.note_access(addr, true);
        if addr >> 16 == 0 {
            let w = if addr < DM16_BASE { w } else { w >> 8 };
            self.store_internal(addr, w);
        } else {
            let waits = bus.ext_write(addr, w & 0xFF_FFFF, Access::Pm);
            self.add_waits(waits);
        }
    }

    pub(super) fn store_internal(&mut self, addr: u32, w: u32) {
        let a = addr as usize;
        if self.mem[a] != w {
            self.mem[a] = w;
            self.dm16[a] = if addr < DM16_BASE {
                (w >> 8) as u16
            } else {
                w as u16
            };
            self.mem_writes += 1;
            self.stale[a] = true;
            if let Some(prev) = a.checked_sub(1) {
                self.stale[prev] = true;
            }
            if addr < DM16_BASE {
                self.fast.invalidate(a);
                self.jit_invalidate(a);
            }
        }
    }

    #[inline]
    fn add_waits(&mut self, waits: u32) {
        self.stall += waits;
        self.stats.wait_stalls += u64::from(waits);
    }
}
