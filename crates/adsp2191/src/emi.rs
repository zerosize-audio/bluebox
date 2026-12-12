//! External memory interface (HWR ch. 7): bank/boot-space selection, 8/16-bit packing
//! of 16- and 24-bit words, logical → physical addressing and wait-state timing.
//!
//! Registers: `E_STAT` (page 0, 0x080) and EMICTL, BMSCTL, MS0–3CTL, IOMSCTL, EMISTAT,
//! MEMPG10, MEMPG32 (page 6, 0x201–0x20A).

use adsp219x::core::{Access, ExtRead};

use crate::board::{Board, Space};

/// `E_STAT` bits.
pub mod estat {
    /// Instruction fetches from boot space.
    pub const PI_BE: u16 = 1 << 0;
    /// PM data from boot space.
    pub const PD_BE: u16 = 1 << 1;
    /// DM data from boot space.
    pub const DD_BE: u16 = 1 << 2;
    /// 24-bit external data format.
    pub const DFS: u16 = 1 << 3;
    /// External write pending (read-only).
    pub const WPF: u16 = 1 << 8;
}

/// EMICTL bits.
pub mod emictl {
    /// Bus lock.
    pub const BL: u16 = 1 << 0;
    /// Control register lock (MSxCTL/BMSCTL/IOMSCTL read-only).
    pub const CRL: u16 = 1 << 2;
    /// 16-bit external bus.
    pub const BWS: u16 = 1 << 3;
}

/// Index of a space's control register in [`Emi`] (BMSCTL, MS0CTL–MS3CTL, IOMSCTL).
const fn ctl_index(space: Space) -> usize {
    match space {
        Space::Boot => 0,
        Space::Bank(n) => 1 + (n as usize & 3),
        Space::Io => 5,
    }
}

/// The EMI registers and the posted-write tracker.
#[derive(Debug, Clone)]
pub struct Emi {
    e_stat: u16,
    emictl: u16,
    /// BMSCTL, MS0CTL, MS1CTL, MS2CTL, MS3CTL, IOMSCTL.
    ctl: [u16; 6],
    mempg10: u16,
    mempg32: u16,
    write_done_at: u64,
}

impl Default for Emi {
    fn default() -> Self {
        Self::new()
    }
}

/// Transfer shape of one core access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Xfer {
    /// 24-bit word.
    Word24,
    /// 16-bit word; `fmt2` = 24-bit external format (address ×2, HWR Table 7-3).
    Word16 { fmt2: bool, pm: bool },
}

impl Emi {
    /// After reset (HWR Table B-1).
    // ASSUMPTION(HWR Table B-1 vs p7-4/Figure 5-4): MS3CTL and IOMSCTL reset to 0x0000
    // as the table says. MEMPG10/32 reset to the documented default banking (bank n
    // starts at page 0x01/0x40/0x80/0xC0, "64 memory pages on each bank") rather than
    // the table's 0x0000, which would put every page in bank 3.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            e_stat: 0,
            emictl: 0x0070,
            ctl: [0x0DFF, 0x0DFF, 0x0DFF, 0x0DFF, 0x0000, 0x0000],
            mempg10: 0x4001,
            mempg32: 0xC080,
            write_done_at: 0,
        }
    }

    /// Whether the external bus is 16 bits wide.
    #[must_use]
    pub const fn bus16(&self) -> bool {
        self.emictl & emictl::BWS != 0
    }

    /// Sets the boot-space timing as the boot ROM does from the stream's control word.
    pub const fn configure_boot(&mut self, waits: u16, clkdiv: u16, bus16: bool) {
        let w = waits & 7;
        self.ctl[0] = (self.ctl[0] & !0x07FF) | w | (w << 3) | (1 << 6) | ((clkdiv & 7) << 8);
        if bus16 {
            self.emictl |= emictl::BWS;
        } else {
            self.emictl &= !emictl::BWS;
        }
    }

    /// `E_STAT` as read at core cycle `now`.
    ///
    // ASSUMPTION(HWR Table B-1 gives E_STAT reset 0x0300): bit 8 is the live E_WPF flag
    // and the undocumented bit 9 reads 1, so an idle EMI reads 0x0200 after reset.
    #[must_use]
    pub const fn e_stat(&self, now: u64) -> u16 {
        let wpf = if now < self.write_done_at {
            estat::WPF
        } else {
            0
        };
        (self.e_stat & 0x0F) | 0x0200 | wpf
    }

    /// Writes `E_STAT`.
    pub const fn set_e_stat(&mut self, v: u16) {
        self.e_stat = v & 0x0F;
    }

    /// Reads a page-6 EMI register (0x201–0x20A).
    #[must_use]
    pub const fn reg_read(&self, addr: u16) -> u16 {
        match addr {
            0x201 => self.emictl,
            0x202..=0x207 => self.ctl[(addr - 0x202) as usize],
            0x209 => self.mempg10,
            0x20A => self.mempg32,
            // ASSUMPTION(HWR p7-12): no off-chip masters, so EMISTAT (0x208) always
            // reads idle.
            _ => 0,
        }
    }

    /// Writes a page-6 EMI register.
    pub const fn reg_write(&mut self, addr: u16, v: u16) {
        match addr {
            0x201 => self.emictl = v,
            0x202..=0x207 => {
                if self.emictl & emictl::CRL == 0 {
                    self.ctl[(addr - 0x202) as usize] = v;
                }
            }
            0x209 => self.mempg10 = v,
            0x20A => self.mempg32 = v,
            _ => {}
        }
    }

    /// The memory bank a 24-bit logical address selects (HWR p7-4, `MEMPGx`).
    #[must_use]
    pub const fn bank_of(&self, addr: u32) -> u8 {
        let pg = (addr >> 16) as u16 & 0xFF;
        if pg >= self.mempg32 >> 8 {
            3
        } else if pg >= self.mempg32 & 0xFF {
            2
        } else if pg >= self.mempg10 >> 8 {
            1
        } else {
            0
        }
    }

    const fn space_of(&self, addr: u32, access: Access) -> Space {
        let be = match access {
            Access::Fetch => estat::PI_BE,
            Access::Pm => estat::PD_BE,
            Access::Dm => estat::DD_BE,
        };
        if self.e_stat & be != 0 {
            Space::Boot
        } else {
            Space::Bank(self.bank_of(addr))
        }
    }

    const fn xfer(&self, access: Access) -> Xfer {
        let dfs = self.e_stat & estat::DFS != 0;
        match access {
            Access::Fetch => Xfer::Word24,
            Access::Pm if dfs => Xfer::Word24,
            Access::Pm => Xfer::Word16 {
                fmt2: false,
                pm: true,
            },
            Access::Dm => Xfer::Word16 {
                fmt2: dfs,
                pm: false,
            },
        }
    }

    /// Physical address and bus cycles of a transfer (HWR Figure 7-3, Tables 7-3/7-4).
    const fn layout(&self, addr: u32, x: Xfer) -> (u32, u32) {
        let bus16 = self.bus16();
        let (mult, n) = match (x, bus16) {
            (Xfer::Word24, false) => (4, 3),
            (Xfer::Word24, true) => (2, 2),
            (Xfer::Word16 { fmt2, .. }, false) => (if fmt2 { 4 } else { 2 }, 2),
            (Xfer::Word16 { fmt2, .. }, true) => (if fmt2 { 2 } else { 1 }, 1),
        };
        ((addr.wrapping_mul(mult)) & 0x3F_FFFF, n)
    }

    /// HCLK cycles of one bus cycle in `space` (HWR p7-9..7-10).
    ///
    // ASSUMPTION(HWR Table 7-10): a zero-wait bus cycle takes 2 EMICLK; waitstates add
    // EMICLKs in the "waitstates" and "both" modes only (ACK is always ready, so the
    // "ACK" and "either" modes add none); EMICLK = HCLK / 2^E_CDS.
    const fn bus_cycle(&self, space: Space, write: bool) -> u32 {
        let c = self.ctl[ctl_index(space)];
        let ws = if write { (c >> 3) & 7 } else { c & 7 };
        let ws = match (c >> 6) & 3 {
            1 | 2 => ws,
            _ => 0,
        };
        let cds = match (c >> 8) & 7 {
            d @ 0..=5 => d,
            _ => 5,
        };
        (2 + ws as u32) << cds
    }

    /// Reads external memory for the core.
    ///
    // ASSUMPTION(HWR Table 7-10): latencies fitted to the zero-wait figures as
    // `r·(n·A + h) + c` core cycles (r = CCLK/HCLK, n bus cycles of A HCLK each), with
    // (h, c) = (4, 2) for 24-bit reads, (3, 4) for 16-bit reads, (3, 2) for fetches and
    // (4, 3) for writes. The core stalls for the latency minus its own cycle.
    pub fn read<B: Board>(
        &mut self,
        board: &mut B,
        addr: u32,
        access: Access,
        hclk_div: u32,
    ) -> ExtRead {
        if addr >> 16 == 0xFF {
            // ASSUMPTION(HWR p14-16): the boot ROM's contents are not modelled; the
            // boot kernel runs functionally (see `boot`).
            return ExtRead { value: 0, waits: 0 };
        }
        let space = self.space_of(addr, access);
        let xfer = self.xfer(access);
        let (phys, cycles) = self.layout(addr, xfer);
        let bus = self.bus_cycle(space, false);
        let (hclk_extra, core_extra) = match (access, xfer) {
            (Access::Fetch, _) => (3, 2),
            (_, Xfer::Word24) => (4, 2),
            _ => (3, 4),
        };
        let total = hclk_div * (cycles * bus + hclk_extra) + core_extra;
        let value = self.transfer_in(board, space, phys, xfer);
        ExtRead {
            value,
            waits: total - 1,
        }
    }

    fn transfer_in<B: Board>(&self, board: &mut B, space: Space, phys: u32, x: Xfer) -> u32 {
        let rd = |b: &mut B, p: u32| u32::from(b.ext_read(space, p & 0x3F_FFFF));
        match (x, self.bus16()) {
            (Xfer::Word24, false) => {
                rd(board, phys + 1) & 0xFF
                    | (rd(board, phys + 2) & 0xFF) << 8
                    | (rd(board, phys + 3) & 0xFF) << 16
            }
            (Xfer::Word24, true) => {
                let w0 = rd(board, phys);
                let w1 = rd(board, phys + 1);
                (w1 << 8 | w0 >> 8) & 0xFF_FFFF
            }
            (Xfer::Word16 { pm, .. }, bus16) => {
                let w = if bus16 {
                    rd(board, phys) & 0xFFFF
                } else {
                    rd(board, phys) & 0xFF | (rd(board, phys + 1) & 0xFF) << 8
                };
                if pm { w << 8 } else { w }
            }
        }
    }

    /// Writes external memory for the core; returns the core stall.
    ///
    // ASSUMPTION(HWR p7-24 "does not hold up the DSP core while waiting for a write
    // complete"): writes are posted; a write costs the core 1 stall cycle, plus the
    // remaining time of a still-pending earlier write.
    pub fn write<B: Board>(
        &mut self,
        board: &mut B,
        addr: u32,
        value: u32,
        access: Access,
        hclk_div: u32,
        now: u64,
    ) -> u32 {
        if addr >> 16 == 0xFF {
            return 0;
        }
        let space = self.space_of(addr, access);
        let x = self.xfer(access);
        let (phys, n) = self.layout(addr, x);
        let wr = |b: &mut B, p: u32, v: u32| b.ext_write(space, p & 0x3F_FFFF, v as u16);
        match (x, self.bus16()) {
            (Xfer::Word24, false) => {
                wr(board, phys + 1, value & 0xFF);
                wr(board, phys + 2, (value >> 8) & 0xFF);
                wr(board, phys + 3, (value >> 16) & 0xFF);
            }
            (Xfer::Word24, true) => {
                wr(board, phys, (value & 0xFF) << 8);
                wr(board, phys + 1, value >> 8);
            }
            (Xfer::Word16 { pm, .. }, bus16) => {
                let w = if pm { value >> 8 } else { value } & 0xFFFF;
                if bus16 {
                    wr(board, phys, w);
                } else {
                    wr(board, phys, w & 0xFF);
                    wr(board, phys + 1, w >> 8);
                }
            }
        }
        let a = self.bus_cycle(space, true);
        let total = u64::from(hclk_div * (n * a + 4) + 3);
        let wait = self.write_done_at.saturating_sub(now);
        self.write_done_at = now + wait + total;
        1 + wait as u32
    }

    /// External I/O space (IOMS) read of IO page ≥ 8.
    pub fn io_read<B: Board>(&self, board: &mut B, page: u8, addr: u16) -> u16 {
        let logical = u32::from(page) << 10 | u32::from(addr & 0x3FF);
        if self.bus16() {
            board.ext_read(Space::Io, logical)
        } else {
            let p = logical * 2;
            board.ext_read(Space::Io, p) & 0xFF | (board.ext_read(Space::Io, p + 1) & 0xFF) << 8
        }
    }

    /// External I/O space write.
    pub fn io_write<B: Board>(&self, board: &mut B, page: u8, addr: u16, v: u16) {
        let logical = u32::from(page) << 10 | u32::from(addr & 0x3FF);
        if self.bus16() {
            board.ext_write(Space::Io, logical, v);
        } else {
            board.ext_write(Space::Io, logical * 2, v & 0xFF);
            board.ext_write(Space::Io, logical * 2 + 1, v >> 8);
        }
    }

    /// Reads one 16- or 24-bit word for DMA from an external space (no core timing).
    pub fn dma_read<B: Board>(&self, board: &mut B, space: Space, addr: u32, wide: bool) -> u32 {
        let x = if wide {
            Xfer::Word24
        } else {
            Xfer::Word16 {
                fmt2: false,
                pm: false,
            }
        };
        let (phys, _) = self.layout(addr, x);
        self.transfer_in(board, space, phys, x)
    }

    /// Bus cycles × HCLK of one DMA word.
    #[must_use]
    pub const fn dma_cost(&self, space: Space, wide: bool, write: bool) -> u32 {
        let n = match (wide, self.bus16()) {
            (true, false) => 3,
            (true, true) | (false, false) => 2,
            (false, true) => 1,
        };
        n * self.bus_cycle(space, write)
    }

    /// Writes one DMA word to an external space.
    pub fn dma_write<B: Board>(&self, board: &mut B, space: Space, addr: u32, v: u32, wide: bool) {
        let bus16 = self.bus16();
        let wr = |b: &mut B, p: u32, v: u32| b.ext_write(space, p & 0x3F_FFFF, v as u16);
        if wide {
            let (phys, _) = self.layout(addr, Xfer::Word24);
            if bus16 {
                wr(board, phys, (v & 0xFF) << 8);
                wr(board, phys + 1, v >> 8);
            } else {
                wr(board, phys + 1, v & 0xFF);
                wr(board, phys + 2, (v >> 8) & 0xFF);
                wr(board, phys + 3, (v >> 16) & 0xFF);
            }
        } else {
            let (phys, _) = self.layout(
                addr,
                Xfer::Word16 {
                    fmt2: false,
                    pm: false,
                },
            );
            if bus16 {
                wr(board, phys, v & 0xFFFF);
            } else {
                wr(board, phys, v & 0xFF);
                wr(board, phys + 1, (v >> 8) & 0xFF);
            }
        }
    }
}
