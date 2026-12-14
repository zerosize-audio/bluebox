//! DMA controller (HWR ch. 6 "DMA"): 13 descriptor-driven channels, fixed priority,
//! one word per DMA cycle.
//!
//! Each channel has eight registers: PTR (+0), CFG (+1), SRP (+2), SRA (+3), CNT (+4),
//! CP (+5), CPR (+6, bit 0 = DR "descriptor ready") and IRQ (+7, DCOMI bit 0, DERI bit
//! 1, write-1-to-clear). A descriptor is five words in DM page 0: HEAD (= CFG, bit 15
//! DOWN "DMA owns"), SRP, SRA, CNT and the next descriptor pointer (→ CP).

use std::collections::VecDeque;

/// CFG bits (HWR p6-19..6-21).
pub mod cfg {
    /// Channel enable.
    pub const DEN: u16 = 1 << 0;
    /// Direction: 1 = memory write (peripheral → memory).
    pub const TRAN: u16 = 1 << 1;
    /// Completion interrupt enable.
    pub const DCOME: u16 = 1 << 2;
    /// 24-bit data words.
    pub const DTYPE: u16 = 1 << 3;
    /// Autobuffer mode.
    pub const DAUTO: u16 = 1 << 4;
    /// Flush (clear the channel's FIFO).
    pub const FLSH: u16 = 1 << 7;
    /// Error interrupt enable.
    pub const DERE: u16 = 1 << 8;
    /// DMA owns the descriptor.
    pub const DOWN: u16 = 1 << 15;
}

/// Channel numbers in priority order (0 = highest, HWR Table 6-1).
pub mod ch {
    /// SPORT0 receive.
    pub const SP0R: usize = 0;
    /// SPORT1 receive.
    pub const SP1R: usize = 1;
    /// SPORT2 receive.
    pub const SP2R: usize = 2;
    /// SPORT0 transmit.
    pub const SP0T: usize = 3;
    /// SPORT1 transmit.
    pub const SP1T: usize = 4;
    /// SPORT2 transmit.
    pub const SP2T: usize = 5;
    /// SPI0.
    pub const SPI0: usize = 6;
    /// SPI1.
    pub const SPI1: usize = 7;
    /// UART receive.
    pub const UARTR: usize = 8;
    /// UART transmit.
    pub const UARTT: usize = 9;
    /// Host port.
    pub const HOST: usize = 10;
    /// Memory DMA read side (memory → FIFO).
    pub const MEMR: usize = 11;
    /// Memory DMA write side (FIFO → memory).
    pub const MEMW: usize = 12;
}

/// Number of channels.
pub const CHANNELS: usize = 13;

/// IO location `(page, base)` of each channel's register block.
pub const CHANNEL_BASE: [(u8, u16); CHANNELS] = [
    (2, 0x300),
    (3, 0x100),
    (3, 0x300),
    (2, 0x380),
    (3, 0x180),
    (3, 0x380),
    (4, 0x100),
    (4, 0x300),
    (5, 0x100),
    (5, 0x180),
    (7, 0x100),
    (2, 0x180),
    (2, 0x100),
];

/// The channel whose register block holds `page:addr`, with the register offset.
#[must_use]
#[inline]
pub const fn channel_at(page: u8, addr: u16) -> Option<(usize, u16)> {
    // Every DMA register block sits at 0x100, 0x180, 0x300 or 0x380 (bit 8 set).
    if addr & 0x100 == 0 || addr & 0x078 != 0 {
        return None;
    }
    let ch = match (page, addr & !7) {
        (2, 0x300) => ch::SP0R,
        (3, 0x100) => ch::SP1R,
        (3, 0x300) => ch::SP2R,
        (2, 0x380) => ch::SP0T,
        (3, 0x180) => ch::SP1T,
        (3, 0x380) => ch::SP2T,
        (4, 0x100) => ch::SPI0,
        (4, 0x300) => ch::SPI1,
        (5, 0x100) => ch::UARTR,
        (5, 0x180) => ch::UARTT,
        (7, 0x100) => ch::HOST,
        (2, 0x180) => ch::MEMR,
        (2, 0x100) => ch::MEMW,
        _ => return None,
    };
    Some((ch, addr & 7))
}

/// A DMA memory address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaAddr {
    /// Boot memory space (SRP.MS).
    pub boot: bool,
    /// Memory page (SRP.MP); page 0 of memory space = internal memory.
    pub page: u8,
    /// Address within the page.
    pub addr: u16,
    /// 24-bit word (CFG.DTYPE).
    pub wide: bool,
}

/// Memory as the DMA controller sees it; returns the core cycles each access steals.
pub trait DmaMem {
    /// Reads one word.
    fn read(&mut self, a: DmaAddr) -> (u32, u32);
    /// Writes one word.
    fn write(&mut self, a: DmaAddr, v: u32) -> u32;
}

/// A word offered by a peripheral to a memory-write channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaWord {
    /// Data to store.
    Data(u16),
    /// Skip one buffer slot (SPORT multichannel unpacked mode, disabled channel).
    Skip,
}

/// The peripheral end of the channels.
pub trait DmaPorts {
    /// Peripheral → memory: the next word, if one is ready.
    fn take(&mut self, ch: usize) -> Option<DmaWord>;
    /// Memory → peripheral: whether the peripheral can take a word.
    fn wants(&self, ch: usize) -> bool;
    /// Memory → peripheral: delivers a word.
    fn put(&mut self, ch: usize, v: u16);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum State {
    #[default]
    Idle,
    /// Loading descriptor word n from the descriptor at `desc`.
    Load(u8),
    /// Descriptor loaded, waiting for DEN.
    Loaded,
    /// Transferring.
    Run,
    /// Writing the HEAD back with DOWN clear.
    WriteBack,
}

#[derive(Debug, Clone, Default)]
struct Channel {
    ptr: u16,
    cfg: u16,
    srp: u16,
    sra: u16,
    cnt: u16,
    cp: u16,
    cpr: u16,
    irq: u16,
    state: State,
    /// HEAD address of the descriptor being executed.
    desc: u16,
    /// Count at the start of the buffer (autobuffer reload, half-way interrupt).
    count0: u16,
}

/// The DMA controller.
#[derive(Debug, Clone, Default)]
pub struct Dma {
    c: [Channel; CHANNELS],
    fifo: VecDeque<u32>,
    /// DMA words moved per channel.
    pub words: [u64; CHANNELS],
    /// Channels in a state that can make progress (bit n = channel n).
    live: u16,
    /// Channels currently asserting an interrupt request (bit n = channel n).
    irq_mask: u16,
    /// A register was written or a transfer made since the last
    /// [`Self::take_dirty`].
    dirty: bool,
}

/// Memory DMA FIFO depth (HWR p6-10 "four-level deep FIFOs").
const MEM_FIFO: usize = 4;

impl Dma {
    /// After reset: all registers 0, all channels idle.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether channel `n` is transferring.
    #[must_use]
    pub fn active(&self, n: usize) -> bool {
        matches!(
            self.c[n].state,
            State::Run | State::WriteBack | State::Load(_)
        )
    }

    /// Whether channel `n` is enabled (DEN) — the peripheral then runs in DMA mode.
    #[must_use]
    pub fn enabled(&self, n: usize) -> bool {
        self.c[n].cfg & cfg::DEN != 0 && self.c[n].state != State::Idle
    }

    /// Whether channel `n` is enabled in the peripheral-to-memory direction.
    #[must_use]
    pub fn enabled_rx(&self, n: usize) -> bool {
        self.enabled(n) && self.c[n].cfg & cfg::TRAN != 0
    }

    /// Interrupt request of channel `n` (DCOMI, or DERI with DERE).
    #[must_use]
    pub fn irq(&self, n: usize) -> bool {
        let c = &self.c[n];
        c.irq & 1 != 0 || (c.irq & 2 != 0 && c.cfg & cfg::DERE != 0)
    }

    /// Bitmask of channels currently asserting an interrupt request (bit n = channel n).
    #[must_use]
    pub const fn irq_mask(&self) -> u16 {
        self.irq_mask
    }

    /// Reads a channel register.
    #[must_use]
    pub fn read(&self, n: usize, off: u16) -> u16 {
        let c = &self.c[n];
        match off {
            0 => c.ptr,
            1 => c.cfg,
            2 => c.srp,
            3 => c.sra,
            4 => c.cnt,
            5 => c.cp,
            6 => c.cpr,
            _ => c.irq,
        }
    }

    /// Writes a channel register.
    pub fn write(&mut self, n: usize, off: u16, v: u16) {
        self.write_reg(n, off, v);
        self.update_live(n);
        self.dirty = true;
    }

    fn write_reg(&mut self, n: usize, off: u16, v: u16) {
        let c = &mut self.c[n];
        let descriptor = matches!(
            c.state,
            State::Loaded | State::Run | State::WriteBack | State::Load(_)
        );
        match off {
            1 => {
                // HWR p6-19: only DEN is writable once a descriptor is loaded; while idle
                // the whole register is (autobuffer set-up, HWR p6-15).
                let old = c.cfg;
                c.cfg = if descriptor && c.cfg & cfg::DAUTO == 0 {
                    (c.cfg & !cfg::DEN) | (v & cfg::DEN)
                } else {
                    v
                };
                if v & cfg::FLSH != 0 && (n == ch::MEMR || n == ch::MEMW) {
                    self.fifo.clear();
                }
                let c = &mut self.c[n];
                let den_on = old & cfg::DEN == 0 && c.cfg & cfg::DEN != 0;
                if c.cfg & cfg::DEN == 0 {
                    if c.state == State::Run {
                        c.state = State::Idle;
                    }
                } else if den_on {
                    match c.state {
                        State::Loaded => c.state = State::Run,
                        // Autobuffer (or register-mode) start from SRA/CNT.
                        State::Idle if c.cnt != 0 => {
                            c.ptr = c.sra;
                            c.count0 = c.cnt;
                            c.state = State::Run;
                        }
                        _ => {}
                    }
                }
            }
            2 if !descriptor => c.srp = v,
            3 if !descriptor => c.sra = v,
            4 if !descriptor => c.cnt = v,
            5 => c.cp = v,
            6 => {
                c.cpr = v & 1;
                if v & 1 != 0 && matches!(c.state, State::Idle) {
                    c.desc = c.cp;
                    c.state = State::Load(0);
                }
            }
            7 => c.irq &= !(v & 3),
            // PTR (0) is read-only.
            _ => {}
        }
    }

    fn data_addr(c: &Channel) -> DmaAddr {
        DmaAddr {
            boot: c.srp & 0x100 != 0,
            page: c.srp as u8,
            addr: c.ptr,
            wide: c.cfg & cfg::DTYPE != 0,
        }
    }

    const fn desc_addr(a: u16) -> DmaAddr {
        DmaAddr {
            boot: false,
            page: 0,
            addr: a,
            wide: false,
        }
    }

    /// Performs at most one DMA access (the highest-priority ready channel) and returns
    /// the core cycles it steals (0 if nothing was ready).
    ///
    // ASSUMPTION(HWR p9-42 "one cycle of overhead imposed on the core for each DMA word
    // transferred"): every DMA memory access, descriptor loads and write-backs included,
    // steals the core for the access's cost (1 cycle internally).
    pub fn service<P: DmaPorts, M: DmaMem>(&mut self, ports: &mut P, mem: &mut M) -> u32 {
        // Channels not in `live` (idle or loaded but disabled) never act.
        let mut live = self.live;
        while live != 0 {
            let n = live.trailing_zeros() as usize;
            live &= live - 1;
            let r = self.step(n, ports, mem);
            self.update_live(n);
            if let Some(cost) = r {
                self.dirty = true;
                return cost;
            }
        }
        0
    }

    /// Whether no channel can make progress (service would return 0 at once).
    #[must_use]
    pub const fn idle(&self) -> bool {
        self.live == 0
    }

    /// Whether a register was written or a transfer made since the last
    /// [`Self::take_dirty`].
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Whether a register was written or a transfer made since the last call.
    pub const fn take_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.dirty, false)
    }

    fn update_live(&mut self, n: usize) {
        let bit = 1u16 << n;
        self.live = if self.active(n) {
            self.live | bit
        } else {
            self.live & !bit
        };
        self.irq_mask = if self.irq(n) {
            self.irq_mask | bit
        } else {
            self.irq_mask & !bit
        };
    }

    fn finish_buffer(c: &mut Channel) {
        if c.cfg & cfg::DCOME != 0 {
            c.irq |= 1;
        }
    }

    fn step<P: DmaPorts, M: DmaMem>(
        &mut self,
        n: usize,
        ports: &mut P,
        mem: &mut M,
    ) -> Option<u32> {
        let c = &mut self.c[n];
        match c.state {
            State::Idle | State::Loaded => None,
            State::Load(i) => {
                let (w, cost) = mem.read(Self::desc_addr(c.desc.wrapping_add(u16::from(i))));
                let w = w as u16;
                c.state = State::Load(i + 1);
                match i {
                    0 => {
                        // HWR p6-12/6-13: a HEAD of 0 (or not owned by the DMA) ends the
                        // chain and clears DEN.
                        // ASSUMPTION(HWR p6-12 "waits until the DOWN bit is set"): the
                        // channel does not poll; it waits for the next DR write.
                        if w & cfg::DOWN == 0 {
                            c.cfg &= !cfg::DEN;
                            c.cpr = 0;
                            c.state = State::Idle;
                        } else {
                            // DEN may already have been set by software after DR.
                            c.cfg = w | (c.cfg & cfg::DEN);
                        }
                    }
                    1 => c.srp = w,
                    2 => c.sra = w,
                    3 => c.cnt = w,
                    _ => {
                        c.cp = w;
                        c.ptr = c.sra;
                        c.count0 = c.cnt;
                        c.state = if c.cfg & cfg::DEN != 0 {
                            State::Run
                        } else {
                            State::Loaded
                        };
                        if c.cnt == 0 {
                            c.state = State::WriteBack;
                        }
                    }
                }
                Some(cost)
            }
            State::Run => {
                let a = Self::data_addr(c);
                let cost = if c.cfg & cfg::TRAN != 0 {
                    // Peripheral (or memory-DMA FIFO) → memory.
                    let w = if n == ch::MEMW {
                        Some(self.fifo.pop_front()?)
                    } else {
                        match ports.take(n)? {
                            DmaWord::Data(v) => Some(u32::from(v)),
                            DmaWord::Skip => None,
                        }
                    };
                    w.map_or(0, |v| mem.write(a, v))
                } else if n == ch::MEMR {
                    if self.fifo.len() >= MEM_FIFO {
                        return None;
                    }
                    let (v, cost) = mem.read(a);
                    self.fifo.push_back(v);
                    cost
                } else {
                    if !ports.wants(n) {
                        return None;
                    }
                    let (v, cost) = mem.read(a);
                    ports.put(n, v as u16);
                    cost
                };
                self.words[n] += 1;
                let c = &mut self.c[n];
                c.ptr = c.ptr.wrapping_add(1);
                c.cnt = c.cnt.wrapping_sub(1);
                let auto = c.cfg & cfg::DAUTO != 0;
                if auto && c.cnt == c.count0 / 2 && c.count0 > 1 {
                    // HWR p6-14: autobuffer interrupts at the half-way point too.
                    Self::finish_buffer(c);
                }
                if c.cnt == 0 {
                    if auto {
                        Self::finish_buffer(c);
                        c.ptr = c.sra;
                        c.cnt = c.count0;
                    } else {
                        c.state = State::WriteBack;
                    }
                }
                Some(cost.max(1))
            }
            State::WriteBack => {
                // HWR p6-13: HEAD written back with ownership (and count) cleared, then
                // the next descriptor's HEAD is fetched from CP.
                let cost = mem.write(Self::desc_addr(c.desc), u32::from(c.cfg & !cfg::DOWN));
                Self::finish_buffer(c);
                if c.cp == 0 {
                    c.cfg &= !cfg::DEN;
                    c.cpr = 0;
                    c.state = State::Idle;
                } else {
                    c.desc = c.cp;
                    c.state = State::Load(0);
                }
                Some(cost)
            }
        }
    }
}
