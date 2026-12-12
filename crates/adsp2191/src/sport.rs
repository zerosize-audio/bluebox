//! Serial ports SPORT0–2 (HWR ch. 9): internal or external clocks and frame syncs,
//! early/late framing, 3–16-bit words, multichannel (TDM) mode, A-law/µ-law
//! companding, DMA and interrupts.
//!
//! Register block (offsets from 0x200 on page 2 for SPORT0, 0x000 / 0x200 on page 3 for
//! SPORT1 / SPORT2): TCR, RCR, TX, RX, TSCKDIV, RSCKDIV, TFSDIV, RFSDIV, STATR,
//! MTCS0–7, MRCS0–7, MCMC1, MCMC2.
//!
//! The model works at HCLK granularity: on every HCLK edge it derives TCLK/RCLK (from
//! the divider or the pins), finds their edges and runs the shifters on the drive and
//! sampling edges selected by CKRE.

use std::collections::VecDeque;

use crate::board::SportPins;
use crate::dma::DmaWord;

/// TCR / RCR bits (HWR p9-13..9-18).
pub mod cr {
    /// TSPEN / RSPEN.
    pub const SPEN: u16 = 1 << 0;
    /// Internal clock.
    pub const ICLK: u16 = 1 << 1;
    /// DTYPE (bits 3:2).
    pub const DTYPE: u16 = 3 << 2;
    /// LSB first.
    pub const SENDN: u16 = 1 << 4;
    /// SLEN (bits 8:5): word length − 1.
    pub const SLEN_SHIFT: u16 = 5;
    /// Internal frame sync.
    pub const IFS: u16 = 1 << 9;
    /// Frame sync required for every word.
    pub const FSR: u16 = 1 << 10;
    /// TCR only: data-independent internal TFS.
    pub const DITFS: u16 = 1 << 11;
    /// Active-low frame sync.
    pub const LFS: u16 = 1 << 12;
    /// Late (alternate) frame sync.
    pub const LAFS: u16 = 1 << 13;
    /// Clock edge select.
    pub const CKRE: u16 = 1 << 14;
}

/// STATR bits (HWR p9-12, p9-19..9-20).
pub mod stat {
    /// Receive overflow (sticky until RSPEN is cleared).
    pub const ROVF: u16 = 1 << 0;
    /// RX buffer not empty.
    pub const RXS: u16 = 1 << 1;
    /// TX buffer full.
    pub const TXS: u16 = 1 << 2;
    /// Transmit underflow (sticky until TSPEN is cleared).
    pub const TUVF: u16 = 1 << 3;
}

mod words;

pub use words::{TxEdge, WARMUP_EDGES, WordPort};

/// Serial clocks from enable until frame syncs are honoured (HWR p9-8 "three SCK
/// cycles").
const WARMUP: u8 = 3;
/// Core-mode RX buffer depth (data register + shift register, HWR p9-19).
const CORE_DEPTH: usize = 2;
/// Core-mode TX data register depth; the output shifter holds the second word (HWR
/// p9-19 "a data register plus an output shift register").
const TX_CORE_DEPTH: usize = 1;
/// DMA FIFO depth (HWR "8-word DMA FIFOs").
const DMA_DEPTH: usize = 8;

#[derive(Debug, Clone, Copy, Default)]
struct ClkGen {
    cnt: u16,
    level: bool,
}

impl ClkGen {
    /// One HCLK: toggles every `div + 1` edges, so SCLK = HCLK / (2·(div+1)).
    const fn step(&mut self, div: u16) -> bool {
        if self.cnt == 0 {
            self.cnt = div;
            self.level = !self.level;
        } else {
            self.cnt -= 1;
        }
        self.level
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Xfer {
    #[default]
    Idle,
    /// Early frame sync seen: the word starts on the next edge.
    Armed,
    /// Multichannel frame delay: edges left before the first bit.
    Delay(u16),
    /// Shifting; `bit` = index of the current bit.
    Run(u8),
}

/// One direction's serial state.
#[derive(Debug, Clone, Default)]
#[allow(clippy::struct_excessive_bools)]
struct Side {
    clk: ClkGen,
    prev_clk: bool,
    fs_cnt: u16,
    fs_int: bool,
    prev_fs: bool,
    prev_fs_async: bool,
    state: Xfer,
    shift: u16,
    last: u16,
    chan: u16,
    in_frame: bool,
    warm: u8,
    /// Multichannel: a frame sync seen during the last bit of the previous frame;
    /// edges still to wait once that frame ends.
    next_frame: Option<u16>,
}

/// G.711 µ-law encode of a 14-bit linear value (HWR p9-24 via CCITT G.711).
#[must_use]
pub fn ulaw_encode(v: i16) -> u8 {
    const END: [i32; 8] = [0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF];
    let mut pcm = i32::from(v);
    let mask: u8 = if pcm < 0 {
        pcm = -pcm;
        0x7F
    } else {
        0xFF
    };
    pcm = pcm.min(8159) + 0x21;
    let seg = END.iter().position(|&e| pcm <= e).unwrap_or(8);
    if seg >= 8 {
        return 0x7F ^ mask;
    }
    let u = (i32::from(seg as u8) << 4) | ((pcm >> (seg + 1)) & 0xF);
    (u as u8) ^ mask
}

/// G.711 µ-law decode to a 14-bit linear value.
#[must_use]
pub fn ulaw_decode(u: u8) -> i16 {
    let u = !u;
    let mut t = (i32::from(u & 0xF) << 3) + 0x84;
    t <<= (u & 0x70) >> 4;
    let v = if u & 0x80 != 0 { 0x84 - t } else { t - 0x84 };
    (v >> 2) as i16
}

/// G.711 A-law encode of a 13-bit linear value.
#[must_use]
pub fn alaw_encode(v: i16) -> u8 {
    const END: [i32; 8] = [0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF];
    let mut pcm = i32::from(v).clamp(-4096, 4095);
    let mask: u8 = if pcm >= 0 {
        0xD5
    } else {
        pcm = -pcm - 1;
        0x55
    };
    let seg = END.iter().position(|&e| pcm <= e).unwrap_or(8);
    if seg >= 8 {
        return 0x7F ^ mask;
    }
    let mut a = i32::from(seg as u8) << 4;
    a |= if seg < 2 {
        (pcm >> 1) & 0xF
    } else {
        (pcm >> seg) & 0xF
    };
    (a as u8) ^ mask
}

/// G.711 A-law decode to a 13-bit linear value.
#[must_use]
pub fn alaw_decode(a: u8) -> i16 {
    let a = a ^ 0x55;
    let mut t = i32::from(a & 0xF) << 4;
    let seg = (a & 0x70) >> 4;
    match seg {
        0 => t += 8,
        1 => t += 0x108,
        _ => {
            t += 0x108;
            t <<= seg - 1;
        }
    }
    let v = if a & 0x80 != 0 { t } else { -t };
    (v >> 3) as i16
}

/// One SPORT.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct Sport {
    tcr: u16,
    rcr: u16,
    tsckdiv: u16,
    rsckdiv: u16,
    tfsdiv: u16,
    rfsdiv: u16,
    mtcs: [u16; 8],
    mrcs: [u16; 8],
    mcmc1: u16,
    mcmc2: u16,
    rovf: bool,
    tuvf: bool,
    tx_fifo: VecDeque<u16>,
    /// Word loaded into the output shifter and waiting for its slot.
    tx_next: Option<u16>,
    /// The output shifter is sending a word.
    tx_busy: bool,
    /// The oldest TX buffer word was already there at the previous drive edge.
    tx_ready: bool,
    rx_fifo: VecDeque<Option<u16>>,
    rx_last: u16,
    tx: Side,
    rx: Side,
    dt: bool,
    dt_en: bool,
    tfs_valid: bool,
    /// Interrupt pulses for this HCLK.
    tx_pulse: bool,
    rx_pulse: bool,
    tx_pending: bool,
    /// DMA enabled on the RX / TX channel (set by the DMA controller each HCLK).
    pub(crate) dma_rx: bool,
    pub(crate) dma_tx: bool,
    /// A register access or DMA transfer since the last tick.
    dirty: bool,
    /// Input pins at the last tick (packed, see [`Self::inputs`]).
    last_in: u8,
}

impl Default for Sport {
    fn default() -> Self {
        Self::new()
    }
}

impl Sport {
    /// After reset: all registers 0.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tcr: 0,
            rcr: 0,
            tsckdiv: 0,
            rsckdiv: 0,
            tfsdiv: 0,
            rfsdiv: 0,
            mtcs: [0; 8],
            mrcs: [0; 8],
            mcmc1: 0,
            mcmc2: 0,
            rovf: false,
            tuvf: false,
            tx_fifo: VecDeque::new(),
            tx_next: None,
            tx_busy: false,
            tx_ready: false,
            rx_fifo: VecDeque::new(),
            rx_last: 0,
            tx: Side::default(),
            rx: Side::default(),
            dt: false,
            dt_en: false,
            tfs_valid: false,
            tx_pulse: false,
            rx_pulse: false,
            tx_pending: false,
            dma_rx: false,
            dma_tx: false,
            dirty: true,
            last_in: 0,
        }
    }

    const fn inputs(pins: &SportPins) -> u8 {
        pins.tclk_in as u8
            | (pins.rclk_in as u8) << 1
            | (pins.tfs_in as u8) << 2
            | (pins.rfs_in as u8) << 3
            | (pins.dr_in as u8) << 4
    }

    /// Sets the DMA mode of the RX / TX channel.
    pub(crate) const fn set_dma(&mut self, rx: bool, tx: bool) {
        if rx != self.dma_rx || tx != self.dma_tx {
            self.dma_rx = rx;
            self.dma_tx = tx;
            self.dirty = true;
        }
    }

    /// Whether [`Self::tick`] could change anything: `false` only when the inputs are
    /// those of the last tick, nothing was accessed since, no one-HCLK pulse is
    /// pending and no clock is generated internally. A tick in that state is the
    /// identity (both clocks external without edges, frame syncs already seen).
    #[inline]
    #[must_use]
    pub fn needs_tick(&self, pins: &SportPins) -> bool {
        self.dirty
            || self.tx_pending
            || self.tx_pulse
            || self.rx_pulse
            || (self.tcr | self.rcr) & cr::ICLK != 0
            || Self::inputs(pins) != self.last_in
    }

    const fn mcm(&self) -> bool {
        self.mcmc1 & 1 != 0
    }

    const fn slen(cr: u16) -> u8 {
        ((cr >> cr::SLEN_SHIFT) & 0xF) as u8 + 1
    }

    /// TX interrupt request (pulse) this HCLK, core mode only.
    #[must_use]
    pub const fn tx_irq(&self) -> bool {
        self.tx_pulse && !self.dma_tx
    }

    /// RX interrupt request (pulse) this HCLK, core mode only.
    #[must_use]
    pub const fn rx_irq(&self) -> bool {
        self.rx_pulse && !self.dma_rx
    }

    fn rx_words(&self) -> usize {
        self.rx_fifo.iter().filter(|w| w.is_some()).count()
    }

    fn depth(dma: bool) -> usize {
        if dma { DMA_DEPTH } else { CORE_DEPTH }
    }

    fn tx_depth(dma: bool) -> usize {
        if dma { DMA_DEPTH } else { TX_CORE_DEPTH }
    }

    /// STATR.
    #[must_use]
    pub fn statr(&self) -> u16 {
        let mut v = (self.rx.chan.min(127) & 0x7F) << 4;
        if self.rovf {
            v |= stat::ROVF;
        }
        if self.rx_words() > 0 {
            v |= stat::RXS;
        }
        if self.tx_fifo.len() >= Self::tx_depth(self.dma_tx) {
            v |= stat::TXS;
        }
        if self.tuvf {
            v |= stat::TUVF;
        }
        v
    }

    /// Reads a register (offset 0x00–0x1A within the block).
    pub fn read(&mut self, off: u16) -> u16 {
        self.dirty = true;
        match off {
            0x00 => self.tcr,
            0x01 => self.rcr,
            0x02 => self.tx_fifo.back().copied().unwrap_or(0),
            0x03 => {
                // HWR p9-20: reading an empty RX buffer returns the old data.
                while let Some(w) = self.rx_fifo.pop_front() {
                    if let Some(w) = w {
                        self.rx_last = w;
                        break;
                    }
                }
                self.rx_last
            }
            _ => self.peek(off),
        }
    }

    /// Reads without side effects.
    #[must_use]
    pub fn peek(&self, off: u16) -> u16 {
        match off {
            0x00 => self.tcr,
            0x01 => self.rcr,
            0x02 => self.tx_fifo.back().copied().unwrap_or(0),
            0x03 => self
                .rx_fifo
                .iter()
                .flatten()
                .next()
                .copied()
                .unwrap_or(self.rx_last),
            0x04 => self.tsckdiv,
            0x05 => self.rsckdiv,
            0x06 => self.tfsdiv,
            0x07 => self.rfsdiv,
            0x08 => self.statr(),
            0x09..=0x10 => self.mtcs[usize::from(off - 0x09)],
            0x11..=0x18 => self.mrcs[usize::from(off - 0x11)],
            0x19 => self.mcmc1,
            0x1A => self.mcmc2,
            _ => 0,
        }
    }

    /// Writes a register.
    ///
    // ASSUMPTION(HWR p9-8, p9-36: window and configuration "cannot be changed while the
    // SPORT is enabled", except the clock dividers and channel selects): while a direction is
    // enabled, a write to its TCR/RCR only changes the enable bit; FSDIV, MCMC1 and
    // MCMC2 writes are ignored while either direction is enabled.
    pub fn write(&mut self, off: u16, v: u16) {
        self.dirty = true;
        let any_en = (self.tcr | self.rcr) & cr::SPEN != 0;
        match off {
            0x00 => {
                let v = if self.tcr & cr::SPEN != 0 {
                    (self.tcr & !cr::SPEN) | (v & cr::SPEN)
                } else {
                    v
                };
                let was = self.tcr & cr::SPEN != 0;
                self.tcr = v;
                let now = v & cr::SPEN != 0;
                if was && !now {
                    self.tuvf = false;
                    self.tx_fifo.clear();
                    self.tx_next = None;
                    self.tx_busy = false;
                    self.tx_ready = false;
                    self.tx.state = Xfer::Idle;
                    self.tx.in_frame = false;
                    self.dt_en = false;
                } else if !was && now {
                    self.tx = Side {
                        warm: WARMUP,
                        ..Side::default()
                    };
                    // HWR p9-13: enabling the transmitter raises the TX interrupt.
                    self.tx_pending = true;
                }
            }
            0x01 => {
                let v = if self.rcr & cr::SPEN != 0 {
                    (self.rcr & !cr::SPEN) | (v & cr::SPEN)
                } else {
                    v
                };
                let was = self.rcr & cr::SPEN != 0;
                self.rcr = v & !(1 << 11);
                let now = v & cr::SPEN != 0;
                if was && !now {
                    self.rovf = false;
                    self.rx_fifo.clear();
                    self.rx.state = Xfer::Idle;
                    self.rx.in_frame = false;
                } else if !was && now {
                    self.rx = Side {
                        warm: WARMUP,
                        ..Side::default()
                    };
                }
            }
            0x02 => self.push_tx(v),
            0x04 => self.tsckdiv = v,
            0x05 => self.rsckdiv = v,
            0x06 if !any_en => self.tfsdiv = v,
            0x07 if !any_en => self.rfsdiv = v,
            0x09..=0x10 => self.mtcs[usize::from(off - 0x09)] = v,
            0x11..=0x18 => self.mrcs[usize::from(off - 0x11)] = v,
            0x19 if !any_en => self.mcmc1 = v,
            0x1A if !any_en => self.mcmc2 = v,
            _ => {}
        }
    }

    /// Formats a TX word per DTYPE (companding compresses to 8 bits, HWR p9-24).
    fn format_tx(&self, v: u16) -> u16 {
        match (self.tcr & cr::DTYPE) >> 2 {
            2 => u16::from(ulaw_encode(v.cast_signed())),
            3 => u16::from(alaw_encode(v.cast_signed())),
            _ => v,
        }
    }

    /// Formats a received word per DTYPE (HWR Table 9-3).
    fn format_rx(&self, raw: u16) -> u16 {
        let n = Self::slen(self.rcr);
        let mask = if n >= 16 { 0xFFFF } else { (1u16 << n) - 1 };
        let raw = raw & mask;
        match (self.rcr & cr::DTYPE) >> 2 {
            0 => raw,
            1 => {
                let sh = 16 - u32::from(n);
                ((raw << sh).cast_signed() >> sh).cast_unsigned()
            }
            2 => ulaw_decode(raw as u8).cast_unsigned(),
            _ => alaw_decode(raw as u8).cast_unsigned(),
        }
    }

    fn push_tx(&mut self, v: u16) {
        let w = self.format_tx(v);
        // HWR p9-20: a write to a full TX buffer overwrites the newest word.
        if self.tx_fifo.len() >= Self::tx_depth(self.dma_tx) {
            self.tx_fifo.pop_back();
        }
        self.tx_fifo.push_back(w);
    }

    fn push_rx(&mut self, w: Option<u16>) {
        if w.is_some() {
            self.rx_pulse = true;
        }
        // HWR p9-19: the third word overwrites the second and sets ROVF.
        if self.rx_fifo.len() >= Self::depth(self.dma_rx) {
            self.rovf = true;
            self.rx_fifo.pop_back();
        }
        self.rx_fifo.push_back(w);
    }

    /// DMA: the oldest received entry.
    pub(crate) fn dma_rx_pop(&mut self) -> Option<DmaWord> {
        self.dirty = true;
        self.rx_fifo
            .pop_front()
            .map(|w| w.map_or(DmaWord::Skip, DmaWord::Data))
    }

    /// DMA: whether the TX FIFO has room.
    pub(crate) fn dma_tx_space(&self) -> bool {
        self.tcr & cr::SPEN != 0 && self.tx_fifo.len() < DMA_DEPTH
    }

    /// DMA: queues a TX word.
    pub(crate) fn dma_tx_push(&mut self, v: u16) {
        self.dirty = true;
        self.push_tx(v);
    }

    /// Whether channel `c` of a multichannel frame is in the window, and enabled in
    /// `cs` (HWR p9-36 "Window Size/Offset", MCOM).
    fn chan_sel(&self, c: u16, cs: &[u16; 8]) -> (bool, bool) {
        let woff = self.mcmc1 >> 9;
        let wsize = 8 * (((self.mcmc1 >> 5) & 0xF) + 1);
        let in_win = c >= woff && c < woff + wsize;
        let k = if self.mcmc2 & (1 << 4) != 0 {
            c.wrapping_sub(woff)
        } else {
            c
        };
        let en = in_win && k < 128 && cs[usize::from(k / 16)] & (1 << (k % 16)) != 0;
        (in_win, en)
    }

    fn frame_chans(&self) -> u16 {
        (self.mcmc1 >> 9) + 8 * (((self.mcmc1 >> 5) & 0xF) + 1)
    }

    const fn mfd(&self) -> u16 {
        (self.mcmc1 >> 1) & 0xF
    }

    /// For a port in core-mode multichannel operation on external clocks and frame
    /// sync (data driven on rising and sampled on falling clock edges): how many
    /// upcoming driving (rising) and sampling (falling) clock edges are certain to
    /// change nothing but the port's own state (no interrupt request, no frame
    /// boundary), assuming no register access and a frame sync that does not rise
    /// within them. `None` when the port is in any other configuration.
    #[must_use]
    pub fn quiet_clock_edges(&self) -> Option<(u32, u32)> {
        let ext = |cr: u16| cr & (cr::ICLK | cr::IFS | cr::CKRE) == 0;
        if !self.mcm()
            || self.dma_tx
            || self.dma_rx
            || !ext(self.tcr)
            || !ext(self.rcr)
            || self.tx_pending
            || self.tx_pulse
            || self.rx_pulse
            || self.dirty
        {
            return None;
        }
        Some((self.tx_quiet_edges(), self.rx_quiet_edges()))
    }

    fn tx_quiet_edges(&self) -> u32 {
        if self.tcr & cr::SPEN == 0 {
            return u32::MAX;
        }
        let n = Self::slen(self.tcr);
        let Xfer::Run(mut b) = self.tx.state else {
            return 0;
        };
        if !self.tx.in_frame || self.tx.warm > 0 {
            return 0;
        }
        let full = !self.tx_fifo.is_empty();
        let (mut busy, mut next, mut ready) = (self.tx_busy, self.tx_next.is_some(), self.tx_ready);
        let mut chan = self.tx.chan;
        let frame = self.frame_chans();
        let mut safe = 0;
        // Each pass mirrors one drive edge of `tx_step`; stop at the first that may
        // refill (and so request an interrupt) or end the frame.
        while safe < 4096 {
            if b + 1 >= n {
                busy = false;
            }
            if ready && !busy && !next && full {
                return safe;
            }
            ready = full;
            if b + 1 < n {
                b += 1;
            } else {
                chan += 1;
                if chan >= frame {
                    return safe;
                }
                if self.chan_sel(chan, &self.mtcs).1 {
                    busy = true;
                    next = false;
                }
                b = 0;
            }
            safe += 1;
        }
        safe
    }

    fn rx_quiet_edges(&self) -> u32 {
        if self.rcr & cr::SPEN == 0 {
            return u32::MAX;
        }
        let n = u32::from(Self::slen(self.rcr));
        let Xfer::Run(b) = self.rx.state else {
            return 0;
        };
        if !self.rx.in_frame || self.rx.warm > 0 {
            return 0;
        }
        // Edges that only shift bits in, up to the one completing a word that is kept
        // or that ends the frame.
        let mut safe = n - 1 - u32::from(b);
        let mut chan = self.rx.chan;
        loop {
            if self.chan_sel(chan, &self.mrcs).1 {
                return safe;
            }
            chan += 1;
            if chan >= self.frame_chans() {
                return safe;
            }
            safe += n;
        }
    }

    /// [`Self::tick`], returning whether the interrupt requests changed.
    pub(crate) fn tick_irq(&mut self, pins: &mut SportPins) -> bool {
        let irq = (self.rx_irq(), self.tx_irq());
        self.tick(pins);
        (self.rx_irq(), self.tx_irq()) != irq
    }

    /// Advances one HCLK edge.
    pub fn tick(&mut self, pins: &mut SportPins) {
        self.dirty = false;
        self.last_in = Self::inputs(pins);
        self.tx_pulse = std::mem::take(&mut self.tx_pending) && self.tcr & cr::SPEN != 0;
        self.rx_pulse = false;
        let tx_en = self.tcr & cr::SPEN != 0;
        let rx_en = self.rcr & cr::SPEN != 0;

        // Clocks.
        let tclk = if self.tcr & cr::ICLK != 0 {
            let l = self.tx.clk.step(self.tsckdiv);
            pins.tclk_out = l;
            l
        } else {
            pins.tclk_in
        };
        let rclk = if self.rcr & cr::ICLK != 0 {
            let l = self.rx.clk.step(self.rsckdiv);
            pins.rclk_out = l;
            l
        } else {
            pins.rclk_in
        };
        let t_edge = tclk != self.tx.prev_clk;
        let r_edge = rclk != self.rx.prev_clk;
        self.tx.prev_clk = tclk;
        self.rx.prev_clk = rclk;
        // TCR CKRE=0 drives on rising TCLK; RCR CKRE=1 samples on rising RCLK.
        let t_drive = t_edge && (tclk == (self.tcr & cr::CKRE == 0));
        let t_sample = t_edge && !t_drive;
        let r_sample = r_edge && (rclk == (self.rcr & cr::CKRE != 0));
        let r_drive = r_edge && !r_sample;

        // Internal frame syncs, generated on drive edges.
        if r_drive && rx_en && self.rcr & cr::IFS != 0 {
            self.rx.fs_int = if self.rx.fs_cnt == 0 {
                self.rx.fs_cnt = self.rfsdiv;
                true
            } else {
                self.rx.fs_cnt -= 1;
                false
            };
        }
        if t_drive && tx_en && self.tcr & cr::IFS != 0 && !self.mcm() {
            let data_ok = self.tcr & cr::DITFS != 0 || !self.tx_fifo.is_empty();
            self.tx.fs_int = if self.tx.fs_cnt == 0 {
                self.tx.fs_cnt = self.tfsdiv;
                data_ok
            } else {
                self.tx.fs_cnt -= 1;
                false
            };
        }
        let rfs = if self.rcr & cr::IFS != 0 {
            pins.rfs_out = self.rx.fs_int ^ (self.rcr & cr::LFS != 0);
            self.rx.fs_int
        } else {
            pins.rfs_in ^ (self.rcr & cr::LFS != 0)
        };
        let tfs = if self.tcr & cr::IFS != 0 {
            self.tx.fs_int
        } else {
            pins.tfs_in ^ (self.tcr & cr::LFS != 0)
        };

        if rx_en && r_sample {
            self.rx_sample(rfs, pins.dr_in);
        }
        if tx_en {
            self.tx_step(t_drive, t_sample, tfs, rfs);
        }
        pins.dt_out = self.dt;
        pins.dt_en = tx_en && self.dt_en;
        if self.mcm() {
            pins.tfs_out = self.tfs_valid ^ (self.tcr & cr::LFS != 0);
        } else if self.tcr & cr::IFS != 0 {
            pins.tfs_out = self.tx.fs_int ^ (self.tcr & cr::LFS != 0);
        }
    }

    fn rx_bit(&mut self, dr: bool, bit: u8) -> bool {
        let n = Self::slen(self.rcr);
        if self.rcr & cr::SENDN != 0 {
            self.rx.shift |= u16::from(dr) << bit;
        } else {
            self.rx.shift = (self.rx.shift << 1) | u16::from(dr);
        }
        bit + 1 == n
    }

    fn rx_sample(&mut self, fs: bool, dr: bool) {
        let fs_edge = fs && !self.rx.prev_fs;
        self.rx.prev_fs = fs;
        if self.rx.warm > 0 {
            self.rx.warm -= 1;
            return;
        }
        if self.mcm() {
            return self.rx_sample_mcm(fs_edge, dr);
        }
        let late = self.rcr & cr::LAFS != 0;
        let mut sampled = false;
        let bit = match self.rx.state {
            Xfer::Run(b) => Some(b),
            Xfer::Armed => {
                self.rx.shift = 0;
                Some(0)
            }
            _ => None,
        };
        if let Some(b) = bit {
            sampled = true;
            if self.rx_bit(dr, b) {
                let w = self.format_rx(self.rx.shift);
                self.push_rx(Some(w));
                self.rx.shift = 0;
                // FS not required: words follow back to back.
                self.rx.state = if self.rcr & cr::FSR == 0 {
                    Xfer::Run(0)
                } else {
                    Xfer::Idle
                };
            } else {
                self.rx.state = Xfer::Run(b + 1);
            }
        }
        if fs_edge && matches!(self.rx.state, Xfer::Idle | Xfer::Run(0)) {
            if late && !sampled {
                self.rx.shift = 0;
                self.rx.state = if self.rx_bit(dr, 0) {
                    Xfer::Idle
                } else {
                    Xfer::Run(1)
                };
            } else if !late {
                self.rx.state = Xfer::Armed;
            }
        }
    }

    /// One sampling edge in multichannel mode. With MFD > 0 the frame sync for the
    /// next frame arrives while the last bits of the current one are still coming in
    /// (HWR Figure 9-12), so the current bit is processed first.
    fn rx_sample_mcm(&mut self, fs_edge: bool, dr: bool) {
        let was_in = self.rx.in_frame;
        if was_in {
            self.rx_mcm_bit(dr);
        }
        if fs_edge && !self.rx.in_frame {
            let d = self.mfd();
            // The frame-sync edge itself carries bit 0 only when MFD = 0.
            if d > 0 || !was_in {
                self.rx.in_frame = true;
                self.rx.chan = 0;
                self.rx.shift = 0;
                if d == 0 {
                    self.rx.state = Xfer::Run(0);
                    self.rx_mcm_bit(dr);
                } else {
                    self.rx.state = Xfer::Delay(d);
                }
            }
        }
    }

    fn rx_mcm_bit(&mut self, dr: bool) {
        let b = match self.rx.state {
            Xfer::Delay(k) if k > 1 => {
                self.rx.state = Xfer::Delay(k - 1);
                return;
            }
            Xfer::Delay(_) | Xfer::Armed => 0,
            Xfer::Run(b) => b,
            Xfer::Idle => return,
        };
        if self.rx_bit(dr, b) {
            let c = self.rx.chan;
            let (in_win, en) = self.chan_sel(c, &self.mrcs);
            if en {
                let w = self.format_rx(self.rx.shift);
                self.push_rx(Some(w));
            } else if in_win && self.dma_rx && self.mcmc2 & (1 << 3) == 0 {
                // Unpacked DMA: one buffer word per window channel (HWR p9-39).
                self.push_rx(None);
            }
            self.rx.shift = 0;
            self.rx.chan += 1;
            if self.rx.chan >= self.frame_chans() {
                self.rx.in_frame = false;
                self.rx.state = Xfer::Idle;
            } else {
                self.rx.state = Xfer::Run(0);
            }
        } else {
            self.rx.state = Xfer::Run(b + 1);
        }
    }

    fn tx_drive_bit(&mut self, bit: u8) {
        let n = Self::slen(self.tcr);
        let k = if self.tcr & cr::SENDN != 0 {
            bit
        } else {
            n - 1 - bit
        };
        self.dt = (self.tx.shift >> k) & 1 != 0;
    }

    /// HWR p9-19: "when the TX buffer is loaded and a previous word has been
    /// transmitted, the buffer contents are automatically loaded into the output
    /// shifter", and the TX interrupt comes with that load. The shifter is free as soon
    /// as its word is out, not only when the next word's slot starts: in multichannel
    /// mode the word for the next active channel is loaded right after the previous
    /// active channel, across inactive ones.
    ///
    // ASSUMPTION(HWR p9-19, p3-32): the load happens in the serial clock domain, on a
    // TCLK drive edge, for a word that was already in the buffer at the previous drive
    // edge. A word written into an empty buffer by the TX service routine is therefore
    // loaded (and the next interrupt requested) after that routine has returned; the
    // core cannot latch the interrupt while its routine runs.
    fn tx_refill(&mut self) {
        if !self.tx_busy
            && self.tx_next.is_none()
            && let Some(w) = self.tx_fifo.pop_front()
        {
            self.tx_next = Some(w);
            self.tx_pulse = true;
        }
    }

    /// The output shifter on a drive edge, before any word starts on it.
    fn tx_shifter_edge(&mut self, drive: bool, n: u8) {
        if !drive {
            return;
        }
        // The last bit of the shifter's word has been driven for a whole clock.
        if matches!(self.tx.state, Xfer::Run(b) if b + 1 >= n) {
            self.tx_busy = false;
        }
        if self.tx_ready {
            self.tx_refill();
        }
        self.tx_ready = !self.tx_fifo.is_empty();
    }

    /// Starts sending the word in the output shifter; `false` on underflow.
    fn tx_load(&mut self) -> bool {
        self.tx_busy = true;
        if let Some(w) = self.tx_next.take() {
            self.tx.shift = w;
            self.tx.last = w;
            true
        } else {
            // ASSUMPTION(HWR p9-15 "transmitting old data twice"): on underflow the shifter
            // repeats the last word.
            self.tuvf = true;
            self.tx.shift = self.tx.last;
            false
        }
    }

    fn tx_start_word(&mut self) {
        if self.mcm() {
            let c = self.tx.chan;
            let (in_win, en) = self.chan_sel(c, &self.mtcs);
            if en {
                self.tx_load();
                self.dt_en = true;
                self.tfs_valid = true;
                self.tx_drive_bit(0);
            } else {
                if in_win && self.dma_tx && self.mcmc2 & (1 << 2) == 0 {
                    // Unpacked DMA: this channel's buffer word is dropped.
                    if self.tx_next.take().is_none() {
                        self.tx_fifo.pop_front();
                    }
                }
                self.dt_en = false;
                self.tfs_valid = false;
            }
        } else {
            self.tx_load();
            self.dt_en = true;
            self.tx_drive_bit(0);
        }
        self.tx.state = Xfer::Run(0);
    }

    #[allow(clippy::fn_params_excessive_bools)]
    fn tx_step(&mut self, drive: bool, sample: bool, tfs: bool, rfs: bool) {
        let n = Self::slen(self.tcr);
        self.tx_shifter_edge(drive, n);
        if self.mcm() {
            // Multichannel: RFS is the frame reference, seen as soon as it rises
            // (late framing, HWR p9-35).
            let rise = rfs && !self.tx.prev_fs_async;
            self.tx.prev_fs_async = rfs;
            if drive && self.tx.warm > 0 {
                self.tx.warm -= 1;
            }
            if drive && self.tx.in_frame {
                match self.tx.state {
                    Xfer::Delay(k) if k > 1 => self.tx.state = Xfer::Delay(k - 1),
                    Xfer::Delay(_) => self.tx_start_word(),
                    Xfer::Run(b) if b + 1 < n => {
                        self.tx.state = Xfer::Run(b + 1);
                        if self.dt_en {
                            self.tx_drive_bit(b + 1);
                        }
                    }
                    Xfer::Run(_) => {
                        self.tx.chan += 1;
                        if self.tx.chan >= self.frame_chans() {
                            self.tx.in_frame = false;
                            self.tx.state = Xfer::Idle;
                            self.dt_en = false;
                            self.tfs_valid = false;
                        } else {
                            self.tx_start_word();
                        }
                    }
                    _ => {}
                }
            }
            if drive
                && !self.tx.in_frame
                && let Some(k) = self.tx.next_frame.take()
            {
                // The frame that was running when the sync arrived has just ended.
                self.tx.in_frame = true;
                self.tx.chan = 0;
                if k <= 1 {
                    self.tx_start_word();
                } else {
                    self.tx.state = Xfer::Delay(k - 1);
                }
            }
            if rise && self.tx.warm == 0 {
                let d = self.mfd();
                if self.tx.in_frame {
                    // ASSUMPTION(HWR Figure 9-12): a frame sync during the last bit of a
                    // frame starts the next one after MFD edges; one earlier is ignored.
                    if d > 0 {
                        self.tx.next_frame = Some(d);
                    }
                } else {
                    self.tx.in_frame = true;
                    self.tx.chan = 0;
                    if d == 0 {
                        self.tx_start_word();
                    } else {
                        self.tx.state = Xfer::Delay(d);
                    }
                }
            }
            return;
        }
        let late = self.tcr & cr::LAFS != 0;
        if drive {
            if self.tx.warm > 0 {
                self.tx.warm -= 1;
            }
            match self.tx.state {
                Xfer::Armed => self.tx_start_word(),
                Xfer::Run(b) if b + 1 < n => {
                    self.tx.state = Xfer::Run(b + 1);
                    self.tx_drive_bit(b + 1);
                }
                Xfer::Run(_) => {
                    if self.tcr & cr::FSR == 0 {
                        self.tx_start_word();
                    } else {
                        self.tx.state = Xfer::Idle;
                    }
                }
                _ => {}
            }
        }
        // Frame sync detection: early syncs on the sampling edge (word starts on the next
        // drive edge); late syncs as soon as they rise (first bit with the sync).
        let idle =
            matches!(self.tx.state, Xfer::Idle) || (self.tcr & cr::FSR == 0 && !self.tx.in_frame);
        if late {
            let rise = tfs && !self.tx.prev_fs_async;
            self.tx.prev_fs_async = tfs;
            if rise && self.tx.warm == 0 && idle {
                self.tx.in_frame = true;
                self.tx_start_word();
            }
        } else if sample {
            let rise = tfs && !self.tx.prev_fs;
            self.tx.prev_fs = tfs;
            if rise && self.tx.warm == 0 && idle {
                self.tx.in_frame = true;
                self.tx.state = Xfer::Armed;
            }
        }
    }
}
