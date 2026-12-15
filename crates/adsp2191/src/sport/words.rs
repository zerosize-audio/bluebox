//! Word-level model of a SPORT in core-mode multichannel operation on an external
//! clock and frame sync (an external codec as master), for fast emulation.
//!
//! [`Sport`] follows the serial clock edge by edge. When the clock and the frame sync
//! come from a free-running codec, every interesting moment of a frame is known in
//! advance: the frame sync, the start of each channel's word on a driving edge and the
//! completion of each received word on a sampling edge. [`WordPort`] keeps the same
//! buffers, status bits and interrupt rules as [`Sport`] but is advanced only at those
//! moments, by a caller that knows when they happen (see the `tx_*` and `rx_*`
//! methods): the transmit buffer, the output shifter's next word (refilled, with the
//! transmit interrupt, when the shifter is free and the buffer held a word at the
//! previous driving edge), underflow (the last word is sent again), the two-word
//! receive buffer with overflow, and the channel counter in `STATR`.
//!
//! Supported configuration ([`WordPort::supported`]): multichannel mode with external
//! transmit and receive clocks and frame sync (`ICLK`, `IFS` and `CKRE` clear), no DMA,
//! at most 16 channels per frame. In any other configuration nothing is transferred.

use std::collections::VecDeque;

use super::{CORE_DEPTH, Sport, cr, stat};

/// Driving edges from enable until a frame sync is honoured (as [`Sport`]'s warm-up).
pub const WARMUP_EDGES: u64 = super::WARMUP as u64;

/// What a driving edge of the transmit clock does to the output shifter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxEdge {
    /// Channel `c` of the frame starts on this edge (the previous word, if any, has
    /// been on the wire for its whole last bit).
    Start(u16),
    /// The edge after the last bit of the frame, with no new frame starting on it.
    End,
    /// Any other edge while the shifter is idle.
    Idle,
}

/// One SPORT, advanced a word at a time.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // independent status bits of the port
pub struct WordPort {
    /// Register file (configuration registers only; its data path is unused).
    regs: Sport,
    /// The transmit data register and the core cycle at which it was last written
    /// while empty.
    tx_buf: Option<u16>,
    tx_buf_at: u64,
    /// The word loaded into the output shifter, waiting for its channel.
    tx_next: Option<u16>,
    /// The shifter is sending a word.
    tx_busy: bool,
    tx_last: u16,
    tuvf: bool,
    tx_in_frame: bool,
    tx_enabled_at: u64,
    enable_pulse: bool,
    rx_fifo: VecDeque<u16>,
    rx_last: u16,
    rovf: bool,
    rx_chan: u16,
    rx_in_frame: bool,
    rx_enabled_at: u64,
    rx_pulse: bool,
    /// Cached bitmask of enabled TX/RX channels `0..16`.
    tx_mask: u16,
    rx_mask: u16,
}

impl Default for WordPort {
    fn default() -> Self {
        Self::new()
    }
}

impl WordPort {
    /// After reset.
    #[must_use]
    pub fn new() -> Self {
        Self {
            regs: Sport::new(),
            tx_buf: None,
            tx_buf_at: 0,
            tx_next: None,
            tx_busy: false,
            tx_last: 0,
            tuvf: false,
            tx_in_frame: false,
            tx_enabled_at: 0,
            enable_pulse: false,
            rx_fifo: VecDeque::with_capacity(CORE_DEPTH + 1),
            rx_last: 0,
            rovf: false,
            rx_chan: 0,
            rx_in_frame: false,
            rx_enabled_at: 0,
            rx_pulse: false,
            tx_mask: 0,
            rx_mask: 0,
        }
    }

    fn refresh_masks(&mut self) {
        let mut tm = 0u16;
        let mut rm = 0u16;
        for c in 0..16u16 {
            if self.regs.chan_sel(c, &self.regs.mtcs).1 {
                tm |= 1 << c;
            }
            if self.regs.chan_sel(c, &self.regs.mrcs).1 {
                rm |= 1 << c;
            }
        }
        self.tx_mask = tm;
        self.rx_mask = rm;
    }

    /// Bitmask of enabled transmit channels `0..16`.
    #[must_use]
    pub const fn tx_chan_mask(&self) -> u16 {
        self.tx_mask
    }

    /// Bitmask of enabled receive channels `0..16`.
    #[must_use]
    pub const fn rx_chan_mask(&self) -> u16 {
        self.rx_mask
    }

    /// Whether the configuration is one this model follows (see the module
    /// documentation).
    #[must_use]
    pub fn supported(&self) -> bool {
        let r = &self.regs;
        let ext = |c: u16| c & (cr::ICLK | cr::IFS | cr::CKRE) == 0;
        r.mcm() && ext(r.tcr) && ext(r.rcr) && r.frame_chans() <= 16
    }

    /// Transmitter enabled.
    #[must_use]
    pub const fn tx_enabled(&self) -> bool {
        self.regs.tcr & cr::SPEN != 0
    }

    /// Receiver enabled.
    #[must_use]
    pub const fn rx_enabled(&self) -> bool {
        self.regs.rcr & cr::SPEN != 0
    }

    /// Multichannel frame delay (serial clocks from frame sync to the first bit).
    #[must_use]
    pub const fn frame_delay(&self) -> u16 {
        self.regs.mfd()
    }

    /// Channels per frame (window offset + size).
    #[must_use]
    pub fn frame_chans(&self) -> u16 {
        self.regs.frame_chans()
    }

    /// Whether transmit channel `c` is enabled.
    #[must_use]
    pub fn tx_channel(&self, c: u16) -> bool {
        if c < 16 {
            self.tx_mask & (1 << c) != 0
        } else {
            self.regs.chan_sel(c, &self.regs.mtcs).1
        }
    }

    /// Whether receive channel `c` is enabled.
    #[must_use]
    pub fn rx_channel(&self, c: u16) -> bool {
        if c < 16 {
            self.rx_mask & (1 << c) != 0
        } else {
            self.regs.chan_sel(c, &self.regs.mrcs).1
        }
    }

    /// Whether a transmit frame is running.
    #[must_use]
    pub const fn tx_in_frame(&self) -> bool {
        self.tx_in_frame
    }

    /// Whether a receive frame is running.
    #[must_use]
    pub const fn rx_in_frame(&self) -> bool {
        self.rx_in_frame
    }

    /// Whether the output shifter is sending a word.
    #[must_use]
    pub const fn tx_busy(&self) -> bool {
        self.tx_busy
    }

    /// Whether the output shifter holds the next word, waiting for its channel.
    #[must_use]
    pub const fn tx_loaded(&self) -> bool {
        self.tx_next.is_some()
    }

    /// Whether the transmit buffer holds a word.
    #[must_use]
    pub const fn tx_buf_full(&self) -> bool {
        self.tx_buf.is_some()
    }

    /// Whether a driving edge at which the shifter is free would refill it, given the
    /// edge before it at core cycle `prev_edge`.
    #[must_use]
    pub const fn tx_would_refill(&self, prev_edge: u64) -> bool {
        self.tx_enabled()
            && self.tx_next.is_none()
            && self.tx_buf.is_some()
            && self.tx_buf_at <= prev_edge
    }

    /// Whether the transmit buffer holds a word and the shifter has room for it (the
    /// next free driving edge after the buffer's write refills it).
    #[must_use]
    pub const fn tx_refill_waiting(&self) -> bool {
        self.tx_enabled() && self.tx_next.is_none() && self.tx_buf.is_some()
    }

    /// Core cycle at which the transmit buffer received its word.
    #[must_use]
    pub const fn tx_buf_at(&self) -> u64 {
        self.tx_buf_at
    }

    /// Takes the transmit interrupt raised by enabling the transmitter.
    pub const fn take_enable_pulse(&mut self) -> bool {
        std::mem::replace(&mut self.enable_pulse, false)
    }

    /// Takes the receive interrupt request raised since the last call.
    pub const fn take_rx_pulse(&mut self) -> bool {
        std::mem::replace(&mut self.rx_pulse, false)
    }

    /// `STATR`.
    #[must_use]
    pub fn statr(&self) -> u16 {
        let mut v = (self.rx_chan.min(127) & 0x7F) << 4;
        if self.rovf {
            v |= stat::ROVF;
        }
        if !self.rx_fifo.is_empty() {
            v |= stat::RXS;
        }
        if self.tx_buf.is_some() {
            v |= stat::TXS;
        }
        if self.tuvf {
            v |= stat::TUVF;
        }
        v
    }

    /// Reads a register (offset 0x00–0x1A within the block).
    pub fn read(&mut self, off: u16) -> u16 {
        match off {
            0x03 => {
                // HWR p9-20: reading an empty RX buffer returns the old data.
                if let Some(w) = self.rx_fifo.pop_front() {
                    self.rx_last = w;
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
            0x02 => self.tx_buf.unwrap_or(0),
            0x03 => self.rx_fifo.front().copied().unwrap_or(self.rx_last),
            0x08 => self.statr(),
            _ => self.regs.peek(off),
        }
    }

    /// Writes a register at core cycle `now`.
    pub fn write(&mut self, off: u16, v: u16, now: u64) {
        match off {
            0x00 => {
                let was = self.tx_enabled();
                self.regs.write(off, v);
                match (was, self.tx_enabled()) {
                    (true, false) => {
                        self.tuvf = false;
                        self.tx_buf = None;
                        self.tx_next = None;
                        self.tx_busy = false;
                        self.tx_in_frame = false;
                    }
                    (false, true) => {
                        self.tx_enabled_at = now;
                        // HWR p9-13: enabling the transmitter raises the TX interrupt.
                        self.enable_pulse = true;
                    }
                    _ => {}
                }
            }
            0x01 => {
                let was = self.rx_enabled();
                self.regs.write(off, v);
                match (was, self.rx_enabled()) {
                    (true, false) => {
                        self.rovf = false;
                        self.rx_fifo.clear();
                        self.rx_in_frame = false;
                    }
                    (false, true) => self.rx_enabled_at = now,
                    _ => {}
                }
            }
            0x02 => {
                let w = self.regs.format_tx(v);
                // HWR p9-20: a write to a full TX buffer overwrites the newest word.
                if self.tx_buf.is_none() {
                    self.tx_buf_at = now;
                }
                self.tx_buf = Some(w);
            }
            _ => {
                self.regs.write(off, v);
                self.refresh_masks();
            }
        }
    }

    /// The frame sync rises. `tx_edges` / `rx_edges`: driving / sampling edges since
    /// the transmitter / receiver was enabled (a sync is honoured after the warm-up).
    /// Returns whether a transmit and a receive frame start.
    pub fn frame_sync(&mut self, tx_edges: u64, rx_edges: u64) -> (bool, bool) {
        let ok = self.supported();
        let tx = ok && self.tx_enabled() && tx_edges > WARMUP_EDGES;
        let rx = ok && self.rx_enabled() && rx_edges > WARMUP_EDGES;
        if tx {
            self.tx_in_frame = true;
        }
        if rx {
            self.rx_in_frame = true;
            self.rx_chan = 0;
        }
        (tx, rx)
    }

    /// Core cycle of the enable (for the warm-up count).
    #[must_use]
    pub const fn tx_enabled_at(&self) -> u64 {
        self.tx_enabled_at
    }

    /// Core cycle of the receiver's enable.
    #[must_use]
    pub const fn rx_enabled_at(&self) -> u64 {
        self.rx_enabled_at
    }

    /// A driving edge of the transmit clock; `prev_edge` is the core cycle of the
    /// driving edge before it. Returns whether the transmit interrupt is requested
    /// (the shifter took a word from the buffer) and, for a channel start, the word
    /// driven on DT (`None` while DT is three-stated).
    pub fn tx_edge(&mut self, edge: TxEdge, prev_edge: u64) -> (bool, Option<u16>) {
        if !self.tx_enabled() {
            return (false, None);
        }
        if matches!(edge, TxEdge::Start(_) | TxEdge::End) {
            // The last bit of the shifter's word has been driven for a whole clock.
            self.tx_busy = false;
        }
        let pulse = !self.tx_busy && self.tx_would_refill(prev_edge);
        if pulse {
            self.tx_next = self.tx_buf.take();
        }
        let word = match edge {
            TxEdge::Start(c) if self.tx_in_frame => {
                if self.tx_channel(c) {
                    self.tx_busy = true;
                    let w = if let Some(w) = self.tx_next.take() {
                        self.tx_last = w;
                        w
                    } else {
                        // ASSUMPTION(HWR p9-15): on underflow the last word is sent again.
                        self.tuvf = true;
                        self.tx_last
                    };
                    Some(w)
                } else {
                    None
                }
            }
            TxEdge::End => {
                self.tx_in_frame = false;
                None
            }
            _ => None,
        };
        (pulse, word)
    }

    /// The sampling edge completing receive channel `c` with the raw word `raw` (as
    /// shifted in, MSB first). Returns whether a word entered the buffer.
    pub fn rx_word(&mut self, c: u16, raw: u16) -> bool {
        if !self.rx_enabled() || !self.rx_in_frame {
            return false;
        }
        let kept = self.rx_channel(c);
        if kept {
            let w = self.regs.format_rx(raw);
            // HWR p9-19: the third word overwrites the second and sets ROVF.
            if self.rx_fifo.len() >= CORE_DEPTH {
                self.rovf = true;
                self.rx_fifo.pop_back();
            }
            self.rx_fifo.push_back(w);
            self.rx_pulse = true;
        }
        self.rx_chan = c + 1;
        if self.rx_chan >= self.frame_chans() {
            self.rx_in_frame = false;
        }
        kept
    }

    /// Fast-path advancing an entire 16-channel `0x0F0F` TDM frame (`Start(0)..=Start(12)`,
    /// active channels `0,1,2,3,8,9,10,11`) in one shot when `tx_next` and `tx_buf` are
    /// loaded, `rx_fifo` is empty, and all 8 TX pulses are handled in-place (`take_slot`
    /// on channels `1,2,3,4,9,10`, `0x00CE` on channel `11`, `0x0FFE` swap on channel `12`).
    ///
    /// Returns `Some(([tx0, tx1, tx2, tx3, tx8, tx9, tx10, tx11], [rx0, rx1, rx2, rx3, rx8, rx9, rx10, rx11]))`
    /// on success, leaving `tx_next = Some(fmt(tx_f610))`, `tx_buf = Some(fmt(tx_f611))`,
    /// `tx_busy = false`, `rx_fifo = []`, `rx_last = rx11`, `rx_chan = 16`, `rx_in_frame = false`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_tdm_frame_0f0f(
        &mut self,
        rx_raw: [u16; 8],
        batch_tx: &[u16; 6],
        tx_f610: u16,
        tx_f611: u16,
        prev1: u64,
        c_te12: u64,
    ) -> Option<([u16; 8], [u16; 8])> {
        if !self.tx_enabled()
            || !self.rx_enabled()
            || !self.tx_in_frame
            || !self.rx_in_frame
            || self.rx_chan != 0
            || self.tx_mask != 0x0F0F
            || self.rx_mask != 0x0F0F
            || self.frame_chans() != 16
            || self.tx_next.is_none()
            || self.tx_buf.is_none()
            || self.tx_buf_at > prev1
            || !self.rx_fifo.is_empty()
        {
            return None;
        }
        let tx0 = self.tx_next.take()?;
        let tx1 = self.tx_buf.take()?;
        let t2 = self.regs.format_tx(batch_tx[0]);
        let t3 = self.regs.format_tx(batch_tx[1]);
        let t8 = self.regs.format_tx(batch_tx[2]);
        let t9 = self.regs.format_tx(batch_tx[3]);
        let t10 = self.regs.format_tx(batch_tx[4]);
        let t11 = self.regs.format_tx(batch_tx[5]);
        let tx_out = [tx0, tx1, t2, t3, t8, t9, t10, t11];
        self.tx_last = t11;
        self.tx_next = Some(self.regs.format_tx(tx_f610));
        self.tx_buf = Some(self.regs.format_tx(tx_f611));
        self.tx_buf_at = c_te12 + 25;
        self.tx_busy = false;

        let rx_out = rx_raw.map(|w| self.regs.format_rx(w));
        self.rx_last = rx_out[7];
        self.rx_chan = 16;
        self.rx_in_frame = false;
        self.rx_pulse = false;
        Some((tx_out, rx_out))
    }

    /// Advances `rx_chan` over inactive channels when no RX channel in the skipped range
    /// is enabled.
    #[inline]
    pub fn skip_inactive_rx(&mut self, to: u16) {
        if self.rx_enabled() && self.rx_in_frame {
            self.rx_chan = to;
            if self.rx_chan >= self.frame_chans() {
                self.rx_in_frame = false;
            }
        }
    }
}
