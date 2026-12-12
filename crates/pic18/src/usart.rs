//! USART, asynchronous mode (bit-level TX waveform, majority-sampled RX).

use crate::board::{Board, Port};
use crate::chip::{Ev, Pic18, round_up4};
use crate::sfr::*;

/// One received word in the RCREG FIFO.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RxEntry {
    /// 8 or 9 data bits.
    pub data: u16,
    /// Stop bit was 0.
    pub ferr: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Usart {
    /// TXSTA writable bits.
    pub txsta: u8,
    /// RCSTA writable bits.
    pub rcsta: u8,
    /// Fosc time the BRG was last restarted (SPBRG write).
    pub brg_origin: u64,
    pub txreg: Option<u16>,
    /// Frame being shifted out: bits LSb first incl. start and stop.
    pub tsr: Option<(u32, u8)>,
    /// Index of the next bit to put on the line.
    pub tx_bit: u8,
    /// Current TX line level.
    pub tx_line: bool,
    pub fifo: [RxEntry; 2],
    pub fifo_len: u8,
    pub oerr: bool,
    /// Receiver state: `None` idle, `Some(bit)` sampling bit `bit` (0 = start).
    pub rx_bit: Option<u8>,
    pub rx_start: u64,
    pub rx_shift: u16,
    /// Recent RX pin transitions `(time, level)`, oldest first.
    pub rx_hist: Vec<(u64, bool)>,
    pub rx_level: bool,
}

impl Default for Usart {
    fn default() -> Self {
        Self {
            txsta: 0,
            rcsta: 0,
            brg_origin: 0,
            txreg: None,
            tsr: None,
            tx_bit: 0,
            tx_line: true,
            fifo: [RxEntry {
                data: 0,
                ferr: false,
            }; 2],
            fifo_len: 0,
            oerr: false,
            rx_bit: None,
            rx_start: 0,
            rx_shift: 0,
            rx_hist: Vec::new(),
            rx_level: true,
        }
    }
}

impl Usart {
    pub(crate) fn fifo_top(&self) -> Option<&RxEntry> {
        (self.fifo_len > 0).then_some(&self.fifo[0])
    }

    fn async_enabled(&self) -> bool {
        self.rcsta & RCSTA_SPEN != 0 && self.txsta & TXSTA_SYNC == 0
    }

    fn level_at(&self, t: u64) -> bool {
        self.rx_hist
            .iter()
            .rev()
            .find(|&&(ct, _)| ct <= t)
            .map_or_else(
                || self.rx_hist.first().map_or(self.rx_level, |&(_, l)| !l),
                |&(_, l)| l,
            )
    }
}

impl<B: Board> Pic18<B> {
    /// Bit time in Fosc cycles.
    pub(crate) fn usart_bit_time(&self) -> u64 {
        let div = if self.usart.txsta & TXSTA_BRGH != 0 {
            16
        } else {
            64
        };
        div * (u64::from(self.ram[SPBRG as usize]) + 1)
    }

    /// True if the USART drives RC6 (TX).
    pub(crate) fn usart_owns_tx(&self) -> bool {
        self.usart.async_enabled()
    }

    pub(crate) fn txsta_value(&self) -> u8 {
        self.usart.txsta
            | if self.usart.tsr.is_none() {
                TXSTA_TRMT
            } else {
                0
            }
    }

    pub(crate) fn rcsta_value(&self) -> u8 {
        let top = self.usart.fifo_top();
        self.usart.rcsta
            | if top.is_some_and(|e| e.ferr) {
                RCSTA_FERR
            } else {
                0
            }
            | if self.usart.oerr { RCSTA_OERR } else { 0 }
            | top.map_or(0, |e| u8::from(e.data & 0x100 != 0))
    }

    pub(crate) fn read_rcreg(&mut self) -> u8 {
        let Some(&top) = self.usart.fifo_top() else {
            return 0;
        };
        self.usart.fifo[0] = self.usart.fifo[1];
        self.usart.fifo_len -= 1;
        if self.usart.fifo_len == 0 {
            self.clear_flag(PIR1, PIR1_RCIF);
        }
        top.data as u8
    }

    pub(crate) fn write_spbrg(&mut self, v: u8) {
        self.ram[SPBRG as usize] = v;
        self.usart.brg_origin = self.ctx_t;
    }

    pub(crate) fn write_txsta(&mut self, v: u8) {
        let old = self.usart.txsta;
        self.usart.txsta = v & !TXSTA_TRMT & !0x08;
        let on = TXSTA_TXEN;
        if old & on == 0 && v & on != 0 {
            // ASSUMPTION(DS39564C §16.2.1): TXIF = TXREG empty, set as soon as TXEN is set.
            if self.usart.txreg.is_none() {
                self.set_flag(PIR1, PIR1_TXIF);
            }
            self.usart_try_load(self.ctx_t);
        } else if old & on != 0 && v & on == 0 {
            self.usart_tx_abort();
        }
        self.update_port(Port::C);
    }

    pub(crate) fn write_rcsta(&mut self, v: u8) {
        let old = self.usart.rcsta;
        self.usart.rcsta = v & 0xF8;
        if old & RCSTA_CREN != 0 && v & RCSTA_CREN == 0 {
            self.usart.oerr = false;
            self.usart.rx_bit = None;
            self.cancel(Ev::UsartRx);
        }
        if old & RCSTA_SPEN != 0 && v & RCSTA_SPEN == 0 {
            self.usart_tx_abort();
            self.usart.rx_bit = None;
            self.cancel(Ev::UsartRx);
        }
        if old & RCSTA_SPEN == 0 && v & RCSTA_SPEN != 0 {
            self.usart.tx_line = true;
            self.usart_try_load(self.ctx_t);
        }
        self.update_port(Port::C);
    }

    fn usart_tx_abort(&mut self) {
        self.usart.tsr = None;
        self.usart.txreg = None;
        self.usart.tx_line = true;
        self.cancel(Ev::UsartTx);
        self.cancel(Ev::UsartTxif);
        self.clear_flag(PIR1, PIR1_TXIF);
    }

    pub(crate) fn write_txreg(&mut self, v: u8) {
        let data = u16::from(v) | u16::from(self.usart.txsta & TXSTA_TX9D) << 8;
        self.ram[TXREG as usize] = v;
        self.usart.txreg = Some(data);
        self.clear_flag(PIR1, PIR1_TXIF);
        self.usart_try_load(self.ctx_t);
    }

    fn tx_ready(&self) -> bool {
        self.usart.async_enabled() && self.usart.txsta & TXSTA_TXEN != 0
    }

    /// Schedules the TXREG → TSR transfer if possible (one instruction cycle after `t`).
    fn usart_try_load(&mut self, t: u64) {
        if self.tx_ready() && self.usart.txreg.is_some() && self.usart.tsr.is_none() {
            self.schedule(Ev::UsartTxif, round_up4(t) + 4);
        }
    }

    /// TXREG → TSR transfer: TXIF set, start bit at the next BRG tick.
    pub(crate) fn usart_txif_event(&mut self, t: u64) {
        let Some(data) = self.usart.txreg.take() else {
            return;
        };
        if !self.tx_ready() || self.usart.tsr.is_some() {
            self.usart.txreg = Some(data);
            return;
        }
        let nine = self.usart.txsta & TXSTA_TX9 != 0;
        let nbits = if nine { 9 } else { 8 };
        let frame = (u32::from(data) & ((1 << nbits) - 1)) << 1 | 1 << (nbits + 1);
        self.usart.tsr = Some((frame, nbits + 2));
        self.usart.tx_bit = 0;
        self.set_flag(PIR1, PIR1_TXIF);
        let bit = self.usart_bit_time();
        let origin = self.usart.brg_origin;
        // ASSUMPTION(ref): the start bit begins at the next BRG tick, the BRG phase being
        // set by the last SPBRG write.
        let start = origin + (t.saturating_sub(origin)).div_ceil(bit) * bit;
        self.schedule(Ev::UsartTx, start);
        let tb = self.board_time(start);
        self.board
            .usart_tx(tb, data & if nine { 0x1FF } else { 0xFF });
        self.refresh_board_event();
    }

    /// One TX bit boundary.
    pub(crate) fn usart_tx_event(&mut self, t: u64) {
        let Some((frame, len)) = self.usart.tsr else {
            return;
        };
        let i = self.usart.tx_bit;
        self.ctx_t = t;
        if i < len {
            self.usart.tx_line = frame >> i & 1 != 0;
            self.usart.tx_bit = i + 1;
            self.update_port(Port::C);
            self.schedule(Ev::UsartTx, t + self.usart_bit_time());
        } else {
            // Stop bit done: TSR empty; load the next word immediately (same BRG tick).
            self.usart.tsr = None;
            if self.tx_ready() && self.usart.txreg.is_some() {
                self.usart_txif_event(t);
            }
        }
    }

    // ------------------------------------------------------------------ receive

    /// RC7 changed to `level` at `t`.
    pub(crate) fn usart_rx_edge(&mut self, t: u64, level: bool) {
        let u = &mut self.usart;
        u.rx_level = level;
        u.rx_hist.push((t, level));
        if u.rx_hist.len() > 16 {
            u.rx_hist.drain(..8);
        }
        let receiving = u.async_enabled() && u.rcsta & RCSTA_CREN != 0 && !u.oerr;
        if receiving && !level && u.rx_bit.is_none() {
            u.rx_bit = Some(0);
            u.rx_start = t;
            u.rx_shift = 0;
            let first = self.rx_sample_time(0);
            self.schedule(Ev::UsartRx, first);
        }
    }

    /// Fosc time of the last of the three samples of bit `i` (0 = start bit).
    fn rx_sample_time(&self, i: u8) -> u64 {
        let bit = self.usart_bit_time();
        self.usart.rx_start + bit / 2 + u64::from(i) * bit + bit / 16
    }

    pub(crate) fn usart_rx_event(&mut self, t: u64) {
        let Some(i) = self.usart.rx_bit else {
            return;
        };
        let bit = self.usart_bit_time();
        let centre = t - bit / 16;
        // ASSUMPTION(ref): three samples at the bit centre and ±1/16 bit, majority vote.
        let votes = [centre - bit / 16, centre, t]
            .iter()
            .filter(|&&s| self.usart.level_at(s))
            .count();
        let level = votes >= 2;
        let nbits: u8 = if self.usart.rcsta & RCSTA_RX9 != 0 {
            9
        } else {
            8
        };
        match i {
            0 if level => {
                // False start bit.
                self.usart.rx_bit = None;
                return;
            }
            0 => {}
            i if i <= nbits => {
                self.usart.rx_shift |= u16::from(level) << (i - 1);
            }
            _ => {
                self.usart.rx_bit = None;
                self.usart_rx_complete(RxEntry {
                    data: self.usart.rx_shift,
                    ferr: !level,
                });
                // After a bad stop bit (line low) a new falling edge is needed.
                return;
            }
        }
        self.usart.rx_bit = Some(i + 1);
        let next = self.rx_sample_time(i + 1);
        self.schedule(Ev::UsartRx, next);
    }

    fn usart_rx_complete(&mut self, e: RxEntry) {
        let u = &mut self.usart;
        if usize::from(u.fifo_len) >= u.fifo.len() {
            u.oerr = true;
            return;
        }
        u.fifo[usize::from(u.fifo_len)] = e;
        u.fifo_len += 1;
        self.set_flag(PIR1, PIR1_RCIF);
    }
}
