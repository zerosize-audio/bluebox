//! Everything on the PIC's pins: the chip-select decoder, the SPI bus fan-out (through
//! the 3.3 V inverters to the DSP and the codec, directly to the CV DAC and the LED
//! driver), the CV de-multiplexers, the panel, MIDI, and the DSP's reset and boot-mode
//! inputs.
//!
//! The PIC leads the co-simulation: its callbacks arrive in non-decreasing time, and the
//! DSP (with the codec) is advanced only as far as needed to answer a read of a net it
//! drives.

use pic18::{Board, PinEvent, Port, SpiTransfer};

use crate::cv::{CvBank, Mux, MuxAction};
use crate::dac8531::Dac8531;
use crate::dsp_side::{DspRunner, LogicEvent, LogicNet};
use crate::midi::{MidiIn, MidiOutDecoder};
use crate::panel::{Mm5450, Panel, PanelInputs};
use crate::params::BoardParams;
use crate::time::{ClockDomain, Time};

/// Port A pins.
mod ra {
    /// Second Main LED (active low).
    pub const MAIN2: u8 = 1 << 0;
    /// Codec `CLATCH` (inverted).
    pub const CLATCH_N: u8 = 1 << 1;
    /// DSP `SPISS0` (inverted).
    pub const DSP_SS_N: u8 = 1 << 2;
    /// Left S/H mux enable (active low).
    pub const SH_LEFT: u8 = 1 << 3;
    /// Right S/H mux enable (active low, open drain with pull-up).
    pub const SH_RIGHT: u8 = 1 << 4;
    /// Decoder enable `G2A` (active low).
    pub const DEC_EN: u8 = 1 << 5;
}

/// Port C pins.
mod rc {
    /// Decoder / mux address bits.
    pub const ADDR: u8 = 0x07;
    /// SPI clock.
    pub const SCK: u8 = 1 << 3;
    /// SPI data in (MISO).
    pub const SDI: u8 = 1 << 4;
    /// SPI data out.
    pub const SDO: u8 = 1 << 5;
    /// MIDI out.
    pub const TX: u8 = 1 << 6;
    /// MIDI in.
    pub const RX: u8 = 1 << 7;
}

/// Decoder outputs.
mod y {
    /// Encoder buffer 1 output enable.
    pub const BUF0: u8 = 1 << 0;
    /// Encoder buffer 2 output enable.
    pub const BUF1: u8 = 1 << 1;
    /// Column-LED latch clock.
    pub const LATCH: u8 = 1 << 2;
    /// LED driver data enable.
    pub const LED_DE: u8 = 1 << 3;
    /// CV DAC `SYNC`.
    pub const DAC_SYNC: u8 = 1 << 6;
    /// DSP `OPMODE`.
    pub const OPMODE: u8 = 1 << 7;
}

/// Which SPI device a transfer addressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpiDevice {
    /// The DSP (SPI0 slave).
    Dsp,
    /// The codec's control port.
    Codec,
    /// The CV DAC.
    Dac,
    /// The LED driver.
    Led,
    /// Nothing selected.
    None,
}

/// One byte the PIC's MSSP exchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpiRecord {
    /// Start of the byte (first SDO bit).
    pub t: Time,
    /// Device selected at the start.
    pub device: SpiDevice,
    /// Byte the PIC sent (on its SDO pin).
    pub mosi: u8,
    /// Byte the PIC received (on its SDI pin).
    pub miso: u8,
    /// SCK half period in Fosc cycles.
    pub half_period: u64,
}

impl SpiRecord {
    /// The byte as the DSP or codec receives it (through the inverter).
    #[must_use]
    pub const fn mosi_at_slave(&self) -> u8 {
        !self.mosi
    }
}

/// A delayed glue-logic event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Glue {
    /// Decoder outputs settle to this value.
    Decoder(u8),
    /// '244 output enables (bit k = buffer k driving).
    Buffers(u8),
    /// The column-LED latch loads this byte.
    Latch(u8),
    /// A mux switch action.
    Mux(u8, MuxAction, u64),
    /// The DAC's slew ramp of this generation reaches its knee.
    DacKnee(u64),
}

/// Key and cached result of [`Board::next_input_change`].
type InputCache = ((u64, Option<Time>, Option<Time>, Option<Time>), Option<u64>);

/// The PIC's board.
pub struct PicSide {
    fosc: ClockDomain,
    origin: Time,
    p: BoardParams,
    /// The DSP and everything on its side.
    pub dsp: DspRunner,
    /// Delayed glue-logic events sorted descending by `(t, seq)` so `last()` is earliest.
    glue_q: Vec<(Time, u64, Glue)>,
    next_glue: Time,
    seq: u64,
    /// Effective pin levels (driven or pulled), ports A–E.
    pins: [u8; 5],
    /// Decoder outputs as seen at their destinations.
    decoder: u8,
    /// Last decoder output value queued into `glue_q` (deduplicates no-op `Glue::Decoder` pushes).
    last_decoder_out: u8,
    buffers: u8,
    /// Times PORTB's driver changes, until the PIC has sampled past them.
    buffer_edges: std::collections::VecDeque<Time>,
    /// The CV path.
    pub cv: CvBank,
    /// The CV DAC's interface.
    pub dac: Dac8531,
    mux: [Mux; 2],
    /// The LED driver.
    pub mm5450: Mm5450,
    latch: u8,
    /// Panel inputs.
    pub inputs: PanelInputs,
    /// MIDI in line.
    pub midi_in: MidiIn,
    /// MIDI out decoder.
    pub midi_out: MidiOutDecoder,
    /// Every SPI byte, oldest first (up to the log limit).
    pub spi_log: Vec<SpiRecord>,
    /// Panel state after every LED driver frame or latch load.
    pub panel_log: Vec<(Time, Panel)>,
    /// PIC-driven logic events (four-pole switch).
    pub logic: Vec<LogicEvent>,
    /// USART frames the PIC started: `(time, byte)`.
    pub usart_log: Vec<(Time, u8)>,
    /// The MSSP exchanges whole bytes (fast engine, see [`Board::spi_byte`]).
    byte_mode: bool,
    /// Cached result of [`Board::next_input_change`], keyed by `(after, midi_front, panel_front, buf_front)`.
    input_cache: Option<InputCache>,
}

impl std::fmt::Debug for PicSide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PicSide")
            .field("dsp", &self.dsp)
            .field("pins", &self.pins)
            .finish_non_exhaustive()
    }
}

impl PicSide {
    /// The board around a PIC whose Fosc cycle 0 is at `origin`.
    #[must_use]
    pub fn new(dsp: DspRunner, origin: Time, p: &BoardParams) -> Self {
        let fosc = ClockDomain::from_hz(40_000_000, p.crystals.pic_ppm);
        let bit = ClockDomain::from_hz(crate::midi::BAUD, 0.0).time_of(1);
        Self {
            fosc,
            origin,
            p: p.clone(),
            dsp,
            glue_q: Vec::with_capacity(8),
            next_glue: Time::MAX,
            seq: 0,
            pins: [0xFF; 5],
            decoder: 0xFF,
            last_decoder_out: 0xFF,
            buffers: 0,
            buffer_edges: std::collections::VecDeque::new(),
            cv: CvBank::new(p.cv),
            dac: Dac8531::default(),
            mux: [Mux::default(); 2],
            mm5450: Mm5450::default(),
            latch: 0xFF,
            inputs: PanelInputs::default(),
            midi_in: MidiIn::new(p.gates.opto, bit),
            midi_out: MidiOutDecoder::new(bit),
            spi_log: Vec::new(),
            panel_log: Vec::new(),
            logic: Vec::new(),
            usart_log: Vec::new(),
            byte_mode: p.engine == crate::params::Engine::Fast,
            input_cache: None,
        }
    }

    /// Board time of Fosc cycle `n`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    #[must_use]
    pub const fn time_of(&self, n: u64) -> Time {
        Time(self.origin.0 + self.fosc.time_of(n).0)
    }

    /// The first Fosc cycle at or after board time `t`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    #[must_use]
    pub const fn fosc_at_or_after(&self, t: Time) -> u64 {
        self.fosc
            .first_cycle_at_or_after(t.saturating_sub(self.origin))
    }

    /// When the PIC starts executing.
    #[must_use]
    pub const fn origin(&self) -> Time {
        self.origin
    }

    /// The current panel lights.
    #[must_use]
    pub fn panel(&self) -> Panel {
        Panel::from_hw(
            self.mm5450.outputs,
            self.latch,
            self.pins[0] & ra::MAIN2 != 0,
            self.pins[4] & 0x04 != 0,
        )
    }

    /// Effective pin levels of a port.
    #[must_use]
    pub const fn pins(&self, port: Port) -> u8 {
        self.pins[port.index()]
    }

    #[inline]
    fn push(&mut self, t: Time, g: Glue) {
        self.seq += 1;
        let item = (t, self.seq, g);
        if t < self.next_glue {
            self.next_glue = t;
            self.glue_q.push(item);
            return;
        }
        // Keep sorted descending by `(t, seq)` so `last()` is the minimum.
        let mut i = self.glue_q.len();
        while i > 0 {
            let (ti, si, _) = self.glue_q[i - 1];
            if (ti, si) >= (t, self.seq) {
                break;
            }
            i -= 1;
        }
        self.glue_q.insert(i, item);
    }

    /// Processes every glue event at or before `t`.
    #[inline]
    pub fn drain(&mut self, t: Time) {
        if t < self.next_glue {
            return;
        }
        self.drain_slow(t);
    }

    fn drain_slow(&mut self, t: Time) {
        while let Some(&(tg, _, g)) = self.glue_q.last() {
            if tg > t {
                self.next_glue = tg;
                return;
            }
            self.glue_q.pop();
            self.next_glue = self.glue_q.last().map_or(Time::MAX, |&(tn, _, _)| tn);
            self.glue(tg, g);
        }
        self.next_glue = Time::MAX;
    }

    /// Hands the CV segments created so far to the analog voice link, if connected.
    /// Must run before the DSP side (which clocks the voices) passes their start.
    #[inline]
    fn feed_voices(&mut self) {
        if !self.cv.has_tap_events() {
            return;
        }
        let codec = &mut self.dsp.side_mut().codec;
        if codec.has_voices() {
            self.cv.drain_tap(|e| codec.voice_cv(e));
        }
    }

    /// Advances the DSP side (and the voices it clocks) to `t`.
    fn advance_dsp(&mut self, t: Time) {
        self.feed_voices();
        self.dsp.advance_to(t);
    }

    /// The pole-switch drive (RE1) level.
    #[must_use]
    pub const fn four_pole(&self) -> bool {
        self.pins[4] & 0x02 != 0
    }

    /// Brings everything (glue and the DSP side) up to `t`.
    pub fn sync(&mut self, t: Time) {
        self.drain(t);
        self.advance_dsp(t);
        self.inputs.advance(t);
    }

    fn log_panel(&mut self, t: Time) {
        if self.panel_log.len() < self.p.log_limit {
            let p = self.panel();
            if self.panel_log.last().is_none_or(|&(_, last)| last != p) {
                self.panel_log.push((t, p));
            }
        }
    }

    fn glue(&mut self, t: Time, g: Glue) {
        match g {
            Glue::Decoder(new) => {
                let changed = new ^ self.decoder;
                self.decoder = new;
                if changed & (y::BUF0 | y::BUF1) != 0 {
                    let en = !new & 3;
                    let tb = t + self.p.gates.ahc244_oe;
                    self.push(tb, Glue::Buffers(en));
                    self.buffer_edges.push_back(tb);
                }
                if changed & y::LATCH != 0 && new & y::LATCH != 0 {
                    let d = self.pins[1];
                    self.push(t + self.p.gates.ahc273, Glue::Latch(d));
                }
                if changed & y::DAC_SYNC != 0 {
                    self.dac.set_sync(new & y::DAC_SYNC != 0);
                }
                if changed & y::OPMODE != 0 {
                    self.dsp.opmode.drive(t, new & y::OPMODE != 0);
                }
            }
            Glue::Buffers(en) => self.buffers = en,
            Glue::Latch(d) => {
                self.latch = d;
                self.log_panel(t);
            }
            Glue::Mux(side, action, generation) => {
                let s = usize::from(side);
                if self.mux[s].apply(action, generation) {
                    match action {
                        MuxAction::Open(c) => self.cv.disconnect(t, s, c),
                        MuxAction::Close(c) => self.cv.connect(t, s, c),
                    }
                }
            }
            Glue::DacKnee(generation) => self.cv.dac_knee(t, generation),
        }
    }

    #[inline]
    fn decoder_inputs(&mut self, t: Time) {
        let enabled = self.pins[0] & ra::DEC_EN == 0;
        let addr = self.pins[2] & rc::ADDR;
        let out = if enabled { !(1u8 << addr) } else { 0xFF };
        if out != self.last_decoder_out {
            self.last_decoder_out = out;
            self.push(t + self.p.gates.ahc138, Glue::Decoder(out));
        }
    }

    fn mux_inputs(&mut self, t: Time) {
        let addr = self.pins[2] & rc::ADDR;
        let cv = self.p.cv;
        for (side, bit) in [(0u8, ra::SH_LEFT), (1, ra::SH_RIGHT)] {
            let en_n = self.pins[0] & bit != 0;
            let s = usize::from(side);
            if en_n && self.mux[s].is_idle() {
                continue;
            }
            let mut scheduled = [(Time::ZERO, MuxAction::Open(0), 0u64); 2];
            let mut len = 0usize;
            self.mux[s].inputs_into(t, en_n, addr, &cv, |ta, a, g| {
                scheduled[len] = (ta, a, g);
                len += 1;
            });
            for &(ta, a, g) in &scheduled[..len] {
                self.push(ta, Glue::Mux(side, a, g));
            }
        }
    }

    fn port_a(&mut self, t: Time, old: u8, new: u8) {
        let ch = old ^ new;
        let inv = self.p.gates.lvc04;
        if ch & ra::CLATCH_N != 0 {
            let c = &mut self.dsp.side_mut().codec;
            let clatch_low = new & ra::CLATCH_N != 0;
            if clatch_low {
                let sck = self.pins[2] & rc::SCK != 0;
                let sdo = self.pins[2] & rc::SDO != 0;
                c.cclk.drive(t, !sck);
                c.cdata.drive(t, !sdo);
                if inv == Time::ZERO {
                    c.refresh();
                    c.advance_to(t);
                }
            }
            c.clatch.drive(t + inv, !clatch_low);
            c.refresh();
        }
        if ch & ra::DSP_SS_N != 0 {
            self.dsp
                .side_mut()
                .ss
                .drive(t + inv, new & ra::DSP_SS_N == 0);
        }
        if ch & (ra::SH_LEFT | ra::SH_RIGHT) != 0 {
            self.mux_inputs(t);
        }
        if ch & ra::DEC_EN != 0 {
            self.decoder_inputs(t);
        }
        if ch & ra::MAIN2 != 0 {
            self.log_panel(t);
        }
    }

    fn port_c(&mut self, t: Time, old: u8, new: u8) {
        let ch = old ^ new;
        let inv = self.p.gates.lvc04;
        if ch & rc::ADDR != 0 {
            self.decoder_inputs(t);
            self.mux_inputs(t);
        }
        // In byte mode the MSSP moves SCK and SDO only to their final levels at the end
        // of a byte, after [`Self::spi_byte_edges`] has applied every edge: these
        // drives then repeat levels already on the nets.
        if ch & (rc::SCK | rc::SDO) != 0 {
            let sck = new & rc::SCK != 0;
            let sdo = new & rc::SDO != 0;
            let codec_sel = self.pins[0] & ra::CLATCH_N != 0;
            let dsp_fast = self.dsp.is_fast();
            let side = self.dsp.side_mut();
            if !dsp_fast {
                side.sck.drive(t + inv, !sck);
                side.mosi.drive(t + inv, !sdo);
            }
            if codec_sel {
                side.codec.cclk.drive(t + inv, !sck);
                side.codec.cdata.drive(t + inv, !sdo);
                side.codec.refresh();
            }
            if ch & rc::SCK != 0 {
                // A clock edge sees the data that was on the wire before it.
                let din = old & rc::SDO != 0;
                if let Some(frame) = self.dac.set_sclk(sck, din)
                    && let Some((tk, g)) = self.cv.dac_write(t, frame)
                {
                    self.push(tk, Glue::DacKnee(g));
                }
                let de_n = self.decoder & y::LED_DE != 0;
                if self.mm5450.clock(sck, din, de_n) {
                    self.log_panel(t);
                }
            }
        }
        if ch & rc::TX != 0 {
            self.midi_out.edge(
                t + self.p.gates.act05 + self.p.gates.act05,
                new & rc::TX != 0,
            );
        }
    }

    fn port_d(&mut self, t: Time, old: u8, new: u8) {
        if (old ^ new) & 0x80 != 0 {
            let reset_n = new & 0x80 == 0;
            let tr = t + self.p.gates.lvc04;
            self.dsp.reset_n.drive(tr, reset_n);
            let c = &mut self.dsp.side_mut().codec;
            c.reset_n.drive(tr, reset_n);
            c.refresh();
        }
    }

    fn port_e(&mut self, t: Time, old: u8, new: u8) {
        let ch = old ^ new;
        if ch & 0x02 != 0 {
            let level = new & 0x02 != 0;
            if self.logic.len() < self.p.log_limit {
                self.logic.push(LogicEvent {
                    t,
                    net: LogicNet::FourPole,
                    level,
                });
            }
            // RE1 drives the pole-switch bases directly through 1.5 k.
            self.dsp.side_mut().codec.voice_four_pole(t, level);
        }
        if ch & 0x04 != 0 {
            self.log_panel(t);
        }
    }

    /// A byte-level SPI transfer (fast engine): the SCK and SDO edges reach the CV DAC,
    /// the LED driver and (while selected) the codec's control port at their times;
    /// the DSP exchanges the whole byte at its end. Returns the byte on SDI.
    #[allow(clippy::too_many_lines)]
    fn spi_byte_edges(&mut self, x: &SpiTransfer) -> u8 {
        let t_end = self.time_of(x.t_end);
        self.drain(t_end);
        let inv = self.p.gates.lvc04;
        // RA1 high = CLATCH low (the codec's port listens); RA2 high = DSP selected.
        let codec_sel = self.pins[0] & ra::CLATCH_N != 0;
        let dsp_sel = self.pins[0] & ra::DSP_SS_N != 0;
        let mut sck = self.pins[2] & rc::SCK != 0;
        let mut sdo = self.pins[2] & rc::SDO != 0;
        let mut codec_bits = 0xFFu8;
        // When the DSP alone is listening (neither codec, DAC8531 nor MM5450 is active),
        // the 16 clock toggles leave sck unchanged and only the final two edges matter.
        let led_off = self.decoder & y::LED_DE != 0;
        let dsp_only = !codec_sel && self.dac.sync_high() && led_off;
        // DAC8531-only byte (majority of CV traffic): no codec, DSP or LED active, and
        // not the (sck=1, cke=0) mode where the first falling edge sees the prior SDO.
        let dac_only =
            (x.cke || !sck) && led_off && !self.dac.sync_high() && !dsp_sel && !codec_sel;
        // MM5450-only byte (front-panel LED refresh): no codec, DSP or DAC active, and
        // not the (sck=0, cke=0) mode where the first rising edge sees the prior SDO.
        let led_only = (x.cke || sck)
            && !led_off
            && self.mm5450.clk() == sck
            && self.dac.sync_high()
            && !dsp_sel
            && !codec_sel;
        let mut dsp_edge = [t_end + inv; 2];
        if dsp_only {
            let (last1, last2) = if x.cke {
                (15u64, 16u64)
            } else {
                (14u64, 15u64)
            };
            // On last1, sck flips to !sck; on last2, sck returns to sck.
            dsp_edge[usize::from(sck)] = self.time_of(x.t_start + last1 * x.half_period) + inv;
            dsp_edge[usize::from(!sck)] = self.time_of(x.t_start + last2 * x.half_period) + inv;
            sdo = x.mosi & 1 != 0;
            // Keep DAC/LED clock edge detectors aligned with final SCK level.
            let _ = self.dac.set_sclk(sck, sdo);
            let _ = self.mm5450.clock(sck, sdo, true);
        } else if dac_only {
            sdo = x.mosi & 1 != 0;
            let _ = self.mm5450.clock(sck, sdo, true);
            if let Some(frame) = self.dac.shift_byte(x.mosi, sck) {
                let s_last = if !sck && x.cke { 16u64 } else { 15u64 };
                let t = if s_last == 16 {
                    t_end
                } else {
                    self.time_of(x.t_start + s_last * x.half_period)
                };
                if let Some((tk, g)) = self.cv.dac_write(t, frame) {
                    self.push(tk, Glue::DacKnee(g));
                }
            }
        } else if led_only {
            sdo = x.mosi & 1 != 0;
            let _ = self.dac.set_sclk(sck, sdo);
            if let Some(k) = self.mm5450.shift_byte(x.mosi, sck) {
                let s = 2 * u64::from(k) + if x.cke && sck { 2 } else { 1 };
                let t = if s == 16 {
                    t_end
                } else {
                    self.time_of(x.t_start + s * x.half_period)
                };
                self.log_panel(t);
            }
        } else {
            let mut k = 0;
            for s in 0..=16u64 {
                let t = self.time_of(x.t_start + s * x.half_period);
                let sample = if x.smp {
                    s >= 2 && s % 2 == 0
                } else {
                    s % 2 == 1
                };
                if sample && codec_sel {
                    let ts = t.saturating_sub(self.p.gates.ahct08);
                    self.advance_dsp(ts);
                    // The DSP side may already be past `ts`: the control edges this byte
                    // drove since then still have to reach the codec's port.
                    let codec = &mut self.dsp.side_mut().codec;
                    codec.advance_to(ts);
                    let cout = codec.cout.at(ts);
                    if cout == Some(false) {
                        codec_bits &= !(0x80 >> k);
                    }
                }
                if sample {
                    k += 1;
                }
                let toggles = if x.cke { (1..=16).contains(&s) } else { s < 16 };
                let new_sck = sck ^ toggles;
                let new_sdo = if s < 16 && s % 2 == 0 {
                    x.mosi >> (7 - s / 2) & 1 != 0
                } else {
                    sdo
                };
                if new_sck != sck {
                    dsp_edge[usize::from(!new_sck)] = t + inv;
                    // A clock edge sees the data that was on the wire before it.
                    if let Some(frame) = self.dac.set_sclk(new_sck, sdo)
                        && let Some((tk, g)) = self.cv.dac_write(t, frame)
                    {
                        self.push(tk, Glue::DacKnee(g));
                    }
                    let de_n = self.decoder & y::LED_DE != 0;
                    if self.mm5450.clock(new_sck, sdo, de_n) {
                        self.log_panel(t);
                    }
                }
                if codec_sel && (new_sck != sck || new_sdo != sdo) {
                    let side = self.dsp.side_mut();
                    side.codec.cclk.drive(t + inv, !new_sck);
                    side.codec.cdata.drive(t + inv, !new_sdo);
                    side.codec.refresh();
                }
                sck = new_sck;
                sdo = new_sdo;
            }
        }
        // The nets end at the pins' final levels.
        let dsp_fast = self.dsp.is_fast();
        let side = self.dsp.side_mut();
        if !dsp_fast {
            side.sck.drive(t_end + inv, !sck);
            side.mosi.drive(t_end + inv, !sdo);
        }
        if codec_sel {
            side.codec.cclk.drive(t_end + inv, !sck);
            side.codec.cdata.drive(t_end + inv, !sdo);
            side.codec.refresh();
        }
        let dsp_bits = if dsp_sel {
            self.feed_voices();
            self.dsp.spi_word(dsp_edge, !x.mosi, !sck).unwrap_or(0xFF)
        } else {
            0xFF
        };
        dsp_bits & codec_bits
    }

    fn device(&self) -> SpiDevice {
        if self.decoder & y::DAC_SYNC == 0 {
            SpiDevice::Dac
        } else if self.decoder & y::LED_DE == 0 {
            SpiDevice::Led
        } else if self.pins[0] & ra::CLATCH_N != 0 {
            SpiDevice::Codec
        } else if self.pins[0] & ra::DSP_SS_N != 0 {
            SpiDevice::Dsp
        } else {
            SpiDevice::None
        }
    }
}

impl Board for PicSide {
    #[inline]
    fn read_port(&mut self, port: Port, t: u64) -> u8 {
        match port {
            Port::A => 0xFF,
            Port::B => {
                let t = self.time_of(t);
                self.drain(t);
                self.inputs.advance(t);
                match self.buffers {
                    // ASSUMPTION: both buffers enabled at once (never selected by the
                    // decoder) would fight; the result is their AND.
                    0 => 0xFF,
                    en => (0..2)
                        .filter(|k| en >> k & 1 != 0)
                        .fold(0xFF, |acc, k| acc & self.inputs.buffer_byte(k)),
                }
            }
            Port::C => {
                let t = self.time_of(t);
                let ts = t.saturating_sub(self.p.gates.ahct08);
                // The fast engine never drives MISO as a pin (whole bytes go through
                // `spi_word`), so the DSP need not be brought up to `ts` unless the
                // codec may be driving the line by then.
                if self.dsp.is_fast() && self.dsp.side().codec.cout_off_through(ts) {
                    let rx = self.midi_in.level_at(t);
                    return !(rc::SDI | rc::RX) | rc::SDI | (u8::from(rx) << 7);
                }
                self.advance_dsp(ts);
                let dsp = self.dsp.miso.at(ts);
                let codec = self.dsp.side_mut().codec.cout.at(ts);
                let miso = match (dsp, codec) {
                    (None, None) => true,
                    (Some(a), None) => a,
                    (None, Some(b)) => b,
                    // ASSUMPTION: a bus fight resolves to the AND of the drivers.
                    (Some(a), Some(b)) => a && b,
                };
                let rx = self.midi_in.level_at(t);

                !(rc::SDI | rc::RX) | u8::from(miso) << 4 | u8::from(rx) << 7
            }
            Port::D => {
                let t = self.time_of(t);
                self.inputs.advance(t);
                let cols_low = !(self.pins[3] >> 4) & 0x07;
                0xF0 | self.inputs.rows(cols_low)
            }
            Port::E => {
                let t = self.time_of(t);
                self.inputs.advance(t);
                0xFE | u8::from(self.inputs.shift_pin())
            }
        }
    }

    fn next_input_change(&mut self, after: u64) -> Option<u64> {
        let m0 = self.midi_in.first_change();
        let p0 = self.inputs.first_change();
        let b0 = self.buffer_edges.front().copied();
        if m0.is_none() && p0.is_none() && b0.is_none() {
            return None;
        }
        let key = (after, m0, p0, b0);
        if let Some((k, res)) = self.input_cache
            && k == key
        {
            return res;
        }
        // The PIC has sampled every input up to `after`; changes it may already have
        // seen through other reads must still be reported if they are later.
        let ta = self.time_of(after);
        self.midi_in.prune(ta);
        self.inputs.prune(ta);
        while self.buffer_edges.front().is_some_and(|&t| t <= ta) {
            self.buffer_edges.pop_front();
        }
        let m = self.midi_in.first_change();
        let p = self.inputs.first_change();
        let b = self.buffer_edges.front().copied();
        let res = [m, p, b]
            .into_iter()
            .flatten()
            .min()
            .map(|t| self.fosc_at_or_after(t).max(after + 1));
        self.input_cache = Some(((after, m, p, b), res));
        res
    }

    #[inline]
    fn pin_event(&mut self, ev: &PinEvent) {
        let i = ev.port.index();
        // Undriven pins float high (pull-ups on RA4 and RD7; elsewhere ASSUMPTION).
        let new = (ev.level & ev.output_enable) | !ev.output_enable;
        let old = self.pins[i];
        if new == old {
            return;
        }
        let t = self.time_of(ev.t);
        // Fast path for the hottest pin toggles on the board:
        // 1) `RA2` (`DSP_SS_N`) alone never touches `glue_q`, codec latch, muxes, decoder, or LEDs.
        if ev.port == Port::A {
            let ch = old ^ new;
            if ch == ra::DSP_SS_N {
                self.pins[i] = new;
                let inv = self.p.gates.lvc04;
                self.dsp
                    .side_mut()
                    .ss
                    .drive(t + inv, new & ra::DSP_SS_N == 0);
                return;
            }
            if ch & !(ra::SH_LEFT | ra::SH_RIGHT) == 0 {
                self.drain(t);
                self.pins[i] = new;
                self.mux_inputs(t);
                return;
            }
        }
        // 2) `RC5` (`SDO`) alone in fast byte-mode while codec is deselected is a no-op
        // (`spi_byte_edges` already delivered all byte edges; `port_c` ignores SDO alone).
        if ev.port == Port::C
            && (old ^ new) == rc::SDO
            && self.dsp.is_fast()
            && self.pins[0] & ra::CLATCH_N == 0
        {
            self.pins[i] = new;
            return;
        }
        self.drain(t);
        self.pins[i] = new;
        match ev.port {
            Port::A => self.port_a(t, old, new),
            Port::B => {}
            Port::C => self.port_c(t, old, new),
            Port::D => self.port_d(t, old, new),
            Port::E => self.port_e(t, old, new),
        }
    }

    #[inline]
    fn pin_event_refresh(&mut self, ev: &PinEvent) -> bool {
        let before = self.buffer_edges.len();
        self.pin_event(ev);
        self.buffer_edges.len() != before
    }

    #[inline]
    fn spi_byte_mode(&self) -> bool {
        self.byte_mode
    }

    #[inline]
    fn spi_byte(&mut self, x: &SpiTransfer) -> u8 {
        self.spi_byte_edges(x)
    }

    #[inline]
    fn spi_byte_refresh(&mut self, x: &SpiTransfer) -> (u8, bool) {
        let before = self.buffer_edges.len();
        let rx = self.spi_byte_edges(x);
        (rx, self.buffer_edges.len() != before)
    }

    #[inline]
    fn spi_transfer(&mut self, x: &SpiTransfer) {
        if self.spi_log.len() < self.p.log_limit {
            let t = self.time_of(x.t_start);
            let device = self.device();
            self.spi_log.push(SpiRecord {
                t,
                device,
                mosi: x.mosi,
                miso: x.miso,
                half_period: x.half_period,
            });
        }
    }

    fn usart_tx(&mut self, t: u64, data: u16) {
        let t = self.time_of(t);
        if self.usart_log.len() < self.p.log_limit {
            self.usart_log.push((t, data.to_le_bytes()[0]));
        }
    }
}
