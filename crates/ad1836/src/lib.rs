//! Analog Devices AD1836A multichannel audio codec: three stereo DACs, two stereo
//! ADCs, an SPI control port and a flexible serial data port.
//!
//! The model has two halves:
//!
//! * **Pins at bit level.** The control port ([`Ad1836::set_control`]) is an SPI slave
//!   evaluated on every pin change. The serial ports run from MCLK: the board calls
//!   [`Ad1836::step`] once per MCLK half period (or [`Ad1836::tick_mclk`] for whole
//!   periods) and reads/writes [`Ad1836::pins`]. Every serial edge falls on a known
//!   MCLK edge (see [`serial`] for the frame layouts), so a board that converts MCLK
//!   edges to its own clock with [`ClockBridge`] gives the DSP cycle-exact timing.
//! * **Converter behaviour at sample level.** Each received DAC frame goes through
//!   de-emphasis, the volume ramp and mute, the interpolation filter and the analog
//!   output stage (full scale, offset, distortion, seeded noise) and comes out of
//!   [`Ad1836::dac_out`] as L samples of six differential output voltages at L·fs.
//!   The ADC consumes L input samples per frame from [`Ad1836::adc_in`] (PGA, full
//!   scale, overload clipping, noise, decimation filter, high-pass filter, peak
//!   detectors). The filters are documented in [`dsp::fir`].
//!
//! Page and table numbers refer to the AD1836A data sheet, Rev. A (Analog Devices,
//! 2003–2012). A condensed reference is in `analysis/ref/ad1836.md`.
//!
//! # Example
//!
//! ```
//! use ad1836::{Ad1836, Config, Reg};
//!
//! let mut codec = Ad1836::new(Config::default());
//! // Packed AUX (TDM) master mode, 24-bit words, as the instrument's PIC programs it.
//! codec.spi_transfer(ad1836::ControlWord::write(Reg::AdcCtrl2, 0x380).encode());
//! assert_eq!(codec.register(Reg::AdcCtrl2), 0x380);
//! codec.tick_mclk(4500 + 256); // initialisation, then one frame
//! let volts: Vec<[f64; 6]> = codec.dac_out().collect();
//! assert_eq!(volts.len(), 8); // one 48 kHz frame at 8× oversampling
//! ```
//!
//! # Open questions
//!
//! Choices the data sheet leaves open are marked `ASSUMPTION(ref)` in the code:
//!
//! 1. **COUT timing** (`control`): Figure 3 has no edge detail. COUT drives D9..D0 on the
//!    falling CCLK edges after the sixth rising edge so the master samples D*k* with
//!    CDATA D*k* (this is how the instrument's PIC reads it). COUT is three-stated outside
//!    read frames. Frames with more than 16 clocks latch the last 16 bits, shorter
//!    frames are ignored.
//! 2. **Control register read-back**: the data sheet says control registers "cannot be
//!    read back"; by default an SPI read of one leaves COUT three-stated.
//!    [`Config::control_readback`] makes them readable. [`Ad1836::register`] always
//!    reads the model's copy.
//! 3. **SPI anomaly** ("a write to a DAC control register following an ADC register
//!    access may not be executed"): modelled only with [`Config::spi_anomaly`], as
//!    dropping the first write to DAC Control 1/2 after an ADC register access.
//! 4. **Clock-mode writes** ("other SPI bits written during the same transaction may
//!    be lost"): a write that changes the clock mode updates only bits 7:6.
//! 5. **Reserved codes** (`regs`): reserved serial modes are I²S, word width 11 is 24
//!    bits, clock mode 11 is 256·fs, PGA gain codes 101–111 are 12 dB.
//! 6. **DSP mode** (`serial`): LRCLK is a one-BCLK pulse at the start of each channel,
//!    MSB one BCLK later (as I²S); channels alternate starting with left.
//! 7. **TDM edges** (`serial`): Figure 9 is followed (codec drives on rising BCLK,
//!    samples DSDATA1 on falling, frame sync in the BCLK before the MSB); Table 7
//!    words the ASDATA delay "from ABCLK falling" for all modes.
//! 8. **AUX interface**: AUXLRCLK falls (left) 3½ TDM BCLKs before FSTDM rises
//!    (the midpoint of Figure 9's "3½ ± ½"); AUXBCLK = 64·fs falls with it. Aux ADC
//!    words (I²S, 24 bits) enter the next TDM frame after they complete; aux DAC words
//!    leave in the next aux frame. In slave mode the frame is re-phased on each falling
//!    external AUXLRCLK and the aux data still uses the internal bit timing.
//! 9. **96 kHz** (`serial`): Packed 256 and Packed AUX ignore the ADC 96 kHz bit (256
//!    BCLKs do not fit); the filters keep their 44.1 kHz-normalised specification.
//!    ADC2 reads zero at 96 kHz. The DAC rate is set by its incoming frames.
//! 10. **Filters** (`dsp::fir`): the DAC filter is 2–4 taps longer than the Table 6
//!     group delay allows, so that ripple and attenuation are both met; realised delay
//!     19.875/fs at 8× against 19.684/fs.
//! 11. **Volume ramp** (`analog`): linear, one volume LSB per sample (configurable).
//!     Volume 0 is digital silence; 1–1023 is linear gain n/1023.
//! 12. **Peak readback** (`analog`): whole-dB attenuation truncated (0 = within 1 dB of
//!     full scale), −60 dB minimum, cleared detector reads −60 dB.
//! 13. **ADC2 PGA** (`analog`): gain applies only when ADC Control 3 routes ADC2
//!     through the PGA; single-ended inputs share the differential full scale.
//! 14. **Overload** (`analog`, `dsp::clip`): the modulator input clips at ±full scale;
//!     the 8·fs stream's clip is anti-aliased (first-order ADAA on the clip's residual,
//!     standing in for the 64·fs modulator; samples inside full scale pass bit-exactly);
//!     the decimated word saturates at 24 bits.
//! 15. **De-emphasis** (`dsp::iir`): a first-order minimax fit per setting (≤0.093 dB
//!     error), designed for the setting's nominal rate.
//! 16. **Power-down and reset**: power-down bits zero the digital signal while the
//!     clocks keep running; after reset (or `PD/RST` release) the serial port stays idle
//!     for 4500 MCLKs ([`Config::init_mclks`]) while SPI writes are accepted. No DAC
//!     samples are produced while the DAC receives no frames.
//! 17. **Word width text**: the data sheet text says RJ width is set by "Bits 6 and 7"
//!     of ADC Control 2; Table 18 puts it in bits 5:4, which the model uses.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

pub mod analog;
pub mod bridge;
pub mod control;
pub mod dsp;
pub mod regs;
pub mod serial;

use std::collections::VecDeque;

pub use analog::{AnalogIn, AnalogParams};
pub use bridge::ClockBridge;
pub use control::ControlPins;
pub use dsp::Oversampling;
pub use dsp::fir::HalfBand2x;
pub use regs::{ClockMode, ControlWord, Reg, Registers, SerialMode, WordWidth};

use analog::{AdcPath, DacPath};
use control::{ControlEvent, ControlPort};
use serial::SlaveDecoder;

/// Model configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// Oversampling of the analog streams ([`Ad1836::dac_out`], [`Ad1836::adc_in`]).
    pub oversampling: Oversampling,
    /// Converter analog parameters.
    pub analog: AnalogParams,
    /// Seed of the noise generators.
    pub seed: u64,
    /// MCLK frequency in Hz; only used to scale the noise density (the timing is in
    /// MCLK edges).
    pub mclk_hz: f64,
    /// MCLK periods from reset to the serial port running (Table 7 `tPDRR`: 4500).
    pub init_mclks: u32,
    /// Make SPI reads of control registers return their value (the part does not).
    pub control_readback: bool,
    /// Model the SPI anomaly (open question 3).
    pub spi_anomaly: bool,
    /// Volume/mute ramp speed in volume LSBs (1/1023) per sample.
    pub ramp_lsb_per_sample: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            oversampling: Oversampling::X8,
            analog: AnalogParams::typical(),
            seed: 0x1836,
            mclk_hz: 12_288_000.0,
            init_mclks: 4500,
            control_readback: false,
            spi_anomaly: false,
            ramp_lsb_per_sample: 1.0,
        }
    }
}

/// Levels on the serial-port and reset pins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct Pins {
    /// `PD/RST` input (active low: `false` holds the part in reset).
    pub pd_rst: bool,
    /// DBCLK input (DAC bit clock; external AUXBCLK in AUX slave mode).
    pub dbclk: bool,
    /// DLRCLK input (DAC LR clock; external AUXLRCLK in AUX slave mode).
    pub dlrclk: bool,
    /// DSDATA1–3 inputs (DSDATA1 = TDM data in, DSDATA2/3 = AAUXDATA1/2 in AUX mode).
    pub dsdata: [bool; 3],
    /// ABCLK output (TDM BCLK in AUX mode).
    pub abclk: bool,
    /// ALRCLK output (TDM frame sync in AUX mode).
    pub alrclk: bool,
    /// ASDATA1/2 outputs (TDM data out and DAUXDATA in AUX mode).
    pub asdata: [bool; 2],
    /// AUXBCLK driven onto the DBCLK pin (AUX master mode).
    pub auxbclk: bool,
    /// AUXLRCLK driven onto the DLRCLK pin (AUX master mode).
    pub auxlrclk: bool,
    /// Whether the codec drives DBCLK/DLRCLK (AUX master mode).
    pub aux_clk_drive: bool,
}

impl Default for Pins {
    fn default() -> Self {
        Self {
            pd_rst: true,
            dbclk: false,
            dlrclk: false,
            dsdata: [false; 3],
            abclk: false,
            alrclk: false,
            asdata: [false; 2],
            auxbclk: false,
            auxlrclk: false,
            aux_clk_drive: false,
        }
    }
}

/// Phase (internal ticks) at which AUXLRCLK falls: 3½ TDM BCLKs = 7 ticks before the
/// frame sync rises at tick 510 (Figure 9 note).
const AUX_LR_PHASE: u32 = 503;

/// The codec.
#[derive(Debug, Clone)]
pub struct Ad1836 {
    cfg: Config,
    /// Serial-port and reset pins: the board writes the inputs before [`Self::step`]
    /// and reads the outputs after it.
    pub pins: Pins,
    control: ControlPins,
    port: ControlPort,
    regs: Registers,
    /// Last access touched an ADC register (SPI anomaly).
    adc_touched: bool,
    in_reset: bool,
    init_edges: u64,
    div: u32,
    phase: u32,
    adc_words: [u32; 4],
    aux_adc: [u32; 4],
    tdm_acc: [u32; 8],
    tdm_words: [u32; 8],
    aux_rx_acc: [u32; 2],
    aux_rx: [u32; 4],
    aux_tx: [u32; 2],
    aux_dac: [u32; 2],
    prev_ext_lr: bool,
    slave: SlaveDecoder,
    dac: DacPath,
    adc: AdcPath,
    dac_words: [i32; 6],
    out: VecDeque<[f64; 6]>,
    inp: VecDeque<AnalogIn>,
    test_adc: Option<[i32; 4]>,
    dac_tap: Option<Vec<[i32; 6]>>,
}

impl Ad1836 {
    /// A codec just out of reset (registers zero, initialisation pending).
    #[must_use]
    pub fn new(cfg: Config) -> Self {
        Self {
            pins: Pins::default(),
            control: ControlPins::default(),
            port: ControlPort::new(),
            regs: Registers::new(),
            adc_touched: false,
            in_reset: false,
            init_edges: 2 * u64::from(cfg.init_mclks),
            div: 0,
            phase: 0,
            adc_words: [0; 4],
            aux_adc: [0; 4],
            tdm_acc: [0; 8],
            tdm_words: [0; 8],
            aux_rx_acc: [0; 2],
            aux_rx: [0; 4],
            aux_tx: [0; 2],
            aux_dac: [0; 2],
            prev_ext_lr: false,
            slave: SlaveDecoder::default(),
            dac: DacPath::new(cfg.oversampling, cfg.seed, cfg.ramp_lsb_per_sample),
            adc: AdcPath::new(cfg.oversampling, cfg.seed),
            dac_words: [0; 6],
            out: VecDeque::new(),
            inp: VecDeque::new(),
            test_adc: None,
            dac_tap: None,
            cfg,
        }
    }

    /// Enables fast SIMD-pipelined FIR filtering and zero-transcendental white noise in
    /// the converter paths (off by default so reference runs stay bit-exact).
    pub const fn set_fast_dsp(&mut self, on: bool) {
        self.dac.set_fast_dsp(on);
        self.adc.set_fast_dsp(on);
    }

    /// Sets the enabled DAC channel bitmask (bits 0..6 for `[1L, 1R, 2L, 2R, 3L, 3R]`,
    /// default `0x3F`). Disabled channels skip interpolation, H3 distortion, and Gaussian
    /// noise and emit `0.0`.
    pub const fn set_dac_mask(&mut self, mask: u8) {
        self.dac.set_channel_mask(mask);
    }

    /// Sets the enabled ADC channel bitmask (bits 0..4 for `[1L, 1R, 2L, 2R]`, default
    /// `0x0F`). Disabled channels skip decimation, clipping, and noise and emit `0`.
    pub const fn set_adc_mask(&mut self, mask: u8) {
        self.adc.set_channel_mask(mask);
    }

    /// Enables 48 kHz passthrough for DAC1 L/R (`ch = 0, 1`, default `false`).
    ///
    /// When enabled, DAC1 L/R bypasses FIR oversampling interpolation, applies the
    /// channel gain/mute/de-emphasis plus 48 kHz H3/noise directly, stores the resulting
    /// differential volts in [`Self::last_dac1_48k`], and emits `0.0` in the oversampled
    /// [`Self::dac_out`] slots `0..2`.
    pub const fn set_dac1_passthrough(&mut self, on: bool) {
        self.dac.set_dac1_passthrough(on);
    }

    /// The last 48 kHz DAC1 `[L, R]` differential volts produced while
    /// [`Self::set_dac1_passthrough`] is enabled (`[0.0; 2]` otherwise).
    #[must_use]
    pub const fn last_dac1_48k(&self) -> [f64; 2] {
        self.dac.last_dac1_48k()
    }

    /// The configuration.
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.cfg
    }

    // ---- control port -------------------------------------------------------------

    /// Control-port pin levels (inputs as last set, `COUT` as driven).
    #[must_use]
    pub const fn control_pins(&self) -> ControlPins {
        self.control
    }

    /// Sets `CLATCH`, `CCLK` and `CDATA` and evaluates the port. Returns the `COUT`
    /// level, or `None` while it is three-stated.
    pub fn set_control(&mut self, clatch: bool, cclk: bool, cdata: bool) -> Option<bool> {
        self.control.clatch = clatch;
        self.control.cclk = cclk;
        self.control.cdata = cdata;
        match self.port.update(&mut self.control) {
            ControlEvent::None => {}
            ControlEvent::ReadHeader(w) => {
                let d = self.spi_read(w.reg);
                self.port.supply(d);
            }
            ControlEvent::Latched(w) => {
                if !w.read {
                    self.write_register(w.reg, w.data);
                }
            }
        }
        self.control.cout_en.then_some(self.control.cout)
    }

    /// Clocks one 16-bit word through the control port pin by pin (CCLK idles high,
    /// CDATA changes on the falling edge) and returns the bits read on `COUT` under
    /// D9–D0 (three-stated bits read as 0).
    pub fn spi_transfer(&mut self, word: u16) -> u16 {
        self.set_control(true, true, false);
        self.set_control(false, true, false);
        let mut got = 0u16;
        for k in (0..16).rev() {
            let d = (word >> k) & 1 != 0;
            self.set_control(false, false, d);
            let cout = self.set_control(false, true, d);
            got = (got << 1) | u16::from(cout.unwrap_or(false));
        }
        self.set_control(true, true, false);
        got & regs::DATA_MASK
    }

    /// The SPI read value of a register (`None` = COUT stays three-stated). Reading a
    /// peak register clears its detector.
    fn spi_read(&mut self, reg: Reg) -> Option<u16> {
        self.note_access(reg);
        if reg.is_peak() {
            Some(self.adc.take_peak(reg.addr() as usize - 8))
        } else if self.cfg.control_readback && reg != Reg::Reserved {
            Some(self.regs.get(reg))
        } else {
            None
        }
    }

    fn note_access(&mut self, reg: Reg) {
        self.adc_touched = !reg.is_dac();
    }

    /// Applies a write as if it came over SPI.
    pub fn write_register(&mut self, reg: Reg, value: u16) {
        let value = value & regs::DATA_MASK;
        let after_adc = self.adc_touched;
        self.note_access(reg);
        if reg.is_peak() || reg == Reg::Reserved {
            return;
        }
        if self.cfg.spi_anomaly && after_adc && matches!(reg, Reg::DacCtrl1 | Reg::DacCtrl2) {
            return;
        }
        let value = if reg == Reg::AdcCtrl3 {
            let old = self.regs.get(reg);
            if (old ^ value) & 0xC0 != 0 {
                (old & !0xC0) | (value & 0xC0)
            } else {
                value
            }
        } else {
            value
        };
        self.regs.set(reg, value);
    }

    /// Replaces the whole register file (for an instance that mirrors another one's
    /// control port).
    pub fn set_registers(&mut self, regs: &Registers) {
        self.regs = *regs;
    }

    /// The model's copy of a register (control registers as written, peak registers
    /// without clearing them).
    #[must_use]
    pub fn register(&self, reg: Reg) -> u16 {
        if reg.is_peak() {
            self.adc.peek_peak(reg.addr() as usize - 8)
        } else {
            self.regs.get(reg)
        }
    }

    /// The register file.
    #[must_use]
    pub const fn registers(&self) -> &Registers {
        &self.regs
    }

    // ---- analog streams ---------------------------------------------------------------

    /// Drains the DAC output: one `[1L, 1R, 2L, 2R, 3L, 3R]` frame of differential
    /// volts per output sample at L·fs, oldest first.
    pub fn dac_out(&mut self) -> std::collections::vec_deque::Drain<'_, [f64; 6]> {
        self.out.drain(..)
    }

    /// Queues analog input samples at L·fs for the ADC. Each ADC frame consumes L of
    /// them; missing samples read as 0 V.
    pub fn adc_in(&mut self, samples: impl IntoIterator<Item = AnalogIn>) {
        self.inp.extend(samples);
    }

    /// Analog input samples queued but not yet converted.
    #[must_use]
    pub fn adc_backlog(&self) -> usize {
        self.inp.len()
    }

    /// Bypasses the analog ADC path: the serial port sends these words
    /// (`[1L, 1R, 2L, 2R]`, 24-bit) until cleared with `None`. For tests and digital
    /// loopback.
    pub const fn force_adc_words(&mut self, words: Option<[i32; 4]>) {
        self.test_adc = words;
    }

    /// The last DAC frame received on the serial port, `[1L, 1R, 2L, 2R, 3L, 3R]`.
    #[must_use]
    pub const fn dac_words(&self) -> [i32; 6] {
        self.dac_words
    }

    /// The last auxiliary DAC words received in TDM slots 3 and 7, `[L, R]`.
    #[must_use]
    pub fn aux_dac_words(&self) -> [i32; 2] {
        self.aux_dac.map(serial::sext24)
    }

    /// The ADC words being sent in the current frame, `[1L, 1R, 2L, 2R]`.
    #[must_use]
    pub fn adc_words(&self) -> [i32; 4] {
        self.adc_words.map(serial::sext24)
    }

    /// Starts or stops recording every DAC frame received (`[1L, 1R, 2L, 2R, 3L, 3R]`,
    /// as passed to the DAC path). Recording survives resets.
    pub fn set_dac_tap(&mut self, on: bool) {
        self.dac_tap = on.then(Vec::new);
    }

    /// Takes the DAC frames recorded since the last call.
    pub fn take_dac_tap(&mut self) -> Vec<[i32; 6]> {
        self.dac_tap
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Current ramped gain of DAC channel `ch` (0–1).
    #[must_use]
    pub const fn dac_gain(&self, ch: usize) -> f64 {
        self.dac.gain(ch)
    }

    /// Sample-level DAC entry: processes one frame of 24-bit words
    /// (`[1L, 1R, 2L, 2R, 3L, 3R]`) as if received on the serial port.
    pub fn dac_frame(&mut self, words: [i32; 6]) {
        self.dac_words = words;
        if let Some(tap) = self.dac_tap.as_mut() {
            tap.push(words);
        }
        let rate = self.dac_rate();
        self.dac
            .process(words, &self.regs, &self.cfg.analog, rate, &mut self.out);
    }

    /// The ADC peak detectors' magnitudes (fractions of full scale) since the last call,
    /// clearing them: for an instance that converts frames on behalf of another one,
    /// which folds them in with [`Self::merge_peaks`].
    pub fn take_peaks(&mut self) -> [f64; 4] {
        self.adc.take_peaks()
    }

    /// Folds peak magnitudes from [`Self::take_peaks`] of another instance into the
    /// detectors (as if this instance had converted those samples).
    pub fn merge_peaks(&mut self, peaks: [f64; 4]) {
        self.adc.merge_peaks(peaks);
    }

    /// Sample-level ADC entry: converts L queued input samples into one frame
    /// `[1L, 1R, 2L, 2R]` (as the serial port does at each frame start).
    pub fn adc_frame(&mut self) -> [i32; 4] {
        let rate = self.adc_rate();
        let l = self.adc.factor();
        let mut it = self.inp.drain(..l.min(self.inp.len()));
        let w = self
            .adc
            .process(&mut it, &self.regs, &self.cfg.analog, rate);
        drop(it);
        self.test_adc.unwrap_or(w)
    }

    fn base_rate(&self) -> f64 {
        self.cfg.mclk_hz / f64::from(self.regs.clock_mode().ratio())
    }

    fn dac_rate(&self) -> f64 {
        self.base_rate() * if self.regs.dac_96k() { 2.0 } else { 1.0 }
    }

    fn adc_rate(&self) -> f64 {
        let (ticks, _) = serial::adc_frame(self.regs.adc_mode(), self.regs.adc_96k());
        self.base_rate() * 512.0 / f64::from(ticks)
    }

    // ---- clocking -----------------------------------------------------------------------

    /// The internal phase (0–511) the next [`Self::step`] processes, when every step is
    /// one tick of a running packed-AUX frame (512 ticks, 256 bit clocks): the step at
    /// an even phase raises `ABCLK`, at an odd phase lowers it; `ALRCLK` rises at phase
    /// 510 and falls at phase 0. `None` in any other state.
    #[must_use]
    pub fn packed_aux_phase(&self) -> Option<u32> {
        let running = self.pins.pd_rst && !self.in_reset && self.init_edges == 0;
        (running
            && self.regs.adc_mode() == SerialMode::PackedAux
            && self.regs.clock_mode().edges_per_tick() == 1
            && serial::adc_frame(SerialMode::PackedAux, self.regs.adc_96k()) == (512, 256))
            .then_some(self.phase % 512)
    }

    /// How many upcoming [`Self::step`] calls are guaranteed to leave the serial-port
    /// pins as they are (`PD/RST` held at its current level): `None` while the part is
    /// held in reset, `Some(0)` when the next step may already change them.
    #[must_use]
    pub const fn quiet_steps(&self) -> Option<u64> {
        match (self.pins.pd_rst, self.in_reset) {
            (false, true) => None,
            (false, false) => Some(0),
            (true, true) => Some(2 * self.cfg.init_mclks as u64),
            (true, false) => Some(self.init_edges),
        }
    }

    /// Applies `n` [`Self::step`] calls that are known to leave the serial-port pins as
    /// they are (`n` at most [`Self::quiet_steps`], `PD/RST` unchanged): only the reset
    /// and initialisation state moves.
    pub fn skip_steps(&mut self, n: u64) {
        if n == 0 {
            return;
        }
        match (self.pins.pd_rst, self.in_reset) {
            (false, true) => {}
            (false, false) => {
                self.hard_reset();
            }
            (true, true) => {
                self.in_reset = false;
                self.init_edges = 2 * u64::from(self.cfg.init_mclks) - n;
            }
            (true, false) => self.init_edges -= n,
        }
    }

    /// Frame-level operation: whether the next [`Self::step`] starts a packed-AUX frame
    /// (phase 0 of a running frame, see [`Self::packed_aux_phase`]).
    #[must_use]
    pub fn at_frame_start(&self) -> bool {
        self.packed_aux_phase() == Some(0) && self.div == 0
    }

    /// Frame-level operation: the TDM words the codec sends on ASDATA1 in a frame whose
    /// ADC words are `adc` (`[1L, 1R, 2L, 2R]`, 24-bit), truncated to the ADC word
    /// width; the auxiliary slots carry the auxiliary ADC words received so far.
    #[must_use]
    pub fn tdm_out_words(&self, adc: [i32; 4]) -> [u32; 8] {
        let w = self.regs.adc_width().bits();
        let mask = (0x00FF_FFFF_u32 << (24 - w.min(24))) & 0x00FF_FFFF;
        let adc = adc.map(|x| x.cast_unsigned() & 0x00FF_FFFF);
        std::array::from_fn(|s| serial::aux_adc_slot(s as u32, &adc, &self.aux_adc) & mask)
    }

    /// Frame-level operation: the 24-bit word received in a TDM slot whose 32 bits
    /// (MSB first, as sent on DSDATA1) are `bits`, at the DAC word width.
    #[must_use]
    pub fn tdm_in_word(&self, bits: u32) -> u32 {
        let w = self.regs.dac_width().bits();
        ((bits >> (32 - w)) << (24 - w)) & 0x00FF_FFFF
    }

    /// Frame-level operation: the TDM slot words received in the last complete frame
    /// (passed to the DAC path at the next frame start).
    #[must_use]
    pub const fn tdm_words(&self) -> [u32; 8] {
        self.tdm_words
    }

    /// Frame-level operation: one whole packed-AUX frame from phase 0, given the TDM
    /// slot words received in the previous frame (as [`Self::tdm_in_word`]) and the
    /// ADC words to send in this one. Updates the serial-port state as the 512 steps of
    /// the frame would (the converters are not run: see [`Self::dac_frame`] and
    /// [`Self::adc_frame`]), and returns the DAC frame `[1L, 1R, 2L, 2R, 3L, 3R]` the
    /// frame start passes to the DAC path.
    pub fn skip_frame(&mut self, prev_tdm: [u32; 8], adc: [i32; 4]) -> [i32; 6] {
        let t = prev_tdm;
        self.aux_dac = [t[3], t[7]];
        self.aux_adc = self.aux_rx;
        self.adc_words = adc.map(|x| x.cast_unsigned() & 0x00FF_FFFF);
        self.tdm_words = t;
        // The pins as after the frame's last step (phase 511: ABCLK low, frame sync
        // high, last data bit).
        self.pins.abclk = false;
        self.pins.alrclk = true;
        let words = [t[0], t[4], t[1], t[5], t[2], t[6]].map(serial::sext24);
        self.dac_words = words;
        words
    }

    /// Takes over the converter state (DAC path and output queue from `dac`, ADC path
    /// and input queue from `adc`) from instances that ran the converters while this
    /// one only followed the serial and control ports.
    pub fn adopt_converters(&mut self, dac: &Self, adc: &Self) {
        self.dac = dac.dac.clone();
        self.out.clone_from(&dac.out);
        self.dac_tap.clone_from(&dac.dac_tap);
        // The peak detectors stay this instance's own (fed by `merge_peaks`), plus
        // anything `adc` saw that was not handed over yet.
        let peaks = self.adc.take_peaks();
        self.adc = adc.adc.clone();
        self.adc.merge_peaks(peaks);
        self.inp.clone_from(&adc.inp);
    }

    /// Advances `n` MCLK periods (2·n edges).
    pub fn tick_mclk(&mut self, n: u64) {
        for _ in 0..2 * n {
            self.step();
        }
    }

    /// Advances one MCLK half period. Edges alternate rising/falling, starting with a
    /// rising edge after [`Self::new`].
    pub fn step(&mut self) {
        if !self.pins.pd_rst {
            if !self.in_reset {
                self.hard_reset();
            }
            return;
        }
        if self.in_reset {
            self.in_reset = false;
            self.init_edges = 2 * u64::from(self.cfg.init_mclks);
        }
        if self.init_edges > 0 {
            self.init_edges -= 1;
            return;
        }
        let mode = self.regs.adc_mode();
        if mode == SerialMode::PackedAux {
            // Slave AUX: re-phase on the falling edge of the external AUXLRCLK.
            let lr = self.pins.dlrclk;
            if !self.regs.aux_master() && self.prev_ext_lr && !lr {
                self.phase = AUX_LR_PHASE;
                self.div = 0;
            }
            self.prev_ext_lr = lr;
        } else if let Some(words) = self.slave.clock(
            self.regs.effective_dac_mode(),
            self.regs.dac_width(),
            self.pins.dbclk,
            self.pins.dlrclk,
            self.pins.dsdata,
        ) {
            self.dac_frame(words);
        }
        let k = self.regs.clock_mode().edges_per_tick();
        if self.div >= k {
            self.div = 0;
        }
        let tick = self.div == 0;
        self.div += 1;
        if self.div == k {
            self.div = 0;
        }
        if tick {
            self.internal_tick(mode);
        }
    }

    fn hard_reset(&mut self) {
        let keep_out = std::mem::take(&mut self.out);
        let keep_in = std::mem::take(&mut self.inp);
        let test = self.test_adc;
        let tap = self.dac_tap.take();
        let control = self.control;
        let fast = self.dac.fast_dsp();
        let dac_mask = self.dac.channel_mask();
        let adc_mask = self.adc.channel_mask();
        let dac1_pass = self.dac.dac1_passthrough();
        *self = Self::new(self.cfg);
        self.set_fast_dsp(fast);
        self.set_dac_mask(dac_mask);
        self.set_adc_mask(adc_mask);
        self.set_dac1_passthrough(dac1_pass);
        self.out = keep_out;
        self.inp = keep_in;
        self.test_adc = test;
        self.dac_tap = tap;
        self.control = ControlPins {
            cout_en: false,
            ..control
        };
        self.pins.pd_rst = false;
        self.in_reset = true;
    }

    fn internal_tick(&mut self, mode: SerialMode) {
        let (ticks, bits) = serial::adc_frame(mode, self.regs.adc_96k());
        if self.phase >= ticks {
            self.phase = 0;
        }
        let p = self.phase;
        if p == 0 {
            self.frame_start(mode);
        }
        let t = ticks / bits;
        let (b, sub) = (p / t, p % t);
        let w = self.regs.adc_width();
        if mode == SerialMode::PackedAux {
            if sub == 0 {
                let slot = b / 32;
                let word = serial::aux_adc_slot(slot, &self.adc_words, &self.aux_adc);
                self.pins.abclk = true;
                self.pins.alrclk = b == bits - 1;
                self.pins.asdata[0] = serial::word_bit(word, b % 32, w.bits());
            } else {
                self.pins.abclk = false;
                self.tdm_sample(b);
            }
            self.aux_tick(p);
        } else {
            self.pins.aux_clk_drive = false;
            if sub == 0 {
                let (lr, d1, d2) = serial::adc_std_bit(mode, b, &self.adc_words, w);
                self.pins.abclk = false;
                self.pins.alrclk = lr;
                self.pins.asdata = [d1, d2];
            } else if sub == t / 2 {
                self.pins.abclk = true;
            }
        }
        self.phase = (p + 1) % ticks;
    }

    fn frame_start(&mut self, mode: SerialMode) {
        if mode == SerialMode::PackedAux {
            let t = self.tdm_words;
            self.aux_dac = [t[3], t[7]];
            let words = [t[0], t[4], t[1], t[5], t[2], t[6]].map(serial::sext24);
            self.dac_frame(words);
            self.aux_adc = self.aux_rx;
        }
        let w = self.adc_frame();
        self.adc_words = w.map(|x| x.cast_unsigned() & 0x00FF_FFFF);
    }

    /// Falling TDM BCLK: sample DSDATA1 for bit `b`.
    fn tdm_sample(&mut self, b: u32) {
        let w = self.regs.dac_width().bits();
        let (slot, k) = ((b / 32) as usize, b % 32);
        if k == 0 {
            self.tdm_acc[slot] = 0;
        }
        if k < w {
            self.tdm_acc[slot] = (self.tdm_acc[slot] << 1) | u32::from(self.pins.dsdata[0]);
            if k + 1 == w {
                self.tdm_words[slot] = (self.tdm_acc[slot] << (24 - w)) & 0x00FF_FFFF;
            }
        }
    }

    /// The auxiliary I²S interface (AUX mode): AUXBCLK = 64·fs, AUXLRCLK low = left,
    /// DAUXDATA on ASDATA2 driven on falling AUXBCLK, AAUXDATA1/2 sampled on rising.
    fn aux_tick(&mut self, p: u32) {
        let a = (p + 512 - AUX_LR_PHASE) % 512;
        let (ab, sub) = (a / 8, a % 8);
        let master = self.regs.aux_master();
        self.pins.aux_clk_drive = master;
        let (right, k) = (ab >= 32, ab % 32);
        if sub == 0 {
            if a == 0 {
                self.aux_tx = self.aux_dac;
            }
            self.pins.auxbclk = false;
            self.pins.auxlrclk = right;
            let word = self.aux_tx[usize::from(right)];
            self.pins.asdata[1] = k
                .checked_sub(1)
                .is_some_and(|i| serial::word_bit(word, i, 24));
        } else if sub == 4 {
            self.pins.auxbclk = true;
            if (1..=24).contains(&k) {
                if k == 1 {
                    self.aux_rx_acc = [0; 2];
                }
                let d = [self.pins.dsdata[1], self.pins.dsdata[2]];
                for (acc, b) in self.aux_rx_acc.iter_mut().zip(d) {
                    *acc = (*acc << 1) | u32::from(b);
                }
                if k == 24 {
                    // aux ADC words [A1L, A1R, A2L, A2R]
                    let ch = usize::from(right);
                    self.aux_rx[ch] = self.aux_rx_acc[0] & 0x00FF_FFFF;
                    self.aux_rx[2 + ch] = self.aux_rx_acc[1] & 0x00FF_FFFF;
                }
            }
        }
    }
}
