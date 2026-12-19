//! The whole digital board: PIC, DSP, codec and glue on one timebase.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use pic18::{ConfigWords, FirmwareImage, Pic18, Timing};

use crate::analog::{AnalogSource, AudioFrame};
use crate::codec_side::CodecSide;
use crate::cv::{CvBank, CvEvent, CvLoad, Side};
use crate::dsp_side::{DspRunner, DspSide, LogicEvent, TimerEdge};
use crate::flash::Flash;
use crate::midi::MidiByte;
use crate::panel::{Button, Panel};
use crate::params::BoardParams;
use crate::pic_side::{PicSide, SpiRecord};
use crate::time::Time;
use crate::tzfm::TzTap;
use crate::voices::VoicesGuard;
use crate::voices::{CHANNEL_PINS, VoiceLink, VoiceLinkParams};

/// Private firmware file names (loaded through [`bluebox_os::locate`]).
pub mod files {
    /// PIC main firmware.
    pub const PIC_HEX: &str = "main.hex";
    /// DSP operating system.
    pub const DSP_SYX: &str = "dsp.syx";
    /// The older DSP operating system.
    pub const DSP_SYX_34: &str = "dsp-3.4.syx";
    /// Factory programs.
    pub const PROGRAMS_SYX: &str = "programs.syx";
}

/// Errors building a board.
#[derive(Debug)]
pub enum BoardError {
    /// The PIC HEX file did not parse.
    Hex(pic18::HexError),
    /// The DSP OS file did not parse.
    Syx(bluebox_os::SyxError),
    /// Reading or writing non-volatile state failed.
    Io(io::Error),
}

impl std::fmt::Display for BoardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hex(e) => write!(f, "PIC HEX: {e:?}"),
            Self::Syx(e) => write!(f, "DSP SysEx: {e:?}"),
            Self::Io(e) => write!(f, "non-volatile state: {e}"),
        }
    }
}

impl std::error::Error for BoardError {}

impl From<io::Error> for BoardError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// The instrument's digital board.
pub struct Machine {
    pic: Pic18<PicSide>,
    p: BoardParams,
    now: Time,
    nvram: Option<PathBuf>,
    pic_hist: HashMap<u32, u64>,
}

impl std::fmt::Debug for Machine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Machine")
            .field("now", &self.now)
            .field("pic_pc", &self.pic.pc())
            .field("board", self.pic.board())
            .finish_non_exhaustive()
    }
}

const FLASH_FILE: &str = "dsp_flash.bin";
const EEPROM_FILE: &str = "pic_eeprom.bin";

impl Machine {
    /// A board at power-on with the given PIC firmware and DSP boot image (written to
    /// the flash from address 0).
    #[must_use]
    pub fn new(pic_fw: &FirmwareImage, dsp_image: &[u8], p: BoardParams) -> Self {
        let flash = Flash::with_image(dsp_image, p.flash);
        Self::with_flash(pic_fw, flash, None, p)
    }

    /// Like [`Self::new`], keeping the DSP flash and the PIC EEPROM in `dir` (loaded if
    /// present; written by [`Self::save_nvram`]).
    ///
    /// # Errors
    /// I/O errors reading the saved state.
    pub fn with_nvram(
        pic_fw: &FirmwareImage,
        dsp_image: &[u8],
        dir: &Path,
        p: BoardParams,
    ) -> io::Result<Self> {
        let flash = Flash::load_or(&dir.join(FLASH_FILE), dsp_image, p.flash)?;
        let mut board = Self::with_flash(pic_fw, flash, Some(dir.to_path_buf()), p);
        match std::fs::read(dir.join(EEPROM_FILE)) {
            Ok(e) if e.len() == board.pic.eeprom().len() => {
                board.pic.eeprom_mut().copy_from_slice(&e);
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        Ok(board)
    }

    /// Builds the board from the private firmware files, or `None` if they are absent.
    ///
    /// # Errors
    /// The files exist but do not parse.
    pub fn from_private(p: BoardParams) -> Result<Option<Self>, BoardError> {
        let read = bluebox_os::locate::read_private;
        let (Some(hex), Some(syx)) = (read(files::PIC_HEX), read(files::DSP_SYX)) else {
            return Ok(None);
        };
        let fw =
            FirmwareImage::from_hex(&String::from_utf8_lossy(&hex)).map_err(BoardError::Hex)?;
        let os = bluebox_os::DspOs::parse(&syx).map_err(BoardError::Syx)?;
        Ok(Some(Self::new(&fw, &os.image, p)))
    }

    fn with_flash(
        pic_fw: &FirmwareImage,
        mut flash: Flash,
        nvram: Option<PathBuf>,
        p: BoardParams,
    ) -> Self {
        flash.set_log_limit(p.log_limit);
        let mclk_start = p.power.rails + p.power.mclk_start;
        let codec = CodecSide::new(
            p.codec,
            mclk_start,
            p.crystals.codec_ppm,
            p.gates.codec_cout,
            p.gates.comparator,
        );
        let mut codec = codec;
        codec.codec.set_fast_dsp(p.dsp.lean_jit);
        if p.engine == crate::params::Engine::Fast {
            codec.codec.set_dac_mask(0x0F);
        }
        codec.set_fast(p.engine == crate::params::Engine::Fast);
        codec.set_inline_pipeline(p.inline_pipeline);
        codec.set_dac1_passthrough(p.dac1_passthrough);
        let tz = p.extensions.tzfm.then(TzTap::new);
        if let Some(tap) = &tz {
            // HCLK = CLKIN × 8 (the firmware's PLL setting: 160 MHz core, HCLK half).
            #[allow(clippy::cast_precision_loss)]
            tap.set_hclk_hz(
                8.0 * crate::dsp_side::CLKIN_HZ as f64 * (1.0 + p.crystals.dsp_ppm * 1e-6),
            );
            tap.set_math_osc(p.extensions.math_osc);
        }
        codec.tz_tap.clone_from(&tz);
        let analog_mod = crate::analog_mod::AnalogModTap::new();
        codec.analog_mod = Some(std::sync::Arc::clone(&analog_mod));
        let side = DspSide::new(flash, codec);
        let mut dsp = DspRunner::new(side, &p);
        let math = p.extensions.math_osc.then(|| {
            std::sync::Arc::new(std::sync::Mutex::new(crate::mathosc::MathOsc::new(
                tz.clone(),
            )))
        });
        dsp.chip.io.board.codec.math_osc.clone_from(&math);
        {
            let tz = tz.clone();
            let hq_fx = dsp.hq_fx.clone();
            let analog_mod = std::sync::Arc::clone(&analog_mod);
            // The native kernels skip the routines they replace with `HookAction::Jump`,
            // which only the fast engine honours: never install them on the exact engine.
            let kernels = p.engine == crate::params::Engine::Fast;
            let setup = move |core: &mut adsp219x::core::Core| {
                if let Some(tap) = &tz {
                    // With the math oscillators on they report osc 3/4 to the tap.
                    crate::tzfm::install(core, tap, math.is_none());
                }
                crate::analog_mod::install(core, &analog_mod, tz.as_ref());
                if let Some(m) = &math {
                    crate::mathosc::install(core, m);
                }
                if kernels {
                    crate::dsp_kernels::install(core, math.as_ref(), tz.as_ref(), hq_fx.as_ref());
                }
            };
            setup(&mut dsp.chip.core);
            dsp.core_setup = Some(Box::new(setup));
        }
        let board = PicSide::new(dsp, p.power.pic_start(), &p);
        // ASSUMPTION: the configuration words are not in the HEX file; HS-PLL, WDT off.
        let mut pic =
            Pic18::with_timing(board, ConfigWords::default(), Timing::typical(40_000_000));
        let mut fw = pic_fw.clone();
        if tz.is_some() {
            // The emulator's own copy of the PIC image takes destinations up to 74.
            crate::tzfm::patch_pic_limits(&mut fw.flash);
        }
        // Accept analog oscillators (25 = osc 1, 26 = osc 2) as mod-slot sources.
        crate::analog_mod::patch_pic_limits(&mut fw.flash);
        pic.load_image(&fw);
        let mut board = Self {
            pic,
            p,
            now: Time::ZERO,
            nvram,
            pic_hist: HashMap::new(),
        };
        board.pic.board_mut().cv.set_log_limit(board.p.log_limit);
        board
    }

    /// Board time.
    #[must_use]
    pub const fn now(&self) -> Time {
        self.now
    }

    /// Parameters.
    #[must_use]
    pub const fn params(&self) -> &BoardParams {
        &self.p
    }

    /// Runs until board time `t`.
    pub fn run_until(&mut self, t: Time) {
        while self.now < t {
            let q = (self.now + self.p.quantum).min(t);
            let f = self.pic.board().fosc_at_or_after(q);
            self.pic.run_until(f);
            self.pic.board_mut().sync(q);
            self.now = q;
            if self.pic.now() > 0 {
                *self.pic_hist.entry(self.pic.pc()).or_insert(0) += 1;
            }
        }
    }

    /// Runs for `d`.
    pub fn run_for(&mut self, d: Time) {
        self.run_until(self.now + d);
    }

    /// The PIC.
    #[must_use]
    pub const fn pic(&self) -> &Pic18<PicSide> {
        &self.pic
    }

    /// The PIC, mutably.
    pub const fn pic_mut(&mut self) -> &mut Pic18<PicSide> {
        &mut self.pic
    }

    /// The PIC's board.
    #[must_use]
    pub const fn board(&self) -> &PicSide {
        self.pic.board()
    }

    fn board_mut(&mut self) -> &mut PicSide {
        self.pic.board_mut()
    }

    /// The DSP and its board.
    #[must_use]
    pub const fn dsp(&self) -> &DspRunner {
        &self.pic.board().dsp
    }

    /// The DSP and its board, mutably.
    pub fn dsp_mut(&mut self) -> &mut DspRunner {
        &mut self.board_mut().dsp
    }

    /// The DSP's boot flash.
    #[must_use]
    pub const fn flash(&self) -> &Flash {
        &self.dsp().side().flash
    }

    /// The codec and its connections.
    #[must_use]
    pub const fn codec(&self) -> &CodecSide {
        &self.dsp().side().codec
    }

    // ---- inputs ------------------------------------------------------------------

    /// Presses or releases a button at the current time.
    pub fn button(&mut self, b: Button, pressed: bool) {
        let t = self.now;
        self.button_at(t, b, pressed);
    }

    /// Presses or releases a button at `t` (not before now).
    pub fn button_at(&mut self, t: Time, b: Button, pressed: bool) {
        let t = t.max(self.now);
        self.board_mut().inputs.button(t, b, pressed);
        self.pic.refresh_board();
    }

    /// Turns encoder `n` (0–7) by `detents` from now, one quadrature step every `step`.
    pub fn turn(&mut self, n: usize, detents: i32, step: Time) {
        let t = self.now;
        self.board_mut().inputs.turn(t, n, detents, step);
        self.pic.refresh_board();
    }

    /// Sends MIDI bytes into the MIDI in jack from now (queued after earlier data).
    /// Returns when the last stop bit ends.
    pub fn midi_send(&mut self, bytes: &[u8]) -> Time {
        let t = self.now;
        let end = self.board_mut().midi_in.send(t, bytes);
        self.pic.refresh_board();
        end
    }

    /// Bytes decoded at the MIDI out jack.
    #[must_use]
    pub fn midi_out(&self) -> &[MidiByte] {
        &self.board().midi_out.bytes
    }

    /// Replaces the analog source (voice return and external inputs).
    pub fn set_analog_source(&mut self, s: Box<dyn AnalogSource + Send>) {
        self.dsp_mut().side_mut().codec.set_source(s);
    }

    /// Connects the component-level analog voice board ([`crate::voices`]) from now on:
    /// the voices take the CVs, timer and flag pins, the pole switch and codec DAC2,
    /// and drive codec ADC1 and the comparator into TMR2 (the analog source then only
    /// supplies the external inputs). The hold capacitors are loaded with the voice
    /// chips' pin currents.
    pub fn connect_voices(&mut self, p: VoiceLinkParams) {
        let t = self.now;
        let hold_cap = self.cv().params().hold_cap;
        let board = self.pic.board_mut();
        board.cv.set_tap(true);
        let cv = &board.cv;
        let codec = &mut board.dsp.side_mut().codec;
        codec.attach_voices(
            p,
            |side, ch| (cv.segment(side, ch), cv.connected(side, ch)),
            hold_cap,
        );
        let timers = board.dsp.timer_pins();
        let range = board.dsp.range_pins();
        let four_pole = board.four_pole();
        let Some(link) = board.dsp.side_mut().codec.voices.as_deref_mut() else {
            return;
        };
        for (k, (&tmr, &rng)) in (0u8..).zip(timers.iter().zip(&range)) {
            if tmr {
                link.timer_edge(k, t, true);
            }
            if rng {
                link.range_edge(usize::from(k), t, true);
            }
        }
        link.four_pole_edge(t, four_pole);
        let xgate = p
            .analog
            .vca_gate
            .resets_phase()
            .then(|| crate::xgate::XGateTap::new(link.vca_closed_below()));
        let loads: Vec<_> = (0..2)
            .flat_map(|side| (0..8u8).map(move |ch| (side, ch)))
            .map(|(side, ch)| (side, ch, link.load(side, ch)))
            .collect();
        for (side, ch, load) in loads {
            self.set_cv_load(side, ch, load);
        }
        self.set_xgate(xgate);
    }

    /// Switches the analog filter topology / multimode response of both voices live
    /// without restarting the emulator. Does nothing without the voice board.
    pub fn set_filter_type(&mut self, ty: bluebox_analog::filter::FilterType) {
        if let Some(mut v) = self.voices_mut() {
            v.set_filter_type(ty);
        }
    }

    /// Switches how finely the analog oscillators and their modulation are stepped
    /// ([`bluebox_analog::voice::OscQuality`]) live, without restarting the emulator.
    /// Does nothing without the voice board.
    pub fn set_osc_quality(&mut self, quality: bluebox_analog::voice::OscQuality) {
        if let Some(mut v) = self.voices_mut() {
            v.set_osc_quality(quality);
        }
    }

    /// Toggles thru-zero frequency reversal synchronously on both the DSP `TzTap` and the
    /// analog voice board without restarting the emulator.
    pub fn set_thru_zero(&mut self, on: bool) {
        if let Some(tap) = &self.pic.board().dsp.side().codec.tz_tap {
            tap.set_thru_zero(on);
        }
        if let Some(mut v) = self.voices_mut() {
            v.set_thru_zero(on);
        }
    }

    /// Switches the VCA gate of the connected voices (a global setting; off by default,
    /// see [`bluebox_analog::vca_gate`]); `VcaGate::XGate` is the x-gate VCA. Does
    /// nothing without the voice board.
    pub fn set_vca_gate(&mut self, mode: bluebox_analog::vca_gate::VcaGate) {
        let Some(mut v) = self.voices_mut() else {
            return;
        };
        v.set_vca_gate(mode);
        let tap = mode
            .resets_phase()
            .then(|| crate::xgate::XGateTap::new(v.vca_closed_below()));
        drop(v);
        let keep = tap.is_some() && self.pic.board_mut().dsp.side_mut().codec.xgate.is_some();
        if !keep {
            self.set_xgate(tap);
        }
    }

    /// Hands the x-gate VCA's onset tap to the digital oscillators (or its own hook)
    /// and the codec side; `None` removes it.
    fn set_xgate(&mut self, tap: Option<std::sync::Arc<crate::xgate::XGateTap>>) {
        let dsp = &mut self.pic.board_mut().dsp;
        let codec = &mut dsp.side_mut().codec;
        codec.xgate.clone_from(&tap);
        if let Some(m) = &codec.math_osc {
            m.lock().expect("math osc").xgate.clone_from(&tap);
        } else if let Some(tap) = tap {
            crate::xgate::install(&mut dsp.chip.core, &tap);
            let old = dsp.core_setup.take();
            dsp.core_setup = Some(Box::new(move |core: &mut adsp219x::core::Core| {
                if let Some(f) = &old {
                    f(core);
                }
                crate::xgate::install(core, &tap);
            }));
        }
    }

    /// Disconnects the analog voice board (back to the analog source for every input)
    /// and returns it. The hold capacitors keep their loads.
    pub fn disconnect_voices(&mut self) -> Option<Box<VoiceLink>> {
        let board = self.pic.board_mut();
        board.cv.set_tap(false);
        let link = board.dsp.side_mut().codec.take_voices();
        self.set_xgate(None);
        link
    }

    /// The analog voice board, if connected, with every sample up to now computed (in
    /// the fast engine it runs on a worker thread and is locked while the guard lives).
    pub fn voices(&mut self) -> Option<VoicesGuard<'_>> {
        self.voices_mut()
    }

    /// The analog voice board, mutably (see [`Self::voices`]).
    pub fn voices_mut(&mut self) -> Option<VoicesGuard<'_>> {
        self.dsp_mut().side_mut().codec.voices_mut()
    }

    /// The voice-chip pin each S/H channel feeds (the same on both sides).
    #[must_use]
    pub const fn cv_pin(ch: u8) -> bluebox_analog::cv::CvPin {
        CHANNEL_PINS[ch as usize & 7].0
    }

    // ---- outputs -----------------------------------------------------------------

    /// The CV path.
    #[must_use]
    pub const fn cv(&self) -> &CvBank {
        &self.board().cv
    }

    /// Hold-capacitor voltage of `(side, ch)` at `t` (at or after its last event).
    #[must_use]
    pub fn cv_voltage(&self, side: Side, ch: u8, t: Time) -> f64 {
        self.cv().voltage_at(side, ch, t)
    }

    /// Sets the load on a CV channel from now.
    pub fn set_cv_load(&mut self, side: Side, ch: u8, load: CvLoad) {
        let t = self.now;
        self.board_mut().cv.set_load(t, side, ch, load);
    }

    /// Takes the CV segment changes since the last call.
    pub fn take_cv_events(&mut self) -> Vec<CvEvent> {
        self.board_mut().cv.take_events()
    }

    /// Takes the codec's output samples since the last call.
    pub fn take_audio(&mut self) -> Vec<AudioFrame> {
        self.dsp_mut().side_mut().codec.take_audio()
    }

    /// Takes the codec's output samples since the last call into `dst` (replacing its
    /// contents), reusing its allocation.
    pub fn take_audio_into(&mut self, dst: &mut Vec<AudioFrame>) {
        self.dsp_mut().side_mut().codec.take_audio_into(dst);
    }

    /// Takes the codec's output samples that have already completed without flushing
    /// partial DAC batches or waiting for the DAC worker.
    pub fn poll_audio(&mut self) -> Vec<AudioFrame> {
        self.dsp_mut().side_mut().codec.poll_audio()
    }

    /// Takes the codec's output samples that have already completed into `dst`
    /// (replacing its contents) without flushing partial DAC batches or waiting for the
    /// DAC worker, reusing its allocation.
    pub fn poll_audio_into(&mut self, dst: &mut Vec<AudioFrame>) {
        self.dsp_mut().side_mut().codec.poll_audio_into(dst);
    }

    /// Oscillator-reset pulse edges (DSP timer pins).
    #[must_use]
    pub fn timer_edges(&self) -> &[TimerEdge] {
        &self.dsp().timer_edges
    }

    /// Logic events from both sides, in time order.
    #[must_use]
    pub fn logic_events(&self) -> Vec<LogicEvent> {
        let mut v: Vec<LogicEvent> = self
            .dsp()
            .logic
            .iter()
            .chain(&self.board().logic)
            .copied()
            .collect();
        v.sort_by_key(|e| e.t);
        v
    }

    /// The panel lights now.
    #[must_use]
    pub fn panel(&self) -> Panel {
        self.board().panel()
    }

    /// Every SPI byte the PIC exchanged.
    #[must_use]
    pub fn spi_log(&self) -> &[SpiRecord] {
        &self.board().spi_log
    }

    /// PIC PC samples (one per scheduler quantum).
    #[must_use]
    pub const fn pic_pc_histogram(&self) -> &HashMap<u32, u64> {
        &self.pic_hist
    }

    /// DSP PC samples.
    #[must_use]
    pub const fn dsp_pc_histogram(&self) -> &HashMap<u32, u64> {
        &self.dsp().pc_hist
    }

    /// Writes the DSP flash and the PIC EEPROM to the directory given to
    /// [`Self::with_nvram`]; does nothing without one.
    ///
    /// # Errors
    /// I/O errors.
    pub fn save_nvram(&mut self) -> io::Result<()> {
        let Some(dir) = self.nvram.clone() else {
            return Ok(());
        };
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(EEPROM_FILE), self.pic.eeprom())?;
        self.dsp_mut().side_mut().flash.save(&dir.join(FLASH_FILE))
    }
}
