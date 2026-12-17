//! Board parameters: crystal tolerances, logic delays, power-up timing, flash timing,
//! the CV path and the analog interfaces. [`BoardParams::default`] is the nominal board.

use crate::cv::CvParams;
use crate::flash::FlashParams;
use crate::time::Time;

/// Crystal and oscillator offsets in parts per million (positive = fast).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Crystals {
    /// PIC 10 MHz crystal (Fosc = 4 × through the HS-PLL).
    pub pic_ppm: f64,
    /// DSP 10 MHz CLKIN crystal.
    pub dsp_ppm: f64,
    /// Codec 12.288 MHz MCLK oscillator.
    pub codec_ppm: f64,
}

/// Propagation delays of the glue logic.
///
/// Defaults are the typical values of the TI data sheets for each family at its supply
/// on this board (25 °C): 74LVC04 at 3.3 V, 74AHCT08/74AHC138/74AHC244/74AHC273/74ACT05
/// at 5 V, the 6N137-class MIDI opto, the LMV331 comparator at 100 mV overdrive, and the
/// ADSP-2191 SPI slave output (data sheet maximum, the only figure given).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateDelays {
    /// 74LVC04 inverter (5 V → 3.3 V shifter on SCK, MOSI, selects and reset): 2.5 ns.
    pub lvc04: Time,
    /// 74AHCT08 buffer (3.3 V → 5 V on MISO and the DSP flag outputs): 5.0 ns.
    pub ahct08: Time,
    /// 74AHC138 decoder, address or enable to output: 5.7 ns.
    pub ahc138: Time,
    /// 74AHC244 output enable: 4.7 ns.
    pub ahc244_oe: Time,
    /// 74AHC273 clock to Q: 5.8 ns.
    pub ahc273: Time,
    /// One 74ACT05 open-collector stage (MIDI out uses two): 4 ns.
    pub act05: Time,
    /// MIDI input optocoupler: 45 ns (both edges).
    pub opto: Time,
    /// ADSP-2191 SPI slave: SCK edge to MISO valid (data sheet max 10 ns).
    pub dsp_spi_out: Time,
    // ASSUMPTION: the AD1836 data sheet gives no COUT delay; 10 ns.
    /// AD1836 COUT after the falling CCLK edge.
    pub codec_cout: Time,
    /// LMV331 comparator: 300 ns.
    pub comparator: Time,
}

impl Default for GateDelays {
    fn default() -> Self {
        Self {
            lvc04: Time::from_ns(2.5),
            ahct08: Time::from_ns(5.0),
            ahc138: Time::from_ns(5.7),
            ahc244_oe: Time::from_ns(4.7),
            ahc273: Time::from_ns(5.8),
            act05: Time::from_ns(4.0),
            opto: Time::from_ns(45.0),
            dsp_spi_out: Time::from_ns(10.0),
            codec_cout: Time::from_ns(10.0),
            comparator: Time::from_ns(300.0),
        }
    }
}

/// Power-up sequencing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PowerParams {
    // ASSUMPTION: rail rise times are not documented; the switcher and LDOs reach
    // regulation 1 ms after the 15 V input is applied.
    /// Time from power-on until +5VD / +3.3VD / +2.5VD are in regulation.
    pub rails: Time,
    // ASSUMPTION: the PIC configuration words are not in the HEX file. The power-up timer
    // is taken as disabled (the CCS default), so the PIC starts after the oscillator
    // start-up timer (1024 crystal periods) and the PLL lock time (2 ms max).
    /// PIC power-up timer (PWRT, 72 ms typ) if enabled.
    pub pic_pwrt: Option<Time>,
    /// PIC oscillator start-up (1024 × 100 ns).
    pub pic_ost: Time,
    /// PIC HS-PLL lock time.
    pub pic_pll_lock: Time,
    // ASSUMPTION: a canned oscillator starts within 1 ms of its supply (not specified).
    /// Codec MCLK oscillator start-up after the 3.3 V rail.
    pub mclk_start: Time,
}

impl Default for PowerParams {
    fn default() -> Self {
        Self {
            rails: Time::from_ms(1.0),
            pic_pwrt: None,
            pic_ost: Time::from_us(102.4),
            pic_pll_lock: Time::from_ms(2.0),
            mclk_start: Time::from_ms(1.0),
        }
    }
}

impl PowerParams {
    /// When the PIC leaves reset and executes its first instruction.
    #[must_use]
    pub fn pic_start(&self) -> Time {
        self.rails + self.pic_pwrt.unwrap_or(Time::ZERO) + self.pic_ost + self.pic_pll_lock
    }
}

/// DSP reset and boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DspParams {
    /// Account for the boot ROM's flash reads and the PLL lock time before the loaded
    /// program starts (the boot kernel itself runs functionally, in zero time).
    pub model_boot_time: bool,
    // ASSUMPTION(HWR p14-31 "approximately 500 clock cycles"): LOCKCNT reset 512 CLKIN.
    /// PLL lock time in CLKIN cycles after reset.
    pub pll_lock_clkin: u32,
    /// Core cycles between PC histogram samples (at least: the fast engine samples where
    /// its runs return to the board).
    pub pc_sample_cycles: u32,
    /// Fast engine: translate the DSP program to native code (results are identical
    /// with and without; off is for diagnostics and as the translator's oracle).
    pub jit: bool,
    /// Real-time lean JIT codegen (skips pipeline interlocks, I-cache fetch-conflict
    /// stalls, straight-line cycle-limit checks, and DM16 stale tracking).
    pub lean_jit: bool,
}

impl Default for DspParams {
    fn default() -> Self {
        Self {
            model_boot_time: true,
            pll_lock_clkin: 512,
            pc_sample_cycles: 4096,
            jit: true,
            lean_jit: false,
        }
    }
}

/// How the board is emulated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Engine {
    /// Transaction level (the product path): the DSP core executes whole instructions
    /// with approximate cycle costs; SPORT0 moves words at the codec's frame
    /// positions, the PIC's SPI moves bytes; the codec's converters and the analog
    /// voices run on worker threads a block of frames behind the digital side (see
    /// [`crate::pipeline`]).
    #[default]
    Fast,
    /// Cycle-exact reference: every core cycle, HCLK edge and MCLK edge, all on the
    /// calling thread. Kept as the test oracle.
    Exact,
}

/// Emulator extensions beyond the hardware (all applied at run time to the emulator's
/// own copies of the firmware; the firmware files are never changed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extensions {
    /// Thru-zero FM destinations 69–74 in the mod matrix ([`crate::tzfm`]).
    pub tzfm: bool,
    /// Band-limited math oscillators for osc 3/4 in place of the (absent) wavetables
    /// ([`crate::mathosc`]).
    pub math_osc: bool,
}

impl Default for Extensions {
    fn default() -> Self {
        Self {
            tzfm: true,
            math_osc: true,
        }
    }
}

/// Everything configurable about the board.
#[derive(Debug, Clone, PartialEq)]
pub struct BoardParams {
    /// Crystal offsets.
    pub crystals: Crystals,
    /// Logic delays.
    pub gates: GateDelays,
    /// Power-up timing.
    pub power: PowerParams,
    /// DSP reset/boot.
    pub dsp: DspParams,
    /// The DSP's boot flash.
    pub flash: FlashParams,
    /// The CV DAC and sample-and-holds.
    pub cv: CvParams,
    /// The codec model.
    pub codec: ad1836::Config,
    /// Scheduler quantum: how far the PIC runs ahead before the DSP side catches up.
    /// Results do not depend on it (the DSP is advanced on demand whenever the PIC reads
    /// a net the DSP drives); it only sets how often the DSP side is brought level
    /// within one [`Machine::run_until`](crate::Machine::run_until), which always ends
    /// with every chip at the requested time. Each catch-up costs a DSP run; at 500 µs
    /// they are a few percent of the runs, the rest being the PIC's SPI reads.
    pub quantum: Time,
    /// Maximum number of entries kept in each event log (older entries are dropped).
    pub log_limit: usize,
    /// Emulation engine.
    pub engine: Engine,
    /// Emulator extensions.
    pub extensions: Extensions,
    /// Run the codec/voice pipeline inline on the caller thread (no worker threads or
    /// SPSC hops; intended for polyphonic voice pools that already parallelize across voices).
    pub inline_pipeline: bool,
    /// Bypass DAC1 L/R oversampling in the codec and emit 48 kHz main output frames directly
    /// (eliminates the redundant 48 kHz → L×48 kHz → 48 kHz upsample/decimate round-trip).
    pub dac1_passthrough: bool,
    /// Enable high-quality 48 kHz DSP FX (fractional Tuned Feedback, cubic `f32` 3-tap delay,
    /// and anti-aliased Output Distortion & Grunge) in place of stock 16-bit integer DSP FX.
    pub hq_dsp_fx: bool,
}

impl Default for BoardParams {
    fn default() -> Self {
        Self {
            crystals: Crystals::default(),
            gates: GateDelays::default(),
            power: PowerParams::default(),
            dsp: DspParams::default(),
            flash: FlashParams::default(),
            cv: CvParams::default(),
            codec: ad1836::Config::default(),
            quantum: Time::from_ms(2.0),
            log_limit: 1 << 20,
            engine: Engine::Fast,
            extensions: Extensions::default(),
            inline_pipeline: false,
            dac1_passthrough: false,
            hq_dsp_fx: false,
        }
    }
}
