//! Thru-zero FM (an emulator extension): mod-matrix destinations 69–74 driving the
//! TZFM add-on of [`bluebox_analog::tzfm`] on the analog oscillators.
//!
//! # Destinations
//!
//! | dest | target | modulator |
//! |---|---|---|
//! | 69 | osc 1 (left analog) | osc 3 (DM `0xF7D0`, the same side) |
//! | 70 | osc 2 (right analog) | osc 4 (DM `0xF7D2`) |
//! | 71 | osc 3 (digital) | osc 4 (see [`crate::mathosc`]) |
//! | 72 | osc 4 (digital) | osc 3 |
//! | 73 | osc 1 | osc 2 (the other analog voice) |
//! | 74 | osc 2 | osc 1 |
//!
//! The firmware's destination table accepts 69–75 and drops them (they return straight
//! away), and both processors cap every non-sequencer destination parameter at 68: the
//! PIC on every edit and load, the DSP when a program is loaded. The board raises that
//! cap to 74 in its own copy of the PIC image ([`patch_pic_limits`]) and in the DSP's
//! table in memory (a hook at the load check, before the table's first use), and
//! collects what the matrix sends to 69–74 with DSP PC hooks ([`install`]); the firmware
//! itself is never changed.
//!
//! # Depth
//!
//! * The hook at the dispatcher's indirect jump (every routing, with the destination in
//!   AR and the scaled value in AX0) adds the value into an accumulator per
//!   destination, saturating to ±32767 as the firmware's own accumulate does. The four
//!   sequencer routings are excluded by their return address on the PC stack: their
//!   destinations 69–75 mean clock and MIDI functions handled by the PIC.
//! * A mod slot whose source is Off never dispatches; for destinations 69–74 its
//!   amount is taken as a constant ("static depth": the amount curve's value for a
//!   full-scale source).
//! * The hook at the firmware's matrix-buffer swap (12 kHz) publishes the sums and
//!   clears them, so a value is stable for one 83 µs control period, as the firmware's
//!   own double buffer is.
//! * Depth = sum / 32768, clamped to ±1. A mod amount of +99 with a full-scale source
//!   (or a static slot at +99) gives the amount curve's top, 32767, i.e. depth 1
//!   (−1 at amount −99): the TZFM law `f = f₀·(1 + 4·depth·m)` then swings the
//!   frequency by ±4·f₀ for a full-scale modulator.
//!
//! # To the voices
//!
//! At every codec frame start the codec side takes a [`TzFrame`]: the published depths
//! and the latest osc 3/4 samples. The voice board turns it into one value per analog
//! sample ([`TzUpsampler`]):
//!
//! * osc 3/4 go through the codec's own DAC interpolation filter (the same filter DAC2
//!   uses), so the modulator reaching the analog oscillators is band-limited exactly as
//!   the osc 3/4 audio reaching the filter input is, with the same latency;
//! * the depths, a 12 kHz staircase, are interpolated linearly over each 12 kHz period
//!   (a first-order hold, one control period late): no steps, so no zipper and no
//!   wide-band sidebands from depth changes; a constant depth stays exactly constant
//!   and depth 0 stays exactly 0, so the voices take the stock path then;
//! * `f₀` of osc 1/2 is the firmware's own timer period: hooks on the firmware's writes
//!   of the TMR0/TMR1 period registers (low and high word, committed by the width-low
//!   write, as the timer does) keep the committed period, and `f₀ = HCLK / period`
//!   (the PWM period is exactly `period` HCLK cycles). The temporary 5 µs period the
//!   TMR1 interrupt loads into TMR0 for hard sync (`0x01D3`) is not the oscillator's
//!   and is not committed here.
//!
//! # Hard sync (p65)
//!
//! With sync on (DM `0xF663` ≠ 0), the TMR1 interrupt (osc 2's reset) stops TMR0 and
//! restarts it with a 5 µs period (`0x190` HCLK); the TMR0 interrupt then reloads the real
//! period, so osc 1 sees a reset at the restart and, usually, another 5 µs later (when
//! the SPI handler commits the real period during those 5 µs, the second one does not
//! come). Measuring `f₀` from the spacing of rising edges is therefore wrong under sync
//! (hence the period registers above). The record carries the sync switch, and the voice
//! side takes every rising TMR0 edge less than [`SYNC_WINDOW`] after a rising TMR1 edge
//! (the restart, and the second reset when it comes) as a hard-sync event for osc 1's
//! add-on: the core restarts its phase there, as the reference ramp does. The sync
//! source is osc 2's timer, i.e. its `f₀` grid, also when osc 2 itself is thru-zero
//! modulated (the firmware syncs to the timer, which the add-on does not change).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};

use ad1836::dsp::Oversampling;
use ad1836::dsp::fir::FilterKind;
use adsp219x::core::{Core, HookAction};

/// First TZFM destination number.
pub const FIRST_DEST: u16 = 69;
/// Number of FM/TZFM destinations (69–74).
pub const DESTS: usize = 6;
/// First mod-slot amount destination number (`75 = MOD 1 AMT` .. `78 = MOD 4 AMT`, `79 = MOD ALL AMT`).
pub const FIRST_MOD_AMT_DEST: u16 = 75;
/// First sequencer mod-slot amount destination number (`76 = MOD 1 AMT` .. `79 = MOD 4 AMT`, `80 = MOD ALL AMT`).
pub const FIRST_SEQ_MOD_AMT_DEST: u16 = 76;
/// Number of mod-slot amount destinations (`75..=79` non-seq, `76..=80` seq).
pub const MOD_AMT_DESTS: usize = 5;
/// Highest non-sequencer destination the patched PIC accepts (`79 = MOD ALL AMT`).
pub const MAX_DEST: u8 = 79;
/// Highest sequencer destination the patched PIC accepts (`80 = MOD ALL AMT`).
pub const MAX_SEQ_DEST: u8 = 80;

/// DSP 3.5 addresses (PM word addresses).
pub mod addr {
    /// Mod-slot amount multiply (`MR = MX0 * MY0 (SS)`, with `I5` pointing at the slot's
    /// destination parameter and `MX0` holding `AMOUNT_CURVE[amount]`).
    pub const AMOUNT_MUL: u32 = 0x16C6;
    /// The matrix dispatcher's indirect jump (AR = destination, AX0 = value).
    pub const DISPATCH: u32 = 0x16D3;
    /// Destination 0's `RTS` in the destination jump table (safe no-op jump target).
    pub const DISPATCH_RTS: u16 = 0x16D4;
    /// Return addresses of the four sequencer routings' calls into the dispatcher.
    pub const SEQ_RETURNS: [u32; 4] = [0x0E48, 0x0E8D, 0x0F24, 0x0F5D];
    /// The matrix buffer swap (start of the clear of the new write buffer).
    pub const SWAP: u32 = 0x0FD9;
    /// Store of osc 3's sample to DM 0xF7D0.
    pub const OSC3_STORE: u32 = 0x109C;
    /// Store of osc 4's sample to DM 0xF7D2.
    pub const OSC4_STORE: u32 = 0x1117;
    /// The mod-amount curve (PM, upper 16 bits of each word), index 0–198.
    pub const AMOUNT_CURVE: u32 = 0x1B3C;
    /// Program parameter 0 in DM.
    pub const PARAMS: u32 = 0xF622;
    /// Start of the program-load check (each loaded parameter above its maximum in
    /// the table at [`MAX_TABLE`] becomes 0).
    pub const LOAD_CHECK: u32 = 0x097F;
    /// The DSP's per-parameter maximum table (PM; the maximum in bits 15–8).
    pub const MAX_TABLE: u32 = 0x1800;
    /// Program parameter 65, osc sync (DM; tested ≠ 0 by the TMR1 interrupt).
    pub const SYNC: u32 = 0xF663;
    /// The firmware's writes of the TMR0/TMR1 period and width-low registers
    /// `(pc, instruction word)`; the word is `IO(0x2xy) = reg` (IO page 5): bits 11–4
    /// the IO address, bits 3–0 the source register (0 = AX0, 0xA = AR).
    pub const TIMER_WRITES: [(u32, u32); 34] = [
        (0x01AD, 0x06_D04A),
        (0x01AF, 0x06_D05A),
        (0x01B1, 0x06_D06A),
        (0x01CF, 0x06_D05A),
        (0x01D1, 0x06_D04A),
        (0x01D3, 0x06_D06A),
        (0x04D7, 0x06_D04A),
        (0x04D8, 0x06_D0CA),
        (0x04D9, 0x06_D050),
        (0x04DA, 0x06_D0D0),
        (0x04DC, 0x06_D060),
        (0x04DD, 0x06_D0E0),
        (0x0D3C, 0x06_D040),
        (0x0D4C, 0x06_D050),
        (0x0D4D, 0x06_D0D0),
        (0x0D4F, 0x06_D040),
        (0x0D50, 0x06_D0C0),
        (0x0D55, 0x06_D060),
        (0x0D56, 0x06_D0E0),
        (0x0D67, 0x06_D040),
        (0x0D68, 0x06_D050),
        (0x0D69, 0x06_D060),
        (0x1182, 0x06_D040),
        (0x1183, 0x06_D05A),
        (0x1185, 0x06_D06A),
        (0x11F4, 0x06_D0C0),
        (0x11F5, 0x06_D0DA),
        (0x11F7, 0x06_D0EA),
        (0x128E, 0x06_D04A),
        (0x1290, 0x06_D05A),
        (0x1292, 0x06_D06A),
        (0x12B0, 0x06_D0CA),
        (0x12B2, 0x06_D0DA),
        (0x12B4, 0x06_D0EA),
    ];
    /// The TMR1 interrupt's commit of the 5 µs sync-restart period into TMR0.
    pub const SYNC_RESTART_COMMIT: u32 = 0x01D3;
    /// Osc 1 level timer enable/disable (`IO(0x200) = AR`: `0x0100` on, `0x0200` off).
    pub const TMR0_GSR_WRITE: u32 = 0x15FC;
    /// Osc 2 level timer enable/disable (`IO(0x208) = AR`: `0x0400` on, `0x0800` off).
    pub const TMR1_GSR_WRITE: u32 = 0x1616;
}

/// A rising TMR0 edge less than this after a rising TMR1 edge is a hard-sync restart
/// while sync is on (the interrupt's latency plus the 5 µs restart period, with room;
/// the firmware's shortest oscillator period is 80 µs), s.
pub const SYNC_WINDOW: f64 = 20e-6;

/// HCLK of the DSP at its nominal crystal (10 MHz × 8), Hz.
pub const HCLK_HZ: f64 = 80e6;

/// Mod slots `(source, amount, destination)` parameter numbers.
pub const SLOTS: [(u32, u32, u32); 4] = [(85, 86, 87), (90, 91, 92), (93, 94, 95), (96, 97, 98)];

/// Maps a mod-slot `(source, destination)` pair (`23..=26` → `1..=5`) to the TZFM lane(s)
/// it redirects to when TZFM is enabled:
///
/// - `0..6`: native TZFM destinations 69–74 (`3→1`, `4→2`, `4→3`, `3→4`, `2→1`, `1→2`)
/// - `6`: cross-side digital→analog `4→1`
/// - `7`: cross-side digital→analog `3→2`
/// - `8..12`: audio-rate self-TZPM (`8`: `1→1`, `9`: `2→2`, `10`: `3→3`, `11`: `4→4`)
/// - `12..16`: audio-rate analog→digital TZFM in `MathOsc` (`12`: `1→3`, `13`: `1→4`, `14`: `2→3`, `15`: `2→4`)
///
/// When `math_osc` is `false` (stock DSP Osc 3/4), lanes targeting Osc 3/4 (`2, 3, 10..16`)
/// are omitted so single-oscillator routings into Osc 3/4 stay active on the stock DSP mod
/// matrix instead of being silently dropped.
#[must_use]
pub const fn osc_freq_redirect_for(src: u16, dst: u16, math_osc: bool) -> &'static [usize] {
    match (src, dst) {
        (23, 1) => &[0],              // OSC 3 -> OSC 1 FREQ => TZFM 3->1
        (24, 2) => &[1],              // OSC 4 -> OSC 2 FREQ => TZFM 4->2
        (24, 3) if math_osc => &[2],  // OSC 4 -> OSC 3 FREQ => TZFM 4->3
        (23, 4) if math_osc => &[3],  // OSC 3 -> OSC 4 FREQ => TZFM 3->4
        (26, 1) => &[4],              // OSC 2 -> OSC 1 FREQ => TZFM 2->1
        (25, 2) => &[5],              // OSC 1 -> OSC 2 FREQ => TZFM 1->2
        (24, 1) => &[6],              // OSC 4 -> OSC 1 FREQ => TZFM 4->1
        (23, 2) => &[7],              // OSC 3 -> OSC 2 FREQ => TZFM 3->2
        (25, 1) => &[8],              // OSC 1 -> OSC 1 FREQ => self-TZPM 1->1
        (26, 2) => &[9],              // OSC 2 -> OSC 2 FREQ => self-TZPM 2->2
        (23, 3) if math_osc => &[10], // OSC 3 -> OSC 3 FREQ => self-TZPM 3->3
        (24, 4) if math_osc => &[11], // OSC 4 -> OSC 4 FREQ => self-TZPM 4->4
        (25, 3) if math_osc => &[12], // OSC 1 -> OSC 3 FREQ => TZFM 1->3
        (25, 4) if math_osc => &[13], // OSC 1 -> OSC 4 FREQ => TZFM 1->4
        (26, 3) if math_osc => &[14], // OSC 2 -> OSC 3 FREQ => TZFM 2->3
        (26, 4) if math_osc => &[15], // OSC 2 -> OSC 4 FREQ => TZFM 2->4
        (23, 5) => {
            if math_osc {
                &[0, 7, 10, 3]
            } else {
                &[0, 7]
            }
        }
        (24, 5) => {
            if math_osc {
                &[6, 1, 2, 11]
            } else {
                &[6, 1]
            }
        }
        (25, 5) => {
            if math_osc {
                &[8, 5, 12, 13]
            } else {
                &[8, 5]
            }
        }
        (26, 5) => {
            if math_osc {
                &[4, 9, 14, 15]
            } else {
                &[4, 9]
            }
        }
        _ => &[],
    }
}

/// Convenience wrapper for [`osc_freq_redirect_for`] with `math_osc = true`.
#[must_use]
pub const fn osc_freq_redirect(src: u16, dst: u16) -> &'static [usize] {
    osc_freq_redirect_for(src, dst, true)
}

/// PIC parameters holding a non-sequencer mod destination (their max is raised).
pub const DEST_PARAMS: [usize; 16] = [
    43, 47, 49, 87, 92, 95, 98, 107, 111, 115, 117, 119, 121, 123, 125, 127,
];
/// PIC parameters holding a sequencer destination (their max is raised from 75 to 80).
pub const SEQ_DEST_PARAMS: [usize; 4] = [56, 57, 58, 59];
/// Address of the PIC's per-parameter maximum table (one byte per parameter).
pub const PIC_MAX_TABLE: usize = 0x0CD6;
/// The stock maximum of the non-sequencer destination parameters.
pub const STOCK_MAX: u8 = 68;
/// The stock maximum of the sequencer destination parameters.
pub const STOCK_SEQ_MAX: u8 = 75;

/// Raises the PIC's maximum for the 16 non-sequencer destination parameters (68 → 79)
/// and the 4 sequencer destination parameters (75 → 80) in `flash` (the emulator's copy
/// of the PIC image). Bytes that do not hold the stock value are left alone (another
/// firmware); returns how many were raised.
pub fn patch_pic_limits(flash: &mut [u8]) -> usize {
    let mut n = 0;
    for p in DEST_PARAMS {
        if let Some(b) = flash.get_mut(PIC_MAX_TABLE + p)
            && *b == STOCK_MAX
        {
            *b = MAX_DEST;
            n += 1;
        }
    }
    for p in SEQ_DEST_PARAMS {
        if let Some(b) = flash.get_mut(PIC_MAX_TABLE + p)
            && *b == STOCK_SEQ_MAX
        {
            *b = MAX_SEQ_DEST;
            n += 1;
        }
    }
    n
}

/// What the codec side takes at each frame start.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TzFrame {
    /// Latest osc 3 and osc 4 samples (DM 0xF7D0, 0xF7D2).
    pub osc: [i16; 2],
    /// Direct 192 kHz (4× 48 kHz) `MathOsc` sub-step samples for osc 3 and osc 4
    /// (nominally ±1) when `MathOsc` is active, bypassing the 48 kHz decimator + DAC
    /// upsampler round-trip.
    pub osc_4x: Option<[[f64; 4]; 2]>,
    /// Published depth sums of destinations 69–74 (±32767 = depth ±1).
    pub depth: [i16; DESTS],
    /// Cross-side digital→analog TZFM depths (`[0]` = osc 4 → osc 1, `[1]` = osc 3 → osc 2),
    /// populated when a mod slot routes `OSC 4 → OSC 1 FREQ` or `OSC 3 → OSC 2 FREQ` with
    /// TZFM enabled.
    pub cross_dig: [i16; 2],
    /// Analog self-TZFM depths (`[0]` = osc 1 → osc 1, `[1]` = osc 2 → osc 2).
    pub self_fm: [i16; 2],
    /// Osc 1 and osc 2 `f₀` from the committed timer periods, Hz (NaN until the
    /// firmware wrote one).
    pub f0: [f64; 2],
    /// Hard sync (osc 1 to osc 2) is on.
    pub sync: bool,
}

impl TzFrame {
    /// Whether every depth is 0.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.depth.iter().all(|&d| d == 0) && self.cross_dig == [0; 2] && self.self_fm == [0; 2]
    }
}

/// Firmware check state.
const UNKNOWN: u32 = 0;
const GOOD: u32 = 1;
const BAD: u32 = 2;
/// Hook calls between re-checks of the firmware.
const RECHECK: u32 = 1 << 16;

/// State shared between the DSP hooks and the codec side (all on the board's thread;
/// atomics only make it `Send`).
#[derive(Debug)]
pub struct TzTap {
    acc: [AtomicI32; DESTS],
    published: [AtomicI32; DESTS],
    cross_dig: [AtomicI32; 2],
    /// Audio-rate self-TZFM depths (`0`: `1→1`, `1`: `2→2`, `2`: `3→3`, `3`: `4→4`).
    self_fm: [AtomicI32; 4],
    /// Audio-rate analog→digital TZFM depths (`0`: `1→3`, `1`: `1→4`, `2`: `2→3`, `3`: `2→4`).
    analog_to_dig: [AtomicI32; 4],
    /// Latest `[osc 1, osc 2]` analog oscillator samples (±32767) for analog→digital TZFM.
    analog_osc: [AtomicI32; 2],
    /// Accumulated / published 12 kHz modulation deltas for Mod Slots 1–4 amounts (`75..=79`).
    mod_amt_acc: [AtomicI32; 4],
    mod_amt_pub: [AtomicI32; 4],
    osc: [AtomicI32; 2],
    /// Direct 192 kHz (4× 48 kHz) `MathOsc` sub-steps in Q24 (`±1.0 = ±(1 << 24)`).
    osc_4x: [[AtomicI32; 4]; 2],
    /// Whether `osc_4x` holds fresh 192 kHz sub-steps from `MathOsc` for this frame.
    osc_4x_valid: AtomicBool,
    /// Whether `MathOsc` (Osc 3/4 extension) is active on this board.
    math_osc: AtomicBool,
    /// Whether TMR0 (osc 1) / TMR1 (osc 2) must stay running even at Osc Level = 0
    /// because that analog oscillator is actively used as a modulator.
    osc_keep_alive: [AtomicBool; 2],
    /// TMR0/TMR1 period: written (not yet committed) and committed, HCLK cycles.
    prd_written: [AtomicU32; 2],
    prd: [AtomicU32; 2],
    /// HCLK, Hz (`f64` bits; 0 = [`HCLK_HZ`]).
    hclk: AtomicU64,
    sync: AtomicBool,
    /// When `true` (default), FM destinations 69–74 run through zero and `OSC → OSC FREQ`
    /// mod slots redirect to thru-zero FM; when `false`, 69–74 run as non-thru-zero
    /// linear FM (clamped at 0 Hz) and `OSC → OSC FREQ` stays on the stock DSP matrix.
    thru_zero: AtomicBool,
    check: AtomicU32,
    calls: AtomicU32,
    /// Routings collected (excluding the sequencer's).
    pub routed: AtomicU32,
}

impl Default for TzTap {
    fn default() -> Self {
        Self {
            acc: std::array::from_fn(|_| AtomicI32::new(0)),
            published: std::array::from_fn(|_| AtomicI32::new(0)),
            cross_dig: std::array::from_fn(|_| AtomicI32::new(0)),
            self_fm: std::array::from_fn(|_| AtomicI32::new(0)),
            analog_to_dig: std::array::from_fn(|_| AtomicI32::new(0)),
            analog_osc: std::array::from_fn(|_| AtomicI32::new(0)),
            mod_amt_acc: std::array::from_fn(|_| AtomicI32::new(0)),
            mod_amt_pub: std::array::from_fn(|_| AtomicI32::new(0)),
            osc: std::array::from_fn(|_| AtomicI32::new(0)),
            osc_4x: std::array::from_fn(|_| std::array::from_fn(|_| AtomicI32::new(0))),
            osc_4x_valid: AtomicBool::new(false),
            math_osc: AtomicBool::new(false),
            osc_keep_alive: [AtomicBool::new(false), AtomicBool::new(false)],
            prd_written: std::array::from_fn(|_| AtomicU32::new(0)),
            prd: std::array::from_fn(|_| AtomicU32::new(0)),
            hclk: AtomicU64::new(0),
            sync: AtomicBool::new(false),
            thru_zero: AtomicBool::new(true),
            check: AtomicU32::new(0),
            calls: AtomicU32::new(0),
            routed: AtomicU32::new(0),
        }
    }
}

impl TzTap {
    /// A tap with everything at 0.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The frame record now.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn record(&self) -> TzFrame {
        const INV_Q24: f64 = 1.0 / (1u32 << 24) as f64;
        let hclk = self.hclk_hz();
        let osc_4x = self.osc_4x_valid.load(Ordering::Acquire).then(|| {
            std::array::from_fn(|k| {
                std::array::from_fn(|s| {
                    f64::from(self.osc_4x[k][s].load(Ordering::Relaxed)) * INV_Q24
                })
            })
        });
        TzFrame {
            osc: [0, 1].map(|k| self.osc[k].load(Ordering::Relaxed) as i16),
            osc_4x,
            depth: std::array::from_fn(|k| self.published[k].load(Ordering::Relaxed) as i16),
            cross_dig: [0, 1].map(|k| self.cross_dig[k].load(Ordering::Relaxed) as i16),
            self_fm: [0, 1].map(|k| self.self_fm[k].load(Ordering::Relaxed) as i16),
            f0: [0, 1].map(|k| match self.prd[k].load(Ordering::Relaxed) {
                0 => f64::NAN,
                p => hclk / f64::from(p),
            }),
            sync: self.sync.load(Ordering::Relaxed),
        }
    }

    /// Sets the DSP's HCLK (from its crystal), Hz.
    pub fn set_hclk_hz(&self, hz: f64) {
        self.hclk.store(hz.to_bits(), Ordering::Relaxed);
    }

    /// The DSP's HCLK, Hz.
    #[must_use]
    pub fn hclk_hz(&self) -> f64 {
        match self.hclk.load(Ordering::Relaxed) {
            0 => HCLK_HZ,
            b => f64::from_bits(b),
        }
    }

    /// Sets the sync switch (as the swap hook would; for tools and tests).
    pub fn set_sync(&self, on: bool) {
        self.sync.store(on, Ordering::Relaxed);
    }

    /// Selects thru-zero (`true`, default) vs non-thru-zero clamped linear FM (`false`).
    pub fn set_thru_zero(&self, on: bool) {
        self.thru_zero.store(on, Ordering::Release);
    }

    /// Whether thru-zero FM mode is active.
    #[must_use]
    pub fn thru_zero(&self) -> bool {
        self.thru_zero.load(Ordering::Acquire)
    }

    /// Sets the committed period of timer `k` (0 = osc 1), HCLK cycles (as the hooks
    /// would; for tools and tests).
    pub fn set_period(&self, k: usize, counts: u32) {
        self.prd[k].store(counts, Ordering::Relaxed);
    }

    /// The committed period of timer `k` (0 = osc 1), HCLK cycles (0 = none yet).
    #[must_use]
    pub fn period(&self, k: usize) -> u32 {
        self.prd[k].load(Ordering::Relaxed)
    }

    /// A firmware write of a timer period or width-low register at `pc` (see
    /// [`addr::TIMER_WRITES`]).
    fn timer_write(&self, core: &Core, pc: u32, word: u32) {
        if core.mem()[pc as usize] != word || !self.firmware_ok(core) {
            return;
        }
        let r = core.regs();
        let v = u32::from(if word & 0xF == 0xA { r.ar } else { r.ax0 });
        let io = (word >> 4) & 0xFF;
        let k = usize::from(io & 8 != 0);
        let w = &self.prd_written[k];
        match io & 7 {
            4 => w.store(
                (w.load(Ordering::Relaxed) & 0xFFFF_0000) | v,
                Ordering::Relaxed,
            ),
            5 => w.store(
                (w.load(Ordering::Relaxed) & 0xFFFF) | v << 16,
                Ordering::Relaxed,
            ),
            _ if pc != addr::SYNC_RESTART_COMMIT => {
                self.prd[k].store(w.load(Ordering::Relaxed), Ordering::Relaxed);
            }
            _ => {}
        }
    }

    /// Sets the latest osc 3 (`k` = 0) or osc 4 sample.
    pub fn set_osc(&self, k: usize, v: i16) {
        self.osc[k].store(i32::from(v), Ordering::Relaxed);
    }

    /// Publishes the 4 direct 192 kHz sub-step samples (nominally ±1) for `MathOsc` `k`
    /// (`0 = osc 3`, `1 = osc 4`).
    #[allow(clippy::cast_possible_truncation)]
    pub fn set_osc_4x(&self, k: usize, sub: [f64; 4]) {
        const Q24: f64 = (1u32 << 24) as f64;
        for (slot, v) in self.osc_4x[k].iter().zip(sub) {
            let q = (v * Q24)
                .round()
                .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
            slot.store(q, Ordering::Relaxed);
        }
    }

    /// Marks whether `osc_4x` holds valid 192 kHz sub-steps for the current frame.
    pub fn set_osc_4x_valid(&self, valid: bool) {
        self.osc_4x_valid.store(valid, Ordering::Release);
    }

    /// Sets the published depth sum of destination `69 + k` (as the swap hook would;
    /// for tools and tests).
    pub fn set_depth(&self, k: usize, v: i32) {
        self.published[k].store(bluebox_mod_core::clamp_mod_depth(v), Ordering::Relaxed);
    }

    /// The published depth sum of destination `69 + k`.
    #[must_use]
    pub fn depth(&self, k: usize) -> i32 {
        self.published[k].load(Ordering::Relaxed)
    }

    /// Sets whether the `MathOsc` extension is active on this board.
    pub fn set_math_osc(&self, on: bool) {
        self.math_osc.store(on, Ordering::Release);
    }

    /// Whether the `MathOsc` extension is active on this board.
    #[must_use]
    pub fn math_osc(&self) -> bool {
        self.math_osc.load(Ordering::Acquire)
    }

    /// Updates the latest `[osc 1, osc 2]` analog oscillator samples (±32767) for
    /// audio-rate analog→digital TZFM inside `MathOsc`.
    #[inline]
    pub fn set_analog_osc(&self, samples: [i16; 2]) {
        self.analog_osc[0].store(i32::from(samples[0]), Ordering::Relaxed);
        self.analog_osc[1].store(i32::from(samples[1]), Ordering::Relaxed);
    }

    /// Latest analog oscillator sample (`k = 0`: osc 1, `k = 1`: osc 2), ±32767.
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn analog_osc(&self, k: usize) -> i16 {
        self.analog_osc[k].load(Ordering::Relaxed) as i16
    }

    /// Published audio-rate analog→digital TZFM depth (`0`: `1→3`, `1`: `1→4`, `2`: `2→3`, `3`: `2→4`).
    #[must_use]
    pub fn analog_to_dig_depth(&self, k: usize) -> i32 {
        self.analog_to_dig[k].load(Ordering::Relaxed)
    }

    /// Whether osc 1 (`k = 0`) or osc 2 (`k = 1`) must keep its timer running even when
    /// its mixer level is 0 because it is feeding an active modulation routing.
    #[must_use]
    #[inline]
    pub fn osc_keep_alive(&self, k: usize) -> bool {
        self.osc_keep_alive[k].load(Ordering::Relaxed)
    }

    /// Whether osc 3 or osc 4 is currently feeding any analog TZFM lane (`3→1`, `4→2`,
    /// `4→1`, or `3→2`).
    #[must_use]
    #[inline]
    pub fn dig_modulating_analog(&self) -> bool {
        self.published[0].load(Ordering::Relaxed) != 0
            || self.published[1].load(Ordering::Relaxed) != 0
            || self.cross_dig[0].load(Ordering::Relaxed) != 0
            || self.cross_dig[1].load(Ordering::Relaxed) != 0
    }

    /// Sets the published audio-rate self-TZFM depth (`0`: `1→1`, `1`: `2→2`, `2`: `3→3`, `3`: `4→4`).
    pub fn set_self_depth(&self, k: usize, v: i32) {
        self.self_fm[k].store(bluebox_mod_core::clamp_mod_depth(v), Ordering::Relaxed);
    }

    /// The published audio-rate self-TZFM depth (`0`: `1→1`, `1`: `2→2`, `2`: `3→3`, `3`: `4→4`).
    #[must_use]
    pub fn self_depth(&self, k: usize) -> i32 {
        self.self_fm[k].load(Ordering::Relaxed)
    }

    /// The published amount modulation delta (±32767) for mod slot `slot` (`0..4`).
    #[must_use]
    pub fn mod_amt(&self, slot: usize) -> i32 {
        self.mod_amt_pub[slot].load(Ordering::Relaxed)
    }

    /// Whether the running DSP program is the one the addresses belong to (checked
    /// on first use and every [`RECHECK`] calls after).
    pub fn firmware_ok(&self, core: &Core) -> bool {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        let s = self.check.load(Ordering::Relaxed);
        if s != UNKNOWN && !n.is_multiple_of(RECHECK) {
            return s == GOOD;
        }
        let ok = firmware_fingerprint(core.mem()) == FINGERPRINT_35;
        self.check
            .store(if ok { GOOD } else { BAD }, Ordering::Relaxed);
        ok
    }

    fn dispatch(&self, core: &mut Core) {
        let dest = core.regs().ar;
        let is_seq = core
            .pc_stack()
            .last()
            .is_some_and(|ret| addr::SEQ_RETURNS.contains(ret));
        let class = bluebox_mod_core::classify_dispatch_dest(dest, is_seq);
        if class == bluebox_mod_core::DISPATCH_STOCK || !self.firmware_ok(core) {
            return;
        }
        #[allow(clippy::cast_possible_wrap)]
        let v = i32::from(core.regs().ax0 as i16);
        if class < bluebox_mod_core::DISPATCH_MOD_SLOT_BASE {
            // Accumulate unclamped into i32 so multi-source bipolar sums are exact and
            // order-independent; final clamping to ±32767 happens once in `swap`.
            let lane = usize::from(class - bluebox_mod_core::DISPATCH_FM_BASE);
            self.acc[lane].fetch_add(v, Ordering::Relaxed);
            // Redirect past the stock 76-entry table (where 69..=74 are sequencer-only)
            // to destination 0's RTS so Exact and Fast engines execute identical no-ops.
            core.dag_mut().i[0] = addr::DISPATCH_RTS;
        } else {
            if class == bluebox_mod_core::DISPATCH_MOD_ALL {
                for a in &self.mod_amt_acc {
                    a.fetch_add(v, Ordering::Relaxed);
                }
            } else {
                let idx = usize::from(class - bluebox_mod_core::DISPATCH_MOD_SLOT_BASE);
                self.mod_amt_acc[idx].fetch_add(v, Ordering::Relaxed);
            }
            // Destinations 75–79 (non-seq) and 76–80 (seq) sit at/past the end of the
            // firmware's 76-entry table: redirect the indirect jump to destination 0's
            // RTS (safe no-op return).
            core.dag_mut().i[0] = addr::DISPATCH_RTS;
        }
        self.routed.fetch_add(1, Ordering::Relaxed);
    }

    fn apply_mod_amt(&self, core: &mut Core) {
        if !self.firmware_ok(core) {
            return;
        }
        let i5 = u32::from(core.dag().i[5]);
        let Some(slot) = SLOTS
            .iter()
            .position(|&(_, _, dst)| i5 == addr::PARAMS + dst)
        else {
            return;
        };
        let delta = self.mod_amt_pub[slot].load(Ordering::Relaxed);
        if delta == 0 {
            return;
        }
        #[allow(clippy::cast_possible_wrap)]
        let base = core.regs().mx0 as i16;
        #[allow(clippy::cast_sign_loss)]
        let eff = bluebox_mod_core::apply_mod_amount_delta(base, delta) as u16;
        core.regs_mut().mx0 = eff;
    }

    pub(crate) fn swap(&self, core: &Core) {
        if !self.firmware_ok(core) {
            return;
        }
        let mem = core.mem();
        let dm = |a: u32| mem[a as usize] & 0xFFFF;
        self.sync.store(dm(addr::SYNC) != 0, Ordering::Relaxed);
        let mut mod_amt = [0i32; 4];
        for (slot, (acc, out)) in self.mod_amt_acc.iter().zip(&self.mod_amt_pub).enumerate() {
            let v = bluebox_mod_core::clamp_mod_depth(acc.swap(0, Ordering::Relaxed));
            out.store(v, Ordering::Relaxed);
            mod_amt[slot] = v;
        }
        let mut stat = [0i32; DESTS];
        let mut cross_dig = [0i32; 2];
        let mut self_fm = [0i32; 4];
        let mut analog_to_dig = [0i32; 4];
        let mut keep_alive = [false; 2];
        let math_osc = self.math_osc();
        for (slot_idx, &(src, amt, dst)) in SLOTS.iter().enumerate() {
            let param = |n: u32| dm(addr::PARAMS + n);
            let src_val = param(src);
            let dst_val = param(dst);
            #[allow(clippy::cast_possible_truncation)]
            let ka = bluebox_mod_core::slot_keep_alive_mask(src_val as u16, dst_val as u16);
            keep_alive[0] |= ka & 1 != 0;
            keep_alive[1] |= ka & 2 != 0;
            let tz_idx = dst_val.wrapping_sub(u32::from(FIRST_DEST));
            if src_val == 0 && (tz_idx as usize) < DESTS {
                let amt_idx = param(amt).min(198);
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let base = (mem[(addr::AMOUNT_CURVE + amt_idx) as usize] >> 8) as u16 as i16;
                let val = i32::from(bluebox_mod_core::apply_mod_amount_delta(
                    base,
                    mod_amt[slot_idx],
                ));
                stat[tz_idx as usize] += val;
            } else if self.thru_zero() {
                #[allow(clippy::cast_possible_truncation)]
                let mut mask = bluebox_mod_core::osc_freq_redirect_mask(
                    src_val as u16,
                    dst_val as u16,
                    math_osc,
                );
                if mask != 0 {
                    let amt_idx = param(amt).min(198);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let base = (mem[(addr::AMOUNT_CURVE + amt_idx) as usize] >> 8) as u16 as i16;
                    let val = i32::from(bluebox_mod_core::apply_mod_amount_delta(
                        base,
                        mod_amt[slot_idx],
                    ));
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if lane < DESTS {
                            stat[lane] += val;
                        } else if lane < DESTS + 2 {
                            cross_dig[lane - DESTS] += val;
                        } else if lane < DESTS + 6 {
                            self_fm[lane - (DESTS + 2)] += val;
                        } else {
                            analog_to_dig[lane - (DESTS + 6)] += val;
                        }
                    }
                }
            }
        }
        let mut pub_vals = [0i32; DESTS];
        for ((k, (acc, out)), s) in self.acc.iter().zip(&self.published).enumerate().zip(stat) {
            let v = i32::from(bluebox_mod_core::combine_bipolar_acc(
                acc.swap(0, Ordering::Relaxed),
                s,
            ));
            out.store(v, Ordering::Relaxed);
            pub_vals[k] = v;
        }
        for (out, c) in self.cross_dig.iter().zip(cross_dig) {
            out.store(bluebox_mod_core::clamp_mod_depth(c), Ordering::Relaxed);
        }
        for (out, s) in self.self_fm.iter().zip(self_fm) {
            out.store(bluebox_mod_core::clamp_mod_depth(s), Ordering::Relaxed);
        }
        for (out, a) in self.analog_to_dig.iter().zip(analog_to_dig) {
            out.store(bluebox_mod_core::clamp_mod_depth(a), Ordering::Relaxed);
        }
        self.update_keep_alive(
            mem,
            keep_alive,
            &pub_vals,
            cross_dig,
            &self_fm,
            &analog_to_dig,
        );
    }

    fn update_keep_alive(
        &self,
        mem: &[u32],
        mut keep_alive: [bool; 2],
        pub_vals: &[i32; DESTS],
        cross_dig: [i32; 2],
        self_fm: &[i32; 4],
        analog_to_dig: &[i32; 4],
    ) {
        // Keep Osc 1 / Osc 2 timers alive even at Level 0 whenever they participate in
        // an active or configured FM / mod-matrix routing (as modulator OR carrier), so
        // an LFO/Env sweeping Osc 1/2 Level or FM depth through 0 never stops and
        // restarts TMR0/TMR1 mid-note.
        for &p in &DEST_PARAMS {
            #[allow(clippy::cast_possible_truncation)]
            let ka = bluebox_mod_core::dest_keep_alive_mask(
                (mem[addr::PARAMS as usize + p] & 0xFFFF) as u16,
            );
            keep_alive[0] |= ka & 1 != 0;
            keep_alive[1] |= ka & 2 != 0;
        }
        if pub_vals[0] != 0
            || pub_vals[4] != 0
            || pub_vals[5] != 0
            || cross_dig[0] != 0
            || self_fm[0] != 0
            || analog_to_dig[0] != 0
            || analog_to_dig[1] != 0
        {
            keep_alive[0] = true;
        }
        if pub_vals[1] != 0
            || pub_vals[4] != 0
            || pub_vals[5] != 0
            || cross_dig[1] != 0
            || self_fm[1] != 0
            || analog_to_dig[2] != 0
            || analog_to_dig[3] != 0
        {
            keep_alive[1] = true;
        }
        self.osc_keep_alive[0].store(keep_alive[0], Ordering::Relaxed);
        self.osc_keep_alive[1].store(keep_alive[1], Ordering::Relaxed);
    }
}

/// FNV-1a over the program words the hooks rely on (the matrix, the per-sample audio,
/// the digital oscillators and the tables they read).
#[must_use]
pub fn firmware_fingerprint(mem: &[u32]) -> u64 {
    const RANGES: [(usize, usize); 7] = [
        (0x0970, 0x0990),
        (0x0200, 0x0380),
        (0x0E40, 0x0FE0),
        (0x1020, 0x1260),
        (0x1660, 0x17D0),
        (0x18C0, 0x1A00),
        (0x1B3C, 0x1C03),
    ];
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (a, b) in RANGES {
        for &w in &mem[a..b] {
            for byte in w.to_le_bytes() {
                h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

/// [`firmware_fingerprint`] of DSP OS 3.5.
pub const FINGERPRINT_35: u64 = 0xd9aa_3028_b84f_cbb8;

/// Raises the DSP's maximum of the non-sequencer destination parameters to [`MAX_DEST`]
/// and the sequencer destination parameters to [`MAX_SEQ_DEST`] where they hold the stock
/// values; returns how many were raised.
pub(crate) fn patch_dsp_limits(core: &mut Core) -> usize {
    let mut n = 0;
    for p in DEST_PARAMS {
        let a = addr::MAX_TABLE as usize + p;
        let w = core.mem()[a];
        if (w >> 8) & 0xFF == u32::from(STOCK_MAX) {
            #[allow(clippy::cast_possible_truncation)]
            core.write_mem(a as u16, (w & !0xFF00) | u32::from(MAX_DEST) << 8);
            n += 1;
        }
    }
    for p in SEQ_DEST_PARAMS {
        let a = addr::MAX_TABLE as usize + p;
        let w = core.mem()[a];
        if (w >> 8) & 0xFF == u32::from(STOCK_SEQ_MAX) {
            #[allow(clippy::cast_possible_truncation)]
            core.write_mem(a as u16, (w & !0xFF00) | u32::from(MAX_SEQ_DEST) << 8);
            n += 1;
        }
    }
    n
}

/// Registers the TZFM hooks on the DSP core; `osc_hooks`: also take osc 3/4 from the
/// firmware's stores (off when [`crate::mathosc`] reports them).
pub fn install(core: &mut Core, tap: &Arc<TzTap>, osc_hooks: bool) {
    let t = Arc::clone(tap);
    core.add_hook(
        addr::LOAD_CHECK,
        Box::new(move |c: &mut Core| {
            if t.firmware_ok(c) {
                patch_dsp_limits(c);
            }
            HookAction::Continue
        }),
    );
    let t = Arc::clone(tap);
    core.add_hook(
        addr::AMOUNT_MUL,
        Box::new(move |c: &mut Core| {
            t.apply_mod_amt(c);
            HookAction::Continue
        }),
    );
    let t = Arc::clone(tap);
    core.add_hook(
        addr::DISPATCH,
        Box::new(move |c: &mut Core| {
            t.dispatch(c);
            HookAction::Continue
        }),
    );
    for (pc, word) in addr::TIMER_WRITES {
        let t = Arc::clone(tap);
        core.add_hook(
            pc,
            Box::new(move |c: &mut Core| {
                t.timer_write(c, pc, word);
                HookAction::Continue
            }),
        );
    }
    let t = Arc::clone(tap);
    core.add_hook(
        addr::SWAP,
        Box::new(move |c: &mut Core| {
            t.swap(c);
            HookAction::Continue
        }),
    );
    if !osc_hooks {
        return;
    }
    for (k, pc) in [addr::OSC3_STORE, addr::OSC4_STORE].into_iter().enumerate() {
        let t = Arc::clone(tap);
        core.add_hook(
            pc,
            Box::new(move |c: &mut Core| {
                #[allow(clippy::cast_possible_wrap)]
                t.set_osc(k, c.regs().sr.r0() as i16);
                HookAction::Continue
            }),
        );
    }
}

/// One analog sample's TZFM inputs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TzSample {
    /// Osc 3 and osc 4, upsampled, nominally ±1.
    pub m: [f64; 2],
    /// Depths of destinations 69–74.
    pub d: [f64; DESTS],
    /// Cross-side digital→analog depths (`[0]` = osc 4 → osc 1, `[1]` = osc 3 → osc 2).
    pub cross_dig: [f64; 2],
    /// Analog self-TZFM depths (`[0]` = osc 1 → osc 1, `[1]` = osc 2 → osc 2).
    pub self_fm: [f64; 2],
    /// Osc 1 and osc 2 `f₀` (from the firmware's timer periods), Hz.
    pub f0: [f64; 2],
}

impl TzSample {
    /// Whether every depth is 0.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.d.iter().all(|&d| d == 0.0)
            && self.cross_dig.iter().all(|&d| d == 0.0)
            && self.self_fm.iter().all(|&d| d == 0.0)
    }
}

/// The codec's DAC interpolation filter on one channel (fs in, L·fs out), as
/// [`ad1836::dsp::fir::Interpolator`] computes it, with a cheap path that only keeps the
/// history while the output is not needed.
#[derive(Debug, Clone)]
struct Interp {
    /// `phases[p][k] = L·h[p + kL]`.
    phases: Vec<Vec<f64>>,
    /// History, newest first, twice over so the window is contiguous.
    hist: Vec<f64>,
    pos: usize,
}

impl Interp {
    fn new(os: Oversampling) -> Self {
        let h = FilterKind::Dac.coefficients(os);
        let l = os.factor();
        let k = h.len().div_ceil(l);
        #[allow(clippy::cast_precision_loss)]
        let phases = (0..l)
            .map(|p| {
                (0..k)
                    .map(|j| h.get(p + j * l).map_or(0.0, |c| c * l as f64))
                    .collect()
            })
            .collect();
        Self {
            phases,
            hist: vec![0.0; 2 * k],
            pos: 0,
        }
    }

    fn push_history(&mut self, x: f64) {
        let k = self.hist.len() / 2;
        self.pos = if self.pos == 0 { k - 1 } else { self.pos - 1 };
        self.hist[self.pos] = x;
        self.hist[self.pos + k] = x;
    }

    fn push(&mut self, x: f64, out: &mut [f64]) {
        self.push_history(x);
        let k = self.hist.len() / 2;
        let w = &self.hist[self.pos..self.pos + k];
        for (o, ph) in out.iter_mut().zip(&self.phases) {
            *o = ph.iter().zip(w).map(|(c, v)| c * v).sum();
        }
    }
}

/// A depth's `C¹` monotone cubic-Hermite smoother across 12 kHz control periods:
///
/// * Step from rest (`prev_sec == 0`): exact smoothstep `start + Δ·t²(3 − 2t)` (`C¹`
///   zero-slope ends, exact midpoint `0.5`, zero overshoot, exact `target` at end).
/// * Steady ramp (`prev_sec == sec`): exact straight line `start + Δ·t` (zero 12 kHz
///   ripple on linear LFO/envelope ramps).
/// * Curved envelope/LFO: PCHIP harmonic-mean tangent continuity across 12 kHz boundaries
///   (strictly monotone, zero overshoot, eliminates 12 kHz zipper sidebands).
/// * Constant `0` stays bit-exact `0.0` with `idle() == true`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DepthRamp {
    value: f64,
    start: f64,
    target: f64,
    /// Hermite cubic coefficients on normalized `t ∈ [0, 1]`: `start + t*(c1 + t*(c2 + t*c3))`.
    c1: f64,
    c2: f64,
    c3: f64,
    /// Previous period's secant (`Δ` over one period), used for monotone `C¹` tangent continuity.
    prev_sec: f64,
    pos: usize,
    span: usize,
    inv_span: f64,
}

impl DepthRamp {
    /// A new target: smoothly transition to it over `span` steps from the present value
    /// (nothing changes if it is the present target).
    #[allow(clippy::float_cmp)]
    pub fn set(&mut self, target: f64, span: usize) {
        if target != self.target {
            let start = self.value;
            let sec = target - start;
            let (m0, m1) = if self.prev_sec * sec > 0.0 {
                let hm = (2.0 * self.prev_sec * sec) / (self.prev_sec + sec);
                // Clamp tangent within 2.5× secant to guarantee strict monotonicity (zero overshoot).
                let lim = 2.5 * sec.abs();
                (hm.clamp(-lim, lim), sec)
            } else {
                (0.0, 0.0)
            };
            let c1 = m0;
            let c2 = 3.0 * sec - 2.0 * m0 - m1;
            let c3 = m0 + m1 - 2.0 * sec;
            #[allow(clippy::cast_precision_loss)]
            let inv_span = 1.0 / span.max(1) as f64;
            *self = Self {
                value: start,
                start,
                target,
                c1,
                c2,
                c3,
                prev_sec: sec,
                pos: 0,
                span,
                inv_span,
            };
        } else if self.pos >= self.span {
            // Arrived and holding steady: reset slope memory so the next jump starts cleanly.
            self.prev_sec = 0.0;
        }
    }

    /// The value of the next step.
    pub fn advance(&mut self) -> f64 {
        if self.pos < self.span {
            self.pos += 1;
            if self.pos >= self.span {
                self.value = self.target;
            } else {
                #[allow(clippy::cast_precision_loss)]
                let t = self.pos as f64 * self.inv_span;
                self.value = t.mul_add(t.mul_add(t.mul_add(self.c3, self.c2), self.c1), self.start);
            }
        }
        self.value
    }

    /// The value now (of the last step).
    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }

    /// At 0 and staying there.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.value == 0.0 && self.pos >= self.span && self.target == 0.0
    }
}

/// 23-tap symmetric equiripple half-band FIR (`K = 6`, `fp = 24.0 kHz` at 192 kHz):
/// −104.7 dB stopband on 72–96 kHz, <0.0001 dB droop at 20 kHz, unity DC gain.
const HB23_K: usize = 6;
const HB23_HIST: usize = 21;
const HB23_CENTER: f64 = 0.500_002_911_578_703_9;
const HB23_ODD: [f64; HB23_K] = [
    0.309_420_649_049_867_2,
    -0.081_981_925_994_215_9,
    0.030_552_501_784_017_0,
    -0.010_158_964_175_167_7,
    0.002_513_253_134_848_3,
    -0.000_346_969_584_370_2,
];

/// Consecutive idle 48 kHz frames (>1 audio block) after which [`TzUpsampler::try_idle_frame`]
/// skips per-frame DC-blocker and interpolator history maintenance until TZFM re-engages.
const IDLE_SKIP_FRAMES: u32 = 64;

/// Evaluates the 23-tap symmetric half-band FIR centered at `win[11]` (`win.len() >= 23`).
#[inline]
fn eval_hb23(win: &[f64]) -> f64 {
    let mut acc = HB23_CENTER * win[11];
    for (m, &c) in HB23_ODD.iter().enumerate() {
        let off = 2 * m + 1;
        acc = c.mul_add(win[11 - off] + win[11 + off], acc);
    }
    acc
}

/// Frame records to analog samples (see the module documentation).
#[derive(Debug, Clone)]
pub struct TzUpsampler {
    l: usize,
    interp: [Interp; 2],
    /// Last 21 192 kHz samples from prior frames per digital osc (for 23-tap half-band
    /// 2× decimation and Catmull–Rom 8×/16× interpolation of direct `osc_4x` feeds).
    hist_4x: [[f64; HB23_HIST]; 2],
    /// Transparent ~5 Hz 1-pole DC blocker state on the 192 kHz `osc_4x` digital modulator
    /// feed so asymmetric Osc 3/4 wavetables never bend analog carrier pitch during TZFM
    /// depth sweeps.
    dc_4x: [f64; 2],
    /// Consecutive idle 48 kHz frames elapsed.
    idle_frames: u32,
    /// True once idle history updates have been bypassed; triggers clean seeding on engagement.
    idle_skipped: bool,
    ramp: [DepthRamp; DESTS],
    ramp_cross: [DepthRamp; 2],
    ramp_self: [DepthRamp; 2],
    buf: Vec<[f64; 2]>,
}

/// Evaluates Catmull–Rom cubic interpolation between `p1` (`t=0`) and `p2` (`t=1`) using
/// neighbours `p0` and `p3`.
#[inline]
fn catmull_rom(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = 0.5 * (p2 - p0);
    t.mul_add(t.mul_add(t.mul_add(a, b), c), p1)
}

impl TzUpsampler {
    /// An upsampler to `l` (2, 4, 8 or 16) analog samples per frame.
    #[must_use]
    pub fn new(l: usize) -> Self {
        let os = match l {
            2 => Oversampling::X2,
            4 => Oversampling::X4,
            16 => Oversampling::X16,
            _ => Oversampling::X8,
        };
        Self {
            l: os.factor(),
            interp: [Interp::new(os), Interp::new(os)],
            hist_4x: [[0.0; HB23_HIST]; 2],
            dc_4x: [0.0; 2],
            idle_frames: 0,
            idle_skipped: false,
            ramp: [DepthRamp::default(); DESTS],
            ramp_cross: [DepthRamp::default(); 2],
            ramp_self: [DepthRamp::default(); 2],
            buf: vec![[0.0; 2]; os.factor()],
        }
    }

    /// Analog samples per frame.
    #[must_use]
    pub const fn factor(&self) -> usize {
        self.l
    }

    /// Whether a frame with `rec` would give only idle samples (no depth now or
    /// ramping).
    #[must_use]
    pub fn idle_with(&self, rec: &TzFrame) -> bool {
        rec.idle()
            && self.ramp.iter().all(DepthRamp::idle)
            && self.ramp_cross.iter().all(DepthRamp::idle)
            && self.ramp_self.iter().all(DepthRamp::idle)
    }

    /// Fast path when every depth is and stays 0: updates the modulator interpolator
    /// histories for one block after going idle, then skips history/DC-blocker work
    /// completely until TZFM engages (cleanly seeding on engagement).
    pub fn try_idle_frame(&mut self, rec: &TzFrame) -> bool {
        // 5 Hz 1-pole DC blocker coefficient at 192 kHz (`1 - exp(-2π·5/192000)`).
        const DC_ALPHA_192K: f64 = 1.636_112_274_195_104e-4;
        if !self.idle_with(rec) {
            return false;
        }
        if self.idle_frames >= IDLE_SKIP_FRAMES {
            self.idle_skipped = true;
            return true;
        }
        self.idle_frames += 1;
        for k in 0..2 {
            let x = f64::from(rec.osc[k]) / 32768.0;
            self.interp[k].push_history(x);
            if let Some(sub) = rec.osc_4x {
                let mut s = sub[k];
                let mut dc = self.dc_4x[k];
                for v in &mut s {
                    let y = *v - dc;
                    dc += DC_ALPHA_192K * y;
                    *v = y;
                }
                self.dc_4x[k] = dc;
                self.hist_4x[k].copy_within(4..HB23_HIST, 0);
                self.hist_4x[k][HB23_HIST - 4..].copy_from_slice(&s);
            }
        }
        true
    }

    /// The analog samples of one frame, into `out` (cleared first). While every depth
    /// is and stays 0 the modulators are only remembered for one block (their samples are 0).
    #[allow(clippy::too_many_lines)]
    pub fn frame(&mut self, rec: &TzFrame, out: &mut Vec<TzSample>) {
        // 5 Hz 1-pole DC blocker coefficient at 192 kHz (`1 - exp(-2π·5/192000)`).
        const DC_ALPHA_192K: f64 = 1.636_112_274_195_104e-4;
        let factor = self.l;
        let idle = self.idle_with(rec);
        let reseed = if idle {
            if self.idle_frames >= IDLE_SKIP_FRAMES {
                self.idle_skipped = true;
            } else {
                self.idle_frames += 1;
            }
            false
        } else {
            self.idle_frames = 0;
            std::mem::take(&mut self.idle_skipped)
        };
        let mut tmp = [0.0f64; 16];
        for k in 0..2 {
            let x = f64::from(rec.osc[k]) / 32768.0;
            if idle && self.idle_skipped {
                tmp = [0.0; 16];
            } else if let Some(sub) = rec.osc_4x {
                if reseed {
                    self.interp[k].hist.fill(x);
                    self.dc_4x[k] = 0.0;
                    self.hist_4x[k].fill(sub[k][0]);
                } else {
                    // Keep 48 kHz DAC interpolator warm in case the user toggles Osc 3/4 back to stock.
                    self.interp[k].push_history(x);
                }
                let mut seg = sub[k];
                let mut dc = self.dc_4x[k];
                for val in &mut seg {
                    let hp = *val - dc;
                    dc += DC_ALPHA_192K * hp;
                    *val = hp;
                }
                self.dc_4x[k] = dc;
                let mut win = [0.0f64; HB23_HIST + 4];
                win[..HB23_HIST].copy_from_slice(&self.hist_4x[k]);
                win[HB23_HIST..].copy_from_slice(&seg);
                if idle {
                    tmp = [0.0; 16];
                } else {
                    match factor {
                        2 => {
                            // 2:1 23-tap symmetric half-band decimation 192 kHz → 96 kHz
                            // (−104.7 dB stopband on 72–96 kHz, <0.0001 dB droop at 20 kHz).
                            tmp[0] = eval_hb23(&win[0..23]);
                            tmp[1] = eval_hb23(&win[2..25]);
                        }
                        4 => {
                            // Exact 1:1 192 kHz direct tap (zero resampling, zero latency).
                            tmp[..4].copy_from_slice(&seg);
                        }
                        8 => {
                            // 1:2 Catmull–Rom cubic interpolation 192 kHz → 384 kHz.
                            let w7 = &win[HB23_HIST - 3..];
                            for j in 0..4 {
                                let (p0, p1, p2, p3) = (w7[j], w7[j + 1], w7[j + 2], w7[j + 3]);
                                tmp[2 * j] = p1;
                                tmp[2 * j + 1] = catmull_rom(p0, p1, p2, p3, 0.5);
                            }
                        }
                        _ => {
                            // 1:4 Catmull–Rom cubic interpolation 192 kHz → 768 kHz.
                            let w7 = &win[HB23_HIST - 3..];
                            for j in 0..4 {
                                let (p0, p1, p2, p3) = (w7[j], w7[j + 1], w7[j + 2], w7[j + 3]);
                                tmp[4 * j] = p1;
                                tmp[4 * j + 1] = catmull_rom(p0, p1, p2, p3, 0.25);
                                tmp[4 * j + 2] = catmull_rom(p0, p1, p2, p3, 0.5);
                                tmp[4 * j + 3] = catmull_rom(p0, p1, p2, p3, 0.75);
                            }
                        }
                    }
                }
                self.hist_4x[k].copy_from_slice(&win[4..]);
            } else if idle {
                self.interp[k].push_history(x);
                tmp = [0.0; 16];
            } else {
                if reseed {
                    self.interp[k].hist.fill(x);
                }
                self.interp[k].push(x, &mut tmp[..factor]);
            }
            for (b, &v) in self.buf.iter_mut().zip(&tmp[..factor]) {
                b[k] = v;
            }
        }
        // A 12 kHz period is four frames.
        let span = 4 * factor;
        for (r, &d) in self.ramp.iter_mut().zip(&rec.depth) {
            r.set(f64::from(d) / 32768.0, span);
        }
        for (r, &d) in self.ramp_cross.iter_mut().zip(&rec.cross_dig) {
            r.set(f64::from(d) / 32768.0, span);
        }
        for (r, &d) in self.ramp_self.iter_mut().zip(&rec.self_fm) {
            r.set(f64::from(d) / 32768.0, span);
        }
        out.clear();
        for b in &self.buf {
            let mut s = TzSample {
                m: *b,
                d: [0.0; DESTS],
                cross_dig: [0.0; 2],
                self_fm: [0.0; 2],
                f0: rec.f0,
            };
            for (r, d) in self.ramp.iter_mut().zip(&mut s.d) {
                *d = r.advance();
            }
            for (r, d) in self.ramp_cross.iter_mut().zip(&mut s.cross_dig) {
                *d = r.advance();
            }
            for (r, d) in self.ramp_self.iter_mut().zip(&mut s.self_fm) {
                *d = r.advance();
            }
            out.push(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pic_patch_only_touches_stock_bytes() {
        let mut f = vec![0xFFu8; 0x8000];
        for p in DEST_PARAMS {
            f[PIC_MAX_TABLE + p] = STOCK_MAX;
        }
        for p in SEQ_DEST_PARAMS {
            f[PIC_MAX_TABLE + p] = STOCK_SEQ_MAX;
        }
        f[PIC_MAX_TABLE + 57] = 70;
        f[PIC_MAX_TABLE + 87] = 50;
        assert_eq!(patch_pic_limits(&mut f), 15 + 3);
        assert_eq!(f[PIC_MAX_TABLE + 43], MAX_DEST);
        assert_eq!(f[PIC_MAX_TABLE + 87], 50);
        assert_eq!(f[PIC_MAX_TABLE + 56], MAX_SEQ_DEST);
        assert_eq!(f[PIC_MAX_TABLE + 57], 70);
        assert_eq!(f[PIC_MAX_TABLE + 59], MAX_SEQ_DEST);
    }

    #[test]
    fn seq_mod_slot_amt_dispatch_and_isolation() {
        let image = vec![0u32; 65536];
        let mut core = Core::new(image.as_slice().try_into().expect("64K"));
        let tap = TzTap::new();
        // Force firmware_ok = GOOD for unit testing without private firmware.
        tap.check.store(GOOD, Ordering::Relaxed);
        tap.calls.store(1, Ordering::Relaxed);

        // Sequencer destination 75 (MIDI FOOT OUT) must NOT be intercepted.
        core.push_pc_stack(addr::SEQ_RETURNS[0]);
        core.regs_mut().ar = 75;
        core.regs_mut().ax0 = 0x4000;
        core.dag_mut().i[0] = 0x16D4 + 75;
        tap.dispatch(&mut core);
        assert_eq!(core.dag().i[0], 0x16D4 + 75);
        assert_eq!(tap.routed.load(Ordering::Relaxed), 0);

        // Sequencer destination 76 (MOD 1 AMT) accumulates into slot 0 and redirects to RTS.
        core.regs_mut().ar = 76;
        core.regs_mut().ax0 = 0x2000;
        core.dag_mut().i[0] = 0x16D4 + 76;
        tap.dispatch(&mut core);
        assert_eq!(core.dag().i[0], addr::DISPATCH_RTS);
        assert_eq!(tap.routed.load(Ordering::Relaxed), 1);

        // Sequencer destination 80 (MOD ALL AMT) accumulates into all 4 slots.
        core.regs_mut().ar = 80;
        core.regs_mut().ax0 = 0x1000;
        core.dag_mut().i[0] = 0x16D4 + 80;
        tap.dispatch(&mut core);
        assert_eq!(core.dag().i[0], addr::DISPATCH_RTS);
        assert_eq!(tap.routed.load(Ordering::Relaxed), 2);
        let _ = core.pop_pc_stack();

        // Swap publishes the accumulated deltas and clears the accumulators.
        tap.swap(&core);
        assert_eq!(tap.mod_amt(0), 0x3000);
        assert_eq!(tap.mod_amt(1), 0x1000);
        assert_eq!(tap.mod_amt(2), 0x1000);
        assert_eq!(tap.mod_amt(3), 0x1000);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn upsampler_ramps_depth_and_passes_dc() {
        let mut u = TzUpsampler::new(8);
        let mut out = Vec::new();
        let rec = TzFrame {
            osc: [16384, -32768],
            osc_4x: None,
            depth: [0; DESTS],
            cross_dig: [0; 2],
            self_fm: [0; 2],
            f0: [100.0, 200.0],
            sync: false,
        };
        for _ in 0..64 {
            u.frame(&rec, &mut out);
            assert!(out.iter().all(TzSample::idle), "depth 0 stays exactly 0");
        }
        let rec = TzFrame {
            depth: [32767, 0, 0, 0, -16384, 0],
            ..rec
        };
        let mut all = Vec::new();
        for _ in 0..5 {
            u.frame(&rec, &mut out);
            all.extend_from_slice(&out);
        }
        // The history was kept while idle: DC through the DAC filter at once (its
        // passband ripple: within 0.03 dB).
        assert!((all[7].m[0] / 0.5 - 1.0).abs() < 3e-3, "{:?}", all[7]);
        assert!((all[7].m[1] / -1.0 - 1.0).abs() < 3e-3, "{:?}", all[7]);
        // Linear over 32 samples, then exact.
        assert!((all[15].d[0] - 16.0 / 32.0 * 32767.0 / 32768.0).abs() < 1e-12);
        assert_eq!(all[31].d[0], 32767.0 / 32768.0);
        assert_eq!(all[39].d[4], -0.5);
        assert_eq!(all[39].d[1], 0.0);
    }

    #[test]
    fn depth_ramp_is_monotone_c1_and_linear_on_steady_ramp() {
        let mut r = DepthRamp::default();
        // Step from rest: strictly monotone smoothstep with zero overshoot.
        r.set(1.0, 16);
        let mut prev = 0.0;
        for _ in 0..16 {
            let v = r.advance();
            assert!(v >= prev && v <= 1.0, "non-monotone step: {prev} -> {v}");
            prev = v;
        }
        assert!((prev - 1.0).abs() < 1e-15);

        // Steady constant-slope ramp across periods: exact straight line (zero 12 kHz ripple).
        let mut lin = DepthRamp::default();
        lin.set(0.25, 8);
        for _ in 0..8 {
            lin.advance();
        }
        lin.set(0.50, 8);
        for step in 1..=8 {
            let v = lin.advance();
            let want = 0.25 + 0.25 * (f64::from(step) / 8.0);
            assert!((v - want).abs() < 1e-12, "step {step}: {v} vs {want}");
        }
    }

    #[test]
    fn upsampler_direct_4x_tap_blocks_dc_and_preserves_ac() {
        let mut u = TzUpsampler::new(4);
        let mut out = Vec::new();
        // Feed a pure DC offset (+0.4) plus a 1 kHz sine on osc_4x at 192 kHz for 1 s.
        let mut dc_sum = 0.0;
        let mut ac_sq = 0.0;
        let mut count = 0usize;
        for frame in 0..48_000 {
            let mut s0 = [0.0; 4];
            for (k, slot) in s0.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let n = (frame * 4 + k) as f64;
                *slot = 0.4 + 0.5 * (std::f64::consts::TAU * 1_000.0 * n / 192_000.0).sin();
            }
            let rec = TzFrame {
                osc: [0, 0],
                osc_4x: Some([s0, [0.0; 4]]),
                depth: [16384, 0, 0, 0, 0, 0],
                cross_dig: [0; 2],
                self_fm: [0; 2],
                f0: [220.0, 220.0],
                sync: false,
            };
            u.frame(&rec, &mut out);
            if frame >= 40_000 {
                for s in &out {
                    dc_sum += s.m[0];
                    ac_sq += s.m[0] * s.m[0];
                    count += 1;
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = dc_sum / count as f64;
        #[allow(clippy::cast_precision_loss)]
        let rms = (ac_sq / count as f64).sqrt();
        assert!(mean.abs() < 1e-3, "DC not blocked on osc_4x: mean={mean}");
        assert!(
            (rms - 0.5 / std::f64::consts::SQRT_2).abs() < 5e-3,
            "1 kHz AC attenuated on osc_4x: rms={rms}"
        );
    }

    #[test]
    fn dispatch_bipolar_summation_is_order_independent_and_redirects_to_rts() {
        let image = vec![0u32; 65536];
        let mut core = Core::new(image.as_slice().try_into().expect("64K"));
        let tap = TzTap::new();
        tap.check.store(GOOD, Ordering::Relaxed);
        tap.calls.store(1, Ordering::Relaxed);

        // Two large positive modulators (+25000 each) followed by a negative (-25000)
        // must sum to +25000 (not prematurely clamped to +32767 - 25000 = +7767).
        for (dest, vals) in [
            (73u16, [25_000i16, 25_000, -25_000]),
            (75u16, [25_000i16, 25_000, -25_000]),
        ] {
            for v in vals {
                core.regs_mut().ar = dest;
                #[allow(clippy::cast_sign_loss)]
                {
                    core.regs_mut().ax0 = v as u16;
                }
                core.dag_mut().i[0] = addr::DISPATCH_RTS + dest;
                tap.dispatch(&mut core);
                assert_eq!(
                    core.dag().i[0],
                    addr::DISPATCH_RTS,
                    "dest {dest} must redirect to DISPATCH_RTS"
                );
            }
        }
        tap.swap(&core);
        assert_eq!(tap.depth(4), 25_000, "FM 2->1 bipolar sum");
        assert_eq!(tap.mod_amt(0), 25_000, "MOD 1 AMT bipolar sum");
    }

    #[test]
    fn osc_freq_redirect_covers_full_4x4_matrix_and_respects_math_osc() {
        // With MathOsc ON: all 16 single-osc pairs and all 4 OSC ALL FREQ targets redirect.
        for src in 23..=26u16 {
            for dst in 1..=4u16 {
                assert_eq!(
                    osc_freq_redirect_for(src, dst, true).len(),
                    1,
                    "({src}, {dst}) with math_osc=true"
                );
            }
            assert_eq!(
                osc_freq_redirect_for(src, 5, true).len(),
                4,
                "({src}, ALL) with math_osc=true must hit all 4 oscillators"
            );
        }
        // With MathOsc OFF (STOCK Osc 3/4): digital-only targets 3 & 4 must stay on stock DSP.
        for src in 23..=26u16 {
            assert!(osc_freq_redirect_for(src, 3, false).is_empty());
            assert!(osc_freq_redirect_for(src, 4, false).is_empty());
            assert_eq!(osc_freq_redirect_for(src, 1, false).len(), 1);
            assert_eq!(osc_freq_redirect_for(src, 2, false).len(), 1);
            assert_eq!(osc_freq_redirect_for(src, 5, false).len(), 2);
        }
    }

    #[test]
    fn hb23_decimator_has_deep_stopband_and_flat_passband() {
        let mut h = [0.0f64; 23];
        h[11] = HB23_CENTER;
        for (m, &c) in HB23_ODD.iter().enumerate() {
            let off = 2 * m + 1;
            h[11 - off] = c;
            h[11 + off] = c;
        }
        let mag_db = |f: f64| -> f64 {
            let w = std::f64::consts::TAU * f / 192_000.0;
            let (mut re, mut im) = (0.0, 0.0);
            for (k, &c) in h.iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let (s, co) = (w * k as f64).sin_cos();
                re += c * co;
                im -= c * s;
            }
            20.0 * re.hypot(im).max(1e-15).log10()
        };
        let droop_20k = mag_db(20_000.0).abs();
        let stop_72_96 = (720..=960)
            .map(|i| mag_db(f64::from(i) * 100.0))
            .fold(f64::MIN, f64::max);
        assert!(droop_20k < 0.05, "20 kHz droop too large: {droop_20k} dB");
        assert!(stop_72_96 < -80.0, "stopband too shallow: {stop_72_96} dB");
    }

    #[test]
    fn try_idle_frame_skips_after_one_block_and_seeds_cleanly_on_engage() {
        let mut u = TzUpsampler::new(2);
        let idle_rec = TzFrame {
            osc: [16384, -16384],
            osc_4x: Some([[0.25; 4], [-0.25; 4]]),
            depth: [0; DESTS],
            cross_dig: [0; 2],
            self_fm: [0; 2],
            f0: [220.0, 220.0],
            sync: false,
        };
        for _ in 0..100 {
            assert!(u.try_idle_frame(&idle_rec));
        }
        assert!(u.idle_skipped, "should have entered idle skip after >1 block");
        let mut out = Vec::new();
        let active_rec = TzFrame {
            osc: [16384, -16384],
            osc_4x: None,
            depth: [32767, 0, 0, 0, 0, 0],
            cross_dig: [0; 2],
            self_fm: [0; 2],
            f0: [220.0, 220.0],
            sync: false,
        };
        u.frame(&active_rec, &mut out);
        assert!(!u.idle_skipped);
        assert!((out[1].m[0] - 0.5).abs() < 3e-3, "reseeded DC L: {out:?}");
        assert!((out[1].m[1] + 0.5).abs() < 3e-3, "reseeded DC R: {out:?}");
    }
}
