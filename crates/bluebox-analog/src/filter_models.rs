//! Additional analog and physical filter topologies selectable alongside the stock
//! CEM3396 4-pole OTA-C low-pass filter.
//!
//! Two families are provided behind [`FilterType`]:
//!
//! 1. **CEM3396 Pole-Mixing Multimode** (Oberheim Xpander / Matrix-12 style) — linear
//!    combinations of the four real nonlinear CEM3396 OTA-C stage voltages `(u, v0..v3)`
//!    for High-Pass, Band-Pass, Notch, and Phaser/All-Pass responses with zero extra
//!    nonlinear solver cost.
//! 2. **Alternate ZDF Nonlinear Filter Cores** — driven by the exact same exponential
//!    cutoff current, resonance CV, audio-rate filter FM, and 2/4-pole switch:
//!    - [`FilterType::Ladder`]: 4-stage `tanh` ZDF transistor ladder (Moog-style, 12/24 dB)
//!    - [`FilterType::SemLpHp`]: Oberheim SEM 12 dB nonlinear ZDF state-variable (LP / HP)
//!    - [`FilterType::SemBpNotch`]: Oberheim SEM 12 dB nonlinear ZDF state-variable (BP / Notch)
//!    - [`FilterType::Ms20`]: Korg MS-20 / Korg35 12 dB Sallen-Key with asymmetric diode clip (HP / LP)
//!    - [`FilterType::Diode303`]: Coupled 4-stage ZDF diode ladder with HP resonance feedback (18 / 24 dB)
//!    - [`FilterType::Comb`]: Pitch-tracked fractional-delay ZDF waveguide comb resonator (Neg / Pos)
//!    - [`FilterType::Formant`]: 3-band parallel ZDF vocal formant filter morphing A→E→I→O→U

use std::f64::consts::{LN_2, PI, SQRT_2, TAU};

use crate::filter::fast_tanh;

/// Exact overflow-safe first antiderivative of `tanh(x)`: `F₁(x) = ln(cosh(x))`.
#[inline]
fn ln_cosh(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= 18.0 {
        ax - LN_2
    } else {
        ax + (-2.0 * ax).exp().ln_1p() - LN_2
    }
}

/// First-order Antiderivative Anti-Aliasing (ADAA1) state for `tanh(x)`.
///
/// Strictly bounded in `(-1, 1)` by the Mean Value Theorem (`|tanh| < 1`), smooth at
/// small `Δx` via midpoint `fast_tanh`, and unconditionally stable inside feedback loops.
#[derive(Debug, Clone, Copy, Default)]
struct TanhAdaa {
    prev_x: f64,
    prev_f1: f64,
}

impl TanhAdaa {
    #[inline]
    fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_f1 = 0.0;
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let f1 = ln_cosh(x);
        let dx = x - self.prev_x;
        let y = if dx.abs() > 1e-5 {
            (f1 - self.prev_f1) / dx
        } else {
            fast_tanh(0.5 * (x + self.prev_x))
        };
        self.prev_x = x;
        self.prev_f1 = f1;
        y
    }
}

/// Reference AC cell voltage corresponding to unit (±1.0) normalized drive at the filter
/// input (~19 mV, matching one full-scale analog oscillator at pin 15 after `in_div`).
pub(crate) const CELL_DRIVE_REF: f64 = 0.0185;

/// Selectable analog filter topology / multimode response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum FilterType {
    /// Stock CEM3396 2/4-pole low-pass (bit-identical to the hardware model).
    #[default]
    Cem3396 = 0,
    /// CEM3396 pole-mixed High-Pass (2-pole: 12 dB, 4-pole: 24 dB).
    CemHighPass = 1,
    /// CEM3396 pole-mixed Band-Pass (2-pole: 12 dB, 4-pole: 24 dB).
    CemBandPass = 2,
    /// CEM3396 pole-mixed Notch (2-pole: 12 dB notch, 4-pole: 24 dB double-notch).
    CemNotch = 3,
    /// CEM3396 pole-mixed Phaser / All-Pass (2-pole: 2-stage all-pass, 4-pole: 4-stage phaser).
    CemPhaser = 4,
    /// 4-stage `tanh` ZDF Transistor Ladder (2-pole: 12 dB, 4-pole: 24 dB).
    Ladder = 5,
    /// Oberheim SEM 12 dB nonlinear ZDF State-Variable (2-pole: LP, 4-pole: HP).
    SemLpHp = 6,
    /// Oberheim SEM 12 dB nonlinear ZDF State-Variable (2-pole: BP, 4-pole: Notch).
    SemBpNotch = 7,
    /// Korg MS-20 12 dB Sallen-Key with asymmetric diode-clipped resonance (2-pole: HP, 4-pole: LP).
    Ms20 = 8,
    /// Coupled ZDF Acid Diode Ladder with HP resonance path (2-pole: 18 dB, 4-pole: 24 dB).
    Diode303 = 9,
    /// Pitch-tracked fractional-delay waveguide Comb Resonator (2-pole: Neg, 4-pole: Pos).
    Comb = 10,
    /// 3-band parallel ZDF Vocal Formant morphing A→E→I→O→U (2-pole: Smooth, 4-pole: Deep).
    Formant = 11,
}

impl FilterType {
    /// All supported filter types in display and parameter order.
    pub const ALL: [Self; 12] = [
        Self::Cem3396,
        Self::CemHighPass,
        Self::CemBandPass,
        Self::CemNotch,
        Self::CemPhaser,
        Self::Ladder,
        Self::SemLpHp,
        Self::SemBpNotch,
        Self::Ms20,
        Self::Diode303,
        Self::Comb,
        Self::Formant,
    ];

    /// Total number of filter types.
    pub const COUNT: usize = Self::ALL.len();

    /// Decodes a raw `u8` parameter value, clamping invalid values to [`Self::Cem3396`].
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::CemHighPass,
            2 => Self::CemBandPass,
            3 => Self::CemNotch,
            4 => Self::CemPhaser,
            5 => Self::Ladder,
            6 => Self::SemLpHp,
            7 => Self::SemBpNotch,
            8 => Self::Ms20,
            9 => Self::Diode303,
            10 => Self::Comb,
            11 => Self::Formant,
            _ => Self::Cem3396,
        }
    }

    /// Whether this filter type runs on the circuit-level CEM3396 4-stage OTA-C cascade.
    #[must_use]
    pub const fn is_cem_cascade(self) -> bool {
        matches!(
            self,
            Self::Cem3396
                | Self::CemHighPass
                | Self::CemBandPass
                | Self::CemNotch
                | Self::CemPhaser
        )
    }

    /// Human-readable display name for DAW parameter lists and selectors.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cem3396 => "CEM3396 LP",
            Self::CemHighPass => "CEM High-Pass",
            Self::CemBandPass => "CEM Band-Pass",
            Self::CemNotch => "CEM Notch",
            Self::CemPhaser => "CEM Phaser",
            Self::Ladder => "Transistor Ladder",
            Self::SemLpHp => "SVF LP/HP",
            Self::SemBpNotch => "SVF BP/Notch",
            Self::Ms20 => "Sallen-Key Diode",
            Self::Diode303 => "Diode Ladder",
            Self::Comb => "Comb Resonator",
            Self::Formant => "Vocal Formant",
        }
    }

    /// Short uppercase label for compact UI chips.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Cem3396 => "CEM LP",
            Self::CemHighPass => "CEM HP",
            Self::CemBandPass => "CEM BP",
            Self::CemNotch => "CEM NOTCH",
            Self::CemPhaser => "CEM PHASER",
            Self::Ladder => "LADDER",
            Self::SemLpHp => "SVF LP/HP",
            Self::SemBpNotch => "SVF BP/NT",
            Self::Ms20 => "SALLEN-KEY",
            Self::Diode303 => "DIODE",
            Self::Comb => "COMB",
            Self::Formant => "FORMANT",
        }
    }

    /// Labels for the 2-way pole/mode switch (`[when four_pole == false, when four_pole == true]`).
    #[must_use]
    pub const fn switch_labels(self) -> [&'static str; 2] {
        match self {
            Self::Cem3396
            | Self::CemHighPass
            | Self::CemBandPass
            | Self::CemNotch
            | Self::CemPhaser
            | Self::Ladder => ["2-POLE", "4-POLE"],
            Self::SemLpHp => ["LP 12", "HP 12"],
            Self::SemBpNotch => ["BP 12", "NOTCH 12"],
            Self::Ms20 => ["HP 12", "LP 12"],
            Self::Diode303 => ["18 DB", "24 DB"],
            Self::Comb => ["NEG", "POS"],
            Self::Formant => ["SMOOTH", "DEEP"],
        }
    }

    /// Hero headline on the Filter page for `(self, four_pole)`.
    #[must_use]
    pub const fn hero_title(self, four_pole: bool) -> &'static str {
        match (self, four_pole) {
            (Self::Cem3396, false) => "LOW-PASS 12",
            (Self::Cem3396, true) => "LOW-PASS 24",
            (Self::CemHighPass, false) => "CEM HIGH-PASS 12",
            (Self::CemHighPass, true) => "CEM HIGH-PASS 24",
            (Self::CemBandPass, false) => "CEM BAND-PASS 12",
            (Self::CemBandPass, true) => "CEM BAND-PASS 24",
            (Self::CemNotch, false) => "CEM NOTCH 12",
            (Self::CemNotch, true) => "CEM NOTCH 24",
            (Self::CemPhaser, false) => "CEM ALL-PASS 2",
            (Self::CemPhaser, true) => "CEM PHASER 4",
            (Self::Ladder, false) => "LADDER 12",
            (Self::Ladder, true) => "LADDER 24",
            (Self::SemLpHp, false) => "SVF LOW-PASS",
            (Self::SemLpHp, true) => "SVF HIGH-PASS",
            (Self::SemBpNotch, false) => "SVF BAND-PASS",
            (Self::SemBpNotch, true) => "SVF NOTCH",
            (Self::Ms20, false) => "SALLEN-KEY HP",
            (Self::Ms20, true) => "SALLEN-KEY LP",
            (Self::Diode303, false) => "DIODE LADDER 18",
            (Self::Diode303, true) => "DIODE LADDER 24",
            (Self::Comb, false) => "COMB NEGATIVE",
            (Self::Comb, true) => "COMB POSITIVE",
            (Self::Formant, false) => "FORMANT VOCAL",
            (Self::Formant, true) => "FORMANT DEEP",
        }
    }

    /// Descriptive subtitle prefix on the Filter page for `(self, four_pole)`.
    #[must_use]
    pub const fn hero_subtitle(self, four_pole: bool) -> &'static str {
        match (self, four_pole) {
            (Self::Cem3396, false) => "CEM3396 · 2-POLE · 12 DB/OCT",
            (Self::Cem3396, true) => "CEM3396 · 4-POLE · 24 DB/OCT",
            (Self::CemHighPass, false) => "CEM3396 POLE-MIX · 2-POLE HP",
            (Self::CemHighPass, true) => "CEM3396 POLE-MIX · 4-POLE HP",
            (Self::CemBandPass, false) => "CEM3396 POLE-MIX · 6+6 DB BP",
            (Self::CemBandPass, true) => "CEM3396 POLE-MIX · 12+12 DB BP",
            (Self::CemNotch, false) => "CEM3396 POLE-MIX · 2-POLE NOTCH",
            (Self::CemNotch, true) => "CEM3396 POLE-MIX · 4-POLE NOTCH",
            (Self::CemPhaser, false) => "CEM3396 POLE-MIX · 2-STAGE AP",
            (Self::CemPhaser, true) => "CEM3396 POLE-MIX · 4-STAGE PHASER",
            (Self::Ladder, false) => "TRANSISTOR LADDER · 12 DB/OCT",
            (Self::Ladder, true) => "TRANSISTOR LADDER · 24 DB/OCT",
            (Self::SemLpHp, false) => "12 DB STATE-VARIABLE · LP",
            (Self::SemLpHp, true) => "12 DB STATE-VARIABLE · HP",
            (Self::SemBpNotch, false) => "12 DB STATE-VARIABLE · BP",
            (Self::SemBpNotch, true) => "12 DB STATE-VARIABLE · NOTCH",
            (Self::Ms20, false) => "SALLEN-KEY · DIODE HP",
            (Self::Ms20, true) => "SALLEN-KEY · DIODE LP",
            (Self::Diode303, false) => "COUPLED DIODE LADDER · 18 DB",
            (Self::Diode303, true) => "COUPLED DIODE LADDER · 24 DB",
            (Self::Comb, false) => "WAVEGUIDE COMB · ODD HARMONICS",
            (Self::Comb, true) => "WAVEGUIDE COMB · HARMONIC STRING",
            (Self::Formant, false) => "3-BAND VOWEL MORPH · A-E-I-O-U",
            (Self::Formant, true) => "3-BAND TALKBOX · A-E-I-O-U",
        }
    }

    /// Pole-mixing combination of CEM3396 stage voltages `[u, v0, v1, v2, v3/k4]` in cell
    /// units, given `four_pole` and the current resonance loop gain `k`.
    ///
    /// For [`Self::Cem3396`] this returns `stages[4]` verbatim (`v[3] / k4`).
    #[inline]
    #[must_use]
    pub fn mix_cem_stages(self, stages: [f64; 5], four_pole: bool, k: f64) -> f64 {
        let [s0, s1, s2, s3, s4] = stages;
        match (self, four_pole) {
            (Self::CemHighPass, true) => s0 - 4.0 * s1 + 6.0 * s2 - 4.0 * s3 + s4,
            (Self::CemHighPass, false) => s2 - 2.0 * s3 + s4,
            (Self::CemBandPass, true) => {
                // Peak gain = 1.0 at k = 0; smoothly tapers as k -> 4 so self-oscillation
                // stays matched to the stock LP4 output level.
                let gain = 4.0 / 0.5f64.mul_add(k, 1.0);
                gain * (s2 - 2.0 * s3 + s4)
            }
            (Self::CemBandPass, false) => 2.0 * (s3 - s4),
            (Self::CemNotch, true) => s0 - 4.0 * s1 + 8.0 * s2 - 8.0 * s3 + 4.0 * s4,
            (Self::CemNotch, false) => s2 - 2.0 * s3 + 2.0 * s4,
            (Self::CemPhaser, true) => {
                // Unity all-pass at k = 0; tapers as k -> 4 so self-oscillation stays
                // matched to LP4 instead of +12 dB into the output rails.
                let gain = 1.0 / 0.75f64.mul_add(k.max(0.0), 1.0);
                gain * (s0 - 4.0 * s1 + 12.0 * s2 - 16.0 * s3 + 8.0 * s4)
            }
            (Self::CemPhaser, false) => s2 - 4.0 * s3 + 4.0 * s4,
            _ => s4,
        }
    }
}

/// 5-vowel formant table `(F1, F2, F3)` in Hz and relative band gains `(A1, A2, A3)` for
/// smooth A → E → I → O → U vocal morphing.
const VOWELS: [([f64; 3], [f64; 3]); 5] = [
    ([730.0, 1090.0, 2440.0], [1.0, 0.72, 0.36]),  // A
    ([530.0, 1840.0, 2480.0], [1.0, 0.68, 0.42]),  // E
    ([270.0, 2290.0, 3010.0], [0.95, 0.65, 0.45]), // I
    ([570.0, 840.0, 2410.0], [1.0, 0.70, 0.28]),   // O
    ([300.0, 870.0, 2240.0], [1.0, 0.58, 0.24]),   // U
];

/// Pre-allocated DSP state for all alternate nonlinear filter cores + clickless live
/// crossfading + pin-15 DC tracking. Performs zero heap allocations during audio processing.
#[derive(Debug, Clone)]
pub(crate) struct AltFilterState {
    fs: f64,
    /// Slow (~3 Hz) 1-pole DC tracker for `x_in`, keeping the CEM3396 pole-mix feedback
    /// pair centered and providing DC-free AC input to alternate cores.
    dc_alpha: f64,
    pub(crate) x_dc: f64,
    dc_primed: bool,
    /// Clickless ~2 ms linear crossfade state when switching [`FilterType`] live.
    xfade_len: u32,
    xfade_rem: u32,
    xfade_from: f64,
    pub(crate) last_out: f64,
    /// Moog transistor ladder integrator states (`s[0..4]`) and previous feedback iterate.
    ladder_s: [f64; 4],
    ladder_u: f64,
    ladder_in_adaa: TanhAdaa,
    /// Oberheim SEM SVF integrator states (`ic1eq, ic2eq`).
    svf_ic1: f64,
    svf_ic2: f64,
    /// MS-20 Sallen-Key integrator states (`s1, s2`) and mode tracker.
    ms20_s: [f64; 2],
    ms20_last_fp: bool,
    ms20_in_adaa: TanhAdaa,
    /// Acid Diode Ladder (303) 4-stage states + 1-pole HP feedback state.
    diode_s: [f64; 4],
    diode_hp_s: f64,
    diode_u: f64,
    diode_hp_g: f64,
    diode_in_adaa: TanhAdaa,
    /// Pitch-tracked Comb resonator power-of-two ring buffer (allocated once in `new`).
    comb_buf: Vec<f64>,
    comb_mask: usize,
    comb_write: usize,
    comb_lp: f64,
    comb_dc: f64,
    comb_adaa: TanhAdaa,
    /// Vocal Formant 3 parallel ZDF SVF bandpass resonators (`[band][ic1, ic2]`).
    formant_ic: [[f64; 2]; 3],
    formant_adaa: TanhAdaa,
}

impl AltFilterState {
    #[must_use]
    pub(crate) fn new(fs: f64) -> Self {
        let comb_len = ((fs / 20.0).ceil() as usize)
            .next_power_of_two()
            .clamp(1024, 65536);
        let dc_alpha = 1.0 - (-TAU * 3.0 / fs).exp();
        let diode_hp_g = (PI * 120.0 / fs).tan();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let xfade_len = (0.002 * fs).round().clamp(16.0, 2048.0) as u32;
        Self {
            fs,
            dc_alpha,
            x_dc: 0.0,
            dc_primed: false,
            xfade_len,
            xfade_rem: 0,
            xfade_from: 0.0,
            last_out: 0.0,
            ladder_s: [0.0; 4],
            ladder_u: 0.0,
            ladder_in_adaa: TanhAdaa::default(),
            svf_ic1: 0.0,
            svf_ic2: 0.0,
            ms20_s: [0.0; 2],
            ms20_last_fp: true,
            ms20_in_adaa: TanhAdaa::default(),
            diode_s: [0.0; 4],
            diode_hp_s: 0.0,
            diode_u: 0.0,
            diode_hp_g,
            diode_in_adaa: TanhAdaa::default(),
            comb_buf: vec![0.0; comb_len],
            comb_mask: comb_len - 1,
            comb_write: 0,
            comb_lp: 0.0,
            comb_dc: 0.0,
            comb_adaa: TanhAdaa::default(),
            formant_ic: [[0.0; 2]; 3],
            formant_adaa: TanhAdaa::default(),
        }
    }

    /// Updates the slow pin-15 DC tracker and returns the current DC estimate.
    #[inline]
    pub(crate) fn track_dc(&mut self, x_in: f64) -> f64 {
        if !x_in.is_finite() {
            return self.x_dc;
        }
        if self.dc_primed {
            self.x_dc += self.dc_alpha * (x_in - self.x_dc);
        } else {
            self.x_dc = x_in;
            self.dc_primed = true;
        }
        self.x_dc
    }

    /// Re-seeds the DC tracker (used when leaving `Cem3396`, which bypasses `track_dc`).
    #[inline]
    pub(crate) fn seed_dc(&mut self, dc: f64) {
        if dc.is_finite() {
            self.x_dc = dc;
            self.dc_primed = true;
        } else {
            self.dc_primed = false;
        }
    }

    /// Clears the target alternate core's state and arms a 2 ms clickless crossfade from
    /// the previous filter's last output voltage.
    pub(crate) fn on_switch(&mut self, next: FilterType) {
        self.xfade_from = self.last_out;
        self.xfade_rem = self.xfade_len;
        match next {
            FilterType::Ladder => {
                self.ladder_s = [0.0; 4];
                self.ladder_u = 0.0;
                self.ladder_in_adaa.reset();
            }
            FilterType::SemLpHp | FilterType::SemBpNotch => {
                self.svf_ic1 = 0.0;
                self.svf_ic2 = 0.0;
            }
            FilterType::Ms20 => {
                self.ms20_s = [0.0; 2];
                self.ms20_in_adaa.reset();
            }
            FilterType::Diode303 => {
                self.diode_s = [0.0; 4];
                self.diode_hp_s = 0.0;
                self.diode_u = 0.0;
                self.diode_in_adaa.reset();
            }
            FilterType::Comb => {
                self.comb_buf.fill(0.0);
                self.comb_write = 0;
                self.comb_lp = 0.0;
                self.comb_dc = 0.0;
                self.comb_adaa.reset();
            }
            FilterType::Formant => {
                self.formant_ic = [[0.0; 2]; 3];
                self.formant_adaa.reset();
            }
            FilterType::Cem3396
            | FilterType::CemHighPass
            | FilterType::CemBandPass
            | FilterType::CemNotch
            | FilterType::CemPhaser => {}
        }
    }

    /// Applies the active switch crossfade (if any) and records `last_out`.
    #[inline]
    pub(crate) fn finish_out(&mut self, out: f64) -> f64 {
        let y = if self.xfade_rem > 0 {
            self.xfade_rem -= 1;
            let t = f64::from(self.xfade_rem) / f64::from(self.xfade_len);
            t.mul_add(self.xfade_from - out, out)
        } else {
            out
        };
        self.last_out = y;
        y
    }

    /// Runs the selected alternate filter core for one sample.
    ///
    /// * `x_ac`: AC input signal in cell-voltage units (`x_in - x_dc`).
    /// * `fc`: instantaneous cutoff frequency in Hz (already includes FM & tempco).
    /// * `k`: CEM3396 resonance loop gain (`0.0..~5.0`, self-oscillation at `4.0`).
    /// * `four_pole`: panel 2/4-pole (mode) switch.
    /// * `noise`: unit-variance thermal noise sample to seed clean self-oscillation.
    ///
    /// Returns the filtered AC output in cell-voltage units.
    #[inline]
    pub(crate) fn step_alt(
        &mut self,
        ty: FilterType,
        x_ac: f64,
        fc: f64,
        k: f64,
        four_pole: bool,
        noise: f64,
    ) -> f64 {
        let fc = if fc.is_finite() {
            fc.clamp(5.0, 0.45 * self.fs)
        } else {
            1_000.0
        };
        let r = if k.is_finite() {
            (k * 0.25).clamp(0.0, 1.35)
        } else {
            0.0
        };
        let x_ac = if x_ac.is_finite() { x_ac } else { 0.0 };
        let noise = if noise.is_finite() { noise } else { 0.0 };
        // Normalize cell voltage so one full-scale analog oscillator is ~±1.0 drive,
        // with tiny thermal excitation so self-oscillation always ignites cleanly.
        let x = x_ac * (1.0 / CELL_DRIVE_REF) + 1e-6 * noise;
        let y = match ty {
            FilterType::Ladder => self.step_ladder(x, fc, r, four_pole),
            FilterType::SemLpHp => self.step_sem(x, fc, r, false, four_pole),
            FilterType::SemBpNotch => self.step_sem(x, fc, r, true, four_pole),
            FilterType::Ms20 => self.step_ms20(x, fc, r, four_pole),
            FilterType::Diode303 => self.step_diode303(x, fc, r, four_pole),
            FilterType::Comb => self.step_comb(x, fc, r, four_pole),
            FilterType::Formant => self.step_formant(x, fc, r, four_pole),
            FilterType::Cem3396
            | FilterType::CemHighPass
            | FilterType::CemBandPass
            | FilterType::CemNotch
            | FilterType::CemPhaser => x,
        };
        // Safety clamp against any extreme audio-rate FM transients before mapping back
        // to cell voltage units (scrubbing any non-finite value so state cannot poison).
        let safe_y = if y.is_finite() {
            y.clamp(-8.0, 8.0)
        } else {
            0.0
        };
        safe_y * CELL_DRIVE_REF
    }

    /// 4-stage `tanh` ZDF Transistor Ladder (Moog-style): classic bass-loss resonance,
    /// warm transistor saturation, and pure sine self-oscillation at `r >= 1.0`.
    #[inline]
    fn step_ladder(&mut self, x: f64, fc: f64, r: f64, four_pole: bool) -> f64 {
        let g = (PI * fc / self.fs).tan().min(10.0);
        // Mild ADAA1 pre-shaped input drive so hot oscillators kiss ladder saturation
        // cleanly without extreme ultrasonic folding at 2× OS.
        let x_drive = (0.75 * 2.5) * self.ladder_in_adaa.step(x * (1.0 / 2.5));
        // Exact analytical 4-pole ladder threshold is k = 4.0; allow up to 4.5 for
        // sustained self-oscillation without harsh clipping.
        let k_lad = (4.0 * r).min(4.5);
        let s = self.ladder_s;

        // Solve coupled nonlinear ZDF ladder via 3 damped Newton iterations on the
        // saturated input node `u = tanh(x_drive - k_lad * y4(u))`.
        let mut u = self.ladder_u.clamp(-1.0, 1.0);
        let mut y = [0.0; 4];
        let mut converged = false;
        for _ in 0..3 {
            let mut prev_t = u;
            let mut dy_du = 1.0;
            for i in 0..4 {
                // Stage i: y_i + g * tanh(y_i) = s_i + g * prev_t
                let rhs = g.mul_add(prev_t, s[i]);
                let mut yi = rhs / (1.0 + g);
                for _ in 0..2 {
                    let ti = fast_tanh(yi);
                    let dti = ti.mul_add(-ti, 1.0);
                    let f = g.mul_add(ti, yi) - rhs;
                    let df = g.mul_add(dti, 1.0);
                    yi -= f / df;
                }
                let ti = fast_tanh(yi);
                let dti = ti.mul_add(-ti, 1.0);
                let gain_i = g / g.mul_add(dti, 1.0);
                // Chain rule: d(tanh(y_i))/d(prev_t) = dti * gain_i
                dy_du *= if i < 3 { dti * gain_i } else { gain_i };
                y[i] = yi;
                prev_t = ti;
            }
            let arg = k_lad.mul_add(-y[3], x_drive);
            let t_in = fast_tanh(arg);
            let dt_in = t_in.mul_add(-t_in, 1.0);
            let f_u = u - t_in;
            let df_u = (dt_in * k_lad).mul_add(dy_du, 1.0);
            let step = f_u / df_u;
            u = (u - step).clamp(-1.0, 1.0);
            if step.abs() < 1e-7 {
                converged = true;
                break;
            }
        }
        // If Newton exited at the iteration cap after updating `u`, recompute the forward
        // cascade at the final `u` so stage states and output stay consistent with `u`.
        if !converged {
            let mut prev_t = u;
            for i in 0..4 {
                let rhs = g.mul_add(prev_t, s[i]);
                let mut yi = rhs / (1.0 + g);
                for _ in 0..2 {
                    let ti = fast_tanh(yi);
                    let dti = ti.mul_add(-ti, 1.0);
                    let f = g.mul_add(ti, yi) - rhs;
                    let df = g.mul_add(dti, 1.0);
                    yi -= f / df;
                }
                y[i] = yi;
                prev_t = fast_tanh(yi);
            }
        }
        // Final state update using exact trapezoidal TPT rule `s_new = 2*y - s_old`.
        for i in 0..4 {
            self.ladder_s[i] = 2.0f64.mul_add(y[i], -s[i]);
        }
        self.ladder_u = u;
        let out = if four_pole { y[3] } else { y[1] };
        out * (1.0 / 0.75)
    }

    /// Oberheim SEM 12 dB nonlinear ZDF State-Variable Filter with Van der Pol cubic
    /// bandpass limiting (warm overdrive + clean sine self-oscillation above `r = 1.0`).
    #[inline]
    fn step_sem(&mut self, x: f64, fc: f64, r: f64, bp_notch: bool, alt_mode: bool) -> f64 {
        let g = (PI * fc / self.fs).tan().min(10.0);
        // Damping `k_svf = 2*(1 - r)` passes smoothly through 0 at `r = 1.0` into mild
        // negative damping (`-0.35`) stabilized by the cubic term `c_nl * v1^3`.
        let k_svf = (2.0 * (1.0 - r)).max(-0.35);
        let c_nl = 0.16;
        let a = g.mul_add(k_svf + g, 1.0); // Always > 0.96 for all g > 0, k_svf >= -0.35
        let b = g * c_nl;
        let rhs = g.mul_add(x - self.svf_ic2, self.svf_ic1);

        // Solve strictly monotone cubic `a*v1 + b*v1^3 = rhs` with cubic-aware warm start
        // and TPT state update `ic1 = 2*v1 - ic1` so residual never feeds positive cubic
        // energy back into integrator state.
        let lin = rhs / a;
        let mut v1 = if b * lin * lin > a {
            (rhs / b).cbrt()
        } else {
            lin
        };
        for _ in 0..10 {
            let v1_2 = v1 * v1;
            let f = (b * v1_2).mul_add(v1, a * v1) - rhs;
            let df = (3.0 * b).mul_add(v1_2, a);
            let step = f / df;
            v1 -= step;
            if step.abs() < 1e-9 {
                break;
            }
        }
        let v2 = g.mul_add(v1, self.svf_ic2);
        let damp = c_nl.mul_add(v1 * v1, k_svf) * v1;
        let v_hp = x - damp - v2;
        self.svf_ic1 = 2.0f64.mul_add(v1, -self.svf_ic1);
        self.svf_ic2 = 2.0f64.mul_add(v2, -self.svf_ic2);

        match (bp_notch, alt_mode) {
            (false, false) => v2,      // SEM LP 12
            (false, true) => v_hp,     // SEM HP 12
            (true, false) => v1,       // SEM BP 12
            (true, true) => v_hp + v2, // SEM Notch 12
        }
    }

    /// Korg MS-20 / Korg35 12 dB Sallen-Key filter with asymmetric diode-clipped feedback.
    /// `four_pole == false` selects High-Pass; `four_pole == true` selects Low-Pass.
    #[inline]
    fn step_ms20(&mut self, x: f64, fc: f64, r: f64, low_pass: bool) -> f64 {
        // Asymmetric diode clipper constants (zero-centered at y = 0, gritty even+odd harmonics).
        const BIAS: f64 = 0.14;
        const GAIN: f64 = 1.25;
        if low_pass != self.ms20_last_fp {
            self.ms20_s = [0.0; 2];
            self.ms20_last_fp = low_pass;
        }
        let g = (PI * fc / self.fs).tan().min(10.0);
        let cap_g = g / (1.0 + g);
        let one_m_g = 1.0 - cap_g;
        // Analytical Sallen-Key self-oscillation threshold is k = 2.0.
        let k_sk = (2.0 * r).min(2.45);
        let c_fb = cap_g * one_m_g * k_sk; // Always <= 0.25 * 2.45 = 0.6125 < 1.0
        let s1 = self.ms20_s[0];
        let s2 = self.ms20_s[1];

        let x = 2.5 * self.ms20_in_adaa.step(x * (1.0 / 2.5));
        let bias_t = fast_tanh(BIAS);
        let rhs = if low_pass {
            one_m_g * (cap_g.mul_add(x, one_m_g * s1) - s2)
        } else {
            (cap_g * one_m_g).mul_add(x - s1, one_m_g * s2)
        };

        // 1D monotone Newton on `y_bp - c_fb * diode(y_bp) = rhs` (derivative >= 0.35).
        let mut y_bp = rhs / (1.0 - c_fb * 0.85 * GAIN * (1.0 - bias_t * bias_t)).max(0.25);
        for _ in 0..4 {
            let t = fast_tanh(GAIN.mul_add(y_bp, BIAS));
            let d = 0.85 * (t - bias_t);
            let dd = 0.85 * GAIN * t.mul_add(-t, 1.0);
            let f = c_fb.mul_add(-d, y_bp) - rhs;
            let df = c_fb.mul_add(-dd, 1.0).max(0.1);
            let step = f / df;
            y_bp -= step;
            if step.abs() < 1e-8 {
                break;
            }
        }
        let fb = k_sk * 0.85 * (fast_tanh(GAIN.mul_add(y_bp, BIAS)) - bias_t);
        if low_pass {
            let y1 = cap_g.mul_add(x + fb, one_m_g * s1);
            let y2 = cap_g.mul_add(y1, one_m_g * s2);
            self.ms20_s[0] = 2.0f64.mul_add(y1, -s1);
            self.ms20_s[1] = 2.0f64.mul_add(y2, -s2);
            y2
        } else {
            let y1 = one_m_g * (x + fb - s1);
            let y2 = one_m_g * (y1 - s2);
            let lp1 = (x + fb) - y1;
            let lp2 = y1 - y2;
            self.ms20_s[0] = 2.0f64.mul_add(lp1, -s1);
            self.ms20_s[1] = 2.0f64.mul_add(lp2, -s2);
            y2
        }
    }

    /// Coupled 4-stage ZDF Diode Ladder (TB-303 style) with ~120 Hz HP feedback path.
    /// `four_pole == false` taps 18 dB (stage 3); `four_pole == true` taps 24 dB (stage 4).
    #[inline]
    fn step_diode303(&mut self, x: f64, fc: f64, r: f64, four_pole: bool) -> f64 {
        // Scale pole by √2 so the coupled ladder's resonant frequency (ω / √2) tracks `fc`.
        let fc_eff = (fc * SQRT_2).min(0.45 * self.fs);
        let g = (PI * fc_eff / self.fs).tan().min(10.0);
        let half_g = 0.5 * g;
        let s = self.diode_s;

        // Backward reduction of the 4 bidirectionally coupled stages (exact O(4) ZDF).
        let inv4 = 1.0 / (1.0 + g);
        let g4 = g * inv4;
        let s4 = s[3] * inv4;

        let inv3 = 1.0 / half_g.mul_add(-g4, 1.0 + g);
        let g3 = half_g * inv3;
        let s3 = half_g.mul_add(s4, s[2]) * inv3;

        let inv2 = 1.0 / half_g.mul_add(-g3, 1.0 + g);
        let g2 = half_g * inv2;
        let s2 = half_g.mul_add(s3, s[1]) * inv2;

        let inv1 = 1.0 / half_g.mul_add(-g2, 1.0 + g);
        let g1 = half_g * inv1;
        let s1 = half_g.mul_add(s2, s[0]) * inv1;

        let g_tot = g1 * g2 * g3 * g4;
        let s_tot = g4.mul_add(g3.mul_add(g2.mul_add(s1, s2), s3), s4);

        // Analytical self-oscillation threshold of the coupled diode ladder is k = 17.0.
        let k_diode = (17.0 * r).min(18.8);
        let g_hp = 1.0 / (1.0 + self.diode_hp_g);
        let x_drive = (0.85 * 2.5) * self.diode_in_adaa.step(x * (1.0 / 2.5));

        // 1D monotone Newton on `u = tanh(x_drive - k_diode * tanh(hp(y4(u))))`.
        let mut u = self.diode_u.clamp(-1.0, 1.0);
        for _ in 0..4 {
            let y4 = g_tot.mul_add(u, s_tot);
            let y_hp = g_hp * (y4 - self.diode_hp_s);
            let t_fb = fast_tanh(y_hp);
            let dt_fb = t_fb.mul_add(-t_fb, 1.0);
            let arg = k_diode.mul_add(-t_fb, x_drive);
            let t_in = fast_tanh(arg);
            let dt_in = t_in.mul_add(-t_in, 1.0);
            let f = u - t_in;
            let df = (dt_in * k_diode * dt_fb * g_hp).mul_add(g_tot, 1.0);
            let step = f / df;
            u = (u - step).clamp(-1.0, 1.0);
            if step.abs() < 1e-8 {
                break;
            }
        }
        self.diode_u = u;

        // Forward substitution to recover all 4 stage voltages.
        let y1 = g1.mul_add(u, s1);
        let y2 = g2.mul_add(y1, s2);
        let y3 = g3.mul_add(y2, s3);
        let y4 = g4.mul_add(y3, s4);

        self.diode_s[0] = 2.0f64.mul_add(y1, -s[0]);
        self.diode_s[1] = 2.0f64.mul_add(y2, -s[1]);
        self.diode_s[2] = 2.0f64.mul_add(y3, -s[2]);
        self.diode_s[3] = 2.0f64.mul_add(y4, -s[3]);

        let y_hp = g_hp * (y4 - self.diode_hp_s);
        let y_lp_fb = y4 - y_hp;
        self.diode_hp_s = 2.0f64.mul_add(y_lp_fb, -self.diode_hp_s);

        // Compensate passband attenuation only on the >120 Hz band that actually passes
        // through the negative-feedback HPF; sub-120 Hz bass (`y_lp_fb`) bypasses the
        // feedback loop and stays at exact unity without slamming the output rails.
        let comp = 0.55f64.mul_add(k_diode, 1.0);
        let tap = if four_pole { y4 } else { y3 };
        let tap_hp = tap - y_lp_fb;
        comp.mul_add(tap_hp, y_lp_fb) * (1.0 / 0.85)
    }

    /// Pitch-tracked fractional-delay waveguide Comb Resonator with Hermite interpolation,
    /// HF damping, and soft saturation. `four_pole`: positive (harmonic) vs negative (odd).
    #[inline]
    fn step_comb(&mut self, x: f64, fc: f64, r: f64, positive: bool) -> f64 {
        // Sample-rate-invariant 1-pole HF damping (~12 kHz) and its DC group delay.
        let damp_a = 1.0 - (-TAU * 12_000.0 / self.fs).exp();
        let lp_delay = (1.0 - damp_a) / damp_a;
        let max_d = (self.comb_buf.len() - 4) as f64;
        // Negative comb resonates at f = 1/(2D), so halve delay to match musical pitch `fc`.
        // Subtract the loop damping filter's group delay so resonance tracks `fc` in tune.
        let target_d = if positive {
            self.fs / fc - lp_delay
        } else {
            0.5 * self.fs / fc - lp_delay
        };
        let d = target_d.clamp(2.0, max_d);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let di = (d.floor() as usize).max(2);
        let frac = d - d.floor();
        let mask = self.comb_mask;
        let w = self.comb_write;
        let ym1 = self.comb_buf[w.wrapping_sub(di - 1) & mask];
        let y0 = self.comb_buf[w.wrapping_sub(di) & mask];
        let y1 = self.comb_buf[w.wrapping_sub(di + 1) & mask];
        let y2 = self.comb_buf[w.wrapping_sub(di + 2) & mask];
        // 4-point Catmull-Rom / Hermite cubic interpolation (smooth pitch modulation).
        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        let delayed = frac.mul_add(frac.mul_add(frac.mul_add(c3, c2), c1), c0);

        self.comb_lp += damp_a * (delayed - self.comb_lp);
        // Very slow DC blocker inside the feedback loop prevents DC runaway at high fb.
        self.comb_dc += self.dc_alpha * (self.comb_lp - self.comb_dc);
        let fb_sig = self.comb_lp - self.comb_dc;

        // Smooth feedback curve: usable metallic color at low reso, sustained ring at high.
        let fb_mag = (0.975 * (1.0 - (-2.8 * r).exp())).min(0.988);
        let fb = if positive { fb_mag } else { -fb_mag };
        let drive = fb.mul_add(fb_sig, 0.55 * x);
        let loop_val = 2.2 * self.comb_adaa.step(drive * (1.0 / 2.2));
        self.comb_buf[w] = loop_val;
        self.comb_write = (w + 1) & mask;
        loop_val
    }

    /// 3-band parallel ZDF Vocal Formant filter smoothly morphing `A → E → I → O → U`
    /// across the cutoff sweep. `four_pole`: deeper/narrower talkbox Q.
    #[inline]
    fn step_formant(&mut self, x: f64, fc: f64, r: f64, deep: bool) -> f64 {
        // Map cutoff logarithmically across 5 vowels (80 Hz -> A, ~20 kHz -> U).
        let pos = ((fc / 80.0).log2() * (4.0 / 8.0)).clamp(0.0, 4.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let idx = (pos.floor() as usize).min(3);
        let frac = pos - (idx as f64);
        let (f_a, a_a) = VOWELS[idx];
        let (f_b, a_b) = VOWELS[idx + 1];

        let q_base = if deep { 9.0 } else { 4.5 };
        let q = (q_base + (if deep { 18.0 } else { 11.0 }) * r.min(1.1)).clamp(3.0, 28.0);
        let inv_q = 1.0 / q;
        let x_sat = 1.6 * self.formant_adaa.step(x * (1.0 / 1.6));
        let mut sum = 0.0;
        for b in 0..3 {
            // Log-frequency interpolation between adjacent vowels keeps pitch sweeps smooth.
            let fb = (f_a[b] * (f_b[b] / f_a[b]).powf(frac)).clamp(60.0, 0.42 * self.fs);
            let ab = a_a[b] + frac * (a_b[b] - a_a[b]);
            let g = (PI * fb / self.fs).tan().min(10.0);
            let a1 = 1.0 / g.mul_add(g + inv_q, 1.0);
            let a2 = g * a1;
            let a3 = g * a2;
            let ic1 = self.formant_ic[b][0];
            let ic2 = self.formant_ic[b][1];
            let v3 = x_sat - ic2;
            let v1 = a1.mul_add(ic1, a2 * v3);
            let v2 = a2.mul_add(ic1, a3.mul_add(v3, ic2));
            self.formant_ic[b][0] = 2.0f64.mul_add(v1, -ic1);
            self.formant_ic[b][1] = 2.0f64.mul_add(v2, -ic2);
            // Multiply by `inv_q` so peak bandpass gain stays constant (unity) as Q rises,
            // plus a gentle vocal boost so level matches the stock filter.
            let presence = if deep && b > 0 { 1.35 } else { 1.0 };
            sum += ab * presence * (v1 * inv_q);
        }
        // Blend a touch of dry warmth in Smooth mode; pure sculpted formants in Deep mode.
        if deep {
            1.45 * sum
        } else {
            0.03f64.mul_add(x_sat, 1.35 * sum)
        }
    }
}
