//! Component-level physical model of the instrument's analog voices.
//!
//! Each of the two voices is a Curtis-class voice chip (pin-compatible with the Alfa
//! AS3397, a descendant of the CEM3396) plus the parts the board hangs on it. The model
//! works at the level of devices and nodes — junction equations, capacitor charge,
//! op-amp poles and slew, resistor and shot noise, component tolerances, temperature —
//! not at the level of idealised oscillators and filters.
//!
//! ```text
//!  DSP timer ──8.2k──► 2N3904 reset ─┐       DSP flag ─► 2N3904 range switch (22 k)
//!                                    ▼                          │
//!  WS_A ─► V/I ─► mirror ─► C_T (10 nF) ── shaper (saw/tri) ─┐  ▼ R_T 100 k
//!  PW_A ─────────────────────────► comparator (pulse) ───────┤
//!  WSEL ─► four-level wave select;  BAL ─► A/B balance VCA ──┤ mix ─► pin 15
//!  DAC2 recon. filter ──────────────────────── 47 k ─────────┘          │
//!  FREQ, RES, MOD ─► expo + resonance ─► 4 × OTA-C cells (33n, 33n, 33n, 470p)
//!      port pin ─1.5k─► 2N3904 switches on C_A, C_B (2/4 pole)          │
//!      FILT OUT ─► 10 µF ─► 4.7 k ─► gain-set input ─► linear VCA (GAIN) ─► pan
//!      VCA_L ─► TLC2272 I/V (8.2 k ∥ 150 p, +in at codec FILTR) ─► unity inverter
//!            ─► 237 Ω / 100 p / 1 n network ─► codec ADC1 (differential)
//!      I/V outputs of both voices ─► 100 k each ─► LMV331 (2 M hysteresis) ─► DSP TMR2
//! ```
//!
//! # Blocks and the evidence for each topology
//!
//! * [`dco`] — waveform converter. The CEM3396 data sheet documents a linear
//!   voltage-to-current converter (`I = V_WS/R_T`), a current mirror charging the
//!   external timing capacitor, an *external* reset transistor driven by the
//!   controller, a shaper that rises to 5/24 V_CC and falls to zero at 5/12 V_CC (saw
//!   below 2.5 V, triangle above), and a pulse comparator `v_CT < V_PW`; it also
//!   recommends switching R_T for range, which is what the instrument's second 22 k with
//!   its transistor does. The reset 2N3904 is a full Gummel–Poon device (charge storage,
//!   saturation, base drive from 3.3 V through 8.2 k), so reset depth, V_CE(sat) floor
//!   and recovery come out of the device equations.
//! * [`filter`] — four OTA-C ("ΔGm") cells with one exponential generator, a
//!   resonance VCA with input-level compensation, and the external pole capacitors
//!   (see the module for the evidence: uncompensated kT/q scale tempco, ~30 mV cell
//!   signal level, the 1/70 last capacitor read as a ×70 last stage).
//! * [`vca`] — the coupling network into the current-mode gain-set input, the linear
//!   VCA (90 dB cut-off, linear law to 4.5 V, current gain 0.5 at full control),
//!   control feedthrough, and the pan stage; by default ([`vca::Headroom::Analog`],
//!   an "extended headroom" re-staging) a soft, oversampled output limit that keeps a hot voice
//!   below the codec's full scale, with the stock hard clip at ADC1 still selectable.
//! * [`output`] — the I/V converter and inverter with single-pole, slew-limited,
//!   rail-limited TLC2272 models and the ADC input RC network, solved exactly (matrix
//!   exponential, first-order hold) while linear and with an implicit nonlinear
//!   fallback when slewing or clipping.
//! * [`cv`] — per-pin input currents (bias, voltage dependence, ESD clamps) so a board
//!   model can compute sample-and-hold droop.
//! * [`comparator`] — the LMV331 autotune comparator with its hysteresis network,
//!   offset, bias current, noise and overdrive-dependent delay, producing time-stamped
//!   edges.
//! * [`voice`] / [`board`] — one voice, and two voices on shared rails with the
//!   comparator.
//!
//! # Numerics
//!
//! * In a voice, oscillators 1 and 2 run on the CB-SPMP v3 engine
//!   (<https://github.com/zerosize-audio/cb-spmp>, [`osc`]): each voice sample is one
//!   engine tick, over which the phase is a collocation polynomial (CB-SPMP's
//!   four-voice `Clock`, four samples at once, or its Gauss–Legendre collocation network when self modulation or the
//!   cross path between the two oscillators makes the rate depend on the outputs). The
//!   timing capacitor's ramp (with the mirror's Early effect) is a function of the phase;
//!   every event (wrap, timer reset, hard sync, shaper corner, pulse edge against a
//!   pulse-width level moving linearly over the sample) is located on that polynomial,
//!   and the 16 Legendre moments of the exact piecewise waveform go through the v3
//!   projection ring (a 32-tick Kaiser-windowed sinc), which band-limits it with a delay
//!   of [`osc::OSC_DELAY`] samples. In the voice the timer reset is an instant reset to
//!   0 V held for the timer pulse; the transistor-level discharge below is kept in
//!   [`dco::WaveConverter`] (component tests and the converter API) but no longer shapes
//!   the voice's waveform.
//! * [`dco::WaveConverter`] integrates the timing capacitor in closed form while the
//!   reset transistor is off (exact charge balance with the mirror's Early effect and
//!   the reset transistor's collector junction); breakpoints of the shaper and pulse
//!   comparator are located analytically. A reset (rising timer edge to a fixed hand-off
//!   2 µs after the falling edge) is a pure function of the capacitor voltage, the
//!   charging current and the pulse width. It is taken from lazily built, process-wide
//!   tables of converged Radau IIA (order 5) integrations of the charge-form Gummel–Poon
//!   equations, interpolated by tensor Chebyshev series, so the result is converged
//!   (below −170 dBFS at ADC1 against the integrations, which agree among themselves
//!   to −150…−178 dBFS) and a smooth function of every input and parameter. Resets
//!   outside the tables fall back to the same integrator. The depletion charges use a
//!   smooth (analytic) continuation into forward bias instead of SPICE's kinked one.
//! * The mixer output's path to pin 15 is band-limited at 60 kHz (fourth-order
//!   Butterworth, [`voice::MIX_BANDWIDTH_HZ`]), so the waveform's ultrasonic content does not
//!   intermodulate in the filter cells into products above the model's Nyquist
//!   frequency, which would fold into the audio band.
//! * The filter is advanced with a stiffness-adaptive θ-method (trapezoidal where the
//!   cell pole is below the sample rate, tending to backward Euler for the stiff
//!   floating-capacitor cells of 2-pole mode) and Newton on the whole resonance loop,
//!   resolved in O(N) per iteration with the exact device Jacobian.
//! * Noise is generated from seeded, named streams (xoshiro256++, ziggurat Gaussian), so
//!   enabling noise never changes the drawn components.
//!
//! The default internal rate is 8 × 48 kHz = 384 kHz, matching the codec model's
//! analog streams.
//!
//! # Example
//!
//! ```
//! use bluebox_analog::board::{AnalogBoard, BoardOutput, BoardParams};
//! use bluebox_analog::comparator::LogicEdge;
//! use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
//!
//! let mut board = AnalogBoard::new(BoardParams { seed: 1, ..BoardParams::default() });
//! // 2 µs reset pulses every 2 ms (500 Hz) inside this 10 ms block.
//! let resets: Vec<LogicEdge> = (0..5)
//!     .flat_map(|k| {
//!         let t = 0.001 + 0.002 * f64::from(k);
//!         [LogicEdge::new(t, true), LogicEdge::new(t + 2e-6, false)]
//!     })
//!     .collect();
//! let left = VoiceInputs {
//!     cv: CvInputs {
//!         wave_shape_a: Signal::Const(2.5), // 5 V·100 k·10 nF·500 Hz: triangle
//!         wave_select: Signal::Const(4.0),  // converter A only
//!         balance: Signal::Const(5.0),
//!         frequency: Signal::Const(3.0),
//!         gain: Signal::Const(4.0),
//!         ..CvInputs::stock()
//!     },
//!     reset: &resets,
//!     ..VoiceInputs::default()
//! };
//! let right = VoiceInputs::default();
//! let mut out = BoardOutput::default();
//! board.process(3840, [&left, &right], &mut out, None);
//! assert_eq!(out.adc1.len(), 3840);
//! assert!(out.adc1.iter().all(|s| s[0].is_finite() && s[1].is_finite()));
//! ```
//!
//! # Sources
//!
//! Public data sheets only: Curtis CEM3396, CEM3394 and CEM3379; Alfa AS3397; Fairchild
//! / ON 2N3904 (SPICE model); TI TLC2272, LMV331, OP275; Analog Devices AD1836. Board
//! component values and connections are encoded in the code where they are used.
//! Every inference beyond those sources is marked `ASSUMPTION:` in the code.
//!
//! # Open questions (ranked by audible impact)
//!
//! 1. **Mixer and VCA level plan.** The full-scale level of the internal mix at the
//!    filter input (0.35 V at pin 15 for a 0→1 waveform, AS3397: ±150–200 mV), the
//!    filter-output swing (2.6 V p-p, read from the CEM3396's gain-set DC levels) and the
//!    gain-set input's on-chip resistance (≈2.8 k) are inferred from the AS3397 / CEM3396
//!    figures; the VCA core's current gain at full control (0.5) is not given anywhere
//!    and is set from the firmware's own operating points. What is known: the AS3397's
//!    two figures (±150 µA at 4.7 k, ±400 µA at 0 Ω) fix the resistance and the product
//!    swing × gain (1.13 V), not the two factors; the instrument's return path (8.2 k I/V,
//!    unity inverter, differential) puts ±188 µA at the codec's full scale; and a
//!    full-level pulse through the filter at mid resonance rings ≈ +5 dB above its
//!    unresonated swing (a linear-filter property; the data sheets' "constant output vs
//!    resonance" holds for the pass band, which the model keeps). With unity gain the
//!    factory programs overloaded ADC1 by up to 5 dB (bank 1 program 1: ±5.4 V); with
//!    0.5 the hottest of bank 1 programs 1–8 peaks at −0.4 dBFS. Open: whether the
//!    swing, the resistance or the gain carries the factor (the same output level either
//!    way, but a different VCA input current and so a different VCA distortion), the
//!    gain's spread. The DAC2 path's level follows the AS3397's "±1 V through 47 k gives
//!    ±80 µA at the output", the firmware's level plan and the factory programs' balance
//!    rather than the data sheet's "800 Ohm" mix source ([`filter::R_MIX_SOURCE`]). The balance
//!    input's law (here exponential, 80 dB at ±2 V) sets the analog oscillator level
//!    knob: the firmware maps level 0–100 linearly to −2.93..+2.05 V, so level 39 is
//!    ≈ −40 dB and levels above ≈ 70 are within 1 dB of full; a linear crossfade between
//!    ±2 V would make level 39 −12 dB instead.
//! 2. **Filter cell topology.** Plain bipolar pairs with a ×70 last stage reproduce the
//!    data-sheet levels, tempco and gain-set DC; a linearised or ladder-like cell would
//!    change the overdrive character. The last cell's compliance (≈ 0.8 V above the
//!    negative supply) is assumed. The [`filter::Cell`] trait makes the law
//!    swappable.
//! 3. **Resonance law and limiting.** Onset voltage, the softness of the feedback
//!    limiter (here a differential pair with a 2 V_T range) and the exact
//!    input-compensation ratio set the self-oscillation amplitude and the "bass loss"
//!    with resonance.
//! 4. **Triangle/saw amplitude above ~2 kHz.** With a 10 nF timing capacitor and
//!    `V_WS ≤ 5 V`, the ramp cannot reach 2.5 V above ≈ 2.2 kHz in the high range, so
//!    the saw shrinks; how the firmware handles this (wave-shape CV scaling) decides the
//!    upper-register timbre.
//! 5. **Wave-select feedthrough and pulse amplitude.** Typical figures only; affect DC
//!    shifts and pulse-vs-ramp balance.
//! 6. **VCA toe and pan centre.** The 0.30 V onset and softness are drawn around a
//!    plausible design value; they matter for slow fades.
//! 7. **Thermal constants.** θJA 60 K/W and τ 60 s are assumed; they govern warm-up
//!    drift of the uncompensated filter (≈ 0.25 octave over the first minutes).
//! 8. **Filter FM.** "2.0× at 4.5 V" is read as ±1 octave at the expo input, driven by
//!    converter A's slope.
//! 9. **Pin currents** of the resonance input (unspecified) and the buffers' voltage
//!    dependence.
//! 10. **Reset modelling choices.** The reset tables assume the base charge follows
//!     the base resistor quasi-statically once the transistor is off (a ≈10 ps lag,
//!     far below any audible effect), and the forward-bias depletion continuation is
//!     smoothed over 25 mV (SPICE's linear continuation has a kink there). The first
//!     reset at a new pulse width, temperature or unit builds a table cell (≈ 0.1–0.3 s
//!     on all cores); the tables cover capacitor voltages of 0.2–7.6 V, charging
//!     currents up to 0.6 mA and pulses long enough to complete the discharge.
//!     Whether the real reset pulse (2 µs in play, 3 µs during the factory
//!     calibration) and the timer pin's drive match the model is unverified.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    // Physics notation (V_T, I_C, C_T, …) in prose is not code.
    clippy::doc_markdown
)]

pub mod bjt;
pub mod board;
pub mod comparator;
pub mod cv;
pub mod dco;
pub mod filter;
pub mod filter_models;
pub mod linalg;
pub mod osc;
pub mod output;
pub mod phase_reset;
pub mod physics;
pub mod precision;
pub mod reset;
pub mod reset_table;
pub mod rng;
pub mod signal;
pub mod tolerance;
pub mod tzfm;
pub mod vca;
pub mod vca_gate;
pub mod voice;
