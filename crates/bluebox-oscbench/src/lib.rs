//! An open, reproducible oscillator aliasing benchmark.
//!
//! It compares the Bluebox analog oscillator (the component-level converter of
//! `bluebox-analog`, with its thru-zero FM add-on) against clean reference implementations
//! of the published band-limiting methods, under the same signals and the same metrics:
//!
//! | method | module | reference |
//! |---|---|---|
//! | trivial (naive) sampling | [`methods`] | — |
//! | 2-point polyBLEP + polyBLAMP | [`kernels::BSpline`] order 2 | Välimäki & Huovilainen, IEEE SPM 24(2), 2007; Esqueda, Välimäki & Bilbao, DAFx-16 and IEEE TSP 64(20), 2016 |
//! | 4-point B-spline polyBLEP + polyBLAMP | [`kernels::BSpline`] order 4 | Välimäki, Pekonen & Nam, JASA 131(1), 2012 |
//! | minBLEP + minBLAMP | [`kernels::MinBlep`] | Brandt, ICMC 2001 |
//! | BLIT-SWS, leaky-integrated | [`methods::blit_sws`] | Stilson & Smith, ICMC 1996 |
//! | naive oversampling 2×/4×/8× | [`methods`] + [`decimate`] | — |
//! | Bluebox | [`bluebox`] | this repository |
//!
//! # Signals ([`scenario`])
//!
//! Every method renders the same ideal waveform family (saw, pulse with time-varying
//! width, triangle) of a phase that may run backwards (linear thru-zero FM), with hard
//! sync. Competitor methods see their control inputs the way they are used in practice:
//! the phase increment is held over each sample (sampled at the sample's midpoint), the
//! pulse width is interpolated linearly between its values at the sample instants, and
//! every discontinuity (in value or slope) is located at its exact sub-sample time on that
//! per-sample-linear trajectory ([`engine`]). Bluebox gets the same modulation signals
//! through its own public inputs (see [`bluebox`]).
//!
//! # Metrics ([`spectrum`], [`nmr`])
//!
//! The 48 kHz output (decimated by a 140 dB half-band cascade where a method runs
//! oversampled) is analysed with a 2¹⁸-point Kaiser (β = 24) power spectrum. Every wanted
//! component lies on a known lattice (multiples of `f₀`, or of the greatest common divisor
//! of carrier, modulator and PWM rates), so the wanted and the aliased power are separated
//! exactly ("lattice method"):
//!
//! * total alias power in 20 Hz–20 kHz, dBc;
//! * the strongest single alias line, dBc;
//! * a simplified A-weighted noise-to-mask ratio after Lehtonen, Pekonen & Välimäki,
//!   JASA 132(4), 2012 (the simplification is documented in [`nmr`]);
//! * for modulated cases, the error of the wanted lines' magnitudes against a 64×
//!   oversampled reference render ([`spectrum::line_error_db`]), which the lattice method
//!   cannot see because such errors fold onto the lattice;
//! * CPU time per 48 kHz output sample ([`bench::cpu`]).
//!
//! Run `cargo +1.100 run --release -p bluebox-oscbench --example report -- <csv dir>`.
// DSP index arithmetic converts between sample counts and times throughout; every such
// conversion here is on values far below 2⁵², and the float-to-index ones are guarded.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    // Signal-processing notation (x, y, h, n, p, …) follows the cited papers.
    clippy::many_single_char_names
)]

pub mod bench;
pub mod bluebox;
pub mod decimate;
pub mod dsp;
pub mod engine;
pub mod kernels;
pub mod methods;
pub mod nmr;
pub mod scenario;
pub mod spectrum;

/// Output (analysis) sample rate, Hz.
pub const FS48: f64 = 48_000.0;
