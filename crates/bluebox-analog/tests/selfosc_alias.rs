//! Self-oscillation across the cutoff range is alias-free: the filter (bare-pair cells,
//! resonance pair, last-cell compliance limit) through the VCA (soft output limit or
//! stock staging) and the return path, at 8 × 48 kHz, decimated to 48 kHz with the
//! codec's own ADC filter, puts no more than −90 dBc between the harmonics of the
//! oscillation (the lattice method of the alias audit), up to and beyond 20 kHz.
//!
//! The chain is driven as the instrument runs it with the oscillators off: the pin-15
//! DC of converter B's parked pulse, RES +5 V, 4-pole, VCA fully open.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

mod common;

use ad1836::dsp::{Decimator, Oversampling};
use bluebox_analog::filter::Filter;
use bluebox_analog::output::OutputStage;
use bluebox_analog::physics::T_REF_CURTIS;
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::vca::{Headroom, Vca};
use bluebox_analog::voice::{Supplies, VoiceComponents};
use common::FS;
use common::lattice::{power_spectrum, split};
use std::fmt::Write as _;

/// The FM-amount pin at the firmware's "off" level.
const MOD_OFF: f64 = -0.234;
/// Pin-15 DC with both oscillator levels at 0 (converter B's pulse parked on).
const V15_OSC_OFF: f64 = 0.35;
/// VCA CV at level 100.
const V_GAIN: f64 = 4.97;
/// Analysis length at 48 kHz.
const N48: usize = 1 << 14;

/// One unit's chain: (fundamental Hz, filter-output rms V, filter-pin alias dBc, ADC1
/// alias dBc, ADC1 worst alias line dBc).
fn run(seed: u64, headroom: Headroom, v_freq: f64) -> (f64, f64, f64, f64, f64) {
    let comp = VoiceComponents::draw(seed, Tolerances::typical(), Supplies::NOMINAL);
    let mut f = Filter::new(comp.filter, FS, T_REF_CURTIS, T_REF_CURTIS, false);
    let mut vca = Vca::new(comp.vca, FS, T_REF_CURTIS, false);
    vca.set_headroom(headroom);
    let mut out = OutputStage::new(comp.output, FS, T_REF_CURTIS, None);
    let settle = (0.12 * FS) as usize;
    let n = N48 * 8;
    // The decimator's own delay and settling, ahead of the analysed block.
    let pre = 4096;
    let (mut pin, mut adc) = (Vec::with_capacity(n), Vec::with_capacity(n + pre));
    let mut dec = [
        Decimator::new(Oversampling::X8),
        Decimator::new(Oversampling::X8),
    ];
    let (mut pin48, mut adc48) = (Vec::new(), Vec::new());
    for i in 0..settle + n {
        let kick = if i < 40 { 0.05 } else { 0.0 };
        let y = f.step(
            V15_OSC_OFF + kick,
            v_freq,
            5.0,
            MOD_OFF,
            0.0,
            true,
            [0.0; 4],
        );
        let o = vca.step(y, V_GAIN, 0.0, 0.0);
        let a = out.step(-o.left).adc_diff;
        if i + pre >= settle {
            if let Some(v) = dec[0].push(y) {
                pin48.push(v);
            }
            if let Some(v) = dec[1].push(a) {
                adc48.push(v);
            }
        }
        if i >= settle {
            pin.push(y);
            adc.push(a);
        }
    }
    let f0 = frequency(&pin);
    let alias = |x: &[f64], x48: &[f64]| {
        let rms = common::ac_rms(x);
        let p = power_spectrum(&x48[x48.len() - N48..]);
        let mut s = split(&p, 48_000.0, f0.max(1.0), 20.0, 20_000.0);
        // Re the fundamental's power before decimation (it may lie above 20 kHz).
        s.wanted = rms * rms;
        (rms, s.alias_dbc(), s.worst_dbc())
    };
    let (rms, pin_alias, _) = alias(&pin, &pin48);
    let (_, adc_alias, adc_worst) = alias(&adc, &adc48);
    (f0, rms, pin_alias, adc_alias, adc_worst)
}

/// Mean frequency from the mean crossings.
fn frequency(x: &[f64]) -> f64 {
    let m = common::mean(x);
    let c: Vec<f64> = x
        .windows(2)
        .enumerate()
        .filter(|(_, w)| w[0] < m && w[1] >= m)
        .map(|(i, w)| i as f64 + (m - w[0]) / (w[1] - w[0]))
        .collect();
    match c.as_slice() {
        [first, .., last] => (c.len() - 1) as f64 * FS / (last - first),
        _ => 0.0,
    }
}

#[test]
fn self_oscillation_is_alias_free_across_the_range() {
    let mut log = String::new();
    let mut top: f64 = 0.0;
    for (seed, headroom) in [
        (1, Headroom::Analog),
        (4, Headroom::Analog),
        (1, Headroom::Stock),
    ] {
        for v_freq in [2.0, 0.0, -1.0, -1.5, -1.8, -2.0, -2.1, -2.2, -2.3, -2.5] {
            let (f0, rms, pin, adc, worst) = run(seed, headroom, v_freq);
            writeln!(
                log,
                "seed {seed} {headroom:?} FREQ {v_freq:+.2} V: {f0:8.1} Hz, {rms:.2} V rms; \
                 alias at the pin {pin:7.1} dBc, at ADC1 {adc:7.1} dBc (worst line {worst:7.1})"
            )
            .unwrap();
            if rms < 0.2 {
                // Above the oscillation range (the top of the clamp, for some units).
                continue;
            }
            top = top.max(f0);
            assert!(pin < -90.0 && adc < -90.0, "{log}");
        }
    }
    eprint!("{log}");
    assert!(top > 25_000.0, "{log}");
}
