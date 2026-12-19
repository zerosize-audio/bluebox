//! Adapter: the Bluebox analog voice driven through its public API on a [`Scenario`].
//!
//! The output is the voice's `mix` probe — converter A's waveform after the
//! continuous-time anti-aliasing kernel (default `CubicSf3`) at the internal rate,
//! before the mixer band limit, filter and VCA — as in the alias audit
//! (`bluebox-analog/tests/alias_bench.rs`). Settings: nominal tolerances, noise and
//! self-heating off, `Precision::Reference`, the **ideal** TZFM core (a pure phase
//! oscillator; the drawn circuit core measures within 0.5 dB of it).
//!
//! How the scenario's signals reach the voice:
//!
//! * pitch: `WS_A` set for the converter's span at `f₀`, the DSP timer's 2 µs reset pulses
//!   once per period (high range);
//! * saw: wave select 4, 2.5 V span; triangle: 5 V span; pulse: wave select 2, the PW
//!   level `w·span` (PWM: the width at each sample's **midpoint, held** over the sample —
//!   the voice takes one PW value per sample);
//! * TZFM: the add-on (thru-zero on, depth `I/4`) with the sine modulator presented once
//!   per sample as its value at the **sample's end** (the add-on interpolates the rate
//!   linearly between those knots), `f₀` given explicitly;
//! * hard sync without FM: stock timer sync (the slave timer restarts at every master
//!   instant); with FM: the add-on's sync input (phase to 0, or to 1 for a negative rate).

use std::f64::consts::TAU;

use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::precision::Precision;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::tolerance::Tolerances;
use bluebox_analog::tzfm::{Modulator, TzCore, TzfmConfig, TzfmInputs, TzfmParams};
use bluebox_analog::voice::{Probes, Thermal, Voice, VoiceOutput, VoiceParams};

use crate::FS48;
use crate::scenario::{MASTER_PHASE0, SLAVE_PHASE0, Scenario, Wave, Width};

/// The add-on's depth law `f = f₀(1 + 4·depth·m)` (`bluebox_analog::tzfm`).
pub const DEPTH_LAW: f64 = 4.0;

/// Waveform span at the CT pin, V.
const fn span(w: Wave) -> f64 {
    match w {
        Wave::Saw | Wave::Pulse => 2.5,
        Wave::Tri => 5.0,
    }
}

/// A Bluebox voice set up for the benchmark at `os × 48 kHz` (with the add-on if `tz`).
#[must_use]
pub fn voice(os: usize, tz: bool) -> Voice {
    let mut v = Voice::new(VoiceParams {
        seed: 3,
        tolerances: Tolerances::nominal(),
        sample_rate_hz: FS48 * os as f64,
        noise: false,
        thermal: Thermal::off(),
        precision: Precision::Reference,
        ..VoiceParams::default()
    });
    if tz {
        v.set_tzfm(Some(TzfmConfig {
            core: TzCore::Ideal,
            params: TzfmParams::ideal(),
            thru_zero: true,
        }));
    }
    v
}

/// The DSP timer's reset pulses (`2 µs`) and, for the add-on's sync input, the master
/// instants, up to `t_end`.
fn schedule(s: &Scenario, t_end: f64) -> (Vec<LogicEdge>, Vec<f64>) {
    let pulse = 2e-6;
    // First timer reset where the slave phase reaches 1.
    let t_first = (1.0 - SLAVE_PHASE0) / s.f0;
    let mut resets = Vec::new();
    let mut masters = Vec::new();
    let mut push = |t: f64| {
        resets.push(LogicEdge::new(t, true));
        resets.push(LogicEdge::new(t + pulse, false));
    };
    let first_master = s.master.map(|m| (1.0 - MASTER_PHASE0) / m);
    match (s.master, first_master, s.fm) {
        (Some(fm), Some(mut tm), None) => {
            // Stock timer sync: the slave's timer restarts at every master instant.
            let mut t = t_first;
            while t < tm && t + pulse < t_end {
                push(t);
                t += 1.0 / s.f0;
            }
            while tm < t_end {
                let next = tm + 1.0 / fm;
                let mut t = tm;
                while t < next - 2.0 * pulse && t + pulse < t_end {
                    push(t);
                    t += 1.0 / s.f0;
                }
                tm = next;
            }
        }
        (m, t0, _) => {
            let mut t = t_first;
            while t + pulse < t_end {
                push(t);
                t += 1.0 / s.f0;
            }
            if let (Some(fm), Some(mut tm)) = (m, t0) {
                while tm < t_end {
                    masters.push(tm);
                    tm += 1.0 / fm;
                }
            }
        }
    }
    (resets, masters)
}

/// Renders `n` samples of the `mix` probe at `os × 48 kHz`.
#[must_use]
pub fn render(s: &Scenario, os: usize, n: usize) -> Vec<f64> {
    let fs = FS48 * os as f64;
    let h = 1.0 / fs;
    let mut v = voice(os, s.fm.is_some());
    let p = v.components().converter_a;
    let sp = span(s.wave);
    // High range (RT ∥ 22 k) from t = 0.
    let g = 1.0 / p.rt + 1.0 / p.rt_switched;
    let ws = sp * (p.ct + p.c_stray) * s.f0 / p.mirror_gain / g + p.vi_offset;
    let (resets, masters) = schedule(s, n as f64 * h);
    let (wsel, pw_default) = match s.wave {
        Wave::Saw | Wave::Tri => (4.0, -1.0),
        Wave::Pulse => (2.0, 0.0),
    };
    let block = 256 * os;
    let range_on = [LogicEdge::new(0.0, true)];
    let mut out = VoiceOutput::default();
    let mut pr = Probes::default();
    let mut mix = Vec::with_capacity(n);
    let (mut ri, mut si) = (0, 0);
    let mut pw_buf = vec![0.0; block];
    let mut m_buf = vec![0.0; block];
    let mut k0 = 0;
    while k0 < n {
        let len = block.min(n - k0);
        let t1 = (k0 + len) as f64 * h;
        let r0 = ri;
        while ri < resets.len() && resets[ri].time < t1 {
            ri += 1;
        }
        let s0 = si;
        while si < masters.len() && masters[si] < t1 {
            si += 1;
        }
        for j in 0..len {
            let k = (k0 + j) as f64;
            pw_buf[j] = match (s.wave, s.width) {
                (Wave::Pulse, Width::Const(d)) => d * sp,
                (Wave::Pulse, Width::Sine(_)) => sp * s.width_at((k + 0.5) * h),
                _ => pw_default,
            };
            m_buf[j] = s.fm.map_or(0.0, |m| (TAU * m.fm * (k + 1.0) * h).sin());
        }
        let inputs = VoiceInputs {
            cv: CvInputs {
                wave_shape_a: Signal::Const(ws),
                pulse_width_a: Signal::Samples(&pw_buf[..len]),
                wave_select: Signal::Const(wsel),
                balance: Signal::Const(5.0),
                frequency: Signal::Const(3.0),
                gain: Signal::Const(4.0),
                ..CvInputs::stock()
            },
            reset: &resets[r0..ri],
            range: if k0 == 0 { &range_on } else { &[] },
            ..VoiceInputs::default()
        };
        if let Some(fm) = s.fm {
            let tzi = TzfmInputs {
                depth: Signal::Const(fm.index / DEPTH_LAW),
                modulator: Modulator::Samples(Signal::Samples(&m_buf[..len])),
                f0: Some(Signal::Const(s.f0)),
                sync: &masters[s0..si],
            };
            v.process_tzfm(len, &inputs, &tzi, &mut out, Some(&mut pr));
        } else {
            v.process(len, &inputs, &mut out, Some(&mut pr));
        }
        mix.extend_from_slice(&pr.mix);
        k0 += len;
    }
    mix
}
