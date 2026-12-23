//! Bit-exactness guard: a deterministic multi-second voice run (noise on, drifting
//! control voltages, pitch, range, pole and resonance changes, a closing VCA) hashed
//! over the f64 bits of every ADC1 and I/V sample. The reference numerics must keep
//! this hash; a change that moves it changes the board's golden outputs.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};
use bluebox_analog::vca::Headroom;
use bluebox_analog::voice::{Voice, VoiceOutput, VoiceParams};
use bluebox_math::Det as _;

const FS: f64 = 384_000.0;
const BLOCK: usize = 384;

/// FNV-1a over 64-bit words.
struct Fnv(u64);

impl Fnv {
    fn word(&mut self, w: u64) {
        for b in w.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
}

/// One scripted segment of the run.
struct Segment {
    pitch: f64,
    high_range: bool,
    four_pole: bool,
    resonance: f64,
    gain: (f64, f64),
}

const SEGMENTS: [Segment; 4] = [
    Segment {
        pitch: 110.0,
        high_range: false,
        four_pole: true,
        resonance: 1.5,
        gain: (3.0, 3.0),
    },
    Segment {
        pitch: 880.0,
        high_range: false,
        four_pole: false,
        resonance: 3.8,
        gain: (3.5, 2.5),
    },
    Segment {
        pitch: 4000.0,
        high_range: true,
        four_pole: true,
        resonance: 0.0,
        gain: (4.5, 4.0),
    },
    Segment {
        pitch: 7900.0,
        high_range: true,
        four_pole: false,
        resonance: 2.5,
        gain: (2.0, 0.0),
    },
];

/// Runs `seconds_per_segment` of every segment through `voice` and hashes the outputs.
fn run(voice: &mut Voice, seconds_per_segment: f64) -> u64 {
    // CB-SPMP picks its SIMD kernels at run time (AVX2 + FMA, NEON or scalar), and they
    // sum in different orders; the hash is taken on the scalar kernels, the same on every
    // machine.
    cb_spmp_handover::simd::set_force_scalar(true);
    let blocks_per_seg = (seconds_per_segment * FS / BLOCK as f64) as usize;
    let mut hash = Fnv(0xCBF2_9CE4_8422_2325);
    let mut out = VoiceOutput::default();
    let mut cv = [const { Vec::new() }; 9];
    let mut resets = Vec::new();
    let mut carry: Vec<LogicEdge> = Vec::new();
    let mut next_reset = 1e-3;
    let mut range_edge = Vec::new();
    let mut pole_edge = Vec::new();
    let mut high = false;
    let mut four = false;
    for (s, seg) in SEGMENTS.iter().enumerate() {
        for b in 0..blocks_per_seg {
            let blk = s * blocks_per_seg + b;
            let t0 = (blk * BLOCK) as f64 / FS;
            let t1 = ((blk + 1) * BLOCK) as f64 / FS;
            range_edge.clear();
            pole_edge.clear();
            if seg.high_range != high {
                high = seg.high_range;
                range_edge.push(LogicEdge::new(t0 + 0.3 / FS, high));
            }
            if seg.four_pole != four {
                four = seg.four_pole;
                pole_edge.push(LogicEdge::new(t0, four));
            }
            // A slight vibrato on the reset timer.
            resets.clear();
            resets.append(&mut carry);
            while next_reset < t1 {
                let width = 2e-6;
                for e in [
                    LogicEdge::new(next_reset, true),
                    LogicEdge::new(next_reset + width, false),
                ] {
                    if e.time < t1 {
                        resets.push(e);
                    } else {
                        carry.push(e);
                    }
                }
                let vib = 0.004 * (std::f64::consts::TAU * 5.0 * next_reset).det_sin();
                next_reset += (1.0 + vib) / seg.pitch;
            }
            let r_t = if high { 18.2e3 } else { 100e3 };
            let progress = b as f64 / blocks_per_seg as f64;
            let gain = seg.gain.0 + (seg.gain.1 - seg.gain.0) * progress;
            for v in &mut cv {
                v.clear();
            }
            for i in 0..BLOCK {
                let t = t0 + i as f64 / FS;
                let droop = 1e-3 * (t * 37.0).fract();
                let lfo = (std::f64::consts::TAU * 0.7 * t).det_sin();
                cv[0].push((2.5 * r_t * 10e-9 * seg.pitch).min(5.0) - droop);
                cv[1].push(0.4f64.mul_add(lfo, 2.4));
                cv[2].push(1.8 - droop);
                cv[3].push(2.0 + droop);
                cv[4].push((-1.2f64).mul_add(lfo, -1.9));
                cv[5].push(seg.resonance + droop);
                cv[6].push(gain - droop);
                cv[7].push(1.0 + droop);
                cv[8].push(0.05 * (std::f64::consts::TAU * 330.0 * t).det_sin());
            }
            let inputs = VoiceInputs {
                cv: CvInputs {
                    wave_shape_a: Signal::Samples(&cv[0]),
                    pulse_width_a: Signal::Samples(&cv[1]),
                    wave_select: Signal::Samples(&cv[2]),
                    balance: Signal::Samples(&cv[3]),
                    frequency: Signal::Samples(&cv[4]),
                    resonance: Signal::Samples(&cv[5]),
                    gain: Signal::Samples(&cv[6]),
                    filter_mod: Signal::Samples(&cv[7]),
                    ..CvInputs::stock()
                },
                reset: &resets,
                range: &range_edge,
                four_pole: &pole_edge,
                dac2: Signal::Samples(&cv[8]),
                onset: &[],
            };
            voice.process(BLOCK, &inputs, &mut out, None);
            for (&a, &v) in out.adc1.iter().zip(&out.iv_out) {
                hash.word(a.to_bits());
                hash.word(v.to_bits());
            }
        }
    }
    hash.0
}

#[test]
fn reference_voice_run_is_bit_exact() {
    let mut voice = Voice::new(VoiceParams {
        seed: 0x5EED,
        ..VoiceParams::default()
    });
    let hash = run(&mut voice, 0.5);
    check("GOLDEN", hash, |g| g.analog);
}

#[test]
fn reference_quiet_voice_run_is_bit_exact() {
    let mut voice = Voice::new(VoiceParams {
        seed: 0x00C0_FFEE,
        noise: false,
        ..VoiceParams::default()
    });
    let hash = run(&mut voice, 0.25);
    check("GOLDEN_QUIET", hash, |g| g.analog_quiet);
}

/// The stock output staging ([`Headroom::Stock`]). When the soft analog limit was added
/// (commit 5faeb80) this reproduced the earlier model's output bit for bit
/// (`0xb770_defc_67b1_76fa` and `0xcc6d_db6b_62f1_d2ae`); see [`GOLDENS`] for what has
/// changed in the voice since.
#[test]
fn stock_headroom_run_is_bit_exact() {
    let mut voice = Voice::new(VoiceParams {
        seed: 0x5EED,
        headroom: Headroom::Stock,
        ..VoiceParams::default()
    });
    let loud = run(&mut voice, 0.5);
    let mut voice = Voice::new(VoiceParams {
        seed: 0x00C0_FFEE,
        noise: false,
        headroom: Headroom::Stock,
        ..VoiceParams::default()
    });
    let quiet = run(&mut voice, 0.25);
    // Both runs first, then both checks, so a failure reports both hashes.
    eprintln!("GOLDEN_STOCK: {loud:#018x}; GOLDEN_STOCK_QUIET: {quiet:#018x}");
    check("GOLDEN_STOCK", loud, |g| g.stock);
    match GOLDENS.as_ref().and_then(|g| g.stock_quiet) {
        Some(golden) => assert_eq!(
            quiet, golden,
            "GOLDEN_STOCK_QUIET: voice output changed: {quiet:#018x}"
        ),
        None => eprintln!("GOLDEN_STOCK_QUIET: not recorded for this platform: {quiet:#018x}"),
    }
}

/// Recorded after the oscillator-reset rework: the reset is integrated to convergence
/// (Radau IIA tables with a fixed hand-off two microseconds after the falling timer
/// edge, smoothed junction depletion law, exact free-run charge balance). The earlier
/// numerics (commit c194e09) were off the converged reset by up to −8 dBFS at 30 Hz and
/// −30 dBFS at 440 Hz.
///
/// Re-recorded after the filter rework: the FREQ pin's sense is inverted (a higher
/// voltage lowers the cutoff, as the factory calibration requires; the stimulus's
/// frequency CV was mirrored so the sweep covers the same cutoffs), the expo reference
/// was refitted to the calibration targets, and the resonance pair now amplifies output
/// minus input (DC-free loop, so the filter self-oscillates with pin-15 DC).
///
/// Re-recorded after the VCA output sign change: pin 26 sinks the signal current, so
/// the I/V output (and ADC1) follow the filter-output pin instead of mirroring it (the
/// polarity the oscillator calibration's comparator needs).
///
/// Re-recorded after the mixer path's band limit: a fourth-order Butterworth at 60 kHz
/// between the converter kernel and pin 15 (`voice::MIX_BANDWIDTH_HZ`), which keeps the
/// waveform's 20–192 kHz content out of the filter cells' intermodulation (the folded
/// products were −48 … −90 dBc at the filter output).
///
/// Re-recorded after the converter kernel went from the triangular (linear B-spline)
/// to the quadratic B-spline: three samples wide, from the per-sample moments up to
/// ∫t²·w (the reset tables carry the matching `∫τ²·v` moments). The kernel's alias
/// drops by ≈ 27 dB (saw at 997 Hz −98 → −125 dBc) and the converter's output is
/// h/2 = 1.3 µs later.
///
/// Split after the soft analog output limit ([`Headroom::Analog`], the default): the
/// stock staging ([`Headroom::Stock`]) gave the hashes above unchanged
/// (`0xb770_defc_67b1_76fa`, `0xcc6d_db6b_62f1_d2ae`); the default staging changes the
/// samples whose VCA output passes the knee at −4 dBFS, delays the output by 14 samples
/// and drops the VCA core's input knee.
///
/// Re-recorded (both stagings) after the pin-15 network's mix source resistance went from
/// 800 Ω to 8 k (`filter::R_MIX_SOURCE`: the DAC2 path is 14.6 dB hotter and the node's
/// thermal noise higher) and the last filter cell got its compliance limit (the loop now
/// sees the ×70 node clip).
/// Re-recorded (both stagings) after the converter kernel went from the 3-tap quadratic
/// B-spline (`sinc³`) to the 6-tap symmetric `C¹` piecewise-cubic Strang–Fix order-3
/// kernel (`AntiAliasKernel::CubicSf3`, exact `/512` dyadic coefficients, from per-sample
/// moments up to `∫t³·w` with matching `∫τ³·v` reset tables) and `MixBandLimit` clamped
/// its corner to `0.3125·fs` at 2× OS. Aliasing drops by 20–28 dB across 2×–8× OS
/// (2× OS 7.9 kHz saw −62.7 → −88.4 dBc; 2× OS hard TZFM −61.5 → −86.2 dBc; 8× OS 997 Hz
/// saw −121 → −148 dBc) with flatter 20 kHz passband (−1.89 → −0.56 dB at 2× OS).
///
/// Re-recorded when the maths functions moved to `bluebox-math` (the pure-Rust libm):
/// glibc picks its `exp`, `log`, `sin` and the rest by CPU at load time, and the FMA and
/// plain variants round differently, so these hashes used to differ between two x86-64
/// Linux machines, and each OS's libm gave its own. They are now the same on x86-64
/// Linux and Windows and on Apple Silicon, and hold with glibc's CPU features switched
/// off (`GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX512F,-AVX512DQ,-AVX`).
///
/// Re-recorded (both stagings) after the pulse comparator's threshold became continuous
/// within each sample: the pulse-width CV is a line over the sample (its end value
/// extrapolated from the last two samples, its start the previous end) and every pulse
/// edge (free run, reset and sync, thru-zero FM) is solved against that moving level,
/// where it used to be held per sample. This run's pulse width follows an LFO, so its
/// edges move. One solver meets every level, moving or not, and a constant pulse width
/// is bit for bit unchanged (its first guess, the trajectory's exact inverse, is the
/// root). PWM alias at 2× OS drops by 28–41 dB (5 kHz −32.2 → −65.7 dBc).
///
/// Re-recorded when the oscillators moved to CB-SPMP (exact-moment projection through its
/// v3 ring, phase pieces and collocation network in place of the EMP solver), on
/// CB-SPMP's scalar kernels (see [`run`]). CB-SPMP takes `sin` and `cos` from the
/// platform's maths library, whose last-bit rounding differs between operating systems,
/// so each platform has its own hashes again.
///
/// Re-recorded when CB-SPMP's four-voice engine took over the ticks without events, four at
/// once: the same formulas in another order, so only the rounding moves.
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const GOLDENS: Option<Golden> = Some(Golden {
    stock: 0x57ca_3a11_5a10_d99d,
    stock_quiet: Some(0x6aaf_6509_98bd_d763),
    analog: 0x1a80_3d87_42ea_bb07,
    analog_quiet: 0xb317_10d7_e529_6e08,
});

/// As above, on macOS (Apple Silicon, from CI). The quiet stock run's hash is not yet
/// recorded: the run prints it.
#[cfg(target_os = "macos")]
const GOLDENS: Option<Golden> = Some(Golden {
    stock: 0x2819_64fe_7222_cfb2,
    stock_quiet: None,
    analog: 0x5cb8_a7f6_00f3_1fe2,
    analog_quiet: 0x547c_761f_0c6e_47f0,
});

/// As above, on Windows (x86-64, from CI). The quiet stock run's hash is not yet
/// recorded: the run prints it.
#[cfg(target_os = "windows")]
const GOLDENS: Option<Golden> = Some(Golden {
    stock: 0xad31_d30e_7cd9_4cc5,
    stock_quiet: None,
    analog: 0x664f_176c_567e_4332,
    analog_quiet: 0x13a2_66a8_2a1f_644b,
});

/// The golden hashes.
#[allow(dead_code)]
struct Golden {
    /// The stock output staging ([`Headroom::Stock`]).
    stock: u64,
    /// As `stock`, quiet run (`None` where not yet recorded).
    stock_quiet: Option<u64>,
    /// The default staging ([`Headroom::Analog`]).
    analog: u64,
    /// As `analog`, quiet run.
    analog_quiet: u64,
}

/// Checks `hash` against this platform's golden value, or prints it where none is recorded.
fn check(name: &str, hash: u64, golden: fn(&Golden) -> u64) {
    match &GOLDENS {
        Some(g) => assert_eq!(
            hash,
            golden(g),
            "{name}: voice output changed: {hash:#018x}"
        ),
        None => eprintln!("{name}: no golden hash for this platform; this run gives {hash:#018x}"),
    }
}
