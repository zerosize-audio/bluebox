//! Real-time benchmark: two voices plus the comparator at the default 8 × 48 kHz rate.
//!
//! Run with `cargo run --release -p bluebox-analog --example realtime [quiet] [Hz]`:
//! `quiet` disables noise, a number sets the oscillator pitch (default 220 Hz; above
//! 1 kHz the high range is used).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

use std::time::Instant;

use bluebox_analog::board::{AnalogBoard, BoardOutput, BoardParams};
use bluebox_analog::comparator::LogicEdge;
use bluebox_analog::signal::{CvInputs, Signal, VoiceInputs};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let noise = !args.iter().any(|a| a == "quiet");
    let pitch: f64 = args.iter().find_map(|a| a.parse().ok()).unwrap_or(220.0);
    let high = pitch > 1000.0;
    let mut board = AnalogBoard::new(BoardParams {
        noise,
        ..BoardParams::default()
    });
    let fs = board.voices()[0].sample_rate();
    let block = 384; // 1 ms
    let seconds = 10.0;
    let blocks = (seconds * fs / f64::from(block)) as usize;
    let period = 1.0 / pitch;
    let mut resets = Vec::new();
    let mut carry: Vec<LogicEdge> = Vec::new();
    let mut pending: Vec<LogicEdge> = Vec::new();
    let mut next_reset = period;
    let mut out = BoardOutput::default();
    let mut sweep = vec![0.0; block as usize];
    let four_pole = [LogicEdge::new(0.0, true)];
    let range = [LogicEdge::new(0.0, true)];
    let start = Instant::now();
    let mut energy = 0.0;
    for b in 0..blocks {
        let t0 = b as f64 * f64::from(block) / fs;
        let t1 = t0 + f64::from(block) / fs;
        // 2 µs reset pulses from the timer, split across blocks where they straddle.
        resets.clear();
        while next_reset < t1 {
            resets.push(LogicEdge::new(next_reset, true));
            resets.push(LogicEdge::new(next_reset + 2e-6, false));
            next_reset += period;
        }
        resets.retain(|e| {
            let keep = e.time < t1;
            if !keep {
                pending.push(*e);
            }
            keep
        });
        resets.splice(0..0, carry.drain(..));
        std::mem::swap(&mut carry, &mut pending);
        for (i, v) in sweep.iter_mut().enumerate() {
            let t = t0 + i as f64 / fs;
            *v = 1.5f64.mul_add((std::f64::consts::TAU * 0.5 * t).sin(), 2.5);
        }
        let cv = CvInputs {
            // Saw peak 2.5 V: V_WS = 2.5 V·R_T·C_T·f.
            wave_shape_a: Signal::Const(2.5 * if high { 18.2e3 } else { 100e3 } * 10e-9 * pitch),
            pulse_width_a: Signal::Const(2.4),
            wave_select: Signal::Const(1.8),
            balance: Signal::Const(2.0),
            frequency: Signal::Samples(&sweep),
            resonance: Signal::Const(1.5),
            gain: Signal::Const(3.0),
            ..CvInputs::stock()
        };
        let inputs = VoiceInputs {
            cv,
            reset: &resets,
            four_pole: if b == 0 { &four_pole } else { &[] },
            range: if b == 0 && high { &range } else { &[] },
            ..VoiceInputs::default()
        };
        board.process(block as usize, [&inputs, &inputs], &mut out, None);
        energy += out.adc1.iter().map(|s| s[0] * s[0]).sum::<f64>();
    }
    let wall = start.elapsed().as_secs_f64();
    println!(
        "{pitch} Hz: simulated {seconds} s of 2 voices at {:.0} kHz in {wall:.3} s: {:.2}x real time (rms {:.3} V)",
        fs / 1e3,
        seconds / wall,
        (energy / (blocks * block as usize) as f64).sqrt()
    );
}
