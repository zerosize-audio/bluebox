//! The firmware's own factory calibration on the emulated board: rows 1 and 5 held at
//! power-up start the PIC's factory test, which makes the DSP measure each filter's
//! self-oscillation period with TMR2 (fed by the comparator on the voice return) and
//! search each oscillator's ramp gain for the first comparator toggle. Needs the private
//! firmware and skips without it; a release-mode test:
//!
//! ```text
//! cargo test --release -p bluebox-board --test calibration -- --ignored --nocapture
//! ```

use bluebox_board::{BoardParams, Button, Engine, Machine, Time, VoiceLinkParams};

/// DSP data memory: the calibration words (filter side 1 at 0xF715, 12 half-codes;
/// side 2 at 0xF721; oscillator AY1 words side 1 at 0xF72D, side 2 at 0xF733).
const FILTER: [usize; 2] = [0xF715, 0xF721];
const OSC: [usize; 2] = [0xF72D, 0xF733];
/// Filter words measured directly (415.3, 1046.5 and 2637 Hz); the rest are
/// extrapolated from them.
const MEASURED: usize = 5;
/// A real unit's calibration (the flash defaults).
const FILTER_DEFAULT: [[u32; 3]; 2] = [[19105, 16771, 14446], [19087, 16702, 14391]];
const OSC_DEFAULT: [[u32; 6]; 2] = [
    [16663, 16663, 17035, 17142, 3119, 3068],
    [16458, 16663, 16912, 17031, 3112, 3059],
];
/// Oscillator notes (E1, G#2, C4, E5 low range; G#5, C7 high range) whose search
/// converges. E1 and C4 do not yet: the firmware's capture timeout (a polling loop on
/// the timer status) must span two periods of the note, which takes about 19 core
/// cycles per pass, and the core charges an I/O read a single cycle (no peripheral-bus
/// latency), so the loop runs about twice as fast as on the chip. Both then time out
/// at every code and the search climbs towards its rail.
const OSC_CONVERGES: [bool; 6] = [false, true, false, true, true, true];

struct Run {
    filter: [[u32; 3]; 2],
    osc: [[u32; 6]; 2],
    /// Voice-board logic edges applied late during the calibration.
    late_edges: u64,
}

fn calibrate(engine: Engine, link: VoiceLinkParams, secs: f64) -> Option<Run> {
    let mut b = Machine::from_private(BoardParams {
        engine,
        ..BoardParams::default()
    })
    .expect("firmware parses")?;
    b.connect_voices(link);
    b.button(Button::Row(1), true);
    b.button(Button::Row(5), true);
    b.run_until(Time::from_secs(3.0));
    b.button(Button::Row(1), false);
    b.button(Button::Row(5), false);
    let late_before = b.voices_mut().expect("connected").late_edges;
    b.run_until(Time::from_secs(secs));
    let late_edges = b.voices_mut().expect("connected").late_edges - late_before;
    let m = b.dsp_mut().chip.core.mem();
    let word = |a: usize| m[a];
    Some(Run {
        filter: std::array::from_fn(|s| std::array::from_fn(|k| word(FILTER[s] + MEASURED + k))),
        osc: std::array::from_fn(|s| std::array::from_fn(|k| word(OSC[s] + k))),
        late_edges,
    })
}

#[test]
#[ignore = "about 3 minutes of wall time: run with --release -- --ignored"]
fn factory_calibration_converges() {
    let Some(r) = calibrate(Engine::Fast, VoiceLinkParams::default(), 30.0) else {
        eprintln!("firmware not available; skipped");
        return;
    };
    for s in 0..2 {
        eprintln!(
            "side {}: filter {:?} (default {:?}), oscillator {:?} (default {:?})",
            s + 1,
            r.filter[s],
            FILTER_DEFAULT[s],
            r.osc[s],
            OSC_DEFAULT[s]
        );
    }
    // Every DSP timer and flag edge reached the voice board before its sample.
    assert_eq!(r.late_edges, 0, "late logic edges");
    for s in 0..2 {
        for (k, (&got, &want)) in r.filter[s].iter().zip(&FILTER_DEFAULT[s]).enumerate() {
            // 600 half-codes ≈ 46 mV on the FREQ pin; the default would be kept if the
            // calibration never captured, so also require a change.
            assert!(
                got.abs_diff(want) < 600 && got != want,
                "filter side {} word {k}: {got} vs default {want}",
                s + 1
            );
        }
        for (k, (&got, &want)) in r.osc[s].iter().zip(&OSC_DEFAULT[s]).enumerate() {
            if !OSC_CONVERGES[k] {
                continue;
            }
            // Within 10 % of a real unit's ramp gain, and not a binary-search rail.
            assert!(
                got.abs_diff(want) * 10 < want && got != want,
                "oscillator side {} word {k}: {got} vs default {want}",
                s + 1
            );
        }
    }
}
