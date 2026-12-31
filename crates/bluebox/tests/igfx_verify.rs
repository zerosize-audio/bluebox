//! What has to hold for the trained RANDOM. See `zerosize_randomize::checks`. The ones that listen
//! need the OS files and skip without them.

use std::path::Path;

use bluebox::engine::{self, Offline};
use bluebox::igfx::{MODEL_BYTES, load_model, randomized};
use bluebox::igfx_map::{IGFX_PARAM_COUNT, PARAMS, SCOPES, apply, extract, for_whole_sound};
use bluebox::igfx_volume::MODEL_SUM;
use bluebox::settings::Settings;
use bluebox::table;
use zerosize_randomize::ui::IgfxUiState;
use zerosize_randomize::{IgfxCategory, IgfxRng, checks};

const PARITY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../.igfx-factory/parity_vectors.json"
);

/// What half of the kicks have to reach, in dBFS over 200 ms: about 2 dB under the model's middle.
const KICK_LOUD: f32 = -10.0;

fn default_values() -> Vec<f32> {
    PARAMS.iter().map(|p| f32::from(p.default)).collect()
}

/// The engine, if the OS files are there.
fn engine() -> Option<Offline> {
    let dir = bluebox_os::locate::private_dir();
    if !engine::firmware_in(&dir) {
        eprintln!("skipping: firmware not found in {}", dir.display());
        return None;
    }
    let settings = Settings {
        firmware_dir: Some(dir),
        ..Settings::default()
    };
    Some(Offline::boot(&settings).expect("a booted engine"))
}

/// The program that a whole new sound of these values is.
fn program_of(values: &[f32]) -> [u8; 192] {
    let mut program = table::init_program();
    apply(&mut program, values, 0);
    for_whole_sound(&mut program);
    program
}

/// Runs `check` with a function that plays a held note on the engine, mono.
fn listening(check: impl Fn(&dyn Fn(&[f32], u8, f32) -> Vec<f32>)) {
    let Some(synth) = engine().map(std::cell::RefCell::new) else {
        return;
    };
    check(&|values, note, seconds| {
        let mut synth = synth.borrow_mut();
        synth.load(&program_of(values));
        synth.midi(&[0x90, note, 110]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mut out = vec![[0.0; 2]; (seconds * 48_000.0) as usize];
        synth.render(&mut out);
        synth.midi(&[0x80, note, 0]);
        out.iter().map(|[l, r]| 0.5 * (l + r)).collect()
    });
}

#[test]
fn the_model_fits_the_plugin() {
    assert_eq!(IGFX_PARAM_COUNT, PARAMS.len());
    checks::fits_the_plugin(&load_model(), MODEL_BYTES, IGFX_PARAM_COUNT);
}

/// The VOLUME of every sound was measured with one model file.
#[test]
fn the_volumes_are_of_this_model() {
    let sum = MODEL_BYTES.iter().fold(0xCBF2_9CE4_8422_2325_u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    });
    assert_eq!(sum, MODEL_SUM, "measure the volumes again");
}

#[test]
fn a_scope_changes_nothing_outside_it() {
    checks::scopes_are_separate(&load_model(), &default_values(), SCOPES.len());
}

#[test]
fn amount_zero_changes_nothing() {
    checks::amount_zero_changes_nothing(&load_model(), &default_values());
}

#[test]
fn pitched_sounds_play_the_note_that_was_pressed() {
    checks::pitched_sounds_are_in_tune(&load_model(), &default_values());
}

#[test]
fn rust_and_python_agree() {
    checks::agrees_with_the_training(&load_model(), Path::new(PARITY));
}

/// Only a whole new sound turns the sequencer's destinations off and sets VOLUME, and the steps
/// always stay.
#[test]
fn the_sequencer_is_let_go_only_by_a_whole_new_sound() {
    let mut program = table::init_program();
    program[56..60].copy_from_slice(&[1, 20, 5, 6]);
    program[54] = 1;
    program[55] = 0;
    program[128..].fill(60);
    let mut state = IgfxUiState::new(load_model());
    for category in IgfxCategory::ALL {
        state.category = category;
        for (scope, amount) in [(0, 1.0), (0, 0.5), (1, 1.0), (2, 1.0), (0, 0.0)] {
            (state.scope, state.amount) = (scope, amount);
            let new = randomized(&program, &mut state);
            assert_eq!(new[128..], program[128..]);
            assert_eq!([new[66], new[67]], [120, 6]);
            if scope == 0 && amount >= 1.0 {
                assert_eq!(new[54..60], [2, new[55], 0, 0, 0, 0]);
                assert_ne!(new[55], 0, "the keys play");
                assert!((20..=100).contains(&new[31]), "VOLUME {}", new[31]);
            } else {
                assert_eq!(new[56..60], program[56..60]);
                assert_eq!([new[54], new[31]], [1, program[31]]);
            }
            if amount <= 0.0 {
                assert_eq!(extract(&new), extract(&program));
            }
        }
    }
}

#[test]
fn every_category_makes_sound() {
    listening(|play| checks::every_category_makes_sound(&load_model(), play));
}

#[test]
fn nothing_sounds_on_under_a_held_kick() {
    listening(|play| checks::nothing_sounds_on_under_a_kick(&load_model(), play));
}

/// Four low-passes at `cut` Hz.
fn low(audio: &[f32], cut: f32) -> Vec<f32> {
    let keep = (-std::f32::consts::TAU * cut / 48_000.0).exp();
    let mut poles = [0.0_f32; 4];
    let through = |&x: &f32| {
        poles.iter_mut().fold(x, |x, low| {
            *low = x + (*low - x) * keep;
            *low
        })
    };
    audio.iter().map(through).collect()
}

/// Where each cycle starts, its frequency and its peak.
fn cycles(audio: &[f32]) -> Vec<(usize, f32, f32)> {
    let rising: Vec<usize> = (1..audio.len())
        .filter(|&n| audio[n - 1] < 0.0 && audio[n] >= 0.0)
        .collect();
    let cycle = |w: &[usize]| {
        let peak = audio[w[0]..w[1]]
            .iter()
            .fold(0.0_f32, |m, x| m.max(x.abs()));
        #[allow(clippy::cast_precision_loss)]
        (w[0], 48_000.0 / (w[1] - w[0]) as f32, peak)
    };
    rising.windows(2).map(cycle).collect()
}

/// dBFS over the first 200 ms, and the octaves the pitch falls to where the drum settles.
///
/// Like `checks::kicks_hit_hard`, but it follows only what can be heard: a distorted kick leaves a
/// slow offset under 20 Hz that hides its own cycles, and a short one is over before 80 ms.
fn punch(audio: &[f32]) -> (f32, f32) {
    let top = audio.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    let on = audio.iter().position(|x| x.abs() > 0.1 * top).unwrap_or(0);
    let mut hit = audio[on..(on + 12_000).min(audio.len())].to_vec();
    let loud = 10.0 * (hit[..9600].iter().map(|x| x * x).sum::<f32>() / 9600.0).log10();
    let keep = (-std::f32::consts::TAU * 20.0_f32 / 48_000.0).exp();
    for _ in 0..2 {
        let mut slow = 0.0;
        for x in &mut hit {
            slow = *x + (slow - *x) * keep;
            *x -= slow;
        }
    }
    let start = (cycles(&low(&hit, 500.0)).iter())
        .filter(|c| c.0 < 1440)
        .fold(0.0_f32, |m, c| m.max(c.1));
    let body = low(&hit, 90.0);
    let heard = 0.05 * body.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    let mut end: Vec<f32> = (cycles(&body).iter())
        .filter(|c| c.0 > 1920 && c.2 > heard)
        .map(|c| c.1)
        .collect();
    end.sort_by(f32::total_cmp);
    let end = end.get(end.len() / 2).copied().unwrap_or(f32::INFINITY);
    (loud, (start / end).log2())
}

/// Half of the kicks are over [`KICK_LOUD`], and the pitch of 48 of 64 falls by an octave or more.
#[test]
fn kicks_hit_hard() {
    listening(|play| {
        let (model, mut rng) = (load_model(), IgfxRng::new(7));
        let kick = |_| {
            punch(&play(
                &model.generate(IgfxCategory::Kick, &mut rng),
                48,
                0.3,
            ))
        };
        let mut hits: Vec<_> = (0..64).map(kick).collect();
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let falling = hits.iter().filter(|h| h.1 > 1.0).count();
        assert!(
            hits[32].0 > KICK_LOUD,
            "half are under {:.1} dB",
            hits[32].0
        );
        assert!(falling >= 48, "only {falling} of 64 fall by an octave");
    });
}

#[test]
fn a_kick_is_as_strong_whatever_was_played_before() {
    let Some(mut synth) = engine() else {
        return;
    };
    let model = load_model();
    let mut rng = IgfxRng::new(11);
    let mut deck = model.new_deck(&mut rng);
    // Oscillators 3 and 4 a little apart: their phases drift.
    let mut apart = table::init_program();
    apart[13] = 61;
    let mut uneven = vec![];
    for _ in 0..24 {
        let kick = model.generate_blended_stratified(
            IgfxCategory::Kick,
            1.0,
            0,
            &default_values(),
            &mut deck,
            &mut rng,
        );
        let program = program_of(&kick);
        let levels = [700, 6500, 12_300].map(|frames| {
            synth.load(&apart);
            synth.render(&mut vec![[0.0; 2]; frames]);
            synth.load(&program);
            synth.midi(&[0x90, 48, 120]);
            let mut hit = vec![[0.0; 2]; 9600];
            synth.render(&mut hit);
            synth.midi(&[0x80, 48, 0]);
            10.0 * (hit.iter().map(|[l, r]| (l + r).powi(2)).sum::<f32>() / 9600.0).log10()
        });
        let [low, high] = [f32::min, f32::max].map(|f| levels.into_iter().reduce(f).unwrap());
        if high - low > 3.0 {
            uneven.push(levels);
        }
    }
    assert!(uneven.len() <= 1, "{uneven:.1?} dB");
}

#[test]
fn a_bass_is_still_a_bass_from_the_middle_of_the_keyboard() {
    listening(|play| checks::basses_are_deep_on_c4(&load_model(), play));
}
