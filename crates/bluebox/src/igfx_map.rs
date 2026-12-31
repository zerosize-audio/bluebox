//! The randomized parameters: their list, how they are read from a program and written back.
//! The manifest the network is trained with is generated from here, so that the network and
//! the plugin agree about the order.
//!
//! A program byte that holds two things (a pulse width and the other waveforms, an amount and
//! a switch) is two parameters here, and the choices of a modulation routing have an order of
//! their own.

use crate::table;
use zerosize_randomize::{NeutralParam, OctaveParam};

/// Where a parameter is in the program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// The byte itself.
    Byte(usize),
    /// A place in a list of the byte's values.
    Choice(usize, &'static [u8]),
    /// Osc 1/2: saw, triangle, both or pulse.
    Wave(usize),
    /// Osc 1/2: the pulse width.
    Width(usize),
    /// Whether the oscillator follows the keys (a glide of 200 turns it off).
    Keys(usize),
    /// The keys' transposition, which is part of a bass: without it C4 is the lowest that key
    /// C4 plays. A program whose keys are off reads as not transposed.
    Transpose(usize),
    /// The glide time, plain or fingered.
    Glide(usize),
    /// An LFO's amount, without its key sync.
    LfoAmount(usize),
    /// An LFO's key sync: amounts over 100.
    LfoSync(usize),
    /// The amount of an effect that is on the output or the input.
    InOutAmount(usize),
    /// Whether it is on the input.
    InOutInput(usize),
}

/// One randomized parameter.
#[derive(Debug, Clone, Copy)]
pub struct Param {
    /// Its name in the profile.
    pub id: &'static str,
    /// `enum`, `integer` or `switch`.
    pub kind: &'static str,
    /// Lowest value.
    pub min: u8,
    /// Highest value.
    pub max: u8,
    /// What a plain sound has.
    pub default: u8,
    /// Index into [`SCOPES`].
    pub scope: u8,
    at: At,
}

const fn p(
    id: &'static str,
    kind: &'static str,
    (min, max, default): (u8, u8, u8),
    at: At,
    scope: u8,
) -> Param {
    Param {
        id,
        kind,
        min,
        max,
        default,
        scope,
        at,
    }
}

/// What SCOPE offers.
pub const SCOPES: [&str; 6] = ["ALL", "OSC", "FILTER", "AMP", "MOD", "FX"];

/// The modulation sources that need neither the sequencer nor a controller.
const SOURCES: &[u8] = &[0, 5, 6, 7, 8, 9, 10, 11, 19, 20, 22, 23, 24, 25, 26];

/// Where OFF is in [`DESTS`]. What comes after it changes the pitch, so a sound that has to be
/// in tune has no destination after it.
pub const DEST_OFF: u8 = 72;

/// The modulation destinations, those alike beside each other.
#[rustfmt::skip]
const DESTS: &[u8] = &[
    // Levels, pulse widths, FM and ring modulation.
    6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 71, 72, 69, 70, 73, 74, 18, 19,
    // Filter, amplifier and distortion.
    20, 64, 65, 21, 22, 66, 67, 23, 24, 25, 68,
    // Feedback amount and delays.
    27, 32, 33, 34, 35, 36, 37, 28, 29, 30, 31,
    // The modulation itself.
    38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
    61, 62, 63, 75, 76, 77, 78, 79,
    // Off, and the pitches. The external input's level is left out: it is not part of a sound.
    0, 5, 1, 2, 3, 4, 26,
];

/// The range and default of common kinds of values.
const LEVEL: (u8, u8, u8) = (0, 100, 0);
const FULL: (u8, u8, u8) = (0, 100, 100);
const TIME: (u8, u8, u8) = (0, 110, 0);
const DECAY: (u8, u8, u8) = (0, 110, 50);
const RELEASE: (u8, u8, u8) = (0, 110, 20);
const BIPOLAR: (u8, u8, u8) = (0, 198, 99);
const SWITCH: (u8, u8, u8) = (0, 1, 0);
const ON: (u8, u8, u8) = (0, 1, 1);
const DEST: (u8, u8, u8) = (0, 78, DEST_OFF);
/// LFO frequencies and delay times end before those that follow the sequencer's tempo.
const RATE: (u8, u8, u8) = (0, 150, 80);
const DELAY: (u8, u8, u8) = (0, 150, 110);

use At::{
    Byte, Choice, Glide, InOutAmount, InOutInput, Keys, LfoAmount, LfoSync, Transpose, Wave, Width,
};

/// The order, names, kinds and ranges are part of the model: a change here needs a new one.
#[rustfmt::skip]
pub const PARAMS: &[Param] = &[
    p("osc1.freq", "integer", (0, 120, 0), Byte(0), 1), p("osc1.fine", "integer", (0, 100, 50), Byte(1), 1),
    p("osc1.wave", "enum", (0, 3, 0), Wave(2), 1), p("osc1.width", "integer", (0, 99, 49), Width(2), 1),
    p("osc1.level", "integer", FULL, Byte(3), 1), p("osc1.keys", "switch", ON, Keys(64), 1), p("osc1.glide", "integer", LEVEL, Glide(64), 1),
    p("osc2.freq", "integer", (0, 120, 0), Byte(4), 1), p("osc2.fine", "integer", (0, 100, 53), Byte(5), 1),
    p("osc2.wave", "enum", (0, 3, 0), Wave(6), 1), p("osc2.width", "integer", (0, 99, 49), Width(6), 1),
    p("osc2.level", "integer", FULL, Byte(7), 1), p("osc2.keys", "switch", ON, Keys(68), 1), p("osc2.glide", "integer", LEVEL, Glide(68), 1),
    p("osc3.freq", "integer", (0, 120, 0), Byte(8), 1), p("osc3.fine", "integer", (0, 100, 50), Byte(9), 1),
    p("osc3.wave", "integer", (0, 127, 0), Byte(10), 1),
    p("osc3.level", "integer", LEVEL, Byte(11), 1), p("osc3.keys", "switch", ON, Keys(72), 1), p("osc3.glide", "integer", LEVEL, Glide(72), 1),
    p("osc4.freq", "integer", (0, 120, 0), Byte(12), 1), p("osc4.fine", "integer", (0, 100, 50), Byte(13), 1),
    p("osc4.wave", "integer", (0, 127, 0), Byte(14), 1),
    p("osc4.level", "integer", LEVEL, Byte(15), 1), p("osc4.keys", "switch", ON, Keys(76), 1), p("osc4.glide", "integer", LEVEL, Glide(76), 1),
    p("osc.transpose", "integer", (1, 73, 37), Transpose(55), 1),
    p("osc.sync", "switch", SWITCH, Byte(65), 1), p("osc.slop", "integer", (0, 5, 0), Byte(69), 1), p("osc.noise", "integer", LEVEL, Byte(60), 1),
    p("osc3.fm", "integer", LEVEL, Byte(73), 1), p("osc3.ring", "integer", LEVEL, Byte(75), 1),
    p("osc4.fm", "integer", LEVEL, Byte(77), 1), p("osc4.ring", "integer", LEVEL, Byte(79), 1),

    p("filter.cutoff", "integer", (0, 164, 120), Byte(16), 2), p("filter.env", "integer", BIPOLAR, Byte(17), 2),
    p("filter.attack", "integer", TIME, Byte(18), 2), p("filter.decay", "integer", DECAY, Byte(19), 2),
    p("filter.sustain", "integer", FULL, Byte(20), 2), p("filter.release", "integer", RELEASE, Byte(21), 2),
    p("filter.resonance", "integer", LEVEL, Byte(22), 2), p("filter.keys", "integer", LEVEL, Byte(23), 2),
    p("filter.poles", "switch", SWITCH, Byte(80), 2), p("filter.velocity", "integer", LEVEL, Byte(81), 2),
    p("filter.audio", "integer", LEVEL, Byte(82), 2), p("filter.split", "integer", LEVEL, Byte(83), 2),
    p("highpass.amount", "integer", (0, 99, 0), InOutAmount(84), 2), p("highpass.input", "switch", SWITCH, InOutInput(84), 2),

    p("amp.level", "integer", LEVEL, Byte(24), 3), p("amp.env", "integer", FULL, Byte(25), 3),
    p("amp.attack", "integer", TIME, Byte(26), 3), p("amp.decay", "integer", DECAY, Byte(27), 3),
    p("amp.sustain", "integer", FULL, Byte(28), 3), p("amp.release", "integer", RELEASE, Byte(29), 3),
    p("amp.pan", "integer", (0, 6, 3), Byte(30), 3), p("amp.velocity", "integer", LEVEL, Byte(89), 3), p("amp.curve", "switch", SWITCH, Byte(88), 3),
    p("env3.amount", "integer", BIPOLAR, Byte(48), 3), p("env3.dest", "integer", DEST, Choice(49, DESTS), 3),
    p("env3.attack", "integer", TIME, Byte(50), 3), p("env3.decay", "integer", DECAY, Byte(51), 3),
    p("env3.sustain", "integer", LEVEL, Byte(52), 3), p("env3.release", "integer", RELEASE, Byte(53), 3),
    p("env3.delay", "integer", LEVEL, Byte(112), 3), p("env3.velocity", "integer", LEVEL, Byte(113), 3),

    p("lfo1.rate", "integer", RATE, Byte(40), 4), p("lfo1.shape", "enum", (0, 4, 0), Byte(41), 4), p("lfo1.amount", "integer", LEVEL, LfoAmount(42), 4),
    p("lfo1.sync", "switch", SWITCH, LfoSync(42), 4), p("lfo1.dest", "integer", DEST, Choice(43, DESTS), 4),
    p("lfo2.rate", "integer", RATE, Byte(44), 4), p("lfo2.shape", "enum", (0, 4, 0), Byte(45), 4), p("lfo2.amount", "integer", LEVEL, LfoAmount(46), 4),
    p("lfo2.sync", "switch", SWITCH, LfoSync(46), 4), p("lfo2.dest", "integer", DEST, Choice(47, DESTS), 4),
    p("lfo3.rate", "integer", RATE, Byte(104), 4), p("lfo3.shape", "enum", (0, 4, 0), Byte(105), 4), p("lfo3.amount", "integer", LEVEL, LfoAmount(106), 4),
    p("lfo3.sync", "switch", SWITCH, LfoSync(106), 4), p("lfo3.dest", "integer", DEST, Choice(107, DESTS), 4),
    p("lfo4.rate", "integer", RATE, Byte(108), 4), p("lfo4.shape", "enum", (0, 4, 0), Byte(109), 4), p("lfo4.amount", "integer", LEVEL, LfoAmount(110), 4),
    p("lfo4.sync", "switch", SWITCH, LfoSync(110), 4), p("lfo4.dest", "integer", DEST, Choice(111, DESTS), 4),
    p("mod1.source", "enum", (0, 14, 0), Choice(85, SOURCES), 4), p("mod1.amount", "integer", BIPOLAR, Byte(86), 4), p("mod1.dest", "integer", DEST, Choice(87, DESTS), 4),
    p("mod2.source", "enum", (0, 14, 0), Choice(90, SOURCES), 4), p("mod2.amount", "integer", BIPOLAR, Byte(91), 4), p("mod2.dest", "integer", DEST, Choice(92, DESTS), 4),
    p("mod3.source", "enum", (0, 14, 0), Choice(93, SOURCES), 4), p("mod3.amount", "integer", BIPOLAR, Byte(94), 4), p("mod3.dest", "integer", DEST, Choice(95, DESTS), 4),
    p("mod4.source", "enum", (0, 14, 0), Choice(96, SOURCES), 4), p("mod4.amount", "integer", BIPOLAR, Byte(97), 4), p("mod4.dest", "integer", DEST, Choice(98, DESTS), 4),

    p("feedback.freq", "integer", (0, 48, 24), Byte(32), 5), p("feedback.amount", "integer", LEVEL, Byte(33), 5), p("feedback.grunge", "switch", SWITCH, Byte(34), 5),
    p("delay1.time", "integer", DELAY, Byte(35), 5), p("delay1.level", "integer", LEVEL, Byte(36), 5),
    p("delay2.time", "integer", DELAY, Byte(99), 5), p("delay2.level", "integer", LEVEL, Byte(100), 5),
    p("delay3.time", "integer", DELAY, Byte(101), 5), p("delay3.level", "integer", LEVEL, Byte(102), 5),
    p("delay.feedback", "integer", LEVEL, Byte(37), 5), p("delay.filter", "integer", LEVEL, Byte(38), 5),
    p("fx.hack", "integer", (0, 14, 0), Byte(39), 5),
    p("distortion.amount", "integer", (0, 99, 0), InOutAmount(103), 5), p("distortion.input", "switch", SWITCH, InOutInput(103), 5),
];

/// What isn't randomized, for the manifest: the keyboard, the sequencer, the external input,
/// the volume, the tempo and what the player's controllers do.
const LEFT_OUT: [usize; 29] = [
    31, 54, 56, 57, 58, 59, 61, 62, 63, 66, 67, 70, 71, 74, 78, 114, 115, 116, 117, 118, 119, 120,
    121, 122, 123, 124, 125, 126, 127,
];

impl At {
    fn read(self, program: &[u8; 192]) -> u8 {
        let on = |b: bool| u8::from(b);
        match self {
            Self::Byte(n) => program[n],
            Self::Transpose(n) => match program[n] {
                0 => 37,
                v => v,
            },
            Self::Choice(n, list) => {
                let place = |v: u8| list.iter().position(|&x| x == v);
                place(program[n])
                    .or_else(|| place(0))
                    .map_or(0, |i| u8::try_from(i).unwrap_or(0))
            }
            Self::Wave(n) => program[n].min(3),
            Self::Width(n) => program[n].checked_sub(3).unwrap_or(49),
            Self::Keys(n) => on(program[n] != 200),
            Self::Glide(n) => match program[n] {
                200 => 0,
                v @ 101.. => v - 100,
                v => v,
            },
            Self::LfoAmount(n) => program[n]
                .checked_sub(100)
                .filter(|&v| v > 0)
                .unwrap_or(program[n]),
            Self::LfoSync(n) => on(program[n] > 100),
            Self::InOutAmount(n) => program[n] % 100,
            Self::InOutInput(n) => on(program[n] >= 100),
        }
    }

    /// Changes this part of the program and leaves what shares its byte.
    fn write(self, program: &mut [u8; 192], v: u8) {
        let joined = |a: u8, high: bool| a + if high { 100 } else { 0 };
        match self {
            Self::Byte(n) | Self::Transpose(n) => program[n] = v,
            Self::Choice(n, list) => program[n] = list[usize::from(v).min(list.len() - 1)],
            Self::Wave(n) if v < 3 => program[n] = v,
            Self::Wave(n) => program[n] = program[n].max(3),
            Self::Width(n) if program[n] >= 3 => program[n] = v + 3,
            Self::Keys(n) if v == 0 => program[n] = 200,
            Self::Keys(n) => program[n] = Self::Glide(n).read(program),
            Self::Glide(n) if program[n] != 200 => program[n] = v,
            // A waveform without a width, and a glide without keys, have no place in the byte.
            Self::Width(_) | Self::Glide(_) => {}
            Self::LfoAmount(n) => program[n] = joined(v, v > 0 && program[n] > 100),
            Self::LfoSync(n) => {
                let amount = Self::LfoAmount(n).read(program);
                program[n] = joined(amount, v > 0 && amount > 0);
            }
            Self::InOutAmount(n) => program[n] = joined(v, program[n] >= 100),
            Self::InOutInput(n) => program[n] = joined(program[n] % 100, v > 0),
        }
    }
}

/// The randomized parameters of `program`, in list order.
#[must_use]
pub fn extract(program: &[u8; 192]) -> Vec<f32> {
    let read = |p: &Param| f32::from(p.at.read(program).clamp(p.min, p.max));
    PARAMS.iter().map(read).collect()
}

/// Writes `values` into `program`, only those of `scope` unless it is 0. A value that is as it
/// was leaves its byte alone, so a setting that the list can't express stays until it changes.
pub fn apply(program: &mut [u8; 192], values: &[f32], scope: u8) {
    let before = extract(program);
    // Twice: a pulse width and a key sync need what follows or precedes them in place.
    for _ in 0..2 {
        for ((p, &v), &was) in PARAMS.iter().zip(values).zip(&before) {
            let v = v.round().clamp(f32::from(p.min), f32::from(p.max));
            if (scope == 0 || p.scope == scope) && (v - was).abs() > 0.5 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                // in the list's range
                p.at.write(program, v as u8);
            }
        }
    }
}

/// What the parameter list leaves out and a whole new sound needs: the sequencer's tracks change
/// nothing (their steps stay), the keys play, and they start the envelopes. The sound was checked
/// like this.
pub fn for_whole_sound(program: &mut [u8; 192]) {
    const TRIGGERED_BY_KEYS: [u8; 5] = [0, 2, 3, 4, 5];
    let plain = table::init_program();
    for n in [56, 57, 58, 59, 74, 78] {
        program[n] = plain[n];
    }
    if !TRIGGERED_BY_KEYS.contains(&program[54]) {
        program[54] = plain[54];
    }
    if program[55] == 0 {
        program[55] = plain[55];
    }
}

// What the training's `install` prints.
/// Parameters in the model.
pub const IGFX_PARAM_COUNT: usize = 111;
/// The parameter list the model is of.
pub const IGFX_SCHEMA_HASH: u64 = 0x0199_5662_466A_DAA2;
/// Sounds of each type.
pub const IGFX_SLOTS: usize = 64;
/// Sets of effects of each type.
pub const IGFX_RACKS: usize = 8;
/// The transpositions.
#[rustfmt::skip]
pub const OCTAVE_PARAMS: &[OctaveParam] = &[
    OctaveParam { index: 26, center: 37.0, step: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc.transpose
    OctaveParam { index: 0, center: 24.0, step: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc1.freq
    OctaveParam { index: 7, center: 24.0, step: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc2.freq
    OctaveParam { index: 14, center: 24.0, step: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc3.freq
    OctaveParam { index: 20, center: 24.0, step: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc4.freq
];
/// What stays near a value.
#[rustfmt::skip]
pub const NEUTRAL_PARAMS: &[NeutralParam] = &[
    NeutralParam { index: 0, value: 18.0, within: 18.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc1.freq
    NeutralParam { index: 7, value: 18.0, within: 18.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc2.freq
    NeutralParam { index: 14, value: 18.0, within: 18.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc3.freq
    NeutralParam { index: 20, value: 18.0, within: 18.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc4.freq
    NeutralParam { index: 26, value: 25.0, within: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc.transpose
    NeutralParam { index: 1, value: 50.0, within: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc1.fine
    NeutralParam { index: 8, value: 50.0, within: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc2.fine
    NeutralParam { index: 15, value: 50.0, within: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc3.fine
    NeutralParam { index: 21, value: 50.0, within: 12.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc4.fine
    NeutralParam { index: 5, value: 1.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc1.keys
    NeutralParam { index: 12, value: 1.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc2.keys
    NeutralParam { index: 18, value: 1.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc3.keys
    NeutralParam { index: 24, value: 1.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc4.keys
    NeutralParam { index: 28, value: 0.0, within: 3.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // osc.slop
    NeutralParam { index: 58, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // env3.dest
    NeutralParam { index: 69, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // lfo1.dest
    NeutralParam { index: 74, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // lfo2.dest
    NeutralParam { index: 79, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // lfo3.dest
    NeutralParam { index: 84, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // lfo4.dest
    NeutralParam { index: 87, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // mod1.dest
    NeutralParam { index: 90, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // mod2.dest
    NeutralParam { index: 93, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // mod3.dest
    NeutralParam { index: 96, value: 36.0, within: 36.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // mod4.dest
    NeutralParam { index: 98, value: 0.0, within: 45.0, categories: &[0, 1, 2, 3, 4, 6, 7] }, // feedback.amount
    NeutralParam { index: 30, value: 0.0, within: 3.0, categories: &[0, 3, 4] }, // osc3.fm
    NeutralParam { index: 32, value: 0.0, within: 3.0, categories: &[0, 3, 4] }, // osc4.fm
    NeutralParam { index: 6, value: 0.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] }, // osc1.glide
    NeutralParam { index: 13, value: 0.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] }, // osc2.glide
    NeutralParam { index: 19, value: 0.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] }, // osc3.glide
    NeutralParam { index: 25, value: 0.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] }, // osc4.glide
    NeutralParam { index: 48, value: 0.0, within: 0.0, categories: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] }, // amp.level
    NeutralParam { index: 67, value: 0.0, within: 0.0, categories: &[6] }, // lfo1.amount
    NeutralParam { index: 72, value: 0.0, within: 0.0, categories: &[6] }, // lfo2.amount
    NeutralParam { index: 77, value: 0.0, within: 0.0, categories: &[6] }, // lfo3.amount
    NeutralParam { index: 82, value: 0.0, within: 0.0, categories: &[6] }, // lfo4.amount
    NeutralParam { index: 101, value: 0.0, within: 0.0, categories: &[6] }, // delay1.level
    NeutralParam { index: 103, value: 0.0, within: 0.0, categories: &[6] }, // delay2.level
    NeutralParam { index: 105, value: 0.0, within: 0.0, categories: &[6] }, // delay3.level
];
/// `igfx/param_manifest.json`, which the training reads.
///
/// # Panics
/// Never: the list is plain data.
#[must_use]
pub fn manifest_json() -> String {
    let params: Vec<_> = PARAMS
        .iter()
        .map(|p| {
            serde_json::json!({"id": p.id, "name": p.id, "kind": p.kind, "min": p.min, "max": p.max,
                "default": p.default, "scope": SCOPES[usize::from(p.scope)], "randomize": true})
        })
        .chain(LEFT_OUT.iter().map(|&n| {
            let s = &table::PROGRAM[n];
            serde_json::json!({"id": format!("left_out.{n}"), "name": s.name, "kind": "integer",
                "min": s.min, "max": s.max, "default": s.min, "scope": "ALL", "randomize": false})
        }))
        .collect();
    let manifest = serde_json::json!({"synth": "bluebox", "plugin_crate": "bluebox",
        "polyphony": 1, "sample_rate": 48_000, "scopes": SCOPES, "params": params});
    serde_json::to_string_pretty(&manifest).expect("plain data") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Programs of all kinds of values, some over the lists' ranges.
    fn programs() -> impl Iterator<Item = [u8; 192]> {
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        (0..500).map(move |_| {
            let mut p = table::init_program();
            for (v, s) in p.iter_mut().zip(&table::PROGRAM) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let span = u64::from(s.max - s.min) + 1;
                *v = s.min + u8::try_from((x >> 32) % span).expect("a byte");
            }
            p
        })
    }

    #[test]
    fn values_come_back_as_they_were_written() {
        for (from, mut to) in programs().zip(programs().skip(7)) {
            let mut values = extract(&from);
            apply(&mut to, &values, 0);
            // What a byte can't hold: a width without a pulse, a glide without keys, the sync
            // of an LFO that does nothing.
            for (i, p) in PARAMS.iter().enumerate() {
                match p.at {
                    At::Width(n) if from[n] < 3 => values[i] = 49.0,
                    At::Glide(n) if from[n] == 200 => values[i] = 0.0,
                    _ => {}
                }
            }
            assert_eq!(extract(&to), values);
        }
    }

    #[test]
    fn a_programs_own_values_change_nothing() {
        for p in programs() {
            let mut same = p;
            apply(&mut same, &extract(&p), 0);
            assert_eq!(same, p);
        }
    }

    #[test]
    fn a_scope_and_what_is_left_out_stay_apart() {
        for (from, to) in programs().zip(programs().skip(3)) {
            for scope in (0..).take(SCOPES.len()) {
                let mut p = to;
                apply(&mut p, &extract(&from), scope);
                assert_eq!(p[128..], to[128..]);
                assert!(LEFT_OUT.iter().all(|&n| p[n] == to[n]));
                let values = extract(&p).into_iter().zip(extract(&to));
                for (param, (a, b)) in PARAMS.iter().zip(values) {
                    assert!(
                        scope == 0 || param.scope == scope || a.to_bits() == b.to_bits(),
                        "{}",
                        param.id
                    );
                }
            }
        }
    }

    #[test]
    fn the_list_covers_the_program() {
        let of = |at| match at {
            At::Byte(n)
            | At::Choice(n, _)
            | At::Wave(n)
            | At::Width(n)
            | At::Keys(n)
            | At::Transpose(n)
            | At::Glide(n)
            | At::LfoAmount(n)
            | At::LfoSync(n)
            | At::InOutAmount(n)
            | At::InOutInput(n) => n,
        };
        for n in 0..128 {
            let listed = PARAMS.iter().any(|p| of(p.at) == n);
            assert!(listed != LEFT_OUT.contains(&n), "parameter {n}");
        }
        assert_eq!(DESTS[usize::from(DEST_OFF)], 0);
    }

    #[test]
    fn the_manifest_is_up_to_date() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../igfx/param_manifest.json"
        );
        let text = std::fs::read_to_string(file).expect("igfx/param_manifest.json");
        assert_eq!(text.replace("\r\n", "\n"), manifest_json());
    }
}
