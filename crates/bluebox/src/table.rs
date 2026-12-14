//! The instrument's program parameters in `SysEx` order (the order of the edit buffer and
//! of a program dump): names, ranges and how each value reads.
//!
//! Parameters 0–127 are the program parameters; 128–191 are the 64 sequencer steps
//! (four tracks of 16).

/// How a raw parameter value is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fmt {
    /// The number itself.
    Plain,
    /// `0..=198` shown as −99…+99.
    Bipolar,
    /// Fine tune `0..=100` shown as −50…+50 cents.
    Fine,
    /// Osc 1/2 shape: saw, tri, saw/tri, pulse widths.
    AnalogShape,
    /// Osc 3/4 waveshape 1–128.
    Wave,
    /// Off / On.
    Switch,
    /// Output pan 0–6.
    Pan,
    /// LFO shape.
    LfoShape,
    /// LFO frequency (151–160 are synced to the sequencer).
    LfoFreq,
    /// Modulation destination.
    Dest,
    /// Modulation source.
    Source,
    /// Trigger select 0–13.
    Trigger,
    /// Key off / transpose.
    Transpose,
    /// Clock divide 0–12.
    ClockDiv,
    /// Glide (101–199 fingered, 200 = osc MIDI off).
    Glide,
    /// Key priority mode.
    KeyMode,
    /// 2/4-pole select.
    Poles,
    /// External input mode.
    ExtMode,
    /// Shape modulation source (off / sequence 1–4).
    ShapeMod,
    /// Highpass or distortion: 0–99 on output, 100–199 on input.
    InOut,
    /// Envelope curve.
    EnvCurve,
    /// A sequencer step: 0–100, reset, rest.
    Step,
}

/// One program parameter.
#[derive(Debug, Clone, Copy)]
pub struct Spec {
    /// Display name.
    pub name: &'static str,
    /// Short label for knobs.
    pub short: &'static str,
    /// Lowest raw value.
    pub min: u8,
    /// Highest raw value.
    pub max: u8,
    /// Display format.
    pub fmt: Fmt,
}

const fn p(name: &'static str, short: &'static str, min: u8, max: u8, fmt: Fmt) -> Spec {
    Spec {
        name,
        short,
        min,
        max,
        fmt,
    }
}

use Fmt::{
    AnalogShape, Bipolar, ClockDiv, Dest, EnvCurve, ExtMode, Fine, Glide, InOut, KeyMode, LfoFreq,
    LfoShape, Pan, Plain, Poles, ShapeMod, Source, Switch, Transpose, Trigger, Wave,
};

/// Parameters 0–127.
pub const PROGRAM: [Spec; 128] = [
    p("Osc 1 Frequency", "FREQ", 0, 120, Plain),
    p("Osc 1 Fine", "FINE", 0, 100, Fine),
    p("Osc 1 Shape", "SHAPE", 0, 102, AnalogShape),
    p("Osc 1 Level", "LEVEL", 0, 100, Plain),
    p("Osc 2 Frequency", "FREQ", 0, 120, Plain),
    p("Osc 2 Fine", "FINE", 0, 100, Fine),
    p("Osc 2 Shape", "SHAPE", 0, 102, AnalogShape),
    p("Osc 2 Level", "LEVEL", 0, 100, Plain),
    p("Osc 3 Frequency", "FREQ", 0, 120, Plain),
    p("Osc 3 Fine", "FINE", 0, 100, Fine),
    p("Osc 3 Shape", "SHAPE", 0, 127, Wave),
    p("Osc 3 Level", "LEVEL", 0, 100, Plain),
    p("Osc 4 Frequency", "FREQ", 0, 120, Plain),
    p("Osc 4 Fine", "FINE", 0, 100, Fine),
    p("Osc 4 Shape", "SHAPE", 0, 127, Wave),
    p("Osc 4 Level", "LEVEL", 0, 100, Plain),
    // 16
    p("Filter Cutoff", "CUTOFF", 0, 164, Plain),
    p("Filter Env Amount", "ENV AMT", 0, 198, Bipolar),
    p("Filter Env Attack", "ATTACK", 0, 110, Plain),
    p("Filter Env Decay", "DECAY", 0, 110, Plain),
    p("Filter Env Sustain", "SUSTAIN", 0, 100, Plain),
    p("Filter Env Release", "RELEASE", 0, 110, Plain),
    p("Resonance", "RESO", 0, 100, Plain),
    p("Filter Key Amount", "KEY AMT", 0, 100, Plain),
    // 24
    p("VCA Level", "VCA LEVEL", 0, 100, Plain),
    p("VCA Env Amount", "ENV AMT", 0, 100, Plain),
    p("VCA Env Attack", "ATTACK", 0, 110, Plain),
    p("VCA Env Decay", "DECAY", 0, 110, Plain),
    p("VCA Env Sustain", "SUSTAIN", 0, 100, Plain),
    p("VCA Env Release", "RELEASE", 0, 110, Plain),
    p("Output Pan", "PAN", 0, 6, Pan),
    p("Program Volume", "VOLUME", 0, 100, Plain),
    // 32
    p("Feedback Frequency", "FREQ", 0, 48, Plain),
    p("Feedback Amount", "LEVEL", 0, 100, Plain),
    p("Grunge", "GRUNGE", 0, 1, Switch),
    p("Delay 1 Time", "TIME 1", 0, 166, Plain),
    p("Delay 1 Level", "TAP 1", 0, 100, Plain),
    p("Delay Feedback", "FB DELAY", 0, 100, Plain),
    p("Delay to Filter", "FB FILTER", 0, 100, Plain),
    p("Output Hack", "HACK", 0, 14, Plain),
    // 40
    p("LFO 1 Frequency", "FREQ", 0, 160, LfoFreq),
    p("LFO 1 Shape", "SHAPE", 0, 4, LfoShape),
    p("LFO 1 Amount", "AMOUNT", 0, 200, Plain),
    p("LFO 1 Destination", "DEST", 0, 68, Dest),
    p("LFO 2 Frequency", "FREQ", 0, 160, LfoFreq),
    p("LFO 2 Shape", "SHAPE", 0, 4, LfoShape),
    p("LFO 2 Amount", "AMOUNT", 0, 200, Plain),
    p("LFO 2 Destination", "DEST", 0, 68, Dest),
    // 48
    p("Env 3 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Env 3 Destination", "DEST", 0, 68, Dest),
    p("Env 3 Attack", "ATTACK", 0, 110, Plain),
    p("Env 3 Decay", "DECAY", 0, 110, Plain),
    p("Env 3 Sustain", "SUSTAIN", 0, 100, Plain),
    p("Env 3 Release", "RELEASE", 0, 110, Plain),
    p("Trigger Select", "TRIGGER", 0, 13, Trigger),
    p("Key Off / Transpose", "TRANSPOSE", 0, 73, Transpose),
    // 56
    p("Seq 1 Destination", "DEST", 0, 75, Dest),
    p("Seq 2 Destination", "DEST", 0, 75, Dest),
    p("Seq 3 Destination", "DEST", 0, 75, Dest),
    p("Seq 4 Destination", "DEST", 0, 75, Dest),
    p("Noise Volume", "NOISE", 0, 100, Plain),
    p("External Input Volume", "EXT IN", 0, 100, Plain),
    p("External Input Mode", "EXT MODE", 0, 3, ExtMode),
    p("Input Hack", "IN HACK", 0, 14, Plain),
    // 64
    p("Osc 1 Glide", "GLIDE", 0, 200, Glide),
    p("Sync 2 to 1", "SYNC", 0, 1, Switch),
    p("Program Tempo", "TEMPO", 30, 250, Plain),
    p("Clock Divide", "CLOCK DIV", 0, 12, ClockDiv),
    p("Osc 2 Glide", "GLIDE", 0, 200, Glide),
    p("Osc Slop", "SLOP", 0, 5, Plain),
    p("Pitch Bend Range", "BEND", 0, 12, Plain),
    p("Key Mode", "KEY MODE", 0, 5, KeyMode),
    // 72
    p("Osc 3 Glide", "GLIDE", 0, 200, Glide),
    p("FM 4 to 3", "FM 4>3", 0, 100, Plain),
    p("Osc 3 Shape Mod", "SHAPE MOD", 0, 4, ShapeMod),
    p("Ring Mod 4 to 3", "RING 4>3", 0, 100, Plain),
    p("Osc 4 Glide", "GLIDE", 0, 200, Glide),
    p("FM 3 to 4", "FM 3>4", 0, 100, Plain),
    p("Osc 4 Shape Mod", "SHAPE MOD", 0, 4, ShapeMod),
    p("Ring Mod 3 to 4", "RING 3>4", 0, 100, Plain),
    // 80
    p("Filter Poles", "POLES", 0, 1, Poles),
    p("Filter Env Velocity", "VELO", 0, 100, Plain),
    p("Filter Audio Mod", "AUDIO MOD", 0, 100, Plain),
    p("Filter Split", "L/R SPLIT", 0, 100, Plain),
    p("Highpass", "HIGHPASS", 0, 199, InOut),
    p("Mod 1 Source", "SOURCE", 0, 24, Source),
    p("Mod 1 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod 1 Destination", "DEST", 0, 68, Dest),
    // 88
    p("Envelope Curve", "CURVE", 0, 1, EnvCurve),
    p("VCA Env Velocity", "VELO", 0, 100, Plain),
    p("Mod 2 Source", "SOURCE", 0, 24, Source),
    p("Mod 2 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod 2 Destination", "DEST", 0, 68, Dest),
    p("Mod 3 Source", "SOURCE", 0, 24, Source),
    p("Mod 3 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod 3 Destination", "DEST", 0, 68, Dest),
    // 96
    p("Mod 4 Source", "SOURCE", 0, 24, Source),
    p("Mod 4 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod 4 Destination", "DEST", 0, 68, Dest),
    p("Delay 2 Time", "TIME 2", 0, 166, Plain),
    p("Delay 2 Level", "TAP 2", 0, 100, Plain),
    p("Delay 3 Time", "TIME 3", 0, 166, Plain),
    p("Delay 3 Level", "TAP 3", 0, 100, Plain),
    p("Distortion", "DISTORT", 0, 199, InOut),
    // 104
    p("LFO 3 Frequency", "FREQ", 0, 160, LfoFreq),
    p("LFO 3 Shape", "SHAPE", 0, 4, LfoShape),
    p("LFO 3 Amount", "AMOUNT", 0, 200, Plain),
    p("LFO 3 Destination", "DEST", 0, 68, Dest),
    p("LFO 4 Frequency", "FREQ", 0, 160, LfoFreq),
    p("LFO 4 Shape", "SHAPE", 0, 4, LfoShape),
    p("LFO 4 Amount", "AMOUNT", 0, 200, Plain),
    p("LFO 4 Destination", "DEST", 0, 68, Dest),
    // 112
    p("Env 3 Delay", "DELAY", 0, 100, Plain),
    p("Env 3 Velocity", "VELO", 0, 100, Plain),
    p("Ext Peak Amount", "AMOUNT", 0, 198, Bipolar),
    p("Ext Peak Destination", "DEST", 0, 68, Dest),
    p("Ext Follower Amount", "AMOUNT", 0, 198, Bipolar),
    p("Ext Follower Destination", "DEST", 0, 68, Dest),
    p("Velocity Amount", "AMOUNT", 0, 198, Bipolar),
    p("Velocity Destination", "DEST", 0, 68, Dest),
    // 120
    p("Mod Wheel Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod Wheel Destination", "DEST", 0, 68, Dest),
    p("Pressure Amount", "AMOUNT", 0, 198, Bipolar),
    p("Pressure Destination", "DEST", 0, 68, Dest),
    p("Breath Amount", "AMOUNT", 0, 198, Bipolar),
    p("Breath Destination", "DEST", 0, 68, Dest),
    p("Foot Amount", "AMOUNT", 0, 198, Bipolar),
    p("Foot Destination", "DEST", 0, 68, Dest),
];

/// Sequencer step value: reset (the track restarts at step 1).
pub const STEP_RESET: u8 = 101;
/// Sequencer step value: rest (track 1 only: the step does not trigger the envelopes).
pub const STEP_REST: u8 = 102;

/// Modulation destinations 0–68, then the sequencer-only 69–75. With the thru-zero FM
/// extension, 69–74 in the mod matrix are the TZFM destinations instead.
pub const DESTS: [&str; 76] = [
    "OFF",
    "OSC 1 FREQ",
    "OSC 2 FREQ",
    "OSC 3 FREQ",
    "OSC 4 FREQ",
    "OSC ALL FREQ",
    "OSC 1 LEVEL",
    "OSC 2 LEVEL",
    "OSC 3 LEVEL",
    "OSC 4 LEVEL",
    "OSC ALL LEVEL",
    "NOISE LEVEL",
    "EXT IN LEVEL",
    "OSC 1 PW",
    "OSC 2 PW",
    "OSC ALL PW",
    "FM 4>3",
    "FM 3>4",
    "RING 4>3",
    "RING 3>4",
    "FILTER CUTOFF",
    "FILTER SPLIT",
    "RESONANCE",
    "HIGHPASS",
    "VCA",
    "PAN",
    "FEEDBACK FREQ",
    "FEEDBACK AMT",
    "DELAY TIME 1",
    "DELAY TIME 2",
    "DELAY TIME 3",
    "DELAY TIME ALL",
    "DELAY AMT 1",
    "DELAY AMT 2",
    "DELAY AMT 3",
    "DELAY AMT ALL",
    "DELAY FB 1",
    "DELAY FB 2",
    "LFO 1 FREQ",
    "LFO 2 FREQ",
    "LFO 3 FREQ",
    "LFO 4 FREQ",
    "LFO ALL FREQ",
    "LFO 1 AMT",
    "LFO 2 AMT",
    "LFO 3 AMT",
    "LFO 4 AMT",
    "LFO ALL AMT",
    "ENV 1 AMT",
    "ENV 2 AMT",
    "ENV 3 AMT",
    "ENV ALL AMT",
    "ENV 1 ATTACK",
    "ENV 2 ATTACK",
    "ENV 3 ATTACK",
    "ENV ALL ATTACK",
    "ENV 1 DECAY",
    "ENV 2 DECAY",
    "ENV 3 DECAY",
    "ENV ALL DECAY",
    "ENV 1 RELEASE",
    "ENV 2 RELEASE",
    "ENV 3 RELEASE",
    "ENV ALL RELEASE",
    "FILTER L CUTOFF",
    "FILTER R CUTOFF",
    "FILTER L RESO",
    "FILTER R RESO",
    "DISTORTION",
    "TEMPO MULT",
    "MIDI NOTE OUT",
    "MIDI VELO OUT",
    "MIDI MW OUT",
    "MIDI PRESS OUT",
    "MIDI BREATH OUT",
    "MIDI FOOT OUT",
];

/// Modulation sources 0–24.
pub const SOURCES: [&str; 25] = [
    "OFF",
    "SEQ 1",
    "SEQ 2",
    "SEQ 3",
    "SEQ 4",
    "LFO 1",
    "LFO 2",
    "LFO 3",
    "LFO 4",
    "FILTER ENV",
    "AMP ENV",
    "ENV 3",
    "EXT PEAK",
    "EXT FOLLOW",
    "PITCH BEND",
    "MOD WHEEL",
    "PRESSURE",
    "BREATH",
    "FOOT",
    "VELOCITY",
    "NOTE NUMBER",
    "EXPRESSION",
    "NOISE",
    "OSC 3",
    "OSC 4",
];

/// LFO shapes.
pub const LFO_SHAPES: [&str; 5] = ["TRI", "REV SAW", "SAW", "SQUARE", "RANDOM"];
/// LFO shapes, long names.
pub const LFO_SHAPE_NAMES: [&str; 5] = ["TRIANGLE", "REVERSE SAW", "SAWTOOTH", "SQUARE", "RANDOM"];

/// Trigger select modes.
pub const TRIGGERS: [&str; 14] = [
    "ALL",
    "SEQ",
    "MIDI",
    "MIDI RESET",
    "COMBO",
    "COMBO RESET",
    "EXT ENV",
    "EXT ENV RST",
    "EXT SEQ",
    "EXT SEQ RST",
    "KEY ONCE",
    "KEY ONCE RST",
    "EXT ONCE",
    "KEY HIT ONCE",
];

/// Clock divide settings.
pub const CLOCK_DIVS: [&str; 13] = [
    "2N", "4N", "8N", "8H", "8S", "8T", "16N", "16H", "16S", "16T", "32N", "32T", "64T",
];

/// Output pan settings.
pub const PANS: [&str; 7] = [
    "L/R FULL", "L/R MOST", "L/R SOME", "MONO", "R/L SOME", "R/L MOST", "R/L FULL",
];
/// Key priority modes.
pub const KEY_MODES: [&str; 6] = [
    "LOW",
    "LOW RETRIG",
    "HIGH",
    "HIGH RETRIG",
    "LAST",
    "LAST RETRIG",
];
/// External input modes.
pub const EXT_MODES: [&str; 4] = ["STEREO", "LEFT", "RIGHT", "L AUDIO R CTRL"];

/// A raw value as text.
#[must_use]
pub fn format(fmt: Fmt, v: i32) -> String {
    let pick = |t: &[&str]| {
        usize::try_from(v)
            .ok()
            .and_then(|i| t.get(i))
            .map_or_else(|| v.to_string(), |s| (*s).to_owned())
    };
    match fmt {
        Fmt::Plain => v.to_string(),
        Fmt::Bipolar => signed(v - 99),
        Fmt::Fine => signed(v - 50),
        Fmt::AnalogShape => match v {
            0 => "SAW".into(),
            1 => "TRI".into(),
            2 => "SAW/TRI".into(),
            _ => format!("PULSE {}", v - 3),
        },
        Fmt::Wave => format!("WAVE {}", v + 1),
        Fmt::Switch => if v == 0 { "OFF" } else { "ON" }.into(),
        Fmt::Pan => pick(&PANS),
        Fmt::LfoShape => pick(&LFO_SHAPES),
        Fmt::LfoFreq => match v {
            ..=150 => v.to_string(),
            151..=155 => format!("SEQ/{}", 1 << (156 - v)),
            _ => format!("{}/STEP", 1 << (v - 156).min(4)),
        },
        Fmt::Dest => pick(&DESTS),
        Fmt::Source => pick(&SOURCES),
        Fmt::Trigger => pick(&TRIGGERS),
        Fmt::Transpose => {
            if v == 0 {
                "OFF".into()
            } else {
                signed(v - 37)
            }
        }
        Fmt::ClockDiv => pick(&CLOCK_DIVS),
        Fmt::Glide => match v {
            ..=100 => v.to_string(),
            200.. => "OFF".into(),
            _ => format!("FING {}", v - 100),
        },
        Fmt::KeyMode => pick(&KEY_MODES),
        Fmt::Poles => if v == 0 { "2-POLE" } else { "4-POLE" }.into(),
        Fmt::ExtMode => pick(&EXT_MODES),
        Fmt::ShapeMod => {
            if v == 0 {
                "OFF".into()
            } else {
                format!("SEQ {v}")
            }
        }
        Fmt::InOut => {
            if v < 100 {
                format!("OUT {v}")
            } else {
                format!("IN {}", v - 100)
            }
        }
        Fmt::EnvCurve => if v == 0 { "EXP" } else { "LIN" }.into(),
        Fmt::Step => match u8::try_from(v).unwrap_or(0) {
            STEP_RESET => "RST".into(),
            STEP_REST => "OFF".into(),
            _ => v.to_string(),
        },
    }
}

fn signed(v: i32) -> String {
    if v > 0 {
        format!("+{v}")
    } else {
        v.to_string()
    }
}

/// The program a fresh instance starts with: two saws a fifth-cent apart, open filter,
/// organ-style VCA, keys on, sequencer silent.
#[must_use]
pub fn init_program() -> [u8; 192] {
    let mut p = [0u8; 192];
    for o in 0..4 {
        p[o * 4] = 24; // C
        p[o * 4 + 1] = 50; // fine centred
    }
    p[3] = 100;
    p[7] = 100;
    p[5] = 53;
    p[16] = 120;
    p[17] = 99;
    p[20] = 100;
    p[25] = 100;
    p[28] = 100;
    p[29] = 20;
    p[30] = 3;
    p[31] = 75;
    for n in [48, 86, 91, 94, 97, 114, 116, 118, 120, 122, 124, 126] {
        p[n] = 99; // bipolar amounts at zero
    }
    p[54] = 2; // MIDI notes trigger
    p[55] = 37; // keys on, no transpose
    p[66] = 120;
    p[67] = 6; // 16ths
    p[70] = 2;
    p[80] = 1;
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_from_the_firmware_trace() {
        // Maxima read from the PIC's limit table agree with the names here.
        assert_eq!(PROGRAM[16].max, 164);
        assert_eq!(PROGRAM[35].max, 166);
        assert_eq!(PROGRAM[54].max, 13);
        assert_eq!(PROGRAM[55].max, 73);
        assert_eq!(PROGRAM[66].max, 250);
        assert_eq!(PROGRAM[67].max, 12);
    }

    #[test]
    fn formats() {
        assert_eq!(format(Fmt::Transpose, 37), "0");
        assert_eq!(format(Fmt::Transpose, 0), "OFF");
        assert_eq!(format(Fmt::Bipolar, 0), "-99");
        assert_eq!(format(Fmt::LfoFreq, 151), "SEQ/32");
        assert_eq!(format(Fmt::LfoFreq, 160), "16/STEP");
        assert_eq!(format(Fmt::Step, 101), "RST");
        assert_eq!(format(Fmt::AnalogShape, 53), "PULSE 50");
    }

    #[test]
    fn init_program_is_in_range() {
        let p = init_program();
        for (n, s) in PROGRAM.iter().enumerate() {
            assert!((s.min..=s.max).contains(&p[n]), "{n} {}", s.name);
        }
    }
}
