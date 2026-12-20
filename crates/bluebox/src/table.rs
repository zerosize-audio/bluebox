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
    /// Sequencer modulation destination (0–68, sequencer-only 69–75, Mod Slot amounts 76–80).
    Dest,
    /// Non-sequencer modulation destination (0–68, FM 69–74, Mod Slot amounts 75–79).
    ModDest,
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
    LfoShape, ModDest, Pan, Plain, Poles, ShapeMod, Source, Switch, Transpose, Trigger, Wave,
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
    p("LFO 1 Destination", "DEST", 0, 79, ModDest),
    p("LFO 2 Frequency", "FREQ", 0, 160, LfoFreq),
    p("LFO 2 Shape", "SHAPE", 0, 4, LfoShape),
    p("LFO 2 Amount", "AMOUNT", 0, 200, Plain),
    p("LFO 2 Destination", "DEST", 0, 79, ModDest),
    // 48
    p("Env 3 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Env 3 Destination", "DEST", 0, 79, ModDest),
    p("Env 3 Attack", "ATTACK", 0, 110, Plain),
    p("Env 3 Decay", "DECAY", 0, 110, Plain),
    p("Env 3 Sustain", "SUSTAIN", 0, 100, Plain),
    p("Env 3 Release", "RELEASE", 0, 110, Plain),
    p("Trigger Select", "TRIGGER", 0, 13, Trigger),
    p("Key Off / Transpose", "TRANSPOSE", 0, 73, Transpose),
    // 56
    p("Seq 1 Destination", "DEST", 0, 80, Dest),
    p("Seq 2 Destination", "DEST", 0, 80, Dest),
    p("Seq 3 Destination", "DEST", 0, 80, Dest),
    p("Seq 4 Destination", "DEST", 0, 80, Dest),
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
    p("Mod 1 Source", "SOURCE", 0, 26, Source),
    p("Mod 1 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod 1 Destination", "DEST", 0, 79, ModDest),
    // 88
    p("Envelope Curve", "CURVE", 0, 1, EnvCurve),
    p("VCA Env Velocity", "VELO", 0, 100, Plain),
    p("Mod 2 Source", "SOURCE", 0, 26, Source),
    p("Mod 2 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod 2 Destination", "DEST", 0, 79, ModDest),
    p("Mod 3 Source", "SOURCE", 0, 26, Source),
    p("Mod 3 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod 3 Destination", "DEST", 0, 79, ModDest),
    // 96
    p("Mod 4 Source", "SOURCE", 0, 26, Source),
    p("Mod 4 Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod 4 Destination", "DEST", 0, 79, ModDest),
    p("Delay 2 Time", "TIME 2", 0, 166, Plain),
    p("Delay 2 Level", "TAP 2", 0, 100, Plain),
    p("Delay 3 Time", "TIME 3", 0, 166, Plain),
    p("Delay 3 Level", "TAP 3", 0, 100, Plain),
    p("Distortion", "DISTORT", 0, 199, InOut),
    // 104
    p("LFO 3 Frequency", "FREQ", 0, 160, LfoFreq),
    p("LFO 3 Shape", "SHAPE", 0, 4, LfoShape),
    p("LFO 3 Amount", "AMOUNT", 0, 200, Plain),
    p("LFO 3 Destination", "DEST", 0, 79, ModDest),
    p("LFO 4 Frequency", "FREQ", 0, 160, LfoFreq),
    p("LFO 4 Shape", "SHAPE", 0, 4, LfoShape),
    p("LFO 4 Amount", "AMOUNT", 0, 200, Plain),
    p("LFO 4 Destination", "DEST", 0, 79, ModDest),
    // 112
    p("Env 3 Delay", "DELAY", 0, 100, Plain),
    p("Env 3 Velocity", "VELO", 0, 100, Plain),
    p("Ext Peak Amount", "AMOUNT", 0, 198, Bipolar),
    p("Ext Peak Destination", "DEST", 0, 79, ModDest),
    p("Ext Follower Amount", "AMOUNT", 0, 198, Bipolar),
    p("Ext Follower Destination", "DEST", 0, 79, ModDest),
    p("Velocity Amount", "AMOUNT", 0, 198, Bipolar),
    p("Velocity Destination", "DEST", 0, 79, ModDest),
    // 120
    p("Mod Wheel Amount", "AMOUNT", 0, 198, Bipolar),
    p("Mod Wheel Destination", "DEST", 0, 79, ModDest),
    p("Pressure Amount", "AMOUNT", 0, 198, Bipolar),
    p("Pressure Destination", "DEST", 0, 79, ModDest),
    p("Breath Amount", "AMOUNT", 0, 198, Bipolar),
    p("Breath Destination", "DEST", 0, 79, ModDest),
    p("Foot Amount", "AMOUNT", 0, 198, Bipolar),
    p("Foot Destination", "DEST", 0, 79, ModDest),
];

/// Sequencer step value: reset (the track restarts at step 1).
pub const STEP_RESET: u8 = 101;
/// Sequencer step value: rest (track 1 only: the step does not trigger the envelopes).
pub const STEP_REST: u8 = 102;

/// Modulation destinations 0–68, sequencer-only 69–75, and sequencer mod-slot amounts
/// 76–80. With the thru-zero FM extension, 69–79 in the non-sequencer mod matrix use
/// [`EXT_DESTS`] instead.
pub const DESTS: [&str; 81] = [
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
    "MOD 1 AMT",
    "MOD 2 AMT",
    "MOD 3 AMT",
    "MOD 4 AMT",
    "MOD ALL AMT",
];

/// Extended non-sequencer modulation destinations 69–79 (`Fmt::ModDest`):
/// linear/thru-zero FM (69–74) and mod-slot amounts (75–79). They are Bluebox additions,
/// so each label ends in `*`.
pub const EXT_DESTS: [&str; 11] = [
    "FM 3→1*",
    "FM 4→2*",
    "FM 4→3*",
    "FM 3→4*",
    "FM 2→1*",
    "FM 1→2*",
    "MOD 1 AMT*",
    "MOD 2 AMT*",
    "MOD 3 AMT*",
    "MOD 4 AMT*",
    "MOD ALL AMT*",
];

/// Modulation sources 0–24, plus the emulator's analog oscillator sources 25–26 (marked
/// `*`, like every Bluebox addition that the original instrument does not have).
pub const SOURCES: [&str; 27] = [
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
    "OSC 1*",
    "OSC 2*",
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
        Fmt::ModDest => match usize::try_from(v) {
            Ok(i) if i < 69 => DESTS[i].to_owned(),
            Ok(i) if i < 69 + EXT_DESTS.len() => EXT_DESTS[i - 69].to_owned(),
            _ => v.to_string(),
        },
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

/// Reads typed text back as a value in `lo..=hi` shown by `fmt`: the inverse of
/// [`format`], for typing a value in. One rule serves every format, by what the values
/// read as rather than by kind of parameter:
///
/// 1. text that reads exactly as a value's label (case and spacing aside) picks it;
/// 2. a number picks the value whose label is that number (`+5`, `-12`, `40`), else the
///    value whose label ends in it (`WAVE 5`, `PULSE 40`, `FING 3`); a number past the
///    ends picks the nearest such value, and a fraction is rounded;
/// 3. otherwise text that begins exactly one label picks it (`TRI`, `lfo 2`).
///
/// Returns `None` when the text picks nothing.
#[must_use]
pub fn parse(fmt: Fmt, lo: i32, hi: i32, text: &str) -> Option<i32> {
    let norm = |s: &str| {
        s.trim_end_matches('*')
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_uppercase()
    };
    let typed = norm(text.trim().trim_end_matches('%'));
    if typed.is_empty() {
        return None;
    }
    let labels: Vec<(i32, String)> = (lo..=hi).map(|v| (v, norm(&format(fmt, v)))).collect();
    if let Some((v, _)) = labels.iter().find(|(_, l)| *l == typed) {
        return Some(*v);
    }
    if let Ok(x) = typed.replace(' ', "").parse::<f64>()
        && x.is_finite()
    {
        let n = x.round();
        let whole = |l: &str| l.parse::<i32>().ok();
        let tail = |l: &str| {
            let start = l.rfind(|c: char| !c.is_ascii_digit()).map_or(0, |i| i + 1);
            l[start..].parse::<i32>().ok()
        };
        for read in [whole, tail] {
            let nearest = labels
                .iter()
                .filter_map(|(v, l)| read(l).map(|k| (*v, f64::from(k))))
                .min_by(|a, b| (a.1 - n).abs().total_cmp(&(b.1 - n).abs()));
            if let Some((v, _)) = nearest {
                return Some(v);
            }
        }
        return None;
    }
    let mut starts = labels.iter().filter(|(_, l)| l.starts_with(&typed));
    match (starts.next(), starts.next()) {
        (Some((v, _)), None) => Some(*v),
        _ => None,
    }
}

fn signed(v: i32) -> String {
    if v > 0 {
        format!("+{v}")
    } else {
        v.to_string()
    }
}

/// The highest modulation destination the original instrument has outside the sequencer.
pub const HARDWARE_MOD_DEST_MAX: u8 = 68;
/// The highest modulation source the original instrument has.
pub const HARDWARE_SOURCE_MAX: u8 = 24;

/// `program` lowered to what the original instrument supports, for a program dump it can
/// load, with the number of settings that changed. Bluebox's own modulation destinations
/// (`FM 3→1*` … `MOD ALL AMT*`) and sources (`OSC 1*`, `OSC 2*`) have no hardware
/// equivalent, so their routings are dropped: the destination or source becomes OFF.
#[must_use]
pub fn for_hardware(program: &[u8; 192]) -> ([u8; 192], usize) {
    let mut out = *program;
    let mut lowered = 0;
    for (v, spec) in out.iter_mut().zip(PROGRAM.iter()) {
        let max = match spec.fmt {
            Fmt::ModDest => HARDWARE_MOD_DEST_MAX,
            Fmt::Source => HARDWARE_SOURCE_MAX,
            _ => continue,
        };
        if *v > max {
            *v = 0;
            lowered += 1;
        }
    }
    (out, lowered)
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

    /// Every label of every parameter reads back as its own value.
    #[test]
    fn every_label_parses_back_to_its_value() {
        for (n, spec) in PROGRAM.iter().enumerate() {
            let (lo, hi) = (i32::from(spec.min), i32::from(spec.max));
            for v in lo..=hi {
                let label = format(spec.fmt, v);
                let first = (lo..=hi).find(|&w| format(spec.fmt, w) == label);
                assert_eq!(
                    parse(spec.fmt, lo, hi, &label),
                    first,
                    "parameter {n} label {label:?}"
                );
                assert_eq!(
                    parse(spec.fmt, lo, hi, &label.to_lowercase()),
                    first,
                    "parameter {n} label {label:?} in lower case"
                );
            }
        }
    }

    #[test]
    fn numbers_read_as_the_value_shown() {
        // Bipolar −99…+99 over 0..=198.
        assert_eq!(parse(Fmt::Bipolar, 0, 198, "0"), Some(99));
        // The `*` that marks a Bluebox addition is optional when typing.
        assert_eq!(parse(Fmt::Source, 0, 26, "osc 1"), Some(25));
        assert_eq!(parse(Fmt::Source, 0, 26, "OSC 2*"), Some(26));
        assert_eq!(parse(Fmt::Source, 0, 26, "osc 3"), Some(23));
        assert_eq!(parse(Fmt::ModDest, 0, 79, "fm 3→1"), Some(69));
        assert_eq!(parse(Fmt::ModDest, 0, 79, "MOD ALL AMT*"), Some(79));
        assert_eq!(parse(Fmt::Bipolar, 0, 198, "-20"), Some(79));
        assert_eq!(parse(Fmt::Bipolar, 0, 198, " +20 "), Some(119));
        assert_eq!(parse(Fmt::Bipolar, 0, 198, "500"), Some(198));
        assert_eq!(parse(Fmt::Bipolar, 0, 198, "-500"), Some(0));
        // Fine −50…+50, fractions round.
        assert_eq!(parse(Fmt::Fine, 0, 100, "12.6"), Some(63));
        // Plain with a percent sign, clamped at the ends.
        assert_eq!(parse(Fmt::Plain, 0, 100, "42%"), Some(42));
        assert_eq!(parse(Fmt::Plain, 0, 100, "250"), Some(100));
        // A number picks the label ending in it.
        assert_eq!(parse(Fmt::Wave, 0, 127, "5"), Some(4));
        assert_eq!(parse(Fmt::Wave, 0, 127, "999"), Some(127));
        assert_eq!(parse(Fmt::AnalogShape, 0, 102, "40"), Some(43));
        // Transpose: "0" is no transposition, not OFF.
        assert_eq!(parse(Fmt::Transpose, 0, 73, "0"), Some(37));
        assert_eq!(parse(Fmt::Transpose, 0, 73, "off"), Some(0));
        // Glide: a plain number before a fingered one.
        assert_eq!(parse(Fmt::Glide, 0, 200, "5"), Some(5));
        assert_eq!(parse(Fmt::Glide, 0, 200, "fing 5"), Some(105));
    }

    #[test]
    fn names_read_by_a_unique_beginning() {
        assert_eq!(parse(Fmt::AnalogShape, 0, 102, "saw/"), Some(2));
        assert_eq!(parse(Fmt::AnalogShape, 0, 102, "tri"), Some(1));
        assert_eq!(parse(Fmt::Switch, 0, 1, "on"), Some(1));
        // "SAW" alone is a label; "S" begins two.
        assert_eq!(parse(Fmt::AnalogShape, 0, 102, "saw"), Some(0));
        assert_eq!(parse(Fmt::AnalogShape, 0, 102, "s"), None);
        assert_eq!(parse(Fmt::Switch, 0, 1, ""), None);
        assert_eq!(parse(Fmt::Switch, 0, 1, "maybe"), None);
    }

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

    /// FNV-1a over `text`: a stable fingerprint for long tables.
    fn fnv(text: &str) -> u64 {
        text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    fn dump_program() -> String {
        use std::fmt::Write;
        PROGRAM
            .iter()
            .enumerate()
            .fold(String::new(), |mut out, (n, s)| {
                let _ = writeln!(
                    out,
                    "{n}|{}|{}|{}|{}|{:?}",
                    s.name, s.short, s.min, s.max, s.fmt
                );
                out
            })
    }

    #[test]
    fn the_parameter_table_is_unchanged() {
        // Names, ranges and formats are part of saved projects and of the host's view.
        let dump = dump_program();
        assert_eq!(fnv(&dump), PROGRAM_FINGERPRINT, "{dump}");
    }

    const PROGRAM_FINGERPRINT: u64 = 13_203_960_995_415_262_994;

    #[test]
    fn every_parameter_has_a_sane_range_and_name() {
        for (n, s) in PROGRAM.iter().enumerate() {
            assert!(s.min <= s.max, "{n}");
            assert!(!s.name.is_empty() && !s.short.is_empty(), "{n}");
            assert_eq!(s.short, s.short.to_uppercase(), "{n}");
        }
        assert_eq!(PROGRAM.iter().filter(|s| s.min != 0).count(), MIN_NONZERO);
    }

    #[test]
    fn programs_for_the_hardware_drop_bluebox_routings() {
        let init = init_program();
        assert_eq!(for_hardware(&init), (init, 0));
        let dest = |name: &str| {
            PROGRAM
                .iter()
                .position(|s| s.name == name)
                .expect("parameter")
        };
        let mut p = init;
        p[dest("LFO 1 Destination")] = 69; // FM 3→1*
        p[dest("Mod 2 Destination")] = 79; // MOD ALL AMT*
        p[dest("Mod 3 Source")] = 25; // OSC 1*
        p[dest("Mod 4 Source")] = 24; // OSC 4: hardware, kept
        p[dest("Foot Destination")] = 68; // the last hardware destination, kept
        let mut want = p;
        want[dest("LFO 1 Destination")] = 0;
        want[dest("Mod 2 Destination")] = 0;
        want[dest("Mod 3 Source")] = 0;
        assert_eq!(for_hardware(&p), (want, 3));
        // Every value that is left is one the hardware has.
        let (hw, _) = for_hardware(&[255; 192]);
        for (n, s) in PROGRAM.iter().enumerate() {
            match s.fmt {
                Fmt::ModDest => assert!(hw[n] <= HARDWARE_MOD_DEST_MAX, "{n}"),
                Fmt::Source => assert!(hw[n] <= HARDWARE_SOURCE_MAX, "{n}"),
                _ => {}
            }
        }
        assert_eq!(SOURCES[usize::from(HARDWARE_SOURCE_MAX)], "OSC 4");
        assert!(!DESTS[usize::from(HARDWARE_MOD_DEST_MAX)].ends_with('*'));
    }

    const MIN_NONZERO: usize = 1;

    #[test]
    fn table_formats_cover_their_ranges() {
        // Every value a table-backed parameter can take reads as a name, not a number.
        for (n, s) in PROGRAM.iter().enumerate() {
            if s.fmt == Fmt::ModDest {
                for v in s.min..=s.max {
                    let want = if v < 69 {
                        DESTS[usize::from(v)]
                    } else {
                        EXT_DESTS[usize::from(v - 69)]
                    };
                    assert_eq!(format(s.fmt, i32::from(v)), want, "{n} {v}");
                }
                continue;
            }
            let table: &[&str] = match s.fmt {
                Fmt::Pan => &PANS,
                Fmt::LfoShape => &LFO_SHAPES,
                Fmt::Dest => &DESTS,
                Fmt::Source => &SOURCES,
                Fmt::Trigger => &TRIGGERS,
                Fmt::ClockDiv => &CLOCK_DIVS,
                Fmt::KeyMode => &KEY_MODES,
                Fmt::ExtMode => &EXT_MODES,
                _ => continue,
            };
            for v in s.min..=s.max {
                assert_eq!(
                    format(s.fmt, i32::from(v)),
                    table[usize::from(v)],
                    "{n} {v}"
                );
            }
        }
    }

    #[test]
    fn name_lists_are_unchanged() {
        assert_eq!(DESTS.len(), 81);
        assert_eq!(SOURCES.len(), 27);
        assert_eq!(
            (
                DESTS[0], DESTS[20], DESTS[68], DESTS[75], DESTS[76], DESTS[80]
            ),
            (
                "OFF",
                "FILTER CUTOFF",
                "DISTORTION",
                "MIDI FOOT OUT",
                "MOD 1 AMT",
                "MOD ALL AMT"
            )
        );
        assert_eq!(
            (
                SOURCES[0],
                SOURCES[9],
                SOURCES[24],
                SOURCES[25],
                SOURCES[26]
            ),
            ("OFF", "FILTER ENV", "OSC 4", "OSC 1*", "OSC 2*")
        );
        assert_eq!(
            fnv(&[
                &DESTS[..],
                &SOURCES,
                &LFO_SHAPES,
                &LFO_SHAPE_NAMES,
                &TRIGGERS,
                &CLOCK_DIVS,
                &PANS,
                &KEY_MODES,
                &EXT_MODES
            ]
            .concat()
            .join("|")),
            NAMES_FINGERPRINT
        );
    }

    const NAMES_FINGERPRINT: u64 = 8_387_753_247_358_468_742;

    #[test]
    fn table_formats_fall_back_to_the_number_outside_their_lists() {
        assert_eq!(format(Fmt::Pan, 7), "7");
        assert_eq!(format(Fmt::Pan, -1), "-1");
        assert_eq!(format(Fmt::Dest, 81), "81");
        assert_eq!(format(Fmt::Source, 27), "27");
        assert_eq!(format(Fmt::LfoShape, 5), "5");
        assert_eq!(format(Fmt::Trigger, 14), "14");
        assert_eq!(format(Fmt::ClockDiv, 13), "13");
        assert_eq!(format(Fmt::KeyMode, 6), "6");
        assert_eq!(format(Fmt::ExtMode, 4), "4");
    }

    #[test]
    fn every_format_reads_as_before() {
        let cases: &[(Fmt, i32, &str)] = &[
            (Fmt::Plain, 0, "0"),
            (Fmt::Plain, 250, "250"),
            (Fmt::Bipolar, 99, "0"),
            (Fmt::Bipolar, 100, "+1"),
            (Fmt::Bipolar, 198, "+99"),
            (Fmt::Fine, 0, "-50"),
            (Fmt::Fine, 50, "0"),
            (Fmt::Fine, 100, "+50"),
            (Fmt::AnalogShape, 0, "SAW"),
            (Fmt::AnalogShape, 1, "TRI"),
            (Fmt::AnalogShape, 2, "SAW/TRI"),
            (Fmt::AnalogShape, 3, "PULSE 0"),
            (Fmt::AnalogShape, 102, "PULSE 99"),
            (Fmt::Wave, 0, "WAVE 1"),
            (Fmt::Wave, 127, "WAVE 128"),
            (Fmt::Switch, 0, "OFF"),
            (Fmt::Switch, 1, "ON"),
            (Fmt::Switch, 7, "ON"),
            (Fmt::Pan, 0, "L/R FULL"),
            (Fmt::Pan, 3, "MONO"),
            (Fmt::Pan, 6, "R/L FULL"),
            (Fmt::LfoShape, 4, "RANDOM"),
            (Fmt::LfoFreq, 0, "0"),
            (Fmt::LfoFreq, 150, "150"),
            (Fmt::LfoFreq, 151, "SEQ/32"),
            (Fmt::LfoFreq, 152, "SEQ/16"),
            (Fmt::LfoFreq, 155, "SEQ/2"),
            (Fmt::LfoFreq, 156, "1/STEP"),
            (Fmt::LfoFreq, 157, "2/STEP"),
            (Fmt::LfoFreq, 159, "8/STEP"),
            (Fmt::LfoFreq, 160, "16/STEP"),
            (Fmt::LfoFreq, 200, "16/STEP"),
            (Fmt::Dest, 0, "OFF"),
            (Fmt::Dest, 75, "MIDI FOOT OUT"),
            (Fmt::Dest, 76, "MOD 1 AMT"),
            (Fmt::Dest, 79, "MOD 4 AMT"),
            (Fmt::Dest, 80, "MOD ALL AMT"),
            (Fmt::ModDest, 69, "FM 3→1*"),
            (Fmt::ModDest, 73, "FM 2→1*"),
            (Fmt::ModDest, 74, "FM 1→2*"),
            (Fmt::ModDest, 75, "MOD 1 AMT*"),
            (Fmt::ModDest, 78, "MOD 4 AMT*"),
            (Fmt::ModDest, 79, "MOD ALL AMT*"),
            (Fmt::Source, 23, "OSC 3"),
            (Fmt::Trigger, 13, "KEY HIT ONCE"),
            (Fmt::Transpose, 1, "-36"),
            (Fmt::Transpose, 73, "+36"),
            (Fmt::ClockDiv, 6, "16N"),
            (Fmt::Glide, 0, "0"),
            (Fmt::Glide, 100, "100"),
            (Fmt::Glide, 101, "FING 1"),
            (Fmt::Glide, 199, "FING 99"),
            (Fmt::Glide, 200, "OFF"),
            (Fmt::KeyMode, 5, "LAST RETRIG"),
            (Fmt::Poles, 0, "2-POLE"),
            (Fmt::Poles, 1, "4-POLE"),
            (Fmt::ExtMode, 3, "L AUDIO R CTRL"),
            (Fmt::ShapeMod, 0, "OFF"),
            (Fmt::ShapeMod, 4, "SEQ 4"),
            (Fmt::InOut, 0, "OUT 0"),
            (Fmt::InOut, 99, "OUT 99"),
            (Fmt::InOut, 100, "IN 0"),
            (Fmt::InOut, 199, "IN 99"),
            (Fmt::EnvCurve, 0, "EXP"),
            (Fmt::EnvCurve, 1, "LIN"),
            (Fmt::Step, 0, "0"),
            (Fmt::Step, 100, "100"),
            (Fmt::Step, 101, "RST"),
            (Fmt::Step, 102, "OFF"),
            (Fmt::Step, 300, "300"),
        ];
        for (fmt, v, want) in cases {
            assert_eq!(format(*fmt, *v), *want, "{fmt:?} {v}");
        }
    }

    #[test]
    fn step_values_reset_and_rest() {
        assert_eq!((STEP_RESET, STEP_REST), (101, 102));
    }

    #[test]
    fn the_init_program_is_unchanged() {
        let p = init_program();
        let set: Vec<(usize, u8)> = p
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0)
            .map(|(n, v)| (n, *v))
            .collect();
        assert_eq!(
            set,
            [
                (0, 24),
                (1, 50),
                (3, 100),
                (4, 24),
                (5, 53),
                (7, 100),
                (8, 24),
                (9, 50),
                (12, 24),
                (13, 50),
                (16, 120),
                (17, 99),
                (20, 100),
                (25, 100),
                (28, 100),
                (29, 20),
                (30, 3),
                (31, 75),
                (48, 99),
                (54, 2),
                (55, 37),
                (66, 120),
                (67, 6),
                (70, 2),
                (80, 1),
                (86, 99),
                (91, 99),
                (94, 99),
                (97, 99),
                (114, 99),
                (116, 99),
                (118, 99),
                (120, 99),
                (122, 99),
                (124, 99),
                (126, 99),
            ]
        );
        // The sequence is all zero steps.
        assert!(p[128..].iter().all(|&v| v == 0));
    }

    #[test]
    fn init_program_reads_as_documented() {
        let p = init_program();
        let read = |n: usize| format(PROGRAM[n].fmt, i32::from(p[n]));
        assert_eq!(read(0), "24");
        assert_eq!(read(1), "0");
        assert_eq!(read(54), "MIDI");
        assert_eq!(read(55), "0");
        assert_eq!(read(67), "16N");
    }
}
