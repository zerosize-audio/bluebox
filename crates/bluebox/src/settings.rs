//! Global settings: one file per machine (`settings.json` in the data folder), shared by
//! every instance and project. They are not saved with projects or programs.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// The VCA gate add-on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GateMode {
    /// Stock VCA.
    #[default]
    Off,
    /// Zero-cross gate.
    ZeroCross,
    /// Zero-cross gate with all four oscillators restarted at note onset.
    XGate,
}

/// How the step sequencer responds to the DAW transport and MIDI notes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum SeqMode {
    /// Start/restart the sequencer on each MIDI note and stop when all notes release (or
    /// when the DAW stops).
    #[default]
    Note = 0,
    /// Keep the sequencer stopped (DAW clock still drives clock-synced LFOs and delays).
    Disabled = 1,
    /// Always run the sequencer with the DAW transport, regardless of MIDI notes.
    Enabled = 2,
}

impl SeqMode {
    /// Converts a stored atomic byte back to [`SeqMode`].
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Disabled,
            2 => Self::Enabled,
            _ => Self::Note,
        }
    }
}

/// Analog voice and codec oversampling ratio (multiples of 48 kHz).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum OversamplingMode {
    /// 2× (96 kHz analog rate — lowest CPU, realtime default).
    #[default]
    X2 = 0,
    /// 4× (192 kHz analog rate).
    X4 = 1,
    /// 8× (384 kHz analog rate — reference fidelity).
    X8 = 2,
    /// 16× (768 kHz analog rate — ultra-clean offline default).
    X16 = 3,
}

impl OversamplingMode {
    /// Converts a stored atomic byte back to [`OversamplingMode`].
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::X4,
            2 => Self::X8,
            3 => Self::X16,
            _ => Self::X2,
        }
    }

    /// Converts to the codec's [`ad1836::Oversampling`] ratio.
    #[must_use]
    pub const fn to_codec(self) -> ad1836::Oversampling {
        match self {
            Self::X2 => ad1836::Oversampling::X2,
            Self::X4 => ad1836::Oversampling::X4,
            Self::X8 => ad1836::Oversampling::X8,
            Self::X16 => ad1836::Oversampling::X16,
        }
    }

    /// Integer oversampling factor (2, 4, 8 or 16).
    #[must_use]
    pub const fn factor(self) -> usize {
        self.to_codec().factor()
    }
}

/// How finely the analog oscillators (osc 1 and osc 2) and the modulation between them
/// are solved: the realtime setting, or "reference", the most accurate setting of the
/// CB-SPMP engine (see `bluebox_analog::voice::OscQuality::Reference`). Only the
/// oscillators change; the filter, VCA, codec and firmware keep their rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum OscillatorQuality {
    /// The realtime stepping (always used for realtime playback).
    #[default]
    Standard = 0,
    /// Reference: each oscillator's phase in 16 collocation pieces per voice sample, and
    /// self-FM and cross-FM solved to a rounding-level collocation defect (up to 128
    /// pieces per sample), for offline renders (many times slower than real time).
    Reference = 1,
}

impl OscillatorQuality {
    /// Converts a stored atomic byte back to [`OscillatorQuality`].
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Reference,
            _ => Self::Standard,
        }
    }

    /// The voice board's stepping ([`bluebox_analog::voice::OscQuality`]).
    #[must_use]
    pub const fn to_analog(self) -> bluebox_analog::voice::OscQuality {
        match self {
            Self::Standard => bluebox_analog::voice::OscQuality::Standard,
            Self::Reference => bluebox_analog::voice::OscQuality::Reference,
        }
    }
}

/// Polyphony mode: number of full synth voices run in parallel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum PolyphonyMode {
    /// Monophonic: single emulated board (default).
    #[default]
    Off = 0,
    /// 4-voice polyphony (4 parallel emulated boards).
    X4 = 1,
    /// 8-voice polyphony (8 parallel emulated boards).
    X8 = 2,
}

impl PolyphonyMode {
    /// Converts a stored atomic byte back to [`PolyphonyMode`].
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::X4,
            2 => Self::X8,
            _ => Self::Off,
        }
    }

    /// Number of active synth voices (`1`, `4`, or `8`).
    #[must_use]
    pub const fn voices(self) -> usize {
        match self {
            Self::Off => 1,
            Self::X4 => 4,
            Self::X8 => 8,
        }
    }
}

/// Settings that are not program parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools)]
pub struct Settings {
    /// Folder with the user's OS files (`None`: the standard places).
    pub firmware_dir: Option<PathBuf>,
    /// VCA gate mode (x-gate VCA off by default).
    pub gate: GateMode,
    /// Thru-zero FM destinations in the mod matrix.
    pub tzfm: bool,
    /// The ideal linear TZFM core instead of the circuit model.
    pub ideal_tz_core: bool,
    /// Band-limited math oscillators for osc 3/4.
    pub math_osc: bool,
    /// High-quality 48 kHz DSP FX (fractional Tuned Feedback, cubic `f32` delay, anti-aliased
    /// Output Distortion & Grunge) in place of stock 16-bit integer DSP FX (`false` = Stock by default).
    pub hq_dsp_fx: bool,
    /// Follow the host's transport (MIDI clock into the emulator).
    pub host_sync: bool,
    /// Analog/codec oversampling ratio for realtime playback (2× by default).
    pub oversampling: OversamplingMode,
    /// Analog/codec oversampling ratio for offline rendering (16× by default).
    pub offline_oversampling: OversamplingMode,
    /// Analog oscillator stepping for offline rendering (standard by default; realtime
    /// playback always uses the standard stepping).
    pub offline_oscillators: OscillatorQuality,
    /// Subtle animated 3D blueprint background behind the editor (on by default).
    pub bg_animation: bool,
    /// The user's own program names, keyed by [`program_key`] of the program's contents,
    /// so a name follows the sound into any bank, slot or programs file.
    pub program_names: BTreeMap<String, String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            firmware_dir: None,
            gate: GateMode::Off,
            tzfm: true,
            ideal_tz_core: false,
            math_osc: true,
            hq_dsp_fx: false,
            host_sync: true,
            oversampling: OversamplingMode::X2,
            offline_oversampling: OversamplingMode::X16,
            offline_oscillators: OscillatorQuality::Standard,
            bg_animation: true,
            program_names: BTreeMap::new(),
        }
    }
}

/// Longest program name kept, in characters.
pub const NAME_LEN: usize = 24;

/// The key of a program's contents in [`Settings::program_names`]: its 64-bit FNV-1a
/// hash, in hex.
#[must_use]
pub fn program_key(params: &[u8; 192]) -> String {
    let hash = params.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}")
}

impl Settings {
    /// The user's name for a program, if they gave it one.
    #[must_use]
    pub fn program_name(&self, params: &[u8; 192]) -> Option<&str> {
        self.program_names
            .get(&program_key(params))
            .map(String::as_str)
    }

    /// Names a program; an empty (or all-blank) name removes the user's name.
    pub fn rename_program(&mut self, params: &[u8; 192], name: &str) {
        let name: String = name.trim().chars().take(NAME_LEN).collect();
        let key = program_key(params);
        if name.is_empty() {
            self.program_names.remove(&key);
        } else {
            self.program_names.insert(key, name);
        }
    }
}

impl Settings {
    /// Effective oversampling ratio for realtime (`offline == false`) or offline rendering.
    #[must_use]
    pub const fn effective_oversampling(&self, offline: bool) -> OversamplingMode {
        if offline {
            self.offline_oversampling
        } else {
            self.oversampling
        }
    }

    /// Effective oscillator stepping for realtime (`offline == false`: always
    /// [`OscillatorQuality::Standard`]) or offline rendering.
    #[must_use]
    pub const fn effective_oscillators(&self, offline: bool) -> OscillatorQuality {
        if offline {
            self.offline_oscillators
        } else {
            OscillatorQuality::Standard
        }
    }

    /// Whether switching from `self` to `other` needs the board rebuilt.
    #[must_use]
    pub fn needs_restart(&self, other: &Self) -> bool {
        self.firmware_dir != other.firmware_dir
            || self.tzfm != other.tzfm
            || self.ideal_tz_core != other.ideal_tz_core
            || self.math_osc != other.math_osc
            || self.hq_dsp_fx != other.hq_dsp_fx
            || self.oversampling != other.oversampling
    }
}

/// Bluebox's own data folder: where the OS files go by default.
///
/// The crate's own unit tests get a scratch folder per test thread instead (see
/// `tests::scratch_data_dir`), so they never touch the user's real one.
#[must_use]
pub fn data_dir() -> Option<PathBuf> {
    #[cfg(test)]
    {
        Some(tests::scratch_data_dir())
    }
    #[cfg(not(test))]
    {
        data_dir_from(|k| std::env::var_os(k))
    }
}

/// The data folder for the environment that `var` reads.
fn data_dir_from(var: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    let home = var("HOME").map(PathBuf::from);
    if cfg!(target_os = "macos") {
        home.map(|h| h.join("Library/Application Support/Bluebox"))
    } else if cfg!(target_os = "windows") {
        var("APPDATA").map(|a| PathBuf::from(a).join("Bluebox"))
    } else {
        var("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| home.map(|h| h.join(".local/share")))
            .map(|d| d.join("bluebox"))
    }
}

/// The settings file: `settings.json` in the data folder.
#[must_use]
pub fn file() -> Option<PathBuf> {
    data_dir().map(|d| d.join("settings.json"))
}

impl Settings {
    /// The machine's settings, or the defaults when there is no settings file yet (or it
    /// cannot be read).
    #[must_use]
    pub fn load() -> Self {
        file().map(|f| Self::load_from(&f)).unwrap_or_default()
    }

    /// The settings in `path`, or the defaults.
    #[must_use]
    pub fn load_from(path: &std::path::Path) -> Self {
        std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    /// Writes the settings to the settings file, replacing it in one step.
    ///
    /// # Errors
    /// When there is no data folder or the file cannot be written.
    pub fn save(&self) -> std::io::Result<()> {
        self.save_to(&file().ok_or_else(|| std::io::Error::other("no data folder"))?)
    }

    /// Writes the settings to `path`, replacing it in one step.
    ///
    /// # Errors
    /// When the file cannot be written.
    pub fn save_to(&self, path: &std::path::Path) -> std::io::Result<()> {
        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("settings.json");
        let tmp = path.with_file_name(format!("{file_name}.{pid}.{seq}.tmp"));
        let bytes = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        if let Err(e) = std::fs::write(&tmp, bytes) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }
}

/// Places searched for the OS files when no folder is configured: the data folder, then
/// `BLUEBOX_OS_DIR`.
pub fn default_dirs() -> impl Iterator<Item = PathBuf> {
    data_dir()
        .into_iter()
        .chain(std::env::var_os(bluebox_os::locate::ENV).map(PathBuf::from))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::ffi::OsString;

    /// The data folder the crate's unit tests see: a scratch folder per process and test
    /// thread (each test runs on its own thread), so tests neither share it nor touch the
    /// user's real one.
    pub(crate) fn scratch_data_dir() -> PathBuf {
        let thread = format!("{:?}", std::thread::current().id());
        let thread: String = thread.chars().filter(char::is_ascii_digit).collect();
        std::env::temp_dir().join(format!("bluebox-test-data-{}-{thread}", std::process::id()))
    }

    /// A unique scratch folder for one test.
    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("bluebox-settings-{name}-{}", std::process::id()))
    }

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let pairs: Vec<(String, OsString)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), OsString::from(v)))
            .collect();
        move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    }

    #[test]
    fn settings_round_trip_through_the_file() {
        let dir = scratch("round-trip");
        let path = dir.join("settings.json");
        assert_eq!(Settings::load_from(&path), Settings::default());
        let s = Settings {
            gate: GateMode::XGate,
            tzfm: false,
            host_sync: false,
            ..Settings::default()
        };
        s.save_to(&path).unwrap();
        assert_eq!(Settings::load_from(&path), s);
        std::fs::write(&path, b"not json").unwrap();
        assert_eq!(Settings::load_from(&path), Settings::default());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn defaults_have_the_extensions_on_and_the_gate_off() {
        let s = Settings::default();
        assert_eq!(s.firmware_dir, None);
        assert_eq!(s.gate, GateMode::Off);
        assert_eq!(GateMode::default(), GateMode::Off);
        assert!(s.tzfm);
        assert!(!s.ideal_tz_core);
        assert!(s.math_osc);
        assert!(!s.hq_dsp_fx);
        assert!(s.host_sync);
        assert_eq!(s.oversampling, OversamplingMode::X2);
        assert_eq!(s.offline_oversampling, OversamplingMode::X16);
        assert_eq!(PolyphonyMode::default(), PolyphonyMode::Off);
        assert_eq!(PolyphonyMode::Off.voices(), 1);
        assert_eq!(PolyphonyMode::X4.voices(), 4);
        assert_eq!(PolyphonyMode::X8.voices(), 8);
        assert!(s.bg_animation);
        assert_eq!(s.effective_oversampling(false), OversamplingMode::X2);
        assert_eq!(s.effective_oversampling(true), OversamplingMode::X16);
        assert_eq!(s.offline_oscillators, OscillatorQuality::Standard);
        assert_eq!(s.effective_oscillators(false), OscillatorQuality::Standard);
        assert_eq!(s.effective_oscillators(true), OscillatorQuality::Standard);
        let r = Settings {
            offline_oscillators: OscillatorQuality::Reference,
            ..Settings::default()
        };
        // Reference is for offline renders only.
        assert_eq!(r.effective_oscillators(false), OscillatorQuality::Standard);
        assert_eq!(r.effective_oscillators(true), OscillatorQuality::Reference);
        assert_eq!(
            OscillatorQuality::from_u8(OscillatorQuality::Reference as u8),
            OscillatorQuality::Reference
        );
        assert_eq!(OscillatorQuality::from_u8(0), OscillatorQuality::Standard);
    }

    #[test]
    fn only_board_settings_need_a_restart() {
        let base = Settings::default();
        assert!(!base.needs_restart(&base.clone()));
        let restart = [
            Settings {
                firmware_dir: Some(PathBuf::from("/elsewhere")),
                ..base.clone()
            },
            Settings {
                tzfm: false,
                ..base.clone()
            },
            Settings {
                ideal_tz_core: true,
                ..base.clone()
            },
            Settings {
                math_osc: false,
                ..base.clone()
            },
            Settings {
                hq_dsp_fx: true,
                ..base.clone()
            },
            Settings {
                oversampling: OversamplingMode::X8,
                ..base.clone()
            },
        ];
        for s in &restart {
            assert!(base.needs_restart(s), "{s:?}");
            assert!(s.needs_restart(&base), "{s:?}");
        }
        let live = [
            Settings {
                gate: GateMode::ZeroCross,
                ..base.clone()
            },
            Settings {
                gate: GateMode::XGate,
                ..base.clone()
            },
            Settings {
                host_sync: false,
                ..base.clone()
            },
            Settings {
                offline_oversampling: OversamplingMode::X8,
                ..base.clone()
            },
            Settings {
                offline_oscillators: OscillatorQuality::Reference,
                ..base.clone()
            },
            Settings {
                bg_animation: false,
                ..base.clone()
            },
            Settings {
                program_names: [("0123456789abcdef".to_owned(), "PAD".to_owned())].into(),
                ..base.clone()
            },
        ];
        for s in &live {
            assert!(!base.needs_restart(s), "{s:?}");
        }
    }

    #[test]
    fn the_file_format_is_stable() {
        // Saved files must keep loading: pin the field names and the enum spellings.
        let s = Settings {
            firmware_dir: Some(PathBuf::from("/os")),
            gate: GateMode::ZeroCross,
            tzfm: false,
            ideal_tz_core: true,
            math_osc: false,
            hq_dsp_fx: false,
            host_sync: true,
            oversampling: OversamplingMode::X4,
            offline_oversampling: OversamplingMode::X8,
            offline_oscillators: OscillatorQuality::Reference,
            bg_animation: false,
            program_names: [("0123456789abcdef".to_owned(), "Big Pad".to_owned())].into(),
        };
        assert_eq!(
            serde_json::to_string(&s).unwrap(),
            r#"{"firmware_dir":"/os","gate":"ZeroCross","tzfm":false,"ideal_tz_core":true,"math_osc":false,"hq_dsp_fx":false,"host_sync":true,"oversampling":"X4","offline_oversampling":"X8","offline_oscillators":"Reference","bg_animation":false,"program_names":{"0123456789abcdef":"Big Pad"}}"#
        );
        assert_eq!(
            serde_json::to_string(&Settings::default()).unwrap(),
            r#"{"firmware_dir":null,"gate":"Off","tzfm":true,"ideal_tz_core":false,"math_osc":true,"hq_dsp_fx":false,"host_sync":true,"oversampling":"X2","offline_oversampling":"X16","offline_oscillators":"Standard","bg_animation":true,"program_names":{}}"#
        );
        // Files from before program names and offline_oscillators still load, and so do
        // files from when the sequencer mode was a global setting (it is saved with the patch
        // now, so the old field is ignored).
        let old: Settings = serde_json::from_str(
            r#"{"firmware_dir":null,"gate":"Off","tzfm":true,"ideal_tz_core":false,"math_osc":true,"host_sync":false,"seq_mode":"Enabled"}"#,
        )
        .unwrap();
        assert_eq!(
            old,
            Settings {
                host_sync: false,
                ..Settings::default()
            }
        );
        for (g, name) in [
            (GateMode::Off, "\"Off\""),
            (GateMode::ZeroCross, "\"ZeroCross\""),
            (GateMode::XGate, "\"XGate\""),
        ] {
            assert_eq!(serde_json::to_string(&g).unwrap(), name);
            assert_eq!(serde_json::from_str::<GateMode>(name).unwrap(), g);
        }
    }

    #[test]
    fn program_keys_are_content_hashes() {
        // Pinned: saved names are looked up by these keys.
        assert_eq!(program_key(&[0; 192]), "ab0c262759a1d225");
        let mut p = [0u8; 192];
        p[191] = 1;
        assert_ne!(program_key(&p), program_key(&[0; 192]));
        assert_eq!(program_key(&p).len(), 16);
    }

    #[test]
    fn renaming_trims_limits_and_clears() {
        let mut s = Settings::default();
        let p = [7u8; 192];
        assert_eq!(s.program_name(&p), None);
        s.rename_program(&p, "  Glass Bells  ");
        assert_eq!(s.program_name(&p), Some("Glass Bells"));
        s.rename_program(&p, &"x".repeat(40));
        assert_eq!(s.program_name(&p).map(str::len), Some(NAME_LEN));
        s.rename_program(&p, "   ");
        assert_eq!(s.program_name(&p), None);
        assert!(s.program_names.is_empty());
        // Another program's contents keep their own name.
        s.rename_program(&p, "A");
        s.rename_program(&[8; 192], "B");
        assert_eq!(s.program_name(&p), Some("A"));
        assert_eq!(s.program_name(&[8; 192]), Some("B"));
    }

    #[test]
    fn missing_fields_take_their_defaults_and_unknown_ones_are_ignored() {
        let s: Settings = serde_json::from_str(r#"{"gate":"XGate","future":42}"#).unwrap();
        assert_eq!(
            s,
            Settings {
                gate: GateMode::XGate,
                ..Settings::default()
            }
        );
        let s: Settings = serde_json::from_str("{}").unwrap();
        assert_eq!(s, Settings::default());
    }

    #[test]
    fn a_malformed_file_loads_the_defaults() {
        let dir = scratch("malformed");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        for bad in [
            &b""[..],
            b"{",
            b"[]",
            br#"{"tzfm":"yes"}"#,
            br#"{"gate":"Loud"}"#,
            b"\xff\xfe",
        ] {
            std::fs::write(&path, bad).unwrap();
            assert_eq!(Settings::load_from(&path), Settings::default());
        }
        // A folder where the file should be reads as defaults too.
        let folder = dir.join("folder.json");
        std::fs::create_dir_all(&folder).unwrap();
        assert_eq!(Settings::load_from(&folder), Settings::default());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn saving_creates_folders_replaces_the_file_and_leaves_no_temporary() {
        let dir = scratch("save");
        let path = dir.join("a/b/settings.json");
        let first = Settings {
            math_osc: false,
            ..Settings::default()
        };
        first.save_to(&path).unwrap();
        let second = Settings {
            firmware_dir: Some(PathBuf::from("/x/y")),
            ..Settings::default()
        };
        second.save_to(&path).unwrap();
        assert_eq!(Settings::load_from(&path), second);
        assert!(!path.with_extension("json.tmp").exists());
        let names: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(names, [OsString::from("settings.json")]);
        // Pretty-printed, one field per line.
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            text.starts_with("{\n  \"firmware_dir\": \"/x/y\",\n"),
            "{text}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn saving_under_a_file_fails() {
        let dir = scratch("save-fails");
        std::fs::create_dir_all(&dir).unwrap();
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"x").unwrap();
        assert!(
            Settings::default()
                .save_to(&blocker.join("settings.json"))
                .is_err()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn save_and_load_use_the_settings_file_in_the_data_folder() {
        let data = data_dir().unwrap();
        assert_eq!(data, scratch_data_dir());
        assert_eq!(file().unwrap(), data.join("settings.json"));
        let _ = std::fs::remove_dir_all(&data);
        assert_eq!(Settings::load(), Settings::default());
        let s = Settings {
            gate: GateMode::ZeroCross,
            ideal_tz_core: true,
            ..Settings::default()
        };
        s.save().unwrap();
        assert!(data.join("settings.json").is_file());
        assert_eq!(Settings::load(), s);
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn each_test_thread_has_its_own_data_folder() {
        let here = data_dir().unwrap();
        let there = std::thread::spawn(|| data_dir().unwrap()).join().unwrap();
        assert_ne!(here, there);
        assert!(here.starts_with(std::env::temp_dir()));
    }

    #[test]
    fn the_data_folder_follows_the_platform_convention() {
        let all = env(&[
            ("HOME", "/home/u"),
            ("APPDATA", "C:/Users/u/AppData/Roaming"),
            ("XDG_DATA_HOME", "/xdg"),
        ]);
        let only_home = env(&[("HOME", "/home/u")]);
        let none = env(&[]);
        if cfg!(target_os = "macos") {
            let want = PathBuf::from("/home/u/Library/Application Support/Bluebox");
            assert_eq!(data_dir_from(&all), Some(want.clone()));
            assert_eq!(data_dir_from(&only_home), Some(want));
            assert_eq!(data_dir_from(&none), None);
        } else if cfg!(target_os = "windows") {
            assert_eq!(
                data_dir_from(&all),
                Some(PathBuf::from("C:/Users/u/AppData/Roaming").join("Bluebox"))
            );
            assert_eq!(data_dir_from(&only_home), None);
        } else {
            assert_eq!(data_dir_from(&all), Some(PathBuf::from("/xdg/bluebox")));
            assert_eq!(
                data_dir_from(&only_home),
                Some(PathBuf::from("/home/u/.local/share/bluebox"))
            );
            assert_eq!(data_dir_from(&none), None);
        }
    }

    #[test]
    fn the_os_files_are_looked_for_in_the_data_folder_first() {
        let dirs: Vec<PathBuf> = default_dirs().collect();
        assert_eq!(dirs.first(), data_dir().as_ref());
        match std::env::var_os(bluebox_os::locate::ENV) {
            Some(d) => assert_eq!(dirs, [data_dir().unwrap(), PathBuf::from(d)]),
            None => assert_eq!(dirs.len(), 1),
        }
    }
}
