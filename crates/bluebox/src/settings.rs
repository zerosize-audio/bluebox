//! Global settings: one file per machine (`settings.json` in the data folder), shared by
//! every instance and project. They are not saved with projects or programs.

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
    /// Follow the host's transport (MIDI clock into the emulator).
    pub host_sync: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            firmware_dir: None,
            gate: GateMode::Off,
            tzfm: true,
            ideal_tz_core: false,
            math_osc: true,
            host_sync: false,
        }
    }
}

impl Settings {
    /// Whether switching from `self` to `other` needs the board rebuilt.
    #[must_use]
    pub fn needs_restart(&self, other: &Self) -> bool {
        self.firmware_dir != other.firmware_dir
            || self.tzfm != other.tzfm
            || self.ideal_tz_core != other.ideal_tz_core
            || self.math_osc != other.math_osc
    }
}

/// Bluebox's own data folder: where the OS files go by default.
#[must_use]
pub fn data_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if cfg!(target_os = "macos") {
        home.map(|h| h.join("Library/Application Support/Bluebox"))
    } else if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Bluebox"))
    } else {
        std::env::var_os("XDG_DATA_HOME")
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
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(
            &tmp,
            serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?,
        )?;
        std::fs::rename(tmp, path)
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
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip_through_the_file() {
        let dir = std::env::temp_dir().join(format!("bluebox-settings-{}", std::process::id()));
        let path = dir.join("settings.json");
        assert_eq!(Settings::load_from(&path), Settings::default());
        let s = Settings {
            gate: GateMode::XGate,
            tzfm: false,
            host_sync: true,
            ..Settings::default()
        };
        s.save_to(&path).unwrap();
        assert_eq!(Settings::load_from(&path), s);
        std::fs::write(&path, b"not json").unwrap();
        assert_eq!(Settings::load_from(&path), Settings::default());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
