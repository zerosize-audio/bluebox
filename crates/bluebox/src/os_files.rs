//! Importing the user's own OS files.
//!
//! Bluebox ships no part of the instrument's operating system: the user supplies the official
//! update files. The files the user picks are recognised by their content, not their names
//! (downloads get renamed), and copied under the standard names into the data folder, where
//! every instance finds them.

use std::path::{Path, PathBuf};

use bluebox_board::files;

/// What an OS file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The main (PIC) firmware, Intel HEX.
    Main,
    /// The DSP operating system, a `SysEx` file.
    Dsp,
    /// The factory program banks, a `SysEx` file (optional).
    Programs,
}

impl Kind {
    /// The standard file name the engine loads.
    #[must_use]
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::Main => files::PIC_HEX,
            Self::Dsp => files::DSP_SYX,
            Self::Programs => files::PROGRAMS_SYX,
        }
    }
}

/// Recognises an OS file by parsing it.
#[must_use]
pub fn classify(bytes: &[u8]) -> Option<Kind> {
    if bytes.first() == Some(&b':')
        && pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(bytes)).is_ok()
    {
        Some(Kind::Main)
    } else if bluebox_os::DspOs::parse(bytes).is_ok() {
        Some(Kind::Dsp)
    } else if !crate::editor::parse_programs(bytes).is_empty() {
        Some(Kind::Programs)
    } else {
        None
    }
}

/// The result of an import.
#[derive(Debug, Default)]
pub struct Report {
    /// The kinds written.
    pub imported: Vec<Kind>,
    /// Files that are not OS files.
    pub unknown: Vec<PathBuf>,
    /// Errors reading or writing.
    pub errors: Vec<String>,
}

impl Report {
    /// A one-line summary for the UI.
    #[must_use]
    pub fn summary(&self, dest: &Path) -> String {
        let ready = crate::engine::firmware_in(dest);
        let mut parts = Vec::new();
        if ready {
            parts.push("OS FILES READY".to_owned());
        } else {
            let missing: Vec<&str> = [Kind::Main, Kind::Dsp]
                .into_iter()
                .filter(|k| !dest.join(k.file_name()).is_file())
                .map(|k| match k {
                    Kind::Main => "MAIN FIRMWARE (.HEX)",
                    _ => "DSP OS (.SYX)",
                })
                .collect();
            parts.push(format!("STILL MISSING: {}", missing.join(", ")));
        }
        if !self.unknown.is_empty() {
            parts.push(format!("{} FILE(S) NOT RECOGNISED", self.unknown.len()));
        }
        if let Some(e) = self.errors.first() {
            parts.push(e.to_uppercase());
        }
        parts.join(" · ")
    }
}

/// Imports `picked` (files, or folders whose files are all considered) into `dest`.
#[must_use]
pub fn import(picked: &[PathBuf], dest: &Path) -> Report {
    let mut report = Report::default();
    let candidates = picked.iter().flat_map(|p| {
        if p.is_dir() {
            std::fs::read_dir(p)
                .map(|rd| {
                    rd.flatten()
                        .map(|e| e.path())
                        .filter(|f| f.is_file())
                        .collect()
                })
                .unwrap_or_default()
        } else {
            vec![p.clone()]
        }
    });
    if let Err(e) = std::fs::create_dir_all(dest) {
        report
            .errors
            .push(format!("cannot create {}: {e}", dest.display()));
        return report;
    }
    for path in candidates {
        // The OS files are well under a megabyte; skip anything far larger unread.
        if std::fs::metadata(&path).is_ok_and(|m| m.len() > 8 << 20) {
            report.unknown.push(path);
            continue;
        }
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                report
                    .errors
                    .push(format!("cannot read {}: {e}", path.display()));
                continue;
            }
        };
        match classify(&bytes) {
            Some(kind) => match std::fs::write(dest.join(kind.file_name()), &bytes) {
                Ok(()) => report.imported.push(kind),
                Err(e) => report.errors.push(format!("cannot write: {e}")),
            },
            None => report.unknown.push(path),
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn junk_is_not_an_os_file() {
        assert_eq!(classify(b""), None);
        assert_eq!(classify(b":not hex at all"), None);
        assert_eq!(classify(&[0xF0, 0x01, 0x20, 0x01, 0xF7]), None);
    }

    #[test]
    fn real_files_are_recognised_by_content() {
        let Some(dir) = crate::engine::firmware_dir(&crate::settings::Settings::default()) else {
            eprintln!("skipping: no OS files");
            return;
        };
        for kind in [Kind::Main, Kind::Dsp, Kind::Programs] {
            if let Ok(bytes) = std::fs::read(dir.join(kind.file_name())) {
                assert_eq!(classify(&bytes), Some(kind));
            }
        }
    }

    #[test]
    fn import_renames_into_place() {
        let Some(src) = crate::engine::firmware_dir(&crate::settings::Settings::default()) else {
            eprintln!("skipping: no OS files");
            return;
        };
        let tmp = std::env::temp_dir().join(format!("bluebox-import-{}", std::process::id()));
        let incoming = tmp.join("downloads");
        std::fs::create_dir_all(&incoming).unwrap();
        std::fs::copy(src.join(files::PIC_HEX), incoming.join("pic-firmware.hex")).unwrap();
        std::fs::copy(src.join(files::DSP_SYX), incoming.join("dsp-renamed.syx")).unwrap();
        std::fs::write(incoming.join("readme.txt"), "hello").unwrap();
        let dest = tmp.join("data");
        let report = import(&[incoming], &dest);
        assert!(crate::engine::firmware_in(&dest), "{report:?}");
        assert_eq!(report.unknown.len(), 1);
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
