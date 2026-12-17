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

    /// A unique scratch folder for one test.
    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bluebox-os-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// The smallest Intel HEX file the main firmware loader takes: only an end record.
    const HEX_EOF: &[u8] = b":00000001FF\n";

    /// One program dump as the programs file holds it.
    fn program_dump(bank: u8, prog: u8, params: &[u8; 192]) -> Vec<u8> {
        let mut m = vec![0xF0, 0x01, 0x20, 0x01, 0x02, bank, prog];
        m.extend(crate::engine::pack_7to8(params));
        m.push(0xF7);
        m
    }

    #[test]
    fn kinds_load_under_the_standard_names() {
        assert_eq!(Kind::Main.file_name(), "main.hex");
        assert_eq!(Kind::Dsp.file_name(), "dsp.syx");
        assert_eq!(Kind::Programs.file_name(), "programs.syx");
        assert_eq!(Kind::Main.file_name(), files::PIC_HEX);
        assert_eq!(Kind::Dsp.file_name(), files::DSP_SYX);
        assert_eq!(Kind::Programs.file_name(), files::PROGRAMS_SYX);
    }

    #[test]
    fn intel_hex_is_main_firmware() {
        assert_eq!(classify(HEX_EOF), Some(Kind::Main));
        // A data record then the end record.
        assert_eq!(classify(b":0100000055AA\n:00000001FF\n"), Some(Kind::Main));
        // A bad checksum is not.
        assert_eq!(classify(b":0100000055AB\n:00000001FF\n"), None);
        // Hex text must start at the first byte.
        assert_eq!(classify(b" :00000001FF\n"), None);
    }

    #[test]
    fn program_dumps_are_the_programs_file() {
        let p = crate::table::init_program();
        assert_eq!(classify(&program_dump(0, 0, &p)), Some(Kind::Programs));
        let two = [program_dump(0, 0, &p), program_dump(1, 5, &p)].concat();
        assert_eq!(classify(&two), Some(Kind::Programs));
        // Another message type (a parameter change) is not.
        assert_eq!(classify(&crate::engine::param_message(1, 2)), None);
        // A truncated dump is not.
        let d = program_dump(0, 0, &p);
        assert_eq!(classify(&[&d[..100], &[0xF7]].concat()), None);
    }

    #[test]
    fn the_summary_lists_what_is_missing() {
        let dest = scratch("summary");
        let r = Report::default();
        assert_eq!(
            r.summary(&dest),
            "STILL MISSING: MAIN FIRMWARE (.HEX), DSP OS (.SYX)"
        );
        std::fs::write(dest.join(files::PIC_HEX), HEX_EOF).unwrap();
        assert_eq!(r.summary(&dest), "STILL MISSING: DSP OS (.SYX)");
        std::fs::remove_file(dest.join(files::PIC_HEX)).unwrap();
        std::fs::write(dest.join(files::DSP_SYX), b"x").unwrap();
        assert_eq!(r.summary(&dest), "STILL MISSING: MAIN FIRMWARE (.HEX)");
        std::fs::write(dest.join(files::PIC_HEX), HEX_EOF).unwrap();
        assert_eq!(r.summary(&dest), "OS FILES READY");
        let r = Report {
            imported: vec![Kind::Main],
            unknown: vec![PathBuf::from("a"), PathBuf::from("b")],
            errors: vec!["cannot read x: gone".into(), "second".into()],
        };
        assert_eq!(
            r.summary(&dest),
            "OS FILES READY · 2 FILE(S) NOT RECOGNISED · CANNOT READ X: GONE"
        );
        std::fs::remove_dir_all(dest).unwrap();
    }

    #[test]
    fn import_copies_recognised_files_under_the_standard_names() {
        let tmp = scratch("import-synthetic");
        let incoming = tmp.join("downloads");
        std::fs::create_dir_all(incoming.join("nested")).unwrap();
        let dump = program_dump(2, 7, &crate::table::init_program());
        std::fs::write(incoming.join("Factory Banks v2.syx"), &dump).unwrap();
        std::fs::write(incoming.join("firmware.txt"), HEX_EOF).unwrap();
        std::fs::write(incoming.join("notes.txt"), b"hello").unwrap();
        // Folders are not searched below their own files.
        std::fs::write(incoming.join("nested/other.syx"), &dump).unwrap();
        let dest = tmp.join("data/deep");
        let mut report = import(std::slice::from_ref(&incoming), &dest);
        report.imported.sort_by_key(|k| k.file_name());
        assert_eq!(report.imported, [Kind::Main, Kind::Programs]);
        assert_eq!(report.unknown, [incoming.join("notes.txt")]);
        assert_eq!(report.errors, [] as [String; 0]);
        assert_eq!(std::fs::read(dest.join(files::PROGRAMS_SYX)).unwrap(), dump);
        assert_eq!(std::fs::read(dest.join(files::PIC_HEX)).unwrap(), HEX_EOF);
        assert!(!crate::engine::firmware_in(&dest));
        assert_eq!(
            report.summary(&dest),
            "STILL MISSING: DSP OS (.SYX) · 1 FILE(S) NOT RECOGNISED"
        );
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn import_takes_single_files_too() {
        let tmp = scratch("import-file");
        let hex = tmp.join("x.bin");
        std::fs::write(&hex, HEX_EOF).unwrap();
        let dest = tmp.join("data");
        let report = import(&[hex], &dest);
        assert_eq!(report.imported, [Kind::Main]);
        assert!(dest.join(files::PIC_HEX).is_file());
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn import_reports_missing_files() {
        let tmp = scratch("import-missing");
        let gone = tmp.join("gone.hex");
        let report = import(std::slice::from_ref(&gone), &tmp.join("data"));
        assert!(report.imported.is_empty() && report.unknown.is_empty());
        assert_eq!(report.errors.len(), 1);
        assert!(
            report.errors[0].starts_with(&format!("cannot read {}: ", gone.display())),
            "{report:?}"
        );
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn import_stops_when_the_destination_cannot_be_made() {
        let tmp = scratch("import-blocked");
        let src = tmp.join("x.hex");
        std::fs::write(&src, HEX_EOF).unwrap();
        let blocker = tmp.join("blocker");
        std::fs::write(&blocker, b"").unwrap();
        let dest = blocker.join("data");
        let report = import(&[src], &dest);
        assert_eq!(report.imported, [] as [Kind; 0]);
        assert_eq!(report.errors.len(), 1);
        assert!(
            report.errors[0].starts_with(&format!("cannot create {}: ", dest.display())),
            "{report:?}"
        );
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn import_skips_huge_files_unread() {
        let tmp = scratch("import-huge");
        let big = tmp.join("big.hex");
        let f = std::fs::File::create(&big).unwrap();
        // Sparse: 8 MiB + 1 without writing it.
        f.set_len((8 << 20) + 1).unwrap();
        drop(f);
        let report = import(std::slice::from_ref(&big), &tmp.join("data"));
        assert_eq!(report.unknown, [big]);
        assert!(report.imported.is_empty() && report.errors.is_empty());
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn importing_nothing_still_makes_the_folder() {
        let tmp = scratch("import-nothing");
        let dest = tmp.join("data");
        let report = import(&[], &dest);
        assert!(
            report.imported.is_empty() && report.unknown.is_empty() && report.errors.is_empty()
        );
        assert!(dest.is_dir());
        std::fs::remove_dir_all(tmp).unwrap();
    }
}
