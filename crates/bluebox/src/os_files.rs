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

/// How an OS file fits the emulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fit {
    /// The version Bluebox is made for: main firmware 3.0, DSP OS 3.5.
    Supported,
    /// A version Bluebox has never been tried with.
    Untested,
    /// DSP OS 3.4, for instruments up to serial number 1607. Their hardware differs from the
    /// one emulated here, where this version plays loud noise.
    Wrong,
}

/// Fingerprints of the decoded files, so that line ends and the like do not matter.
const MAIN_3_0: u64 = 0x8882_5256_A21D_6BEB;
const DSP_3_5: u64 = 0x9880_74CC_C51C_D2ED;
const DSP_3_4: u64 = 0x894B_D34D_61B4_BC37;

/// The 64-bit FNV-1a hash of `bytes`.
fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// How the main firmware fits.
#[must_use]
pub fn main_fit(image: &pic18::FirmwareImage) -> Fit {
    match fingerprint(&image.flash) {
        MAIN_3_0 => Fit::Supported,
        _ => Fit::Untested,
    }
}

/// How the DSP operating system fits.
#[must_use]
pub fn dsp_fit(os: &bluebox_os::DspOs) -> Fit {
    match fingerprint(&os.image) {
        DSP_3_5 => Fit::Supported,
        DSP_3_4 => Fit::Wrong,
        _ => Fit::Untested,
    }
}

/// How the file `bytes`, recognised as `kind`, fits. Program banks always do.
fn fit(kind: Kind, bytes: &[u8]) -> Fit {
    match kind {
        Kind::Main => pic18::FirmwareImage::from_hex(&String::from_utf8_lossy(bytes))
            .map_or(Fit::Untested, |image| main_fit(&image)),
        Kind::Dsp => bluebox_os::DspOs::parse(bytes).map_or(Fit::Untested, |os| dsp_fit(&os)),
        Kind::Programs => Fit::Supported,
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
    } else if !crate::banks::parse_programs(bytes).is_empty() {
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
    /// DSP OS 3.4 was among the files, and no better one: it was not taken.
    pub wrong_dsp: bool,
    /// Files that are not OS files.
    pub unknown: Vec<PathBuf>,
    /// Errors reading or writing.
    pub errors: Vec<String>,
}

impl Report {
    /// A one-line summary for the UI.
    #[must_use]
    pub fn summary(&self, dest: &Path) -> String {
        let mut parts = Vec::new();
        if self.wrong_dsp {
            parts.push("DSP OS 3.4 NOT TAKEN, CHOOSE 3.5".to_owned());
        }
        if holds_wrong_dsp(dest) {
            parts.push("STILL MISSING: DSP OS 3.5".to_owned());
        } else if crate::engine::firmware_in(dest) {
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

/// Whether the DSP OS in `dir` is the wrong one.
fn holds_wrong_dsp(dir: &Path) -> bool {
    std::fs::read(dir.join(files::DSP_SYX)).is_ok_and(|b| fit(Kind::Dsp, &b) == Fit::Wrong)
}

/// Imports `picked` (files, or folders whose files are all considered) into `dest`. Of
/// several files of a kind, the one that fits best is taken.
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
    let mut found: Vec<(Kind, Fit, Vec<u8>)> = Vec::new();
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
            Some(kind) => {
                let fit = fit(kind, &bytes);
                match found.iter_mut().find(|(k, ..)| *k == kind) {
                    Some((_, best, _)) if *best < fit => {}
                    Some(slot) => *slot = (kind, fit, bytes),
                    None => found.push((kind, fit, bytes)),
                }
            }
            None => report.unknown.push(path),
        }
    }
    for (kind, fit, bytes) in found {
        if fit == Fit::Wrong {
            report.wrong_dsp = true;
            continue;
        }
        match std::fs::write(dest.join(kind.file_name()), &bytes) {
            Ok(()) => report.imported.push(kind),
            Err(e) => report.errors.push(format!("cannot write: {e}")),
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

    /// The user's OS files: main 3.0, DSP 3.5 and DSP 3.4.
    fn versions() -> Option<[Vec<u8>; 3]> {
        let dir = bluebox_os::locate::private_dir();
        let read = |name| std::fs::read(dir.join(name)).ok();
        let all = [files::PIC_HEX, files::DSP_SYX, files::DSP_SYX_34].map(read);
        if all.iter().any(Option::is_none) {
            eprintln!("skipping: no OS files");
            return None;
        }
        Some(all.map(Option::unwrap_or_default))
    }

    #[test]
    fn versions_are_told_apart() {
        assert_eq!(fingerprint(b""), 0xCBF2_9CE4_8422_2325);
        assert_eq!(fingerprint(b"a"), 0xAF63_DC4C_8601_EC8C);
        assert_eq!(fit(Kind::Main, HEX_EOF), Fit::Untested);
        assert_eq!(fit(Kind::Programs, b""), Fit::Supported);
        let Some([main, dsp, early]) = versions() else {
            return;
        };
        assert_eq!(fit(Kind::Main, &main), Fit::Supported);
        // The same firmware with other line ends.
        let unix = String::from_utf8_lossy(&main).replace('\r', "");
        assert_eq!(fit(Kind::Main, unix.as_bytes()), Fit::Supported);
        assert_eq!(fit(Kind::Dsp, &dsp), Fit::Supported);
        assert_eq!(fit(Kind::Dsp, &early), Fit::Wrong);
    }

    #[test]
    fn the_wrong_dsp_os_is_never_imported() {
        let Some([main, dsp, early]) = versions() else {
            return;
        };
        let tmp = scratch("import-versions");
        let dest = tmp.join("data");
        let file = |name: &str, bytes: &[u8]| {
            let path = tmp.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let main = file("main.hex", &main);
        let good = file("Evolver_DSP_3.5.syx", &dsp);
        let bad = file("Evolver_to1607_DSP_3.4.syx", &early);
        // Alone it is refused.
        let r = import(&[main.clone(), bad.clone()], &dest);
        assert!(r.wrong_dsp && r.imported == [Kind::Main], "{r:?}");
        assert!(!dest.join(files::DSP_SYX).exists());
        assert_eq!(
            r.summary(&dest),
            "DSP OS 3.4 NOT TAKEN, CHOOSE 3.5 · STILL MISSING: DSP OS (.SYX)"
        );
        // Beside the right one, in either order, the right one is taken.
        for picked in [[&good, &bad], [&bad, &good]] {
            let r = import(&picked.map(Clone::clone), &dest);
            assert!(!r.wrong_dsp && r.imported == [Kind::Dsp], "{r:?}");
            assert_eq!(std::fs::read(dest.join(files::DSP_SYX)).unwrap(), dsp);
            assert_eq!(r.summary(&dest), "OS FILES READY");
        }
        // It does not replace the right one.
        assert!(import(std::slice::from_ref(&bad), &dest).wrong_dsp);
        assert_eq!(std::fs::read(dest.join(files::DSP_SYX)).unwrap(), dsp);
        // Copied in by hand, or by an earlier version, it does not count as ready.
        std::fs::copy(&bad, dest.join(files::DSP_SYX)).unwrap();
        assert_eq!(
            Report::default().summary(&dest),
            "STILL MISSING: DSP OS 3.5"
        );
        std::fs::remove_dir_all(tmp).unwrap();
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
            wrong_dsp: false,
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
