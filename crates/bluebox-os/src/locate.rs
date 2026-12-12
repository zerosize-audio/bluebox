//! Finds firmware files the user supplies.
//!
//! The emulator does not ship any vendor firmware. The files are looked up in the directory
//! named by the `BLUEBOX_OS_DIR` environment variable. If it is not set, the lookup
//! falls back to a `private/` directory next to the workspace, which is outside the
//! repository. Tests that need a file skip themselves when the file is not found.

use std::path::PathBuf;

/// Environment variable that overrides the private directory.
pub const ENV: &str = "BLUEBOX_OS_DIR";

/// The directory holding user-supplied firmware.
#[must_use]
pub fn private_dir() -> PathBuf {
    std::env::var_os(ENV).map_or_else(
        || PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../private")),
        PathBuf::from,
    )
}

/// Path of `name` in the private directory, if the file exists.
#[must_use]
pub fn private_file(name: &str) -> Option<PathBuf> {
    let path = private_dir().join(name);
    path.is_file().then_some(path)
}

/// Reads `name` from the private directory. Returns `None`, with a note on stderr, when the
/// file is absent, so callers (typically tests) can skip.
///
/// # Panics
/// Panics if the file exists but cannot be read.
#[must_use]
pub fn read_private(name: &str) -> Option<Vec<u8>> {
    let Some(path) = private_file(name) else {
        eprintln!(
            "skipping: {name} not found in {} (set {ENV})",
            private_dir().display()
        );
        return None;
    };
    Some(std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())))
}
