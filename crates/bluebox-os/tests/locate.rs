//! Private-file lookup through `BLUEBOX_OS_DIR`, against a temporary directory.
//!
//! This binary holds a single test because it changes the process environment.

use std::path::PathBuf;

use bluebox_os::locate::{ENV, private_dir, private_file, read_private};

#[test]
fn lookup_follows_the_environment_variable() {
    let dir = std::env::temp_dir().join(format!("bluebox-os-locate-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("subdir.bin")).unwrap();
    std::fs::write(dir.join("present.bin"), [1, 2, 3]).unwrap();

    // SAFETY: this is the only test in this binary, so no other thread reads the
    // environment concurrently.
    unsafe { std::env::set_var(ENV, &dir) };
    assert_eq!(ENV, "BLUEBOX_OS_DIR");
    assert_eq!(private_dir(), dir);
    assert_eq!(private_file("present.bin"), Some(dir.join("present.bin")));
    assert_eq!(read_private("present.bin"), Some(vec![1, 2, 3]));
    assert_eq!(private_file("absent.bin"), None);
    assert_eq!(read_private("absent.bin"), None);
    // A directory with the requested name is not a file.
    assert_eq!(private_file("subdir.bin"), None);
    assert_eq!(read_private("subdir.bin"), None);

    // Without the variable the lookup falls back to `private/` beside the workspace.
    // SAFETY: as above.
    unsafe { std::env::remove_var(ENV) };
    let fallback = private_dir();
    assert_eq!(fallback.file_name(), Some("private".as_ref()));
    assert!(fallback.starts_with(PathBuf::from(env!("CARGO_MANIFEST_DIR"))));

    std::fs::remove_dir_all(&dir).unwrap();
}
