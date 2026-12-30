use std::fs;
use std::path::Path;

use anyhow::Context;
use nih_plug_xtask::{CompilationTarget, Result};

const PACKAGE: &str = "bluebox";
/// The bundles that are folders with an `Info.plist` on macOS.
const BUNDLES: [&str; 2] = ["Bluebox.clap", "Bluebox.vst3"];

fn main() -> Result<()> {
    nih_plug_xtask::main()?;
    if std::env::args()
        .nth(1)
        .is_some_and(|command| command.starts_with("bundle"))
    {
        set_bundle_versions()?;
    }
    Ok(())
}

/// Give the macOS bundles Bluebox's version: the bundler writes 1.0.0 into every plugin. The
/// `Info.plist` is part of what a signature covers, so a changed bundle is signed again.
fn set_bundle_versions() -> Result<()> {
    let metadata = cargo_metadata::MetadataCommand::new().no_deps().exec()?;
    let package = metadata
        .packages
        .iter()
        .find(|package| package.name == PACKAGE)
        .with_context(|| format!("No package '{PACKAGE}'"))?;
    // Apple takes numbers only, so a pre-release has the version it leads to.
    let v = &package.version;
    let version = format!("{}.{}.{}", v.major, v.minor, v.patch);

    let bundled = metadata.target_directory.as_std_path().join("bundled");
    for bundle in BUNDLES.map(|name| bundled.join(name)) {
        let plist = bundle.join("Contents/Info.plist");
        if plist.exists() {
            set_plist_version(&plist, &version)?;
            nih_plug_xtask::maybe_codesign(&bundle, CompilationTarget::MacOSUniversal);
        }
    }
    Ok(())
}

fn set_plist_version(path: &Path, version: &str) -> Result<()> {
    let plist = fs::read_to_string(path)?;
    let plist = with_version(&plist, version)
        .with_context(|| format!("No version to set in '{}'", path.display()))?;
    fs::write(path, plist)?;
    Ok(())
}

/// The property list with both of its version entries set, or `None` if one is missing.
fn with_version(plist: &str, version: &str) -> Option<String> {
    let mut plist = plist.to_owned();
    for key in ["CFBundleShortVersionString", "CFBundleVersion"] {
        let key = format!("<key>{key}</key>");
        let after_key = plist.find(&key)? + key.len();
        let start = after_key + plist[after_key..].find("<string>")? + "<string>".len();
        let end = start + plist[start..].find("</string>")?;
        plist.replace_range(start..end, version);
    }
    Some(plist)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bundle_gets_the_plugins_version() {
        let dir = std::env::temp_dir().join(format!("bluebox-xtask-{}", std::process::id()));
        fs::create_dir_all(dir.join("Contents")).unwrap();
        nih_plug_xtask::maybe_create_macos_bundle_metadata(
            PACKAGE,
            "Bluebox",
            &dir,
            CompilationTarget::MacOSUniversal,
            nih_plug_xtask::BundleType::Plugin,
        )
        .unwrap();
        let path = dir.join("Contents/Info.plist");
        let before = fs::read_to_string(&path).unwrap();
        set_plist_version(&path, "2.34.5").unwrap();
        let after = fs::read_to_string(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        // Both versions, and nothing else.
        assert_eq!(after.matches("<string>2.34.5</string>").count(), 2);
        assert_eq!(after.replace("2.34.5", "1.0.0"), before);
    }

    #[test]
    fn a_property_list_without_a_version_is_refused() {
        assert_eq!(with_version("<plist></plist>", "2.34.5"), None);
    }
}
