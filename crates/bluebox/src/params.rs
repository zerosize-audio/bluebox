//! The plugin's parameters: the 128 program parameters and 64 sequencer steps as host
//! parameters, plus the editor size as persisted state. The settings are global, kept per
//! machine (see [`crate::settings`]), and only mirrored here.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use nih_plug::params::persist::PersistentField;
use nih_plug::prelude::*;
use nih_plug_egui::EguiState;

use crate::engine::{Control, Shared};
use crate::settings::Settings;
use crate::table::{self, Fmt};

/// The editor's design size; the window scales it to fit.
pub const DESIGN_SIZE: (u32, u32) = (1280, 960);
/// The editor's opening size in logical pixels (fits a laptop screen).
pub const EDITOR_SIZE: (u32, u32) = (800, 600);

/// All parameters and persisted state.
pub struct BlueboxParams {
    /// Editor window state.
    pub editor_state: Arc<EguiState>,
    /// Parameters 0–191 in `SysEx` order.
    pub values: Vec<IntParam>,
    /// The machine's global settings, loaded at start and saved whenever they change.
    pub settings: RwLock<Settings>,
    ids: Vec<String>,
}

impl BlueboxParams {
    /// Builds the parameters; changes are sent to the engine through `shared`.
    #[must_use]
    pub fn new(shared: &Arc<Shared>) -> Self {
        Self::with_program(shared, &table::init_program())
    }

    /// Builds the parameters starting from `init` (which is also each parameter's default).
    #[must_use]
    pub fn with_program(shared: &Arc<Shared>, init: &[u8; 192]) -> Self {
        let mut values = Vec::with_capacity(192);
        let mut ids = Vec::with_capacity(192);
        for n in 0..192u8 {
            let (name, min, max, fmt) = if let Some(s) = table::PROGRAM.get(usize::from(n)) {
                (s.name.to_owned(), s.min, s.max, s.fmt)
            } else {
                let step = n - 128;
                (
                    format!("Seq {} Step {}", step / 16 + 1, step % 16 + 1),
                    0,
                    table::STEP_REST,
                    Fmt::Step,
                )
            };
            let sh = shared.clone();
            let p = IntParam::new(
                name,
                i32::from(init[usize::from(n)]),
                IntRange::Linear {
                    min: i32::from(min),
                    max: i32::from(max),
                },
            )
            .with_value_to_string(Arc::new(move |v| table::format(fmt, v)))
            .with_callback(Arc::new(move |v| {
                sh.send(Control::Param(n, u8::try_from(v).unwrap_or(0)));
            }));
            values.push(p);
            ids.push(if n < 128 {
                format!("p{n:03}")
            } else {
                format!("s{:02}", n - 128)
            });
        }
        Self {
            editor_state: EguiState::from_size(EDITOR_SIZE.0, EDITOR_SIZE.1),
            values,
            settings: RwLock::new(Settings::load()),
            ids,
        }
    }

    /// The current program as raw values.
    #[must_use]
    pub fn program(&self) -> [u8; 192] {
        let mut p = [0u8; 192];
        for (slot, v) in p.iter_mut().zip(&self.values) {
            *slot = u8::try_from(v.value()).unwrap_or(0);
        }
        p
    }

    /// A copy of the settings.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.settings.read().map(|s| s.clone()).unwrap_or_default()
    }
}

// SAFETY: every `ParamPtr` points into `values`, which is never resized after
// construction, and the struct lives in an `Arc` for the plugin's lifetime.
unsafe impl Params for BlueboxParams {
    fn param_map(&self) -> Vec<(String, ParamPtr, String)> {
        self.values
            .iter()
            .zip(&self.ids)
            .enumerate()
            .map(|(n, (p, id))| {
                let group = match n {
                    0..=15 => "Oscillators",
                    16..=23 | 80..=84 => "Filter",
                    24..=31 | 88 | 89 => "Amp",
                    32..=39 | 99..=103 => "Effects",
                    40..=47 | 104..=111 => "LFOs",
                    48..=53 | 112 | 113 => "Envelope 3",
                    85..=87 | 90..=98 | 114..=127 => "Modulation",
                    128.. => "Sequence",
                    _ => "Misc",
                };
                (id.clone(), p.as_ptr(), group.to_owned())
            })
            .collect()
    }

    fn serialize_fields(&self) -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        if let Ok(s) = serde_json::to_string(&*self.editor_state) {
            m.insert("editor-state".into(), s);
        }
        m
    }

    fn deserialize_fields(&self, serialized: &BTreeMap<String, String>) {
        if let Some(state) = serialized
            .get("editor-state")
            .and_then(|s| serde_json::from_str::<EguiState>(s).ok())
        {
            PersistentField::set(&self.editor_state, state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine;

    fn params() -> BlueboxParams {
        BlueboxParams::new(&engine::shared())
    }

    #[test]
    fn sizes_are_unchanged() {
        assert_eq!(DESIGN_SIZE, (1280, 960));
        assert_eq!(EDITOR_SIZE, (800, 600));
        assert_eq!(
            EDITOR_SIZE,
            crate::scale::size_for(crate::scale::DEFAULT_SCALE)
        );
        assert_eq!(params().editor_state.size(), EDITOR_SIZE);
    }

    #[test]
    fn parameter_ids_are_stable() {
        // Hosts store automation and state by these ids: they must never change.
        let p = params();
        let map = p.param_map();
        assert_eq!(map.len(), 192);
        let ids: Vec<&str> = map.iter().map(|(id, _, _)| id.as_str()).collect();
        assert_eq!(ids[0], "p000");
        assert_eq!(ids[9], "p009");
        assert_eq!(ids[127], "p127");
        assert_eq!(ids[128], "s00");
        assert_eq!(ids[191], "s63");
        for (n, id) in ids.iter().enumerate() {
            let want = if n < 128 {
                format!("p{n:03}")
            } else {
                format!("s{:02}", n - 128)
            };
            assert_eq!(*id, want);
        }
        let mut unique = ids.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 192);
    }

    #[test]
    fn the_map_points_at_the_values_in_order() {
        let p = params();
        for (n, (_, ptr, _)) in p.param_map().iter().enumerate() {
            assert_eq!(*ptr, p.values[n].as_ptr(), "{n}");
        }
    }

    #[test]
    fn groups_are_unchanged() {
        let p = params();
        let map = p.param_map();
        let group = |n: usize| map[n].2.as_str();
        let mut counts = BTreeMap::new();
        for (_, _, g) in &map {
            *counts.entry(g.as_str()).or_insert(0) += 1;
        }
        assert_eq!(
            counts.into_iter().collect::<Vec<_>>(),
            [
                ("Amp", 10),
                ("Effects", 13),
                ("Envelope 3", 8),
                ("Filter", 13),
                ("LFOs", 16),
                ("Misc", 26),
                ("Modulation", 26),
                ("Oscillators", 16),
                ("Sequence", 64),
            ]
        );
        for (n, g) in [
            (0, "Oscillators"),
            (15, "Oscillators"),
            (16, "Filter"),
            (84, "Filter"),
            (24, "Amp"),
            (89, "Amp"),
            (32, "Effects"),
            (103, "Effects"),
            (40, "LFOs"),
            (111, "LFOs"),
            (48, "Envelope 3"),
            (113, "Envelope 3"),
            (85, "Modulation"),
            (127, "Modulation"),
            (54, "Misc"),
            (79, "Misc"),
            (128, "Sequence"),
            (191, "Sequence"),
        ] {
            assert_eq!(group(n), g, "{n}");
        }
        let misc: Vec<usize> = (0..192).filter(|&n| group(n) == "Misc").collect();
        assert_eq!(misc, (54..80).collect::<Vec<_>>());
    }

    #[test]
    fn names_ranges_and_defaults_follow_the_table() {
        let p = params();
        let init = table::init_program();
        for (n, v) in p.values.iter().enumerate() {
            assert_eq!(v.default_plain_value(), i32::from(init[n]), "{n}");
            assert_eq!(v.value(), i32::from(init[n]), "{n}");
            let (name, lo, hi) = table::PROGRAM.get(n).map_or_else(
                || {
                    let s = n - 128;
                    (format!("Seq {} Step {}", s / 16 + 1, s % 16 + 1), 0, 102)
                },
                |s| (s.name.to_owned(), i32::from(s.min), i32::from(s.max)),
            );
            assert_eq!(v.name(), name, "{n}");
            assert!(
                matches!(v.range(), IntRange::Linear { min, max } if min == lo && max == hi),
                "{n}"
            );
        }
        assert_eq!(p.values[128].name(), "Seq 1 Step 1");
        assert_eq!(p.values[143].name(), "Seq 1 Step 16");
        assert_eq!(p.values[144].name(), "Seq 2 Step 1");
        assert_eq!(p.values[191].name(), "Seq 4 Step 16");
    }

    #[test]
    fn values_read_through_the_table_formats() {
        let p = params();
        assert_eq!(p.values[1].to_string(), "0");
        assert_eq!(p.values[54].to_string(), "MIDI");
        assert_eq!(p.values[67].to_string(), "16N");
        assert_eq!(p.values[128].to_string(), "0");
        let n = &p.values[2];
        assert_eq!(
            n.normalized_value_to_string(n.preview_normalized(1), false),
            "TRI"
        );
        let s = &p.values[130];
        assert_eq!(s.normalized_value_to_string(1.0, false), "OFF");
        assert_eq!(
            s.normalized_value_to_string(s.preview_normalized(101), false),
            "RST"
        );
    }

    #[test]
    fn a_given_program_is_the_start_and_the_default() {
        let mut init = [0u8; 192];
        for (n, v) in init.iter_mut().enumerate() {
            let (lo, hi) = table::PROGRAM
                .get(n)
                .map_or((0, table::STEP_REST), |s| (s.min, s.max));
            *v = lo + u8::try_from(n).unwrap() % (hi - lo + 1);
        }
        let p = BlueboxParams::with_program(&engine::shared(), &init);
        assert_eq!(p.program(), init);
        assert_eq!(p.values[66].default_plain_value(), i32::from(init[66]));
    }

    #[test]
    fn settings_come_from_the_data_folder() {
        // The unit tests' data folder is empty scratch, so these are the defaults.
        let p = params();
        assert_eq!(p.settings(), Settings::default());
        p.settings.write().unwrap().host_sync = true;
        assert!(p.settings().host_sync);
    }

    #[test]
    fn the_editor_size_is_saved_and_restored() {
        let p = params();
        let saved = p.serialize_fields();
        assert_eq!(saved.keys().collect::<Vec<_>>(), ["editor-state"]);
        assert_eq!(saved["editor-state"], r#"{"size":[800,600]}"#);
        let mut restored = BTreeMap::new();
        restored.insert(
            "editor-state".to_owned(),
            r#"{"size":[1024,768]}"#.to_owned(),
        );
        p.deserialize_fields(&restored);
        assert_eq!(p.editor_state.size(), (1024, 768));
        // Unreadable or missing state leaves the size alone.
        restored.insert("editor-state".to_owned(), "nonsense".to_owned());
        p.deserialize_fields(&restored);
        p.deserialize_fields(&BTreeMap::new());
        assert_eq!(p.editor_state.size(), (1024, 768));
    }
}
