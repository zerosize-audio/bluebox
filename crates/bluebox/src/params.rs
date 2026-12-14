//! The plugin's parameters: the 128 program parameters and 64 sequencer steps as host
//! parameters, plus the editor size and the global settings as persisted state.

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
    /// Global settings.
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
            settings: RwLock::new(Settings::default()),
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
        if let Ok(s) = serde_json::to_string(&self.settings()) {
            m.insert("settings".into(), s);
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
        if let Some(s) = serialized
            .get("settings")
            .and_then(|s| serde_json::from_str::<Settings>(s).ok())
            && let Ok(mut cur) = self.settings.write()
        {
            *cur = s;
        }
    }
}
