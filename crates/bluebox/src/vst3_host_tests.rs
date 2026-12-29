//! Program loading in a VST3 host that processes audio and never passes the editor's changes
//! back to the plugin. (On Linux only: there the test's own thread is the wrapper's main thread.)

// What the `VST3` macro expands to.
#![allow(
    semicolon_in_expressions_from_non_local_macros,
    clippy::unnecessary_box_returns
)]

use std::cell::RefCell;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nih_plug::prelude::*;
use nih_plug::wrapper::vst3::{Wrapper, vst3_sys};
use vst3_sys::VST3;
use vst3_sys::base::{kResultOk, tresult};
use vst3_sys::utils::SharedVstPtr;
use vst3_sys::vst::{IAudioProcessor, IComponentHandler, IEditController, ParameterInfo};

// The `VST3` macro's code names this crate.
use vst3_sys as vst3_com;

use crate::engine;
use crate::params::BlueboxParams;
use crate::table;

thread_local!(static PARAMS: RefCell<Option<Arc<BlueboxParams>>> = const { RefCell::new(None) });

/// Bluebox's parameters without its engine.
struct Silent(Arc<BlueboxParams>);

impl Default for Silent {
    fn default() -> Self {
        let params = Arc::new(BlueboxParams::new(&engine::shared()));
        PARAMS.set(Some(params.clone()));
        Self(params)
    }
}

impl Plugin for Silent {
    const NAME: &'static str = "Silent";
    const VENDOR: &'static str = "";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = "0";
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.0.clone()
    }

    fn process(
        &mut self,
        _: &mut Buffer,
        _: &mut AuxiliaryBuffers,
        _: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        ProcessStatus::Normal
    }
}

impl Vst3Plugin for Silent {
    const VST3_CLASS_ID: [u8; 16] = *b"BlueboxHostTests";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Instrument];
}

/// Counts the edits and the requests to read the values again, and does nothing with them.
#[VST3(implements(IComponentHandler))]
struct DeafHost {
    edits: Arc<AtomicUsize>,
    rescans: Arc<AtomicUsize>,
}

impl IComponentHandler for DeafHost {
    unsafe fn begin_edit(&self, _: u32) -> tresult {
        kResultOk
    }
    unsafe fn perform_edit(&self, _: u32, _: f64) -> tresult {
        self.edits.fetch_add(1, Ordering::Relaxed);
        kResultOk
    }
    unsafe fn end_edit(&self, _: u32) -> tresult {
        kResultOk
    }
    unsafe fn restart_component(&self, flags: i32) -> tresult {
        assert_eq!(
            flags,
            vst3_sys::vst::RestartFlags::kParamValuesChanged as i32
        );
        self.rescans.fetch_add(1, Ordering::Relaxed);
        kResultOk
    }
}

#[test]
fn a_program_loads_in_a_host_that_returns_no_edits() {
    let (edits, rescans) = <(Arc<AtomicUsize>, Arc<AtomicUsize>)>::default();
    let host = DeafHost::allocate(edits.clone(), rescans.clone());
    let plugin = Wrapper::<Silent>::new();
    let params = PARAMS.take().unwrap();
    // SAFETY: `host` is a live COM object, and `plugin` holds its own reference to it.
    unsafe {
        let ptr = std::ptr::from_ref(&*host).cast_mut().cast();
        let handler: SharedVstPtr<dyn IComponentHandler> =
            std::mem::transmute::<*mut std::ffi::c_void, SharedVstPtr<dyn IComponentHandler>>(ptr);
        assert_eq!(plugin.set_component_handler(handler), kResultOk);
        assert_eq!(plugin.set_processing(1), kResultOk);
    }
    let context = plugin.gui_context();
    let setter = ParamSetter::new(&*context);

    // A single change waits for the host, which here never answers.
    let cutoff = &params.values[16];
    let before = cutoff.value();
    setter.begin_set_parameter(cutoff);
    setter.set_parameter(cutoff, before + 1);
    setter.end_set_parameter(cutoff);
    assert_eq!(cutoff.value(), before);
    assert_eq!(edits.swap(0, Ordering::Relaxed), 1);

    // A whole program does not, and the host is told of each value and to read them all.
    let mut program = table::init_program();
    for (n, v) in program.iter_mut().enumerate() {
        let p = &params.values[n];
        let end = |x| u8::try_from(p.preview_plain(x)).unwrap();
        let (lo, hi) = (end(0.0), end(1.0));
        *v = if *v == hi { lo } else { *v + 1 };
    }
    setter.set_parameters(params.values.iter().zip(program.map(i32::from)));
    assert_eq!(params.program(), program);
    assert_eq!(edits.load(Ordering::Relaxed), 192);
    assert_eq!(rescans.load(Ordering::Relaxed), 1);
    // What the host reads then is the new program.
    // SAFETY: plain calls on a live object with a valid out pointer.
    unsafe {
        let mut info = std::mem::zeroed::<ParameterInfo>();
        for (i, p) in (0..).zip(&params.values) {
            assert_eq!(plugin.get_parameter_info(i, &raw mut info), kResultOk);
            #[allow(clippy::float_cmp)]
            {
                assert_eq!(
                    plugin.get_param_normalized(info.id),
                    f64::from(p.unmodulated_normalized_value())
                );
            }
        }
    }
    drop(context);
}
