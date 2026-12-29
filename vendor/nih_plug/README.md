# NIH-plug (vendored copy)

This is `nih_plug` from nih-plug commit `de421011`, kept in this repository with two
fixes for offline rendering (e.g. Reaper VST3/CLAP exports):

- In `src/wrapper/vst3/wrapper.rs` (`IAudioProcessor::setup_processing`), update
  `current_process_mode` *before* constructing `current_buffer_config` so
  `Plugin::initialize()` receives the new `BufferConfig::process_mode` instead of the
  stale mode from the previous setup call.
- Track `ProcessData::process_mode` in `IAudioProcessor::process()` and expose
  `ProcessContext::process_mode()` (implemented for VST3 and CLAP) so plugins observe
  realtime/buffered/offline mode switches immediately even when a host changes mode
  without re-activating the plugin.

It also accepts parameter changes that carry the parameter's index instead of its ID
(`resolve_param_id()` in `src/wrapper/vst3/inner.rs`). VSTHost sends the editor's own edits
back that way, so without it loading a program or turning a knob did nothing there.

`ParamSetter::set_parameters()` sets many parameters in one go. In VST3 the values are applied
right away instead of only once the host passes them back, and the host is asked to read them
all again (`raw_set_parameters_normalized()` in `src/wrapper/vst3/context.rs`), so a program
loads in hosts that do not return every edit.

An editor that cannot open no longer takes the host down (`spawn_editor()` in `src/editor.rs`):
the window library panics when there is no OpenGL context, and a panic in the C function the
host called aborts the process. CLAP and VST3 now report to the host that the editor did not
open.

It also drops the redundant `pub(crate) use unsafe_clap_call;` in
`src/wrapper/clap/util.rs` (the macro is already in scope through `#[macro_use]`), which
newer compilers report as an unused import; CI builds with warnings as errors.

`src/event_loop/macos.rs` allows `unexpected_cfgs`: objc 0.2's `msg_send!` expands to
`cfg(feature = "cargo-clippy")`, which current compilers warn about on macOS.

`src/wrapper/vst3/{view,wrapper}.rs` allow `semicolon_in_expressions_from_non_local_macros`:
the external `vst3_com` `#[VST3]` macro emits a trailing semicolon in expression position,
which Rust 1.100 warns about.
