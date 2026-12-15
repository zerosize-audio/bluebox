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
