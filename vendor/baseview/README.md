# baseview

A low-level windowing system geared towards making audio plugin UIs.

`baseview` abstracts the platform-specific windowing APIs (winapi, cocoa, xcb) into a platform-independent API, but otherwise gets out of your way so you can write plugin UIs.

Interested in learning more about the project? Join us on [discord](https://discord.gg/b3hjnGw), channel `#baseview`.

## Prerequisites

### Linux

Install dependencies, e.g.:

```sh
sudo apt-get install libx11-dev libxcb1-dev libx11-xcb-dev libgl1-mesa-dev
```

## Contributing

Contributions are very much welcomed! As long as they comply to the policy and licensing requirements
below.

### AI policy

The general [AI policy of the RustAudio Community](https://rust.audio/community/ai/) applies to this repository. Please
ensure compliance to these rules before submitting your contribution to this project.

## License

Licensed under either of <a href="LICENSE-APACHE">Apache License, Version
2.0</a> or <a href="LICENSE-MIT">MIT license</a> at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in Baseview by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.

## Local patch: a file dialog that opens inside a frame

This is `RustAudio/baseview` at `7f4cdf89df75bcd41058202ed78552b52219a5f7`, without its examples. On macOS, a window event that arrives while the handler is borrowed waits until that borrow ends, and a frame that arrives then is skipped (`src/macos/window.rs`, `trigger_event` and `trigger_frame`). Before, both panicked with `RefCell already borrowed`, which ended the host: when something runs the run loop inside a frame, the editor's file dialog opens there and takes the focus from the window. eight-rs and VXT have the same guard.

## Local patch: keyboard focus on Linux

`Window::focus` and `Window::has_focus` were `unimplemented!()` on X11, so an editor that asked for
the keyboard when a text field opened panicked. They call the `zerosize-x11` crate of the UI repo
(`src/x11/window.rs`).
