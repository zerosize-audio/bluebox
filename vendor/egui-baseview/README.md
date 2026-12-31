# egui-baseview
![Test](https://github.com/BillyDM/egui-baseview/workflows/Rust/badge.svg)
[![License](https://img.shields.io/crates/l/egui-baseview.svg)](https://github.com/BillyDM/egui-baseview/blob/main/LICENSE)

A [`baseview`](https://github.com/RustAudio/baseview) backend for [`egui`](https://github.com/emilk/egui).

<div align="center">
    <img src="screenshot.png">
</div>

## Audio Plugins

This backend is officially supported by [`nih-plug`](https://github.com/robbert-vdh/nih-plug). The nih-plug example plugin can be found [here](https://github.com/robbert-vdh/nih-plug/tree/master/plugins/examples/gain_gui_egui).

There is also an (outdated) vst2 example plugin [here](https://github.com/DGriffin91/egui_baseview_test_vst2).

## Prerequisites

### Linux

Install dependencies, e.g.,

```sh
sudo apt-get install libx11-dev libxcursor-dev libxcb-dri2-0-dev libxcb-icccm4-dev libx11-xcb-dev mesa-common-dev libgl1-mesa-dev libglu1-mesa-dev
```


## Vendored copy

This is egui-baseview at commit ec70c3fe, kept in this repository with changes for the
Bluebox editor: egui's zoom factor is honoured. The screen rectangle and pointer positions
are given to egui in zoomed points, and the frame is drawn at egui's own pixels per point
(native times zoom), so an editor can scale its whole UI to the window with
`Context::set_zoom_factor`. Upstream draws at the native pixels per point and ignores the zoom.

A pass that changes a texture is also always painted. egui reports a change to its font atlas
in one pass only, and upstream drops it when that pass is not painted: the text then samples
the wrong parts of the atlas and turns into slices of other letters.

A repaint asked for after a delay is counted from the last painted pass. Every frame runs a
pass that asks anew, and upstream starts the delay over each time, so on a display faster than
the delay the repaint never comes and an idle animation stands still.

The port to egui 0.37: egui learns the held modifiers from `ModifiersChanged` events only, so
the window keeps them and sends one on each change; the update callback gets the root `Ui`; and
a pass may hand over several deltas for one texture, all of which are uploaded. egui counts the
size in `ViewportCommand::InnerSize` in its zoomed points, so the window is resized to that size
times the zoom factor, and only the pass's last such command is applied. Upstream takes the size
as logical pixels, which shrinks a zoomed window. The wgpu renderer is not ported (nothing here
enables it).

Resizing: the pointer is kept in logical points and divided by the zoom as each event is made,
and its position is kept when the cursor leaves the window, so a button released outside is still
reported. The rest (laying a resized frame out again, holding `PointerGone` back during a drag)
is the UI kit's `window::apply_zoom`.
