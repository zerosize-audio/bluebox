//! The editor window's scale.
//!
//! The editor is laid out on a fixed design grid (`DESIGN_SIZE`). The window may be any size
//! of that shape between `MIN_SCALE` and `MAX_SCALE`, and the UI is zoomed to fill it. The
//! zoom always comes from the window size the host reports, never from egui's own screen
//! rectangle, so it follows host resizes. Hosts cannot resize the window themselves (nih-plug
//! reports a fixed size), so a grip in the bottom-right corner asks the host for a new size,
//! keeping the aspect ratio. The size is saved with the plugin state.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use nih_plug_egui::EguiState;
use nih_plug_egui::egui::{self, Color32, CursorIcon, Id, Pos2, Rect, Sense, Stroke, Ui, Vec2};

use crate::params::DESIGN_SIZE;

/// The smallest scale the grip goes down to.
pub const MIN_SCALE: f32 = 0.5;
/// The largest scale the grip goes up to.
pub const MAX_SCALE: f32 = 1.6;
/// The scale a new instance opens at (800 × 600), and the grip's double-click returns to.
pub const DEFAULT_SCALE: f32 = 0.625;
/// The grip's square, in design points.
const GRIP: f32 = 22.0;

/// The window size in logical points for `scale`.
#[must_use]
pub fn size_for(scale: f32) -> (u32, u32) {
    let s = scale.clamp(MIN_SCALE, MAX_SCALE);
    (
        (DESIGN_SIZE.0 as f32 * s).round() as u32,
        (DESIGN_SIZE.1 as f32 * s).round() as u32,
    )
}

/// The zoom that fits the whole design into a window of `window` logical points.
#[must_use]
pub fn fit(window: (u32, u32)) -> f32 {
    let sx = window.0 as f32 / DESIGN_SIZE.0 as f32;
    let sy = window.1 as f32 / DESIGN_SIZE.1 as f32;
    sx.min(sy).max(0.1)
}

/// Zooms the UI to the window the host gave. Called at the start of every frame; a changed
/// zoom discards the pass so the frame shown is laid out at the new zoom.
pub fn apply_zoom(ctx: &egui::Context, state: &EguiState) {
    let zoom = fit(state.size());
    if (ctx.zoom_factor() - zoom).abs() > 1e-4 {
        ctx.options_mut(|o| o.zoom_factor = zoom);
        ctx.request_discard("window scale changed");
    }
}

/// egui's keyboard zoom would zoom without resizing the window, so it is off.
pub fn configure(ctx: &egui::Context) {
    ctx.options_mut(|o| o.zoom_with_keyboard = false);
}

/// The zoom this pass is laid out at (pixels per point over the display's own).
fn pass_zoom(ctx: &egui::Context) -> f32 {
    let ppp = ctx.input(|i| i.pixels_per_point);
    match ctx.input(|i| i.viewport().native_pixels_per_point) {
        Some(native) if native > 0.0 => ppp / native,
        _ => ppp / ctx.zoom_factor(),
    }
}

/// The resize grip at the design's bottom-right corner. Dragging asks the host for the size
/// under the pointer; a double-click asks for the default size.
pub fn grip(ui: &mut Ui, state: &EguiState) {
    let corner = Pos2::new(DESIGN_SIZE.0 as f32, DESIGN_SIZE.1 as f32);
    let rect = Rect::from_min_max(corner - Vec2::splat(GRIP), corner);
    let response = ui.interact(rect, Id::new("bluebox-grip"), Sense::click_and_drag());
    let wanted = if response.double_clicked() {
        Some(DEFAULT_SCALE)
    } else if response.dragged() {
        // The pointer is in this pass's zoomed points; the window is sized in logical points.
        let zoom = pass_zoom(ui.ctx());
        response.interact_pointer_pos().map(|p| {
            let sx = p.x * zoom / DESIGN_SIZE.0 as f32;
            let sy = p.y * zoom / DESIGN_SIZE.1 as f32;
            f32::midpoint(sx, sy).clamp(MIN_SCALE, MAX_SCALE)
        })
    } else {
        None
    };
    if let Some(scale) = wanted {
        let size = size_for(scale);
        if size != state.size() {
            state.set_requested_size(size);
        }
    }
    let response = response.on_hover_cursor(CursorIcon::ResizeNwSe);
    let alpha = if response.hovered() || response.dragged() {
        170
    } else {
        80
    };
    let painter = ui.painter();
    // Inside the faceplate's corner (its edge is 10 points in), so the lines cross nothing.
    let c = corner - Vec2::splat(14.0);
    for step in [4.0_f32, 8.0, 12.0] {
        painter.line_segment(
            [Pos2::new(c.x - step, c.y), Pos2::new(c.x, c.y - step)],
            Stroke::new(1.2_f32, Color32::from_white_alpha(alpha)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_size_fits_a_laptop() {
        assert_eq!(size_for(DEFAULT_SCALE), (800, 600));
    }

    #[test]
    fn a_scaled_window_zooms_back_to_its_scale() {
        for s in [MIN_SCALE, DEFAULT_SCALE, 1.0, MAX_SCALE] {
            assert!((fit(size_for(s)) - s).abs() < 0.002);
        }
    }

    #[test]
    fn a_window_of_another_shape_shows_the_whole_design() {
        let z = fit((1600, 600));
        assert!(DESIGN_SIZE.1 as f32 * z <= 600.5 && DESIGN_SIZE.0 as f32 * z <= 1600.5);
    }
}
