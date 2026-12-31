//! The editor window's scale.
//!
//! The editor is laid out on a fixed design grid (`DESIGN_SIZE`). The window may be any size
//! of that shape between `MIN_SCALE` and `MAX_SCALE` (640 × 480 to 2048 × 1536), and the UI
//! is zoomed to fill it. The
//! zoom always comes from the window size the host reports, never from egui's own screen
//! rectangle, so it follows host resizes. Hosts cannot resize the window themselves (nih-plug
//! reports a fixed size), so a grip in the bottom-right corner asks the host for a new size,
//! keeping the aspect ratio. The size is saved with the plugin state. The zoom and the grip
//! are the UI kit's (`zerosize_ui::window`), within Bluebox's own scale limits; this module
//! ties them to the plugin's saved editor state.

use nih_plug_egui::EguiState;
use nih_plug_egui::egui::{self, Ui};
use zerosize_ui::window::{self, ScaleLimits};

use crate::params::DESIGN_SIZE;

/// The smallest scale the grip goes down to.
pub const MIN_SCALE: f32 = 0.5;
/// The largest scale the grip goes up to.
pub const MAX_SCALE: f32 = 1.6;
/// The scale a new instance opens at (800 × 600), and the grip's double-click returns to.
pub const DEFAULT_SCALE: f32 = 0.625;

/// The scales the window may take.
const LIMITS: ScaleLimits = ScaleLimits {
    min: MIN_SCALE,
    max: MAX_SCALE,
};

/// The window size in logical points for `scale`.
#[must_use]
pub fn size_for(scale: f32) -> (u32, u32) {
    LIMITS.scaled_size(DESIGN_SIZE, scale)
}

/// The zoom that fits the whole design into a window of `window` logical points.
#[must_use]
pub fn fit(window: (u32, u32)) -> f32 {
    window::fit_scale(window, DESIGN_SIZE)
}

/// Zooms the UI to the window the host gave, with egui's keyboard zoom (which would zoom
/// without resizing the window) off. Called at the start of every frame; a changed zoom
/// discards the pass so the frame shown is laid out at the new zoom.
pub fn apply_zoom(ctx: &egui::Context, state: &EguiState) {
    window::apply_zoom_within(ctx, state.size(), DESIGN_SIZE, LIMITS);
}

/// The resize grip at the bottom-right corner of `ui` (the design grid). Dragging asks the
/// host for the size under the pointer; a double-click asks for the default size.
pub fn grip(ui: &mut Ui, state: &EguiState) {
    let event = window::resize_grip_within(ui, state.size(), DESIGN_SIZE, DEFAULT_SCALE, LIMITS);
    if let Some(size) = event.request {
        state.set_requested_size(size);
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use nih_plug::params::persist::PersistentField as _;
    use nih_plug_egui::egui::{Pos2, Rect, Vec2};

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

    #[test]
    fn scale_limits_are_unchanged() {
        assert!((MIN_SCALE - 0.5).abs() < f32::EPSILON);
        assert!((MAX_SCALE - 1.6).abs() < f32::EPSILON);
        assert!((DEFAULT_SCALE - 0.625).abs() < f32::EPSILON);
        assert_eq!(size_for(MIN_SCALE), (640, 480));
        assert_eq!(size_for(1.0), (1280, 960));
        assert_eq!(size_for(MAX_SCALE), (2048, 1536));
    }

    #[test]
    fn sizes_are_clamped_to_the_scale_limits() {
        assert_eq!(size_for(0.0), size_for(MIN_SCALE));
        assert_eq!(size_for(-3.0), size_for(MIN_SCALE));
        assert_eq!(size_for(10.0), size_for(MAX_SCALE));
        // Rounded to whole points.
        assert_eq!(size_for(0.7), (896, 672));
        assert_eq!(size_for(0.6667), (853, 640));
    }

    #[test]
    fn sizes_grow_with_the_scale_and_keep_the_shape() {
        let mut last = (0, 0);
        for i in 0..=110 {
            let s = MIN_SCALE + i as f32 * 0.01;
            let size = size_for(s);
            assert!(size.0 >= last.0 && size.1 >= last.1);
            let ratio = size.0 as f32 / size.1 as f32;
            assert!((ratio - 4.0 / 3.0).abs() < 0.003, "{s} {size:?}");
            last = size;
        }
    }

    #[test]
    fn the_zoom_fits_the_narrower_side_and_never_vanishes() {
        assert!((fit((1280, 960)) - 1.0).abs() < 1e-6);
        assert!((fit((2560, 960)) - 1.0).abs() < 1e-6);
        assert!((fit((1280, 1920)) - 1.0).abs() < 1e-6);
        assert!((fit((640, 960)) - 0.5).abs() < 1e-6);
        assert!((fit((0, 0)) - 0.1).abs() < 1e-6);
        assert!((fit((10, 10)) - 0.1).abs() < 1e-6);
    }

    fn input(time: f64, events: Vec<egui::Event>) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 960.0))),
            time: Some(time),
            events,
            ..egui::RawInput::default()
        }
    }

    #[test]
    fn the_zoom_follows_the_window_the_host_gave() {
        let ctx = egui::Context::default();
        let state = EguiState::from_size(800, 600);
        ctx.run_ui(input(0.0, vec![]), |ui| apply_zoom(ui.ctx(), &state))
            .drop_without_applying_deltas();
        assert!(!ctx.options(|o| o.zoom_with_keyboard));
        assert!((ctx.zoom_factor() - 0.625).abs() < 1e-6);
        let state = EguiState::from_size(2048, 1536);
        ctx.run_ui(input(0.1, vec![]), |ui| apply_zoom(ui.ctx(), &state))
            .drop_without_applying_deltas();
        assert!((ctx.zoom_factor() - 1.6).abs() < 1e-6);
        // An unchanged size changes nothing.
        ctx.run_ui(input(0.2, vec![]), |ui| apply_zoom(ui.ctx(), &state))
            .drop_without_applying_deltas();
        assert!((ctx.zoom_factor() - 1.6).abs() < 1e-6);
        // A window of another shape (a host that refused a resize) fits the design.
        let state = EguiState::from_size(1600, 600);
        ctx.run_ui(input(0.3, vec![]), |ui| apply_zoom(ui.ctx(), &state))
            .drop_without_applying_deltas();
        assert!((ctx.zoom_factor() - fit((1600, 600))).abs() < 1e-6);
    }

    /// The plugin window as egui-baseview and `nih_plug_egui` drive egui: the screen is set from
    /// the window's size and the zoom before the frame, and a size the grip asked for is applied
    /// inside it, before the editor zooms.
    struct PluginWindow {
        ctx: egui::Context,
        state: Arc<EguiState>,
        native: f32,
        time: f64,
    }

    impl PluginWindow {
        /// A frame with `events`, resizing to `resize` in its first pass. Returns the last
        /// pass's screen in points and pixels per point, and the size the window is sent.
        fn frame(
            &mut self,
            resize: Option<(u32, u32)>,
            events: Vec<egui::Event>,
        ) -> (Vec2, f32, Option<Vec2>) {
            self.time += 0.1;
            let size = self.state.size();
            let points = Vec2::new(size.0 as f32, size.1 as f32) / self.ctx.zoom_factor();
            let mut raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, points)),
                time: Some(self.time),
                events,
                ..egui::RawInput::default()
            };
            raw.viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .native_pixels_per_point = Some(self.native);
            let mut resize = resize;
            let mut laid_out = (Vec2::ZERO, 0.0);
            let state = &self.state;
            let mut out = self.ctx.run_ui(raw, |root| {
                let ctx = root.ctx().clone();
                if let Some(size) = resize.take() {
                    let new = Arc::into_inner(EguiState::from_size(size.0, size.1));
                    state.set(new.expect("the only owner"));
                    let points = Vec2::new(size.0 as f32, size.1 as f32) / ctx.zoom_factor();
                    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(points));
                }
                apply_zoom(&ctx, state);
                laid_out = (ctx.viewport_rect().size(), ctx.pixels_per_point());
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(root, |ui| grip(ui, state));
            });
            out.textures_delta.clear();
            // The window takes the frame's last size command, in logical points.
            let sent = out.viewport_output[&egui::ViewportId::ROOT]
                .commands
                .iter()
                .rev()
                .find_map(|c| match c {
                    egui::ViewportCommand::InnerSize(s) => Some(*s * self.ctx.zoom_factor()),
                    _ => None,
                });
            (laid_out.0, laid_out.1, sent)
        }
    }

    /// A frame that resizes the window is laid out for the new size, not the previous one.
    #[test]
    fn a_frame_that_resizes_is_laid_out_for_the_new_window() {
        for native in [1.0_f32, 2.0] {
            let mut window = PluginWindow {
                ctx: egui::Context::default(),
                state: EguiState::from_size(800, 600),
                native,
                time: 0.0,
            };
            // As it opens, then larger and smaller.
            for size in [
                (800, 600),
                (1000, 750),
                (1100, 825),
                (2048, 1536),
                (880, 660),
                (640, 480),
                (800, 600),
            ] {
                let (points, ppp, sent) = window.frame(Some(size), vec![]);
                let design = Vec2::new(DESIGN_SIZE.0 as f32, DESIGN_SIZE.1 as f32);
                assert!(
                    (points - design).length() < 1.0,
                    "{native}x {size:?}: {points:?}"
                );
                let size = Vec2::new(size.0 as f32, size.1 as f32);
                assert!((points * ppp - size * native).length() < 1.0, "{native}x");
                if let Some(sent) = sent {
                    assert!((sent - size).length() < 1.0, "{sent:?} for {size:?}");
                }
            }
        }
    }

    /// A drag of the grip goes on past the window's edge (macOS reports the pointer gone
    /// there), and a release outside ends it.
    #[test]
    fn a_drag_past_the_edge_goes_on_and_a_release_outside_ends_it() {
        let mut window = PluginWindow {
            ctx: egui::Context::default(),
            state: EguiState::from_size(800, 600),
            native: 1.0,
            time: 0.0,
        };
        window.frame(None, vec![]);
        // In points: the window shows the 1280 x 960 design.
        let from = Pos2::new(1270.0, 950.0);
        window.frame(None, vec![egui::Event::PointerMoved(from)]);
        window.frame(None, vec![press(from, true)]);
        // Past the bottom-right corner, then the report that the pointer left, then further.
        let past = Pos2::new(1590.0, 1190.0);
        window.frame(None, vec![egui::Event::PointerMoved(past)]);
        window.frame(None, vec![egui::Event::PointerGone]);
        window.frame(None, vec![]);
        assert!(window.ctx.dragged_id().is_some(), "the drag goes on");
        let pointer = |ctx: &egui::Context| ctx.input(|i| i.pointer.latest_pos());
        assert!(pointer(&window.ctx).is_some(), "the pointer is held");
        let asked = requested(&window.state);
        assert!(asked.contains("Some((1000, 750))"), "{asked}");
        let further = Pos2::new(1750.0, 1310.0);
        window.frame(None, vec![egui::Event::PointerMoved(further)]);
        let asked = requested(&window.state);
        assert!(asked.contains("Some((1100, 825))"), "{asked}");
        window.frame(None, vec![press(further, false)]);
        window.frame(None, vec![]);
        assert!(window.ctx.dragged_id().is_none(), "the release ends it");
        assert!(pointer(&window.ctx).is_none(), "and the pointer is gone");
    }

    /// The size the grip asked the host for, read from the state's debug form (the
    /// request has no getter).
    fn requested(state: &EguiState) -> String {
        let s = format!("{state:?}");
        let at = s.find("requested_size").expect("field");
        s[at..].split('}').next().unwrap_or_default().to_owned()
    }

    fn run_grip(
        ctx: &egui::Context,
        state: &EguiState,
        time: f64,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        let mut out = ctx.run_ui(input(time, events), |root| {
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(root, |ui| grip(ui, state));
        });
        // Nothing here paints, so no texture is uploaded.
        out.textures_delta.clear();
        out
    }

    fn press(pos: Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        }
    }

    #[test]
    fn the_grip_draws_three_lines_in_the_corner() {
        let ctx = egui::Context::default();
        let state = EguiState::from_size(1280, 960);
        let out = run_grip(&ctx, &state, 0.0, vec![]);
        let lines: Vec<[Pos2; 2]> = out
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::LineSegment { points, .. } => Some(*points),
                _ => None,
            })
            .collect();
        assert_eq!(
            lines,
            // The kit's grip: three hairlines 3 points in from the corner.
            [4.0_f32, 8.0, 12.0]
                .map(|d| [Pos2::new(1277.0 - d, 957.0), Pos2::new(1277.0, 957.0 - d)])
        );
        assert!(requested(&state).contains("None"), "{}", requested(&state));
    }

    #[test]
    fn double_clicking_the_grip_asks_for_the_default_size() {
        let ctx = egui::Context::default();
        let state = EguiState::from_size(1280, 960);
        let at = Pos2::new(1270.0, 950.0);
        let _ = run_grip(&ctx, &state, 0.0, vec![egui::Event::PointerMoved(at)]);
        let _ = run_grip(&ctx, &state, 0.01, vec![press(at, true), press(at, false)]);
        let _ = run_grip(&ctx, &state, 0.02, vec![press(at, true), press(at, false)]);
        let _ = run_grip(&ctx, &state, 0.03, vec![]);
        assert!(
            requested(&state).contains("Some((800, 600))"),
            "{}",
            requested(&state)
        );
    }

    #[test]
    fn dragging_the_grip_asks_for_the_size_under_the_pointer() {
        let ctx = egui::Context::default();
        let state = EguiState::from_size(1280, 960);
        let from = Pos2::new(1270.0, 950.0);
        let _ = run_grip(&ctx, &state, 0.0, vec![egui::Event::PointerMoved(from)]);
        let _ = run_grip(&ctx, &state, 0.1, vec![press(from, true)]);
        let mut t = 0.2;
        // To 0.75 of the design in both directions. The corner stays as far from the pointer
        // as it was grabbed, 10 points each way.
        for p in [Pos2::new(1100.0, 800.0), Pos2::new(950.0, 710.0)] {
            let _ = run_grip(&ctx, &state, t, vec![egui::Event::PointerMoved(p)]);
            t += 0.1;
        }
        assert!(
            requested(&state).contains("Some((960, 720))"),
            "{}",
            requested(&state)
        );
        let _ = run_grip(&ctx, &state, t, vec![press(Pos2::new(950.0, 710.0), false)]);
    }
}
