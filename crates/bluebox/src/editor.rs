//! The editor: ten screens on Bluebox blue, laid out on a 1280 × 960 design grid that
//! scales with the window.

// Layout is pixel arithmetic on small numbers: the float/int casts cannot lose anything
// that matters, and short coordinate names read better than long ones here.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use bluebox_analog::filter::FilterType;
use nih_plug::prelude::{Editor, ParamSetter};
use nih_plug_egui::egui::{
    self, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Pos2, Rect,
    Sense, Shape, Stroke, StrokeKind, Vec2, pos2, text::LayoutJob, vec2,
};
use nih_plug_egui::{EguiState, create_egui_editor};

use crate::bg3d::{Bg3d, BgParams, BgView};
use crate::engine::{self, Control, Shared, Status};
use crate::params::BlueboxParams;
use crate::scale;
use crate::settings::{
    GateMode, OscillatorQuality, OversamplingMode, PolyphonyMode, SeqMode, Settings,
};
use crate::table::{self, Fmt};

// Palette.
const BG: Color32 = Color32::from_rgb(0x1e, 0x4d, 0xa8);
const INK: Color32 = Color32::from_rgb(0xf4, 0xf7, 0xff);
const INK2: Color32 = Color32::from_rgb(0xbc, 0xd0, 0xf5);
const MUTED: Color32 = Color32::from_rgb(0x7f, 0x9d, 0xdb);
const ACCENT: Color32 = Color32::from_rgb(0xff, 0x7a, 0x3d);
const HIGHLIGHT: Color32 = Color32::from_rgb(0xff, 0xcb, 0x9a);

/// A path for display, with the home folder shown as `~`.
fn shown(p: &std::path::Path) -> String {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .and_then(|h| {
            p.strip_prefix(&h)
                .ok()
                .map(|r| format!("~/{}", r.display()))
        })
        .unwrap_or_else(|| p.display().to_string())
}

/// An opaque colour `a` of the way from the background to white, mixed in display terms.
/// Outlines use it: a translucent white premultiplies in linear light, so anti-aliased
/// curves come out much fainter than pixel-aligned straight edges.
fn ink(a: f32) -> Color32 {
    let m = |c: u8| (f32::from(c) + (255.0 - f32::from(c)) * a).round() as u8;
    Color32::from_rgb(m(BG.r()), m(BG.g()), m(BG.b()))
}

fn white(a: f32) -> Color32 {
    Color32::from_white_alpha((a * 255.0) as u8)
}

fn st(width: f32, color: Color32) -> Stroke {
    Stroke::new(width, color)
}

const W: f32 = 1280.0;
const H: f32 = 960.0;
/// Every button and capsule is this tall, centred on the rect its caller lays out.
const BUTTON_H: f32 = 36.0;

/// `rect` at the common button height, about the same centre.
/// How far below the line's middle the middle of capital letters falls, per point of
/// font size: the line box leaves room for descenders that all-caps labels don't use.
/// Measured on the monospace font.
const CAP_DROP: f32 = 0.058;

fn button_rect(rect: Rect) -> Rect {
    Rect::from_center_size(rect.center(), vec2(rect.width(), BUTTON_H))
}
/// The scanlines' colour, premultiplied in display terms (`white` premultiplies in linear
/// light, several times brighter at low alpha).
const SCANLINE: Color32 = Color32::from_rgba_premultiplied(7, 7, 7, 7);
/// Idle ambient 3D background repaint cadence (~30 FPS) when no user input or camera
/// transition is active.
const AMBIENT_BG_REPAINT_INTERVAL: Duration = Duration::from_millis(33);
/// Grace window after pointer/scroll/key input during which repaints remain at full rate.
const INTERACTION_HIGH_FPS_WINDOW: Duration = Duration::from_millis(250);
/// The header row's height; the faceplate starts below it.
const HEADER: f32 = 60.0;

/// The screens, in tab order.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Home,
    Programs,
    Osc,
    Filter,
    Amp,
    Mod,
    Seq,
    Fx,
    Analyzer,
    Setup,
}

impl Page {
    const fn bg_view(self) -> BgView {
        match self {
            Self::Home => BgView::Home,
            Self::Programs => BgView::Programs,
            Self::Osc => BgView::Osc,
            // The analyzer shares the filter page's view.
            Self::Filter | Self::Analyzer => BgView::Filter,
            Self::Amp => BgView::Amp,
            Self::Mod => BgView::Mod,
            Self::Seq => BgView::Seq,
            Self::Fx => BgView::Fx,
            Self::Setup => BgView::Setup,
        }
    }
}

const PAGES: [(Page, &str); 10] = [
    (Page::Home, "HOME"),
    (Page::Programs, "PROGRAMS"),
    (Page::Osc, "OSC"),
    (Page::Filter, "FILTER"),
    (Page::Amp, "AMP"),
    (Page::Mod, "MOD"),
    (Page::Seq, "SEQ"),
    (Page::Fx, "FX"),
    (Page::Analyzer, "ANALYZER"),
    (Page::Setup, "SETUP"),
];

/// Random scopes on the home screen and the parameters each one covers.
const SCOPES: [&str; 7] = ["ALL", "OSC", "FILTER", "AMP", "MOD", "SEQ", "FX"];

fn scope_params(scope: usize) -> Vec<usize> {
    let osc: Vec<usize> = (0..16)
        .chain([64, 65, 68, 69, 72, 73, 74, 75, 76, 77, 78, 79, 60])
        .collect();
    let filter: Vec<usize> = (16..24).chain(80..85).collect();
    let amp: Vec<usize> = [25, 26, 27, 28, 29, 30, 88, 89]
        .into_iter()
        .chain(48..54)
        .chain([112, 113])
        .collect();
    let modu: Vec<usize> = (40..48)
        .chain(104..112)
        .chain(85..88)
        .chain(90..99)
        .collect();
    let fx: Vec<usize> = (32..40).chain(99..104).collect();
    let seq: Vec<usize> = (56..60).chain(128..192).collect();
    match scope {
        1 => osc,
        2 => filter,
        3 => amp,
        4 => modu,
        5 => seq,
        6 => fx,
        _ => [osc, filter, amp, modu, fx].concat(),
    }
}

/// A small xorshift generator: randomising needs no quality, only variety.
struct Rng(u64);

impl Rng {
    fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x9E37_79B9, |d| d.as_nanos() as u64);
        Self(seed | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next() % u64::from((hi - lo + 1).unsigned_abs())) as i32
    }
}

/// A factory program read from the user's programs file.
pub(crate) struct Factory {
    bank: u8,
    prog: u8,
    params: [u8; 192],
    /// The name the file gives the program, if it carries name messages.
    name: Option<String>,
}

/// Cache key for the 297-point filter frequency response curve on the FILTER screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FilterCurveKey {
    ft: FilterType,
    four: bool,
    cut: i32,
    reso: i32,
    rect_bits: [u32; 4],
}

impl FilterCurveKey {
    fn new(ft: FilterType, four: bool, cut: i32, reso: i32, rect: Rect) -> Self {
        Self {
            ft,
            four,
            cut,
            reso,
            rect_bits: [
                rect.min.x.to_bits(),
                rect.min.y.to_bits(),
                rect.max.x.to_bits(),
                rect.max.y.to_bits(),
            ],
        }
    }
}

struct Gui {
    params: Arc<BlueboxParams>,
    shared: Arc<Shared>,
    page: Page,
    osc: usize,
    lfo: usize,
    track: usize,
    // Home random.
    amt: f32,
    scope: usize,
    hist: Vec<([u8; 192], FilterType)>,
    last: String,
    // Sequencer random.
    seq_amt: f32,
    seq_all: bool,
    seq_mode: usize,
    seq_hist: Vec<[u8; 192]>,
    /// The program the knobs compare against (changed knobs show orange).
    reference: [u8; 192],
    factory: Option<Vec<Factory>>,
    bank: usize,
    list_page: usize,
    selected: usize,
    loaded: Option<usize>,
    /// The name being typed on PROGRAMS (`None`: not renaming).
    renaming: Option<String>,
    fw_text: String,
    /// The open OS file dialog, polled once per frame.
    pick: Arc<Mutex<Option<PickFuture>>>,
    /// The outcome of the last OS file import.
    import_msg: Option<String>,
    drag: Option<(usize, f32)>,
    rng: Rng,
    bg3d: Bg3d,
    /// Cached 1×3 tiled scanline overlay texture (recreated when the GL/egui context resets).
    scanline_tex: Option<egui::TextureHandle>,
    /// Memoized filter frequency response curve points keyed by filter parameters & plot rect.
    filter_curve_cache: Option<(FilterCurveKey, Vec<Pos2>)>,
    /// Timestamp of the last active user interaction for full-FPS responsiveness.
    last_interaction: Option<Instant>,
    /// Previous frame's pointer hover position to detect cursor motion.
    last_pointer_pos: Option<Pos2>,
    /// The ANALYZER page: its display state and the choices on it.
    analysis: crate::analyzer::Analysis,
    an_view: crate::analyzer::View,
    an_octaves: bool,
    an_live: bool,
}

/// Builds the editor.
impl Gui {
    fn new(params: Arc<BlueboxParams>, shared: Arc<Shared>) -> Self {
        let (fw_text, bg_animation) = {
            let guard = params
                .settings
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            (
                guard
                    .firmware_dir
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                guard.bg_animation,
            )
        };
        let bg3d = Bg3d::new(bg_animation);
        let reference = params.program();
        Gui {
            params,
            shared,
            page: Page::Home,
            osc: 0,
            lfo: 0,
            track: 0,
            amt: 0.25,
            scope: 0,
            hist: Vec::new(),
            last: String::new(),
            seq_amt: 0.25,
            seq_all: false,
            seq_mode: 0,
            seq_hist: Vec::new(),
            reference,
            factory: None,
            bank: 0,
            list_page: 0,
            selected: 0,
            loaded: None,
            renaming: None,
            fw_text,
            pick: Arc::default(),
            import_msg: None,
            drag: None,
            rng: Rng::new(),
            bg3d,
            scanline_tex: None,
            filter_curve_cache: None,
            last_interaction: None,
            last_pointer_pos: None,
            analysis: crate::analyzer::Analysis::default(),
            an_view: crate::analyzer::View::default(),
            an_octaves: false,
            an_live: true,
        }
    }
}

pub fn create(params: Arc<BlueboxParams>, shared: Arc<Shared>) -> Option<Box<dyn Editor>> {
    let state: Arc<EguiState> = params.editor_state.clone();
    let gui = Gui::new(params, shared);
    create_egui_editor(
        state,
        gui,
        |ctx, gui| {
            gui.bg3d.reset_gl_context();
            gui.scanline_tex = None;
            setup(ctx);
        },
        |ctx, setter, gui| gui.frame(ctx, setter),
    )
}

fn setup(ctx: &egui::Context) {
    scale::configure(ctx);
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "geist".into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/Geist-VariableFont_wght.ttf"
        ))),
    );
    fonts.font_data.insert(
        "geist-mono".into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/GeistMono-VariableFont_wght.ttf"
        ))),
    );
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "geist".into());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "geist-mono".into());
    ctx.set_fonts(fonts);
    ctx.style_mut(|s| {
        s.visuals.panel_fill = BG;
        s.visuals.window_fill = BG;
        s.visuals.override_text_color = Some(INK);
        s.visuals.extreme_bg_color = Color32::from_rgb(0x17, 0x3f, 0x8f);
        s.visuals.selection.bg_fill = ACCENT.linear_multiply(0.5);
        s.visuals.text_cursor.stroke = st(1.5, INK);
    });
}

/// The value being typed in, after a double-click on a value: one at a time, kept in
/// egui's memory under [`ENTRY`].
#[derive(Clone)]
struct Entry {
    /// The control the value is typed for.
    key: egui::Id,
    text: String,
    /// The last Enter picked nothing: the text shows red until it changes.
    bad: bool,
    /// The field has yet to take focus: no loss of focus closes it this frame.
    fresh: bool,
}

const ENTRY: &str = "value-entry";

/// Text typed in a value field that picked nothing.
const BAD: Color32 = Color32::from_rgb(0xff, 0x6b, 0x6b);

/// Drawing context for one frame.
struct Cx<'a> {
    ui: &'a mut egui::Ui,
    setter: &'a ParamSetter<'a>,
    params: &'a BlueboxParams,
}

impl Cx<'_> {
    fn painter(&self) -> &egui::Painter {
        self.ui.painter()
    }

    fn text(
        &self,
        pos: Pos2,
        align: Align2,
        s: &str,
        size: f32,
        color: Color32,
        mono: bool,
        spacing: f32,
    ) -> Rect {
        let mut job = LayoutJob::default();
        job.append(
            s,
            0.0,
            egui::TextFormat {
                font_id: if mono {
                    FontId::monospace(size)
                } else {
                    FontId::proportional(size)
                },
                color,
                extra_letter_spacing: spacing,
                ..Default::default()
            },
        );
        let galley = self.ui.fonts(|f| f.layout_job(job));
        let rect = align.anchor_size(pos, galley.size());
        self.painter().galley(rect.min, galley, color);
        rect
    }

    /// The width of `s` as `text` would lay it out.
    fn text_width(&self, s: &str, size: f32, mono: bool, spacing: f32) -> f32 {
        let mut job = LayoutJob::default();
        job.append(
            s,
            0.0,
            egui::TextFormat {
                font_id: if mono {
                    FontId::monospace(size)
                } else {
                    FontId::proportional(size)
                },
                extra_letter_spacing: spacing,
                ..Default::default()
            },
        );
        self.ui.fonts(|f| f.layout_job(job)).size().x
    }

    fn caption(&self, pos: Pos2, s: &str, color: Color32) -> Rect {
        self.text(pos, Align2::LEFT_TOP, s, 13.0, color, true, 3.0)
    }

    fn hline(&self, y: f32) {
        self.painter()
            .line_segment([pos2(48.0, y), pos2(W - 48.0, y)], st(1.0, white(0.18)));
    }

    fn value(&self, n: usize) -> i32 {
        self.params.values[n].value()
    }

    fn set(&self, n: usize, v: i32) {
        let p = &self.params.values[n];
        let spec = range(n);
        let v = v.clamp(i32::from(spec.0), i32::from(spec.1));
        if p.value() != v {
            self.setter.begin_set_parameter(p);
            self.setter.set_parameter(p, v);
            self.setter.end_set_parameter(p);
        }
    }

    /// Whether Alt (Option) is held: Alt-click returns a value to its default.
    fn alt(&self) -> bool {
        self.ui.input(|i| i.modifiers.alt)
    }

    /// The typed-value field every value shares. `open` (the value's text, given on the
    /// frame of a double-click) opens a field over `at` for the control `key`, with the
    /// text selected. Enter reads the text with `read` and returns the value it picks; text
    /// that picks nothing turns red and the field stays. Escape or a click elsewhere
    /// leaves the value as it was.
    fn entry(
        &mut self,
        key: egui::Id,
        open: Option<String>,
        at: Rect,
        read: impl Fn(&str) -> Option<i32>,
    ) -> Option<i32> {
        let slot = egui::Id::new(ENTRY);
        let mut state = self
            .ui
            .memory(|m| m.data.get_temp::<Option<Entry>>(slot))
            .flatten();
        if let Some(text) = open {
            state = Some(Entry {
                key,
                text,
                bad: false,
                fresh: true,
            });
        }
        let mut e = state.filter(|e| e.key == key)?;
        let field = Rect::from_center_size(at.center(), vec2(at.width().max(76.0), 30.0));
        let layer = egui::LayerId::new(egui::Order::Foreground, key.with(ENTRY));
        let mut ui = self
            .ui
            .new_child(egui::UiBuilder::new().layer_id(layer).max_rect(field));
        ui.painter()
            .rect_filled(field.expand(2.0), CornerRadius::same(3), BG);
        let edit_id = key.with((ENTRY, "edit"));
        let before = e.text.clone();
        let resp = ui.put(
            field,
            egui::TextEdit::singleline(&mut e.text)
                .id(edit_id)
                .font(FontId::monospace(16.0))
                .text_color(if e.bad { BAD } else { INK })
                .horizontal_align(egui::Align::Center)
                // Centred in the field's height. Geist Mono sits high in its line box, so the
                // top margin is larger than the bottom one.
                .vertical_align(egui::Align::Center)
                .min_size(field.size())
                .margin(egui::Margin {
                    left: 6,
                    right: 6,
                    top: 5,
                    bottom: 3,
                })
                .char_limit(16)
                .frame(true),
        );
        if e.text != before {
            e.bad = false;
        }
        let was_fresh = e.fresh;
        if e.fresh {
            if let Some(mut st) = egui::text_edit::TextEditState::load(ui.ctx(), edit_id) {
                st.cursor.set_char_range(Some(egui::text::CCursorRange::two(
                    egui::text::CCursor::new(0),
                    egui::text::CCursor::new(e.text.chars().count()),
                )));
                st.store(ui.ctx(), edit_id);
            }
            resp.request_focus();
            e.fresh = false;
        }
        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        let escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
        let mut picked = None;
        let mut keep = true;
        if enter {
            picked = read(&e.text);
            if picked.is_some() {
                keep = false;
            } else {
                e.bad = true;
                e.fresh = true;
            }
        } else if escape || (!was_fresh && !resp.has_focus()) {
            keep = false;
        }
        self.ui
            .memory_mut(|m| m.data.insert_temp(slot, keep.then_some(e)));
        picked
    }

    /// The typed-value field for parameter `n`, opened when `open` and read as the
    /// parameter's values read.
    fn param_entry(&mut self, n: usize, open: bool, at: Rect) {
        let (lo, hi) = range(n);
        let open = open.then(|| format_param(n, self.value(n)));
        let read = |t: &str| table::parse(fmt_of(n), lo.into(), hi.into(), t);
        if let Some(v) = self.entry(egui::Id::new((ENTRY, n)), open, at, read) {
            self.set(n, v);
        }
    }

    /// For a control a press sets (a slider, a step): on the frame of a double-click, the
    /// value from before its first press, so the double-click can put it back and type.
    fn before_press(&self, resp: &egui::Response, v: i32) -> Option<i32> {
        let id = resp.id.with("before-press");
        let (pressed, now) = self.ui.input(|i| (i.pointer.primary_pressed(), i.time));
        if pressed && resp.hovered() {
            let last = self.ui.memory(|m| m.data.get_temp::<(i32, f64)>(id));
            // The second press of a double-click keeps the first's value.
            if last.is_none_or(|(_, t)| now - t > 0.3) {
                self.ui.memory_mut(|m| m.data.insert_temp(id, (v, now)));
            }
        }
        if resp.double_clicked() {
            self.ui
                .memory(|m| m.data.get_temp::<(i32, f64)>(id))
                .map(|(v, _)| v)
        } else {
            None
        }
    }

    /// A clickable text button; true when clicked.
    fn button(&mut self, rect: Rect, label: &str, strong: bool, id: &str) -> bool {
        let rect = button_rect(rect);
        let r = self.ui.interact(rect, egui::Id::new(id), Sense::click());
        let border = if r.hovered() {
            ink(0.85)
        } else if strong {
            ink(0.7)
        } else {
            ink(0.4)
        };
        self.painter().rect_stroke(
            rect,
            CornerRadius::same(3),
            st(1.0, border),
            StrokeKind::Inside,
        );
        if r.is_pointer_button_down_on() {
            self.painter()
                .rect_filled(rect, CornerRadius::same(3), white(0.08));
        }
        let color = if strong { INK } else { INK2 };
        // A leading icon character is drawn as a shape (the fonts have no such glyphs, and a
        // fallback font's metrics would shift the label), centred with the label as a group.
        let icon = label
            .split_once(' ')
            .filter(|(i, _)| matches!(*i, "⚄" | "■" | "▶"));
        if let Some((icon, text)) = icon {
            const ICON: f32 = 9.0;
            const GAP: f32 = 12.0;
            let w = ICON + GAP + self.text_width(text, 13.0, true, 3.0);
            let left = rect.center().x - w / 2.0;
            let c = pos2(left + ICON / 2.0, rect.center().y + 13.0 * CAP_DROP);
            let sq = Rect::from_center_size(c, vec2(ICON, ICON));
            match icon {
                "⚄" => {
                    self.painter().rect_stroke(
                        sq,
                        CornerRadius::same(2),
                        st(1.0, color),
                        StrokeKind::Inside,
                    );
                    self.painter().circle_filled(c, 1.3, color);
                }
                "■" => {
                    self.painter().rect_filled(sq.shrink(1.0), 0.0, color);
                }
                _ => {
                    let pts = vec![
                        pos2(sq.min.x + 1.0, sq.min.y),
                        pos2(sq.max.x, c.y),
                        pos2(sq.min.x + 1.0, sq.max.y),
                    ];
                    self.painter()
                        .add(Shape::convex_polygon(pts, color, Stroke::NONE));
                }
            }
            self.text(
                pos2(left + ICON + GAP, rect.center().y + 13.0 * CAP_DROP),
                Align2::LEFT_CENTER,
                text,
                13.0,
                color,
                true,
                3.0,
            );
        } else {
            self.text(
                rect.center() + vec2(0.0, 13.0 * CAP_DROP),
                Align2::CENTER_CENTER,
                label,
                13.0,
                color,
                true,
                3.0,
            );
        }
        r.clicked()
    }

    /// A row of options; returns the one clicked.
    fn selector(
        &mut self,
        pos: Pos2,
        options: &[&str],
        selected: usize,
        size: f32,
        id: &str,
    ) -> Option<usize> {
        let mut x = pos.x;
        let mut out = None;
        for (i, o) in options.iter().enumerate() {
            let color = if i == selected { INK } else { MUTED };
            let r = self.text(
                pos2(x, pos.y),
                Align2::LEFT_CENTER,
                o,
                size,
                color,
                true,
                2.0,
            );
            let hit = self
                .ui
                .interact(r.expand(6.0), egui::Id::new((id, i)), Sense::click());
            if i == selected {
                self.painter().line_segment(
                    [pos2(r.min.x, r.max.y + 5.0), pos2(r.max.x, r.max.y + 5.0)],
                    st(2.0, ACCENT),
                );
            } else if hit.hovered() {
                self.text(
                    pos2(x, pos.y),
                    Align2::LEFT_CENTER,
                    o,
                    size,
                    INK2,
                    true,
                    2.0,
                );
            }
            if hit.clicked() {
                out = Some(i);
            }
            x = r.max.x + size * 1.8;
        }
        out
    }

    /// A rounded on/off capsule; returns true when clicked.
    fn capsule(&mut self, rect: Rect, label: &str, on: bool, id: &str) -> bool {
        const DOT_R: f32 = 4.0;
        const GAP: f32 = 10.0;
        let rect = button_rect(rect);
        let r = self.ui.interact(rect, egui::Id::new(id), Sense::click());
        let border = if r.hovered() {
            ink(0.85)
        } else if on {
            ink(0.6)
        } else {
            ink(0.4)
        };
        // Fully round ends: the radius is half the height.
        self.painter().rect_stroke(
            rect,
            CornerRadius::same((BUTTON_H / 2.0) as u8),
            st(1.0, border),
            StrokeKind::Inside,
        );
        // The dot and the label are centred together, with equal space at both ends.
        let label_w = self.text_width(label, 12.0, true, 2.0);
        let left = rect.center().x - (2.0 * DOT_R + GAP + label_w) / 2.0;
        let dot = pos2(left + DOT_R, rect.center().y + 12.0 * CAP_DROP);
        if on {
            self.painter().circle_filled(dot, DOT_R, ACCENT);
        } else {
            self.painter().circle_stroke(dot, DOT_R, st(1.0, MUTED));
        }
        self.text(
            pos2(left + 2.0 * DOT_R + GAP, rect.center().y + 12.0 * CAP_DROP),
            Align2::LEFT_CENTER,
            label,
            12.0,
            if on { INK } else { INK2 },
            true,
            2.0,
        );
        r.clicked()
    }

    /// A stepper whose value, when clicked, opens a list of every choice to pick from.
    fn picker(&mut self, pos: Pos2, n: usize, size: f32) {
        let id = egui::Id::new(("picker", n));
        let (clicked, label, end) = self.stepper_parts(pos, n, size);
        // A small down-pointing mark after the arrows says the value opens a list.
        let (gap, hw, hh) = if size < 14.0 {
            (9.0, 4.0, 2.5)
        } else {
            (12.0, 5.0, 3.0)
        };
        let c = pos2(end.max.x + gap, pos.y + size * CAP_DROP);
        self.painter().add(Shape::convex_polygon(
            vec![
                pos2(c.x - hw, c.y - hh),
                pos2(c.x + hw, c.y - hh),
                pos2(c.x, c.y + hh),
            ],
            INK2,
            Stroke::NONE,
        ));
        let mark = Rect::from_center_size(c, vec2(18.0, 18.0));
        let mark_clicked = self
            .ui
            .interact(mark, id.with("mark"), Sense::click())
            .clicked();
        let mut open = self
            .ui
            .memory(|m| m.data.get_temp::<bool>(id))
            .unwrap_or(false);
        if clicked || mark_clicked {
            open = !open;
        }
        if self.ui.memory(|m| {
            m.data
                .get_temp::<Option<Entry>>(egui::Id::new(ENTRY))
                .flatten()
                .is_some_and(|e| e.key == egui::Id::new((ENTRY, n)))
        }) {
            open = false;
        }
        if open {
            open = self.choice_list(id, label.union(mark), n);
        }
        self.ui.memory_mut(|m| m.data.insert_temp(id, open));
    }

    /// Draws every value of parameter `n` in columns, on top of the page, under `anchor`.
    /// Picking one sets it. Returns whether the list stays open: a pick, Escape or a click
    /// elsewhere closes it.
    fn choice_list(&mut self, id: egui::Id, anchor: Rect, n: usize) -> bool {
        const SIZE: f32 = 13.0;
        const ROW: f32 = 26.0;
        const ROWS: usize = 16;
        const PAD: f32 = 8.0;
        let (lo, hi) = range(n);
        let items: Vec<(i32, String)> = (i32::from(lo)..=i32::from(hi))
            .map(|v| (v, format_param(n, v)))
            .collect();
        let cols = items.len().div_ceil(ROWS);
        let col_w = items
            .iter()
            .map(|(_, t)| self.text_width(t, SIZE, true, 1.0))
            .fold(0.0, f32::max)
            + 28.0;
        let size = vec2(
            cols as f32 * col_w + 2.0 * PAD,
            ROWS.min(items.len()) as f32 * ROW + 2.0 * PAD,
        );
        // Below the value, kept inside the faceplate; above it when there is no room.
        let mut min = pos2(anchor.min.x - PAD, anchor.max.y + 8.0);
        min.x = min.x.min(W - 20.0 - size.x).max(20.0);
        if min.y + size.y > H - 20.0 {
            min.y = (anchor.min.y - 8.0 - size.y).max(HEADER + 4.0);
        }
        let panel = Rect::from_min_size(min, size);
        let layer = egui::LayerId::new(egui::Order::Foreground, id);
        let mut ui = self
            .ui
            .new_child(egui::UiBuilder::new().layer_id(layer).max_rect(panel));
        let cx = Cx {
            ui: &mut ui,
            setter: self.setter,
            params: self.params,
        };
        // The panel itself takes clicks, so none reach the page underneath.
        let _ = cx.ui.interact(panel, id.with("panel"), Sense::click());
        cx.painter().rect(
            panel,
            CornerRadius::same(6),
            BG,
            st(1.0, ink(0.45)),
            StrokeKind::Inside,
        );
        let current = cx.value(n);
        let mut keep = true;
        for (k, (v, text)) in items.iter().enumerate() {
            let (col, row) = (k / ROWS, k % ROWS);
            let cell = Rect::from_min_size(
                pos2(
                    panel.min.x + PAD + col as f32 * col_w,
                    panel.min.y + PAD + row as f32 * ROW,
                ),
                vec2(col_w - 4.0, ROW),
            );
            let resp = cx.ui.interact(cell, id.with(k), Sense::click());
            let chosen = *v == current;
            if chosen {
                cx.painter().rect_filled(cell, 3.0, ink(0.12));
            } else if resp.hovered() {
                cx.painter().rect_filled(cell, 3.0, ink(0.06));
            }
            cx.text(
                pos2(cell.min.x + 10.0, cell.center().y + SIZE * CAP_DROP),
                Align2::LEFT_CENTER,
                text,
                SIZE,
                if chosen { ACCENT } else { INK },
                true,
                1.0,
            );
            if resp.clicked() {
                cx.set(n, *v);
                keep = false;
            }
        }
        let (escape, outside) = cx.ui.input(|i| {
            (
                i.key_pressed(egui::Key::Escape),
                i.pointer.any_click()
                    && i.pointer
                        .interact_pos()
                        .is_some_and(|p| !panel.contains(p) && !anchor.contains(p)),
            )
        });
        keep && !escape && !outside
    }

    /// Sets the automatable `filter_type` plugin parameter.
    fn set_filter_type(&self, ty: FilterType) {
        let param = &self.params.filter_type;
        let v = i32::from(ty as u8);
        if param.value() != v {
            self.setter.begin_set_parameter(param);
            self.setter.set_parameter(param, v);
            self.setter.end_set_parameter(param);
        }
    }

    /// A Blueprint stepper + popup picker for [`FilterType`] on the Filter page.
    fn filter_type_picker(&mut self, pos: Pos2, size: f32) {
        let id = egui::Id::new("filter_type_picker");
        let cur = self.params.filter_type();
        let cur_idx = cur as usize;
        let count = FilterType::COUNT;
        let left = self.text(pos, Align2::LEFT_CENTER, "‹", size * 1.3, INK2, false, 0.0);
        let label_text = cur.name().to_uppercase();
        let mid = self.text(
            pos2(left.max.x + 12.0, pos.y),
            Align2::LEFT_CENTER,
            &label_text,
            size,
            if cur == FilterType::Cem3396 {
                INK
            } else {
                ACCENT
            },
            true,
            1.5,
        );
        let right = self.text(
            pos2(mid.max.x + 12.0, pos.y),
            Align2::LEFT_CENTER,
            "›",
            size * 1.3,
            INK2,
            false,
            0.0,
        );
        let pad = vec2(6.0, 6.0);
        let lr = self
            .ui
            .interact(left.expand2(pad), id.with("l"), Sense::click());
        let rr = self
            .ui
            .interact(right.expand2(pad), id.with("r"), Sense::click());
        let mr = self
            .ui
            .interact(mid.expand2(vec2(4.0, 6.0)), id.with("m"), Sense::click());
        if lr.clicked() {
            let next = (cur_idx + count - 1) % count;
            self.set_filter_type(FilterType::ALL[next]);
        }
        if rr.clicked() {
            let next = (cur_idx + 1) % count;
            self.set_filter_type(FilterType::ALL[next]);
        }
        if mr.clicked() && self.alt() {
            self.set_filter_type(FilterType::Cem3396);
        }
        if mr.hovered() {
            let scroll = self.ui.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.5 {
                let step = if scroll > 0.0 { 1 } else { count - 1 };
                self.set_filter_type(FilterType::ALL[(cur_idx + step) % count]);
            }
        }
        let c = pos2(right.max.x + 12.0, pos.y + size * CAP_DROP);
        self.painter().add(Shape::convex_polygon(
            vec![
                pos2(c.x - 5.0, c.y - 3.0),
                pos2(c.x + 5.0, c.y - 3.0),
                pos2(c.x, c.y + 3.0),
            ],
            INK2,
            Stroke::NONE,
        ));
        let mark = Rect::from_center_size(c, vec2(18.0, 18.0));
        let mark_clicked = self
            .ui
            .interact(mark, id.with("mark"), Sense::click())
            .clicked();
        let mut open = self
            .ui
            .memory(|m| m.data.get_temp::<bool>(id))
            .unwrap_or(false);
        if (mr.clicked() && !self.alt()) || mark_clicked {
            open = !open;
        }
        if open {
            const ITEM_SIZE: f32 = 13.0;
            const ROW: f32 = 28.0;
            const PAD: f32 = 8.0;
            const ROWS: usize = 6;
            let anchor = mid.union(mark);
            let cols = FilterType::COUNT.div_ceil(ROWS);
            let col_w = FilterType::ALL
                .iter()
                .map(|t| self.text_width(&t.name().to_uppercase(), ITEM_SIZE, true, 1.0))
                .fold(0.0, f32::max)
                + 32.0;
            let sz = vec2(
                cols as f32 * col_w + 2.0 * PAD,
                ROWS.min(FilterType::COUNT) as f32 * ROW + 2.0 * PAD,
            );
            let min = pos2(
                (anchor.min.x - PAD).min(W - 20.0 - sz.x).max(20.0),
                anchor.max.y + 8.0,
            );
            let panel = Rect::from_min_size(min, sz);
            let layer = egui::LayerId::new(egui::Order::Foreground, id);
            let mut ui = self
                .ui
                .new_child(egui::UiBuilder::new().layer_id(layer).max_rect(panel));
            let cx = Cx {
                ui: &mut ui,
                setter: self.setter,
                params: self.params,
            };
            let _ = cx.ui.interact(panel, id.with("panel"), Sense::click());
            cx.painter().rect(
                panel,
                CornerRadius::same(6),
                BG,
                st(1.0, ink(0.45)),
                StrokeKind::Inside,
            );
            let mut keep = true;
            for (k, &ty) in FilterType::ALL.iter().enumerate() {
                let (col, row) = (k / ROWS, k % ROWS);
                let cell = Rect::from_min_size(
                    pos2(
                        panel.min.x + PAD + col as f32 * col_w,
                        panel.min.y + PAD + row as f32 * ROW,
                    ),
                    vec2(col_w - 4.0, ROW),
                );
                let resp = cx.ui.interact(cell, id.with(k), Sense::click());
                let chosen = ty == cur;
                if chosen {
                    cx.painter().rect_filled(cell, 3.0, ink(0.12));
                } else if resp.hovered() {
                    cx.painter().rect_filled(cell, 3.0, ink(0.06));
                }
                cx.text(
                    pos2(cell.min.x + 10.0, cell.center().y + ITEM_SIZE * CAP_DROP),
                    Align2::LEFT_CENTER,
                    &ty.name().to_uppercase(),
                    ITEM_SIZE,
                    if chosen { ACCENT } else { INK },
                    true,
                    1.0,
                );
                if resp.clicked() {
                    cx.set_filter_type(ty);
                    keep = false;
                }
            }
            let (escape, outside) = cx.ui.input(|i| {
                (
                    i.key_pressed(egui::Key::Escape),
                    i.pointer.any_click()
                        && i.pointer
                            .interact_pos()
                            .is_some_and(|p| !panel.contains(p) && !anchor.contains(p)),
                )
            });
            open = keep && !escape && !outside;
        }
        self.ui.memory_mut(|m| m.data.insert_temp(id, open));
    }

    /// Draws a stepper; returns whether its value was clicked, the value's rect and the
    /// rect of the whole control.
    fn stepper_parts(&mut self, pos: Pos2, n: usize, size: f32) -> (bool, Rect, Rect) {
        let v = self.value(n);
        let left = self.text(pos, Align2::LEFT_CENTER, "‹", size * 1.3, INK2, false, 0.0);
        let label = format_param(n, v);
        let mid = self.text(
            pos2(left.max.x + 12.0, pos.y),
            Align2::LEFT_CENTER,
            &label,
            size,
            INK,
            true,
            1.5,
        );
        let right = self.text(
            pos2(mid.max.x + 12.0, pos.y),
            Align2::LEFT_CENTER,
            "›",
            size * 1.3,
            INK2,
            false,
            0.0,
        );
        if self
            .ui
            .interact(
                left.expand(6.0),
                egui::Id::new(("stepl", n)),
                Sense::click(),
            )
            .clicked()
        {
            self.set(n, v - 1);
        }
        if self
            .ui
            .interact(
                right.expand(6.0),
                egui::Id::new(("stepr", n)),
                Sense::click(),
            )
            .clicked()
        {
            self.set(n, v + 1);
        }
        let mid_r = self.ui.interact(
            mid.expand2(vec2(3.0, 5.0)),
            egui::Id::new(("stepm", n)),
            Sense::click(),
        );
        let scroll = self.ui.input(|i| i.raw_scroll_delta.y);
        if mid_r.hovered() && scroll.abs() > 0.5 {
            self.set(n, v + scroll.signum() as i32);
        }
        let typing = mid_r.double_clicked();
        self.param_entry(n, typing, mid);
        // A double-click's two clicks open and close the list; the field takes their place.
        (mid_r.clicked() && !typing, mid, left.union(right))
    }
}

fn range(n: usize) -> (u8, u8) {
    table::PROGRAM
        .get(n)
        .map_or((0, table::STEP_REST), |s| (s.min, s.max))
}

fn fmt_of(n: usize) -> Fmt {
    table::PROGRAM.get(n).map_or(Fmt::Step, |s| s.fmt)
}

fn format_param(n: usize, v: i32) -> String {
    table::format(fmt_of(n), v)
}

impl Gui {
    /// Reads global settings under the shared read lock without cloning `Settings`
    /// (and its `program_names` map).
    fn read_settings<R>(&self, f: impl FnOnce(&Settings) -> R) -> R {
        let guard = self
            .params
            .settings
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        f(&guard)
    }

    fn update_bg3d(&mut self, ctx: &egui::Context) {
        let (bg_animation, tzfm_on, host_sync) =
            self.read_settings(|s| (s.bg_animation, s.tzfm, s.host_sync));
        self.bg3d.set_enabled(bg_animation);
        if !self.bg3d.is_visible() {
            return;
        }
        self.bg3d.set_view(self.page.bg_view());

        let backing_scale = ctx
            .input(|i| i.viewport().native_pixels_per_point)
            .unwrap_or_else(|| {
                let zoom = ctx.zoom_factor();
                if zoom > 0.0 {
                    ctx.pixels_per_point() / zoom
                } else {
                    1.0
                }
            });
        self.bg3d.set_backing_scale(backing_scale);

        let cutoff = self.params.values[16].value() as f32 / 164.0;
        let resonance = self.params.values[22].value() as f32 / 100.0;
        let volume = self.params.values[31].value() as f32 / 100.0;
        let fm_depth = self.params.values[73]
            .value()
            .max(self.params.values[77].value()) as f32
            / 100.0;
        let tzfm = if tzfm_on {
            0.32_f32.max(fm_depth)
        } else {
            fm_depth * 0.5
        };
        let rms = self.shared.level_milli.load(Ordering::Relaxed) as f32 / 1000.0;
        let energy = (0.25 + 0.25 * volume + 0.50 * rms).clamp(0.0, 1.0);
        let host_bpm = self.shared.host_bpm_milli.load(Ordering::Relaxed);
        let bpm = if host_sync && host_bpm > 0 {
            host_bpm as f32 / 1000.0
        } else {
            self.params.values[66].value() as f32
        };

        self.bg3d.set_params(BgParams {
            cutoff: cutoff.clamp(0.0, 1.0),
            resonance: resonance.clamp(0.0, 1.0),
            tzfm: tzfm.clamp(0.0, 1.0),
            energy,
            speed: 0.65,
            bpm: bpm.clamp(30.0, 250.0),
            pointer_parallax: true,
        });

        if let Some(p) = ctx.input(|i| i.pointer.hover_pos()) {
            let nx = (p.x / W) * 2.0 - 1.0;
            let ny = (p.y / H) * 2.0 - 1.0;
            self.bg3d.set_pointer(nx, ny);
        } else {
            self.bg3d.set_pointer(0.0, 0.0);
        }

        self.bg3d.step_realtime();
    }

    /// Returns `true` when the user is actively interacting (dragging, clicking, scrolling,
    /// typing, or moving the cursor within the recent high-FPS grace window).
    fn detect_active_interaction(&mut self, ctx: &egui::Context, page_changed: bool) -> bool {
        let (pointer_pos, has_input) = ctx.input(|i| {
            let pointer_active = i.pointer.any_down()
                || i.pointer.any_pressed()
                || i.pointer.any_released()
                || i.pointer.delta().length_sq() > 0.0;
            let scroll_active =
                i.raw_scroll_delta.length_sq() > 0.0 || i.smooth_scroll_delta.length_sq() > 0.0;
            let key_or_event_active = !i.keys_down.is_empty()
                || i.events.iter().any(|e| {
                    matches!(
                        e,
                        egui::Event::Key { .. }
                            | egui::Event::Text(_)
                            | egui::Event::PointerButton { .. }
                            | egui::Event::MouseWheel { .. }
                            | egui::Event::PointerMoved(_)
                            | egui::Event::Touch { .. }
                    )
                });
            (
                i.pointer.hover_pos(),
                pointer_active || scroll_active || key_or_event_active,
            )
        });
        let pointer_moved = pointer_pos != self.last_pointer_pos;
        self.last_pointer_pos = pointer_pos;
        let dragging = self.drag.is_some() || ctx.dragged_id().is_some();
        let now = Instant::now();
        if has_input || pointer_moved || dragging || page_changed {
            self.last_interaction = Some(now);
            return true;
        }
        self.last_interaction
            .is_some_and(|t| now.saturating_duration_since(t) < INTERACTION_HIGH_FPS_WINDOW)
    }

    fn frame(&mut self, ctx: &egui::Context, setter: &ParamSetter) {
        let prev_page = self.page;
        self.update_bg3d(ctx);
        let state = self.params.editor_state.clone();
        // Zoom the design grid to the window the host gave (see `scale`).
        scale::apply_zoom(ctx, &state);
        let params = self.params.clone();
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG))
            .show(ctx, |ui| {
                let mut cx = Cx {
                    ui,
                    setter,
                    params: &params,
                };
                background(&cx, &self.bg3d, &mut self.scanline_tex);
                self.header(&mut cx);
                self.poll_pick(&cx);
                let needs_os = self.shared.status() == Status::NoFirmware;
                match self.page {
                    _ if needs_os && self.page != Page::Setup => self.firmware_prompt(&mut cx),
                    Page::Home => self.home(&mut cx),
                    Page::Programs => self.programs(&mut cx),
                    Page::Osc => self.osc(&mut cx),
                    Page::Filter => self.filter(&mut cx),
                    Page::Amp => self.amp(&mut cx),
                    Page::Mod => self.modulation(&mut cx),
                    Page::Seq => self.seq(&mut cx),
                    Page::Fx => self.fx(&mut cx),
                    Page::Analyzer => self.analyzer_page(&mut cx),
                    Page::Setup => self.setup_page(&mut cx),
                }
                self.tabs(&mut cx);
                scale::grip(cx.ui, &state);
            });
        let page_changed = self.page != prev_page;
        if page_changed {
            self.bg3d.set_view(self.page.bg_view());
        }
        // The audio thread feeds the analyzer only while its page shows.
        let analyzing = self.page == Page::Analyzer;
        self.shared.tap.on.store(analyzing, Ordering::Relaxed);
        let active = self.detect_active_interaction(ctx, page_changed) || analyzing;
        if self.bg3d.needs_repaint() {
            if active || self.bg3d.is_transitioning() {
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(AMBIENT_BG_REPAINT_INTERVAL);
            }
        } else {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    // ------------------------------------------------------------------ chrome

    fn header(&mut self, cx: &mut Cx) {
        // The header sits above the faceplate, whose top edge (see `background`) is its rule;
        // everything in it is centred on the row.
        let y = HEADER / 2.0;
        let top = y - BUTTON_H / 2.0;
        cx.text(
            pos2(40.0, y),
            Align2::LEFT_CENTER,
            "BLUEBOX",
            15.0,
            INK,
            true,
            5.0,
        );
        let prog = self
            .loaded
            .and_then(|i| self.factory.as_ref()?.get(i))
            .map_or_else(
                || "EDIT".to_owned(),
                |f| format!("{}·{:03}", f.bank + 1, f.prog + 1),
            );
        let r = cx.caption(pos2(190.0, y - 8.0), "PROG", INK2);
        cx.text(
            pos2(r.max.x + 12.0, y),
            Align2::LEFT_CENTER,
            &prog,
            18.0,
            HIGHLIGHT,
            true,
            1.0,
        );
        let r = cx.caption(pos2(360.0, y - 8.0), "BPM", INK2);
        cx.text(
            pos2(r.max.x + 12.0, y),
            Align2::LEFT_CENTER,
            &cx.value(66).to_string(),
            18.0,
            INK,
            true,
            1.0,
        );
        let r = cx.caption(pos2(480.0, y - 8.0), "TRANS", INK2);
        self.header_transpose(cx, r, pos2(r.max.x + 12.0, y));

        let (status, color) = match self.shared.status() {
            Status::Idle => ("IDLE".to_owned(), MUTED),
            Status::Booting => ("BOOTING".to_owned(), HIGHLIGHT),
            Status::Running => {
                let speed = f64::from(self.shared.speed_milli.load(Ordering::Relaxed)) / 1000.0;
                (format!("RUNNING · {speed:.2}× RT"), INK2)
            }
            Status::NoFirmware => ("NO OS FILES · SEE SETUP".to_owned(), ACCENT),
            Status::Failed => ("OS FILES DID NOT LOAD".to_owned(), ACCENT),
        };
        cx.text(
            pos2(620.0, y),
            Align2::LEFT_CENTER,
            &status,
            12.0,
            color,
            true,
            2.0,
        );

        let rect = Rect::from_min_size(pos2(864.0, top), vec2(64.0, BUTTON_H));
        if cx.button(rect, "INIT", false, "hdr-init") {
            self.init_patch(cx);
        }
        let running = self.shared.seq_running.load(Ordering::Relaxed);
        let rect = Rect::from_min_size(pos2(940.0, top), vec2(124.0, BUTTON_H));
        if cx.capsule(
            rect,
            if running { "SEQ STOP" } else { "SEQ START" },
            running,
            "hdr-seq",
        ) {
            self.shared.send(Control::StartStop);
        }
        let rect = Rect::from_min_size(pos2(1076.0, top), vec2(80.0, BUTTON_H));
        let tzfm = self.read_settings(|s| s.tzfm);
        if cx.capsule(rect, "TZFM*", tzfm, "hdr-tzfm") {
            let mut settings = self.params.settings();
            settings.tzfm = !tzfm;
            self.apply_settings(settings);
        }
        let rect = Rect::from_min_size(pos2(1168.0, top), vec2(72.0, BUTTON_H));
        if cx.button(rect, "PANIC", false, "hdr-panic") {
            self.shared.send(Control::Panic);
        }
    }

    /// Interactive transpose readout in the header: click for a choice list, drag or scroll
    /// to adjust, double-click to type, Alt-click to reset to 0.
    fn header_transpose(&mut self, cx: &mut Cx, caption: Rect, pos: Pos2) {
        const N: usize = 55;
        let (lo, hi) = range(N);
        let v = cx.value(N);
        let id = egui::Id::new(("picker", N));
        let mut open = cx
            .ui
            .memory(|m| m.data.get_temp::<bool>(id))
            .unwrap_or(false);
        let text = format_param(N, v);
        let est_w = cx.text_width(&text, 18.0, true, 1.0);
        let est_hit = caption.union(Rect::from_min_size(
            pos2(pos.x, pos.y - 16.0),
            vec2(est_w + 24.0, 32.0),
        ));
        let hot = open || cx.ui.rect_contains_pointer(est_hit);
        let val_rect = cx.text(
            pos,
            Align2::LEFT_CENTER,
            &text,
            18.0,
            if hot { HIGHLIGHT } else { INK },
            true,
            1.0,
        );
        let c = pos2(val_rect.max.x + 11.0, pos.y + 18.0 * CAP_DROP);
        cx.painter().add(Shape::convex_polygon(
            vec![
                pos2(c.x - 4.5, c.y - 2.5),
                pos2(c.x + 4.5, c.y - 2.5),
                pos2(c.x, c.y + 2.5),
            ],
            if hot { HIGHLIGHT } else { INK2 },
            Stroke::NONE,
        ));
        let hit = caption
            .union(val_rect)
            .union(Rect::from_center_size(c, vec2(18.0, 18.0)))
            .expand2(vec2(4.0, 6.0));
        let resp = cx.ui.interact(hit, id.with("hdr"), Sense::click_and_drag());
        let param = &cx.params.values[N];
        if resp.drag_started() {
            cx.setter.begin_set_parameter(param);
            self.drag = Some((N, v as f32));
            open = false;
        }
        if resp.dragged()
            && let Some((dn, acc)) = self.drag.as_mut()
            && *dn == N
        {
            let fine = cx.ui.input(|i| i.modifiers.shift);
            let span = f32::from(hi - lo).max(1.0);
            let per_px = span / if fine { 900.0 } else { 220.0 };
            *acc = (*acc - resp.drag_delta().y * per_px + resp.drag_delta().x * per_px * 0.5)
                .clamp(f32::from(lo), f32::from(hi));
            let nv = acc.round() as i32;
            if nv != param.value() {
                cx.setter.set_parameter(param, nv);
            }
        }
        if resp.drag_stopped() {
            cx.setter.end_set_parameter(param);
            self.drag = None;
        }
        let alt = cx.alt();
        if resp.clicked() && !alt {
            open = !open;
        }
        if resp.clicked() && alt {
            cx.set(N, 37);
            open = false;
        }
        if resp.double_clicked() {
            open = false;
        }
        cx.param_entry(N, resp.double_clicked(), val_rect);
        if resp.hovered() {
            let scroll = cx.ui.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.5 {
                cx.set(N, v + scroll.signum() as i32);
            }
            resp.on_hover_text(
                "Key Off / Transpose — click to pick, drag or scroll, double-click to type, Alt-click for 0",
            );
        }
        if open {
            open = cx.choice_list(id, hit, N);
        }
        cx.ui.memory_mut(|m| m.data.insert_temp(id, open));
    }

    fn tabs(&mut self, cx: &mut Cx) {
        cx.painter().line_segment(
            [pos2(10.0, H - 80.0), pos2(W - 10.0, H - 80.0)],
            st(1.0, white(0.18)),
        );
        let step = (W - 96.0) / PAGES.len() as f32;
        for (i, (page, name)) in PAGES.iter().enumerate() {
            let c = pos2(48.0 + step * (i as f32 + 0.5), H - 36.0);
            let on = *page == self.page;
            let r = cx.text(
                c,
                Align2::CENTER_CENTER,
                name,
                15.0,
                if on { INK } else { INK2 },
                true,
                3.5,
            );
            if on {
                cx.painter().circle_filled(pos2(c.x, H - 62.0), 4.0, ACCENT);
            }
            if cx
                .ui
                .interact(
                    r.expand2(vec2(14.0, 18.0)),
                    egui::Id::new(("tab", i)),
                    Sense::click(),
                )
                .clicked()
            {
                self.page = *page;
            }
        }
    }

    // ------------------------------------------------------------------ analyzer

    /// ANALYZER: spectrum (FFT curve or third-octave bars), L/R meters, a triggered
    /// oscilloscope and live readouts of the plugin's own output.
    fn analyzer_page(&mut self, cx: &mut Cx) {
        use crate::analyzer::{
            Channel, DB_BOT, DB_TOP, NBANDS, NPTS, SCOPE_POINTS, SCOPE_SECONDS, freq_at,
            freq_label, meter_pos,
        };
        let row = 94.0;
        if let Some(i) = cx.selector(
            pos2(48.0, row),
            &["1/3-OCT", "FFT"],
            usize::from(!self.an_octaves),
            13.0,
            "an-mode",
        ) {
            self.an_octaves = i == 0;
        }
        cx.text(
            pos2(280.0, row),
            Align2::LEFT_CENTER,
            "IN",
            13.0,
            MUTED,
            true,
            2.0,
        );
        let channels = [Channel::Both, Channel::Left, Channel::Right];
        let ch = channels
            .iter()
            .position(|c| *c == self.an_view.channel)
            .unwrap_or(0);
        if let Some(i) = cx.selector(pos2(316.0, row), &["L+R", "L", "R"], ch, 13.0, "an-ch") {
            self.an_view.channel = channels[i];
        }
        cx.text(
            pos2(516.0, row),
            Align2::LEFT_CENTER,
            "SR",
            13.0,
            MUTED,
            true,
            2.0,
        );
        let rate = self.shared.tap.rate.load(Ordering::Relaxed);
        let sr = if rate.is_multiple_of(1000) {
            format!("{}K", rate / 1000)
        } else {
            format!("{:.1}K", rate as f32 / 1000.0)
        };
        cx.text(
            pos2(552.0, row),
            Align2::LEFT_CENTER,
            &sr,
            14.0,
            INK,
            true,
            1.0,
        );
        let reset = Rect::from_min_size(pos2(986.0, row - 18.0), vec2(132.0, BUTTON_H));
        let live = Rect::from_min_size(pos2(1130.0, row - 18.0), vec2(102.0, BUTTON_H));
        let reset_clicked = cx.button(reset, "RESET PEAKS", false, "an-reset");
        if cx.capsule(live, "LIVE", self.an_live, "an-live") {
            self.an_live = !self.an_live;
        }

        if self.an_live {
            let dt = cx.ui.input(|i| i.unstable_dt);
            self.analysis.update(&self.shared.tap, dt, self.an_view);
        }
        if reset_clicked {
            self.analysis.reset_peaks();
        }
        let a = &self.analysis;
        let db = |v: f32| {
            if v <= -99.5 {
                "-INF".to_owned()
            } else {
                format!("{v:.1}")
            }
        };

        cx.text(
            pos2(46.0, 146.0),
            Align2::LEFT_CENTER,
            "SPECTRUM",
            40.0,
            INK,
            false,
            -0.5,
        );
        let analysis = if self.an_octaves {
            format!("1/3-OCT · {NBANDS} BANDS")
        } else {
            format!("FFT {} · HANN", a.nfft)
        };
        let peak = a.peak[0].max(a.peak[1]);
        cx.caption(
            pos2(48.0, 172.0),
            &format!("{analysis} · RMS {} DB · PEAK {}", db(a.rms), db(peak)),
            INK2,
        );

        // Spectrum.
        let g = Rect::from_min_max(pos2(48.0, 205.0), pos2(W - 48.0, 406.0));
        let frame = st(1.0, white(0.3));
        cx.painter()
            .rect_stroke(g, CornerRadius::same(2), frame, StrokeKind::Inside);
        let plot = g.shrink2(vec2(8.0, 12.0));
        let xmap = |f: f32| plot.min.x + (f / 20.0).log10() / 3.0 * plot.width();
        let ymap = |v: f32| {
            plot.max.y - (v.clamp(DB_BOT, DB_TOP) - DB_BOT) / (DB_TOP - DB_BOT) * plot.height()
        };
        Self::dot_grid(cx, g, 4);
        for v in [-6.0, -24.0, -48.0, -72.0] {
            cx.text(
                pos2(g.min.x + 12.0, ymap(v)),
                Align2::LEFT_CENTER,
                &format!("{v:.0}"),
                10.0,
                MUTED,
                true,
                1.0,
            );
        }
        let base = plot.max.y;
        if self.an_octaves {
            let w = plot.width() / NBANDS as f32;
            for (i, (v, h)) in a.bands.iter().zip(&a.band_hold).enumerate() {
                let x = xmap(freq_at(i, NBANDS));
                let bar =
                    Rect::from_min_max(pos2(x - w * 0.34, ymap(*v)), pos2(x + w * 0.34, base));
                cx.painter().rect_filled(bar, 0.0, white(0.22));
                cx.painter().line_segment(
                    [pos2(bar.min.x, bar.min.y), pos2(bar.max.x, bar.min.y)],
                    st(2.0, INK),
                );
                let hy = ymap(*h);
                cx.painter()
                    .line_segment([pos2(bar.min.x, hy), pos2(bar.max.x, hy)], st(1.0, MUTED));
            }
        } else {
            let pts: Vec<Pos2> = (0..NPTS)
                .map(|i| pos2(xmap(freq_at(i, NPTS)), ymap(a.curve[i])))
                .collect();
            let mut mesh = egui::Mesh::default();
            let fill = white(0.12);
            for (i, p) in pts.iter().enumerate() {
                mesh.colored_vertex(*p, fill);
                mesh.colored_vertex(pos2(p.x, base), fill);
                if i > 0 {
                    let k = (2 * i) as u32;
                    mesh.add_triangle(k - 2, k - 1, k);
                    mesh.add_triangle(k - 1, k, k + 1);
                }
            }
            cx.painter().add(Shape::mesh(mesh));
            let hold: Vec<Pos2> = (0..NPTS)
                .map(|i| pos2(xmap(freq_at(i, NPTS)), ymap(a.hold[i])))
                .collect();
            cx.painter().add(Shape::line(hold, st(1.0, MUTED)));
            cx.painter().add(Shape::line(pts, st(2.0, INK)));
        }
        if let Some(i) = a.strongest() {
            let f = freq_at(i, NPTS);
            let x = xmap(f);
            let mut y = g.min.y;
            while y < g.max.y {
                cx.painter()
                    .line_segment([pos2(x, y), pos2(x, (y + 4.0).min(g.max.y))], st(1.0, INK2));
                y += 8.0;
            }
            cx.text(
                pos2(x + 8.0, g.min.y - 13.0),
                Align2::LEFT_CENTER,
                &freq_label(f),
                12.0,
                ACCENT,
                true,
                1.5,
            );
        }
        let ticks = [
            (20.0, "20 HZ"),
            (50.0, "50"),
            (100.0, "100"),
            (200.0, "200"),
            (500.0, "500"),
            (1000.0, "1K"),
            (2000.0, "2K"),
            (5000.0, "5K"),
            (10_000.0, "10K"),
            (20_000.0, "20K"),
        ];
        for (k, (f, label)) in ticks.iter().enumerate() {
            let align = match k {
                0 => Align2::LEFT_CENTER,
                9 => Align2::RIGHT_CENTER,
                _ => Align2::CENTER_CENTER,
            };
            cx.text(pos2(xmap(*f), 422.0), align, label, 12.0, INK2, true, 2.0);
        }

        // Meters.
        let (m0, m1) = (84.0, 1140.0);
        let mx = |v: f32| m0 + meter_pos(v) * (m1 - m0);
        for (c, (y, label)) in [(468.0, "L"), (504.0, "R")].into_iter().enumerate() {
            cx.text(
                pos2(48.0, y),
                Align2::LEFT_CENTER,
                label,
                13.0,
                INK2,
                true,
                2.0,
            );
            cx.painter()
                .line_segment([pos2(m0, y), pos2(m1, y)], st(1.2, white(0.35)));
            let xl = mx(a.level[c]);
            if xl > m0 + 0.5 {
                cx.painter()
                    .line_segment([pos2(m0, y), pos2(xl, y)], st(4.0, INK));
            }
            let hot = a.peak[c] > -6.0;
            cx.painter()
                .circle_filled(pos2(mx(a.peak[c]), y), 5.0, if hot { ACCENT } else { INK });
            cx.text(
                pos2(W - 48.0, y),
                Align2::RIGHT_CENTER,
                &format!("{} DB", db(a.level[c])),
                13.0,
                INK,
                true,
                1.5,
            );
        }
        for v in [-60.0, -40.0, -24.0, -12.0, -6.0, 0.0] {
            let x = mx(v);
            cx.painter()
                .line_segment([pos2(x, 522.0), pos2(x, 528.0)], st(1.0, MUTED));
            cx.text(
                pos2(x, 541.0),
                Align2::CENTER_CENTER,
                &format!("{v:.0}"),
                11.0,
                MUTED,
                true,
                1.0,
            );
        }
        cx.painter().line_segment(
            [pos2(40.0, 564.0), pos2(W - 40.0, 564.0)],
            st(1.0, white(0.18)),
        );

        // Oscilloscope.
        cx.caption(pos2(48.0, 580.0), "OSCILLOSCOPE", INK);
        cx.text(
            pos2(W - 48.0, 588.0),
            Align2::RIGHT_CENTER,
            &format!("{:.1} MS", SCOPE_SECONDS * 1000.0),
            13.0,
            INK2,
            true,
            2.0,
        );
        let sc = Rect::from_min_max(pos2(48.0, 609.0), pos2(W - 48.0, 795.0));
        cx.painter()
            .rect_stroke(sc, CornerRadius::same(2), frame, StrokeKind::Inside);
        Self::dot_grid(cx, sc, 3);
        let mid = sc.center().y;
        cx.painter().line_segment(
            [pos2(sc.min.x + 6.0, mid), pos2(sc.max.x - 6.0, mid)],
            st(1.0, white(0.25)),
        );
        let half = sc.height() / 2.0 - 12.0;
        let sx =
            |i: usize| sc.min.x + 8.0 + i as f32 / (SCOPE_POINTS - 1) as f32 * (sc.width() - 16.0);
        let trace: Vec<Pos2> = a
            .scope
            .iter()
            .enumerate()
            .map(|(i, v)| pos2(sx(i), mid - (v / a.amp).clamp(-1.0, 1.0) * half))
            .collect();
        cx.painter().add(Shape::line(trace, st(1.8, INK)));
        if let Some(t) = a.trigger {
            cx.painter().circle_filled(pos2(sx(t), mid), 4.5, ACCENT);
        }

        // Readouts.
        let y = 838.0;
        cx.text(
            pos2(48.0, y),
            Align2::LEFT_CENTER,
            "TRIG",
            13.0,
            MUTED,
            true,
            2.0,
        );
        if let Some(i) = cx.selector(
            pos2(108.0, y),
            &["RISE", "FALL"],
            usize::from(self.an_view.falling),
            13.0,
            "an-trig",
        ) {
            self.an_view.falling = i == 1;
        }
        cx.text(
            pos2(364.0, y),
            Align2::LEFT_CENTER,
            "PHASE",
            13.0,
            MUTED,
            true,
            2.0,
        );
        let bar = Rect::from_min_max(pos2(434.0, y - 5.0), pos2(614.0, y + 5.0));
        cx.painter().rect_stroke(
            bar,
            CornerRadius::same(2),
            st(1.0, white(0.45)),
            StrokeKind::Inside,
        );
        let c = bar.center().x;
        let e = c + a.corr.clamp(-1.0, 1.0) * (bar.width() / 2.0 - 2.0);
        cx.painter().rect_filled(
            Rect::from_min_max(
                pos2(c.min(e), bar.min.y + 2.0),
                pos2(c.max(e), bar.max.y - 2.0),
            ),
            CornerRadius::same(1),
            INK,
        );
        cx.painter().line_segment(
            [pos2(c, bar.min.y - 3.0), pos2(c, bar.max.y + 3.0)],
            st(1.0, INK2),
        );
        let cells = [
            (772.0, "L", db(a.level[0])),
            (896.0, "R", db(a.level[1])),
            (1018.0, "CORR", format!("{:+.2}", a.corr)),
        ];
        for (x, label, value) in cells {
            let r = cx.text(
                pos2(x, y),
                Align2::LEFT_CENTER,
                label,
                13.0,
                MUTED,
                true,
                2.0,
            );
            cx.text(
                pos2(r.max.x + 12.0, y),
                Align2::LEFT_CENTER,
                &value,
                15.0,
                INK,
                true,
                1.0,
            );
        }
    }

    /// The analyzer's dotted grid inside `rect`: `rows` rows of dots, 24 columns.
    fn dot_grid(cx: &Cx, rect: Rect, rows: usize) {
        let inner = rect.shrink2(vec2(8.0, 8.0));
        for r in 0..rows {
            let y = inner.min.y + inner.height() * r as f32 / (rows - 1) as f32;
            for k in 0..=24 {
                let x = inner.min.x + inner.width() * k as f32 / 24.0;
                cx.painter().circle_filled(pos2(x, y), 1.1, white(0.28));
            }
        }
    }

    // ------------------------------------------------------------------ widgets

    /// A ring knob for parameter `n`, centred at `c` with radius `r`.
    fn knob(&mut self, cx: &mut Cx, c: Pos2, r: f32, n: usize, label: &str) {
        let (lo, hi) = range(n);
        let v = cx.value(n);
        let f = (v - i32::from(lo)) as f32 / f32::from((hi - lo).max(1));
        let changed = self.reference[n] != u8::try_from(v).unwrap_or(0);
        let p = cx.painter();
        p.circle_stroke(c, r, st(1.2, white(0.42)));
        let angle = |f: f32| (135.0 + 270.0 * f).to_radians();
        let at = |f: f32| c + vec2(angle(f).cos(), angle(f).sin()) * r;
        let steps = 48;
        let pts: Vec<Pos2> = (0..=steps)
            .map(|i| at(f * i as f32 / steps as f32))
            .collect();
        if f > 0.0 {
            p.add(Shape::line(
                pts,
                st(2.4, if changed { ACCENT } else { white(0.85) }),
            ));
        }
        p.circle_filled(
            at(f),
            (r * 0.08).max(3.5),
            if changed { ACCENT } else { INK },
        );
        let text = format_param(n, v);
        let size = (r * 0.42).clamp(12.0, 34.0) * if text.len() > 5 { 0.62 } else { 1.0 };
        cx.text(c, Align2::CENTER_CENTER, &text, size, INK, true, 0.0);
        cx.text(
            pos2(c.x, c.y + r + 18.0),
            Align2::CENTER_CENTER,
            label,
            (r * 0.2).clamp(11.0, 14.0),
            INK2,
            true,
            2.5,
        );

        let rect = Rect::from_center_size(c, Vec2::splat(r * 2.0 + 8.0));
        let resp = cx
            .ui
            .interact(rect, egui::Id::new(("knob", n)), Sense::click_and_drag());
        let param = &cx.params.values[n];
        if resp.drag_started() {
            cx.setter.begin_set_parameter(param);
            self.drag = Some((n, v as f32));
        }
        if resp.dragged()
            && let Some((dn, acc)) = self.drag.as_mut()
            && *dn == n
        {
            {
                let fine = cx.ui.input(|i| i.modifiers.shift);
                let span = f32::from(hi - lo).max(1.0);
                let per_px = span / if fine { 900.0 } else { 220.0 };
                *acc = (*acc - resp.drag_delta().y * per_px + resp.drag_delta().x * per_px * 0.5)
                    .clamp(f32::from(lo), f32::from(hi));
                let nv = acc.round() as i32;
                if nv != param.value() {
                    cx.setter.set_parameter(param, nv);
                }
            }
        }
        if resp.drag_stopped() {
            cx.setter.end_set_parameter(param);
            self.drag = None;
        }
        if resp.clicked() && cx.alt() {
            cx.set(n, i32::from(self.reference[n]));
        }
        let at = Rect::from_center_size(c, vec2(r * 1.7, 30.0));
        cx.param_entry(n, resp.double_clicked(), at);
        if resp.hovered() {
            let scroll = cx.ui.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.5 {
                cx.set(n, v + scroll.signum() as i32);
            }
            resp.on_hover_text(table::PROGRAM.get(n).map_or("", |s| s.name));
        }
    }

    /// A row of knobs spread over `[x0, x1]`.
    fn knob_row(&mut self, cx: &mut Cx, x0: f32, x1: f32, y: f32, r: f32, items: &[(usize, &str)]) {
        if items.is_empty() {
            return;
        }
        let step = (x1 - x0) / items.len() as f32;
        for (i, (n, label)) in items.iter().enumerate() {
            self.knob(cx, pos2(x0 + step * (i as f32 + 0.5), y + r), r, *n, label);
        }
    }

    /// An ADSR picture (with an optional delay stage).
    fn envelope(cx: &Cx, rect: Rect, delay: Option<i32>, a: i32, d: i32, s: i32, r: i32) {
        let p = cx.painter();
        p.line_segment(
            [rect.left_bottom(), rect.right_bottom()],
            st(1.0, white(0.28)),
        );
        let total = delay.unwrap_or(0) as f32 + a as f32 + d as f32 + r as f32 + 60.0;
        let sx = rect.width() / total.max(1.0);
        let top = rect.top() + 6.0;
        let bottom = rect.bottom();
        let sus = bottom - (bottom - top) * s as f32 / 100.0;
        let mut x = rect.left();
        let mut pts = vec![pos2(x, bottom)];
        if let Some(dl) = delay {
            x += dl as f32 * sx;
            pts.push(pos2(x, bottom));
        }
        x += a as f32 * sx;
        pts.push(pos2(x, top));
        x += d as f32 * sx;
        pts.push(pos2(x, sus));
        x += 60.0 * sx;
        pts.push(pos2(x, sus));
        x += r as f32 * sx;
        pts.push(pos2(x, bottom));
        for q in &pts[1..pts.len() - 1] {
            p.circle_filled(*q, 3.0, INK);
        }
        p.add(Shape::line(pts, st(2.0, INK)));
    }

    /// The random row: amount slider, RANDOM, UNDO. Returns (randomise, undo) clicks.
    fn random_row(cx: &mut Cx, pos: Pos2, amt: &mut f32, can_undo: bool, id: &str) -> (bool, bool) {
        let r = cx.caption(pos2(pos.x, pos.y - 8.0), "AMOUNT", INK2);
        let track = Rect::from_min_size(pos2(r.max.x + 18.0, pos.y - 1.0), vec2(150.0, 2.0));
        let p = cx.painter();
        p.rect_filled(track, 0.0, white(0.25));
        let fill = Rect::from_min_size(track.min, vec2(track.width() * *amt, 2.0));
        p.rect_filled(fill, 0.0, ACCENT);
        let resp = cx.ui.interact(
            track.expand2(vec2(8.0, 10.0)),
            egui::Id::new((id, "amt")),
            Sense::click_and_drag(),
        );
        let readout = Rect::from_min_size(pos2(track.max.x + 12.0, pos.y - 14.0), vec2(60.0, 28.0));
        let readout_resp =
            cx.ui
                .interact(readout, egui::Id::new((id, "amt-value")), Sense::click());
        let percent = |a: f32| (a * 100.0).round() as i32;
        let before = cx.before_press(&resp, percent(*amt));
        if let Some(b) = before {
            *amt = b as f32 / 100.0;
        } else if let Some(ptr) = resp.interact_pointer_pos() {
            *amt = ((ptr.x - track.min.x) / track.width()).clamp(0.0, 1.0);
        }
        let typing = before.is_some() || readout_resp.double_clicked();
        let open = typing.then(|| format!("{}%", percent(*amt)));
        let read = |t: &str| table::parse(Fmt::Plain, 0, 100, t);
        if let Some(v) = cx.entry(egui::Id::new((ENTRY, id, "amt")), open, readout, read) {
            *amt = v as f32 / 100.0;
        }
        let thumb = pos2(track.min.x + track.width() * *amt, pos.y);
        cx.painter()
            .circle_filled(thumb, 6.0, if resp.dragged() { ACCENT } else { INK });
        cx.text(
            pos2(track.max.x + 18.0, pos.y),
            Align2::LEFT_CENTER,
            &format!("{:.0}%", *amt * 100.0),
            17.0,
            INK,
            true,
            0.0,
        );
        let rnd = Rect::from_min_size(pos2(track.max.x + 84.0, pos.y - 18.0), vec2(150.0, 36.0));
        let undo = Rect::from_min_size(pos2(rnd.max.x + 12.0, pos.y - 18.0), vec2(86.0, 36.0));
        let a = cx.button(rnd, "⚄ RANDOM", true, &format!("{id}-rnd"));
        let b = cx.button(undo, "UNDO", can_undo, &format!("{id}-undo")) && can_undo;
        (a, b)
    }

    // ------------------------------------------------------------------ actions

    fn set_program(cx: &Cx, program: &[u8; 192]) {
        for (n, v) in program.iter().enumerate() {
            cx.set(n, i32::from(*v));
        }
    }

    fn randomise(&mut self, cx: &Cx, indices: &[usize], amt: f32) -> usize {
        let mut count = 0;
        for &n in indices {
            let (lo, hi) = range(n);
            let v = cx.value(n);
            let discrete = matches!(
                fmt_of(n),
                Fmt::Dest
                    | Fmt::ModDest
                    | Fmt::Source
                    | Fmt::LfoShape
                    | Fmt::AnalogShape
                    | Fmt::Switch
                    | Fmt::ShapeMod
                    | Fmt::Poles
                    | Fmt::EnvCurve
                    | Fmt::ClockDiv
                    | Fmt::Wave
            );
            let nv = if discrete {
                if self.rng.unit() < amt {
                    self.rng.range(i32::from(lo), i32::from(hi))
                } else {
                    v
                }
            } else {
                let target = self.rng.range(i32::from(lo), i32::from(hi)) as f32;
                (v as f32 + amt * (target - v as f32)).round() as i32
            };
            if nv != v {
                cx.set(n, nv);
                count += 1;
            }
        }
        count
    }

    /// Persists and applies changed settings. Returns `true` if a `Control::Restart`
    /// was already dispatched to the engine.
    fn apply_settings(&mut self, new: Settings) -> bool {
        let old = self.params.settings();
        if new == old {
            return false;
        }
        if let Ok(mut s) = self.params.settings.write() {
            *s = new.clone();
        }
        if let Err(e) = new.save() {
            nih_plug::nih_log!("could not save the settings: {e}");
        }
        self.shared
            .host_sync
            .store(new.host_sync, Ordering::Relaxed);
        self.shared
            .set_oversampling(new.oversampling, new.offline_oversampling);
        self.shared.set_offline_oscillators(new.offline_oscillators);
        if old.needs_restart(&new) {
            self.shared.send(Control::Restart(Box::new(new)));
            return true;
        }
        if old.gate != new.gate {
            self.shared.send(Control::Gate(new.gate));
        }
        if old.host_sync != new.host_sync {
            self.shared.send(Control::Main(
                engine::MAIN_MIDI_CLOCK,
                if new.host_sync { 2 } else { 0 },
            ));
        }
        false
    }

    /// Opens the dialog for the user's OS files.
    fn choose_os(&self) {
        open_dialog(&self.pick, || {
            Box::pin(
                rfd::AsyncFileDialog::new()
                    .set_title("Choose the OS files")
                    .add_filter("OS files", &["hex", "syx"])
                    .pick_files(),
            )
        });
    }

    /// Polls the open file dialog without blocking; a finished choice is imported into the
    /// data folder (so every instance finds it and the user is asked once) and the engine
    /// restarted on it.
    fn poll_pick(&mut self, cx: &Cx) {
        let mut slot = self.pick.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(future) = slot.as_mut() else {
            return;
        };
        match future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        {
            Poll::Pending => cx
                .ui
                .ctx()
                .request_repaint_after(Duration::from_millis(100)),
            Poll::Ready(picked) => {
                *slot = None;
                drop(slot);
                let Some(handles) = picked else { return };
                let Some(dest) = crate::settings::data_dir() else {
                    self.import_msg = Some("NO DATA FOLDER ON THIS SYSTEM".to_owned());
                    return;
                };
                let paths: Vec<PathBuf> = handles.iter().map(|h| h.path().to_path_buf()).collect();
                let report = crate::os_files::import(&paths, &dest);
                self.import_msg = Some(report.summary(&dest));
                if engine::firmware_in(&dest) {
                    // The data folder is now the place to load from.
                    let mut settings = self.params.settings();
                    settings.firmware_dir = None;
                    self.fw_text.clear();
                    let restarted = self.apply_settings(settings.clone());
                    self.factory = None;
                    if !restarted {
                        self.shared.send(Control::Restart(Box::new(settings)));
                    }
                }
            }
        }
    }

    /// Shown in place of the page while no OS files are found.
    fn firmware_prompt(&mut self, cx: &mut Cx) {
        let x = 160.0;
        cx.text(
            pos2(x, 200.0),
            Align2::LEFT_TOP,
            "OS FILES NEEDED",
            30.0,
            INK,
            true,
            4.0,
        );
        let body = "Bluebox runs the original operating system, which is not included.\n\
            Choose the official update files from your computer: the main firmware (.hex)\n\
            and the DSP OS (.syx). Add the factory programs (.syx) for the program list.\n\n\
            The files are copied into Bluebox's data folder, so this is asked only once.";
        cx.text(
            pos2(x, 270.0),
            Align2::LEFT_TOP,
            body,
            17.0,
            INK2,
            false,
            0.0,
        );
        let busy = self
            .pick
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some();
        if cx.button(
            Rect::from_min_size(pos2(x, 440.0), vec2(300.0, 52.0)),
            "CHOOSE OS FILES…",
            true,
            "os-choose",
        ) && !busy
        {
            self.choose_os();
        }
        let folder = crate::settings::data_dir().map_or_else(String::new, |d| shown(&d));
        cx.text(
            pos2(x, 520.0),
            Align2::LEFT_TOP,
            &format!("DATA FOLDER: {folder}"),
            12.0,
            MUTED,
            true,
            1.0,
        );
        if let Some(msg) = &self.import_msg {
            cx.text(
                pos2(x, 550.0),
                Align2::LEFT_TOP,
                msg,
                13.0,
                ACCENT,
                true,
                1.5,
            );
        }
    }

    /// The name shown for a factory program: the user's own, else the file's.
    fn program_name(&self, f: &Factory) -> Option<String> {
        self.read_settings(|s| s.program_name(&f.params).map(str::to_owned))
            .or_else(|| f.name.clone())
    }

    fn load_factory(&mut self) {
        if self.factory.is_some() {
            return;
        }
        let dir = self.read_settings(engine::firmware_dir);
        let list = dir
            .map(|d| d.join(bluebox_board::files::PROGRAMS_SYX))
            .and_then(|p| std::fs::read(p).ok())
            .map(|bytes| parse_programs(&bytes))
            .unwrap_or_default();
        self.factory = Some(list);
    }

    // ------------------------------------------------------------------ screens

    fn home(&mut self, cx: &mut Cx) {
        self.load_factory();
        let (bank_line, number) = self
            .loaded
            .and_then(|i| self.factory.as_ref()?.get(i))
            .map_or_else(
                || ("EDIT BUFFER".to_owned(), "---".to_owned()),
                |f| (format!("BANK {}", f.bank + 1), format!("{:03}", f.prog + 1)),
            );
        // The program number, centred in its block, with previous / next arrows level with
        // the digits (whose middle sits above the middle of the text row).
        let (cxm, cym) = (250.0, 226.0);
        cx.text(
            pos2(cxm, 112.0),
            Align2::CENTER_TOP,
            &bank_line,
            13.0,
            INK2,
            true,
            3.0,
        );
        // The edit buffer's "---" sits on the dash line, below the digits' middle: raise it
        // so it is level with the arrows as the digits are.
        let raise = if self.loaded.is_some() { 0.0 } else { 22.0 };
        cx.text(
            pos2(cxm, cym - raise),
            Align2::CENTER_CENTER,
            &number,
            150.0,
            INK,
            true,
            -6.0,
        );
        let arrow_y = cym - 14.0;
        let prev = cx.text(
            pos2(64.0, arrow_y),
            Align2::CENTER_CENTER,
            "‹",
            44.0,
            INK2,
            false,
            0.0,
        );
        let next = cx.text(
            pos2(436.0, arrow_y),
            Align2::CENTER_CENTER,
            "›",
            44.0,
            INK2,
            false,
            0.0,
        );
        let count = self.factory.as_ref().map_or(0, Vec::len);
        if count > 0 {
            let step = |d: isize, s: &mut Self| {
                let i = s
                    .loaded
                    .map_or(0, |i| (i as isize + d).rem_euclid(count as isize) as usize);
                s.loaded = Some(i);
                s.selected = i;
            };
            if cx
                .ui
                .interact(prev.expand(8.0), egui::Id::new("home-prev"), Sense::click())
                .clicked()
            {
                step(-1, self);
                self.load_selected(cx);
            }
            if cx
                .ui
                .interact(next.expand(8.0), egui::Id::new("home-next"), Sense::click())
                .clicked()
            {
                step(1, self);
                self.load_selected(cx);
            }
        }

        let x = 500.0;
        let title = match self.loaded.and_then(|i| self.factory.as_ref()?.get(i)) {
            Some(f) => self
                .program_name(f)
                .unwrap_or_else(|| "FACTORY PROGRAM".to_owned()),
            None => "BLUEBOX".to_owned(),
        };
        cx.text(
            pos2(x, 120.0),
            Align2::LEFT_TOP,
            &title,
            52.0,
            INK,
            false,
            -1.0,
        );
        let changed = (0..192)
            .filter(|&n| self.reference[n] != u8::try_from(cx.value(n)).unwrap_or(0))
            .count();
        let sub = if changed == 0 {
            "UNCHANGED".to_owned()
        } else {
            format!("{changed} PARAMETERS CHANGED")
        };
        cx.caption(pos2(x, 186.0), &sub, INK2);
        let (rnd, undo) = Self::random_row(
            cx,
            pos2(x, 236.0),
            &mut self.amt,
            !self.hist.is_empty(),
            "home",
        );
        cx.caption(pos2(x, 272.0), "SCOPE", INK2);
        if let Some(s) = cx.selector(pos2(x + 84.0, 280.0), &SCOPES, self.scope, 13.0, "scope") {
            self.scope = s;
        }
        cx.text(
            pos2(x, 310.0),
            Align2::LEFT_TOP,
            &self.last,
            12.0,
            HIGHLIGHT,
            true,
            1.0,
        );
        if rnd {
            let before = cx.params.program();
            let before_ft = cx.params.filter_type();
            let n = self.randomise(cx, &scope_params(self.scope), self.amt);
            self.hist.push((before, before_ft));
            if self.hist.len() > 20 {
                self.hist.remove(0);
            }
            self.last = format!(
                "{} · {} PARAMETERS · {:.0}%",
                SCOPES[self.scope],
                n,
                self.amt * 100.0
            );
        }
        if undo && let Some((p, ft)) = self.hist.pop() {
            Self::set_program(cx, &p);
            cx.set_filter_type(ft);
            self.last = "UNDONE".into();
        }

        // Signal chain.
        let y = 430.0;
        let p = cx.painter();
        p.line_segment([pos2(92.0, y), pos2(1170.0, y)], st(1.0, white(0.28)));
        let oscs = [(0, "OSC 1"), (4, "OSC 2"), (8, "OSC 3"), (12, "OSC 4")];
        for (i, (base, name)) in oscs.iter().enumerate() {
            let c = pos2(
                92.0 + (i % 2) as f32 * 250.0,
                y - 50.0 + (i / 2) as f32 * 100.0,
            );
            let level = cx.value(base + 3);
            node(cx, c, level > 0);
            cx.text(
                pos2(c.x + 44.0, c.y - 9.0),
                Align2::LEFT_CENTER,
                name,
                15.0,
                INK,
                true,
                3.0,
            );
            let sub = format!("{} · {}", format_param(base + 2, cx.value(base + 2)), level);
            cx.text(
                pos2(c.x + 44.0, c.y + 12.0),
                Align2::LEFT_CENTER,
                &sub,
                11.0,
                INK2,
                true,
                1.0,
            );
        }
        let chain = [
            (
                "FILTER",
                format!("{} · {}", format_param(80, cx.value(80)), cx.value(16)),
                true,
            ),
            ("VCA", format!("ENV {}", cx.value(25)), true),
            (
                "DELAY",
                format!("{} / {} / {}", cx.value(36), cx.value(100), cx.value(102)),
                cx.value(36) + cx.value(100) + cx.value(102) > 0,
            ),
            ("DIST", format_param(103, cx.value(103)), cx.value(103) > 0),
            ("OUT", format_param(30, cx.value(30)), true),
        ];
        for (i, (name, sub, on)) in chain.iter().enumerate() {
            let c = pos2(640.0 + i as f32 * 130.0, y);
            node(cx, c, *on);
            cx.text(
                pos2(c.x, c.y + 46.0),
                Align2::CENTER_CENTER,
                name,
                15.0,
                INK,
                true,
                3.0,
            );
            cx.text(
                pos2(c.x, c.y + 68.0),
                Align2::CENTER_CENTER,
                sub,
                11.0,
                INK2,
                true,
                1.0,
            );
        }

        cx.hline(604.0);
        let knobs = [
            (16, "CUTOFF"),
            (17, "ENV AMT"),
            (22, "RESO"),
            (26, "ATTACK"),
            (27, "DECAY"),
            (29, "RELEASE"),
            (36, "DELAY"),
            (31, "VOLUME"),
        ];
        let step = (W - 96.0) / 8.0;
        for (i, _) in knobs.iter().enumerate() {
            cx.text(
                pos2(48.0 + step * (i as f32 + 0.5), 640.0),
                Align2::CENTER_CENTER,
                &format!("E{}", i + 1),
                13.0,
                INK2,
                true,
                2.0,
            );
        }
        self.knob_row(cx, 48.0, W - 48.0, 662.0, 56.0, &knobs);
    }

    /// Saves the user's name for a program (empty: back to the file's name) and leaves
    /// rename mode. Names are global settings: no restart.
    fn save_name(&mut self, params: &[u8; 192], name: &str) {
        let mut s = self.params.settings();
        s.rename_program(params, name);
        self.apply_settings(s);
        self.renaming = None;
    }

    fn init_patch(&mut self, cx: &Cx) {
        let before = cx.params.program();
        let before_ft = cx.params.filter_type();
        let init = table::init_program();
        if before != init || before_ft != FilterType::Cem3396 {
            self.hist.push((before, before_ft));
            if self.hist.len() > 20 {
                self.hist.remove(0);
            }
        }
        Self::set_program(cx, &init);
        cx.set_filter_type(FilterType::Cem3396);
        self.reference = init;
        self.loaded = None;
        self.seq_hist.clear();
        self.last = "INITIALISED".into();
    }

    fn load_selected(&mut self, cx: &Cx) {
        let Some(p) = self
            .factory
            .as_ref()
            .and_then(|f| f.get(self.selected))
            .map(|f| f.params)
        else {
            return;
        };
        Self::set_program(cx, &p);
        self.reference = p;
        self.loaded = Some(self.selected);
        self.hist.clear();
        self.seq_hist.clear();
    }

    fn programs(&mut self, cx: &mut Cx) {
        self.load_factory();
        cx.caption(pos2(48.0, 90.0), "BANK", INK2);
        if let Some(b) = cx.selector(
            pos2(120.0, 98.0),
            &["1", "2", "3", "4"],
            self.bank,
            15.0,
            "bank",
        ) {
            self.bank = b;
            self.list_page = 0;
        }
        let list: Vec<usize> = self
            .factory
            .as_ref()
            .map(|f| {
                f.iter()
                    .enumerate()
                    .filter(|(_, p)| usize::from(p.bank) == self.bank)
                    .map(|(i, _)| i)
                    .collect()
            })
            .unwrap_or_default();
        if list.is_empty() {
            cx.text(
                pos2(48.0, 200.0),
                Align2::LEFT_TOP,
                &format!(
                    "No factory programs found. Put {} in the OS folder (see Setup).",
                    bluebox_board::files::PROGRAMS_SYX
                ),
                16.0,
                INK2,
                false,
                0.0,
            );
        }
        let pages = list.len().div_ceil(28).max(1);
        self.list_page = self.list_page.min(pages - 1);
        let label = format!("PAGE {} OF {}", self.list_page + 1, pages);
        let r = cx.text(
            pos2(808.0, 150.0),
            Align2::RIGHT_CENTER,
            &label,
            12.0,
            INK2,
            true,
            2.0,
        );
        let prev = cx.text(
            pos2(r.min.x - 16.0, 150.0),
            Align2::RIGHT_CENTER,
            "‹",
            22.0,
            INK2,
            false,
            0.0,
        );
        let next = cx.text(
            pos2(812.0 + 10.0, 150.0),
            Align2::LEFT_CENTER,
            "›",
            22.0,
            INK2,
            false,
            0.0,
        );
        if cx
            .ui
            .interact(prev.expand(8.0), egui::Id::new("pg-prev"), Sense::click())
            .clicked()
        {
            self.list_page = self.list_page.saturating_sub(1);
        }
        if cx
            .ui
            .interact(next.expand(8.0), egui::Id::new("pg-next"), Sense::click())
            .clicked()
        {
            self.list_page = (self.list_page + 1).min(pages - 1);
        }
        for (slot, &i) in list.iter().skip(self.list_page * 28).take(28).enumerate() {
            let col = slot / 14;
            let row = slot % 14;
            let rect = Rect::from_min_size(
                pos2(48.0 + col as f32 * 396.0, 184.0 + row as f32 * 46.0),
                vec2(364.0, 46.0),
            );
            let resp = cx
                .ui
                .interact(rect, egui::Id::new(("prog", i)), Sense::click());
            let sel = i == self.selected;
            if sel {
                cx.painter().rect_filled(rect, 0.0, ink(0.10));
            } else if resp.hovered() {
                cx.painter().rect_filled(rect, 0.0, ink(0.05));
            }
            cx.painter()
                .line_segment([rect.left_top(), rect.right_top()], st(1.0, white(0.14)));
            let f = &self.factory.as_ref().expect("loaded")[i];
            cx.text(
                pos2(rect.min.x + 10.0, rect.center().y),
                Align2::LEFT_CENTER,
                &format!("{:03}", f.prog + 1),
                15.0,
                if sel { ACCENT } else { INK2 },
                true,
                0.0,
            );
            let desc = describe(&f.params);
            let x = rect.min.x + 66.0;
            if let Some(name) = self.program_name(f) {
                cx.text(
                    pos2(x, rect.center().y - 1.0),
                    Align2::LEFT_BOTTOM,
                    &name,
                    15.0,
                    INK,
                    false,
                    0.0,
                );
                cx.text(
                    pos2(x, rect.center().y + 3.0),
                    Align2::LEFT_TOP,
                    &desc,
                    10.0,
                    INK2,
                    true,
                    1.0,
                );
            } else {
                cx.text(
                    pos2(x, rect.center().y),
                    Align2::LEFT_CENTER,
                    &desc,
                    14.0,
                    INK,
                    false,
                    0.0,
                );
            }
            if resp.clicked() {
                if self.selected != i {
                    self.renaming = None;
                }
                self.selected = i;
            }
            if resp.double_clicked() {
                self.selected = i;
                self.load_selected(cx);
            }
        }
        cx.painter().line_segment(
            [pos2(840.0, 76.0), pos2(840.0, H - 100.0)],
            st(1.0, white(0.18)),
        );
        let x = 880.0;
        let chosen = self
            .factory
            .as_ref()
            .and_then(|l| l.get(self.selected))
            .map(|f| (f.bank, f.prog, f.params, self.program_name(f)));
        if let Some((bank, prog, params, name)) = &chosen {
            cx.caption(pos2(x, 96.0), &format!("BANK {} · PROGRAM", bank + 1), INK2);
            cx.text(
                pos2(x - 6.0, 120.0),
                Align2::LEFT_TOP,
                &format!("{:03}", prog + 1),
                128.0,
                INK,
                true,
                -4.0,
            );
            let desc = describe(params);
            if let Some(buf) = self.renaming.as_mut() {
                let field = Rect::from_min_size(pos2(x, 252.0), vec2(352.0, 34.0));
                let edit = egui::TextEdit::singleline(buf)
                    .char_limit(crate::settings::NAME_LEN)
                    .font(FontId::proportional(22.0))
                    .text_color(INK)
                    .hint_text(desc.as_str())
                    .frame(true);
                let resp = cx.ui.put(field, edit);
                if !resp.has_focus() && !resp.lost_focus() {
                    resp.request_focus();
                }
                let enter = resp.lost_focus() && cx.ui.input(|i| i.key_pressed(egui::Key::Enter));
                let escape = cx.ui.input(|i| i.key_pressed(egui::Key::Escape));
                if enter {
                    let typed = buf.clone();
                    self.save_name(params, &typed);
                } else if escape {
                    self.renaming = None;
                }
            } else {
                cx.text(
                    pos2(x, 256.0),
                    Align2::LEFT_TOP,
                    name.as_deref().unwrap_or(&desc),
                    22.0,
                    INK,
                    false,
                    0.0,
                );
            }
            if name.is_some() {
                cx.caption(pos2(x, 294.0), &desc, INK2);
            }
        }
        let b = |i: f32, j: f32| {
            Rect::from_min_size(pos2(x + j * 182.0, 330.0 + i * 54.0), vec2(170.0, 42.0))
        };
        if cx.button(b(0.0, 0.0), "LOAD", true, "p-load") {
            self.load_selected(cx);
        }
        if cx.button(b(0.0, 1.0), "INIT", false, "p-init") {
            self.init_patch(cx);
        }
        if cx.button(b(1.0, 0.0), "REVERT", false, "p-revert") {
            let r = self.reference;
            Self::set_program(cx, &r);
        }
        if cx.button(b(1.0, 1.0), "EXPORT .SYX", false, "p-export") {
            self.last = export_syx(&cx.params.program());
        }
        if let Some((_, _, params, name)) = &chosen {
            let editing = self.renaming.is_some();
            if cx.button(
                b(2.0, 0.0),
                if editing { "SAVE NAME" } else { "RENAME" },
                editing,
                "p-rename",
            ) {
                match self.renaming.take() {
                    Some(buf) => self.save_name(params, &buf),
                    None => self.renaming = Some(name.clone().unwrap_or_default()),
                }
            }
            let own = self.read_settings(|s| s.program_name(params).is_some());
            if editing {
                if cx.button(b(2.0, 1.0), "CANCEL", false, "p-rename-cancel") {
                    self.renaming = None;
                }
            } else if own && cx.button(b(2.0, 1.0), "CLEAR NAME", false, "p-rename-clear") {
                self.save_name(params, "");
            }
        }
        cx.text(
            pos2(x, 514.0),
            Align2::LEFT_TOP,
            "Programs are read from your own SysEx file.\nEdits live in the plugin state; EXPORT\nwrites the edit buffer to the data folder.\nNames you give are kept on this machine.",
            14.0,
            INK2,
            false,
            0.0,
        );
        cx.text(
            pos2(x, 610.0),
            Align2::LEFT_TOP,
            &self.last,
            12.0,
            HIGHLIGHT,
            true,
            0.0,
        );
    }

    fn osc(&mut self, cx: &mut Cx) {
        cx.caption(pos2(48.0, 90.0), "SOURCE", INK2);
        if let Some(o) = cx.selector(
            pos2(150.0, 98.0),
            &["1", "2", "3", "4"],
            self.osc,
            15.0,
            "osc",
        ) {
            self.osc = o;
        }
        let analog = self.osc < 2;
        cx.text(
            pos2(330.0, 98.0),
            Align2::LEFT_CENTER,
            "ANALOG",
            13.0,
            if analog { ACCENT } else { MUTED },
            true,
            3.0,
        );
        cx.text(
            pos2(440.0, 98.0),
            Align2::LEFT_CENTER,
            "DIGITAL",
            13.0,
            if analog { MUTED } else { ACCENT },
            true,
            3.0,
        );
        let base = self.osc * 4;
        if cx.capsule(
            Rect::from_min_size(pos2(940.0, 83.0), vec2(140.0, 30.0)),
            "SYNC 2→1",
            cx.value(65) != 0,
            "sync",
        ) {
            cx.set(65, 1 - cx.value(65));
        }
        let math_osc = self.read_settings(|s| s.math_osc);
        if cx.capsule(
            Rect::from_min_size(pos2(1092.0, 83.0), vec2(140.0, 30.0)),
            "MATH OSC*",
            math_osc,
            "mathosc",
        ) {
            let mut settings = self.params.settings();
            settings.math_osc = !math_osc;
            self.apply_settings(settings);
        }
        let shape = cx.value(base + 2);
        let name = format_param(base + 2, shape);
        cx.text(
            pos2(48.0, 140.0),
            Align2::LEFT_TOP,
            &name,
            52.0,
            INK,
            false,
            -1.0,
        );
        let math_shape = (!analog && math_osc)
            .then(|| bluebox_mathosc::Shape::from_index(u8::try_from(shape).unwrap_or(0)));
        let sub = if analog {
            format!(
                "OSC {} · ANALOG CORE · FREQ {}",
                self.osc + 1,
                cx.value(base)
            )
        } else if let Some(ms) = math_shape {
            let family = match ms.family {
                bluebox_mathosc::Family::Classic => "CLASSIC",
                bluebox_mathosc::Family::Harmonic => "HARMONIC",
                bluebox_mathosc::Family::Sync => "SYNC",
                bluebox_mathosc::Family::Fold => "FOLD",
            };
            format!(
                "OSC {} · MATH OSC · {family} · FREQ {}",
                self.osc + 1,
                cx.value(base)
            )
        } else {
            format!(
                "OSC {} · DIGITAL WAVESHAPE · FREQ {}",
                self.osc + 1,
                cx.value(base)
            )
        };
        cx.caption(pos2(48.0, 204.0), &sub, INK2);
        // Waveform (analog shapes and math-osc digital shapes; stock flash has no tables).
        let rect = Rect::from_min_size(pos2(48.0, 250.0), vec2(1184.0, 150.0));
        for gx in (0..=32).map(|i| rect.min.x + i as f32 * 37.0) {
            for gy in [8.0, 41.0, 109.0, 142.0] {
                cx.painter()
                    .circle_filled(pos2(gx, rect.min.y + gy), 1.2, white(0.28));
            }
        }
        if analog {
            let f: Box<dyn Fn(f32) -> f32> = match shape {
                0 => Box::new(|t| 1.0 - 2.0 * t),
                1 => Box::new(|t| 1.0 - 4.0 * (t - 0.5).abs()),
                2 => Box::new(|t| 0.5 * (1.0 - 2.0 * t) + 0.5 * (1.0 - 4.0 * (t - 0.5).abs())),
                w => {
                    let duty = (w - 3) as f32 / 100.0;
                    Box::new(move |t| if t < duty.max(0.01) { 1.0 } else { -1.0 })
                }
            };
            let pts: Vec<Pos2> = (0..=592)
                .map(|i| {
                    let t = (i % 148) as f32 / 148.0;
                    pos2(rect.min.x + i as f32 * 2.0, rect.center().y - 58.0 * f(t))
                })
                .collect();
            cx.painter().add(Shape::line(pts, st(2.0, INK)));
        } else if let Some(ms) = math_shape {
            let pts: Vec<Pos2> = (0..=592)
                .map(|i| {
                    let t = f64::from(i % 148) / 148.0;
                    let v = bluebox_mathosc::value(ms, t) as f32;
                    pos2(rect.min.x + i as f32 * 2.0, rect.center().y - 58.0 * v)
                })
                .collect();
            cx.painter().add(Shape::line(pts, st(2.0, INK)));
        } else {
            cx.text(
                rect.center(),
                Align2::CENTER_CENTER,
                &format!("WAVESHAPE {}", shape + 1),
                18.0,
                INK2,
                true,
                4.0,
            );
        }
        let glide = [64, 68, 72, 76][self.osc];
        let mut items: Vec<(usize, &str)> = vec![
            (base, "FREQ"),
            (base + 1, "FINE"),
            (base + 2, "SHAPE"),
            (base + 3, "LEVEL"),
            (glide, "GLIDE"),
        ];
        if self.osc == 2 {
            items.extend([(73, "FM 4>3"), (75, "RING 4>3"), (74, "SHAPE MOD")]);
        } else if self.osc == 3 {
            items.extend([(77, "FM 3>4"), (79, "RING 3>4"), (78, "SHAPE MOD")]);
        }
        let x1 = 48.0 + 148.0 * 8.0;
        self.knob_row(cx, 48.0, x1, 430.0, 43.0, &items[..]);
        cx.hline(584.0);
        cx.caption(pos2(48.0, 604.0), "MIX + PITCH", INK);
        let mix = [
            (60, "NOISE"),
            (61, "EXT IN"),
            (62, "EXT MODE"),
            (63, "IN HACK"),
            (69, "SLOP"),
            (70, "BEND"),
            (71, "KEY MODE"),
        ];
        self.knob_row(cx, 48.0, W - 48.0, 648.0, 31.0, &mix);
        let summary: Vec<String> = (0..4)
            .map(|o| {
                format!(
                    "OSC {} · {} · {}",
                    o + 1,
                    format_param(o * 4 + 2, cx.value(o * 4 + 2)),
                    cx.value(o * 4 + 3)
                )
            })
            .collect();
        cx.text(
            pos2(48.0, 800.0),
            Align2::LEFT_TOP,
            &summary.join("     "),
            12.0,
            INK2,
            true,
            2.0,
        );
    }

    fn filter(&mut self, cx: &mut Cx) {
        let four = cx.value(80) != 0;
        let ft = cx.params.filter_type();
        let sw = ft.switch_labels();
        if let Some(i) = cx.selector(pos2(48.0, 100.0), &sw, usize::from(four), 14.0, "poles") {
            cx.set(80, i as i32);
        }
        cx.text(
            pos2(280.0, 100.0),
            Align2::LEFT_CENTER,
            "MODEL*",
            12.0,
            INK2,
            true,
            2.0,
        );
        cx.filter_type_picker(pos2(356.0, 100.0), 14.0);
        let cut = cx.value(16);
        let reso = cx.value(22);
        cx.text(
            pos2(48.0, 140.0),
            Align2::LEFT_TOP,
            ft.hero_title(four),
            52.0,
            INK,
            false,
            -1.0,
        );
        let sub = format!(
            "{} · CUTOFF {} · RESO {}",
            ft.hero_subtitle(four),
            cut,
            reso
        );
        cx.caption(pos2(48.0, 204.0), &sub, INK2);
        let rect = Rect::from_min_size(pos2(48.0, 250.0), vec2(1184.0, 150.0));
        for gx in (0..=32).map(|i| rect.min.x + i as f32 * 37.0) {
            for gy in [8.0, 75.0, 142.0] {
                cx.painter()
                    .circle_filled(pos2(gx, rect.min.y + gy), 1.2, white(0.28));
            }
        }
        let curve_key = FilterCurveKey::new(ft, four, cut, reso, rect);
        if self
            .filter_curve_cache
            .as_ref()
            .is_none_or(|(k, _)| *k != curve_key)
        {
            let mut pts = self
                .filter_curve_cache
                .take()
                .map_or_else(|| Vec::with_capacity(297), |(_, v)| v);
            pts.clear();
            let fc = 20.0 * 1000f32.powf(cut as f32 / 164.0);
            pts.extend((0..=296).map(|i| {
                let f = 20.0 * 1000f32.powf(i as f32 / 296.0);
                let db = filter_response_db(ft, four, f, fc, reso as f32);
                pos2(
                    rect.min.x + i as f32 * 4.0,
                    (rect.min.y + 48.0 - db * 1.6).clamp(rect.min.y + 4.0, rect.max.y - 4.0),
                )
            }));
            self.filter_curve_cache = Some((curve_key, pts));
        }
        let pts = self
            .filter_curve_cache
            .as_ref()
            .map_or_else(Vec::new, |(_, pts)| pts.clone());
        let cx_x = rect.min.x + rect.width() * cut as f32 / 164.0;
        cx.painter().add(Shape::dashed_line(
            &[pos2(cx_x, rect.min.y), pos2(cx_x, rect.max.y)],
            st(1.0, ACCENT.linear_multiply(0.6)),
            3.0,
            5.0,
        ));
        cx.painter().add(Shape::line(pts, st(2.0, INK)));
        let labels = ["20 HZ", "200", "2K", "20K"];
        for (i, l) in labels.iter().enumerate() {
            let x = rect.min.x + rect.width() * i as f32 / 3.0;
            let align = if i == 0 {
                Align2::LEFT_TOP
            } else if i == 3 {
                Align2::RIGHT_TOP
            } else {
                Align2::CENTER_TOP
            };
            cx.text(pos2(x, 404.0), align, l, 11.0, INK2, true, 2.0);
        }
        let knobs = [
            (16, "CUTOFF"),
            (22, "RESO"),
            (17, "ENV AMT"),
            (81, "VELO"),
            (23, "KEY AMT"),
            (82, "AUDIO MOD"),
            (83, "L/R SPLIT"),
            (84, "HIGHPASS"),
        ];
        self.knob_row(cx, 48.0, W - 48.0, 440.0, 43.0, &knobs);
        cx.hline(600.0);
        cx.caption(pos2(48.0, 620.0), "FILTER ENVELOPE", INK);
        Self::envelope(
            cx,
            Rect::from_min_size(pos2(48.0, 660.0), vec2(700.0, 150.0)),
            None,
            cx.value(18),
            cx.value(19),
            cx.value(20),
            cx.value(21),
        );
        self.knob_row(
            cx,
            790.0,
            W - 48.0,
            640.0,
            31.0,
            &[(18, "ATTACK"), (19, "DECAY")],
        );
        self.knob_row(
            cx,
            790.0,
            W - 48.0,
            740.0,
            31.0,
            &[(20, "SUSTAIN"), (21, "RELEASE")],
        );
    }

    fn amp(&mut self, cx: &mut Cx) {
        cx.caption(pos2(48.0, 80.0), "AMP ENVELOPE", INK);
        Self::envelope(
            cx,
            Rect::from_min_size(pos2(48.0, 116.0), vec2(680.0, 160.0)),
            None,
            cx.value(26),
            cx.value(27),
            cx.value(28),
            cx.value(29),
        );
        self.knob_row(
            cx,
            48.0,
            728.0,
            300.0,
            31.0,
            &[
                (26, "ATTACK"),
                (27, "DECAY"),
                (28, "SUSTAIN"),
                (29, "RELEASE"),
            ],
        );
        self.knob_row(
            cx,
            790.0,
            W - 48.0,
            90.0,
            38.0,
            &[(24, "VCA LEVEL"), (25, "ENV AMT"), (89, "VELO")],
        );
        self.knob_row(
            cx,
            790.0,
            W - 48.0,
            222.0,
            38.0,
            &[(31, "VOLUME"), (30, "PAN"), (88, "CURVE")],
        );
        cx.caption(pos2(790.0, 380.0), "VCA GATE* · GLOBAL", INK2);
        let cur = self.read_settings(|s| s.gate as usize);
        if let Some(i) = cx.selector(
            pos2(790.0, 420.0),
            &["OFF", "ZERO-CROSS", "X-GATE"],
            cur,
            13.0,
            "gate",
        ) {
            let mut settings = self.params.settings();
            settings.gate = [GateMode::Off, GateMode::ZeroCross, GateMode::XGate][i];
            self.apply_settings(settings);
        }
        cx.hline(452.0);
        cx.caption(pos2(48.0, 474.0), "ENVELOPE 3", INK);
        cx.caption(pos2(220.0, 474.0), "DEST", INK2);
        cx.picker(pos2(290.0, 482.0), 49, 16.0);
        Self::envelope(
            cx,
            Rect::from_min_size(pos2(48.0, 528.0), vec2(680.0, 150.0)),
            Some(cx.value(112)),
            cx.value(50),
            cx.value(51),
            cx.value(52),
            cx.value(53),
        );
        self.knob_row(
            cx,
            48.0,
            728.0,
            700.0,
            31.0,
            &[
                (112, "DELAY"),
                (50, "ATTACK"),
                (51, "DECAY"),
                (52, "SUSTAIN"),
                (53, "RELEASE"),
            ],
        );
        self.knob_row(
            cx,
            790.0,
            W - 48.0,
            540.0,
            43.0,
            &[(48, "AMOUNT"), (113, "VELO")],
        );
    }

    fn modulation(&mut self, cx: &mut Cx) {
        cx.caption(pos2(48.0, 90.0), "LFO", INK2);
        if let Some(l) = cx.selector(
            pos2(110.0, 98.0),
            &["1", "2", "3", "4"],
            self.lfo,
            15.0,
            "lfo",
        ) {
            self.lfo = l;
        }
        let base = [40, 44, 104, 108][self.lfo];
        let shape = cx.value(base + 1).clamp(0, 4) as usize;
        cx.text(
            pos2(48.0, 140.0),
            Align2::LEFT_TOP,
            table::LFO_SHAPE_NAMES[shape],
            52.0,
            INK,
            false,
            -1.0,
        );
        let sub = format!(
            "LFO {} → {} · FREQ {}",
            self.lfo + 1,
            format_param(base + 3, cx.value(base + 3)),
            format_param(base, cx.value(base))
        );
        cx.caption(pos2(48.0, 204.0), &sub, INK2);
        if let Some(s) = cx.selector(
            pos2(760.0, 186.0),
            &table::LFO_SHAPES,
            shape,
            14.0,
            "lfoshape",
        ) {
            cx.set(base + 1, s as i32);
        }
        let rect = Rect::from_min_size(pos2(48.0, 250.0), vec2(1184.0, 110.0));
        cx.painter().line_segment(
            [
                pos2(rect.min.x, rect.center().y),
                pos2(rect.max.x, rect.center().y),
            ],
            st(1.0, white(0.16)),
        );
        let rnd = [
            0.4, -0.8, 0.9, -0.1, 0.6, -0.5, 0.2, -0.9, 0.7, 0.0, -0.3, 0.8,
        ];
        let pts: Vec<Pos2> = (0..=592)
            .map(|i| {
                let t = (i % 148) as f32 / 148.0;
                let v = match shape {
                    0 => 1.0 - 4.0 * (t - 0.5).abs(),
                    1 => 2.0 * t - 1.0,
                    2 => 1.0 - 2.0 * t,
                    3 => {
                        if t < 0.5 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => rnd[(i / 50) % 12],
                };
                pos2(rect.min.x + i as f32 * 2.0, rect.center().y - 46.0 * v)
            })
            .collect();
        cx.painter().add(Shape::line(pts, st(2.0, INK)));
        self.knob_row(
            cx,
            48.0,
            348.0,
            384.0,
            31.0,
            &[(base, "FREQ"), (base + 2, "AMOUNT")],
        );
        cx.caption(pos2(420.0, 392.0), "DESTINATION", INK2);
        cx.picker(pos2(420.0, 440.0), base + 3, 24.0);
        cx.hline(520.0);
        cx.caption(pos2(48.0, 540.0), "MOD SLOTS", INK);
        for (i, b) in [85usize, 90, 93, 96].iter().enumerate() {
            let y = 590.0 + i as f32 * 44.0;
            mod_row(cx, 48.0, y, &format!("{}", i + 1), Some(*b), b + 1, b + 2);
        }
        cx.caption(pos2(672.0, 540.0), "CONTROLLERS", INK);
        let ctrls = [
            ("PK", 114),
            ("EF", 116),
            ("VE", 118),
            ("MW", 120),
            ("PR", 122),
            ("BR", 124),
            ("FT", 126),
        ];
        for (i, (label, b)) in ctrls.iter().enumerate() {
            let y = 590.0 + i as f32 * 40.0;
            mod_row(cx, 672.0, y, label, None, *b, b + 1);
        }
    }

    fn seq(&mut self, cx: &mut Cx) {
        cx.caption(pos2(48.0, 90.0), "TRACK", INK2);
        if let Some(t) = cx.selector(
            pos2(130.0, 98.0),
            &["1", "2", "3", "4"],
            self.track,
            15.0,
            "track",
        ) {
            self.track = t;
        }
        cx.caption(pos2(330.0, 90.0), "DEST", INK2);
        cx.picker(pos2(400.0, 98.0), 56 + self.track, 15.0);
        cx.caption(pos2(740.0, 90.0), "SEQ", INK2);
        let seq_mode = self.params.seq_mode() as usize;
        if let Some(i) = cx.selector(
            pos2(792.0, 98.0),
            &["NOTE", "OFF", "ON"],
            seq_mode,
            13.0,
            "seq-run-mode",
        ) {
            self.params
                .set_seq_mode([SeqMode::Note, SeqMode::Disabled, SeqMode::Enabled][i]);
        }
        let running = self.shared.seq_running.load(Ordering::Relaxed);
        if cx.button(
            Rect::from_min_size(pos2(1052.0, 80.0), vec2(180.0, 36.0)),
            if running { "■ STOP" } else { "▶ START" },
            true,
            "seq-start",
        ) {
            self.shared.send(Control::StartStop);
        }
        cx.text(
            pos2(48.0, 140.0),
            Align2::LEFT_TOP,
            "Drag a step to set it. Double-click: type a value · Right-click: rest (track 1) · Alt-click: reset.",
            13.0,
            INK2,
            false,
            0.0,
        );
        // Steps.
        let top = 200.0;
        let height = 300.0;
        let w = (W - 96.0) / 16.0;
        for s in 0..16 {
            let n = 128 + self.track * 16 + s;
            let v = cx.value(n);
            let rect =
                Rect::from_min_size(pos2(48.0 + s as f32 * w + 4.0, top), vec2(w - 8.0, height));
            let resp = cx
                .ui
                .interact(rect, egui::Id::new(("step", n)), Sense::click_and_drag());
            let p = cx.painter();
            p.rect_stroke(
                rect,
                CornerRadius::same(2),
                st(
                    1.0,
                    if resp.hovered() {
                        white(0.4)
                    } else {
                        white(0.16)
                    },
                ),
                StrokeKind::Inside,
            );
            match u8::try_from(v).unwrap_or(0) {
                table::STEP_RESET => {
                    cx.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        "RST",
                        13.0,
                        HIGHLIGHT,
                        true,
                        2.0,
                    );
                }
                table::STEP_REST => {
                    cx.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        "OFF",
                        13.0,
                        MUTED,
                        true,
                        2.0,
                    );
                }
                v => {
                    let hgt = height * f32::from(v) / 100.0;
                    let bar = Rect::from_min_max(
                        pos2(rect.min.x + 6.0, rect.max.y - hgt),
                        pos2(rect.max.x - 6.0, rect.max.y - 2.0),
                    );
                    let changed = self.reference[n] != v;
                    p.rect_filled(
                        bar,
                        CornerRadius::same(1),
                        if changed { ACCENT } else { white(0.7) },
                    );
                    cx.text(
                        pos2(rect.center().x, rect.min.y - 14.0),
                        Align2::CENTER_CENTER,
                        &v.to_string(),
                        13.0,
                        INK,
                        true,
                        0.0,
                    );
                }
            }
            cx.text(
                pos2(rect.center().x, rect.max.y + 16.0),
                Align2::CENTER_CENTER,
                &format!("{}", s + 1),
                12.0,
                INK2,
                true,
                0.0,
            );
            let before = cx.before_press(&resp, v);
            if let Some(b) = before {
                cx.set(n, b);
            } else if let Some(ptr) = resp.interact_pointer_pos()
                && (resp.dragged() || resp.clicked())
                && !cx.ui.input(|i| i.modifiers.alt)
            {
                let nv = ((rect.max.y - ptr.y) / height * 100.0)
                    .round()
                    .clamp(0.0, 100.0) as i32;
                cx.set(n, nv);
            }
            if resp.clicked() && cx.ui.input(|i| i.modifiers.alt) {
                cx.set(n, i32::from(table::STEP_RESET));
            }
            if resp.secondary_clicked() {
                let rest = i32::from(table::STEP_REST);
                cx.set(n, if v == rest { 50 } else { rest });
            }
            let at =
                Rect::from_center_size(pos2(rect.center().x, rect.min.y - 14.0), vec2(w, 28.0));
            cx.param_entry(n, before.is_some(), at);
        }
        // Random.
        let y = 600.0;
        cx.caption(pos2(48.0, y - 8.0), "RANDOM", INK);
        if let Some(i) = cx.selector(
            pos2(160.0, y),
            &["THIS TRACK", "ALL 4"],
            usize::from(self.seq_all),
            13.0,
            "seq-scope",
        ) {
            self.seq_all = i == 1;
        }
        if let Some(i) = cx.selector(
            pos2(420.0, y),
            &["VALUES", "RHYTHM", "BOTH"],
            self.seq_mode,
            13.0,
            "seq-mode",
        ) {
            self.seq_mode = i;
        }
        let (rnd, undo) = Self::random_row(
            cx,
            pos2(48.0, y + 56.0),
            &mut self.seq_amt,
            !self.seq_hist.is_empty(),
            "seq",
        );
        if rnd {
            self.seq_hist.push(cx.params.program());
            if self.seq_hist.len() > 20 {
                self.seq_hist.remove(0);
            }
            let tracks: Vec<usize> = if self.seq_all {
                (0..4).collect()
            } else {
                vec![self.track]
            };
            for t in tracks {
                for s in 0..16 {
                    let n = 128 + t * 16 + s;
                    let v = cx.value(n);
                    let mut nv = v;
                    if self.seq_mode != 1 && v <= 100 {
                        let target = self.rng.range(0, 100) as f32;
                        nv = (v as f32 + self.seq_amt * (target - v as f32)).round() as i32;
                    }
                    if self.seq_mode != 0 && t == 0 && self.rng.unit() < self.seq_amt * 0.5 {
                        let rest = i32::from(table::STEP_REST);
                        nv = if v == rest {
                            self.rng.range(0, 100)
                        } else {
                            rest
                        };
                    }
                    if nv != v {
                        cx.set(n, nv);
                    }
                }
            }
        }
        if undo && let Some(p) = self.seq_hist.pop() {
            Self::set_program(cx, &p);
        }
        cx.hline(700.0);
        self.knob_row(
            cx,
            48.0,
            W - 48.0,
            720.0,
            31.0,
            &[
                (67, "CLOCK DIV"),
                (54, "TRIGGER"),
                (55, "TRANSPOSE"),
                (66, "TEMPO"),
            ],
        );
    }

    fn fx(&mut self, cx: &mut Cx) {
        let chain = [
            ("FEEDBK", format!("{}", cx.value(33)), cx.value(33) > 0),
            (
                "DELAY",
                "3 TAPS".to_owned(),
                cx.value(36) + cx.value(100) + cx.value(102) > 0,
            ),
            ("DIST", format_param(103, cx.value(103)), cx.value(103) > 0),
            ("HACK", cx.value(39).to_string(), cx.value(39) > 0),
            ("OUT", format_param(30, cx.value(30)), true),
        ];
        let y = 120.0;
        cx.painter()
            .line_segment([pos2(160.0, y), pos2(1120.0, y)], st(1.0, white(0.28)));
        for (i, (name, sub, on)) in chain.iter().enumerate() {
            let c = pos2(160.0 + i as f32 * 240.0, y);
            node(cx, c, *on);
            cx.text(
                pos2(c.x, c.y + 44.0),
                Align2::CENTER_CENTER,
                name,
                14.0,
                INK,
                true,
                3.0,
            );
            cx.text(
                pos2(c.x, c.y + 64.0),
                Align2::CENTER_CENTER,
                sub,
                11.0,
                INK2,
                true,
                1.0,
            );
        }
        cx.hline(224.0);
        cx.caption(pos2(48.0, 244.0), "DELAY", INK);
        // Taps.
        let rect = Rect::from_min_size(pos2(48.0, 296.0), vec2(700.0, 130.0));
        let p = cx.painter();
        p.line_segment(
            [
                pos2(rect.min.x, rect.max.y - 6.0),
                pos2(rect.max.x, rect.max.y - 6.0),
            ],
            st(1.0, white(0.28)),
        );
        p.line_segment(
            [
                pos2(rect.min.x + 4.0, rect.max.y - 6.0),
                pos2(rect.min.x + 4.0, rect.min.y + 8.0),
            ],
            st(3.0, INK),
        );
        for (t, l) in [(35, 36), (99, 100), (101, 102)] {
            let x = rect.min.x + 4.0 + cx.value(t) as f32 / 166.0 * 690.0;
            let h = cx.value(l) as f32 * 1.1;
            p.line_segment(
                [pos2(x, rect.max.y - 6.0), pos2(x, rect.max.y - 6.0 - h)],
                st(3.0, ACCENT),
            );
        }
        let delay = [
            (35, "TIME 1"),
            (36, "TAP 1"),
            (99, "TIME 2"),
            (100, "TAP 2"),
            (101, "TIME 3"),
            (102, "TAP 3"),
            (37, "FB DELAY"),
            (38, "FB FILTER"),
        ];
        self.knob_row(cx, 48.0, 748.0, 448.0, 26.0, &delay);
        cx.painter().line_segment(
            [pos2(790.0, 244.0), pos2(790.0, 544.0)],
            st(1.0, white(0.18)),
        );
        cx.caption(pos2(830.0, 244.0), "FEEDBACK", INK);
        if cx.capsule(
            Rect::from_min_size(pos2(1100.0, 238.0), vec2(132.0, 30.0)),
            "GRUNGE",
            cx.value(34) != 0,
            "grunge",
        ) {
            cx.set(34, 1 - cx.value(34));
        }
        self.knob_row(
            cx,
            830.0,
            W - 48.0,
            316.0,
            43.0,
            &[(32, "FREQ"), (33, "LEVEL")],
        );
        cx.hline(576.0);
        cx.caption(pos2(48.0, 596.0), "OUTPUT", INK);
        self.knob_row(
            cx,
            48.0,
            W - 48.0,
            640.0,
            43.0,
            &[(103, "DISTORT"), (39, "HACK"), (31, "VOLUME"), (30, "PAN")],
        );
    }

    fn setup_page(&mut self, cx: &mut Cx) {
        let (
            mut gate,
            mut tzfm,
            mut ideal_tz_core,
            mut math_osc,
            mut hq_dsp_fx,
            mut oversampling,
            mut offline_oversampling,
            mut offline_oscillators,
            mut host_sync,
            mut bg_animation,
        ) = self.read_settings(|s| {
            (
                s.gate,
                s.tzfm,
                s.ideal_tz_core,
                s.math_osc,
                s.hq_dsp_fx,
                s.oversampling,
                s.offline_oversampling,
                s.offline_oscillators,
                s.host_sync,
                s.bg_animation,
            )
        });
        let mut settings_dirty = false;
        cx.caption(pos2(48.0, 90.0), "OS FILES", INK);
        cx.text(
            pos2(48.0, 120.0),
            Align2::LEFT_TOP,
            &format!(
                "Bluebox runs the original OS: {} and {} (and, for the program list, {}).\nCHOOSE FILES… copies them into the data folder, {}. Or enter a folder below.",
                bluebox_board::files::PIC_HEX,
                bluebox_board::files::DSP_SYX,
                bluebox_board::files::PROGRAMS_SYX,
                crate::settings::data_dir().map_or_else(String::new, |d| shown(&d))
            ),
            14.0,
            INK2,
            false,
            0.0,
        );
        let field = Rect::from_min_size(pos2(48.0, 176.0), vec2(900.0, 36.0));
        cx.ui.put(
            field,
            egui::TextEdit::singleline(&mut self.fw_text)
                .font(FontId::monospace(14.0))
                .hint_text("FOLDER WITH THE OS FILES")
                .margin(vec2(10.0, 9.0)),
        );
        if cx.button(
            Rect::from_min_size(pos2(964.0, 176.0), vec2(130.0, 36.0)),
            "APPLY",
            true,
            "fw-apply",
        ) {
            let t = self.fw_text.trim();
            let mut settings = self.params.settings();
            settings.firmware_dir = if t.is_empty() {
                None
            } else {
                Some(PathBuf::from(t))
            };
            self.factory = None;
            let restarted = self.apply_settings(settings.clone());
            if !restarted {
                self.shared.send(Control::Restart(Box::new(settings)));
            }
        }
        if cx.button(
            Rect::from_min_size(pos2(1106.0, 176.0), vec2(126.0, 36.0)),
            "RELOAD",
            false,
            "fw-reload",
        ) {
            self.factory = None;
            let settings = self.params.settings();
            self.shared.send(Control::Restart(Box::new(settings)));
        }
        if cx.button(
            Rect::from_min_size(pos2(1020.0, 224.0), vec2(212.0, 32.0)),
            "CHOOSE FILES…",
            false,
            "fw-choose",
        ) {
            self.choose_os();
        }
        let found = self.read_settings(engine::firmware_dir);
        let line = match (&found, self.shared.status()) {
            (Some(d), Status::Running) => format!("RUNNING FROM {}", shown(d)),
            (Some(d), Status::Booting) => format!("BOOTING FROM {}", shown(d)),
            (Some(d), Status::Failed) => format!("COULD NOT LOAD THE FILES IN {}", shown(d)),
            (Some(d), _) => format!("FOUND IN {}", shown(d)),
            (None, _) => "OS FILES NOT FOUND".to_owned(),
        };
        cx.text(
            pos2(48.0, 230.0),
            Align2::LEFT_TOP,
            &line,
            12.0,
            if found.is_some() { HIGHLIGHT } else { ACCENT },
            true,
            1.5,
        );

        cx.hline(280.0);
        cx.caption(pos2(48.0, 298.0), "EXTENSIONS", INK);
        let row = |i: f32| 326.0 + i * 31.0;
        cx.caption(pos2(48.0, row(0.0) - 8.0), "VCA GATE*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(0.0)),
            &["OFF", "ZERO-CROSS", "X-GATE"],
            gate as usize,
            13.0,
            "s-gate",
        ) {
            gate = [GateMode::Off, GateMode::ZeroCross, GateMode::XGate][i];
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(1.0) - 8.0), "THRU-ZERO FM*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(1.0)),
            &["OFF", "ON"],
            usize::from(tzfm),
            13.0,
            "s-tz",
        ) {
            tzfm = i == 1;
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(2.0) - 8.0), "TZFM CORE*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(2.0)),
            &["CIRCUIT", "IDEAL"],
            usize::from(ideal_tz_core),
            13.0,
            "s-core",
        ) {
            ideal_tz_core = i == 1;
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(3.0) - 8.0), "OSC 3/4*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(3.0)),
            &["STOCK", "MATH"],
            usize::from(math_osc),
            13.0,
            "s-math",
        ) {
            math_osc = i == 1;
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(4.0) - 8.0), "DSP FX*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(4.0)),
            &["STOCK", "HQ"],
            usize::from(hq_dsp_fx),
            13.0,
            "s-dsp-fx",
        ) {
            hq_dsp_fx = i == 1;
            settings_dirty = true;
        }
        let os_modes = [
            OversamplingMode::X2,
            OversamplingMode::X4,
            OversamplingMode::X8,
            OversamplingMode::X16,
        ];
        cx.caption(pos2(48.0, row(5.0) - 8.0), "REALTIME OS*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(5.0)),
            &["2×", "4×", "8×", "16×"],
            oversampling as usize,
            13.0,
            "s-os",
        ) {
            oversampling = os_modes[i];
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(6.0) - 8.0), "OFFLINE OS*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(6.0)),
            &["2×", "4×", "8×", "16×"],
            offline_oversampling as usize,
            13.0,
            "s-os-off",
        ) {
            offline_oversampling = os_modes[i];
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(7.0) - 8.0), "OFFLINE OSC*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(7.0)),
            &["STANDARD", "REFERENCE"],
            offline_oscillators as usize,
            13.0,
            "s-osc-off",
        ) {
            offline_oscillators = [OscillatorQuality::Standard, OscillatorQuality::Reference][i];
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(8.0) - 8.0), "HOST CLOCK", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(8.0)),
            &["OFF", "SYNC"],
            usize::from(host_sync),
            13.0,
            "s-sync",
        ) {
            host_sync = i == 1;
            settings_dirty = true;
        }
        let poly_modes = [PolyphonyMode::Off, PolyphonyMode::X4, PolyphonyMode::X8];
        let poly = self.params.polyphony();
        cx.caption(pos2(48.0, row(9.0) - 8.0), "POLYPHONY*", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(9.0)),
            &["OFF", "4×", "8×"],
            poly as usize,
            13.0,
            "s-poly",
        ) {
            self.params.set_polyphony(poly_modes[i]);
        }
        let poly_now = self.params.polyphony();
        let mut next_row = 10.0;
        if poly_now != PolyphonyMode::Off {
            let y = row(next_row);
            cx.caption(pos2(48.0, y - 8.0), "VOICE SPREAD*", INK2);
            let mut spread = self.params.voice_spread();
            let track = Rect::from_min_size(pos2(300.0, y - 1.0), vec2(220.0, 2.0));
            let resp = cx.ui.interact(
                track.expand2(vec2(8.0, 10.0)),
                egui::Id::new("s-voice-spread"),
                Sense::click_and_drag(),
            );
            let readout = Rect::from_min_size(pos2(track.max.x + 8.0, y - 14.0), vec2(60.0, 28.0));
            let readout_resp = cx.ui.interact(
                readout,
                egui::Id::new("s-voice-spread-value"),
                Sense::click(),
            );
            let before = cx.before_press(&resp, i32::from(spread));
            let alt = cx.alt();
            if let Some(b) = before {
                spread = u8::try_from(b).unwrap_or(0);
                self.params.set_voice_spread(spread);
            } else if resp.clicked() && alt {
                spread = 0;
                self.params.set_voice_spread(0);
            } else if let Some(ptr) = resp.interact_pointer_pos()
                && (resp.dragged() || resp.clicked())
            {
                let frac = ((ptr.x - track.min.x) / track.width()).clamp(0.0, 1.0);
                spread = (frac * 100.0).round() as u8;
                self.params.set_voice_spread(spread);
            }
            let typing = before.is_some() || readout_resp.double_clicked();
            let open = typing.then(|| format!("{spread}%"));
            let read = |t: &str| table::parse(Fmt::Plain, 0, 100, t);
            let key = egui::Id::new((ENTRY, "voice-spread"));
            if let Some(v) = cx.entry(key, open, readout, read) {
                spread = u8::try_from(v).unwrap_or(0);
                self.params.set_voice_spread(spread);
            }
            if resp.hovered() {
                let scroll = cx.ui.input(|i| i.raw_scroll_delta.y);
                if scroll.abs() > 0.5 {
                    let delta = if scroll > 0.0 { 5i16 } else { -5i16 };
                    spread = (i16::from(spread) + delta).clamp(0, 100) as u8;
                    self.params.set_voice_spread(spread);
                }
            }
            let frac = f32::from(spread) / 100.0;
            let p = cx.painter();
            p.rect_filled(track, 0.0, white(0.25));
            p.rect_filled(
                Rect::from_min_size(track.min, vec2(track.width() * frac, 2.0)),
                0.0,
                ACCENT,
            );
            p.circle_filled(
                pos2(track.min.x + track.width() * frac, y),
                5.5,
                if resp.dragged() { ACCENT } else { INK },
            );
            cx.text(
                pos2(track.max.x + 16.0, y),
                Align2::LEFT_CENTER,
                &format!("{spread}%"),
                13.0,
                INK,
                true,
                1.0,
            );
            next_row += 1.0;
        }
        cx.caption(pos2(48.0, row(next_row) - 8.0), "3D ANIMATION", INK2);
        if let Some(i) = cx.selector(
            pos2(300.0, row(next_row)),
            &["OFF", "ON"],
            usize::from(bg_animation),
            13.0,
            "s-bg3d-anim",
        ) {
            bg_animation = i == 1;
            settings_dirty = true;
        }
        cx.text(
            pos2(700.0, 330.0),
            Align2::LEFT_TOP,
            "Thru-zero FM, the core, osc 3/4, DSP FX and realtime\noversampling restart the emulator (a second or two of\nsilence). Polyphony and voice spread are saved per\nproject; changing polyphony restarts this instance.\nVCA gate, host clock, voice spread and 3D animation\nswitch at once.",
            14.0,
            INK2,
            false,
            0.0,
        );
        cx.text(
            pos2(700.0, 480.0),
            Align2::LEFT_TOP,
            "OFFLINE OSC: REFERENCE runs osc 1 and 2 and every\nmodulation between them (self-FM, cross-FM, sync, PWM)\nat 256 × 48 kHz, for the most exact offline bounce.\nIt applies to offline renders only and renders many\ntimes slower than real time; realtime playback always\nuses STANDARD. The filter and VCA keep their rate.",
            14.0,
            INK2,
            false,
            0.0,
        );
        let rt_os = oversampling.factor();
        let off_os = offline_oversampling.factor();
        let off_osc = match offline_oscillators {
            OscillatorQuality::Standard => "",
            OscillatorQuality::Reference => " REFERENCE OSC",
        };
        let poly_label = match self.params.polyphony() {
            PolyphonyMode::Off => "MONO",
            PolyphonyMode::X4 => "4× POLY",
            PolyphonyMode::X8 => "8× POLY",
        };
        if settings_dirty {
            let mut settings = self.params.settings();
            settings.gate = gate;
            settings.tzfm = tzfm;
            settings.ideal_tz_core = ideal_tz_core;
            settings.math_osc = math_osc;
            settings.hq_dsp_fx = hq_dsp_fx;
            settings.oversampling = oversampling;
            settings.offline_oversampling = offline_oversampling;
            settings.offline_oscillators = offline_oscillators;
            settings.host_sync = host_sync;
            settings.bg_animation = bg_animation;
            self.apply_settings(settings);
        }

        cx.hline(690.0);
        cx.caption(pos2(48.0, 710.0), "ENGINE", INK);
        let speed = f64::from(self.shared.speed_milli.load(Ordering::Relaxed)) / 1000.0;
        let lines = [
            format!("SPEED         {speed:.2}× REAL TIME"),
            format!(
                "LATENCY       {:.1} MS",
                engine::LATENCY as f64 / engine::CODEC_RATE * 1000.0
            ),
            format!(
                "UNDERRUNS     {}",
                self.shared.dropouts.load(Ordering::Relaxed)
            ),
            format!(
                "ENGINE        FAST (CYCLE-EXACT DSP, {rt_os}× RT / {off_os}×{off_osc} OFFLINE, {poly_label})"
            ),
        ];
        for (i, l) in lines.iter().enumerate() {
            cx.text(
                pos2(48.0, 750.0 + i as f32 * 26.0),
                Align2::LEFT_TOP,
                l,
                13.0,
                INK2,
                true,
                1.5,
            );
        }
    }
}

/// A node of the signal chain.
fn node(cx: &Cx, c: Pos2, on: bool) {
    let p = cx.painter();
    p.circle_filled(c, 28.0, BG);
    p.circle_stroke(c, 28.0, st(1.5, INK));
    p.circle_filled(c, 6.0, if on { ACCENT } else { white(0.25) });
}

/// A modulation row: source (optional), amount bar, destination.
fn mod_row(
    cx: &mut Cx,
    x: f32,
    y: f32,
    label: &str,
    source: Option<usize>,
    amount: usize,
    dest: usize,
) {
    cx.painter().line_segment(
        [pos2(x, y - 20.0), pos2(x + 560.0, y - 20.0)],
        st(1.0, white(0.14)),
    );
    cx.text(
        pos2(x, y),
        Align2::LEFT_CENTER,
        label,
        13.0,
        INK2,
        true,
        1.5,
    );
    let mut bx = x + 40.0;
    if let Some(s) = source {
        cx.picker(pos2(bx, y), s, 12.0);
        bx = x + 210.0;
    } else {
        bx += 0.0;
    }
    let v = cx.value(amount);
    let bar = Rect::from_min_size(pos2(bx, y - 1.0), vec2(110.0, 2.0));
    cx.painter().rect_filled(bar, 0.0, white(0.22));
    let mid = bar.center().x;
    let frac = (v - 99) as f32 / 99.0;
    let end = mid + frac * bar.width() / 2.0;
    cx.painter().rect_filled(
        Rect::from_x_y_ranges(mid.min(end)..=mid.max(end), bar.min.y..=bar.max.y),
        0.0,
        ACCENT,
    );
    let resp = cx.ui.interact(
        bar.expand2(vec2(4.0, 10.0)),
        egui::Id::new(("modamt", amount)),
        Sense::click_and_drag(),
    );
    let readout = Rect::from_min_max(pos2(bx + 116.0, y - 14.0), pos2(bx + 174.0, y + 14.0));
    let readout_resp = cx.ui.interact(
        readout,
        egui::Id::new(("modamt-value", amount)),
        Sense::click(),
    );
    let before = cx.before_press(&resp, v);
    if let Some(b) = before {
        cx.set(amount, b);
    } else if resp.clicked() && cx.alt() {
        cx.set(amount, 99);
    } else if let Some(ptr) = resp.interact_pointer_pos()
        && (resp.dragged() || resp.clicked())
    {
        let f = ((ptr.x - bar.min.x) / bar.width()).clamp(0.0, 1.0);
        cx.set(amount, (f * 198.0).round() as i32);
    }
    cx.param_entry(
        amount,
        before.is_some() || readout_resp.double_clicked(),
        readout,
    );
    let v = cx.value(amount);
    cx.text(
        pos2(bx + 170.0, y),
        Align2::RIGHT_CENTER,
        &format_param(amount, v),
        13.0,
        INK,
        true,
        0.0,
    );
    cx.text(
        pos2(bx + 184.0, y),
        Align2::LEFT_CENTER,
        "→",
        13.0,
        INK2,
        false,
        0.0,
    );
    cx.picker(pos2(bx + 204.0, y), dest, 12.0);
}

/// Analytic small-signal magnitude response (dB) of `(ty, four_pole)` at frequency `f` Hz
/// for the Filter page's live frequency-response plot.
fn filter_response_db(ty: FilterType, four_pole: bool, f: f32, fc: f32, reso: f32) -> f32 {
    // Small complex arithmetic helpers `(re, im)`.
    let cmul = |a: (f32, f32), b: (f32, f32)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let cadd = |a: (f32, f32), b: (f32, f32)| (a.0 + b.0, a.1 + b.1);
    let cscale = |s: f32, a: (f32, f32)| (s * a.0, s * a.1);
    let cdiv = |a: (f32, f32), b: (f32, f32)| {
        let d = (b.0 * b.0 + b.1 * b.1).max(1e-12);
        ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
    };
    let cmag2 = |a: (f32, f32)| a.0 * a.0 + a.1 * a.1;

    let x = (f / fc.max(10.0)).max(1e-4);
    let r = (reso / 100.0).clamp(0.0, 1.0);
    // One-pole low-pass H(jx) = 1 / (1 + jx).
    let h1 = cdiv((1.0, 0.0), (1.0, x));
    let h2 = cmul(h1, h1);
    let h3 = cmul(h2, h1);
    let h4 = cmul(h2, h2);

    let mag2 = match ty {
        FilterType::Cem3396 => {
            if four_pole {
                let k = 3.8 * r;
                let den = cadd((1.0, 0.0), cscale(k, h4));
                cmag2(cdiv(cscale(1.0 + k, h4), den))
            } else {
                let q = 0.6 + reso / 12.0;
                1.0 / ((1.0 - x * x).powi(2) + (x / q).powi(2)).max(1e-12)
            }
        }
        FilterType::CemHighPass
        | FilterType::CemBandPass
        | FilterType::CemNotch
        | FilterType::CemPhaser => {
            let k = 3.8 * r;
            let (s0, s1, s2, s3, s4, den) = if four_pole {
                ((1.0, 0.0), h1, h2, h3, h4, cadd((1.0, 0.0), cscale(k, h4)))
            } else {
                (
                    (1.0, 0.0),
                    (1.0, 0.0),
                    (1.0, 0.0),
                    h1,
                    h2,
                    cadd((1.0, 0.0), cscale(k, h2)),
                )
            };
            let num = match (ty, four_pole) {
                (FilterType::CemHighPass, true) => cadd(
                    cadd(cadd(s0, cscale(-4.0, s1)), cscale(6.0, s2)),
                    cadd(cscale(-4.0, s3), s4),
                ),
                (FilterType::CemHighPass, false) => cadd(cadd(s2, cscale(-2.0, s3)), s4),
                (FilterType::CemBandPass, true) => {
                    let g = 4.0 / (1.0 + 0.5 * k);
                    cscale(g, cadd(cadd(s2, cscale(-2.0, s3)), s4))
                }
                (FilterType::CemBandPass, false) => cscale(2.0, cadd(s3, cscale(-1.0, s4))),
                (FilterType::CemNotch, true) => cadd(
                    cadd(cadd(s0, cscale(-4.0, s1)), cscale(8.0, s2)),
                    cadd(cscale(-8.0, s3), cscale(4.0, s4)),
                ),
                (FilterType::CemNotch, false) => cadd(cadd(s2, cscale(-2.0, s3)), cscale(2.0, s4)),
                (FilterType::CemPhaser, true) => cadd(
                    cadd(cadd(s0, cscale(-4.0, s1)), cscale(12.0, s2)),
                    cadd(cscale(-16.0, s3), cscale(8.0, s4)),
                ),
                _ => cadd(cadd(s2, cscale(-4.0, s3)), cscale(4.0, s4)),
            };
            cmag2(cdiv(num, den))
        }
        FilterType::Ladder => {
            // Classic uncompensated Moog ladder (bass drops by 1/(1+k) as resonance rises).
            let k = 3.85 * r;
            let den = cadd((1.0, 0.0), cscale(k, h4));
            let tap = if four_pole { h4 } else { h2 };
            cmag2(cdiv(tap, den))
        }
        FilterType::SemLpHp | FilterType::SemBpNotch => {
            let k = (2.0 * (1.0 - 0.96 * r)).max(0.06);
            let den = (1.0 - x * x, k * x);
            let num = match (ty, four_pole) {
                (FilterType::SemLpHp, false) => (1.0, 0.0),
                (FilterType::SemLpHp, true) => (-x * x, 0.0),
                (FilterType::SemBpNotch, false) => (0.0, x),
                _ => (1.0 - x * x, 0.0),
            };
            cmag2(cdiv(num, den))
        }
        FilterType::Ms20 => {
            let k = 1.92 * r;
            let den = (1.0 - x * x, (2.0 - k) * x);
            let num = if four_pole { (1.0, 0.0) } else { (-x * x, 0.0) };
            cmag2(cdiv(num, den))
        }
        FilterType::Diode303 => {
            // Coupled Chebyshev diode ladder: d1(p) = 8p^4 - 8p^2 + 1 with p = 1 + j(x/√2).
            let w = x / std::f32::consts::SQRT_2;
            let p = (1.0, w);
            let p2 = cmul(p, p);
            let p4 = cmul(p2, p2);
            let d1 = cadd(cadd(cscale(8.0, p4), cscale(-8.0, p2)), (1.0, 0.0));
            let k = 16.3 * r;
            let comp = (1.0 + 0.55 * k).min(6.0);
            let den = cadd(d1, (k, 0.0));
            let num = if four_pole {
                (comp, 0.0)
            } else {
                cscale(comp, p)
            };
            cmag2(cdiv(num, den))
        }
        FilterType::Comb => {
            let fb = (0.90 * (1.0 - (-2.8 * r).exp())).min(0.92);
            let sign = if four_pole { 1.0 } else { -1.0 };
            let phase = std::f32::consts::TAU * if four_pole { x } else { 0.5 * x };
            let den = (1.0 - sign * fb * phase.cos(), sign * fb * phase.sin());
            0.30 / cmag2(den).max(1e-6)
        }
        FilterType::Formant => {
            const VOWELS: [([f32; 3], [f32; 3]); 5] = [
                ([730.0, 1090.0, 2440.0], [1.0, 0.72, 0.36]),
                ([530.0, 1840.0, 2480.0], [1.0, 0.68, 0.42]),
                ([270.0, 2290.0, 3010.0], [0.95, 0.65, 0.45]),
                ([570.0, 840.0, 2410.0], [1.0, 0.70, 0.28]),
                ([300.0, 870.0, 2240.0], [1.0, 0.58, 0.24]),
            ];
            let pos = ((fc / 80.0).log2() * 0.5).clamp(0.0, 4.0);
            let idx = (pos.floor() as usize).min(3);
            let frac = pos - idx as f32;
            let (f_a, a_a) = VOWELS[idx];
            let (f_b, a_b) = VOWELS[idx + 1];
            let q = if four_pole {
                9.0 + 16.0 * r
            } else {
                4.5 + 10.0 * r
            };
            let mut sum = if four_pole { (0.0, 0.0) } else { (0.03, 0.0) };
            for b in 0..3 {
                let fb = f_a[b] * (f_b[b] / f_a[b]).powf(frac);
                let ab = a_a[b] + frac * (a_b[b] - a_a[b]);
                let xb = f / fb;
                let pres = if four_pole && b > 0 { 1.35 } else { 1.0 };
                let bp = cdiv((0.0, xb / q), (1.0 - xb * xb, xb / q));
                sum = cadd(
                    sum,
                    cscale(ab * pres * if four_pole { 1.45 } else { 1.35 }, bp),
                );
            }
            cmag2(sum)
        }
    };
    (10.0 * mag2.max(1e-6).log10()).clamp(-54.0, 24.0)
}

/// The 3D blueprint hardware background, scanlines and faceplate edge behind every screen.
fn background(cx: &Cx, bg3d: &Bg3d, scanline_tex: &mut Option<egui::TextureHandle>) {
    let p = cx.painter();
    let full = Rect::from_min_size(Pos2::ZERO, vec2(W, H));
    p.rect_filled(full, 0.0, BG);
    if bg3d.is_visible() {
        p.add(Shape::Callback(bg3d.paint_callback(full)));
    } else if bg3d.has_gl_resources() {
        p.add(Shape::Callback(bg3d.release_callback(full)));
    }
    // Scanlines on the display's pixel grid: one pixel thick, every third pixel, at any
    // zoom, drawn as a single tiled 1×3 texture quad instead of hundreds of line segments.
    let tex = scanline_tex.get_or_insert_with(|| {
        let image = egui::ColorImage {
            size: [1, 3],
            pixels: vec![SCANLINE, Color32::TRANSPARENT, Color32::TRANSPARENT],
        };
        cx.ui.ctx().load_texture(
            "bluebox-scanlines",
            image,
            egui::TextureOptions {
                magnification: egui::TextureFilter::Nearest,
                minification: egui::TextureFilter::Nearest,
                wrap_mode: egui::TextureWrapMode::Repeat,
                mipmap_mode: None,
            },
        )
    });
    let ppp = cx.ui.ctx().pixels_per_point();
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, H * ppp / 3.0));
    p.image(tex.id(), full, uv, Color32::WHITE);
    // The faceplate starts under the header row, so its edge crosses no control.
    let plate = Rect::from_min_max(pos2(10.0, HEADER), pos2(W - 10.0, H - 10.0));
    p.rect_stroke(
        plate,
        CornerRadius::same(6),
        st(1.0, white(0.18)),
        StrokeKind::Inside,
    );
}

/// A short description of a program from its parameters (the dumps carry no names).
fn describe(p: &[u8; 192]) -> String {
    let seq = p[56..60].iter().any(|&d| d != 0);
    let osc = |o: usize| p[o * 4 + 3] > 0;
    let analog = osc(0) || osc(1);
    let digital = osc(2) || osc(3);
    let src = match (analog, digital) {
        (true, true) => "ANALOG + DIGITAL",
        (true, false) => "ANALOG",
        (false, true) => "DIGITAL",
        _ => "NOISE / EXT",
    };
    format!("{src}{}", if seq { " · SEQ" } else { "" })
}

type PickFuture = Pin<Box<dyn Future<Output = Option<Vec<rfd::FileHandle>>> + Send>>;

/// Opens a file dialog and puts its future in `slot`, to be polled once per frame.
/// On macOS the dialog is made on the main queue after the current frame: a modal panel
/// opened inside baseview's draw callback would re-enter the view.
#[cfg(target_os = "macos")]
fn open_dialog(
    slot: &Arc<Mutex<Option<PickFuture>>>,
    make: impl FnOnce() -> PickFuture + Send + 'static,
) {
    let slot = Arc::clone(slot);
    dispatch2::DispatchQueue::main().exec_async(move || {
        let future = make();
        *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(future);
    });
}

/// Opens a file dialog and puts its future in `slot`. Elsewhere the dialog does not run a
/// modal loop on this thread (Windows shows it from its own thread, Linux talks to the
/// desktop portal over D-Bus), so it can be made at once.
#[cfg(not(target_os = "macos"))]
fn open_dialog(
    slot: &Arc<Mutex<Option<PickFuture>>>,
    make: impl FnOnce() -> PickFuture + Send + 'static,
) {
    *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(make());
}

/// Splits the user's programs file into program dumps, with the names of any program
/// name messages in the same file (command 0x11: bank, program, 16 ASCII characters).
pub(crate) fn parse_programs(bytes: &[u8]) -> Vec<Factory> {
    let messages: Vec<&[u8]> = bytes
        .split_inclusive(|&b| b == 0xF7)
        .filter_map(|m| {
            let start = m.iter().position(|&b| b == 0xF0)?;
            let m = &m[start..];
            (m.len() >= 8 && m[1..4] == [0x01, 0x20, 0x01] && m[m.len() - 1] == 0xF7).then_some(m)
        })
        .collect();
    let names: std::collections::HashMap<(u8, u8), String> = messages
        .iter()
        .filter(|m| m[4] == 0x11)
        .filter_map(|m| Some(((m[5], m[6]), program_name_text(&m[7..m.len() - 1])?)))
        .collect();
    messages
        .iter()
        .filter(|m| m[4] == 0x02)
        .filter_map(|m| {
            let data = bluebox_os::unpack_8to7(&m[7..m.len() - 1]);
            let params: [u8; 192] = data.get(..192)?.try_into().ok()?;
            Some(Factory {
                bank: m[5],
                prog: m[6],
                params,
                name: names.get(&(m[5], m[6])).cloned(),
            })
        })
        .collect()
}

/// The text of a program name message: printable ASCII, trailing blanks trimmed.
/// `None` for an empty name.
fn program_name_text(raw: &[u8]) -> Option<String> {
    let text: String = raw
        .iter()
        .map(|&c| {
            if (0x20..0x7F).contains(&c) {
                char::from(c)
            } else {
                ' '
            }
        })
        .collect();
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

/// Writes the edit buffer as a `.syx` into the data folder; returns a status line.
fn export_syx(program: &[u8; 192]) -> String {
    let Some(dir) = crate::settings::data_dir() else {
        return "NO DATA FOLDER".into();
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = dir.join("exports").join(format!("bluebox-{stamp}.syx"));
    let result = std::fs::create_dir_all(path.parent().unwrap_or(&dir))
        .and_then(|()| std::fs::write(&path, engine::program_message(program)));
    match result {
        Ok(()) => format!("WROTE {}", shown(&path)),
        Err(e) => format!("EXPORT FAILED: {e}"),
    }
}

/// Headless rendering of the editor, for the documentation screenshots
/// (`examples/screenshots.rs`). Not part of the plugin.
#[doc(hidden)]
pub mod snapshot {
    use super::{
        Arc, BlueboxParams, ENTRY, Entry, Gui, PAGES, ParamSetter, Shared, egui, format_param,
        setup,
    };
    use nih_plug::prelude::{GuiContext, ParamPtr, PluginApi, PluginState};

    /// A host that ignores every request: the screenshots change no parameters.
    struct NoHost;

    impl GuiContext for NoHost {
        fn plugin_api(&self) -> PluginApi {
            PluginApi::Clap
        }
        fn request_resize(&self) -> bool {
            false
        }
        unsafe fn raw_begin_set_parameter(&self, _: ParamPtr) {}
        unsafe fn raw_set_parameter_normalized(&self, _: ParamPtr, _: f32) {}
        unsafe fn raw_end_set_parameter(&self, _: ParamPtr) {}
        fn get_state(&self) -> PluginState {
            unimplemented!("the screenshots never save state")
        }
        fn set_state(&self, _: PluginState) {}
    }

    /// The editor with its own egui context.
    pub struct Snapshot {
        gui: Gui,
        /// The egui context the editor draws into.
        pub ctx: egui::Context,
    }

    impl Snapshot {
        /// An editor for `params`, showing the engine state in `shared`.
        #[must_use]
        pub fn new(params: Arc<BlueboxParams>, shared: Arc<Shared>) -> Self {
            let ctx = egui::Context::default();
            setup(&ctx);
            Self {
                gui: Gui::new(params, shared),
                ctx,
            }
        }

        /// Opens the list of choices of parameter `n`'s picker, as a click on it would.
        pub fn open_picker(&mut self, n: usize) {
            self.ctx
                .memory_mut(|m| m.data.insert_temp(egui::Id::new(("picker", n)), true));
        }

        /// Opens the typed-value field of parameter `n`, as a double-click on it would.
        pub fn open_entry(&mut self, n: usize) {
            let entry = Entry {
                key: egui::Id::new((ENTRY, n)),
                text: format_param(n, self.gui.params.values[n].value()),
                bad: false,
                fresh: true,
            };
            self.ctx
                .memory_mut(|m| m.data.insert_temp(egui::Id::new(ENTRY), Some(entry)));
        }

        /// The page names, in tab order.
        #[must_use]
        pub fn pages() -> Vec<&'static str> {
            PAGES.iter().map(|(_, n)| *n).collect()
        }

        /// Draws page `page` into a window of `window` logical points on a display of
        /// `native_ppp` pixels per point, as the plugin window would, and returns egui's output.
        pub fn render(
            &mut self,
            page: usize,
            window: (u32, u32),
            native_ppp: f32,
        ) -> egui::FullOutput {
            self.gui.page = PAGES[page].0;
            let zoom = crate::scale::fit(window);
            #[allow(clippy::cast_precision_loss)]
            let points = egui::vec2(window.0 as f32, window.1 as f32) / zoom;
            let mut input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, points)),
                ..egui::RawInput::default()
            };
            input
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .native_pixels_per_point = Some(native_ppp);
            let ctx = self.ctx.clone();
            let setter = ParamSetter::new(&NoHost);
            // A few passes, so lazily loaded state (the program list) and the zoom settle.
            // Texture updates (the font atlas) from every pass are kept, in order.
            let mut textures = egui::TexturesDelta::default();
            let mut out = ctx.run(input.clone(), |c| self.gui.frame(c, &setter));
            for _ in 0..3 {
                textures.append(std::mem::take(&mut out.textures_delta));
                out = ctx.run(input.clone(), |c| self.gui.frame(c, &setter));
            }
            textures.append(std::mem::take(&mut out.textures_delta));
            out.textures_delta = textures;
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nih_plug::prelude::{GuiContext, Param, ParamPtr, PluginApi, PluginState};

    /// A host that records parameter changes and otherwise ignores requests.
    #[derive(Default)]
    struct Recorder {
        sets: Mutex<Vec<(ParamPtr, f32)>>,
    }

    impl GuiContext for Recorder {
        fn plugin_api(&self) -> PluginApi {
            PluginApi::Clap
        }
        fn request_resize(&self) -> bool {
            false
        }
        unsafe fn raw_begin_set_parameter(&self, _: ParamPtr) {}
        unsafe fn raw_set_parameter_normalized(&self, p: ParamPtr, v: f32) {
            self.sets.lock().unwrap().push((p, v));
        }
        unsafe fn raw_end_set_parameter(&self, _: ParamPtr) {}
        fn get_state(&self) -> PluginState {
            unimplemented!()
        }
        fn set_state(&self, _: PluginState) {}
    }

    /// A text drawn in a frame: its string and where.
    #[derive(Debug, Clone)]
    struct Drawn {
        text: String,
        rect: Rect,
    }

    fn texts_in(shape: &Shape, out: &mut Vec<Drawn>) {
        match shape {
            Shape::Text(t) => out.push(Drawn {
                text: t.galley.text().to_owned(),
                rect: t.galley.rect.translate(t.pos.to_vec2()),
            }),
            Shape::Vec(v) => v.iter().for_each(|s| texts_in(s, out)),
            _ => {}
        }
    }

    /// The editor in a headless egui context, drawn at the default window size.
    struct Harness {
        gui: Gui,
        ctx: egui::Context,
        host: Recorder,
        time: f64,
        /// The modifier keys held in every frame.
        mods: egui::Modifiers,
        params: Arc<BlueboxParams>,
        shared: Arc<Shared>,
    }

    /// A small synthetic program list, so the pages do not depend on the user's files.
    fn factory() -> Vec<Factory> {
        (0..3u8)
            .map(|i| Factory {
                bank: i / 2,
                prog: i,
                params: {
                    let mut p = table::init_program();
                    p[16] = 40 + i;
                    p
                },
                // One program carries a name from its file, the others do not.
                name: (i == 1).then(|| "Glass Bells".to_owned()),
            })
            .collect()
    }

    impl Harness {
        fn new() -> Self {
            let shared = engine::shared();
            let params = Arc::new(BlueboxParams::new(&shared));
            let ctx = egui::Context::default();
            setup(&ctx);
            let mut gui = Gui::new(params.clone(), shared.clone());
            gui.factory = Some(factory());
            Self {
                gui,
                ctx,
                host: Recorder::default(),
                time: 0.0,
                mods: egui::Modifiers::NONE,
                params,
                shared,
            }
        }

        /// One frame with `events` (positions in design points); returns the texts drawn.
        fn frame(&mut self, events: Vec<egui::Event>) -> Vec<Drawn> {
            self.time += 0.05;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W, H))),
                time: Some(self.time),
                events,
                modifiers: self.mods,
                ..egui::RawInput::default()
            };
            let ctx = self.ctx.clone();
            let setter = ParamSetter::new(&self.host);
            let out = ctx.run(input, |c| self.gui.frame(c, &setter));
            let mut texts = Vec::new();
            for s in &out.shapes {
                texts_in(&s.shape, &mut texts);
            }
            texts
        }

        /// A few frames, so the zoom and lazily loaded state settle.
        fn settle(&mut self) -> Vec<Drawn> {
            for _ in 0..3 {
                self.frame(vec![]);
            }
            self.frame(vec![])
        }

        fn show(&mut self, page: Page) -> Vec<Drawn> {
            self.gui.page = page;
            self.settle()
        }

        /// Clicks at `at` (design points) and returns the frame after.
        fn click(&mut self, at: Pos2) -> Vec<Drawn> {
            self.frame(vec![egui::Event::PointerMoved(at)]);
            self.frame(vec![press(at, true)]);
            self.frame(vec![press(at, false)]);
            self.frame(vec![egui::Event::PointerGone])
        }

        /// Double-clicks at `at` (design points) and returns the frame after.
        fn double_click(&mut self, at: Pos2) -> Vec<Drawn> {
            // Clear of any earlier click, so egui counts exactly two.
            self.time += 1.0;
            self.frame(vec![egui::Event::PointerMoved(at)]);
            for _ in 0..2 {
                self.frame(vec![press(at, true)]);
                self.frame(vec![press(at, false)]);
            }
            self.frame(vec![])
        }

        /// Clicks at `at` with Alt held.
        fn alt_click(&mut self, at: Pos2) -> Vec<Drawn> {
            self.mods = egui::Modifiers::ALT;
            let t = self.click(at);
            self.mods = egui::Modifiers::NONE;
            t
        }

        /// Types `text` into the focused field and presses Enter; returns the frame after.
        fn type_enter(&mut self, text: &str) -> Vec<Drawn> {
            self.frame(vec![egui::Event::Text(text.into())]);
            self.frame(vec![key(egui::Key::Enter)]);
            self.frame(vec![])
        }

        /// Clicks the centre of the first text that reads `label`.
        fn click_text(&mut self, label: &str) -> Vec<Drawn> {
            let texts = self.settle();
            let at = find(&texts, label).rect.center();
            self.click(at)
        }

        fn controls(&self) -> Vec<Control> {
            std::iter::from_fn(|| self.shared.controls.pop()).collect()
        }

        /// The program parameters (`0..192`) the host was asked to change, as indices and plain values.
        fn sets(&self) -> Vec<(usize, i32)> {
            let ft_ptr = self.params.filter_type.as_ptr();
            self.host
                .sets
                .lock()
                .unwrap()
                .iter()
                .filter_map(|(p, v)| {
                    if *p == ft_ptr {
                        return None;
                    }
                    let n = self
                        .params
                        .values
                        .iter()
                        .position(|q| q.as_ptr() == *p)
                        .expect("one of ours");
                    Some((n, self.params.values[n].preview_plain(*v)))
                })
                .collect()
        }

        /// The [`FilterType`] changes the host was asked to apply.
        fn filter_type_sets(&self) -> Vec<FilterType> {
            let ft_ptr = self.params.filter_type.as_ptr();
            self.host
                .sets
                .lock()
                .unwrap()
                .iter()
                .filter_map(|(p, v)| {
                    if *p == ft_ptr {
                        let raw = self.params.filter_type.preview_plain(*v);
                        Some(FilterType::from_u8(u8::try_from(raw).unwrap_or(0)))
                    } else {
                        None
                    }
                })
                .collect()
        }
    }

    fn press(pos: Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        }
    }

    fn find<'a>(texts: &'a [Drawn], label: &str) -> &'a Drawn {
        texts
            .iter()
            .find(|t| t.text == label)
            .unwrap_or_else(|| panic!("{label:?} not drawn in {:?}", strings(texts)))
    }

    fn strings(texts: &[Drawn]) -> Vec<&str> {
        texts.iter().map(|t| t.text.as_str()).collect()
    }

    fn has(texts: &[Drawn], label: &str) -> bool {
        texts.iter().any(|t| t.text == label)
    }

    /// FNV-1a over `text`: a stable fingerprint for long lists.
    fn fnv(text: &str) -> u64 {
        text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    // ------------------------------------------------------------ pure helpers

    #[test]
    fn layout_constants_are_unchanged() {
        assert_eq!((W, H), (1280.0, 960.0));
        assert_eq!(
            (W as u32, H as u32),
            crate::params::DESIGN_SIZE,
            "the editor draws on the design grid"
        );
        assert!((BUTTON_H - 36.0).abs() < f32::EPSILON);
        assert!((HEADER - 60.0).abs() < f32::EPSILON);
        assert!((CAP_DROP - 0.058).abs() < f32::EPSILON);
        assert_eq!(SCANLINE, Color32::from_rgba_premultiplied(7, 7, 7, 7));
    }

    #[test]
    fn the_palette_is_unchanged() {
        assert_eq!(BG, Color32::from_rgb(0x1e, 0x4d, 0xa8));
        assert_eq!(INK, Color32::from_rgb(0xf4, 0xf7, 0xff));
        assert_eq!(INK2, Color32::from_rgb(0xbc, 0xd0, 0xf5));
        assert_eq!(MUTED, Color32::from_rgb(0x7f, 0x9d, 0xdb));
        assert_eq!(ACCENT, Color32::from_rgb(0xff, 0x7a, 0x3d));
        assert_eq!(HIGHLIGHT, Color32::from_rgb(0xff, 0xcb, 0x9a));
    }

    #[test]
    fn ink_mixes_the_background_toward_white_opaquely() {
        assert_eq!(ink(0.0), BG);
        assert_eq!(ink(1.0), Color32::WHITE);
        assert_eq!(ink(0.5), Color32::from_rgb(0x8f, 0xa6, 0xd4));
        assert_eq!(ink(0.4), Color32::from_rgb(0x78, 0x94, 0xcb));
        assert_eq!(ink(0.85), Color32::from_rgb(0xdd, 0xe4, 0xf2));
        for a in [0.0, 0.18, 0.4, 0.6, 0.7, 0.85, 1.0] {
            assert_eq!(ink(a).a(), 255);
        }
        // Brighter with more ink, channel by channel.
        let (lo, hi) = (ink(0.4), ink(0.7));
        assert!(lo.r() < hi.r() && lo.g() < hi.g() && lo.b() < hi.b());
    }

    #[test]
    fn white_is_translucent_white() {
        assert_eq!(white(0.0), Color32::from_white_alpha(0));
        assert_eq!(white(0.18), Color32::from_white_alpha(45));
        assert_eq!(white(1.0), Color32::from_white_alpha(255));
        assert_eq!(st(1.5, INK), Stroke::new(1.5_f32, INK));
    }

    #[test]
    fn buttons_take_the_common_height_about_the_same_centre() {
        for r in [
            Rect::from_min_size(pos2(10.0, 20.0), vec2(150.0, 52.0)),
            Rect::from_min_size(pos2(0.0, 0.0), vec2(80.0, 10.0)),
            Rect::from_min_size(pos2(964.0, 176.0), vec2(130.0, 36.0)),
        ] {
            let b = button_rect(r);
            assert_eq!(b.center(), r.center());
            assert!((b.width() - r.width()).abs() < 1e-4);
            assert!((b.height() - BUTTON_H).abs() < 1e-4);
        }
    }

    #[test]
    fn pages_and_scopes_are_in_order() {
        let names: Vec<&str> = PAGES.iter().map(|(_, n)| *n).collect();
        assert_eq!(
            names,
            [
                "HOME", "PROGRAMS", "OSC", "FILTER", "AMP", "MOD", "SEQ", "FX", "ANALYZER", "SETUP"
            ]
        );
        assert_eq!(snapshot::Snapshot::pages(), names);
        let pages = [
            Page::Home,
            Page::Programs,
            Page::Osc,
            Page::Filter,
            Page::Amp,
            Page::Mod,
            Page::Seq,
            Page::Fx,
            Page::Analyzer,
            Page::Setup,
        ];
        assert!(PAGES.iter().map(|(p, _)| *p).eq(pages));
        assert_eq!(SCOPES, ["ALL", "OSC", "FILTER", "AMP", "MOD", "SEQ", "FX"]);
    }

    #[test]
    fn random_scopes_cover_the_same_parameters() {
        let osc: Vec<usize> = (0..16)
            .chain([64, 65, 68, 69, 72, 73, 74, 75, 76, 77, 78, 79, 60])
            .collect();
        assert_eq!(scope_params(1), osc);
        assert_eq!(
            scope_params(2),
            [16, 17, 18, 19, 20, 21, 22, 23, 80, 81, 82, 83, 84]
        );
        assert_eq!(
            scope_params(3),
            [
                25, 26, 27, 28, 29, 30, 88, 89, 48, 49, 50, 51, 52, 53, 112, 113
            ]
        );
        assert_eq!(
            scope_params(4),
            (40..48)
                .chain(104..112)
                .chain(85..88)
                .chain(90..99)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            scope_params(5),
            (56..60).chain(128..192).collect::<Vec<_>>()
        );
        assert_eq!(scope_params(6), (32..40).chain(99..104).collect::<Vec<_>>());
        // ALL is every scope but the sequence, in order; anything else is ALL too.
        let all = [1, 2, 3, 4, 6].map(scope_params).concat();
        assert_eq!(scope_params(0), all);
        assert_eq!(scope_params(7), all);
        assert_eq!(all.len(), 29 + 13 + 16 + 28 + 13);
        for scope in 0..7 {
            let mut p = scope_params(scope);
            assert!(p.iter().all(|&n| n < 192));
            let len = p.len();
            p.sort_unstable();
            p.dedup();
            assert_eq!(p.len(), len, "scope {scope} repeats a parameter");
        }
        // The volume (31) and the tempo / clock / trigger block are never randomised.
        for n in [31, 54, 55, 66, 67] {
            assert!(!(0..7).any(|s| scope_params(s).contains(&n)), "{n}");
        }
    }

    #[test]
    fn parameter_ranges_and_formats_come_from_the_table() {
        assert_eq!(range(0), (0, 120));
        assert_eq!(range(66), (30, 250));
        assert_eq!(range(128), (0, table::STEP_REST));
        assert_eq!(range(191), (0, 102));
        assert_eq!(fmt_of(1), Fmt::Fine);
        assert_eq!(fmt_of(150), Fmt::Step);
        assert_eq!(format_param(1, 50), "0");
        assert_eq!(format_param(140, 101), "RST");
        assert_eq!(format_param(140, 102), "OFF");
        for n in 0..192 {
            assert_eq!(format_param(n, 0), table::format(fmt_of(n), 0));
        }
    }

    #[test]
    fn programs_are_described_by_their_sources() {
        let init = table::init_program();
        assert_eq!(describe(&init), "ANALOG");
        let mut p = init;
        p[11] = 50;
        assert_eq!(describe(&p), "ANALOG + DIGITAL");
        p[3] = 0;
        p[7] = 0;
        assert_eq!(describe(&p), "DIGITAL");
        p[11] = 0;
        assert_eq!(describe(&p), "NOISE / EXT");
        p[58] = 3;
        assert_eq!(describe(&p), "NOISE / EXT · SEQ");
        p[7] = 1;
        assert_eq!(describe(&p), "ANALOG · SEQ");
    }

    fn dump(bank: u8, prog: u8, params: &[u8; 192]) -> Vec<u8> {
        let mut m = vec![0xF0, 0x01, 0x20, 0x01, 0x02, bank, prog];
        m.extend(engine::pack_7to8(params));
        m.push(0xF7);
        m
    }

    #[test]
    fn program_files_split_into_dumps() {
        let mut a = table::init_program();
        a[100] = 0xFF;
        let mut b = a;
        b[0] = 7;
        let bytes = [
            vec![0x00, 0x12],
            dump(0, 0, &a),
            // Another message (a parameter change) and junk between dumps are skipped.
            engine::param_message(1, 2).to_vec(),
            vec![0x55, 0x66],
            dump(2, 127, &b),
            // A short dump is skipped.
            vec![0xF0, 0x01, 0x20, 0x01, 0x02, 0, 0, 0x01, 0xF7],
        ]
        .concat();
        let list = parse_programs(&bytes);
        assert_eq!(list.len(), 2);
        assert_eq!((list[0].bank, list[0].prog), (0, 0));
        assert_eq!(list[0].params, a);
        assert_eq!((list[1].bank, list[1].prog), (2, 127));
        assert_eq!(list[1].params, b);
        assert!(parse_programs(&[]).is_empty());
        assert!(parse_programs(&[0xF0, 0xF7]).is_empty());
        // Another device's dump is not ours.
        let mut other = dump(0, 0, &a);
        other[2] = 0x21;
        assert!(parse_programs(&other).is_empty());
    }

    /// A program name message: command 0x11, bank, program, 16 ASCII characters.
    fn name_message(bank: u8, prog: u8, name: &str) -> Vec<u8> {
        let mut text = [b' '; 16];
        for (t, c) in text.iter_mut().zip(name.bytes()) {
            *t = c;
        }
        [
            &[0xF0, 0x01, 0x20, 0x01, 0x11, bank, prog][..],
            &text,
            &[0xF7],
        ]
        .concat()
    }

    #[test]
    fn program_files_give_names_from_their_name_messages() {
        let a = table::init_program();
        let mut b = a;
        b[0] = 9;
        let bytes = [
            name_message(0, 0, "Big Sawz"),
            dump(0, 0, &a),
            dump(0, 1, &b),
            // A name for a slot with no dump, and a blank name, change nothing.
            name_message(3, 3, "Orphan"),
            name_message(0, 1, ""),
        ]
        .concat();
        let list = parse_programs(&bytes);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].name.as_deref(), Some("Big Sawz"));
        assert_eq!(list[1].name, None);
        // Names may come after the dumps; control bytes read as blanks and are trimmed.
        let bytes = [dump(1, 5, &a), name_message(1, 5, "Pad\u{7}\u{1}")].concat();
        assert_eq!(parse_programs(&bytes)[0].name.as_deref(), Some("Pad"));
        assert_eq!(
            program_name_text(b"  Sync Lead     "),
            Some("Sync Lead".into())
        );
        assert_eq!(program_name_text(b"                "), None);
    }

    #[test]
    fn programs_with_names_show_them_over_their_description() {
        let mut h = Harness::new();
        let t = h.show(Page::Programs);
        let name = find(&t, "Glass Bells");
        // The named row puts its description just under the name.
        let under = t
            .iter()
            .find(|d| {
                d.text == "ANALOG"
                    && (d.rect.min.x - name.rect.min.x).abs() < 1.0
                    && d.rect.min.y > name.rect.min.y
                    && d.rect.min.y < name.rect.max.y + 10.0
            })
            .expect("description under the name");
        assert!(under.rect.min.y >= name.rect.max.y);
        assert!(under.rect.height() < name.rect.height());
        // HOME shows the loaded program's name as its title.
        h.gui.selected = 1;
        h.gui.loaded = Some(1);
        let t = h.show(Page::Home);
        assert!(has(&t, "Glass Bells"));
        h.gui.loaded = Some(0);
        let t = h.show(Page::Home);
        assert!(has(&t, "FACTORY PROGRAM"));
    }

    fn key(key: egui::Key) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }
    }

    /// The centre of the knob labelled `label`: the value drawn just above the label.
    fn knob_at(texts: &[Drawn], label: &str) -> Pos2 {
        let l = find(texts, label).rect;
        texts
            .iter()
            .filter(|d| (d.rect.center().x - l.center().x).abs() < 2.0 && d.rect.max.y < l.min.y)
            .max_by(|a, b| a.rect.center().y.total_cmp(&b.rect.center().y))
            .expect("a value above the label")
            .rect
            .center()
    }

    #[test]
    fn the_analyzer_shows_the_output_and_taps_it_only_while_showing() {
        let mut h = Harness::new();
        h.show(Page::Home);
        assert!(!h.shared.tap.on.load(Ordering::Relaxed));
        h.show(Page::Analyzer);
        assert!(h.shared.tap.on.load(Ordering::Relaxed));
        // A 1 kHz tone at half scale, left only.
        for i in 0..16_384 {
            let v = 0.5 * (std::f32::consts::TAU * 1000.0 * i as f32 / 48_000.0).sin();
            h.shared.tap.push(v, 0.0);
        }
        let t = h.settle();
        assert!(
            has(&t, "1.0K"),
            "the strongest frequency is marked: {:?}",
            strings(&t)
        );
        assert!(has(&t, "-9.0 DB"), "left reads the tone's RMS");
        assert!(has(&t, "-INF DB"), "right is silent");
        // RIGHT alone shows no tone.
        let t = h.click_text("R");
        assert!(!has(&t, "1.0K"));
        h.show(Page::Fx);
        assert!(!h.shared.tap.on.load(Ordering::Relaxed));
    }

    #[test]
    fn double_clicking_a_knob_types_its_value() {
        let mut h = Harness::new();
        let t = h.show(Page::Filter);
        let at = knob_at(&t, "RESO");
        let t = h.double_click(at);
        // The double-click itself changes nothing; the field shows the value to replace.
        assert_eq!(h.sets(), [] as [(usize, i32); 0]);
        assert!(has(&t, &format_param(22, h.params.values[22].value())));
        h.type_enter("42");
        assert_eq!(h.sets(), [(22, 42)]);
        // Past the end of the range the nearest value is taken.
        h.host.sets.lock().unwrap().clear();
        h.double_click(at);
        h.type_enter("1000");
        assert_eq!(h.sets(), [(22, 100)]);
    }

    #[test]
    fn typed_text_that_picks_nothing_keeps_the_field_and_escape_leaves_the_value() {
        let mut h = Harness::new();
        let t = h.show(Page::Filter);
        let at = knob_at(&t, "RESO");
        h.double_click(at);
        let t = h.type_enter("loud");
        assert_eq!(h.sets(), [] as [(usize, i32); 0]);
        assert!(has(&t, "loud"), "the field stays with the text");
        h.frame(vec![key(egui::Key::Escape)]);
        let t = h.settle();
        assert!(!has(&t, "loud"));
        assert_eq!(h.sets(), [] as [(usize, i32); 0]);
    }

    #[test]
    fn alt_clicking_a_knob_returns_it_to_the_program() {
        let mut h = Harness::new();
        let t = h.show(Page::Filter);
        let at = knob_at(&t, "RESO");
        h.gui.reference[22] = 10;
        h.click(at);
        assert_eq!(
            h.sets(),
            [] as [(usize, i32); 0],
            "a plain click changes nothing"
        );
        h.alt_click(at);
        assert_eq!(h.sets(), [(22, 10)]);
    }

    #[test]
    fn double_clicking_a_list_value_types_a_name() {
        let mut h = Harness::new();
        let t = h.show(Page::Amp);
        // The value between the first stepper's arrows.
        let right = find(&t, "›").rect;
        let at = t
            .iter()
            .filter(|d| {
                (d.rect.center().y - right.center().y).abs() < 4.0 && d.rect.max.x < right.min.x
            })
            .max_by(|a, b| a.rect.max.x.total_cmp(&b.rect.max.x))
            .expect("the stepper's value")
            .rect
            .center();
        h.double_click(at);
        // The list a single click opens stays closed under the field.
        let wanted = table::format(Fmt::ModDest, 5);
        let t = h.type_enter(&wanted.to_lowercase());
        let sets = h.sets();
        assert_eq!(sets.len(), 1, "{sets:?}");
        assert_eq!(fmt_of(sets[0].0), Fmt::ModDest);
        assert_eq!(sets[0].1, 5);
        assert!(!has(&t, &table::format(Fmt::ModDest, 40)), "no list open");
    }

    #[test]
    fn double_clicking_a_step_types_its_value() {
        let mut h = Harness::new();
        h.show(Page::Seq);
        let w = (W - 96.0) / 16.0;
        let at = pos2(48.0 + w / 2.0, 200.0 + 150.0);
        h.double_click(at);
        h.host.sets.lock().unwrap().clear();
        h.type_enter("77");
        assert_eq!(h.sets(), [(128, 77)]);
        h.host.sets.lock().unwrap().clear();
        h.double_click(at);
        h.host.sets.lock().unwrap().clear();
        h.type_enter("off");
        assert_eq!(h.sets(), [(128, i32::from(table::STEP_REST))]);
    }

    #[test]
    fn double_clicking_the_voice_spread_types_a_percentage() {
        let mut h = Harness::new();
        h.params.set_polyphony(PolyphonyMode::X4);
        let t = h.show(Page::Setup);
        let at = find(&t, "VOICE SPREAD*").rect.center();
        let readout = t
            .iter()
            .find(|d| d.text.ends_with('%') && (d.rect.center().y - at.y).abs() < 12.0)
            .expect("the spread readout")
            .rect
            .center();
        h.double_click(readout);
        h.type_enter("35%");
        assert_eq!(h.params.voice_spread(), 35);
    }

    #[test]
    fn renaming_a_program_keeps_the_name_on_this_machine() {
        let mut h = Harness::new();
        h.show(Page::Programs);
        let params = h.gui.factory.as_ref().unwrap()[0].params;
        h.click_text("RENAME");
        let t = h.settle();
        assert!(has(&t, "SAVE NAME") && has(&t, "CANCEL"));
        h.frame(vec![egui::Event::Text("  Warm Pad".into())]);
        h.frame(vec![key(egui::Key::Enter)]);
        let t = h.settle();
        assert_eq!(h.params.settings().program_name(&params), Some("Warm Pad"));
        assert!(has(&t, "Warm Pad"));
        assert!(has(&t, "RENAME") && has(&t, "CLEAR NAME"));
        // A name is a setting that needs no restart; it is saved with the settings.
        assert!(h.controls().is_empty());
        let saved = crate::settings::Settings::load();
        assert_eq!(saved.program_name(&params), Some("Warm Pad"));
        // CLEAR NAME goes back to the description.
        h.click_text("CLEAR NAME");
        let t = h.settle();
        assert_eq!(h.params.settings().program_name(&params), None);
        assert!(!has(&t, "Warm Pad"));
        assert!(!has(&t, "CLEAR NAME"));
        // A user name replaces the file's name, and Escape abandons an edit.
        h.gui.selected = 1;
        h.click_text("RENAME");
        h.settle();
        h.frame(vec![egui::Event::Text("X".into())]);
        h.frame(vec![key(egui::Key::Escape)]);
        let t = h.settle();
        assert!(has(&t, "Glass Bells") && has(&t, "RENAME"));
        let named = h.gui.factory.as_ref().unwrap()[1].params;
        assert_eq!(h.params.settings().program_name(&named), None);
    }

    #[test]
    fn sequencer_destinations_pick_from_a_list() {
        let mut h = Harness::new();
        let n = 56;
        let (lo, hi) = range(n);
        let shown = |h: &Harness| format_param(n, h.params.values[n].value());
        let t = h.show(Page::Seq);
        let closed = t.len();
        // Clicking the value opens every choice.
        let at = find(&t, &shown(&h)).rect.center();
        h.click(at);
        let t = h.settle();
        let all: Vec<String> = (i32::from(lo)..=i32::from(hi))
            .map(|v| format_param(n, v))
            .collect();
        for label in &all {
            assert!(has(&t, label), "{label}");
        }
        assert!(t.len() >= closed + all.len());
        // Picking one sets the parameter and closes the list.
        let pick = i32::from(hi) - 2;
        let target = t
            .iter()
            .rfind(|d| d.text == format_param(n, pick))
            .expect("listed")
            .rect
            .center();
        h.click(target);
        assert_eq!(h.sets().last(), Some(&(n, pick)));
        assert_eq!(h.settle().len(), closed);
        // Escape and a click elsewhere close it without a change.
        for close in [vec![key(egui::Key::Escape)], vec![]] {
            let at = find(&h.settle(), &shown(&h)).rect.center();
            h.click(at);
            assert!(h.settle().len() > closed);
            let before = h.sets().len();
            if close.is_empty() {
                h.click(pos2(W - 30.0, H - 140.0));
            } else {
                h.frame(close);
            }
            assert_eq!(h.settle().len(), closed);
            assert_eq!(h.sets().len(), before);
        }
    }

    #[test]
    fn header_transpose_opens_a_choice_list_and_picks() {
        let mut h = Harness::new();
        let t = h.show(Page::Home);
        let closed = t.len();
        // Clicking the TRANS header readout opens every transpose value (OFF, -36..=+36).
        let at = find(&t, "TRANS").rect.center();
        h.click(at);
        let t = h.settle();
        for label in ["OFF", "-36", "-24", "0", "+12", "+36"] {
            assert!(has(&t, label), "{label}");
        }
        assert!(t.len() >= closed + 74);
        // Picking +12 sets parameter 55 to 49 and closes the list.
        let target = t
            .iter()
            .rfind(|d| d.text == "+12")
            .expect("listed")
            .rect
            .center();
        h.click(target);
        assert_eq!(h.sets().last(), Some(&(55, 49)));
        assert_eq!(h.settle().len(), closed);
    }

    #[test]
    fn header_init_resets_the_patch_and_records_undo() {
        let mut modified = table::init_program();
        modified[16] = 41;
        let shared = engine::shared();
        let params = Arc::new(BlueboxParams::with_program(&shared, &modified));
        let ctx = egui::Context::default();
        setup(&ctx);
        let mut gui = Gui::new(params.clone(), shared.clone());
        gui.factory = Some(factory());
        gui.loaded = Some(1);
        gui.reference = modified;
        let mut h = Harness {
            gui,
            ctx,
            host: Recorder::default(),
            time: 0.0,
            mods: egui::Modifiers::NONE,
            params,
            shared,
        };
        h.gui.page = Page::Osc;
        h.click_text("INIT");
        let init = table::init_program();
        assert_eq!(h.sets(), [(16, i32::from(init[16]))]);
        assert_eq!(h.gui.loaded, None);
        assert_eq!(h.gui.reference, init);
        assert_eq!(h.gui.hist.len(), 1);
        assert_eq!(h.gui.hist[0].0[16], 41);
    }

    #[test]
    fn osc_3_and_4_show_math_osc_waveform_when_enabled() {
        let mut h = Harness::new();
        for osc in [2usize, 3] {
            h.gui.osc = osc;
            let t = h.show(Page::Osc);
            assert!(
                !has(&t, "WAVESHAPE 1"),
                "osc {} should plot math-osc curve",
                osc + 1
            );
            assert!(
                t.iter().any(|d| d.text.contains("MATH OSC · CLASSIC")),
                "osc {} subtitle should show math family",
                osc + 1
            );
        }
        // With MATH OSC off (stock mode), the placeholder label is shown.
        h.click_text("MATH OSC*");
        let t = h.settle();
        assert!(has(&t, "WAVESHAPE 1"));
    }

    #[test]
    fn mod_page_sources_and_destinations_open_choice_lists() {
        type PickerCase = (usize, i32, &'static str, fn(&Drawn) -> bool);
        let mut h = Harness::new();
        let t = h.show(Page::Mod);
        let closed = t.len();
        // Locate pickers by their drawn "OFF" labels: LFO 1 dest (y ≈ 440),
        // Mod 1 source (x < 250, y ≈ 590), Mod 1 dest (x in 400..650, y ≈ 590),
        // and Ext Peak dest (x > 800, y ≈ 590).
        let cases: &[PickerCase] = &[
            (43, 20, "FILTER CUTOFF", |d| {
                d.text == "OFF" && (d.rect.center().y - 440.0).abs() < 20.0
            }),
            (85, 25, "OSC 1*", |d| {
                d.text == "OFF"
                    && d.rect.center().x < 250.0
                    && (d.rect.center().y - 590.0).abs() < 20.0
            }),
            (90, 26, "OSC 2*", |d| {
                d.text == "OFF"
                    && d.rect.center().x < 250.0
                    && (d.rect.center().y - 634.0).abs() < 20.0
            }),
            (87, 22, "RESONANCE", |d| {
                d.text == "OFF"
                    && (400.0..650.0).contains(&d.rect.center().x)
                    && (d.rect.center().y - 590.0).abs() < 20.0
            }),
            (115, 24, "VCA", |d| {
                d.text == "OFF"
                    && d.rect.center().x > 800.0
                    && (d.rect.center().y - 590.0).abs() < 20.0
            }),
        ];
        for &(param, value, choice, pred) in cases {
            let t = h.settle();
            let at = t
                .iter()
                .find(|d| pred(d))
                .expect("picker value")
                .rect
                .center();
            h.click(at);
            let open = h.settle();
            assert!(open.len() > closed, "picker {param} did not open");
            let target = open
                .iter()
                .rfind(|d| d.text == choice)
                .expect("choice listed")
                .rect
                .center();
            h.click(target);
            assert_eq!(h.sets().last(), Some(&(param, value)));
            assert_eq!(h.settle().len(), closed);
        }
    }

    #[test]
    fn the_random_generator_is_xorshift() {
        let mut r = Rng(1);
        assert_eq!(r.next(), 1_082_269_761);
        assert_eq!(r.next(), 1_152_992_998_833_853_505);
        let mut r = Rng(0x9E37_79B9);
        for _ in 0..1000 {
            let u = r.unit();
            assert!((0.0..1.0).contains(&u));
            let v = r.range(-3, 5);
            assert!((-3..=5).contains(&v));
            assert_eq!(r.range(7, 7), 7);
        }
        // Seeds are odd, so never the stuck all-zero state.
        assert_eq!(Rng::new().0 & 1, 1);
    }

    #[test]
    fn the_random_generator_reaches_every_value_of_a_range() {
        let mut r = Rng(12345);
        let mut seen = [false; 6];
        for _ in 0..200 {
            seen[usize::try_from(r.range(0, 5)).unwrap()] = true;
        }
        assert!(seen.iter().all(|s| *s));
    }

    #[test]
    fn paths_under_home_are_shown_with_a_tilde() {
        let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
            return;
        };
        assert_eq!(shown(&home.join("a/b.syx")), "~/a/b.syx");
        assert_eq!(shown(std::path::Path::new("/elsewhere/x")), "/elsewhere/x");
    }

    #[test]
    fn exporting_writes_a_program_dump_into_the_data_folder() {
        let data = crate::settings::data_dir().unwrap();
        let _ = std::fs::remove_dir_all(&data);
        let p = table::init_program();
        let line = export_syx(&p);
        assert!(line.starts_with("WROTE "), "{line}");
        let files: Vec<PathBuf> = std::fs::read_dir(data.join("exports"))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        assert_eq!(files.len(), 1);
        let name = files[0].file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("bluebox-"), "{name}");
        assert_eq!(files[0].extension().unwrap(), "syx");
        assert!(line.ends_with(&name), "{line}");
        assert_eq!(
            std::fs::read(&files[0]).unwrap(),
            engine::program_message(&p)
        );
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn exporting_reports_a_failure() {
        let data = crate::settings::data_dir().unwrap();
        let _ = std::fs::remove_dir_all(&data);
        std::fs::create_dir_all(&data).unwrap();
        // A file where the exports folder goes.
        std::fs::write(data.join("exports"), b"").unwrap();
        let line = export_syx(&table::init_program());
        assert!(line.starts_with("EXPORT FAILED: "), "{line}");
        std::fs::remove_dir_all(&data).unwrap();
    }

    // ------------------------------------------------------------ rendering

    /// The texts that do not depend on this machine (the data folder path and whether the
    /// user's OS files were found).
    fn stable(texts: &[Drawn]) -> Vec<&str> {
        texts
            .iter()
            .map(|t| t.text.as_str())
            .filter(|t| {
                !t.contains("bluebox-test-data")
                    && *t != "OS FILES NOT FOUND"
                    && !t.starts_with("FOUND IN ")
            })
            .collect()
    }

    #[test]
    fn every_page_draws_the_header_and_the_tabs() {
        let mut h = Harness::new();
        for (page, _) in PAGES {
            let t = h.show(page);
            for label in [
                "BLUEBOX",
                "PROG",
                "BPM",
                "TRANS",
                "IDLE",
                "INIT",
                "SEQ START",
                "TZFM*",
                "PANIC",
            ] {
                assert!(has(&t, label), "{label}");
            }
            for (_, name) in PAGES {
                assert!(has(&t, name), "{name}");
            }
            // The header sits in its row; the tabs along the bottom.
            assert!(find(&t, "PANIC").rect.center().y < HEADER);
            assert!(find(&t, "SETUP").rect.center().y > H - 80.0);
        }
    }

    #[test]
    fn page_contents_are_unchanged() {
        // Every label and value each page draws for the init program, in drawing order.
        let mut h = Harness::new();
        let want: [(&str, u64); 10] = PAGE_FINGERPRINTS;
        let mut changed = Vec::new();
        for ((page, name), (want_name, want_fp)) in PAGES.into_iter().zip(want) {
            assert_eq!(name, want_name);
            let t = h.show(page);
            let joined = stable(&t).join("|");
            let got = fnv(&joined);
            if got != want_fp {
                changed.push(format!("{name} {got}: {joined}"));
            }
        }
        assert!(changed.is_empty(), "{}", changed.join("\n"));
    }

    const PAGE_FINGERPRINTS: [(&str, u64); 10] = [
        ("HOME", 16_554_622_917_253_464_443),
        ("PROGRAMS", 9_699_524_765_340_817_138),
        ("OSC", 14_343_399_544_642_603_278),
        ("FILTER", 8_606_121_865_692_671_033),
        ("AMP", 5_600_944_838_210_175_050),
        ("MOD", 5_831_904_885_137_687_818),
        ("SEQ", 14_702_662_313_772_070_894),
        ("FX", 5_740_002_900_683_800_343),
        ("ANALYZER", 4_048_700_999_123_463_479),
        ("SETUP", 5_252_225_689_900_470_307),
    ];

    #[test]
    fn the_layout_is_unchanged() {
        // Where the fixed chrome lands on the design grid.
        let mut h = Harness::new();
        let t = h.show(Page::Home);
        let at = |label: &str| {
            let r = find(&t, label).rect;
            (r.left().round(), r.center().y.round())
        };
        assert_eq!(at("BLUEBOX"), (40.0, 30.0));
        assert!((at("PANIC").1 - (30.0 + (13.0 * CAP_DROP).round())).abs() < 1e-4);
        let step = (W - 96.0) / PAGES.len() as f32;
        for (i, (_, name)) in PAGES.iter().enumerate() {
            let r = find(&t, name);
            let r = t
                .iter()
                .rfind(|d| d.text == *name)
                .map_or(r.rect, |d| d.rect);
            assert!(
                (r.center().x - (48.0 + step * (i as f32 + 0.5))).abs() < 0.5,
                "{name}"
            );
            assert!((r.center().y - (H - 36.0)).abs() < 0.5, "{name}");
        }
    }

    #[test]
    fn every_page_renders_at_every_scale_and_display() {
        let shared = engine::shared();
        let params = Arc::new(BlueboxParams::new(&shared));
        let mut snap = snapshot::Snapshot::new(params, shared);
        for window in [
            crate::scale::size_for(crate::scale::MIN_SCALE),
            crate::params::EDITOR_SIZE,
            crate::scale::size_for(crate::scale::MAX_SCALE),
            (1000, 500),
        ] {
            for ppp in [1.0, 2.0] {
                for (page, (_, name)) in PAGES.iter().enumerate() {
                    let out = snap.render(page, window, ppp);
                    let mut texts = Vec::new();
                    for s in &out.shapes {
                        texts_in(&s.shape, &mut texts);
                    }
                    assert!(has(&texts, name), "{page} {window:?}");
                    assert!(out.shapes.len() > 50, "{page} {window:?}");
                    // The zoom follows the saved editor size, which the host's window
                    // follows; the snapshot only lays out the window's points.
                    let zoom = crate::scale::fit(crate::params::EDITOR_SIZE);
                    assert!((snap.ctx.zoom_factor() - zoom).abs() < 1e-4);
                    assert!((out.pixels_per_point - ppp * zoom).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn the_header_shows_the_engine_state() {
        let mut h = Harness::new();
        for (status, line) in [
            (Status::Idle, "IDLE"),
            (Status::Booting, "BOOTING"),
            (Status::Running, "RUNNING · 1.23× RT"),
            (Status::Failed, "OS FILES DID NOT LOAD"),
            (Status::NoFirmware, "NO OS FILES · SEE SETUP"),
        ] {
            h.shared.set_status(status);
            h.shared.speed_milli.store(1234, Ordering::Relaxed);
            let t = h.show(Page::Home);
            assert!(has(&t, line), "{line}: {:?}", strings(&t));
        }
    }

    #[test]
    fn without_os_files_every_page_but_setup_asks_for_them() {
        let mut h = Harness::new();
        h.shared.set_status(Status::NoFirmware);
        for (page, name) in PAGES {
            let t = h.show(page);
            let prompt = has(&t, "OS FILES NEEDED");
            assert_eq!(prompt, page != Page::Setup, "{name}");
            if prompt {
                assert!(has(&t, "CHOOSE OS FILES…"));
                assert!(t.iter().any(|d| d.text.starts_with("DATA FOLDER: ")));
            }
        }
        h.gui.import_msg = Some("STILL MISSING: DSP OS (.SYX)".into());
        let t = h.show(Page::Home);
        assert!(has(&t, "STILL MISSING: DSP OS (.SYX)"));
    }

    #[test]
    fn a_loaded_factory_program_shows_its_bank_and_number() {
        let mut h = Harness::new();
        h.gui.loaded = Some(2);
        let t = h.show(Page::Home);
        assert!(has(&t, "2·003"), "{:?}", strings(&t));
        assert!(has(&t, "BANK 2"));
        assert!(has(&t, "003"));
        assert!(has(&t, "FACTORY PROGRAM"));
    }

    #[test]
    fn a_running_sequencer_shows_stop() {
        let mut h = Harness::new();
        h.shared.seq_running.store(true, Ordering::Relaxed);
        let t = h.show(Page::Home);
        assert!(has(&t, "SEQ STOP") && !has(&t, "SEQ START"));
    }

    // ------------------------------------------------------------ interaction

    #[test]
    fn clicking_a_tab_shows_its_page() {
        let mut h = Harness::new();
        for (page, name) in PAGES.iter().rev() {
            // The tab label is the last text with the name (pages may use the word too).
            let t = h.settle();
            let at = t.iter().rfind(|d| d.text == *name).unwrap().rect.center();
            h.click(at);
            assert!(h.gui.page == *page, "{name}");
        }
    }

    #[test]
    fn header_buttons_send_their_controls() {
        let mut h = Harness::new();
        h.click_text("PANIC");
        assert!(matches!(h.controls()[..], [Control::Panic]));
        h.click_text("SEQ START");
        assert!(matches!(h.controls()[..], [Control::StartStop]));
        assert_eq!(h.sets(), [] as [(usize, i32); 0]);
    }

    #[test]
    fn the_tzfm_switch_saves_the_setting_and_restarts() {
        let mut h = Harness::new();
        let data = crate::settings::data_dir().unwrap();
        let _ = std::fs::remove_dir_all(&data);
        h.click_text("TZFM*");
        match &h.controls()[..] {
            [Control::Restart(s)] => assert!(!s.tzfm),
            other => panic!("{other:?}"),
        }
        assert!(!h.params.settings().tzfm);
        assert!(!Settings::load().tzfm);
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn the_vca_gate_and_host_clock_switch_without_a_restart() {
        let mut h = Harness::new();
        let data = crate::settings::data_dir().unwrap();
        h.gui.page = Page::Setup;
        h.click_text("ZERO-CROSS");
        assert!(matches!(
            h.controls()[..],
            [Control::Gate(GateMode::ZeroCross)]
        ));
        assert_eq!(h.params.settings().gate, GateMode::ZeroCross);
        let texts = h.settle();
        let host_clock_y = find(&texts, "HOST CLOCK").rect.center().y;
        let off = texts
            .iter()
            .find(|d| d.text == "OFF" && (d.rect.center().y - host_clock_y).abs() < 14.0)
            .expect("HOST CLOCK OFF")
            .rect
            .center();
        h.click(off);
        assert!(matches!(
            h.controls()[..],
            [Control::Main(engine::MAIN_MIDI_CLOCK, 0)]
        ));
        assert!(!h.shared.host_sync.load(Ordering::Relaxed));
        assert_eq!(
            Settings::load(),
            Settings {
                gate: GateMode::ZeroCross,
                host_sync: false,
                ..Settings::default()
            }
        );
        h.click_text("SYNC");
        assert!(matches!(
            h.controls()[..],
            [Control::Main(engine::MAIN_MIDI_CLOCK, 2)]
        ));
        assert!(h.shared.host_sync.load(Ordering::Relaxed));
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn bg3d_settings_switch_without_a_restart() {
        let mut h = Harness::new();
        let data = crate::settings::data_dir().unwrap();
        h.gui.page = Page::Setup;
        assert!(h.params.settings().bg_animation);

        let texts = h.settle();
        let anim_y = find(&texts, "3D ANIMATION").rect.center().y;
        let anim_off = texts
            .iter()
            .find(|d| d.text == "OFF" && (d.rect.center().y - anim_y).abs() < 14.0)
            .expect("3D ANIMATION OFF")
            .rect
            .center();
        h.click(anim_off);
        assert!(h.controls().is_empty(), "3D animation switches live");
        assert!(!h.params.settings().bg_animation);
        assert!(!h.gui.bg3d.is_visible());
        assert!(!h.gui.bg3d.needs_repaint());

        let anim_on = texts
            .iter()
            .find(|d| d.text == "ON" && (d.rect.center().y - anim_y).abs() < 14.0)
            .expect("3D ANIMATION ON")
            .rect
            .center();
        h.click(anim_on);
        assert!(h.params.settings().bg_animation);
        assert!(h.gui.bg3d.needs_repaint());

        // Switching POLYPHONY to 4x or 8x is per-instance (saved with project, not global
        // settings) and reveals the per-project VOICE SPREAD slider.
        assert!(!has(&texts, "VOICE SPREAD*"));
        let poly_y = find(&texts, "POLYPHONY*").rect.center().y;
        let poly_4x = texts
            .iter()
            .find(|d| d.text == "4×" && (d.rect.center().y - poly_y).abs() < 14.0)
            .expect("POLYPHONY 4×")
            .rect
            .center();
        h.click(poly_4x);
        assert_eq!(h.params.polyphony(), PolyphonyMode::X4);
        assert!(matches!(
            h.controls()[..],
            [Control::Polyphony(PolyphonyMode::X4)]
        ));

        let poly_texts = h.settle();
        let spread_y = find(&poly_texts, "VOICE SPREAD*").rect.center().y;
        assert!(has(&poly_texts, "0%"));
        // Click halfway along the VOICE SPREAD track (x = 300..520 -> midpoint 410 = 50%).
        h.click(pos2(410.0, spread_y));
        assert!(h.controls().is_empty(), "voice spread updates live");
        assert_eq!(h.params.voice_spread(), 50);
        assert_eq!(h.shared.voice_spread(), 50);
        assert!(has(&h.settle(), "50%"));

        let poly_8x = poly_texts
            .iter()
            .find(|d| d.text == "8×" && (d.rect.center().y - poly_y).abs() < 14.0)
            .expect("POLYPHONY 8×")
            .rect
            .center();
        h.click(poly_8x);
        assert_eq!(h.params.polyphony(), PolyphonyMode::X8);
        assert!(matches!(
            h.controls()[..],
            [Control::Polyphony(PolyphonyMode::X8)]
        ));

        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn oversampling_defaults_to_2x_realtime_16x_offline_and_saves() {
        let mut h = Harness::new();
        let data = crate::settings::data_dir().unwrap();
        let _ = std::fs::remove_dir_all(&data);
        h.gui.page = Page::Setup;
        assert_eq!(h.params.settings().oversampling, OversamplingMode::X2);
        assert_eq!(
            h.params.settings().offline_oversampling,
            OversamplingMode::X16
        );
        // First "8×" is REALTIME OS: restarts the board immediately.
        h.click_text("8×");
        match &h.controls()[..] {
            [Control::Restart(s)] => assert_eq!(s.oversampling, OversamplingMode::X8),
            other => panic!("{other:?}"),
        }
        assert_eq!(h.params.settings().oversampling, OversamplingMode::X8);
        assert_eq!(Settings::load().oversampling, OversamplingMode::X8);
        h.click_text("16×");
        match &h.controls()[..] {
            [Control::Restart(s)] => assert_eq!(s.oversampling, OversamplingMode::X16),
            other => panic!("{other:?}"),
        }
        assert_eq!(Settings::load().oversampling, OversamplingMode::X16);
        // OFFLINE OS "8×": updates shared/settings without restarting realtime playback.
        let texts = h.settle();
        let off_y = find(&texts, "OFFLINE OS*").rect.center().y;
        let off_8x = texts
            .iter()
            .find(|d| d.text == "8×" && (d.rect.center().y - off_y).abs() < 14.0)
            .expect("OFFLINE OS 8×")
            .rect
            .center();
        h.click(off_8x);
        assert!(h.controls().is_empty());
        assert_eq!(
            h.params.settings().offline_oversampling,
            OversamplingMode::X8
        );
        assert_eq!(Settings::load().offline_oversampling, OversamplingMode::X8);
        assert_eq!(h.shared.desired_oversampling(true), OversamplingMode::X8);
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn offline_oscillators_default_to_standard_and_switch_to_reference_without_restart() {
        let mut h = Harness::new();
        let data = crate::settings::data_dir().unwrap();
        let _ = std::fs::remove_dir_all(&data);
        h.gui.page = Page::Setup;
        assert_eq!(
            h.params.settings().offline_oscillators,
            OscillatorQuality::Standard
        );
        let texts = h.settle();
        let y = find(&texts, "OFFLINE OSC*").rect.center().y;
        let reference = find(&texts, "REFERENCE").rect.center();
        assert!(
            (reference.y - y).abs() < 14.0,
            "REFERENCE sits on the OFFLINE OSC row"
        );
        h.click(reference);
        // Offline only: realtime playback goes on without a restart.
        assert!(h.controls().is_empty());
        assert_eq!(
            h.params.settings().offline_oscillators,
            OscillatorQuality::Reference
        );
        assert_eq!(
            Settings::load().offline_oscillators,
            OscillatorQuality::Reference
        );
        assert_eq!(
            h.shared.desired_oscillators(true),
            OscillatorQuality::Reference
        );
        assert_eq!(
            h.shared.desired_oscillators(false),
            OscillatorQuality::Standard
        );
        h.click_text("STANDARD");
        assert_eq!(
            h.params.settings().offline_oscillators,
            OscillatorQuality::Standard
        );
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn dsp_fx_defaults_to_stock_and_restarts_on_toggle() {
        let mut h = Harness::new();
        let data = crate::settings::data_dir().unwrap();
        let _ = std::fs::remove_dir_all(&data);
        h.gui.page = Page::Setup;
        assert!(!h.params.settings().hq_dsp_fx);

        let texts = h.settle();
        let fx_y = find(&texts, "DSP FX*").rect.center().y;
        let hq = texts
            .iter()
            .find(|d| d.text == "HQ" && (d.rect.center().y - fx_y).abs() < 14.0)
            .expect("DSP FX HQ")
            .rect
            .center();
        h.click(hq);
        match &h.controls()[..] {
            [Control::Restart(s)] => assert!(s.hq_dsp_fx),
            other => panic!("{other:?}"),
        }
        assert!(h.params.settings().hq_dsp_fx);
        assert!(Settings::load().hq_dsp_fx);

        let stock = texts
            .iter()
            .find(|d| d.text == "STOCK" && (d.rect.center().y - fx_y).abs() < 14.0)
            .expect("DSP FX STOCK")
            .rect
            .center();
        h.click(stock);
        match &h.controls()[..] {
            [Control::Restart(s)] => assert!(!s.hq_dsp_fx),
            other => panic!("{other:?}"),
        }
        assert!(!h.params.settings().hq_dsp_fx);
        assert!(!Settings::load().hq_dsp_fx);
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn the_seq_mode_switches_without_a_restart_and_stays_out_of_the_settings() {
        let mut h = Harness::new();
        let data = crate::settings::data_dir().unwrap();
        h.gui.page = Page::Seq;
        let texts = h.settle();
        // Click the SEQ selector's "OFF" (the last "OFF" on the page, after DEST's "OFF").
        let off = texts
            .iter()
            .rfind(|d| d.text == "OFF")
            .expect("SEQ OFF")
            .rect
            .center();
        h.click(off);
        assert!(
            h.controls().is_empty(),
            "changing seq_mode does not restart"
        );
        assert_eq!(h.shared.seq_mode(), SeqMode::Disabled);
        assert_eq!(h.params.seq_mode(), SeqMode::Disabled);

        h.click_text("ON");
        assert!(h.controls().is_empty());
        assert_eq!(h.shared.seq_mode(), SeqMode::Enabled);
        assert_eq!(h.params.seq_mode(), SeqMode::Enabled);

        h.click_text("NOTE");
        assert!(h.controls().is_empty());
        assert_eq!(h.shared.seq_mode(), SeqMode::Note);
        assert_eq!(h.params.seq_mode(), SeqMode::Note);
        // It is part of the patch, not of the global settings.
        assert!(!data.join("settings.json").exists());
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn apply_with_the_same_folder_restarts_once() {
        let mut h = Harness::new();
        h.gui.page = Page::Setup;
        h.click_text("APPLY");
        assert!(matches!(h.controls()[..], [Control::Restart(_)]));
    }

    #[test]
    fn apply_with_a_new_folder_restarts_once() {
        let mut h = Harness::new();
        let data = crate::settings::data_dir().unwrap();
        h.gui.page = Page::Setup;
        h.gui.fw_text = "/some/folder".into();
        h.click_text("APPLY");
        let restarts = h
            .controls()
            .iter()
            .filter(|c| matches!(c, Control::Restart(_)))
            .count();
        let _ = std::fs::remove_dir_all(&data);
        assert_eq!(restarts, 1);
    }

    #[test]
    fn loading_a_factory_program_sets_its_parameters() {
        let mut h = Harness::new();
        h.gui.page = Page::Programs;
        h.gui.selected = 1;
        h.click_text("LOAD");
        // Only the parameter that differs from the current (init) program is set.
        assert_eq!(h.sets(), [(16, 41)]);
        assert_eq!(h.gui.loaded, Some(1));
        assert_eq!(h.gui.reference[16], 41);
    }

    #[test]
    fn stepping_a_parameter_sets_the_next_value() {
        let mut h = Harness::new();
        h.gui.page = Page::Amp;
        h.click_text("›");
        let sets = h.sets();
        assert_eq!(sets.len(), 1, "{sets:?}");
        let (n, v) = sets[0];
        assert_eq!(fmt_of(n), Fmt::ModDest);
        assert_eq!(v, 1);
        // Stepping down from the bottom of the range sets nothing.
        h.host.sets.lock().unwrap().clear();
        h.click_text("‹");
        assert_eq!(h.sets(), [] as [(usize, i32); 0]);
    }

    #[test]
    fn randomising_moves_parameters_within_their_ranges_and_can_be_undone() {
        let mut h = Harness::new();
        h.click_text("RANDOM");
        let sets = h.sets();
        assert_ne!(sets, [] as [(usize, i32); 0]);
        let all = scope_params(0);
        for (n, v) in &sets {
            assert!(all.contains(n), "{n} is outside the ALL scope");
            let (lo, hi) = range(*n);
            assert!((i32::from(lo)..=i32::from(hi)).contains(v), "{n} {v}");
        }
        assert_eq!(h.gui.hist.len(), 1);
        assert_eq!(h.gui.hist[0], (table::init_program(), FilterType::Cem3396));
        assert!(
            h.gui.last.contains(&sets.len().to_string()),
            "{}",
            h.gui.last
        );
    }

    #[test]
    fn filter_type_picker_switches_models_and_draws_every_curve() {
        // Verify analytic plot response is finite and bounded for all 24 (FilterType, four_pole) modes.
        for &ty in &FilterType::ALL {
            for fp in [false, true] {
                assert_ne!(ty.hero_title(fp), "");
                assert_ne!(ty.hero_subtitle(fp), "");
                for i in 0..=40 {
                    let f = 20.0 * 1000f32.powf(i as f32 / 40.0);
                    let db = filter_response_db(ty, fp, f, 1200.0, 70.0);
                    assert!(
                        db.is_finite() && (-54.0..=24.0).contains(&db),
                        "{ty:?} {fp} {db}"
                    );
                }
            }
        }
        let mut h = Harness::new();
        h.gui.page = Page::Filter;
        // Clicking the stepper arrow `›` advances from Cem3396 to CemHighPass.
        h.click_text("›");
        assert_eq!(h.filter_type_sets(), [FilterType::CemHighPass]);
        // Clicking the model label opens the 12-model popup list; picking TRANSISTOR LADDER sets Ladder.
        h.host.sets.lock().unwrap().clear();
        let opened = h.click_text("CEM3396 LP");
        assert!(has(&opened, "TRANSISTOR LADDER"));
        assert!(has(&opened, "SALLEN-KEY DIODE"));
        assert!(has(&opened, "VOCAL FORMANT"));
        let ladder_pos = find(&opened, "TRANSISTOR LADDER").rect.center();
        h.click(ladder_pos);
        assert_eq!(h.filter_type_sets(), [FilterType::Ladder]);
        // Init patch resets a non-default filter type back to CEM3396 and records it in undo history.
        let shared = engine::shared();
        let params = Arc::new(BlueboxParams::with_program_and_filter(
            &shared,
            &table::init_program(),
            FilterType::Ladder,
        ));
        let ctx = egui::Context::default();
        setup(&ctx);
        let mut h2 = Harness {
            gui: Gui::new(params.clone(), shared.clone()),
            ctx,
            host: Recorder::default(),
            time: 0.0,
            mods: egui::Modifiers::NONE,
            params,
            shared,
        };
        h2.click_text("INIT");
        assert_eq!(h2.filter_type_sets(), [FilterType::Cem3396]);
        assert_eq!(h2.gui.hist.len(), 1);
        assert_eq!(h2.gui.hist[0].1, FilterType::Ladder);
        // Undoing from CEM3396 restores Ladder.
        h.gui.page = Page::Home;
        h.gui.hist = h2.gui.hist;
        h.host.sets.lock().unwrap().clear();
        h.click_text("UNDO");
        assert_eq!(h.filter_type_sets(), [FilterType::Ladder]);
    }

    #[test]
    fn scanlines_use_single_cached_texture_quad() {
        fn count_shapes(
            shape: &Shape,
            tex_id: egui::TextureId,
            quads: &mut usize,
            segs: &mut usize,
        ) {
            match shape {
                Shape::Rect(r) if r.fill_texture_id() == tex_id => *quads += 1,
                Shape::Mesh(m) if m.texture_id == tex_id => *quads += 1,
                Shape::LineSegment { .. } => *segs += 1,
                Shape::Vec(v) => v.iter().for_each(|s| count_shapes(s, tex_id, quads, segs)),
                _ => {}
            }
        }

        let mut h = Harness::new();
        h.settle();
        let tex_id = h
            .gui
            .scanline_tex
            .as_ref()
            .expect("scanline texture allocated")
            .id();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W, H))),
            time: Some(1.0),
            ..egui::RawInput::default()
        };
        let ctx = h.ctx.clone();
        let setter = ParamSetter::new(&h.host);
        let out = ctx.run(input, |c| h.gui.frame(c, &setter));
        // The scanline texture should stay cached across frames (no re-upload on frame N+1).
        assert_eq!(h.gui.scanline_tex.as_ref().unwrap().id(), tex_id);
        let mut scanline_quads = 0usize;
        let mut line_segments = 0usize;
        for s in &out.shapes {
            count_shapes(&s.shape, tex_id, &mut scanline_quads, &mut line_segments);
        }
        assert_eq!(scanline_quads, 1, "scanlines drawn as 1 tiled quad");
        assert!(
            line_segments < 50,
            "no per-row CPU scanline segments (found {line_segments})"
        );
    }

    #[test]
    fn idle_bg3d_throttles_to_30fps_and_interaction_runs_full_rate() {
        let mut h = Harness::new();
        // Converge initial bg3d parameter smoothing so it is idle.
        h.settle();
        for _ in 0..300 {
            h.gui.bg3d.step(0.016);
        }
        assert!(!h.gui.bg3d.is_transitioning());
        h.gui.last_interaction = None;

        let run_frame = |h: &mut Harness, events: Vec<egui::Event>| -> Duration {
            h.time += 0.05;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W, H))),
                time: Some(h.time),
                predicted_dt: 0.0,
                events,
                ..egui::RawInput::default()
            };
            let ctx = h.ctx.clone();
            let setter = ParamSetter::new(&h.host);
            let out = ctx.run(input, |c| h.gui.frame(c, &setter));
            out.viewport_output[&egui::ViewportId::ROOT].repaint_delay
        };

        // Let any queued immediate repaint from `settle()` drain before checking steady-state idle.
        let _ = run_frame(&mut h, vec![]);
        let _ = run_frame(&mut h, vec![]);
        let idle_delay = run_frame(&mut h, vec![]);
        assert_eq!(idle_delay, AMBIENT_BG_REPAINT_INTERVAL);

        // Active pointer movement requests immediate full-rate repaint.
        let active_delay = run_frame(&mut h, vec![egui::Event::PointerMoved(pos2(200.0, 200.0))]);
        assert_eq!(active_delay, Duration::ZERO);
    }

    #[test]
    fn filter_curve_is_memoized_until_params_change() {
        let mut h = Harness::new();
        h.show(Page::Filter);
        let (key1, ptr1, len1) = {
            let (k, v) = h
                .gui
                .filter_curve_cache
                .as_ref()
                .expect("filter curve cached");
            (*k, v.as_ptr(), v.len())
        };
        assert_eq!(len1, 297);

        // Next frame with unchanged filter parameters reuses the exact cached buffer.
        h.frame(vec![]);
        let (key2, ptr2) = {
            let (k, v) = h.gui.filter_curve_cache.as_ref().unwrap();
            (*k, v.as_ptr())
        };
        assert_eq!(key1, key2);
        assert_eq!(ptr1, ptr2);

        // Changing cutoff invalidates and updates the cache key.
        let mut prog = h.params.program();
        let next_cut = if prog[16] > 20 {
            prog[16] - 20
        } else {
            prog[16] + 20
        };
        prog[16] = next_cut;
        h.gui.params = Arc::new(BlueboxParams::with_program(&h.shared, &prog));
        h.frame(vec![]);
        let key3 = h.gui.filter_curve_cache.as_ref().unwrap().0;
        assert_ne!(key1, key3);
        assert_eq!(key3.cut, i32::from(next_cut));
    }
}
