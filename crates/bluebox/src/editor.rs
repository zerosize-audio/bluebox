//! The editor: ten screens on Bluebox blue, laid out on a 1280 × 960 design grid that
//! scales with the window.
//!
//! The controls, fonts, colours and metrics are the Zerosize Audio UI kit's (`zerosize_ui`),
//! in its BLUEPRINT skin: knobs, steppers and their choice lists, the modulation sliders,
//! the sequencer steps, envelopes, the signal chains, program rows, fields and meters. What
//! is Bluebox's alone (the header's transpose readout, the analyzer's plots, the filter
//! response, the LFO and delay pictures and the 3D background) is drawn here, from the
//! kit's skin, type scale and metrics.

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
    self, Align2, Color32, CornerRadius, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, pos2, vec2,
};
use nih_plug_egui::{EguiState, create_egui_editor};
use zerosize_ui::metrics::{self, CANVAS_H as H, CANVAS_W as W};
use zerosize_ui::{
    AmountSlider, Backdrop, Button, Capsule, DotGraph, Envelope, Field, Header, Icon, Knob,
    KnobSize, KnobStyle, LevelMeter, Node, NodeState, PopupList, Readout, Scanlines, Segment,
    SignalChain, Skin, Slider, Spread, Step, StepBar, Stepper, TabBar, TableRow, Type, entry, text,
};

use crate::banks::{self, Bank};
use crate::bg3d::{Bg3d, BgParams, BgView, Palette};
use crate::engine::{self, Control, Shared, Status};
use crate::params::BlueboxParams;
use crate::scale;
use crate::settings::{DigitalOsc, GateMode, OversamplingMode, PolyphonyMode, SeqMode, Settings};
use crate::table::{self, Fmt};
use crate::waves::Waves;

/// Bluebox's colours: the kit's blueprint skin. Every colour on screen is one of its roles.
const SKIN: Skin = Skin::BLUEPRINT;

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

fn st(width: f32, color: Color32) -> Stroke {
    Stroke::new(width, color)
}

/// `rect` at the kit's button height, about the same centre.
fn button_rect(rect: Rect) -> Rect {
    Rect::from_center_size(rect.center(), vec2(rect.width(), metrics::BUTTON_H))
}

/// Mono text of the kit's type scale at `size` points, with `tracking`: for the drawings
/// the kit has no widget for (steppers, lists, plots), whose sizes their layouts need.
const fn mono(size: f32, tracking: f32) -> Type {
    Type {
        mono: true,
        size,
        tracking,
    }
}

/// Large sans titles (page names, program names): the kit's title face.
const TITLE: Type = Type::TITLE;
/// Prose: the kit's body face.
const BODY: Type = Type::BODY;

/// Idle ambient 3D background repaint cadence (~30 FPS) when no user input or camera
/// transition is active.
const AMBIENT_BG_REPAINT_INTERVAL: Duration = Duration::from_millis(33);
/// Grace window after pointer/scroll/key input during which repaints remain at full rate.
const INTERACTION_HIGH_FPS_WINDOW: Duration = Duration::from_millis(250);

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

    /// The page's place in the tab bar.
    fn index(self) -> usize {
        PAGES.iter().position(|(p, _)| *p == self).unwrap_or(0)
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

/// What PROGRAMS lists: a bank's programs, or the banks themselves (MANAGE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Listing {
    Programs,
    Banks,
}

/// A program of the library, in the list of all banks' programs one after another.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Program {
    /// Its bank's place in the library.
    bank: usize,
    prog: u8,
    params: [u8; 192],
    /// The name its file gives it, if any.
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
    /// The banks of the library, and their programs (`None`: not read yet).
    banks: Vec<Bank>,
    programs: Option<Vec<Program>>,
    /// How many factory banks were taken out of the library.
    factory_removed: usize,
    /// [`banks::changes`] when the library was read.
    banks_seen: u64,
    /// The bank shown on PROGRAMS, or selected in its bank list.
    bank: usize,
    list_page: usize,
    /// What PROGRAMS lists.
    listing: Listing,
    bank_page: usize,
    /// The bank name being typed (`None`: not renaming).
    bank_renaming: Option<String>,
    /// The bank whose removal waits for an answer.
    bank_removing: Option<banks::Id>,
    /// The instrument's bank (0–3) a bank is exported to, and the bank it was taken from.
    bank_export: (u8, Option<banks::Id>),
    selected: usize,
    loaded: Option<usize>,
    /// The name being typed on PROGRAMS (`None`: not renaming).
    renaming: Option<String>,
    fw_text: String,
    /// The open OS file dialog, polled once per frame.
    pick: Arc<Mutex<Option<PickFuture>>>,
    /// The outcome of the last OS file import.
    import_msg: Option<String>,
    /// The open dialog for `.syx` files to import into the banks, polled once per frame.
    pick_banks: Arc<Mutex<Option<PickFuture>>>,
    /// The outcome of the last import into the banks.
    banks_msg: String,
    /// The imported waves, and the library's count of changes when they were read.
    waves: (Option<u64>, Waves),
    /// Where EXPORT sends the program.
    export_to: ExportTo,
    /// The bank and program (0-based, as on the wire) EXPORT stores into.
    export_slot: (u8, u8),
    /// The listed program `export_slot` was taken from: it follows the selection.
    export_slot_of: Option<usize>,
    /// The open save dialog, polled once per frame, and the export it saves.
    save: Arc<Mutex<Option<SaveFuture>>>,
    pending_export: Option<Export>,
    drag: Option<(usize, f32)>,
    rng: Rng,
    bg3d: Bg3d,
    /// The kit's display scanlines over the background (one cached tiled texture quad).
    scanlines: Scanlines,
    /// Memoized filter frequency response curve points keyed by filter parameters & plot rect.
    filter_curve_cache: Option<(FilterCurveKey, Vec<[f32; 2]>)>,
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
            banks: Vec::new(),
            programs: None,
            factory_removed: 0,
            banks_seen: 0,
            bank: 0,
            list_page: 0,
            listing: Listing::Programs,
            bank_page: 0,
            bank_renaming: None,
            bank_removing: None,
            bank_export: (0, None),
            selected: 0,
            loaded: None,
            renaming: None,
            fw_text,
            pick: Arc::default(),
            import_msg: None,
            pick_banks: Arc::default(),
            banks_msg: String::new(),
            waves: Default::default(),
            export_to: ExportTo::EditBuffer,
            export_slot: (0, 0),
            export_slot_of: None,
            save: Arc::default(),
            pending_export: None,
            drag: None,
            rng: Rng::new(),
            bg3d,
            scanlines: Scanlines::default(),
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
            gui.scanlines = Scanlines::default();
            setup(ctx);
        },
        |ui, setter, gui| gui.frame(ui, setter),
    )
}

/// The kit's fonts and the blueprint skin.
fn setup(ctx: &egui::Context) {
    zerosize_ui::install(ctx, SKIN);
}

/// The key of the typed-value field of parameter `n` (one field is open at a time).
fn entry_key(n: usize) -> egui::Id {
    egui::Id::unique(("value-entry", n))
}

/// The knob size of the kit for a knob laid out with radius `r`.
fn knob_size(r: f32) -> KnobSize {
    if r >= 50.0 {
        KnobSize::Large
    } else if r >= 36.0 {
        KnobSize::Medium
    } else {
        KnobSize::Small
    }
}

/// Lays out `add` in `rect` (left to right, top-aligned), with ids salted by `id`.
fn at<R>(
    ui: &mut egui::Ui,
    rect: Rect,
    id: impl egui::AsIdSalt,
    layout: egui::Layout,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    ui.scope_builder(
        egui::UiBuilder::new()
            .max_rect(rect)
            .id_salt(id)
            .layout(layout),
        add,
    )
    .inner
}

/// `v` within the range of parameter `n`.
fn clamped(n: usize, v: i32) -> i32 {
    let (lo, hi) = range(n);
    v.clamp(i32::from(lo), i32::from(hi))
}

/// Drawing context for one frame.
struct Cx<'a> {
    ui: &'a mut egui::Ui,
    setter: &'a ParamSetter<'a>,
    params: &'a BlueboxParams,
    /// The program as loaded: Alt-click returns a control to it.
    reference: &'a [u8; 192],
}

impl Cx<'_> {
    fn painter(&self) -> &egui::Painter {
        self.ui.painter()
    }

    /// Text in the kit's type `ty`, anchored at `pos`; returns its rect.
    fn text(&self, pos: Pos2, align: Align2, s: &str, ty: Type, color: Color32) -> Rect {
        let painter = self.painter();
        // The kit's tracked text is one line: a paragraph goes to egui, which breaks it.
        if s.contains('\n') {
            let font = painter.fonts(|f| text::resolve(f, ty.font()));
            return painter.text(pos, align, s, font, color);
        }
        zerosize_ui::paint_tracked(painter, pos, align, s, ty, color)
    }

    /// The width of `s` as `text` would lay it out.
    fn text_width(&self, s: &str, ty: Type) -> f32 {
        zerosize_ui::tracked_width(self.painter(), ty, s)
    }

    /// A caption (the kit's caption type) whose box starts at `pos`.
    fn caption(&self, pos: Pos2, s: &str, color: Color32) -> Rect {
        self.text(pos, Align2::LEFT_TOP, s, Type::CAPTION, color)
    }

    /// A divider across the page.
    fn hline(&self, y: f32) {
        self.painter()
            .line_segment([pos2(48.0, y), pos2(W - 48.0, y)], st(1.0, SKIN.line()));
    }

    fn value(&self, n: usize) -> i32 {
        self.params.values[n].value()
    }

    fn set(&self, n: usize, v: i32) {
        let p = &self.params.values[n];
        let v = clamped(n, v);
        if p.value() != v {
            self.setter.begin_set_parameter(p);
            self.setter.set_parameter(p, v);
            self.setter.end_set_parameter(p);
        }
    }

    /// Sets many parameters in one go. Not every host hands so many single changes back to the
    /// plugin, and the ones it keeps would be lost.
    fn set_all(&self, values: impl IntoIterator<Item = (usize, i32)>) {
        self.setter
            .set_parameters(values.into_iter().filter_map(|(n, v)| {
                let p = &self.params.values[n];
                let v = clamped(n, v);
                (p.value() != v).then_some((p, v))
            }));
    }

    /// How far the wheel turned this frame, in points (up is positive), kept from any parent
    /// that would scroll by it. Read from the events, as the kit's controls do: egui only
    /// offers the wheel smoothed over several frames, which would count one notch many times.
    fn wheel(&self) -> f32 {
        let options = self.ui.ctx().options(|o| o.input_options);
        self.ui.input_mut(|i| {
            i.smooth_scroll_delta.y = 0.0;
            let page = i.viewport_rect().height();
            i.events
                .iter()
                .filter_map(|event| match event {
                    // Shift turns the wheel sideways, as it does in egui.
                    egui::Event::MouseWheel {
                        unit,
                        delta,
                        phase: egui::TouchPhase::Move,
                        modifiers,
                        ..
                    } if !modifiers.matches_any(options.horizontal_scroll_modifier) => {
                        Some(match unit {
                            egui::MouseWheelUnit::Point => delta.y,
                            egui::MouseWheelUnit::Line => delta.y * options.line_scroll_speed,
                            egui::MouseWheelUnit::Page => delta.y * page,
                        })
                    }
                    _ => None,
                })
                .sum()
        })
    }

    /// Whether Alt (Option) is held: Alt-click returns a value to its default.
    fn alt(&self) -> bool {
        self.ui.input(|i| i.modifiers.alt)
    }

    /// The kit's typed-value field for the control `key`. `open` (the value's text, given on
    /// the frame of a double-click) opens it over `at` with the text selected. Enter reads
    /// the text with `read` and returns the value it picks; text that picks nothing turns
    /// red and the field stays. Escape or a click elsewhere leaves the value as it was.
    fn entry(
        &mut self,
        key: egui::Id,
        open: Option<String>,
        at: Rect,
        read: impl Fn(&str) -> Option<i32>,
    ) -> Option<i32> {
        if let Some(text) = open {
            entry::open(self.ui.ctx(), key, text);
        }
        entry::show(self.ui, key, at, &read)
    }

    /// The typed-value field for parameter `n`, opened when `open` and read as the
    /// parameter's values read (`table::parse`).
    fn param_entry(&mut self, n: usize, open: bool, at: Rect) {
        let (lo, hi) = range(n);
        let open = open.then(|| format_param(n, self.value(n)));
        let read = |t: &str| table::parse(fmt_of(n), lo.into(), hi.into(), t);
        if let Some(v) = self.entry(entry_key(n), open, at, read) {
            self.set(n, v);
        }
    }

    /// The kit's button over `rect` (at the kit's button height); true when clicked.
    fn button(&mut self, rect: Rect, label: &str, strong: bool, id: &str) -> bool {
        self.button_with(rect, label, None, strong, true, id)
    }

    /// The kit's button with an optional icon, disabled unless `enabled`.
    fn button_with(
        &mut self,
        rect: Rect,
        label: &str,
        icon: Option<Icon>,
        strong: bool,
        enabled: bool,
        id: &str,
    ) -> bool {
        let rect = button_rect(rect);
        let mut button = Button::new(label).strong(strong).width(rect.width());
        if let Some(icon) = icon {
            button = button.icon(icon);
        }
        at(self.ui, rect, id, egui::Layout::default(), |ui| {
            ui.add_enabled(enabled, button).clicked()
        })
    }

    /// The kit's segment of options, its row centred on `pos.y` from `pos.x`; returns the
    /// option clicked.
    fn selector(
        &mut self,
        pos: Pos2,
        options: &[&str],
        selected: usize,
        style: Type,
        id: &str,
    ) -> Option<usize> {
        let h = 2.0 * (text::row_baseline(0.0) + 8.0);
        let rect = Rect::from_min_max(pos2(pos.x, pos.y - h / 2.0), pos2(W, pos.y + h / 2.0));
        let mut chosen = selected;
        let changed = at(self.ui, rect, id, egui::Layout::default(), |ui| {
            ui.add(Segment::new(&mut chosen, options).style(style))
                .changed()
        });
        changed.then_some(chosen)
    }

    /// The kit's capsule, at the right end of `rect` (at the kit's button height); returns
    /// true when clicked.
    fn capsule(&mut self, rect: Rect, label: &str, on: bool, id: &str) -> bool {
        let rect = button_rect(rect);
        let mut state = on;
        at(
            self.ui,
            rect,
            id,
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| ui.add(Capsule::new(&mut state, label)).clicked(),
        )
    }

    /// The small down-pointing mark after a value that opens a list, centred at `c`.
    fn list_mark(&self, c: Pos2, color: Color32) {
        Icon::Down.paint(self.painter(), c, color);
    }

    /// The kit's stepper for parameter `n`, its value in mono `size` from `pos` (the left
    /// chevron's cell, centred on `pos.y`). A click on the value or its mark opens every
    /// value in a list; typed values read as the parameter's values read (`table::parse`);
    /// Alt-click returns it to the program.
    fn picker(&mut self, pos: Pos2, n: usize, size: f32) {
        let (lo, hi) = (i32::from(range(n).0), i32::from(range(n).1));
        let before = self.value(n);
        let mut v = before;
        let stored = i32::from(self.reference[n]);
        let format = |v: i32| format_param(n, v);
        let read = |t: &str| table::parse(fmt_of(n), lo, hi, t);
        let h = stepper_height(size);
        let rect = Rect::from_min_max(pos2(pos.x, pos.y - h / 2.0), pos2(W, pos.y + h / 2.0));
        at(
            self.ui,
            rect,
            ("picker", n),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    Stepper::new(&mut v, lo..=hi)
                        .format(&format)
                        .parse(&read)
                        .default(stored)
                        .style(mono(size, 1.5))
                        .chevron_size(chevron_size(size))
                        .height(h)
                        .fit_value(true)
                        .list(PopupList::ROWS)
                        .list_within(list_bounds())
                        .id_salt(("picker", n)),
                )
            },
        );
        if v != before {
            self.set(n, v);
        }
    }

    /// Draws every value of parameter `n` in columns, on top of the page, under `anchor`.
    /// Picking one sets it. Returns whether the list stays open.
    fn choice_list(&mut self, id: egui::Id, anchor: Rect, n: usize) -> bool {
        let (lo, hi) = range(n);
        let values: Vec<i32> = (i32::from(lo)..=i32::from(hi)).collect();
        let items: Vec<String> = values.iter().map(|&v| format_param(n, v)).collect();
        let current = values.iter().position(|&v| v == self.value(n));
        let list = PopupList::new(id, &items)
            .current(current)
            .within(list_bounds())
            .show(self.ui, anchor);
        if let Some(k) = list.picked {
            self.set(n, values[k]);
        }
        !list.close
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

    /// The kit's stepper for the [`FilterType`] on the Filter page: the arrows wrap around,
    /// the value is in accent unless it is the CEM3396 (the hardware's own filter), and
    /// Alt-click returns to it.
    fn filter_type_picker(&mut self, pos: Pos2, size: f32) {
        let cur = self.params.filter_type();
        let last = FilterType::COUNT as i32 - 1;
        let before = i32::from(cur as u8);
        let mut v = before;
        // Every model but the stock CEM3396 low-pass is a Bluebox addition: marked with `*`,
        // which typing may leave out.
        let plain = |v: i32| {
            FilterType::ALL[v.clamp(0, last) as usize]
                .name()
                .to_uppercase()
        };
        let name = |v: i32| {
            let ty = FilterType::ALL[v.clamp(0, last) as usize];
            let mark = if ty == FilterType::Cem3396 { "" } else { "*" };
            format!("{}{mark}", plain(v))
        };
        let read =
            |t: &str| zerosize_ui::entry::read(t.trim().trim_end_matches('*'), 0, last, &plain);
        let h = stepper_height(size);
        let rect = Rect::from_min_max(pos2(pos.x, pos.y - h / 2.0), pos2(W, pos.y + h / 2.0));
        at(
            self.ui,
            rect,
            "filter_type_picker",
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    Stepper::new(&mut v, 0..=last)
                        .format(&name)
                        .parse(&read)
                        .wrap(true)
                        .default(i32::from(FilterType::Cem3396 as u8))
                        .accent(cur != FilterType::Cem3396)
                        .style(mono(size, 1.5))
                        .chevron_size(chevron_size(size))
                        .height(h)
                        .fit_value(true)
                        .list(6)
                        .list_row_height(28.0)
                        .list_within(list_bounds())
                        .id_salt("filter_type_picker"),
                )
            },
        );
        if v != before {
            self.set_filter_type(FilterType::ALL[v.clamp(0, last) as usize]);
        }
    }
}

/// Where choice lists may open: inside the faceplate, under the header.
fn list_bounds() -> Rect {
    Rect::from_min_max(
        pos2(20.0, metrics::HEADER_H + 4.0),
        pos2(W - 20.0, H - 20.0),
    )
}

/// The height of a stepper whose value is in mono `size`: its value's line, with room to
/// click around it.
fn stepper_height(size: f32) -> f32 {
    (size * 1.3 + 10.0).round()
}

/// The chevron size of a stepper whose value is in mono `size`.
fn chevron_size(size: f32) -> f32 {
    (size * 0.6).round()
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

    /// Sets the 3D background's switch, view and the synth parameters it shows. The kit's
    /// faceplate steps and paints it (see the [`Backdrop`] impl).
    fn update_bg3d(&mut self) {
        let (bg_animation, tzfm_on, host_sync) =
            self.read_settings(|s| (s.bg_animation, s.tzfm, s.host_sync));
        self.bg3d.set_enabled(bg_animation);
        if !self.bg3d.is_visible() {
            return;
        }
        self.bg3d.set_view(self.page.bg_view());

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
    }

    /// Returns `true` when the user is actively interacting (dragging, clicking, scrolling,
    /// typing, or moving the cursor within the recent high-FPS grace window).
    fn detect_active_interaction(&mut self, ctx: &egui::Context, page_changed: bool) -> bool {
        let (pointer_pos, has_input) = ctx.input(|i| {
            let pointer_active = i.pointer.any_down()
                || i.pointer.any_pressed()
                || i.pointer.any_released()
                || i.pointer.delta().length_sq() > 0.0;
            // A wheel event itself is matched below; this covers the frames egui spends
            // smoothing it out.
            let scroll_active = i.smooth_scroll_delta.length_sq() > 0.0;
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

    fn frame(&mut self, root: &mut egui::Ui, setter: &ParamSetter) {
        let ctx = &root.ctx().clone();
        let prev_page = self.page;
        self.update_bg3d();
        let state = self.params.editor_state.clone();
        // Zoom the design grid to the window the host gave (see `scale`).
        scale::apply_zoom(ctx, &state);
        let params = self.params.clone();
        let reference = self.reference;
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(SKIN.ground))
            .show(root, |ui| {
                // Everything is laid out on the design grid, from the window's top-left.
                let design = Rect::from_min_size(Pos2::ZERO, vec2(W, H));
                let mut ui = ui.new_child(egui::UiBuilder::new().max_rect(design));
                let mut cx = Cx {
                    ui: &mut ui,
                    setter,
                    params: &params,
                    reference: &reference,
                };
                // The ground, the 3D background and the scanlines, deepest first, then the
                // faceplate frame.
                zerosize_ui::faceplate_with(
                    cx.ui,
                    self.page.index(),
                    &mut [&mut self.bg3d, &mut self.scanlines],
                );
                self.header(&mut cx);
                self.poll_pick(&cx);
                self.poll_pick_banks(&cx);
                self.poll_save(&cx);
                let needs_os = matches!(self.shared.status(), Status::NoFirmware | Status::WrongOs);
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
        let prog = self
            .loaded
            .and_then(|i| self.programs.as_ref()?.get(i))
            .map_or_else(
                || "EDIT".to_owned(),
                |f| format!("{}·{:03}", f.bank + 1, f.prog + 1),
            );
        let bpm = cx.value(66).to_string();
        let (status, color) = match self.shared.status() {
            Status::Idle => ("IDLE".to_owned(), SKIN.ink_3()),
            Status::Booting => ("BOOTING".to_owned(), SKIN.ink),
            Status::Running if self.shared.untested_os.load(Ordering::Relaxed) => {
                ("UNTESTED OS".to_owned(), SKIN.accent)
            }
            Status::Running => {
                let speed = f64::from(self.shared.speed_milli.load(Ordering::Relaxed)) / 1000.0;
                (format!("RUNNING · {speed:.2}× RT"), SKIN.ink_2())
            }
            Status::NoFirmware => ("NO OS FILES · SEE SETUP".to_owned(), SKIN.accent),
            Status::Failed => ("OS FILES DID NOT LOAD".to_owned(), SKIN.accent),
            Status::WrongOs => ("WRONG DSP OS".to_owned(), SKIN.accent),
        };
        let mut running = self.shared.seq_running.load(Ordering::Relaxed);
        let mut tzfm = self.read_settings(|s| s.tzfm);
        let (mut init, mut seq, mut tz, mut panic) = (false, false, false, false);
        let (setter, params, reference) = (cx.setter, cx.params, cx.reference);
        let row = metrics::header_rect(Rect::from_min_size(Pos2::ZERO, vec2(W, H)));
        at(cx.ui, row, "header", egui::Layout::default(), |ui| {
            // The engine state follows the readouts, in accent when the OS files are missing.
            Header::new("BLUEBOX")
                .status(&status)
                .status_color(color)
                .show(
                    ui,
                    |ui| {
                        // The program readout is in accent while the edit buffer is shown.
                        ui.add(Readout::new("PROG", &prog).accent(self.loaded.is_none()));
                        ui.add(Readout::new("BPM", &bpm));
                        self.header_transpose(&mut Cx {
                            ui,
                            setter,
                            params,
                            reference,
                        });
                    },
                    |ui| {
                        panic = ui.add(Button::new("PANIC")).clicked();
                        tz = ui.add(Capsule::new(&mut tzfm, "TZFM*")).clicked();
                        // As wide for STOP as for START, so INIT stays put.
                        let w = Capsule::width_for(ui, "SEQ START")
                            .max(Capsule::width_for(ui, "SEQ STOP"));
                        let seq_label = if running { "SEQ STOP" } else { "SEQ START" };
                        seq = ui
                            .add(Capsule::new(&mut running, seq_label).width(w))
                            .clicked();
                        init = ui.add(Button::new("INIT")).clicked();
                    },
                );
        });
        if init {
            self.init_patch(cx);
        }
        if seq {
            self.shared.send(Control::StartStop);
        }
        if tz {
            let mut settings = self.params.settings();
            settings.tzfm = !settings.tzfm;
            self.apply_settings(settings);
        }
        if panic {
            self.shared.send(Control::Panic);
        }
    }

    /// Interactive transpose readout in the header: click for a choice list, drag or scroll
    /// to adjust, double-click to type, Alt-click to reset to 0. Laid out as the kit lays
    /// out a readout, on the header row's baseline.
    fn header_transpose(&mut self, cx: &mut Cx) {
        const N: usize = 55;
        let (lo, hi) = range(N);
        let v = cx.value(N);
        // The list's open state lives where a stepper's would, so it opens like one.
        let id = Stepper::list_id(("picker", N));
        let mut open = PopupList::is_open(cx.ui.ctx(), id);
        let text = format_param(N, v);
        // As wide as the widest value, so the status after it stays put.
        let widest = (i32::from(lo)..=i32::from(hi))
            .map(|v| cx.text_width(&format_param(N, v), Type::READOUT))
            .fold(0.0, f32::max);
        let cap_w = cx.text_width("TRANS", Type::CAPTION);
        let (row, _) = cx.ui.allocate_exact_size(
            vec2(
                cap_w + metrics::SPACE_3 + widest + 20.0,
                Type::READOUT.size + 4.0,
            ),
            Sense::hover(),
        );
        let base = text::row_baseline(row.center().y);
        let caption = cx.text(
            pos2(row.left(), text::center_for_baseline(base, Type::CAPTION)),
            Align2::LEFT_CENTER,
            "TRANS",
            Type::CAPTION,
            SKIN.ink_2(),
        );
        let value_y = text::center_for_baseline(base, Type::READOUT);
        let dragging = self.drag.is_some_and(|(n, _)| n == N);
        let val_rect = cx.text(
            pos2(caption.max.x + metrics::SPACE_3, value_y),
            Align2::LEFT_CENTER,
            &text,
            Type::READOUT,
            if open || dragging {
                SKIN.accent
            } else {
                SKIN.ink
            },
        );
        let c = pos2(val_rect.max.x + 11.0, value_y);
        let hit = caption
            .union(val_rect)
            .union(Rect::from_center_size(c, vec2(18.0, 18.0)))
            .expand2(vec2(4.0, 6.0));
        let resp = cx.ui.interact(hit, id.with("hdr"), Sense::click_and_drag());
        cx.list_mark(
            c,
            if resp.hovered() {
                SKIN.ink
            } else {
                SKIN.ink_2()
            },
        );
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
            let per_px = span
                / if fine {
                    metrics::DRAG_FINE_PX
                } else {
                    metrics::DRAG_PX
                };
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
            let scroll = cx.wheel();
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
        PopupList::set_open(cx.ui.ctx(), id, open);
    }

    /// The kit's tab bar along the bottom.
    fn tabs(&mut self, cx: &mut Cx) {
        let mut selected = self.page.index();
        let names = PAGES.map(|(_, name)| name);
        let rect = metrics::tabbar_rect(Rect::from_min_size(Pos2::ZERO, vec2(W, H)));
        let changed = at(cx.ui, rect, "tabs", egui::Layout::default(), |ui| {
            ui.add(TabBar::new(&mut selected, &names).spread(Spread::Cells))
                .changed()
        });
        if changed {
            self.page = PAGES[selected].0;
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
            Type::SEGMENT,
            "an-mode",
        ) {
            self.an_octaves = i == 0;
        }
        cx.text(
            pos2(280.0, row),
            Align2::LEFT_CENTER,
            "IN",
            Type::CAPTION,
            SKIN.ink_3(),
        );
        let channels = [Channel::Both, Channel::Left, Channel::Right];
        let ch = channels
            .iter()
            .position(|c| *c == self.an_view.channel)
            .unwrap_or(0);
        if let Some(i) = cx.selector(
            pos2(316.0, row),
            &["L+R", "L", "R"],
            ch,
            Type::SEGMENT,
            "an-ch",
        ) {
            self.an_view.channel = channels[i];
        }
        cx.text(
            pos2(516.0, row),
            Align2::LEFT_CENTER,
            "SR",
            Type::CAPTION,
            SKIN.ink_3(),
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
            Type::VALUE_SM,
            SKIN.ink,
        );
        let reset = Rect::from_min_size(pos2(986.0, row - 18.0), vec2(132.0, metrics::BUTTON_H));
        let live = Rect::from_min_size(pos2(1130.0, row - 18.0), vec2(102.0, metrics::BUTTON_H));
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
            TITLE.sized(40.0),
            SKIN.ink,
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
            SKIN.ink_2(),
        );

        // Spectrum.
        let g = Rect::from_min_max(pos2(48.0, 205.0), pos2(W - 48.0, 406.0));
        let frame = st(1.0, SKIN.line_hi());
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
                Type::SUBLABEL,
                SKIN.ink_3(),
            );
        }
        let base = plot.max.y;
        if self.an_octaves {
            let w = plot.width() / NBANDS as f32;
            for (i, (v, h)) in a.bands.iter().zip(&a.band_hold).enumerate() {
                let x = xmap(freq_at(i, NBANDS));
                let bar =
                    Rect::from_min_max(pos2(x - w * 0.34, ymap(*v)), pos2(x + w * 0.34, base));
                cx.painter().rect_filled(bar, 0.0, SKIN.line_hi());
                cx.painter().line_segment(
                    [pos2(bar.min.x, bar.min.y), pos2(bar.max.x, bar.min.y)],
                    st(2.0, SKIN.ink),
                );
                let hy = ymap(*h);
                cx.painter().line_segment(
                    [pos2(bar.min.x, hy), pos2(bar.max.x, hy)],
                    st(1.0, SKIN.ink_3()),
                );
            }
        } else {
            let pts: Vec<Pos2> = (0..NPTS)
                .map(|i| pos2(xmap(freq_at(i, NPTS)), ymap(a.curve[i])))
                .collect();
            let mut mesh = egui::Mesh::default();
            let fill = SKIN.line_hi();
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
            cx.painter().add(Shape::line(hold, st(1.0, SKIN.ink_3())));
            cx.painter().add(Shape::line(pts, st(2.0, SKIN.ink)));
        }
        if let Some(i) = a.strongest() {
            let f = freq_at(i, NPTS);
            let x = xmap(f);
            let mut y = g.min.y;
            while y < g.max.y {
                cx.painter().line_segment(
                    [pos2(x, y), pos2(x, (y + 4.0).min(g.max.y))],
                    st(1.0, SKIN.ink_2()),
                );
                y += 8.0;
            }
            cx.text(
                pos2(x + 8.0, g.min.y - 13.0),
                Align2::LEFT_CENTER,
                &freq_label(f),
                Type::STATUS,
                SKIN.accent,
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
            cx.text(
                pos2(xmap(*f), 422.0),
                align,
                label,
                Type::STATUS,
                SKIN.ink_2(),
            );
        }

        // Meters: the kit's, on the analyzer's own scale, the peak hot from -6 dB, the scale
        // marks under the second.
        let (m0, m1) = (84.0, 1140.0);
        for (c, (y, label)) in [(468.0, "L"), (504.0, "R")].into_iter().enumerate() {
            cx.text(
                pos2(48.0, y),
                Align2::LEFT_CENTER,
                label,
                Type::CAPTION,
                SKIN.ink_2(),
            );
            let mut meter = LevelMeter::new(a.level[c])
                .width(m1 - m0)
                .scale(meter_pos)
                .peak(a.peak[c])
                .hot(-6.0)
                .thickness(4.0);
            if c == 1 {
                meter = meter.ticks(&METER_TICKS);
            }
            // The meter's track is 9 points under its top with a 4 point level.
            let area = Rect::from_min_max(pos2(m0, y - 9.0), pos2(m1, y + 60.0));
            at(cx.ui, area, ("meter", c), egui::Layout::default(), |ui| {
                ui.add(meter)
            });
            cx.text(
                pos2(W - 48.0, y),
                Align2::RIGHT_CENTER,
                &format!("{} DB", db(a.level[c])),
                Type::VALUE_SM,
                SKIN.ink,
            );
        }
        cx.painter().line_segment(
            [pos2(40.0, 564.0), pos2(W - 40.0, 564.0)],
            st(1.0, SKIN.line()),
        );

        // Oscilloscope.
        cx.caption(pos2(48.0, 580.0), "OSCILLOSCOPE", SKIN.ink);
        cx.text(
            pos2(W - 48.0, 588.0),
            Align2::RIGHT_CENTER,
            &format!("{:.1} MS", SCOPE_SECONDS * 1000.0),
            Type::CAPTION,
            SKIN.ink_2(),
        );
        let sc = Rect::from_min_max(pos2(48.0, 609.0), pos2(W - 48.0, 795.0));
        cx.painter()
            .rect_stroke(sc, CornerRadius::same(2), frame, StrokeKind::Inside);
        Self::dot_grid(cx, sc, 3);
        let mid = sc.center().y;
        cx.painter().line_segment(
            [pos2(sc.min.x + 6.0, mid), pos2(sc.max.x - 6.0, mid)],
            st(1.0, SKIN.line()),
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
        cx.painter().add(Shape::line(trace, st(1.8, SKIN.ink)));
        if let Some(t) = a.trigger {
            cx.painter()
                .circle_filled(pos2(sx(t), mid), 4.5, SKIN.accent);
        }

        // Readouts.
        let y = 838.0;
        cx.text(
            pos2(48.0, y),
            Align2::LEFT_CENTER,
            "TRIG",
            Type::CAPTION,
            SKIN.ink_3(),
        );
        if let Some(i) = cx.selector(
            pos2(108.0, y),
            &["RISE", "FALL"],
            usize::from(self.an_view.falling),
            Type::SEGMENT,
            "an-trig",
        ) {
            self.an_view.falling = i == 1;
        }
        cx.text(
            pos2(364.0, y),
            Align2::LEFT_CENTER,
            "PHASE",
            Type::CAPTION,
            SKIN.ink_3(),
        );
        let bar = Rect::from_min_max(pos2(434.0, y - 5.0), pos2(614.0, y + 5.0));
        cx.painter().rect_stroke(
            bar,
            CornerRadius::same(2),
            st(1.0, SKIN.line_hi()),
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
            SKIN.ink,
        );
        cx.painter().line_segment(
            [pos2(c, bar.min.y - 3.0), pos2(c, bar.max.y + 3.0)],
            st(1.0, SKIN.ink_2()),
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
                Type::CAPTION,
                SKIN.ink_3(),
            );
            cx.text(
                pos2(r.max.x + 12.0, y),
                Align2::LEFT_CENTER,
                &value,
                Type::READOUT.sized(15.0),
                SKIN.ink,
            );
        }
    }

    /// The analyzer's dotted grid inside `rect`: the kit's dot graph with `rows` rows and
    /// no curve; the analyzer draws its own traces over it.
    fn dot_grid(cx: &mut Cx, rect: Rect, rows: usize) {
        at(
            cx.ui,
            rect,
            ("dot-grid", rect.min.y as i32),
            egui::Layout::default(),
            |ui| {
                ui.add(
                    DotGraph::new(&[])
                        .size(rect.width(), rect.height())
                        .rows(rows),
                );
            },
        );
    }

    // ------------------------------------------------------------------ widgets

    /// The kit's knob for parameter `n`, its ring centred at `c` (laid out for radius `r`),
    /// with the encoder id `slot` above it when not empty. Drags, the wheel and Alt-click
    /// come from the kit and reach the host as automation; a double-click opens the typed
    /// field, read as the parameter's values read (`table::parse`).
    fn knob(&mut self, cx: &mut Cx, c: Pos2, r: f32, n: usize, label: &str, slot: &str) {
        let (lo, hi) = range(n);
        let size = knob_size(r);
        let dia = size.diameter();
        let top = c.y
            - dia / 2.0
            - if slot.is_empty() {
                0.0
            } else {
                22.0 + Type::SUBLABEL.size / 2.0
            };
        let area = Rect::from_min_max(pos2(c.x - 120.0, top), pos2(c.x + 120.0, H));
        let before = cx.value(n);
        let mut v = before;
        let stored = i32::from(self.reference[n]);
        let format = |v: i32| format_param(n, v);
        // Typed text reads as the parameter's values read.
        let read = |t: &str| table::parse(fmt_of(n), lo.into(), hi.into(), t);
        let resp = at(
            cx.ui,
            area,
            ("knob", n),
            egui::Layout::top_down(egui::Align::Center),
            |ui| {
                // A program can hold a value past the table's range: it shows as it is, and
                // any edit comes back into the range.
                ui.add(
                    Knob::new(&mut v, i32::from(lo)..=i32::from(hi))
                        .overrange(true)
                        .parse(&read)
                        .size(size)
                        .style(KnobStyle::Arc)
                        .label(label)
                        .slot(slot)
                        .stored(stored)
                        .default(stored)
                        .format(&format)
                        .id_salt(n),
                )
            },
        );
        let param = &cx.params.values[n];
        if resp.drag_started() {
            cx.setter.begin_set_parameter(param);
            self.drag = Some((n, before as f32));
        }
        if v != before {
            if self.drag.is_some_and(|(dn, _)| dn == n) {
                cx.setter.set_parameter(param, v);
            } else {
                cx.set(n, v);
            }
        }
        if resp.drag_stopped() {
            cx.setter.end_set_parameter(param);
            self.drag = None;
        }
        resp.on_hover_text(table::PROGRAM.get(n).map_or("", |s| s.name));
    }

    /// A row of knobs spread over `[x0, x1]`, their rings' tops at `y`.
    fn knob_row(&mut self, cx: &mut Cx, x0: f32, x1: f32, y: f32, r: f32, items: &[(usize, &str)]) {
        self.knob_row_slots(cx, x0, x1, y, r, items, false);
    }

    /// [`Self::knob_row`], with the encoder ids E1, E2, … above the knobs when `slots`.
    #[allow(clippy::too_many_arguments)]
    fn knob_row_slots(
        &mut self,
        cx: &mut Cx,
        x0: f32,
        x1: f32,
        y: f32,
        r: f32,
        items: &[(usize, &str)],
        slots: bool,
    ) {
        if items.is_empty() {
            return;
        }
        let step = (x1 - x0) / items.len() as f32;
        for (i, (n, label)) in items.iter().enumerate() {
            let slot = if slots {
                format!("E{}", i + 1)
            } else {
                String::new()
            };
            self.knob(
                cx,
                pos2(x0 + step * (i as f32 + 0.5), y + r),
                r,
                *n,
                label,
                &slot,
            );
        }
    }

    /// An ADSR picture (with an optional delay stage) whose zero line is `rect`'s bottom:
    /// the kit's envelope, each stage as wide as its time, the sustain held for 60.
    fn envelope(cx: &mut Cx, rect: Rect, delay: Option<i32>, a: i32, d: i32, s: i32, r: i32) {
        let mut env = Envelope::new(a, d, s, r)
            .proportional(60)
            .sustain_max(100)
            .baseline(true);
        if let Some(dl) = delay {
            env = env.delay(dl);
        }
        // The kit insets its plot 2 points; the peak sits 6 under the top.
        let area = Rect::from_min_max(
            pos2(rect.left(), rect.top() + 4.0),
            pos2(rect.right(), rect.bottom() + 2.0),
        );
        at(
            cx.ui,
            area,
            ("envelope", rect.left().to_bits(), rect.top().to_bits()),
            egui::Layout::default(),
            |ui| ui.add(env.size(area.width(), area.height())),
        );
    }

    /// The random row: the kit's amount slider, RANDOM and UNDO, centred on `pos.y` from
    /// `pos.x`. Returns (randomise, undo) clicks.
    fn random_row(cx: &mut Cx, pos: Pos2, amt: &mut f32, can_undo: bool, id: &str) -> (bool, bool) {
        let row = Rect::from_min_max(
            pos2(pos.x, pos.y - metrics::BUTTON_H / 2.0),
            pos2(W, pos.y + metrics::BUTTON_H / 2.0),
        );
        let percent = |a: f32| (a * 100.0).round() as i32;
        let was = *amt;
        let resp = at(cx.ui, row, (id, "amt"), egui::Layout::default(), |ui| {
            ui.add(AmountSlider::new(amt).track(150.0))
        });
        // Double-clicking the track or the percentage types the amount; the track's presses
        // moved it, so the double-click puts the amount from before them back first.
        let before = entry::before_press(cx.ui, &resp, percent(was));
        if let Some(b) = before {
            *amt = b as f32 / 100.0;
        }
        let pct = cx.text_width("100%", Type::READOUT);
        let readout = Rect::from_min_max(pos2(resp.rect.max.x - pct, row.min.y), resp.rect.max);
        let readout_resp =
            cx.ui
                .interact(readout, egui::Id::unique((id, "amt-value")), Sense::click());
        let typing = before.is_some() || readout_resp.double_clicked();
        let open = typing.then(|| format!("{}%", percent(*amt)));
        let read = |t: &str| table::parse(Fmt::Plain, 0, 100, t);
        let key = egui::Id::unique(("amount-entry", id));
        if let Some(v) = cx.entry(key, open, readout.expand2(vec2(8.0, 0.0)), read) {
            *amt = v as f32 / 100.0;
        }
        let x = resp.rect.max.x + metrics::SPACE_6;
        let rnd = Rect::from_min_size(pos2(x, row.min.y), vec2(150.0, metrics::BUTTON_H));
        let undo = Rect::from_min_size(
            pos2(rnd.max.x + metrics::SPACE_3, row.min.y),
            vec2(86.0, metrics::BUTTON_H),
        );
        let a = cx.button_with(
            rnd,
            "RANDOM",
            Some(Icon::Dice),
            true,
            true,
            &format!("{id}-rnd"),
        );
        // UNDO stays readable with nothing to undo (as before); it is strong when it can act.
        let b = cx.button(undo, "UNDO", can_undo, &format!("{id}-undo")) && can_undo;
        (a, b)
    }

    // ------------------------------------------------------------------ actions

    fn set_program(cx: &Cx, program: &[u8; 192]) {
        cx.set_all(program.iter().map(|v| i32::from(*v)).enumerate());
    }

    fn randomise(&mut self, cx: &Cx, indices: &[usize], amt: f32) -> usize {
        let mut changed = Vec::new();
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
                changed.push((n, nv));
            }
        }
        let count = changed.len();
        cx.set_all(changed);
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
                zerosize_dialog::AsyncFileDialog::new()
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
                if !report.imported.is_empty() && engine::firmware_in(&dest) {
                    // The data folder is now the place to load from.
                    let mut settings = self.params.settings();
                    settings.firmware_dir = None;
                    self.fw_text.clear();
                    let restarted = self.apply_settings(settings.clone());
                    self.banks_seen = STALE;
                    if !restarted {
                        self.shared.send(Control::Restart(Box::new(settings)));
                    }
                }
            }
        }
    }

    /// Opens the dialog for `.syx` files to import into the banks.
    fn choose_banks(&self) {
        let busy = self
            .pick_banks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some();
        if busy {
            return;
        }
        open_dialog(&self.pick_banks, || {
            Box::pin(
                zerosize_dialog::AsyncFileDialog::new()
                    .set_title("Import programs and waves")
                    .add_filter("SysEx", &["syx"])
                    .pick_files(),
            )
        });
    }

    /// Polls the open import dialog without blocking; the files chosen go into the banks.
    fn poll_pick_banks(&mut self, cx: &Cx) {
        let mut slot = self
            .pick_banks
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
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
                let paths: Vec<PathBuf> = handles.iter().map(|h| h.path().to_path_buf()).collect();
                self.import_banks(cx, &paths);
            }
        }
    }

    /// Imports the `.syx` files at `paths`: their programs into the library, showing the
    /// first, and waves into oscillators 3 and 4. A sound imported on its own is loaded; a bank
    /// leaves the edit buffer as it is.
    fn import_banks(&mut self, cx: &Cx, paths: &[PathBuf]) {
        let Some(place) = self.place() else {
            NO_DATA_FOLDER.clone_into(&mut self.banks_msg);
            return;
        };
        let report = place.import(paths);
        self.banks_msg = report.summary();
        self.read_banks();
        if let Some((id, prog)) = report.show {
            self.show_program(id, prog);
        }
        if report.waves > 0 {
            // The engine reads the waves when it starts; MATH does not play them.
            let mut settings = self.params.settings();
            if settings.digital_osc == DigitalOsc::Math {
                settings.digital_osc = DigitalOsc::Hq;
            }
            if !self.apply_settings(settings.clone()) {
                self.shared.send(Control::Restart(Box::new(settings)));
            }
        }
        if let Some(p) = report.play {
            self.remember(cx);
            Self::set_program(cx, &p);
            self.reference = p;
            // A program is now in the list, selected; an edit buffer is not.
            let listed = self.programs.as_ref().and_then(|l| l.get(self.selected));
            self.loaded = listed
                .is_some_and(|f| report.show.is_some() && f.params == p)
                .then_some(self.selected);
            self.seq_hist.clear();
        }
    }

    /// The waves of oscillators 3 and 4, read again if they may have changed.
    fn waves(&mut self) -> &Waves {
        let now = banks::changes();
        let (seen, waves) = &mut self.waves;
        if *seen != Some(now) {
            *seen = Some(now);
            *waves = Waves::installed();
        }
        waves
    }

    /// Where the library is; `None` on a system without a data folder.
    fn place(&self) -> Option<banks::Place> {
        Some(banks::Place {
            programs_file: self
                .read_settings(engine::firmware_dir)
                .map(|d| d.join(bluebox_board::files::PROGRAMS_SYX)),
            data: crate::settings::data_dir()?,
        })
    }

    /// Changes the library with `change` and shows it as it then is; `done` is the status.
    fn change_banks(
        &mut self,
        done: String,
        change: impl FnOnce(&banks::Place) -> std::io::Result<()>,
    ) {
        let Some(place) = self.place() else {
            NO_DATA_FOLDER.clone_into(&mut self.banks_msg);
            return;
        };
        self.banks_msg = match change(&place) {
            Ok(()) => done,
            Err(e) => format!("FAILED: {e}"),
        };
        self.read_banks();
    }

    /// Reads the library if it has not been, or has changed since.
    fn load_banks(&mut self) {
        if self.programs.is_none() || self.banks_seen != banks::changes() {
            self.read_banks();
        }
    }

    /// Reads the library. The bank and program selected stay selected while they are there,
    /// and the loaded program stays loaded only if its slot still holds it.
    fn read_banks(&mut self) {
        let old_banks = std::mem::take(&mut self.banks);
        let old = self.programs.take().unwrap_or_default();
        self.banks_seen = banks::changes();
        let library = self.place().map(|p| p.load()).unwrap_or_default();
        self.factory_removed = library.factory_removed();
        self.banks = library.banks;
        let list: Vec<Program> = self
            .banks
            .iter()
            .enumerate()
            .flat_map(|(bank, b)| {
                b.programs.iter().map(move |p| Program {
                    bank,
                    prog: p.prog,
                    params: p.params,
                    name: p.name.clone(),
                })
            })
            .collect();
        let bank_now = |i: usize| {
            let id = old_banks.get(i)?.id;
            self.banks.iter().position(|b| b.id == id)
        };
        let now = |i: usize| {
            let p = old.get(i)?;
            let bank = bank_now(p.bank)?;
            list.iter().position(|q| (q.bank, q.prog) == (bank, p.prog))
        };
        self.loaded = self
            .loaded
            .and_then(|i| now(i).filter(|&j| list[j].params == old[i].params));
        // With its bank gone, the one now in its place (or the last) is selected.
        let last = self.banks.len().saturating_sub(1);
        let bank = bank_now(self.bank);
        self.bank = bank.unwrap_or(self.bank).min(last);
        if bank.is_none() {
            self.list_page = 0;
        }
        self.selected = now(self.selected)
            .or_else(|| list.iter().position(|p| p.bank == self.bank))
            .unwrap_or(0);
        self.programs = Some(list);
        self.renaming = None;
        self.bank_renaming = None;
        self.bank_removing = None;
        self.export_slot_of = None;
    }

    /// Shows program `prog` of bank `id` in the list, selected.
    fn show_program(&mut self, id: banks::Id, prog: u8) {
        let Some(bank) = self.banks.iter().position(|b| b.id == id) else {
            return;
        };
        self.bank = bank;
        self.bank_page = bank / BANKS_PER_PAGE;
        let list = self.programs.as_deref().unwrap_or_default();
        let before = list.iter().filter(|p| p.bank == bank && p.prog < prog);
        self.list_page = before.count() / PROGRAMS_PER_PAGE;
        if let Some(i) = list.iter().position(|p| (p.bank, p.prog) == (bank, prog)) {
            self.selected = i;
        }
    }

    /// The name of bank `i` of the library.
    fn bank_name(&self, i: usize) -> String {
        self.banks
            .get(i)
            .map_or_else(String::new, |b| b.name.clone())
    }

    /// Makes bank `i` ready for the instrument's bank `slot` and opens the save dialog.
    fn export_bank(&mut self, i: usize, slot: u8) {
        let mut export = Export {
            bytes: Vec::new(),
            lowered: 0,
        };
        for p in self.programs.iter().flatten().filter(|p| p.bank == i) {
            let target = ExportTarget::Slot {
                bank: slot,
                prog: p.prog,
            };
            let name = self.program_name(p);
            let one = export_program(&p.params, FilterType::Cem3396, target, name.as_deref());
            export.bytes.extend(one.bytes);
            export.lowered += one.lowered;
        }
        let name = self.bank_name(i);
        self.save_export(export, "Export the bank", Some(&name));
    }

    /// Makes the edit buffer ready for the instrument and opens the save dialog for it, in
    /// the exports folder, named after the program. Nothing is written until a file is
    /// chosen ([`Gui::poll_save`]).
    fn export(&mut self, cx: &Cx) {
        let name = self.export_name(&cx.params.program());
        let export = export_program(
            &cx.params.program(),
            cx.params.filter_type(),
            self.export_target_chosen(),
            name.as_deref(),
        );
        self.save_export(export, "Export the program", name.as_deref());
    }

    /// Opens the save dialog for `export`, offering `name` as the file's; one at a time.
    fn save_export(&mut self, export: Export, title: &'static str, name: Option<&str>) {
        if self
            .save
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
        {
            return;
        }
        self.pending_export = Some(export);
        let file = export_file_name(name, unix_time());
        let dir = exports_dir();
        open_dialog(&self.save, move || {
            let mut dialog = zerosize_dialog::AsyncFileDialog::new()
                .set_title(title)
                .add_filter("SysEx", &["syx"])
                .set_file_name(file)
                .set_can_create_directories(true);
            if let Some(dir) = dir {
                dialog = dialog.set_directory(dir);
            }
            Box::pin(dialog.save_file())
        });
    }

    /// The target chosen on PROGRAMS.
    fn export_target_chosen(&self) -> ExportTarget {
        if self.export_to == ExportTo::Slot {
            let (bank, prog) = self.export_slot;
            ExportTarget::Slot { bank, prog }
        } else {
            ExportTarget::EditBuffer
        }
    }

    /// The name of `program`, the edit buffer: the user's own name for it, else the name of
    /// the listed program loaded into it (the user's, else the file's).
    fn export_name(&self, program: &[u8; 192]) -> Option<String> {
        self.read_settings(|s| s.program_name(program).map(str::to_owned))
            .or_else(|| {
                let f = self.programs.as_ref()?.get(self.loaded?)?;
                self.program_name(f)
            })
    }

    /// Polls the open save dialog without blocking; a chosen file gets the export, and a
    /// cancelled dialog writes nothing.
    fn poll_save(&mut self, cx: &Cx) {
        let mut slot = self.save.lock().unwrap_or_else(PoisonError::into_inner);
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
            Poll::Ready(chosen) => {
                *slot = None;
                drop(slot);
                let export = self.pending_export.take();
                self.last = match (chosen, export) {
                    (Some(file), Some(export)) => write_export(file.path(), &export),
                    _ => "EXPORT CANCELLED".to_owned(),
                };
            }
        }
    }

    /// Shown in place of the page while no OS files are found.
    fn firmware_prompt(&mut self, cx: &mut Cx) {
        let x = 160.0;
        let wrong = self.shared.status() == Status::WrongOs;
        cx.text(
            pos2(x, 200.0),
            Align2::LEFT_TOP,
            if wrong {
                "WRONG DSP OS"
            } else {
                "OS FILES NEEDED"
            },
            mono(30.0, 4.0),
            SKIN.ink,
        );
        let body = if wrong {
            "The DSP OS in use is version 3.4, for early instruments (up to serial number 1607).\n\
            In Bluebox it plays loud noise, so it is not run.\n\n\
            Choose Evolver_DSP_3.5.syx instead. It is in the same download from Sequential."
        } else {
            "Bluebox runs the original operating system, which is not included.\n\
            Choose the official update files from your computer: the main firmware (.hex)\n\
            and the DSP OS (.syx). Add the factory programs (.syx) for the program list.\n\n\
            The files are copied into Bluebox's data folder, so this is asked only once."
        };
        cx.text(pos2(x, 270.0), Align2::LEFT_TOP, body, BODY, SKIN.ink_2());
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
            Type::STATUS,
            SKIN.ink_3(),
        );
        if let Some(msg) = &self.import_msg {
            cx.text(
                pos2(x, 550.0),
                Align2::LEFT_TOP,
                msg,
                Type::VALUE_SM,
                SKIN.accent,
            );
        }
    }

    /// The name shown for a factory program: the user's own, else the file's.
    fn program_name(&self, f: &Program) -> Option<String> {
        self.read_settings(|s| s.program_name(&f.params).map(str::to_owned))
            .or_else(|| f.name.clone())
    }

    // ------------------------------------------------------------------ screens

    fn home(&mut self, cx: &mut Cx) {
        self.load_banks();
        let (bank_line, number) = self
            .loaded
            .and_then(|i| self.programs.as_ref()?.get(i))
            .map_or_else(
                || ("EDIT BUFFER".to_owned(), "---".to_owned()),
                |f| (self.bank_name(f.bank), format!("{:03}", f.prog + 1)),
            );
        // The program number, centred in its block, between the kit's previous / next chevrons.
        let (cxm, cym) = (250.0, 226.0);
        cx.text(
            pos2(cxm, 112.0),
            Align2::CENTER_TOP,
            &bank_line,
            Type::CAPTION,
            SKIN.ink_2(),
        );
        let size = Type::PATCH_NUMBER.size;
        let block = Rect::from_min_max(
            pos2(0.0, cym - size / 2.0),
            pos2(2.0 * cxm, cym + size / 2.0),
        );
        let stepped = at(
            cx.ui,
            block,
            "home-number",
            egui::Layout::top_down(egui::Align::Center),
            |ui| zerosize_ui::patch_stepper(ui, &number, size),
        );
        let count = self.programs.as_ref().map_or(0, Vec::len);
        if count > 0
            && let Some(step) = stepped
        {
            let d: isize = if step == Step::Prev { -1 } else { 1 };
            let i = self
                .loaded
                .map_or(0, |i| (i as isize + d).rem_euclid(count as isize) as usize);
            self.loaded = Some(i);
            self.selected = i;
            self.load_selected(cx);
        }

        let x = 500.0;
        let title = match self.loaded.and_then(|i| self.programs.as_ref()?.get(i)) {
            Some(f) => self.program_name(f).unwrap_or_else(|| {
                let source = self.banks.get(f.bank).map_or("", bank_source);
                format!("{source} PROGRAM")
            }),
            None => "BLUEBOX".to_owned(),
        };
        cx.text(pos2(x, 120.0), Align2::LEFT_TOP, &title, TITLE, SKIN.ink);
        let changed = (0..192)
            .filter(|&n| self.reference[n] != u8::try_from(cx.value(n)).unwrap_or(0))
            .count();
        let sub = if changed == 0 {
            "UNCHANGED".to_owned()
        } else {
            format!("{changed} PARAMETERS CHANGED")
        };
        cx.caption(pos2(x, 186.0), &sub, SKIN.ink_2());
        let (rnd, undo) = Self::random_row(
            cx,
            pos2(x, 236.0),
            &mut self.amt,
            !self.hist.is_empty(),
            "home",
        );
        cx.caption(pos2(x, 272.0), "SCOPE", SKIN.ink_2());
        if let Some(s) = cx.selector(
            pos2(x + 84.0, 280.0),
            &SCOPES,
            self.scope,
            Type::SEGMENT,
            "scope",
        ) {
            self.scope = s;
        }
        cx.text(
            pos2(x, 310.0),
            Align2::LEFT_TOP,
            &self.last,
            Type::STATUS,
            SKIN.accent,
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

        // Signal chain: the four oscillators 2 × 2 on the left, the wire at y 430 through
        // FILTER … OUT, 130 apart, OUT's ring centred at x 1160.
        let oscs: Vec<(String, String, bool)> = [0, 4, 8, 12]
            .iter()
            .enumerate()
            .map(|(i, base)| {
                let level = cx.value(base + 3);
                let sub = format!("{} · {}", format_param(base + 2, cx.value(base + 2)), level);
                (format!("OSC {}", i + 1), sub, level > 0)
            })
            .collect();
        let chain = [
            (
                "FILTER".to_owned(),
                format!("{} · {}", format_param(80, cx.value(80)), cx.value(16)),
                true,
            ),
            ("VCA".to_owned(), format!("ENV {}", cx.value(25)), true),
            (
                "DELAY".to_owned(),
                format!("{} / {} / {}", cx.value(36), cx.value(100), cx.value(102)),
                cx.value(36) + cx.value(100) + cx.value(102) > 0,
            ),
            (
                "DIST".to_owned(),
                format_param(103, cx.value(103)),
                cx.value(103) > 0,
            ),
            ("OUT".to_owned(), format_param(30, cx.value(30)), true),
        ];
        let r = metrics::NODE_D / 2.0;
        // The wire runs half the source grid's height (two rows 100 apart) under the top.
        let wire = (100.0 + metrics::NODE_D) / 2.0;
        let area = Rect::from_min_max(pos2(92.0 - r, 430.0 - wire), pos2(1160.0 + r, H));
        signal_chain(cx, area, &oscs, &chain, 130.0, "home-chain");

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
        self.knob_row_slots(cx, 48.0, W - 48.0, 662.0, 56.0, &knobs, true);
    }

    /// Saves the user's name for a program (empty: back to the file's name) and leaves
    /// rename mode. Names are global settings: no restart.
    fn save_name(&mut self, params: &[u8; 192], name: &str) {
        let mut s = self.params.settings();
        s.rename_program(params, name);
        self.apply_settings(s);
        self.renaming = None;
    }

    /// Puts the edit buffer on HOME's undo list.
    fn remember(&mut self, cx: &Cx) {
        self.hist
            .push((cx.params.program(), cx.params.filter_type()));
        if self.hist.len() > 20 {
            self.hist.remove(0);
        }
    }

    fn init_patch(&mut self, cx: &Cx) {
        let init = table::init_program();
        if cx.params.program() != init || cx.params.filter_type() != FilterType::Cem3396 {
            self.remember(cx);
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
            .programs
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
        self.load_banks();
        self.bank_bar(cx);
        if self.listing == Listing::Banks {
            self.bank_list(cx);
            return;
        }
        let list: Vec<usize> = self
            .programs
            .as_ref()
            .map(|f| {
                f.iter()
                    .enumerate()
                    .filter(|(_, p)| p.bank == self.bank)
                    .map(|(i, _)| i)
                    .collect()
            })
            .unwrap_or_default();
        if list.is_empty() {
            cx.text(
                pos2(48.0, 200.0),
                Align2::LEFT_TOP,
                &format!(
                    "No banks. IMPORT .SYX adds them, or put {} in the OS folder (see Setup).",
                    bluebox_board::files::PROGRAMS_SYX
                ),
                BODY,
                SKIN.ink_2(),
            );
        }
        let pages = list.len().div_ceil(PROGRAMS_PER_PAGE).max(1);
        self.list_page = self.list_page.min(pages - 1);
        pager(cx, &mut self.list_page, pages);
        for (slot, &i) in list
            .iter()
            .skip(self.list_page * PROGRAMS_PER_PAGE)
            .take(PROGRAMS_PER_PAGE)
            .enumerate()
        {
            let col = slot / 14;
            let row = slot % 14;
            let rect = Rect::from_min_size(
                pos2(48.0 + col as f32 * 396.0, 184.0 + row as f32 * 46.0),
                vec2(364.0, 46.0),
            );
            let sel = i == self.selected;
            let f = &self.programs.as_ref().expect("loaded")[i];
            let index = format!("{:03}", f.prog + 1);
            let desc = describe(&f.params);
            let name = self.program_name(f);
            // A named program shows its name over its description.
            let cells = [name.as_deref().unwrap_or(&desc)];
            let mut row = TableRow::new(&index, &cells, PROGRAM_COLUMNS)
                .height(rect.height())
                .selected(sel);
            row = if name.is_some() {
                row.style(BODY.sized(15.0)).detail(&desc)
            } else {
                row.style(BODY)
            };
            let resp = at(cx.ui, rect, ("prog", i), egui::Layout::default(), |ui| {
                row.show(ui)
            });
            if resp.clicked {
                if self.selected != i {
                    self.renaming = None;
                }
                self.selected = i;
            }
            if resp.double_clicked {
                self.selected = i;
                self.load_selected(cx);
            }
        }
        cx.painter().line_segment(
            [pos2(840.0, 76.0), pos2(840.0, H - 100.0)],
            st(1.0, SKIN.line()),
        );
        let x = 880.0;
        let chosen = self
            .programs
            .as_ref()
            .and_then(|l| l.get(self.selected))
            .map(|f| {
                let slot = self.banks.get(f.bank).map_or(0, |b| b.slot);
                (slot, f.prog, f.params, self.program_name(f), f.bank)
            });
        if let Some((_, prog, params, name, bank)) = &chosen {
            cx.caption(
                pos2(x, 96.0),
                &format!("{} · PROGRAM", self.bank_name(*bank)),
                SKIN.ink_2(),
            );
            cx.text(
                pos2(x - 6.0, 120.0),
                Align2::LEFT_TOP,
                &format!("{:03}", prog + 1),
                Type::PATCH_NUMBER,
                SKIN.ink,
            );
            let desc = describe(params);
            if let Some(buf) = self.renaming.as_mut() {
                let field = Rect::from_min_size(pos2(x, 252.0), vec2(352.0, 34.0));
                match name_field(cx, field, buf, &desc, crate::settings::NAME_LEN) {
                    Typed::Done(name) => self.save_name(params, &name),
                    Typed::Cancelled => self.renaming = None,
                    Typed::Open => {}
                }
            } else {
                cx.text(
                    pos2(x, 256.0),
                    Align2::LEFT_TOP,
                    name.as_deref().unwrap_or(&desc),
                    BODY.sized(22.0),
                    SKIN.ink,
                );
            }
            if name.is_some() {
                cx.caption(pos2(x, 294.0), &desc, SKIN.ink_2());
            }
        }
        let b = |i: f32, j: f32| {
            Rect::from_min_size(pos2(x + j * 182.0, 330.0 + i * 54.0), vec2(170.0, 42.0))
        };
        if cx.button(b(0.0, 0.0), "LOAD", true, "p-load") {
            self.load_selected(cx);
        }
        if cx.button(b(1.0, 0.0), "REVERT", false, "p-revert") {
            let r = self.reference;
            Self::set_program(cx, &r);
        }
        if cx.button(b(1.0, 1.0), "EXPORT .SYX", false, "p-export") {
            self.export(cx);
        }
        if let Some((_, _, params, name, _)) = &chosen {
            let editing = self.renaming.is_some();
            if cx.button(
                b(0.0, 1.0),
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
        self.export_target(cx, x, chosen.map(|(slot, prog, ..)| (slot, prog)));
        cx.text(pos2(x, 650.0), Align2::LEFT_TOP, "Programs are read from your own SysEx files.\nEdits live in the plugin state; EXPORT\nsaves the edit buffer as a .syx the\ninstrument loads. Names stay on this machine.", BODY, SKIN.ink_2());
        cx.text(
            pos2(x, 750.0),
            Align2::LEFT_TOP,
            &self.last,
            Type::STATUS,
            SKIN.accent,
        );
    }

    /// The top of PROGRAMS: the bank shown, MANAGE and IMPORT, and what the last change to
    /// the library did.
    fn bank_bar(&mut self, cx: &mut Cx) {
        let button = |i: f32| Rect::from_min_size(pos2(638.0 - i * 182.0, 77.0), vec2(170.0, 42.0));
        if cx.button(button(0.0), "IMPORT .SYX", false, "p-import") {
            self.choose_banks();
        }
        let managing = self.listing == Listing::Banks;
        let label = if managing { "DONE" } else { "MANAGE" };
        if cx.button(button(1.0), label, managing, "p-manage") {
            self.listing = if managing {
                Listing::Programs
            } else {
                Listing::Banks
            };
            self.bank_page = self.bank / BANKS_PER_PAGE;
            self.renaming = None;
            self.bank_renaming = None;
            self.bank_removing = None;
            self.banks_msg.clear();
        }
        cx.text(
            pos2(48.0, 150.0),
            Align2::LEFT_CENTER,
            &self.banks_msg,
            Type::STATUS,
            SKIN.accent,
        );
        if self.listing == Listing::Banks || self.banks.is_empty() {
            cx.caption(pos2(48.0, 90.0), "BANKS", SKIN.ink_2());
            return;
        }
        cx.caption(pos2(48.0, 90.0), "BANK", SKIN.ink_2());
        let last = i32::try_from(self.banks.len() - 1).unwrap_or(0);
        let mut v = i32::try_from(self.bank).unwrap_or(0);
        let name = |v: i32| self.bank_name(usize::try_from(v).unwrap_or(0));
        // A bank is typed by its name or its place in the list.
        let read = |t: &str| {
            let t = t.trim();
            (0..=last)
                .find(|&v| name(v).eq_ignore_ascii_case(t))
                .or_else(|| {
                    let place: i32 = t.parse().ok()?;
                    (1..=last + 1).contains(&place).then_some(place - 1)
                })
        };
        let h = stepper_height(14.0);
        at(
            cx.ui,
            Rect::from_min_max(pos2(108.0, 98.0 - h / 2.0), pos2(450.0, 98.0 + h / 2.0)),
            "bank",
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    Stepper::new(&mut v, 0..=last)
                        .format(&name)
                        .parse(&read)
                        .style(mono(14.0, 1.0))
                        .chevron_size(chevron_size(14.0))
                        .height(h)
                        .fit_value(true)
                        .list(PopupList::ROWS)
                        .list_within(list_bounds())
                        .id_salt("bank"),
                )
            },
        );
        let v = usize::try_from(v).unwrap_or(0);
        if v != self.bank {
            self.bank = v;
            self.list_page = 0;
        }
    }

    /// The banks of the library, in place of the programs: open, rename, reorder, export and
    /// remove them.
    fn bank_list(&mut self, cx: &mut Cx) {
        let pages = self.banks.len().div_ceil(BANKS_PER_PAGE).max(1);
        self.bank_page = self.bank_page.min(pages - 1);
        if pages > 1 {
            pager(cx, &mut self.bank_page, pages);
        }
        let playing = self
            .loaded
            .and_then(|i| Some(self.programs.as_ref()?.get(i)?.bank));
        let (mut open, mut moved) = (false, None);
        let count = self.banks.len();
        let first = self.bank_page * BANKS_PER_PAGE;
        for (row, (i, bank)) in self
            .banks
            .iter()
            .enumerate()
            .skip(first)
            .take(BANKS_PER_PAGE)
            .enumerate()
        {
            let rect =
                Rect::from_min_size(pos2(48.0, 184.0 + row as f32 * 46.0), vec2(760.0, 46.0));
            let index = (i + 1).to_string();
            let programs = program_count(bank.programs.len());
            let cells = [&bank.name[..], &programs, bank_source(bank)];
            let event = at(
                cx.ui,
                rect,
                ("bank-row", i),
                egui::Layout::default(),
                |ui| {
                    TableRow::new(&index, &cells, BANK_COLUMNS)
                        .height(rect.height())
                        .style(BODY)
                        .small_from(1)
                        .selected(i == self.bank)
                        .marked(playing == Some(i))
                        .reorder(i > 0, i + 1 < count)
                        .show(ui)
                },
            );
            if (event.clicked || event.double_clicked) && self.bank != i {
                self.bank = i;
                self.list_page = 0;
                self.bank_renaming = None;
                self.bank_removing = None;
            }
            open |= event.double_clicked;
            if let Some(d) = event.moved {
                moved = Some((bank.id, d < 0));
            }
        }
        cx.painter().line_segment(
            [pos2(840.0, 76.0), pos2(840.0, H - 100.0)],
            st(1.0, SKIN.line()),
        );
        let x = 880.0;
        let button = |i: f32, j: f32| {
            Rect::from_min_size(pos2(x + j * 182.0, 214.0 + i * 54.0), vec2(170.0, 42.0))
        };
        if let Some(bank) = self.banks.get(self.bank).cloned() {
            open |= self.bank_panel(cx, x, &bank, button);
        }
        if self.factory_removed > 0
            && self.bank_removing.is_none()
            && cx.button(
                Rect::from_min_size(pos2(x, 430.0), vec2(352.0, 42.0)),
                "RESTORE FACTORY BANKS",
                false,
                "b-restore",
            )
        {
            self.change_banks(
                "FACTORY BANKS RESTORED".to_owned(),
                banks::Place::restore_factory,
            );
        }
        cx.text(
            pos2(x, 650.0),
            Align2::LEFT_TOP,
            "Imported banks are kept on this machine and\nare there in every project. Removing a bank\nchanges no sound that is playing or saved\nin a project.",
            BODY,
            SKIN.ink_2(),
        );
        cx.text(
            pos2(x, 750.0),
            Align2::LEFT_TOP,
            &self.last,
            Type::STATUS,
            SKIN.accent,
        );
        if let Some((id, up)) = moved {
            self.change_banks(String::new(), |p| p.shift(id, up));
        }
        if open {
            self.listing = Listing::Programs;
            self.banks_msg.clear();
            if let Some((id, prog)) = self
                .banks
                .get(self.bank)
                .and_then(|b| Some((b.id, b.programs.first()?.prog)))
            {
                self.show_program(id, prog);
            }
        }
    }

    /// What can be done with `bank`, the one selected in the bank list, from `x`; `button`
    /// gives its buttons' places. Returns whether to open it.
    fn bank_panel(
        &mut self,
        cx: &mut Cx,
        x: f32,
        bank: &Bank,
        button: impl Fn(f32, f32) -> Rect,
    ) -> bool {
        cx.caption(
            pos2(x, 96.0),
            &format!("BANK {} OF {}", self.bank + 1, self.banks.len()),
            SKIN.ink_2(),
        );
        let id = bank.id;
        if let Some(buf) = self.bank_renaming.as_mut() {
            let field = Rect::from_min_size(pos2(x, 122.0), vec2(352.0, 34.0));
            match name_field(cx, field, buf, &bank.name, banks::NAME_LEN) {
                Typed::Done(name) => self.change_banks(String::new(), |p| p.rename(id, &name)),
                Typed::Cancelled => self.bank_renaming = None,
                Typed::Open => {}
            }
        } else {
            cx.text(
                pos2(x, 126.0),
                Align2::LEFT_TOP,
                &bank.name,
                BODY.sized(22.0),
                SKIN.ink,
            );
        }
        let programs = program_count(bank.programs.len());
        cx.caption(
            pos2(x, 168.0),
            &format!("{programs} · {}", bank_source(bank)),
            SKIN.ink_2(),
        );
        if self.bank_removing == Some(id) {
            self.confirm_removal(cx, x, bank, &programs);
            return false;
        }
        let open = cx.button(button(0.0, 0.0), "OPEN", true, "b-open");
        if self.bank_renaming.is_some() {
            if cx.button(button(0.0, 1.0), "SAVE NAME", true, "b-rename")
                && let Some(name) = self.bank_renaming.take()
            {
                self.change_banks(String::new(), |p| p.rename(id, &name));
            }
        } else if cx.button(button(0.0, 1.0), "RENAME", false, "b-rename") {
            self.bank_renaming = Some(bank.name.clone());
        }
        if cx.button(button(1.0, 0.0), "EXPORT .SYX", false, "b-export") {
            self.export_bank(self.bank, self.bank_export.0);
        }
        if cx.button(button(1.0, 1.0), "REMOVE", false, "b-remove") {
            self.bank_renaming = None;
            self.bank_removing = Some(id);
        }
        // The instrument's bank an export goes to starts at the one the bank came from.
        if self.bank_export.1 != Some(id) {
            self.bank_export = (bank.slot, Some(id));
        }
        let mut slot = i32::from(self.bank_export.0);
        let text = |v: i32| (v + 1).to_string();
        let read = |t: &str| t.trim().parse::<i32>().ok().map(|v| v - 1);
        let h = metrics::ROW_H;
        at(
            cx.ui,
            Rect::from_min_max(pos2(x, 366.0 - h / 2.0), pos2(W, 366.0 + h / 2.0)),
            "bank-export",
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    Stepper::new(&mut slot, 0..=3)
                        .caption("EXPORT TO HARDWARE BANK")
                        .format(&text)
                        .parse(&read)
                        .default(i32::from(bank.slot))
                        .id_salt("bank-export"),
                )
            },
        );
        self.bank_export.0 = slot.clamp(0, 3) as u8;
        open
    }

    /// Asks before `bank` goes, in place of its buttons. Escape is CANCEL.
    fn confirm_removal(&mut self, cx: &mut Cx, x: f32, bank: &Bank, programs: &str) {
        let factory = matches!(bank.id, banks::Id::Factory(_));
        let (question, note, label) = if factory {
            (
                "Remove this factory bank from the list?".to_owned(),
                "RESTORE FACTORY BANKS puts it back.",
                "REMOVE BANK",
            )
        } else {
            (
                format!("Delete this bank and its {}?", programs.to_lowercase()),
                "This cannot be undone.",
                "DELETE BANK",
            )
        };
        // A factory bank comes back, so only deleting one is drawn as a danger.
        let color = if factory { SKIN.ink } else { SKIN.danger };
        cx.painter().rect_stroke(
            Rect::from_min_size(pos2(x - 14.0, 206.0), vec2(380.0, 138.0)),
            3.0,
            st(1.0, color),
            egui::StrokeKind::Inside,
        );
        let x = x + 4.0;
        cx.text(pos2(x, 222.0), Align2::LEFT_TOP, &question, BODY, SKIN.ink);
        cx.text(pos2(x, 248.0), Align2::LEFT_TOP, note, BODY, color);
        let button = |j: f32| Rect::from_min_size(pos2(x + j * 176.0, 286.0), vec2(168.0, 42.0));
        // The kit's button takes its colours from the skin in place.
        Skin::new(SKIN.ground, color, SKIN.accent).install(cx.ui.ctx());
        let confirmed = cx.button(button(0.0), label, false, "b-confirm");
        SKIN.install(cx.ui.ctx());
        if confirmed {
            let id = bank.id;
            let done = format!(
                "{} {}",
                if factory { "REMOVED" } else { "DELETED" },
                bank.name
            );
            self.change_banks(done, |p| p.remove(id));
        } else if cx.button(button(1.0), "CANCEL", true, "b-cancel")
            || cx.ui.input(|i| i.key_pressed(egui::Key::Escape))
        {
            self.bank_removing = None;
        }
    }

    /// Where EXPORT sends the program, under the buttons from `x`: the edit buffer, or a
    /// bank and program slot, which starts at `selected` (the listed program's) and follows
    /// the selection.
    fn export_target(&mut self, cx: &mut Cx, x: f32, selected: Option<(u8, u8)>) {
        if self.export_slot_of != Some(self.selected) {
            self.export_slot_of = Some(self.selected);
            if let Some(slot) = selected {
                self.export_slot = slot;
            }
        }
        cx.caption(pos2(x, 506.0), "EXPORT TO", SKIN.ink_2());
        if let Some(t) = cx.selector(
            pos2(x, 544.0),
            &["EDIT BUFFER", "BANK SLOT"],
            self.export_to as usize,
            Type::TAB,
            "export-target",
        ) {
            self.export_to = if t == 1 {
                ExportTo::Slot
            } else {
                ExportTo::EditBuffer
            };
        }
        let y = 598.0;
        if self.export_to == ExportTo::EditBuffer {
            cx.text(
                pos2(x, y),
                Align2::LEFT_CENTER,
                "REPLACES THE SOUND PLAYING",
                Type::CAPTION,
                SKIN.ink_3(),
            );
            return;
        }
        let (bank, prog) = self.export_slot;
        let mut b = i32::from(bank);
        let mut p = i32::from(prog);
        let bank_text = |v: i32| (v + 1).to_string();
        let prog_text = |v: i32| format!("{:03}", v + 1);
        let read_bank = |t: &str| t.trim().parse::<i32>().ok().map(|v| v - 1);
        let read_prog = read_bank;
        let h = metrics::ROW_H;
        let row =
            |x0: f32, x1: f32| Rect::from_min_max(pos2(x0, y - h / 2.0), pos2(x1, y + h / 2.0));
        at(
            cx.ui,
            row(x, x + 130.0),
            "export-bank",
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    Stepper::new(&mut b, 0..=3)
                        .caption("BANK")
                        .format(&bank_text)
                        .parse(&read_bank)
                        .default(i32::from(selected.map_or(0, |s| s.0)))
                        .id_salt("export-bank"),
                )
            },
        );
        at(
            cx.ui,
            row(x + 140.0, W),
            "export-prog",
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    Stepper::new(&mut p, 0..=127)
                        .caption("PROGRAM")
                        .format(&prog_text)
                        .parse(&read_prog)
                        .default(i32::from(selected.map_or(0, |s| s.1)))
                        .id_salt("export-prog"),
                )
            },
        );
        self.export_slot = (b.clamp(0, 3) as u8, p.clamp(0, 127) as u8);
    }

    fn osc(&mut self, cx: &mut Cx) {
        cx.caption(pos2(48.0, 90.0), "SOURCE", SKIN.ink_2());
        if let Some(o) = cx.selector(
            pos2(150.0, 98.0),
            &["1", "2", "3", "4"],
            self.osc,
            Type::TAB,
            "osc",
        ) {
            self.osc = o;
        }
        let analog = self.osc < 2;
        cx.text(
            pos2(330.0, 98.0),
            Align2::LEFT_CENTER,
            "ANALOG",
            Type::CAPTION,
            if analog { SKIN.accent } else { SKIN.ink_3() },
        );
        cx.text(
            pos2(440.0, 98.0),
            Align2::LEFT_CENTER,
            "DIGITAL",
            Type::CAPTION,
            if analog { SKIN.ink_3() } else { SKIN.accent },
        );
        let base = self.osc * 4;
        if cx.capsule(
            Rect::from_min_size(pos2(700.0, 83.0), vec2(140.0, 30.0)),
            "SYNC 2→1",
            cx.value(65) != 0,
            "sync",
        ) {
            cx.set(65, 1 - cx.value(65));
        }
        let digital_osc = self.read_settings(|s| s.digital_osc);
        cx.caption(pos2(894.0, 90.0), "OSC 3/4", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(1000.0, 98.0),
            &["STOCK", "HQ*", "MATH*"],
            digital_osc as usize,
            Type::SEGMENT,
            "mathosc",
        ) {
            let mut settings = self.params.settings();
            settings.digital_osc = DIGITAL_OSCS[i];
            self.apply_settings(settings);
        }
        let shape = cx.value(base + 2);
        let name = format_param(base + 2, shape);
        cx.text(pos2(48.0, 140.0), Align2::LEFT_TOP, &name, TITLE, SKIN.ink);
        let wave_number = u8::try_from(shape).unwrap_or(0);
        let math_shape = (!analog && digital_osc == DigitalOsc::Math)
            .then(|| bluebox_mathosc::Shape::from_index(wave_number));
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
            let from = if self.waves().has(wave_number) {
                "IMPORTED WAVESHAPE"
            } else {
                "BLUEBOX WAVESHAPE"
            };
            format!("OSC {} · {from} · FREQ {}", self.osc + 1, cx.value(base))
        };
        cx.caption(pos2(48.0, 204.0), &sub, SKIN.ink_2());
        // Four cycles on the kit's dot graph (points 0..1 across, 0.5 the middle).
        let rect = Rect::from_min_size(pos2(48.0, 250.0), vec2(1184.0, 150.0));
        let wave: Box<dyn Fn(f32) -> f32> = if analog {
            match shape {
                0 => Box::new(|t| 1.0 - 2.0 * t),
                1 => Box::new(|t| 1.0 - 4.0 * (t - 0.5).abs()),
                2 => Box::new(|t| 0.5 * (1.0 - 2.0 * t) + 0.5 * (1.0 - 4.0 * (t - 0.5).abs())),
                w => {
                    let duty = (w - 3) as f32 / 100.0;
                    Box::new(move |t| if t < duty.max(0.01) { 1.0 } else { -1.0 })
                }
            }
        } else if let Some(ms) = math_shape {
            Box::new(move |t| bluebox_mathosc::value(ms, f64::from(t)) as f32)
        } else {
            // Straight lines between the samples, as the DSP plays them.
            let s = self.waves().samples(wave_number);
            Box::new(move |t| {
                let x = t * s.len() as f32;
                let i = x as usize;
                let at = |i: usize| f32::from(s[i % s.len()]) / 32768.0;
                egui::lerp(at(i)..=at(i + 1), x.fract())
            })
        };
        let half = 58.0 / (rect.height() - 16.0);
        let pts: Vec<[f32; 2]> = (0..=592)
            .map(|i| {
                let v = wave((i % 148) as f32 / 148.0);
                [i as f32 / 592.0, 0.5 + half * v]
            })
            .collect();
        at(cx.ui, rect, "osc-wave", egui::Layout::default(), |ui| {
            ui.add(
                DotGraph::new(&pts)
                    .size(rect.width(), rect.height())
                    .rows(4),
            );
        });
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
        cx.caption(pos2(48.0, 604.0), "MIX + PITCH", SKIN.ink);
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
            Type::STATUS,
            SKIN.ink_2(),
        );
    }

    fn filter(&mut self, cx: &mut Cx) {
        let four = cx.value(80) != 0;
        let ft = cx.params.filter_type();
        let sw = ft.switch_labels();
        if let Some(i) = cx.selector(
            pos2(48.0, 100.0),
            &sw,
            usize::from(four),
            Type::SEGMENT,
            "poles",
        ) {
            cx.set(80, i as i32);
        }
        cx.text(
            pos2(280.0, 100.0),
            Align2::LEFT_CENTER,
            "MODEL*",
            Type::STATUS,
            SKIN.ink_2(),
        );
        cx.filter_type_picker(pos2(356.0, 100.0), 14.0);
        let cut = cx.value(16);
        let reso = cx.value(22);
        cx.text(
            pos2(48.0, 140.0),
            Align2::LEFT_TOP,
            ft.hero_title(four),
            TITLE,
            SKIN.ink,
        );
        let sub = format!(
            "{} · CUTOFF {} · RESO {}",
            ft.hero_subtitle(four),
            cut,
            reso
        );
        cx.caption(pos2(48.0, 204.0), &sub, SKIN.ink_2());
        // The response on the kit's dot graph: points are 0..1 across the plot (the graph
        // insets it 8 from `rect`), +24 dB at the top, 1.6 points per dB.
        let rect = Rect::from_min_size(pos2(48.0, 250.0), vec2(1184.0, 150.0));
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
            let plot_h = rect.height() - 16.0;
            pts.extend((0..=296).map(|i| {
                let f = 20.0 * 1000f32.powf(i as f32 / 296.0);
                let db = filter_response_db(ft, four, f, fc, reso as f32);
                let y = (plot_h - 40.0 + db * 1.6) / plot_h;
                [i as f32 / 296.0, y.clamp(0.0, 1.0)]
            }));
            self.filter_curve_cache = Some((curve_key, pts));
        }
        let pts = self
            .filter_curve_cache
            .as_ref()
            .map_or(&[][..], |(_, pts)| pts.as_slice());
        let axis = [
            (0.0, "20 HZ"),
            (1.0 / 3.0, "200"),
            (2.0 / 3.0, "2K"),
            (1.0, "20K"),
        ];
        at(
            cx.ui,
            rect,
            "filter-response",
            egui::Layout::default(),
            |ui| {
                ui.add(
                    DotGraph::new(pts)
                        .size(rect.width(), rect.height())
                        .rows(3)
                        .marker(cut as f32 / 164.0)
                        .axis(&axis),
                );
            },
        );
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
        cx.caption(pos2(48.0, 620.0), "FILTER ENVELOPE", SKIN.ink);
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
        cx.caption(pos2(48.0, 80.0), "AMP ENVELOPE", SKIN.ink);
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
        cx.caption(pos2(790.0, 380.0), "VCA GATE* · GLOBAL", SKIN.ink_2());
        let cur = self.read_settings(|s| s.gate as usize);
        if let Some(i) = cx.selector(
            pos2(790.0, 420.0),
            &["OFF", "ZERO-CROSS", "X-GATE"],
            cur,
            Type::SEGMENT,
            "gate",
        ) {
            let mut settings = self.params.settings();
            settings.gate = [GateMode::Off, GateMode::ZeroCross, GateMode::XGate][i];
            self.apply_settings(settings);
        }
        cx.hline(452.0);
        cx.caption(pos2(48.0, 474.0), "ENVELOPE 3", SKIN.ink);
        cx.caption(pos2(220.0, 474.0), "DEST", SKIN.ink_2());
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
        cx.caption(pos2(48.0, 90.0), "LFO", SKIN.ink_2());
        if let Some(l) = cx.selector(
            pos2(110.0, 98.0),
            &["1", "2", "3", "4"],
            self.lfo,
            Type::TAB,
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
            TITLE,
            SKIN.ink,
        );
        let sub = format!(
            "LFO {} → {} · FREQ {}",
            self.lfo + 1,
            format_param(base + 3, cx.value(base + 3)),
            format_param(base, cx.value(base))
        );
        cx.caption(pos2(48.0, 204.0), &sub, SKIN.ink_2());
        if let Some(s) = cx.selector(
            pos2(760.0, 186.0),
            &table::LFO_SHAPES,
            shape,
            Type::SEGMENT,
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
            st(1.0, SKIN.line()),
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
        cx.painter().add(Shape::line(pts, st(2.0, SKIN.ink)));
        self.knob_row(
            cx,
            48.0,
            348.0,
            384.0,
            31.0,
            &[(base, "FREQ"), (base + 2, "AMOUNT")],
        );
        cx.caption(pos2(420.0, 392.0), "DESTINATION", SKIN.ink_2());
        cx.picker(pos2(420.0, 440.0), base + 3, 24.0);
        cx.hline(520.0);
        cx.caption(pos2(48.0, 540.0), "MOD SLOTS", SKIN.ink);
        for (i, b) in [85usize, 90, 93, 96].iter().enumerate() {
            let y = 590.0 + i as f32 * 44.0;
            mod_row(cx, 48.0, y, &format!("{}", i + 1), Some(*b), b + 1, b + 2);
        }
        cx.caption(pos2(672.0, 540.0), "CONTROLLERS", SKIN.ink);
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
        cx.caption(pos2(48.0, 90.0), "TRACK", SKIN.ink_2());
        if let Some(t) = cx.selector(
            pos2(130.0, 98.0),
            &["1", "2", "3", "4"],
            self.track,
            Type::TAB,
            "track",
        ) {
            self.track = t;
        }
        cx.caption(pos2(330.0, 90.0), "DEST", SKIN.ink_2());
        cx.picker(pos2(400.0, 98.0), 56 + self.track, 15.0);
        cx.caption(pos2(740.0, 90.0), "SEQ", SKIN.ink_2());
        let seq_mode = self.params.seq_mode() as usize;
        if let Some(i) = cx.selector(
            pos2(792.0, 98.0),
            &["NOTE", "OFF", "ON"],
            seq_mode,
            Type::SEGMENT,
            "seq-run-mode",
        ) {
            self.params
                .set_seq_mode([SeqMode::Note, SeqMode::Disabled, SeqMode::Enabled][i]);
        }
        let running = self.shared.seq_running.load(Ordering::Relaxed);
        if cx.button_with(
            Rect::from_min_size(pos2(1052.0, 80.0), vec2(180.0, 36.0)),
            if running { "STOP" } else { "START" },
            Some(if running { Icon::Stop } else { Icon::Play }),
            true,
            true,
            "seq-start",
        ) {
            self.shared.send(Control::StartStop);
        }
        cx.text(pos2(48.0, 140.0), Align2::LEFT_TOP, "Drag a step to set it. Double-click: type a value · Right-click: rest (track 1) · Alt-click: reset.", BODY.sized(13.0), SKIN.ink_2());
        // Steps.
        let top = 200.0;
        let height = 300.0;
        let w = (W - 96.0) / 16.0;
        let (reset, rest) = (i32::from(table::STEP_RESET), i32::from(table::STEP_REST));
        let words = [(reset, "RST")];
        for s in 0..16 {
            let n = 128 + self.track * 16 + s;
            let before = cx.value(n);
            let mut v = before;
            let (lo, hi) = (i32::from(range(n).0), i32::from(range(n).1));
            let read = |t: &str| table::parse(fmt_of(n), lo, hi, t);
            let number = (s + 1).to_string();
            // The box at `top`, its value above and its number under it.
            let rect = Rect::from_min_size(
                pos2(48.0 + s as f32 * w + 4.0, top - StepBar::TEXT_H),
                vec2(w - 8.0, height + 2.0 * StepBar::TEXT_H),
            );
            at(cx.ui, rect, ("step", n), egui::Layout::default(), |ui| {
                ui.add(
                    StepBar::new(&mut v, 0..=100)
                        .size(w - 8.0, height)
                        .number(&number)
                        .stored(i32::from(self.reference[n]))
                        .default(reset)
                        .label(&words)
                        .rest(rest, "OFF")
                        .parse(&read)
                        .id_salt(n),
                )
            });
            if v != before {
                cx.set(n, v);
            }
        }
        // Random.
        let y = 600.0;
        cx.caption(pos2(48.0, y - 8.0), "RANDOM", SKIN.ink);
        if let Some(i) = cx.selector(
            pos2(160.0, y),
            &["THIS TRACK", "ALL 4"],
            usize::from(self.seq_all),
            Type::SEGMENT,
            "seq-scope",
        ) {
            self.seq_all = i == 1;
        }
        if let Some(i) = cx.selector(
            pos2(420.0, y),
            &["VALUES", "RHYTHM", "BOTH"],
            self.seq_mode,
            Type::SEGMENT,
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
            let mut changed = Vec::new();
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
                        changed.push((n, nv));
                    }
                }
            }
            cx.set_all(changed);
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
        // On a wire at y 120, 240 apart from x 160 to 1120.
        let chain = chain.map(|(name, sub, on)| (name.to_owned(), sub, on));
        let r = metrics::NODE_D / 2.0;
        let area = Rect::from_min_max(pos2(160.0 - r, 120.0 - r), pos2(1120.0 + r, H));
        signal_chain(cx, area, &[], &chain, 240.0, "fx-chain");
        cx.hline(224.0);
        cx.caption(pos2(48.0, 244.0), "DELAY", SKIN.ink);
        // Taps.
        let rect = Rect::from_min_size(pos2(48.0, 296.0), vec2(700.0, 130.0));
        let p = cx.painter();
        p.line_segment(
            [
                pos2(rect.min.x, rect.max.y - 6.0),
                pos2(rect.max.x, rect.max.y - 6.0),
            ],
            st(1.0, SKIN.line_hi()),
        );
        p.line_segment(
            [
                pos2(rect.min.x + 4.0, rect.max.y - 6.0),
                pos2(rect.min.x + 4.0, rect.min.y + 8.0),
            ],
            st(3.0, SKIN.ink),
        );
        for (t, l) in [(35, 36), (99, 100), (101, 102)] {
            let x = rect.min.x + 4.0 + cx.value(t) as f32 / 166.0 * 690.0;
            let h = cx.value(l) as f32 * 1.1;
            p.line_segment(
                [pos2(x, rect.max.y - 6.0), pos2(x, rect.max.y - 6.0 - h)],
                st(3.0, SKIN.accent),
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
        // Eight small knobs to the divider: the kit's captions (12 pt) need the whole width.
        self.knob_row(cx, 40.0, 780.0, 448.0, 26.0, &delay);
        cx.painter().line_segment(
            [pos2(790.0, 244.0), pos2(790.0, 544.0)],
            st(1.0, SKIN.line()),
        );
        cx.caption(pos2(830.0, 244.0), "FEEDBACK", SKIN.ink);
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
        cx.caption(pos2(48.0, 596.0), "OUTPUT", SKIN.ink);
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
            mut digital_osc,
            mut hq_dsp_fx,
            mut oversampling,
            mut offline_oversampling,
            mut host_sync,
            mut bg_animation,
        ) = self.read_settings(|s| {
            (
                s.gate,
                s.tzfm,
                s.digital_osc,
                s.hq_dsp_fx,
                s.oversampling,
                s.offline_oversampling,
                s.host_sync,
                s.bg_animation,
            )
        });
        let mut settings_dirty = false;
        cx.caption(pos2(48.0, 90.0), "OS FILES", SKIN.ink);
        cx.text(pos2(48.0, 120.0), Align2::LEFT_TOP, &format!(
                "Bluebox runs the original OS: {} and {} (and, for the program list, {}).\nCHOOSE FILES… copies them into the data folder, {}. Or enter a folder below.",
                bluebox_board::files::PIC_HEX,
                bluebox_board::files::DSP_SYX,
                bluebox_board::files::PROGRAMS_SYX,
                crate::settings::data_dir().map_or_else(String::new, |d| shown(&d))
            ), BODY, SKIN.ink_2());
        let field = Rect::from_min_size(pos2(48.0, 176.0), vec2(900.0, 36.0));
        at(cx.ui, field, "fw-folder", egui::Layout::default(), |ui| {
            ui.add(
                Field::editable(&mut self.fw_text)
                    .hint("FOLDER WITH THE OS FILES")
                    .width(field.width())
                    .height(field.height()),
            )
        });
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
            self.banks_seen = STALE;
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
            self.banks_seen = STALE;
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
        let status = self.shared.status();
        let untested = self.shared.untested_os.load(Ordering::Relaxed);
        let line = match (&found, status) {
            (Some(d), Status::Running) if untested => {
                format!(
                    "NOT MAIN 3.0 AND DSP 3.5, MAY SOUND WRONG · RUNNING FROM {}",
                    shown(d)
                )
            }
            (Some(d), Status::Running) => format!("RUNNING FROM {}", shown(d)),
            (Some(d), Status::Booting) => format!("BOOTING FROM {}", shown(d)),
            (Some(d), Status::Failed) => format!("COULD NOT LOAD THE FILES IN {}", shown(d)),
            (Some(d), Status::WrongOs) => {
                format!(
                    "DSP OS 3.4 IS FOR EARLY HARDWARE, CHOOSE 3.5 · FOUND IN {}",
                    shown(d)
                )
            }
            (Some(d), _) => format!("FOUND IN {}", shown(d)),
            (None, _) => "OS FILES NOT FOUND".to_owned(),
        };
        cx.text(
            pos2(48.0, 230.0),
            Align2::LEFT_TOP,
            &line,
            Type::STATUS,
            if found.is_none() || status.needs_files() || (untested && status == Status::Running) {
                SKIN.accent
            } else {
                SKIN.ink
            },
        );
        if let Some(msg) = &self.import_msg {
            cx.text(
                pos2(48.0, 252.0),
                Align2::LEFT_TOP,
                msg,
                Type::STATUS,
                SKIN.accent,
            );
        }

        cx.hline(280.0);
        cx.caption(pos2(48.0, 298.0), "EXTENSIONS", SKIN.ink);
        let row = |i: f32| 326.0 + i * 33.0;
        cx.caption(pos2(48.0, row(0.0) - 8.0), "VCA GATE*", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(300.0, row(0.0)),
            &["OFF", "ZERO-CROSS", "X-GATE"],
            gate as usize,
            Type::SEGMENT,
            "s-gate",
        ) {
            gate = [GateMode::Off, GateMode::ZeroCross, GateMode::XGate][i];
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(1.0) - 8.0), "THRU-ZERO FM*", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(300.0, row(1.0)),
            &["OFF", "ON"],
            usize::from(tzfm),
            Type::SEGMENT,
            "s-tz",
        ) {
            tzfm = i == 1;
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(2.0) - 8.0), "OSC 3/4*", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(300.0, row(2.0)),
            &["STOCK", "HQ", "MATH"],
            digital_osc as usize,
            Type::SEGMENT,
            "s-math",
        ) {
            digital_osc = DIGITAL_OSCS[i];
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(3.0) - 8.0), "DSP FX*", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(300.0, row(3.0)),
            &["STOCK", "HQ"],
            usize::from(hq_dsp_fx),
            Type::SEGMENT,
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
        cx.caption(pos2(48.0, row(4.0) - 8.0), "REALTIME OS*", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(300.0, row(4.0)),
            &["2×", "4×", "8×", "16×"],
            oversampling as usize,
            Type::SEGMENT,
            "s-os",
        ) {
            oversampling = os_modes[i];
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(5.0) - 8.0), "OFFLINE OS*", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(300.0, row(5.0)),
            &["2×", "4×", "8×", "16×"],
            offline_oversampling as usize,
            Type::SEGMENT,
            "s-os-off",
        ) {
            offline_oversampling = os_modes[i];
            settings_dirty = true;
        }
        cx.caption(pos2(48.0, row(6.0) - 8.0), "HOST CLOCK", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(300.0, row(6.0)),
            &["OFF", "SYNC"],
            usize::from(host_sync),
            Type::SEGMENT,
            "s-sync",
        ) {
            host_sync = i == 1;
            settings_dirty = true;
        }
        let poly_modes = [PolyphonyMode::Off, PolyphonyMode::X4, PolyphonyMode::X8];
        let poly = self.params.polyphony();
        cx.caption(pos2(48.0, row(7.0) - 8.0), "POLYPHONY*", SKIN.ink_2());
        if let Some(i) = cx.selector(
            pos2(300.0, row(7.0)),
            &["OFF", "4×", "8×"],
            poly as usize,
            Type::SEGMENT,
            "s-poly",
        ) {
            self.params.set_polyphony(poly_modes[i]);
        }
        let poly_now = self.params.polyphony();
        let mut next_row = 8.0;
        if poly_now != PolyphonyMode::Off {
            let y = row(next_row);
            cx.caption(pos2(48.0, y - 8.0), "VOICE SPREAD*", SKIN.ink_2());
            let mut spread = self.params.voice_spread();
            // The kit's amount slider without its caption: its track starts 20 in, at x = 300.
            let slot = Rect::from_min_max(
                pos2(280.0, y - metrics::BUTTON_H / 2.0),
                pos2(W, y + metrics::BUTTON_H / 2.0),
            );
            let mut frac = f32::from(spread) / 100.0;
            let resp = at(
                cx.ui,
                slot,
                "s-voice-spread",
                egui::Layout::default(),
                |ui| ui.add(AmountSlider::new(&mut frac).caption("").track(220.0)),
            );
            let pct = cx.text_width("100%", Type::READOUT);
            let readout =
                Rect::from_min_max(pos2(resp.rect.max.x - pct, slot.min.y), resp.rect.max);
            let readout_resp = cx.ui.interact(
                readout,
                egui::Id::unique("s-voice-spread-value"),
                Sense::click(),
            );
            let before = entry::before_press(cx.ui, &resp, i32::from(spread));
            if let Some(b) = before {
                spread = u8::try_from(b).unwrap_or(0);
                self.params.set_voice_spread(spread);
            } else if resp.clicked() && cx.alt() {
                spread = 0;
                self.params.set_voice_spread(0);
            } else if resp.changed() {
                spread = (frac * 100.0).round() as u8;
                self.params.set_voice_spread(spread);
            }
            let typing = before.is_some() || readout_resp.double_clicked();
            let open = typing.then(|| format!("{spread}%"));
            let read = |t: &str| table::parse(Fmt::Plain, 0, 100, t);
            let key = egui::Id::unique("voice-spread-entry");
            if let Some(v) = cx.entry(key, open, readout.expand2(vec2(8.0, 0.0)), read) {
                spread = u8::try_from(v).unwrap_or(0);
                self.params.set_voice_spread(spread);
            }
            if resp.hovered() {
                let scroll = cx.wheel();
                if scroll.abs() > 0.5 {
                    let delta = if scroll > 0.0 { 5i16 } else { -5i16 };
                    spread = (i16::from(spread) + delta).clamp(0, 100) as u8;
                    self.params.set_voice_spread(spread);
                }
            }
            next_row += 1.0;
        }
        cx.caption(
            pos2(48.0, row(next_row) - 8.0),
            "3D ANIMATION",
            SKIN.ink_2(),
        );
        if let Some(i) = cx.selector(
            pos2(300.0, row(next_row)),
            &["OFF", "ON"],
            usize::from(bg_animation),
            Type::SEGMENT,
            "s-bg3d-anim",
        ) {
            bg_animation = i == 1;
            settings_dirty = true;
        }
        let waves = self.waves().len();
        cx.text(
            pos2(700.0, 330.0),
            Align2::LEFT_TOP,
            &format!(
                "Thru-zero FM, osc 3/4, DSP FX and realtime\noversampling restart the emulator (a second or two of\nsilence). Polyphony and voice spread are saved per\nproject; changing polyphony restarts this instance.\nVCA gate, host clock, voice spread and 3D animation\nswitch at once.\n\n\
                 Osc 3/4 HQ plays the waveshapes clean, STOCK as the\ninstrument's DSP does, MATH Bluebox's own morphing waves.\n{waves} of 128 waveshapes are imported (IMPORT .SYX on\nPROGRAMS); Bluebox's versions play for the others."
            ),
            BODY,
            SKIN.ink_2(),
        );
        let rt_os = oversampling.factor();
        let off_os = offline_oversampling.factor();
        let poly_label = match self.params.polyphony() {
            PolyphonyMode::Off => "MONO",
            PolyphonyMode::X4 => "4× POLY",
            PolyphonyMode::X8 => "8× POLY",
        };
        if settings_dirty {
            let mut settings = self.params.settings();
            settings.gate = gate;
            settings.tzfm = tzfm;
            settings.digital_osc = digital_osc;
            settings.hq_dsp_fx = hq_dsp_fx;
            settings.oversampling = oversampling;
            settings.offline_oversampling = offline_oversampling;
            settings.host_sync = host_sync;
            settings.bg_animation = bg_animation;
            self.apply_settings(settings);
        }

        cx.hline(690.0);
        cx.caption(pos2(48.0, 710.0), "ENGINE", SKIN.ink);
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
                "ENGINE        FAST (CYCLE-EXACT DSP, {rt_os}× RT / {off_os}× OFFLINE, {poly_label})"
            ),
        ];
        for (i, l) in lines.iter().enumerate() {
            cx.text(
                pos2(48.0, 750.0 + i as f32 * 26.0),
                Align2::LEFT_TOP,
                l,
                Type::VALUE_SM,
                SKIN.ink_2(),
            );
        }
    }
}

/// The kit's signal chain in `area`: `sources` (name, setting, on) two to a row on the
/// left, then the `chain` on the wire, `spacing` apart and flush right.
fn signal_chain(
    cx: &mut Cx,
    area: Rect,
    sources: &[(String, String, bool)],
    chain: &[(String, String, bool)],
    spacing: f32,
    id: &str,
) {
    let state = |on: bool| if on { NodeState::On } else { NodeState::Off };
    let sources: Vec<Node<'_>> = sources
        .iter()
        .map(|(name, sub, on)| Node::new(name).detail(sub).state(state(*on)))
        .collect();
    let nodes: Vec<Node<'_>> = chain
        .iter()
        .map(|(name, sub, on)| Node::new(name).detail(sub).state(state(*on)))
        .collect();
    at(cx.ui, area, id, egui::Layout::default(), |ui| {
        SignalChain::new(&nodes)
            .sources(&sources, 2)
            .source_step(250.0, 100.0)
            .spacing(spacing)
            .show(ui)
    });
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
        st(1.0, SKIN.line()),
    );
    cx.text(
        pos2(x, y),
        Align2::LEFT_CENTER,
        label,
        Type::VALUE_SM,
        SKIN.ink_2(),
    );
    let mut bx = x + 40.0;
    if let Some(s) = source {
        cx.picker(pos2(bx, y), s, 12.0);
        bx = x + 210.0;
    } else {
        bx += 0.0;
    }
    // The amount: -99..=99 about the middle of the track, typed as the table reads it.
    let before = cx.value(amount);
    let mut v = before;
    let (lo, hi) = (i32::from(range(amount).0), i32::from(range(amount).1));
    let format = |v: i32| format_param(amount, v);
    let read = |t: &str| table::parse(fmt_of(amount), lo, hi, t);
    let rect = Rect::from_min_size(
        pos2(bx, y - Slider::HEIGHT / 2.0),
        vec2(
            Slider::TRACK + Slider::GAP + Slider::READOUT,
            Slider::HEIGHT,
        ),
    );
    at(
        cx.ui,
        rect,
        ("modamt", amount),
        egui::Layout::default(),
        |ui| {
            ui.add(
                Slider::new(&mut v, lo..=hi)
                    .origin(99)
                    .format(&format)
                    .parse(&read)
                    .id_salt(amount),
            )
        },
    );
    if v != before {
        cx.set(amount, v);
    }
    cx.text(
        pos2(bx + 184.0, y),
        Align2::LEFT_CENTER,
        "→",
        BODY.sized(13.0),
        SKIN.ink_2(),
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

/// The 3D blueprint hardware drawn behind every screen, as a layer of the kit's faceplate.
impl Backdrop for Bg3d {
    fn prepare(&mut self, ctx: &egui::Context) {
        // Render at the display's physical resolution, whatever the zoom.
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
        self.set_backing_scale(backing_scale);
        // With the pointer away the parallax returns to the middle.
        if ctx.input(|i| i.pointer.hover_pos()).is_none() {
            Bg3d::set_pointer(self, 0.0, 0.0);
        }
    }

    fn step(&mut self, _dt: f32) {
        // The scene keeps wall-clock time of its own (frames come unevenly while idle).
        if self.is_visible() {
            self.step_realtime();
        }
    }

    fn set_page(&mut self, page: usize) {
        if let Some((p, _)) = PAGES.get(page) {
            self.set_view(p.bg_view());
        }
    }

    fn set_pointer(&mut self, x: f32, y: f32) {
        Bg3d::set_pointer(self, x, y);
    }

    fn repaint_after(&self) -> Option<Duration> {
        self.needs_repaint().then_some(AMBIENT_BG_REPAINT_INTERVAL)
    }

    fn shape(&mut self, rect: Rect, skin: &Skin) -> Option<Shape> {
        // The machine is drawn in the skin's ground, ink and accent.
        let rgb = |c: Color32| [c.r(), c.g(), c.b()];
        self.set_palette(Palette::from_rgb(
            rgb(skin.ground),
            rgb(skin.ink),
            rgb(skin.accent),
        ));
        if self.is_visible() {
            Some(Shape::Callback(self.paint_callback(rect)))
        } else if self.has_gl_resources() {
            Some(Shape::Callback(self.release_callback(rect)))
        } else {
            None
        }
    }
}

/// The analyzer meters' scale marks, in dBFS.
const METER_TICKS: [f32; 6] = [-60.0, -40.0, -24.0, -12.0, -6.0, 0.0];

/// Programs on a page of the list, and banks on a page of theirs.
const PROGRAMS_PER_PAGE: usize = 28;
const BANKS_PER_PAGE: usize = 14;

/// The choices for oscillators 3 and 4, in the selectors' order.
const DIGITAL_OSCS: [DigitalOsc; 3] = [DigitalOsc::Stock, DigitalOsc::Hq, DigitalOsc::Math];

/// [`Gui::banks_seen`] when the library must be read again whatever has changed.
const STALE: u64 = u64::MAX;

/// The status of a change to the library on a system without a data folder.
const NO_DATA_FOLDER: &str = "NO DATA FOLDER ON THIS SYSTEM";

/// The columns of a bank row: its place, name, number of programs and where it came from.
const BANK_COLUMNS: &[(&str, f32)] = &[("", 10.0), ("", 66.0), ("", 420.0), ("", 570.0)];

/// Where `bank` came from.
const fn bank_source(bank: &Bank) -> &'static str {
    match bank.id {
        banks::Id::Factory(_) => "FACTORY",
        banks::Id::Imported(_) => "IMPORTED",
    }
}

/// `n` programs, in words.
fn program_count(n: usize) -> String {
    format!("{n} PROGRAM{}", if n == 1 { "" } else { "S" })
}

/// `‹ PAGE n OF m ›` over a list on PROGRAMS, stepping `page` (0-based).
fn pager(cx: &mut Cx, page: &mut usize, pages: usize) {
    let label = format!("PAGE {} OF {}", *page + 1, pages);
    let r = cx.text(
        pos2(808.0, 150.0),
        Align2::RIGHT_CENTER,
        &label,
        Type::STATUS,
        SKIN.ink_2(),
    );
    let prev = cx.text(
        pos2(r.min.x - 16.0, 150.0),
        Align2::RIGHT_CENTER,
        "‹",
        BODY.sized(22.0),
        SKIN.ink_2(),
    );
    let next = cx.text(
        pos2(812.0 + 10.0, 150.0),
        Align2::LEFT_CENTER,
        "›",
        BODY.sized(22.0),
        SKIN.ink_2(),
    );
    if cx
        .ui
        .interact(
            prev.expand(8.0),
            egui::Id::unique("pg-prev"),
            Sense::click(),
        )
        .clicked()
    {
        *page = page.saturating_sub(1);
    }
    if cx
        .ui
        .interact(
            next.expand(8.0),
            egui::Id::unique("pg-next"),
            Sense::click(),
        )
        .clicked()
    {
        *page = (*page + 1).min(pages - 1);
    }
}

/// What a [`name_field`] reports.
enum Typed {
    Open,
    /// Enter: the text typed.
    Done(String),
    /// Escape.
    Cancelled,
}

/// The kit's field for a name in `rect`, of up to `len` characters, with the keyboard.
fn name_field(cx: &mut Cx, rect: Rect, buf: &mut String, hint: &str, len: usize) -> Typed {
    let resp = at(cx.ui, rect, "rename", egui::Layout::default(), |ui| {
        ui.add(
            Field::editable(buf)
                .font(text::sans(22.0))
                .hint(hint)
                .char_limit(len)
                .width(rect.width())
                .height(rect.height()),
        )
    });
    if !resp.has_focus() && !resp.lost_focus() {
        resp.request_focus();
    }
    if resp.lost_focus() && cx.ui.input(|i| i.key_pressed(egui::Key::Enter)) {
        Typed::Done(buf.clone())
    } else if cx.ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        Typed::Cancelled
    } else {
        Typed::Open
    }
}

/// The columns of a program row: its number, then its name (or description).
const PROGRAM_COLUMNS: &[(&str, f32)] = &[("", 10.0), ("", 66.0)];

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

/// An open OS file dialog: what it gives when the user is done with it.
type DialogFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;
/// The OS file dialog's choice of files to open.
type PickFuture = DialogFuture<Option<Vec<rfd::FileHandle>>>;
/// The OS file dialog's choice of a file to save.
type SaveFuture = DialogFuture<Option<rfd::FileHandle>>;

/// Opens a file dialog and puts its future in `slot`, to be polled once per frame.
/// (`zerosize_dialog` keeps a modal panel out of the frame on macOS.)
fn open_dialog<T: 'static>(
    slot: &Arc<Mutex<Option<DialogFuture<T>>>>,
    make: impl FnOnce() -> DialogFuture<T>,
) {
    *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(make());
}

/// The choice of target on PROGRAMS, in the order its segment shows them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportTo {
    EditBuffer,
    Slot,
}

/// Where EXPORT sends a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportTarget {
    /// The instrument's edit buffer: loading the file replaces the sound it is playing, and
    /// nothing is stored.
    EditBuffer,
    /// A program slot: loading the file stores the program in `bank` (0–3) as `prog`
    /// (0–127), as the wire numbers them.
    Slot { bank: u8, prog: u8 },
}

/// A program made ready for the instrument: the bytes of its `.syx` and how many Bluebox
/// settings were lowered to make it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Export {
    bytes: Vec<u8>,
    lowered: usize,
}

/// The `.syx` of `program` for `target`. Bluebox additions are lowered first (see
/// [`table::for_hardware`]); the filter model is not in the dump, so the instrument plays
/// its stock filter, and a model other than that counts as lowered too. A slot's dump is
/// followed by the program's `name`, when it has one, for the same slot.
fn export_program(
    program: &[u8; 192],
    filter: FilterType,
    target: ExportTarget,
    name: Option<&str>,
) -> Export {
    let (hardware, mut lowered) = table::for_hardware(program);
    if filter != FilterType::Cem3396 {
        lowered += 1;
    }
    let bytes = match target {
        // An edit-buffer dump names no slot, and a name message needs one: it goes unnamed.
        ExportTarget::EditBuffer => engine::program_message(&hardware),
        ExportTarget::Slot { bank, prog } => {
            let mut m = engine::program_dump_message(bank, prog, &hardware);
            if let Some(name) = name.filter(|n| !n.trim().is_empty()) {
                m.extend(engine::program_name_message(bank, prog, name));
            }
            m
        }
    };
    Export { bytes, lowered }
}

/// The file name the save dialog offers: the program's `name` made safe for a file name on
/// every system, else `bluebox-<stamp>`; with `.syx`. Characters are first brought to ASCII
/// as for the instrument ([`engine::ascii_char`]), then any character a file system
/// forbids becomes `_`, and leading or trailing spaces and dots go.
fn export_file_name(name: Option<&str>, stamp: u64) -> String {
    let safe = name.map_or_else(String::new, |name| {
        name.chars()
            .map(|c| match engine::ascii_char(c) {
                b'/' | b'\\' | b':' | b'*' | b'?' | b'"' | b'<' | b'>' | b'|' => '_',
                b => char::from(b),
            })
            .collect::<String>()
            .trim_matches([' ', '.'])
            .to_owned()
    });
    if safe.is_empty() {
        format!("bluebox-{stamp}.syx")
    } else {
        format!("{safe}.syx")
    }
}

/// Writes `export` to `path` (making its folder); returns the status line, which counts
/// what was lowered.
fn write_export(path: &std::path::Path, export: &Export) -> String {
    let result = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(path, &export.bytes));
    match (result, export.lowered) {
        (Ok(()), 0) => format!("WROTE {}", shown(path)),
        (Ok(()), n) => format!(
            "WROTE {} · {n} BLUEBOX SETTING{} LOWERED",
            shown(path),
            if n == 1 { "" } else { "S" }
        ),
        (Err(e), _) => format!("EXPORT FAILED: {e}"),
    }
}

/// The folder the save dialog opens in: `exports` in the data folder, made if need be.
fn exports_dir() -> Option<PathBuf> {
    let dir = crate::settings::data_dir()?.join("exports");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// Seconds since the Unix epoch, for default file names.
fn unix_time() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Headless rendering of the editor, for the documentation screenshots
/// (`examples/screenshots.rs`). Not part of the plugin.
#[doc(hidden)]
pub mod snapshot {
    use super::{
        Arc, BlueboxParams, Gui, PAGES, ParamSetter, Shared, Stepper, egui, entry, entry_key,
        format_param, setup,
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
            Stepper::set_list_open(&self.ctx, ("picker", n), true);
        }

        /// Opens the typed-value field of parameter `n`, as a double-click on it would.
        pub fn open_entry(&mut self, n: usize) {
            let text = format_param(n, self.gui.params.values[n].value());
            entry::open(&self.ctx, entry_key(n), text);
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
            let mut out = ctx.run_ui(input.clone(), |ui| self.gui.frame(ui, &setter));
            for _ in 0..3 {
                textures.append(std::mem::take(&mut out.textures_delta));
                out = ctx.run_ui(input.clone(), |ui| self.gui.frame(ui, &setter));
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
    use crate::banks::{name_text, parse_programs};
    use nih_plug::editor::spawn_editor;
    use nih_plug::prelude::{
        GuiContext, Param, ParamPtr, ParentWindowHandle, PluginApi, PluginState,
    };
    use nih_plug_egui::{must_paint, next_repaint};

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

    /// A run of glyphs drawn as one shape: its text, rect, colour and size.
    struct Piece {
        text: String,
        rect: Rect,
        color: Color32,
        size: f32,
    }

    /// The text shapes in `shape`, in drawing order; `None` marks any other shape.
    fn pieces(shape: &Shape, out: &mut Vec<Option<Piece>>) {
        match shape {
            Shape::Text(t) => out.push(Some(Piece {
                text: t.galley.text().to_owned(),
                rect: t.galley.rect.translate(t.pos.to_vec2()),
                color: t.fallback_color,
                size: t
                    .galley
                    .job
                    .sections
                    .first()
                    .map_or(0.0, |s| s.format.font_id.size),
            })),
            Shape::Vec(v) => v.iter().for_each(|s| pieces(s, out)),
            _ => out.push(None),
        }
    }

    /// The texts drawn by `shapes`. The kit draws tracked text a glyph at a time; glyphs
    /// drawn one after another on one line, in one colour and size and at most a letter
    /// spacing apart, are read back as the one text they spell.
    fn texts_of(shapes: &[Option<Piece>]) -> Vec<Drawn> {
        let mut out: Vec<(Drawn, Color32, f32)> = Vec::new();
        let mut joinable = false;
        for piece in shapes {
            let Some(p) = piece else {
                joinable = false;
                continue;
            };
            if joinable && let Some((last, color, size)) = out.last_mut() {
                let gap = p.rect.min.x - last.rect.max.x;
                if *color == p.color
                    && (*size - p.size).abs() < 0.01
                    && (last.rect.center().y - p.rect.center().y).abs() < 0.5
                    && (-2.5..=5.5).contains(&gap)
                {
                    last.text.push_str(&p.text);
                    last.rect = last.rect.union(p.rect);
                    continue;
                }
            }
            out.push((
                Drawn {
                    text: p.text.clone(),
                    rect: p.rect,
                },
                p.color,
                p.size,
            ));
            joinable = true;
        }
        out.into_iter().map(|(d, _, _)| d).collect()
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
    fn factory() -> Vec<Program> {
        (0..3u8)
            .map(|i| Program {
                bank: usize::from(i / 2),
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

    /// The banks of [`factory`].
    fn factory_banks() -> Vec<Bank> {
        let dumps: Vec<Vec<u8>> = factory()
            .iter()
            .map(|p| dump(p.bank as u8, p.prog, &p.params))
            .collect();
        let file = crate::settings::data_dir().unwrap().join("fixture.syx");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, dumps.concat()).unwrap();
        let place = banks::Place {
            programs_file: Some(file.clone()),
            data: file.with_file_name("no-library"),
        };
        let banks = place.load().banks;
        std::fs::remove_file(file).unwrap();
        banks
    }

    impl Harness {
        fn new() -> Self {
            let shared = engine::shared();
            let params = Arc::new(BlueboxParams::new(&shared));
            let ctx = egui::Context::default();
            setup(&ctx);
            let mut gui = Gui::new(params.clone(), shared.clone());
            gui.programs = Some(factory());
            gui.banks = factory_banks();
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
            // As the window does: egui learns the held modifiers from an event.
            let mut events = events;
            events.insert(0, egui::Event::ModifiersChanged(self.mods));
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W, H))),
                time: Some(self.time),
                events,
                ..egui::RawInput::default()
            };
            let ctx = self.ctx.clone();
            let setter = ParamSetter::new(&self.host);
            let mut out = ctx.run_ui(input, |ui| self.gui.frame(ui, &setter));
            // Only the shapes are read; nothing uploads the textures.
            out.textures_delta.clear();
            let mut all = Vec::new();
            for s in &out.shapes {
                pieces(&s.shape, &mut all);
            }
            texts_of(&all)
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
        assert!((metrics::BUTTON_H - 36.0).abs() < f32::EPSILON);
        assert!((metrics::HEADER_H - 60.0).abs() < f32::EPSILON);
    }

    #[test]
    fn the_skin_is_the_blueprint_palette() {
        assert_eq!(SKIN, Skin::BLUEPRINT);
        assert_eq!(SKIN.ground, Color32::from_rgb(0x1e, 0x4d, 0xa8));
        assert_eq!(SKIN.ink, Color32::from_rgb(0xf4, 0xf7, 0xff));
        assert_eq!(SKIN.accent, Color32::from_rgb(0xff, 0x7a, 0x3d));
        // Every neutral is an opaque mix of ground toward ink.
        for c in [
            SKIN.ink_2(),
            SKIN.ink_3(),
            SKIN.line_hi(),
            SKIN.grid(),
            SKIN.line(),
        ] {
            assert_eq!(c.a(), 255);
        }
        assert_eq!(st(1.5, SKIN.ink), Stroke::new(1.5_f32, SKIN.ink));
        // The 3D background takes its colours from the skin.
        let rgb = |c: Color32| [c.r(), c.g(), c.b()];
        let p = Palette::from_rgb(rgb(SKIN.ground), rgb(SKIN.ink), rgb(SKIN.accent));
        assert_eq!(p.ground, Palette::BLUEPRINT.ground);
        assert_eq!(p.ink, Palette::BLUEPRINT.ink);
        assert_eq!(p.accent, Palette::BLUEPRINT.accent);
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
            assert!((b.height() - metrics::BUTTON_H).abs() < 1e-4);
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
        assert_eq!(parse_programs(&[]), []);
        assert_eq!(parse_programs(&[0xF0, 0xF7]), []);
        // Another device's dump is not ours.
        let mut other = dump(0, 0, &a);
        other[2] = 0x21;
        assert_eq!(parse_programs(&other), []);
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
        assert_eq!(name_text(b"  Sync Lead     "), Some("Sync Lead".into()));
        assert_eq!(name_text(b"                "), None);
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

    /// The AMP page's stepper (parameter 49, mono 16 at y 482): its value's rect and the
    /// centres of its left and right chevrons, which the kit draws as lines beside the
    /// value (4 points away, in cells twice the chevron's size).
    fn amp_stepper(h: &Harness, texts: &[Drawn]) -> (Rect, Pos2, Pos2) {
        let shown = format_param(49, h.params.values[49].value());
        let value = texts
            .iter()
            .find(|d| d.text == shown && (d.rect.center().y - 482.0).abs() < 4.0)
            .expect("the stepper's value")
            .rect;
        let (l, r) = chevrons(value, 16.0);
        (value, l, r)
    }

    /// The chevron centres of a stepper whose value, in mono `size`, is drawn at `value`.
    fn chevrons(value: Rect, size: f32) -> (Pos2, Pos2) {
        let half = (2.0 * chevron_size(size)).max(18.0) / 2.0;
        let y = value.center().y;
        (
            pos2(value.min.x - 4.0 - half, y),
            pos2(value.max.x + 4.0 + half, y),
        )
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
        // The value between the stepper's chevrons.
        let at = amp_stepper(&h, &t).0.center();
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
    fn a_typed_filter_model_may_leave_out_its_mark() {
        for (typed, want) in [
            ("transistor ladder", FilterType::Ladder),
            ("Vocal Formant*", FilterType::Formant),
            ("cem3396 lp", FilterType::Cem3396),
        ] {
            let mut h = Harness::new();
            let t = h.show(Page::Filter);
            let at = find(&t, "CEM3396 LP").rect.center();
            h.double_click(at);
            h.type_enter(typed);
            let sets = h.filter_type_sets();
            if want == FilterType::Cem3396 {
                assert!(sets.is_empty() || sets == [want], "{typed}: {sets:?}");
            } else {
                assert_eq!(sets, [want], "{typed}");
            }
        }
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
        let params = h.gui.programs.as_ref().unwrap()[0].params;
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
        let named = h.gui.programs.as_ref().unwrap()[1].params;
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
        gui.programs = Some(factory());
        gui.banks = factory_banks();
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
    fn osc_3_and_4_show_the_wave_they_play() {
        let mut h = Harness::new();
        h.gui.osc = 2;
        let shows = |t: &[Drawn], what: &str| t.iter().any(|d| d.text.contains(what));
        // HQ is the default: Bluebox's wave of that number until it is imported.
        let t = h.show(Page::Osc);
        assert!(shows(&t, "OSC 3 · BLUEBOX WAVESHAPE"));
        for (choice, osc, want) in [
            ("MATH*", DigitalOsc::Math, "MATH OSC · CLASSIC"),
            ("STOCK", DigitalOsc::Stock, "BLUEBOX WAVESHAPE"),
            ("HQ*", DigitalOsc::Hq, "BLUEBOX WAVESHAPE"),
        ] {
            h.click_text(choice);
            assert_eq!(h.gui.params.settings().digital_osc, osc);
            for (i, name) in [(2, "OSC 3 · "), (3, "OSC 4 · ")] {
                h.gui.osc = i;
                let t = h.settle();
                assert!(shows(&t, &format!("{name}{want}")), "{choice} on {name}");
            }
        }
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
    fn exporting_writes_the_file_chosen() {
        let dir = std::env::temp_dir().join(format!("bluebox-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p = table::init_program();
        let export = export_program(&p, FilterType::Cem3396, ExportTarget::EditBuffer, None);
        assert_eq!(export.lowered, 0);
        // The folder is made if need be.
        let path = dir.join("sub").join("Pad.syx");
        let line = write_export(&path, &export);
        assert_eq!(line, format!("WROTE {}", shown(&path)));
        assert_eq!(std::fs::read(&path).unwrap(), engine::program_message(&p));
        // A file where the folder goes fails, and says so.
        std::fs::write(dir.join("file"), b"").unwrap();
        let line = write_export(&dir.join("file").join("x.syx"), &export);
        assert!(line.starts_with("EXPORT FAILED: "), "{line}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_save_dialog_opens_in_the_exports_folder() {
        let dir = exports_dir().unwrap();
        assert_eq!(dir, crate::settings::data_dir().unwrap().join("exports"));
        assert!(dir.is_dir());
    }

    #[test]
    fn exporting_lowers_bluebox_additions_for_the_instrument() {
        let mut p = table::init_program();
        let at = |name: &str| table::PROGRAM.iter().position(|s| s.name == name).unwrap();
        p[at("Mod 1 Destination")] = 69; // FM 3→1*
        p[at("Mod 1 Source")] = 26; // OSC 2*
        let (hardware, n) = table::for_hardware(&p);
        assert_eq!(n, 2);
        assert_eq!(hardware[at("Mod 1 Destination")], 0);
        assert_eq!(hardware[at("Mod 1 Source")], 0);
        // The filter model counts too.
        let export = export_program(&p, FilterType::Ladder, ExportTarget::EditBuffer, None);
        assert_eq!(export.lowered, 3);
        assert_eq!(export.bytes, engine::program_message(&hardware));
        let slot = ExportTarget::Slot { bank: 2, prog: 9 };
        let stored = export_program(&p, FilterType::Cem3396, slot, None);
        assert_eq!(stored.lowered, 2);
        assert_eq!(stored.bytes, engine::program_dump_message(2, 9, &hardware));
        // The status line counts them.
        let dir = std::env::temp_dir().join(format!("bluebox-lowered-{}", std::process::id()));
        let line = write_export(&dir.join("a.syx"), &export);
        assert!(line.ends_with(" · 3 BLUEBOX SETTINGS LOWERED"), "{line}");
        let line = write_export(
            &dir.join("b.syx"),
            &Export {
                lowered: 1,
                ..export
            },
        );
        assert!(line.ends_with(" · 1 BLUEBOX SETTING LOWERED"), "{line}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_slot_export_stores_the_program_and_its_name() {
        let p = table::init_program();
        let slot = ExportTarget::Slot { bank: 3, prog: 127 };
        let named = export_program(&p, FilterType::Cem3396, slot, Some("Glass Bells"));
        assert_eq!(
            named.bytes,
            [
                engine::program_dump_message(3, 127, &p),
                engine::program_name_message(3, 127, "Glass Bells"),
            ]
            .concat()
        );
        // Read back as a programs file, it is that program in that slot, with that name.
        let list = parse_programs(&named.bytes);
        assert_eq!(list.len(), 1);
        assert_eq!((list[0].bank, list[0].prog), (3, 127));
        assert_eq!(list[0].params, p);
        assert_eq!(list[0].name.as_deref(), Some("Glass Bells"));
        // No name, or a blank one: the dump alone.
        for name in [None, Some("  ")] {
            let plain = export_program(&p, FilterType::Cem3396, slot, name);
            assert_eq!(plain.bytes, engine::program_dump_message(3, 127, &p));
        }
        // The edit buffer has no slot, so no name.
        let buffer = export_program(&p, FilterType::Cem3396, ExportTarget::EditBuffer, Some("X"));
        assert_eq!(buffer.bytes, engine::program_message(&p));
    }

    #[test]
    fn export_files_are_named_after_their_program() {
        assert_eq!(export_file_name(Some("Glass Bells"), 7), "Glass Bells.syx");
        assert_eq!(
            export_file_name(None, 1_700_000_000),
            "bluebox-1700000000.syx"
        );
        // Characters file systems forbid become `_`; non-ASCII as for the instrument.
        assert_eq!(export_file_name(Some("A/B: C?"), 7), "A_B_ C_.syx");
        assert_eq!(export_file_name(Some("Crème \\ <1>"), 7), "Creme _ _1_.syx");
        // Leading and trailing dots and spaces go; nothing left falls back to the time.
        assert_eq!(export_file_name(Some(" ..Pad. "), 7), "Pad.syx");
        assert_eq!(export_file_name(Some("..."), 7), "bluebox-7.syx");
        assert_eq!(export_file_name(Some("日本"), 7), "bluebox-7.syx");
    }

    #[test]
    fn the_export_target_is_chosen_on_programs() {
        let mut h = Harness::new();
        let t = h.show(Page::Programs);
        assert!(has(&t, "EXPORT TO"));
        assert!(has(&t, "REPLACES THE SOUND PLAYING"));
        assert!(!has(&t, "PROGRAM"));
        assert_eq!(h.gui.export_target_chosen(), ExportTarget::EditBuffer);
        // A slot starts at the selected program's.
        let t = h.click_text("BANK SLOT");
        assert!(!has(&t, "REPLACES THE SOUND PLAYING"));
        assert!(has(&t, "001"));
        assert_eq!(
            h.gui.export_target_chosen(),
            ExportTarget::Slot { bank: 0, prog: 0 }
        );
        // It follows the selection: the third program is bank 2's program 3.
        h.gui.selected = 2;
        let t = h.settle();
        let prog = t.iter().rfind(|d| d.text == "003").map(|d| d.rect).unwrap();
        assert!(prog.min.y > find(&t, "EXPORT TO").rect.max.y);
        assert_eq!(
            h.gui.export_target_chosen(),
            ExportTarget::Slot { bank: 1, prog: 2 }
        );
        // Its steppers move it; the wire numbers are one less than those shown.
        h.click(pos2(prog.max.x + 14.0, prog.center().y));
        let t = h.settle();
        assert!(t.iter().any(|d| d.text == "004"));
        assert_eq!(
            h.gui.export_target_chosen(),
            ExportTarget::Slot { bank: 1, prog: 3 }
        );
        // Back to the edit buffer.
        h.click_text("EDIT BUFFER");
        assert_eq!(h.gui.export_target_chosen(), ExportTarget::EditBuffer);
    }

    #[test]
    fn exports_take_the_programs_name() {
        let mut h = Harness::new();
        h.show(Page::Programs);
        let edit = h.params.program();
        assert_eq!(h.gui.export_name(&edit), None);
        // The loaded program's name: from the file, else the user's own for it.
        h.gui.loaded = Some(1);
        assert_eq!(h.gui.export_name(&edit).as_deref(), Some("Glass Bells"));
        let rename = |h: &Harness, p: &[u8; 192], name: &str| {
            h.params.settings.write().unwrap().rename_program(p, name);
        };
        let loaded = factory()[1].params;
        rename(&h, &loaded, "My Bells");
        assert_eq!(h.gui.export_name(&edit).as_deref(), Some("My Bells"));
        // The user's name for the edit buffer itself comes first.
        rename(&h, &edit, "Edited");
        assert_eq!(h.gui.export_name(&edit).as_deref(), Some("Edited"));
        h.gui.loaded = None;
        assert_eq!(h.gui.export_name(&edit).as_deref(), Some("Edited"));
    }

    /// ⌘A or Ctrl+A.
    fn select_all() -> egui::Event {
        egui::Event::Key {
            key: egui::Key::A,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::COMMAND,
        }
    }

    /// A program told from others by `v`, and the message that stores it.
    fn sound(bank: u8, prog: u8, v: u8) -> Vec<u8> {
        let mut p = table::init_program();
        p[16] = v;
        engine::program_dump_message(bank, prog, &p)
    }

    /// This test's data folder, empty.
    fn empty_data() -> PathBuf {
        let data = crate::settings::data_dir().unwrap();
        let _ = std::fs::remove_dir_all(&data);
        std::fs::create_dir_all(&data).unwrap();
        data
    }

    impl Harness {
        /// Imports a file of `dumps` named `name`, as the dialog hands a choice over.
        fn import(&mut self, name: &str, dumps: &[Vec<u8>]) -> Vec<Drawn> {
            let file = crate::settings::data_dir().unwrap().join(name);
            std::fs::write(&file, dumps.concat()).unwrap();
            let picked = Some(vec![rfd::FileHandle::from(file)]);
            *self.gui.pick_banks.lock().unwrap() = Some(Box::pin(std::future::ready(picked)));
            self.settle()
        }

        fn bank_names(&self) -> Vec<&str> {
            self.gui.banks.iter().map(|b| b.name.as_str()).collect()
        }
    }

    /// The imported banks of the library in this test's data folder.
    fn imports(h: &Harness) -> Vec<&str> {
        let names = h.bank_names();
        names
            .into_iter()
            .filter(|n| !n.starts_with("FACTORY "))
            .collect()
    }

    #[test]
    fn imported_waves_play_on_osc_3_and_4_at_once() {
        empty_data();
        let mut h = Harness::new();
        let wave = crate::waves::tests::dump;
        h.gui.osc = 2;
        let _ = h.show(Page::Programs);
        let set = |h: &Harness, to| h.gui.params.settings.write().unwrap().digital_osc = to;
        set(&h, DigitalOsc::Math);
        let restarts = |h: &mut Harness| {
            h.controls()
                .iter()
                .filter(|c| matches!(c, Control::Restart(s) if s.digital_osc == DigitalOsc::Hq))
                .count()
        };
        let t = h.import("dumps.syx", &[wave(0, 1), wave(1, 2)]);
        assert!(has(&t, "ADDED 2 WAVES FOR OSC 3/4"));
        assert_eq!(restarts(&mut h), 1);
        let t = h.show(Page::Osc);
        assert!(t.iter().any(|d| d.text.contains("· IMPORTED WAVESHAPE")));
        // On HQ already, new waves restart the engine as well, and known ones do not.
        h.import("dumps.syx", &[wave(1, 3)]);
        assert_eq!(restarts(&mut h), 1);
        h.import("dumps.syx", &[wave(1, 3)]);
        assert_eq!(restarts(&mut h), 0);
    }

    #[test]
    fn importing_adds_a_bank_and_shows_it() {
        let data = empty_data();
        let mut h = Harness::new();
        let t = h.show(Page::Programs);
        assert!(has(&t, "IMPORT .SYX") && has(&t, "MANAGE") && has(&t, "FACTORY 1"));
        let named = [
            sound(2, 40, 98),
            sound(2, 41, 99),
            engine::program_name_message(2, 40, "Night Bus"),
        ];
        let t = h.import("Night_Set.syx", &named);
        assert!(has(&t, "ADDED Night Set"));
        assert!(has(&t, "Night Set · PROGRAM"));
        assert!(has(&t, "Night Bus"));
        // The sound playing is untouched, and another instance finds the bank there.
        assert_eq!(h.sets(), []);
        assert_eq!(imports(&h), ["Night Set"]);
        let mut other = Harness::new();
        other.gui.banks_seen = STALE;
        other.show(Page::Programs);
        assert_eq!(imports(&other), ["Night Set"]);
        // An edit-buffer dump plays at once, and HOME can undo it.
        let mut p = table::init_program();
        p[16] = 99;
        let t = h.import("edit.syx", &[engine::program_message(&p)]);
        assert!(has(&t, "LOADED THE EDIT BUFFER"));
        assert!(h.sets().contains(&(16, 99)));
        assert_eq!(h.gui.reference, p);
        assert_eq!(h.gui.loaded, None);
        assert_eq!(h.gui.hist.len(), 1);
        // With a bank in the file it does not, and a program on its own does.
        h.host.sets.lock().unwrap().clear();
        let mixed = [
            sound(0, 0, 1),
            sound(0, 1, 2),
            engine::program_message(&table::init_program()),
        ];
        h.import("mixed.syx", &mixed);
        assert_eq!(h.sets(), []);
        assert_eq!(h.gui.reference, p);
        h.import("one.syx", &[sound(0, 0, 77)]);
        assert!(h.sets().contains(&(16, 77)));
        assert_eq!(h.gui.reference[16], 77);
        assert_eq!(h.gui.loaded, Some(h.gui.selected));
        assert_eq!(h.gui.hist.len(), 2);
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn removing_an_imported_bank_asks_and_then_deletes_it() {
        let data = empty_data();
        let mut h = Harness::new();
        h.show(Page::Programs);
        h.import("Set.syx", &[sound(0, 0, 10), sound(0, 1, 11)]);
        h.import("Other.syx", &[sound(0, 0, 20), sound(0, 1, 21)]);
        let files = || {
            let dir = std::fs::read_dir(data.join("banks")).unwrap();
            let names = dir.map(|e| e.unwrap().file_name().into_string().unwrap());
            names.filter(|n| n.starts_with("bank-")).count()
        };
        assert_eq!(files(), 2);
        // The program playing comes from the bank that goes.
        h.gui.bank = h.gui.banks.iter().position(|b| b.name == "Set").unwrap();
        let bank = h.gui.bank;
        h.gui.loaded = h.gui.programs.iter().flatten().position(|p| p.bank == bank);
        h.click_text("MANAGE");
        let t = h.click_text("REMOVE");
        assert!(has(&t, "Delete this bank and its 2 programs?"));
        assert!(has(&t, "This cannot be undone."));
        assert!(!has(&t, "REMOVE") && !has(&t, "OPEN"));
        // CANCEL, Escape and choosing another bank all keep it.
        h.click_text("CANCEL");
        h.click_text("REMOVE");
        h.frame(vec![key(egui::Key::Escape)]);
        assert!(has(&h.settle(), "REMOVE"));
        h.click_text("REMOVE");
        let t = h.click_text("Other");
        assert!(has(&t, "REMOVE") && !has(&t, "DELETE BANK"));
        assert_eq!(files(), 2);
        h.click_text("Set");
        h.click_text("REMOVE");
        let t = h.click_text("DELETE BANK");
        assert!(has(&t, "DELETED Set"));
        assert_eq!(imports(&h), ["Other"]);
        assert_eq!(files(), 1);
        // The sound goes on; it only has no slot any more.
        assert_eq!(h.sets(), []);
        assert_eq!(h.gui.loaded, None);
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn a_factory_bank_is_hidden_and_restored() {
        let data = empty_data();
        std::fs::write(
            data.join(bluebox_board::files::PROGRAMS_SYX),
            [sound(0, 0, 1), sound(1, 0, 2)].concat(),
        )
        .unwrap();
        // The programs are read from the folder that has the OS files.
        for file in [bluebox_board::files::PIC_HEX, bluebox_board::files::DSP_SYX] {
            std::fs::write(data.join(file), []).unwrap();
        }
        let mut h = Harness::new();
        h.gui.banks_seen = STALE;
        h.show(Page::Programs);
        assert_eq!(h.bank_names(), ["FACTORY 1", "FACTORY 2"]);
        let t = h.click_text("MANAGE");
        assert!(!has(&t, "RESTORE FACTORY BANKS"));
        let t = h.click_text("REMOVE");
        assert!(has(&t, "RESTORE FACTORY BANKS puts it back."));
        h.click_text("REMOVE BANK");
        assert_eq!(h.bank_names(), ["FACTORY 2"]);
        h.click_text("RESTORE FACTORY BANKS");
        assert_eq!(h.bank_names(), ["FACTORY 1", "FACTORY 2"]);
        assert!(!has(&h.settle(), "RESTORE FACTORY BANKS"));
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn banks_are_opened_renamed_and_moved() {
        let data = empty_data();
        let mut h = Harness::new();
        h.show(Page::Programs);
        h.import("A.syx", &[sound(0, 0, 10), sound(0, 1, 11)]);
        h.import("B.syx", &[sound(0, 5, 20), sound(0, 6, 21)]);
        h.click_text("MANAGE");
        // The bank shown is the one selected; its name is typed over.
        h.click_text("RENAME");
        h.settle();
        h.frame(vec![select_all()]);
        h.frame(vec![egui::Event::Text("Deep Space".into())]);
        h.frame(vec![key(egui::Key::Enter)]);
        let t = h.settle();
        assert!(has(&t, "Deep Space"));
        assert_eq!(imports(&h), ["A", "Deep Space"]);
        // The row's arrows move it, and it stays selected.
        let row = find(&t, "Deep Space").rect.center().y;
        let up = pos2(808.0 - 40.0, row);
        h.click(up);
        h.settle();
        assert_eq!(imports(&h), ["Deep Space", "A"]);
        assert_eq!(h.gui.banks[h.gui.bank].name, "Deep Space");
        // OPEN shows its programs.
        let t = h.click_text("OPEN");
        assert!(has(&t, "Deep Space · PROGRAM") && has(&t, "MANAGE"));
        let chosen = &h.gui.programs.as_ref().unwrap()[h.gui.selected];
        assert_eq!((chosen.prog, chosen.params[16]), (5, 20));
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn a_bank_exports_for_a_hardware_bank_and_imports_back() {
        let data = empty_data();
        let mut h = Harness::new();
        h.show(Page::Programs);
        let name = engine::program_name_message(1, 7, "Pad");
        h.import("Set.syx", &[sound(1, 7, 30), name, sound(1, 9, 31)]);
        let bank = h.gui.bank;
        h.gui.export_bank(bank, 3);
        let export = h.gui.pending_export.take().unwrap();
        *h.gui.save.lock().unwrap() = None;
        let list = parse_programs(&export.bytes);
        let slots: Vec<_> = list
            .iter()
            .map(|p| (p.bank, p.prog, p.params[16]))
            .collect();
        assert_eq!(slots, [(3, 7, 30), (3, 9, 31)]);
        assert_eq!(list[0].name.as_deref(), Some("Pad"));
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn a_reopened_window_paints_with_the_font_atlas_it_was_laid_out_for() {
        let mut h = Harness::new();
        h.show(Page::Programs);
        // Let the background's camera settle: from then on not every pass is painted.
        let start = Instant::now();
        while h.gui.bg3d.is_transitioning() {
            assert!(start.elapsed() < Duration::from_secs(30));
            h.frame(vec![]);
            std::thread::sleep(Duration::from_millis(5));
        }
        h.gui.last_interaction = None;
        h.gui.last_pointer_pos = None;
        // The host opens the window again: the editor's state stays, egui starts afresh.
        let ctx = egui::Context::default();
        setup(&ctx);
        let window = h.params.editor_state.size();
        let window = vec2(window.0 as f32, window.1 as f32);
        let mut uploaded = [0, 0];
        let mut scale = 0.0;
        let mut idle = false;
        for n in 0..8 {
            let points = window / ctx.zoom_factor();
            let input = egui::RawInput {
                time: Some(f64::from(n) * 0.015),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, points)),
                ..Default::default()
            };
            let setter = ParamSetter::new(&h.host);
            let mut out = ctx.run_ui(input, |ui| h.gui.frame(ui, &setter));
            let delay = out.viewport_output[&egui::ViewportId::ROOT].repaint_delay;
            idle |= !delay.is_zero();
            if !must_paint(n == 0, delay, &out.textures_delta) {
                out.textures_delta.clear();
                continue;
            }
            scale = out.pixels_per_point;
            for (id, deltas) in &out.textures_delta.set {
                for delta in deltas {
                    if *id == egui::TextureId::default() && delta.is_whole() {
                        uploaded = delta.image.size();
                    }
                }
            }
            out.textures_delta.clear();
        }
        // Passes were left unpainted, yet the window shows the layout at its own scale, with
        // the atlas its text points into.
        assert!(idle);
        assert!((scale - ctx.pixels_per_point()).abs() < 1e-6);
        assert_eq!(
            uploaded,
            ctx.fonts(|f| -> [usize; 2] { f.font_image_size() })
        );
    }

    /// An editor whose window library finds no OpenGL.
    struct NoOpenGl;

    impl Editor for NoOpenGl {
        fn spawn(
            &self,
            _: ParentWindowHandle,
            _: Arc<dyn GuiContext>,
        ) -> Box<dyn std::any::Any + Send> {
            panic!("no OpenGL")
        }
        fn size(&self) -> (u32, u32) {
            (1280, 960)
        }
        fn set_scale_factor(&self, _: f32) -> bool {
            false
        }
        fn param_value_changed(&self, _: &str, _: f32) {}
        fn param_modulation_changed(&self, _: &str, _: f32) {}
        fn param_values_changed(&self) {}
    }

    #[test]
    fn an_editor_that_cannot_open_does_not_take_the_host_down() {
        let parent = ParentWindowHandle::X11Window(0);
        let host = Arc::new(Recorder::default());
        assert!(spawn_editor(&NoOpenGl, parent, host).is_none());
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
            assert!(find(&t, "PANIC").rect.center().y < metrics::HEADER_H);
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

    // The kit's header adds its tools right to left (PANIC first) and draws HOME's
    // previous / next chevrons as lines, and each kit knob draws its value, encoder id and
    // caption together; the texts are otherwise those drawn before the kit. The kit's
    // steppers draw their chevrons as lines too (no ‹ › texts around FILTER's model, AMP's
    // and SEQ's destinations and MOD's sixteen pickers), and the analyzer's scale marks
    // come with the R meter, before its readout. PROGRAMS adds EXPORT's target under its
    // buttons (EXPORT TO, the EDIT BUFFER / BANK SLOT segment and what the edit buffer
    // does) before its note, whose wording follows the save dialog, and IMPORT .SYX by the
    // banks. SETUP no longer has
    // the OFFLINE OSC row, its note or the REFERENCE OSC mark in the engine line (offline
    // renders always use the standard oscillator stepping), nor the TZFM CORE row and its
    // mention in the restart note (thru-zero FM always runs on the linear phase core).
    // OSC and SETUP choose what oscillators 3 and 4 play (STOCK, HQ, MATH).
    // HOME and PROGRAMS each hold one empty string that the kit's text layout now draws as a
    // text shape (it shows nothing).
    const PAGE_FINGERPRINTS: [(&str, u64); 10] = [
        ("HOME", 3_202_182_353_446_955_986),
        ("PROGRAMS", 3_630_525_709_025_200_485),
        ("OSC", 17_969_961_682_687_838_793),
        ("FILTER", 1_208_664_252_862_810_216),
        ("AMP", 3_221_320_830_086_135_393),
        ("MOD", 12_080_639_371_696_352_712),
        ("SEQ", 5_559_911_221_820_381_679),
        ("FX", 7_255_594_558_768_786_465),
        ("ANALYZER", 8_936_988_912_218_441_225),
        ("SETUP", 1_509_687_044_194_748_771),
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
        assert_eq!(at("PANIC").1, 30.0);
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
                    let mut out = snap.render(page, window, ppp);
                    out.textures_delta.clear();
                    let mut all = Vec::new();
                    for s in &out.shapes {
                        pieces(&s.shape, &mut all);
                    }
                    let texts = texts_of(&all);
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
            (Status::WrongOs, "WRONG DSP OS"),
        ] {
            h.shared.set_status(status);
            h.shared.speed_milli.store(1234, Ordering::Relaxed);
            let t = h.show(Page::Home);
            assert!(has(&t, line), "{line}: {:?}", strings(&t));
        }
    }

    #[test]
    fn the_notes_on_setup_break_into_their_lines() {
        let mut h = Harness::new();
        h.gui.page = Page::Setup;
        h.settle();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W, H))),
            ..egui::RawInput::default()
        };
        let ctx = h.ctx.clone();
        let setter = ParamSetter::new(&h.host);
        let mut out = ctx.run_ui(input, |ui| h.gui.frame(ui, &setter));
        out.textures_delta.clear();
        let mut paragraphs = 0;
        for s in &out.shapes {
            if let Shape::Text(t) = &s.shape
                && t.galley.text().contains('\n')
            {
                assert!(t.galley.rows.len() > 1, "{:?}", t.galley.text());
                paragraphs += 1;
            }
        }
        assert!(paragraphs >= 2, "{paragraphs}");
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
    fn the_wrong_dsp_os_is_explained() {
        let mut h = Harness::new();
        h.shared.set_status(Status::WrongOs);
        for (page, name) in PAGES {
            let t = h.show(page);
            assert!(has(&t, "WRONG DSP OS"), "{name}");
            assert_eq!(has(&t, "CHOOSE OS FILES…"), page != Page::Setup, "{name}");
            let why = t
                .iter()
                .any(|d| d.text.contains("DSP OS 3.4 IS FOR") || d.text.contains("version 3.4"));
            assert!(why, "{name}: {:?}", strings(&t));
        }
    }

    #[test]
    fn untested_os_files_play_with_a_warning() {
        let mut h = Harness::new();
        h.shared.set_status(Status::Running);
        assert!(!has(&h.show(Page::Home), "UNTESTED OS"));
        h.shared.untested_os.store(true, Ordering::Relaxed);
        let t = h.show(Page::Home);
        assert!(has(&t, "UNTESTED OS"));
        assert!(!has(&t, "CHOOSE OS FILES…"));
    }

    #[test]
    fn a_loaded_factory_program_shows_its_bank_and_number() {
        let mut h = Harness::new();
        h.gui.loaded = Some(2);
        let t = h.show(Page::Home);
        assert!(has(&t, "2·003"), "{:?}", strings(&t));
        assert!(has(&t, "FACTORY 2"));
        assert!(has(&t, "003"));
        assert!(has(&t, "FACTORY PROGRAM"));
    }

    #[test]
    fn a_running_sequencer_shows_stop() {
        let mut h = Harness::new();
        h.shared.seq_running.store(true, Ordering::Relaxed);
        let t = h.show(Page::Home);
        assert!(has(&t, "SEQ STOP") && !has(&t, "SEQ START"));
        // The capsule keeps its width, so INIT beside it stays put.
        let running = find(&t, "INIT").rect;
        h.shared.seq_running.store(false, Ordering::Relaxed);
        let t = h.show(Page::Home);
        assert_eq!(find(&t, "INIT").rect, running);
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
        let t = h.show(Page::Amp);
        let (_, left, right) = amp_stepper(&h, &t);
        h.click(right);
        let sets = h.sets();
        assert_eq!(sets.len(), 1, "{sets:?}");
        let (n, v) = sets[0];
        assert_eq!(fmt_of(n), Fmt::ModDest);
        assert_eq!(v, 1);
        // Stepping down from the bottom of the range sets nothing.
        h.host.sets.lock().unwrap().clear();
        h.click(left);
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
        let t = h.show(Page::Filter);
        // Clicking the stepper's right chevron advances from Cem3396 to CemHighPass.
        let (_, right) = chevrons(find(&t, "CEM3396 LP").rect, 14.0);
        h.click(right);
        assert_eq!(h.filter_type_sets(), [FilterType::CemHighPass]);
        // The left chevron from the first model wraps round to the last.
        h.host.sets.lock().unwrap().clear();
        let t = h.settle();
        let (left, _) = chevrons(find(&t, "CEM3396 LP").rect, 14.0);
        h.click(left);
        assert_eq!(
            h.filter_type_sets(),
            [*FilterType::ALL.last().expect("models")]
        );
        // Clicking the model label opens the 12-model popup list; picking TRANSISTOR LADDER sets Ladder.
        h.host.sets.lock().unwrap().clear();
        // Every model but the stock CEM3396 LP is a Bluebox addition, marked with `*`.
        let opened = h.click_text("CEM3396 LP");
        assert!(!has(&opened, "CEM3396 LP*"));
        assert!(has(&opened, "CEM HIGH-PASS*"));
        assert!(has(&opened, "TRANSISTOR LADDER*"));
        assert!(has(&opened, "SALLEN-KEY DIODE*"));
        assert!(has(&opened, "VOCAL FORMANT*"));
        let ladder_pos = find(&opened, "TRANSISTOR LADDER*").rect.center();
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
        // The kit's scanline texture, by its name.
        let scanline_texture = |ctx: &egui::Context| {
            ctx.tex_manager()
                .read()
                .allocated()
                .find(|(_, meta)| meta.name == "zerosize-ui-scanlines")
                .map(|(id, _)| *id)
        };
        let tex_id = scanline_texture(&h.ctx).expect("scanline texture allocated");
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W, H))),
            time: Some(1.0),
            ..egui::RawInput::default()
        };
        let ctx = h.ctx.clone();
        let setter = ParamSetter::new(&h.host);
        let mut out = ctx.run_ui(input, |ui| h.gui.frame(ui, &setter));
        // The scanline texture should stay cached across frames (no re-upload on frame N+1).
        assert_eq!(scanline_texture(&h.ctx), Some(tex_id));
        assert!(out.textures_delta.set.iter().all(|(id, _)| *id != tex_id));
        out.textures_delta.clear();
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
            let mut out = ctx.run_ui(input, |ui| h.gui.frame(ui, &setter));
            out.textures_delta.clear();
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
    fn idle_background_keeps_painting_on_fast_displays() {
        // Each frame runs a pass that asks for a repaint in 33 ms, however short the frame is.
        for frame_ms in [4, 7, 15, 16] {
            let start = Instant::now();
            let (mut due, mut painted) = (Some(start), 0);
            for ms in (0..2000).step_by(frame_ms) {
                let now = start + Duration::from_millis(ms);
                let paint = due.is_some_and(|t| now >= t);
                painted += i32::from(paint);
                due = next_repaint(due, paint, now, AMBIENT_BG_REPAINT_INTERVAL);
            }
            assert!(
                (40..=61).contains(&painted),
                "{painted} in 2 s at {frame_ms} ms"
            );
        }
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
