//! Renders the README's screenshots: the real editor, drawn headless with the engine running
//! on the user's OS files (`BLUEBOX_OS_DIR`) and rasterised in software.
//!
//! ```text
//! cargo run --release -p bluebox --example screenshots -- <out-dir>
//! ```
//!
//! Writes `<page>.png` for every page, at the default window size (800 × 600) on a 2×
//! display, as the plugin draws it there. The program shown is the hybrid pad demo.
//!
//! The OS files are imported into the data folder first, as the plugin's own prompt does, so
//! run it with `HOME` set to an empty scratch folder: the screenshots then show that folder
//! (as `~`) and nothing of the real one, and the real data folder is left alone.
//!
//! On Linux the frames are drawn by egui's own OpenGL painter on an offscreen EGL surface
//! (Mesa's software renderer is enough), so the 3D background is in them as the plugin shows
//! it. Elsewhere egui's shapes are rasterised in software and the 3D background is left out.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop
)]

mod common;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use bluebox::editor::snapshot::Snapshot;
use bluebox::engine;
use bluebox::params::{BlueboxParams, EDITOR_SIZE};
use nih_plug_egui::egui::{self, ClippedPrimitive, ImageData, TextureId, epaint::Primitive};

/// Pixels per point of the display the screenshots stand for.
const NATIVE_PPP: f32 = 2.0;

/// How long each page is drawn before its screenshot is taken.
const SETTLE: Duration = Duration::from_millis(2500);

/// Draws egui's output into an image, with OpenGL where there is a GL path.
struct Painter {
    #[cfg(not(target_os = "linux"))]
    w: usize,
    #[cfg(not(target_os = "linux"))]
    h: usize,
    #[cfg(target_os = "linux")]
    gl: gl::Offscreen,
    #[cfg(not(target_os = "linux"))]
    textures: Textures,
}

impl Painter {
    fn new(w: usize, h: usize) -> Self {
        Self {
            #[cfg(not(target_os = "linux"))]
            w,
            #[cfg(not(target_os = "linux"))]
            h,
            #[cfg(target_os = "linux")]
            gl: gl::Offscreen::new(w, h),
            #[cfg(not(target_os = "linux"))]
            textures: Textures::default(),
        }
    }

    /// Paints one frame; returns the image when `keep` is set.
    #[cfg(target_os = "linux")]
    fn paint(
        &mut self,
        prims: &[ClippedPrimitive],
        delta: &mut egui::TexturesDelta,
        ppp: f32,
        keep: bool,
    ) -> Option<Vec<[f32; 4]>> {
        // Only the kept frame is painted: software GL would otherwise take the CPU from
        // the engine, and the speed reading with it. The scene advances when egui runs.
        if keep {
            self.gl.paint(prims, delta, ppp);
            Some(self.gl.read())
        } else {
            self.gl.update_textures(delta);
            None
        }
    }

    /// Paints one frame; returns the image when `keep` is set.
    #[cfg(not(target_os = "linux"))]
    fn paint(
        &mut self,
        prims: &[ClippedPrimitive],
        delta: &mut egui::TexturesDelta,
        ppp: f32,
        keep: bool,
    ) -> Option<Vec<[f32; 4]>> {
        self.textures.update(delta);
        delta.clear();
        keep.then(|| rasterise(prims, &self.textures, ppp, self.w, self.h))
    }
}

/// An offscreen OpenGL 3.2 core context (EGL, surfaceless Mesa) with egui's GL painter.
#[cfg(target_os = "linux")]
mod gl {
    use std::sync::Arc;

    use khronos_egl as egl;
    use nih_plug_egui::egui::{self, ClippedPrimitive};
    use nih_plug_egui::egui_glow::{self, glow, glow::HasContext as _};

    /// `EGL_PLATFORM_SURFACELESS_MESA`: a display with no window system.
    const PLATFORM_SURFACELESS: egl::Enum = 0x31DD;

    pub struct Offscreen {
        w: usize,
        h: usize,
        painter: egui_glow::Painter,
        _egl: (
            egl::Instance<egl::Static>,
            egl::Display,
            egl::Surface,
            egl::Context,
        ),
    }

    impl Offscreen {
        pub fn new(w: usize, h: usize) -> Self {
            let api = egl::Instance::new(egl::Static);
            // SAFETY: the surfaceless platform takes no native display.
            let display = unsafe {
                api.get_platform_display(
                    PLATFORM_SURFACELESS,
                    egl::DEFAULT_DISPLAY,
                    &[egl::ATTRIB_NONE],
                )
            }
            .expect("an EGL display (Mesa's surfaceless platform)");
            api.initialize(display).expect("EGL initialised");
            // As the plugin window asks for it (nih_plug_egui's `GlConfig`).
            let config = api
                .choose_first_config(
                    display,
                    &[
                        egl::SURFACE_TYPE,
                        egl::PBUFFER_BIT,
                        egl::RENDERABLE_TYPE,
                        egl::OPENGL_BIT,
                        egl::RED_SIZE,
                        8,
                        egl::GREEN_SIZE,
                        8,
                        egl::BLUE_SIZE,
                        8,
                        egl::ALPHA_SIZE,
                        8,
                        egl::DEPTH_SIZE,
                        24,
                        egl::STENCIL_SIZE,
                        8,
                        egl::NONE,
                    ],
                )
                .expect("EGL configs")
                .expect("an EGL config for an RGBA8 pbuffer");
            let surface = api
                .create_pbuffer_surface(
                    display,
                    config,
                    &[
                        egl::WIDTH,
                        w as egl::Int,
                        egl::HEIGHT,
                        h as egl::Int,
                        egl::NONE,
                    ],
                )
                .expect("an EGL pbuffer");
            api.bind_api(egl::OPENGL_API).expect("desktop OpenGL");
            let context = api
                .create_context(
                    display,
                    config,
                    None,
                    &[
                        egl::CONTEXT_MAJOR_VERSION,
                        3,
                        egl::CONTEXT_MINOR_VERSION,
                        2,
                        egl::CONTEXT_OPENGL_PROFILE_MASK,
                        egl::CONTEXT_OPENGL_CORE_PROFILE_BIT,
                        egl::NONE,
                    ],
                )
                .expect("an OpenGL 3.2 core context");
            api.make_current(display, Some(surface), Some(surface), Some(context))
                .expect("the context made current");
            // SAFETY: the context is current on this thread for the life of the painter.
            let gl = unsafe {
                glow::Context::from_loader_function(|s| {
                    api.get_proc_address(s)
                        .map_or(std::ptr::null(), |f| f as *const std::ffi::c_void)
                })
            };
            let painter =
                egui_glow::Painter::new(Arc::new(gl), "", None, false).expect("egui's GL painter");
            Self {
                w,
                h,
                painter,
                _egl: (api, display, surface, context),
            }
        }

        /// Paints a frame as the plugin window's renderer does (egui-baseview).
        pub fn paint(
            &mut self,
            prims: &[ClippedPrimitive],
            delta: &mut egui::TexturesDelta,
            ppp: f32,
        ) {
            let size = [self.w as u32, self.h as u32];
            self.painter.clear(size, [0.0, 0.0, 0.0, 1.0]);
            self.painter
                .paint_and_update_textures(size, ppp, prims, delta);
        }

        /// Applies a frame's texture changes without painting it.
        pub fn update_textures(&mut self, delta: &mut egui::TexturesDelta) {
            for (id, images) in &delta.set {
                for image in images {
                    self.painter.set_texture(*id, image);
                }
            }
            for &id in &delta.free {
                self.painter.free_texture(id);
            }
            delta.clear();
        }

        /// The frame drawn last, top row first.
        pub fn read(&self) -> Vec<[f32; 4]> {
            let gl = self.painter.gl();
            let mut px = vec![0u8; self.w * self.h * 4];
            // SAFETY: `px` holds exactly one RGBA8 frame of the pbuffer's size.
            unsafe {
                gl.finish();
                gl.bind_framebuffer(glow::READ_FRAMEBUFFER, None);
                gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
                gl.read_pixels(
                    0,
                    0,
                    self.w as i32,
                    self.h as i32,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::Slice(Some(&mut px)),
                );
            }
            px.chunks_exact(self.w * 4)
                .rev()
                .flat_map(|row| row.as_chunks::<4>().0)
                .map(|p| p.map(|c| f32::from(c) / 255.0))
                .collect()
        }
    }
}

fn main() {
    let out = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: screenshots <out-dir>"),
    );
    std::fs::create_dir_all(&out).expect("create the output folder");
    let Some(settings) = common::settings() else {
        eprintln!("the OS files are not in the private directory; set BLUEBOX_OS_DIR");
        std::process::exit(1);
    };
    let demo = &common::DEMOS[1];
    let data = bluebox::settings::data_dir().expect("a data folder");
    let private = settings.firmware_dir.clone().expect("the private folder");
    let report = bluebox::os_files::import(&[private], &data);
    assert!(engine::firmware_in(&data), "import failed: {report:?}");
    let settings = bluebox::settings::Settings::default();
    let shared = engine::shared();
    let params = std::sync::Arc::new(BlueboxParams::with_program(&shared, &demo.program()));
    let mut engine = common::boot(&shared, settings, params.program());
    // Play the audio thread's part at real time while the pages are drawn, so the engine
    // runs and its speed reading is the one the plugin shows.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let player = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let mut played = 0u64;
            let mut held = false;
            let tap = &engine.shared.tap;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            tap.rate.store(engine::CODEC_RATE as u32, Ordering::Relaxed);
            while !stop.load(Ordering::Relaxed) {
                // While the analyzer shows, hold a bass note so it has the plugin's own
                // output to show; the other pages are drawn with the engine idle.
                let analyzing = tap.on.load(Ordering::Relaxed);
                if analyzing != held {
                    held = analyzing;
                    let stamp = engine.shared.consumed.load(Ordering::Acquire) + engine::LATENCY;
                    let data = if held { [0x90, 36, 100] } else { [0x80, 36, 0] };
                    let _ = engine.midi.push(engine::MidiEvent {
                        stamp,
                        data,
                        len: 3,
                    });
                }
                let due = (t0.elapsed().as_secs_f64() * engine::CODEC_RATE) as u64;
                while played < due
                    && let Ok([l, r]) = engine.audio.pop()
                {
                    played += 1;
                    engine.shared.consumed.fetch_add(1, Ordering::Release);
                    if analyzing {
                        tap.push(l, r);
                    }
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        })
    };
    std::thread::sleep(Duration::from_millis(2500));

    let mut snap = Snapshot::new(params, shared);
    let w = (EDITOR_SIZE.0 as f32 * NATIVE_PPP) as usize;
    let h = (EDITOR_SIZE.1 as f32 * NATIVE_PPP) as usize;
    let mut painter = Painter::new(w, h);
    // Every page, then the sequencer page again with its destination list open.
    let pages = Snapshot::pages();
    let seq = pages.iter().position(|p| *p == "SEQ").expect("a SEQ page");
    let shots = pages
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.to_lowercase()))
        .chain([(seq, "seq-destinations".to_owned())])
        .chain([(0, "home-types".to_owned())]);
    for (i, name) in shots {
        if name == "seq-destinations" {
            snap.open_picker(56);
        }
        if name == "home-types" {
            zerosize_randomize::ui::set_types_open(&snap.ctx, true);
        }
        // Draw frames in real time for a while, as the open window would, so the 3D
        // background's camera has settled on the page's view before the one that is kept.
        let t0 = Instant::now();
        let image = loop {
            let mut output = snap.render(i, EDITOR_SIZE, NATIVE_PPP);
            let ppp = output.pixels_per_point;
            let prims = snap.ctx.tessellate(output.shapes, ppp);
            let last = t0.elapsed() >= SETTLE;
            if let Some(image) = painter.paint(&prims, &mut output.textures_delta, ppp, last) {
                break image;
            }
            std::thread::sleep(Duration::from_millis(16));
        };
        let path = out.join(format!("{name}.png"));
        write_png(&path, w, h, &image);
        eprintln!("{}", path.display());
    }
    stop.store(true, Ordering::Relaxed);
    player.join().expect("the player thread");
}

/// egui's textures as premultiplied linear-ish RGBA floats (0–1, gamma space as egui sends).
#[cfg_attr(target_os = "linux", allow(dead_code))]
#[derive(Default)]
struct Textures(HashMap<TextureId, (usize, usize, Vec<[f32; 4]>)>);

#[cfg_attr(target_os = "linux", allow(dead_code))]
impl Textures {
    fn update(&mut self, delta: &egui::TexturesDelta) {
        for (id, d) in delta
            .set
            .iter()
            .flat_map(|(id, deltas)| deltas.iter().map(move |d| (id, d)))
        {
            let (w, h) = (d.image.width(), d.image.height());
            let px: Vec<[f32; 4]> = match &d.image {
                ImageData::Color(c) => c.pixels.iter().map(|p| rgba(p.to_array())).collect(),
            };
            match d.pos {
                None => {
                    self.0.insert(*id, (w, h, px));
                }
                Some([x0, y0]) => {
                    let t = self.0.get_mut(id).expect("patch of a known texture");
                    for y in 0..h {
                        for x in 0..w {
                            t.2[(y0 + y) * t.0 + x0 + x] = px[y * w + x];
                        }
                    }
                }
            }
        }
        for id in &delta.free {
            self.0.remove(id);
        }
    }

    fn sample(&self, id: TextureId, u: f32, v: f32) -> [f32; 4] {
        let Some((w, h, px)) = self.0.get(&id) else {
            return [1.0; 4];
        };
        let (w, h) = (*w, *h);
        let x = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let y = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let at = |x: usize, y: usize| px[y * w + x];
        let mut o = [0.0; 4];
        for c in 0..4 {
            let top = at(x0, y0)[c] * (1.0 - fx) + at(x1, y0)[c] * fx;
            let bot = at(x0, y1)[c] * (1.0 - fx) + at(x1, y1)[c] * fx;
            o[c] = top * (1.0 - fy) + bot * fy;
        }
        o
    }
}

#[cfg_attr(target_os = "linux", allow(dead_code))]
fn rgba(p: [u8; 4]) -> [f32; 4] {
    p.map(|c| f32::from(c) / 255.0)
}

/// Draws egui's triangles with premultiplied "over" blending, as egui's GL painter does.
#[cfg_attr(target_os = "linux", allow(dead_code))]
fn rasterise(
    prims: &[ClippedPrimitive],
    tex: &Textures,
    ppp: f32,
    w: usize,
    h: usize,
) -> Vec<[f32; 4]> {
    let mut img = vec![[0.0, 0.0, 0.0, 1.0]; w * h];
    for p in prims {
        let Primitive::Mesh(mesh) = &p.primitive else {
            continue;
        };
        let clip = p.clip_rect;
        let cx0 = (clip.min.x * ppp).max(0.0).floor() as usize;
        let cy0 = (clip.min.y * ppp).max(0.0).floor() as usize;
        let cx1 = ((clip.max.x * ppp).ceil() as usize).min(w);
        let cy1 = ((clip.max.y * ppp).ceil() as usize).min(h);
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v = [0, 1, 2].map(|k| &mesh.vertices[tri[k] as usize]);
            let pts = v.map(|v| (v.pos.x * ppp, v.pos.y * ppp));
            let area = edge(pts[0], pts[1], pts[2]);
            if area.abs() < 1e-9 {
                continue;
            }
            let minx = pts
                .iter()
                .map(|p| p.0)
                .fold(f32::MAX, f32::min)
                .floor()
                .max(cx0 as f32) as usize;
            let maxx = (pts.iter().map(|p| p.0).fold(f32::MIN, f32::max).ceil() as usize).min(cx1);
            let miny = pts
                .iter()
                .map(|p| p.1)
                .fold(f32::MAX, f32::min)
                .floor()
                .max(cy0 as f32) as usize;
            let maxy = (pts.iter().map(|p| p.1).fold(f32::MIN, f32::max).ceil() as usize).min(cy1);
            let col = v.map(|v| rgba(v.color.to_array()));
            for y in miny..maxy {
                for x in minx..maxx {
                    let q = (x as f32 + 0.5, y as f32 + 0.5);
                    let b0 = edge(pts[1], pts[2], q) / area;
                    let b1 = edge(pts[2], pts[0], q) / area;
                    let b2 = 1.0 - b0 - b1;
                    if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                        continue;
                    }
                    let u = b0 * v[0].uv.x + b1 * v[1].uv.x + b2 * v[2].uv.x;
                    let t = b0 * v[0].uv.y + b1 * v[1].uv.y + b2 * v[2].uv.y;
                    let s = tex.sample(mesh.texture_id, u, t);
                    let d = &mut img[y * w + x];
                    let mut src = [0.0; 4];
                    for c in 0..4 {
                        src[c] = (b0 * col[0][c] + b1 * col[1][c] + b2 * col[2][c]) * s[c];
                    }
                    for c in 0..3 {
                        d[c] = src[c] + d[c] * (1.0 - src[3]);
                    }
                }
            }
        }
    }
    img
}

#[cfg_attr(target_os = "linux", allow(dead_code))]
fn edge(a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn write_png(path: &std::path::Path, w: usize, h: usize, img: &[[f32; 4]]) {
    let file = std::io::BufWriter::new(std::fs::File::create(path).expect("create the PNG"));
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().expect("PNG header");
    let data: Vec<u8> = img
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]].map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8))
        .collect();
    writer.write_image_data(&data).expect("PNG data");
}
