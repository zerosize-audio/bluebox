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

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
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
            while !stop.load(Ordering::Relaxed) {
                let due = (t0.elapsed().as_secs_f64() * engine::CODEC_RATE) as u64;
                while played < due && engine.audio.pop().is_ok() {
                    played += 1;
                    engine.shared.consumed.fetch_add(1, Ordering::Release);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        })
    };
    std::thread::sleep(Duration::from_millis(2500));

    let mut snap = Snapshot::new(params, shared);
    let mut textures = Textures::default();
    // Every page, then the sequencer page again with its destination list open.
    let pages = Snapshot::pages();
    let seq = pages.iter().position(|p| *p == "SEQ").expect("a SEQ page");
    let shots = pages
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.to_lowercase()))
        .chain([(seq, "seq-destinations".to_owned())]);
    for (i, name) in shots {
        if name == "seq-destinations" {
            snap.open_picker(56);
        }
        let output = snap.render(i, EDITOR_SIZE, NATIVE_PPP);
        textures.update(&output.textures_delta);
        let ppp = output.pixels_per_point;
        let prims = snap.ctx.tessellate(output.shapes, ppp);
        let w = (EDITOR_SIZE.0 as f32 * NATIVE_PPP) as usize;
        let h = (EDITOR_SIZE.1 as f32 * NATIVE_PPP) as usize;
        let image = rasterise(&prims, &textures, ppp, w, h);
        let path = out.join(format!("{name}.png"));
        write_png(&path, w, h, &image);
        eprintln!("{}", path.display());
    }
    stop.store(true, Ordering::Relaxed);
    player.join().expect("the player thread");
}

/// egui's textures as premultiplied linear-ish RGBA floats (0–1, gamma space as egui sends).
#[derive(Default)]
struct Textures(HashMap<TextureId, (usize, usize, Vec<[f32; 4]>)>);

impl Textures {
    fn update(&mut self, delta: &egui::TexturesDelta) {
        for (id, d) in &delta.set {
            let (w, h) = (d.image.width(), d.image.height());
            let px: Vec<[f32; 4]> = match &d.image {
                ImageData::Color(c) => c.pixels.iter().map(|p| rgba(p.to_array())).collect(),
                ImageData::Font(f) => f.srgba_pixels(None).map(|p| rgba(p.to_array())).collect(),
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

fn rgba(p: [u8; 4]) -> [f32; 4] {
    p.map(|c| f32::from(c) / 255.0)
}

/// Draws egui's triangles with premultiplied "over" blending, as egui's GL painter does.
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
        for tri in mesh.indices.chunks_exact(3) {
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
