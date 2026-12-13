//! Thru-zero FM (an emulator extension): mod-matrix destinations 69–74 driving the
//! TZFM add-on of [`bluebox_analog::tzfm`] on the analog oscillators.
//!
//! # Destinations
//!
//! | dest | target | modulator |
//! |---|---|---|
//! | 69 | osc 1 (left analog) | osc 3 (DM `0xF7D0`, the same side) |
//! | 70 | osc 2 (right analog) | osc 4 (DM `0xF7D2`) |
//! | 71 | osc 3 (digital) | osc 4 (see [`crate::mathosc`]) |
//! | 72 | osc 4 (digital) | osc 3 |
//! | 73 | osc 1 | osc 2 (the other analog voice) |
//! | 74 | osc 2 | osc 1 |
//!
//! The firmware's destination table accepts 69–75 and drops them (they return straight
//! away), and both processors cap every non-sequencer destination parameter at 68: the
//! PIC on every edit and load, the DSP when a program is loaded. The board raises that
//! cap to 74 in its own copy of the PIC image ([`patch_pic_limits`]) and in the DSP's
//! table in memory (a hook at the load check, before the table's first use), and
//! collects what the matrix sends to 69–74 with DSP PC hooks ([`install`]); the firmware
//! itself is never changed.
//!
//! # Depth
//!
//! * The hook at the dispatcher's indirect jump (every routing, with the destination in
//!   AR and the scaled value in AX0) adds the value into an accumulator per
//!   destination, saturating to ±32767 as the firmware's own accumulate does. The four
//!   sequencer routings are excluded by their return address on the PC stack: their
//!   destinations 69–75 mean clock and MIDI functions handled by the PIC.
//! * A mod slot whose source is Off never dispatches; for destinations 69–74 its
//!   amount is taken as a constant ("static depth": the amount curve's value for a
//!   full-scale source).
//! * The hook at the firmware's matrix-buffer swap (12 kHz) publishes the sums and
//!   clears them, so a value is stable for one 83 µs control period, as the firmware's
//!   own double buffer is.
//! * Depth = sum / 32768, clamped to ±1. A mod amount of +99 with a full-scale source
//!   (or a static slot at +99) gives the amount curve's top, 32767, i.e. depth 1
//!   (−1 at amount −99): the TZFM law `f = f₀·(1 + 4·depth·m)` then swings the
//!   frequency by ±4·f₀ for a full-scale modulator.
//!
//! # To the voices
//!
//! At every codec frame start the codec side takes a [`TzFrame`]: the published depths
//! and the latest osc 3/4 samples. The voice board turns it into one value per analog
//! sample ([`TzUpsampler`]):
//!
//! * osc 3/4 go through the codec's own DAC interpolation filter (the same filter DAC2
//!   uses), so the modulator reaching the analog oscillators is band-limited exactly as
//!   the osc 3/4 audio reaching the filter input is, with the same latency;
//! * the depths, a 12 kHz staircase, are interpolated linearly over each 12 kHz period
//!   (a first-order hold, one control period late): no steps, so no zipper and no
//!   wide-band sidebands from depth changes; a constant depth stays exactly constant
//!   and depth 0 stays exactly 0, so the voices take the stock path then.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use ad1836::dsp::Oversampling;
use ad1836::dsp::fir::FilterKind;
use adsp219x::core::{Core, HookAction};

/// First TZFM destination number.
pub const FIRST_DEST: u16 = 69;
/// Number of TZFM destinations (69–74).
pub const DESTS: usize = 6;
/// Highest destination the patched PIC accepts.
pub const MAX_DEST: u8 = 74;

/// DSP 3.5 addresses (PM word addresses).
pub mod addr {
    /// The matrix dispatcher's indirect jump (AR = destination, AX0 = value).
    pub const DISPATCH: u32 = 0x16D3;
    /// Return addresses of the four sequencer routings' calls into the dispatcher.
    pub const SEQ_RETURNS: [u32; 4] = [0x0E48, 0x0E8D, 0x0F24, 0x0F5D];
    /// The matrix buffer swap (start of the clear of the new write buffer).
    pub const SWAP: u32 = 0x0FD9;
    /// Store of osc 3's sample to DM 0xF7D0.
    pub const OSC3_STORE: u32 = 0x109C;
    /// Store of osc 4's sample to DM 0xF7D2.
    pub const OSC4_STORE: u32 = 0x1117;
    /// The mod-amount curve (PM, upper 16 bits of each word), index 0–198.
    pub const AMOUNT_CURVE: u32 = 0x1B3C;
    /// Program parameter 0 in DM.
    pub const PARAMS: u32 = 0xF622;
    /// Start of the program-load check (each loaded parameter above its maximum in
    /// the table at [`MAX_TABLE`] becomes 0).
    pub const LOAD_CHECK: u32 = 0x097F;
    /// The DSP's per-parameter maximum table (PM; the maximum in bits 15–8).
    pub const MAX_TABLE: u32 = 0x1800;
}

/// Mod slots `(source, amount, destination)` parameter numbers.
pub const SLOTS: [(u32, u32, u32); 4] = [(85, 86, 87), (90, 91, 92), (93, 94, 95), (96, 97, 98)];

/// PIC parameters holding a non-sequencer mod destination (their max is raised).
pub const DEST_PARAMS: [usize; 16] = [
    43, 47, 49, 87, 92, 95, 98, 107, 111, 115, 117, 119, 121, 123, 125, 127,
];
/// Address of the PIC's per-parameter maximum table (one byte per parameter).
pub const PIC_MAX_TABLE: usize = 0x0CD6;
/// The stock maximum of the destination parameters.
pub const STOCK_MAX: u8 = 68;

/// Raises the PIC's maximum for the 16 destination parameters from 68 to 74 in `flash`
/// (the emulator's copy of the PIC image). Bytes that do not hold the stock value are
/// left alone (another firmware); returns how many were raised.
pub fn patch_pic_limits(flash: &mut [u8]) -> usize {
    let mut n = 0;
    for p in DEST_PARAMS {
        if let Some(b) = flash.get_mut(PIC_MAX_TABLE + p)
            && *b == STOCK_MAX
        {
            *b = MAX_DEST;
            n += 1;
        }
    }
    n
}

/// What the codec side takes at each frame start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TzFrame {
    /// Latest osc 3 and osc 4 samples (DM 0xF7D0, 0xF7D2).
    pub osc: [i16; 2],
    /// Published depth sums of destinations 69–74 (±32767 = depth ±1).
    pub depth: [i16; DESTS],
}

impl TzFrame {
    /// Whether every depth is 0.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.depth.iter().all(|&d| d == 0)
    }
}

/// Firmware check state.
const UNKNOWN: u32 = 0;
const GOOD: u32 = 1;
const BAD: u32 = 2;
/// Hook calls between re-checks of the firmware.
const RECHECK: u32 = 1 << 16;

/// State shared between the DSP hooks and the codec side (all on the board's thread;
/// atomics only make it `Send`).
#[derive(Debug, Default)]
pub struct TzTap {
    acc: [AtomicI32; DESTS],
    published: [AtomicI32; DESTS],
    osc: [AtomicI32; 2],
    check: AtomicU32,
    calls: AtomicU32,
    /// Routings collected (excluding the sequencer's).
    pub routed: AtomicU32,
}

impl TzTap {
    /// A tap with everything at 0.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The frame record now.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn record(&self) -> TzFrame {
        TzFrame {
            osc: [0, 1].map(|k| self.osc[k].load(Ordering::Relaxed) as i16),
            depth: std::array::from_fn(|k| self.published[k].load(Ordering::Relaxed) as i16),
        }
    }

    /// Sets the latest osc 3 (`k` = 0) or osc 4 sample.
    pub fn set_osc(&self, k: usize, v: i16) {
        self.osc[k].store(i32::from(v), Ordering::Relaxed);
    }

    /// Sets the published depth sum of destination `69 + k` (as the swap hook would;
    /// for tools and tests).
    pub fn set_depth(&self, k: usize, v: i32) {
        self.published[k].store(v.clamp(-32767, 32767), Ordering::Relaxed);
    }

    /// The published depth sum of destination `69 + k`.
    #[must_use]
    pub fn depth(&self, k: usize) -> i32 {
        self.published[k].load(Ordering::Relaxed)
    }

    /// Whether the running DSP program is the one the addresses belong to (checked
    /// on first use and every [`RECHECK`] calls after).
    pub fn firmware_ok(&self, core: &Core) -> bool {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        let s = self.check.load(Ordering::Relaxed);
        if s != UNKNOWN && !n.is_multiple_of(RECHECK) {
            return s == GOOD;
        }
        let ok = firmware_fingerprint(core.mem()) == FINGERPRINT_35;
        self.check
            .store(if ok { GOOD } else { BAD }, Ordering::Relaxed);
        ok
    }

    fn dispatch(&self, core: &Core) {
        let r = core.regs();
        let d = r.ar.wrapping_sub(FIRST_DEST);
        if usize::from(d) >= DESTS || !self.firmware_ok(core) {
            return;
        }
        if core
            .pc_stack()
            .last()
            .is_some_and(|ret| addr::SEQ_RETURNS.contains(ret))
        {
            return;
        }
        #[allow(clippy::cast_possible_wrap)]
        let v = i32::from(r.ax0 as i16);
        let a = &self.acc[usize::from(d)];
        a.store(
            (a.load(Ordering::Relaxed) + v).clamp(-32767, 32767),
            Ordering::Relaxed,
        );
        self.routed.fetch_add(1, Ordering::Relaxed);
    }

    fn swap(&self, core: &Core) {
        if !self.firmware_ok(core) {
            return;
        }
        let mem = core.mem();
        let dm = |a: u32| mem[a as usize] & 0xFFFF;
        let mut stat = [0i32; DESTS];
        for (src, amt, dst) in SLOTS {
            let p = |n: u32| dm(addr::PARAMS + n);
            let d = p(dst).wrapping_sub(u32::from(FIRST_DEST));
            if p(src) == 0 && (d as usize) < DESTS {
                let a = p(amt).min(198);
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let v = (mem[(addr::AMOUNT_CURVE + a) as usize] >> 8) as u16 as i16;
                stat[d as usize] += i32::from(v);
            }
        }
        for ((acc, out), s) in self.acc.iter().zip(&self.published).zip(stat) {
            let v = acc.swap(0, Ordering::Relaxed) + s;
            out.store(v.clamp(-32767, 32767), Ordering::Relaxed);
        }
    }
}

/// FNV-1a over the program words the hooks rely on (the matrix, the per-sample audio,
/// the digital oscillators and the tables they read).
#[must_use]
pub fn firmware_fingerprint(mem: &[u32]) -> u64 {
    const RANGES: [(usize, usize); 7] = [
        (0x0970, 0x0990),
        (0x0200, 0x0380),
        (0x0E40, 0x0FE0),
        (0x1020, 0x1260),
        (0x1660, 0x17D0),
        (0x18C0, 0x1A00),
        (0x1B3C, 0x1C03),
    ];
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (a, b) in RANGES {
        for &w in &mem[a..b] {
            for byte in w.to_le_bytes() {
                h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

/// [`firmware_fingerprint`] of DSP OS 3.5.
pub const FINGERPRINT_35: u64 = 0xd9aa_3028_b84f_cbb8;

/// Raises the DSP's maximum of the destination parameters to [`MAX_DEST`] where it
/// holds the stock value; returns how many were raised.
fn patch_dsp_limits(core: &mut Core) -> usize {
    let mut n = 0;
    for p in DEST_PARAMS {
        let a = addr::MAX_TABLE as usize + p;
        let w = core.mem()[a];
        if (w >> 8) & 0xFF == u32::from(STOCK_MAX) {
            #[allow(clippy::cast_possible_truncation)]
            core.write_mem(a as u16, (w & !0xFF00) | u32::from(MAX_DEST) << 8);
            n += 1;
        }
    }
    n
}

/// Registers the TZFM hooks on the DSP core; `osc_hooks`: also take osc 3/4 from the
/// firmware's stores (off when [`crate::mathosc`] reports them).
pub fn install(core: &mut Core, tap: &Arc<TzTap>, osc_hooks: bool) {
    let t = Arc::clone(tap);
    core.add_hook(
        addr::LOAD_CHECK,
        Box::new(move |c: &mut Core| {
            if t.firmware_ok(c) {
                patch_dsp_limits(c);
            }
            HookAction::Continue
        }),
    );
    let t = Arc::clone(tap);
    core.add_hook(
        addr::DISPATCH,
        Box::new(move |c: &mut Core| {
            t.dispatch(c);
            HookAction::Continue
        }),
    );
    let t = Arc::clone(tap);
    core.add_hook(
        addr::SWAP,
        Box::new(move |c: &mut Core| {
            t.swap(c);
            HookAction::Continue
        }),
    );
    if !osc_hooks {
        return;
    }
    for (k, pc) in [addr::OSC3_STORE, addr::OSC4_STORE].into_iter().enumerate() {
        let t = Arc::clone(tap);
        core.add_hook(
            pc,
            Box::new(move |c: &mut Core| {
                #[allow(clippy::cast_possible_wrap)]
                t.set_osc(k, c.regs().sr.r0() as i16);
                HookAction::Continue
            }),
        );
    }
}

/// One analog sample's TZFM inputs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TzSample {
    /// Osc 3 and osc 4, upsampled, nominally ±1.
    pub m: [f64; 2],
    /// Depths of destinations 69–74.
    pub d: [f64; DESTS],
}

impl TzSample {
    /// Whether every depth is 0.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.d.iter().all(|&d| d == 0.0)
    }
}

/// The codec's DAC interpolation filter on one channel (fs in, L·fs out), as
/// [`ad1836::dsp::fir::Interpolator`] computes it, with a cheap path that only keeps the
/// history while the output is not needed.
#[derive(Debug, Clone)]
struct Interp {
    /// `phases[p][k] = L·h[p + kL]`.
    phases: Vec<Vec<f64>>,
    /// History, newest first, twice over so the window is contiguous.
    hist: Vec<f64>,
    pos: usize,
}

impl Interp {
    fn new(os: Oversampling) -> Self {
        let h = FilterKind::Dac.coefficients(os);
        let l = os.factor();
        let k = h.len().div_ceil(l);
        #[allow(clippy::cast_precision_loss)]
        let phases = (0..l)
            .map(|p| {
                (0..k)
                    .map(|j| h.get(p + j * l).map_or(0.0, |c| c * l as f64))
                    .collect()
            })
            .collect();
        Self {
            phases,
            hist: vec![0.0; 2 * k],
            pos: 0,
        }
    }

    fn push_history(&mut self, x: f64) {
        let k = self.hist.len() / 2;
        self.pos = if self.pos == 0 { k - 1 } else { self.pos - 1 };
        self.hist[self.pos] = x;
        self.hist[self.pos + k] = x;
    }

    fn push(&mut self, x: f64, out: &mut [f64]) {
        self.push_history(x);
        let k = self.hist.len() / 2;
        let w = &self.hist[self.pos..self.pos + k];
        for (o, ph) in out.iter_mut().zip(&self.phases) {
            *o = ph.iter().zip(w).map(|(c, v)| c * v).sum();
        }
    }
}

/// Frame records to analog samples (see the module documentation).
#[derive(Debug, Clone)]
pub struct TzUpsampler {
    l: usize,
    interp: [Interp; 2],
    /// Per depth: present value, step and steps left of the running ramp, target.
    ramp: [(f64, f64, usize, f64); DESTS],
    buf: Vec<[f64; 2]>,
}

impl TzUpsampler {
    /// An upsampler to `l` (2, 4 or 8) analog samples per frame.
    #[must_use]
    pub fn new(l: usize) -> Self {
        let os = match l {
            2 => Oversampling::X2,
            4 => Oversampling::X4,
            _ => Oversampling::X8,
        };
        Self {
            l: os.factor(),
            interp: [Interp::new(os), Interp::new(os)],
            ramp: [(0.0, 0.0, 0, 0.0); DESTS],
            buf: vec![[0.0; 2]; os.factor()],
        }
    }

    /// Analog samples per frame.
    #[must_use]
    pub const fn factor(&self) -> usize {
        self.l
    }

    /// Whether a frame with `rec` would give only idle samples (no depth now or
    /// ramping).
    #[must_use]
    pub fn idle_with(&self, rec: &TzFrame) -> bool {
        rec.idle() && self.ramp.iter().all(|r| r.0 == 0.0 && r.2 == 0)
    }

    /// The analog samples of one frame, into `out` (cleared first). While every depth
    /// is and stays 0 the modulators are only remembered (their samples are 0).
    pub fn frame(&mut self, rec: &TzFrame, out: &mut Vec<TzSample>) {
        let l = self.l;
        let idle = self.idle_with(rec);
        let mut tmp = [0.0f64; 8];
        for k in 0..2 {
            let x = f64::from(rec.osc[k]) / 32768.0;
            if idle {
                self.interp[k].push_history(x);
                tmp = [0.0; 8];
            } else {
                self.interp[k].push(x, &mut tmp[..l]);
            }
            for (b, &v) in self.buf.iter_mut().zip(&tmp[..l]) {
                b[k] = v;
            }
        }
        // A 12 kHz period is four frames.
        let span = 4 * l;
        for (r, &d) in self.ramp.iter_mut().zip(&rec.depth) {
            let target = f64::from(d) / 32768.0;
            #[allow(clippy::float_cmp)]
            if target != r.3 {
                #[allow(clippy::cast_precision_loss)]
                let step = (target - r.0) / span as f64;
                *r = (r.0, step, span, target);
            }
        }
        out.clear();
        for b in &self.buf {
            let mut s = TzSample {
                m: *b,
                d: [0.0; DESTS],
            };
            for (r, d) in self.ramp.iter_mut().zip(&mut s.d) {
                if r.2 > 0 {
                    r.2 -= 1;
                    r.0 = if r.2 == 0 { r.3 } else { r.0 + r.1 };
                }
                *d = r.0;
            }
            out.push(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pic_patch_only_touches_stock_bytes() {
        let mut f = vec![0xFFu8; 0x8000];
        for p in DEST_PARAMS {
            f[PIC_MAX_TABLE + p] = STOCK_MAX;
        }
        f[PIC_MAX_TABLE + 56] = 75;
        f[PIC_MAX_TABLE + 87] = 50;
        assert_eq!(patch_pic_limits(&mut f), 15);
        assert_eq!(f[PIC_MAX_TABLE + 43], MAX_DEST);
        assert_eq!(f[PIC_MAX_TABLE + 87], 50);
        assert_eq!(f[PIC_MAX_TABLE + 56], 75);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn upsampler_ramps_depth_and_passes_dc() {
        let mut u = TzUpsampler::new(8);
        let mut out = Vec::new();
        let rec = TzFrame {
            osc: [16384, -32768],
            depth: [0; DESTS],
        };
        for _ in 0..64 {
            u.frame(&rec, &mut out);
            assert!(out.iter().all(TzSample::idle), "depth 0 stays exactly 0");
        }
        let rec = TzFrame {
            depth: [32767, 0, 0, 0, -16384, 0],
            ..rec
        };
        let mut all = Vec::new();
        for _ in 0..5 {
            u.frame(&rec, &mut out);
            all.extend_from_slice(&out);
        }
        // The history was kept while idle: DC through the DAC filter at once (its
        // passband ripple: within 0.03 dB).
        assert!((all[7].m[0] / 0.5 - 1.0).abs() < 3e-3, "{:?}", all[7]);
        assert!((all[7].m[1] / -1.0 - 1.0).abs() < 3e-3, "{:?}", all[7]);
        // Linear over 32 samples, then exact.
        assert!((all[15].d[0] - 16.0 / 32.0 * 32767.0 / 32768.0).abs() < 1e-12);
        assert_eq!(all[31].d[0], 32767.0 / 32768.0);
        assert_eq!(all[39].d[4], -0.5);
        assert_eq!(all[39].d[1], 0.0);
    }
}
