//! Math oscillators for osc 3/4 (an emulator extension): the digital oscillators play the
//! band-limited function generators of [`bluebox_mathosc`] instead of the 128-sample
//! wavetables, which the emulated flash does not hold.
//!
//! The firmware keeps computing everything it computes per sample (pitch with glide,
//! fine tune and modulation, FM and ring-mod amounts, levels, wave numbers); DSP PC hooks
//! read those control values every sample and the oscillators, their FM, ring modulation
//! and levels are recomputed here at four times the sample rate (192 kHz) and decimated
//! back to 48 kHz. The results go where the firmware expects them: the oscillator samples
//! to DM `0xF7D0`/`0xF7D2` and the level-scaled outputs into the DAC2 accumulations.
//!
//! # Per sample (all at the firmware's own points in the sample)
//!
//! * FM (`0x1055` osc 3, `0x10CF` osc 4): the hook reads the firmware's FM amount (MX0,
//!   ≥ 0) and zeroes the product about to be added to the pitch, so the firmware's pitch
//!   is the unmodulated one.
//! * Pitch (`0x1244`, inside the shared pitch routine, which oscillator by the return
//!   address on the PC stack): the final pitch `P` in 1/256 semitone, glide, fine tune
//!   and modulation included.
//! * Levels and ring modulation (`0x02F9` osc 3, `0x031B` osc 4): the level after
//!   modulation (DM `0xF7CF`/`0xF7D1`) and the ring-mod amount (AR, ≥ 0). At `0x031B`
//!   every control value of the sample is known and the oscillators run.
//! * DAC2 (`0x0357`/`0x035D` left, `0x036A`/`0x0370` right): the multiply-accumulate of
//!   oscillator × level is replaced by the decimated 192 kHz product (the accumulator is
//!   pre-corrected so that the instruction itself, flags included, adds it).
//!
//! # The oscillators at 192 kHz
//!
//! Four sub-steps per sample, each with the firmware's laws evaluated on the other
//! oscillator's value of the previous sub-step (a modulator band-limited to 20 kHz):
//!
//! * exponential FM: `P + amt·m` (the firmware adds `amt·M/32768` to `P`), then the
//!   firmware's increment law: semitone `P/256` (capped at 126) and fraction, linear
//!   between the pitch table's neighbours (PM `0x18C0`, 7.16 per 48 kHz sample, 2²³ per
//!   cycle);
//! * thru-zero FM 71 (osc 3 by osc 4) and 72 (osc 4 by osc 3) from [`crate::tzfm`]: the
//!   increment times `1 + 4·depth·m`, signed (the phase runs backwards through zero);
//! * the waveform: [`bluebox_mathosc::band_limited_with`] at the firmware's wave number
//!   (DM `0xF7FD`/`0xF7FE`). An unmodulated oscillator is band-limited to 20 kHz; one
//!   that is frequency- or ring-modulated keeps its harmonics to 80 kHz (fade from
//!   70 kHz), which the 192 kHz rate holds without folding, so FM and ring-mod sidebands
//!   of the upper harmonics land where the ideal ones would. Scaled by
//!   [`bluebox_mathosc::I16_HEADROOM`] (never clips).
//! * level: `clamp(level + rm·m, 0, 32767)/32768` (the firmware's ring modulation, a
//!   level modulation clamped at 0).
//!
//! Decimation: a 172-tap Kaiser-windowed (β 11.2) linear-phase FIR, pass 20 kHz,
//! stop 28 kHz, ≥ 110 dB, on all four streams (osc 3, osc 4 and their level-scaled
//! outputs). Latency 85.5 sub-steps = 21.4 samples (0.45 ms).

use std::sync::{Arc, Mutex};

use adsp219x::core::{Core, HookAction};
use adsp219x::units::{Acc40, Mstat};
use bluebox_mathosc::{BandLimit, I16_HEADROOM, MAX_HARMONIC, band_limited_with};

use crate::tzfm::{self, FINGERPRINT_35, TzTap};

/// DSP 3.5 addresses.
pub mod addr {
    /// Osc 3 FM: `AR = MR1 + SR0` (MX0 = amount).
    pub const OSC3_FM: u32 = 0x1055;
    /// Osc 4 FM.
    pub const OSC4_FM: u32 = 0x10CF;
    /// The pitch routine with the final pitch in AR.
    pub const PITCH: u32 = 0x1244;
    /// Return addresses of osc 3's and osc 4's calls of the pitch routine.
    pub const PITCH_RETURNS: [u32; 2] = [0x1061, 0x10DB];
    /// Osc 3 ring modulation (AR = amount, level in DM 0xF7CF).
    pub const OSC3_RM: u32 = 0x02F9;
    /// Osc 4 ring modulation (AR = amount, level in DM 0xF7D1).
    pub const OSC4_RM: u32 = 0x031B;
    /// DAC2 left and right multiply-accumulates (two paths each).
    pub const MAC: [[u32; 2]; 2] = [[0x0357, 0x035D], [0x036A, 0x0370]];
    /// Pitch table (PM, 24-bit 7.16 increments per semitone).
    pub const PITCH_TABLE: usize = 0x18C0;
    /// Osc 3/4 sample outputs.
    pub const OUT: [u16; 2] = [0xF7D0, 0xF7D2];
    /// Osc 3/4 levels after modulation.
    pub const LEVEL: [usize; 2] = [0xF7CF, 0xF7D1];
    /// Osc 3/4 wave numbers.
    pub const WAVE: [usize; 2] = [0xF7FD, 0xF7FE];
}

/// Sub-steps per sample.
pub const OS: usize = 4;
/// Decimator length.
const TAPS: usize = 172;
/// Decimator latency in 48 kHz samples.
#[allow(clippy::cast_precision_loss)]
pub const LATENCY: f64 = (TAPS - 1) as f64 / 2.0 / OS as f64;
/// Highest semitone the firmware's pitch split allows.
const MAX_SEMI: f64 = 126.0;

/// Band limits at 192 kHz.
const NARROW: BandLimit = BandLimit {
    pass: 18_000.0 / 192_000.0,
    stop: 20_000.0 / 192_000.0,
    max_harmonic: MAX_HARMONIC,
};
const WIDE: BandLimit = BandLimit {
    pass: 70_000.0 / 192_000.0,
    stop: 80_000.0 / 192_000.0,
    max_harmonic: WIDE_HARMONICS,
};
/// Harmonic cap of the wide band (bounds the cost at low pitch: full 80 kHz above
/// 156 Hz, 448 harmonics in full below; the cap fades smoothly).
const WIDE_HARMONICS: usize = 512;

/// Polyphase 4:1 decimator on four streams.
#[derive(Debug, Clone)]
struct Decimator {
    h: Vec<f64>,
    /// Newest first, twice over.
    hist: Vec<[f64; 4]>,
    pos: usize,
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-17 * sum {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

impl Decimator {
    #[allow(clippy::cast_precision_loss)]
    fn new() -> Self {
        let beta = 11.2;
        let fc = 24_000.0 / 192_000.0;
        let m = (TAPS - 1) as f64 / 2.0;
        let mut h: Vec<f64> = (0..TAPS)
            .map(|i| {
                let t = i as f64 - m;
                let sinc = if t == 0.0 {
                    2.0 * fc
                } else {
                    (std::f64::consts::TAU * fc * t).sin() / (std::f64::consts::PI * t)
                };
                let r = t / m;
                sinc * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
            })
            .collect();
        let s: f64 = h.iter().sum();
        for c in &mut h {
            *c /= s;
        }
        Self {
            h,
            hist: vec![[0.0; 4]; 2 * TAPS],
            pos: 0,
        }
    }

    fn push(&mut self, x: [f64; 4]) {
        self.pos = if self.pos == 0 {
            TAPS - 1
        } else {
            self.pos - 1
        };
        self.hist[self.pos] = x;
        self.hist[self.pos + TAPS] = x;
    }

    fn output(&self) -> [f64; 4] {
        let mut acc = [0.0; 4];
        for (c, x) in self.h.iter().zip(&self.hist[self.pos..self.pos + TAPS]) {
            for k in 0..4 {
                acc[k] = c.mul_add(x[k], acc[k]);
            }
        }
        acc
    }
}

/// Per-sample control values read from the firmware.
#[derive(Debug, Clone, Copy, Default)]
struct Controls {
    /// Final pitch, 1/256 semitone.
    pitch: [f64; 2],
    /// FM amount (≥ 0).
    fm: [f64; 2],
    /// Ring-mod amount (≥ 0).
    rm: [f64; 2],
    /// Level after modulation (≥ 0).
    level: [f64; 2],
}

/// The oscillators' state.
#[derive(Debug)]
pub struct MathOsc {
    ctl: Controls,
    phase: [f64; 2],
    /// Each oscillator's modulator value (20 kHz) of the last sub-step.
    modv: [f64; 2],
    next_mod: [f64; 2],
    dec: Decimator,
    /// Pending DAC2 terms (MR1 units).
    dac: [f64; 2],
    tap: Option<Arc<TzTap>>,
    ok: Option<bool>,
    calls: u32,
    /// Samples computed.
    pub samples: u64,
    /// Wall time spent in the synthesis hook, ns (if timing is on).
    pub busy_ns: u64,
    /// Measure the synthesis hook's wall time.
    pub timing: bool,
}

impl MathOsc {
    /// Oscillators at phase 0; `tap` gives the thru-zero FM depths (71/72).
    #[must_use]
    pub fn new(tap: Option<Arc<TzTap>>) -> Self {
        Self {
            ctl: Controls::default(),
            phase: [0.0; 2],
            modv: [0.0; 2],
            next_mod: [0.0; 2],
            dec: Decimator::new(),
            dac: [0.0; 2],
            tap,
            ok: None,
            calls: 0,
            samples: 0,
            busy_ns: 0,
            timing: false,
        }
    }

    fn firmware_ok(&mut self, core: &Core) -> bool {
        self.calls = self.calls.wrapping_add(1);
        if self.ok.is_none() || self.calls.is_multiple_of(1 << 16) {
            self.ok = Some(tzfm::firmware_fingerprint(core.mem()) == FINGERPRINT_35);
        }
        self.ok == Some(true)
    }

    /// Increment (cycles per sub-step) at pitch `p` (1/256 semitone).
    #[allow(clippy::many_single_char_names)]
    fn increment(mem: &[u32], p: f64) -> f64 {
        let p = p.max(0.0) / 256.0;
        let mut s = p.floor();
        let f = p - s;
        s = s.min(MAX_SEMI);
        // In range: 0 ≤ s ≤ 126.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i = addr::PITCH_TABLE + s as usize;
        let (a, b) = (f64::from(mem[i]), f64::from(mem[i + 1]));
        #[allow(clippy::cast_precision_loss)]
        let os = OS as f64;
        (b - a).mul_add(f, a) / f64::from(1u32 << 23) / os
    }

    /// Runs the sample: four sub-steps, decimation; returns the oscillator samples and
    /// the DAC2 terms.
    #[allow(clippy::cast_possible_truncation)]
    fn run(&mut self, mem: &[u32]) -> [f64; 4] {
        let c = self.ctl;
        let wave = addr::WAVE.map(|a| (mem[a] & 0x7F) as u8);
        let tz = self.tap.as_ref().map_or([0.0; 2], |t| {
            [t.depth(2), t.depth(3)].map(|d| f64::from(d) / 32768.0)
        });
        let other = |k: usize| 1 - k;
        // Modulated oscillators keep their harmonics to 80 kHz; modulators feed 20 kHz.
        let modulated: [bool; 2] =
            std::array::from_fn(|k| c.fm[k] != 0.0 || c.rm[k] != 0.0 || tz[k] != 0.0);
        let modulating: [bool; 2] = std::array::from_fn(|k| modulated[other(k)]);
        let base = [0, 1].map(|k| Self::increment(mem, c.pitch[k]));
        // An unmodulated oscillator runs first, so that the other one sees its value of
        // the same sub-step; two oscillators modulating each other see each other's
        // value of the previous sub-step.
        let order = if modulated[0] && !modulated[1] {
            [1, 0]
        } else {
            [0, 1]
        };
        let mutual = modulated[0] && modulated[1];
        for _ in 0..OS {
            let mut v = [0.0; 2];
            let mut out = [0.0; 2];
            for k in order {
                let mo = self.modv[other(k)];
                let mut inc = if c.fm[k] == 0.0 {
                    base[k]
                } else {
                    Self::increment(mem, c.fm[k].mul_add(mo, c.pitch[k]))
                };
                if tz[k] != 0.0 {
                    inc *= (4.0 * tz[k]).mul_add(mo, 1.0);
                }
                let ph = self.phase[k] + inc;
                self.phase[k] = ph - ph.floor();
                let limit = if modulated[k] { &WIDE } else { &NARROW };
                v[k] = band_limited_with(wave[k], self.phase[k], inc, limit) * I16_HEADROOM;
                let nm = if modulating[k] && modulated[k] {
                    band_limited_with(wave[k], self.phase[k], inc, &NARROW) * I16_HEADROOM
                } else {
                    v[k]
                };
                out[k] = v[k] * 32767.0 * gain(c.level[k], c.rm[k], mo);
                if mutual {
                    // Taken by the other oscillator from the next sub-step on.
                    self.next_mod[k] = nm;
                } else {
                    self.modv[k] = nm;
                }
            }
            if mutual {
                self.modv = self.next_mod;
            }
            self.dec.push([v[0], v[1], out[0], out[1]]);
        }
        self.samples += 1;
        self.dec.output()
    }

    fn synthesize(&mut self, core: &mut Core) {
        let t0 = self.timing.then(std::time::Instant::now);
        let r = self.run(core.mem());
        for (k, v) in r[..2].iter().enumerate() {
            // In range: |r| ≤ 1 + filter ripple, clamped.
            #[allow(clippy::cast_possible_truncation)]
            let s = (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            #[allow(clippy::cast_sign_loss)]
            core.write_mem(addr::OUT[k], u32::from(s as u16));
            if let Some(t) = &self.tap {
                t.set_osc(k, s);
            }
        }
        self.dac = [r[2], r[3]];
        if let Some(t0) = t0 {
            self.busy_ns += u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        }
    }
}

/// The firmware's oscillator gain with ring modulation (`level + rm·M/32768`, saturated,
/// clamped at 0), as a fraction of full scale.
#[must_use]
pub fn gain(level: f64, rm: f64, m: f64) -> f64 {
    rm.mul_add(m, level).clamp(0.0, 32767.0) / 32768.0
}

#[allow(clippy::cast_possible_wrap)]
fn signed(v: u16) -> f64 {
    f64::from(v as i16)
}

/// Replaces the multiply-accumulate about to run (`MR = MR + MX0*MY0 (SS)`) by `MR +
/// term` (MR1 units): the accumulator is pre-corrected by the product the instruction
/// will add.
fn inject(core: &mut Core, term: f64) {
    let frac = core.mstat_effective() & Mstat::M_MODE == 0;
    let r = core.regs();
    #[allow(clippy::cast_possible_wrap)]
    let prod = (i64::from(r.mx0 as i16) * i64::from(r.my0 as i16)) << u8::from(frac);
    // In range: |term| < 2^16, the product < 2^31.
    #[allow(clippy::cast_possible_truncation)]
    let add = (term * 65536.0).round() as i64;
    let mr = r.mr.value() + add - prod;
    core.regs_mut().mr = Acc40::new(mr);
}

/// Registers the math-oscillator hooks (they do nothing on another firmware).
///
/// # Panics
/// A hook finds the shared state poisoned (another hook panicked).
pub fn install(core: &mut Core, osc: &Arc<Mutex<MathOsc>>) {
    bluebox_mathosc::prepare();
    let lock = |o: &Arc<Mutex<MathOsc>>| Arc::clone(o);
    for (k, pc) in [addr::OSC3_FM, addr::OSC4_FM].into_iter().enumerate() {
        let o = lock(osc);
        core.add_hook(
            pc,
            Box::new(move |c: &mut Core| {
                let mut s = o.lock().expect("math osc");
                if s.firmware_ok(c) {
                    s.ctl.fm[k] = signed(c.regs().mx0).max(0.0);
                    c.regs_mut().mr = Acc40::ZERO;
                }
                HookAction::Continue
            }),
        );
    }
    let o = lock(osc);
    core.add_hook(
        addr::PITCH,
        Box::new(move |c: &mut Core| {
            let top = c.pc_stack().last().copied();
            if let Some(k) = addr::PITCH_RETURNS.iter().position(|&r| Some(r) == top) {
                let mut s = o.lock().expect("math osc");
                s.ctl.pitch[k] = f64::from(c.regs().ar);
            }
            HookAction::Continue
        }),
    );
    for (k, pc) in [addr::OSC3_RM, addr::OSC4_RM].into_iter().enumerate() {
        let o = lock(osc);
        core.add_hook(
            pc,
            Box::new(move |c: &mut Core| {
                let mut s = o.lock().expect("math osc");
                if !s.firmware_ok(c) {
                    return HookAction::Continue;
                }
                s.ctl.rm[k] = signed(c.regs().ar).max(0.0);
                s.ctl.level[k] = f64::from(c.mem()[addr::LEVEL[k]] & 0xFFFF).min(32767.0);
                if k == 1 {
                    s.synthesize(c);
                }
                HookAction::Continue
            }),
        );
    }
    for (k, pcs) in addr::MAC.into_iter().enumerate() {
        for pc in pcs {
            let o = lock(osc);
            core.add_hook(
                pc,
                Box::new(move |c: &mut Core| {
                    let s = o.lock().expect("math osc");
                    if s.ok == Some(true) {
                        let term = s.dac[k];
                        drop(s);
                        inject(c, term);
                    }
                    HookAction::Continue
                }),
            );
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
mod tests {
    use super::*;

    const N: usize = 1 << 15;
    const WARM: usize = 2048;

    /// A memory image with a synthetic equal-tempered pitch table (A4 = 440 Hz at
    /// semitone 69; not the firmware's) and the given wave numbers.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn mem(waves: [u8; 2]) -> Vec<u32> {
        let mut m = vec![0u32; 0x10000];
        for s in 0..128 {
            let f = 440.0 * 2f64.powf((f64::from(s) - 69.0) / 12.0);
            m[addr::PITCH_TABLE + s as usize] =
                (f / 48_000.0 * f64::from(1u32 << 23)).round() as u32;
        }
        m[addr::WAVE[0]] = u32::from(waves[0]);
        m[addr::WAVE[1]] = u32::from(waves[1]);
        m
    }

    fn pitch(semi: f64) -> f64 {
        semi * 256.0
    }

    fn render(o: &mut MathOsc, m: &[u32], n: usize) -> Vec<[f64; 4]> {
        (0..WARM + n).map(|_| o.run(m)).skip(WARM).collect()
    }

    /// The same oscillators with each 192 kHz sub-step's waveform evaluated at eight
    /// points (1.536 MHz, identical control values and phase path), decimated by a long
    /// filter: the continuous signal's audio band without the 192 kHz sampling's
    /// aliases. Osc 3 output only; `o` as for [`MathOsc::run`].
    #[allow(clippy::cast_precision_loss)]
    fn reference(o: &mut MathOsc, m: &[u32], n: usize) -> Vec<f64> {
        const R: usize = 16;
        let taps = (TAPS - 1) * R + 1;
        let (beta, fc, mid) = (
            12.0,
            24_000.0 / (192_000.0 * R as f64),
            (taps - 1) as f64 / 2.0,
        );
        let h: Vec<f64> = (0..taps)
            .map(|i| {
                let t = i as f64 - mid;
                let sinc = if t == 0.0 {
                    2.0 * fc
                } else {
                    (std::f64::consts::TAU * fc * t).sin() / (std::f64::consts::PI * t)
                };
                let r = t / mid;
                sinc * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
            })
            .collect();
        let norm: f64 = h.iter().sum();
        let mut hist = vec![0.0; taps];
        let mut pos = 0;
        let mut out = Vec::new();
        let c = o.ctl;
        let wave = addr::WAVE.map(|a| (m[a] & 0x7F) as u8);
        let fine = |l: &BandLimit| BandLimit {
            pass: l.pass / R as f64,
            stop: l.stop / R as f64,
            max_harmonic: l.max_harmonic,
        };
        // The phase path first: osc 4 unmodulated (run first, as in `run`), osc 3's
        // unwrapped phase at every 192 kHz sub-step.
        let subs = (WARM + n) * OS;
        let mut path = Vec::with_capacity(subs + 2);
        let mut incs = Vec::with_capacity(subs + 2);
        let mut unwrapped = o.phase[0];
        path.push(unwrapped);
        incs.push(MathOsc::increment(m, c.pitch[0]));
        for _ in 0..=subs {
            let inc4 = MathOsc::increment(m, c.pitch[1]);
            let p4 = o.phase[1] + inc4;
            o.phase[1] = p4 - p4.floor();
            let m4 = band_limited_with(wave[1], o.phase[1], inc4, &NARROW) * I16_HEADROOM;
            let inc = MathOsc::increment(m, c.fm[0].mul_add(m4, c.pitch[0]));
            unwrapped += inc;
            path.push(unwrapped);
            incs.push(inc);
        }
        let limit = fine(if c.fm[0] == 0.0 { &NARROW } else { &WIDE });
        // Between sub-steps the phase follows a Catmull-Rom curve through them (smooth,
        // through the same points the 192 kHz samples see); the reference then differs
        // from the 192 kHz samples only by what their sampling folds.
        for j in 1..=subs {
            let p0 = path[j.saturating_sub(2)];
            let (p1, p2, p3) = (path[j - 1], path[j], path[j + 1]);
            for i in 1..=R {
                let t = i as f64 / R as f64;
                let (t2, t3) = (t * t, t * t * t);
                let ph = 0.5
                    * (2.0 * p1
                        + (p2 - p0) * t
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t3);
                // The band limit follows the sub-steps' own increments (linearly), so
                // that at the shared points both weigh the harmonics alike.
                let d = (incs[j] - incs[j - 1]).mul_add(t, incs[j - 1]);
                let v = band_limited_with(wave[0], ph - ph.floor(), d / R as f64, &limit)
                    * I16_HEADROOM;
                pos = if pos == 0 { taps - 1 } else { pos - 1 };
                hist[pos] = v;
            }
            if j % OS == 0 {
                let y: f64 = (0..taps)
                    .map(|i| h[i] * hist[(pos + i) % taps])
                    .sum::<f64>()
                    / norm;
                if j / OS > WARM {
                    out.push(y);
                }
            }
        }
        out
    }

    /// Error power of `x` against `r` relative to the power of `r`, dB, both first
    /// low-passed to 17.5 kHz (the reference's long decimator is flat only to about
    /// 19.5 kHz). −∞ when there is no signal.
    #[allow(clippy::cast_precision_loss)]
    fn error_db(x: &[f64], r: &[f64]) -> f64 {
        let taps = 401;
        let mid = 200.0;
        let fc = 17_500.0 / 48_000.0;
        let h: Vec<f64> = (0..taps)
            .map(|i| {
                let t = f64::from(i) - mid;
                let sinc = if t == 0.0 {
                    2.0 * fc
                } else {
                    (std::f64::consts::TAU * fc * t).sin() / (std::f64::consts::PI * t)
                };
                let q = t / mid;
                sinc * bessel_i0(12.0 * (1.0 - q * q).max(0.0).sqrt()) / bessel_i0(12.0)
            })
            .collect();
        let lp = |v: &[f64]| -> Vec<f64> {
            (taps as usize..v.len())
                .map(|n| (0..taps as usize).map(|i| h[i] * v[n - i]).sum())
                .collect()
        };
        let (a, b) = (lp(x), lp(r));
        let e: f64 = a.iter().zip(&b).map(|(p, q)| (p - q).powi(2)).sum();
        let s: f64 = b.iter().map(|q| q * q).sum();
        if s == 0.0 {
            return f64::NEG_INFINITY;
        }
        10.0 * (e / s).log10()
    }

    /// |X(b)|² for b < N/2 (radix-2 FFT).
    #[allow(clippy::cast_precision_loss)]
    fn power_spectrum(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let bits = n.trailing_zeros();
        let mut re: Vec<f64> = (0..n)
            .map(|i| x[i.reverse_bits() >> (usize::BITS - bits)])
            .collect();
        let mut im = vec![0.0; n];
        let mut len = 2;
        while len <= n {
            let w = -std::f64::consts::TAU / len as f64;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (s, c) = (w * k as f64).sin_cos();
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
        (0..n / 2).map(|b| re[b] * re[b] + im[b] * im[b]).collect()
    }

    fn alias_db(waves: [u8; 2], ctl: Controls, n: usize) -> f64 {
        let m = mem(waves);
        let mut a = MathOsc::new(None);
        a.ctl = ctl;
        let mut b = MathOsc::new(None);
        b.ctl = ctl;
        let x: Vec<f64> = render(&mut a, &m, n).iter().map(|r| r[0]).collect();
        let r = reference(&mut b, &m, n);
        error_db(&x, &r)
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
    fn unmodulated_families_do_not_alias() {
        for wave in [15u8, 23, 31, 63, 95, 127] {
            for semi in [36.0, 60.0, 84.0, 103.5] {
                let ctl = Controls {
                    pitch: [pitch(semi), pitch(60.0)],
                    ..Controls::default()
                };
                let db = alias_db([wave, 0], ctl, 4096);
                assert!(db < -100.0, "wave {wave} semitone {semi}: {db:.1} dB");
            }
        }
    }

    /// The audit case: a saw near 997 Hz frequency-modulated by a sine near 1400 Hz at
    /// FM amount 25 (and 10).
    #[test]
    #[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
    fn fm_25_stays_below_minus_85_dbc() {
        let ctl = Controls {
            pitch: [pitch(83.0 + 0.1), pitch(89.0 - 0.01)],
            fm: [25.0 * 163.0, 0.0],
            ..Controls::default()
        };
        let db = alias_db([15, 0], ctl, 4096);
        println!("FM 25 alias {db:.1} dBc");
        let fm10 = alias_db(
            [15, 0],
            Controls {
                fm: [10.0 * 163.0, 0.0],
                ..ctl
            },
            4096,
        );
        println!("FM 10 alias {fm10:.1} dBc");
        assert!(fm10 < -100.0, "{fm10:.1} dB");
        assert!(db < -85.0, "{db:.1} dB");
    }

    #[test]
    fn fm_law_is_the_firmwares() {
        let m = mem([0, 0]);
        // One FM step (163) with a full-scale modulator adds 163/256 semitone to the
        // pitch, which the firmware turns into an increment linearly between the
        // neighbouring semitones' table entries.
        let f0 = MathOsc::increment(&m, pitch(60.0));
        let f1 = MathOsc::increment(&m, 163.0f64.mul_add(1.0, pitch(60.0)));
        let next = MathOsc::increment(&m, pitch(61.0));
        let want = (next - f0).mul_add(163.0 / 256.0, f0);
        assert!((f1 / want - 1.0).abs() < 1e-12, "{f1} vs {want}");
        // The firmware caps the semitone at 126 and never goes below pitch 0.
        let top = MathOsc::increment(&m, pitch(126.5));
        assert_eq!(MathOsc::increment(&m, pitch(140.5)), top);
        assert_eq!(MathOsc::increment(&m, -500.0), MathOsc::increment(&m, 0.0));
    }

    #[test]
    fn ring_mod_is_level_modulation_clamped_at_zero() {
        assert_eq!(gain(0.0, 16384.0, -0.5), 0.0);
        assert_eq!(gain(8192.0, 16384.0, 0.5), 0.5);
        assert_eq!(gain(32767.0, 16384.0, 1.0), 32767.0 / 32768.0);
        // Ring modulation alone: the output follows osc 3 where osc 4 is positive.
        let m = mem([0, 0]);
        let mut o = MathOsc::new(None);
        o.ctl = Controls {
            pitch: [pitch(72.0), pitch(48.0)],
            rm: [32767.0, 0.0],
            ..Controls::default()
        };
        let r = render(&mut o, &m, 4800);
        let (pos, neg): (Vec<&[f64; 4]>, Vec<&[f64; 4]>) = r.iter().partition(|x| x[1] > 0.1);
        let rms =
            |v: &[&[f64; 4]]| (v.iter().map(|x| x[2] * x[2]).sum::<f64>() / v.len() as f64).sqrt();
        let neg: Vec<&[f64; 4]> = neg.into_iter().filter(|x| x[1] < -0.1).collect();
        assert!(rms(&pos) > 3000.0, "{}", rms(&pos));
        assert!(
            rms(&neg) < 0.01 * rms(&pos),
            "{} vs {}",
            rms(&neg),
            rms(&pos)
        );
    }

    /// Linear thru-zero FM (destination 71) on osc 3: the mean frequency stays, so with
    /// carrier and modulator on a common grid every component stays on it; the energy
    /// off the grid is the alias.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "slow in debug: run with --release")]
    #[allow(clippy::cast_precision_loss)]
    fn digital_tzfm_71_runs_through_zero_without_aliasing() {
        // Grid g = 3·48000/N (three bins); increments 768·k (7.16) give k·g exactly.
        let g = 3.0 * 48_000.0 / N as f64;
        let mut m = mem([0, 0]);
        let (kc, km) = (1361u32, 1907u32);
        m[addr::PITCH_TABLE + 60] = 768 * kc;
        m[addr::PITCH_TABLE + 61] = 768 * kc;
        m[addr::PITCH_TABLE + 50] = 768 * km;
        m[addr::PITCH_TABLE + 51] = 768 * km;
        let tap = TzTap::new();
        tap.set_depth(2, 16384);
        let mut o = MathOsc::new(Some(Arc::clone(&tap)));
        o.ctl = Controls {
            pitch: [pitch(60.0), pitch(50.0)],
            ..Controls::default()
        };
        // Whole periods only: let the decimator settle, then N samples.
        for _ in 0..N {
            o.run(&m);
        }
        let mut min_phase_step = f64::MAX;
        let x: Vec<f64> = (0..N)
            .map(|_| {
                let before = o.phase[0];
                let r = o.run(&m)[0];
                let mut d = o.phase[0] - before;
                d -= d.round();
                min_phase_step = min_phase_step.min(d);
                r
            })
            .collect();
        assert!(min_phase_step < 0.0, "the phase runs backwards at times");
        // Power per bin (rectangular window: everything is periodic in N).
        let p = power_spectrum(&x);
        let (mut on, mut off) = (0.0, 0.0);
        for (b, &pb) in p.iter().enumerate().skip(1) {
            if b % 3 == 0 {
                on += pb;
            } else {
                off += pb;
            }
        }
        // The lower sideband fc − fm folds to |kc − km|·g.
        let lower = p[3 * (km - kc) as usize];
        let alias = 10.0 * (off / on).log10();
        println!("TZFM 71 (depth 0.5): alias {alias:.1} dBc, grid {g:.3} Hz");
        assert!(lower > 1e-3 * on, "sidebands present");
        assert!(alias < -85.0, "{alias:.1} dBc");
    }
}
