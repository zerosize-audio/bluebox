//! The ANALYZER page's signal side: a tap of the plugin's stereo output that the audio
//! thread writes and the editor reads, and the analysis the page draws (spectrum, levels,
//! correlation, a triggered scope trace), with display ballistics.
//!
//! The tap is a ring of atomics, not a queue: the audio thread overwrites it without
//! waiting, allocating or locking, and the editor copies out the newest frames when it
//! draws. A frame torn between two writes only shows as one odd sample on screen.

// Signal arithmetic on buffer sizes far below 2^23 and display values: the float/int
// casts cannot lose anything that matters, and DSP reads best with short names.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// Frames the tap keeps: enough for the longest window (a 16384-point FFT at high rates).
pub const TAP_LEN: usize = 1 << 15;

/// Display range of the spectrum (dB).
pub const DB_TOP: f32 = -6.0;
pub const DB_BOT: f32 = -84.0;
/// Display points across 20 Hz–20 kHz.
pub const NPTS: usize = 220;
/// Third-octave band centres shown in 1/3-OCT mode, 20 Hz–20 kHz.
pub const NBANDS: usize = 31;
/// The scope's span in seconds (640 samples at 48 kHz).
pub const SCOPE_SECONDS: f32 = 640.0 / 48_000.0;
/// Points drawn along the scope trace.
pub const SCOPE_POINTS: usize = 500;

/// The output tap the audio thread writes and the editor reads.
pub struct Tap {
    left: Box<[AtomicU32]>,
    right: Box<[AtomicU32]>,
    /// Frames written so far (wraps; the ring index is this modulo [`TAP_LEN`]).
    written: AtomicUsize,
    /// Whether the editor is showing the analyzer; the audio thread writes only then.
    pub on: AtomicBool,
    /// The host sample rate the frames were written at.
    pub rate: AtomicU32,
}

impl Default for Tap {
    fn default() -> Self {
        Self::new()
    }
}

impl Tap {
    #[must_use]
    pub fn new() -> Self {
        let ring = || (0..TAP_LEN).map(|_| AtomicU32::new(0)).collect();
        Self {
            left: ring(),
            right: ring(),
            written: AtomicUsize::new(0),
            on: AtomicBool::new(false),
            rate: AtomicU32::new(48_000),
        }
    }

    /// Appends one stereo frame (audio thread).
    pub fn push(&self, l: f32, r: f32) {
        let n = self.written.load(Ordering::Relaxed);
        let i = n % TAP_LEN;
        self.left[i].store(l.to_bits(), Ordering::Relaxed);
        self.right[i].store(r.to_bits(), Ordering::Relaxed);
        self.written.store(n.wrapping_add(1), Ordering::Release);
    }

    /// Frames written so far.
    #[must_use]
    pub fn written(&self) -> usize {
        self.written.load(Ordering::Acquire)
    }

    /// Copies the newest `left.len()` frames, oldest first, into `left` and `right`.
    /// Frames never written read as silence.
    pub fn read(&self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len()).min(TAP_LEN);
        let end = self.written();
        for k in 0..n {
            let back = n - k;
            if back > end {
                left[k] = 0.0;
                right[k] = 0.0;
            } else {
                let i = (end - back) % TAP_LEN;
                left[k] = f32::from_bits(self.left[i].load(Ordering::Relaxed));
                right[k] = f32::from_bits(self.right[i].load(Ordering::Relaxed));
            }
        }
    }
}

/// In-place radix-2 complex FFT (`re.len()` a power of two).
pub fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f32).sin_cos();
                let a = start + k;
                let b = a + len / 2;
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// The FFT size for a sample rate: 4096 at 44.1/48 kHz, more at higher rates so the
/// low end keeps its resolution.
#[must_use]
pub fn fft_size(rate: f32) -> usize {
    if rate <= 50_000.0 {
        4096
    } else if rate <= 100_000.0 {
        8192
    } else {
        16_384
    }
}

/// The frequency at display point `i` of `n`, log-spaced 20 Hz–20 kHz.
#[must_use]
pub fn freq_at(i: usize, n: usize) -> f32 {
    20.0 * 1000f32.powf(i as f32 / (n - 1).max(1) as f32)
}

/// Power spectrum of `x` (Hann-windowed, normalised so a full-scale sine reads 0 dB at its
/// bin), bins `0..=n/2`.
#[must_use]
pub fn power_spectrum(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    let mut re: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, v)| v * (0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos()))
        .collect();
    let mut im = vec![0.0; n];
    fft(&mut re, &mut im);
    let scale = 4.0 / n as f32;
    (0..=n / 2)
        .map(|k| {
            let m = (re[k] * re[k] + im[k] * im[k]).sqrt() * scale;
            m * m
        })
        .collect()
}

/// Mean power of `p` (bins of `bin_hz`) between `lo` and `hi` Hz; the nearest bin when
/// the band holds none.
fn band_power(p: &[f32], bin_hz: f32, lo: f32, hi: f32) -> f32 {
    let a = (lo / bin_hz).ceil() as usize;
    let b = ((hi / bin_hz).floor() as usize).min(p.len() - 1);
    if a <= b {
        p[a..=b].iter().sum::<f32>() / (b - a + 1) as f32
    } else {
        p[((lo * hi).sqrt() / bin_hz).round() as usize % p.len()]
    }
}

/// dB with the +3 dB/octave tilt (about 1 kHz) that makes typical music read flat.
fn tilted_db(power: f32, f: f32) -> f32 {
    10.0 * (power + 1e-12).log10() + 3.0 * (f / 1000.0).log2()
}

/// The FFT curve: power averaged over ±1/7 octave about each of `NPTS` log-spaced
/// points, tilted, then smoothed over 7 neighbouring points.
#[must_use]
pub fn spectrum_curve(p: &[f32], rate: f32) -> Vec<f32> {
    let bin_hz = rate / (2.0 * (p.len() - 1) as f32);
    let edge = 2f32.powf(1.0 / 7.0);
    let raw: Vec<f32> = (0..NPTS)
        .map(|i| {
            let f = freq_at(i, NPTS);
            tilted_db(band_power(p, bin_hz, f / edge, f * edge), f)
        })
        .collect();
    (0..NPTS)
        .map(|i| {
            (0..7)
                .map(|k| raw[(i + k).saturating_sub(3).min(NPTS - 1)])
                .sum::<f32>()
                / 7.0
        })
        .collect()
}

/// Third-octave levels: power summed over each band (±1/6 octave), tilted like the curve.
#[must_use]
pub fn third_octaves(p: &[f32], rate: f32) -> Vec<f32> {
    let bin_hz = rate / (2.0 * (p.len() - 1) as f32);
    let edge = 2f32.powf(1.0 / 6.0);
    (0..NBANDS)
        .map(|i| {
            let f = freq_at(i, NBANDS);
            tilted_db(band_power(p, bin_hz, f / edge, f * edge), f)
        })
        .collect()
}

/// RMS level in dBFS.
#[must_use]
pub fn rms_db(x: &[f32]) -> f32 {
    if x.is_empty() {
        return -120.0;
    }
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    20.0 * (ms.sqrt() + 1e-9).log10()
}

/// Peak level in dBFS.
#[must_use]
pub fn peak_db(x: &[f32]) -> f32 {
    20.0 * (x.iter().fold(0.0f32, |m, v| m.max(v.abs())) + 1e-9).log10()
}

/// Pearson correlation of `l` and `r`; `1` when either is silent.
#[must_use]
pub fn correlation(l: &[f32], r: &[f32]) -> f32 {
    let n = l.len().min(r.len());
    if n < 2 {
        return 1.0;
    }
    let ml = l[..n].iter().sum::<f32>() / n as f32;
    let mr = r[..n].iter().sum::<f32>() / n as f32;
    let (mut lr, mut ll, mut rr) = (0.0f32, 0.0f32, 0.0f32);
    for (a, b) in l[..n].iter().zip(&r[..n]) {
        let (a, b) = (a - ml, b - mr);
        lr += a * b;
        ll += a * a;
        rr += b * b;
    }
    if ll < 1e-12 || rr < 1e-12 {
        1.0
    } else {
        (lr / (ll * rr).sqrt()).clamp(-1.0, 1.0)
    }
}

/// Moving average of `x` over `taps` samples, centred, same length.
fn smooth(x: &[f32], taps: usize) -> Vec<f32> {
    let half = taps / 2;
    (0..x.len())
        .map(|i| {
            let a = i.saturating_sub(half);
            let b = (i + taps - half).min(x.len());
            x[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect()
}

/// A scope trace of `span` samples from `mono` (oldest first): starts a quarter span
/// before the rising zero crossing, found on a 24-tap low-passed copy, nearest the
/// latest point that leaves the whole span on screen. Returns the 9-tap smoothed trace
/// and the trigger's offset in it (`None` without a crossing: the newest span, free-run).
#[must_use]
pub fn scope_trace(mono: &[f32], span: usize) -> (Vec<f32>, Option<usize>) {
    let lead = span / 4;
    let n = mono.len();
    let take = |a: usize| {
        let s = smooth(&mono[a.saturating_sub(4)..(a + span + 4).min(n)], 9);
        let off = a.min(4);
        let mut w: Vec<f32> = s[off..].iter().copied().take(span).collect();
        w.resize(span, 0.0);
        w
    };
    if n < span + lead + 2 {
        return (take(n.saturating_sub(span)), None);
    }
    let lp = smooth(mono, 24);
    // The trigger must leave `span - lead` samples after it and `lead` before.
    let last = n - (span - lead) - 1;
    let wanted = last.saturating_sub(span / 2);
    let best = (lead..last)
        .filter(|&i| lp[i] <= 0.0 && lp[i + 1] > 0.0)
        .min_by_key(|&i| i.abs_diff(wanted));
    match best {
        Some(t) => (take(t - lead), Some(lead)),
        None => (take(n - span), None),
    }
}

/// Moves `cur` toward `target`: rising by `rise`, falling by `fall`, as fractions per
/// 60 Hz frame, scaled to a frame of `dt` seconds.
#[must_use]
pub fn ballistic(cur: f32, target: f32, rise: f32, fall: f32, dt: f32) -> f32 {
    let k = if target > cur { rise } else { fall };
    let k = 1.0 - (1.0 - k).powf(dt * 60.0);
    cur + k * (target - cur)
}

/// Which signal the spectrum and the scope show.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Channel {
    /// The mid signal, (L + R) / 2.
    #[default]
    Both,
    Left,
    Right,
}

/// What the page asks of the analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct View {
    pub channel: Channel,
    /// Trigger the scope on a falling crossing instead of a rising one.
    pub falling: bool,
}

/// Everything the page draws, with its ballistics.
#[derive(Clone)]
pub struct Analysis {
    pub rate: f32,
    pub nfft: usize,
    /// FFT curve (dB) at [`NPTS`] points, and its peak hold.
    pub curve: Vec<f32>,
    pub hold: Vec<f32>,
    /// Third-octave levels (dB) and their peak hold.
    pub bands: Vec<f32>,
    pub band_hold: Vec<f32>,
    /// Per-channel RMS and peak (dBFS) for the meters.
    pub level: [f32; 2],
    pub peak: [f32; 2],
    /// 200 ms RMS of L+R, smoothed, for the subtitle.
    pub rms: f32,
    pub corr: f32,
    pub scope: Vec<f32>,
    pub trigger: Option<usize>,
    /// Scope amplitude scale (floor 0.25, decays 3% a frame).
    pub amp: f32,
    started: bool,
    left: Vec<f32>,
    right: Vec<f32>,
}

impl Default for Analysis {
    fn default() -> Self {
        Self {
            rate: 48_000.0,
            nfft: 4096,
            curve: vec![DB_BOT; NPTS],
            hold: vec![DB_BOT; NPTS],
            bands: vec![DB_BOT; NBANDS],
            band_hold: vec![DB_BOT; NBANDS],
            level: [-90.0; 2],
            peak: [-90.0; 2],
            rms: -90.0,
            corr: 1.0,
            scope: vec![0.0; SCOPE_POINTS],
            trigger: None,
            amp: 0.25,
            started: false,
            left: Vec::new(),
            right: Vec::new(),
        }
    }
}

impl Analysis {
    /// Reads the newest frames from `tap` and advances the display by `dt` seconds.
    pub fn update(&mut self, tap: &Tap, dt: f32, view: View) {
        let rate = tap.rate.load(Ordering::Relaxed).max(8000) as f32;
        let nfft = fft_size(rate);
        let corr_len = (rate * 0.1) as usize;
        let need = nfft.max(corr_len * 2).clamp(4096, TAP_LEN);
        self.left.resize(need, 0.0);
        self.right.resize(need, 0.0);
        tap.read(&mut self.left, &mut self.right);
        let (l, r) = (self.left.clone(), self.right.clone());
        self.analyse(&l, &r, rate, dt, view);
    }

    /// Drops the peak holds, so they restart from the current levels.
    pub fn reset_peaks(&mut self) {
        self.hold.clone_from(&self.curve);
        self.band_hold.clone_from(&self.bands);
        self.peak = self.level;
    }

    /// Advances the display from the newest frames `l`, `r` (oldest first) at `rate`.
    pub fn analyse(&mut self, l: &[f32], r: &[f32], rate: f32, dt: f32, view: View) {
        let dt = dt.clamp(1.0 / 240.0, 0.25);
        let n = l.len().min(r.len());
        let mono: Vec<f32> = match view.channel {
            Channel::Both => l[..n]
                .iter()
                .zip(&r[..n])
                .map(|(a, b)| 0.5 * (a + b))
                .collect(),
            Channel::Left => l[..n].to_vec(),
            Channel::Right => r[..n].to_vec(),
        };
        let nfft =
            fft_size(rate).min(n.next_power_of_two() / if n.is_power_of_two() { 1 } else { 2 });
        self.rate = rate;
        self.nfft = nfft;
        let p = power_spectrum(&mono[n - nfft..]);
        let curve = spectrum_curve(&p, rate);
        let bands = third_octaves(&p, rate);
        let first = !self.started;
        self.started = true;
        let step = |cur: &mut [f32], hold: &mut [f32], new: &[f32]| {
            for ((c, h), v) in cur.iter_mut().zip(hold.iter_mut()).zip(new) {
                *c = if first {
                    *v
                } else {
                    ballistic(*c, *v, 0.65, 0.18, dt)
                };
                *h = (*h - 0.35 * dt * 60.0).max(*c);
            }
        };
        step(&mut self.curve, &mut self.hold, &curve);
        step(&mut self.bands, &mut self.band_hold, &bands);

        let meter = ((rate / 60.0) as usize).clamp(64, n);
        for (c, x) in [&l[n - meter..n], &r[n - meter..n]].into_iter().enumerate() {
            let (lv, pk) = (rms_db(x), peak_db(x));
            self.level[c] = if lv > self.level[c] {
                lv
            } else {
                ballistic(self.level[c], lv, 1.0, 0.12, dt)
            };
            // Holds the highest recent peak, falling 0.4 dB a 60 Hz frame.
            self.peak[c] = pk.max(self.peak[c] - 0.4 * dt * 60.0).max(-120.0);
        }
        let win = ((rate * 0.2) as usize).min(n);
        let rms = rms_db(&mono[n - win..]);
        self.rms = if first {
            rms
        } else {
            ballistic(self.rms, rms, 0.1, 0.1, dt)
        };
        let win = ((rate * 0.1) as usize).min(n);
        let corr = correlation(&l[n - win..n], &r[n - win..n]);
        self.corr = if first {
            corr
        } else {
            ballistic(self.corr, corr, 0.08, 0.08, dt)
        };

        let span = ((rate * SCOPE_SECONDS) as usize).max(64);
        let look = (span * 4).min(n);
        let sign = if view.falling { -1.0 } else { 1.0 };
        let seen: Vec<f32> = mono[n - look..].iter().map(|v| sign * v).collect();
        let (mut trace, trig) = scope_trace(&seen, span);
        for v in &mut trace {
            *v *= sign;
        }
        self.scope = (0..SCOPE_POINTS)
            .map(|i| trace[i * (span - 1) / (SCOPE_POINTS - 1)])
            .collect();
        self.trigger = trig.map(|t| t * (SCOPE_POINTS - 1) / (span - 1));
        let amp = (trace.iter().fold(0.0f32, |m, v| m.max(v.abs())) * 1.15).max(0.25);
        self.amp = amp.max(self.amp * 0.97f32.powf(dt * 60.0));
    }

    /// The display point with the strongest level between 40 Hz and 12 kHz, if it stands
    /// 12 dB above the floor.
    #[must_use]
    pub fn strongest(&self) -> Option<usize> {
        (0..NPTS)
            .filter(|&i| (40.0..12_000.0).contains(&freq_at(i, NPTS)))
            .max_by(|&a, &b| self.curve[a].total_cmp(&self.curve[b]))
            .filter(|&i| self.curve[i] > DB_BOT + 12.0)
    }
}

/// A frequency as the analyzer labels it: `440 HZ`, `2.5K`; from 995 Hz in kHz, so a
/// display point just under 1 kHz reads `1.0K`, not `995 HZ`.
#[must_use]
pub fn freq_label(f: f32) -> String {
    if f >= 995.0 {
        format!("{:.1}K", f / 1000.0)
    } else {
        format!("{f:.0} HZ")
    }
}

/// Where a level sits along a meter, `0..=1`: −60…0 dB with an exponent of 1.6 so the
/// top end gets more room.
#[must_use]
pub fn meter_pos(db: f32) -> f32 {
    ((db.clamp(-60.0, 0.0) + 60.0) / 60.0).powf(1.6)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(f: f32, rate: f32, n: usize, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * PI * f * i as f32 / rate).sin())
            .collect()
    }

    #[test]
    fn the_fft_matches_a_direct_dft() {
        let n = 64;
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 13) as f32 - 6.0) / 6.0).collect();
        let (mut re, mut im) = (x.clone(), vec![0.0; n]);
        fft(&mut re, &mut im);
        for k in 0..n {
            let (mut dr, mut di) = (0.0f64, 0.0f64);
            for (i, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
                dr += f64::from(*v) * a.cos();
                di += f64::from(*v) * a.sin();
            }
            assert!((f64::from(re[k]) - dr).abs() < 1e-3, "re {k}");
            assert!((f64::from(im[k]) - di).abs() < 1e-3, "im {k}");
        }
    }

    #[test]
    fn a_sine_peaks_at_its_frequency_at_about_0_db() {
        let rate = 48_000.0;
        let p = power_spectrum(&sine(1000.0, rate, 4096, 1.0));
        let bin_hz = rate / 4096.0;
        let k = (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
        assert!((k as f32 * bin_hz - 1000.0).abs() < bin_hz);
        let db = 10.0 * p[k].log10();
        assert!(db.abs() < 1.5, "{db}");
    }

    #[test]
    fn the_analysis_marks_the_tone_and_reads_its_levels() {
        let rate = 48_000.0;
        let x = sine(440.0, rate, 16_384, 0.5);
        let mut a = Analysis::default();
        for _ in 0..30 {
            a.analyse(&x, &x, rate, 1.0 / 60.0, View::default());
        }
        let f = freq_at(a.strongest().expect("a peak"), NPTS);
        assert!((f / 440.0).log2().abs() < 0.1, "{f}");
        // A 0.5 sine: RMS −9 dBFS, peak −6 dBFS.
        assert!((a.level[0] + 9.03).abs() < 0.3, "{}", a.level[0]);
        assert!((a.peak[0] + 6.02).abs() < 0.3, "{}", a.peak[0]);
        assert!((a.rms + 9.03).abs() < 0.3, "{}", a.rms);
        assert!((a.corr - 1.0).abs() < 1e-3);
        // The scope triggers and its scale follows the signal.
        assert!(a.trigger.is_some());
        assert!((a.amp - 0.575).abs() < 0.02, "{}", a.amp);
    }

    #[test]
    fn a_falling_trigger_starts_on_a_falling_crossing_and_channels_pick_the_signal() {
        let rate = 48_000.0;
        let x = sine(200.0, rate, 16_384, 0.8);
        let silent = vec![0.0; x.len()];
        let mut a = Analysis::default();
        let view = View {
            channel: Channel::Right,
            falling: true,
        };
        a.analyse(&silent, &x, rate, 1.0 / 60.0, view);
        let t = a.trigger.expect("a crossing");
        assert!(a.scope[t + 5] < a.scope[t], "falling through the trigger");
        // The right channel alone: the full sine, not half of it.
        assert!((a.amp - 0.92).abs() < 0.02, "{}", a.amp);
        a.analyse(&silent, &x, rate, 1.0 / 60.0, View::default());
        assert!(a.amp > 0.4 && a.trigger.is_some());
        a.reset_peaks();
        assert_eq!(a.peak, a.level);
    }

    #[test]
    fn opposite_channels_correlate_negatively_and_silence_reads_one() {
        let x = sine(300.0, 48_000.0, 4800, 0.3);
        let y: Vec<f32> = x.iter().map(|v| -v).collect();
        assert!((correlation(&x, &y) + 1.0).abs() < 1e-4);
        assert_eq!(correlation(&x, &vec![0.0; 4800]), 1.0);
    }

    #[test]
    fn the_scope_starts_a_quarter_span_before_a_rising_crossing() {
        let rate = 48_000.0;
        let x = sine(200.0, rate, 4000, 0.8);
        let (trace, trig) = scope_trace(&x, 640);
        assert_eq!(trace.len(), 640);
        let t = trig.expect("a crossing");
        assert_eq!(t, 160);
        assert!(trace[t - 3] < 0.05 && trace[t + 3] > -0.05);
        assert!(trace[t + 20] > trace[t]);
    }

    #[test]
    fn the_tap_returns_the_newest_frames_in_order() {
        let tap = Tap::new();
        let (mut l, mut r) = (vec![9.0; 4], vec![9.0; 4]);
        tap.read(&mut l, &mut r);
        assert_eq!(l, [0.0; 4], "never written reads silent");
        for i in 0..(TAP_LEN + 10) {
            tap.push(i as f32, -(i as f32));
        }
        tap.read(&mut l, &mut r);
        let last = (TAP_LEN + 9) as f32;
        assert_eq!(l, [last - 3.0, last - 2.0, last - 1.0, last]);
        assert_eq!(r, [-(last - 3.0), -(last - 2.0), -(last - 1.0), -last]);
    }

    #[test]
    fn ballistics_rise_fast_fall_slow_at_any_frame_rate() {
        let up = ballistic(-60.0, 0.0, 0.65, 0.18, 1.0 / 60.0);
        let down = ballistic(0.0, -60.0, 0.65, 0.18, 1.0 / 60.0);
        assert!((up + 21.0).abs() < 1e-3 && (down + 10.8).abs() < 1e-3);
        // Two 120 Hz frames move as far as one 60 Hz frame.
        let half = ballistic(-60.0, 0.0, 0.65, 0.18, 1.0 / 120.0);
        let two = ballistic(half, 0.0, 0.65, 0.18, 1.0 / 120.0);
        assert!((two - up).abs() < 1e-3);
    }

    #[test]
    fn meters_and_labels_read_as_the_handout_shows() {
        assert_eq!(meter_pos(-60.0), 0.0);
        assert_eq!(meter_pos(0.0), 1.0);
        assert!(meter_pos(-6.0) > 0.8);
        assert_eq!(freq_label(440.0), "440 HZ");
        assert_eq!(freq_label(2500.0), "2.5K");
        assert_eq!(freq_label(999.0), "1.0K");
        assert_eq!(freq_label(990.0), "990 HZ");
    }
}
