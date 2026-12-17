//! Analog oscillators (osc 1 and osc 2) as modulation-matrix sources 25 and 26.
//!
//! On hardware the modulation matrix runs in the DSP, which only sees the digital
//! oscillators (osc 3 = source 23, osc 4 = source 24). This extension feeds the analog
//! voice board's pre-level oscillator outputs (left = osc 1, right = osc 2) back into the
//! DSP mod-slot dispatcher as sources 25 and 26, and raises the PIC and DSP limits on the
//! four mod-slot source parameters (`85, 90, 93, 96`) from 24 to 26.
//!
//! Programs that only use stock sources 0–24 never trigger the hook's override and behave
//! identically to stock firmware.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use adsp219x::core::{Core, HookAction};

use crate::tzfm::{self, FINGERPRINT_35, PIC_MAX_TABLE, firmware_fingerprint};

/// First analog-oscillator modulation source number (`25 = OSC 1`, `26 = OSC 2`).
pub const FIRST_SOURCE: u16 = 25;
/// Highest modulation source number accepted when patched (`26 = OSC 2`).
pub const MAX_SOURCE: u8 = 26;
/// Stock maximum modulation source number (`24 = OSC 4`).
pub const STOCK_MAX_SOURCE: u8 = 24;
/// Mod-slot source parameter numbers (`Mod 1..4 Source`).
pub const SOURCE_PARAMS: [usize; 4] = [85, 90, 93, 96];

/// DSP 3.5 addresses for mod-slot source dispatch.
pub mod addr {
    /// Indirect jump through `I0` into the 2-word source table (`AR = source`, `I5`
    /// already pointing at the slot's amount parameter).
    pub const SOURCE_JUMP: u32 = 0x166F;
    /// Common tail reached by NOISE / OSC 3 / OSC 4 with the signed source sample in
    /// `MY0`, which scales by `AMOUNT_CURVE` and dispatches to the destination.
    pub const SOURCE_AFTER: u16 = 0x16C1;
}

/// Raises the PIC's maximum for the four mod-slot source parameters from 24 to 26 in
/// `flash` (the emulator's copy of the PIC image). Bytes that do not hold the stock value
/// are left alone; returns how many were raised.
pub fn patch_pic_limits(flash: &mut [u8]) -> usize {
    let mut n = 0;
    for p in SOURCE_PARAMS {
        if let Some(b) = flash.get_mut(PIC_MAX_TABLE + p)
            && *b == STOCK_MAX_SOURCE
        {
            *b = MAX_SOURCE;
            n += 1;
        }
    }
    n
}

/// Raises the DSP's maximum of the four mod-slot source parameters to [`MAX_SOURCE`]
/// where it holds the stock value; returns how many were raised.
pub(crate) fn patch_dsp_limits(core: &mut Core) -> usize {
    let mut n = 0;
    for p in SOURCE_PARAMS {
        let a = tzfm::addr::MAX_TABLE as usize + p;
        let w = core.mem()[a];
        if (w >> 8) & 0xFF == u32::from(STOCK_MAX_SOURCE) {
            #[allow(clippy::cast_possible_truncation)]
            core.write_mem(a as u16, (w & !0xFF00) | u32::from(MAX_SOURCE) << 8);
            n += 1;
        }
    }
    n
}

const UNKNOWN: u32 = 0;
const GOOD: u32 = 1;
const BAD: u32 = 2;
const RECHECK: u32 = 1 << 16;

/// Latest analog oscillator samples (`[osc 1, osc 2]`, signed 16-bit full scale) shared
/// between the codec side and the DSP mod-source hook.
#[derive(Debug, Default)]
pub struct AnalogModTap {
    osc: [AtomicI32; 2],
    check: AtomicU32,
    calls: AtomicU32,
    /// Mod-slot evaluations routed from osc 1 or osc 2.
    pub routed: AtomicU32,
}

impl AnalogModTap {
    /// Creates a tap initialised to zero.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Updates the latest `[osc 1, osc 2]` samples (±32767).
    #[inline]
    pub fn set_osc(&self, samples: [i16; 2]) {
        self.osc[0].store(i32::from(samples[0]), Ordering::Relaxed);
        self.osc[1].store(i32::from(samples[1]), Ordering::Relaxed);
    }

    /// Reads the latest sample of osc 1 (`k = 0`) or osc 2 (`k = 1`).
    #[must_use]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn osc(&self, k: usize) -> i16 {
        self.osc[k].load(Ordering::Relaxed) as i16
    }

    fn firmware_ok(&self, core: &Core) -> bool {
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
}

/// Converts a normalised oscillator value in `−1..=1` to signed 16-bit full scale.
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn norm_to_i16(x: f64) -> i16 {
    (x.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

/// 4th-order Butterworth low-pass anti-aliasing filter (4.5 kHz @ 48 kHz) applied to
/// `[osc 1, osc 2]` before feeding the 12 kHz DSP mod matrix (`AnalogModTap`), preventing
/// 6–24 kHz analog oscillator harmonics from folding back into the 0–6 kHz modulation band.
#[derive(Debug, Clone, Default)]
pub struct AnalogModFilter {
    /// Two cascaded transposed direct-form-II biquad sections per channel (`[ch][sec]`).
    z1: [[f64; 2]; 2],
    z2: [[f64; 2]; 2],
}

impl AnalogModFilter {
    // 4th-order Butterworth LPF at fc = 4.5 kHz, fs = 48 kHz (pre-warped bilinear):
    // Section 0: Q = 1 / (2 cos(pi/8)) = 0.5411961001
    // Section 1: Q = 1 / (2 cos(3*pi/8)) = 1.3065629649
    const B0: [f64; 2] = [0.055_683_809_788_948_9, 0.069_490_904_684_625_3];
    const B1: [f64; 2] = [0.111_367_619_577_897_8, 0.138_981_809_369_250_6];
    const B2: [f64; 2] = [0.055_683_809_788_948_9, 0.069_490_904_684_625_3];
    const A1: [f64; 2] = [-1.098_897_269_965_641_4, -1.371_374_655_125_205_3];
    const A2: [f64; 2] = [0.321_632_509_121_437_1, 0.649_338_273_863_706_4];

    /// Creates a zeroed filter.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            z1: [[0.0; 2]; 2],
            z2: [[0.0; 2]; 2],
        }
    }

    /// Filters one 48 kHz `[osc 1, osc 2]` pair in `i16` full scale and returns the
    /// anti-aliased `i16` pair ready for the 12 kHz DSP mod matrix.
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    pub fn step_i16(&mut self, input: [i16; 2]) -> [i16; 2] {
        let mut out = [0i16; 2];
        for ch in 0..2 {
            let mut x = f64::from(input[ch]);
            for sec in 0..2 {
                let y = Self::B0[sec].mul_add(x, self.z1[ch][sec]);
                self.z1[ch][sec] =
                    Self::B1[sec].mul_add(x, (-Self::A1[sec]).mul_add(y, self.z2[ch][sec]));
                self.z2[ch][sec] = Self::B2[sec].mul_add(x, -Self::A2[sec] * y);
                x = y;
            }
            out[ch] = x.clamp(-32767.0, 32767.0).round() as i16;
        }
        out
    }
}

/// Installs the analog mod-source hooks on the DSP core.
///
/// If `tz_tap` is `Some`, the shared `LOAD_CHECK` hook raises both the FM destination
/// limits (68 → 74) and the mod-source limits (24 → 26), since `adsp219x` keeps a single
/// hook per PC, and redirects `OSC → OSC FREQ` mod slots to TZFM while `tz_tap.thru_zero()`
/// is enabled.
#[allow(clippy::too_many_lines)]
pub fn install(core: &mut Core, tap: &Arc<AnalogModTap>, tz_tap: Option<&Arc<tzfm::TzTap>>) {
    let patch_tzfm_limits = tz_tap.is_some();
    let t = Arc::clone(tap);
    core.add_hook(
        tzfm::addr::LOAD_CHECK,
        Box::new(move |c: &mut Core| {
            if t.firmware_ok(c) {
                if patch_tzfm_limits {
                    tzfm::patch_dsp_limits(c);
                }
                patch_dsp_limits(c);
            }
            HookAction::Continue
        }),
    );
    let t = Arc::clone(tap);
    let tz = tz_tap.cloned();
    core.add_hook(
        addr::SOURCE_JUMP,
        Box::new(move |c: &mut Core| {
            let src = c.regs().ar;
            if tz.as_ref().is_some_and(|z| z.thru_zero()) && t.firmware_ok(c) {
                let i5 = u32::from(c.dag().i[5]);
                if let Some(slot_idx) = tzfm::SLOTS
                    .iter()
                    .position(|&(_, amt, _)| i5 == tzfm::addr::PARAMS + amt)
                {
                    #[allow(clippy::cast_possible_truncation)]
                    let dst = (c.mem()[(i5 + 1) as usize] & 0xFFFF) as u16;
                    let math_osc = tz.as_ref().is_some_and(|z| z.math_osc());
                    if !tzfm::osc_freq_redirect_for(src, dst, math_osc).is_empty() {
                        // When `dst == 5` (OSC ALL FREQ) and `math_osc` is OFF, only
                        // Osc 1 & Osc 2 are redirected to TZFM; forward the 12 kHz mod
                        // directly to Osc 3 & Osc 4 so stock digital oscillators are not
                        // silently dropped.
                        if dst == 5 && !math_osc {
                            let my0: i16 = match src {
                                23 => c.read_dm16_fast(0xF7D0).cast_signed(),
                                24 => c.read_dm16_fast(0xF7D2).cast_signed(),
                                25 => {
                                    t.routed.fetch_add(1, Ordering::Relaxed);
                                    t.osc(0)
                                }
                                26 => {
                                    t.routed.fetch_add(1, Ordering::Relaxed);
                                    t.osc(1)
                                }
                                _ => 0,
                            };
                            #[allow(clippy::cast_possible_truncation)]
                            let amt_idx = (c.mem()[i5 as usize] & 0xFFFF) as u16;
                            let mx0 = c
                                .read_dm16_any(0x1B3Cu16.wrapping_add(amt_idx))
                                .cast_signed();
                            let delta = tz.as_ref().map_or(0, |z| z.mod_amt(slot_idx));
                            let mx0_eff = (i32::from(mx0) + delta).clamp(-32767, 32767);
                            let prod = (i64::from(mx0_eff) * i64::from(my0)) << 1;
                            let sat = prod.clamp(-0x8000_0000, 0x7FFF_FFFF);
                            #[allow(clippy::cast_possible_truncation)]
                            let ax0 = (sat >> 16) as i16;
                            if ax0 != 0 {
                                let base = c.read_dm16_fast(0xF812);
                                for off in [3u16, 4u16] {
                                    let a = off.wrapping_add(base);
                                    let cur = c.read_dm16_fast(a).cast_signed();
                                    #[allow(clippy::cast_possible_truncation)]
                                    let next = (i32::from(cur) + i32::from(ax0))
                                        .clamp(-32768, 32767)
                                        as i16;
                                    c.write_dm16_fast(a, next.cast_unsigned());
                                }
                            }
                        }
                        // Redirected to thru-zero FM in TzTap::swap; suppress the 12 kHz
                        // exponential DSP dispatch by feeding 0 into SOURCE_AFTER.
                        c.regs_mut().my0 = 0;
                        c.dag_mut().i[0] = addr::SOURCE_AFTER;
                        return HookAction::Continue;
                    }
                }
            }
            if (src == FIRST_SOURCE || src == FIRST_SOURCE + 1) && t.firmware_ok(c) {
                let k = usize::from(src - FIRST_SOURCE);
                #[allow(clippy::cast_sign_loss)]
                let v = t.osc(k) as u16;
                c.regs_mut().my0 = v;
                c.dag_mut().i[0] = addr::SOURCE_AFTER;
                t.routed.fetch_add(1, Ordering::Relaxed);
            }
            HookAction::Continue
        }),
    );
    // Keep Osc 1 / Osc 2 timers running even when their mixer level is 0 whenever they
    // actively feed FM or a mod-matrix slot (matching how stock firmware keeps Osc 2
    // alive while Sync is on).
    for (k, pc, enable_word) in [
        (0usize, tzfm::addr::TMR0_GSR_WRITE, 0x0100u16),
        (1usize, tzfm::addr::TMR1_GSR_WRITE, 0x0400u16),
    ] {
        let t = Arc::clone(tap);
        let tz = tz_tap.cloned();
        core.add_hook(
            pc,
            Box::new(move |c: &mut Core| {
                if c.regs().ar != enable_word
                    && t.firmware_ok(c)
                    && osc_mod_keep_alive(c, tz.as_deref(), k)
                {
                    c.regs_mut().ar = enable_word;
                }
                HookAction::Continue
            }),
        );
    }
}

/// Returns `true` when analog oscillator `k` (`0` = Osc 1, `1` = Osc 2) is actively used
/// as a modulation source (TZFM or mod-slot source 25/26) and must keep oscillating even
/// if its audio mixer level is 0.
#[must_use]
pub(crate) fn osc_mod_keep_alive(core: &Core, tz: Option<&tzfm::TzTap>, k: usize) -> bool {
    if let Some(z) = tz {
        return z.osc_keep_alive(k);
    }
    let want_src = u32::from(FIRST_SOURCE) + u32::from(k != 0);
    let mem = core.mem();
    tzfm::SLOTS.iter().any(|&(src, _, dst)| {
        let s = mem[(tzfm::addr::PARAMS + src) as usize] & 0xFFFF;
        let d = mem[(tzfm::addr::PARAMS + dst) as usize] & 0xFFFF;
        s == want_src && d != 0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filter_gain_db(freq_hz: f64) -> f64 {
        let mut lpf = AnalogModFilter::new();
        let fs = 48_000.0;
        let len = 4096usize;
        let (mut cos_sum, mut sin_sum) = (0.0, 0.0);
        for i in 0..len {
            #[allow(clippy::cast_precision_loss)]
            let ph = std::f64::consts::TAU * freq_hz * i as f64 / fs;
            let inp = norm_to_i16(0.8 * ph.sin());
            let out = f64::from(lpf.step_i16([inp, -inp])[0]) / (0.8 * 32767.0);
            if i >= len / 2 {
                cos_sum += out * ph.cos();
                sin_sum += out * ph.sin();
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let amp = cos_sum.hypot(sin_sum) / (len as f64 / 4.0);
        20.0 * amp.max(1e-12).log10()
    }

    #[test]
    fn analog_mod_filter_passes_low_band_and_rejects_above_12k_nyquist() {
        let pass_db = filter_gain_db(1_000.0);
        let corner_db = filter_gain_db(4_500.0);
        let nyq_db = filter_gain_db(6_000.0);
        let alias_db = filter_gain_db(12_000.0);
        assert!(
            pass_db.abs() < 0.1,
            "1 kHz passband gain drifted: {pass_db:.2} dB"
        );
        assert!(
            (corner_db + 3.0).abs() < 0.25,
            "4.5 kHz corner should be -3 dB, got {corner_db:.2} dB"
        );
        assert!(
            nyq_db < -10.0,
            "6 kHz Nyquist attenuation weak: {nyq_db:.2} dB"
        );
        assert!(
            alias_db < -40.0,
            "12 kHz alias rejection weak: {alias_db:.2} dB"
        );
    }
}
