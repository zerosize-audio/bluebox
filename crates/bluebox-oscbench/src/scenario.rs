//! The benchmark's signals.
//!
//! Every scenario is an ideal waveform `W(φ)` of a phase `φ` (cycles) with
//!
//! ```text
//! dφ/dt = f₀ · (1 + I · sin(2π f_m t))        (linear FM; I = 4 at full depth: −3 f₀ … +5 f₀)
//! ```
//!
//! running backwards where the rate is negative (thru-zero), optionally hard-synced by a
//! master at `f_M` (the phase restarts from the period boundary on the side it moves
//! from: 0 for a positive rate, 1 for a negative one), with
//!
//! * saw `W = 2φ − 1`,
//! * pulse `W = +1` for `φ < w(t)`, else `−1`, width `w` constant or
//!   `w(t) = 0.5 + 0.4·sin(2π f_p t)` (10–90 %),
//! * triangle `W = −1 + 4φ` for `φ < ½`, `3 − 4φ` above,
//!
//! `φ` taken mod 1. The full-depth index `I = 4` is the Bluebox TZFM add-on's depth law
//! (`f = f₀(1 + 4·depth·m)`, `bluebox_analog::tzfm`), so Bluebox runs the same rates.
//! Wanted components lie on a lattice of spacing [`Scenario::spacing`]; frequencies are
//! picked by [`crate::spectrum::pick_f0`] for the rates every method runs at.

use std::f64::consts::TAU;

use crate::FS48;
use crate::spectrum::pick_f0;

/// Waveform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave {
    /// Rising sawtooth.
    Saw,
    /// Pulse.
    Pulse,
    /// Triangle.
    Tri,
}

/// Pulse width (fraction of the period).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Width {
    /// Constant.
    Const(f64),
    /// `0.5 + 0.4·sin(2π f_p t)`, `f_p` Hz.
    Sine(f64),
}

/// Linear (thru-zero) FM by a sine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fm {
    /// Modulator frequency, Hz.
    pub fm: f64,
    /// Index `I`: `f = f₀(1 + I·sin(2π f_m t))`.
    pub index: f64,
}

/// Scenario family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Group {
    /// Fixed pitch.
    Static,
    /// Linear thru-zero FM at full depth.
    Tzfm,
    /// Hard sync.
    Sync,
    /// Fast pulse-width modulation.
    Pwm,
    /// Thru-zero FM, hard sync and PWM at once.
    Combined,
}

impl Group {
    /// Short name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Tzfm => "TZFM",
            Self::Sync => "sync",
            Self::Pwm => "PWM",
            Self::Combined => "combined",
        }
    }
}

/// Phase of the slave at `t = 0`.
pub const SLAVE_PHASE0: f64 = 0.5;
/// Phase of the sync master at `t = 0` (first master wrap at `0.37/f_M`).
pub const MASTER_PHASE0: f64 = 0.63;

/// One benchmark signal.
#[derive(Debug, Clone, PartialEq)]
pub struct Scenario {
    /// Identifier (unique, CSV-safe).
    pub id: String,
    /// Family.
    pub group: Group,
    /// Waveform.
    pub wave: Wave,
    /// Base frequency `f₀`, Hz (the slave's, under sync).
    pub f0: f64,
    /// Lattice spacing, Hz.
    pub spacing: f64,
    /// Pulse width (pulse only).
    pub width: Width,
    /// Linear FM.
    pub fm: Option<Fm>,
    /// Hard-sync master frequency, Hz.
    pub master: Option<f64>,
}

impl Scenario {
    /// Instantaneous frequency at `t`, Hz.
    #[must_use]
    pub fn rate_at(&self, t: f64) -> f64 {
        self.fm.map_or(self.f0, |m| {
            self.f0 * m.index.mul_add((TAU * m.fm * t).sin(), 1.0)
        })
    }

    /// Pulse width at `t`.
    #[must_use]
    pub fn width_at(&self, t: f64) -> f64 {
        match self.width {
            Width::Const(w) => w,
            Width::Sine(fp) => 0.4f64.mul_add((TAU * fp * t).sin(), 0.5),
        }
    }

    /// Whether any parameter is modulated (FM, sync or PWM).
    #[must_use]
    pub fn modulated(&self) -> bool {
        self.group != Group::Static
    }
}

/// Every rate a method runs at (for [`pick_f0`]): 48 kHz × 1, 2, 4, 8.
pub const RATES: [f64; 4] = [FS48, 2.0 * FS48, 4.0 * FS48, 8.0 * FS48];

fn wave_name(w: Wave, width: Width) -> String {
    match (w, width) {
        (Wave::Saw, _) => "saw".into(),
        (Wave::Tri, _) => "tri".into(),
        (Wave::Pulse, Width::Const(d)) => format!("pulse{:.0}", d * 100.0),
        (Wave::Pulse, Width::Sine(_)) => "pulse-pwm".into(),
    }
}

/// The benchmark suite.
#[must_use]
pub fn suite() -> Vec<Scenario> {
    let mut v = statics();
    v.extend(tzfm());
    v.extend(sync());
    v.extend(pwm());
    v.extend(combined());
    v
}

/// Static pitch, 1–15 kHz.
fn statics() -> Vec<Scenario> {
    let mut v = Vec::new();
    for (wave, width) in [
        (Wave::Saw, Width::Const(0.5)),
        (Wave::Pulse, Width::Const(0.1)),
        (Wave::Tri, Width::Const(0.5)),
    ] {
        for target in [1000.0, 2000.0, 5000.0, 10_000.0, 15_000.0] {
            let f0 = pick_f0(target, 1.0, &RATES);
            v.push(Scenario {
                id: format!("static-{}-{:.0}", wave_name(wave, width), target),
                group: Group::Static,
                wave,
                f0,
                spacing: f0,
                width,
                fm: None,
                master: None,
            });
        }
    }
    v
}

/// Linear TZFM at full depth (I = 4), non-integer ratios.
fn tzfm() -> Vec<Scenario> {
    let mut v = Vec::new();
    for (rname, ratio, q) in [("1.41", 1.41, 100.0), ("1_3.7", 1.0 / 3.7, 37.0)] {
        for (wave, width) in [
            (Wave::Saw, Width::Const(0.5)),
            (Wave::Pulse, Width::Const(0.5)),
        ] {
            for target in [500.0, 2000.0, 5000.0, 10_000.0] {
                let f0 = pick_f0(target, q, &RATES);
                v.push(Scenario {
                    id: format!("tzfm-{}-fc{target:.0}-fm{rname}", wave_name(wave, width)),
                    group: Group::Tzfm,
                    wave,
                    f0,
                    spacing: f0 / q,
                    width,
                    fm: Some(Fm {
                        fm: ratio * f0,
                        index: 4.0,
                    }),
                    master: None,
                });
            }
        }
    }
    v
}

/// Hard sync, slave at 3.3 or 7.7 times the master.
fn sync() -> Vec<Scenario> {
    [
        (Wave::Saw, 500.0, 3.3),
        (Wave::Saw, 500.0, 7.7),
        (Wave::Saw, 2000.0, 3.3),
        (Wave::Saw, 2000.0, 7.7),
        (Wave::Tri, 500.0, 3.3),
        (Wave::Tri, 2000.0, 3.3),
    ]
    .into_iter()
    .map(|(wave, target, ratio)| {
        let fm = pick_f0(target, 1.0, &RATES);
        Scenario {
            id: format!(
                "sync-{}-m{target:.0}-x{ratio}",
                wave_name(wave, Width::Const(0.5))
            ),
            group: Group::Sync,
            wave,
            f0: ratio * fm,
            spacing: fm,
            width: Width::Const(0.5),
            fm: None,
            master: Some(fm),
        }
    })
    .collect()
}

/// Fast PWM: 10–90 % at f₀/3.7.
fn pwm() -> Vec<Scenario> {
    [2000.0, 5000.0, 10_000.0]
        .into_iter()
        .map(|target| {
            let f0 = pick_f0(target, 37.0, &RATES);
            Scenario {
                id: format!("pwm-f{target:.0}-fp_f0_3.7"),
                group: Group::Pwm,
                wave: Wave::Pulse,
                f0,
                spacing: f0 / 37.0,
                width: Width::Sine(f0 / 3.7),
                fm: None,
                master: None,
            }
        })
        .collect()
}

/// Combined: master F, slave 3.3 F, TZFM at 1.41 F and full depth, PWM at 0.37 F.
fn combined() -> Vec<Scenario> {
    [1000.0, 2000.0]
        .into_iter()
        .map(|target| {
            let f = pick_f0(target, 100.0, &RATES);
            Scenario {
                id: format!("combined-F{target:.0}"),
                group: Group::Combined,
                wave: Wave::Pulse,
                f0: 3.3 * f,
                spacing: f / 100.0,
                width: Width::Sine(0.37 * f),
                fm: Some(Fm {
                    fm: 1.41 * f,
                    index: 4.0,
                }),
                master: Some(f),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suite_ids_are_unique_and_lattices_hold() {
        let s = suite();
        let mut ids: Vec<&str> = s.iter().map(|s| s.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), s.len());
        for sc in &s {
            // Every frequency of the scenario is a multiple of the spacing (under hard sync
            // the slave's own frequency need not be: the output repeats with the master).
            let mut fs = if sc.master.is_some() {
                vec![]
            } else {
                vec![sc.f0]
            };
            if let Some(m) = sc.fm {
                fs.push(m.fm);
            }
            if let Some(m) = sc.master {
                fs.push(m);
            }
            if let Width::Sine(fp) = sc.width {
                fs.push(fp);
            }
            for f in fs {
                let r = f / sc.spacing;
                assert!(
                    (r - r.round()).abs() < 1e-9,
                    "{} {f} / {}",
                    sc.id,
                    sc.spacing
                );
            }
        }
    }
}
