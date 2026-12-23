//! Shared by the documentation examples: the demo patches (programmed here from the init
//! program, not taken from any factory bank) and booting the engine on the user's OS files.

#![allow(dead_code)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use bluebox::engine::{self, Engine, Shared, Status};
use bluebox::settings::Settings;
use bluebox::table;

/// A demo: a name, parameter changes over the init program, and a phrase of
/// `(MIDI note, beats held, beats to the next note)` at `bpm`.
pub struct Demo {
    pub name: &'static str,
    pub title: &'static str,
    pub set: &'static [(usize, u8)],
    pub bpm: f64,
    pub phrase: &'static [(u8, f64, f64)],
}

impl Demo {
    /// The program: the init program with this demo's changes.
    pub fn program(&self) -> [u8; 192] {
        let mut p = table::init_program();
        for &(n, v) in self.set {
            p[n] = v;
        }
        p
    }
}

/// Bipolar amounts are stored with 99 as zero.
const fn bi(v: i16) -> u8 {
    (99 + v) as u8
}

pub const DEMOS: [Demo; 4] = [
    Demo {
        name: "analog-bass",
        title: "Analog bass: osc 1 saw over osc 2 pulse an octave down, 4-pole filter envelope",
        set: &[
            (0, 24),
            (2, 0),
            (3, 100),
            (4, 12),
            (5, 52),
            (6, 53),
            (7, 80),
            (16, 40),
            (17, bi(75)),
            (18, 0),
            (19, 38),
            (20, 0),
            (21, 20),
            (22, 60),
            (25, 100),
            (26, 0),
            (27, 55),
            (28, 70),
            (29, 15),
            (31, 95),
            (64, 0),
            (80, 1),
        ],
        bpm: 120.0,
        phrase: &[
            (36, 0.2, 0.25),
            (36, 0.2, 0.25),
            (48, 0.2, 0.25),
            (36, 0.2, 0.25),
            (39, 0.2, 0.25),
            (36, 0.2, 0.25),
            (43, 0.4, 0.5),
            (46, 0.2, 0.25),
            (36, 0.2, 0.25),
            (36, 0.2, 0.25),
            (48, 0.2, 0.25),
            (36, 0.2, 0.25),
            (51, 0.2, 0.25),
            (48, 0.2, 0.25),
            (43, 0.4, 0.5),
            (41, 0.2, 0.25),
            (36, 0.2, 0.25),
            (36, 0.2, 0.25),
            (48, 0.2, 0.25),
            (36, 0.2, 0.25),
            (39, 0.2, 0.25),
            (36, 0.2, 0.25),
            (43, 0.4, 0.5),
            (46, 0.2, 0.25),
            (34, 0.2, 0.25),
            (34, 0.2, 0.25),
            (46, 0.2, 0.25),
            (34, 0.2, 0.25),
            (41, 0.2, 0.25),
            (43, 0.2, 0.25),
            (46, 0.9, 1.0),
        ],
    },
    Demo {
        name: "hybrid-pad",
        title: "Hybrid pad: two detuned analog saws with the digital osc 3/4, LFO on cutoff, delay",
        set: &[
            (0, 24),
            (2, 0),
            (3, 60),
            (4, 24),
            (5, 54),
            (6, 0),
            (7, 60),
            (8, 36),
            (10, 20),
            (11, 70),
            (12, 43),
            (14, 45),
            (15, 45),
            (16, 62),
            (17, bi(25)),
            (18, 40),
            (19, 70),
            (20, 60),
            (21, 70),
            (22, 25),
            (25, 100),
            (26, 70),
            (27, 80),
            (28, 90),
            (29, 80),
            (35, 70),
            (36, 45),
            (37, 45),
            (40, 12),
            (41, 0),
            (42, 10),
            (43, 20),
            (31, 95),
            (69, 10),
        ],
        bpm: 60.0,
        phrase: &[
            (24, 1.8, 2.0),
            (27, 1.8, 2.0),
            (31, 1.8, 2.0),
            (29, 2.8, 3.0),
        ],
    },
    Demo {
        name: "tzfm-sequence",
        title: "Thru-zero FM sequence in A minor, 16ths at 140 BPM (an emulator extension): envelope 3 sweeps TZFM depth on osc 1",
        set: &[
            (0, 36),
            (2, 1),
            (3, 100),
            (7, 0),
            (8, 43),
            (10, 0),
            (11, 0),
            (16, 90),
            (17, bi(20)),
            (19, 60),
            (20, 70),
            (22, 15),
            (25, 100),
            (26, 5),
            (27, 45),
            (28, 30),
            (29, 20),
            (48, bi(0)),
            (50, 0),
            (51, 40),
            (52, 10),
            (53, 20),
            (85, 11),
            (86, bi(99)),
            (87, 69),
            (35, 90),
            (36, 30),
            (37, 30),
            (64, 12),
            (31, 90),
        ],
        bpm: 140.0,
        phrase: &[
            (45, 0.2, 0.25),
            (57, 0.2, 0.25),
            (52, 0.2, 0.25),
            (48, 0.2, 0.25),
            (45, 0.2, 0.25),
            (55, 0.2, 0.25),
            (52, 0.2, 0.25),
            (50, 0.2, 0.25),
            (45, 0.2, 0.25),
            (57, 0.2, 0.25),
            (52, 0.2, 0.25),
            (48, 0.2, 0.25),
            (60, 0.2, 0.25),
            (59, 0.2, 0.25),
            (55, 0.2, 0.25),
            (52, 0.2, 0.25),
            (41, 0.2, 0.25),
            (53, 0.2, 0.25),
            (48, 0.2, 0.25),
            (45, 0.2, 0.25),
            (41, 0.2, 0.25),
            (52, 0.2, 0.25),
            (48, 0.2, 0.25),
            (45, 0.2, 0.25),
            (43, 0.2, 0.25),
            (55, 0.2, 0.25),
            (50, 0.2, 0.25),
            (47, 0.2, 0.25),
            (44, 0.2, 0.25),
            (56, 0.2, 0.25),
            (52, 0.2, 0.25),
            (47, 0.2, 0.25),
            (45, 0.2, 0.25),
            (57, 0.2, 0.25),
            (52, 0.2, 0.25),
            (48, 0.2, 0.25),
            (45, 0.2, 0.25),
            (55, 0.2, 0.25),
            (52, 0.2, 0.25),
            (50, 0.2, 0.25),
            (45, 0.2, 0.25),
            (57, 0.2, 0.25),
            (52, 0.2, 0.25),
            (48, 0.2, 0.25),
            (60, 0.2, 0.25),
            (59, 0.2, 0.25),
            (55, 0.2, 0.25),
            (52, 0.2, 0.25),
            (41, 0.2, 0.25),
            (53, 0.2, 0.25),
            (48, 0.2, 0.25),
            (45, 0.2, 0.25),
            (41, 0.2, 0.25),
            (52, 0.2, 0.25),
            (48, 0.2, 0.25),
            (45, 0.2, 0.25),
            (43, 0.2, 0.25),
            (55, 0.2, 0.25),
            (50, 0.2, 0.25),
            (47, 0.2, 0.25),
            (44, 0.2, 0.25),
            (56, 0.2, 0.25),
            (52, 0.2, 0.25),
            (47, 0.2, 0.25),
        ],
    },
    Demo {
        name: "evil-drone",
        title: "Evil drone: saw and pulse a tritone apart, FM'd digital oscillators, output distortion, feedback and hack",
        set: &[
            (0, 24),
            (1, 47),
            (2, 0),
            (3, 100),
            (4, 30),
            (5, 53),
            (6, 30),
            (7, 90),
            (8, 12),
            (10, 60),
            (11, 70),
            (12, 18),
            (14, 90),
            (15, 60),
            (16, 70),
            (17, bi(0)),
            (22, 70),
            (25, 100),
            (26, 70),
            (27, 0),
            (28, 100),
            (29, 70),
            (31, 85),
            (32, 6),
            (33, 55),
            (34, 1),
            (35, 110),
            (36, 45),
            (37, 70),
            (39, 9),
            (40, 6),
            (41, 0),
            (42, 45),
            (43, 20),
            (44, 2),
            (45, 1),
            (46, 30),
            (47, 16),
            (73, 70),
            (77, 60),
            (60, 25),
            (103, 99),
        ],
        bpm: 60.0,
        phrase: &[(24, 11.0, 11.0)],
    },
];

/// Settings that load the OS files from the private directory (`BLUEBOX_OS_DIR`).
pub fn settings() -> Option<Settings> {
    let dir = bluebox_os::locate::private_dir();
    engine::firmware_in(&dir).then(|| Settings {
        firmware_dir: Some(dir),
        ..Settings::default()
    })
}

/// Starts the engine on `program` and waits until it runs.
pub fn boot(shared: &Arc<Shared>, settings: Settings, program: [u8; 192]) -> Engine {
    let e = Engine::start(shared.clone(), settings, program);
    let t0 = Instant::now();
    while shared.status() != Status::Running {
        assert!(t0.elapsed() < Duration::from_mins(1), "boot timed out");
        assert!(!matches!(
            shared.status(),
            Status::Failed | Status::NoFirmware | Status::WrongOs
        ));
        std::thread::sleep(Duration::from_millis(20));
    }
    e
}
