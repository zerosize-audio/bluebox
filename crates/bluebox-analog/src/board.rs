//! The analog section of the board: the left and right voices on shared supply rails,
//! and the comparator on their summed I/V outputs.

use crate::comparator::{Comparator, ComparatorParams, LogicEdge};
use crate::precision::Precision;
use crate::rng::Rng;
use crate::signal::VoiceInputs;
use crate::tolerance::{Draw, Tolerances};
use crate::voice::{
    DEFAULT_SAMPLE_RATE, Probes, Supplies, Thermal, Voice, VoiceOutput, VoiceParams,
};

/// Construction parameters of the analog board.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoardParams {
    /// Seed of the unit (each voice and the comparator derive their own streams).
    pub seed: u64,
    /// Ambient temperature, °C.
    pub temperature_c: f64,
    /// Tolerance scaling.
    pub tolerances: Tolerances,
    /// Internal sample rate, Hz.
    pub sample_rate_hz: f64,
    /// Enable noise.
    pub noise: bool,
    /// Chip self-heating.
    pub thermal: Thermal,
    /// Numerics of both voices (see [`Precision`]).
    pub precision: Precision,
}

impl Default for BoardParams {
    fn default() -> Self {
        Self {
            seed: 0,
            temperature_c: 25.0,
            tolerances: Tolerances::typical(),
            sample_rate_hz: DEFAULT_SAMPLE_RATE,
            noise: true,
            thermal: Thermal::default(),
            precision: Precision::Reference,
        }
    }
}

/// Outputs of a board block.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BoardOutput {
    /// ADC1 differential input voltages, `[left, right]` per sample, V.
    pub adc1: Vec<[f64; 2]>,
    /// Comparator output edges (absolute times, propagation delay included).
    pub comparator: Vec<LogicEdge>,
}

/// Two voices and the comparator.
#[derive(Debug, Clone)]
pub struct AnalogBoard {
    voices: [Voice; 2],
    comparator: Comparator,
    supplies: Supplies,
    scratch: [VoiceOutput; 2],
}

impl AnalogBoard {
    /// Builds a board.
    #[must_use]
    pub fn new(p: BoardParams) -> Self {
        let mut d = Draw::new(Rng::stream(p.seed, "board.supplies"), p.tolerances);
        let supplies = Supplies::draw(&mut d);
        let voice = |tag: &str| {
            let seed = Rng::stream(p.seed, tag).next_u64();
            Voice::with_supplies(
                VoiceParams {
                    seed,
                    temperature_c: p.temperature_c,
                    tolerances: p.tolerances,
                    sample_rate_hz: p.sample_rate_hz,
                    noise: p.noise,
                    thermal: p.thermal,
                    precision: p.precision,
                },
                supplies,
            )
        };
        let mut dc = Draw::new(Rng::stream(p.seed, "board.comparator"), p.tolerances);
        let mut cp = ComparatorParams::draw(&mut dc);
        cp.v_ref_supply = supplies.v5a;
        Self {
            voices: [voice("voice.left"), voice("voice.right")],
            comparator: Comparator::new(
                cp,
                p.sample_rate_hz,
                crate::physics::kelvin(p.temperature_c),
                p.noise.then_some(p.seed),
            ),
            supplies,
            scratch: [VoiceOutput::default(), VoiceOutput::default()],
        }
    }

    /// The voices, `[left, right]`.
    #[must_use]
    pub const fn voices(&self) -> &[Voice; 2] {
        &self.voices
    }

    /// Mutable access to the voices (e.g. to change temperature).
    pub const fn voices_mut(&mut self) -> &mut [Voice; 2] {
        &mut self.voices
    }

    /// Supply rails.
    #[must_use]
    pub const fn supplies(&self) -> &Supplies {
        &self.supplies
    }

    /// Present comparator output level.
    #[must_use]
    pub const fn comparator_output(&self) -> bool {
        self.comparator.output()
    }

    /// Changes the ambient temperature of the whole board, °C.
    pub fn set_ambient_temperature(&mut self, t_c: f64) {
        for v in &mut self.voices {
            v.set_ambient_temperature(t_c);
        }
    }

    /// Processes `n` samples of both voices.
    ///
    /// # Panics
    ///
    /// Panics if an input stream is shorter than `n`.
    pub fn process(
        &mut self,
        n: usize,
        inputs: [&VoiceInputs<'_>; 2],
        out: &mut BoardOutput,
        probes: Option<&mut [Probes; 2]>,
    ) {
        let t0 = self.voices[0].time();
        let [pl, pr] = probes.map_or([None, None], |[a, b]| [Some(a), Some(b)]);
        let [sl, sr] = &mut self.scratch;
        self.voices[0].process(n, inputs[0], sl, pl);
        self.voices[1].process(n, inputs[1], sr, pr);
        out.adc1.clear();
        out.comparator.clear();
        out.adc1
            .extend(sl.adc1.iter().zip(&sr.adc1).map(|(&l, &r)| [l, r]));
        let h = 1.0 / self.voices[0].sample_rate();
        for i in 0..n {
            let t_end = ((i + 1) as f64).mul_add(h, t0);
            self.comparator
                .step(t_end, sl.iv_out[i], sr.iv_out[i], &mut out.comparator);
        }
    }
}
