//! The analog section of the board: the left and right voices on shared supply rails,
//! and the comparator on their summed I/V outputs.

use crate::comparator::{Comparator, ComparatorParams, LogicEdge};
use crate::precision::Precision;
use crate::rng::Rng;
use crate::signal::VoiceInputs;
use crate::tolerance::{Draw, Tolerances};
use crate::tzfm::TzfmInputs;
use crate::vca::Headroom;
use crate::vca_gate::VcaGate;
use crate::voice::{
    DEFAULT_SAMPLE_RATE, Probes, Supplies, Thermal, Voice, VoiceOutput, VoiceParams, process_pair,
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
    /// Output staging of both voices (see [`Headroom`]): the soft analog limit below the
    /// codec's full scale (default) or the stock staging.
    pub headroom: Headroom,
    /// VCA gate of both voices (see [`crate::vca_gate`]): stock by default.
    pub vca_gate: VcaGate,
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
            headroom: Headroom::Analog,
            vca_gate: VcaGate::Off,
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
                    headroom: p.headroom,
                    vca_gate: p.vca_gate,
                    kernel: crate::voice::AntiAliasKernel::default(),
                },
                supplies,
            )
        };
        let mut dc = Draw::new(Rng::stream(p.seed, "board.comparator"), p.tolerances);
        let mut cp = ComparatorParams::draw(&mut dc);
        cp.v_ref_supply = supplies.v5a;
        #[allow(clippy::large_stack_arrays)]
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

    /// Takes the board apart: the voices `[left, right]`, the comparator and the supply
    /// rails, for running the voices separately (each depends only on its own inputs;
    /// the comparator then takes both I/V outputs in sample order, as [`Self::process`]
    /// does).
    #[must_use]
    pub fn into_parts(self) -> ([Voice; 2], Comparator, Supplies) {
        (self.voices, self.comparator, self.supplies)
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
        self.finish(n, t0, out);
    }

    /// Processes `n` samples of both voices with the thru-zero FM add-ons (configured
    /// per voice with [`Voice::set_tzfm`] through [`Self::voices_mut`]); `tz[k]` drives
    /// voice `k`'s add-on (`None`: none this block). The voices run in lock-step, so
    /// either may take the other's converter output as its modulator
    /// ([`crate::tzfm::Modulator::OtherVoice`]). Without add-on inputs, or at depth 0, the
    /// result is bit-identical to [`Self::process`].
    ///
    /// # Panics
    ///
    /// Panics if an input stream is shorter than `n`.
    pub fn process_tzfm(
        &mut self,
        n: usize,
        inputs: [&VoiceInputs<'_>; 2],
        tz: [Option<&TzfmInputs<'_>>; 2],
        out: &mut BoardOutput,
        probes: Option<&mut [Probes; 2]>,
    ) {
        let t0 = self.voices[0].time();
        process_pair(&mut self.voices, n, inputs, tz, &mut self.scratch, probes);
        self.finish(n, t0, out);
    }

    /// Collects both voices' ADC1 samples and runs the comparator on their I/V outputs.
    fn finish(&mut self, n: usize, t0: f64, out: &mut BoardOutput) {
        let [sl, sr] = &self.scratch;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::{CvInputs, Signal};

    /// The board taken apart, each voice run on its own and the comparator fed both
    /// outputs in sample order, gives exactly what [`AnalogBoard::process`] gives.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn parts_reproduce_the_board() {
        let p = BoardParams {
            sample_rate_hz: 384_000.0,
            ..BoardParams::default()
        };
        let mut board = AnalogBoard::new(p);
        let ([mut vl, mut vr], mut cmp, supplies) = AnalogBoard::new(p).into_parts();
        let (mut sl, mut sr) = (VoiceOutput::default(), VoiceOutput::default());
        let mut out = BoardOutput::default();
        let mut edges = Vec::new();
        let mut k = 0usize;
        for n in [128, 7, 300] {
            // Mid-scale CVs with a slow sweep, a tone on DAC2.
            let cv: [Vec<f64>; 8] = std::array::from_fn(|c| {
                (0..n)
                    .map(|i| 2.5 + 0.5 * ((k + i) as f64 * 1e-3 * (c + 1) as f64).sin())
                    .collect()
            });
            let dac2: Vec<f64> = (0..n)
                .map(|i| 0.8 * ((k + i) as f64 * 0.02).sin())
                .collect();
            let inp = VoiceInputs {
                cv: CvInputs {
                    wave_shape_a: Signal::Samples(&cv[0]),
                    pulse_width_a: Signal::Samples(&cv[1]),
                    wave_select: Signal::Samples(&cv[2]),
                    balance: Signal::Samples(&cv[3]),
                    frequency: Signal::Samples(&cv[4]),
                    filter_mod: Signal::Samples(&cv[5]),
                    resonance: Signal::Samples(&cv[6]),
                    gain: Signal::Samples(&cv[7]),
                    pulse_width_b: Signal::Const(supplies.v5a),
                    ..CvInputs::stock()
                },
                reset: &[],
                range: &[],
                four_pole: &[],
                dac2: Signal::Samples(&dac2),
                onset: &[],
            };
            board.process(n, [&inp, &inp], &mut out, None);
            let t0 = vl.time();
            let h = 1.0 / vl.sample_rate();
            vl.process(n, &inp, &mut sl, None);
            vr.process(n, &inp, &mut sr, None);
            edges.clear();
            for (i, (&a, &b)) in (1u32..).zip(sl.iv_out.iter().zip(&sr.iv_out)) {
                cmp.step(f64::from(i).mul_add(h, t0), a, b, &mut edges);
            }
            let adc1: Vec<[f64; 2]> = sl
                .adc1
                .iter()
                .zip(&sr.adc1)
                .map(|(&l, &r)| [l, r])
                .collect();
            assert_eq!(out.adc1, adc1, "chunk of {n}");
            assert_eq!(out.comparator, edges, "chunk of {n}");
            k += n;
        }
    }
}
