//! The AD1836 on the board: MCLK from its own oscillator, the control port on the
//! PIC's shared SPI bus, reset from the DSP reset net, the serial port on DSP SPORT0
//! and the analog inputs and outputs.

use std::collections::VecDeque;

use ad1836::Ad1836;

use crate::analog::{AnalogSource, AudioFrame, Comparator, Silence};
use crate::net::Net;
use crate::time::{ClockDomain, Ticker, Time};

/// MCLK nominal frequency.
pub const MCLK_HZ: u64 = 12_288_000;

/// The codec with its clock, nets and analog connections.
pub struct CodecSide {
    /// The codec model.
    pub codec: Ad1836,
    mclk: Ticker,
    next_edge: Time,
    edges: u64,
    edges_per_sample: u64,
    sample_period: Time,
    /// `CLATCH` (the PIC's RA1 inverted).
    pub clatch: Net,
    /// `CCLK` (the PIC's SCK inverted).
    pub cclk: Net,
    /// `CDATA` (the PIC's SDO inverted).
    pub cdata: Net,
    /// `PD/RST` (the DSP reset net).
    pub reset_n: Net,
    next_ctl: Time,
    /// DSP DT0 level (set by the DSP side before advancing).
    pub dt: bool,
    /// `COUT` as driven (`None` = three-state), delay included.
    pub cout: Net<Option<bool>>,
    cout_delay: Time,
    source: Box<dyn AnalogSource + Send>,
    comparator: Comparator,
    comp_delay: Time,
    /// Comparator output (`COMPOUT`, into DSP TMR2), delay included.
    pub comp_out: Net,
    audio: VecDeque<AudioFrame>,
    audio_limit: usize,
    /// Audio frames dropped because nobody drained them.
    pub audio_dropped: u64,
    /// Sum of squares of every DAC1 sample `[L, R]` (V²).
    pub main_energy: [f64; 2],
    /// Number of DAC samples produced.
    pub dac_samples: u64,
    /// First rising frame sync on ALRCLK.
    pub first_frame: Option<Time>,
    /// Frame syncs seen.
    pub frames: u64,
    prev_fs: bool,
    scratch: Vec<[f64; 6]>,
}

impl std::fmt::Debug for CodecSide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodecSide")
            .field("edges", &self.edges)
            .field("frames", &self.frames)
            .field("first_frame", &self.first_frame)
            .finish_non_exhaustive()
    }
}

impl CodecSide {
    /// A codec whose MCLK starts at `mclk_start`, drifting `ppm`.
    #[must_use]
    pub fn new(
        cfg: ad1836::Config,
        mclk_start: Time,
        ppm: f64,
        cout_delay: Time,
        comp_delay: Time,
    ) -> Self {
        // One tick per MCLK half period.
        let mclk = ClockDomain::from_hz(MCLK_HZ, ppm)
            .scaled(2, 1)
            .ticker(mclk_start);
        let l = cfg.oversampling.factor() as u64;
        // 256 MCLK = 512 half periods per 48 kHz frame.
        let edges_per_sample = 512 / l;
        let sample_period = ClockDomain::from_hz(MCLK_HZ, ppm).time_of(256 / l);
        let mut codec = Ad1836::new(cfg);
        // The reset net starts low (the DSP reset is asserted at power-on).
        codec.pins.pd_rst = false;
        Self {
            codec,
            next_edge: mclk.now(),
            mclk,
            edges: 0,
            edges_per_sample,
            sample_period,
            clatch: Net::new(true),
            cclk: Net::new(true),
            cdata: Net::new(true),
            reset_n: Net::new(false),
            next_ctl: Time::MAX,
            dt: false,
            cout: Net::new(None),
            cout_delay,
            source: Box::new(Silence),
            comparator: Comparator::default(),
            comp_delay,
            comp_out: Net::new(false),
            audio: VecDeque::new(),
            audio_limit: 1 << 20,
            audio_dropped: 0,
            main_energy: [0.0; 2],
            dac_samples: 0,
            first_frame: None,
            frames: 0,
            prev_fs: false,
            scratch: Vec::new(),
        }
    }

    /// A stand-in used while the board is moved between chip instances.
    #[must_use]
    pub fn placeholder() -> Self {
        Self::new(
            ad1836::Config::default(),
            Time::ZERO,
            0.0,
            Time::ZERO,
            Time::ZERO,
        )
    }

    /// Replaces the analog source.
    pub fn set_source(&mut self, source: Box<dyn AnalogSource + Send>) {
        self.source = source;
    }

    /// Sets the maximum number of undrained audio frames kept.
    pub const fn set_audio_limit(&mut self, n: usize) {
        self.audio_limit = n;
    }

    /// Takes the audio frames produced so far.
    pub fn take_audio(&mut self) -> Vec<AudioFrame> {
        self.audio.drain(..).collect()
    }

    /// Must be called after driving any control or reset net.
    pub fn refresh(&mut self) {
        self.next_ctl = [
            self.clatch.next_change(),
            self.cclk.next_change(),
            self.cdata.next_change(),
            self.reset_n.next_change(),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(Time::MAX);
    }

    /// MCLK edges processed.
    #[must_use]
    pub const fn edges(&self) -> u64 {
        self.edges
    }

    /// Advances through every MCLK edge and control change up to and including `t`.
    #[inline]
    pub fn advance_to(&mut self, t: Time) {
        loop {
            if self.next_ctl <= self.next_edge {
                if self.next_ctl > t {
                    return;
                }
                self.apply_control(self.next_ctl);
            } else {
                if self.next_edge > t {
                    return;
                }
                self.edge(self.next_edge);
                self.next_edge = self.mclk.advance();
            }
        }
    }

    fn apply_control(&mut self, t: Time) {
        self.codec.pins.pd_rst = self.reset_n.at(t);
        let old = self.codec.control_pins();
        let (clatch, cclk, cdata) = (self.clatch.at(t), self.cclk.at(t), self.cdata.at(t));
        // ASSUMPTION: when clock and data change at the same instant the clock edge sees
        // the old data (the PIC's SDO changes after its SCK edge; both paths go through
        // the same inverter package).
        if cclk != old.cclk && cdata != old.cdata {
            self.codec.set_control(clatch, cclk, old.cdata);
        }
        let cout = self.codec.set_control(clatch, cclk, cdata);
        self.cout.drive(t + self.cout_delay, cout);
        self.refresh();
    }

    fn edge(&mut self, t: Time) {
        self.codec.pins.dsdata[0] = self.dt;
        self.codec.step();
        self.edges += 1;
        let fs = self.codec.pins.alrclk;
        if fs && !self.prev_fs {
            self.frames += 1;
            self.first_frame.get_or_insert(t);
        }
        self.prev_fs = fs;
        if self.edges.is_multiple_of(self.edges_per_sample) {
            self.sample(t);
        }
    }

    fn sample(&mut self, t: Time) {
        let inp = self.source.sample(t);
        let l = self.codec.config().oversampling.factor();
        if self.codec.adc_backlog() < 4 * l {
            self.codec.adc_in(std::iter::once(inp.codec_in()));
        }
        if let Some(tc) = self.comparator.eval(t, inp.voice_iv) {
            self.comp_out
                .drive(tc + self.comp_delay, self.comparator.out);
        }
        self.scratch.clear();
        self.scratch.extend(self.codec.dac_out());
        let n = self.scratch.len() as u64;
        for (i, &f) in (0u64..).zip(&self.scratch) {
            let ts = Time(t.0.saturating_sub((n - 1 - i) * self.sample_period.0));
            self.main_energy[0] += f[0] * f[0];
            self.main_energy[1] += f[1] * f[1];
            self.dac_samples += 1;
            if self.audio.len() >= self.audio_limit {
                self.audio.pop_front();
                self.audio_dropped += 1;
            }
            self.audio.push_back(AudioFrame {
                t: ts,
                main: [f[0], f[1]],
                to_filter: [f[2], f[3]],
            });
        }
    }
}
