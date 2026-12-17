//! The AD1836 on the board: MCLK from its own oscillator, the control port on the
//! PIC's shared SPI bus, reset from the DSP reset net, the serial port on DSP SPORT0
//! and the analog inputs and outputs.

use ad1836::Ad1836;

use crate::analog::{AnalogSource, AudioFrame, Comparator, Silence};
use crate::cv::{Segment, Side};
use crate::net::Net;
use crate::time::{ClockDomain, Ticker, Time};
use crate::voices::{VoiceLink, VoiceLinkParams};

mod frames;

pub use frames::FrameMode;

/// MCLK nominal frequency.
pub const MCLK_HZ: u64 = 12_288_000;

/// The codec with its clock, nets and analog connections.
#[allow(clippy::struct_excessive_bools)]
pub struct CodecSide {
    /// The codec model.
    pub codec: Ad1836,
    /// MCLK half periods.
    half: ClockDomain,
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
    /// The analog voice board, when connected (otherwise the voice return comes from
    /// `source`).
    pub voices: Option<Box<VoiceLink>>,
    comparator: Comparator,
    comp_delay: Time,
    /// Comparator output (`COMPOUT`, into DSP TMR2), delay included.
    pub comp_out: Net,
    audio: Vec<AudioFrame>,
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
    /// Fast engine: run whole frames (see [`frames`]) once the codec is running.
    fast: bool,
    /// Run the frame-mode pipeline inline on the caller thread (0 worker threads).
    inline_pipeline: bool,
    /// Bypass DAC1 L/R oversampling interpolation and emit 1 `AudioFrame` per 48 kHz frame.
    dac1_passthrough: bool,
    /// Whether `self.source` is still the default [`Silence`] (never replaced via [`Self::set_source`]).
    source_is_silence: bool,
    /// Frame-level operation, while active.
    frame_mode: Option<FrameMode>,
    /// Frame-level epochs started (each entry into frame mode is a new frame grid).
    pub epochs: u64,
    /// Thru-zero FM state from the DSP hooks: a record goes to the voice board at every
    /// frame start.
    pub tz_tap: Option<std::sync::Arc<crate::tzfm::TzTap>>,
    /// Analog oscillator samples (`[osc 1, osc 2]`) fed back to the DSP mod matrix
    /// (sources 25 and 26).
    pub analog_mod: Option<std::sync::Arc<crate::analog_mod::AnalogModTap>>,
    /// 4.5 kHz Butterworth anti-aliasing filter before the 12 kHz DSP mod matrix.
    pub(crate) analog_mod_filter: crate::analog_mod::AnalogModFilter,
    /// Per-frame accumulator for `[osc 1, osc 2]` in edge-by-edge mode so `analog_mod_filter`
    /// always steps at 48 kHz (once per `l` oversampled samples), matching frame mode.
    pub(crate) osc_a_sum: [f64; 2],
    pub(crate) osc_a_count: usize,
    /// The math oscillators' state ([`crate::mathosc`]), if on.
    pub math_osc: Option<std::sync::Arc<std::sync::Mutex<crate::mathosc::MathOsc>>>,
    /// x-gate VCA onsets ([`crate::xgate`]), if on, and the count passed on so far.
    pub xgate: Option<std::sync::Arc<crate::xgate::XGateTap>>,
    xgate_seen: u32,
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
        let half = ClockDomain::from_hz(MCLK_HZ, ppm).scaled(2, 1);
        let mclk = half.ticker(mclk_start);
        let l = cfg.oversampling.factor() as u64;
        // 256 MCLK = 512 half periods per 48 kHz frame.
        let edges_per_sample = 512 / l;
        let sample_period = ClockDomain::from_hz(MCLK_HZ, ppm).time_of(256 / l);
        let mut codec = Ad1836::new(cfg);
        // The reset net starts low (the DSP reset is asserted at power-on).
        codec.pins.pd_rst = false;
        Self {
            codec,
            half,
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
            voices: None,
            comparator: Comparator::default(),
            comp_delay,
            comp_out: Net::new(false),
            audio: Vec::new(),
            audio_limit: 1 << 20,
            audio_dropped: 0,
            main_energy: [0.0; 2],
            dac_samples: 0,
            first_frame: None,
            frames: 0,
            prev_fs: false,
            scratch: Vec::new(),
            fast: false,
            inline_pipeline: false,
            dac1_passthrough: false,
            source_is_silence: true,
            frame_mode: None,
            epochs: 0,
            tz_tap: None,
            analog_mod: None,
            analog_mod_filter: crate::analog_mod::AnalogModFilter::new(),
            osc_a_sum: [0.0; 2],
            osc_a_count: 0,
            math_osc: None,
            xgate: None,
            xgate_seen: 0,
        }
    }

    /// At a frame start `t`: the x-gate VCA onset to pass to the voices, if the DSP
    /// found one in the last sample. It reaches them with the restarted digital
    /// oscillators: the DSP's words of that sample leave in this frame and come out of
    /// the DAC its interpolation filter's group delay later.
    pub(crate) fn xgate_onset(&mut self, t: Time) -> Option<Time> {
        let n = self.xgate.as_ref()?.onsets();
        if n == self.xgate_seen {
            return None;
        }
        self.xgate_seen = n;
        let cfg = self.codec.config();
        let delay = ad1836::dsp::FilterKind::Dac.group_delay(cfg.oversampling);
        #[allow(clippy::cast_precision_loss)]
        let frame = crate::pipeline::FRAME_EDGES as f64 / self.half.hz();
        Some(t + Time::from_secs(delay * frame))
    }

    /// Selects frame-level operation (the fast engine).
    pub const fn set_fast(&mut self, fast: bool) {
        self.fast = fast;
    }

    /// Runs the frame-mode pipeline inline on the caller thread (0 worker threads) when `true`.
    pub const fn set_inline_pipeline(&mut self, inline: bool) {
        self.inline_pipeline = inline;
    }

    /// Whether the frame-mode pipeline runs inline on the caller thread.
    #[must_use]
    pub const fn inline_pipeline(&self) -> bool {
        self.inline_pipeline
    }

    /// Bypasses DAC1 L/R oversampling interpolation and emits one 48 kHz
    /// [`AudioFrame`] per codec frame (`main` = 48 kHz DAC1 differential volts,
    /// `to_filter = [0.0; 2]`), while DAC2 continues feeding oversampled samples to
    /// the voice board. When the external analog source is the default [`Silence`],
    /// this also disables the unused ADC2 channels (`adc_mask = 0x03`).
    pub fn set_dac1_passthrough(&mut self, on: bool) {
        if self.dac1_passthrough != on {
            self.leave_frames();
            self.dac1_passthrough = on;
        }
        self.codec.set_dac1_passthrough(on);
        self.update_adc_mask();
    }

    /// Whether 48 kHz DAC1 passthrough is enabled.
    #[must_use]
    pub const fn dac1_passthrough(&self) -> bool {
        self.dac1_passthrough
    }

    const fn update_adc_mask(&mut self) {
        let mask = if self.dac1_passthrough && self.source_is_silence {
            0x03
        } else {
            0x0F
        };
        self.codec.set_adc_mask(mask);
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
        self.source_is_silence = false;
        self.update_adc_mask();
        match &mut self.frame_mode {
            Some(fm) => fm.pipeline.set_source(source),
            None => self.source = source,
        }
    }

    /// Connects the analog voice board on the codec's sample grid from the next analog
    /// sample instant on. `cv` gives each channel's hold segment and switch state now.
    pub fn attach_voices(
        &mut self,
        p: VoiceLinkParams,
        cv: impl Fn(Side, u8) -> (Segment, bool),
        hold_cap: f64,
    ) {
        // Frame mode restarts at the next frame start with the voices in its pipeline.
        self.leave_frames();
        let eps = self.edges_per_sample;
        // The k-th sample instant is the (k·eps)-th MCLK half period, which starts at
        // half-period index k·eps − 1 of the ticker.
        let k = self.edges / eps;
        #[allow(clippy::cast_precision_loss)]
        let origin =
            self.mclk.origin().0 as f64 + ((k * eps) as f64 - 1.0) * self.half.period_ticks();
        let start = (k * eps).checked_sub(1).map_or(self.mclk.origin(), |n| {
            self.mclk.origin() + self.half.time_of(n)
        });
        #[allow(clippy::cast_precision_loss)]
        let fs = self.half.hz() / eps as f64;
        self.analog_mod_filter = crate::analog_mod::AnalogModFilter::new();
        self.osc_a_sum = [0.0; 2];
        self.osc_a_count = 0;
        self.voices = Some(Box::new(VoiceLink::new(p, origin, fs, start, cv, hold_cap)));
    }

    /// Sets the maximum number of undrained audio frames kept.
    pub const fn set_audio_limit(&mut self, n: usize) {
        self.audio_limit = n;
    }

    /// Takes the audio frames produced so far into `dst` (replacing its contents)
    /// so callers can reuse their audio buffer without per-drain heap allocation.
    pub fn take_audio_into(&mut self, dst: &mut Vec<AudioFrame>) {
        self.collect_output();
        dst.clear();
        std::mem::swap(&mut self.audio, dst);
    }

    /// Takes the audio frames produced so far.
    pub fn take_audio(&mut self) -> Vec<AudioFrame> {
        let cap = self.audio.capacity().min(8192);
        let mut out = Vec::with_capacity(cap);
        self.take_audio_into(&mut out);
        out
    }

    /// Takes whatever audio frames have already arrived from the workers into `dst`
    /// (replacing its contents) without flushing partial batches or waiting.
    pub fn poll_audio_into(&mut self, dst: &mut Vec<AudioFrame>) {
        self.poll_frame_output();
        dst.clear();
        std::mem::swap(&mut self.audio, dst);
    }

    /// Takes whatever audio frames have already arrived from the workers without
    /// flushing partial batches or waiting.
    pub fn poll_audio(&mut self) -> Vec<AudioFrame> {
        let cap = self.audio.capacity().min(8192);
        let mut out = Vec::with_capacity(cap);
        self.poll_audio_into(&mut out);
        out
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

    /// The time of MCLK edge `index` (0 = the first edge; [`Self::edges`] = the next).
    #[must_use]
    pub fn edge_time(&self, index: u64) -> Time {
        self.mclk.origin() + self.half.time_of(index)
    }

    /// The next control or reset net change still to be applied.
    #[must_use]
    pub fn next_control(&self) -> Option<Time> {
        (self.next_ctl != Time::MAX).then_some(self.next_ctl)
    }

    /// The next control-net change that may change the codec's registers or reset it:
    /// with `CLATCH` high the port ignores `CCLK` and `CDATA` until `CLATCH` falls.
    #[must_use]
    pub fn next_register_change(&self) -> Option<Time> {
        let ctl = if self.codec.control_pins().clatch {
            self.clatch.next_change()
        } else {
            self.next_control()
        };
        [ctl, self.reset_n.next_change()]
            .into_iter()
            .flatten()
            .min()
    }

    /// Whether `COUT` is known to stay three-stated through `t` without advancing the
    /// codec: the port is deselected (`CLATCH` high, which keeps `COUT` off), no
    /// `CLATCH` or reset change is pending up to `t`, and no drive is pending on the
    /// net.
    #[must_use]
    pub fn cout_off_through(&self, t: Time) -> bool {
        self.codec.control_pins().clatch
            && self.cout.last().is_none()
            && self.next_register_change().is_none_or(|tc| tc > t)
    }

    /// The time of the next MCLK edge.
    #[must_use]
    pub const fn next_edge_time(&self) -> Time {
        self.next_edge
    }

    /// The earliest time at which the codec's serial-port outputs may change: the next
    /// control or reset change, or the first MCLK edge not known to leave them as they
    /// are (the edges themselves are processed lazily, see [`Self::advance_to`]).
    #[must_use]
    pub fn next_pin_change(&self) -> Option<Time> {
        let ctl = (self.next_ctl != Time::MAX).then_some(self.next_ctl);
        let edge = self.codec.quiet_steps().map(|n| {
            if n == 0 {
                self.next_edge
            } else {
                self.mclk.origin() + self.half.time_of(self.mclk.cycle() + n)
            }
        });
        match (ctl, edge) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// MCLK edges processed.
    #[must_use]
    pub const fn edges(&self) -> u64 {
        self.edges
    }

    /// Advances through every MCLK edge and control change up to and including `t`.
    #[inline]
    pub fn advance_to(&mut self, t: Time) {
        if self.fast {
            return self.advance_fast(t);
        }
        self.advance_edges(t);
    }

    /// The edge-by-edge path of [`Self::advance_to`].
    fn advance_edges(&mut self, t: Time) {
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
            if let (Some(tap), Some(v)) = (&self.tz_tap, self.voices.as_deref_mut()) {
                v.queue_tz(tap.record());
                v.next_tz_frame();
            }
            if let Some(at) = self.xgate_onset(t)
                && let Some(v) = self.voices.as_deref_mut()
            {
                v.onset(at);
            }
        }
        self.prev_fs = fs;
        if self.edges.is_multiple_of(self.edges_per_sample) {
            self.sample(t);
        }
    }

    fn sample(&mut self, t: Time) {
        let inp = self.source.sample(t);
        // The ADC converts the last L samples at each frame start. While the codec is
        // held in reset or initialising it converts nothing; keeping only one frame's
        // worth then keeps the conversion on the newest samples afterwards.
        let l = self.codec.config().oversampling.factor();
        if let Some(v) = self.voices.as_deref_mut() {
            v.instant(t);
            v.flush();
            let mut ci = inp.codec_in();
            for adc1 in v.take_adc1() {
                ci.adc1 = adc1;
                if self.codec.adc_backlog() < l {
                    self.codec.adc_in(std::iter::once(ci));
                }
            }
            for sample in v.take_osc_a() {
                self.osc_a_sum[0] += sample[0];
                self.osc_a_sum[1] += sample[1];
                self.osc_a_count += 1;
                if self.osc_a_count >= l {
                    #[allow(clippy::cast_precision_loss)]
                    let inv = 1.0 / self.osc_a_count as f64;
                    let s = [
                        crate::analog_mod::norm_to_i16(self.osc_a_sum[0] * inv),
                        crate::analog_mod::norm_to_i16(self.osc_a_sum[1] * inv),
                    ];
                    self.osc_a_sum = [0.0; 2];
                    self.osc_a_count = 0;
                    if let Some(tap) = &self.analog_mod {
                        tap.set_osc(self.analog_mod_filter.step_i16(s));
                    }
                    if let Some(tap) = &self.tz_tap {
                        tap.set_analog_osc(s);
                    }
                }
            }
            for (tc, level) in v.take_comparator() {
                self.comp_out.drive(tc, level);
            }
        } else {
            if self.codec.adc_backlog() < l {
                self.codec.adc_in(std::iter::once(inp.codec_in()));
            }
            if let Some(tc) = self.comparator.eval(t, inp.voice_iv) {
                self.comp_out
                    .drive(tc + self.comp_delay, self.comparator.out);
            }
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.clear();
        scratch.extend(self.codec.dac_out());
        if let Some(v) = self.voices.as_deref_mut() {
            for f in &scratch {
                v.push_dac2([f[2], f[3]]);
            }
        }
        if self.dac1_passthrough {
            if !scratch.is_empty() {
                let m = self.codec.last_dac1_48k();
                self.queue_audio(t, &[[m[0], m[1], 0.0, 0.0, 0.0, 0.0]]);
            }
        } else {
            self.queue_audio(t, &scratch);
        }
        self.scratch = scratch;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adc_converts_the_newest_samples_after_reset() {
        // Regression: the input queue used to fill to four frames while the codec was
        // held in reset, so every later conversion lagged the analog input by three
        // frames.
        let mut c = CodecSide::new(
            ad1836::Config::default(),
            Time::ZERO,
            0.0,
            Time::ZERO,
            Time::ZERO,
        );
        let l = c.codec.config().oversampling.factor();
        c.advance_to(Time::from_ms(2.0));
        assert!(c.codec.adc_backlog() <= l);
        c.reset_n.drive(Time::from_ms(2.0), true);
        c.refresh();
        let mut max_after = 0;
        for k in 1..=400u32 {
            c.advance_to(Time::from_ms(2.0) + Time::from_us(f64::from(k) * 5.0));
            if c.frames > 2 {
                max_after = max_after.max(c.codec.adc_backlog());
            }
        }
        assert!(c.frames > 2, "the codec runs frames");
        assert!(max_after <= l, "backlog {max_after} > one frame ({l})");
    }

    #[test]
    fn take_audio_into_reuses_buffer_and_matches_take_audio() {
        let make = || {
            let mut c = CodecSide::new(
                ad1836::Config::default(),
                Time::ZERO,
                0.0,
                Time::ZERO,
                Time::ZERO,
            );
            c.reset_n.drive(Time::from_ms(1.0), true);
            c.refresh();
            c
        };
        let mut a = make();
        let mut b = make();
        let mut buf = Vec::with_capacity(512);
        for step in 1..=6u32 {
            let t = Time::from_ms(1.0 + f64::from(step) * 0.5);
            a.advance_to(t);
            b.advance_to(t);
            let expected = a.take_audio();
            b.take_audio_into(&mut buf);
            assert_eq!(buf, expected, "step {step}");
        }
        assert!(buf.capacity() >= 512 || !buf.is_empty());
        b.set_inline_pipeline(true);
        assert!(b.inline_pipeline());
    }

    #[test]
    fn dac1_passthrough_produces_one_audio_frame_per_48k_frame() {
        use ad1836::{Reg, Registers};
        let mut regs = Registers::new();
        // Board's PackedAux master mode so `CodecSide` enters frame mode.
        regs.set(Reg::AdcCtrl2, 0x380);
        regs.set(Reg::AdcCtrl3, 0x00A);
        regs.set(Reg::AdcCtrl1, 0x100);

        let run = |inline: bool, passthrough: bool| {
            let mut c = CodecSide::new(
                ad1836::Config::default(),
                Time::ZERO,
                0.0,
                Time::ZERO,
                Time::ZERO,
            );
            c.codec.set_dac_mask(0x0F);
            c.set_fast(true);
            c.set_inline_pipeline(inline);
            c.set_dac1_passthrough(passthrough);
            assert_eq!(c.dac1_passthrough(), passthrough);
            c.reset_n.drive(Time::ZERO, true);
            c.refresh();
            // Advance past init_mclks (4500 MCLKs ≈ 366 us) then configure PackedAux.
            c.advance_to(Time::from_us(500.0));
            c.codec.set_registers(&regs);
            // Step into frame mode and discard any pre-frame-mode audio.
            c.advance_to(Time::from_us(600.0));
            assert!(c.in_frames(), "must enter frame mode");
            let mut buf = Vec::new();
            c.take_audio_into(&mut buf);
            let f0 = c.frames;
            // Drive 40 frames of non-zero DAC1 audio (slots 0..2 = ch 0..2).
            let mut t = Time::from_us(600.0);
            for k in 0..40i32 {
                let sample = i16::try_from((k - 20) * 1000).unwrap().cast_unsigned();
                c.tx_channel(0, sample);
                c.tx_channel(1, 0);
                c.tx_channel(8, sample.wrapping_neg());
                c.tx_channel(9, 0);
                t += Time::from_secs(1.0 / 48_000.0);
                c.advance_to(t);
            }
            c.take_audio_into(&mut buf);
            let df = c.frames - f0;
            (df, buf)
        };

        let l = ad1836::Config::default().oversampling.factor() as u64;
        let (df_full, full) = run(false, false);
        let (df_thr, thr) = run(false, true);
        let (df_inl, inl) = run(true, true);

        assert!(df_full >= 35, "expected ~40 frames, got {df_full}");
        assert_eq!(df_thr, df_full);
        assert_eq!(df_inl, df_full);
        assert_eq!(full.len() as u64, df_full * l, "normal mode emits L frames");
        assert_eq!(
            thr.len() as u64,
            df_thr,
            "passthrough threaded emits 1 AudioFrame per 48 kHz frame"
        );
        assert_eq!(inl, thr, "passthrough inline matches threaded bit-for-bit");
        assert!(
            thr.iter().all(|f| f.to_filter == [0.0, 0.0]),
            "passthrough sets to_filter to [0.0; 2]"
        );
        assert!(
            thr.iter().any(|f| f.main[0].abs() > 0.05),
            "passthrough carries actual DAC1 48 kHz voltage"
        );
    }
}
