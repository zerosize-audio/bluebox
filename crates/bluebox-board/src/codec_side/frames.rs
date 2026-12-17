//! Frame-level operation of the codec (fast engine).
//!
//! Once the codec runs packed-AUX frames, every MCLK edge of a frame is known in
//! advance: the frame starts at phase 0, the DSP's SPORT0 channel `c` is driven from
//! phase 32·c and its received word completes at phase 32·c + 31, the frame sync rises
//! at phase 510. [`CodecSide`] then stops stepping edges and runs whole frames at their
//! start (see [`ad1836::Ad1836::skip_frame`]): the control port and the register file
//! stay on the calling thread, the DSP side exchanges whole channel words with the frame
//! ([`CodecSide::tx_channel`], [`CodecSide::rx_channel`]), and the converters, the
//! analog source and the voice board run on worker threads ([`crate::pipeline`]).
//!
//! Frame mode starts at the first frame start after the codec enters packed-AUX
//! operation and ends when the codec is reset or leaves that mode; the workers' state
//! then returns to the calling thread and the codec continues edge by edge.

use ad1836::Registers;

use super::CodecSide;
use crate::analog::{AudioFrame, Silence};
use crate::cv::{CvEvent, Side};
use crate::pipeline::{FrameClock, Pipeline, PipelineOptions, VoiceEvent};
use crate::time::Time;

/// State while the codec runs whole frames.
pub struct FrameMode {
    pub(super) pipeline: Pipeline,
    /// The next frame to start.
    next: u64,
    /// SPORT0 channel words driven in the running frame (`None` = DT three-stated).
    tx: [Option<u16>; 16],
    /// The TDM words the codec sends in the running frame.
    out: [u32; 8],
    /// The register file as last passed to the workers.
    regs: Registers,
}

impl std::fmt::Debug for FrameMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameMode")
            .field("next", &self.next)
            .field("pipeline", &self.pipeline)
            .finish_non_exhaustive()
    }
}

impl CodecSide {
    /// [`Self::advance_to`] for the fast engine: edge by edge until a packed-AUX frame
    /// starts, then whole frames.
    pub(super) fn advance_fast(&mut self, t: Time) {
        loop {
            if let Some(fm) = &self.frame_mode {
                let tf = fm.pipeline.clock().frame_time(fm.next);
                if self.next_ctl <= tf {
                    if self.next_ctl > t {
                        return;
                    }
                    self.apply_control(self.next_ctl);
                    if !self.codec.pins.pd_rst || self.codec.packed_aux_phase().is_none() {
                        self.leave_frames();
                    }
                } else {
                    if tf > t {
                        return;
                    }
                    self.run_frame();
                }
            } else if self.codec.at_frame_start() && self.next_edge < self.next_ctl {
                self.enter_frames();
            } else if self.next_ctl <= self.next_edge {
                if self.next_ctl > t {
                    return;
                }
                self.apply_control(self.next_ctl);
            } else {
                if self.next_edge > t {
                    return;
                }
                if let Some(n) = self.quiet_skip_count(t)
                    && n > 1
                {
                    self.skip_quiet_edges(n);
                    continue;
                }
                self.edge(self.next_edge);
                self.next_edge = self.mclk.advance();
            }
        }
    }

    /// Number of quiet MCLK half-edges (codec in reset or initialising, so no serial
    /// transitions or converter frames occur) that can be skipped in one batch up to `t`.
    fn quiet_skip_count(&self, t: Time) -> Option<u64> {
        let max_quiet = match self.codec.quiet_steps() {
            None => u64::MAX,
            Some(0) => return None,
            Some(n) => n,
        };
        let end_t = t.min(self.next_ctl.saturating_sub(Time(1)));
        if end_t < self.next_edge {
            return None;
        }
        let target_cycle = self
            .half
            .first_cycle_after(end_t.saturating_sub(self.mclk.origin()));
        let count = target_cycle
            .saturating_sub(self.mclk.cycle())
            .min(max_quiet);
        (count > 1).then_some(count)
    }

    /// Fast-forwards `n` quiet MCLK half-edges, batching analog voice flushes into chunks
    /// instead of flushing 1 sample at a time.
    fn skip_quiet_edges(&mut self, n: u64) {
        let old_edges = self.edges;
        let new_edges = old_edges + n;
        self.codec.skip_steps(n);
        self.edges = new_edges;
        self.prev_fs = self.codec.pins.alrclk;
        self.next_edge = self.mclk.advance_by(n);

        let eps = self.edges_per_sample;
        let first_s = old_edges / eps + 1;
        let last_s = new_edges / eps;
        if first_s > last_s {
            return;
        }
        let l = self.codec.config().oversampling.factor();
        let origin = self.mclk.origin();
        let half = self.half;
        if self.voices.is_some() {
            const CHUNK: u64 = 64;
            let mut s = first_s;
            while s <= last_s {
                let chunk_end = (s + CHUNK - 1).min(last_s);
                {
                    let v = self.voices.as_deref_mut().expect("checked");
                    for k in s..=chunk_end {
                        let ts = origin + half.time_of(k * eps - 1);
                        v.instant(ts);
                    }
                    v.flush();
                }
                let need = l.saturating_sub(self.codec.adc_backlog());
                let mut taken = 0usize;
                {
                    let v = self.voices.as_deref_mut().expect("checked");
                    for (idx, adc1) in v.take_adc1().enumerate() {
                        if taken < need {
                            let ts = origin + half.time_of((s + idx as u64) * eps - 1);
                            let mut ci = self.source.sample(ts).codec_in();
                            ci.adc1 = adc1;
                            self.codec.adc_in(std::iter::once(ci));
                            taken += 1;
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
                }
                s = chunk_end + 1;
            }
        } else {
            for k in first_s..=last_s {
                let ts = origin + half.time_of(k * eps - 1);
                let inp = self.source.sample(ts);
                if self.codec.adc_backlog() < l {
                    self.codec.adc_in(std::iter::once(inp.codec_in()));
                }
                if let Some(tc) = self.comparator.eval(ts, inp.voice_iv) {
                    self.comp_out
                        .drive(tc + self.comp_delay, self.comparator.out);
                }
            }
        }
    }

    /// Whether the codec runs whole frames.
    #[must_use]
    pub const fn in_frames(&self) -> bool {
        self.frame_mode.is_some()
    }

    /// In frame mode: the frame grid and the index of the next frame to start (the
    /// running frame is the one before it).
    #[must_use]
    pub fn frame_grid(&self) -> Option<(FrameClock, u64)> {
        self.frame_mode
            .as_ref()
            .map(|fm| (*fm.pipeline.clock(), fm.next))
    }

    /// In frame mode: SPORT0 drives channel `c` (0–15) of the running frame with `w`.
    pub fn tx_channel(&mut self, c: u16, w: u16) {
        if let Some(fm) = &mut self.frame_mode
            && let Some(slot) = fm.tx.get_mut(usize::from(c))
        {
            *slot = Some(w);
        }
    }

    /// In frame mode: the 16 bits the codec sends in SPORT0 channel `c` of the running
    /// frame.
    #[must_use]
    pub fn rx_channel(&self, c: u16) -> u16 {
        let Some(fm) = &self.frame_mode else {
            return 0;
        };
        let w = fm.out[usize::from(c / 2) & 7];
        let bits = if c.is_multiple_of(2) {
            w >> 8
        } else {
            (w & 0xFF) << 8
        };
        u16::try_from(bits & 0xFFFF).unwrap_or_default()
    }

    /// Queues a hold-capacitor segment for the voice board.
    pub fn voice_cv(&mut self, e: CvEvent) {
        self.voice_event(VoiceEvent::Cv(e));
    }

    /// Queues a DSP timer pin change for the voice board.
    pub fn voice_timer(&mut self, timer: u8, t: Time, level: bool) {
        self.voice_event(VoiceEvent::Timer(timer, t, level));
    }

    /// Queues a range-switch drive change for the voice board.
    pub fn voice_range(&mut self, side: Side, t: Time, level: bool) {
        self.voice_event(VoiceEvent::Range(side, t, level));
    }

    /// Queues a pole-switch drive change for the voice board.
    pub fn voice_four_pole(&mut self, t: Time, level: bool) {
        self.voice_event(VoiceEvent::FourPole(t, level));
    }

    fn voice_event(&mut self, event: VoiceEvent) {
        match (&mut self.frame_mode, self.voices.as_deref_mut()) {
            (Some(fm), _) => fm.pipeline.voice_event(event),
            (None, Some(v)) => match event {
                VoiceEvent::Cv(cv) => v.cv_event(cv),
                VoiceEvent::Timer(timer, at, level) => v.timer_edge(timer, at, level),
                VoiceEvent::Range(side, at, level) => v.range_edge(side, at, level),
                VoiceEvent::FourPole(at, level) => v.four_pole_edge(at, level),
                VoiceEvent::Tz(rec) => v.queue_tz(rec),
                VoiceEvent::Onset(at) => v.onset(at),
            },
            (None, None) => {}
        }
    }

    /// Whether the voice board is connected.
    #[must_use]
    pub fn has_voices(&self) -> bool {
        self.voices.is_some()
            || self
                .frame_mode
                .as_ref()
                .is_some_and(|fm| fm.pipeline.has_voices())
    }

    /// The voice board, after every frame started so far (in frame mode, but the last
    /// [`crate::pipeline::VOICE_LAG`]) has gone through it.
    pub fn voices_mut(&mut self) -> Option<crate::voices::VoicesGuard<'_>> {
        match &mut self.frame_mode {
            Some(fm) => fm.pipeline.voices(),
            None => self
                .voices
                .as_deref_mut()
                .map(crate::voices::VoicesGuard::Owned),
        }
    }

    /// Takes the voice board off (frame mode ends first).
    pub fn take_voices(&mut self) -> Option<Box<crate::voices::VoiceLink>> {
        if self.frame_mode.is_some() {
            self.leave_frames();
        }
        self.analog_mod_filter = crate::analog_mod::AnalogModFilter::new();
        self.osc_a_sum = [0.0; 2];
        self.osc_a_count = 0;
        self.voices.take()
    }

    /// In frame mode: drives `COMPOUT` with every comparator edge delivered so far,
    /// waiting for the workers until the edges up to `t` are known (as far as the
    /// frames already started allow). Returns the time up to which `COMPOUT` is
    /// complete (`Time::MAX` outside frame mode, where the codec drives it edge by
    /// edge).
    ///
    /// Also returns whether any edge was driven.
    pub fn sync_comparator(&mut self, t: Time) -> (Time, bool) {
        let Some(fm) = &mut self.frame_mode else {
            return (Time::MAX, false);
        };
        let delay = if fm.pipeline.has_voices() {
            Time::ZERO
        } else {
            self.comp_delay
        };
        let comp_out = &mut self.comp_out;
        let mut driven = false;
        let horizon = fm.pipeline.comparator_until(t, |tc, level| {
            comp_out.drive(tc + delay, level);
            driven = true;
        });
        (horizon + delay, driven)
    }

    fn enter_frames(&mut self) {
        let clock = FrameClock {
            origin: self.mclk.origin(),
            half: self.half,
            e0: self.edges,
        };
        // Output still queued from edge-by-edge operation.
        let pending: Vec<[f64; 6]> = self.codec.dac_out().collect();
        if self.dac1_passthrough {
            if !pending.is_empty() {
                let m = self.codec.last_dac1_48k();
                self.queue_audio(self.next_edge, &[[m[0], m[1], 0.0, 0.0, 0.0, 0.0]]);
            }
        } else {
            self.queue_audio(self.next_edge, &pending);
        }
        let source = std::mem::replace(&mut self.source, Box::new(Silence));
        let voices = self.voices.take();
        self.osc_a_sum = [0.0; 2];
        self.osc_a_count = 0;
        let pipeline = Pipeline::start_with(
            clock,
            &self.codec,
            source,
            self.comparator,
            voices,
            PipelineOptions {
                inline: self.inline_pipeline,
                dac1_passthrough: self.dac1_passthrough,
            },
        );
        let prev = self.codec.tdm_words();
        // The running frame (before frame 0) was received edge by edge.
        let mut tx = [None; 16];
        for (s, w) in prev.iter().enumerate() {
            tx[2 * s] = u16::try_from((w >> 8) & 0xFFFF).ok();
            tx[2 * s + 1] = u16::try_from((w & 0xFF) << 8).ok();
        }
        self.epochs += 1;
        self.frame_mode = Some(FrameMode {
            pipeline,
            next: 0,
            tx,
            out: [0; 8],
            regs: *self.codec.registers(),
        });
    }

    fn run_frame(&mut self) {
        let Some(fm) = &mut self.frame_mode else {
            return;
        };
        let h = fm.next;
        let (adc, peaks) = fm.pipeline.adc_words(h);
        let analog_osc = fm.pipeline.analog_osc();
        if let Some(tap) = &self.analog_mod {
            tap.set_osc(self.analog_mod_filter.step_i16(analog_osc));
        }
        if let Some(tap) = &self.tz_tap {
            tap.set_analog_osc(analog_osc);
        }
        self.codec.merge_peaks(peaks);
        let prev: [u32; 8] = std::array::from_fn(|s| {
            let hi = fm.tx[2 * s].unwrap_or(0);
            let lo = fm.tx[2 * s + 1].unwrap_or(0);
            self.codec.tdm_in_word(u32::from(hi) << 16 | u32::from(lo))
        });
        let dac = self.codec.skip_frame(prev, adc);
        fm.out = self.codec.tdm_out_words(adc);
        fm.tx = [None; 16];
        let regs = *self.codec.registers();
        let changed = (regs != fm.regs).then_some(regs);
        fm.regs = regs;
        if let Some(tap) = &self.tz_tap {
            fm.pipeline.voice_event(VoiceEvent::Tz(tap.record()));
        }
        fm.pipeline.frame(h, dac, changed);
        if let Some(at) = self.xgate_onset(self.next_edge)
            && let Some(fm) = &mut self.frame_mode
        {
            fm.pipeline.voice_event(VoiceEvent::Onset(at));
        }
        let Some(fm) = &mut self.frame_mode else {
            return;
        };
        fm.next += 1;
        // The frame's 512 edges, its frame sync.
        let t = self.next_edge;
        self.edges += crate::pipeline::FRAME_EDGES;
        self.next_edge = self.mclk.advance_by(crate::pipeline::FRAME_EDGES);
        self.frames += 1;
        self.first_frame.get_or_insert(t);
        self.prev_fs = true;
        if h % crate::pipeline::BLOCK == 0 {
            self.poll_frame_output();
        }
    }

    pub(super) fn poll_frame_output(&mut self) {
        let Some(mut fm) = self.frame_mode.take() else {
            return;
        };
        let clock = *fm.pipeline.clock();
        fm.pipeline.drain_poll_output(|h, samples| {
            self.push_frame_samples(&clock, h, samples);
        });
        self.frame_mode = Some(fm);
    }

    /// Ends frame mode: the workers finish every frame started and hand their state
    /// back.
    pub(super) fn leave_frames(&mut self) {
        let Some(fm) = self.frame_mode.take() else {
            return;
        };
        let clock = *fm.pipeline.clock();
        let done = fm.pipeline.finish_with(|h, samples| {
            self.push_frame_samples(&clock, h, samples);
        });
        self.codec.adopt_converters(&done.dac, &done.adc);
        self.source = done.source;
        self.comparator = done.comparator;
        self.voices = done.voices;
    }

    /// In frame mode: waits for the output of every frame started so far.
    pub(super) fn collect_output(&mut self) {
        let Some(mut fm) = self.frame_mode.take() else {
            return;
        };
        let clock = *fm.pipeline.clock();
        fm.pipeline.drain_take_output(|h, samples| {
            self.push_frame_samples(&clock, h, samples);
        });
        self.frame_mode = Some(fm);
    }

    /// Queues DAC output samples of one frame `(h, samples)` as audio frames, stamped as
    /// the edge-by-edge path stamps them (at the first sample instant after the frame
    /// start, earlier samples one sample period apart).
    fn push_frame_samples(&mut self, clock: &FrameClock, h: u64, samples: &[[f64; 6]]) {
        let i = clock.frame_edge(h);
        let first = (i + 1).next_multiple_of(self.edges_per_sample) - 1;
        let t = clock.edge_time(first);
        self.queue_audio(t, samples);
    }

    /// Appends output samples ending at `t` to the audio queue.
    pub(super) fn queue_audio(&mut self, t: Time, samples: &[[f64; 6]]) {
        let len = samples.len();
        if len == 0 {
            return;
        }
        let n = len as u64;
        self.dac_samples += n;
        let limit = self.audio_limit;
        if limit == 0 {
            for &f in samples {
                self.main_energy[0] += f[0] * f[0];
                self.main_energy[1] += f[1] * f[1];
            }
            self.audio_dropped += n;
            return;
        }
        let total = self.audio.len() + len;
        if total > limit {
            let excess = total - limit;
            let drop_existing = excess.min(self.audio.len());
            if drop_existing > 0 {
                self.audio.drain(..drop_existing);
            }
            let skip_new = excess - drop_existing;
            self.audio_dropped += excess as u64;
            for &f in &samples[..skip_new] {
                self.main_energy[0] += f[0] * f[0];
                self.main_energy[1] += f[1] * f[1];
            }
            self.audio.reserve(len - skip_new);
            for (i, &f) in ((skip_new as u64)..).zip(&samples[skip_new..]) {
                let ts = Time(t.0.saturating_sub((n - 1 - i) * self.sample_period.0));
                self.main_energy[0] += f[0] * f[0];
                self.main_energy[1] += f[1] * f[1];
                self.audio.push(AudioFrame {
                    t: ts,
                    main: [f[0], f[1]],
                    to_filter: [f[2], f[3]],
                });
            }
            return;
        }
        self.audio.reserve(len);
        let sp = self.sample_period.0;
        let mut ts = t.0.saturating_sub((n - 1) * sp);
        for &f in samples {
            self.main_energy[0] += f[0] * f[0];
            self.main_energy[1] += f[1] * f[1];
            self.audio.push(AudioFrame {
                t: Time(ts),
                main: [f[0], f[1]],
                to_filter: [f[2], f[3]],
            });
            ts = ts.saturating_add(sp);
        }
    }
}
