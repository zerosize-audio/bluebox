//! The fast engine's converter pipeline ([`bluebox_board::pipeline`]) against the same
//! codec run sequentially on the calling thread: the worker threads must not change a
//! single sample, an ADC word or a comparator edge.

use ad1836::{Ad1836, Config};
use bluebox_board::analog::{AnalogInputs, AnalogSource, Comparator, VBIAS};
use bluebox_board::pipeline::{
    ADC_LEAD, BLOCK, FRAME_EDGES, FrameClock, INSTANT_EDGES, PER_FRAME, Pipeline, VOICE_DELAY,
    VOICE_LAG, VOICE_LEAD,
};
use bluebox_board::time::{ClockDomain, Time};

/// The codec's MCLK half periods (12.288 MHz × 2).
fn half() -> ClockDomain {
    ClockDomain::from_hz(12_288_000, 0.0).scaled(2, 1)
}

fn clock() -> FrameClock {
    FrameClock {
        origin: Time::from_us(3.0),
        half: half(),
        e0: 37,
    }
}

/// A 3 kHz tone on both voice returns (the comparator switches) and two tones on the
/// external inputs, offset by `dc` volts.
#[derive(Debug, Clone, Copy)]
struct Tones {
    dc: f64,
}

impl AnalogSource for Tones {
    fn sample(&mut self, t: Time) -> AnalogInputs {
        let s = t.as_secs();
        let w = |f: f64| (std::f64::consts::TAU * f * s).sin();
        AnalogInputs {
            voice_iv: [0.6f64.mul_add(w(3000.0), VBIAS + self.dc); 2],
            ext_in: [0.5 * w(1000.0) + self.dc, 0.25 * w(5000.0)],
        }
    }
}

/// DAC words of frame `h` (24-bit, a few different ramps).
fn words(h: u64) -> [i32; 6] {
    let h = i32::try_from(h).expect("small");
    std::array::from_fn(|c| {
        let c = i32::try_from(c).expect("small");
        ((h * 9_731 * (c + 1)) % 0x7F_FFFF) - 0x40_0000
    })
}

struct Reference {
    dac: Vec<Vec<[f64; 6]>>,
    adc: Vec<([i32; 4], [f64; 4])>,
    edges: Vec<(Time, bool)>,
}

/// The pipeline's work done in order on one thread. `switch` replaces the source from
/// a frame on.
fn reference(
    clock: &FrameClock,
    codec: &Ad1836,
    n: u64,
    mut source: Box<dyn AnalogSource>,
    switch: Option<(u64, Box<dyn AnalogSource>)>,
) -> Reference {
    let mut dac = codec.clone();
    let out = (0..n)
        .map(|h| {
            dac.dac_frame(words(h));
            dac.dac_out().collect()
        })
        .collect();
    let mut adc = codec.clone();
    adc.take_peaks();
    let mut cmp = Comparator::default();
    let mut edges = Vec::new();
    let mut switch = switch;
    let l = adc.config().oversampling.factor();
    let mut words = Vec::new();
    for h in 0..n {
        if switch.as_ref().is_some_and(|(f, _)| *f <= h)
            && let Some((_, s)) = switch.take()
        {
            source = s;
        }
        if h > 0 {
            for t in clock.instants_for(h, l) {
                let inp = source.sample(t);
                if let Some(tc) = cmp.eval(t, inp.voice_iv) {
                    edges.push((tc, cmp.out));
                }
                if adc.adc_backlog() < l {
                    adc.adc_in(std::iter::once(inp.codec_in()));
                }
            }
        }
        let w = adc.adc_frame();
        words.push((w, adc.take_peaks()));
    }
    Reference {
        dac: out,
        adc: words,
        edges,
    }
}

#[test]
fn pipeline_constants() {
    assert_eq!(BLOCK, 16);
    assert_eq!(ADC_LEAD, 32);
    assert_eq!(VOICE_DELAY, 48);
    assert_eq!(VOICE_LAG, 2);
    assert_eq!(VOICE_LEAD, 13);
    assert_eq!(FRAME_EDGES, 512);
    assert_eq!(INSTANT_EDGES, 64);
    assert_eq!(PER_FRAME, 8);
}

#[test]
fn frame_clock_grid_and_sample_instants() {
    let c = clock();
    assert_eq!(c.edge_time(0), Time::from_us(3.0));
    assert_eq!(c.frame_edge(0), 37);
    assert_eq!(c.frame_edge(3), 37 + 3 * 512);
    assert_eq!(c.frame_time(2), c.edge_time(37 + 1024));
    // 48 kHz frames: one frame is 1/48 000 s (to a tick).
    let d = (c.frame_time(48) - c.frame_time(0)).as_secs();
    assert!((d - 0.001).abs() < 1e-9, "{d}");
    for h in [1u64, 2, 17] {
        let ts: Vec<Time> = c.instants(h).collect();
        assert_eq!(ts.len(), PER_FRAME);
        let lo = c.frame_edge(h - 1);
        // The half periods that complete an instant, within the previous frame.
        let idx: Vec<u64> = (lo..lo + FRAME_EDGES)
            .filter(|i| (i + 1) % INSTANT_EDGES == 0)
            .collect();
        assert_eq!(idx.len(), PER_FRAME);
        let want: Vec<Time> = idx.iter().map(|&i| c.edge_time(i)).collect();
        assert_eq!(ts, want, "frame {h}");
        assert!(ts.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn pipeline_matches_the_codec_run_in_order() {
    let clock = clock();
    let codec = Ad1836::new(Config::default());
    let n = 3 * BLOCK + 5;
    let src = Tones { dc: 0.0 };
    let want = reference(&clock, &codec, n, Box::new(src), None);
    assert!(want.edges.len() >= 4, "the tone switches the comparator");

    let mut p = Pipeline::start(clock, &codec, Box::new(src), Comparator::default(), None);
    assert!(!p.has_voices());
    assert!(p.voices().is_none());
    assert!(format!("{p:?}").contains("voices: false"));
    let mut adc = Vec::new();
    for h in 0..n {
        adc.push(p.adc_words(h));
        p.frame(h, words(h), None);
    }
    assert_eq!(adc, want.adc);
    let first = p.poll_output();
    let mut out = first.clone();
    out.extend(p.take_output());
    assert!(first.len() <= out.len());
    let frames: Vec<u64> = out.iter().map(|(h, _)| *h).collect();
    assert_eq!(frames, (0..n).collect::<Vec<_>>());
    let samples: Vec<Vec<[f64; 6]>> = out.into_iter().map(|(_, s)| s).collect();
    assert_eq!(samples, want.dac);
    assert!(samples.iter().all(|s| s.len() == PER_FRAME));

    // Comparator edges: everything up to the last converted instant.
    let end = clock.frame_time(n);
    let mut edges = Vec::new();
    let known = p.comparator_until(end, |t, l| edges.push((t, l)));
    assert!(known <= end);
    assert!(known >= clock.frame_time(n - 2), "covered {known:?}");
    let n_known = want.edges.iter().filter(|e| e.0 <= known).count();
    assert_eq!(&edges[..n_known], &want.edges[..n_known]);

    let (done, rest) = p.finish();
    assert!(rest.is_empty(), "everything was taken");
    assert!(done.voices.is_none());
    assert_eq!(done.dac.dac_words(), words(n - 1));
}

#[test]
fn source_change_applies_from_the_next_uncommitted_frame() {
    let clock = clock();
    let codec = Ad1836::new(Config::default());
    let n = 4 * BLOCK;
    let a = Tones { dc: 0.0 };
    let b = Tones { dc: 0.2 };
    let mut p = Pipeline::start(clock, &codec, Box::new(a), Comparator::default(), None);
    let mut got = Vec::new();
    let switch_after = 20;
    for h in 0..n {
        got.push(p.adc_words(h));
        p.frame(h, [0; 6], None);
        if h == switch_after {
            p.set_source(Box::new(b));
        }
    }
    // Frames are committed to the ADC worker a block at a time, ADC_LEAD ahead: after
    // frame 20 the worker may already convert up to frame 16 + 1 + ADC_LEAD.
    let from = BLOCK + 1 + ADC_LEAD;
    let want = reference(&clock, &codec, n, Box::new(a), Some((from, Box::new(b))));
    assert_eq!(got, want.adc);
    let other = reference(
        &clock,
        &codec,
        n,
        Box::new(a),
        Some((from + 1, Box::new(b))),
    );
    assert_ne!(got, other.adc, "the switch frame is pinned");
    drop(p);
}

#[test]
fn register_changes_reach_the_dac_worker_in_frame_order() {
    use ad1836::Reg;
    let clock = clock();
    let codec = Ad1836::new(Config::default());
    let mut quiet = *codec.registers();
    // Full attenuation of DAC 1 left from frame 5 on.
    quiet.set(Reg::Dac1LVol, 0);
    let mut p = Pipeline::start(
        clock,
        &codec,
        Box::new(Tones { dc: 0.0 }),
        Comparator::default(),
        None,
    );
    let mut dac = codec.clone();
    let mut want = Vec::new();
    for h in 0..20 {
        let regs = (h == 5).then_some(quiet);
        let _ = p.adc_words(h);
        p.frame(h, words(h), regs);
        if let Some(r) = regs {
            dac.set_registers(&r);
        }
        dac.dac_frame(words(h));
        want.push((h, dac.dac_out().collect::<Vec<_>>()));
    }
    let (done, out) = p.finish();
    assert_eq!(out, want);
    assert_eq!(done.dac.registers(), &quiet);
}

#[test]
fn pipeline_matches_codec_for_2x_and_4x_oversampling() {
    use ad1836::Oversampling;
    let clock = clock();
    let n = 3 * BLOCK + 3;
    for os in [Oversampling::X2, Oversampling::X4, Oversampling::X16] {
        let cfg = Config {
            oversampling: os,
            ..Config::default()
        };
        let codec = Ad1836::new(cfg);
        let src = Tones { dc: 0.0 };
        let want = reference(&clock, &codec, n, Box::new(src), None);
        let mut p = Pipeline::start(clock, &codec, Box::new(src), Comparator::default(), None);
        let mut adc = Vec::new();
        for h in 0..n {
            adc.push(p.adc_words(h));
            p.frame(h, words(h), None);
        }
        assert_eq!(adc, want.adc, "{os:?}");
        let out = p.take_output();
        let samples: Vec<Vec<[f64; 6]>> = out.into_iter().map(|(_, s)| s).collect();
        assert_eq!(samples, want.dac, "{os:?}");
        assert!(samples.iter().all(|s| s.len() == os.factor()));
        let (_done, rest) = p.finish();
        assert_eq!(rest, [] as [(u64, std::vec::Vec<[f64; 6]>); 0]);
    }
}
