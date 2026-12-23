# How Bluebox's analog oscillators work

Bluebox's analog oscillators (1 and 2) run on
[**CB-SPMP**](https://github.com/zerosize-audio/cb-spmp) (the `cb-spmp-handover` crate,
v3 engine, MIT OR Apache-2.0), pinned by git revision in
`crates/bluebox-analog/Cargo.toml`. CB-SPMP is not BLEP, polyBLEP or minBLEP, not
wavetables, and not brute-force oversampling. Each sample, it solves the oscillator's
phase in continuous time, places every event of the waveform on that solution, takes
the exact moments of the piecewise waveform, and projects them onto a band-limiting
kernel.

Oscillators 3 and 4 are digital, as on the instrument. They are not covered here and
are unchanged by CB-SPMP.

## In one sentence

Each voice sample is one CB-SPMP tick: the phase over the tick is a collocation
polynomial, every event (wrap, timer reset, hard sync, thru-zero turn, waveshaper corner,
pulse edge) is located on it, the tick's 16 Legendre moments of the exact piecewise
waveform are taken in closed form, and a 32-tick Kaiser-windowed sinc projection ring
turns them into the band-limited output. No step uses a point sample, and none divides
by the phase increment.

## The pieces

1. **The circuit's waveform as a function of phase.** The oscillator is the voice
   chip's linear V/I converter charging a timing capacitor. The mirror's Early effect
   bends the ramp: `V(x) = V_pk·expm1(κx)/expm1(κ)` for the position `x` in the cycle
   (`κ = βT/C_T`), which is the exact time integral of `dV/dt = (α + βV)/C_T`. A
   piecewise-linear waveshaper makes the saw and the triangle; a comparator against the
   pulse-width level makes the pulse. The charging current, its drift and slop, and the
   CEM3396 input levels are the same model as before.

2. **The phase over each tick** (`crates/bluebox-analog/src/osc.rs`):
   - When nothing inside the board modulates the rate (plain playing, external FM from
     osc 3/4, LFOs or envelopes), CB-SPMP integrates the rate law by Gauss collocation
     (exact for laws of degree ≤ 6): four successive samples at once, one in every SIMD
     lane, and the samples with timer resets or sync events one by one, split at them.
   - When the rate reads an oscillator's own output (self-FM) or the other analog
     oscillator's (cross-FM, in either or both directions), the oscillators concerned
     are solved together by CB-SPMP's Gauss–Legendre collocation network (the integrator
     of its `OdeOsc`), over each phase and its output wire (a one-pole, 2 µs path). The
     network's defect control checks every piece against a tolerance and refines a tick
     that misses it.

3. **Exact event times.** Every discontinuity and every corner is a root of the phase
   polynomial against a level: the wrap, the shaper's corners, the pulse edges (against
   a pulse-width level that moves linearly through the sample), hard sync and timer
   resets. Thru-zero turns need no special case: the polynomial simply runs backwards.

4. **Exact moments, then projection.** Between events the waveform is a polynomial in
   the tick coordinate (with the Early effect, the degree-6 interpolant of the ramp at
   the piece's 7 Gauss nodes, whose error is at rounding level). Its 16 Legendre moments
   are integrated in closed form and pushed into the v3 projection ring, whose output is
   the band-limited waveform at the voice rate, delayed by 15.5 samples.

## Modulation

- **One modulation path.** Every modulator inside the board goes through the same
  formula: `2·s − 1` for the saw and the triangle, and for the pulse
  `(p − duty)/max(duty, 1 − duty)`, zero-mean about its real duty. There is no separate
  path for one-way versus mutual modulation, or for modulated versus unmodulated
  oscillators.
- **Thru-zero FM** uses the law `f = f₀(1 + 4·depth·m)`, so the rate can cross zero and
  run backwards. While it is applied the oscillator is a linear phase core: the ramp the
  waveshaper sees is straight (`κ = 0`, `V_pk = αT/C_T`). At depth 0 the converter's own
  ramp, Early effect included, plays, exactly as without thru-zero FM. External modulators
  are followed through the tick on a causal cubic.
- **Self-FM and cross-FM** between osc 1 and 2 are one collocation network: each
  oscillator reads the other's (or its own) output wire continuously through the tick,
  with no one-sample delay.
- **Hard sync** resets the phase at the leader's exact crossing time.
- **PWM:** the pulse-width level is continuous through the sample, and each pulse edge
  is the root of the ramp against it.
- **Modulating other things** (the filter's FM input, the digital oscillators) uses the
  waveform's exact mean over each sample, delayed by the same 15.5 samples as the audio
  so the two stay aligned.

## Settings: standard and reference

The plugin always uses the standard setting, for realtime playback and offline renders
alike. The reference setting remains only as a test and offline-study tool, not in the
plugin.

| Setting | Open oscillator | Self-FM / cross-FM network |
|---|---|---|
| STANDARD (the plugin) | 1 phase piece per span between events | up to 4 pieces per sample; defect tolerance 2¹⁶ × rounding level; a tick over it is redone finer |
| REFERENCE (tests and studies) | 16 phase pieces per span | up to 128 pieces per sample; defect at rounding level (CB-SPMP's own bound); redone finer until met |

REFERENCE is the most accurate setting CB-SPMP has: its rounding-level defect bound with
the finest split that still helps (beyond 128 pieces the defect is already at its floor
and each level doubles the cost). It is the yardstick the standard setting is measured
against. Without any modulation inside the board, the two agree to rounding level. The
`bluebox-board` `render` example takes `--reference-osc` (and `--osc-substeps <n>`), and
the analog crate's `process_pair_with` takes an `OscQuality`.

## Latency

The projection ring delays the oscillators by 15.5 voice samples. At the default 2×
realtime oversampling (96 kHz voice rate) that is about 0.16 ms, and the plugin's
reported latency includes it.

## How it differs from the usual methods

| Method | What it does | What CB-SPMP does instead |
|---|---|---|
| polyBLEP / minBLEP | Samples an ideal waveform and patches each jump with a precomputed correction. Needs the phase increment, and struggles at thru-zero, under fast modulation and at kinks. | Integrates the exact waveform. Jumps, kinks, turns and moving levels are all just pieces of the integral. |
| Wavetables | Store band-limited cycles of a fixed shape. | No fixed shape: the circuit's waveform is computed as it runs. |
| Oversampling | Runs a naive oscillator many times faster, then filters. | Exact integration and a long projection kernel do the anti-aliasing. |
| Feedback FM by delay | Feeds the previous sample back. | Solves the coupled oscillators together within the sample. |

## Measured aliasing

These figures come from the `bluebox-oscbench` crate at 2× internal rate. They are the
worst case in each family of test scenarios, measured as alias power relative to the
carrier over 20 Hz–20 kHz:

| Family | Scenarios | Median | Worst | Worst case |
|---|---:|---:|---:|---|
| Static waveforms | 15 | −163 dBc | −143 dBc | 10 % pulse at 15 kHz |
| Thru-zero FM | 16 | −127 dBc | −46 dBc | saw carrier at 10 kHz, FM ratio 1.41 |
| Hard sync | 6 | −169 dBc | −153 dBc | saw synced to a 2 kHz leader, ratio 7.7 |
| PWM | 3 | −66 dBc | −56 dBc | pulse at 10 kHz with audio-rate PWM |
| Combined (TZFM + sync + PWM) | 2 | −87 dBc | −77 dBc | 2 kHz |

The worst cases are deliberately extreme: carriers near the top of the audio band under
deep modulation. Against the earlier EMP oscillators (0.1.4) the static and sync families
are 60–80 dB lower; the TZFM worst case is 1 dB higher (−46.8 → −45.8 dBc) and the
50 % pulse TZFM case 2 dB higher (−48.6 → −46.5 dBc), and PWM 0.2–0.3 dB higher.

To reproduce:

```bash
cargo +1.100 run --release -p bluebox-oscbench --example report -- oscbench-out
```

## What is proved

CB-SPMP's engine identities (stencil and Hermite phase, event splitting, closed-form
piece integrals, the ring projection) are machine-checked in Lean 4 with Mathlib
(`proofs/cbspmp`, taken from CB-SPMP at the pinned revision). Bluebox's own pulse
normalisation and unipolar FM law are checked in `proofs/lean`, and the integer
modulation routing with Anneal. The Rust floating-point code itself is not formally
proved; the network's convergence is checked at run time by its defect control.

## Credits

CB-SPMP is by zerosize-audio: <https://github.com/zerosize-audio/cb-spmp>.
