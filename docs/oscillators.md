# EMP-oscillators: how Bluebox's analog oscillators work

Bluebox's analog oscillators (1 and 2) use an unusual design. We call them
**EMP-oscillators**, for *exact-event moment projection*. They are not BLEP, polyBLEP or
minBLEP, not wavetables, and not brute-force oversampling. Each sample, they solve the
oscillator circuit in continuous time, integrate the resulting waveform exactly, and turn
those integrals into the output sample.

Oscillators 3 and 4 are digital, as on the instrument, and are not covered here.

## In one sentence

Each sample, Bluebox solves the oscillator circuit in continuous time and places every
event (reset, sync, thru-zero turn, waveshaper corner, pulse edge) at its exact sub-sample
time. It integrates the resulting piecewise waveform exactly into four moments,
∫tᵏ·w dt for k = 0..3. Then it projects those moments onto a 6-tap cubic Strang–Fix
kernel at 2× the host rate and decimates. No step uses a point sample, and none divides by
the phase increment.

## The pieces

1. **A circuit model, not an ideal waveform.** The oscillator is the voice chip's linear
   V/I converter charging a timing capacitor.
   - The charge law includes the current mirror's Early effect and the reset transistor's
     junction charge, `dQ/dt = I₀(1 + v/V_A) + I_os`. It is integrated in closed form.
   - The reset is a physical discharge through a Gummel–Poon transistor model. It is read
     from tables of converged Radau IIA solutions, or integrated directly when it falls
     outside them.
   - A piecewise waveshaper with rounded corners makes the saw and the triangle.
   - A comparator against the pulse-width level makes the pulse.

2. **Exact event times.** Every discontinuity, and every corner where the slope changes,
   is found on the true trajectory:
   - timer resets and hard sync;
   - thru-zero turns of the FM core, found between the roots of the rate's derivative so
     none is missed;
   - waveshaper corners;
   - pulse edges, solved against a pulse-width level that moves in a straight line
     through the sample rather than being held for the whole sample.

   One solver handles every case: safeguarded Newton, started from the closed-form root.
   It stops at once when that starting point already solves the case to rounding.

3. **Exact moments instead of samples.** Between events the waveform is a known smooth
   piece. Each sample produces the four integrals ∫w, ∫t·w, ∫t²·w and ∫t³·w over the
   sample:
   - linear pieces are integrated exactly;
   - curved pieces use 5-point Gauss–Legendre quadrature, which is exact to degree 9.

   This step is where aliasing is removed. Point sampling would fold high frequencies
   back into the audio band; the integrals capture them instead.

4. **Projection onto a cubic kernel (`CubicSf3`, the default).** The moments drive a 6-tap,
   C¹, piecewise-cubic Strang–Fix kernel with exact /512 coefficients. The kernel has:
   - exact partition of unity and linear reproduction;
   - third-order zeros at every multiple of the sample rate;
   - −0.56 dB at 20 kHz at 2×.

   The same kernel band-limits every step and kink, at any sub-sample time and in either
   direction, with no special cases.

5. **2× internal rate, then decimation** to the host rate with half-band filters.

## Modulation

- **Thru-zero FM** runs on a phase core with the law `f = f₀(1 + 4·depth·m)`, so the rate
  can cross zero and run backwards. Within a sample, the modulator follows a causal cubic
  through its last four sample-end values, so the rate bends smoothly instead of moving in
  straight segments. The phase is the exact integral of that rate, and every event is found
  on that trajectory.
- **Modulating another oscillator** (cross-voice FM, filter FM) uses the waveform's exact
  mean over each sample, taken before the anti-aliasing kernel so it carries none of the
  kernel's delay.
- **Hard sync** resets the phase at the leader's exact crossing time: to 0, or to 1 when
  the rate is negative. Sync is Bluebox's own design, not a copy of the instrument's sync
  circuit.
- **PWM:** the pulse-width level is continuous through the sample, and each pulse edge is
  the root of the ramp against it. An extremum test catches a double crossing within one
  sample.

## How it differs from the usual methods

| Method | What it does | What EMP does instead |
|---|---|---|
| polyBLEP / minBLEP | Samples an ideal waveform and patches each jump with a precomputed correction. Needs the phase increment, and struggles at thru-zero, under fast modulation and at kinks. | Integrates the exact waveform. Jumps, kinks, turns and moving levels are all just pieces of the integral. |
| Wavetables | Store band-limited cycles of a fixed shape. | No fixed shape: the circuit's waveform is computed as it runs. |
| Oversampling | Runs a naive oscillator many times faster, then filters. | Runs at 2× only; the exact integration does the anti-aliasing. |
| Analog component models | Usually step a circuit ODE at a fixed rate, and alias at the edges. | Solves the circuit in closed form between exact events. |

## Measured aliasing

These figures come from the `bluebox-oscbench` crate at 2× internal rate. They are the
worst case in each family of test scenarios, measured as alias power relative to the
carrier over 20 Hz–20 kHz:

| Family | Scenarios | Median | Worst | Worst case |
|---|---:|---:|---:|---|
| Static waveforms | 15 | −93 dBc | −80 dBc | 10 % pulse at 5 kHz |
| Thru-zero FM | 16 | −84 dBc | −47 dBc | saw carrier at 10 kHz, FM ratio 1.41 |
| Hard sync | 6 | −91 dBc | −79 dBc | saw at 16 kHz synced to a 2 kHz leader |
| PWM | 3 | −66 dBc | −56 dBc | pulse at 10 kHz with audio-rate PWM |
| Combined (TZFM + sync + PWM) | 2 | −86 dBc | −76 dBc | pulse at 6.8 kHz |

The worst cases are deliberately extreme: carriers near the top of the audio band under
deep modulation.

To reproduce:

```bash
cargo +1.100 run --release -p bluebox-oscbench --example report -- oscbench-out
```

## What is proved

The kernel and modulation facts are machine-checked in Lean 4 with Mathlib. These include
the kernel's moment properties, the pulse normalisation and the unipolar FM law. The
integer modulation routing is verified with Anneal. The Rust floating-point code itself
is not formally proved.
