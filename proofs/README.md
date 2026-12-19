# Bluebox Formal Proofs (Google Anneal + Lean 4)

This directory contains machine-checked formal proofs for Bluebox's TZFM and modulation
engine using **Google Anneal** (`google/anneal`, Rust MIR → Lean 4) and the pinned
**Lean 4.35.0** kernel.

## Verification Scope

Because Anneal's current alpha (`0.2.0-alpha`, Profile v1) is fail-closed on floating-point
types (`f32`/`f64`), verification is split into complementary layers that share the exact same pinned
Lean 4.35.0 kernel (the third adds Mathlib):

1. **Production Rust → MIR → Lean 4 (`proofs/anneal/` + `crates/bluebox-mod-core/`):**
   - Whole-crate **Profile v1** `Trusted.MirSemantics.CrateTheorem` (universally refined
     against `lean-miri`) over the production `#![no_std]` crate `bluebox-mod-core`, which
     is called directly by `bluebox-board/src/tzfm.rs` and `bluebox-analog/src/tzfm.rs`.
   - Proves **UB-freedom, panic-freedom, and termination across all bit-patterns** for all
     8 functions (`osc_freq_redirect_mask`, `classify_dispatch_dest`, `clamp_mod_depth`,
     `apply_mod_amount_delta`, `combine_bipolar_acc`, `slot_keep_alive_mask`,
     `dest_keep_alive_mask`, `lut_bin_index`) via `Anneal.AiPcc.MirPcc.AutoProve`.
   - Proves **functional correctness** against `Trusted.MirSemantics.Behavior`:
     - 4×4 TZFM oscillator frequency redirect bijection, `math_osc = false` digital-target
       exclusion, `OSC ALL FREQ` (`dst = 5`) bitwise-OR distributivity, and stock isolation.
     - Sequencer vs non-sequencer dispatch disjointness (`is_seq = true` never intercepts
       stock PIC destinations `69..=75`, and shifts mod-slot amount targets to `76..=80`).
     - Symmetric `[-32767, 32767]` bipolar clamping, extreme `i32`/`i16` overflow freedom,
       and commutative bipolar accumulation.
     - Analog Osc 1 / Osc 2 timer keep-alive coverage and `FmGainLut` bin-index bounds.
   - Emits an untainted canonical Receipt Schema v3 (`proofs/anneal/receipt.json`,
     `crate_verified`, `0 sorry`, axioms `[propext]`) under Linux Tier 2
     `linux_landlock_seccomp` (`ExecSeal`) containment.

2. **Continuous Analog TZFM & Modulation Math (`proofs/lean/BlueboxAnalogMath.lean`):**
   - Checked directly by the pinned Lean 4.35.0 kernel (`0 sorry`, axioms `[propext, Quot.sound]`):
     - Quadratic B-spline partition of unity & exact DC conservation (`voice.rs:2020-2029`).
     - Exact sub-step shifted moment conservation (`accumulate_shifted_moments`, `voice.rs:704-713`).
     - Exactness of closed-form `integrate_span` on all quadratic polynomials (`tzfm.rs:1203-1260`).
     - Self-PM zero-drift phase telescoping over periodic cycles (`voice.rs:888-893`).
     - Pulse-width modulator normalization boundedness (`[-1, 1]`) and zero DC mean (`voice.rs:674, 695`).
     - Non-thru-zero `unipolar_scale` positive linear floor and C¹ join (`tzfm.rs:362`).
     - Cubic-Hermite Horner evaluator exactness on all cubic polynomials (`FmGainLut::eval`, `tzfm.rs:466-468`).

3. **Oscillator alias bounds (`proofs/alias/`, Lean 4.35.0 + Mathlib v4.35.0):**
   Checked by `proofs/alias/check.sh` (CI job `alias-proofs`): clean `lake build` with any
   warning, error or `sorry` failing the job; no `sorry`/`admit`/`axiom`/disabled linter in
   the sources; every headline theorem in `Axioms.lean` depends only on
   `[propext, Classical.choice, Quot.sound]`; the kernel tables match the Rust code.

   *Proven* (for the band-limiting kernels `quadraticBSpline` (B2), `cubicBSpline` (B3) and
   `cubicSf3` (SF3), defined as piecewise polynomials exactly as tabulated in `voice.rs`):
   - **Frequency responses** from the piecewise definitions (Mathlib Fourier transform 𝓕):
     B2 = `(e^{-iπf} sinc πf)³`, B3 = `(e^{-iπf} sinc πf)⁴`, SF3 = an explicit closed form
     (`Responses.lean`), each equal to 1 at DC, with envelopes `(2/|α|)³`, `(2/|α|)⁴` and
     `(13 + 66/|α/2|)/(64|α/2|³)` (α = 2πf).
   - **Saw Fourier series of the kernel output** (`hasSum_sawOut`): for any joined kernel,
     any step `r > 0` (frequency/sample rate) and any phase `x`, the kernel-smoothed ideal
     saw `sawOut r x = ∫ saw(x − r s) K(s) ds` equals `Σₙ i/(πn) · K̂(n r) · e^{2πinx}`
     (proved via the periodised Bernoulli polynomial, not assumed).
   - **Alias bound on every output sample**: the part of `sawOut` from harmonics above
     Nyquist (`n > ⌊1/(2r)⌋`) has magnitude, for all `0 < r < 1` and every phase,
     at most `16/(3π⁴(1−r)³)` (B2, −25.2 dB re. saw peak as r→0),
     `8/(π⁵(1−r)⁴)` (B3, −31.6 dB) and `13/(12π⁴(1−r)³) + 33/(4π⁵(1−r)⁴)` (SF3, −28.4 dB).
     Numeric corollaries at r = 0.05 / 0.1 / 0.2: B2 ≤ 0.048 / 0.042 / 0.055,
     B3 ≤ 0.022 / 0.018 / 0.027, SF3 ≤ 0.032 / 0.027 / 0.039.
   - **Beyond the saw**: any finite combination `Σ aⱼ·saw(θ − δⱼ)` aliases at most
     `(Σ|aⱼ|)·B`, so a pulse of any fixed width (a difference of two saws) at most `2B`.
   - **Tie to the shipped registers** (`Bridge.lean`): the register recurrences of the SF3,
     B2 and B3 paths (transcribed from `voice.rs`) output exactly `sawOut` sampled at the
     kernel rate, given exact per-step moments of the saw.

   *Checked mechanically outside Lean*: `check_tables.py` symbolically evaluates the tap
   arithmetic of `step_osc_a_sf3`, `step_cubic_sf3_pair` (scalar and NEON) and the B2/B3
   arms of `step_kernel_legacy` in `voice.rs`, recovers each coefficient table and output
   scale, and fails if any differs from the Lean definition (also run by `verify.sh`).

   *Assumed / not covered*: f64 rounding and FMA contraction (proofs are over ℝ); the
   register transcription in `Bridge.lean` is checked by review, only its coefficients are
   checked mechanically; moment exactness relies on the layer-2 `integrate_span` proofs
   for quadratic phase; only the ideal saw and sums of shifted saws (pulse, static PWM)
   are covered, not wave-shaped or analog-model waveforms, PWM under modulation, or FM;
   the bounds are at the kernel rate, before decimation and the HF trim; `r < 1`. Bounds
   are relative to the unit saw peak and are worst-case over phase, not RMS.

   Run locally (Lean 4.35.0 `lean`/`lake` on `PATH`; first run fetches Mathlib's cache):

   ```bash
   proofs/alias/check.sh
   ```

## Reproducing Locally (macOS Apple Silicon or x86_64 Linux)

```bash
docker build -t bluebox-anneal -f proofs/anneal/Dockerfile .
docker volume create bluebox-anneal-olean
docker run --rm -v bluebox-anneal-olean:/cache bluebox-anneal \
  bash -c 'mkdir -p /cache/u1000 && chown -R 1000:1000 /cache/u1000 && chmod 700 /cache/u1000'

docker run --rm --user 1000:1000 \
  -e BLUEBOX_OLEAN_CACHE=/cache/u1000 \
  -v "$PWD:/work" -v bluebox-anneal-olean:/cache -w /work \
  bluebox-anneal ./proofs/verify.sh
```
