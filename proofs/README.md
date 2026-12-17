# Bluebox Formal Proofs (Google Anneal + Lean 4)

This directory contains machine-checked formal proofs for Bluebox's TZFM and modulation
engine using **Google Anneal** (`google/anneal`, Rust MIR → Lean 4) and the pinned
**Lean 4.35.0** kernel.

## Verification Scope

Because Anneal's current alpha (`0.2.0-alpha`, Profile v1) is fail-closed on floating-point
types (`f32`/`f64`), verification is split cleanly into two complementary layers that share
the exact same pinned Lean 4.35.0 kernel:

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
