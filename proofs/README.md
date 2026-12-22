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
     is called directly by `bluebox-board/src/tzfm.rs` and `mathosc.rs`.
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
     - Analog Osc 1 / Osc 2 timer keep-alive coverage and `lut_bin_index` bounds (the
       function has had no caller since the thru-zero FM circuit core and its `FmGainLut`
       were removed; it stays because it is part of the verified crate).
   - Emits an untainted canonical Receipt Schema v3 (`proofs/anneal/receipt.json`,
     `crate_verified`, `0 sorry`, axioms `[propext]`) under Linux Tier 2
     `linux_landlock_seccomp` (`ExecSeal`) containment.

2. **TZFM & Modulation Algebra (`proofs/lean/BlueboxAnalogMath.lean`):**
   - Checked directly by the pinned Lean 4.35.0 kernel (`0 sorry`, axioms `[propext, Quot.sound]`):
     - Pulse-width modulator normalization boundedness (`[-1, 1]`) and zero DC mean
       (`osc.rs`: `inv_dev = 1 / max(duty, 1 − duty)`, `mod_out`).
     - Non-thru-zero `unipolar_scale` positive linear floor and C¹ join (`tzfm.rs`).
     - Cubic-Hermite Horner evaluator exactness on all cubic polynomials (written for the
       `FmGainLut::eval` table of the thru-zero FM circuit core, since removed).
     - OSC 3/4 (`bluebox-board`): `K_flat` ring-mod PolyBLAMP DC and moments, `DepthRamp`
       smoothstep, Picard self-PM bound, `TzUpsampler` unity DC.

3. **CB-SPMP oscillator engine (`proofs/cbspmp/`, Lean 4.35.0 + Mathlib v4.35.0):**
   OSC 1 and OSC 2 run on [CB-SPMP](https://github.com/zerosize-audio/cb-spmp)
   (`cb-spmp-handover`, pinned by git rev in `crates/bluebox-analog/Cargo.toml`).
   `CbSpmpProofs/Engine.lean` is a copy of CB-SPMP's `anneal/EngineProofs.lean`
   at that rev (MIT OR Apache-2.0), unchanged apart from the Lean module header
   (`module`, `public import`, `@[expose] public section`) that Mathlib asks for. Checked by `proofs/cbspmp/check.sh` (CI job
   `cbspmp-proofs`): clean `lake build` with any warning, error or `sorry` failing the job;
   no `sorry`/`admit`/`axiom`/disabled linter in the sources; every theorem listed in
   `Axioms.lean` depends only on `[propext, Classical.choice, Quot.sound]`.

   *Proven* (over ℝ, for the formulas the engine evaluates):
   - Stencil phase at the tick midpoint, the event-location quadratic, the Taylor shift of
     the stencil quartic and the quintic Hermite phase interpolate as claimed (with
     companion theorems showing the earlier handover coefficients were wrong).
   - Event splitting: the integral over a tick is the sum over the pieces between events.
   - The reversed ring storage is a convolution; ring projection of a piecewise polynomial
     is exact.
   - Closed-form piece integrals: shift, symmetric monomial/polynomial integrals, Taylor
     shift, sub-tick domain scaling, the Legendre lift of the moment recurrence.
   - Mean removal, positivity of Bernstein forms, and the `sin` cycle reductions.

   *Assumed / not covered*: f64 rounding, FMA contraction and the SIMD kernels; the
   correspondence between the Lean formulas and the Rust code is by review; the collocation
   (OdeOsc) Newton solve's convergence is checked at run time (defect bound and refit), not
   proved; Bluebox's circuit model (`osc.rs`) is not modelled in Lean. CB-SPMP's own Anneal
   receipts for its `v3_*` Rust functions are not re-run here (they use CB-SPMP's toolchain
   image); they are in the CB-SPMP repository at the pinned rev.

   Run locally (Lean 4.35.0 `lean`/`lake` on `PATH`; first run fetches Mathlib's cache):

   ```bash
   proofs/cbspmp/check.sh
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
