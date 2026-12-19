module

public import BlueboxAlias.Responses
public import Mathlib.MeasureTheory.Measure.Haar.Unique

/-!
# Code bridge (exact arithmetic)

The Rust kernels never evaluate `K`. For each output sample they take the waveform's moments
over the newest sample interval, `qᵢ(j) = ∫₀¹ uⁱ w(j + u) du` (`q_i = b_i / hⁱ⁺¹` in
`voice.rs`), form one dot product per table row, `c_d(j) = ∑ᵢ rows[d][i]·qᵢ(j)`, and accumulate
them in a shift register (`kernel_buf`). This file proves, in exact arithmetic:

* `sf3_register_out`: the `CubicSf3` register update of `step_osc_a_sf3` /
  `step_cubic_sf3_pair`, transcribed below, outputs `∑_{d<6} c_d(N − d) / 512` at step `N ≥ 5`
  (the B-spline registers of `step_kernel_legacy` likewise, `b2_register_out`,
  `b3_register_out`);
* `moments_eq_conv`: that sum of moment dot products is the sample `∫ w(t) K(N + 1 − t) dt` of
  the continuous convolution with the kernel `K` of `Kernel.lean`;
* `conv_saw_eq_sawOut`: for `w(t) = saw(r t + φ)` that sample is `sawOut r (r (N + 1) + φ)`,
  the quantity the alias theorems bound.

The transcription of the register update is checked by reading; the coefficient tables are
checked mechanically against the Rust source by `proofs/alias/check_tables.py`.
-/

@[expose] public section

open Complex Real MeasureTheory Finset

namespace BlueboxAlias

/-- Moment `i` of the waveform over the sample interval `[a, a + 1]`. -/
noncomputable def moment (w : ℝ → ℝ) (i : ℕ) (a : ℝ) : ℝ := ∫ u in (0 : ℝ)..1, u ^ i * w (a + u)

namespace PwKernel
variable (k : PwKernel)

/-- Row `d`'s dot product with the moments of sample interval `a`. -/
noncomputable def dot (w : ℝ → ℝ) (d : ℕ) (a : ℝ) : ℝ :=
  ∑ i ∈ range 4, (k.c d i : ℝ) * moment w i a

/-- **The moment form is the convolution sample.** -/
theorem moments_eq_conv (w : ℝ → ℝ) (hw : ∀ a b : ℝ, IntervalIntegrable w volume a b) (N : ℝ) :
    (1 / k.den : ℝ) * ∑ d ∈ range k.m, k.dot w d (N - d) =
      ∫ t, w t * k.kernel (N + 1 - t) := by
  apply Complex.ofReal_injective
  rw [← integral_complex_ofReal]
  have hsub := integral_sub_left_eq_self (fun t => ((w t * k.kernel (N + 1 - t) : ℝ) : ℂ))
    (μ := volume) (N + 1)
  simp only [sub_sub_cancel] at hsub
  rw [← hsub]
  push_cast
  rw [k.integral_mul_kernel (fun s => (w (N + 1 - s) : ℂ)) (fun d _ => by
    have := (hw (N - d) (N - d + 1)).comp_sub_left (N + 1)
    rw [show N + 1 - (N - d) = d + 1 by ring, show N + 1 - (N - d + 1) = d by ring] at this
    have h2 := this.symm
    rw [intervalIntegrable_iff] at h2 ⊢
    exact h2.ofReal)]
  rw [mul_sum]
  push_cast
  refine sum_congr rfl fun d _ => ?_
  have hw' : IntervalIntegrable (fun u => w (N - d + u)) volume 0 1 := by
    have := (hw (N - d) (N - d + 1)).comp_add_left (N - d)
    simpa using this
  have key : ∫ u in (0 : ℝ)..1, w (N - d + u) * (k.P d u / k.den) =
      (1 / k.den) * ∑ i ∈ range 4, (k.c d i : ℝ) * moment w i (N - d) := by
    simp only [PwKernel.P, sum_div, mul_sum]
    rw [intervalIntegral.integral_finsetSum (fun i _ =>
      hw'.mul_continuousOn
        (by fun_prop : Continuous fun u : ℝ => (k.c d i : ℝ) * u ^ i / k.den).continuousOn)]
    refine sum_congr rfl fun i _ => ?_
    rw [moment, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul]
    congr 1; ext u; ring
  have key' := congrArg (fun z : ℝ => (z : ℂ)) key
  rw [← intervalIntegral.integral_ofReal] at key'
  push_cast at key'
  rw [dot]
  push_cast
  rw [← key']
  congr 1; ext u; congr 2; ring_nf

/-- For the sawtooth waveform the convolution sample is `sawOut`. -/
theorem conv_saw_eq_sawOut (r φ N : ℝ) :
    ∫ t, saw (r * t + φ) * k.kernel (N + 1 - t) = k.sawOut r (r * (N + 1) + φ) := by
  rw [sawOut, ← integral_sub_left_eq_self _ (μ := volume) (N + 1)]
  congr 1; ext t
  rw [sub_sub_cancel]; congr 2; ring

end PwKernel

/-! ### The shift registers, transcribed from `voice.rs` -/

/-- `kernel_buf` of the `CubicSf3` path (one lane). -/
structure Sf3Regs where
  (b0 b1 b2 b3 b4 : ℝ)

/-- One step of `step_osc_a_sf3`: `c d` is row `d`'s moment dot product (`c0 … c5`). -/
noncomputable def sf3Step (s : Sf3Regs) (c : ℕ → ℝ) : ℝ × Sf3Regs :=
  ((s.b0 + c 0) * (1 / 512), ⟨s.b1 + c 1, s.b2 + c 2, s.b3 + c 3, s.b4 + c 4, c 5⟩)

/-- Register contents before step `n`, from a zeroed buffer. -/
noncomputable def sf3Regs (c : ℕ → ℕ → ℝ) : ℕ → Sf3Regs
  | 0 => ⟨0, 0, 0, 0, 0⟩
  | n + 1 => (sf3Step (sf3Regs c n) (c n)).2

theorem sf3_register_out (c : ℕ → ℕ → ℝ) (n : ℕ) :
    (sf3Step (sf3Regs c (n + 5)) (c (n + 5))).1 =
      (1 / 512) * ∑ d ∈ range 6, c (n + 5 - d) d := by
  simp only [sf3Regs, sf3Step, sum_range_succ, sum_range_zero]
  simp only [show n + 5 - 0 = n + 5 by omega, show n + 5 - 1 = n + 4 by omega,
    show n + 5 - 2 = n + 3 by omega, show n + 5 - 3 = n + 2 by omega,
    show n + 5 - 4 = n + 1 by omega, show n + 5 - 5 = n by omega]
  ring

/-- `kernel_buf` of the `QuadraticBSpline` path. -/
structure B2Regs where
  (b0 b1 : ℝ)

/-- One step of `step_kernel_legacy` (`QuadraticBSpline`): `c 0, c 1, c 2` are `here, next,
after` divided by `h³`; the output is scaled by `norm = 1/(2h³)`. -/
noncomputable def b2Step (s : B2Regs) (c : ℕ → ℝ) : ℝ × B2Regs :=
  ((s.b0 + c 0) * (1 / 2), ⟨s.b1 + c 1, c 2⟩)

noncomputable def b2Regs (c : ℕ → ℕ → ℝ) : ℕ → B2Regs
  | 0 => ⟨0, 0⟩
  | n + 1 => (b2Step (b2Regs c n) (c n)).2

theorem b2_register_out (c : ℕ → ℕ → ℝ) (n : ℕ) :
    (b2Step (b2Regs c (n + 2)) (c (n + 2))).1 = (1 / 2) * ∑ d ∈ range 3, c (n + 2 - d) d := by
  simp only [b2Regs, b2Step, sum_range_succ, sum_range_zero]
  simp only [show n + 2 - 0 = n + 2 by omega, show n + 2 - 1 = n + 1 by omega,
    show n + 2 - 2 = n by omega]
  ring

/-- `kernel_buf` of the `CubicBSpline` path. -/
structure B3Regs where
  (b0 b1 b2 : ℝ)

/-- One step of `step_kernel_legacy` (`CubicBSpline`): `c0 … c3`, output scaled by `1/6`. -/
noncomputable def b3Step (s : B3Regs) (c : ℕ → ℝ) : ℝ × B3Regs :=
  ((s.b0 + c 0) * (1 / 6), ⟨s.b1 + c 1, s.b2 + c 2, c 3⟩)

noncomputable def b3Regs (c : ℕ → ℕ → ℝ) : ℕ → B3Regs
  | 0 => ⟨0, 0, 0⟩
  | n + 1 => (b3Step (b3Regs c n) (c n)).2

theorem b3_register_out (c : ℕ → ℕ → ℝ) (n : ℕ) :
    (b3Step (b3Regs c (n + 3)) (c (n + 3))).1 = (1 / 6) * ∑ d ∈ range 4, c (n + 3 - d) d := by
  simp only [b3Regs, b3Step, sum_range_succ, sum_range_zero]
  simp only [show n + 3 - 0 = n + 3 by omega, show n + 3 - 1 = n + 2 by omega,
    show n + 3 - 2 = n + 1 by omega, show n + 3 - 3 = n by omega]
  ring

/-- **End to end, `CubicSf3`.** Feeding the register the moment dot products of a locally
integrable waveform `w` (sample interval `j` is `[j, j + 1]`), the output at step `N = n + 5` is
the convolution sample `∫ w(t) K(N + 1 − t) dt`. -/
theorem sf3_register_eq_conv (w : ℝ → ℝ) (hw : ∀ a b : ℝ, IntervalIntegrable w volume a b)
    (n : ℕ) :
    (sf3Step (sf3Regs (fun j d => cubicSf3.dot w d j) (n + 5))
        (fun d => cubicSf3.dot w d (n + 5 : ℕ))).1 =
      ∫ t, w t * cubicSf3.kernel ((n + 5 : ℕ) + 1 - t) := by
  rw [sf3_register_out (fun j d => cubicSf3.dot w d j) n,
    ← cubicSf3.moments_eq_conv w hw ((n + 5 : ℕ) : ℝ)]
  have hm : cubicSf3.m = 6 := rfl
  have hden : ((cubicSf3.den : ℕ) : ℝ) = 512 := by norm_num [cubicSf3]
  rw [hm, hden]
  congr 1
  refine sum_congr rfl fun d hd => ?_
  have : d ≤ n + 5 := by have := mem_range.mp hd; omega
  simp only [Nat.cast_sub this]

/-- **End to end, `CubicSf3`, sawtooth.** For `w(t) = saw(r t + φ)` the register output at step
`N = n + 5` is `sawOut r (r (N + 1) + φ)`, the quantity bounded in `Corollaries.lean`. -/
theorem sf3_register_saw (r φ : ℝ) (n : ℕ) :
    (sf3Step (sf3Regs (fun j d => cubicSf3.dot (fun t => saw (r * t + φ)) d j) (n + 5))
        (fun d => cubicSf3.dot (fun t => saw (r * t + φ)) d (n + 5 : ℕ))).1 =
      cubicSf3.sawOut r (r * ((n + 5 : ℕ) + 1) + φ) := by
  rw [sf3_register_eq_conv _ (fun a b => by
      have := intervalIntegrable_saw_comp a b φ r
      exact this.congr fun u _ => by ring_nf),
    PwKernel.conv_saw_eq_sawOut]

end BlueboxAlias

end
