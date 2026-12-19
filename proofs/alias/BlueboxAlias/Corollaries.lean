module

public import BlueboxAlias.Alias
public import Mathlib.Analysis.Real.Pi.Bounds

/-!
# Headline bounds: the aliased component of every output sample

`aliasErr r x = sawOut r x − inband r x (nyq r)` is the part of an output sample that comes from
sawtooth harmonics above the kernel-rate Nyquist frequency (they fold back). The bounds hold for
every output sample and every phase (`x`), relative to the sawtooth's unit peak.
-/

@[expose] public section

open Complex Real Finset

namespace BlueboxAlias

theorem nyq_half_lower {r : ℝ} (hr : 0 < r) (hr1 : r < 1) :
    (1 - r) / (2 * r) < (nyq r : ℝ) + 1 / 2 := by
  have := Nat.lt_floor_add_one (1 / (2 * r))
  have e : (1 - r) / (2 * r) = 1 / (2 * r) - 1 / 2 := by field_simp
  rw [nyq, e]; linarith

theorem inv_pow_nyq_le {r : ℝ} (hr : 0 < r) (hr1 : r < 1) (p : ℕ) :
    1 / ((nyq r : ℝ) + 1 / 2) ^ p ≤ (2 * r / (1 - r)) ^ p := by
  have h := nyq_half_lower hr hr1
  have h0 : 0 < (1 - r) / (2 * r) := div_pos (by linarith) (by positivity)
  rw [show 2 * r / (1 - r) = 1 / ((1 - r) / (2 * r)) by field_simp, div_pow, one_pow]
  gcongr

/-- **Headline, `QuadraticBSpline`.** For `0 < f₀/f_s = r < 1`, every output sample, any
phase: `|alias| ≤ 16 / (3 π⁴ (1 − r)³)` (≈ −25.2 dB re the saw peak as `r → 0`). -/
theorem quadraticBSpline_aliasErr_le {r : ℝ} (hr : 0 < r) (hr1 : r < 1) (x : ℝ) :
    ‖quadraticBSpline.aliasErr r x‖ ≤ 16 / (3 * π ^ 4 * (1 - r) ^ 3) := by
  refine (quadraticBSpline_alias hr x (nyq r)).trans ?_
  have h := inv_pow_nyq_le hr hr1 3
  have h1 : 0 < 1 - r := by linarith
  calc 2 / π * ((1 / (π * r)) ^ 3 * ((1 / 3) * (1 / ((nyq r : ℝ) + 1 / 2) ^ 3)))
      ≤ 2 / π * ((1 / (π * r)) ^ 3 * ((1 / 3) * (2 * r / (1 - r)) ^ 3)) := by gcongr
    _ = 16 / (3 * π ^ 4 * (1 - r) ^ 3) := by field_simp; ring

/-- **Headline, `CubicBSpline`.** `|alias| ≤ 8 / (π⁵ (1 − r)⁴)` (≈ −31.6 dB as `r → 0`). -/
theorem cubicBSpline_aliasErr_le {r : ℝ} (hr : 0 < r) (hr1 : r < 1) (x : ℝ) :
    ‖cubicBSpline.aliasErr r x‖ ≤ 8 / (π ^ 5 * (1 - r) ^ 4) := by
  refine (cubicBSpline_alias hr x (nyq r)).trans ?_
  have h := inv_pow_nyq_le hr hr1 4
  have h1 : 0 < 1 - r := by linarith
  calc 2 / π * ((1 / (π * r)) ^ 4 * ((1 / 4) * (1 / ((nyq r : ℝ) + 1 / 2) ^ 4)))
      ≤ 2 / π * ((1 / (π * r)) ^ 4 * ((1 / 4) * (2 * r / (1 - r)) ^ 4)) := by gcongr
    _ = 8 / (π ^ 5 * (1 - r) ^ 4) := by field_simp; ring

/-- **Headline, `CubicSf3` (the default kernel).**
`|alias| ≤ 13 / (12 π⁴ (1 − r)³) + 33 / (4 π⁵ (1 − r)⁴)` (≈ −28.4 dB as `r → 0`). -/
theorem cubicSf3_aliasErr_le {r : ℝ} (hr : 0 < r) (hr1 : r < 1) (x : ℝ) :
    ‖cubicSf3.aliasErr r x‖ ≤ 13 / (12 * π ^ 4 * (1 - r) ^ 3) + 33 / (4 * π ^ 5 * (1 - r) ^ 4) := by
  refine (cubicSf3_alias hr x (nyq r)).trans ?_
  have h3 := inv_pow_nyq_le hr hr1 3
  have h4 := inv_pow_nyq_le hr hr1 4
  have h1 : 0 < 1 - r := by linarith
  calc 2 / π * (13 / (64 * (π * r) ^ 3) * ((1 / 3) * (1 / ((nyq r : ℝ) + 1 / 2) ^ 3)) +
        66 / (64 * (π * r) ^ 4) * ((1 / 4) * (1 / ((nyq r : ℝ) + 1 / 2) ^ 4)))
      ≤ 2 / π * (13 / (64 * (π * r) ^ 3) * ((1 / 3) * (2 * r / (1 - r)) ^ 3) +
        66 / (64 * (π * r) ^ 4) * ((1 / 4) * (2 * r / (1 - r)) ^ 4)) := by gcongr
    _ = 13 / (12 * π ^ 4 * (1 - r) ^ 3) + 33 / (4 * π ^ 5 * (1 - r) ^ 4) := by
        field_simp; ring

/-! ### Numeric corollaries at `f₀/f_s = 1/20, 1/10, 1/5` (exact cut-off `K = nyq r`) -/

theorem nyq_twentieth : nyq (1 / 20) = 10 := by
  rw [nyq, Nat.floor_eq_iff (by norm_num)]; norm_num
theorem nyq_tenth : nyq (1 / 10) = 5 := by
  rw [nyq, Nat.floor_eq_iff (by norm_num)]; norm_num
theorem nyq_fifth : nyq (1 / 5) = 2 := by
  rw [nyq, Nat.floor_eq_iff (by norm_num)]; norm_num

theorem quadraticBSpline_aliasErr_twentieth (x : ℝ) :
    ‖quadraticBSpline.aliasErr (1 / 20) x‖ ≤ 0.048 := by
  refine (quadraticBSpline_alias (by norm_num) x _).trans ?_
  rw [nyq_twentieth]
  have hp := pi_gt_d2
  calc 2 / π * ((1 / (π * (1 / 20))) ^ 3 * ((1 / 3) * (1 / (((10 : ℕ) : ℝ) + 1 / 2) ^ 3)))
      ≤ 2 / 3.14 *
          ((1 / (3.14 * (1 / 20))) ^ 3 * ((1 / 3) * (1 / (((10 : ℕ) : ℝ) + 1 / 2) ^ 3))) := by
        gcongr
    _ ≤ 0.048 := by norm_num

theorem quadraticBSpline_aliasErr_tenth (x : ℝ) :
    ‖quadraticBSpline.aliasErr (1 / 10) x‖ ≤ 0.042 := by
  refine (quadraticBSpline_alias (by norm_num) x _).trans ?_
  rw [nyq_tenth]
  have hp := pi_gt_d2
  calc 2 / π * ((1 / (π * (1 / 10))) ^ 3 * ((1 / 3) * (1 / (((5 : ℕ) : ℝ) + 1 / 2) ^ 3)))
      ≤ 2 / 3.14 *
          ((1 / (3.14 * (1 / 10))) ^ 3 * ((1 / 3) * (1 / (((5 : ℕ) : ℝ) + 1 / 2) ^ 3))) := by
        gcongr
    _ ≤ 0.042 := by norm_num

theorem quadraticBSpline_aliasErr_fifth (x : ℝ) :
    ‖quadraticBSpline.aliasErr (1 / 5) x‖ ≤ 0.055 := by
  refine (quadraticBSpline_alias (by norm_num) x _).trans ?_
  rw [nyq_fifth]
  have hp := pi_gt_d2
  calc 2 / π * ((1 / (π * (1 / 5))) ^ 3 * ((1 / 3) * (1 / (((2 : ℕ) : ℝ) + 1 / 2) ^ 3)))
      ≤ 2 / 3.14 *
          ((1 / (3.14 * (1 / 5))) ^ 3 * ((1 / 3) * (1 / (((2 : ℕ) : ℝ) + 1 / 2) ^ 3))) := by
        gcongr
    _ ≤ 0.055 := by norm_num

theorem cubicBSpline_aliasErr_twentieth (x : ℝ) :
    ‖cubicBSpline.aliasErr (1 / 20) x‖ ≤ 0.022 := by
  refine (cubicBSpline_alias (by norm_num) x _).trans ?_
  rw [nyq_twentieth]
  have hp := pi_gt_d2
  calc 2 / π * ((1 / (π * (1 / 20))) ^ 4 * ((1 / 4) * (1 / (((10 : ℕ) : ℝ) + 1 / 2) ^ 4)))
      ≤ 2 / 3.14 *
          ((1 / (3.14 * (1 / 20))) ^ 4 * ((1 / 4) * (1 / (((10 : ℕ) : ℝ) + 1 / 2) ^ 4))) := by
        gcongr
    _ ≤ 0.022 := by norm_num

theorem cubicBSpline_aliasErr_tenth (x : ℝ) :
    ‖cubicBSpline.aliasErr (1 / 10) x‖ ≤ 0.018 := by
  refine (cubicBSpline_alias (by norm_num) x _).trans ?_
  rw [nyq_tenth]
  have hp := pi_gt_d2
  calc 2 / π * ((1 / (π * (1 / 10))) ^ 4 * ((1 / 4) * (1 / (((5 : ℕ) : ℝ) + 1 / 2) ^ 4)))
      ≤ 2 / 3.14 *
          ((1 / (3.14 * (1 / 10))) ^ 4 * ((1 / 4) * (1 / (((5 : ℕ) : ℝ) + 1 / 2) ^ 4))) := by
        gcongr
    _ ≤ 0.018 := by norm_num

theorem cubicBSpline_aliasErr_fifth (x : ℝ) :
    ‖cubicBSpline.aliasErr (1 / 5) x‖ ≤ 0.027 := by
  refine (cubicBSpline_alias (by norm_num) x _).trans ?_
  rw [nyq_fifth]
  have hp := pi_gt_d2
  calc 2 / π * ((1 / (π * (1 / 5))) ^ 4 * ((1 / 4) * (1 / (((2 : ℕ) : ℝ) + 1 / 2) ^ 4)))
      ≤ 2 / 3.14 *
          ((1 / (3.14 * (1 / 5))) ^ 4 * ((1 / 4) * (1 / (((2 : ℕ) : ℝ) + 1 / 2) ^ 4))) := by
        gcongr
    _ ≤ 0.027 := by norm_num

theorem cubicSf3_aliasErr_twentieth (x : ℝ) :
    ‖cubicSf3.aliasErr (1 / 20) x‖ ≤ 0.032 := by
  refine (cubicSf3_alias (by norm_num) x _).trans ?_
  rw [nyq_twentieth]
  have hp := pi_gt_d2
  calc 2 / π * (13 / (64 * (π * (1 / 20)) ^ 3) * ((1 / 3) * (1 / (((10 : ℕ) : ℝ) + 1 / 2) ^ 3)) +
          66 / (64 * (π * (1 / 20)) ^ 4) * ((1 / 4) * (1 / (((10 : ℕ) : ℝ) + 1 / 2) ^ 4)))
      ≤ 2 / 3.14 *
          (13 / (64 * (3.14 * (1 / 20)) ^ 3) * ((1 / 3) * (1 / (((10 : ℕ) : ℝ) + 1 / 2) ^ 3)) +
          66 / (64 * (3.14 * (1 / 20)) ^ 4) * ((1 / 4) * (1 / (((10 : ℕ) : ℝ) + 1 / 2) ^ 4))) := by
        gcongr
    _ ≤ 0.032 := by norm_num

theorem cubicSf3_aliasErr_tenth (x : ℝ) :
    ‖cubicSf3.aliasErr (1 / 10) x‖ ≤ 0.027 := by
  refine (cubicSf3_alias (by norm_num) x _).trans ?_
  rw [nyq_tenth]
  have hp := pi_gt_d2
  calc 2 / π * (13 / (64 * (π * (1 / 10)) ^ 3) * ((1 / 3) * (1 / (((5 : ℕ) : ℝ) + 1 / 2) ^ 3)) +
          66 / (64 * (π * (1 / 10)) ^ 4) * ((1 / 4) * (1 / (((5 : ℕ) : ℝ) + 1 / 2) ^ 4)))
      ≤ 2 / 3.14 *
          (13 / (64 * (3.14 * (1 / 10)) ^ 3) * ((1 / 3) * (1 / (((5 : ℕ) : ℝ) + 1 / 2) ^ 3)) +
          66 / (64 * (3.14 * (1 / 10)) ^ 4) * ((1 / 4) * (1 / (((5 : ℕ) : ℝ) + 1 / 2) ^ 4))) := by
        gcongr
    _ ≤ 0.027 := by norm_num

theorem cubicSf3_aliasErr_fifth (x : ℝ) :
    ‖cubicSf3.aliasErr (1 / 5) x‖ ≤ 0.039 := by
  refine (cubicSf3_alias (by norm_num) x _).trans ?_
  rw [nyq_fifth]
  have hp := pi_gt_d2
  calc 2 / π * (13 / (64 * (π * (1 / 5)) ^ 3) * ((1 / 3) * (1 / (((2 : ℕ) : ℝ) + 1 / 2) ^ 3)) +
          66 / (64 * (π * (1 / 5)) ^ 4) * ((1 / 4) * (1 / (((2 : ℕ) : ℝ) + 1 / 2) ^ 4)))
      ≤ 2 / 3.14 *
          (13 / (64 * (3.14 * (1 / 5)) ^ 3) * ((1 / 3) * (1 / (((2 : ℕ) : ℝ) + 1 / 2) ^ 3)) +
          66 / (64 * (3.14 * (1 / 5)) ^ 4) * ((1 / 4) * (1 / (((2 : ℕ) : ℝ) + 1 / 2) ^ 4))) := by
        gcongr
    _ ≤ 0.039 := by norm_num

end BlueboxAlias

end
