module

public import BlueboxAlias.SawSeries
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Sinc
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

@[expose] public section

open Complex Real Finset

namespace BlueboxAlias

/-- `QuadraticBSpline` (`step_kernel_legacy`): rows `here, next, after` over `2`. -/
def quadraticBSpline : PwKernel := ⟨[[1, -2, 1, 0], [1, 2, -2, 0], [0, 0, 1, 0]], 2⟩

theorem quadraticBSpline_joined : quadraticBSpline.Joined := by decide

theorem mom_zero_eq {α : ℝ} (hα : α ≠ 0) : mom 0 α = (exp (α * I) - 1) / (α * I) := by
  have h : (α * I : ℂ) ≠ 0 := mul_ne_zero (ofReal_ne_zero.mpr hα) I_ne_zero
  rw [eq_div_iff h, mul_comm]; exact mom_zero_rec α

theorem mom_succ_eq {α : ℝ} (hα : α ≠ 0) (i : ℕ) :
    mom (i + 1) α = (exp (α * I) - (i + 1 : ℂ) * mom i α) / (α * I) := by
  have h : (α * I : ℂ) ≠ 0 := mul_ne_zero (ofReal_ne_zero.mpr hα) I_ne_zero
  rw [eq_div_iff h, mul_comm]; exact mom_succ_rec i α

theorem exp_shift (α : ℝ) (d : ℕ) :
    exp (-(α * ((d : ℂ) + 1)) * I) = (exp (α * I))⁻¹ ^ (d + 1) := by
  rw [← Complex.exp_neg, ← Complex.exp_nat_mul]; push_cast; ring_nf

theorem quadraticBSpline_FR {α : ℝ} (hα : α ≠ 0) :
    quadraticBSpline.FR α = ((1 - (exp (α * I))⁻¹) / (α * I)) ^ 3 := by
  have h : (α * I : ℂ) ≠ 0 := mul_ne_zero (ofReal_ne_zero.mpr hα) I_ne_zero
  have hz : exp (α * I) ≠ 0 := Complex.exp_ne_zero _
  have hm : quadraticBSpline.m = 3 := rfl
  rw [PwKernel.FR, hm]
  simp only [PwKernel.S, sum_range_succ, sum_range_zero, exp_shift, mom_succ_eq hα,
    mom_zero_eq hα]
  simp [PwKernel.c, quadraticBSpline]
  field_simp
  ring

/-- `CubicBSpline` (`step_kernel_legacy`): rows `c0..c3` over `6`. -/
def cubicBSpline : PwKernel := ⟨[[1, -3, 3, -1], [4, 0, -6, 3], [1, 3, 3, -3], [0, 0, 0, 1]], 6⟩

/-- `CubicSf3`, the default kernel (`step_cubic_sf3_pair`, `step_osc_a_sf3`): rows `c0..c5`
over `512`. -/
def cubicSf3 : PwKernel :=
  ⟨[[-25, 51, -27, 1], [84, -358, 338, -89], [394, 0, -572, 262], [84, 358, 214, -262],
    [-25, -51, 71, 89], [0, 0, -24, -1]], 512⟩

theorem cubicBSpline_joined : cubicBSpline.Joined := by decide

theorem cubicSf3_joined : cubicSf3.Joined := by decide

theorem cubicBSpline_FR {α : ℝ} (hα : α ≠ 0) :
    cubicBSpline.FR α = ((1 - (exp (α * I))⁻¹) / (α * I)) ^ 4 := by
  have h : (α * I : ℂ) ≠ 0 := mul_ne_zero (ofReal_ne_zero.mpr hα) I_ne_zero
  have hz : exp (α * I) ≠ 0 := Complex.exp_ne_zero _
  have hm : cubicBSpline.m = 4 := rfl
  rw [PwKernel.FR, hm]
  simp only [PwKernel.S, sum_range_succ, sum_range_zero, exp_shift, mom_succ_eq hα,
    mom_zero_eq hα]
  simp [PwKernel.c, cubicBSpline]
  field_simp
  ring

/-- Closed form of the `CubicSf3` response in terms of `w = e^{iα/2}`. -/
theorem cubicSf3_FR_exp {α : ℝ} (hα : α ≠ 0) :
    cubicSf3.FR α = (exp (α / 2 * I))⁻¹ ^ 6 *
      (((exp (α / 2 * I) - (exp (α / 2 * I))⁻¹) / (α * I)) ^ 3 *
        (((exp (α / 2 * I) + (exp (α / 2 * I))⁻¹) / 2) *
            (1 - 12 * (exp (α / 2 * I) - (exp (α / 2 * I))⁻¹) ^ 2) +
          ((exp (α / 2 * I) - (exp (α / 2 * I))⁻¹) / (α * I)) *
            (63 - 3 / 4 * (exp (α / 2 * I) - (exp (α / 2 * I))⁻¹) ^ 2)) / 64) := by
  have h : (α * I : ℂ) ≠ 0 := mul_ne_zero (ofReal_ne_zero.mpr hα) I_ne_zero
  have hw : exp (α / 2 * I) ≠ 0 := Complex.exp_ne_zero _
  have hz : exp (α * I) = exp (α / 2 * I) ^ 2 := by
    rw [← Complex.exp_nat_mul]; push_cast; ring_nf
  have hm : cubicSf3.m = 6 := rfl
  rw [PwKernel.FR, hm]
  simp only [PwKernel.S, sum_range_succ, sum_range_zero, exp_shift, mom_succ_eq hα,
    mom_zero_eq hα]
  simp [PwKernel.c, cubicSf3]
  rw [hz]
  field_simp
  ring

/-- The `CubicSf3` response in real form: with `x = α/2 = πf`, `s = sin x`, `c = cos x`,
`K̂ = e^{−3iα} (s/x)³ (c (1 + 48 s²) + (s/x)(63 + 3 s²)) / 64`. -/
theorem cubicSf3_FR {α : ℝ} (hα : α ≠ 0) :
    cubicSf3.FR α = exp (((-3 * α : ℝ) : ℂ) * I) *
      (((Real.sin (α / 2) / (α / 2)) ^ 3 *
        (Real.cos (α / 2) * (1 + 48 * Real.sin (α / 2) ^ 2) +
          Real.sin (α / 2) / (α / 2) * (63 + 3 * Real.sin (α / 2) ^ 2)) / 64 : ℝ) : ℂ) := by
  rw [cubicSf3_FR_exp hα]
  have hw : exp (((α / 2 : ℝ) : ℂ) * I) = Complex.cos (α / 2 : ℝ) + Complex.sin (α / 2 : ℝ) * I :=
    (Complex.cos_add_sin_I _).symm
  have hwi : (exp (((α / 2 : ℝ) : ℂ) * I))⁻¹ =
      Complex.cos (α / 2 : ℝ) - Complex.sin (α / 2 : ℝ) * I := by
    rw [← Complex.exp_neg, ← neg_mul, ← Complex.cos_sub_sin_I]
  have h6 : exp (((-3 * α : ℝ) : ℂ) * I) = (exp (((α / 2 : ℝ) : ℂ) * I))⁻¹ ^ 6 := by
    rw [← Complex.exp_neg, ← Complex.exp_nat_mul]; push_cast; ring_nf
  have hα2 : ((α / 2 : ℝ) : ℂ) = (α : ℂ) / 2 := by push_cast; ring
  rw [h6]
  rw [hα2] at hw hwi
  have hα' : (α : ℂ) ≠ 0 := ofReal_ne_zero.mpr hα
  push_cast
  rw [hwi, hw]
  set cc := Complex.cos (α / 2)
  set ss := Complex.sin (α / 2)
  have h1 : cc + ss * I - (cc - ss * I) = 2 * ss * I := by ring
  have h2 : cc + ss * I + (cc - ss * I) = 2 * cc := by ring
  have h3 : 2 * ss * I / (α * I) = 2 * ss / α := by field_simp
  have h4 : (2 * ss * I) ^ 2 = -(4 * ss ^ 2) := by rw [mul_pow, I_sq]; ring
  rw [h1, h2, h3, h4]
  field_simp
  ring

/-! ### DC gain and the `sinc` forms -/

theorem mom_at_zero (i : ℕ) : mom i 0 = 1 / (i + 1) := by
  simp only [mom, ofReal_zero, zero_mul, Complex.exp_zero, mul_one]
  have : ∫ u in (0 : ℝ)..1, (u : ℂ) ^ i = ((∫ u in (0 : ℝ)..1, u ^ i : ℝ) : ℂ) := by
    rw [← intervalIntegral.integral_ofReal]; push_cast; rfl
  rw [this, integral_pow]
  push_cast; simp

theorem quadraticBSpline_FR_zero : quadraticBSpline.FR 0 = 1 := by
  have hm : quadraticBSpline.m = 3 := rfl
  rw [PwKernel.FR, hm]
  simp only [PwKernel.S, sum_range_succ, sum_range_zero, mom_at_zero]
  simp [PwKernel.c, quadraticBSpline]
  norm_num

theorem cubicBSpline_FR_zero : cubicBSpline.FR 0 = 1 := by
  have hm : cubicBSpline.m = 4 := rfl
  rw [PwKernel.FR, hm]
  simp only [PwKernel.S, sum_range_succ, sum_range_zero, mom_at_zero]
  simp [PwKernel.c, cubicBSpline]
  norm_num

theorem cubicSf3_FR_zero : cubicSf3.FR 0 = 1 := by
  have hm : cubicSf3.m = 6 := rfl
  rw [PwKernel.FR, hm]
  simp only [PwKernel.S, sum_range_succ, sum_range_zero, mom_at_zero]
  simp [PwKernel.c, cubicSf3]
  norm_num

/-- The unit box's response in `sinc` form: `(1 − e^{−iα}) / (iα) = e^{−iα/2} sinc(α/2)`. -/
theorem box_eq_sinc {α : ℝ} (hα : α ≠ 0) :
    (1 - (exp (α * I))⁻¹) / (α * I) = exp (-((α / 2 : ℝ) : ℂ) * I) * (Real.sinc (α / 2) : ℂ) := by
  have hx : α / 2 ≠ 0 := div_ne_zero hα two_ne_zero
  rw [Real.sinc_of_ne_zero hx]
  have hz : (exp (α * I))⁻¹ = exp (-((α / 2 : ℝ) : ℂ) * I) ^ 2 := by
    rw [← Complex.exp_neg, ← Complex.exp_nat_mul]; push_cast; ring_nf
  rw [hz, ← Complex.cos_sub_sin_I]
  have hα' : (α : ℂ) ≠ 0 := ofReal_ne_zero.mpr hα
  have hcs := Complex.cos_sq_add_sin_sq ((α / 2 : ℝ) : ℂ)
  push_cast at hcs ⊢
  field_simp
  linear_combination (-1 : ℂ) * hcs + Complex.sin (α / 2) ^ 2 * I_sq

/-- **`QuadraticBSpline` is `sinc³`**: `K̂(f) = (e^{−iπf} sinc(πf))³`. -/
theorem quadraticBSpline_freqResp (f : ℝ) :
    quadraticBSpline.freqResp f = (exp (-((π * f : ℝ) : ℂ) * I) * (Real.sinc (π * f) : ℂ)) ^ 3 := by
  rw [PwKernel.freqResp_eq]
  rcases eq_or_ne f 0 with rfl | hf
  · simp [quadraticBSpline_FR_zero]
  · have hα : 2 * π * f ≠ 0 := by positivity
    have e : 2 * π * f / 2 = π * f := by ring
    rw [quadraticBSpline_FR hα, box_eq_sinc hα, e]

/-- **`CubicBSpline` is `sinc⁴`**: `K̂(f) = (e^{−iπf} sinc(πf))⁴`. -/
theorem cubicBSpline_freqResp (f : ℝ) :
    cubicBSpline.freqResp f = (exp (-((π * f : ℝ) : ℂ) * I) * (Real.sinc (π * f) : ℂ)) ^ 4 := by
  rw [PwKernel.freqResp_eq]
  rcases eq_or_ne f 0 with rfl | hf
  · simp [cubicBSpline_FR_zero]
  · have hα : 2 * π * f ≠ 0 := by positivity
    have e : 2 * π * f / 2 = π * f := by ring
    rw [cubicBSpline_FR hα, box_eq_sinc hα, e]

/-- **`CubicSf3` closed form**: for `f ≠ 0`, with `x = πf`, `s = sin x`, `c = cos x`,
`K̂(f) = e^{−6πif} (s/x)³ (c (1 + 48 s²) + (s/x)(63 + 3 s²)) / 64`; `K̂(0) = 1`. -/
theorem cubicSf3_freqResp {f : ℝ} (hf : f ≠ 0) :
    cubicSf3.freqResp f = exp (((-6 * π * f : ℝ) : ℂ) * I) *
      (((Real.sin (π * f) / (π * f)) ^ 3 *
        (Real.cos (π * f) * (1 + 48 * Real.sin (π * f) ^ 2) +
          Real.sin (π * f) / (π * f) * (63 + 3 * Real.sin (π * f) ^ 2)) / 64 : ℝ) : ℂ) := by
  have hα : 2 * π * f ≠ 0 := by positivity
  rw [PwKernel.freqResp_eq, cubicSf3_FR hα]
  have e1 : -3 * (2 * π * f) = -6 * π * f := by ring
  have e2 : 2 * π * f / 2 = π * f := by ring
  rw [e1, e2]

theorem quadraticBSpline_freqResp_zero : quadraticBSpline.freqResp 0 = 1 := by
  rw [PwKernel.freqResp_eq, mul_zero]; exact quadraticBSpline_FR_zero

theorem cubicBSpline_freqResp_zero : cubicBSpline.freqResp 0 = 1 := by
  rw [PwKernel.freqResp_eq, mul_zero]; exact cubicBSpline_FR_zero

theorem cubicSf3_freqResp_zero : cubicSf3.freqResp 0 = 1 := by
  rw [PwKernel.freqResp_eq, mul_zero]; exact cubicSf3_FR_zero

/-! ### Envelopes -/

theorem norm_box_le {α : ℝ} (hα : α ≠ 0) :
    ‖(1 - (exp (α * I))⁻¹) / (α * I)‖ ≤ 2 / |α| := by
  rw [norm_div, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
  gcongr
  calc ‖1 - (exp (α * I))⁻¹‖ ≤ ‖(1 : ℂ)‖ + ‖(exp (α * I))⁻¹‖ := norm_sub_le _ _
    _ = 2 := by rw [norm_inv, norm_exp_ofReal_mul_I]; norm_num

theorem quadraticBSpline_norm_FR_le {α : ℝ} (hα : α ≠ 0) :
    ‖quadraticBSpline.FR α‖ ≤ (2 / |α|) ^ 3 := by
  rw [quadraticBSpline_FR hα, norm_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (norm_box_le hα) 3

theorem cubicBSpline_norm_FR_le {α : ℝ} (hα : α ≠ 0) :
    ‖cubicBSpline.FR α‖ ≤ (2 / |α|) ^ 4 := by
  rw [cubicBSpline_FR hα, norm_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (norm_box_le hα) 4

theorem sf3_envelope_piece (y a b : ℝ) (ha : a ≤ y) (hb : y ≤ b) (ha0 : 0 ≤ a)
    (hC : b ^ 3 * (1 + 48 * b) ^ 2 * (1 - a) ≤ (13 : ℝ) ^ 2) :
    y ^ 3 * (1 + 48 * y) ^ 2 * (1 - y) ≤ (13 : ℝ) ^ 2 := by
  have h0 : 0 ≤ y := ha0.trans ha
  have hb0 : 0 ≤ b := h0.trans hb
  rcases le_or_gt y 1 with hy1 | hy1
  · have e1 : y ^ 3 ≤ b ^ 3 := pow_le_pow_left₀ h0 hb 3
    have e2 : (1 + 48 * y) ^ 2 ≤ (1 + 48 * b) ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith) 2
    have e3 : 1 - y ≤ 1 - a := by linarith
    calc y ^ 3 * (1 + 48 * y) ^ 2 * (1 - y) ≤ b ^ 3 * (1 + 48 * b) ^ 2 * (1 - a) :=
          mul_le_mul (mul_le_mul e1 e2 (by positivity) (by positivity)) e3 (by linarith)
            (by positivity)
      _ ≤ _ := hC
  · have : y ^ 3 * (1 + 48 * y) ^ 2 * (1 - y) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
    linarith

/-- `y³ (1 + 48 y)² (1 − y) ≤ 13²` for `y ≥ 0` (true maximum ≈ 12.7334²). -/
theorem sf3_envelope_poly (y : ℝ) (h0 : 0 ≤ y) :
    y ^ 3 * (1 + 48 * y) ^ 2 * (1 - y) ≤ (13 : ℝ) ^ 2 := by
  rcases le_or_gt y 0.584 with hp0 | hp0
  · exact sf3_envelope_piece y 0 0.584 h0 hp0 le_rfl (by norm_num)
  rcases le_or_gt y 0.698 with hp1 | hp1
  · exact sf3_envelope_piece y 0.584 0.698 hp0.le hp1 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.745 with hp2 | hp2
  · exact sf3_envelope_piece y 0.698 0.745 hp1.le hp2 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.771 with hp3 | hp3
  · exact sf3_envelope_piece y 0.745 0.771 hp2.le hp3 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.788 with hp4 | hp4
  · exact sf3_envelope_piece y 0.771 0.788 hp3.le hp4 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.8 with hp5 | hp5
  · exact sf3_envelope_piece y 0.788 0.8 hp4.le hp5 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.809 with hp6 | hp6
  · exact sf3_envelope_piece y 0.8 0.809 hp5.le hp6 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.817 with hp7 | hp7
  · exact sf3_envelope_piece y 0.809 0.817 hp6.le hp7 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.824 with hp8 | hp8
  · exact sf3_envelope_piece y 0.817 0.824 hp7.le hp8 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.831 with hp9 | hp9
  · exact sf3_envelope_piece y 0.824 0.831 hp8.le hp9 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.837 with hp10 | hp10
  · exact sf3_envelope_piece y 0.831 0.837 hp9.le hp10 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.844 with hp11 | hp11
  · exact sf3_envelope_piece y 0.837 0.844 hp10.le hp11 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.851 with hp12 | hp12
  · exact sf3_envelope_piece y 0.844 0.851 hp11.le hp12 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.859 with hp13 | hp13
  · exact sf3_envelope_piece y 0.851 0.859 hp12.le hp13 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.869 with hp14 | hp14
  · exact sf3_envelope_piece y 0.859 0.869 hp13.le hp14 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.882 with hp15 | hp15
  · exact sf3_envelope_piece y 0.869 0.882 hp14.le hp15 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.901 with hp16 | hp16
  · exact sf3_envelope_piece y 0.882 0.901 hp15.le hp16 (by norm_num) (by norm_num)
  rcases le_or_gt y 0.933 with hp17 | hp17
  · exact sf3_envelope_piece y 0.901 0.933 hp16.le hp17 (by norm_num) (by norm_num)
  rcases le_or_gt y 1 with hp18 | hp18
  · exact sf3_envelope_piece y 0.933 1 hp17.le hp18 (by norm_num) (by norm_num)
  have : y ^ 3 * (1 + 48 * y) ^ 2 * (1 - y) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  linarith

theorem sf3_envelope_trig (x : ℝ) :
    |Real.sin x ^ 3 * Real.cos x * (1 + 48 * Real.sin x ^ 2)| ≤ 13 := by
  have hsq : (Real.sin x ^ 3 * Real.cos x * (1 + 48 * Real.sin x ^ 2)) ^ 2 ≤ 13 ^ 2 := by
    have := sf3_envelope_poly (Real.sin x ^ 2) (sq_nonneg _)
    have hc : Real.cos x ^ 2 = 1 - Real.sin x ^ 2 := by rw [← Real.sin_sq_add_cos_sq x]; ring
    calc (Real.sin x ^ 3 * Real.cos x * (1 + 48 * Real.sin x ^ 2)) ^ 2
        = (Real.sin x ^ 2) ^ 3 * (1 + 48 * Real.sin x ^ 2) ^ 2 * Real.cos x ^ 2 := by ring
      _ ≤ 13 ^ 2 := by rw [hc]; exact this
  exact abs_le_of_sq_le_sq' hsq (by norm_num) |> fun h => abs_le.mpr h

/-- Envelope of the `CubicSf3` response: with `x = α/2 = πf`,
`|K̂| ≤ (13 + 66/|x|) / (64 |x|³)`. -/
theorem cubicSf3_norm_FR_le {α : ℝ} (hα : α ≠ 0) :
    ‖cubicSf3.FR α‖ ≤ (13 + 66 / |α / 2|) / (64 * |α / 2| ^ 3) := by
  have hx : α / 2 ≠ 0 := div_ne_zero hα two_ne_zero
  have hxa : 0 < |α / 2| := abs_pos.mpr hx
  rw [cubicSf3_FR hα, norm_mul, norm_exp_ofReal_mul_I, one_mul,
    Complex.norm_real, Real.norm_eq_abs]
  set x := α / 2
  set s := Real.sin x
  set c := Real.cos x
  have hs : |s| ≤ 1 := Real.abs_sin_le_one x
  have hs2 : s ^ 2 ≤ 1 := by nlinarith [abs_nonneg s, sq_abs s]
  have e1 := sf3_envelope_trig x
  have e2 : |s ^ 4 * (63 + 3 * s ^ 2)| ≤ 66 := by
    rw [abs_of_nonneg (by positivity)]
    have : s ^ 4 ≤ 1 := by nlinarith [sq_nonneg s]
    nlinarith [sq_nonneg s, pow_nonneg (sq_nonneg s) 2]
  have hR : (s / x) ^ 3 * (c * (1 + 48 * s ^ 2) + s / x * (63 + 3 * s ^ 2)) / 64 =
      (s ^ 3 * c * (1 + 48 * s ^ 2) + s ^ 4 * (63 + 3 * s ^ 2) / x) / (64 * x ^ 3) := by
    field_simp
  rw [hR, abs_div, abs_mul, abs_pow, abs_of_pos (by norm_num : (0 : ℝ) < 64)]
  gcongr
  calc |s ^ 3 * c * (1 + 48 * s ^ 2) + s ^ 4 * (63 + 3 * s ^ 2) / x|
      ≤ |s ^ 3 * c * (1 + 48 * s ^ 2)| + |s ^ 4 * (63 + 3 * s ^ 2) / x| := abs_add_le _ _
    _ ≤ 13 + 66 / |x| := by
        rw [abs_div]
        gcongr

end BlueboxAlias

end
