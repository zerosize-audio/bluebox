module

public import BlueboxAlias.Kernel
public import Mathlib.MeasureTheory.Integral.DivergenceTheorem
public import Mathlib.MeasureTheory.Integral.DominatedConvergence
public import Mathlib.Analysis.PSeries

/-!
# The kernel-filtered sawtooth as a Fourier series

For a joined (continuous) kernel `K` and a sawtooth of frequency `r` (cycles per kernel sample),
the filtered output `∫ saw(x − r s) K(s) ds` equals `∑_{n ∈ ℤ} (i / πn) · K̂(n r) · e^{2πinx}`.
This is the exact sum of every harmonic `n` of the sawtooth (coefficient `i / πn`) weighted by
the kernel's frequency response at `n r`; it converges absolutely. The proof integrates by parts
against the periodised Bernoulli polynomial `B₂`, whose Fourier series is absolutely convergent.
-/

@[expose] public section

open Complex Real MeasureTheory Finset

namespace BlueboxAlias

theorem intervalIntegrable_saw_comp (a b x r : ℝ) :
    IntervalIntegrable (fun u => saw (x + r * u)) volume a b := by
  rw [intervalIntegrable_iff]
  exact Measure.integrableOn_of_bounded (M := 1)
    (lt_of_le_of_lt (measure_mono Set.uIoc_subset_uIcc) isCompact_uIcc.measure_lt_top).ne
    (measurable_saw.comp (by fun_prop)).aestronglyMeasurable
    (ae_of_all _ fun u => by simpa [Real.norm_eq_abs] using abs_saw_le _)

theorem intervalIntegrable_saw_comp_complex (a b x r : ℝ) :
    IntervalIntegrable (fun u => (saw (x + r * u) : ℂ)) volume a b := by
  rw [intervalIntegrable_iff]
  exact Measure.integrableOn_of_bounded (M := 1)
    (lt_of_le_of_lt (measure_mono Set.uIoc_subset_uIcc) isCompact_uIcc.measure_lt_top).ne
    (Complex.measurable_ofReal.comp (measurable_saw.comp (by fun_prop))).aestronglyMeasurable
    (ae_of_all _ fun u => by simpa using abs_saw_le _)

namespace PwKernel
variable (k : PwKernel)

/-- The kernel applied to a sawtooth of frequency `r` (cycles per sample):
`∫ saw(x − r s) K(s) ds`. For the waveform `w(t) = saw(r t + φ)` this is output sample `n` with
`x = r (n + 1) + φ` (`Bridge.lean`). -/
noncomputable def sawOut (r x : ℝ) : ℝ := ∫ s, saw (x - r * s) * k.kernel s

/-- Integration by parts on one piece. -/
theorem ibp_piece (d : ℕ) {r : ℝ} (hr : r ≠ 0) (x : ℝ) :
    r * ∫ u in (0 : ℝ)..1, saw (x - r * (d + 1 - u)) * k.P d u =
      bper (x - r * d) * k.P d 1 - bper (x - r * (d + 1)) * k.P d 0 -
        ∫ u in (0 : ℝ)..1, bper (x - r * (d + 1 - u)) * k.dP d u := by
  have hθ' : ∀ u : ℝ, HasDerivAt (fun v : ℝ => x - r * (d + 1 - v)) r u := by
    intro u
    have := ((hasDerivAt_id u).const_sub ((d : ℝ) + 1)).const_mul r |>.const_sub x
    simpa using this
  have hsaw : IntervalIntegrable (fun u => saw (x - r * (d + 1 - u))) volume 0 1 := by
    have := intervalIntegrable_saw_comp 0 1 (x - r * (d + 1)) r
    exact this.congr fun u _ => by congr 1; ring
  have hc : Continuous fun u => bper (x - r * (d + 1 - u)) * k.dP d u := by
    have := continuous_bper; have := k.continuous_dP d; fun_prop
  have key := integral_eq_of_hasDerivAt_off_countable_of_le
    (fun u => bper (x - r * (d + 1 - u)) * k.P d u)
    (fun u => r * (saw (x - r * (d + 1 - u)) * k.P d u) +
      bper (x - r * (d + 1 - u)) * k.dP d u)
    zero_le_one (Set.countable_range fun z : ℤ => ((z : ℝ) - x + r * (d + 1)) / r)
    ((continuous_bper.comp (by fun_prop)).mul (k.continuous_P d)).continuousOn
    (fun u hu => by
      have hz : ∀ z : ℤ, x - r * (d + 1 - u) ≠ z := by
        intro z hz
        apply hu.2
        refine ⟨z, ?_⟩
        field_simp
        linarith
      have := ((hasDerivAt_bper hz).comp u (hθ' u)).mul (k.hasDerivAt_P d u)
      exact this.congr_deriv (by simp only [Function.comp_apply]; ring))
    ((((hsaw.mul_continuousOn (k.continuous_P d).continuousOn)).const_mul r).add
      (hc.intervalIntegrable 0 1))
  rw [intervalIntegral.integral_add
      (((hsaw.mul_continuousOn (k.continuous_P d).continuousOn)).const_mul r)
      (hc.intervalIntegrable 0 1), intervalIntegral.integral_const_mul] at key
  simp only [sub_zero, add_sub_cancel_right] at key
  linarith

/-- Fourier expansion of the integrated-by-parts piece. -/
theorem hasSum_bper_piece (d : ℕ) (r x : ℝ) :
    HasSum (fun n : ℤ => (1 / (2 * π ^ 2) : ℂ) * (1 / (n : ℂ) ^ 2) *
        ∫ u in (0 : ℝ)..1, exp (2 * π * n * ((x - r * (d + 1 - u) : ℝ) : ℂ) * I) * (k.dP d u : ℂ))
      ((∫ u in (0 : ℝ)..1, bper (x - r * (d + 1 - u)) * k.dP d u : ℝ) : ℂ) := by
  rw [← intervalIntegral.integral_ofReal]
  simp_rw [← intervalIntegral.integral_const_mul]
  have hsum : Summable fun n : ℤ => 1 / (n : ℝ) ^ 2 :=
    Real.summable_one_div_int_pow.mpr one_lt_two
  refine intervalIntegral.hasSum_integral_of_dominated_convergence
    (fun n u => 1 / (2 * π ^ 2) * (1 / (n : ℝ) ^ 2) * |k.dP d u|)
    (fun n => by
      have := k.continuous_dP d
      exact (by fun_prop : Continuous fun u : ℝ => (1 / (2 * π ^ 2) : ℂ) * (1 / (n : ℂ) ^ 2) *
        (exp (2 * π * n * ((x - r * (d + 1 - u) : ℝ) : ℂ) * I) *
          (k.dP d u : ℂ))).aestronglyMeasurable)
    (fun n => ae_of_all _ fun u _ => ?_)
    (ae_of_all _ fun u _ => (hsum.mul_left _).mul_right _)
    ?_
    (ae_of_all _ fun u _ => ?_)
  · have he : exp (2 * π * n * ((x - r * (d + 1 - u) : ℝ) : ℂ) * I) =
        exp (((2 * π * n * (x - r * (d + 1 - u)) : ℝ) : ℂ) * I) := by push_cast; ring_nf
    rw [he, norm_mul, norm_mul, norm_mul, norm_exp_ofReal_mul_I]
    have h1 : ‖(1 / (2 * π ^ 2) : ℂ)‖ = 1 / (2 * π ^ 2) := by
      rw [show (1 / (2 * π ^ 2) : ℂ) = ((1 / (2 * π ^ 2) : ℝ) : ℂ) by push_cast; rfl,
        Complex.norm_real, Real.norm_eq_abs, abs_of_pos (by positivity)]
    have h2 : ‖(1 / (n : ℂ) ^ 2)‖ = 1 / (n : ℝ) ^ 2 := by
      rw [norm_div, norm_one, norm_pow, Complex.norm_intCast, sq_abs]
    rw [h1, h2, Complex.norm_real, Real.norm_eq_abs, one_mul]
  · have : (fun u => ∑' n : ℤ, 1 / (2 * π ^ 2) * (1 / (n : ℝ) ^ 2) * |k.dP d u|) =
        fun u => (∑' n : ℤ, 1 / (2 * π ^ 2) * (1 / (n : ℝ) ^ 2)) * |k.dP d u| := by
      ext u; rw [tsum_mul_right]
    rw [this]
    have := k.continuous_dP d
    exact (by fun_prop : Continuous fun u => (∑' n : ℤ, 1 / (2 * π ^ 2) * (1 / (n : ℝ) ^ 2)) *
      |k.dP d u|).intervalIntegrable 0 1
  · have := (hasSum_bper (x - r * (d + 1 - u))).mul_right (k.dP d u : ℂ)
    push_cast at this ⊢
    simpa [mul_assoc] using this

theorem integral_exp_dP (d : ℕ) (n : ℤ) (r x : ℝ) :
    ∫ u in (0 : ℝ)..1, exp (2 * π * n * ((x - r * (d + 1 - u) : ℝ) : ℂ) * I) * (k.dP d u : ℂ) =
      exp (2 * π * n * x * I) * (exp (-(((2 * π * (n * r) : ℝ) : ℂ) * (d + 1)) * I) *
        k.D d (2 * π * (n * r))) := by
  have hpt : ∀ u : ℝ, exp (2 * π * n * ((x - r * (d + 1 - u) : ℝ) : ℂ) * I) * (k.dP d u : ℂ) =
      ∑ i ∈ range 4, exp (2 * π * n * x * I) *
        exp (-(((2 * π * (n * r) : ℝ) : ℂ) * (d + 1)) * I) * ((k.c d i : ℂ) * i) *
        ((u : ℂ) ^ (i - 1) * exp (((2 * π * (n * r) : ℝ) : ℂ) * u * I)) := by
    intro u
    have : exp (2 * π * n * ((x - r * (d + 1 - u) : ℝ) : ℂ) * I) =
        exp (2 * π * n * x * I) * exp (-(((2 * π * (n * r) : ℝ) : ℂ) * (d + 1)) * I) *
          exp (((2 * π * (n * r) : ℝ) : ℂ) * u * I) := by
      rw [← Complex.exp_add, ← Complex.exp_add]; push_cast; ring_nf
    rw [this]
    simp only [dP]
    push_cast
    simp only [Finset.mul_sum]
    refine sum_congr rfl fun i _ => ?_
    ring
  simp_rw [hpt]
  rw [intervalIntegral.integral_finsetSum
    (fun i _ => by apply Continuous.intervalIntegrable; fun_prop)]
  simp_rw [intervalIntegral.integral_const_mul]
  simp only [D, mul_sum, mom]
  refine sum_congr rfl fun i _ => ?_
  ring

/-- One piece: `αi · S_d = e^{iα} P_d(1) − P_d(0) − D_d` (integration by parts in closed form). -/
theorem S_rec (d : ℕ) (α : ℝ) :
    (α * I) * k.S d α = exp (α * I) * (∑ i ∈ range 4, (k.c d i : ℂ)) - k.c d 0 - k.D d α := by
  simp only [S, D, sum_range_succ, sum_range_zero]
  have h0 := mom_zero_rec α
  have h1 := mom_succ_rec 0 α
  have h2 := mom_succ_rec 1 α
  have h3 := mom_succ_rec 2 α
  push_cast at h1 h2 h3 ⊢
  linear_combination (k.c d 0 : ℂ) * h0 + (k.c d 1 : ℂ) * h1 + (k.c d 2 : ℂ) * h2 +
    (k.c d 3 : ℂ) * h3

/-- Summed over the pieces of a joined kernel, the boundary terms cancel: the transform of the
derivative is `−iα` times the transform. -/
theorem sum_D (hj : k.Joined) (α : ℝ) :
    ∑ d ∈ range k.m, exp (-(α * (d + 1)) * I) * k.D d α =
      -(α * I) * ∑ d ∈ range k.m, exp (-(α * (d + 1)) * I) * k.S d α := by
  set a : ℕ → ℂ := fun d => exp (-(α * d) * I) * ∑ i ∈ range 4, (k.c d i : ℂ)
  have hterm : ∀ d ∈ range k.m, exp (-(α * (d + 1)) * I) * ((α * I) * k.S d α) =
      (a d - a (d + 1)) - exp (-(α * (d + 1)) * I) * k.D d α := by
    intro d hd
    rw [k.S_rec d α]
    have hc : (k.c d 0 : ℂ) = ∑ i ∈ range 4, (k.c (d + 1) i : ℂ) := by
      exact_mod_cast hj.2 d (mem_range.mp hd)
    have he : exp (-(α * (d + 1)) * I) * exp (α * I) = exp (-(α * d) * I) := by
      rw [← Complex.exp_add]; ring_nf
    simp only [a]
    rw [hc]
    push_cast
    linear_combination (∑ i ∈ range 4, (k.c d i : ℂ)) * he
  have hsum := sum_congr rfl hterm
  rw [sum_sub_distrib, sum_range_sub'] at hsum
  have ha0 : a 0 = 0 := by
    simp only [a]
    have : (∑ i ∈ range 4, (k.c 0 i : ℂ)) = 0 := by exact_mod_cast hj.1
    rw [this, mul_zero]
  have ham : a k.m = 0 := by simp [a, k.c_of_le le_rfl]
  rw [ha0, ham, sub_zero, zero_sub] at hsum
  have h2 : ∑ d ∈ range k.m, exp (-(α * (d + 1)) * I) * ((α * I) * k.S d α) =
      (α * I) * ∑ d ∈ range k.m, exp (-(α * (d + 1)) * I) * k.S d α := by
    rw [mul_sum]; exact sum_congr rfl fun d _ => by ring
  rw [h2] at hsum
  linear_combination hsum

/-- **The filtered sawtooth as a Fourier series.** For a joined kernel and any frequency
`r > 0` (cycles per kernel sample) and position `x`, the kernel output
`∫ saw(x − r s) K(s) ds` is the absolutely convergent sum over all harmonics `n ≠ 0` of the
sawtooth coefficient `i / (πn)`, the kernel response `K̂(n r)`, and `e^{2πinx}`. -/
theorem hasSum_sawOut (hj : k.Joined) (hden : k.den ≠ 0) {r : ℝ} (hr : 0 < r) (x : ℝ) :
    HasSum (fun n : ℤ => I / (π * n) * k.freqResp (n * r) * exp (2 * π * n * x * I))
      (k.sawOut r x : ℂ) := by
  set J : ℕ → ℝ := fun d => ∫ u in (0 : ℝ)..1, saw (x - r * (d + 1 - u)) * k.P d u
  set Q : ℕ → ℝ := fun d => ∫ u in (0 : ℝ)..1, bper (x - r * (d + 1 - u)) * k.dP d u
  have hden' : (k.den : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hden
  -- step A: split into pieces
  have hA : k.sawOut r x = ∑ d ∈ range k.m, J d / k.den := by
    apply Complex.ofReal_injective
    rw [sawOut, ← integral_complex_ofReal]
    push_cast
    rw [k.integral_mul_kernel (fun s => (saw (x - r * s) : ℂ)) (fun d _ => by
      have := intervalIntegrable_saw_comp_complex (d : ℝ) (d + 1) x (-r)
      exact this.congr fun u _ => by simp only [neg_mul, ← sub_eq_add_neg])]
    refine sum_congr rfl fun d _ => ?_
    simp only [J]
    rw [← intervalIntegral.integral_ofReal, ← intervalIntegral.integral_div]
    congr 1; ext u; push_cast; ring_nf
  -- step B: integrate by parts; the boundary terms telescope
  have hB : r * k.den * k.sawOut r x = -∑ d ∈ range k.m, Q d := by
    rw [hA, mul_sum]
    have hterm : ∀ d ∈ range k.m, r * k.den * (J d / k.den) =
        (bper (x - r * d) * k.P d 1 - bper (x - r * ((d + 1 : ℕ) : ℝ)) * k.P (d + 1) 1) - Q d := by
      intro d hd
      have hP : k.P d 0 = k.P (d + 1) 1 := by
        rw [k.P_zero, k.P_one]; exact_mod_cast hj.2 d (mem_range.mp hd)
      have := k.ibp_piece d hr.ne' x
      rw [hP] at this
      simp only [J, Q]
      push_cast
      field_simp
      linarith
    rw [sum_congr rfl hterm, sum_sub_distrib,
      sum_range_sub' (fun d => bper (x - r * (d : ℝ)) * k.P d 1)]
    have h0 : k.P 0 1 = 0 := by rw [k.P_one]; exact_mod_cast hj.1
    have hm : k.P k.m 1 = 0 := by simp [k.P_one, k.c_of_le le_rfl]
    rw [h0, hm]; ring
  -- step C: expand every piece in the Fourier series of `bper`
  have hC := hasSum_sum (s := range k.m) fun d _ => k.hasSum_bper_piece d r x
  have hC' := hC.neg
  simp only [← Complex.ofReal_sum, ← Complex.ofReal_neg] at hC'
  -- step D: identify each term
  have hne : ((r * k.den : ℝ) : ℂ) ≠ 0 := by
    exact_mod_cast mul_ne_zero hr.ne' hden'
  rw [← hasSum_mul_left_iff hne]
  convert hC' using 1
  · ext n
    simp_rw [k.integral_exp_dP]
    rw [k.freqResp_eq, FR]
    rcases eq_or_ne n 0 with rfl | hn
    · simp
    · have hα := k.sum_D hj (2 * π * (n * r))
      have hpi : (π : ℂ) ≠ 0 := ofReal_ne_zero.mpr pi_ne_zero
      have hn' : (n : ℂ) ≠ 0 := Int.cast_ne_zero.mpr hn
      simp only [mul_assoc, ← Finset.mul_sum] at hα ⊢
      rw [hα]
      generalize (∑ d ∈ range k.m, exp (-(((2 * π * n * r : ℝ) : ℂ) * (d + 1)) * I) *
        k.S d (2 * π * n * r)) = T
      push_cast
      field_simp
  · rw [← Complex.ofReal_mul, hB]

end PwKernel
end BlueboxAlias

end
