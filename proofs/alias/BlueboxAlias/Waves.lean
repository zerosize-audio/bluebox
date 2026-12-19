module

public import BlueboxAlias.Corollaries

/-!
# Waveforms built from sawtooth edges: pulse, static PWM, saw/pulse mixes

Any periodic waveform `w(θ) = ∑ⱼ aⱼ saw(θ − φⱼ)` (finitely many edges) has the same alias
structure as the sawtooth, by linearity: its aliased component is at most `∑ⱼ |aⱼ|` times the
sawtooth bound. The pulse of duty `D` is `saw(θ − D) − saw(θ) + (2D − 1)`, so its aliased
component is at most twice the sawtooth bound (`pulse_alias_le`). Waveforms whose ramps are not
linear in phase (wave-shaped, analog-model) are not covered here.
-/

@[expose] public section

open Complex Real MeasureTheory Finset

namespace BlueboxAlias

/-- Unit-peak pulse of duty `D`: `+1` while `fract θ < D`, `−1` after. -/
noncomputable def pulse (D θ : ℝ) : ℝ := if Int.fract θ < D then 1 else -1

theorem pulse_eq {D : ℝ} (hD0 : 0 < D) (hD1 : D < 1) (θ : ℝ) :
    pulse D θ = saw (θ - D) - saw θ + (2 * D - 1) := by
  have h0 := Int.fract_nonneg θ
  have h1 := Int.fract_lt_one θ
  unfold pulse saw
  split_ifs with h
  · have : Int.fract (θ - D) = Int.fract θ - D + 1 := by
      rw [Int.fract_eq_iff]
      refine ⟨by linarith, by linarith, ⌊θ⌋ - 1, ?_⟩
      rw [Int.fract]; push_cast; ring
    rw [this]; ring
  · have : Int.fract (θ - D) = Int.fract θ - D := by
      rw [Int.fract_eq_iff]
      refine ⟨by linarith, by linarith, ⌊θ⌋, ?_⟩
      rw [Int.fract]; ring
    rw [this]; ring

namespace PwKernel
variable (k : PwKernel)

theorem integrable_kernel : Integrable k.kernel :=
  integrable_finsetSum _ fun d _ => (integrable_indicator_iff measurableSet_Ioc).mpr
    ((k.continuous_piece d).integrableOn_Icc.mono_set Set.Ioc_subset_Icc_self)

theorem integrable_saw_mul_kernel (r x : ℝ) : Integrable fun s => saw (x - r * s) * k.kernel s :=
  k.integrable_kernel.bdd_mul (c := 1) (measurable_saw.comp (by fun_prop)).aestronglyMeasurable
    (ae_of_all _ fun s => by simpa [Real.norm_eq_abs] using abs_saw_le _)

/-- Unit DC gain gives `∫ K = 1`. -/
theorem integral_kernel (h : k.freqResp 0 = 1) : ∫ s, k.kernel s = 1 := by
  rw [freqResp, Real.fourier_real_eq_integral_exp_smul] at h
  simp only [mul_zero, zero_mul, ofReal_zero, Complex.exp_zero, one_smul] at h
  rw [integral_complex_ofReal] at h
  exact_mod_cast h

theorem integrable_comb_mul_kernel {ι : Type*} (s : Finset ι) (a φ : ι → ℝ) (r x : ℝ) :
    Integrable fun t => (∑ j ∈ s, a j * saw (x - r * t - φ j)) * k.kernel t := by
  simp_rw [sum_mul]
  exact integrable_finsetSum _ fun j _ =>
    ((k.integrable_saw_mul_kernel r (x - φ j)).const_mul (a j)).congr (ae_of_all _ fun t => by
      simp only; rw [show x - φ j - r * t = x - r * t - φ j by ring]; ring)

/-- Kernel output for `w(θ) = ∑ⱼ aⱼ saw(θ − φⱼ)`. -/
noncomputable def combOut {ι : Type*} (s : Finset ι) (a φ : ι → ℝ) (r x : ℝ) : ℝ :=
  ∫ t, (∑ j ∈ s, a j * saw (x - r * t - φ j)) * k.kernel t

theorem combOut_eq {ι : Type*} (s : Finset ι) (a φ : ι → ℝ) (r x : ℝ) :
    k.combOut s a φ r x = ∑ j ∈ s, a j * k.sawOut r (x - φ j) := by
  rw [combOut]
  simp_rw [sum_mul]
  rw [integral_finsetSum _ fun j _ =>
    ((k.integrable_saw_mul_kernel r (x - φ j)).const_mul (a j)).congr (ae_of_all _ fun t => by
      simp only; rw [show x - φ j - r * t = x - r * t - φ j by ring]; ring)]
  refine sum_congr rfl fun j _ => ?_
  rw [sawOut, ← integral_const_mul]
  congr 1; ext t; rw [show x - r * t - φ j = x - φ j - r * t by ring]; ring

/-- **Edge combinations.** If every sawtooth output is within `B` of its in-band reference,
the combination's output is within `(∑ⱼ |aⱼ|) B` of the combination of references. -/
theorem comb_alias_le {ι : Type*} (s : Finset ι) (a φ : ι → ℝ) (r x : ℝ) (K : ℕ) (B : ℝ)
    (hsaw : ∀ y, ‖(k.sawOut r y : ℂ) - k.inband r y K‖ ≤ B) :
    ‖(k.combOut s a φ r x : ℂ) - ∑ j ∈ s, (a j : ℂ) * k.inband r (x - φ j) K‖ ≤
      (∑ j ∈ s, |a j|) * B := by
  rw [k.combOut_eq]
  push_cast
  rw [← sum_sub_distrib, sum_mul]
  refine (norm_sum_le _ _).trans (sum_le_sum fun j _ => ?_)
  rw [← mul_sub, norm_mul, Complex.norm_real, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (hsaw _) (abs_nonneg _)

/-- Kernel output for the pulse of duty `D`. -/
noncomputable def pulseOut (D r x : ℝ) : ℝ := ∫ t, pulse D (x - r * t) * k.kernel t

/-- **Pulse / static PWM.** For a unit-DC-gain kernel and duty `0 < D < 1`, the pulse output's
aliased component is at most twice the sawtooth bound `B`. -/
theorem pulse_alias_le (h0 : k.freqResp 0 = 1) {D : ℝ} (hD0 : 0 < D) (hD1 : D < 1)
    (r x : ℝ) (K : ℕ) (B : ℝ) (hsaw : ∀ y, ‖(k.sawOut r y : ℂ) - k.inband r y K‖ ≤ B) :
    ‖(k.pulseOut D r x : ℂ) -
        (k.inband r (x - D) K - k.inband r x K + (2 * D - 1 : ℝ))‖ ≤ 2 * B := by
  have hp : k.pulseOut D r x =
      k.combOut (Finset.univ : Finset (Fin 2)) ![1, -1] ![D, 0] r x + (2 * D - 1) := by
    rw [pulseOut, combOut]
    simp_rw [pulse_eq hD0 hD1]
    rw [show (fun t => (saw (x - r * t - D) - saw (x - r * t) + (2 * D - 1)) * k.kernel t) =
        fun t => (∑ j : Fin 2,
            (![1, -1] : Fin 2 → ℝ) j * saw (x - r * t - (![D, 0] : Fin 2 → ℝ) j)) *
          k.kernel t + (2 * D - 1) * k.kernel t by
      ext t; simp [Fin.sum_univ_two]; ring]
    rw [integral_add (k.integrable_comb_mul_kernel _ _ _ r x)
      (k.integrable_kernel.const_mul _), integral_const_mul, k.integral_kernel h0, mul_one]
  have hb := k.comb_alias_le (Finset.univ : Finset (Fin 2)) ![1, -1] ![D, 0] r x K B hsaw
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    abs_one, abs_neg, sub_zero] at hb
  rw [hp]
  push_cast at hb ⊢
  convert hb using 2 <;> ring

end PwKernel

/-- **Pulse / static PWM through `CubicSf3`.** For `0 < r < 1`, duty `0 < D < 1`, every output
sample: the aliased component is at most twice the sawtooth headline bound. -/
theorem cubicSf3_pulse_alias_le {r : ℝ} (hr : 0 < r) (hr1 : r < 1) {D : ℝ} (hD0 : 0 < D)
    (hD1 : D < 1) (x : ℝ) :
    ‖(cubicSf3.pulseOut D r x : ℂ) -
        (cubicSf3.inband r (x - D) (nyq r) - cubicSf3.inband r x (nyq r) + (2 * D - 1 : ℝ))‖ ≤
      2 * (13 / (12 * π ^ 4 * (1 - r) ^ 3) + 33 / (4 * π ^ 5 * (1 - r) ^ 4)) :=
  cubicSf3.pulse_alias_le cubicSf3_freqResp_zero hD0 hD1 r x (nyq r) _
    fun y => cubicSf3_aliasErr_le hr hr1 y

end BlueboxAlias

end
