module

public import Mathlib.NumberTheory.ZetaValues
public import Mathlib.Topology.Algebra.Order.Floor
public import Mathlib.MeasureTheory.Function.Floor

/-!
# The sawtooth and the periodised second Bernoulli polynomial

`saw θ = 2·fract θ − 1` is the unit-peak sawtooth. `bper θ = B₂(fract θ)` is continuous, its
derivative is `saw` away from the integers, and its Fourier series `∑ e^{2πinθ} / (2π²n²)`
converges absolutely (Mathlib, `ZetaValues`). Integrating by parts against `bper` is how the
(conditionally convergent) sawtooth series is handled.
-/

@[expose] public section

open Complex Real

namespace BlueboxAlias

/-- Unit-peak sawtooth `2·fract θ − 1`: the TZFM core ramp `fract θ` as `osc_a` reports it. -/
noncomputable def saw (θ : ℝ) : ℝ := 2 * Int.fract θ - 1

/-- Periodised second Bernoulli polynomial `B₂(fract θ)`, `B₂(x) = x² − x + 1/6`. -/
noncomputable def bper (θ : ℝ) : ℝ := bernoulliFun 2 (Int.fract θ)

theorem measurable_saw : Measurable saw := by
  unfold saw; fun_prop

theorem abs_saw_le (θ : ℝ) : |saw θ| ≤ 1 := by
  unfold saw
  have h0 := Int.fract_nonneg θ
  have h1 := Int.fract_lt_one θ
  rw [abs_le]; constructor <;> linarith

theorem continuous_bernoulliFun (k : ℕ) : Continuous (bernoulliFun k) :=
  continuous_iff_continuousAt.mpr fun x => (hasDerivAt_bernoulliFun k x).continuousAt

theorem continuous_bper : Continuous bper :=
  ContinuousOn.comp_fract'' (continuous_bernoulliFun 2).continuousOn
    (bernoulliFun_endpoints_eq_of_ne_one (by norm_num)).symm

theorem hasDerivAt_bper {x : ℝ} (hx : ∀ z : ℤ, x ≠ z) : HasDerivAt bper (saw x) x := by
  set N := ⌊x⌋
  have hN : (N : ℝ) < x := lt_of_le_of_ne (Int.floor_le x) (fun h => hx N h.symm)
  have hN1 : x < N + 1 := Int.lt_floor_add_one x
  have hev : (fun y => bernoulliFun 2 (y - N)) =ᶠ[nhds x] bper := by
    filter_upwards [Ioo_mem_nhds hN hN1] with y hy
    have : ⌊y⌋ = N := Int.floor_eq_iff.mpr ⟨hy.1.le, hy.2⟩
    simp [bper, Int.fract, this]
  have hd : HasDerivAt (fun y => bernoulliFun 2 (y - N)) (saw x) x := by
    refine ((hasDerivAt_bernoulliFun 2 (x - N)).comp_sub_const x (N : ℝ)).congr_deriv ?_
    simp only [saw, Int.fract, N, Nat.cast_ofNat, Nat.add_one_sub_one, bernoulliFun_one]
    ring
  exact hd.congr_of_eventuallyEq hev.symm

/-- Absolutely convergent Fourier series of `bper` (the `n = 0` term is `0`). -/
theorem hasSum_bper (x : ℝ) :
    HasSum (fun n : ℤ => (1 / (2 * π ^ 2) : ℂ) * (1 / (n : ℂ) ^ 2) * exp (2 * π * n * x * I))
      (bper x : ℂ) := by
  have hx : Int.fract x ∈ Set.Icc (0 : ℝ) 1 := ⟨Int.fract_nonneg x, (Int.fract_lt_one x).le⟩
  have h := (hasSum_one_div_pow_mul_fourier_mul_bernoulliFun (le_refl 2) hx).mul_left
    (1 / (2 * π ^ 2) : ℂ)
  have hpi : (π : ℂ) ≠ 0 := ofReal_ne_zero.mpr pi_ne_zero
  convert h using 1
  · ext n
    rw [fourier_coe_apply]
    have : (2 * π * I * n * (Int.fract x : ℝ) / (1 : ℝ) : ℂ) =
        2 * π * n * x * I - ((n * ⌊x⌋ : ℤ) : ℂ) * (2 * π * I) := by
      rw [Int.fract]; push_cast; ring
    rw [this, Complex.exp_sub, exp_int_mul_two_pi_mul_I, div_one]
    ring
  · simp only [bper, Nat.factorial_two, Nat.cast_ofNat]
    field_simp
    ring_nf
    rw [I_sq]
    ring

end BlueboxAlias

end
