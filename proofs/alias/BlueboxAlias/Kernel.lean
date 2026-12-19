module

public import BlueboxAlias.Saw
public import Mathlib.Analysis.Fourier.FourierTransform
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# Piecewise-polynomial anti-aliasing kernels, their Fourier transforms, and filtered sawtooths

A kernel is given exactly as the Rust code stores it: an integer table `rows[d][i]` and a
denominator `den`. Row `d` is the contribution of the sample interval that is `d` samples old;
on that interval the kernel is the polynomial `P_d(u) = ∑ᵢ rows[d][i]·uⁱ / den` of the in-sample
coordinate `u ∈ [0, 1]`, and the kernel's time variable is `s = d + 1 − u`. With per-sample
moments `qᵢ = ∫₀¹ uⁱ w(m + u) du`, the code's output is `∑_d ∑ᵢ rows[d][i]·qᵢ(n − d) / den`
(`Bridge.lean`), which is `∫ w(t) K(n + 1 − t) dt` for the kernel `K` defined here.
-/

@[expose] public section

open Complex Real MeasureTheory Finset
open scoped FourierTransform

namespace BlueboxAlias

/-! ### The moment integrals `∫₀¹ uⁱ e^{iαu} du` -/

/-- `mom i α = ∫₀¹ uⁱ e^{iαu} du`. -/
noncomputable def mom (i : ℕ) (α : ℝ) : ℂ := ∫ u in (0 : ℝ)..1, (u : ℂ) ^ i * exp (α * u * I)

theorem mom_succ_rec (i : ℕ) (α : ℝ) :
    (α * I) * mom (i + 1) α = exp (α * I) - (i + 1 : ℂ) * mom i α := by
  have hd : ∀ x ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun u : ℝ => (u : ℂ) ^ (i + 1) * exp (α * u * I))
      ((i + 1 : ℂ) * ((x : ℂ) ^ i * exp (α * x * I)) +
        (α * I) * ((x : ℂ) ^ (i + 1) * exp (α * x * I))) x := by
    intro x _
    have h1 : HasDerivAt (fun u : ℝ => (u : ℂ) ^ (i + 1)) ((i + 1 : ℕ) * (x : ℂ) ^ i) x := by
      simpa using (hasDerivAt_pow (i + 1) (x : ℂ)).comp_ofReal
    have h2 : HasDerivAt (fun u : ℝ => exp (α * u * I)) (exp (α * x * I) * (α * I)) x := by
      have := ((hasDerivAt_id (x : ℂ)).const_mul (α : ℂ)).mul_const I
      simpa using (this.cexp).comp_ofReal
    convert h1.mul h2 using 1
    push_cast; ring
  have hint : IntervalIntegrable (fun x : ℝ => (i + 1 : ℂ) * ((x : ℂ) ^ i * exp (α * x * I)) +
        (α * I) * ((x : ℂ) ^ (i + 1) * exp (α * x * I))) volume 0 1 := by
    apply Continuous.intervalIntegrable; fun_prop
  have := intervalIntegral.integral_eq_sub_of_hasDerivAt hd hint
  rw [intervalIntegral.integral_add, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul] at this
  · simp only [mom]
    simp at this
    linear_combination this
  all_goals (apply Continuous.intervalIntegrable; fun_prop)

theorem mom_zero_rec (α : ℝ) : (α * I) * mom 0 α = exp (α * I) - 1 := by
  have hd : ∀ x ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun u : ℝ => exp (α * u * I))
      ((α * I) * exp (α * x * I)) x := by
    intro x _
    have := ((hasDerivAt_id (x : ℂ)).const_mul (α : ℂ)).mul_const I
    have h2 : HasDerivAt (fun u : ℝ => exp (α * u * I)) (exp (α * x * I) * (α * I)) x := by
      simpa using (this.cexp).comp_ofReal
    exact h2.congr_deriv (by ring)
  have hint : IntervalIntegrable (fun x : ℝ => (α * I) * exp (α * x * I)) volume 0 1 := by
    apply Continuous.intervalIntegrable; fun_prop
  have := intervalIntegral.integral_eq_sub_of_hasDerivAt hd hint
  rw [intervalIntegral.integral_const_mul] at this
  simp only [mom, pow_zero, one_mul]
  simpa using this

/-! ### Kernels from integer tables -/

/-- A piecewise-cubic kernel stored as in the Rust code: `rows[d][i]` multiplies the `i`-th
moment of the sample interval that is `d` samples old; the kernel is the table over `den`. -/
structure PwKernel where
  rows : List (List ℤ)
  den : ℕ

namespace PwKernel
variable (k : PwKernel)

/-- Number of pieces (taps). -/
def m : ℕ := k.rows.length

/-- Table entry, `0` outside the table. -/
def c (d i : ℕ) : ℤ := (k.rows.getD d []).getD i 0

theorem c_of_le {d : ℕ} (hd : k.m ≤ d) (i : ℕ) : k.c d i = 0 := by
  simp [c, List.getElem?_eq_none (show k.rows.length ≤ d from hd)]

/-- Piece `d` as a polynomial of the in-sample coordinate `u` (times `den`). -/
noncomputable def P (d : ℕ) (u : ℝ) : ℝ := ∑ i ∈ range 4, (k.c d i : ℝ) * u ^ i

/-- `u`-derivative of `P d`. -/
noncomputable def dP (d : ℕ) (u : ℝ) : ℝ := ∑ i ∈ range 4, (k.c d i : ℝ) * i * u ^ (i - 1)

/-- Piece `d` as a function of the kernel's time variable `s = d + 1 − u`. -/
noncomputable def piece (d : ℕ) (s : ℝ) : ℝ := k.P d (d + 1 - s) / k.den

/-- The kernel: piece `d` on `(d, d + 1]`, zero outside `(0, m]`. -/
noncomputable def kernel (s : ℝ) : ℝ :=
  ∑ d ∈ range k.m, Set.indicator (Set.Ioc (d : ℝ) (d + 1)) (k.piece d) s

/-- The kernel's frequency response, Mathlib's Fourier transform `∫ K(s) e^{−2πifs} ds`
(`f` in units of the kernel's sample rate). -/
noncomputable def freqResp (f : ℝ) : ℂ := 𝓕 (fun s => (k.kernel s : ℂ)) f

/-- The kernel is continuous: zero at both ends and the pieces join at every knot. -/
def Joined : Prop :=
  (∑ i ∈ range 4, k.c 0 i = 0) ∧ ∀ d < k.m, k.c d 0 = ∑ i ∈ range 4, k.c (d + 1) i

instance : Decidable k.Joined := by unfold Joined; infer_instance

theorem continuous_P (d : ℕ) : Continuous (k.P d) := by unfold P; fun_prop

theorem continuous_dP (d : ℕ) : Continuous (k.dP d) := by unfold dP; fun_prop

theorem continuous_piece (d : ℕ) : Continuous (k.piece d) := by
  unfold piece; have := k.continuous_P d; fun_prop

theorem hasDerivAt_P (d : ℕ) (u : ℝ) : HasDerivAt (k.P d) (k.dP d u) u := by
  unfold P dP
  have := HasDerivAt.fun_sum (u := range 4) (A := fun i (v : ℝ) => (k.c d i : ℝ) * v ^ i)
    (A' := fun i => (k.c d i : ℝ) * ((i : ℝ) * u ^ (i - 1))) (x := u)
    fun i _ => (hasDerivAt_pow i u).const_mul _
  convert this using 1
  simp [mul_assoc]

theorem P_one (d : ℕ) : k.P d 1 = ∑ i ∈ range 4, (k.c d i : ℝ) := by simp [P]

theorem P_zero (d : ℕ) : k.P d 0 = k.c d 0 := by simp [P, sum_range_succ]

/-- Integrals against the kernel split into the per-sample pieces. -/
theorem integral_mul_kernel (g : ℝ → ℂ) (hg : ∀ d < k.m, IntervalIntegrable g volume d (d + 1)) :
    ∫ s, g s * (k.kernel s : ℂ) =
      ∑ d ∈ range k.m, ∫ u in (0 : ℝ)..1, g (d + 1 - u) * (k.P d u / k.den : ℝ) := by
  have hpt : ∀ s, g s * (k.kernel s : ℂ) = ∑ d ∈ range k.m,
      Set.indicator (Set.Ioc (d : ℝ) (d + 1)) (fun s => g s * (k.piece d s : ℂ)) s := by
    intro s
    simp only [kernel, ofReal_sum, mul_sum]
    refine sum_congr rfl fun d _ => ?_
    by_cases h : s ∈ Set.Ioc (d : ℝ) (d + 1) <;> simp [h]
  simp_rw [hpt]
  have hint : ∀ d ∈ range k.m, Integrable
      (Set.indicator (Set.Ioc (d : ℝ) (d + 1)) (fun s => g s * (k.piece d s : ℂ))) := by
    intro d hd
    rw [integrable_indicator_iff measurableSet_Ioc]
    have h1 := (hg d (mem_range.mp hd))
    rw [intervalIntegrable_iff_integrableOn_Ioc_of_le (by linarith)] at h1
    exact h1.mul_continuousOn_of_subset (K := Set.Icc (d : ℝ) (d + 1))
      (by have := k.continuous_piece d; fun_prop) measurableSet_Ioc isCompact_Icc
      Set.Ioc_subset_Icc_self
  rw [integral_finsetSum _ hint]
  refine sum_congr rfl fun d _ => ?_
  rw [MeasureTheory.integral_indicator measurableSet_Ioc,
    ← intervalIntegral.integral_of_le (by linarith)]
  calc ∫ x in (d : ℝ)..d + 1, g x * (k.piece d x : ℂ)
      = ∫ x in (d + 1 - 1 : ℝ)..(d + 1 - 0), g x * (k.piece d x : ℂ) := by norm_num
    _ = ∫ x in (0 : ℝ)..1, g (d + 1 - x) * (k.piece d (d + 1 - x) : ℂ) :=
        (intervalIntegral.integral_comp_sub_left (fun s => g s * (k.piece d s : ℂ)) _).symm
    _ = _ := by simp [piece]

/-! ### Closed form of the frequency response -/

/-- `∑ᵢ rows[d][i] · mom i α`. -/
noncomputable def S (d : ℕ) (α : ℝ) : ℂ := ∑ i ∈ range 4, (k.c d i : ℂ) * mom i α

/-- `∑ᵢ rows[d][i] · i · mom (i − 1) α` (the same for the derivative of the piece). -/
noncomputable def D (d : ℕ) (α : ℝ) : ℂ := ∑ i ∈ range 4, (k.c d i : ℂ) * i * mom (i - 1) α

/-- The closed form of the frequency response at angular frequency `α = 2πf`. -/
noncomputable def FR (α : ℝ) : ℂ :=
  (1 / k.den : ℂ) * ∑ d ∈ range k.m, exp (-(α * (d + 1)) * I) * k.S d α

theorem freqResp_eq (f : ℝ) : k.freqResp f = k.FR (2 * π * f) := by
  rw [freqResp, Real.fourier_real_eq_integral_exp_smul]
  simp_rw [smul_eq_mul]
  rw [k.integral_mul_kernel (fun s => exp (↑(-2 * π * s * f) * I))
    (fun d _ => by apply Continuous.intervalIntegrable; fun_prop)]
  rw [FR, mul_sum]
  refine sum_congr rfl fun d _ => ?_
  have hpt : ∀ u : ℝ, exp (↑(-2 * π * (d + 1 - u) * f) * I) * ((k.P d u / k.den : ℝ) : ℂ) =
      ∑ i ∈ range 4, (1 / k.den : ℂ) * exp (-(((2 * π * f : ℝ) : ℂ) * (d + 1)) * I) *
        (k.c d i : ℂ) * ((u : ℂ) ^ i * exp (((2 * π * f : ℝ) : ℂ) * u * I)) := by
    intro u
    have : exp (↑(-2 * π * (d + 1 - u) * f) * I) =
        exp (-(((2 * π * f : ℝ) : ℂ) * (d + 1)) * I) * exp (((2 * π * f : ℝ) : ℂ) * u * I) := by
      rw [← Complex.exp_add]; push_cast; ring_nf
    rw [this]
    simp only [P, div_eq_mul_inv]
    push_cast
    simp only [Finset.sum_mul, Finset.mul_sum]
    refine sum_congr rfl fun i _ => ?_
    ring
  simp_rw [hpt]
  rw [intervalIntegral.integral_finsetSum
    (fun i _ => by apply Continuous.intervalIntegrable; fun_prop)]
  simp_rw [intervalIntegral.integral_const_mul]
  simp only [S, mul_sum, mom]
  refine sum_congr rfl fun i _ => ?_
  ring

end PwKernel
end BlueboxAlias

end
