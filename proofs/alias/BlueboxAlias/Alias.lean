module

public import BlueboxAlias.Responses
public import BlueboxAlias.Tail

/-!
# Alias bounds for the shipped kernels

`sawOut r x` is the kernel output for a unit-peak sawtooth of frequency `r = f₀/f_s` (cycles per
kernel sample) at position `x` (any output sample, any phase). Its in-band reference keeps the
harmonics `1 ≤ n ≤ K`, each weighted by the kernel response; the rest of the output is the
aliased component. With `K = ⌊1/(2r)⌋` (`nyq r`), those are exactly the harmonics above the
kernel-rate Nyquist frequency.
-/

@[expose] public section

open Complex Real Finset

namespace BlueboxAlias

/-- The last harmonic at or below the kernel-rate Nyquist frequency: `⌊1 / (2r)⌋`. -/
noncomputable def nyq (r : ℝ) : ℕ := ⌊1 / (2 * r)⌋₊

namespace PwKernel
variable (k : PwKernel)

/-- Harmonic `n` of the filtered sawtooth: `(i / πn) K̂(n r) e^{2πinx}`. -/
noncomputable def term (r x : ℝ) (n : ℤ) : ℂ :=
  I / (π * n) * k.freqResp (n * r) * exp (2 * π * n * x * I)

/-- The in-band reference: harmonics `±1, …, ±K` of the sawtooth through the kernel. -/
noncomputable def inband (r x : ℝ) (K : ℕ) : ℂ :=
  ∑ n ∈ range K, (k.term r x (n + 1 : ℕ) + k.term r x (-((n + 1 : ℕ) : ℤ)))

/-- The aliased component of the output: everything above harmonic `nyq r`. -/
noncomputable def aliasErr (r x : ℝ) : ℂ := (k.sawOut r x : ℂ) - k.inband r x (nyq r)

theorem norm_term (r x : ℝ) (n : ℤ) :
    ‖k.term r x n‖ = ‖k.freqResp (n * r)‖ / (π * |(n : ℝ)|) := by
  rw [term, norm_mul, norm_mul,
    show (2 * π * n * x * I : ℂ) = ((2 * π * n * x : ℝ) : ℂ) * I by push_cast; ring,
    norm_exp_ofReal_mul_I, norm_div, Complex.norm_I, norm_mul, Complex.norm_real,
    Real.norm_eq_abs, abs_of_pos pi_pos, Complex.norm_intCast]
  ring

/-- **Alias bound from an envelope.** If `‖K̂(±n r)‖ ≤ g n` above harmonic `K` and the weighted
tail sums `∑ g n / n` stay below `B`, every output sample's out-of-band part is at most `2B/π`. -/
theorem alias_le_of_envelope (hj : k.Joined) (hden : k.den ≠ 0) {r : ℝ} (hr : 0 < r) (x : ℝ)
    (K : ℕ) (g : ℕ → ℝ) (B : ℝ)
    (hg : ∀ n : ℕ, K < n → ‖k.freqResp (n * r)‖ ≤ g n ∧ ‖k.freqResp (-(n : ℝ) * r)‖ ≤ g n)
    (hB : ∀ N : ℕ, ∑ i ∈ range N, g (i + K + 1) / ((i : ℝ) + K + 1) ≤ B) :
    ‖(k.sawOut r x : ℂ) - k.inband r x K‖ ≤ 2 / π * B := by
  set b : ℕ → ℂ := fun n => k.term r x n + k.term r x (-(n : ℤ))
  have hS0 : HasSum (k.term r x) (k.sawOut r x : ℂ) := k.hasSum_sawOut hj hden hr x
  have hS := hS0.nat_add_neg
  have h0 : k.term r x 0 = 0 := by simp [term]
  rw [h0, add_zero] at hS
  have hsum : Summable b := hS.summable
  have hsplit := hsum.sum_add_tsum_nat_add (K + 1)
  rw [hS.tsum_eq] at hsplit
  have hin : k.inband r x K = ∑ i ∈ range (K + 1), b i := by
    rw [sum_range_succ', inband]
    simp [b, h0]
  -- bound each tail term
  have hβ : ∀ i : ℕ, ‖b (i + (K + 1))‖ ≤ 2 / π * (g (i + K + 1) / ((i : ℝ) + K + 1)) := by
    intro i
    obtain ⟨h1, h2⟩ := hg (i + K + 1) (by omega)
    have hn : (0 : ℝ) < (i : ℝ) + K + 1 := by positivity
    calc ‖b (i + (K + 1))‖ ≤ ‖k.term r x ((i + (K + 1) : ℕ) : ℤ)‖ +
          ‖k.term r x (-((i + (K + 1) : ℕ) : ℤ))‖ := norm_add_le _ _
      _ ≤ g (i + K + 1) / (π * ((i : ℝ) + K + 1)) + g (i + K + 1) / (π * ((i : ℝ) + K + 1)) := by
          rw [k.norm_term, k.norm_term]
          push_cast
          rw [abs_neg, abs_of_pos (by positivity : (0 : ℝ) < (i : ℝ) + (K + 1))]
          have e : (i : ℝ) + (K + 1) = (i : ℝ) + K + 1 := by ring
          rw [e]
          gcongr
          · simpa [add_assoc] using h1
          · simpa [add_assoc] using h2
      _ = 2 / π * (g (i + K + 1) / ((i : ℝ) + K + 1)) := by field_simp; ring
  have hβ0 : ∀ i : ℕ, 0 ≤ 2 / π * (g (i + K + 1) / ((i : ℝ) + K + 1)) :=
    fun i => (norm_nonneg _).trans (hβ i)
  have hβsum : ∀ N : ℕ, ∑ i ∈ range N, 2 / π * (g (i + K + 1) / ((i : ℝ) + K + 1)) ≤
      2 / π * B := by
    intro N; rw [← mul_sum]; exact mul_le_mul_of_nonneg_left (hB N) (by positivity)
  have hsβ := summable_of_sum_range_le hβ0 hβsum
  have hsn : Summable fun i => ‖b (i + (K + 1))‖ := hsβ.of_nonneg_of_le (fun _ => norm_nonneg _) hβ
  rw [hin, ← hsplit, add_sub_cancel_left]
  calc ‖∑' i, b (i + (K + 1))‖ ≤ ∑' i, ‖b (i + (K + 1))‖ := norm_tsum_le_tsum_norm hsn
    _ ≤ ∑' i, 2 / π * (g (i + K + 1) / ((i : ℝ) + K + 1)) := hsn.tsum_le_tsum hβ hsβ
    _ ≤ 2 / π * B := Real.tsum_le_of_sum_range_le hβ0 hβsum

end PwKernel

theorem two_pi_nr_ne {n : ℕ} (hn : 0 < n) {r : ℝ} (hr : 0 < r) : 2 * π * (n * r) ≠ 0 := by
  have : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  positivity

theorem two_pi_neg_nr_ne {n : ℕ} (hn : 0 < n) {r : ℝ} (hr : 0 < r) :
    2 * π * (-(n : ℝ) * r) ≠ 0 := by
  have : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  rw [neg_mul, mul_neg, neg_ne_zero]
  positivity

theorem abs_two_pi_nr {n : ℕ} {r : ℝ} (hr : 0 < r) :
    |2 * π * (n * r)| = 2 * (π * n * r) ∧ |2 * π * (-(n : ℝ) * r)| = 2 * (π * n * r) := by
  have h : 0 ≤ 2 * (π * n * r) := by positivity
  constructor
  · rw [show 2 * π * (n * r) = 2 * (π * n * r) by ring, abs_of_nonneg h]
  · rw [show 2 * π * (-(n : ℝ) * r) = -(2 * (π * n * r)) by ring, abs_neg, abs_of_nonneg h]

/-- **`QuadraticBSpline` (sinc³) sawtooth alias bound.** For every frequency `r > 0`, position
`x` and cut-off `K`, the out-of-band part of the output is at most
`(2/π) (πr)⁻³ (K + ½)⁻³ / 3`. -/
theorem quadraticBSpline_alias {r : ℝ} (hr : 0 < r) (x : ℝ) (K : ℕ) :
    ‖(quadraticBSpline.sawOut r x : ℂ) - quadraticBSpline.inband r x K‖ ≤
      2 / π * ((1 / (π * r)) ^ 3 * ((1 / 3) * (1 / ((K : ℝ) + 1 / 2) ^ 3))) := by
  refine quadraticBSpline.alias_le_of_envelope quadraticBSpline_joined (by decide) hr x K
    (fun n => (1 / (π * n * r)) ^ 3) _ (fun n hn => ?_) (fun N => ?_)
  · have hn0 : 0 < n := by omega
    obtain ⟨e1, e2⟩ := abs_two_pi_nr (n := n) hr
    have hp : 0 < π * n * r := by have : (0 : ℝ) < n := Nat.cast_pos.mpr hn0; positivity
    constructor
    · rw [PwKernel.freqResp_eq]
      refine (quadraticBSpline_norm_FR_le (two_pi_nr_ne hn0 hr)).trans (le_of_eq ?_)
      rw [e1]; field_simp
    · rw [PwKernel.freqResp_eq]
      refine (quadraticBSpline_norm_FR_le (two_pi_neg_nr_ne hn0 hr)).trans (le_of_eq ?_)
      rw [e2]; field_simp
  · have := tail4 K N
    have hpr : 0 < π * r := by positivity
    calc ∑ i ∈ range N, (1 / (π * ((i + K + 1 : ℕ) : ℝ) * r)) ^ 3 / ((i : ℝ) + K + 1)
        = (1 / (π * r)) ^ 3 * ∑ i ∈ range N, 1 / ((i : ℝ) + K + 1) ^ 4 := by
          rw [mul_sum]; refine sum_congr rfl fun i _ => ?_
          have : (0 : ℝ) < (i : ℝ) + K + 1 := by positivity
          push_cast; field_simp
      _ ≤ _ := by gcongr

/-- **`CubicBSpline` (sinc⁴) sawtooth alias bound**: `(2/π) (πr)⁻⁴ (K + ½)⁻⁴ / 4`. -/
theorem cubicBSpline_alias {r : ℝ} (hr : 0 < r) (x : ℝ) (K : ℕ) :
    ‖(cubicBSpline.sawOut r x : ℂ) - cubicBSpline.inband r x K‖ ≤
      2 / π * ((1 / (π * r)) ^ 4 * ((1 / 4) * (1 / ((K : ℝ) + 1 / 2) ^ 4))) := by
  refine cubicBSpline.alias_le_of_envelope cubicBSpline_joined (by decide) hr x K
    (fun n => (1 / (π * n * r)) ^ 4) _ (fun n hn => ?_) (fun N => ?_)
  · have hn0 : 0 < n := by omega
    obtain ⟨e1, e2⟩ := abs_two_pi_nr (n := n) hr
    have hp : 0 < π * n * r := by have : (0 : ℝ) < n := Nat.cast_pos.mpr hn0; positivity
    constructor
    · rw [PwKernel.freqResp_eq]
      refine (cubicBSpline_norm_FR_le (two_pi_nr_ne hn0 hr)).trans (le_of_eq ?_)
      rw [e1]; field_simp
    · rw [PwKernel.freqResp_eq]
      refine (cubicBSpline_norm_FR_le (two_pi_neg_nr_ne hn0 hr)).trans (le_of_eq ?_)
      rw [e2]; field_simp
  · have := tail5 K N
    have hpr : 0 < π * r := by positivity
    calc ∑ i ∈ range N, (1 / (π * ((i + K + 1 : ℕ) : ℝ) * r)) ^ 4 / ((i : ℝ) + K + 1)
        = (1 / (π * r)) ^ 4 * ∑ i ∈ range N, 1 / ((i : ℝ) + K + 1) ^ 5 := by
          rw [mul_sum]; refine sum_congr rfl fun i _ => ?_
          have : (0 : ℝ) < (i : ℝ) + K + 1 := by positivity
          push_cast; field_simp
      _ ≤ _ := by gcongr

/-- **`CubicSf3` (default kernel) sawtooth alias bound**:
`(2/π) [13/(64 (πr)³) · (K + ½)⁻³/3 + 66/(64 (πr)⁴) · (K + ½)⁻⁴/4]`. -/
theorem cubicSf3_alias {r : ℝ} (hr : 0 < r) (x : ℝ) (K : ℕ) :
    ‖(cubicSf3.sawOut r x : ℂ) - cubicSf3.inband r x K‖ ≤
      2 / π * (13 / (64 * (π * r) ^ 3) * ((1 / 3) * (1 / ((K : ℝ) + 1 / 2) ^ 3)) +
        66 / (64 * (π * r) ^ 4) * ((1 / 4) * (1 / ((K : ℝ) + 1 / 2) ^ 4))) := by
  refine cubicSf3.alias_le_of_envelope cubicSf3_joined (by decide) hr x K
    (fun n => (13 + 66 / (π * n * r)) / (64 * (π * n * r) ^ 3)) _ (fun n hn => ?_) (fun N => ?_)
  · have hn0 : 0 < n := by omega
    obtain ⟨e1, e2⟩ := abs_two_pi_nr (n := n) hr
    have hp : 0 < π * n * r := by have : (0 : ℝ) < n := Nat.cast_pos.mpr hn0; positivity
    have h1 : |2 * π * (n * r) / 2| = π * n * r := by rw [abs_div, e1]; norm_num
    have h2 : |2 * π * (-(n : ℝ) * r) / 2| = π * n * r := by rw [abs_div, e2]; norm_num
    constructor
    · rw [PwKernel.freqResp_eq]
      exact (cubicSf3_norm_FR_le (two_pi_nr_ne hn0 hr)).trans (le_of_eq (by rw [h1]))
    · rw [PwKernel.freqResp_eq]
      exact (cubicSf3_norm_FR_le (two_pi_neg_nr_ne hn0 hr)).trans (le_of_eq (by rw [h2]))
  · have t4 := tail4 K N
    have t5 := tail5 K N
    have hpr : 0 < π * r := by positivity
    calc ∑ i ∈ range N, (13 + 66 / (π * ((i + K + 1 : ℕ) : ℝ) * r)) /
          (64 * (π * ((i + K + 1 : ℕ) : ℝ) * r) ^ 3) / ((i : ℝ) + K + 1)
        = 13 / (64 * (π * r) ^ 3) * ∑ i ∈ range N, 1 / ((i : ℝ) + K + 1) ^ 4 +
            66 / (64 * (π * r) ^ 4) * ∑ i ∈ range N, 1 / ((i : ℝ) + K + 1) ^ 5 := by
          rw [mul_sum, mul_sum, ← sum_add_distrib]; refine sum_congr rfl fun i _ => ?_
          have : (0 : ℝ) < (i : ℝ) + K + 1 := by positivity
          push_cast; field_simp
      _ ≤ _ := by gcongr

end BlueboxAlias

end
