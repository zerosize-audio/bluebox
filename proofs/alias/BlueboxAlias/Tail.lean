module

public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Ring

/-!
# Tail sums `∑_{k > K} k⁻ˢ` (s = 4, 5)

Midpoint telescoping: `k⁻ˢ ≤ ((k − ½)^{1−s} − (k + ½)^{1−s}) / (s − 1)`, hence
`∑_{k=K+1}^{K+N} k⁻ˢ ≤ (K + ½)^{1−s} / (s − 1)` for every `N`.
-/

@[expose] public section

open Finset

namespace BlueboxAlias

theorem tail_step4 (k : ℝ) (hk : 1 ≤ k) :
    1 / k ^ 4 ≤ (1 / 3) * (1 / (k - 1 / 2) ^ 3 - 1 / (k + 1 / 2) ^ 3) := by
  have ha : 0 < k - 1 / 2 := by linarith
  have hb : 0 < k + 1 / 2 := by linarith
  have hk0 : 0 < k := by linarith
  rw [div_sub_div _ _ (pow_pos ha 3).ne' (pow_pos hb 3).ne', mul_div_assoc',
    div_le_div_iff₀ (pow_pos hk0 4) (by positivity)]
  obtain ⟨m, hm, rfl⟩ : ∃ m, 0 ≤ m ∧ k = 1 + m := ⟨k - 1, by linarith, by ring⟩
  ring_nf
  nlinarith [pow_nonneg hm 2, pow_nonneg hm 3, pow_nonneg hm 4, pow_nonneg hm 5, pow_nonneg hm 6,
    pow_nonneg hm 7]

theorem tail_step5 (k : ℝ) (hk : 1 ≤ k) :
    1 / k ^ 5 ≤ (1 / 4) * (1 / (k - 1 / 2) ^ 4 - 1 / (k + 1 / 2) ^ 4) := by
  have ha : 0 < k - 1 / 2 := by linarith
  have hb : 0 < k + 1 / 2 := by linarith
  have hk0 : 0 < k := by linarith
  rw [div_sub_div _ _ (pow_pos ha 4).ne' (pow_pos hb 4).ne', mul_div_assoc',
    div_le_div_iff₀ (pow_pos hk0 5) (by positivity)]
  obtain ⟨m, hm, rfl⟩ : ∃ m, 0 ≤ m ∧ k = 1 + m := ⟨k - 1, by linarith, by ring⟩
  ring_nf
  nlinarith [pow_nonneg hm 2, pow_nonneg hm 3, pow_nonneg hm 4, pow_nonneg hm 5, pow_nonneg hm 6,
    pow_nonneg hm 7, pow_nonneg hm 8, pow_nonneg hm 9]

theorem tail4 (K N : ℕ) :
    ∑ i ∈ range N, 1 / ((i : ℝ) + K + 1) ^ 4 ≤ (1 / 3) * (1 / ((K : ℝ) + 1 / 2) ^ 3) := by
  have tel : ∀ N : ℕ, ∑ i ∈ range N, 1 / ((i : ℝ) + K + 1) ^ 4 ≤
      (1 / 3) * (1 / ((K : ℝ) + 1 / 2) ^ 3 - 1 / ((N : ℝ) + K + 1 / 2) ^ 3) := by
    intro N
    induction N with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have h := tail_step4 ((n : ℝ) + K + 1)
        (by linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n), (Nat.cast_nonneg K : (0 : ℝ) ≤ K)])
      push_cast
      rw [show (n : ℝ) + K + 1 - 1 / 2 = n + K + 1 / 2 by ring,
        show (n : ℝ) + K + 1 + 1 / 2 = n + 1 + K + 1 / 2 by ring] at h
      linarith
  have := tel N
  have : 0 ≤ 1 / ((N : ℝ) + K + 1 / 2) ^ 3 := by positivity
  linarith

theorem tail5 (K N : ℕ) :
    ∑ i ∈ range N, 1 / ((i : ℝ) + K + 1) ^ 5 ≤ (1 / 4) * (1 / ((K : ℝ) + 1 / 2) ^ 4) := by
  have tel : ∀ N : ℕ, ∑ i ∈ range N, 1 / ((i : ℝ) + K + 1) ^ 5 ≤
      (1 / 4) * (1 / ((K : ℝ) + 1 / 2) ^ 4 - 1 / ((N : ℝ) + K + 1 / 2) ^ 4) := by
    intro N
    induction N with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      have h := tail_step5 ((n : ℝ) + K + 1)
        (by linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n), (Nat.cast_nonneg K : (0 : ℝ) ≤ K)])
      push_cast
      rw [show (n : ℝ) + K + 1 - 1 / 2 = n + K + 1 / 2 by ring,
        show (n : ℝ) + K + 1 + 1 / 2 = n + 1 + K + 1 / 2 by ring] at h
      linarith
  have := tel N
  have : 0 ≤ 1 / ((N : ℝ) + K + 1 / 2) ^ 4 := by positivity
  linarith

end BlueboxAlias

end
