-- Whole-crate formal proof of `bluebox_mod_core` in Lean 4 for Google Anneal.
--
-- Proves:
--   1. `BodyVerified` for EVERY function in `bluebox_mod_core` across ALL bit-patterns
--      of its Rust scalar input types via `Anneal.AiPcc.MirPcc.AutoProve` (UB-freedom,
--      panic-freedom, and termination with zero manual WP stepping).
--   2. Functional correctness (`Spec.redirectSpec`, `Spec.dispatchSpec`,
--      `Spec.bipolarSpec`, `Spec.keepAliveAndLutSpec`) against Anneal's mechanized Rust
--      MIR semantics (`Anneal.MirWp`).

module
prelude
public import Expected
import Anneal.AiPcc.MirPcc
import Anneal.MirWp

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc

set_option maxRecDepth 4096 in
private theorem body0_verified :
    BodyVerified Captured.program 0 Captured.body_0
      (Spec.specs.safety Captured.body_0.identity) :=
  AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl rfl

set_option maxRecDepth 4096 in
private theorem body1_verified :
    BodyVerified Captured.program 1 Captured.body_1
      (Spec.specs.safety Captured.body_1.identity) :=
  AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl rfl

private theorem body2_verified :
    BodyVerified Captured.program 2 Captured.body_2
      (Spec.specs.safety Captured.body_2.identity) :=
  AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl rfl

private theorem body3_verified :
    BodyVerified Captured.program 3 Captured.body_3
      (Spec.specs.safety Captured.body_3.identity) :=
  AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl rfl

private theorem body4_verified :
    BodyVerified Captured.program 4 Captured.body_4
      (Spec.specs.safety Captured.body_4.identity) :=
  AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl rfl

private theorem body5_verified :
    BodyVerified Captured.program 5 Captured.body_5
      (Spec.specs.safety Captured.body_5.identity) :=
  AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl rfl

private theorem body6_verified :
    BodyVerified Captured.program 6 Captured.body_6
      (Spec.specs.safety Captured.body_6.identity) :=
  AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl rfl

private theorem body7_verified :
    BodyVerified Captured.program 7 Captured.body_7
      (Spec.specs.safety Captured.body_7.identity) :=
  AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl rfl

private theorem returnsVal_of_exec {id : DefId} {args : List Val} {ret : Val} {fuel : Nat}
    (h : execProg (entryProgForBody Captured.program id) fuel { args := args }
      (fun outcome => outcome = .returned ⟨ret, ⟨[]⟩⟩)) :
    Spec.returnsVal Captured.program id args ret := by
  have ⟨_, _, _, returned, result⟩ :=
    wellFormed_and_spec_of_wp (entryProgForBody Captured.program id)
      { args := args } fuel (fun outcome => outcome = .returned ⟨ret, ⟨[]⟩⟩)
      (wpProg_of_execProg h)
  dsimp only [Spec.returnsVal]
  exact result ▸ returned

private theorem fin4_cases {P : Fin 4 → Prop}
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩)
    (h2 : P ⟨2, by decide⟩) (h3 : P ⟨3, by decide⟩) : ∀ x : Fin 4, P x
  | ⟨0, _⟩ => h0
  | ⟨1, _⟩ => h1
  | ⟨2, _⟩ => h2
  | ⟨3, _⟩ => h3

private theorem fin6_cases {P : Fin 6 → Prop}
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩)
    (h2 : P ⟨2, by decide⟩) (h3 : P ⟨3, by decide⟩)
    (h4 : P ⟨4, by decide⟩) (h5 : P ⟨5, by decide⟩) : ∀ x : Fin 6, P x
  | ⟨0, _⟩ => h0
  | ⟨1, _⟩ => h1
  | ⟨2, _⟩ => h2
  | ⟨3, _⟩ => h3
  | ⟨4, _⟩ => h4
  | ⟨5, _⟩ => h5

private theorem fin7_cases {P : Fin 7 → Prop}
    (h0 : P ⟨0, by decide⟩) (h1 : P ⟨1, by decide⟩)
    (h2 : P ⟨2, by decide⟩) (h3 : P ⟨3, by decide⟩)
    (h4 : P ⟨4, by decide⟩) (h5 : P ⟨5, by decide⟩)
    (h6 : P ⟨6, by decide⟩) : ∀ x : Fin 7, P x
  | ⟨0, _⟩ => h0
  | ⟨1, _⟩ => h1
  | ⟨2, _⟩ => h2
  | ⟨3, _⟩ => h3
  | ⟨4, _⟩ => h4
  | ⟨5, _⟩ => h5
  | ⟨6, _⟩ => h6

private theorem bool_cases {P : Bool → Prop} (hf : P false) (ht : P true) : ∀ b : Bool, P b
  | false => hf
  | true => ht

private theorem redirect_proved : Spec.redirectSpec Captured.program := by
  refine ⟨0, rfl, ?_, ?_,
    returnsVal_of_exec (fuel := 64) rfl,
    returnsVal_of_exec (fuel := 64) rfl,
    returnsVal_of_exec (fuel := 64) rfl,
    returnsVal_of_exec (fuel := 64) rfl,
    returnsVal_of_exec (fuel := 64) rfl⟩
  · refine fin4_cases ?_ ?_ ?_ ?_ <;> refine fin4_cases ?_ ?_ ?_ ?_ <;> refine bool_cases ?_ ?_
    all_goals
      first
        | exact ⟨returnsVal_of_exec (fuel := 64) rfl, by decide, fun _ => by decide⟩
        | exact ⟨returnsVal_of_exec (fuel := 64) rfl, by decide, fun h => Bool.noConfusion h⟩
  · refine fin4_cases ?_ ?_ ?_ ?_ <;> refine bool_cases ?_ ?_
    all_goals
      first
        | exact ⟨returnsVal_of_exec (fuel := 64) rfl, fun _ => by decide⟩
        | exact ⟨returnsVal_of_exec (fuel := 64) rfl, fun h => Bool.noConfusion h⟩

private theorem dispatch_proved : Spec.dispatchSpec Captured.program := by
  refine ⟨1, rfl, ?_, ?_, ?_,
    returnsVal_of_exec (fuel := 80) rfl,
    returnsVal_of_exec (fuel := 80) rfl,
    ?_,
    returnsVal_of_exec (fuel := 80) rfl,
    returnsVal_of_exec (fuel := 80) rfl,
    returnsVal_of_exec (fuel := 80) rfl,
    returnsVal_of_exec (fuel := 80) rfl,
    returnsVal_of_exec (fuel := 80) rfl⟩
  · refine fin6_cases ?_ ?_ ?_ ?_ ?_ ?_ <;> exact returnsVal_of_exec (fuel := 80) rfl
  · refine fin7_cases ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;> exact returnsVal_of_exec (fuel := 80) rfl
  · refine fin4_cases ?_ ?_ ?_ ?_ <;> exact returnsVal_of_exec (fuel := 80) rfl
  · refine fin4_cases ?_ ?_ ?_ ?_ <;> exact returnsVal_of_exec (fuel := 80) rfl

private theorem bipolar_proved : Spec.bipolarSpec Captured.program := by
  refine ⟨?_, ?_, ?_⟩
  · exact ⟨2, rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl⟩
  · exact ⟨3, rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl⟩
  · exact ⟨4, rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl⟩

private theorem keep_alive_and_lut_proved : Spec.keepAliveAndLutSpec Captured.program := by
  refine ⟨?_, ?_, ?_⟩
  · exact ⟨5, rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl⟩
  · exact ⟨6, rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl,
      returnsVal_of_exec (fuel := 40) rfl⟩
  · exact ⟨7, rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl,
      returnsVal_of_exec (fuel := 64) rfl⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · have hAll : BodiesVerified Captured.program Spec.specs 0 Captured.program.bodies :=
      ⟨body0_verified, body1_verified, body2_verified, body3_verified,
       body4_verified, body5_verified, body6_verified, body7_verified, True.intro⟩
    intro defId body found
    have hSub := bodiesVerified_getElem hAll defId body found
    rw [Nat.zero_add] at hSub
    exact hSub
  · exact ⟨redirect_proved, dispatch_proved, bipolar_proved, keep_alive_and_lut_proved⟩

end Proof
