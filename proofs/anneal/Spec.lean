-- Formal specification of `bluebox_mod_core` (pure scalar TZFM & modulation routing core).
--
-- Verifies whole-crate memory/UB safety (`BodyVerified` for every function in the crate
-- on ALL bit-patterns of its input types) plus functional correctness against Anneal's
-- mechanized Rust MIR semantics (`Trusted.MirSemantics`).

module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def boolVal (b : Bool) : Val :=
  .bool b

def u8Val (n : Nat) : Val :=
  .scalar ⟨.i8, false, BitVec.ofNat 128 (Nat.mod n 256)⟩

def u16Val (n : Nat) : Val :=
  .scalar ⟨.i16, false, BitVec.ofNat 128 (Nat.mod n 65536)⟩

def u32Val (n : Nat) : Val :=
  .scalar ⟨.i32, false, BitVec.ofNat 128 (Nat.mod n 4294967296)⟩

def twosCompBits (modulus : Nat) : Int → BitVec 128
  | Int.ofNat n => BitVec.ofNat 128 (Nat.mod n modulus)
  | Int.negSucc n =>
      BitVec.ofNat 128 (Nat.mod (Nat.sub modulus (Nat.mod (Nat.add n 1) modulus)) modulus)

def i16Val (z : Int) : Val :=
  .scalar ⟨.i16, true, twosCompBits 65536 z⟩

def i32Val (z : Int) : Val :=
  .scalar ⟨.i32, true, twosCompBits 4294967296 z⟩

def returnsVal (program : Program) (id : DefId) (args : List Val) (ret : Val) : Prop :=
  Behavior (entryProgForBody program id) { args := args } (.returned ⟨ret, ⟨[]⟩⟩)

/-- Look up a body's `DefId` by matching its `Body.identity` string. -/
def bodyIdByName (program : Program) (name : String) : Option DefId :=
  let rec go (idx : Nat) : List Body → Option DefId
    | [] => none
    | b :: bs => if b.identity == name then some idx else go (idx + 1) bs
  go 0 program.bodies

/-- Mathematical reference for the 4×4 TZFM lane bitmask (16 bits). -/
def expectedRedirectBit (src dst : Nat) (mathOsc : Bool) : Nat :=
  match src, dst with
  | 23, 1 => 1
  | 24, 2 => 2
  | 24, 3 => if mathOsc then 4 else 0
  | 23, 4 => if mathOsc then 8 else 0
  | 26, 1 => 16
  | 25, 2 => 32
  | 24, 1 => 64
  | 23, 2 => 128
  | 25, 1 => 256
  | 26, 2 => 512
  | 23, 3 => if mathOsc then 1024 else 0
  | 24, 4 => if mathOsc then 2048 else 0
  | 25, 3 => if mathOsc then 4096 else 0
  | 25, 4 => if mathOsc then 8192 else 0
  | 26, 3 => if mathOsc then 16384 else 0
  | 26, 4 => if mathOsc then 32768 else 0
  | _, _ => 0

/-- Digital-target lane mask (`2, 3, 10, 11, 12, 13, 14, 15`), forbidden when `mathOsc = false`. -/
def digitalTargetMask : Nat := 64524

/-- Functional contract for `osc_freq_redirect_mask`:
    1. All 16 `(src ∈ 23..=26, dst ∈ 1..=4)` pairs map to distinct single-bit lanes when `mathOsc = true`.
    2. When `mathOsc = false`, no digital-target lane is ever set (`(m &&& digitalTargetMask) = 0`).
    3. `OSC ALL FREQ` (`dst = 5`) equals the exact bitwise OR of `dst = 1, 2, 3, 4` for every `src ∈ 23..=26` and both `mathOsc` settings.
    4. Non-oscillator sources / out-of-range destinations return `0`. -/
def redirectSpec (program : Program) : Prop :=
  ∃ id, bodyIdByName program "rust-path-v1::osc_freq_redirect_mask" = some id ∧
    (∀ src : Fin 4, ∀ dst : Fin 4, ∀ mo : Bool,
      let s := 23 + src.val
      let d := 1 + dst.val
      let m := expectedRedirectBit s d mo
      returnsVal program id [u16Val s, u16Val d, boolVal mo] (u32Val m) ∧
      m < 65536 ∧
      (mo = false → Nat.land m digitalTargetMask = 0)) ∧
    (∀ src : Fin 4, ∀ mo : Bool,
      let s := 23 + src.val
      let u :=
        Nat.lor (Nat.lor (expectedRedirectBit s 1 mo) (expectedRedirectBit s 2 mo))
                (Nat.lor (expectedRedirectBit s 3 mo) (expectedRedirectBit s 4 mo))
      returnsVal program id [u16Val s, u16Val 5, boolVal mo] (u32Val u) ∧
      (mo = false → Nat.land u digitalTargetMask = 0)) ∧
    returnsVal program id [u16Val 0, u16Val 1, boolVal true] (u32Val 0) ∧
    returnsVal program id [u16Val 22, u16Val 1, boolVal true] (u32Val 0) ∧
    returnsVal program id [u16Val 27, u16Val 1, boolVal true] (u32Val 0) ∧
    returnsVal program id [u16Val 25, u16Val 0, boolVal true] (u32Val 0) ∧
    returnsVal program id [u16Val 25, u16Val 6, boolVal true] (u32Val 0)

/-- Functional contract for `classify_dispatch_dest`:
    - Non-seq: `69..=74 → 1..=6` (FM), `75..=78 → 7..=10` (MOD 1..4 AMT), `79 → 11` (MOD ALL), `0, 68, 80 → 0`.
    - Seq: `69..=75 → 0` (never intercepts stock PIC clock/MIDI!), `76..=79 → 7..=10`, `80 → 11`, `0, 68, 81 → 0`. -/
def dispatchSpec (program : Program) : Prop :=
  ∃ id, bodyIdByName program "rust-path-v1::classify_dispatch_dest" = some id ∧
    (∀ k : Fin 6, returnsVal program id [u16Val (69 + k.val), boolVal false] (u8Val (1 + k.val))) ∧
    (∀ k : Fin 7, returnsVal program id [u16Val (69 + k.val), boolVal true] (u8Val 0)) ∧
    (∀ k : Fin 4, returnsVal program id [u16Val (75 + k.val), boolVal false] (u8Val (7 + k.val))) ∧
    returnsVal program id [u16Val 79, boolVal false] (u8Val 11) ∧
    returnsVal program id [u16Val 80, boolVal false] (u8Val 0) ∧
    (∀ k : Fin 4, returnsVal program id [u16Val (76 + k.val), boolVal true] (u8Val (7 + k.val))) ∧
    returnsVal program id [u16Val 80, boolVal true] (u8Val 11) ∧
    returnsVal program id [u16Val 81, boolVal true] (u8Val 0) ∧
    returnsVal program id [u16Val 0, boolVal false] (u8Val 0) ∧
    returnsVal program id [u16Val 68, boolVal false] (u8Val 0) ∧
    returnsVal program id [u16Val 68, boolVal true] (u8Val 0)

/-- Functional contract for `clamp_mod_depth`, `apply_mod_amount_delta`, and `combine_bipolar_acc`:
    symmetric `±32767` clamping (never `-32768`), overflow-free on extreme `i32` / `i16` bounds,
    and commutative bipolar accumulation. -/
def bipolarSpec (program : Program) : Prop :=
  (∃ id, bodyIdByName program "rust-path-v1::clamp_mod_depth" = some id ∧
    returnsVal program id [i32Val 0] (i32Val 0) ∧
    returnsVal program id [i32Val 32767] (i32Val 32767) ∧
    returnsVal program id [i32Val (Int.negSucc 32766)] (i32Val (Int.negSucc 32766)) ∧
    returnsVal program id [i32Val (Int.negSucc 32767)] (i32Val (Int.negSucc 32766)) ∧
    returnsVal program id [i32Val 2147483647] (i32Val 32767) ∧
    returnsVal program id [i32Val (Int.negSucc 2147483647)] (i32Val (Int.negSucc 32766))) ∧
  (∃ id, bodyIdByName program "rust-path-v1::apply_mod_amount_delta" = some id ∧
    returnsVal program id [i16Val 12000, i32Val 0] (i16Val 12000) ∧
    returnsVal program id [i16Val (Int.negSucc 32767), i32Val 0] (i16Val (Int.negSucc 32766)) ∧
    returnsVal program id [i16Val 32767, i32Val 2147483647] (i16Val 32767) ∧
    returnsVal program id [i16Val (Int.negSucc 32767), i32Val (Int.negSucc 2147483647)]
      (i16Val (Int.negSucc 32766))) ∧
  (∃ id, bodyIdByName program "rust-path-v1::combine_bipolar_acc" = some id ∧
    returnsVal program id [i32Val 20000, i32Val (Int.negSucc 19999)] (i16Val 0) ∧
    returnsVal program id [i32Val (Int.negSucc 19999), i32Val 20000] (i16Val 0) ∧
    returnsVal program id [i32Val 2147483647, i32Val 2147483647] (i16Val 32767) ∧
    returnsVal program id [i32Val (Int.negSucc 2147483647), i32Val (Int.negSucc 2147483647)]
      (i16Val (Int.negSucc 32766)))

/-- Functional contract for `slot_keep_alive_mask`, `dest_keep_alive_mask`, and `lut_bin_index`. -/
def keepAliveAndLutSpec (program : Program) : Prop :=
  (∃ id, bodyIdByName program "rust-path-v1::slot_keep_alive_mask" = some id ∧
    returnsVal program id [u16Val 25, u16Val 0] (u8Val 0) ∧
    returnsVal program id [u16Val 26, u16Val 0] (u8Val 0) ∧
    returnsVal program id [u16Val 25, u16Val 1] (u8Val 1) ∧
    returnsVal program id [u16Val 26, u16Val 1] (u8Val 2) ∧
    returnsVal program id [u16Val 23, u16Val 1] (u8Val 0)) ∧
  (∃ id, bodyIdByName program "rust-path-v1::dest_keep_alive_mask" = some id ∧
    returnsVal program id [u16Val 69] (u8Val 1) ∧
    returnsVal program id [u16Val 70] (u8Val 2) ∧
    returnsVal program id [u16Val 71] (u8Val 0) ∧
    returnsVal program id [u16Val 72] (u8Val 0) ∧
    returnsVal program id [u16Val 73] (u8Val 3) ∧
    returnsVal program id [u16Val 74] (u8Val 3)) ∧
  (∃ id, bodyIdByName program "rust-path-v1::lut_bin_index" = some id ∧
    returnsVal program id [i32Val (Int.negSucc 99), u32Val 512] (u32Val 0) ∧
    returnsVal program id [i32Val 0, u32Val 512] (u32Val 0) ∧
    returnsVal program id [i32Val 255, u32Val 512] (u32Val 255) ∧
    returnsVal program id [i32Val 511, u32Val 512] (u32Val 511) ∧
    returnsVal program id [i32Val 512, u32Val 512] (u32Val 511) ∧
    returnsVal program id [i32Val 2147483647, u32Val 512] (u32Val 511) ∧
    returnsVal program id [i32Val 10, u32Val 0] (u32Val 0))

def specs : Specs :=
  { safety := fun _ _ => True
    property := fun program =>
      redirectSpec program ∧
      dispatchSpec program ∧
      bipolarSpec program ∧
      keepAliveAndLutSpec program }

end Spec

end
