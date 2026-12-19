#!/usr/bin/env bash
set -euo pipefail

# Runs the formal verification layers that live in the `bluebox-anneal` container:
#   1. Standalone Lean 4.35.0 proofs of continuous analog TZFM & B-spline math
#      (proofs/lean/BlueboxAnalogMath.lean)
#   2. Whole-crate Google Anneal Rust MIR -> Lean 4 verification of `bluebox_mod_core`
#      (proofs/anneal/request.json -> proofs/anneal/receipt.json)
#   3. The kernel coefficient tables of the Mathlib alias-bound layer against the Rust code
#      (proofs/alias/check_tables.py). The alias proofs themselves need Mathlib, which the
#      container does not carry; they are checked by proofs/alias/check.sh (CI job
#      `alias-proofs`).

mkdir -p /tmp/home /tmp/cache
export HOME=/tmp/home
export XDG_CACHE_HOME=/tmp/cache

echo "=== [1/3] Lean 4 continuous analog TZFM math proofs ==="
# `lean` only warns about `sorry`, so its output is checked too: no warning, no `sorry`, and
# no axiom beyond `propext` and `Quot.sound`.
LEAN_OUT="$(/opt/lean/bin/lean proofs/lean/BlueboxAnalogMath.lean 2>&1)" || { echo "$LEAN_OUT"; exit 1; }
echo "$LEAN_OUT"
if grep -qiE "sorry|warning|error" <<<"$LEAN_OUT"; then
  echo "error: the Lean proofs have warnings or use sorry" >&2
  exit 1
fi
if grep -E "depends on axioms" <<<"$LEAN_OUT" | grep -vE "axioms: \[(propext|Quot\.sound)(, (propext|Quot\.sound))*\]$" | grep -q .; then
  echo "error: a Lean proof depends on an axiom other than propext and Quot.sound" >&2
  exit 1
fi

echo "=== [2/3] Anneal whole-crate Rust MIR -> Lean 4 verification (bluebox_mod_core) ==="
SYSROOT="$(rustc --print sysroot)"
OLEAN_ARGS=()
if [ -n "${BLUEBOX_OLEAN_CACHE:-}" ] && [ -d "${BLUEBOX_OLEAN_CACHE}" ]; then
  OLEAN_ARGS=(--olean-cache-dir "${BLUEBOX_OLEAN_CACHE}")
fi

ANNEAL_OLEAN_CACHE_DIR= cargo anneal verify \
  --capture /opt/anneal/bin/anneal-rustc-capture \
  --sysroot "$SYSROOT" \
  --lean /opt/lean/bin/lean \
  "${OLEAN_ARGS[@]}" \
  --request proofs/anneal/request.json \
  --receipt-out proofs/anneal/receipt.json \
  -v

echo "=== [3/3] Alias-proof kernel tables vs crates/bluebox-analog/src/voice.rs ==="
python3 -I proofs/alias/check_tables.py
