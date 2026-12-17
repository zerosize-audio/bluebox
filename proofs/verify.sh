#!/usr/bin/env bash
set -euo pipefail

# Runs both formal verification layers inside the `bluebox-anneal` container:
#   1. Standalone Lean 4.35.0 proofs of continuous analog TZFM & B-spline math
#      (proofs/lean/BlueboxAnalogMath.lean)
#   2. Whole-crate Google Anneal Rust MIR -> Lean 4 verification of `bluebox_mod_core`
#      (proofs/anneal/request.json -> proofs/anneal/receipt.json)

mkdir -p /tmp/home /tmp/cache
export HOME=/tmp/home
export XDG_CACHE_HOME=/tmp/cache

echo "=== [1/2] Lean 4 continuous analog TZFM math proofs ==="
/opt/lean/bin/lean proofs/lean/BlueboxAnalogMath.lean

echo "=== [2/2] Anneal whole-crate Rust MIR -> Lean 4 verification (bluebox_mod_core) ==="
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
