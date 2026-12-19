#!/usr/bin/env bash
set -euo pipefail

# Checks the Mathlib alias-bound layer (proofs/alias). Needs `lake` and `lean` 4.35.0 on PATH
# (the pinned release tarball, as in CI, or elan) and network access for the Mathlib cache.
#
# Fails on any Lean error or warning (linters included), any `sorry`/`admit`/new `axiom`, any
# headline theorem depending on an axiom other than propext, Classical.choice and Quot.sound,
# and any difference between the Lean kernel tables and the tables the Rust code computes.

cd "$(dirname "$0")"

echo "=== Mathlib v4.35.0 (prebuilt oleans) ==="
lake exe cache get

echo "=== Building BlueboxAlias from scratch ==="
rm -rf .lake/build
start=$(date +%s)
LOG="$(lake build 2>&1)" || { echo "$LOG"; exit 1; }
grep -v '^✔' <<<"$LOG" || true
echo "built in $(( $(date +%s) - start )) s"
if grep -qE 'warning|error|sorry|^⚠' <<<"$LOG"; then
  echo "error: the alias proofs have warnings, errors or sorry" >&2
  exit 1
fi
if grep -rnE '\b(sorry|admit)\b|^\s*axiom\b|set_option\s+linter[.a-zA-Z]*\s+false' \
    BlueboxAlias BlueboxAlias.lean Axioms.lean; then
  echo "error: sorry, admit, an axiom declaration or a disabled linter in the alias proofs" >&2
  exit 1
fi

echo "=== Axiom audit ==="
AX="$(lake env lean Axioms.lean 2>&1)" || { echo "$AX"; exit 1; }
echo "$AX"
expected="$(grep -c '^#print axioms' Axioms.lean)"
ax='(propext|Classical\.choice|Quot\.sound)'
allowed="^.* depends on axioms: \[$ax(, $ax)*\]\$"
if [[ "$(grep -cE "$allowed" <<<"$AX")" != "$expected" ]] ||
    grep -vE "$allowed" <<<"$AX" | grep -q .; then
  echo "error: a theorem depends on an axiom other than propext, Classical.choice, Quot.sound" >&2
  exit 1
fi

echo "=== Kernel tables: Lean definitions vs crates/bluebox-analog/src/voice.rs ==="
python3 -I check_tables.py
