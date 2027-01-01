#!/usr/bin/env bash
# Opens a file dialog in the editor of the installed Audio Unit, as a DAW does.
# The Audio Unit has to be installed and validated first.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target
clang -fobjc-arc -Wall -Wno-deprecated-declarations -framework AudioToolbox -framework Cocoa -framework CoreAudioKit \
  .github/au_dialog.m -o target/au_dialog
# Cancelled, a file that is no use, no dialog from macOS, and the editor closed under the dialog.
for what in cancel pick none close; do
  echo "The file dialog: $what"
  target/au_dialog Evlv Blbx "$what"
done
