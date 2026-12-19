#!/usr/bin/env bash
# Downloads the instrument's OS files from Sequential, who publish them for free, into the
# folder given as $1 (outside the checkout), and checks them against known hashes.
#
# CI uses them so the tests that need the OS files run instead of skipping. They are never
# committed, cached or uploaded: see .gitignore and crates/bluebox-os/src/locate.rs.
set -euo pipefail

dest="${1:?usage: fetch-os-files.sh <dest-dir>}"
mkdir -p "$dest"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

fetch() { # url, zip name
  # The site sometimes answers a runner with a page instead of the zip (status 200), which
  # curl's own retries cannot see: check for the zip signature and try again.
  local attempt info
  for attempt in 1 2 3 4 5 6; do
    info="$(curl --fail --silent --show-error --location --retry 4 --retry-delay 5 \
      --user-agent 'Mozilla/5.0 (CI)' -o "$work/$2" \
      --write-out '%{http_code} %{content_type} %{size_download} bytes' "$1")" || info="curl failed"
    [[ "$(head -c 2 "$work/$2" 2>/dev/null)" == "PK" ]] && break
    echo "warning: $2 attempt $attempt is not a zip ($info)" >&2
    head -c 300 "$work/$2" 2>/dev/null | tr -c '[:print:]\n' '.' >&2 && echo >&2
    [[ $attempt -lt 6 ]] || { echo "error: could not download $1" >&2; exit 1; }
    sleep $((attempt * 15))
  done
  if command -v unzip >/dev/null; then
    unzip -q -o "$work/$2" -d "$work/${2%.zip}"
  else # Git Bash on Windows has no unzip; every runner has Python.
    "$(command -v python3 || command -v python)" -m zipfile -e "$work/$2" "$work/${2%.zip}"
  fi
}

fetch 'https://sequential.com/wp-content/uploads/2014/09/Evolver_OS+ReadMes.zip' os.zip
fetch 'https://sequential.com/wp-content/uploads/2014/09/Evolver-Programs+ReadMe.zip' programs.zip
# Evolver Desktop service documentation (support.sequential.com), with the main firmware.
fetch 'https://support.sequential.com/hc/article_attachments/25146978483730' service.zip

pick() { # file name in the downloads, name to write, sha256
  local src
  src="$(find "$work" -type f -name "$1" -not -path '*/__MACOSX/*' | head -n 1)"
  [[ -n "$src" ]] || { echo "error: $1 is not in the downloads" >&2; exit 1; }
  echo "$3  $src" | sha256sum --check --quiet - || shasum -a 256 -c <<<"$3  $src"
  cp "$src" "$dest/$2"
}

pick 'Evolver_Main_3.0.hex' main.hex 3fcc523900f78509588c010c3b0a7b9b9802ecff30289b88ff64ca608ca2b04d
pick 'Evolver_DSP_3.5.syx' dsp.syx 66130d34d81eedbf1f9c28ae9a7746a5269e1593bd2ee7a277c72adb98e55f21
pick 'Evolver_to1607_DSP_3.4.syx' dsp-3.4.syx 9cd9e9809f2c0417ca80db3c0b530a9bf7b07e8d8679f205f294bb1d9f82d7f8
pick 'Evolver_Programs_All_3-0.syx' programs.syx adabeb6f3fb274f9956bf7d74c166687e24ff6984bb8f2fd447ac1fa6858a829

ls -l "$dest"
