#!/usr/bin/env bash
# Downloads the instrument's OS files from Sequential, who publish them for free, into the
# folder given as $1, and checks them against known hashes. CI passes .os-files, which is
# git-ignored.
#
# CI uses them so the tests that need the OS files run instead of skipping. They are never
# committed or uploaded (see .gitignore and crates/bluebox-os/src/locate.rs); CI keeps them
# in its private Actions cache, so a download is only needed when the cache misses. When
# $1 already holds all of them with the right hashes, nothing is downloaded.
set -euo pipefail

dest="${1:?usage: fetch-os-files.sh <dest-dir>}"
mkdir -p "$dest"

# name to write, sha256, file name in the downloads
files=(
  'main.hex 3fcc523900f78509588c010c3b0a7b9b9802ecff30289b88ff64ca608ca2b04d Evolver_Main_3.0.hex'
  'dsp.syx 66130d34d81eedbf1f9c28ae9a7746a5269e1593bd2ee7a277c72adb98e55f21 Evolver_DSP_3.5.syx'
  'dsp-3.4.syx 9cd9e9809f2c0417ca80db3c0b530a9bf7b07e8d8679f205f294bb1d9f82d7f8 Evolver_to1607_DSP_3.4.syx'
  'programs.syx adabeb6f3fb274f9956bf7d74c166687e24ff6984bb8f2fd447ac1fa6858a829 Evolver_Programs_All_3-0.syx'
)

check() { # sha256, file
  if command -v sha256sum >/dev/null; then
    echo "$1  $2" | sha256sum --check --quiet - 2>/dev/null
  else
    shasum -a 256 -c --quiet <<<"$1  $2" 2>/dev/null
  fi
}

have_all() {
  local entry name sum
  for entry in "${files[@]}"; do
    read -r name sum _ <<<"$entry"
    [[ -f "$dest/$name" ]] && check "$sum" "$dest/$name" || return 1
  done
}

if have_all; then
  echo "The OS files in $dest are already there and match their hashes."
  ls -l "$dest"
  exit 0
fi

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

for entry in "${files[@]}"; do
  read -r name sum src_name <<<"$entry"
  src="$(find "$work" -type f -name "$src_name" -not -path '*/__MACOSX/*' | head -n 1)"
  [[ -n "$src" ]] || { echo "error: $src_name is not in the downloads" >&2; exit 1; }
  check "$sum" "$src" || { echo "error: $src_name does not match its hash" >&2; exit 1; }
  cp "$src" "$dest/$name"
done

ls -l "$dest"
