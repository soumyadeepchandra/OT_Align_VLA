#!/usr/bin/env bash
# Download CALVIN splits into data/raw/calvin/<split>/ (resumable; records sha256).
# Usage: bash scripts/download/calvin.sh debug D [ABC]
#   debug -> calvin_debug_dataset.zip (~1.3 GB)   D -> task_D_D.zip (~166 GB)   ABC -> task_ABC_D.zip (~517 GB)
# Sizes are approximate: verify at download and record them in data/README.md.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
BASE_URL="${CALVIN_BASE_URL:-http://calvin.cs.uni-freiburg.de/dataset}"
OUT="$DATA_ROOT/raw/calvin"; DL="$DATA_ROOT/raw/_downloads"
mkdir -p "$OUT" "$DL"

fetch() {  # $1 = zip name, $2 = target dir name
  local zip="$1" target="$2"
  if [[ -d "$OUT/$target/training" ]]; then echo "[calvin] $target already extracted, skipping"; return; fi
  echo "[calvin] downloading $zip -> $DL (resumable, wget -c)"
  wget -c --tries=20 --retry-connrefused --waitretry=10 -O "$DL/$zip" "$BASE_URL/$zip"
  echo "[calvin] sha256 $zip"
  (cd "$DL" && sha256sum "$zip") | tee -a "$DATA_ROOT/checksums.sha256"
  echo "[calvin] extracting $zip"
  local tmp="$DL/extract_$target"; rm -rf "$tmp"; mkdir -p "$tmp"
  unzip -q "$DL/$zip" -d "$tmp"
  # zips contain a single top-level folder (calvin_debug_dataset/ or task_D_D/)
  local inner; inner="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -1)"
  mv "$inner" "$OUT/$target"; rm -rf "$tmp"
  echo "[calvin] $target: $(ls "$OUT/$target/training" | wc -l) files in training/, $(du -sh "$OUT/$target" | cut -f1)"
  [[ "${KEEP_ZIPS:-0}" == "1" ]] || rm -f "$DL/$zip"
}

[[ $# -ge 1 ]] || { echo "usage: $0 debug|D|ABC ..."; exit 1; }
for s in "$@"; do
  case "$s" in
    debug) fetch calvin_debug_dataset.zip debug ;;
    D)     fetch task_D_D.zip task_D_D ;;
    ABC)   fetch task_ABC_D.zip task_ABC_D ;;
    *) echo "unknown split $s"; exit 1 ;;
  esac
done
