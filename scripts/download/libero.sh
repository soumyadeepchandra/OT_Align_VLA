#!/usr/bin/env bash
# Download LIBERO hdf5 demos into data/raw/libero/<suite>/ from the HF dataset mirror
# (yifengzhu-hf/LIBERO-datasets, used by LIBERO's own download script with --use-huggingface).
# Usage: bash scripts/download/libero.sh libero_10 libero_goal libero_90
# Resumable (huggingface-cli skips finished files). Records sha256 per file.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
REPO="${LIBERO_HF_REPO:-yifengzhu-hf/LIBERO-datasets}"
OUT="$DATA_ROOT/raw/libero"; mkdir -p "$OUT"
command -v huggingface-cli >/dev/null || { echo "pip install -U huggingface_hub[cli]"; exit 1; }
[[ $# -ge 1 ]] || { echo "usage: $0 libero_10 libero_goal libero_90 libero_spatial libero_object"; exit 1; }
for suite in "$@"; do
  echo "[libero] $suite"
  huggingface-cli download "$REPO" --repo-type dataset --include "$suite/*" --local-dir "$OUT"
  n=$(find "$OUT/$suite" -name '*.hdf5' | wc -l)
  echo "[libero] $suite: $n hdf5 files, $(du -sh "$OUT/$suite" | cut -f1)"
  (cd "$OUT" && find "$suite" -name '*.hdf5' -print0 | sort -z | xargs -0 sha256sum) >> "$DATA_ROOT/checksums.sha256"
done
