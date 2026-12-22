#!/usr/bin/env bash
# Download Muse-Glimmer-1.5-30B-UD-Q4_K_XL + DFlash-2 drafter + mmproj from Hugging Face.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${1:-${MODEL_DIR:-$REPO_ROOT/models/Muse-Glimmer-1.5-30B}}"
HF_REPO="${HF_REPO:-unsloth/Muse-Glimmer-1.5-30B-GGUF}"
HF_REVISION="${HF_REVISION:-}"

FILES=(
  "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
  "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
  "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
)

if command -v hf >/dev/null 2>&1; then
  DL=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  DL=(huggingface-cli download)
else
  echo "ERROR: install huggingface_hub CLI ('hf' or 'huggingface-cli') first." >&2
  echo "       e.g. pip install -U huggingface_hub[cli]  (or uv tool install huggingface_hub)" >&2
  exit 1
fi

mkdir -p "$MODEL_DIR"
REV_ARGS=()
if [[ -n "$HF_REVISION" ]]; then
  REV_ARGS=(--revision "$HF_REVISION")
fi

echo "==> Downloading ${#FILES[@]} files from $HF_REPO into $MODEL_DIR"
"${DL[@]}" "$HF_REPO" "${FILES[@]}" "${REV_ARGS[@]}" --local-dir "$MODEL_DIR"
ls -lh "$MODEL_DIR"
