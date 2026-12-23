#!/usr/bin/env bash
# Download official Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 assistant weights for TensorFold HIP.
set -euo pipefail

MODELS_DIR="${1:-./models}"
MODEL_REV="${MODEL_REV:-10be8b0abc62ea899ac715f7d9ad29517b203604}"

if command -v hf >/dev/null 2>&1; then
  HF_BIN=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_BIN=(huggingface-cli download)
else
  echo "ERROR: install huggingface_hub (hf or huggingface-cli) first." >&2
  exit 1
fi

mkdir -p "$MODELS_DIR"

echo "==> Downloading meta-models/Muse-Glimmer-1.5-30B-NVFP4 @ $MODEL_REV"
"${HF_BIN[@]}" meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --revision "$MODEL_REV" \
  --local-dir "$MODELS_DIR/Muse-Glimmer-1.5-30B-NVFP4"

echo "==> Downloading meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant (DFlash-2 drafter)"
"${HF_BIN[@]}" meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir "$MODELS_DIR/Muse-Glimmer-1.5-30B-NVFP4-assistant"

echo "==> Done:"
echo "    $MODELS_DIR/Muse-Glimmer-1.5-30B-NVFP4"
echo "    $MODELS_DIR/Muse-Glimmer-1.5-30B-NVFP4-assistant"
