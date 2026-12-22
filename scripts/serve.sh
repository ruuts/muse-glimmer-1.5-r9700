#!/usr/bin/env bash
# Launch Muse-Glimmer-1.5-30B with DFlash-2 + Vision using the benchmarked R9700 HIP flags.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-$REPO_ROOT/build/bin/llama-server}"
MODEL_DIR="${MODEL_DIR:-$REPO_ROOT/models/Muse-Glimmer-1.5-30B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-131072}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
MODEL_ALIAS="${MODEL_ALIAS:-muse-glimmer-1.5-30b}"
ENABLE_VISION="${ENABLE_VISION:-1}"

# If your system has an AMD iGPU (device 0) + R9700 (device 1), set HIP_VISIBLE_DEVICES=1.
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

MODEL_FILE="$MODEL_DIR/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
DRAFT_FILE="$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
MMPROJ_FILE="$MODEL_DIR/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"

for f in "$LLAMA_SERVER" "$MODEL_FILE" "$DRAFT_FILE"; do
  if [[ ! -e "$f" ]]; then
    echo "ERROR: missing required file: $f" >&2
    exit 1
  fi
done

VISION_ARGS=()
if [[ "$ENABLE_VISION" == "1" ]]; then
  if [[ ! -e "$MMPROJ_FILE" ]]; then
    echo "ERROR: missing mmproj file: $MMPROJ_FILE (set ENABLE_VISION=0 to run text-only)" >&2
    exit 1
  fi
  VISION_ARGS=(--mmproj "$MMPROJ_FILE")
fi

exec "$LLAMA_SERVER" \
  -m "$MODEL_FILE" \
  -md "$DRAFT_FILE" \
  "${VISION_ARGS[@]}" \
  --load-mode dio \
  --no-warmup \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 15 \
  --reasoning-effort "$REASONING_EFFORT" \
  --backend-sampling \
  -np 1 \
  --alias "$MODEL_ALIAS" \
  -ngl 999 \
  -ngld 999 \
  -c "$CTX" -b 2048 -ub 2048 -ctk f16 -ctv f16 \
  --flash-attn on \
  --temp 1.0 \
  --top-p 0.95 \
  --top-k 64 \
  --jinja \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
