#!/usr/bin/env bash
# Launch Muse-Glimmer-1.5-30B-NVFP4 on TensorFold HIP (r9700-v7 over release-v2)
# with T=64 Best-First Tree, adaptive c1/c16 calibration, pre-pinned HostPool prompt cache, and Vision.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TF_PREFIX="${TF_PREFIX:-$REPO_ROOT/tensorfold-muse-glimmer/zig-out/native-hip}"
TF_BIN="${TF_BIN:-$TF_PREFIX/bin/tensorfold-native}"
MODEL_DIR="${MODEL_DIR:-$REPO_ROOT/models/Muse-Glimmer-1.5-30B-NVFP4}"
DRAFTER_DIR="${DRAFTER_DIR:-$REPO_ROOT/models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-460800}"
PARALLEL="${PARALLEL:-16}"
MODEL_NAME="${MODEL_NAME:-muse-glimmer-1.5-30b}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-4}"

# If your system has an AMD iGPU (device 0) + R9700 (device 1), set HIP_VISIBLE_DEVICES=1.
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="${TF_PREFIX}/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

for p in "$TF_BIN" "$MODEL_DIR" "$DRAFTER_DIR"; do
  if [[ ! -e "$p" ]]; then
    echo "ERROR: missing required path: $p" >&2
    exit 1
  fi
done

exec "$TF_BIN" serve "$MODEL_DIR" \
  --name "$MODEL_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --no-update-check \
  --context "$CTX" \
  --parallel "$PARALLEL" \
  --drafter "$DRAFTER_DIR" \
  --vision \
  --prompt-cache-gib "$PROMPT_CACHE_GIB" \
  --decode-share 0.25 \
  --loop-guard \
  --idle-unload 3600 \
  "$@"
