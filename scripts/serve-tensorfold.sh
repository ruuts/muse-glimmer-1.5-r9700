#!/usr/bin/env bash
# Launch Muse-Glimmer-1.5-30B-NVFP4 on TensorFold HIP (r9700-v6) with DFlash-2 Best-First Tree + Vision.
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
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-0}"
PROFILE="${PROFILE:-balanced}" # balanced (T=48, 98K) or peak-code (T=64, 131K)

# If your system has an AMD iGPU (device 0) + R9700 (device 1), set HIP_VISIBLE_DEVICES=1.
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="${TF_PREFIX}/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ "$PROFILE" == "peak-code" ]]; then
  export TF_DRAFT_NODES="${TF_DRAFT_NODES:-63}"
  export TF_MG_TREE_BRANCH="${TF_MG_TREE_BRANCH:-8}"
  export TF_MG_TREE_SCALE="${TF_MG_TREE_SCALE:-1.2}"
  export TF_MG_SHORTLIST_ROWS="${TF_MG_SHORTLIST_ROWS:-131072}"
else
  export TF_DRAFT_NODES="${TF_DRAFT_NODES:-47}"
  export TF_MG_TREE_BRANCH="${TF_MG_TREE_BRANCH:-4}"
  export TF_MG_TREE_SCALE="${TF_MG_TREE_SCALE:-1.5}"
  export TF_MG_SHORTLIST_ROWS="${TF_MG_SHORTLIST_ROWS:-98304}"
fi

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
