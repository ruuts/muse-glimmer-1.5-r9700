#!/usr/bin/env bash
# Build TensorFold HIP (gfx1201) for Muse-Glimmer-1.5-30B-NVFP4 with jayleaton's release-v1
# 146-patch base plus our r9700-v6 optimization patch (0002-tensorfold-hip-r9700-v6.patch).
#
# Requirements:
#   - Zig 0.17.x (matching ashhart/TensorFold)
#   - ROCm toolchain (hipcc, rocm-device-libs, hip-runtime-amd, amdsmi)
#   - cmake, ninja, git (for optional xgrammar libtfgrammar.so build)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TENSORFOLD_REPO="${TENSORFOLD_REPO:-https://github.com/ashhart/TensorFold.git}"
TENSORFOLD_BASE="${TENSORFOLD_BASE:-c7c270d1652f30851310bdcef40ce1abda8afd3b}"
JAYLEATON_REPO="${JAYLEATON_REPO:-https://github.com/jayleaton/muse-glimmer-30b-tensorfold.git}"
JAYLEATON_COMMIT="${JAYLEATON_COMMIT:-2b6668c}"
JAYLEATON_DIR="${JAYLEATON_DIR:-$REPO_ROOT/upstream-jayleaton}"
TF_DIR="${TF_DIR:-$REPO_ROOT/tensorfold-muse-glimmer}"
PATCH_V6="$REPO_ROOT/patches/0002-tensorfold-hip-r9700-v6.patch"
GPU="${GPU:-gfx1201}"
ZIG="${ZIG:-$(command -v zig)}"
HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
HIP_DEVICE_LIB="${HIP_DEVICE_LIB:-$ROCM_PATH/amdgcn/bitcode}"

if [[ ! -f "$PATCH_V6" ]]; then
  echo "ERROR: patch not found at $PATCH_V6" >&2
  exit 1
fi

if [[ ! -d "$JAYLEATON_DIR/.git" ]]; then
  echo "==> Cloning jayleaton/muse-glimmer-30b-tensorfold (release-v1 base patches)"
  git clone --filter=blob:none "$JAYLEATON_REPO" "$JAYLEATON_DIR"
fi
git -C "$JAYLEATON_DIR" fetch origin
git -C "$JAYLEATON_DIR" checkout --force "$JAYLEATON_COMMIT"

if [[ ! -d "$TF_DIR/.git" ]]; then
  echo "==> Cloning ashhart/TensorFold into $TF_DIR"
  git clone --filter=blob:none "$TENSORFOLD_REPO" "$TF_DIR"
fi

echo "==> Checking out pinned TensorFold base $TENSORFOLD_BASE"
git -C "$TF_DIR" fetch origin "$TENSORFOLD_BASE" 2>/dev/null || git -C "$TF_DIR" fetch origin
git -C "$TF_DIR" checkout --force --detach "$TENSORFOLD_BASE"
git -C "$TF_DIR" reset --hard "$TENSORFOLD_BASE"
git -C "$TF_DIR" clean -fd

echo "==> Applying jayleaton release-v1 patch stack (146 patches)"
PATCH_DIR="$JAYLEATON_DIR/recipes/muse-glimmer-nvfp4/patches"
for p in "$PATCH_DIR"/*.patch; do
  git -C "$TF_DIR" apply "$p"
done

echo "==> Applying r9700-v6 optimization patch"
git -C "$TF_DIR" apply --check "$PATCH_V6"
git -C "$TF_DIR" apply "$PATCH_V6"

echo "==> Building tensorfold-native (HIP $GPU)"
(
  cd "$TF_DIR/zig"
  HIPCC="$HIPCC" ROCM_PATH="$ROCM_PATH" HIP_DEVICE_LIB="$HIP_DEVICE_LIB" \
    "$ZIG" build native-hip \
      -Doptimize=ReleaseFast \
      -Dhip-arch="$GPU" \
      -Dhipcc="$HIPCC" \
      -Drocm-path="$ROCM_PATH" \
      -Dhip-device-lib="$HIP_DEVICE_LIB" \
      --prefix "$TF_DIR/zig-out/native-hip"
)

echo "==> Done:"
echo "    $TF_DIR/zig-out/native-hip/bin/tensorfold-native"
echo "    Note: For structured JSON / required tool calls (xgrammar), also build libtfgrammar.so"
echo "    into $TF_DIR/zig-out/native-hip/lib/ via jayleaton/tensorfold-recipe-kit."
