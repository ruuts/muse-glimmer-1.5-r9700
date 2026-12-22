#!/usr/bin/env bash
# Clone pinned ggml-org/llama.cpp, apply the RDNA 4 (gfx1201) Muse-Glimmer patch,
# and build llama-server + llama-bench with ROCm/HIP.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_COMMIT="${LLAMA_COMMIT:-3e3b487943e5c9608533476ae7edf35f748074f8}"
LLAMA_DIR="${LLAMA_DIR:-$REPO_ROOT/llama.cpp}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
PATCH_FILE="$REPO_ROOT/patches/0001-rdna4-gfx1201-muse-glimmer-opt.patch"
AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1201}"
JOBS="${JOBS:-$(nproc)}"

if [[ ! -f "$PATCH_FILE" ]]; then
  echo "ERROR: patch not found at $PATCH_FILE" >&2
  exit 1
fi

if [[ ! -d "$LLAMA_DIR/.git" ]]; then
  echo "==> Cloning llama.cpp into $LLAMA_DIR"
  git clone --filter=blob:none "$LLAMA_REPO" "$LLAMA_DIR"
fi

echo "==> Checking out pinned base commit $LLAMA_COMMIT"
git -C "$LLAMA_DIR" fetch --depth=1 origin "$LLAMA_COMMIT" 2>/dev/null || git -C "$LLAMA_DIR" fetch origin
git -C "$LLAMA_DIR" checkout --force --detach "$LLAMA_COMMIT"
git -C "$LLAMA_DIR" reset --hard "$LLAMA_COMMIT"
git -C "$LLAMA_DIR" clean -fd

echo "==> Applying RDNA 4 / Muse-Glimmer HIP patch"
git -C "$LLAMA_DIR" apply --check "$PATCH_FILE"
git -C "$LLAMA_DIR" apply "$PATCH_FILE"

HIP_PATH="${ROCM_PATH:-/opt/rocm}"
CMAKE_ARGS=(
  -S "$LLAMA_DIR"
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_HIP=ON
  -DGGML_HIP_GRAPHS=ON
  -DGGML_HIP_NO_VMM=ON
  -DGGML_CUDA_FA=ON
  -DGGML_CUDA_FA_ALL_QUANTS=ON
  -DAMDGPU_TARGETS="$AMDGPU_TARGETS"
  -DLLAMA_BUILD_TESTS=OFF
)

if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS=(-G Ninja "${CMAKE_ARGS[@]}")
fi

if [[ -x "$HIP_PATH/bin/hipcc" ]]; then
  export PATH="$HIP_PATH/bin:$PATH"
fi

echo "==> Configuring CMake (AMDGPU_TARGETS=$AMDGPU_TARGETS)"
cmake "${CMAKE_ARGS[@]}"

echo "==> Building llama-server and llama-bench ($JOBS jobs)"
cmake --build "$BUILD_DIR" --target llama-server llama-bench -j "$JOBS"

echo "==> Done:"
echo "    $BUILD_DIR/bin/llama-server"
echo "    $BUILD_DIR/bin/llama-bench"
