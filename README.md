# Muse-Glimmer-1.5-30B on AMD Radeon AI PRO R9700 (`gfx1201`) — ROCm/HIP Recipe

Lossless `llama.cpp` ROCm/HIP recipe and custom RDNA 4 (`gfx1201`) kernel patch for running **`Muse-Glimmer-1.5-30B-UD-Q4_K_XL`** with **DFlash-2 speculative decoding (`n_max=15`)**, **Vision (`--mmproj`)**, and **256K context (`-c 262144`)** on a single 32 GiB AMD Radeon AI PRO R9700.

Compared to stock `llama.cpp` Vulkan (`radv`) at the same `210 W` power cap, this recipe cuts verify+draft step latency from **`81.5 ms` → `45.4 ms` (`1.80×` faster)**, pushes coding decode from **`67.8` → `127.7 tok/s` median (up to `170.1 tok/s`, or `178.1 tok/s` at `300 W`)**, boosts mixed chat/reasoning decode **`+64%` (`38.4` → `63.1 tok/s`)**, and halves short-prompt TTFT (**`366` → `198 ms`**) — while saturating **>95% of the R9700's GDDR6 memory bandwidth** with zero quantization loss.

---

## Measured Results (Single AMD Radeon AI PRO R9700 32 GiB)

Test hardware: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6, measured `604.3 GB/s` read BW / `194.1 TFLOPS` FP16→FP32 WMMA, connected via USB4/TB5 eGPU dock), Arch Linux, ROCm `10.1/10.2` (`hip-runtime-amd 10.1-2`, `rocblas 10.2-2`, `rocprim 10.2-1`), pinned `llama.cpp` commit `3e3b487`.

### 1. Quiet `210 W` Cap vs `300 W` Cap (Lossless `UD-Q4_K_XL`, `-c 131072` + `--mmproj`)

| Metric | Baseline (`Vulkan`, 210 W) | **HIP Recipe (210 W)** | **HIP Recipe (300 W)** | Hardware Ceiling | Harness |
|---|---:|---:|---:|---:|---|
| Step time (verify 16 + DFlash-2) | `81.50 ms` | **`45.35 ms`** (`1.80×`) | **`44.02 ms`** (`1.85×`) | `28.7 ms` (pure DRAM read floor) | `bench/code_bench.py` (6 prompts × 1024 tok) |
| Coding decode (median / peak) | `67.84` / `~95 tok/s` | **`127.73`** / **`170.13 tok/s`** | **`130.09`** / **`178.11 tok/s`** | `~195–210 tok/s` at `mean_len=6` | `bench/code_bench.py` (`temp=0.0`, `effort=low`) |
| Mixed chat/reasoning (`c1_decode`) | `38.42 tok/s` | **`63.05 tok/s`** (`+64%`) | **`61.22 tok/s`** | BW-bound (`mean_len ≈ 3.1`) | 6-prompt mixed panel (`temp=0.6`, `effort=medium`) |
| Cold prefill (4K / 32K) | `951` / `961 tok/s` | **`1,103`** / **`1,081 tok/s`** | **`1,209`** / **`1,146 tok/s`** | `1,816` / `1,717 tok/s` | Cold unique prompts (`temp=0.0`) |
| Short TTFT | `366.2 ms` | **`198.3 ms`** (`−46%`) | `224.9 ms` | — | Short warm-session prompt |
| Peak VRAM (`256K` / `128K` + `--mmproj`) | `22.2 GiB` (`128K`) | **`23.78 GiB`** (`256K`) / `22.05 GiB` (`128K`) | **`22.51 GiB`** (`128K`) | `31.86 GiB` available | `amd-smi` / DRM residency watchdog |

> **Why `210 W` gets 97.5% of `300 W` decode speed:** At `45.35 ms/step`, the patched HIP kernels saturate GDDR6 memory bandwidth (`MEM_CLK = 1258 MHz` at both power caps; large `Q4_K` matmuls reach `535–580 GB/s`). Raising the power cap to `300 W` boosts `GFX_CLK` (`~2350 → 2835 MHz`), which speeds up compute-bound prefill by `+6–10%` while decode only improves `+2.5%` (`−1.1 ms/step`). See [THEORY.md](THEORY.md) for the full byte/FLOP ceiling math.

### 2. Interleaved Vulkan vs HIP A/B Controls (`300 W`, same session, `bench/code_bench.py`)

| Run | Engine & KV | Load Time | `ms/step` (median) | Code Median | Code Peak |
|---|---|---:|---:|---:|---:|
| `ctl-vulkan-a` | Stock Vulkan (`-ctk q8_0 -ctv q8_0`) | `18 s` | `72.56 ms` | `80.59 tok/s` | `105.44 tok/s` |
| **`cand-hip-12`** | **Patched HIP (`-ctk f16 -ctv f16 --backend-sampling`)** | **`20 s`** | **`44.02 ms` (`1.66×`)** | **`130.09 tok/s` (`+61.4%`)** | **`178.11 tok/s` (`+68.9%`)** |
| `ctl-vulkan-b` | Stock Vulkan (`-ctk q8_0 -ctv q8_0`) | `17 s` | `73.98 ms` | `78.66 tok/s` | `102.95 tok/s` |

### 3. Qualification Gates (All PASS on Clean Build)

- **Chat & reasoning coherence**: PASS (`85.71 km/h` with separated `reasoning_content`).
- **OpenAI tool-call round-trip (lazy & eager)**: PASS (`tool_choice=auto` lazy grammar at `temp=1.0` keeps GPU backend sampling active at `48.8–49.2 ms/step` — `45.2 ms/step` at `temp=0.0` — and transitions cleanly to CPU grammar on trigger; `tool_choice=required` eager grammar falls back cleanly to CPU grammar).
- **Vision (`--mmproj`)**: PASS (accurately transcribes image text and numbers).
- **Greedy determinism (`temp=0.0`)**: PASS (bit-identical SHA-256 across repeated runs).
- **256K long-context needle retrieval**: PASS (`3/3` random codes retrieved at **8.6K**, **72.4K**, **110.5K**, and **210.4K** prompt tokens; peak VRAM **`23.78 GiB`** at `-c 262144`).

See [bench/results.md](bench/results.md) for the full step-by-step hill-climb log.

---

## What the Patch Changes (`patches/0001-rdna4-gfx1201-muse-glimmer-opt.patch`)

17 files (`+1686 / -59`) against `ggml-org/llama.cpp` @ `3e3b487943e5c9608533476ae7edf35f748074f8`:

1. **RDNA 4 `Q4_K` `mmq-few` kernels (`mmq-few.cu`, `mmq-few.cuh`, `common-context.cuh`, `ggml-cuda.cu`)**:
   - Half-warp `2×int2` `Q4_K` loads, `NWARPS=8` (and deterministic `NWARPS=16` single-pass kernel for `ne01 <= 512`, avoiding Split-K `atomicAdd` non-determinism).
   - Persistent HIP-graph-safe `mmq_few_y_buf` activation quantization cache (freed cleanly in `~ggml_backend_cuda_context()`).
   - Fused `Q4_K` `ffn_gate + ffn_up + SwiGLU` (`mul_mat_q_few_wmma_q4k_swiglu`).
   - Fused multi-projection `Q + K + V + attn_gate` (`mul_mat_q_few_wmma_q4k_multi`, merging up to 4 projections sharing one `src1` across 64 CUs).
2. **Fused norms, gated unary & inlined `q8_1` quantization (`norm.cu`, `norm.cuh`, `unary.cu`, `fusion.cu`)**:
   - 5-op dual-output `post_norm + residual_add + next_pre_norm` (`rms_norm_post_add_pre_f32`) and contiguous `float4` `unary_gated` with inlined `MMQ_Q8_1_DS_LAYOUT_DS4` WMMA quantization directly into `ctx.mmq_few_y_buf` — eliminating 155 separate `quantize` launches and activation VRAM reads per step.
3. **Fused DFlash-2 causal group convolution (`dflash2.cpp`, `fusion.cu`)**:
   - Single-pass `float4` `k_dflash2_conv_f32` kernel + subgraph matcher replacing ~360 tiny DFlash-2 conv ops per step with 20 launches.
4. **HIP `ARGSORT`, pure-greedy GPU sampling & lazy-grammar GPU sampling (`argsort.cu`, `llama.h`, `llama-sampler.h`, `llama-sampler.cpp`, `llama-context.cpp`, `common/sampling.h`, `common/sampling.cpp`, `server-context.cpp`)**:
   - Enables `GGML_OP_ARGSORT` on HIP via `rocprim::segmented_radix_sort_pairs` plus a fast shared-memory bitonic path for sparse post-top-k rows (`≤ 1024` finite entries).
   - Pure-greedy GPU fast path (`temp == 0.0`) that clears `data->logits`/`data->candidates` once sampled on GPU, eliminating a `12.9 MB`/step PCIe/USB4 D2H logits copy and 202K CPU loop.
   - Keeps GPU `--backend-sampling` active while a lazy tool-call grammar awaits its trigger (saving `6.4–10.4 ms/step` in agentic harnesses like Pi/OpenCode that attach `tools: [...]` to every request), then aborts remaining draft tokens on the trigger step and cleanly deinits/detaches the backend sampler so tool-call JSON runs on exact full-vocab CPU grammar.

---

## Requirements

- **GPU**: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM). Also compatible with other RDNA 4 (`gfx1201`) cards with ≥ 24 GiB VRAM (reduce `-c` or omit `--mmproj` on 16 GiB cards).
- **ROCm toolchain**: `hip-runtime-amd`, `rocblas`, `hipblas`, `rocprim`, `cmake`, `ninja` (tested on Arch Linux with ROCm `10.1`/`10.2`; works on Ubuntu/Fedora ROCm `6.4+`/`7.x` with `gfx1201` support).
- **Weights** (~19.6 GB disk): [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF):
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.69 GB)
  - `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.88 GB)
  - `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.06 GB)

---

## Quickstart

### 1. Build patched `llama.cpp` (ROCm/HIP `gfx1201`)

```bash
./scripts/build.sh
```

Overrides (via env vars): `LLAMA_DIR=./llama.cpp`, `BUILD_DIR=./build`, `AMDGPU_TARGETS=gfx1201`, `JOBS=$(nproc)`.

### 2. Download weights

```bash
./scripts/download.sh ./models/Muse-Glimmer-1.5-30B
```

(Requires `hf` or `huggingface-cli` installed.)

### 3. Serve

Check which HIP device index is your R9700 (`rocminfo` or `amd-smi`; if you have an AMD iGPU, the R9700 is typically `HIP_VISIBLE_DEVICES=1`, otherwise `0`):

```bash
HIP_VISIBLE_DEVICES=0 MODEL_DIR=./models/Muse-Glimmer-1.5-30B ./scripts/serve.sh
```

**Why these flags matter:**
- `-ctk f16 -ctv f16`: Muse-Glimmer has only 13 full-attention layers with 2 KV heads (`1.74 GB` at 128K in `f16`), so `f16` KV fits easily and runs faster than `q8_0` KV on RDNA 4 FlashAttention.
- `--backend-sampling`: Keeps `top_k` / `top_p` / greedy sampling on GPU using our sparse HIP `ARGSORT` + greedy fast path.
- `--load-mode dio`: Avoids Linux `mmap` page-allocation stalls under host memory/swap pressure (reliable ~20 s load).
- `--no-warmup`: Brings `/health` up in ~20 s instead of ~120 s (the very first request after startup pays a one-time ~5–10 s rocBLAS Tensile init).

### 4. Benchmark & Verify

```bash
# 6-prompt coding & step-latency benchmark
python3 bench/code_bench.py http://127.0.0.1:8080 muse-glimmer-1.5-30b 1024

# Acceptance gates: chat/reasoning, tool-call round-trip, greedy determinism, 256K needle retrieval
# (optionally pass --image /path/to/image.jpg to also test --mmproj vision)
python3 bench/qual_gates.py --base-url http://127.0.0.1:8080 --model muse-glimmer-1.5-30b --long-words 200000
```

### 5. Optional: `systemd` service

See [systemd/r9700-glimmer.service.example](systemd/r9700-glimmer.service.example) for a drop-in systemd unit template.

---

## License

Recipe scripts, benchmarks, documentation, and patch are released under the [MIT License](LICENSE) (matching upstream `llama.cpp`). Model weights remain subject to their respective upstream licenses.
