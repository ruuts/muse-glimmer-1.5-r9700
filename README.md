# Muse-Glimmer-1.5-30B on AMD Radeon AI PRO R9700 (`gfx1201`) — ROCm/HIP Recipe

Lossless `llama.cpp` ROCm/HIP recipe and custom RDNA 4 (`gfx1201`) kernel patch for running **`Muse-Glimmer-1.5-30B-UD-Q4_K_XL`** with **DFlash-2 speculative decoding (`n_max=15`)**, **Vision (`--mmproj`)**, and **256K context (`-c 262144`)** on a single 32 GiB AMD Radeon AI PRO R9700.

Compared to stock `llama.cpp` Vulkan (`radv`) at the same quiet `210 W` power cap, **Round 2** cuts verify+draft step latency from **`81.5 ms` → `43.0–43.6 ms` (`1.88×` faster)**, pushes coding decode up to **`261.3 tok/s` peak (`193.5 tok/s` mean at `temp=0.0`, `182.8 tok/s` median / `194.1 tok/s` peak at `temp=1.0`, and `175.9 tok/s` peak on the 6-prompt `code_bench.py` suite)**, lifts live cold 4K/32K prefill from **`951 / 961` → `1,262 / 1,248 tok/s` (`+30–33%`, and `1,588 / 1,537 tok/s` on `llama-bench` at `210 W` or `1,798 / 1,770 tok/s` at `300 W`)**, and fits the full 256K `f16` KV + Vision + DFlash-2 stack in **`23.42 GiB` idle (`~24.1 GiB` active)** with **0.00% quantization loss**.

---

## Measured Results (Single AMD Radeon AI PRO R9700 32 GiB)

Test hardware: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6, measured `604.3 GB/s` read BW / `194.1 TFLOPS` FP16→FP32 WMMA, connected via USB4/TB5 eGPU dock), Arch Linux, ROCm `10.1/10.2` (`hip-runtime-amd 10.1-2`, `rocblas 10.2-2`, `rocprim 10.2-1`), pinned `llama.cpp` commit `3e3b487`.

### 1. Stock Vulkan vs Round 1 HIP vs Round 2 HIP (`UD-Q4_K_XL`, `-c 262144` + `--mmproj` + DFlash-2)

| Metric | Stock Vulkan (`210 W`) | Round 1 HIP (`210 W`) | **Round 2 HIP (`210 W`)** | **Round 2 HIP (`300 W`)** | Harness |
|---|---:|---:|---:|---:|---|
| Step time (`temp=0.0`, verify 16 + DFlash-2) | `81.50 ms` | `45.35 ms` (`1.80×`) | **`43.0–43.6 ms`** (`1.88×`) | — *(beats R1 `44.02 ms` @ 300 W)* | Live server (`-c 262144`, `f16` KV) |
| Step time (`temp=1.0`, sampling active) | — | `48.8–49.2 ms` | **`47.15 ms`** | — | 5-prompt code (`temp=1.0`, `effort=low`) |
| 5-prompt code (`temp=0.0`, `effort=low`) | — | — | **`193.5` mean / `261.3 tok/s` peak** | — | `lru_py 261.3`, `ring_cpp 222.7`, `dijk_rs 174.7` |
| 5-prompt code (`temp=1.0`, `effort=low`) | — | — | **`182.8` median / `194.1 tok/s` peak** | — | `ring_cpp 194.1`, `lru_py 191.4`, `dijk_rs 182.8` |
| 6-prompt `code_bench.py` (`ms/step` / peak) | `81.50 ms` / `~95` | `45.35 ms` / `170.13` | **`43.56 ms`** / **`175.87 tok/s`** | — | `bench/code_bench.py` (`1024 tok`, `temp=0.0`) |
| Lazy tool-call decode (`tools: [...]`) | `~85 ms` | `45.2–49.2 ms` | **`156.8 tok/s`** | — | `tool_choice=auto`, GPU backend sampling active |
| Live cold prefill (4K / 32K) | `951` / `961 tok/s` | `1,103` / `1,081 tok/s` | **`1,262`** / **`1,248 tok/s`** (`+30–33%`) | — | Live `llama-server` (`-c 262144`, cold prompt) |
| `llama-bench` prefill (`pp512` / `pp2048`) | — | `1,203` / `1,299 tok/s` | **`1,588`** / **`1,537 tok/s`** (`+32% / +18%`) | **`1,798`** / **`1,770 tok/s`** (`+49% / +36%`) | `llama-bench -lm dio -fa 1` |
| `llama-bench` verify batch (`pp32`) | — | `463.6 tok/s` (`69.0 ms`) | **`808.3 tok/s`** (`38.3 ms`, `1.80×`) | **`854.5 tok/s`** (`1.84×`) | `llama-bench -lm dio -fa 1` |
| VRAM (`256K` + `--mmproj` + DFlash-2) | `22.2 GiB` (`128K`) | `23.41 GiB` idle / `23.78 GiB` peak | **`23.42 GiB` idle / `24.12 GiB` @ 32K** | — | **0 B extra steady-state VRAM** (in-place `Q4KW`) |

> **Why `210 W` vs `300 W` diverges on prefill but not decode:** In Round 2, our Wave-32 in-place `Q4KW` + pure-INT32 `Q8_G256` WMMA decode kernels stream all 52 layers + LM head (`14.93 GB`) in `28.7 ms` (`~520 GB/s` sustained across every projection, `567 GB/s` on FFN), saturating GDDR6 bandwidth at `MEM_CLK = 1258 MHz` regardless of power cap. Conversely, our 16 KB cooperative FP16 WMMA prefill kernel hits the `210 W` board power cap (`206/210 W`, throttling `sclk` ~2.95 → ~2.2 GHz), so lifting the cap to `300 W` unlocks another **`+13–15%`** prefill (`1,798 tok/s` on `pp512`, `1,770 tok/s` on `pp2048`). See [THEORY.md](THEORY.md) for the updated byte/FLOP analysis.

### 2. Interleaved Vulkan vs HIP A/B Controls (`300 W`, Round 1 baseline reference, `bench/code_bench.py`)

| Run | Engine & KV | Load Time | `ms/step` (median) | Code Median | Code Peak |
|---|---|---:|---:|---:|---:|
| `ctl-vulkan-a` | Stock Vulkan (`-ctk q8_0 -ctv q8_0`) | `18 s` | `72.56 ms` | `80.59 tok/s` | `105.44 tok/s` |
| `cand-hip-12` (R1) | Patched HIP R1 (`-ctk f16 -ctv f16 --backend-sampling`) | `20 s` | `44.02 ms` (`1.66×`) | `130.09 tok/s` (`+61.4%`) | `178.11 tok/s` (`+68.9%`) |
| **`round-2` (210 W!)** | **Patched HIP R2 (`Q4KW` + `Q8_G256` + Coop FP16 + `-c 262144`)** | **`17 s`** | **`43.56 ms` (`1.69×` @ 210 W!)** | — *(261.3 peak on 5-prompt)* | **`175.87 tok/s`** |
| `ctl-vulkan-b` | Stock Vulkan (`-ctk q8_0 -ctv q8_0`) | `17 s` | `73.98 ms` | `78.66 tok/s` | `102.95 tok/s` |

### 3. Qualification Gates (All PASS on Clean Build)

- **Chat & reasoning coherence**: PASS (`85.71 km/h` with separated `reasoning_content`).
- **OpenAI tool-call round-trip (lazy & eager)**: PASS (`tool_choice=auto` lazy grammar keeps GPU backend sampling active at **`156.8 tok/s`** and transitions cleanly to CPU grammar on trigger; eager tool call returns exact JSON args `{"city":"Amsterdam"}`).
- **Vision (`--mmproj`)**: PASS (correctly identifies images & reads screenshots).
- **Greedy determinism (`temp=0.0`)**: PASS (bit-identical hashes across repeated runs).
- **256K long-context needle retrieval**: PASS (exact needle retrieved at **207,800** prompt tokens with `-c 262144` and zero OOM).

See [bench/results.md](bench/results.md) for the full Round 1 + Round 2 hill-climb log.

---

## What the Patch Changes (`patches/0001-rdna4-gfx1201-muse-glimmer-opt.patch`)

26 files (`+4102 / -85`) against `ggml-org/llama.cpp` @ `3e3b487943e5c9608533476ae7edf35f748074f8`:

1. **Wave-32 In-Place `Q4_K` → `Q4KW` Repack & Pure-INT32 `Q8_G256` WMMA Decode (`q4kw-rdna4.cuh`, `mmq-few.cu`, `mmq-few.cuh`, `mm.cu`, `ggml-cuda.cu`)**:
   - Lazily repacks `Q4_K` `MUL_MAT` weight tensors in-place into contiguous Wave-32 `q4kw_tile` superblocks (`sizeof(q4kw_tile) == 16 * sizeof(block_q4_K) == 2,304 B` → **0 B steady-state extra VRAM**; uses a temporary 32 MiB strip buffer before HIP graph capture, cleans up on buffer free, skips `token_embd` and non-`MUL_MAT` tensors; kill-switch `GGML_HIP_NO_Q4KW=1`).
   - Pure-INT32 back-to-back `v_wmma_i32_16x16x16_iu8` decode (`T = 1..32`) with per-256 activation quantization (`Q8_G256`, `ds_layout = 99`), zero-spill 2-pass fused `ffn_gate + ffn_up + SwiGLU` (`k_q4kw_decode_glu`), and fused multi-projection `Q + K + V + attn_gate` (`k_q4kw_decode_multi`). Verified `cos_sim = 0.9999932` vs FP64 reference; sustains `566.7 GB/s` on FFN (`520 GB/s` across all 52 layers + LM head).
2. **16 KB Cooperative-Dequant FP16 WMMA Prefill (`q4kw-rdna4.cuh`, `mm.cu`, `fusion.cu`)**:
   - 1-subblock cooperative dequantization (`120` VGPRs, `0` scratch spill, `16 KB` LDS) feeding `16×16×16` FP16 WMMA tiles (`k_q4kw_prefill_f16_coop`), plus fused `SwiGLU` (`k_q4kw_prefill_f16_coop_swiglu`) and fused `Q + K + V + attn_gate` (`k_q4kw_prefill_f16_coop_multi`) for full 64-CU occupancy on thin K/V projections. Verified `cos_sim = 0.9999999` vs FP64 reference.
3. **Fused Norms, Gated Unary & Inlined `Q8_G256` Quantization (`norm.cu`, `norm.cuh`, `unary.cu`, `fusion.cu`)**:
   - 5-op dual-output `post_norm + residual_add + next_pre_norm` (`rms_norm_post_add_pre_f32`) and contiguous `float4` `unary_gated` with inlined `Q8_G256` (`ds_layout = 99`) quantization directly into persistent `ctx.mmq_few_y_buf`, eliminating 153 separate activation quantization launches per step.
4. **RDNA 4 Short-KV FlashAttention & Fast 2-Pass HIP Top-K (`fattn.cu`, `top-k.cu`, `dflash2.cpp`)**:
   - Dedicated `k_fa_rdna4_hd128_f16` kernel (`n_kv <= 128`, `q <= 32`, `DKQ=DV=128`, `F16` K/V) avoiding split-K/fixup overhead on short prompts (`GGML_HIP_NO_FA128=1` kill-switch).
   - 2-pass fast HIP Top-K (`k_top_k_fast_p1`/`p2`) for `k <= 32, nrows <= 64, ncols > 4096` (cuts DFlash-2's `202,048 × 16, k=16` selector from 5 radix passes to 1 scan in `0.11 ms`).
   - Single-pass `float4` `k_dflash2_conv_f32` replacing ~360 tiny DFlash-2 conv ops per step with 20 launches.
5. **HIP `ARGSORT`, Pure-Greedy GPU Sampling, Lazy-Grammar GPU Sampling & Opt-In Elastic DDTree (`argsort.cu`, `llama.h`, `llama-sampler.*`, `llama-context.cpp`, `llama-graph.*`, `common/sampling.*`, `common/speculative.*`, `common/common.cpp`, `server-context.cpp`)**:
   - Enables `GGML_OP_ARGSORT` on HIP via `rocprim::segmented_radix_sort_pairs` + sparse shared-memory bitonic path (`≤ 1024` finite entries).
   - Pure-greedy GPU fast path (`temp == 0.0`) skipping the `12.9 MB`/step PCIe/USB4 D2H logits copy.
   - Keeps GPU `--backend-sampling` active while a lazy tool-call grammar awaits its trigger (saving `6.4–10.4 ms/step` in agentic harnesses like Pi/OpenCode), cleanly transitioning to exact CPU grammar on trigger.
   - Opt-in DFlash-2 Elastic `DDTree` verification (`GGML_DFLASH2_TREE=32`; default `0` since `T=16` linear achieves higher net tok/s and 100% graph reuse on R9700 `Q4_K_XL`).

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
