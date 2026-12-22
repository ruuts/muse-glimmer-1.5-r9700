# Theoretical Ceilings — Muse-Glimmer-1.5-30B on AMD Radeon AI PRO R9700 (`gfx1201`)

## 1. Measured Hardware (R9700 32 GiB GDDR6, 210 W Cap)

Measured directly with a standalone HIP microbenchmark (`hipcc --offload-arch=gfx1201 -O3`) on an idle card:

| Metric | Spec | Measured (median) | Measured (max) | Notes |
|---|---:|---:|---:|---|
| Device read-only BW (512 MiB) | 640 GB/s | **604.3 GB/s** | 626.7 GB/s | Closest to weight streaming (exceeds 64 MiB Infinity Cache 8×) |
| Device copy BW (256 MiB R + 256 MiB W) | 640 GB/s | **556.5 GB/s** | 564.7 GB/s | Bidirectional copy |
| WMMA FP16→FP32 (short, 0.1 TFLOP) | ~191 TFLOPS | **196.3 TFLOPS** | 198.0 TFLOPS | `gfx1201` wave32 16×16×16 WMMA across 32 WGPs (64 CUs) |
| WMMA FP16→FP32 (sustained, 1.1 TFLOP) | ~191 TFLOPS | **194.1 TFLOPS** | 202.2 TFLOPS | Minimal droop at 210 W |
| VRAM | 32 GiB | 31.86 GiB | — | Target cap: ≤ 30.5 GiB |

## 2. Model Byte & FLOP Inventory

### Target: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.686 GB)
- **Architecture**: Dense 52-layer transformer (`n_embd = 6656`, `n_ff = 19968`, `n_head = 32`, `n_head_kv = 2`, `head_dim = 128`, `n_vocab = 202048`).
- **Attention pattern**: 39 SWA-2048 layers + **13 full-attention layers** (`[SWA, SWA, SWA, Full] × 13`), plus gated attention (`attn_gate`).
- **Quantization**: All 418 linear weight tensors are `Q4_K`; norms are `F32`.

| Component | GB per target forward | Notes |
|---|---:|---|
| Dense FFN (52 layers, `Q4_K`) | 11.664 | `gate`, `up`, `down` |
| Attention (52 layers, `Q4_K`) | 2.493 | `q`, `k`, `v`, `attn_gate`, `o` |
| Norms (`F32`) | 0.016 | pre/post attn & FFN norms |
| LM Head (`output.weight`, `Q4_K`) | 0.757 | `6656 × 202048` |
| *Token embeddings (`token_embd.weight`)* | *(0.757 — sparse lookup)* | Only 1–16 rows read via `get_rows` |
| **Target total per forward** | **14.930 GB** | Same weight bytes for M=1 or M=16 verify |

### Drafter: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.884 GB)
- **Architecture**: 5-layer DFlash-2 block-diffusion drafter (`block_size = 16`, `n_head = 32`, `n_head_kv = 8`, `selector_rank = 256`, `selector_top_k = 16`, `target_layers = [2, 14, 26, 38, 50]`).
- **Single block-diffusion pass drafts up to 15 tokens in parallel** (reads draft weights once per step, not 15×).
- **Shared LM head**: Shares the target's full 202K-vocab `output.weight` (`0.757 GB`).

| Component | GB per DFlash-2 step |
|---|---:|
| Target verify (M=16) | 14.930 |
| DFlash-2 inject (`fc` + 5× `wk,wv`) + 5-layer diffusion (`Q4_K` + `BF16` conv) | 1.661 |
| Draft shared LM head (`output.weight`, `Q4_K`) | 0.757 |
| **Total DRAM read per verify+draft step** | **17.348 GB** |

### KV Cache
- 13 full-attention layers × 2 (K+V) × 2 KV heads × 128 head_dim = 6,656 elements/token.
- `q8_0` KV: **7,072 B/tok** → **0.93 GB at 128K** (+ ~40 MB fixed for 39 SWA-2048 layers).
- `f16` KV: **13,312 B/tok** → **1.74 GB at 128K** — fits in 32 GiB with ~9–10 GiB headroom even with `mmproj` (`2.06 GB`) loaded, and runs faster on RDNA 4 FlashAttention.

## 3. Theoretical Ceilings (at `604.3 GB/s` Read BW / `194.1 TFLOPS` WMMA)

### Step-time Floor (short context, `UD-Q4_K_XL`)
- **Pure DRAM weight-streaming floor**: `17.348 GB / 604.3 GB/s = 28.7 ms/step` (at copy BW `556.5 GB/s`: `31.2 ms/step`).
- **Compute check at M=16**: `2 × 26.51B × 16 = 0.848 TFLOP` → at `50%` of `194.1 TFLOPS` (`97 TFLOPS`), compute is only **8.7 ms** (< 28.7 ms BW floor), so M=16 verify stays **memory-bandwidth bound** once RDNA 4 WMMA (`mmq-few`) is used.
- **Achieved (`hip-12`)**: `45.35 ms/step` (`42.57 ms` GPU + `~2.8 ms` host/DFlash overhead) at `210 W`, and `44.02 ms/step` at `300 W`. Individual large `Q4_K` matmuls reach `535–580 GB/s` (>90–95% of copy/read peak), confirming GDDR6 bandwidth saturation.

### Decode Ceiling (`c1`, short / 4K / 32K / 128K context)

| Mode | Accepted `a` | 4K Ceiling | 32K Ceiling | 128K Ceiling |
|---|---:|---:|---:|---:|
| No speculation (M=1) | 1.0 | 40 tok/s | 40 tok/s | 38 tok/s |
| DFlash-2 (mixed prose, `temp=0.6`) | 3.0 | 104 tok/s | 103 tok/s | 99 tok/s |
| DFlash-2 (mixed/code, low-think) | 4.5 | 156 tok/s | 155 tok/s | 148 tok/s |
| DFlash-2 (code gen) | 6.0 | 209 tok/s | 206 tok/s | 198 tok/s |
| DFlash-2 (high-accept code) | 8.0 | 278 tok/s | 275 tok/s | 265 tok/s |

### Practical Prefill Ceiling (50% of `194.1 TFLOPS` = `97.05 TFLOPS`)
- **4K**: `1,816 tok/s` (achieved: `1,103` @ 210 W, `1,209 tok/s` @ 300 W)
- **32K**: `1,717 tok/s` (achieved: `1,081` @ 210 W, `1,146 tok/s` @ 300 W)
- **128K**: `1,449 tok/s`

## 4. Why Pushing Past ~180–200 tok/s Sustained Requires Fewer Bytes/Step

Raising the R9700 power limit from `210 W` (`~2350 MHz` GFX) to `300 W` (`2835 MHz` GFX, `+21%` clock) kept `MEM_CLK = 1258 MHz` unchanged and only reduced decode step time from `45.35` to `44.02–44.38 ms` (`+2.5%`). With `UD-Q4_K_XL` reading `17.35 GB` per verify+draft step, clearing `200+ tok/s` sustained across general prompts on a single R9700 requires reducing weight bytes per step (e.g., `IQ4_XS` / `Q3_K` / 3-bit EXL3) rather than further GPU compute optimizations.
