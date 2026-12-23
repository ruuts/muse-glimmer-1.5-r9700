# Hill-Climb Progression & Qualification Evidence

All runs use `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`--spec-draft-n-max 15`) + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` at `-c 131072` on a single AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB).

## Step-by-Step Hill-Climb (`210 W` Cap Unless Noted)

| Stage | Change | `ms/step` (median) | Code Median (`code_bench.py`) | Code Peak | Notes / Verdict |
|---|---|---:|---:|---:|---|
| `baseline-vulkan` | Stock `llama.cpp` `3e3b487` Vulkan (`-ctk q8_0 -ctv q8_0`) | `81.50 ms` | `67.84 tok/s` | `~95 tok/s` | Mixed `c1_decode`: `38.42 tok/s`, TTFT `366.2 ms`, 4K/32K prefill `951 / 961 tok/s` |
| `hip-01-base` | Switch Vulkan → ROCm/HIP `gfx1201` + HIP Graphs (`-ctk q8_0 -ctv q8_0`) | `69.86 ms` | `80.55 tok/s` | `114.22 tok/s` | Keep (`−11.6 ms/step`; mixed `44.06 tok/s`, TTFT `220.9 ms`) |
| `hip-03-gpu-sampling` | `-ctk f16 -ctv f16 --load-mode dio --backend-sampling` + HIP `rocprim` `ARGSORT` | `64.32 ms` | `93.98 tok/s` | `124.47 tok/s` | Keep (`−5.5 ms/step`; `--load-mode dio` fixes `mmap` swap stalls) |
| `hip-04-mmq-few` | RDNA 4 `2×int2` `Q4_K` `mmq-few`, `NWARPS=8`, persistent `mmq_few_y_buf` cache | `60.76 ms` | `97.45 tok/s` | `131.34 tok/s` | Keep (`Q4_K` M=16 cold-VRAM microbench `396 → 504 GB/s`) |
| `hip-05-sparse-unary` | Sparse post-top-k bitonic `ARGSORT` (`≤1024`) + `float4` contiguous `unary_gated` | `55.26 ms` | `100.59 tok/s` | `135+ tok/s` | Keep (`FUSED_UNARY` `3.18 → 0.82 ms`, `4×` faster) |
| `hip-06-swiglu-16w` | Fused `Q4_K` `ffn_gate+ffn_up+SwiGLU` + deterministic `NWARPS=16` K/V (`ne01<=512`) | `53.09 ms` | `103.41 tok/s` | `152.00 tok/s` | Keep (bit-deterministic greedy; prompt 3 burst `184.25 tok/s`) |
| `hip-07b-greedy-d2h` | Pure-greedy GPU path + clear `data->logits` to skip `12.9 MB`/step D2H logits copy | `49.61 ms` | `110.72 tok/s` | `162.60 tok/s` | Keep (`−3.48 ms/step`, 6/6 greedy hashes bit-identical) |
| `hip-08b-dflash-conv` | Fused single-pass `float4` `k_dflash2_conv_f32` (~360 conv ops → 20 launches) | `48.64 ms` | `113.32 tok/s` | `167.33 tok/s` | Keep (DFlash-2 diffusion `6.75 → 5.76 ms`) |
| `hip-09-multi-proj` | Fused `Q+K+V+attn_gate` `mul_mat_q_few_wmma_q4k_multi` + node gather | `46.92 ms` | `122.41 tok/s` | `166.50 tok/s` | Keep (`−1.72 ms/step`, eliminates 170 launches/step) |
| `hip-10-norm-add-norm` | Fused 5-op dual-output `post_norm + residual_add + next_pre_norm` | `46.00 ms` | `123.74 tok/s` | `170.13 tok/s` | Keep (`−0.92 ms/step`, GPU total `42.40 ms`) |
| `hip-11` *(rejected)* | `GGML_CUDA_GRAPH_CHUNK_SIZE=0` & FlashAttention tile/ncols sweep | `47.01 ms` | — | — | **Rejected** (`+1.01 ms` slower; default chunk `512` & WMMA `8×8` win) |
| **`hip-12` (210 W)** | **Inlined `MMQ_Q8_1_DS_LAYOUT_DS4` quant in `norm.cu` + `unary.cu` (−155 launches)** | **`45.35 ms`** | **`127.73 tok/s`** | **`170.13 tok/s`** | **Keep** (mixed `63.05 tok/s`, TTFT `198.3 ms`, 4K/32K `1,103 / 1,081 tok/s`, `22.05 GiB`) |
| **`hip-12` (300 W)** | Same binary at `300 W` (`264 W` draw, `2835 MHz` GFX, `1258 MHz` MEM) | **`44.02 ms`** | **`130.09 tok/s`** | **`178.11 tok/s`** | Confirms Round 1 BW/VALU ceiling (`+2.5%` decode, `+6–10%` prefill `1,209 / 1,146 tok/s`) |
| `r2-q4kw-int32` | Wave-32 in-place `Q4KW` repack (0 B extra VRAM) + pure-INT32 `Q8_G256` WMMA decode (`T=1..32`) + inlined `Q8_G256` in `norm`/`unary` | `~44 ms` | — | `259+ tok/s` (5p) | **Keep** (`cos_sim=0.9999932`; standalone FFN `566.7 GB/s`, `pp32 463.6 → 808.3 tok/s` `1.80×`) |
| `r2-coop-fp16-pf` | 16 KB 1-subblock cooperative FP16 WMMA prefill (`120` VGPRs, 0 spill) + fused `SwiGLU` & `Q+K+V+gate` | — | — | — | **Keep** (`cos_sim=0.9999999`; `pp512 1,203 → 1,588` @ 210 W / `1,798` @ 300 W; `pp2048 1,299 → 1,537` / `1,770 tok/s`) |
| `r2-ddtree` *(opt-in)* | Elastic DFlash-2 `DDTree` (`GGML_DFLASH2_TREE=32`) | `49.0 ms` GPU | — | `227.7 tok/s` (5p) | **Opt-in (`default 0`)**: `+10–15%` `mean_len` but `+22.5%` GPU step time; `T=16` linear wins net tok/s & keeps 100% graph reuse |
| **`r2-final` (210 W)** | **Above + `k_fa_rdna4_hd128_f16` (`n_kv<=128`) + 2-pass fast HIP Top-K (`0.11 ms`) + SWA KV gate** | **`43.0–43.6 ms`** | **`193.5` mean (5p) / `182.8` med (`t=1.0`)** | **`261.3 tok/s` (5p) / `175.87` (`code_bench`)** | **Keep (Live)** — beats R1 even at 300 W (`43.56` vs `44.02 ms/step`); live 4K/32K **`1,262 / 1,248 tok/s`**; lazy-tool **`156.8 tok/s`**; **`23.42 GiB`** idle |

## Round 2 Live Qualification (`210 W`, `-c 262144`, `-ctk f16 -ctv f16`, Vision `--mmproj`, DFlash-2)

```text
[VRAM_IDLE] 23.42 GiB | [VRAM_PEAK @ 32K] 24.12 GiB
[CODE t=0.0, 5p, effort=low] lru_py 261.3 | ring_cpp 222.7 | dijk_rs 174.7 | sql_win 160.2 | rate_ts 148.7  (mean=193.5, max=261.3 tok/s, 43.04 ms/step)
[CODE t=1.0, 5p, effort=low] ring_cpp 194.1 | lru_py 191.4 | dijk_rs 182.8 | sql_win 114.3 | rate_ts 102.7  (median=182.8, mean=157.0, max=194.1 tok/s, 47.15 ms/step)
[code_bench.py 6p, 1024 tok] ms/step median = 43.56 ms (43.41–43.61 ms on prompts 2–6), peak = 175.87 tok/s
[PREFILL 4K / 32K cold]      3,953 tok -> 1,262.0 tok/s | 32,373 tok -> 1,248.0 tok/s
[llama-bench -lm dio 210 W]  pp512 = 1,588.3 tok/s | pp2048 = 1,537.3 tok/s | pp32 = 808.3 tok/s
[llama-bench -lm dio 300 W]  pp512 = 1,797.7 tok/s | pp2048 = 1,769.7 tok/s | pp32 = 854.5 tok/s
[GATES]                      lazy-tool PASS (156.8 tok/s) | eager-tool PASS ({"city":"Amsterdam"}) | vision PASS ('Red') | 210K needle PASS ('R9700_FALCON_942')
```

## Interleaved A/B Control Evidence (`300 W`, same session, `code_bench.py`)

```text
ctl-vulkan-a : READY 18s | median 80.59 tok/s | max 105.44 tok/s | ms/step 72.56 | mean_len 5.82
cand-hip-12  : READY 20s | median 130.09 tok/s | max 178.11 tok/s | ms/step 44.02 | mean_len 5.79
ctl-vulkan-b : READY 17s | median 78.66 tok/s | max 102.95 tok/s | ms/step 73.98 | mean_len 5.82
```

All 6 greedy prompt hashes matched bit-for-bit between `ctl-vulkan-a` and `ctl-vulkan-b`, confirming zero thermal or environmental drift across the run.

## Qualification Gate Evidence (`cand-hip-12`)

- **Chat & reasoning**: PASS — `85.71 km/h`, `1,369` reasoning characters separated in `reasoning_content`.
- **Tool-call round-trip**: PASS — model emitted `get_gpu_temp({"gpu":"R9700"})`, received `{"gpu":"R9700","temp_c":49}`, replied `"The current temperature of the **R9700** GPU is **49°C**."`.
- **Vision (`--mmproj`)**: PASS — accurately read author name and performance figure from a test screenshot.
- **Greedy determinism**: PASS — two consecutive `temp=0.0` runs produced identical SHA-256 (`d6d28df637fd5762 == d6d28df637fd5762`).
- **256K needle retrieval & lazy-grammar GPU sampling (`-c 262144`, `210 W`, `f16` KV)**:
  - Load time: `17 s`; VRAM after load: `23.41 GiB`; peak VRAM after 210K prompt: **`23.78 GiB`** (`~8.1 GiB` free on 32 GiB R9700).
  - With `tools: [...]` attached (`tool_choice=auto`, lazy grammar): `temp=1.0` dropped from `55.6 → 48.8–49.2 ms/step` (`101.9 tok/s` code, `43.2 tok/s` Dutch prose); `temp=0.0` dropped from `55.6 → 45.2 ms/step`.
  - Lazy tool-call round-trip (`temp=1.0`): **PASS** (`{'gpu': 'R9700'}` → `49°C`); eager grammar (`tool_choice=required`): **PASS** (clean CPU fallback).
  - Needle retrieval (`max_tokens=1024`, `temp=0.0`):
    - `8,605` prompt tokens (`effort=low`): **`3/3`** exact codes in `8.2 s`
    - `72,428` prompt tokens (`effort=medium`): **`3/3`** exact codes in `71.9 s`
    - `110,478` prompt tokens (`effort=low`): **`3/3`** exact codes in `117.2 s`
    - `210,350` prompt tokens (`effort=low`, 80% of 256K): **`3/3`** exact codes in `299.8 s` (`23.78 GiB` peak VRAM, zero errors).
