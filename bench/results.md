# Hill-Climb Progression & Qualification Evidence

---

## Track 1: TensorFold HIP NVFP4 (`r9700-v6`, Single R9700 @ `300 W`, `460,800` ctx, `i8_wht` KV, DFlash-2, Vision, `--prompt-cache-gib 0`)

Built on `jayleaton/muse-glimmer-30b-tensorfold` (`release-v1`, 146 patches over `ashhart/TensorFold @ c7c270d165`) serving official `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`rev 10be8b0a`) + `Muse-Glimmer-1.5-30B-NVFP4-assistant`.

| Run | Commit / Config | Startup | Cold 4K / 8K / 32K PP | DFlash-2 (`c1`) | Verify (`1/16/24/32/48`) | `c1` Code (`lru_py` / 5p mean) | `c1` EN Prose (`en_ai` / `en_gpu`) | `c1` NL Prose (`nl_ai`) | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `@jayleaton` v1 (claimed) | `0eea3aed` (`300 W`) | — | `2,436 / — / 2,317` | — | — | `141.1` (`x1`) | `81.8` (chat) | — | Reference |
| `v1-stock` on our R9700 | `0eea3aed` (`210 W / 300 W`) | `~8 min` | `1,656 / — / 1,273` (`2,033` @300W) | `14.43 ms` | `29.5 / 32.0 ms` | `119–220` | — | — | Local baseline |
| `r9700-v2` | 1-slab 64 MiB pinned loader, W4A8 FP8 + TALL prefill, native HIP DFlash-2 + 49K shortlist | **`28.0 s`** | **`3,455 / 3,473 / 3,241`** | `5.77 ms` | `29.46 / 32.02 / — / 34.39` | `223.2 / 173` | `— / 61.0` | `45.3` | **KEEP** |
| `r9700-v3` | Best-First Draft Tree (`T=48`) + depth-RoPE + 1-launch GPU KV compaction (`2 µs`) | `30.4 s` | `3,455 / 3,473 / 3,241` | `5.96 ms` | `29.43 / 32.23 / 32.39 / 34.68 / 37.75` | `224.0 / 177.0` | `90.4 / 84.5` | `50.8` | **KEEP** |
| `r9700-v4` (`W=2`, `DRAFT_FP8=1`) | `nv4_fp8` `W=2` + `DRAFT_FP8=1` + `f48` + `98K` shortlist | `30 s` | same | `6.28–6.38 ms` | `29.71 / 32.25 / 33.30 / 35.49 / 37.30` | `245.7–259.7` | `97.6 / 77.6` | `50.6` | **REJECT** `W=2` & `DRAFT_FP8=1`; **KEEP** `f48` + `98K` |
| `r9700-v4` (`bf16_98k`) | Exact W4A16 BF16 (`r16`/`r32`) for `M<=32` + `98K` shortlist | `30 s` | same | `6.34 ms` | `27.58 / 30.99 / 32.21 / 34.69 / 37.95` | `263.0 / 192.2` | `113.1 / 82.1` | `55.0` | **KEEP** (`−1.65 to −2.27 ms` verify) |
| `r9700-v5` (serial `r16` tail) | `tf_mg_nv4_tail_r16` on `M=2..16` | `30 s` | same | `6.23 ms` | `30.08 / 73.65 / 30.74 / 33.75` | — | — | — | **REJECT** serial `r16` for `M>1`; **KEEP** parallel `SandwichTail` (`r32`) |
| **`r9700-v6` (`98K`, `T=48, b=4, s=1.5`)** | **WMMA12 DFlash-2 convs (`4.30 ms`), W4A16 `r16` + parallel `SandwichTail` (`17..32`), `f48`, `T=48`** | **`29.5 s`** | **`3,455 / 3,473 / 3,241`** (`3,083–3,164` SSE) | **`4.30 ms`** | **`27.55 / 30.95 / 31.60 / 33.83 / 37.18`** | **`285.6 / 197.0`** | **`181.8 / 94.1`** | **`60.4`** | **WINNER (balanced default)** |
| **`r9700-v6` (`131K`, `T=64, b=8, s=1.2`)** | Same binary, runtime env `TF_DRAFT_NODES=63 TF_MG_TREE_BRANCH=8 TF_MG_TREE_SCALE=1.2 TF_MG_SHORTLIST_ROWS=131072` | **`29.5 s`** | **`3,455 / 3,473 / 3,241`** (`3,066–3,164` SSE) | **`4.54 ms`** (`wide=0`) | **`27.56 / 30.98 / 31.60 / 34.27 / 37.78 / 39.40`** | **`305.4`** (`297.8` srv) / **`203.4`** (`s=1.35`) | **`142.4 / 97.0`** | **`54.8`** | **WINNER (peak `c1` code `>= 300`, 0 widening)** |

### Track 1 BetterBench Evidence (`GGZ14/betterbench 26.12.2.2`, `r9700-v6` Balanced Default, `300 W`, `--prompt-cache-gib 4`)

Settings matching `jayleaton/muse-glimmer-30b-tensorfold` `recipe.toml` (`corpus v1.0`, `passes=6`, `warmup=2`, `temp=0.7`, `top_p=0.95`, `top_k=20`, `prefill_depths=[2000, 8000, 16000, 32000, 64000, 106000]`, `concurrency=[1, 2, 4, 8]`):

```text
[Single-stream batch=1, temp=0.7, thinking=on]
  chat          : 210.9 tok/s (med) | 6.91 tok/update | update p50 37.2 ms
  code          : 140.5 tok/s (med) | 5.37 tok/update | update p50 37.8 ms
  file_edit     : 178.1 tok/s (med) | 6.87 tok/update | update p50 37.9 ms
  json          : 179.7 tok/s (med) | 7.16 tok/update | update p50 37.8 ms
  math          : 181.3 tok/s (med) | 7.05 tok/update | update p50 38.1 ms
  prose         : 125.9 tok/s (med) | 4.69 tok/update | update p50 38.4 ms
  reasoning     : 114.5 tok/s (med) | 4.13 tok/update | update p50 38.1 ms
  summarization : 219.1 tok/s (med) | 8.75 tok/update | update p50 38.1 ms
  Weighted combined median: 150.6 tok/s | update p99 60.3 ms | TTFT p50 219 ms

[Cold Prefill Sweep (unique nonce, with 4 GiB RAM prompt-cache enabled over USB4)]
  target   2,000 ( 1,656 tok): 2,115.3 tok/s med (2,143.7 p99) | TTFT 786.8 ms
  target   8,000 ( 6,052 tok): 2,742.8 tok/s med (2,790.1 p99) | TTFT 2,207.1 ms
  target  16,000 (11,939 tok): 2,764.3 tok/s med (2,877.4 p99) | TTFT 4,316.5 ms
  target  32,000 (23,701 tok): 2,809.3 tok/s med (2,883.7 p99) | TTFT 8,415.3 ms
  target  64,000 (47,153 tok): 2,732.2 tok/s med (2,916.9 p99) | TTFT 17,246.9 ms
  target 106,000 (77,983 tok): 2,742.5 tok/s med (2,752.8 p99) | TTFT 28,486.4 ms

[Concurrency Sweep (48 requests/level, 100% OK)]
  c=1 : 139.0 tok/s agg | 161.3 tok/s per-req med | TTFT p50 223.1 ms
  c=2 : 216.8 tok/s agg | 138.3 tok/s per-req med | TTFT p50 263.2 ms
  c=4 : 335.0 tok/s agg | 109.9 tok/s per-req med | TTFT p50 279.0 ms
  c=8 : 447.9 tok/s agg |  80.9 tok/s per-req med | TTFT p50 294.8 ms
```

*Note: With `--prompt-cache-gib 4` enabled, BetterBench flagged 202 short-prompt single-stream/concurrency requests as hitting the server's prefix cache on shared system prefixes (affects short-prompt TTFT, not decode tok/s or the unique-nonce cold prefill sweep).*

### Track 1 Qualification Gates (`r9700-v6`)
- **Greedy parity (`tree == chain`)**: PASS (`lru_py` & `ring_cpp` exact SHA-256 match across tree vs chain)
- **`xgrammar` JSON schema**: PASS (`{"primes":[2,3,5]}`)
- **`xgrammar` required tool call**: PASS (`get_weather({"city":"Amsterdam","unit":"celsius"})`)
- **Native Vision**: PASS (`Red` on 64×64 red PNG)
- **32K Long-Context Needle (`32,980` tokens)**: PASS (`FALCON-7391-ZETA`, `11.08 s`)
- **Concurrent `x16` code**: `~845 tok/s` decode / `637.5 tok/s` wall
- **VRAM (`460.8K` ctx, 16 streams, DFlash-2, Vision)**: PASS (`30.77 / 31.86 GiB`)

---

## Track 2: `llama.cpp` GGUF HIP (`UD-Q4_K_XL` + DFlash-2 + Vision)

All runs below use `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`--spec-draft-n-max 15`) + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` on a single AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB).

### Step-by-Step Hill-Climb (`210 W` Cap Unless Noted)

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
| **`r2-final` (210 W)** | **Above + `k_fa_rdna4_hd128_f16` (`n_kv<=128`) + 2-pass fast HIP Top-K (`0.11 ms`) + SWA KV gate** | **`43.0–43.6 ms`** | **`193.5` mean (5p) / `182.8` med (`t=1.0`)** | **`261.3 tok/s` (5p) / `175.87` (`code_bench`)** | **Keep (Track 2)** — beats R1 even at 300 W (`43.56` vs `44.02 ms/step`); live 4K/32K **`1,262 / 1,248 tok/s`**; lazy-tool **`156.8 tok/s`**; **`23.42 GiB`** idle |

### Round 2 Live Qualification (`210 W`, `-c 262144`, `-ctk f16 -ctv f16`, Vision `--mmproj`, DFlash-2)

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

### Interleaved A/B Control Evidence (`300 W`, same session, `code_bench.py`)

```text
ctl-vulkan-a : READY 18s | median 80.59 tok/s | max 105.44 tok/s | ms/step 72.56 | mean_len 5.82
cand-hip-12  : READY 20s | median 130.09 tok/s | max 178.11 tok/s | ms/step 44.02 | mean_len 5.79
ctl-vulkan-b : READY 17s | median 78.66 tok/s | max 102.95 tok/s | ms/step 73.98 | mean_len 5.82
```
