# Muse-Glimmer-1.5-30B on AMD Radeon AI PRO R9700 (`gfx1201`) — ROCm/HIP Recipes

Custom RDNA 4 (`gfx1201`) ROCm/HIP kernel optimizations for running **Muse-Glimmer-1.5-30B** with **DFlash-2 speculative decoding** and **Vision** on a single 32 GiB **AMD Radeon AI PRO R9700**.

This repository contains two complete, verified HIP tracks:

1. **Track 1 (Recommended) — TensorFold HIP NVFP4 (`r9700-v6`)**: built on top of [`jayleaton/muse-glimmer-30b-tensorfold`](https://github.com/jayleaton/muse-glimmer-30b-tensorfold) (`release-v1`) and [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), serving official [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) + DFlash-2 assistant with **`460,800` context**, `i8_wht` KV cache, native Vision, and `xgrammar` structured output.
   - **Startup**: **`28–29.5 s`** (down from `~8 min` raw `release-v1`)
   - **Cold Prefill (4K / 8K / 32K)**: **`3,455 / 3,473 / 3,241 tok/s`** (`+42%` over `release-v1` `2,436 / 2,317`, `+175%` over `llama.cpp`)
   - **Single-Stream (`c1`) Code**: **`305.4 tok/s` peak** (`203.4 tok/s` 5-prompt `t=0` mean vs `141.1` `release-v1`; `x16` code `~845` decode / `637.5` wall)
   - **Single-Stream (`c1`) Prose**: **`181.8 tok/s`** English (`en_ai`, `3.5×` vs `llama.cpp` `51.2`, `2.2×` vs `release-v1` chat `81.8`) and **`60.4 tok/s`** pure Dutch (`2.2×` vs `llama.cpp` `27.6`)
2. **Track 2 — `llama.cpp` GGUF HIP (`Round 2`)**: lossless `UD-Q4_K_XL` GGUF + DFlash-2 + `--mmproj` + 256K `f16` KV in **`23.42 GiB`** VRAM (`261.3 tok/s` peak code, `1,262 / 1,248 tok/s` live prefill, `1,798 tok/s` `llama-bench` @ 300 W).

---

## Head-to-Head Summary (Single AMD Radeon AI PRO R9700 32 GiB)

Test hardware: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6, measured `604.3 GB/s` read BW / `194.1 TFLOPS` FP16→FP32 WMMA, USB4/TB5 eGPU dock), Arch Linux, ROCm `10.1/10.2`.

| Metric | `llama.cpp` Stock Vulkan (`210 W`) | `llama.cpp` HIP R2 (`210 W`) | `@jayleaton` TF `release-v1` (`300 W`) | **TensorFold HIP `r9700-v6` (`300 W`)** |
|---|---:|---:|---:|---:|
| Quant / Context / KV | `UD-Q4_K_XL` / 128K / `q8_0` | `UD-Q4_K_XL` / 256K / `f16` | `NVFP4` / 460K / `i8_wht` | **`NVFP4` / 460K / `i8_wht`** |
| Cold Startup Time | `18 s` | `17 s` | `~8 min` *(local USB4)* | **`28–29.5 s`** |
| Cold Prefill (4K / 8K / 32K) | `951 / — / 961 tok/s` | `1,262 / — / 1,248 tok/s` | `2,436 / — / 2,317` *(claimed)* | **`3,455 / 3,473 / 3,241 tok/s`** |
| DFlash-2 Drafter (`c1`) | `~12 ms` | `~5.8 ms` | `14.43 ms` | **`4.30 ms`** (`98K`) / **`4.54 ms`** (`131K`) |
| Single-Stream Code (`c1`) | `67.8` med / `~95` peak | `193.5` mean / `261.3` peak | `141.1` *(x1)* | **`203.4` 5p mean / `305.4 tok/s` peak** |
| Single-Stream EN Prose (`c1`) | `~35 tok/s` | `51.2 tok/s` | `81.8 tok/s` *(chat)* | **`181.8 tok/s`** (`en_ai`) / **`97.0`** (`en_gpu`) |
| Single-Stream NL Prose (`c1`) | `~18 tok/s` | `27.6 tok/s` | — | **`60.4 tok/s`** (`nl_ai`, pure Dutch) |
| Concurrent `x16` Code | — | — | `846 tok/s` | **`~845` decode / `637.5 tok/s` wall** |
| VRAM Footprint | `22.2 GiB` | `23.42 GiB` | `~30.8 GiB` | **`30.77 / 31.86 GiB`** |

---

## Track 1: TensorFold HIP NVFP4 (`r9700-v6`)

### What `patches/0002-tensorfold-hip-r9700-v6.patch` Changes

28 files (`+1,016 / -138`) cleanly applied on top of `jayleaton/muse-glimmer-30b-tensorfold` (`release-v1`, 146 patches over `ashhart/TensorFold @ c7c270d165`):

1. **1-Slab + 64 MiB Pinned H2D Weight Loader (`weights.zig`)**:
   - Replaces thousands of small unpinned host→device transfers with a single 64 MiB pinned staging slab, cutting cold startup over USB4 from **`~8 min` → `28–29.5 s`**.
2. **W4A8 FP8 WMMA + Pipelined `TALL` (`BM=512, NW=16`) Prompt Prefill (`nvfp4_prefill.hip/.hpp`, `nvfp4_fp8.hip/.hpp`, `mg_prefill.zig`)**:
   - Enables gfx12 FP8 WMMA + tall-tile pipelined GEMM/SwiGLU prefill (`TF_MG_HIP_PREFILL_FP8=1`, default on), pushing cold prefill to **`3,455 tok/s` (4K)**, **`3,473 tok/s` (8K)**, and **`3,241 tok/s` (32K)** (`3,066–3,164 tok/s` end-to-end SSE).
3. **`3.35×` Faster DFlash-2 Drafter via gfx12 `WMMA12` + Zero-Copy NVFP4 Shortlist (`project.zig`, `draft/frame.zig`, `draft/shortlist.zig`, `draft/draft.zig`)**:
   - Switches native HIP `denseGemm` in the DFlash-2 drafter to gfx12 `WMMA12` (`16×64` tiles instead of `.dot2` `128×128`) and adds a zero-copy `98K–131K` NVFP4 LM-head shortlist (`TF_MG_HIP_DRAFT_SHORTLIST=1`, default on).
   - Cuts DFlash-2 single-stream latency from **`14.43 ms` → `4.30 ms`** (`98K`) / **`4.54 ms`** (`131K`, `wide=0, widened=0` across code, EN, and NL).
4. **Best-First Draft Tree (`T=48` / `T=64`) + 1-Launch GPU KV Compaction (`draft_tree.zig`, `kv.zig`, `attention.hpp`, `lanes.zig`, `engine.zig`)**:
   - Tree-structured speculative verification with per-node depth-RoPE, tree attention masks, and a single-launch GPU KV compaction kernel (`2 µs`) that eliminates extra host round-trips.
   - Delivers **bit-exact greedy parity** (`tree == chain`) while dramatically increasing accepted tokens per verify step on both code and natural-language prose (EN + NL).
5. **Exact W4A16 BF16 `r16`/`r32` Verify + Parallel `SandwichTail` (`17..32`) + `f48` (`text.hip`, `nvfp4.zig`, `ops.zig`, `plan.zig`)**:
   - Replaces FP8 verify with exact W4A16 BF16 `r16`/`r32` for `M <= 32`, parallel `SandwichTail` for `M = 17..32`, and `f48` for `M = 33..48`, bringing target verify down to **`27.55 / 30.95 / 31.60 / 33.83 / 37.18 ms`** (`M = 1 / 16 / 24 / 32 / 48`).

### Runtime Profiles (Same Binary, Zero Rebuild)

| Profile | Env Vars | `c1` Code (`lru_py` / 5p mean) | `c1` EN Prose (`en_ai` / `en_gpu`) | `c1` NL Prose (`nl_ai`) | DFlash-2 |
|---|---|---:|---:|---:|---:|
| **Balanced (default)** | `TF_DRAFT_NODES=47 TF_MG_TREE_BRANCH=4 TF_MG_TREE_SCALE=1.5 TF_MG_SHORTLIST_ROWS=98304` | `285.6` / `197.0 tok/s` | **`181.8`** / `94.1 tok/s` | **`60.4 tok/s`** | `4.30 ms` |
| **Peak Code** | `TF_DRAFT_NODES=63 TF_MG_TREE_BRANCH=8 TF_MG_TREE_SCALE=1.2 TF_MG_SHORTLIST_ROWS=131072` | **`305.4`** (`297.8` srv) / **`203.4 tok/s`** (`s=1.35`) | `142.4` / **`97.0 tok/s`** | `54.8 tok/s` | `4.54 ms` (`wide=0`) |

### BetterBench Results (`GGZ14/betterbench 26.12.2.2`, Balanced Default, `300 W`, `--prompt-cache-gib 4`)

Run with the exact `[betterbench]` settings from `jayleaton/muse-glimmer-30b-tensorfold/recipes/muse-glimmer-nvfp4/recipe.toml` (`corpus v1.0`, `passes=6`, `temp=0.7`, `top_p=0.95`, `top_k=20`, `prefill_depths=[2K..106K]`, `concurrency=[1, 2, 4, 8]`, `thinking=on` server default):

| BetterBench Metric | `r9700-v6` Measured | Notes |
|---|---:|---|
| **Single-stream weighted median** (`batch=1`, `temp=0.7`) | **`150.6 tok/s`** | `update p50 = 37.2–38.4 ms`, `p99 = 60.3 ms`, `TTFT p50 = 219 ms` |
| Single-stream breakdown (`med`) | `219.1` summ · `210.9` chat · `181.3` math · `179.7` json · `178.1` file_edit · `140.5` code · `125.9` prose · `114.5` reasoning | `47/48` runs stayed inside `<think>` at default `max_tokens` |
| **Prefill sweep** (`8K / 16K / 32K / 64K / 106K`, cold nonce) | **`2,743` / `2,764` / `2,809` / `2,732` / `2,743 tok/s`** | Flat through `106K` even with USB4 4 GiB prompt-cache saves (`+21%` @ 32K, `+34%` @ 106K vs `release-v1`); `3,455 / 3,241 tok/s` with `--prompt-cache-gib 0` |
| **Concurrency sweep** (`c = 1 / 2 / 4 / 8`, `48/48` OK each) | **`139.0` / `216.8` / `335.0` / `447.9 tok/s`** agg | `161.3 / 138.3 / 109.9 / 80.9 tok/s` per-req median (`0` errors) |

### Qualification Gates (`r9700-v6`, All PASS)

- **Greedy bit-exact parity (`tree == chain`)**: PASS (`lru_py` & `ring_cpp` exact SHA match).
- **`xgrammar` JSON schema**: PASS (`{"primes":[2,3,5]}`).
- **`xgrammar` required tool call**: PASS (`get_weather({"city":"Amsterdam","unit":"celsius"})`).
- **Native Vision**: PASS (`Red` on test PNG).
- **32K Long-Context Needle**: PASS (`FALCON-7391-ZETA` retrieved from `32,980` tokens in `11.08 s`).
- **VRAM (`460.8K` ctx, 16 parallel streams, DFlash-2, Vision)**: PASS (`30.77 / 31.86 GiB`).

### Quickstart (Track 1 — TensorFold HIP)

```bash
# 1. Build patched TensorFold HIP binary (requires Zig 0.17.x + ROCm hipcc)
./scripts/build-tensorfold.sh

# 2. Download official NVFP4 + DFlash-2 weights (~21 GB)
./scripts/download-nvfp4.sh ./models

# 3. Serve (set HIP_VISIBLE_DEVICES=1 if an AMD iGPU is device 0; add PROFILE=peak-code for T=64)
HIP_VISIBLE_DEVICES=0 MODEL_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4 \
  DRAFTER_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  ./scripts/serve-tensorfold.sh
```

See [systemd/r9700-glimmer.service.example](systemd/r9700-glimmer.service.example) for a drop-in systemd unit template.

> **Operational notes:**
> - **Prompt cache (`--prompt-cache-gib`):** Use `--prompt-cache-gib 4` (or higher on systems with ≥32 GiB RAM) for daily multi-turn agentic chats (`65K+` context turns resume in `~2 s` instead of `~22 s`). On USB4 eGPUs, `--prompt-cache-gib 0` avoids snapshot write overhead during raw cold-prefill benchmarking (`3,455 / 3,241 tok/s` vs `2,809 tok/s` with `4 GiB` cache enabled).
> - **Binding `0.0.0.0`:** Upstream TensorFold refuses non-loopback `--host 0.0.0.0` without authentication — pass `--api-key-file /path/to/key` (plus `--metrics-open` if monitoring `/metrics` unauthenticated).

---

## Track 2: `llama.cpp` GGUF HIP (`Round 2`)

Lossless `llama.cpp` ROCm/HIP recipe and custom RDNA 4 (`gfx1201`) kernel patch (`patches/0001-rdna4-gfx1201-muse-glimmer-opt.patch`, 26 files `+4,102 / -85` against `ggml-org/llama.cpp @ 3e3b487`) for **`unsloth/Muse-Glimmer-1.5-30B-GGUF`** (`UD-Q4_K_XL` + `dflash-Q4_K_M` + `mmproj-Q8_0`) at 256K `f16` KV in **`23.42 GiB`** VRAM.

### Highlights (`210 W` quiet cap & `300 W`)

| Metric | Stock Vulkan (`210 W`) | Round 1 HIP (`210 W`) | **Round 2 HIP (`210 W`)** | **Round 2 HIP (`300 W`)** |
|---|---:|---:|---:|---:|
| Step time (`temp=0.0`, verify 16 + DFlash-2) | `81.50 ms` | `45.35 ms` (`1.80×`) | **`43.0–43.6 ms`** (`1.88×`) | — *(beats R1 `44.02 ms` @ 300 W)* |
| 5-prompt code (`temp=0.0`, `effort=low`) | — | — | **`193.5` mean / `261.3 tok/s` peak** | — |
| Lazy tool-call decode (`tools: [...]`) | `~85 ms` | `45.2–49.2 ms` | **`156.8 tok/s`** | — |
| Live cold prefill (4K / 32K) | `951` / `961 tok/s` | `1,103` / `1,081 tok/s` | **`1,262`** / **`1,248 tok/s`** | — |
| `llama-bench` prefill (`pp512` / `pp2048` / `pp32`) | — | `1,203` / `1,299` / `464` | **`1,588`** / **`1,537`** / **`808`** | **`1,798`** / **`1,770`** / **`855`** |
| VRAM (`256K` + `--mmproj` + DFlash-2) | `22.2 GiB` (`128K`) | `23.41 GiB` | **`23.42 GiB` idle / `24.12 GiB` @ 32K** | — |

### Quickstart (Track 2 — `llama.cpp` GGUF HIP)

```bash
./scripts/build.sh
./scripts/download.sh ./models/Muse-Glimmer-1.5-30B
HIP_VISIBLE_DEVICES=0 MODEL_DIR=./models/Muse-Glimmer-1.5-30B ./scripts/serve.sh
```

See [systemd/r9700-glimmer-llamacpp.service.example](systemd/r9700-glimmer-llamacpp.service.example), [THEORY.md](THEORY.md), and [bench/results.md](bench/results.md) for full kernel details and hill-climb logs.

---

## Credits & Attribution

- **TensorFold engine**: [Ash Hart (`ashhart/TensorFold`)](https://github.com/ashhart/TensorFold)
- **Muse-Glimmer-1.5-30B-NVFP4 TensorFold `release-v1` base recipe**: [JJ Eaton (`jayleaton/muse-glimmer-30b-tensorfold`)](https://github.com/jayleaton/muse-glimmer-30b-tensorfold) — upstream `v2` discussion tracked at [`#3`](https://github.com/jayleaton/muse-glimmer-30b-tensorfold/issues/3)
- **GGUF / `llama.cpp` upstream**: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) and [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)

## License

Recipe scripts, benchmarks, documentation, and patches are released under the [MIT License](LICENSE). Model weights and upstream engines remain subject to their respective licenses.
