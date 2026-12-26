# Muse-Glimmer-1.5-30B on AMD Radeon AI PRO R9700 (`gfx1201`) — ROCm/HIP Recipes

Custom RDNA 4 (`gfx1201`) ROCm/HIP kernel optimizations for running **Muse-Glimmer-1.5-30B** with **DFlash-2 speculative decoding** and **Vision** on a single 32 GiB **AMD Radeon AI PRO R9700**.

This repository contains two complete, verified HIP tracks:

1. **Track 1 (Recommended) — TensorFold HIP NVFP4 (`r9700-v7`, over `release-v2`)**: built on top of [`jayleaton/muse-glimmer-30b-tensorfold`](https://github.com/jayleaton/muse-glimmer-30b-tensorfold) (`release-v2`, 151 patches) and [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), serving official [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) + DFlash-2 assistant with **`460,800` context**, `i8_wht` KV cache, native Vision, `xgrammar` structured output, and **zero runtime env flags required**.
   - **Startup**: **`35.7 s`** cold USB4 boot (including pre-pinned 4 GiB prompt-cache arena; down from `~8 min` raw USB4)
   - **Single-Stream (`c1`) Code**: **`432.7 tok/s`** `code.edit` (`19.69 tok/rnd`, **`11.8×`** plain dense `36.6`), **`207.1 tok/s`** `code.fib` (`+11%` vs `release-v2`), **`123.8 tok/s`** `code.lru` (`+22%` vs `release-v2`)
   - **Single-Stream (`c1`) Chat / Prose**: **`130.1 tok/s`** `chat.nt` (`+49%` vs `release-v2`), **`102.0 tok/s`** English prose, **`80.3 tok/s`** pure Dutch (`+33%` vs `r9700-v6`)
   - **Concurrent (`c16`, `16/16` complete)**: **`1,448 tok/s`** `code_x16` (`82.5–101.1`/stream, **`+43%`** vs `r9700-v6`, `+5%` vs `release-v2`) and **`961.5 tok/s`** `chat_x16` (tight `55.6–61.3`/stream, **`+49%`** vs `r9700-v6`, `+10%` vs `release-v2`)
   - **Cold Prefill & Long Context (`--prompt-cache-gib 4`, needle PASS through 440K)**: **`2,433 tok/s`** @ 4K (`2,893` @ 0G), **`2,835 tok/s`** @ 32K (`2,938` @ 0G; warm hit `1.86 s` = `5.5×`), **`2,371 tok/s`** @ 106K, **`1,496 tok/s`** @ 440K
2. **Track 2 — `llama.cpp` GGUF HIP (`Round 2`)**: lossless `UD-Q4_K_XL` GGUF + DFlash-2 + `--mmproj` + 256K `f16` KV in **`23.42 GiB`** VRAM (`261.3 tok/s` peak code, `1,262 / 1,248 tok/s` live prefill, `1,798 tok/s` `llama-bench` @ 300 W).

---

## Head-to-Head Summary (Single AMD Radeon AI PRO R9700 32 GiB)

Test hardware: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6, measured `604.3 GB/s` read BW / `194.1 TFLOPS` FP16→FP32 WMMA, 40 Gbps USB4 eGPU dock), Arch Linux, ROCm 7.x / 10.x.

| Metric | `llama.cpp` HIP R2 (`210 W`) | `@jayleaton` TF `release-v2` (`300 W`) | TF HIP `r9700-v6` (`300 W`) | **TF HIP `r9700-v7` (`300 W`, 0 env flags)** |
|---|---:|---:|---:|---:|
| Quant / Context / KV | `UD-Q4_K_XL` / 256K / `f16` | `NVFP4` / 460K / `i8_wht` | `NVFP4` / 460K / `i8_wht` | **`NVFP4` / 460K / `i8_wht`** |
| Cold USB4 Startup | `17 s` | `~8 min` *(unpinned)* | `28–29.5 s` | **`35.7 s`** *(incl. 4 GiB pre-pinned arena)* |
| `c1` Code (`edit` / `fib` / `lru`) | `193.5` mean / `261.3` peak | `— / 186.1 / 101.6 tok/s` | `— / 195.8 / —` | **`432.7` / `207.1` / `123.8 tok/s`** |
| `c1` Chat (`chat.nt`) | — | `87.1 tok/s` | `120.7 tok/s` | **`130.1 tok/s`** (`+49%` vs `v2`) |
| `c1` Prose (`EN` / `NL`) | `51.2` / `27.6 tok/s` | — | `97.0` / `60.4 tok/s` | **`102.0` / `80.3 tok/s`** (`+33%` NL) |
| `c16` Code (`decode` / `e2e`) | — | `1,383 / — tok/s` | `1,012 / — tok/s` | **`1,448 / 1,255 tok/s`** (`82.5–101.1`/stream) |
| `c16` Chat (`decode` / `e2e`) | — | `871 / — tok/s` | `644 / — tok/s` | **`961.5 / 854 tok/s`** (`55.6–61.3`/stream) |
| Cold Prefill (`4K / 32K`, `4 GiB` cache) | `1,262 / 1,248 tok/s` | `1,531 / 2,002 tok/s` *(USB4 stall)* | `2,743 / 2,809 tok/s` | **`2,433 / 2,835 tok/s`** (`2,893 / 2,938` @ 0G) |
| Long-Context Prefill (`106K / 440K`, `4 GiB`) | — | — | `2,743 / —` | **`2,371 / 1,496 tok/s`** (needle PASS) |
| Peak VRAM (`460.8K`, `p=16`, Vision) | `23.42 GiB` | `~31.5 GiB` | `30.77 GiB` | **`31.69 / 32.00 GiB`** |

---

## Track 1: TensorFold HIP NVFP4 (`r9700-v7` over `release-v2`)

### What `patches/0003-tensorfold-hip-r9700-v7.patch` Changes

24 files (`+1,090 / -139`) cleanly applied on top of `jayleaton/muse-glimmer-30b-tensorfold` (`release-v2`, 151 patches over `ashhart/TensorFold @ c7c270d165`):

1. **1-Slab + 64 MiB Pinned H2D Weight Loader (`weights.zig`)**:
   - Replaces per-tensor `hipMalloc`/`hipFree` churn and unpinned `mmap` transfers with one aligned weight slab, reusable `~79 MiB` scratch buffers (packing `lm_head` in the unused slab tail), and a 64 MiB pinned staging buffer with periodic `ck.release()` — cutting cold USB4 load from `~8 min` to `~30–35 s`.
2. **HIP `T=64` Best-First Draft Tree + 1-Launch GPU KV Compaction (`attention*.hpp`, `text.hip`, `kv.zig`, `ops.zig`, `plan.zig`, `engine.zig`, `lanes.zig`, `mg_attention*.zig`)**:
   - Brings full 64-row (63-node) best-first speculative tree verification to the native HIP backend with per-node depth-RoPE, 64-bit ancestor masks across BF16 and `i8_wht` decode/verify/verifyQ8 kernels, and a 1-launch GPU KV compaction kernel for non-prefix accepted paths (`keepPath`).
3. **Adaptive `c1`/`c16` Tree Growth, Isolated `landing_shared`, and `98K` Shortlist (`draft_tree.zig`, `select_pool.zig`, `draft.zig`, `context.zig`, `shortlist.zig`, `costs.zig`, `backend.zig`)**:
   - Uses sharper/wider tree growth when lone (`b=6, s=1.0, e=0.85`) and compact trees when shared (`b=4, s=1.5, e=0.6`, per-stream cap `max(15, 256/N - 1)`, `shared_cap = 15`), keeps separate `landing` vs `landing_shared` calibration tables so `c1` and `c16` never pollute each other, and raises the Muse-Glimmer shortlist head to `98,304` rows (`0` mid-stream widening).
4. **Pre-Pinned Coalescing `HostPool` Arena + Async `copy_stream` Prompt Cache (`snap.zig`, `engine.zig`, `lanes.zig`)**:
   - Pre-pins one contiguous host slab (`min(budget, 4 GiB)` with halving backoff) managed by a best-fit coalescing free-list, overlaps staged DtoH snapshot transfers on a dedicated `copy_stream` synchronized via HIP events (`waitSnap`/`syncSnapHost`), and emits the final prompt token before enqueuing the end-of-prompt checkpoint — lifting cold 4K/32K prefill at `--prompt-cache-gib 4` from `1,531 / 2,002` → **`2,433 / 2,835 tok/s`** (`+59%` / `+42%`).

### Qualification Gates (`r9700-v7`, Zero Env Flags, `--prompt-cache-gib 4`, All PASS)

- **Strictly lossless prefill & verify**: exact `release-v2` prefill math preserved; exact greedy parity across `code.fib`, `chat.nt`, `en.prose`, and `nl.prose`.
- **Native Vision**: PASS (`147.8 tok/s`, all 3 shapes + colors exact on test PNG).
- **Long-Context Needle Retrieval (`4K / 32K / 106K / 440K`)**: PASS at all 4 depths (`2,285 / 2,754 / 2,371 / 1,496 tok/s`, 32K warm prompt-cache hit `1.860 s` = `5.5×`, `440K` decode `34.5 tok/s`).
- **Concurrency (`c16` × 2 waves, `16/16` complete)**: PASS (`code_x16` `1,448.1 / 1,400.8 tok/s`, `chat_x16` `961.5 / 956.5 tok/s`, `0` errors).
- **Host unit tests**: `test-muse-glimmer-hip-host`, `test-draft-hip-host` PASS (including `HostPool` coalescing arena tests).
- **VRAM (`460.8K` ctx, 16 parallel streams, DFlash-2, Vision)**: PASS (`31.69 / 32.00 GiB`).

> Legacy `r9700-v6` (`release-v1` base) patch remains archived in `patches/0002-tensorfold-hip-r9700-v6.patch` for reference.

### Quickstart (Track 1 — TensorFold HIP `r9700-v7`)

```bash
# 1. Build patched TensorFold HIP binary (requires Zig 0.17.x + ROCm hipcc)
./scripts/build-tensorfold.sh

# 2. Download official NVFP4 + DFlash-2 weights (~21 GB)
./scripts/download-nvfp4.sh ./models

# 3. Serve (set HIP_VISIBLE_DEVICES=1 if an AMD iGPU is device 0; zero env tuning flags needed)
HIP_VISIBLE_DEVICES=0 MODEL_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4 \
  DRAFTER_DIR=./models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  ./scripts/serve-tensorfold.sh
```

See [systemd/r9700-glimmer.service.example](systemd/r9700-glimmer.service.example) for a drop-in systemd unit template.

> **Operational notes:**
> - **Prompt cache (`--prompt-cache-gib`):** Defaults to `--prompt-cache-gib 4` (pre-pinned at startup via `HostPool`, eliminating lazy USB4 `hipHostMalloc` stalls; `32K` warm hits resume in `1.86 s`). Use `--prompt-cache-gib 0` for raw uncached prefill benchmarking (`2,893 / 2,938 tok/s` @ 4K/32K).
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
- **Muse-Glimmer-1.5-30B-NVFP4 TensorFold `release-v2` base recipe**: [JJ Eaton (`jayleaton/muse-glimmer-30b-tensorfold`)](https://github.com/jayleaton/muse-glimmer-30b-tensorfold)
- **GGUF / `llama.cpp` upstream**: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) and [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)

## License

Recipe scripts, benchmarks, documentation, and patches are released under the [MIT License](LICENSE). Model weights and upstream engines remain subject to their respective licenses.
