<p align="center">
  <img src="assets/banner.png" alt="malm — Apple M2 Max Qwen4-35B-A3B Metal 3 LLM inference engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/anomalyco/blood"><img src="assets/badge-blood.svg" alt="Blood 0.0.25" /></a>
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/Qwen-4--35B--A3B-615CED?style=flat-square&labelColor=18181B&logo=qwen&logoColor=white" alt="Qwen4-35B-A3B" /></a>
  <a href="metal/kernels.metal"><img src="https://img.shields.io/badge/Metal-3.1%20%C2%B7%20168%20kernels-3F3F46?style=flat-square&labelColor=18181B&logo=apple&logoColor=white" alt="Metal 3.1 · 168 kernels" /></a>
  <a href="docs/benchmarks/2026-12-28-sprint-q-competitive-leaderboard.md"><img src="https://img.shields.io/badge/decode-118%20mean%20%C2%B7%20199%20peak%20tok%2Fs-16A34A?style=flat-square&labelColor=18181B" alt="Decode 118 mean · 199 peak tok/s" /></a>
  <a href="docs/benchmarks/2026-12-28-sprint-q-competitive-leaderboard.md"><img src="https://img.shields.io/badge/prefill-800%20tok%2Fs-0D9488?style=flat-square&labelColor=18181B" alt="Prefill 800 tok/s" /></a>
  <a href="#techniques"><img src="https://img.shields.io/badge/context-32K%20QSA-0284C7?style=flat-square&labelColor=18181B" alt="Context 32K QSA" /></a>
</p>

Hyper-optimized local LLM inference engine for **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS` 2-shard split GGUF), built specifically around the unified memory hierarchy, NVMe SSD, and Metal 3 GPU of an **Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s)**.

- **Engine & HTTP server:** [Blood](https://github.com/anomalyco/blood) host + thin ObjC/C Metal bridge + **168 hand-written Metal 3.1 compute shaders** (`metal/`)
- **Target architecture:** Qwen4-35B-A3B (40-layer 3:1 Gated DeltaNet + Qwen Sparse Attention with Lightning Indexer, 256-expert MoE / 8+1 active, 4-stream Hyper-Connections, 20.5B NVMe-paged Engram PLE table, embedded `blk.40` native MTP + native `DFlash2` parallel block drafter, native Qwen3-VL ViT + 3D Interleaved M-RoPE vision)
- **Interfaces:** Local OpenAI-compatible HTTP/SSE API (`127.0.0.1:7420`), native Qwen4 XML tool calling, multimodal image input (`mmproj-F16.gguf`), reasoning effort controls, and a native Swift macOS menubar & chat app (`Malm.app`)

---

## Benchmarks (`Apple M2 Max · 32 GB`)

<p align="center">
  <img src="assets/benchmarks.png" alt="Malm vs llama.cpp 1.2.0 matched benchmark leaderboard on Apple M2 Max 32 GB (Qwen4-35B-A3B UD-IQ4_XS)" width="100%" />
</p>

### Matched Head-to-Head Comparison (Same Mac, Same OS, Identical `UD-IQ4_XS` GGUF)

Tested sequentially on an **Apple M2 Max (38-core GPU, 32 GB, macOS 15.6)** at `--ctx 24576`, `temperature=0`, thinking off, verified `0%` idle GPU before each run:

| Engine & Configuration | Gorilla-6 Mean Decode | `prose` | `code` | `json` | `edit` | `math` | `sql` | **4K Cold Prefill** | **18K Cold Prefill** | **4K Decode** | **18K Decode** | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Malm (`--dflash` adaptive `K∈[1..7]`)** | **118.3 tok/s** *(2.24×)* | **77.0** | **118.9** | **123.3** | **145.1** | 124.5 | **120.7** | 680 *(764 peak)* | 686 *(693 peak)* | 76.0 | 84.3 | **−40 MiB** |
| **Malm (`blk.40` MTP default)** | **110–116 tok/s** *(2.19×)* | 66–77 | 83–116 | **118–130** | 138.5 | **135.2** | 118.8 | **746** | **746** | **98.0** | **97–102** | **−128 MiB** |
| **Malm (Spec OFF, `MALM_MTP_K=0`)** | **80.5 tok/s** *(1.52×)* | **81.2** | 80.8 | 80.6 | 80.0 | 80.7 | 79.4 | **798–800** *(1.31×)* | **791** *(1.30×)* | 75.9 | 75.2 | +853 MiB *(cold)* |
| `llama-server 1.2.0` (Spec OFF, `-fa on`) | 52.9 tok/s *(1.00×)* | 54.2 | 51.2 | 51.8 | 52.9 | 53.6 | 53.9 | 611 *(1.00×)* | 610 *(1.00×)* | 50.6 | 46.0 | +522 MiB |
| `llama-server 1.2.0` (`--spec-type draft-mtp`) | 39.4 tok/s *(0.74×)* | 25.2 | 39.8 | 39.5 | 47.5 | 44.5 | 39.8 | 549 | 548 | 28.7 | 30.1 | +735 MiB |

### Published External M2 Max Context *(Different Machines / RAM / Quants / macOS)*

| Engine | Reported Hardware / Quant | Decode tok/s | Cold Prefill tok/s |
| --- | --- | ---: | ---: |
| **Malm (`--dflash` / `blk.40` MTP)** | **M2 Max 38c · 32 GB · macOS 15.6 · `UD-IQ4_XS`** | **118.3 mean (199.5 peak) · 97–102 @ 18K** | **746–800 @ 4K · 746–791 @ 18K** |
| Splash-M1 1.8.2 *(external)* | M2 Max 64 GB · macOS 26.4+ · modified `UD-Q4_K_M` | 115 avg (21 turns) · 236 peak | 1,003 @ 18.6K |
| Splash-M1 *(32 GB anecdotal)* | M2 Max 32 GB · MLX 4-bit | ~96–100 median · 177 peak | — |
| oMLX *(external)* | M2 Max 30c · 32 GB · `oQ4h` / 38c · 64 GB · `oQ4e` | 63–82 *(32 GB)* / 85–99 *(64 GB)* | 1,210 @ 4K *(64 GB)* |
| Strata *(external)* | M2 Max 38c · 96 GB · `UD-IQ4_XS` | 48.7–53.3 | 898 @ 4K |

### Engine & System Telemetry

| Metric | Measured | Notes |
| --- | ---: | --- |
| Warm engine weight load (`load=`) | **214–334 ms** | `RO MAP_SHARED` zero-copy mmap + 5× parallel `MTLResidencySet` |
| Cold NVMe weight load (`19.5 GiB`) | **3.95 s** | ~5.2 GB/s sustained NVMe saturation |
| `Malm.app` launch → `/health` ready | **1.75–3.4 s** | Full SwiftUI app + 248K tokenizer + cached Metal PSOs + Q4\_0 draft head |
| Multi-turn / `<think>`-stripped follow-up TTFT | **183–279 ms** | `13,500–14,900 tok/s` eff. prefill via 6-slot LRU prefix cache |
| Brand-new 18K OpenCode session TTFT | **871 ms** | `46.5×` faster than cold start via `is_sys_anchor` |
| Vision ViT (`mmproj-F16.gguf`, `768²`) | **314 ms GPU / 336 ms wall** | `0 MiB` idle GPU RAM, `0%` UBC page-cache churn, `cos_sim = 0.999999` |
| Metal allocation (`--ctx 24576`) | **20,688 MiB** | `20,933 MiB` with `--dflash` (`−110 MiB` saved via BF16 GDN + scratch aliasing) |

See the full [Sprint Q1–Q3 Matched Competitive Leaderboard](docs/benchmarks/2026-12-28-sprint-q-competitive-leaderboard.md), [Apple M2 Max hardware/API/codegen research reports](docs/research/), and [earlier benchmarks](docs/benchmarks/).

---

## Techniques

| Area | Technique | Implementation | Impact |
| --- | --- | --- | --- |
| **Memory & Startup** | Read-only `PROT_READ, MAP_SHARED` zero-copy `mmap` (`newBufferWithBytesNoCopy`) | `metal/bridge.m` | Eliminates 18.2 GiB `vm_map_wire` COW storm (`11.5 s → 0.33 s` warm, `3.95 s` cold) |
| **Memory & Startup** | 5× parallel per-slab `MTLResidencySet` via `dispatch_apply` | `metal/bridge.m` | Saturates M2 Max NVMe (~5.2 GB/s) and drops warm residency to ~230 ms |
| **Memory & Startup** | Persistent `MTLBinaryArchive` PSO disk cache + parallel build + ZFOD scratch | `metal/qwen4_engine.m` | Caches all 120 core (+ 25 DSpine2) Metal PSOs in `~/Library/Caches/malm/` (`~9 ms` warm load, auto-recovers corrupt caches) |
| **Memory & Startup** | 512-slot GPU ring buffer for `b_idx_k_raw_cache` | `metal/kernels.metal`, `metal/qwen4_engine.m` | Frees **173.25 MiB** of permanent wired Metal GPU RAM (`176 → 2.75 MiB`) |
| **Quantized Compute** | FMA-rearranged `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_XS` GEMV & MoE kernels | `metal/kernels.metal` | Shiftless `0xF0` nibbles, `uint2`/`uint4`/`packed_ushort2` loads, hoisted `-32·Σx` (`+9.7%–26.3%` isolated) |
| **Quantized Compute** | 64-TG cooperative single-dispatch fused MoE router GEMV + Top-8 softmax | `metal/kernels.metal`, `metal/qwen4_engine.m` | Eliminates 41 router dispatches & barriers per pass with bit-exact top-8 weights (`F32`/`BF16`/`Q8_0`) |
| **Quantized Compute** | `BM=64, BN=64` `simdgroup_half8x8` (FP32 accum) prefill GEMMs (`sg64`) | `metal/kernels.metal` | `1.29×` faster `Q5_K`/`Q6_K`/`Q8_0`/`Q4_K` prefill with `2.1e-4` max rel diff |
| **Quantized Compute** | `BM=32, BN=8` exact FP32 `simdgroup_float8x8` verify GEMMs (`sg8`, incl. `Q4_K`) + native `B=8` fused HC/MoE | `metal/kernels.metal`, `metal/dspine2_kernels.metal` | Runs `M=2..8` speculative verify in 1 tensor-core tile (`gemm_q4_k_sg8` is `3.12×` faster than `gemm_q4_k_batch`) |
| **LM Head** | 100% GPU-resident Certified Two-Stage Exact 248K LM Head | `metal/kernels.metal`, `metal/qwen4_engine.m` | Unified 248K mid-riser `Q4_0` SoA sketch + Cauchy–Schwarz pruning + indirect `Q6_K` (`1.62×–2.34×`, 0-mismatch exact greedy, reused by `blk.40`) |
| **MoE Prefill** | Zero-atomic `B=512` grouped MoE (`half2[256]` pair-table `IQ4_XS` + `BN=32 u4` `Q4_K`) | `metal/kernels.metal` | `1.47×–1.68×` faster MoE prefill; pushes 4K/18K cold prefill to **`746–800 tok/s`** |
| **GDN Mixer** | BF16 GDN recurrent state + lazy deferred tape folding + fused Conv1D+SiLU+L2Norm | `metal/kernels.metal`, `metal/qwen4_engine.m` | Cuts `b_gdn_S` `60 → 30 MiB` (`−110 MiB` total w/ scratch aliasing) and eliminates all 30 GDN post-verify replays (`0.00 ms` post on full accept) |
| **Speculative Decode** | Native Metal 3.1 `Qwen4-35B-A3B-DFlash2` parallel block drafter (`Q4_K/Q8_0`, 201.7 MiB) | `metal/dflash2_kernels.metal`, `metal/dflash2_driver.h` | 1-CB 7-token draft, 0 MiB extra LM head RAM, cost-optimal adaptive `K∈[1..7]`, **`118.3 tok/s`** Gorilla-6 mean (`145–199` peak; `--dflash` / `MALM_DFLASH=1`) |
| **Silicon & Driver** | Full `MTLResidencySet` + `AGXG14X` `setGPUPriority:0` + `__unsafe_unretained` ARC elimination + ARM64 asm sampler | `metal/bridge.m`, `metal/qwen4_engine.m` | `0` ARC retains in `encode_gemv`, `−3%` decode & `3×` faster cold TTFT under desktop load, `8.1×–29.7×` faster ARM64 CPU sampling |
| **Speculative Decode** | Native embedded `blk.40` MTP drafting (`K=1..6`, adaptive margin gate) | `metal/qwen4_engine.m` | Emits up to **7 exact tokens per trunk pass**; lossless Leviathan rejection sampling for `temp > 0` |
| **Speculative Decode** | Zero-dependency 14-state Qwen4 `<tool_call>` XML structural jump-forward drafter | `metal/qwen4_engine.m`, `server.blood` | `49 ns` `K=6` schema-aware tool jumps (`+10–14%` tool-call decode, `100%` lossless greedy & sampled) |
| **Speculative Decode** | $O(1)$ Dynamic Suffix Automaton (`SAM-Decoding`) + Bigram Token Recycling | `metal/sam_draft.h`, `metal/qwen4_engine.m` | `11.6 ns` exact suffix lookup at 32K (`892×` faster than linear PLD) + zero-cost idle verify wave fill |
| **Speculative Decode** | Opt-in Native Metal 3.1 `Qwen4-35B-A3B-DSpine2-b8` parallel drafter (`Q4_K`, 320 MiB) | `metal/dspine2_kernels.metal`, `metal/dspine2_driver.h` | Single-CB 7-token draft (`9.4–10.5 ms`), `0.9943` BF16 parity (`7/7` exact), `+17–34%` higher `tok/rnd` (`--dspine` / `MALM_DSPINE2=1`) |
| **Long Context (QSA)** | FP16 `simdgroup_half8x8` MMA QSA Indexer + 100% GPU-resident 4-pass radix Top-512 (`<=32K`) | `metal/kernels.metal` | `-22 MiB` wired GPU RAM, `4.6×–4.8×` faster 18K–32K indexer, `+4.9%` 4.8K sparse decode, 0 GPU→CPU drains |
| **Long Context (QSA)** | GQA 8:1 shared-KV FlashAttention-2 (FP16-dot + `half4` V-accum, `maxTPTG=768`, Split-K & opt-in `Q8_0` KV) | `metal/kernels.metal`, `metal/qsa_splitk.h` | `1.18×–1.20×` faster causal & sparse QSA (`55.8 ms/512 tok`); `MALM_KV_Q8=1` saves **330 MiB** GPU RAM |
| **Engram Paging** | Async 12-thread P-core QoS `F_NOCACHE` 64 KiB-coalesced NVMe pager + double-buffered chunk overlap + NEON `vqtbl1q_s8` | `metal/engram.c`, `metal/qwen4_engine.m` | `0 ms` Engram stall on prefill chunk 1+; `3.27×` NEON dequant; `85.4%` hot n-gram survival across 18K scans |
| **Multi-Session Cache** | 6-slot LRU pageable CPU prefix cache + incremental delta-copy + `is_sys_anchor` | `metal/qwen4_engine.m` | `6.6×–8.0×` faster turn saves (`80×–247×` less memcpy), instant interleaved `pi`/`opencode` switching |
| **Multimodal Vision** | Native Metal 3.1 Qwen3-VL ViT (Direct-RGBA8 + `uint4` loads + FP16 `64×64` MMA + `simdgroup_half8x8` FA2 + 4 KiB-aligned `F_NOCACHE` parallel `pread`) + 3D IMROPE | `metal/vision.m`, `metal/vision_kernels.metal` | **0 MiB** idle GPU RAM (`0%` UBC page-cache pollution), **`314 ms`** GPU / **`336 ms`** wall ViT (`cos_sim = 0.999999`) |
| **Streaming & API** | Stateful `StreamUtf8Decoder` + native Qwen4 XML tool-call parser | `tokenizer.blood`, `server.blood` | Zero split-emoji UTF-8 corruption; schema-typed OpenAI `delta.tool_calls` streaming |

---

## Features

- **OpenAI-compatible HTTP & SSE server** (`127.0.0.1:7420`) with `stream: true/false`, `usage`, `temperature`, `top_p`, `top_k`, `seed`, `max_tokens` / `max_completion_tokens`.
- **Native Vision (`mmproj-F16.gguf`)** — accepts OpenAI `image_url`, Responses `input_image`, and Anthropic `image.source` (`data:image/...;base64,...` or local `file://` paths) with dynamic resolution (`smart_resize`), exact 3D Interleaved M-RoPE, and cached multi-turn image follow-ups.
- **Native Qwen4 Tool Calling** — injects OpenAI `tools` definitions into `<tools>`, formats prior assistant `tool_calls` in Qwen4 XML, and streams `<tool_call>` blocks as standard OpenAI `delta.tool_calls` with `finish_reason: "tool_calls"`.
- **Thinking / Reasoning Controls** — maps `reasoning_effort` (`off`, `minimal`, `low`, `medium`, `high`, `max`) and separates `<think>...</think>` into `reasoning_content`.
- **Multi-Session Prefix Reuse** — seamlessly alternates between multiple local coding agents (`pi`, `opencode`, `Malm.app`) without re-prefilling 18K system prompts.
- **Native `Malm.app`** — SwiftUI macOS menubar monitor + chat app (`no.helgesverre.malm`) displaying live throughput, TTFT, MTP draft acceptance, Engram cache hit rate, Metal memory usage, and request history.

---

## Quickstart & Commands

### 1. Fetch Model & Build

```sh
just fetch-model          # download Qwen4-35B-A3B UD-IQ4_XS (2 shards) + MTP into models/
just fetch-mmproj         # download mmproj-F16.gguf (858 MiB) for native vision support
just app-release-build    # compile Metal 3.1 shaders + opt-3 Blood binary + release Malm.app
open dist/Malm.app        # launch menubar app + local server on 127.0.0.1:7420
```

### `just` Recipes

| Command | Description |
| --- | --- |
| `just metal` | Compile `metal/kernels.metal` → `target/malm.metallib` (`-std=metal3.1 -O3`) |
| `just build` | Build dev Blood engine binary → `target/malm` |
| `just release-build` | Build M2-native optimized binary (`BLOOD_CPU=native --opt 3 --lto thin`) → `target/malm-release` |
| `just app-build` / `just app-release-build` | Build & bundle `dist/Malm.app` (debug or release) |
| `just install` / `just reinstall` | Install optimized `Malm.app` to `~/Applications` |
| `just serve [port]` | Start HTTP server in foreground (default port `7420`) |
| `just dev` | Build and open debug `dist/Malm.app` |
| `just inspect <gguf...>` | Print GGUF metadata, quant breakdown, and M2 Max slab plan |
| `just fetch-model [quant]` | Download split GGUF model files from Hugging Face into `models/` |
| `just fetch-mmproj` | Download `mmproj-F16.gguf` (`858 MiB`) from Hugging Face for native vision |
| `just fetch-dflash2` / `just convert-dflash2` | Download `incoai/Qwen4-35B-A3B-DFlash2` and convert to `201.7 MiB` `Q4_K`/`Q8_0` GGUF v3 |
| `just fetch-dspine2` / `just convert-dspine2` | Download `tencent/Qwen4-35B-A3B-DSpine2-b8` and convert to `319.7 MiB` `Q4_K` GGUF v3 |
| `just wired-limit [mb]` | Raise macOS `iogpu.wired_limit_mb` cap (default `26624` MiB) |
| `just check` / `just lint` | Run `blood check` + `blood lint` |
| `just test` | Run the Blood test suite (`19` tests) |
| `just test-qsa` | Run white-box Metal tests (MTP, QSA FP16/Q8\_0, ReplaySSM GDN, Certified LM, DSpine2 kernels/taps, Vision IMROPE, `MTLBinaryArchive`) without model files |
| `just bench-qsa <baseline.metallib>` | Compare 108 attention workloads against the shader library from `0492a78` |
| `tools/bench-qsa.sh <baseline-dir> target` | Compare two release builds on identical prompts and verify generated text |
| `just package` / `just release` | Sign (and optionally notarize) `Malm.app` with Developer ID |

### Engine CLI Subcommands (`./target/malm-release`)

```sh
./target/malm-release                                  # Metal device info + compute self-check
./target/malm-release serve --port 7420 --ctx 32768    # OpenAI HTTP/SSE server (also --shard1/--shard2/--model-dir/--mmproj/--no-vision/--dflash/--dspine/--stub)
./target/malm-release generate <shard1> <shard2> <prompt> [max_tokens] [--dflash [path]] [--dspine [path]]
./target/malm-release load-check <shard1>              # measure zero-copy mmap + residency load time
./target/malm-release inspect <gguf...>                # inspect GGUF headers & slab layout
./target/malm-release tokenize <shard1> <text>         # encode + decode round-trip check
```

### HTTP API Endpoints (`http://127.0.0.1:7420`)

| Method & Path | Purpose |
| --- | --- |
| `GET /health`, `GET /v1/health` | Readiness probe (`{"status":"ready","engine":"malm",...}`) |
| `GET /v1/models` | OpenAI model listing (`qwen4-35b-a3b`) |
| `GET /v1/stats` | Live telemetry: tok/s, TTFT, MTP acceptance, Engram hits, Metal MiB, recent requests |
| `POST /v1/chat/completions` | OpenAI chat completions (SSE streaming & buffered, tools, `reasoning_effort`) |

### Tuning & Diagnostic Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `MALM_CACHE_MAX_MB` | `1024` | Max pageable CPU host RAM (MiB) for the 6-slot LRU prefix cache |
| `MALM_MTP_K` | `6` | Cap speculative draft horizon (`0` disables MTP drafting) |
| `MALM_MTP_MARGIN` | `2.0` | Logit margin gate for adaptive `K=1..6` (`0.0` = fixed `K`) |
| `MALM_DFLASH` / `MALM_DFLASH_PATH` / `MALM_DF2_ALPHA` | `0` / `0.90` | Set `1` (or pass `--dflash [path]`) to attach the 202 MiB `DFlash2` parallel `K=7` drafter (`ALPHA` tunes adaptive `K∈[1..7]`) |
| `MALM_GPU_PRIORITY` | `0` | AGX Metal command queue priority (`0` = high priority vs desktop contention; `-1` disables) |
| `MALM_GDN_FP32` | `0` | Set `1` to force legacy 60 MiB FP32 GDN recurrent state instead of 30 MiB BF16 lazy-fold |
| `MALM_DSPINE2` / `MALM_DSPINE2_PATH` | `0` | Set `1` (or pass `--dspine [path]`) to attach the 320 MiB `DSpine2-b8` parallel `K=7` drafter |
| `MALM_DSPINE_MIN_CONF` / `MALM_DSPINE_MAX_K` | `0.0` / `7` | Confidence gate (e.g. `0.45`) and horizon cap for `DSpine2-b8` verify pruning |
| `MALM_NO_PLD` | `0` | Set `1` to disable $O(1)$ SAM-Decoding suffix lookup drafting |
| `MALM_TOKEN_RECYCLE` | `1` | Set `0` to disable Bigram Token Recycling idle verify lane fill |
| `MALM_NO_TOOL_JUMP` | `0` | Set `1` to disable Qwen4 `<tool_call>` XML structural jump-forward drafting |
| `MALM_NO_CERTIFIED_LM` | `0` | Set `1` to disable Certified Two-Stage Exact 248K LM Head |
| `MALM_KV_Q8` | `0` | Set `1` to enable `Q8_0` QSA KV cache (`-330 MiB` GPU RAM, `-46.9%` prefix snapshots) |
| `MALM_NO_PSO_CACHE` | `0` | Set `1` to bypass the `MTLBinaryArchive` PSO disk cache |
| `MALM_NO_PREFIX_CACHE` | `0` | Set `1` to bypass multi-session prefix cache |
| `MALM_DRAFT_FULL_VOCAB` | `0` | Set `1` to use full 248K `Q6_K` LM head for drafting instead of `Q4_0` shortlist |
| `MALM_ENGRAM_CACHED` | `0` | Set `1` to let Engram `pread` use macOS page cache instead of `F_NOCACHE` |
| `MALM_USE_MMAP` | `1` | Set `0` to fall back to `F_NOCACHE pread` into anonymous Metal slabs |
| `MALM_MODEL_DIR` / `MALM_SHARD1` / `MALM_SHARD2` | default `models/` | Override split GGUF paths (e.g. swap in `Qwen4-35B-A3B-Uncensored` or another quant) |
| `MALM_MMPROJ` / `MALM_NO_VISION` | default `mmproj-F16.gguf` | Override vision projector GGUF path, or set `MALM_NO_VISION=1` to disable vision |
| `MALM_VISION_MAX_PIXELS` | `589824` (`768²`) | Max resized image pixels (`smart_resize` to multiples of 32; lower = faster ViT) |
| `MALM_GPU_TIME` / `MALM_SPEC_PROFILE` / `MALM_PREFIX_DEBUG` | unset | Per-CB GPU timing, per-round MTP breakdown, and prefix cache hit logs |

---

## Using `malm` with Coding Agents & Clients

Make sure `Malm.app` (or `./target/malm-release serve`) is running and healthy first:

```sh
curl -s http://127.0.0.1:7420/health
# {"status":"ready","engine":"malm","version":"0.1.0","gpu":"Apple M2 Max"}
```

### `pi` (`~/.pi/agent/models.json`)

Add `malm` as an `openai-completions` provider in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "malm": {
      "api": "openai-completions",
      "apiKey": "malm",
      "baseUrl": "http://127.0.0.1:7420/v1",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "contextWindow": 32768,
          "maxTokens": 8192,
          "input": ["text", "image"],
          "reasoning": true
        }
      ]
    }
  }
}
```

Then run `pi --provider malm --model qwen4-35b-a3b` (or select `malm / qwen4-35b-a3b` in `/model`).

### OpenCode (`~/.config/opencode/opencode.json`)

Add `malm` under `"provider"` in `~/.config/opencode/opencode.json`:

```json
{
  "provider": {
    "malm": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Malm (Local M2 Max)",
      "options": {
        "baseURL": "http://127.0.0.1:7420/v1",
        "apiKey": "malm-local"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 35B-A3B (Malm)",
          "attachment": true,
          "reasoning": true,
          "modalities": {
            "input": ["text", "image"],
            "output": ["text"]
          },
          "limit": {
            "context": 65536,
            "output": 8192
          }
        }
      }
    }
  }
}
```

> **Tip:** `limit.context` is set to `65536` in OpenCode so OpenCode's ~20K auto-compaction buffer doesn't compact Turn 1 against its ~18K system+tools prompt; `malm serve` still enforces its configured `--ctx 32768` limit cleanly.

### `curl` / Any OpenAI SDK

```sh
curl -N http://127.0.0.1:7420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "reasoning_effort": "low",
    "temperature": 0.0,
    "stream": true,
    "messages": [{"role": "user", "content": "Write a Python ring buffer class."}]
  }'
```

Point any OpenAI-compatible tool (Cursor, Continue, Aider, Python `openai` SDK) at `base_url="http://127.0.0.1:7420/v1"`, `model="qwen4-35b-a3b"`, and any non-empty API key.

---

## Layout

- `package.blood`, `main.blood`, `server.blood`, `tokenizer.blood`, `weights.blood`, `engine.blood`, `metal.blood`, `io.blood` — Blood engine host, GGUF loader, BPE + streaming UTF-8 tokenizer, OpenAI HTTP/SSE server, and tool-call parser
- `metal/` — 158 Metal 3.1 compute shaders (`kernels.metal` + `dspine2_kernels.metal` + `vision_kernels.metal`), ObjC/C engine & prefix cache (`qwen4_engine.m`, `dspine2_driver.h`, `sam_draft.h`, `qsa_splitk.h`, `vision.m`), Metal residency bridge (`bridge.m`), and NVMe Engram pager (`engram.c`)
- `app/` — Native Swift macOS menubar monitor & chat app (`no.helgesverre.malm`)
- `docs/` — Architecture notes, research (`docs/research/`), ADRs (`docs/adr/`), and standardized benchmarks (`docs/benchmarks/`)
- `tools/` — App bundling, signing, notarization, benchmark runners, and `convert_dspine2.py` (`DSpine2-b8` → `Q4_K` GGUF converter)
- `probes/` — Gitignored scratch directory for isolated GPU/CPU microbenchmarks and regression tests
