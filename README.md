<p align="center">
  <img src="assets/banner.png" alt="malm — Apple M2 Max Qwen4-35B-A3B Metal 3 LLM inference engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/anomalyco/blood"><img src="assets/badge-blood.svg" alt="Blood 0.0.25" /></a>
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/Qwen-4--35B--A3B-615CED?style=flat-square&labelColor=18181B&logo=qwen&logoColor=white" alt="Qwen4-35B-A3B" /></a>
  <a href="metal/kernels.metal"><img src="https://img.shields.io/badge/Metal-3.1%20%C2%B7%20160%20kernels-3F3F46?style=flat-square&labelColor=18181B&logo=apple&logoColor=white" alt="Metal 3.1 · 160 kernels" /></a>
  <a href="docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md"><img src="https://img.shields.io/badge/decode-189%20mean%20%C2%B7%20326%20peak%20tok%2Fs-16A34A?style=flat-square&labelColor=18181B" alt="Decode 189 mean · 326 peak tok/s" /></a>
  <a href="docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md"><img src="https://img.shields.io/badge/prefill-1%2C275%20tok%2Fs-0D9488?style=flat-square&labelColor=18181B" alt="Prefill 1,275 tok/s" /></a>
  <a href="docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md"><img src="https://img.shields.io/badge/context-64K%20QSA-0284C7?style=flat-square&labelColor=18181B" alt="Context 64K QSA" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-52525B?style=flat-square&labelColor=18181B" alt="MIT License" /></a>
</p>

Hyper-optimized local LLM inference engine for **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS` 2-shard split GGUF), built specifically around the unified memory hierarchy, NVMe SSD, and Metal 3 GPU of an **Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s)**.

- **Engine & HTTP server:** [Blood](https://github.com/anomalyco/blood) host + thin ObjC/C Metal bridge + **160 hand-written Metal 3.1 compute shaders** across 9 domain modules (`metal/`)
- **Target architecture:** Qwen4-35B-A3B (40-layer 3:1 Gated DeltaNet + Qwen Sparse Attention with Lightning Indexer & unconditional `Q8_0_v2` KV cache, 256-expert MoE / 8+1 active, 4-stream Hyper-Connections, 20.5B NVMe-paged Engram PLE table, auto-detected `DFlash2` branching-tree parallel drafter + hybrid long-context `blk.40` MTP routing, native Qwen3-VL ViT + 3D Interleaved M-RoPE vision)
- **Zero-flag defaults:** `malm serve` and `Malm.app` automatically detect `dflash2-q4_k.gguf` and `mmproj-F16.gguf`, boot unpinned with **0 MiB** wired GPU RAM (auto-unpinning `~20.6 GiB` after `3 s` idle for `0` WindowServer OOMs on stock 32 GB macOS), grow/shrink a 64K (`65536`) `Q8_0_v2` KV context dynamically (`20,345–20,589 MiB` active), and serve a concurrent multi-client OpenAI HTTP/SSE API (`127.0.0.1:7420`, 12 HTTP workers + 1 serialized Metal GPU lane) alongside the native Swift macOS menubar & chat app (`Malm.app`)

---

## Benchmarks (`Apple M2 Max · 32 GB`)

<p align="center">
  <img src="assets/benchmarks.png" alt="Malm vs llama.cpp 1.2.0 matched benchmark leaderboard on Apple M2 Max 32 GB (Qwen4-35B-A3B UD-IQ4_XS)" width="100%" />
</p>

### Matched Head-to-Head Comparison (Same Mac, Same OS, Identical `UD-IQ4_XS` GGUF)

Tested sequentially on an **Apple M2 Max (38-core GPU, 32 GB, macOS 15.6)** at `--ctx 24576`, `temperature=0`, thinking off, strictly one Metal process at a time:

| Engine & Configuration | Gorilla-6 Mean Decode | `prose` | `code` | `json` | `edit` | `math` | `sql` | **4K Cold Prefill** | **18K Cold Prefill** | **4K Decode** | **18K Decode** | Metal Alloc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Malm v0.4.0 (default: auto-DFlash2 + Hybrid MTP)** | **187.8 tok/s** *(4.10×)* | **106.5** | 180.9 | **192.2** | **240.5** | 190.6 | 216.3 | **1,255** | **1,271** *(2.68×)* | 116.5* | **116.7*** | **20,957 MiB** |
| **Malm v0.4.0 (`--no-dflash`, `blk.40` MTP only)** | **163.8 tok/s** *(3.58×)* | **107.9** | 164.0 | 184.9 | 185.0 | 163.0 | 177.8 | 1,245 | **1,259** *(2.66×)* | 116.5 | **116.7** *(2.92×)* | **20,684 MiB** |
| Malm v0.1.0 (`--dflash` Tree `B≤8`) | 127.4 tok/s *(2.78×)* | 79.9 | 122.3 | 130.5 | 148.5 | 142.5 | 140.4 | 690 *(878 iso)* | 762 *(1.61×)* | 74.4 | 83.9 | 20,957 MiB |
| `llama-server 1.2.0` (`--spec-type draft-mtp`) | 63.7 tok/s *(1.39×)* | 53.5 | 62.5 | 62.1 | 70.2 | 68.5 | 65.8 | 476 | 458 | 47.7 | 29.0 | — |
| `llama-server 1.2.0` (Spec OFF, `-fa on`) | 45.8 tok/s *(1.00×)* | 53.8 | 44.7 | 44.6 | 43.6 | 44.1 | 43.6 | 462 *(1.00×)* | 474 *(1.00×)* | 42.9 | 40.0 | — |

*\*Default hybrid routing keeps `DFlash2` active inside its 2K sliding window (`187.8–195.2 tok/s` code/mean, `326.1 tok/s` peak) and automatically hands off to warm adaptive `blk.40` MTP at `pos > 2048` (`69.0%` acc vs `52.0%`), sustaining `1,253–1,275 tok/s` cold prefill and `111–144 tok/s` decode at 18K–20K under the default `--ctx 65536` (`20,345–20,589 MiB` active via `4K↔64K` lazy KV + `113 MiB` scratch heap aliasing, `0` OOMs).*

### Published External M2 Max Context *(Different Machines / RAM / Quants / macOS)*

| Engine | Reported Hardware / Quant | Decode tok/s | Cold Prefill tok/s |
| --- | --- | ---: | ---: |
| **Malm v0.4.0 (zero-flag default)** | **M2 Max 38c · 32 GB · macOS 15.6 · `UD-IQ4_XS`** | **188–195 mean (326.1 peak) · 111–117 @ 18K–20K** | **1,260 @ 4K · 1,271–1,275 @ 13K–18K** |
| Splash-M1 1.8.2 *(external)* | M2 Max 64 GB · macOS 26.4+ · modified `UD-Q4_K_M` | 115 avg (21 turns) · 236 peak | 1,003 @ 18.6K |
| Splash-M1 *(32 GB anecdotal)* | M2 Max 32 GB · MLX 4-bit | ~96–100 median · 177 peak | — |
| oMLX *(external)* | M2 Max 30c · 32 GB · `oQ4h` / 38c · 64 GB · `oQ4e` | 63–82 *(32 GB)* / 85–99 *(64 GB)* | 1,210 @ 4K *(64 GB)* |
| Strata *(external)* | M2 Max 38c · 96 GB · `UD-IQ4_XS` | 48.7–53.3 | 898 @ 4K |

### Engine & System Telemetry

| Metric | Measured | Notes |
| --- | ---: | --- |
| Warm engine weight load (`load=`) | **214–334 ms** | `RO MAP_SHARED` zero-copy mmap + 5× parallel `MTLResidencySet` |
| Cold NVMe weight load (`19.5 GiB`) | **3.95 s** | ~5.2 GB/s sustained NVMe saturation |
| `Malm.app` launch → `/health` ready | **1.1–1.3 s** | Zero-GPU unpinned boot (`resident: false`, `0 MiB` wired GPU RAM, `0` startup jetsam kills) |
| Idle residency release & warm wake | **~20.6 GiB freed / 232–280 ms wake** | `3 s` idle unpin (`endResidency` + queue drop + purgeable scratch); `0` WindowServer OOMs on stock 32 GB macOS |
| Multi-turn / `<think>`-stripped follow-up TTFT | **183–279 ms** | `13,500–14,900 tok/s` eff. prefill via 6-slot LRU prefix cache |
| Cold server restart 18K follow-up TTFT (NVMe cache) | **473–742 ms** | `24.2×–38.8×` faster than cold `18 s` prefill via `F_NOCACHE` XXH64 v2 `.mpfx` snapshots |
| Long-context cold prefill (`4K / 13.4K / 18K / 36K / 58K`) | **1,260 / 1,275 / 1,271 / 1,209 / 1,175 tok/s** | 4-bucket MoE worklist + WY-32 GDN + fused HC + GQA-8 MMA sparse prefill (`B=1024`, per-4-layer yielding CBs) |
| Brand-new 18K OpenCode session TTFT | **871 ms** | `46.5×` faster than cold start via `is_sys_anchor` |
| Vision ViT (`mmproj-F16.gguf`, `768²`) | **314 ms GPU / 336 ms wall** | `0 MiB` idle GPU RAM, `0%` UBC page-cache churn, `cos_sim = 0.999999` |
| Active Metal RAM (`4K / 24K / 40K / 64K`, stock macOS) | **20,345 / 20,368 / 20,292 / 20,589 MiB** | `113 MiB` `MTLHeapTypePlacement` scratch aliasing + `4K↔64K` granular lazy KV & auto-shrink (`0 MiB` wired idle) |
| Live `/v1/stats` & `/health` under active inference | **<1 ms** | 12 concurrent HTTP workers + lock-free progress snapshot decoupled from GPU lane |

See the full [Sprint T (`v0.3.0`) Benchmarks](docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md), [Sprint S Long-Context Benchmarks](docs/benchmarks/2026-12-28-sprint-s-long-context.md), [v0.1.0 Matched Competitive Leaderboard](docs/benchmarks/2026-12-28-v0.1.0-leaderboard.md), [Apple M2 Max hardware/API/codegen research reports](docs/research/), and [earlier benchmarks](docs/benchmarks/).

---

## Techniques

| Area | Technique | Implementation | Impact |
| --- | --- | --- | --- |
| **Memory & Startup** | Zero-GPU unpinned startup (`queue=nil`, `resident=false`) + `3 s` idle unpin (`endResidency` + `MTLCommandQueue` drop + `MTLPurgeableStateEmpty`/`Volatile` scratch) + `RO MAP_SHARED` zero-copy `mmap` | `metal/bridge.m`, `metal/qwen4_engine.m`, `server.blood` | `1.1–1.3 s` boot with `0` startup jetsam kills; releases **`~20.6 GiB`** wired RAM + AGX spill pool when idle (`232–280 ms` warm wake, **`0`** WindowServer Metal OOMs on stock 32 GB macOS) |
| **Memory & Startup** | `113 MiB` `MTLHeapTypePlacement` disjoint scratch aliasing + granular `4K↔64K` lazy KV growth & immediate shrink-back + proportional DFlash2 (`>8K`) / CertLM (`>24K`) shedding + direct MoE/CertLM dispatches | `metal/qwen4_engine.m`, `metal/dflash2_driver.h` | Saves **`-363 MiB`** scratch (`B=1024` intact) + eliminates AGX indirect-compute driver pools (`0` `dispatchThreadgroupsWithIndirectBuffer`); keeps active 4K–64K within **`20,292–20,589 MiB`** (`0` OOMs) |
| **Memory & Startup** | Persistent `MTLBinaryArchive` PSO disk cache + parallel build + 512-slot `b_idx_k_raw_cache` ring | `metal/qwen4_engine.m`, `metal/kernels.metal` | Caches all 160 Metal PSOs in `~/Library/Caches/malm/` (`~9 ms` warm load, auto-recovers corrupt caches); frees **173.25 MiB** wired GPU RAM |
| **Desktop & Silicon** | Stock macOS GPU priority default (opt-in `MALM_GPU_PRIORITY=0..2`) + yielding per-4-layer prefill CBs (`MALM_PREFILL_CB_LAYERS=4`) + `__unsafe_unretained` ARC elimination + ARM64 asm sampler | `metal/bridge.m`, `metal/qwen4_engine.m` | Smooth 120 Hz ProMotion WindowServer interleaving during 64K cold prefill; `0` ARC retains in `encode_gemv`; `8.1×–29.7×` faster ARM64 CPU sampling |
| **Dense Decode (`B=2..8`)** | High-occupancy register-direct Strided K-Split Apple8 `sgmatrix` decode kernels (10 kernels: `Q5_K`/`Q8_0`/`Q4_K`/`BF16`, fused `HC down`/`up`, `shexp`, `router`, `Q4_0` LM head) | `metal/gemm_decode.metal`, `metal/qwen4_engine.m`, `metal/dflash2_driver.h` | Zero `smW`, 0 inner barriers; lifts 40L `B=8` dense verify `88.5 → 199.5 GB/s` (**2.25×**, `-10.6 ms/rd`), DF2 5L dense **2.65×**, Gorilla-6 decode `127 → 188–195 tok/s` (**326.1 peak**) with **0 B** extra RAM |
| **Dense Prefill** | Splash Apple7/8 `sgmatrix::mma_acc` `BM=32, BN=64` zero-repack prefill GEMMs (`Q5_K`/`Q8_0`/`Q6_K`/`BF16`/`F32`) | `metal/gemm_prefill.metal`, `metal/kernels.metal` | 6 TGs/core (`5,120 B` TG SRAM, 1 barrier/step), **0 MiB** repack RAM |
| **MoE Prefill** | 3-stage parallel order-preserving grouping + 4-bucket Dynamic Tile-Worklist MoE (`BN=64/32/16/8` `IQ4_XS` Gate+Up & `Q4_K` Down) | `metal/moe_prefill.metal`, `metal/qwen4_engine.m` | `44×` faster grouping (`-32 ms`) & eliminates Zipf stragglers (`-194 ms`/chunk, 56.1 KiB scratch) → **`1,260–1,275 tok/s`** cold prefill (`0 OOM` @ 64K) |
| **GDN & HC Prefill** | Chunkwise WY-32 BF16 GDN recurrence (`gdn_wy32_prep_hk` + `gdn_recurrence_chunk_wy_bf16`), fused `Q6_K` `hc_up_collapse_q6_k_prefill_bm32`, & `gemm_q8_0_bm32_bn64_smallm` | `metal/gdn_prefill.metal`, `metal/qwen4_engine.m` | Reuses dead `b_hc_g` (**0.00 MiB** extra RAM); `2.18×` GDN prefill, `1.36×` HC up+collapse (bit-exact, 0 DRAM bounce), `2.73×` `ssm_beta_alpha` (`-43 ms`/chunk) |
| **Quantized `B=1` & Router** | FMA-rearranged `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS` GEMV & MoE kernels + 64-TG cooperative single-dispatch fused MoE router GEMV + Top-8 softmax | `metal/kernels.metal`, `metal/qwen4_engine.m` | Shiftless `0xF0` nibbles, `uint2`/`uint4` loads, hoisted `-32·Σx`; eliminates 41 router dispatches & barriers per pass |
| **LM Head** | 100% GPU-resident Certified Two-Stage Exact 248K LM Head | `metal/kernels.metal`, `metal/qwen4_engine.m` | Unified 248K mid-riser `Q4_0` SoA sketch + Cauchy–Schwarz pruning + indirect `Q6_K` (`1.62×–2.34×`, 0-mismatch exact greedy, reused by `blk.40` & `DFlash2`) |
| **GDN Mixer** | Unconditional BF16 GDN recurrent state + lazy deferred tape folding + TG-SRAM tree snapshots (`3×8 KiB`) | `metal/kernels.metal`, `metal/spec_verify.metal` | Cuts `b_gdn_S` `60 → 30 MiB` (`−110 MiB` total w/ scratch aliasing), `0 DRAM` branching-tree rollback, `0.00 ms` post on full accept |
| **Speculative Decode** | Auto-detected `Qwen4-35B-A3B-DFlash2` `B≤8` Branching Tree Drafter (`Q4_K`/`Q8_0`, 201 MiB) + Split-K MMA attention (`df2_gqa_attn_b8_v2_sk`) + adaptive long-context `DFlash2 ↔ blk.40` MTP hybrid scheduler | `metal/dflash2_kernels.metal`, `metal/dflash2_driver.h`, `metal/hybrid_spec.h`, `metal/qwen4_engine.m` | 1-CB 7-token draft, 0 MiB extra LM head RAM, `5.96×` DF2 attn at 2K ring (`1.13 → 0.19 ms`), automatic `pos > 2048` MTP takeover with backoff re-probe (`188–195 tok/s` short, `111–117 tok/s` @ 18K–20K) |
| **Speculative Decode** | Native embedded `blk.40` MTP (`K=1..6`, adaptive margin gate) + $O(1)$ `SAM-Decoding` suffix automaton + Bigram Token Recycling + 14-state `<tool_call>` XML jump-forward drafter | `metal/sam_draft.h`, `metal/qwen4_engine.m`, `server.blood` | Lossless Leviathan rejection sampling (`temp > 0`), `11.6 ns` suffix lookup at 32K, `49 ns` `K=6` schema-aware tool jumps |
| **Long Context (QSA)** | 128K GPU-resident adaptive-radix Top-512 (`qsa_indexer_topk512_v2`) + unconditional `Q8_0_v2` FP16-ALU KV + exact GQA-8 MMA sparse prefill (`qsa_attn_sparse_gqa8_mma_q8`) + adaptive Split-K policy | `metal/qsa_attention.metal`, `metal/qsa_splitk.h`, `metal/qwen4_engine.m` | Eliminates 32K GPU→CPU cliff up to 128K (0 B extra scratch, bit-exact ties), saves `248–660 MiB` RAM, `2.58×–2.74×` faster sparse prefill attn |
| **Long Context Verify** | 2-way D-split MMA Shared-KV speculative verify (`qsa_attn_sparse_gqa8_verify_shared_sk_q8`, `B=4..8` in 1 KV pass) + GQA-8 Split-K `Q8_0_v2` tree sparse attention + tree state compaction | `metal/spec_verify.metal`, `metal/qwen4_engine.m` | Exact per-row union (lossless, 0 B extra RAM) cuts sparse verify KV DRAM reads `4×–8×` |
| **Engram Paging** | Async 8-thread `QOS_CLASS_USER_INITIATED` `F_NOCACHE` 64 KiB-coalesced NVMe pager (`B=1024`) + double-buffered chunk overlap + NEON `vqtbl1q_s8` | `metal/engram.c`, `metal/qwen4_engine.m` | Leaves UI QoS & 4 cores uncontested for macOS; `0 ms` Engram stall on prefill chunk 1+; `3.27×` NEON dequant; `85.4%` hot n-gram survival across 18K scans |
| **Multi-Session Cache** | 6-slot LRU pageable CPU prefix cache + crash-safe NVMe persistent prefix cache (`F_NOCACHE`, XXH64, format v2 `Q8_0_v2` + BF16, atomic rename, `is_sys_anchor`) | `metal/qwen4_engine.m`, `metal/prefix_disk_cache.h` | `6.6×–8.0×` faster turn saves; **`473–742 ms`** cold server restart TTFT on 18K prompts (`24.2×–38.8×` faster, bit-exact output) |
| **Multimodal Vision** | Native Metal 3.1 Qwen3-VL ViT (Direct-RGBA8 + `uint4` loads + FP16 `64×64` MMA + `simdgroup_half8x8` FA2 + 4 KiB-aligned `F_NOCACHE` parallel `pread`) + 3D IMROPE (`Q8_0_v2` KV) | `metal/vision.m`, `metal/vision_kernels.metal` | **0 MiB** idle GPU RAM (`0%` UBC page-cache pollution), **`314 ms`** GPU / **`336 ms`** wall ViT (`cos_sim = 0.999999`) |
| **Streaming & API** | Stateful `StreamUtf8Decoder` + native Qwen4 XML tool-call parser | `tokenizer.blood`, `server.blood` | Zero split-emoji UTF-8 corruption; schema-typed OpenAI `delta.tool_calls` streaming |
| **Concurrent Server** | 12 HTTP workers + 1 serialized Metal GPU worker, FIFO queue, non-blocking `/v1/stats`, socket-poll disconnect cancellation, & `POST /v1/cache/clear` | `server.blood`, `metal/qwen4_engine.m` | `<1 ms` telemetry during heavy prefill/decode; safe multi-harness concurrency (`pi`, `opencode`, `Malm.app`); instant abort on client drop |

---

## Features

- **Concurrent Multi-Client OpenAI HTTP & SSE Server** (`127.0.0.1:7420`) — 12 HTTP workers feeding a single serialized Metal GPU lane with FIFO queueing, `<1 ms` non-blocking `/health`, `/v1/models`, and `/v1/stats`, instant client-disconnect cancellation (`finish_reason: "cancelled"`), `POST /v1/cache/clear`, and full `stream: true/false`, `usage`, `temperature`, `top_p`, `top_k`, `seed`, `max_tokens` / `max_completion_tokens` support.
- **Zero-flag Auto-DFlash2 & Auto-Vision** — automatically attaches `dflash2-q4_k.gguf` (parallel tree drafter + hybrid long-context MTP) and `mmproj-F16.gguf` (native Qwen3-VL ViT + 3D IMROPE) whenever present in `models/`.
- **Native Vision (`mmproj-F16.gguf`)** — accepts OpenAI `image_url`, Responses `input_image`, and Anthropic `image.source` (`data:image/...;base64,...` or local `file://` paths) with dynamic resolution (`smart_resize`), exact 3D Interleaved M-RoPE, and cached multi-turn image follow-ups.
- **Native Qwen4 Tool Calling** — injects OpenAI `tools` definitions into `<tools>`, formats prior assistant `tool_calls` in Qwen4 XML, and streams `<tool_call>` blocks as standard OpenAI `delta.tool_calls` with `finish_reason: "tool_calls"`.
- **Thinking / Reasoning Controls** — maps `reasoning_effort` (`off`, `minimal`, `low`, `medium`, `high`, `max`) and separates `<think>...</think>` into `reasoning_content`.
- **Multi-Session Prefix Reuse** — seamlessly alternates between multiple local coding agents (`pi`, `opencode`, `Malm.app`) via 6-slot RAM LRU + persistent NVMe `.mpfx` cache without re-prefilling 18K system prompts.
- **Desktop-Friendly Unified Memory & 120 Hz Responsiveness** — zero-GPU unpinned startup (`resident: false`), `3 s` idle unpin releasing `~20.6 GiB` wired Metal + AGX spill RAM back to macOS (`232–280 ms` warm wake), `113 MiB` `MTLHeapTypePlacement` scratch aliasing, granular `4K↔64K` lazy KV growth & immediate shrink-back with proportional DFlash2 (`>8K`) / CertLM (`>24K`) shedding, yielding per-4-layer prefill CBs, stock GPU priority, and `QOS_CLASS_USER_INITIATED` Engram workers → **`0` WindowServer Metal OOMs** on stock 32 GB macOS.
- **Native `Malm.app`** — SwiftUI macOS menubar monitor & multimodal chat app (`no.helgesverre.malm`):
  - **Chat:** free sticky-bottom scroll (unlocks immediately when scrolling up), jitter-free streaming markdown & code highlighting, reply cap up to `8,192` tokens, image attach/drop/paste, and keyboard shortcuts (`⌘1` Monitor, `⌘2` Chat, `⌘N` New Chat, `⌘.` Stop, `⇧⌘C` Copy API URL).
  - **Monitor & MenuBar:** animated icon-only menubar equalizer dots while busy (`0%` idle CPU, respects Reduce Motion), live external-client activity & queue depth, `"Idle · unpinned (freed for macOS)"` residency status (`resident` telemetry), `Engram hits`, Prefix RAM/NVMe usage bars with one-click Clear popover (`RAM` or `RAM + NVMe`), speculative `×/step` gain & drafter badge, Metal memory gauge, and per-request `finish_reason`, thinking/reply/tool/vision breakdowns.

---

## Quickstart & Commands

### Install via Homebrew (macOS arm64, macOS 15+)

```sh
brew install --cask helgesverre/tap/malm
```

Installs signed & notarized `Malm.app` to `/Applications` and links the `malm` CLI engine binary onto your `PATH`.

### Build from Source & One-Command Model Setup

```sh
just fetch-model          # download Qwen4-35B-A3B (2 shards + MTP), mmproj-F16.gguf, and DFlash2 (auto-converts dflash2-q4_k.gguf)
just install              # compile Metal 3.1 shaders + opt-3 Blood binary + release Malm.app -> ~/Applications/Malm.app
open ~/Applications/Malm.app  # launch menubar app + local server on 127.0.0.1:7420 (auto-DFlash2, auto-Vision, 64K ctx)
```

### `just` Recipes

| Command | Description |
| --- | --- |
| `just metal` | Compile `metal/kernels.metal` (+ 8 domain modules) → `target/malm.metallib` (`-std=metal3.1 -O3`) |
| `just build` | Build dev Blood engine binary → `target/malm` |
| `just release-build` | Build M2-native optimized binary (`BLOOD_CPU=native --opt 3 --lto thin`) → `target/malm-release` |
| `just app-build` / `just app-release-build` | Build & bundle `dist/Malm.app` (debug or release) |
| `just install` / `just reinstall` | Build and install optimized `Malm.app` to `~/Applications` |
| `just uninstall` | Remove `~/Applications/Malm.app` |
| `just serve [port]` | Start HTTP server in foreground (default port `7420`, zero-flag auto-DFlash2 + auto-Vision + 64K ctx) |
| `just dev` | Build and open debug `dist/Malm.app` |
| `just inspect <gguf...>` | Print GGUF metadata, quant breakdown, and M2 Max slab plan |
| `just fetch-model [quant]` | One-command setup: download split GGUF shards + MTP + `mmproj-F16.gguf` + `DFlash2` and convert `dflash2-q4_k.gguf` |
| `just wired-limit [mb]` | Raise macOS `iogpu.wired_limit_mb` cap (default `26624` MiB) |
| `just check` / `just lint` | Run `blood check` + `blood lint` |
| `just test` | Run the Blood test suite (`22` tests, including `VERSION` sync check) |
| `just test-qsa` | Run white-box Metal tests (`Q8_0_v2` QSA, 128K topk, MMA prefill, shared-KV/tree verify, BF16 GDN + WY-32 + HC, worklist MoE, dense decode, Certified LM, Vision IMROPE, DF2 Split-K, Hybrid Spec, NVMe prefix cache, `MTLBinaryArchive`, scratch heap aliasing, `4K↔64K` lazy KV grow/shrink/shed, residency & purgeable scratch round-trip) without model files |
| `just bench-qsa <baseline.metallib>` | Compare 108 `Q8_0_v2` attention workloads against a baseline metallib |
| `tools/bench-qsa.sh <baseline-dir> target` | Compare two release builds on identical prompts and verify generated text |
| `just bump <version>` | Bump single-source-of-truth `VERSION`, `package.blood`, and `server.blood` (`MALM_VERSION`) in one command |
| `just package` / `just release` | Sign (and optionally notarize) `Malm.app` with Developer ID |

### Engine CLI Subcommands (`./target/malm-release`)

```sh
./target/malm-release                                  # Metal device info + compute self-check
./target/malm-release serve --port 7420                # OpenAI HTTP/SSE server (default --ctx 65536, auto-DFlash2, auto-Vision; optional --shard1/--shard2/--model-dir/--mmproj/--no-vision/--dflash/--no-dflash/--stub)
./target/malm-release generate <shard1> <shard2> <prompt> [max_tokens] [--dflash [path]] [--no-dflash]
./target/malm-release load-check <shard1>              # measure zero-copy mmap + residency load time
./target/malm-release inspect <gguf...>                # inspect GGUF headers & slab layout
./target/malm-release tokenize <shard1> <text>         # encode + decode round-trip check
```

### HTTP API Endpoints (`http://127.0.0.1:7420`)

| Method & Path | Purpose |
| --- | --- |
| `GET /health`, `GET /v1/health` | Readiness probe (`{"status":"ready","engine":"malm",...}`); non-blocking (`<1 ms`) during inference |
| `GET /v1/models` | OpenAI model listing (`qwen4-35b-a3b`); non-blocking (`<1 ms`) during inference |
| `GET /v1/stats` | Non-blocking (`<1 ms`) live telemetry: `resident` status, in-flight `active_request` stage/speed & `queued_requests`, tok/s, TTFT, `tokens_per_step` & drafter, Engram hits, Prefix RAM/NVMe usage, Metal MiB, vision status, recent request breakdown (`finish_reason`, think/reply/tools/vision) |
| `POST /v1/chat/completions` | OpenAI chat completions (SSE streaming & buffered, vision, tools, `reasoning_effort`), FIFO-queued across 12 HTTP workers onto the single Metal GPU lane with instant client-disconnect cancellation |
| `POST /v1/cache/clear` | Safely clear live GPU KV + RAM prefix cache slots on the GPU lane (pass `?disk=true` or `{"disk":true}` to also clear NVMe persistent `.mpfx` prefix snapshots) |

### Runtime Environment Variables (21)

#### Model & Feature Overrides

| Variable | Default | Purpose |
| --- | --- | --- |
| `MALM_MODEL_DIR` | `models/Qwen4-35B-A3B` | Base directory for split GGUF shards and `mmproj-F16.gguf` |
| `MALM_SHARD1` / `MALM_SHARD2` | auto-discovered in `MALM_MODEL_DIR` | Explicit override paths for shard 1 & shard 2 GGUF files |
| `MALM_MMPROJ` | `models/Qwen4-35B-A3B/mmproj-F16.gguf` | Override vision projector GGUF path |
| `MALM_NO_VISION` | unset (`0`) | Set `1` to disable auto-attaching the vision encoder |
| `MALM_VISION_MAX_PIXELS` | `589824` (`768²`) | Max resized image pixels (`smart_resize` to multiples of 32; lower = faster ViT) |
| `MALM_DFLASH_PATH` | `models/Qwen4-35B-A3B-DFlash2/dflash2-q4_k.gguf` | Override path to converted `DFlash2` GGUF drafter |
| `MALM_NO_DFLASH` | unset (`0`) | Set `1` to disable auto-attaching `DFlash2` (falls back to `blk.40` MTP) |
| `MALM_MTP_K` | `6` | Cap speculative draft horizon (`0` disables speculative drafting for baseline benchmarking) |

#### Cache, Memory & Desktop Scheduling

| Variable | Default | Purpose |
| --- | --- | --- |
| `MALM_CACHE_MAX_MB` | `1024` | Max pageable CPU host RAM (MiB) for the 6-slot LRU prefix cache |
| `MALM_DISK_CACHE_MB` | `4096` | NVMe persistent prefix cache budget in MiB (`0` disables) |
| `MALM_DISK_CACHE_DIR` | `~/Library/Caches/malm/prefix_cache` | Directory override for `.mpfx` v2 NVMe prefix snapshots |
| `MALM_DISK_CACHE_THREADS` | `4` | Parallel `pread` worker threads for NVMe prefix snapshot restore |
| `MALM_PSO_CACHE_DIR` | `~/Library/Caches/malm` | Directory override for the `MTLBinaryArchive` Metal PSO cache |
| `MALM_IDLE_UNPIN_SEC` | `3` | Seconds of idle before unpinning Metal residency + dropping command queue (`0` disables) |
| `MALM_PREFILL_CB_LAYERS` | `4` | Layers per pipelined prefill `MTLCommandBuffer` for 120 Hz WindowServer preemption (`0` = monolithic 40-layer CB) |
| `MALM_GPU_PRIORITY` | unset (macOS normal `1`) | Opt-in Metal command queue priority (`0` = AGX high for headless benchmarks, `1` = normal, `2` = low) |

#### Diagnostics

| Variable | Default | Purpose |
| --- | --- | --- |
| `MALM_DEBUG` | unset (`0`) | Enable verbose engine & vision debug logs |
| `MALM_GPU_TIME` | unset (`0`) | Log per-command-buffer GPU execution timings |
| `MALM_SPEC_PROFILE` | unset (`0`) | Log per-round speculative draft/verify acceptance breakdown |
| `MALM_PREFIX_DEBUG` | unset (`0`) | Log RAM & NVMe prefix cache hits, misses, and evictions |

---

## Using `malm` with Coding Agents & Clients

Make sure `Malm.app` (or `./target/malm-release serve`) is running and healthy first:

```sh
curl -s http://127.0.0.1:7420/health
# {"status":"ready","engine":"malm","version":"0.4.0","gpu":"Apple M2 Max"}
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
          "contextWindow": 65536,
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

> **Tip:** `malm serve` defaults to `--ctx 65536` with unconditional `Q8_0_v2` KV, granular `4K↔64K` lazy KV growth/shrink, and auto-detected `DFlash2` (`20,345–20,589 MiB` active Metal RAM, `0 MiB` wired when idle), matching OpenCode's `limit.context: 65536` and `limit.output: 8192`. OpenCode auto-compacts at ~49.5K tokens (16K compaction buffer), giving plenty of room past its ~18K system+tools prompt before hitting Malm's 64K limit.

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

- `VERSION`, `package.blood`, `main.blood`, `server.blood`, `tokenizer.blood`, `gguf_loader.blood`, `weights.blood`, `engine.blood`, `metal.blood` — single-source-of-truth version (`just bump`), Blood engine host, GGUF loader & slab planner, BPE + streaming UTF-8 tokenizer, concurrent OpenAI HTTP/SSE server, telemetry, and XML tool-call parser
- `metal/` — **160** Metal 3.1 compute shaders across 9 domain modules:
  - `kernels.metal` — shader hub + core `B=1` / small-batch quantized GEMV/GEMM, GDN, QSA, MoE, and Certified LM Head kernels (90 kernels)
  - `gemm_prefill.metal` — Apple7/8 `sgmatrix` Splash `BM=32, BN=64` prefill GEMMs (5 kernels)
  - `gemm_decode.metal` — high-occupancy register-direct K-Split `B=2..8` dense decode & fused HC/shexp/router/LM kernels (10 kernels)
  - `gdn_prefill.metal` — chunkwise WY-32 BF16 GDN prefill, fused `Q6_K` HC collapse, & small-`M` `Q8_0` GEMM (4 kernels)
  - `moe_prefill.metal` — 3-stage parallel grouping + 4-bucket Dynamic Tile-Worklist `IQ4_XS` / `Q4_K` MoE prefill (11 kernels)
  - `qsa_attention.metal` — 128K GPU-resident Top-512 radix selector + `Q8_0_v2` GQA-8 FlashAttention-2 & MMA sparse prefill (6 kernels)
  - `spec_verify.metal` — tree-aware PLE/GDN/QSA verify, state compaction, & multi-row shared-KV MMA verify (`Q8_0_v2` KV, 12 kernels)
  - `dflash2_kernels.metal` — `DFlash2` parallel block drafter + Split-K MMA attention + tree candidate extractor (11 kernels)
  - `vision_kernels.metal` — Qwen3-VL ViT + 3D IMROPE `Q8_0_v2` KV store & indexer pooling (11 kernels)
  - Host C/ObjC engine & helpers: `qwen4_engine.{h,m}`, `dflash2_driver.h`, `hybrid_spec.h`, `prefix_disk_cache.h`, `sam_draft.h`, `qsa_splitk.h`, `vision.{h,m}`, `bridge.{h,m}`, `engram.{h,c}`
- `app/` — Native Swift macOS menubar monitor & multimodal chat app (`no.helgesverre.malm`)
- `packaging/` — Homebrew cask template (`packaging/malm.rb`)
- `docs/` — Architecture notes, research (`docs/research/`), ADRs (`docs/adr/`), and standardized benchmarks (`docs/benchmarks/`)
- `tools/` — `convert_dflash2.py` GGUF converter, `bundle.sh`, `release.sh`, and `bench-qsa.{m,sh}`
- `probes/` — Gitignored scratch directory for isolated GPU/CPU microbenchmarks and regression tests

---

## License

MIT — see [LICENSE](LICENSE).
