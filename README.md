<p align="center">
  <img src="assets/banner.png" alt="malm — Apple M2 Max Qwen4-35B-A3B Metal 3 LLM inference engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/anomalyco/blood"><img src="assets/badge-blood.svg" alt="Blood 0.0.25" /></a>
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/Qwen-4--35B--A3B-615CED?style=flat-square&labelColor=18181B&logo=qwen&logoColor=white" alt="Qwen4-35B-A3B" /></a>
  <a href="metal/kernels.metal"><img src="https://img.shields.io/badge/Metal-3.1%20%C2%B7%20263%20kernels-3F3F46?style=flat-square&labelColor=18181B&logo=apple&logoColor=white" alt="Metal 3.1 · 263 kernels" /></a>
  <a href="docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md"><img src="https://img.shields.io/badge/decode-189%20mean%20%C2%B7%20326%20peak%20tok%2Fs-16A34A?style=flat-square&labelColor=18181B" alt="Decode 189 mean · 326 peak tok/s" /></a>
  <a href="docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md"><img src="https://img.shields.io/badge/prefill-1%2C275%20tok%2Fs-0D9488?style=flat-square&labelColor=18181B" alt="Prefill 1,275 tok/s" /></a>
  <a href="docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md"><img src="https://img.shields.io/badge/context-64K%20QSA-0284C7?style=flat-square&labelColor=18181B" alt="Context 64K QSA" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-52525B?style=flat-square&labelColor=18181B" alt="MIT License" /></a>
</p>

Hyper-optimized local LLM inference engine for **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS` 2-shard split GGUF), built specifically around the unified memory hierarchy, NVMe SSD, and Metal 3 GPU of an **Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s)**.

- **Engine & HTTP server:** [Blood](https://github.com/anomalyco/blood) host + thin ObjC/C Metal bridge + **263 hand-written Metal 3.1 compute shaders** (`metal/`)
- **Target architecture:** Qwen4-35B-A3B (40-layer 3:1 Gated DeltaNet + Qwen Sparse Attention with Lightning Indexer, 256-expert MoE / 8+1 active, 4-stream Hyper-Connections, 20.5B NVMe-paged Engram PLE table, embedded `blk.40` native MTP + branching-tree `DFlash2` parallel block drafter, native Qwen3-VL ViT + 3D Interleaved M-RoPE vision)
- **Interfaces:** Local OpenAI-compatible HTTP/SSE API (`127.0.0.1:7420`), native Qwen4 XML tool calling, multimodal image input (`mmproj-F16.gguf` + drag/drop/paste in chat), reasoning effort controls, and a native Swift macOS menubar & chat app (`Malm.app`)

---

## Benchmarks (`Apple M2 Max · 32 GB`)

<p align="center">
  <img src="assets/benchmarks.png" alt="Malm vs llama.cpp 1.2.0 matched benchmark leaderboard on Apple M2 Max 32 GB (Qwen4-35B-A3B UD-IQ4_XS)" width="100%" />
</p>

### Matched Head-to-Head Comparison (Same Mac, Same OS, Identical `UD-IQ4_XS` GGUF)

Tested sequentially on an **Apple M2 Max (38-core GPU, 32 GB, macOS 15.6)** at `--ctx 24576`, `temperature=0`, thinking off, strictly one Metal process at a time:

| Engine & Configuration | Gorilla-6 Mean Decode | `prose` | `code` | `json` | `edit` | `math` | `sql` | **4K Cold Prefill** | **18K Cold Prefill** | **4K Decode** | **18K Decode** | Metal Alloc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Malm v0.3.0 (`--dflash`, Hybrid `MALM_HYBRID_SPEC=1`)** | **187.8 tok/s** *(4.10×)* | **106.5** | 180.9 | **192.2** | **240.5** | 190.6 | 216.3 | **1,255** | **1,271** *(2.68×)* | 116.5* | **116.7*** | **20,957 MiB** |
| **Malm v0.3.0 (`--dflash`, pure `MALM_HYBRID_SPEC=0`)** | **188.7 tok/s** *(4.12×)* | 103.3 | **182.3** | 186.4 | 238.4 | **199.9** | **221.9** | **1,260** | 1,168–1,275† | **116.9** | 110.2 | **20,957 MiB** |
| **Malm v0.3.0 (`blk.40` MTP default)** | **163.8 tok/s** *(3.58×)* | **107.9** | 164.0 | 184.9 | 185.0 | 163.0 | 177.8 | 1,245 | **1,259** *(2.66×)* | 116.5 | **116.7** *(2.92×)* | **20,684 MiB** |
| Malm v0.1.0 (`--dflash` Tree `B≤8`) | 127.4 tok/s *(2.78×)* | 79.9 | 122.3 | 130.5 | 148.5 | 142.5 | 140.4 | 690 *(878 iso)* | 762 *(1.61×)* | 74.4 | 83.9 | 20,957 MiB |
| `llama-server 1.2.0` (`--spec-type draft-mtp`) | 63.7 tok/s *(1.39×)* | 53.5 | 62.5 | 62.1 | 70.2 | 68.5 | 65.8 | 476 | 458 | 47.7 | 29.0 | — |
| `llama-server 1.2.0` (Spec OFF, `-fa on`) | 45.8 tok/s *(1.00×)* | 53.8 | 44.7 | 44.6 | 43.6 | 44.1 | 43.6 | 462 *(1.00×)* | 474 *(1.00×)* | 42.9 | 40.0 | — |

*\*With `MALM_HYBRID_SPEC=1` (default), `--dflash` retains DFlash2 inside its 2K window (`187.8 tok/s` mean, `326.1 tok/s` peak) and auto-switches to warm adaptive `blk.40` MTP at `pos > 2048` (`69.0%` acc vs `52.0%`). †`1,275.1 tok/s` cold prefill verified at `--ctx 65536 --dflash` (`21,492 / 21,845 MiB`, 0 errors).*

### Published External M2 Max Context *(Different Machines / RAM / Quants / macOS)*

| Engine | Reported Hardware / Quant | Decode tok/s | Cold Prefill tok/s |
| --- | --- | ---: | ---: |
| **Malm v0.3.0 (`--dflash` / `blk.40` MTP)** | **M2 Max 38c · 32 GB · macOS 15.6 · `UD-IQ4_XS`** | **188.7 mean (326.1 peak) · 110–117 @ 18K** | **1,260 @ 4K · 1,271–1,275 @ 13K–18K** |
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
| Cold server restart 18K follow-up TTFT (NVMe cache) | **473–742 ms** | `24.2×–38.8×` faster than cold `18 s` prefill via `F_NOCACHE` XXH64 `.mpfx` snapshots |
| Long-context cold prefill (`4K / 13.4K / 18K / 52.1K`) | **1,260 / 1,275 / 1,271 / 983 tok/s** | 4-bucket MoE worklist + WY-32 GDN + fused HC + GQA-8 MMA sparse prefill (`B=1024`) |
| Brand-new 18K OpenCode session TTFT | **871 ms** | `46.5×` faster than cold start via `is_sys_anchor` |
| Vision ViT (`mmproj-F16.gguf`, `768²`) | **314 ms GPU / 336 ms wall** | `0 MiB` idle GPU RAM, `0%` UBC page-cache churn, `cos_sim = 0.999999` |
| Metal allocation (`--ctx 24576 / 65536 --dflash`) | **20,957 / 21,492 MiB** | **+0 MiB** delta in v0.3.0; auto `Q8_0_v2` KV keeps 64K cleanly under `21,845 MiB` |

**Sprint T (`v0.3.0`) Highlights:** High-occupancy register-direct K-Split `B=2..8` dense decode kernels push Gorilla-6 mean decode from `127.4 → 188.7 tok/s` (**4.12×** vs `llama.cpp`, peak **326.1 tok/s** on `edit`, beating 64 GB Splash-M1 and oMLX on a 32 GB M2 Max with **+0 MiB** extra RAM!); 4-bucket dynamic tile-worklist MoE prefill + 44× faster parallel grouping + chunkwise WY-32 GDN + fused `Q6_K` HC collapse push cold prefill to **`1,260–1,275 tok/s`** (`784 ms / 1024-tok chunk`, **+28.5%** over v0.2.0); and Split-K MMA `DFlash2` attention (`5.96×`) + adaptive long-context hybrid `DFlash2 ↔ blk.40` MTP routing lift 18K decode to **`110–117 tok/s`**. See the full [Sprint T (`v0.3.0`) Benchmarks](docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md), [Sprint S Long-Context Benchmarks](docs/benchmarks/2026-12-28-sprint-s-long-context.md), [v0.1.0 Matched Competitive Leaderboard](docs/benchmarks/2026-12-28-v0.1.0-leaderboard.md), [Apple M2 Max hardware/API/codegen research reports](docs/research/), and [earlier benchmarks](docs/benchmarks/).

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
| **Quantized Compute** | High-occupancy register-direct Strided K-Split Apple8 `sgmatrix` `B=2..8` dense decode kernels (10 kernels: `Q5_K`/`Q8_0`/`Q4_K`/`BF16`, fused `HC down`/`up`, `shexp`, `router`, `Q4_0` LM head) | `metal/sprint_t_dense_decode.metal`, `metal/qwen4_engine.m`, `metal/dflash2_driver.h` | Zero `smW`, 0 inner barriers; lifts 40L `B=8` dense verify `88.5 → 199.5 GB/s` (**2.25×**, `-10.6 ms/rd`), DF2 5L dense **2.65×**, Gorilla-6 decode `127 → 188.7 tok/s` (**326.1 peak**) with **0 B** extra RAM |
| **MoE Prefill** | 3-stage parallel order-preserving grouping + 4-bucket Dynamic Tile-Worklist MoE (`BN=64/32/16/8` `IQ4_XS` Gate+Up & `Q4_K` Down) | `metal/sprint_t_moe_prefill.metal`, `metal/qwen4_engine.m` | Replaces 1-TG serial grouping (`44×` faster, `-32 ms`) & Zipf stragglers (`-194 ms`/chunk, 56.1 KiB scratch) → **`1,260–1,275 tok/s`** cold prefill (`0 OOM` @ 64K) |
| **GDN & HC Prefill** | Chunkwise WY-32 BF16 GDN recurrence (`gdn_wy32_prep_hk` + `gdn_recurrence_chunk_wy_bf16`), fused `Q6_K` `hc_up_collapse_prefill_bm32`, & `gemm_q8_0_bm32_bn64_smallm` | `metal/sprint_t_gdn_hc.metal`, `metal/qwen4_engine.m` | Reuses dead `b_hc_g` (**0.00 MiB** extra RAM); `2.18×` GDN prefill, `1.36×` HC up+collapse (bit-exact, 0 DRAM bounce), `2.73×` `ssm_beta_alpha` (`-43 ms`/chunk) |
| **Speculative Decode** | Split-K MMA `DFlash2` attention (`df2_gqa_attn_b8_v2_sk`), adaptive long-context `DFlash2 ↔ blk.40` MTP hybrid scheduler (`hybrid_spec.h`), & opt-in 1-CB chained MTP | `metal/sprint_t_spec.metal`, `metal/hybrid_spec.h`, `metal/dflash2_driver.h`, `metal/qwen4_engine.m` | `5.96×` DF2 attn at 2K ring (`1.13 → 0.19 ms`, reuses `b_df_logits`), automatic `pos > 2048` MTP takeover with backoff re-probe (`110–117 tok/s` @ 18K) |
| **Quantized Compute** | Splash Apple7/8 `sgmatrix::mma_acc` `BM=32, BN=64` zero-repack prefill GEMMs (`Q5_K`/`Q8_0`/`Q6_K`/`BF16`/`F32`) + `BM=64, BN=32` `Q4_K` MoE Down | `metal/sprint_r_kernels.metal` | 6 TGs/core (`5,120 B` TG SRAM, 1 barrier/step), `1.28×` MoE Down, **0 MiB** repack RAM |
| **Quantized Compute** | Splash FP16-MMA `BM=32, BN=8` small-batch verify GEMMs (`Q4_K`/`Q5_K`/`Q8_0`) + native `B=8` fused HC/MoE | `metal/sprint_r_kernels.metal`, `metal/kernels.metal` | Cuts DFlash2 draft `4.8 → 4.1 ms` & `B=8` verify `35.8 → 33.0 ms` in 1 tensor-core tile |
| **LM Head** | 100% GPU-resident Certified Two-Stage Exact 248K LM Head | `metal/kernels.metal`, `metal/qwen4_engine.m` | Unified 248K mid-riser `Q4_0` SoA sketch + Cauchy–Schwarz pruning + indirect `Q6_K` (`1.62×–2.34×`, 0-mismatch exact greedy, reused by `blk.40` & `DFlash2`) |
| **MoE Prefill** | Zero-atomic `B=512` grouped MoE (`half2[256]` pair-table `IQ4_XS` + `BM64×BN32` `Q4_K`) | `metal/kernels.metal`, `metal/sprint_r_kernels.metal` | `1.47×–1.68×` faster MoE prefill; sustains **`749–878 tok/s`** cold prefill across 4K–18K |
| **GDN Mixer** | BF16 GDN recurrent state + lazy deferred tape folding + TG-SRAM tree snapshots (`3×8 KiB`) | `metal/kernels.metal`, `metal/sprint_r_kernels.metal` | Cuts `b_gdn_S` `60 → 30 MiB` (`−110 MiB` total w/ scratch aliasing), `0 DRAM` branching-tree rollback, `0.00 ms` post on full accept |
| **Speculative Decode** | Native Metal 3.1 `Qwen4-35B-A3B-DFlash2` Zero-Extra-RAM `B≤8` Branching Tree Drafter (`Q4_K/Q8_0`, 201.7 MiB) | `metal/dflash2_kernels.metal`, `metal/dflash2_driver.h`, `metal/sprint_r_kernels.metal` | 1-CB 7-token draft, 0 MiB extra LM head RAM, cost-optimal DFS tree (`N≤8`), **`127.4 tok/s`** Gorilla-6 mean (`150.3` code, **`213.3`** peak bursts; `--dflash`) |
| **Silicon & Driver** | Full `MTLResidencySet` + `AGXG14X` `setGPUPriority:0` + `__unsafe_unretained` ARC elimination + ARM64 asm sampler | `metal/bridge.m`, `metal/qwen4_engine.m` | `0` ARC retains in `encode_gemv`, `−3%` decode & `3×` faster cold TTFT under desktop load, `8.1×–29.7×` faster ARM64 CPU sampling |
| **Speculative Decode** | Native embedded `blk.40` MTP drafting (`K=1..6`, adaptive margin gate) | `metal/qwen4_engine.m` | Emits up to **7 exact tokens per trunk pass**; lossless Leviathan rejection sampling for `temp > 0` |
| **Speculative Decode** | Zero-dependency 14-state Qwen4 `<tool_call>` XML structural jump-forward drafter | `metal/qwen4_engine.m`, `server.blood` | `49 ns` `K=6` schema-aware tool jumps (`+10–14%` tool-call decode, `100%` lossless greedy & sampled) |
| **Speculative Decode** | $O(1)$ Dynamic Suffix Automaton (`SAM-Decoding`) + Bigram Token Recycling | `metal/sam_draft.h`, `metal/qwen4_engine.m` | `11.6 ns` exact suffix lookup at 32K (`892×` faster than linear PLD) + zero-cost idle verify wave fill |
| **Speculative Decode** | Opt-in Native Metal 3.1 `Qwen4-35B-A3B-DSpine2-b8` parallel drafter (`Q4_K`, 320 MiB) | `metal/dspine2_kernels.metal`, `metal/dspine2_driver.h` | Single-CB 7-token draft (`9.4–10.5 ms`), `0.9943` BF16 parity (`7/7` exact), `+17–34%` higher `tok/rnd` (`--dspine` / `MALM_DSPINE2=1`) |
| **Long Context (QSA)** | 128K GPU-resident adaptive-radix Top-512 (`qsa_indexer_topk512_v2`) + `Q8_0_v2` FP16-ALU KV + native `Q8_0` tree verify | `metal/sprint_s_topk64k.metal`, `metal/sprint_r_kernels.metal` | Eliminates 32K GPU→CPU cliff up to 128K (0 B extra scratch, bit-exact ties), saves `248–660 MiB` RAM, **`1,002 tok/s`** @ 43.6K & **`983 tok/s` pf / `109.5 tok/s` dec** @ 52.1K |
| **Long Context (QSA)** | Drop-in 100% exact GQA-8 MMA sparse prefill (`qsa_attn_sparse_gqa8_mma[_q8]`) + `MALM_MAX_BATCH=1024` | `metal/sprint_s_prefill.metal`, `metal/engram.c`, `metal/qwen4_engine.m` | `2.58×–2.74×` faster sparse prefill attn (0 B scratch, 100% lossless); pushes 18K cold prefill `762 → 981–1,005 tok/s` (`+29–32%`) and 4K to `989 tok/s` |
| **Long Context (QSA)** | 2-way D-split MMA Shared-KV speculative verify (`B=4..8` in 1 KV pass) + GQA-8 Split-K tree sparse attention | `metal/sprint_s_verify.metal`, `metal/qwen4_engine.m` | Exact per-row union (lossless default, 0 B extra RAM) cuts sparse verify KV DRAM reads `4×–8×`, `+5.4%` 18K `--dflash` decode (`85.9–86.9 tok/s`) |
| **Engram Paging** | Async 12-thread P-core QoS `F_NOCACHE` 64 KiB-coalesced NVMe pager (`B=1024`) + double-buffered chunk overlap + NEON `vqtbl1q_s8` | `metal/engram.c`, `metal/qwen4_engine.m` | `0 ms` Engram stall on prefill chunk 1+; `3.27×` NEON dequant; `85.4%` hot n-gram survival across 18K scans |
| **Multi-Session Cache** | 6-slot LRU pageable CPU prefix cache + crash-safe NVMe persistent prefix cache (`F_NOCACHE`, XXH64, atomic rename, `is_sys_anchor`) | `metal/qwen4_engine.m`, `metal/prefix_disk_cache.h` | `6.6×–8.0×` faster turn saves; **`473–742 ms`** cold server restart TTFT on 18K prompts (`24.2×–38.8×` faster, bit-exact output) |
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

### Install via Homebrew (macOS arm64, macOS 15+)

```sh
brew install --cask helgesverre/tap/malm
```

Installs signed & notarized `Malm.app` to `/Applications` and links the `malm` CLI engine binary onto your `PATH`.

### Build from Source & Fetch Model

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
| `just test` | Run the Blood test suite (`20` tests) |
| `just test-qsa` | Run white-box Metal tests (MTP, QSA FP16/Q8\_0, ReplaySSM GDN, Certified LM, DSpine2 kernels/taps, Vision IMROPE, `MTLBinaryArchive`) without model files |
| `just bench-qsa <baseline.metallib>` | Compare 108 attention workloads against the shader library from `0492a78` |
| `tools/bench-qsa.sh <baseline-dir> target` | Compare two release builds on identical prompts and verify generated text |
| `just package` / `just release` | Sign (and optionally notarize) `Malm.app` with Developer ID |

### Engine CLI Subcommands (`./target/malm-release`)

```sh
./target/malm-release                                  # Metal device info + compute self-check
./target/malm-release serve --port 7420 --ctx 65536    # OpenAI HTTP/SSE server (also --shard1/--shard2/--model-dir/--mmproj/--no-vision/--dflash/--dspine/--stub)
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
| `MALM_DISK_CACHE_MB` / `MALM_DISK_CACHE_DIR` | `4096` / `~/Library/Caches/malm/prefix_cache` | NVMe persistent prefix cache budget in MiB (`0` disables) and directory override |
| `MALM_PREFILL_CHUNK` | `1024` | Override prefill chunk size (`1..1024`; auto-capped to `512` when `MALM_ANE_PREFILL=1`) |
| `MALM_VERIFY_SHARED` | `1` (`union`) | Multi-row shared-KV speculative verify mode: `1`/`union` (lossless exact union, default), `0`/`off`, `2`/`anchor` |
| `MALM_MTP_K` | `6` | Cap speculative draft horizon (`0` disables MTP drafting) |
| `MALM_MTP_MARGIN` | `2.0` | Logit margin gate for adaptive `K=1..6` (`0.0` = fixed `K`) |
| `MALM_HYBRID_SPEC` | `1` | Adaptive long-context `DFlash2 ↔ blk.40` MTP routing at `pos > 2048` when both drafters are loaded (`0` disables) |
| `MALM_MTP_CHAIN` / `MALM_MTP_CHAIN_K` | `0` / `0` | Set `MALM_MTP_CHAIN=1` for opt-in fixed-`K` 1-CB chained `blk.40` MTP (`0` = adaptive multi-CB default) |
| `MALM_NO_MOE_WL` | `0` | Set `1` to fall back from Sprint T 4-bucket tile-worklist MoE prefill to legacy grouped MoE |
| `MALM_DFLASH` / `MALM_DFLASH_PATH` / `MALM_DF2_TREE` | `0` / `1` | Set `MALM_DFLASH=1` (or `--dflash`) to attach the 202 MiB `DFlash2` drafter (`MALM_DF2_TREE=0` forces chain-only verify) |
| `MALM_ANE_PREFILL` | `0` | Experimental opt-in Apple Neural Engine FP16 dynamic-weight prefill offload (`metal/ane_offload.h`) |
| `MALM_GPU_PRIORITY` | `0` | AGX Metal command queue priority (`0` = high priority vs desktop contention; `-1` disables) |
| `MALM_GDN_FP32` | `0` | Set `1` to force legacy 60 MiB FP32 GDN recurrent state instead of 30 MiB BF16 lazy-fold |
| `MALM_DSPINE2` / `MALM_DSPINE2_PATH` | `0` | Set `1` (or pass `--dspine [path]`) to attach the 320 MiB `DSpine2-b8` parallel `K=7` drafter |
| `MALM_DSPINE_MIN_CONF` / `MALM_DSPINE_MAX_K` | `0.0` / `7` | Confidence gate (e.g. `0.45`) and horizon cap for `DSpine2-b8` verify pruning |
| `MALM_NO_PLD` | `0` | Set `1` to disable $O(1)$ SAM-Decoding suffix lookup drafting |
| `MALM_TOKEN_RECYCLE` | `1` | Set `0` to disable Bigram Token Recycling idle verify lane fill |
| `MALM_NO_TOOL_JUMP` | `0` | Set `1` to disable Qwen4 `<tool_call>` XML structural jump-forward drafting |
| `MALM_NO_CERTIFIED_LM` | `0` | Set `1` to disable Certified Two-Stage Exact 248K LM Head |
| `MALM_KV_Q8` / `MALM_KV_FP16` | auto (`>=24K`) / `0` | `Q8_0_v2` QSA KV auto-enables for `--ctx >= 24576` (`-248..-660 MiB` GPU RAM); set `MALM_KV_FP16=1` or `MALM_KV_Q8=0` to force FP16, or `MALM_KV_Q8=1` to force `Q8_0_v2` |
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
# {"status":"ready","engine":"malm","version":"0.3.0","gpu":"Apple M2 Max"}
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

> **Tip:** `malm serve` defaults to `--ctx 65536` with auto `Q8_0_v2` KV (`21,219 MiB` Metal allocation), matching OpenCode's `limit.context: 65536` and `limit.output: 8192`. OpenCode auto-compacts at ~49.5K tokens (16K compaction buffer), giving plenty of room past its ~18K system+tools prompt before hitting Malm's 64K limit.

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
- `metal/` — 263 Metal 3.1 compute shaders (`kernels.metal` + `sprint_r_kernels.metal` + `sprint_s_{topk64k,verify,prefill}.metal` + `sprint_t_{dense_decode,moe_prefill,gdn_hc,spec}.metal` + `dflash2_kernels.metal` + `dspine2_kernels.metal` + `vision_kernels.metal`), ObjC/C engine & prefix cache (`qwen4_engine.m`, `hybrid_spec.h`, `prefix_disk_cache.h`, `dflash2_driver.h`, `dspine2_driver.h`, `ane_offload.h`, `sam_draft.h`, `qsa_splitk.h`, `vision.m`), Metal residency bridge (`bridge.m`), and NVMe Engram pager (`engram.c`)
- `app/` — Native Swift macOS menubar monitor & multimodal chat app (`no.helgesverre.malm`)
- `packaging/` — Homebrew cask template (`packaging/malm.rb`)
- `docs/` — Architecture notes, research (`docs/research/`), ADRs (`docs/adr/`), and standardized benchmarks (`docs/benchmarks/`)
- `tools/` — App bundling, signing, notarization, benchmark runners, and `convert_dflash2.py` / `convert_dspine2.py` GGUF converters
- `probes/` — Gitignored scratch directory for isolated GPU/CPU microbenchmarks and regression tests

---

## License

MIT — see [LICENSE](LICENSE).
