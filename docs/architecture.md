# Malm Architecture (`v0.5.2`)

## Target Hardware Baseline

- **Machine:** MacBook Pro (`Mac14,6`), Apple M2 Max
- **CPU:** 12-core (8 Performance, 4 Efficiency), ARMv8.5-A + NEON
- **GPU:** 38-core Apple8 GPU, Metal 3.1 (~13.6 TFLOPS shared FP32 / FP16 MMA ceiling on Apple8, 32-wide SIMDgroups, `simdgroup_matrix`)
- **Memory:** 32 GB LPDDR5 unified memory @ 400 GB/s peak, 16 KB page size
- **Wired Metal Budget:** macOS defaults to `21,845 MiB` (`21.33 GiB`, `iogpu.wired_limit_mb=0`), shared across ALL GPU processes including `WindowServer` (`~700–900 MiB`); Malm runs cleanly inside the stock default cap with `0` WindowServer OOMs (optional override via `just wired-limit`)
- **NVMe SSD:** ~5–7 GB/s sequential, sub-100 µs random reads

## Target Model: `Qwen/Qwen4-35B-A3B` (`qwen4exp`)

- **Total stored parameters:** ~56.8B (`UD-IQ4_XS` 2-shard split GGUF)
  - **40-layer MoE backbone** (`blk.0`–`blk.39`, 256 routed experts with top-8 active + 1 shared expert, 4-stream Hyper-Connections, ~3.0–3.8B active/token)
  - **3:1 hybrid attention:** 30 Gated DeltaNet (GDN) linear-attention layers + 10 Qwen Sparse Attention (QSA) layers with 4-head Lightning Indexer (1M native context; `65,536` default logical cap)
  - **20.5B Engram PLE table (`per_layer_token_embd`):** injected at **Layer 1** (`ple.layers = [1]`), 16 n-gram lookup heads/token, paged asynchronously from NVMe overlapped with Layer 0
  - **Embedded `blk.40` MTP head** (native multi-token prediction) + **auto-detected `DFlash2`** (`dflash2-q4_k.gguf`, 5-layer parallel branching-tree drafter, `B≤8`) with automatic hybrid long-context handoff at `pos > 2048`
  - **Auto-detected Vision (`mmproj-F16.gguf`):** native Metal 3.1 Qwen3-VL ViT + 3D Interleaved M-RoPE (`0 MiB` idle GPU RAM)

## 32 GB Memory Budget & Dynamic Residency (Measured `v0.5.0`, Stock macOS)

| Component | Precision / Strategy | Active Footprint | Idle (`resident: false`) |
| :--- | :--- | ---: | ---: |
| 35B MoE Backbone + `blk.40` MTP (`Shard 1`) | Zero-copy `RO MAP_SHARED` `mmap` + 5× parallel `MTLResidencySet` | ~19,556 MiB | **Unpinned (`0` wired)** |
| Prefill & Spec Verify Scratch (`B=1024`) | Single `113.0 MiB` `MTLHeapTypePlacement` aliasing 8 strictly disjoint phases (`-363 MiB`) + direct MoE/CertLM dispatches (zero AGX indirect-compute pools) | 113 MiB | **`MTLPurgeableStateEmpty`** |
| Certified 248K `Q4_0` LM Head Sketch | Shared by main, `blk.40` MTP, and `DFlash2`; shed `>24K` on `<=24 GiB` working-set Macs (`-274 MiB`, exact `Q6_K` fallback, ~12 ms GPU repack on return) | 274 MiB (`0` at `>24K`) | **`MTLPurgeableStateVolatile`** |
| 30× GDN Recurrent State + Fixed State | Unconditional BF16 GDN (`30 MiB`), 512-slot `b_idx_k_raw_cache` ring (`11 MiB`), `b_spec_qkvz` aliased into scratch heap, and zero-copy `mode=2` verify (`-3.10 MiB`, no `b_ple_hist_ckpt`/`b_gdn_cstate_ckpt`) | ~67 MiB | **Unpinned** |
| 10× QSA + MTP KV Cache (`4K ↔ 64K`) | Unconditional `Q8_0_v2` FP16-ALU KV, granular lazy ladder `4K→8K→16K→24K→32K→40K→48K→56K→64K`, auto-shrinks back to `4K` on short prompts or idle unpin | 49.5 MiB (`4K`) → 792 MiB (`64K`) | **Shrunk to `4K` + unpinned** |
| `DFlash2` Branching-Tree Drafter | Auto-detected `dflash2-q4_k.gguf` (`Q4_K`/`Q8_0`), `b_df_tap` starts at `256` rows (`10 MiB`), shed `>8K` (`-224 MiB`, hybrid spec uses MTP `>2048` anyway) | ~224 MiB (`0` at `>8K`) | **Unpinned** |
| **Total Active Metal Allocation (`4K / 24K / 40K / 64K`)** | **Fits cleanly under `21,845 MiB` cap with WindowServer headroom** | **20,342 / 20,365 / 20,289 / 20,586 MiB** | **`~508–892 MiB` system baseline (`~20.6 GiB` freed)** |
| Engram Hot Cache (CPU RAM) | 8-thread `QOS_CLASS_USER_INITIATED` `F_NOCACHE` NVMe pager + NEON `vqtbl1q_s8` | Pageable CPU RAM | Idle threads sleeping |
| Multi-Session Prefix Cache | 6-slot LRU pageable CPU RAM (`MALM_CACHE_MAX_MB=1024`) + crash-safe NVMe `.mpfx` v2 (`MALM_DISK_CACHE_MB=4096`, `F_NOCACHE`, XXH64) | Up to 1 GiB RAM + 4 GiB SSD | Retained for instant follow-ups |
| Vision ViT (`mmproj-F16.gguf`) | Dedicated lightweight queue, on-demand `F_NOCACHE` parallel `pread` + transient Metal buffers | Transient (~314 ms) | **0 MiB idle** |

### Zero-GPU Unpinned Startup & `3 s` Idle Unpin

- **Startup:** `malm_metal_init` creates no command queue (`queue=nil`), `malm_qwen4_create` defers the `~12 ms` `Q4_0` LM head repack to first wake, and the engine boots `resident: false` (`1.1–1.3 s` boot, `0` GPU CBs, `0` startup jetsam kills).
- **Idle unpin (`MALM_IDLE_UNPIN_SEC=3`):** Strictly serialized on the GPU worker lane, idle unpin saves any live `>4K` session to the prefix cache, shrinks KV back to `4K`, marks dead scratch `MTLPurgeableStateEmpty` and the CertLM sketch `MTLPurgeableStateVolatile` (preventing SSD swap thrashing), calls `endResidency` on all `MTLResidencySet`s, and drops the `MTLCommandQueue` (releasing AGX's hidden compute spill pool — freeing `~20.6 GiB` back to macOS).
- **Warm wake (`232–280 ms`):** Re-pins `engine_rset` + weight slabs in parallel on GCD, transitions purgeable buffers back to `MTLPurgeableStateNonVolatile` (12 ms GPU repack only if CertLM was evicted), and recreates the command queue.

## System Topology

```
┌──────────────────────────────────────────────────────────────────────┐
│  Malm.app (SwiftUI · macOS Menubar, Monitor, & Multimodal Chat)      │
│  + Concurrent OpenAI clients: pi, OpenCode, curl, Python SDK         │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │ HTTP + SSE (127.0.0.1:7420)
                                  │ /health, /v1/models, /v1/stats (<1 ms)
                                  │ /v1/chat/completions, /v1/cache/clear
┌─────────────────────────────────▼────────────────────────────────────┐
│  malm daemon (Blood host: main.blood, server.blood, tokenizer.blood) │
│  - Concurrent HTTP server: 32 HTTP workers + 1 serialized GPU worker │
│    (HTTP/1.1 Keep-Alive, chunked requests, single-pass JSON,         │
│     parallel prompt tokenization + PromptTokenCache, coalesced SSE,  │
│     FIFO queue, disconnect cancel, serialized 3 s idle unpin)        │
│  - Single-source-of-truth VERSION + MALM_VERSION (verified by tests) │
│  - GGUF v3 parser & slab planner (gguf_loader.blood, weights.blood)  │
│  - 248K BPE + StreamUtf8Decoder + Qwen4 chat/XML tool-call parser    │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │ Ffi.macos (engine.blood, metal.blood)
┌─────────────────────────────────▼────────────────────────────────────┐
│  Native C/ObjC Engine & Metal 3.1 Shaders (metal/)                   │
│  - qwen4_engine.{h,m}, bridge.{h,m}, dflash2_driver.h, mtp_tree.h,   │
│    hybrid_spec.h                                                     │
│  - engram.{h,c} (8-thread USER_INITIATED F_NOCACHE pager + NEON)     │
│  - prefix_disk_cache.h (.mpfx v2), sam_draft.h, qsa_splitk.h         │
│  - vision.{h,m} (on-demand Qwen3-VL ViT + 3D IMROPE)                 │
│  - 165 Metal 3.1 compute shaders across 9 domain .metal files        │
│    (MTLBinaryArchive PSO cache in ~/Library/Caches/malm/)            │
└──────────────────────────────────────────────────────────────────────┘
```

## Metal 3.1 Shader Modules (`165` Kernels Across `9` Files)

- `metal/kernels.metal` (90) — shader hub (`#include`ing the 8 domain files) + core `B=1` / small-batch quantized GEMV/GEMM, GDN, QSA, MoE, cooperative 64-TG router, and Certified 248K LM Head
- `metal/gemm_prefill.metal` (5) — Apple7/8 `sgmatrix` Splash `BM=32, BN=64` zero-repack prefill GEMMs (coalesced `float4` epilogue, magic-bias `Q5_K`/`Q6_K`, `packed_char4` `Q8_0`, `M<512` `swap_xy`)
- `metal/gemm_decode.metal` (15) — register-direct K-Split `B=2..8` dense decode with magic-bias unpack, fused HC/shexp/router/LM kernels, & 5 expert-deduplicated `B=4..8` MoE kernels (`moe_dedup_b8`, `*_b8_c12`, `*_b8_sgmat`)
- `metal/gdn_prefill.metal` (4) — chunkwise WY-32 BF16 GDN prefill, fused `Q6_K` HC collapse, & small-`M` `Q8_0` GEMM
- `metal/moe_prefill.metal` (11) — 3-stage parallel grouping + 4-bucket Dynamic Tile-Worklist `IQ4_XS` / `Q4_K` MoE prefill (direct upper-bound dispatch, zero indirect buffers)
- `metal/qsa_attention.metal` (6) — 128K GPU-resident adaptive-radix Top-512 + `Q8_0_v2` GQA-8 FlashAttention-2 & MMA sparse prefill
- `metal/spec_verify.metal` (12) — tree-aware PLE/GDN/QSA verify, TG-SRAM rollback, state compaction, & multi-row shared-KV MMA verify
- `metal/dflash2_kernels.metal` (11) — `DFlash2` parallel block drafter, Split-K MMA attention, & tree candidate extractor
- `metal/vision_kernels.metal` (11) — Qwen3-VL ViT (`64×64` FP16 MMA + `simdgroup_half8x8` FA2) + 3D IMROPE `Q8_0_v2` KV store & indexer pooling

## Concurrent Request, Scheduling & Telemetry Architecture

- **32 HTTP workers** accept connections with reusable `req_buf`/`resp_buf` buffers and syscall-deduped `configure_client`, parse headers in a single zero-allocation `[u8]` byte pass, decode `Content-Length` (zero-copy `[u8]` slice up to `512 KiB` per `recv`) or `Transfer-Encoding: chunked` bodies, parse JSON in a single `std.json.Cursor` pass directly on `[u8]`, and serve `GET /health`, `GET /v1/models`, and `GET /v1/stats` over persistent HTTP/1.1 `Keep-Alive` sockets (`0.051–0.059 ms` p50 even with 96 `recent_requests` via idle-rev caching and pre-encoded `recent_requests` splicing, capped at `16` concurrent idle Keep-Alive sockets so at least 16 workers stay free). For `POST /v1/chat/completions`, the HTTP worker also runs prompt BPE tokenization (`u64`-packed in-place `u32` merges + byte-direct pure-ASCII pre-tokenizer, backed by a lock-free `PromptScaffold` and single-lock batched `PromptTokenCache`), compiles `<tool_call>` jump hints, and validates `max_ctx` in parallel before enqueueing onto the GPU lane (`2.7–4.2 ms` total host overhead on 6.4K 16-tool turns).
- **1 serialized Metal GPU worker** consumes a FIFO `GpuJob` channel for `POST /v1/chat/completions`, `POST /v1/cache/clear`, and idle residency transitions (`malm_qwen4_set_resident`), coalescing each speculative step's pre-formatted SSE delta frames into a single `send()` syscall with `25 ms`-throttled live telemetry updates — guaranteeing strict single-owner GPU command-buffer discipline while allowing multiple coding harnesses (`pi`, `opencode`, `Malm.app`) to share the engine safely. Startup reads `shard1`'s GGUF header once (`64 KiB` adaptive prefix for small GGUFs) and builds the 248K tokenizer in parallel with Metal slab/PSO/DFlash2/Vision init (`~100–120 ms` warm boot, `-14.5 MiB` RSS).
- **120 Hz desktop-friendly GPU & CPU scheduling:** stock macOS Metal queue priority default (opt-in `MALM_GPU_PRIORITY=0..2`), pipelined per-4-layer prefill CBs (`MALM_PREFILL_CB_LAYERS=4`, giving WindowServer ~75 ms preemption windows during 64K cold prefill), and 8-thread `QOS_CLASS_USER_INITIATED` Engram + inference threads (0 `USER_INTERACTIVE` contention).
- **Disconnect cancellation:** the GPU lane receives the active socket fd (`qwen4_engine_set_cancel_fd_raw`) and polls peer closure during prefill and decode, aborting immediately on client disconnect and recording `finish_reason: "cancelled"`.
- **Single-source-of-truth versioning & 22 runtime env vars:** root `VERSION` drives `tools/bundle.sh` (`CFBundleShortVersionString` / `CFBundleVersion`), Swift (`Bundle.main.infoDictionary`), and CI/Release guards, kept in lockstep with `package.blood` and `server.blood` (`MALM_VERSION`) via `just bump X.Y.Z` and Blood unit tests.

## Release History

- **`v0.1.0`:** End-to-end Metal 3.1 Qwen4-35B-A3B engine, Engram NVMe pager, QSA + MTP/DFlash2 branching-tree speculation, Qwen3-VL Vision, OpenAI HTTP/SSE API, signed & notarized `Malm.app`, CI/Release + Homebrew cask.
- **`v0.2.0` (Sprint S):** 128K GPU-resident Top-512 radix selector, exact GQA-8 MMA sparse prefill (`B=1024`), multi-row Shared-KV verify, unconditional `Q8_0_v2` KV / BF16 GDN, and crash-safe `.mpfx` v2 NVMe persistent prefix cache.
- **`v0.3.0` (Sprint T):** Register-direct K-split `B=2..8` dense decode (`188–195` mean / `326.1` peak tok/s), 4-bucket Dynamic Tile-Worklist MoE prefill (`1,260–1,275 tok/s`), WY-32 GDN prefill, `DFlash2` Split-K attention, hybrid long-context `DFlash2 ↔ blk.40` MTP routing, and 64K default context.
- **`v0.4.0`:** Engine consolidation (`-12,929` LOC, exact `160` live Metal kernels across 9 domain files, auto-DFlash2 by default, one-command `just fetch-model`), macOS desktop-responsiveness overhaul (zero-GPU unpinned startup, `3 s` idle unpin releasing `~20.6 GiB` with `232–280 ms` warm wake, `113 MiB` `MTLHeapTypePlacement` scratch aliasing, `4K↔64K` granular lazy KV + proportional shedding + auto-shrink, per-4-layer yielding prefill CBs, stock GPU priority, `USER_INITIATED` Engram, `0` WindowServer OOMs on stock 32 GB macOS), concurrent multi-client HTTP server (12 HTTP workers + 1 GPU worker, `<1 ms` `/v1/stats`, disconnect cancellation, `POST /v1/cache/clear`), jitter-free sticky-bottom `Malm.app` Chat (`8,192` reply cap, `⌘N`/`⌘.`), full Monitor/MenuBar/Chat telemetry (`resident` unpinned status, `Engram hits`, Prefix RAM/NVMe bars + Clear popover, `×/step`), animated icon-only menubar busy dots, and single-source-of-truth `VERSION` + `just bump`.
- **`v0.5.0` (Sprint U):** Expert-deduplicated `B=4..8` register-direct `sgmatrix` MoE (`165 == 165` live kernels), adaptive wavefront branching `blk.40` MTP tree (`metal/mtp_tree.h`, `MALM_MTP_TREE=1` default, lossless greedy & stochastic rejection, `+5.5%` at 36K, `133–138 tok/s` at 18K), bit-exact FP32-acc Apple8 Splash prefill (`+7.18%` dense Splash; empirically rejected `half`-acc at `13.33` vs `13.30 TFLOPS`), zero-copy `mode=2` async post-verify (`-3.10 MiB` net wired RAM, `<0.03 ms` GPU DVFS gap), resident-only HTTP DVFS warm-up kick, FP16 magic-bias decode kernels (`1.06×–1.39×`), `0` runtime `pow()`, and `threadGroupSizeIsMultipleOfThreadExecutionWidth = YES` → **`203.5–204.3 tok/s`** Gorilla-6 mean (`20,342 MiB` active, `0` WindowServer OOMs).
- **`v0.5.1`:** Host/HTTP/tokenizer overhaul — 32 HTTP workers with bounded HTTP/1.1 `Keep-Alive` (16-conn cap) and `Transfer-Encoding: chunked`, zero-alloc `[u8]` HTTP header & single-pass JSON parsing (`2.81×` faster 5 MB vision POSTs), idle/spliced `/v1/stats` caching (`0.051–0.059 ms` p50 across 0–96 requests; `0.324 ms` p95 active), lock-free `PromptScaffold` + single-lock batched `PromptTokenCache` (`2.7–4.2 ms` 6.4K 16-tool host delta), `u64`-packed in-place `u32` BPE (`15.5M tok/s`, `-14.5 MiB` RSS) + pure-ASCII byte pre-tokenizer, coalesced pre-formatted per-step SSE (`47→30` TCP reads/180t), and parallel tokenizer/Metal boot (`100–120 ms` warm boot).
- **`v0.5.2`:** Migrated toolchain, `gguf` dependency, and CI/Release workflows to Blood `0.0.26` (`1.13×–1.16×` faster tokenizer load/encode) and adopted `std.bytes.Bytes.with_vec` in-place buffer reservation in `server.blood` (`0.354 ms` 155 KB / `1.766 ms` 5 MB POSTs).
