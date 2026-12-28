<p align="center">
  <img src="assets/banner.png" alt="malm — Apple M2 Max Qwen4-35B-A3B Metal 3 LLM inference engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/anomalyco/blood"><img src="assets/badge-blood.svg" alt="Blood 0.0.25" /></a>
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/Qwen-4--35B--A3B-615CED?style=flat-square&labelColor=18181B&logo=qwen&logoColor=white" alt="Qwen4-35B-A3B" /></a>
  <a href="metal/kernels.metal"><img src="https://img.shields.io/badge/Metal-3.1%20%C2%B7%2098%20kernels-3F3F46?style=flat-square&labelColor=18181B&logo=apple&logoColor=white" alt="Metal 3.1 · 98 kernels" /></a>
  <a href="docs/benchmarks/2026-12-28-malm-sprint-l-qsa-gpu-engram256-prefix.md"><img src="https://img.shields.io/badge/decode-120%20tok%2Fs-16A34A?style=flat-square&labelColor=18181B" alt="Decode 120 tok/s" /></a>
  <a href="docs/benchmarks/2026-12-28-malm-sprint-l-qsa-gpu-engram256-prefix.md"><img src="https://img.shields.io/badge/prefill-560%2B%20tok%2Fs-0D9488?style=flat-square&labelColor=18181B" alt="Prefill 560+ tok/s" /></a>
  <a href="#techniques"><img src="https://img.shields.io/badge/context-32K%20QSA-0284C7?style=flat-square&labelColor=18181B" alt="Context 32K QSA" /></a>
</p>

Hyper-optimized local LLM inference engine for **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS` 2-shard split GGUF), built specifically around the unified memory hierarchy, NVMe SSD, and Metal 3 GPU of an **Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s)**.

- **Engine & HTTP server:** [Blood](https://github.com/anomalyco/blood) host + thin ObjC/C Metal bridge + **98 hand-written Metal 3.1 compute shaders** (`metal/`)
- **Target architecture:** Qwen4-35B-A3B (40-layer 3:1 Gated DeltaNet + Qwen Sparse Attention with Lightning Indexer, 256-expert MoE / 8+1 active, 4-stream Hyper-Connections, 20.5B NVMe-paged Engram PLE table, embedded `blk.40` native MTP head)
- **Interfaces:** Local OpenAI-compatible HTTP/SSE API (`127.0.0.1:7420`), native Qwen4 XML tool calling, reasoning effort controls, and a native Swift macOS menubar & chat app (`Malm.app`)

---

## Performance Snapshot (`Apple M2 Max · 32 GB`)

| Workload | Measured | Notes |
| --- | ---: | --- |
| Warm engine weight load (`load=`) | **334 ms** | `RO MAP_SHARED` zero-copy mmap + 5× parallel `MTLResidencySet` |
| Cold NVMe weight load (`19.5 GiB`) | **3.95 s** | ~5.2 GB/s sustained NVMe saturation |
| `Malm.app` launch → `/health` ready | **1.75–3.4 s** | Full SwiftUI app + 248K tokenizer + 98 PSOs + Q4\_0 draft head |
| Short-context decode (`code`, `K=1..6` MTP) | **119.9 tok/s** | `87%` MTP draft acceptance, `100%` exact greedy verification |
| Long-context decode (`>2,051` QSA sparse) | **82.0 tok/s** | GPU-resident Top-512 radix selector + GQA-8 Split-K FA2 |
| Long-context cold prefill (`B=256`, exact Engram) | **561.6 tok/s** | `simdgroup_half8x8` `64×64` GEMMs + zero-atomic grouped MoE |
| Multi-turn / `<think>`-stripped follow-up TTFT | **183–279 ms** | `13,500–14,900 tok/s` eff. prefill via 6-slot LRU prefix cache |
| Brand-new 18K OpenCode session TTFT | **871 ms** | `46.5×` faster than 40.5 s cold start via `is_sys_anchor` |
| Metal allocation (`--ctx 32768`) | **20,703 MiB** | Reported by `/v1/stats` after loading the model |

See the [QSA and MTP comparison](docs/benchmarks/2026-12-28-malm-qsa-mtp.md) and [earlier benchmarks](docs/benchmarks/).

---

## Techniques

| Area | Technique | Implementation | Impact |
| --- | --- | --- | --- |
| **Memory & Startup** | Read-only `PROT_READ, MAP_SHARED` zero-copy `mmap` (`newBufferWithBytesNoCopy`) | `metal/bridge.m` | Eliminates 18.2 GiB `vm_map_wire` COW storm (`11.5 s → 0.33 s` warm, `3.95 s` cold) |
| **Memory & Startup** | 5× parallel per-slab `MTLResidencySet` via `dispatch_apply` | `metal/bridge.m` | Saturates M2 Max NVMe (~5.2 GB/s) and drops warm residency to ~230 ms |
| **Memory & Startup** | Parallel 98-PSO build + zero-free ZFOD `MTLBuffer` allocation | `metal/qwen4_engine.m` | Cuts PSO creation (`13.6 → 0.2 ms`) and skips redundant ~105 ms CPU `memset` |
| **Memory & Startup** | 512-slot GPU ring buffer for `b_idx_k_raw_cache` | `metal/kernels.metal`, `metal/qwen4_engine.m` | Frees **173.25 MiB** of permanent wired Metal GPU RAM (`176 → 2.75 MiB`) |
| **Quantized Compute** | Vectorized `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_XS` GEMV kernels | `metal/kernels.metal` | Multi-row-per-SIMDgroup coalesced `uint4`/`ushort` loads + fused RMSNorm/HC/SwiGLU |
| **Quantized Compute** | `BM=64, BN=64` `simdgroup_half8x8` (FP32 accum) prefill GEMMs (`sg64`) | `metal/kernels.metal` | `1.29×` faster `Q5_K`/`Q6_K`/`Q8_0`/`Q4_K` prefill with `2.1e-4` max rel diff |
| **Quantized Compute** | `BM=32, BN=8` exact FP32 `simdgroup_float8x8` verify GEMMs (`sg8`) | `metal/kernels.metal` | Runs `M=2..7` speculative verify & `blk.40` `eh_proj` in 1 tensor-core wave |
| **MoE Prefill** | Zero-atomic `B=256` grouped `sg8`/`sg16` `half8x8` MoE kernels | `metal/kernels.metal` | `1.40×–1.69×` faster MoE prefill by reading each active expert once per chunk |
| **Speculative Decode** | Native embedded `blk.40` MTP drafting (`K=1..6`, adaptive margin gate) | `metal/qwen4_engine.m` | Emits up to **7 exact tokens per trunk pass**; lossless Leviathan rejection sampling for `temp > 0` |
| **Speculative Decode** | `Q4_0` SoA shortlist draft LM head (`82,048` tokens, `94.5 MiB`) | `metal/kernels.metal` | ~5× faster `blk.40` draft logits (`~0.7 ms` startup GPU repack from `Q6_K`) |
| **Speculative Decode** | Ping-pong GDN state `S[2]` + batched post-verify `blk.40` KV catch-up | `metal/qwen4_engine.m` | 0 ms MTP commit, ~0.35 ms rollback, ~4.5× faster `acc=6/6` KV refresh |
| **Speculative Decode** | 8-gram Prompt Lookup Drafting (PLD, `pos >= 64`) | `metal/qwen4_engine.m` | `<10 µs` CPU draft (`122×` faster than GPU draft) on copied/quoted/code spans |
| **Long Context (QSA)** | 100% GPU-resident 4-pass 8-bit radix Top-512 selector (`<=32K`) | `metal/kernels.metal` | Kills 10–16 GPU→CPU drains per decode round & ~700 drains on 18K prefill |
| **Long Context (QSA)** | GQA 8:1 shared-KV FlashAttention-2 with unrolled 8-token tiles and adaptive Split-K | `metal/kernels.metal`, `metal/qsa_splitk.h` | Dense and sparse attention share a masked softmax loop. Split-K reuses Q/K projection buffers. |
| **Engram Paging** | Async 8-thread P-core QoS `F_NOCACHE` NVMe pager + 128 MiB 4-way LRU cache | `metal/engram.c` | Streams 2.52 GiB Shard 2 behind Layer 0 via `MTLSharedEvent`, LBA-sorted + batch-deduped |
| **Multi-Session Cache** | 6-slot LRU pageable CPU prefix cache + automatic `is_sys_anchor` snapshots | `metal/qwen4_engine.m` | Instant interleaved `pi`/`opencode` switching, `<think>`-strip preservation, compact `len & 3` indexer snapshots |
| **Streaming & API** | Stateful `StreamUtf8Decoder` + native Qwen4 XML tool-call parser | `tokenizer.blood`, `server.blood` | Zero split-emoji UTF-8 corruption; schema-typed OpenAI `delta.tool_calls` streaming |

---

## Features

- **OpenAI-compatible HTTP & SSE server** (`127.0.0.1:7420`) with `stream: true/false`, `usage`, `temperature`, `top_p`, `top_k`, `seed`, `max_tokens` / `max_completion_tokens`.
- **Native Qwen4 Tool Calling** — injects OpenAI `tools` definitions into `<tools>`, formats prior assistant `tool_calls` in Qwen4 XML, and streams `<tool_call>` blocks as standard OpenAI `delta.tool_calls` with `finish_reason: "tool_calls"`.
- **Thinking / Reasoning Controls** — maps `reasoning_effort` (`off`, `minimal`, `low`, `medium`, `high`, `max`) and separates `<think>...</think>` into `reasoning_content`.
- **Multi-Session Prefix Reuse** — seamlessly alternates between multiple local coding agents (`pi`, `opencode`, `Malm.app`) without re-prefilling 18K system prompts.
- **Native `Malm.app`** — SwiftUI macOS menubar monitor + chat app (`no.helgesverre.malm`) displaying live throughput, TTFT, MTP draft acceptance, Engram cache hit rate, Metal memory usage, and request history.

---

## Quickstart & Commands

### 1. Fetch Model & Build

```sh
just fetch-model          # download Qwen4-35B-A3B UD-IQ4_XS (2 shards) + MTP into models/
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
| `just wired-limit [mb]` | Raise macOS `iogpu.wired_limit_mb` cap (default `26624` MiB) |
| `just check` / `just lint` | Run `blood check` + `blood lint` |
| `just test` | Run the Blood test suite (`15` tests) |
| `just test-qsa` | Check MTP state, Metal attention, ring writes and top-512 ties without model files |
| `just bench-qsa <baseline.metallib>` | Compare 108 attention workloads against the shader library from `0492a78` |
| `tools/bench-qsa.sh <baseline-dir> target` | Compare two release builds on identical prompts and verify generated text |
| `just package` / `just release` | Sign (and optionally notarize) `Malm.app` with Developer ID |

### Engine CLI Subcommands (`./target/malm-release`)

```sh
./target/malm-release                                  # Metal device info + compute self-check
./target/malm-release serve --port 7420 --ctx 32768    # OpenAI HTTP/SSE server (add --stub for dry-run)
./target/malm-release generate <shard1> <shard2> <prompt> [max_tokens]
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
| `MALM_NO_PLD` | `0` | Set `1` to disable 8-gram Prompt Lookup Drafting |
| `MALM_NO_PREFIX_CACHE` | `0` | Set `1` to bypass multi-session prefix cache |
| `MALM_DRAFT_FULL_VOCAB` | `0` | Set `1` to use full 248K `Q6_K` LM head for drafting instead of `Q4_0` shortlist |
| `MALM_USE_MMAP` | `1` | Set `0` to fall back to `F_NOCACHE pread` into anonymous Metal slabs |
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
          "input": ["text"],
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
          "reasoning": true,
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
- `metal/` — 98 Metal 3.1 compute shaders (`kernels.metal`), ObjC/C engine & prefix cache (`qwen4_engine.m`), Metal residency bridge (`bridge.m`), and NVMe Engram pager (`engram.c`)
- `app/` — Native Swift macOS menubar monitor & chat app (`no.helgesverre.malm`)
- `docs/` — Architecture notes, research (`docs/research/`), ADRs (`docs/adr/`), and standardized benchmarks (`docs/benchmarks/`)
- `tools/` — App bundling, signing, and notarization scripts
- `probes/` — Gitignored scratch directory for isolated GPU/CPU microbenchmarks and regression tests
