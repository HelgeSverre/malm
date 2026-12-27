# Malm Architecture & Roadmap

## Target Hardware Baseline

- **Machine:** MacBook Pro (`Mac14,6`), Apple M2 Max
- **CPU:** 12-core (8 Performance, 4 Efficiency), ARMv8.5-A + NEON + AMX
- **GPU:** 38-core Apple GPU, Metal 3 (~13.6 TFLOPS FP32 / ~27.2 TFLOPS FP16, 32-wide SIMDgroups)
- **Memory:** 32 GB LPDDR5 unified memory @ 400 GB/s peak, 16 KB page size
- **Wired Metal Budget:** macOS defaults to ~24 GB; tuned to ~26 GB (`sudo sysctl iogpu.wired_limit_mb=26624`) during inference
- **NVMe SSD:** ~5–7 GB/s sequential, sub-100 µs 16 KB random reads

## Target Model: `Qwen/Qwen4-35B-A3B`

- **Total stored parameters:** ~56.8B
  - ~35B MoE backbone (40 layers, 256 routed experts with top-8 active + 1 shared expert → ~3.0–3.8B active/token)
  - 3:1 hybrid attention: 30 Gated DeltaNet linear-attention layers + 10 Qwen Sparse Attention (QSA) layers (1M native context)
  - ~20.5B per-layer n-gram embedding ("Engram") table (`per_layer_token_embd`, sparse row lookup around Layer 2)
  - ~2B Multi-Token Prediction (MTP) draft head

## 32 GB Memory Budget

| Component | Precision / Strategy | Resident RAM |
| :--- | :--- | ---: |
| 35B MoE Backbone | Mixed quant: FP16/Q8 norms, routers, DeltaNet & QSA projections, shared expert; 3.5–4.0 bpw routed experts | ~18.5–20.0 GB |
| 2B MTP Draft Head | Q4 | ~1.1 GB |
| 30× DeltaNet Recurrent State | FP16/FP32 fixed $O(1)$ state | ~0.1 GB |
| 10× QSA KV Cache (64K–128K ctx) | Q8/FP8 or Q4 KV | ~1.0–2.0 GB |
| Engram Hot Cache (Zipfian LRU) | In-RAM LRU via `pkg/gpu` `LruIndex` | ~0.5–1.0 GB |
| Engram Cold Table (20.5B) | 4-bit per-row scaled, 16 KB-aligned file on NVMe (`F_NOCACHE` + async `pread` overlapped with Layers 0–1) | ~0 GB (on SSD: ~11–12 GB) |
| **Total Engine Footprint** | | **~21.2–24.2 GB** |

Leaves ~7.8–10.8 GB for macOS + Swift menubar/chat UI without swap thrashing.

## System Topology

```
┌──────────────────────────────────────────────────────────┐
│  Malm.app (Swift / macOS Menubar + Chat)                 │
│  + OpenCode / pi.dev / curl / any OpenAI client          │
└───────────────────────────┬──────────────────────────────┘
                            │ HTTP + SSE (127.0.0.1:7420)
                            │ /v1/chat/completions, /v1/models, /v1/stats
┌───────────────────────────▼──────────────────────────────┐
│  malm daemon (Blood host)                                │
│  - pkg/gguf zero-copy model loader                       │
│  - Tokenizer + sampler + MTP speculation controller      │
│  - Engram Zipfian LRU + async F_NOCACHE NVMe prefetcher  │
│  - pkg/http OpenAI-compatible server + live telemetry    │
└───────────────────────────┬──────────────────────────────┘
                            │ Thin ObjC/C bridge (Ffi.macos)
┌───────────────────────────▼──────────────────────────────┐
│  metal/ (Raw Metal 3 Compute Shaders, MTLStorageShared)  │
│  - Fused dequant + top-8 MoE gather-GEMV + SwiGLU        │
│  - SRAM-resident Gated DeltaNet decode + chunked prefill │
│  - QSA sparse attention + quantized KV cache             │
│  - Batched MTP verification (2–4 draft tokens/pass)      │
└──────────────────────────────────────────────────────────┘
```

## Milestones

- **M0 — Repo & Baseline:** Blood package, ADRs, benchmark protocol, and `llama.cpp` baseline capture on this M2 Max.
- **M1 — Model Loader & Reference Correctness:** `pkg/gguf` parser for Qwen4-35B-A3B split GGUFs, tokenizer, and layer-by-layer numerical verification against reference logits.
- **M2 — Metal 3 Core Kernels:** Thin ObjC Metal bridge + fused dequant GEMV/GEMM, Gated DeltaNet kernel, QSA kernel, and fused Top-8 MoE dispatch.
- **M3 — NVMe Engram Pager:** 16 KB-aligned engram repacker, `F_NOCACHE` async `pread` overlapped with Layers 0–1, and Zipfian LRU cache.
- **M4 — MTP Speculative Decoding:** Native 2B MTP draft + batched 2–4 token verification.
- **M5 — HTTP API & Swift Menubar/Chat App:** `/v1/chat/completions`, `/v1/models`, `/v1/stats` SSE telemetry, native `Malm.app` menubar monitor + chat window (signed with Liseth Solutions Developer ID), plus optional OpenCode / `pi.dev` provider configs.
