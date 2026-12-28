# Malm Sprint L Benchmark — Engram-256 Fix, Prefix Cache Protection, GPU QSA Top-512 & GQA-8 FlashAttention-2

- **Date:** 2026-12-28
- **Hardware:** MacBook Pro (`Mac14,6`), Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6
- **Model:** `Qwen/Qwen4-35B-A3B` (`UD-IQ4_XS` 2-shard split GGUF, 40 trunk layers + embedded `blk.40` native MTP + 2.52 GiB NVMe Engram PLE)
- **Build:** Release (`just app-release-build` — `BLOOD_CPU=native blood build malm.main --opt 3 --lto thin` + `-std=metal3.1 -O3` + `swift build -c release`)

---

## What Shipped in Sprint L

1. **Engram 256-Token Batching Fix + P-Core QoS + Batch Dedup/LBA Sort (`metal/engram.c`):**
   - Raised `ENGRAM_MAX_BATCH` from `64 → 256` (`ENGRAM_MAX_MISSES = 4096`), fixing silent truncation of tokens `64..255` in every `B=256` prefill chunk (`bit_diffs=0`, exact `prev_tok` match across `count = 64, 65, 128, 256` in `probes/test_engram256`).
   - Added ascending `row_id` (LBA) sorting + in-batch duplicate miss deduplication, and pinned the 8 worker pthreads to `QOS_CLASS_USER_INTERACTIVE` (cutting single-token fetch latency from `1.71 ms` avg / `13.45 ms` max down to **`0.70 ms` avg / `3.72 ms` max**).

2. **Prefix Cache Correctness, Protection & Memory Footprint (`metal/qwen4_engine.m`):**
   - **Checkpoint protection:** Searches LRU slots for `best_slot` *before* saving outgoing live state and skips overwriting `best_slot` (or any pre-`</think>` checkpoint when live tokens contain `</think>`), fixing the `<think>`-stripped follow-up cache-eviction bug.
   - **Strict budget enforcement:** Rejects snapshots with `need_bytes + prot_bytes > max_bytes` *before* evicting any existing slots; lowered default host cache cap from `3 GiB → 1 GiB` (`MALM_CACHE_MAX_MB` override) to avoid swap pressure on 32 GB Macs.
   - **Compact `idx_k_raw` snapshots + 512-slot GPU ring (`metal/kernels.metal`, `metal/qwen4_engine.m`):** Only stores the trailing `len & 3` unpooled raw indexer K tokens per snapshot (saving **88 MiB per 16K** / **176 MiB per 32K** snapshot) and converts `b_idx_k_raw_cache` into a 512-slot ring buffer, freeing **173.25 MiB** of permanent wired Metal GPU RAM (`20,885 → 20,712 MiB`).

3. **100% GPU-Resident QSA Top-512 Selection + GQA-8 Shared-KV FlashAttention-2 (`metal/kernels.metal`, `metal/qwen4_engine.m`):**
   - Added `qsa_indexer_topk512_select` (exact 4-pass 8-bit monotone-FP32 radix selection + ascending bitset emit for `max_ctx <= 32768`; 0 mismatches across 6 test sizes including ties & `-0.0f`, `0.05–0.15 ms` GPU), eliminating **10–16 `[cb commit]; [cb waitUntilCompleted]` GPU→CPU drains per decode round** and ~700 drains per 18K prefill.
   - Added GQA-8 shared-KV FlashAttention-2 kernels (`qsa_attn_sparse_gqa8_batch`, `qsa_attn_sparse_gqa8_splitk`, `qsa_attn_causal_gqa8_batch`, `qsa_attn_causal_gqa8_splitk`, `qsa_attn_splitk_reduce`) with 8-token block `fast::exp2` softmax, cutting KV cache traffic **8×** (`16 Q : 2 KV` heads; isolated 10-layer speedups: **`7.44×` at `B=1`**, **`2.43×` at `B=7`**, **`1.52×–1.74×` at `B=64..256`**, `max_diff <= 2.4e-08`).

4. **`blk.40` `eh_proj` `sg8` Routing (`metal/qwen4_engine.m`):**
   - Lowered `gemm_q5_k_sg8` threshold from `M >= 4096 → M >= 2048` (`1.26×` faster `eh_proj [4096, 2048] B=4` on every draft step). Kept grouped MoE cutoff at `B >= 64` after isolated benchmarks showed batched MoE still wins at `B = 16..48`.

---

## End-to-End Verification (`dist/Malm.app`, Apple M2 Max)

| Benchmark | Pre-Sprint L | Sprint L | Delta |
|---|---:|---:|---:|
| `Malm.app` launch → `/health` ready | ~3.4–15 s | **`1.75 s`** | Warm start |
| Metal wired working set (`--ctx 32768`) | `20,885 MiB` | **`20,712 MiB`** | **`-173 MiB`** |
| Short greedy (`RingBuffer`, `38 tok`, `mtp=87%`) | `105.5 tok/s` | **`119.9 tok/s`** | **`+13.6%`** |
| Long-context cold prefill (`>2051` QSA sparse, exact Engram-256) | `522.2 tok/s` | **`561.6 tok/s`** | **`+7.5%`** (with 4× more Engram reads!) |
| Long-context decode (`>2051` QSA sparse, `Thinking: High`) | `65.7 tok/s` | **`81.8–82.0 tok/s`** | **`+24.8%`** |
| 4.1K `<think>`-stripped follow-up TTFT (`[think T2]`) | `~7.3 s` (evicted) | **`279.1 ms`** (`14,879 tok/s` eff.) | **`26.3×` faster** |

### Verification Checks
- `just check`: `ok: check`, `0 lint findings`
- `just test`: `14/14 passed` (`0 failed`)
- `probes/test_engram256`: `bit_diffs=0`, `prev_tok_ok=1` for `count = 64, 65, 128, 256`
- `probes/test_qsa_gpu`: `0 mismatches` across `pos0 = 2048..32500`, `max_diff <= 2.4e-08`
- `just app-release-build` + live `dist/Malm.app` verified ready on `http://127.0.0.1:7420/health`.
