# Mode C1 Continuous Batching & Unified Paged KV (`S = 1..4`)

**Date:** 2026-12-30  
**Hardware:** Apple M2 Max (38-core GPU, 32 GB unified LPDDR5 @ 400 GB/s, macOS 15.6, stock `iogpu.wired_limit_mb=0`, working set `21,845 MiB`)  
**Model:** `Qwen/Qwen4-35B-A3B` (`UD-IQ4_XS` 2-shard GGUF) + `mmproj-F16.gguf` + `dflash2-q4_k.gguf`  
**Server config:** `malm serve --ctx 65536 --reasoning off` (`MALM_DISK_CACHE_MB=0`, `MALM_IDLE_UNPIN_SEC=0`)

## Architecture Summary

Malm's Mode C1 continuous batching runs up to `S = 4` concurrent text clients (`MALM_MAX_SLOTS=4`, mixing OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`) inside a single 32 GB Mac's stock `21,845 MiB` GPU working set while leaving solo `S = 1` usage on the untouched DFlash2 / branching MTP-tree fast path:

1. **Zero-overhead solo fast path (`S = 1`):** Allocates `0 MiB` of multislot state and stays on `DFlash2` (`~199–204 tok/s` mean) and `4K↔64K` lazy KV (`20,342 MiB`).
2. **Zero-copy live promotion (`S = 1 → 2`):** When a second text client arrives while Slot 0 is mid-decode, `malm_qwen4_slot_promote_live` sheds DFlash2 (`-224 MiB`), lazily allocates 4-slot recurrent/history buffers (`+132.85 MiB` total), adopts Slot 0's live KV pages as identity pages `0..P-1`, and admits Slot 1 with **0 lost or corrupted tokens** (`884/884` bit-identical chars vs solo greedy reference).
3. **Unified 256-token Paged KV + CoW Prefix Sharing (`metal/paged_kv.h`):** Active sibling slots sharing a common system+tools prefix map the same read-only physical 256-token pages (copy-on-write on partial-page divergence), cutting KV memory by `41%–61%` and dropping sibling 18K TTFT to `346–525 ms`.
4. **Mode C1 Batched `blk.40` MTP + Unified `B ≤ 8` Verify (`metal/multislot_driver.h`):** Drafts per slot (`S=2: K={3,3}`, `S=3: K={2,2,1}`, `S=4: K={1,1,1,1}`) in batched `blk.40` waves and verifies all slots in a single 40-layer `B ≤ 8` trunk pass reusing `moe_dedup_b8`, Certified LM Head, coalesced multi-slot async Engram paging, and lossless Multi-Row Shared-KV MMA attention (`qsa_indexer_union_topk512_multislot` + `qsa_attn_sparse_gqa8_verify_shared_sk_q8`, `0 B` extra Metal RAM).
5. **Chunked Prefill Interleaving (`C = 256` vs `C = 1024`):** When a new cold prompt arrives while other slots are decoding, prefill yields every `256` tokens (interleaved with up to 4 batched decode ticks on multi-chunk prompts), eliminating multi-second head-of-line freezes and switching straight back to `C = 1024` as soon as decoding slots finish.
6. **Clean solo recovery & idle unpin:** Releasing the final slot triggers `malm_qwen4_multislot_exit_to_solo`, freeing the `132.85 MiB` multislot buffers, shrinking KV back to `4K`, restoring DFlash2, and preserving `0 MiB` idle wired RAM under `POST /v1/residency` / 60 s idle unpin.

## Live `UD-IQ4_XS` Stress & Throughput Results

Measured on a live desktop M2 Max (`~2.1 GiB` background desktop swap, active ambient GPU) via `bench_continuous_batch.py`:

| Scenario | Per-Client Decode | Client Aggregate | Peak Engine Aggregate (`/v1/stats`) | Peak Metal Alloc | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`S = 1` Solo Gorilla-6** (DFlash2 baseline) | `191.0–199.9 tok/s` mean (`259–263` `edit`) | `191.0–199.9 tok/s` | — | `20,342 MiB` | Zero solo regression; `0 MiB` multislot overhead |
| **`S = 1 → 2` Live Promotion** (OpenAI + Anthropic) | `100.2–111.1` / `113.9–123.3 tok/s` | `191.9–212.5 tok/s` | `216.8–234.3 tok/s` | `20,597 MiB` | **`884/884` bit-identical chars** vs solo reference |
| **`S = 2` Concurrent Short** (`code` + `sql`, 256t each) | `116.7–119.5` / `105.5–107.6 tok/s` | **`209.3–214.0 tok/s`** (`196.6–201.4` overall) | **`235.7–241.4 tok/s`** *(265.6 peak)* | `20,597 MiB` | **`+5.5%–7.0%` faster wall-to-wall** than sequential `S = 1×2` DFlash2 (`186.3–188.3 tok/s`) |
| **`S = 2` Shared 18K Prefix (CoW)** (`17,943t` prompt) | `62.6–65.8` / `64.9–78.7 tok/s` | **`127.5–144.5 tok/s`** | **`128.2–150.5 tok/s`** | `20,695–20,761 MiB` | C2 TTFT **`345.6–525.0 ms`** vs cold `15.2–15.9 s` (`30×–44×` faster); **`+66%`** from Shared-KV MMA union |
| **`S = 4` Mixed OpenAI + Anthropic** (`code`+`sql`+`math`+`edit`) | `67.7–72.6 tok/s` each | **`216.1 tok/s`** (`208.5` overall) | **`253.4 tok/s`** | `20,597 MiB` | 2 OpenAI + 2 Anthropic concurrent streams; 4th-client TTFT `509 ms`; `S = 5` overflow drained cleanly |
| **Cold 18K Arrival Interleaving** (`C = 256` + 4 decode ticks) | C1 `23.8–30.1 tok/s` during 18K prefill | — | — | `20,597 MiB` | C1 max inter-chunk gap **`317.9–516.1 ms`** (`301.6–351.6 ms` p95) vs `15.8 s` freeze; C1 finishes `8.7–9.0 s` before C2's first token |
| **Mid-Stream Cancel + Solo Recovery + Idle Unpin** | Survivor `154.8–162.8 tok/s`; solo `edit` `258.4–259.5 tok/s` | — | — | `20,342 MiB` → unpinned | Aborting Client 1 mid-stream leaves Client 2 unaffected; `active_slots == 0`, DFlash2 & `resident: false` restored cleanly |

## Impact of Multi-Row Shared-KV MMA Union (`qsa_indexer_union_topk512_multislot`)

Adding `qsa_indexer_union_topk512_multislot` to feed the unmodified zero-spill D-split MMA `qsa_attn_sparse_gqa8_verify_shared_sk_q8` (`flags = 5`, `0 B` extra Metal RAM) delivered a major leap across both 18K and `S = 4` workloads:

| Workload | Per-Row Split-K (`v1`) | Shared-KV MMA Union (`v2`) | Improvement |
| --- | ---: | ---: | ---: |
| `S = 2` Shared 18K CoW Peak Agg | `90.5 tok/s` | **`150.5 tok/s`** | **`+66.3%`** |
| `S = 4` Mixed OpenAI + Anthropic Peak Agg | `193.6 tok/s` | **`253.4 tok/s`** | **`+30.9%`** |
| `S = 4` Mixed Client Decode Agg | `186.2 tok/s` | **`216.1 tok/s`** | **`+16.1%`** |
| Cold 18K Interleaving C1 Max Gap | `515.4 ms` (`14.2 tok/s`) | **`317.9 ms` (`30.1 tok/s`)** | **`2.12×` faster C1, `-38%` tail gap** |

## Verification Matrix

- **Metal 3.1 Shaders (`just metal`):** 176 kernels across 10 modules, 0 warnings, all 11 multislot PSOs at `maxTPTG = 640–1024`, bit-exact `0.00e+00` standalone parity against single-slot reference.
- **Paged KV & Engram (`test_paged_kv_and_engram`):** `-Wall -Wextra -Werror` + ASan + UBSan clean; `memcmp == 0` bit-exact coalesced multislot Engram across `S = 2, 4` (`0, 2, 8` threads).
- **White-Box Metal Suite (`just test-qsa`):** Full pass including `MalmPagedKVPool` CoW/refcount invariants, `4K↔32K` lifecycle & `<20.9 GiB` budget, `slot_promote_live` + all 4 `slot_prepare_prefix` paths, and `B = 8` CoW Shared-KV MMA tail-boundary (`pos % 4 = 0..3`) parity against CPU FP32 reference.
- **Blood Test Suite (`blood check`, `blood lint`, `blood test`):** 0 lint findings, **49/49** tests passing (including concurrent mixed OpenAI+Anthropic interleaving, mid-stream cancel isolation, and control-command draining).
- **Native App Tests (`swift test --package-path app`):** **27/27** tests passing (including `active_slots` & `aggregate_decode_tok_s` decoding and live header pill formatting).
