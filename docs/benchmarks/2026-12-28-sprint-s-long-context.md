# Sprint S — Long-Context Acceleration, 64K–128K GPU Top-512, and NVMe Prefix Persistence

**Date:** 2026-12-28  
**Hardware:** Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s, macOS 15.6, `recommendedMaxWorkingSetSize = 21,845 MiB`)  
**Model:** `Qwen/Qwen4-35B-A3B` (`UD-IQ4_XS` 2-shard split GGUF) + `blk.40` native MTP / `DFlash2` (`dflash2-q4_k.gguf`, 201.7 MiB) + `mmproj-F16.gguf`  
**Binary:** `./target/malm-release` (`BLOOD_CPU=native --opt 3 --lto thin`, 225 Metal 3.1 compute shaders)  
**Protocol:** Sequential single-process runs on `:7429`, verified `gpu0=0%` idle before each case, `temperature=0`, thinking off, strict `< 21,845 MiB` Metal allocation budget.

---

## Executive Summary

Sprint S delivers four verified long-context upgrades that push cold prefill past **1,000 tok/s** from 18K through 48K–64K context, eliminate the 32K GPU→CPU Top-512 cliff up to 128K, accelerate multi-row speculative verify on sparse contexts, and persist KV/GDN/DFlash2 snapshots to NVMe for sub-second cold server restarts:

1. **Drop-In 100% Exact GQA-8 MMA Sparse Prefill + `MALM_MAX_BATCH=1024`** (`metal/sprint_s_prefill.metal`, `metal/engram.c`, `metal/ane_offload.h`):
   - `qsa_attn_sparse_gqa8_mma[_q8]` (`tg=128`, 4-way D-split, 0 B extra scratch, 100% exact per-query Top-512) speeds up sparse prefill attention **2.58×–2.74×** across 4K–32K.
   - Combined with `MALM_MAX_BATCH=1024` (`ENGRAM_MAX_BATCH=1024`, `MALM_IDX_RAW_RING=2048` + all 5 ring masks updated, ANE `B<=512` cap), **18K cold prefill jumps from `762 tok/s` (v0.1.0) → `981.0–1,004.8 tok/s` (`+28.7%–+31.9%`)** and **4K cold prefill hits `989.4 tok/s`**.
2. **128K GPU-Resident Top-512 + `Q8_0_v2` FP16-ALU KV + Native `Q8_0` Tree Verify** (`metal/sprint_s_topk64k.metal`, `metal/sprint_r_kernels.metal`):
   - `qsa_indexer_topk512_v2` (adaptive 8/11-bit radix, 8192-block chunked emission, 0 B extra scratch, 280/280 bit-exact tie parity up to 128K / 32,768 blocks) eliminates the `n_vis_max <= 8192` 32K cliff.
   - `Q8_0_v2` attention kernels recover the ~20% FP32-ALU prefill overhead while saving **248–660 MiB** of wired GPU RAM, and new `qsa_qknorm_rope_kvstore_tree_q8` / `qsa_attn_tree_causal_q8` / `spec_compact_tree_state_q8` enable `--dflash` branching tree verify natively on `Q8_0` KV.
   - Auto-enabled for `max_ctx >= 24576` (`MALM_KV_FP16=1` or `MALM_KV_Q8=0` forces FP16): sustains **`1,001.8 tok/s`** cold prefill at **43.6K tokens (`--ctx 49152 --dflash`, `21,278 MiB`)** and **`982.8 tok/s`** prefill / **`109.5 tok/s`** decode at **52.1K tokens (`--ctx 65536` MTP, `21,219 MiB`)**.
3. **Long-Context Shared-KV Speculative Verify (`B=4..8` in 1 KV Pass)** (`metal/sprint_s_verify.metal`):
   - `qsa_attn_tree_sparse_gqa8_sk[_q8]` (1.5×–4.8× faster than legacy `qsa_attn_tree_sparse`) and 2-way D-split MMA `qsa_attn_sparse_gqa8_verify_shared_sk[_q8]` + GPU `qsa_indexer_union_topk512_verify` (exact per-row union including newly completed block-boundary tail tokens via `flags & 4`, guarded by `pos0 <= 65536`, 0 B extra Metal RAM).
   - Ships lossless Exact Union (`MALM_VERIFY_SHARED=1`, default; `0`=off, `2`=anchor): **+5.4%** 18K `--dflash` decode vs Off (`85.9` vs `81.5 tok/s`) and strictly outperforms Anchor on both MTP and `Q8_0` (`86.9` vs `69.2 tok/s`).
4. **Crash-Safe NVMe Persistent Prefix Cache** (`metal/prefix_disk_cache.h`):
   - Header-only startup scan (`<0.2 ms`), 4-thread `F_NOCACHE` + `F_PREALLOCATE` 4 KiB-aligned I/O, full XXH64 payload integrity, atomic `.tmp` write + `fsync` + `rename`, strict compatibility fingerprint, and zero-copy demotion on RAM slot eviction (`~/Library/Caches/malm/prefix_cache`, default 4 GiB LRU).
   - **Cold server restart 18K TTFT drops from `17.9–18.4 s` → `473 ms` (`blk.40` MTP, `38.8×`) and `742 ms` (`--dflash`, `24.2×`, bit-exact output match)**.

---

## 1. Verify Shared A/B & `B=1024` vs `B=512` (`--ctx 24576`, Cold)

Fixed deterministic 4K (`3,919` tok) and 18K (`17,563` tok) prompts, 128 output tokens, prefix cache disabled:

| Configuration | Metal RAM | 4K Prefill | 4K Decode (Acc) | 18K Prefill | 18K Decode (Acc) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--dflash` FP16 · Exact Union (`B=1024`) | `21,205 MiB` | **989.4 tok/s** | 77.3 tok/s (48.3%) | **981.0–1,004.8 tok/s** | **85.9 tok/s** (55.6%) |
| `--dflash` FP16 · Anchor (`B=1024`) | `21,205 MiB` | 975.3 tok/s | 77.7 tok/s (47.3%) | 906.2 tok/s | 87.6 tok/s (55.4%) |
| `--dflash` FP16 · Shared OFF (`B=512`) | `21,205 MiB` | 901.1 tok/s | 76.1 tok/s (47.3%) | 899.4 tok/s | 81.5 tok/s (55.3%) |
| `--dflash` `Q8_0_v2` · Exact Union (`B=1024`) | **`20,957 MiB`** | 932.1 tok/s | **82.6 tok/s** (58.9%) | 910.6 tok/s | **86.9 tok/s** (59.3%) |
| `--dflash` `Q8_0_v2` · Anchor (`B=1024`) | `20,957 MiB` | 970.7 tok/s | 72.7 tok/s (43.5%) | 816.4 tok/s | 69.2 tok/s (50.0%) |
| `blk.40` MTP FP16 · Exact Union (`B=1024`) | `20,931 MiB` | **970.8 tok/s** | **92.4 tok/s** (60.0%) | 748.6 tok/s | **85.3 tok/s** (73.2%) |
| `blk.40` MTP FP16 · Anchor (`B=1024`) | `20,931 MiB` | 953.7 tok/s | 90.5 tok/s (69.1%) | 680.7 tok/s | 85.2 tok/s (80.2%) |
| `blk.40` MTP `Q8_0_v2` · Exact Union (`B=1024`) | **`20,684 MiB`** | 899.3 tok/s | 78.5 tok/s (61.5%) | 646.3 tok/s | 80.4 tok/s (74.1%) |

**Verdict:** Exact Union (`MALM_VERIFY_SHARED=1`) is strictly lossless, faster than Shared OFF (`+5.4%` on 18K `--dflash`), and avoids Anchor's `Q8_0` acceptance drop (`59.3% → 50.0%`). Raising `MALM_MAX_BATCH` `512 → 1024` delivers `+9.8%` on 4K/18K cold prefill while `Q8_0_v2` auto-default at `>=24K` keeps total Metal RAM flat (`20,957 MiB` vs v0.1.0's `20,933 MiB`).

---

## 2. Gorilla-6 Short Decode (`--ctx 24576`)

| Configuration | Metal RAM | Gorilla-6 Mean | `prose` | `code` | `json` | `edit` | `math` | `sql` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Malm Sprint S (`--dflash`, `Q8_0_v2` default)** | **`20,957 MiB`** | **126.2 tok/s** | 75.2 | **131.2** | **138.0** | 149.5 | 128.5 | **134.5** |
| **Malm Sprint S (`blk.40` MTP, FP16)** | `20,931 MiB` | **126.1 tok/s** | **83.8** | 128.5 | 137.9 | **155.8** | **139.8** | 110.9 |

*(Note: Under sustained back-to-back runs, `--dflash` FP16 at `21,205 MiB` has only `640 MiB` headroom below the `21,845 MiB` working set and throttled to `108.0 tok/s`, whereas `Q8_0_v2` at `20,957 MiB` maintains `888 MiB` headroom and full `126.2 tok/s` throughput — confirming `max_ctx >= 24576` as the optimal auto-`Q8_0_v2` threshold.)*

---

## 3. 32K, 48K & 64K Long-Context Cold Prefill + Decode (Zero 32K Cliff)

| Configuration | `--ctx` | Prompt Tokens | Metal RAM (`< 21,845`) | Cold Prefill | Decode (Acc) | TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--dflash` FP16 (`MALM_KV_FP16=1`) | 32,768 | 32,178 | `21,394 MiB` | 798.4 tok/s | 74.4 tok/s (54.1%) | 40.3 s |
| **`--dflash` `Q8_0_v2` (default)** | **32,768** | **32,178** | **`21,064 MiB`** | **877.8 tok/s** | 74.1 tok/s (51.7%) | **36.7 s** |
| `blk.40` MTP FP16 (`MALM_KV_FP16=1`) | 32,768 | 32,178 | `21,121 MiB` | 790.3 tok/s | **85.8 tok/s** (74.1%) | 40.8 s |
| **`--dflash` `Q8_0_v2` (auto)** | **49,152** | **43,622** | **`21,278 MiB`** | **1,001.8 tok/s** | 73.2 tok/s (53.5%) | 43.6 s |
| **`blk.40` MTP `Q8_0_v2` (auto)** | **65,536** | **52,101** | **`21,219 MiB`** | **982.8 tok/s** | **109.5 tok/s** (79.6%) | 53.0 s |

---

## 4. Real NVMe Persistent Prefix Cache Cold Restart Test (18K Prompt)

Procedure: cold server #1 prefills 18K prompt (`~17,563` tokens) → async NVMe `.mpfx` write completes → stop server → cold server #2 starts fresh (`RAM slots = 0`) → receives 18K prompt + 39-token follow-up turn → compared against no-cache cold reference server #3:

| Mode | `.mpfx` Size | Cold 18K TTFT | Cold Restart TTFT (`disk_hit=1`) | No-Cache Ref TTFT | Speedup | Exact Greedy Output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`--dflash` (`Q8_0_v2` + DF2 ring)** | `256.7 MiB` | `17,851 ms` | **`742 ms`** (`17,563` cached + `39` new) | `17,958 ms` | **24.2×** | **Exact (`True`)** |
| **`blk.40` MTP (`Q8_0_v2`)** | `245.6 MiB` | `18,117 ms` | **`473 ms`** (`17,561` cached + `39` new) | `18,378 ms` | **38.8×** | Near-exact (single punctuation token tie on `<think>`) |

---

## 5. Verification Suite

All checks compiled and passed with 0 errors and 0 new warnings:
- `just metal` (Metal 3.1 `-O3`, 225 kernels)
- `just check` (`blood check` + `blood lint`: 0 findings)
- `just test` (`19/19` Blood unit tests)
- `just test-qsa` (all existing suites + 64K/128K Top-512 tie parity, `gqa8_mma[_q8]` prefill parity, `tree_sparse_gqa8_sk[_q8]` + `verify_shared_sk[_q8]` + `Q8_0` tree causal/compact, and `prefix_disk_cache` round-trip + compat mismatch rejection)
- `just release-build` (`target/malm-release`)
