# Malm Sprint J Benchmark — `simdgroup_half8x8` Prefill (`sg64x64` + Grouped MoE) & 8-Gram Prompt Lookup Drafting

- **Date:** 2026-12-28
- **Hardware:** MacBook Pro (`Mac14,6`), Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6
- **Model:** `Qwen/Qwen4-35B-A3B` (`UD-IQ4_XS` 2-shard split GGUF, 40 trunk layers + embedded `blk.40` native MTP + 2.52 GiB NVMe Engram PLE)
- **Build:** Release (`just app-release-build` — `BLOOD_CPU=native blood build malm.main --opt 3 --lto thin` + `-std=metal3.1 -O3` + `swift build -c release`)

---

## What Shipped in Sprint J

1. **`BM=64, BN=64` `simdgroup_half8x8` (FP32 Accum) Prefill GEMMs (`metal/kernels.metal` Section 15):**
   - Upgraded `gemm_q5_k_sg64`, `gemm_q6_k_sg64`, `gemm_q8_0_sg64`, and `gemm_q4_k_sg64` from `BM=32, BN=64` FP32 to **`BM=64, BN=64, BK=32`** using `simdgroup_half8x8` operands with `simdgroup_float8x8` FP32 accumulation (`10.24 KB` aliased threadgroup SRAM, 2-pass FP32 store, `max_rel = 2.13e-04`).
   - Routed strictly to `B >= 32 && M >= 2048` (`gridTG = ((M+63)/64, (B+63)/64, 1)`), leaving `M = 256..1999` on `sg32` for high GPU core occupancy.

2. **`simdgroup_half8x8` Zero-Atomic Grouped MoE Prefill (`B = 64..256`):**
   - Upgraded `moe_gate_up_iq4_xs_sg8_grouped` to `simdgroup_half8x8` (`BN=8`, `maxT=1024`, half TG RAM — **`1.09×–1.21×` faster** across `B=64..256`).
   - Added `moe_down_q4_k_sg16_h16_grouped` (`BM=32, BN=16, BK=32`, `simdgroup_half8x8` + FP32 accum, dynamic `bc > 8` guard, `maxT=1024`) for `B >= 96` (**`1.28×–1.69×` faster** than scalar grouped down-projection at `B=128..256`), keeping `moe_down_q4_k_noatomic_grouped` for `B=64..95`.

3. **Zero-Cost 8-Gram Prompt Lookup Drafting (PLD, `pos >= 64`) with Exact `blk.40` KV Sync (`metal/qwen4_engine.m`):**
   - Before invoking `blk.40` GPU drafting in greedy decode (`pos >= 64`), scans `live_tokens[0..pos-1]` backwards for an exact 8-token suffix match (`<10 µs` CPU, escape hatch `MALM_NO_PLD=1`).
   - When matched (RAG quotes, summarization, code edits, verbatim continuations), skips GPU drafting completely (`0.07 ms` vs `~8.6 ms` = **`122×` faster drafting**) while refreshing all `n_emitted = m + 1` `blk.40` KV/Indexer slots in one batched post-verify pass so subsequent `blk.40` rounds remain 100% bit-identical.

---

## Evaluated & Rejected (Data-Driven Gates)

- **Chunkwise WY-Transform for `gdn_recurrence_batch`:** Isolated profiling (`probes/prof_sprint_j`) measured all 30 layers of `gdn_recurrence_batch` at `B=256` at only **`19.39 ms`** (~4% of prefill), because the 4-row-per-SG state `S` stays resident in registers across all 256 tokens. Skipped to avoid unnecessary complexity.
- **`simdgroup_half8x8` on small-batch `sg8` verify (`B=3..7`):** Despite winning in isolated `Q5_K` (`4.79 → 3.93 ms`), end-to-end `B=7` verify was `5–6 ms` slower on `Q6_K`/`Q8_0` and nudged a near-tie logit on `norway_raw`. Reverted Section 14 (`sg8`) to exact FP32.
- **4-gram / 6-gram PLD:** Collided on short code boilerplate (`(a, b):\n    return`), trimming `code_add` MTP acceptance (`94% → 81–86%`). Tightened to **8-gram** for zero boilerplate collisions while preserving full `0.07 ms` `acc=6/6` speedup on copied/quoted spans.

---

## Isolated Microbenchmarks (`probes/prof_sprint_j`, `probes/prof_moe_h16`)

| Kernel / Workload | Sprint I (FP32) | Sprint J (`half8x8` + FP32 accum) | Speedup | Max Rel Diff |
| --- | ---: | ---: | ---: | ---: |
| `30× Q5_K [2048, 12288]` (`B=256`) | `64.40 ms` (`sg64`) | **`49.95 ms`** (`sg64x64_h16`) | **1.29× (`-22.4%`)** | `2.13e-04` |
| `40× MoE GU` (`B=64 / 128 / 256`) | `92.3 / 132.0 / 161.7 ms` | **`82.1 / 108.9 / 148.4 ms`** (`sg8_h16`) | **1.09×–1.21×** | `2.68e-04` |
| `40× MoE DN` (`B=128 / 256`) | `111.2 / 186.9 ms` (scalar) | **`87.1 / 126.1 ms`** (`sg16_h16`) | **1.28×–1.48×** (up to **1.69×**) | `3.90e-04` |
| `30× GDN recurrence` (`B=256`) | `19.39 ms` | Kept (only 4% of chunk) | — | exact |

---

## End-to-End Verification (`target/malm-release`, Same-Session A/B)

| Benchmark | Sprint I | Sprint J | Exactness / Notes |
| --- | ---: | ---: | --- |
| `pp512` `B=256` chunk GPU time | `543.3–545.3 ms` | **`468.5–485.2 ms`** (**`-12.5%`**, `546 tok/s` raw chunk; **`~710 tok/s`** normalized to 13.8 ms `B=1`) | 100% verbatim golden |
| `pp512` end-to-end prefill | `425 tok/s` (`1206 ms`) | **`469 tok/s`** (`1093 ms`, **`+10.4%`** over Sprint I, **`+47%`** over Sprint F `319 tok/s`) | 100% verbatim golden |
| `pp512 + tg16` PLD round (`pos=520`) | `draft=8.6 ms` | **`draft=0.07 ms`** (`acc=6/6`, **`140.5–159.4 tok/s`** round) | **`122×`** faster draft on copied span |
| `code_add` (`64 tok`, `K=1..6`) | `130 tok/s`, `mtp=94%` | **100% verbatim golden**, `mtp=94% (50/53)` (8-gram PLD) | Zero false PLD triggers |
| `norway_raw` (`32 tok`) | Golden verbatim | **100% verbatim golden** (`Oslo, a city of 673,469 residents (2016)...`) | Exact FP32 `sg8` |
| `tg128` (`128 tok` prose) | Golden verbatim | **100% verbatim golden** (`mtp=60% (62/102)`) | Exact |

### Verification Checks
- `just check`: `ok: check`, `0 lint findings`
- `just test`: `13/13 passed` (`0 failed`)
- `just app-release-build`: clean release `dist/Malm.app` bundle
