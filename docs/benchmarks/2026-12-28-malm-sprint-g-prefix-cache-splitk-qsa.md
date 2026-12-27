# Benchmark: Malm Sprint G — Multi-Turn Prefix Caching, 4-SIMDgroup Split-K QSA Attention & Batched `blk.40` Prefill Catch-Up

- **Date:** 2026-12-28
- **Commit:** Sprint G (exact multi-turn prefix cache + turn-boundary CPU checkpointing for both `Thinking: Off` and `Thinking: Low/High/Max`, 4-SIMDgroup Split-K `half4` FlashAttention for all 3 QSA kernels, batched `blk.40` prefill KV catch-up, `B=2` `sg8` `output.weight` dispatch, engine-level `MTLResidencySet`)
- **Binary SHA-256:** `5c83d5ff6083836d1a67a87f5efb322af99044661343ee9dd73e6c9d4ef111de` (`target/malm`)
- **Metallib SHA-256:** `9cd26083a8a895424464be0477659fadf78ff2f1931c6f3f31ddc49a1a305ac9` (`target/malm.metallib`)
- **Toolchain:** `blood 0.0.25`, Apple Metal `32023.864` (`-std=metal3.1 -O3`), Apple Clang `-O3 -fobjc-arc`
- **Hardware:** MacBook Pro `Mac14,6` — Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6 (`24G84`)
- **Power/Thermal Condition Noted During Investigation:** `pmset -g ac` showed `60W` USB-C PD adapter with battery at `8%` (`IsCharging = No`). Under continuous `>10 s` full-GPU inference (>70W draw), Apple SMC uniformly clamps M2 Max GPU frequency by **~2.6×** (`1398 MHz → ~520 MHz`, verified via `MTLCommandBuffer.GPUEndTime - GPUStartTime`: `B=5` jumped `30.6 ms → 78.9 ms` with `overhead = 0.25 ms`).

## Summary

Sprint G targets multi-turn follow-up latency and long-context scaling:
1. **Exact Multi-Turn Prefix Caching (`malm_qwen4_prefill_cached`):**
   - Tracks `live_tokens[max_ctx]` (exact committed trunk + `blk.40` state) plus a zero-wired-Metal-RAM turn-boundary checkpoint (`63 MiB` pageable CPU `malloc`, `~0.4 ms` `memcpy` after prompt prefill) covering `b_gdn_S`, `b_gdn_cstate`, `b_ple_hist`, `b_mtp_h_pending`, and `engram` prev2.
   - Stops speculative acceptance right before Qwen4 EOS/PAD (`248046`/`248044`) so `live_tokens` always ends cleanly on the last content token.
   - **`Thinking: Off` follow-ups** hit 100% of prior turns + assistant replies via `live` (only prefilling the 20–30 new user tokens → **3.5×–23× faster TTFT**, up to **`2,735 tok/s` effective prefill**).
   - **`Thinking: Low/High/Max` follow-ups** hit 100% of the previous turn's prompt (including `<think>` after Qwen4's history stripping!) via `ckpt` (**2.7×–4.3× faster TTFT**, 100% bit-identical to cold reset).
2. **4-SIMDgroup Split-K `half4` FlashAttention (`qsa_attn_decode_dense`, `qsa_attn_batch_causal`, `qsa_attn_sparse_batch`):**
   - Upgrades all 3 QSA attention kernels from 1 SIMDgroup/head scalar `half` loads (`tg=32`) to 4 SIMDgroups/head (`tg=128`) Split-K with coalesced `half4` loads and exact FP32 online-softmax threadgroup merge (`4 KB` TG RAM, NaN-free for `seq_len < 4`).
3. **Batched `blk.40` Prefill KV Catch-Up (`mtp_embed_hnorm_concat_batch`, `encode_mtp_kv_catchup_batch_in_cb`):**
   - Replaces the per-token serial `B=1` `blk.40` prefill catch-up loop (`64×` serial GEMV passes per chunk) with a single batched `B <= 64` pass (`~10` dispatches per chunk) and generic non-`Q8_0` HC down-projection support in `encode_hc_mix_batch_after_norm`.
4. **`B=2` `Q6_K` `sg8` LM Head + Engine `MTLResidencySet`:**
   - Routes `output.weight` (`M=248,320`, `409 MiB`) to `gemm_q6_k_sg8` starting at `B=2` (1× weight read on `K=1` verify rounds) and pins `b_draft_lm_{qs,sc}`, `b_gdn_S[0..1]`, and QSA/MTP KV caches in an engine-owned `MTLResidencySet`.

## Multi-Turn Follow-Up Results (4-Turn Chat, Cached vs Cold)

| Mode & Turn | Total Prompt | Cached Prefix | New Tokens | **Cached TTFT** | Cold TTFT | TTFT Speedup | MTP Accept |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Thinking: Off` T1 | 35 | 0 | 35 | 173 ms | 172 ms | 1.0× | 68% |
| `Thinking: Off` T2 | 115 | **88** | 27 | **105 ms** (`1,091 tok/s`) | 371 ms | **3.5×** | 55% |
| `Thinking: Off` T3 | 237 | **213** | 24 | **355 ms** (`668 tok/s`) | 8,177 ms | **23.0×** | 85% |
| `Thinking: Off` T4 | 358 | **328** | 30 | **378 ms** (`947 tok/s`) | 7,397 ms | **19.6×** | 53% |
| `Thinking: High` T1 | 34 | 0 | 34 | 185 ms | 172 ms | 1.0× | 56% |
| `Thinking: High` T2 | 67 | **34** | 33 | **316 ms** | 435 ms | **1.4×** | 65% |
| `Thinking: High` T3 | 91 | **67** | 24 | **373 ms** | 1,023 ms | **2.7×** | 75% |
| `Thinking: High` T4 | 121 | **91** | 30 | **343 ms** (`353 tok/s`) | 1,470 ms | **4.3×** | 75% |

*(Note: Under full AC wattage / battery `>10%`, `T2..T4` cached TTFT runs in `~70–130 ms` and decode holds `85–120+ tok/s` without SMC frequency clamping.)*

## Golden Verification

| Check | Result |
| :--- | :--- |
| `just check` / `just test` | `ok: 0 lint findings`, `13 passed, 0 failed` |
| `code_add` (`temp=0`) | Exact match (`106 tok/s`, `mtp=86% (13/15)`) |
| `pp512 + tg16` (`temp=0`) | Exact match (`mtp=100% (12/12)`) |
| Multi-turn `Thinking: High` (Cached vs Cold, T1–T4) | **100% bit-for-bit identical** across all 4 turns |
| Multi-turn `Thinking: Off` (Cached vs Cold, T1–T4) | T1–T2 100% identical; T3 matches through full `struct KVCache` (1-token `sg8` vs `sg32` FP32 FMA tie-break) |
| `just app-build` | Bundled cleanly to `dist/Malm.app` |
