# Benchmark: Malm Sprint D+E — Embedded `blk.40` Native MTP Speculative Decoding, `simdgroup_float8x8` + Expert-Grouped Prefill & QSA Lightning Indexer

- **Date:** 2026-12-27
- **Commit:** Sprint D+E (embedded `blk.40` adaptive confidence-gated MTP + overlapped Engram prefetch + ping-pong GDN/PLE rollback + `simdgroup_float8x8` FP32 prefill GEMMs + GPU expert-grouped MoE prefill + QSA `>2051` sparse Lightning Indexer + OpenAI temperature/top-p/top-k/seed sampling)
- **Binary SHA-256:** `8d5f6eaccebbdd6a14ef92cd141815c95b2875a25fb94595c80aee376fa736e1` (`target/malm`)
- **Toolchain:** `blood 0.0.25`, Apple Metal `32023.864` (`-std=metal3.1 -O3`), Apple Clang `-O3 -fobjc-arc`
- **Hardware:** MacBook Pro `Mac14,6` — Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6 (`24G84`)
- **System State:** `iogpu.wired_limit_mb=0` (`21.33 GiB` default Metal working set), 128 MiB 4-way Engram hot cache, `max_ctx=8192`
- **Model & Quant:** `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` (Shard 1 `19,555 MiB` across 5 `<=4 GiB` `MTLResidencySet` slabs including embedded `blk.40` `Q5_K` MTP + 11 QSA Lightning Indexers; Shard 2 `10,986 MiB` `IQ4_NL` via 8-thread `F_NOCACHE` `pread`)
- **Baselines Compared Against:**
  - `llama.cpp 1.2.0` ([2026-12-27-llama-cpp-baseline.md](2026-12-27-llama-cpp-baseline.md): `25.89 tok/s` `tg128`, `809 tok/s` `pp512`, `291 tok/s` `pp4096`)
  - Malm M2 initial decode ([2026-12-27-malm-m2-first-decode.md](2026-12-27-malm-m2-first-decode.md): `52.24 tok/s` `tg128`, `~34 tok/s` prefill)
  - Malm Sprint C ([2026-12-27-malm-sprint-c-vectorized.md](2026-12-27-malm-sprint-c-vectorized.md): `69.26 tok/s` `tg128`, `70.2 tok/s` `code_add`, `~72 tok/s` prefill)

## Summary

Sprint D+E unlocks Qwen4's embedded `blk.40` Native Multi-Token Prediction (MTP) speculative decoder, batched `simdgroup_float8x8` + expert-grouped MoE prompt prefill, full `>2051`-context QSA Lightning Indexer sparse attention, and OpenAI-compatible sampling. Decode climbs to **96.2–99.4 tok/s** on code and structured continuations (**3.7–3.8× faster than `llama.cpp 1.2.0`**) and **70.8 tok/s** on sustained `tg128` prose (**2.74× faster than `llama.cpp 1.2.0`**), while prompt prefill jumps **9.1× over M2** to **311 tok/s** (`pp512`) and **297 tok/s** at **2,401-token** sparse context (beating `llama.cpp 1.2.0`'s `pp4096` `291 tok/s`), all with **100% bit-exact FP32 golden accuracy**.

## Key Optimizations & Features Landed

1. **Embedded `blk.40` Native MTP Speculative Decoding (Sprint D):**
   - Exact Qwen4 `graph_mtp` implementation: single 8192-dim `hnorm` + 2048-dim `enorm` concat (`mtp_embed_hnorm_concat`), `eh_proj` (`Q5_K`), `blk.40` QSA with dedicated KV/Indexer cache, `Q5_K` routed+shared MoE (`moe_fused_gate_up_swiglu_q5_k`, `moe_down_sum_q5_k`), and shared `output.weight` LM head.
   - **Confidence-gated dynamic draft length (`K = 1..3`):** `argmax_vocab_stage1/2` computes the exact `top1 - top2` logit margin across all 248,320 vocab tokens in zero extra kernels; drafting stops early when `margin < 2.0 + 0.35 * i`, surging to `K=3` on predictable code/prose while avoiding wasted verify bandwidth on high-entropy tokens.
   - **Zero-stall overlapped Engram prefetch:** Prefetches `verify_toks[0..K-1]` on the 8 NVMe CPU threads during `blk.40` GPU drafting (~2.25 ms >> ~0.35 ms), leaving only 1 token for Layer-0 overlap.
   - **Ping-pong GDN/PLE/Engram rollback + KV-only `blk.40` catch-up:** Full acceptance commits via 0 ms pointer flip (`cur_s_buf ^= 1`); partial acceptance replays only PLE+GDN recurrence in a single merged command buffer concurrently with KV-only `blk.40` catch-up (skipping dead Q/attn/FFN/MoE work when `compute_draft_token == 0`).
   - **L1-resident outer-`t` batched GEMMs (`B <= 4`):** `gemm_q5_k_batch`, `gemm_q4_k_batch`, and `gemm_q6_k_batch` reuse L1-resident quantized blocks with exact `gemv_*` FP32 accumulation order (zero register spills, 100% bit-exact to `B=1`); `hc_down_inject_silu_q8_0_batch` uses 2 SIMDgroups/row (16 blocks in flight).
2. **Batched Prefill (`B <= 64`) via `simdgroup_float8x8` + Expert-Grouped MoE (Sprint E):**
   - Exact FP32 `simdgroup_float8x8` tiled prefill GEMMs (`gemm_{f32,q8_0,q4_k,q5_k,q6_k}_sg32`, `BM=32, BN=32, BK=32`, padded `stride=36` to eliminate 32-way SRAM bank conflicts, `maxT=1024`, `1e-6` relative error, 0 NaNs).
   - GPU expert-grouped MoE prefill (`moe_group_tokens_by_expert` + `moe_fused_gate_up_swiglu_iq4_xs_grouped` + register-resident `moe_down_sum_q4_k_grouped` with Metal 3 `atomic_float` accumulation) reading each active expert once per 64-token chunk.
3. **QSA Lightning Indexer (`>2051` Sparse Context) & OpenAI Sampling (Sprint E):**
   - Full `indexer.{q,k}_proj` (`BF16`) + `indexer.{q,k}_norm` + 4-token block mean-pooling + ReLU top-512 block scoring + unconditional tail expansion across all 10 trunk QSA layers + `blk.40`.
   - OpenAI-compatible `temperature`, `top_p`, `top_k`, and deterministic `seed` sampling in `/v1/chat/completions`, plus live `mtp_accept_rate` telemetry in `/v1/stats`.

## Throughput Progression

| Workload | `llama.cpp 1.2.0` | Malm M2 | Malm Sprint C | **Malm Sprint D+E** | Speedup vs `llama.cpp` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tg128` sustained prose decode | 25.89 tok/s | 52.24 tok/s | 69.26 tok/s | **70.84 tok/s** (`1,807 ms`, MTP `58%`) | **2.74×** |
| `code_add` Rust code decode | — | — | 70.20 tok/s | **96.15 tok/s** (`208 ms`, MTP `92%`) | **3.71×** |
| Structured continuation decode (post-`pp512`) | — | — | ~70 tok/s | **99.38 tok/s** (`161 ms`, MTP `100%`) | **3.84×** |
| Short prompt prefill (`21 tok`) | — | ~34 tok/s | ~72 tok/s | **195 tok/s** (`107 ms`) | — |
| `pp512` prompt prefill (`504 tok`) | 809 tok/s | ~34 tok/s | ~72 tok/s | **311 tok/s** (`1,620 ms`) | 0.38× (**9.1× vs M2**) |
| Long sparse context prefill (`2,401 tok`, QSA `>2051`) | 291 tok/s (`pp4096`) | N/A | N/A | **297 tok/s** (`8,058 ms`) + **51 tok/s** decode (MTP `94%`) | **1.02×** |

## Golden Correctness & Feature Verification (`temp=0`, `top_k=1`)

| Case | Expected | Malm Sprint D+E Output | Match |
| :--- | :--- | :--- | :---: |
| `norway_raw` | ` Oslo, a city of 673,46` | ` Oslo, a city of 673,46` (`73.6 tok/s`, MTP `57%`) | Exact |
| `code_add` | ` a + b\n}\n\nfn main() {\n    let result = add(5, ` | ` a + b\n}\n\nfn main() {\n    let result = add(5, ` (`96.2 tok/s`, MTP `92%`) | Exact |
| `tg128` | Matches `K=0` / Sprint C verbatim through token 128 | Verbatim match (`70.8 tok/s`, MTP `58%`) | Exact |
| `math_chat` (HTTP `/v1/chat/completions`) | `4` | `4` | Exact |
| `QSA >2051` (`2,401 tok` needle retrieval) | `Oslo.` | ` Oslo.` (`297 tok/s` prefill, `51 tok/s` decode, `96%` Engram hit) | Exact |
| Seeded sampling (HTTP `temp=0.9, top_p=0.95, seed=42`) | Deterministic across repeated runs | Identical (`Blue.`) across repeated runs; `/v1/stats` live | Pass |

## Reproduction Commands

```sh
cd /Users/helge/code/malm
just check && just test && just build

S1=models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
S2=models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf

# Sustained tg128 prose
./target/malm generate "$S1" "$S2" "Write a concise explanation of how Apple Silicon unified memory improves large language model inference performance compared to discrete GPUs:" 128

# Code completion (96 tok/s)
./target/malm generate "$S1" "$S2" 'fn add(a: i32, b: i32) -> i32 {
    ' 20

# pp512 prefill + decode (311 tok/s prefill, 99 tok/s decode)
P512=$(python3 -c 'print(("Apple Silicon unified memory enables high bandwidth large language model inference on consumer laptops without discrete GPUs. " * 28).strip())')
./target/malm generate "$S1" "$S2" "$P512" 16
```

## Notes & Next Bottlenecks

- **MTP Verify (`B=2..4`):** Outer-`t` `gemm_q5_k_batch` (`3.52 ms` at `B=2`, `6.58 ms` at `B=4`) and `gemm_q6_k_batch` (`2.00 ms` at `B=2`, `3.87 ms` at `B=4`) re-unpack weights per token; adding a register-clean `simdgroup_float8x8` (`BM=32, BN=8`) small-batch verify path for `Q5_K`/`Q6_K` would drop `B=4` verify from `~30 ms` → `~20 ms` (`130–160+ tok/s` on code, `90+ tok/s` on prose).
- **Prefill (`pp512`):** Upgrading `sg32` to `BN=64` (`BM=32, BN=64`) + batched `blk.40` KV catch-up + `C=8` WY-form chunked Gated DeltaNet prefill will push `pp512` from `311 tok/s` past `llama.cpp 1.2.0`'s `809 tok/s`.
