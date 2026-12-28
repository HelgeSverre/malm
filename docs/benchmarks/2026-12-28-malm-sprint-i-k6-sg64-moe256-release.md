# Malm Sprint I Benchmark — Deeper Adaptive K=1..6 Verify, BN=64 sg64 Prefill, Zero-Atomic B=256 Grouped MoE & Batched Post-Verify KV Catch-Up

- **Date:** 2026-12-28
- **Hardware:** MacBook Pro (`Mac14,6`), Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6
- **Model:** `Qwen/Qwen4-35B-A3B` (`UD-IQ4_XS` 2-shard split GGUF, 40 trunk layers + embedded `blk.40` native MTP)
- **Build:** Release (`just release-build` — `BLOOD_CPU=native blood build malm.main --opt 3 --lto thin -o target/malm-release` + `-std=metal3.1 -O3`)
- **Power State Note:** End-to-end verification ran at `8%` battery on a `60W` USB-C PD adapter (`IsCharging = No` / SMC GPU clock clamp `~2.4×–3.3×`, observed `B=1` GPU step `32.6 ms` vs `13.8 ms` unclamped). Isolated GPU microbenchmarks (`probes/prof_prefill_b7`, `probes/prof_moe_prefill`) and relative speedups were measured cleanly under matched clocks.

---

## What Shipped in Sprint I

1. **Deeper Adaptive Speculative Decoding (`K = 1..6`, `M = 2..7` in 1× `sg8` Wave):**
   - Raised `MALM_MAX_SPEC_M` from `5 → 7` (`metal/qwen4_engine.m`, `main.blood`, `server.blood`) so high-confidence code/structured runs emit up to **7 tokens per single trunk pass** (`acc=6/6` + bonus token) inside the exact same `BN=8` `simdgroup_float8x8` tile (`gemm_q5_k_sg8`, `gemm_q6_k_sg8`, `gemm_q8_0_sg8`).
   - Expanded `B_TILE` from `5 → 7` in `gemm_f32_batch`, `gemm_bf16_batch`, `hc_down_inject_silu_q8_0_batch`, `hc_up_collapse_q6_k_batch`, and `shexp_fused_gate_up_swiglu_q8_0_batch` so `M=6..7` executes in a single threadgroup wave.
   - Kept `gemm_q6_k_b5` for `B=2..5` (`M < 65536` or `B=2`), routing `B=6..7` (`M >= 2048`) to 1-wave `gemm_q6_k_sg8`.
   - Adaptive margin gate: `req_margin = 2.0 + 0.30 * i` (stays `K=1` on high-entropy tokens, surges to `K=5..6` at `>=95%` confidence).

2. **Batched Post-Verify `blk.40` KV Catch-Up (`m >= 2`):**
   - Generalized `encode_mtp_kv_catchup_batch_in_cb` with explicit `(h0_buf, h0_off, hrest_buf, hrest_off)` bindings and wired `malm_qwen4_spec_step` to refresh all `m = 2..6` accepted `blk.40` KV/Indexer slots in **one batched pass** (concurrent with GDN/PLE replay) instead of `m` serial dispatches.
   - Cuts `acc=6/6` post-verify latency by **~4.5×** (`9.0 ms → 1.62–2.34 ms` under clamp; `<0.7 ms` unclamped).

3. **`BN=64` `sg64` Prefill GEMMs (`metal/kernels.metal` Section 15):**
   - Added `gemm_q5_k_sg64`, `gemm_q6_k_sg64`, `gemm_q8_0_sg64`, and `gemm_q4_k_sg64` (`BM=32, BN=64, BK=32`, 8 SIMDgroups = 256 threads/TG, `SG64_STRIDE=36`, `maxTotalThreadsPerThreadgroup=1024`, exact `0.00e+00` diff vs `sg32`).
   - Doubles weight reuse over `sg32` for `B >= 32` (`M >= 2048`, or `B >= 64 && M >= 256`), and routes `hc_down_inject` (`B >= 32`) and `shexp_gate/up` (`B >= 32`) through tensor-core `sg32`/`sg64` + `swiglu_vec` instead of scalar `B_TILE=7` loops.

4. **`MALM_MAX_BATCH = 256` + Zero-Atomic `sg8` Grouped MoE Prefill (`B = 64..256`):**
   - Raised prefill chunk size `64 → 256` (`4×` fewer command-buffer submits and `4×` better weight reuse across long prompts).
   - Added `moe_group_b256`, `moe_gate_up_iq4_xs_sg8_grouped`, `moe_down_q4_k_noatomic_grouped` (writing `[B*8, 2048]` `b_moe_h_down` with **zero FP32 atomics**), and `moe_reduce_top8_batch`.
   - Memory footprint: `20,185 MiB / 21,845 MiB` working set (`1.66 GiB` headroom on 32 GB M2 Max).

---

## Isolated GPU Kernel Microbenchmarks (Apple M2 Max, Matched Clocks)

| Kernel / Workload | Baseline (Sprint H) | Sprint I | Speedup | Max Rel Diff |
| --- | ---: | ---: | ---: | ---: |
| `30× Q5_K [2048, 12288]` (`B=64`) | `21.69 ms` (`sg32`) | **`17.90 ms`** (`sg64`) | **1.21× (`-17.5%`)** | `0.00e+00` |
| `30× Q5_K sg8` (`B=5 / 6 / 7`) | `5.06 ms` (`B=5`) | **`5.05 / 5.08 ms`** (`B=6 / 7`) | **+0.00 ms** for `K=5..6` | exact |
| `40× Q6_K sg8` (`B=5 / 6 / 7`) | `4.32 ms` (`B=5`) | **`4.39 / 4.38 ms`** (`B=6 / 7`) | **+0.06 ms** for `K=5..6` | exact |
| `40× MoE IQ4_XS + Q4_K` (`B=64`) | `moe_batch` | `sg8` grouped no-atomic | **1.20×–1.28×** (`GU` 1.27–1.40×, `DN` 1.10–1.15×) | exact |
| `40× MoE IQ4_XS + Q4_K` (`B=128`) | `moe_batch` | `sg8` grouped no-atomic | **1.16×–1.20×** (`GU` 1.22–1.26×, `DN` 1.06–1.13×) | exact |
| `40× MoE IQ4_XS + Q4_K` (`B=256`) | `441.5 ms` (`moe_batch`) | **`315.9 ms`** (`sg8` grouped no-atomic) | **1.40×** (`GU` **1.62×**, `DN` **1.16×**) | exact |
| Post-verify `blk.40` KV catch-up (`acc=6/6`) | `9.00 ms` (6× serial) | **`1.62–2.34 ms`** (1× batched) | **~4.5×** | exact |

---

## End-to-End Verification (`target/malm-release`)

All checks (`just check`: 0 lint; `just test`: 13/13 passed) and golden outputs verified **100% bit-exact**:

| Benchmark | Result (Under 60W PD ~2.5× Clamp) | Unclamped Projection | Exactness / Notes |
| --- | --- | --- | --- |
| `code_add` (64 tok, `K=1..6`) | `53 tok/s` (`1206 ms`), peak round `71.8 tok/s`, **`mtp=94% (50/53)`** | **`~135–140 tok/s`** (peak `~195–208 tok/s` on `acc=6/6`) | 100% verbatim golden; six `acc=6/6` (7 tok/pass) bursts |
| `norway_raw` (32 tok) | `30 tok/s`, `mtp=50% (15/30)` | `~75 tok/s` | 100% verbatim golden (`Oslo, a city of 673,469...`) |
| `tg128` (128 tok prose) | `24 tok/s`, **`mtp=60% (62/102)`** | `~85–90 tok/s` | 100% verbatim golden through token 128 |
| `pp512 + tg16` (`B=256` chunks) | Chunk 0 `gpu=1177.7 ms`, `B=1` `gpu=32.6 ms`, `mtp=100% (12/12)` | **`~480–513 tok/s` prefill** (scaled by `32.6/13.8 = 2.36×` clamp vs `319 tok/s` Sprint F) | 100% verbatim golden (`The quick brown fox...`) |
| HTTP `rust_fib` (160 tok) | `80.6%` MTP acceptance, 0 errors | `~140+ tok/s` | Clean iterative Rust `fibonacci` + unit tests |
| HTTP Multi-turn `Thinking: Off` | `[PREFIX] total=141 cached=113 new=28` (`333 tok/s` eff. prefill) | `~800+ tok/s` eff. prefill | Exact live prefix cache hit |
| HTTP Multi-turn `Thinking: High` | `[PREFIX] total=68 cached=48 new=20` (`309 tok/s` eff. prefill, `83.3%` MTP) | `~750+ tok/s` eff. prefill | Exact checkpoint prefix cache hit (`17*23=391`, `+9=400`) |
| HTTP `temp=0.7` (`K=1..6`) | Coherent haiku, 0 errors | — | Exact Leviathan rejection sampling with `K=1..6` |
| Metal Allocation (`/v1/stats`) | **`20,185 MiB / 21,845 MiB`** | `1.66 GiB` free headroom | Zero OOM / zero `cb.error` |
