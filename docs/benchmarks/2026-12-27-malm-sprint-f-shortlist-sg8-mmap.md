# Benchmark: Malm Sprint F — Zero-Copy `mmap` Slabs, `Q4_0` Shortlist Draft Head, `BN=8` `sg8` Verify & Lossless Speculative Sampling

- **Date:** 2026-12-27
- **Commit:** Sprint F (zero-copy `mmap` + `newBufferWithBytesNoCopy` weight slabs, 82K-row `Q4_0` SoA shortlist draft LM head for `blk.40`, `BM=32, BN=8, BK=32` exact FP32 `simdgroup_float8x8` small-batch verify GEMMs, adaptive `K=1..4` drafting, lossless Leviathan speculative rejection sampling for `temperature > 0`, and Metal command buffer error guarding)
- **Binary SHA-256:** `17914fe96331219f4ff55c5311efe53663b3a4cae5576b7172589bdfa2d82ad8` (`target/malm`)
- **Metallib SHA-256:** `487b1fae9b1ba62dbc35585ad3a888fb2ee22a52e6538da3c95ac11f0be24fed` (`target/malm.metallib`)
- **Toolchain:** `blood 0.0.25`, Apple Metal `32023.864` (`-std=metal3.1 -O3`), Apple Clang `-O3 -fobjc-arc`
- **Hardware:** MacBook Pro `Mac14,6` — Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6 (`24G84`)
- **System State:** `iogpu.wired_limit_mb=0` (`21.33 GiB` default Metal working set), 128–256 MiB 4-way Engram hot cache, `max_ctx=8192`
- **Model & Quant:** `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` (Shard 1 `19,555 MiB` across 5 `<=4 GiB` page-aligned zero-copy `mmap` slabs + `MTLResidencySet`; Shard 2 `10,986 MiB` `IQ4_NL` via 8-thread `F_NOCACHE` `pread`)
- **Baselines Compared Against:**
  - `llama.cpp 1.2.0` ([2026-12-27-llama-cpp-baseline.md](2026-12-27-llama-cpp-baseline.md): `25.89 tok/s` `tg128`, `809 tok/s` `pp512`)
  - Malm Sprint C ([2026-12-27-malm-sprint-c-vectorized.md](2026-12-27-malm-sprint-c-vectorized.md): `69.26 tok/s` `tg128`, `70.2 tok/s` `code_add`, `~72 tok/s` prefill)
  - Malm Sprint D+E ([2026-12-27-malm-sprint-d-e-mtp-prefill.md](2026-12-27-malm-sprint-d-e-mtp-prefill.md): `70.84 tok/s` `tg128`, `96.15 tok/s` `code_add`, `99.38 tok/s` post-`pp512`, `311 tok/s` `pp512`)

## Summary

Sprint F pushes uncontended sustained prose decode (`tg128`) to **83.17 tok/s** (**3.21× faster than `llama.cpp 1.2.0`**), code generation to **109.9–118.2 tok/s** (peaking at **134.2 tok/s** on `4/4` rounds, **4.25–4.57× faster than `llama.cpp 1.2.0`**), and enables lossless speculative decoding for **`temperature > 0`** (**85.4 tok/s**, `71.1%` MTP accept at `temp=0.7`), all with zero-copy `mmap` weight loading (zero anonymous swap pollution) and 100% bit-exact greedy verification.

## Key Optimizations Landed

1. **Zero-Copy File-Backed `mmap` Metal Slabs (`weights.blood`, `metal/bridge.m`):**
   - `malm_metal_buf_mmap_fd` maps Shard 1 with `PROT_READ | PROT_WRITE, MAP_PRIVATE` (clean file-backed COW pages — untouched on disk, accepted by Metal `newBufferWithBytesNoCopy`) in 16 KiB-aligned `<=4 GiB` slabs, backed by `MTLResidencySet` with automatic fallback to `pread` if `mmap` fails.
2. **82K-Row `Q4_0` SoA Shortlist Draft LM Head (`repack_q6k_to_q4_0_shortlist`, `gemv_q4_0_soa`):**
   - Repacks `output.weight` rows `0..81,919` + 128 Qwen4 special tokens (`248,040..248,167`) into a 94.5 MiB SoA `Q4_0` draft table on GPU in `<1 ms` at startup (`MALM_DRAFT_FULL_VOCAB=1` escape hatch).
   - Cuts `blk.40` draft latency **2.1×** (`2.25 ms → 1.05–1.17 ms` for `K=1`, `7.0 ms → 3.2 ms` for `K=3`, `4.2 ms` for `K=4`) with zero loss in acceptance rate and 100% lossless trunk verification.
3. **Small-Batch `simdgroup_float8x8` Verify GEMMs (`gemm_{q5_k,q6_k,q8_0}_sg8`):**
   - Exact FP32 `BM=32, BN=8, BK=32` (`stride=36`, `5.75 KB` TG RAM, `maxT=1024`) tiles unpack each quantized weight block once across `B=3..7` tokens (`Q6_K` at `B>=3`, `Q5_K` at `B>=4`, `Q8_0` at `B>=5`), cutting `B=4` verify from `31.0 ms → 26.6–27.1 ms` and unlocking adaptive `K=1..4` (`B=5` verify in `~32.0 ms`, peaking `134.2 tok/s`!).
   - Empirical A/B (`probes/prof_sg8`) confirmed `moe_batch` (`360 GB/s`) beats `moe_grouped` (`atomic_float`) at all `B=2..64`, so all `B>=2` MoE dispatches stay on `moe_batch`.
4. **Lossless Speculative Rejection Sampling for `temperature > 0` (`qwen4_engine.m`):**
   - Implements Leviathan et al. exact rejection sampling (`min(1, p(x)/q(x))` + residual `norm(max(0, p - q))`) across `K=1..4` drafts, lifting `temperature=0.7` chat decode from `~45 tok/s` to **85.4 tok/s** (`71.1%` MTP acceptance) with exact target distribution equivalence.
5. **GPU Command Buffer Error Guarding (`qwen4_engine.m`, `server.blood`, `main.blood`):**
   - Checks `rcb.error` + non-zero scale sanity on `repack_q6k_to_q4_0_shortlist` (falling back to full `Q6_K` `output.weight` if GPU memory pressure aborts repack) and aborts cleanly on `cb.error` (`0xFFFFFFFFu` sentinel) instead of emitting `token_id = 0` (`"!"`) under multi-process Metal OOM contention.

## Throughput Progression (Uncontended M2 Max)

| Workload | `llama.cpp 1.2.0` | Malm Sprint C | Malm Sprint D+E | **Malm Sprint F** | Speedup vs `llama.cpp` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tg128` sustained prose decode | 25.89 tok/s | 69.26 tok/s | 70.84 tok/s | **83.17 tok/s** (`1,539 ms`, MTP `59%`) | **3.21×** |
| `code_add` Rust code decode | — | 70.20 tok/s | 96.15 tok/s | **109.9 tok/s** (`182 ms`, MTP `92%`) | **4.25×** |
| HTTP Rust `fibonacci` (`temp=0`, `off`) | — | — | — | **118.2 tok/s** (`MTP 90.4%`, peak `134.2 tok/s`) | **4.57×** |
| HTTP `"test"` (`temp=0`, `high`, streaming) | — | — | — | **90.9 tok/s** (`MTP 80.6%`, `ttft 85 ms`) | **3.51×** |
| HTTP `"test"` (`temp=0.7`, `high`, sampled) | — | — | ~45 tok/s (unspec) | **85.4 tok/s** (`MTP 71.1%`, lossless) | **3.30×** |
| `pp512` prompt prefill + `tg16` decode | 809 / — tok/s | ~72 / ~70 tok/s | 311 / 99.4 tok/s | **319.4 tok/s** prefill + **112.7 tok/s** decode (`MTP 100%`) | 0.39× pre / **4.35×** dec |

## Golden Correctness Verification

| Case | Expected | Malm Sprint F Output | Match |
| :--- | :--- | :--- | :---: |
| `norway_raw` | ` Oslo, a city of 673,469 residents (2` | ` Oslo, a city of 673,469 residents (2` | Exact |
| `code_add` | ` a + b\n}\n\nfn main() {\n    let result = add(5, ` | ` a + b\n}\n\nfn main() {\n    let result = add(5, ` | Exact |
| `tg128` | Matches Sprint C & `K=0` verbatim through token 128 | Verbatim match (`83.17 tok/s`) | Exact |
| HTTP `stream=true/false`, `high/low/off`, `temp=0.7`, multi-turn | Coherent reasoning & content, valid SSE & `/v1/stats` | All 4 cases verified cleanly on bundled `malm-engine` | Pass |
| `just check` / `just test` | 0 lint findings, 13/13 tests pass | `ok: 0 lint findings`, `13 passed, 0 failed` | Pass |

## Reproduction Commands

```sh
cd /Users/helge/code/malm
just check && just test && just app-build

S1=models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
S2=models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf

# Ensure no second 20 GiB malm-engine / Malm.app is running simultaneously (32 GB unified RAM)
./target/malm generate "$S1" "$S2" "Write a concise explanation of how Apple Silicon unified memory improves large language model inference performance compared to discrete GPUs:" 128
./target/malm generate "$S1" "$S2" 'fn add(a: i32, b: i32) -> i32 {
    ' 20
```
