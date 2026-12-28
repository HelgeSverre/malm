# Benchmark: Malm Sprint H — Register-Resident 1×-Dequant `Q6_K` (`gemm_q6_k_b5`) & `B_TILE = 5` Verify Kernels

- **Date:** 2026-12-28
- **Commit:** Sprint H (low-register 1×-dequant `gemm_q6_k_b5` for `B=2..5`, `B_TILE=5` single-pass tiling across `hc_down`, `hc_up`, `shexp`, `gemm_f32_batch`, `gemm_bf16_batch`, and `B >= 3` `Q5_K` `sg8` routing)
- **Binary SHA-256:** `f0f4885349e3d75c2cb3390ac3d94c85b15bf13b1bb1e05b92fa2155003d2b9e` (`target/malm`)
- **Metallib SHA-256:** `04bfcf5ffffc098a8371fe24a607115eeab40e0173d4fd5360d72ffb7b959d8e` (`target/malm.metallib`)
- **Toolchain:** `blood 0.0.25`, Apple Metal `32023.864` (`-std=metal3.1 -O3`), Apple Clang `-O3 -fobjc-arc`
- **Hardware:** MacBook Pro `Mac14,6` — Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6 (`24G84`)

## Summary

Per-kernel GPU profiling (`probes/prof_stages`) exposed a sharp `B=4 → B=5` latency cliff caused by `B_TILE=4` kernels reading weights twice for the 5th speculative token (`hc_down` +52%, `hc_up` +61%, `shexp` +43%) plus `B`-times redundant `Q6_K` dequantization in `gemm_q6_k_batch` on `ssm_out`/`qsa_out`. Sprint H eliminates both cliffs with zero TG barriers and 100% bit-exact FP32 accuracy.

## Measured Kernel A/B Wins (`probes/prof_b5` & `probes/prof_b5_v2`, 40-Layer Scaled)

| Kernel / Stage | Batch `B` | Sprint G | **Sprint H** | Delta |
| :--- | :---: | ---: | ---: | ---: |
| `40× Q6_K [4096, 2048]` (`ssm_out` + `qsa_out`) | `B=3` | 2.51 ms | **1.96 ms** (`gemm_q6_k_b5`) | **-22%** |
| `40× Q6_K [4096, 2048]` (`ssm_out` + `qsa_out`) | `B=4` | 3.65 ms | **2.58 ms** (`gemm_q6_k_b5`) | **-29%** |
| `40× Q6_K [4096, 2048]` (`ssm_out` + `qsa_out`) | `B=5` | 4.32 ms | **3.26 ms** (`gemm_q6_k_b5`) | **-25%** |
| `output.weight` `Q6_K [2048, 248320]` | `B=2` | 3.00 ms (`sg8`) | **2.58 ms** (`gemm_q6_k_b5`) | **-14%** |
| `80× HC Down+Inject+SiLU` (`Q8_0`) | `B=5` | 2.54 ms (`B_TILE=4`) | **1.88 ms** (`B_TILE=5`, `maxT=1024`) | **-26%** |
| `80× HC Up+Collapse` (`Q6_K`) | `B=5` | 2.53 ms (`B_TILE=4`) | **1.96 ms** (`B_TILE=5`, `maxT=1024`) | **-23%** |
| `40× Shared Expert Gate+Up+SwiGLU` (`Q8_0`) | `B=5` | +43% over `B=4` | **+3.7% over `B=4`** (`B_TILE=5`) | **~-27%** |
| `40× Q5_K [2048, 12288]` (`qkvz` + `qsa_q`) | `B=3` | 11.41 ms (`batch`) | **10.79 ms** (`sg8`) | **-5.4%** |

## Evaluated & Rejected (Data-Driven Gates)

- **Zero-atomic `moe_gate_up_iq4_xs_dedup_b5`:** Despite `29/40` unique experts and `0.00e+00` error, the shared-expert branch cut occupancy (`maxT=384` vs `1024`), running `9.77 ms` vs `5.39 ms` for `moe_batch` (M2 Max's 48 MB SLC already deduplicates hot experts at full occupancy).
- **`gemm_q5_k_b5` register-resident:** `maxT=384` lost to `gemm_q5_k_sg8` (`maxT=1024`, `6.25 ms` vs `14.36 ms`).
- **Shrinking `Q4_0` shortlist `82K → 65K`:** Trimmed prose `tg128` MTP acceptance (`59% → 56%`), so kept `82,048` rows (`0..81,919` + 128 special tokens).

## Verification

- `just check` (`0 lint findings`), `just test` (`13 passed, 0 failed`), `just app-build` (`dist/Malm.app` bundled cleanly).
- Golden outputs (`code_add`, `tg128`, `norway_raw`) 100% verbatim bit-exact.
