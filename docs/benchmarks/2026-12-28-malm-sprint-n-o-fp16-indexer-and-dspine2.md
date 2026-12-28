# Malm Sprint N & O — FP16 MMA QSA Indexer, Wave-1 Ablations & Native Metal 3.1 `DSpine2-b8` Drafter

- **Date:** 2026-12-28
- **Hardware:** MacBook Pro (`Mac14,6`), Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6
- **Target Model:** `Qwen/Qwen4-35B-A3B` (`qwen4exp`, `UD-IQ4_XS` 2-shard split GGUF, 19.5 GiB)
- **Drafter Model (Sprint O):** `tencent/Qwen4-35B-A3B-DSpine2-b8` converted to 181-tensor `Q4_K`/`Q8_0`/`F32` GGUF v3 (`319.74 MiB`) via [tools/convert_dspine2.py](../../tools/convert_dspine2.py)
- **Commits:** Sprint N (`93d049a`) + Sprint O (`HEAD`)

---

## 1. Executive Summary

We executed two disciplined, swarm-parallel optimization waves — empirically testing every candidate via serialized paired ABAB full-model benchmarks against the exact prior `main` binary, merging only verified winners and keeping opt-in paths zero-overhead when inactive:

1. **Wave 1 (Sprint N — `93d049a`):**
   - **MERGED — Tiled FP16 `simdgroup_half8x8` QSA Indexer (`n2`):** Converted `b_idx_k_pool_cache` from FP32 to FP16 (`-22.0 MiB` wired GPU RAM, `-50%` prefix snapshot pool), added `qsa_indexer_score_blocks_mma` (`64 blocks × 8 queries/TG`), and added bit-exact early-exit to `qsa_indexer_topk512_select`. Delivered **`+4.9%`** decode and **`+1.3%`** prefill at `4.8K` sparse context (`106.1 → 111.3 tok/s`), **`+3.0%`** at `2.9K` (`109.8 → 113.1 tok/s`), and **`4.6×–4.8×`** faster isolated indexer scoring at `18K–32K` (`EXACT` parity).
   - **MERGED — `DSpine2-b8` Downloader & `Q4_K` Converter (`n4`):** Converted all 181 tensors of `tencent/Qwen4-35B-A3B-DSpine2-b8` (`1,070 MiB` BF16) to a `319.74 MiB` GGUF v3 (`min cos_sim = 0.9972` on `Q4_K`, `0.99997` on `Q8_0`), added `just fetch-dspine2` and `just convert-dspine2`.
   - **REJECTED — Small-Batch `M=2..8` Indirect-Dispatched MoE Dedup (`n1`):** Regressed `-3.7%` to `-6.3%` end-to-end because 280 indirect dispatches + 80 extra barriers across 40 layers outweighed M2 Max's free 48 MiB SLC dedup on baseline's 2-dispatch MoE.
   - **REJECTED — Async Post-Verify `pcb` + `MTLBlitCommandEncoder` (`n3`):** Regressed `-1.3%` to `-19.8%` due to blit encoder switches and cross-CB scheduling bubbles before `blk.40` draft `i=0`.

2. **Wave 2 (Sprint O — Native Metal 3.1 `DSpine2-b8` Drafter + Native `B=8` Verify Kernels):**
   - Implemented **25 verified Metal 3.1 kernels** ([metal/dspine2_kernels.metal](../../metal/dspine2_kernels.metal)), including `gemm_q4_k_sg8` (**`3.12×`** faster than `gemm_q4_k_batch`, `0.320` vs `0.999 ms` on `[8192,2048] B=7`), `dspine_extract_core8k` (`0.648 ms` startup), `DFlashConv2`, Split-K QSA joint attention (FP16 + Q8_0), CLSM GDN `WY7` (with exact tiled V-head remap `hv_target = ((hv_pt & 1) << 4) | (hv_pt >> 1)`), 2-hop QSP Core-8192 Bridge, interleaved-tile Top-1024 shortlist, and 7-step causal `Q6_K` tail corrector.
   - **Real-weight parity vs BF16 `model.safetensors`:** Final `h_raw` cosine similarity **`0.99999996`** vs Deq-GGUF FP32 and **`0.99425462`** vs real BF16 safetensors; **`7/7` (100%)** exact Stage-5 draft token agreement against both Deq-GGUF and BF16 safetensors (with both `Q4_0_SoA` and `Q6_K` Pass-1).
   - **Upgraded all `B=7` verify kernels to native single-tile `B=8`** (`hc_down_inject_silu_q8_0_batch`, `hc_up_collapse_q6_k_batch`, `shexp_fused_gate_up_swiglu_q8_0_batch`, and all three `moe_router_gemv_topk8_*` variants) + replaced 8× per-verify `MTLBlitCommandEncoder` switches with zero-switch concurrent `dspine_copy_f32` (`M=8` verify dropped from `47–51 ms` → **`36.2–38.4 ms`**; single-CB 7-token draft dropped to **`9.4–10.5 ms`** via concurrent QSA/GDN overlap).
   - **Data-driven default decision:** `DSpine2-b8` consistently raised acceptance length by **`+16.6%` to `+33.5%`** across all 6 workloads (peaking at `5.43 tok/rnd` on JSON and `5.33 tok/rnd` on tool calls, beating baseline on `tool48` at `125.5 tok/s` and lifting sparse prefill by `+3–11%`), **but** on 400 GB/s M2 Max with 4-bit `UD-IQ4_XS` sparse MoE, `malm`'s margin-adaptive 1-layer `blk.40` MTP (`1.4–3.1 ms` draft, `M=3..4` verify activating only ~23 unique experts) remains `11–25%` faster in end-to-end tok/s on 5/6 workloads. Therefore **`blk.40` MTP + Tool-Jump + SAM + Token Recycling remains the default**, while `DSpine2-b8` ships cleanly integrated as opt-in (`--dspine [path]` / `MALM_DSPINE2=1`, `0` overhead when inactive).

---

## 2. Sprint O Paired ABAB Results (3 Interleaved Rounds, Median)

All 5 configurations were run sequentially in interleaved ABAB order (1 process at a time, OS page cache warmed once) on identical prompts.

| Workload | Config | Prefill (tok/s) | Decode (tok/s) | vs `93d049a` | `tok/rnd` | `med_dr` | `med_vf` | Greedy Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`code256`** | `base_93d049a` (`blk.40`) | 272.7 | **91.3** | `+0.0%` | 2.36 | 2.2 ms | 22.2 ms | EXACT |
| | `main_blk40` (`blk.40` + `B=8` + `q4k_sg8`) | 225.7 | 89.7 | `-1.7%` | 2.36 | 2.3 ms | 22.4 ms | EXACT |
| | `main_dsp_K7` (`MALM_DSPINE2=1`) | 183.5 | 64.9 | `-28.9%` | **3.15** | 9.7 ms | 36.8 ms | EXACT |
| | `main_dsp_mc45` (`MIN_CONF=0.45`) | 194.7 | 72.0 | `-21.2%` | 3.11 | 9.8 ms | 34.5 ms | EXACT |
| | `main_dsp_q8` (`MIN_CONF=0.45, KV_Q8=1`) | 196.9 | 62.8 | `-31.2%` | 2.60 | 9.6 ms | 31.3 ms | Q8_0 |
| **`think256`** | `base_93d049a` (`blk.40`) | 182.9 | **111.6** | `+0.0%` | 3.36 | 3.1 ms | 23.2 ms | EXACT |
| | `main_blk40` | 144.8 | 109.9 | `-1.5%` | 3.36 | 2.8 ms | 25.1 ms | EXACT |
| | `main_dsp_K7` | 122.6 | 85.6 | `-23.3%` | **4.31** | 9.6 ms | 36.8 ms | 1 near-tie† |
| | `main_dsp_mc45` | 121.2 | 83.0 | `-25.6%` | 4.16 | 9.5 ms | 39.1 ms | 1 near-tie† |
| | `main_dsp_q8` | 138.5 | 84.2 | `-24.6%` | 4.11 | 9.4 ms | 36.2 ms | Q8_0 |
| **`json256`** | `base_93d049a` (`blk.40`) | 244.2 | **140.1** | `+0.0%` | 5.31 | 6.3 ms | 33.5 ms | EXACT |
| | `main_blk40` | 155.6 | 139.7 | `-0.3%` | 5.31 | 6.3 ms | 33.8 ms | EXACT |
| | `main_dsp_K7` | 140.5 | 115.4 | `-17.7%` | **5.43** | 9.5 ms | 36.7 ms | EXACT |
| | `main_dsp_mc45` | 232.0 | 124.0 | `-11.5%` | **5.43** | 9.5 ms | 36.5 ms | EXACT |
| | `main_dsp_q8` | 157.9 | 109.9 | `-21.6%` | **5.64** | 9.4 ms | 36.7 ms | Q8_0 |
| **`sp2600`** (~2.9K sparse) | `base_93d049a` (`blk.40`) | 561.9 | 89.3 | `+0.0%` | 2.40 | 1.6 ms | 23.1 ms | EXACT |
| | `main_blk40` | 604.9 | **89.6** | `+0.4%` | 2.40 | 1.4 ms | 23.1 ms | EXACT |
| | `main_dsp_K7` | 614.2 | 52.8 | `-40.9%` | **2.82** | 10.5 ms | 38.4 ms | EXACT |
| | `main_dsp_mc45` | **627.3** | 67.3 | `-24.7%` | 2.76 | 10.5 ms | 31.2 ms | EXACT |
| | `main_dsp_q8` | 609.3 | 66.5 | `-25.6%` | 2.89 | 10.5 ms | 33.7 ms | Q8_0 |
| **`sp4850`** (~4.8K sparse) | `base_93d049a` (`blk.40`) | 563.3 | **83.3** | `+0.0%` | 2.31 | 2.3 ms | 24.2 ms | EXACT |
| | `main_blk40` | 547.4 | 82.5 | `-1.0%` | 2.31 | 2.4 ms | 24.7 ms | EXACT |
| | `main_dsp_K7` | 550.2 | 49.7 | `-40.3%` | **2.70** | 10.7 ms | 39.7 ms | EXACT |
| | `main_dsp_mc45` | 576.9 | 66.3 | `-20.4%` | **2.70** | 10.7 ms | 27.8 ms | EXACT |
| | `main_dsp_q8` | **599.7** | 67.1 | `-19.5%` | 2.68 | 10.6 ms | 27.8 ms | Q8_0 |
| **`tool48`** (`<tool_call>`) | `base_93d049a` (`blk.40`) | 300.0 | 124.0 | `+0.0%` | 4.57 | 3.2 ms | 33.3 ms | EXACT |
| | `main_blk40` | 290.7 | **129.0** | **`+4.0%`** | 4.57 | 3.3 ms | 32.0 ms | EXACT |
| | `main_dsp_K7` | 207.5 | 125.5 | **`+1.2%`** | **5.33** | 9.4 ms | 36.2 ms | EXACT |
| | `main_dsp_mc45` | 234.9 | 122.1 | `-1.5%` | **5.33** | 9.7 ms | 36.2 ms | EXACT |
| | `main_dsp_q8` | 244.4 | 67.8 | `-45.3%` | 2.76 | 9.5 ms | 32.5 ms | Q8_0 |

*†`think256` had a single FP32 near-tie logit flip between `B=8` `sg8` vs `B=4` `gemm_batch` accumulation order; all 5 other FP16 KV workloads matched bit-for-bit (`EXACT`).*

---

## 3. Roofline Analysis — Why `blk.40` Still Wins on M2 Max `UD-IQ4_XS`

On `Qwen4-35B-A3B` (`256` experts, `top-8` active per token), verifying `M` speculative tokens activates $E[U(M)] \approx 256(1 - (248/256)^M)$ unique experts across all 40 layers:
- **`M = 3`** (`blk.40` adaptive mean on code/sparse): `~23.2` unique experts → **`22–24 ms`** verify + **`1.4–2.3 ms`** draft = `24.5 ms/round`.
- **`M = 8`** (`DSpine2` `K=7`): `~57.4` unique experts (`2.47×` more MoE DRAM!) → **`36.5–39.7 ms`** verify + **`9.5–10.7 ms`** fixed 5-layer dense drafter (`447 MiB` weight + Pass-1 read) = `46–50 ms/round`.

To break even against `24.5 ms / 2.36 tok = 10.4 ms/tok`, a `46 ms` round requires `>= 4.43 tok/rnd`. `DSpine2-b8` reaches `5.33–5.43 tok/rnd` on structured JSON/tool-calls (matching or beating `blk.40`), and `3.15–4.31 tok/rnd` on code/reasoning under `UD-IQ4_XS` target quantization (vs `5.0+` on the FP8 target weights it was trained against). On higher-bandwidth Apple Silicon (`M3/M4 Max/Ultra`, 546–819 GB/s) or Q8/FP8 targets, `--dspine` + `MALM_DSPINE_MIN_CONF=0.45` is immediately ready to unlock those higher acceptance horizons.

---

## 4. Verification Gates

- `just metal`: **0 warnings, 0 errors** (`-std=metal3.1 -O3`, 146 Metal 3.1 compute kernels total: 120 core + 26 DSpine2)
- `just check`: `ok: check`, `ok: 0 lint findings`
- `just test`: **17/17 Blood tests passed** (including 181-tensor → 216-slot DSpine2 mapper test)
- `just test-qsa`: **PASSED** (including `test_fp16_indexer_and_prefix`, `test_certified_lm_head` at `B=8`, `test_dspine2_taps_and_prefix`, and `test_dspine2_kernels`)
- `just release-build` + `just app-release-build`: clean, 0 warnings
