# Sprint Q1–Q3 & Matched Competitive Leaderboard (`Apple M2 Max · 32 GB`)

**Date:** 2026-12-28  
**Hardware:** MacBook Pro (`Mac14,6`), Apple M2 Max (12-core CPU, 38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6 (`24G84`), stock `iogpu.wired_limit_mb=0` (`recommendedMaxWorkingSetSize = 21,845 MiB`).  
**Model:** `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` 2-shard split GGUF (`19.5 GiB` weights + `20.5B` NVMe-paged Engram PLE), identical files on disk for every tested engine.  
**Context:** `--ctx 24576` (Malm) / `--ctx-size 24576 -ngl 999 -fa on -np 1 --reasoning-budget 0` (`llama-server 1.2.0`, build 13368, commit `7b923e60a`).  
**Benchmark suite:** Gorilla Alloy's 6 short prompts (`prose`, `code`, `json`, `edit`, `math`, `sql`) + 4K (`~3,919` tok) and 18K (`~17,563` tok) cold real-code prompts (`probes/sprint_p/bench_leaderboard.py`), greedy (`temperature=0`), thinking off, strictly **one** heavy Metal process at a time, verified `0%` GPU idle (`IOAccelerator`) before each run.

---

## 1. Matched Head-to-Head Leaderboard (Same Mac, Same OS, Same `UD-IQ4_XS` GGUF)

| Engine & Configuration | Gorilla-6 Mean Decode | `prose` | `code` | `json` | `edit` | `math` | `sql` | **4K Cold Prefill** | **18K Cold Prefill** | **4K Decode** | **18K Decode** | Peak RSS / Metal MiB | Swap Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Malm (`--dflash` adaptive `K∈[1..7]`)** | **118.3 tok/s** (**2.24×**) | **77.0** | **118.9** | **123.3** | **145.1** | 124.5 | **120.7** | 680.2 *(peak 763.5)* | 685.7 *(peak 692.6)* | 76.0 | 84.3 | 512 / 20,933 MiB | **−40 MiB** |
| **Malm (`blk.40` MTP default)** | **109.9–116.1 tok/s** (**2.08–2.19×**) | 66.1–76.9 | 82.7–115.9 | 118.2–129.8 | 138.5 | **135.2** | 118.8 | **746.0** | **745.6** | **98.0** | **96.8–101.9** | 482 / 20,688 MiB | **−128 MiB** |
| **Malm (Speculation OFF, `MALM_MTP_K=0`)** | **80.5 tok/s** (**1.52×**) | **81.2** | 80.8 | 80.6 | 80.0 | 80.7 | 79.4 | **797.8–800.1** (**1.31×**) | **790.5** (**1.30×**) | 75.9 | 75.2 | — / 20,688 MiB | +853 MiB *(cold)* |
| `llama-server 1.2.0` (Speculation OFF) | 52.9 tok/s *(1.00×)* | 54.2 | 51.2 | 51.8 | 52.9 | 53.6 | 53.9 | 610.7 *(1.00×)* | 610.0 *(1.00×)* | 50.6 | 46.0 | 19,671 MiB | +522 MiB |
| `llama-server 1.2.0` (`--spec-type draft-mtp`) | 39.4 tok/s *(0.74×)* | 25.2 | 39.8 | 39.5 | 47.5 | 44.5 | 39.8 | 549.3 | 548.3 | 28.7 | 30.1 | 20,219 MiB | **+735 MiB** |

> **Notes on host conditions:** All 5 runs executed sequentially on a live developer Mac (`load avg 4.6–12.0`, `~6.5–7.8 GiB` baseline swap from background IDE/Swift builds). Malm's `AGXG14XFamilyCommandQueue setGPUPriority:0` keeps `kern` wait `<0.15 ms` and zero swap growth across both speculative configs (`−128 MiB` and `−40 MiB` swap delta), whereas `llama-server --spec-type draft-mtp` pushed host RSS to `20,219 MiB` and spilled `+735 MiB` into swap.

### Key Matched Takeaways

1. **Pure Non-Speculative Engine Speed:** With speculation completely off (`MALM_MTP_K=0`), Malm runs **`80.5 tok/s`** Gorilla-6 mean decode (**`1.52×`** `llama-server 1.2.0`'s `52.9 tok/s`), **`797.8–800.1 tok/s`** 4K cold prefill (**`1.31×`** `llama-server`'s `610.7 tok/s`), and **`790.5 tok/s`** 18K cold prefill (**`1.30×`** `llama-server`'s `610.0 tok/s`).
2. **DFlash2 Parallel Block Diffusion Drafter (`--dflash`):** Reaches **`118.3 tok/s`** Gorilla-6 mean decode (**`2.24×`** `llama-server` spec-off, **`3.00×`** `llama-server draft-mtp`), beating `blk.40` MTP on 5 of 6 Gorilla prompts (`prose 77.0`, `code 118.9`, `json 123.3`, `edit 145.1`, `sql 120.7`), with **`199.5 tok/s`** full `7/7`-accept bursts and **`0.00 ms`** post-verify overhead on full accept.
3. **Long-Context 18K Decode (`blk.40` MTP):** Sustains **`96.8–101.9 tok/s`** at 18K context (**`2.10×–2.22×`** `llama-server 1.2.0`'s `46.0 tok/s`) with exact FP16 QSA KV cache and zero swap pressure.

---

## 2. Context vs Published External M2 Max Reports (Different Machines / Quants / macOS Versions)

External figures are NOT matched-machine runs; hardware RAM (`32 GB` vs `64/96 GB`), quantization (`oQ4e`/`oQ4h`/MLX 4-bit/modified `UD-Q4_K_M` vs `UD-IQ4_XS`), macOS (`26.4+` vs `15.6`), and prompts differ:

| Engine | Hardware / Quant (Reported) | Decode tok/s | Prefill tok/s |
| --- | --- | ---: | ---: |
| **Malm (`--dflash` / `blk.40` MTP)** | **M2 Max 38c, 32 GB, macOS 15.6, `UD-IQ4_XS`** | **118.3 mean (145–199 peak); 97–102 @ 18K** | **746–800 @ 4K; 746–791 @ 18K** |
| Splash-M1 1.8.2 *(external)* | M2 Max 64 GB, macOS 26.4+, modified `UD-Q4_K_M` | 115 avg (21 turns); 236 peak | 1,003 @ 18.6K |
| Splash-M1 *(Reddit anecdotal)* | M2 Max 32 GB, MLX 4-bit | ~96–100 median; 177 peak | — |
| oMLX *(external)* | M2 Max 30c, 32 GB, `oQ4h` | 63–82 multi-task mean | — |
| oMLX *(external)* | M2 Max 38c, 64 GB, `oQ4e` | 85.3 @ 4K; 99.2 @ 32K | 1,210 @ 4K |
| Strata *(external)* | M2 Max 38c, 96 GB, same `UD-IQ4_XS` | 48.7–53.3 | 898 @ 4K |
| `llama-server 1.2.0` *(matched)* | **Same M2 Max 38c, 32 GB, macOS 15.6, `UD-IQ4_XS`** | **52.9 (spec off) / 39.4 (draft-mtp); 46.0 @ 18K** | **610.7 @ 4K; 610.0 @ 18K** |

---

## 3. Summary of Sprint Q1–Q3 Optimizations Landed

### Sprint Q1 (`9ed021c`) — Prefill `B=512`, BF16 GDN Lazy Fold & Silicon Codegen Wins
- **Prefill `B=512` + `MALM_IDX_RAW_RING=1024` + `ENGRAM_THREADS=12`** with 64 KiB coalesced `pread` runs (oMLX PR #6021), early `on_done` GPU signal before cache insert, and double-buffered chunk-overlapped Engram prefetch (`0 ms` Engram stall on chunk 1+).
- **Splash `half2[256]` pair-table `moe_gate_up_iq4_xs_sg8_grouped`** (`1.68×` at `B=512`, `0.0` diff) + **`moe_down_q4_k_sg32_u4_grouped`** (`BN=32` + `uint4` header + `fma`, `1.47×` at `B=512`, `0.0` diff) + fixed `gemm_q5_k_sg64` back to `10,240 B` TG SRAM (3 TGs/core).
- **BF16 GDN Recurrent State + Lazy Deferred Tape Folding:** Cuts `b_gdn_S` `60 → 30 MiB` (`−30 MiB` GPU RAM) and eliminates all 30 `gdn_recurrence_batch` dispatches from `post` (folds accepted rows in-place at the start of the next verify pass).
- **Disjoint Scratch Buffer Aliasing:** Aliases `b_mtp_eh_cat`, `b_Q_full`, `b_Q_rot`, `b_G_attn`, `b_ple_K` (`−80 MiB` GPU RAM → **`−110 MiB` total** with BF16 GDN, keeping `--ctx 24576` at `20,688 MiB`).
- **Metal/AGX & ARM64 Codegen Fixes:** Full 100% engine `MTLResidencySet`, `AGXG14XFamilyCommandQueue setGPUPriority:0` default (`−3%` decode, `3×` faster cold TTFT under desktop load), `fast::exp2` RoPE across all 15 RoPE sites, `__unsafe_unretained` ARC elimination (`0` retains in `encode_gemv`), cached per-step env toggles, `QOS_CLASS_USER_INTERACTIVE`, ARM64 inline asm greedy `sample_from_logits` (`29.7×`), and 4 KiB-aligned `F_NOCACHE` `vision.m` `pread` (`0%` UBC pollution).

### Sprint Q2 + Q3 (`9294f43`) — QSA FP16-Dot, MoE-Down Trim & Native Metal 3.1 DFlash2
- **QSA GQA-8 FP16-Dot + `half4` Tile V-Accumulation:** Lifts occupancy `640 → 768` (`+50%`) and accelerates causal & sparse QSA attention `1.18×–1.20×` (`67.1 → 55.8 ms` per 512 tokens, `max_diff ≤ 5e-5`).
- **`moe_down_sum_q4_k` 2-Half Register-Trim (`unroll(disable)`):** `1.08×` faster DRAM-cold at locked 1,398 MHz (bit-exact `0.0`).
- **Native Metal 3.1 `incoai/Qwen4-35B-A3B-DFlash2` Parallel Block Diffusion Drafter:**
  - `tools/convert_dflash2.py` converts 790 MB BF16 safetensors → **`201.7 MiB`** `Q4_K`/`Q8_0`/`F32` GGUF v3 (`96,064` narrow-vocab codebooks).
  - Reuses Malm's certified 248K `Q4_0` SoA LM head sketch (**0 MiB extra LM head RAM**), 10 MiB 5-layer sliding-window KV ring, `0.9999997` Metal vs Python parity across all 5 layers, 1-pass TG-cached exact Top-16 + 7-step bilinear candidate selector lattice walk, deferred ring commit (`0.00 ms` post on full accept), and **cost-optimal adaptive verify length `K ∈ [1..7]`** maximizing $E[\text{toks}(k)] / (T_{\text{draft}} + T_{\text{verify}}(k+1))$.

### Reverted / Myth-Busted Experiments (Kept Out of Repo)
- `MTLResourceHazardTrackingModeUntracked`: caused silent race across Layer 0 → PLE `encodeWaitForEvent` encoder boundary and `60–110 ms` kernel wait stalls; reverted to `Tracked`.
- `qsa_fa2` `simdgroup_half8x8` (`BM1/2/4`) for QSA prefill: lower occupancy (`1 TG/core`) and more barriers lost to `qsa_gqa8` FP16-dot (`3 TGs/core`).
- `moe_gate_up_iq4_xs` `BN=32` 256t: idle threads on `cnt ≤ 16` experts + `10.2 KiB` TG SRAM (`3 vs 4 TGs/core`) was `0.72×` vs `BN=16` 128t.
- `gemm_q5_k_b2_1x` / `gemm_q5_k_sg8` at `B=2`: slower than existing `gemm_q5_k_batch` at locked 1,398 MHz.
