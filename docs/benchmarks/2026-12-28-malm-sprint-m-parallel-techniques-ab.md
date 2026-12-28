# Sprint M — Parallel A/B Evaluation & Integration of Surveyed LLM Engine Techniques

- **Date:** 2026-12-28
- **Hardware:** MacBook Pro (`Mac14,6`), Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s, 48 MiB SLC), macOS 15.6
- **Model:** `Qwen/Qwen4-35B-A3B` (`UD-IQ4_XS` 2-shard split GGUF + embedded `blk.40` MTP)
- **Baseline:** commit `a119470` / `e7b1d94` (`main` prior to Sprint M)
- **Methodology:** 8 isolated detached git worktrees implemented candidate techniques from [docs/research/04-100-llm-engines-survey-and-missed-techniques.md](../research/04-100-llm-engines-survey-and-missed-techniques.md), verified each with synthetic isolated GPU/CPU microbenchmarks (`< 50 MiB` GPU RAM), then serialized full-model **paired ABAB** benchmarks (interleaved `baseline`, `candidate`, `baseline`, `candidate` to eliminate M2 Max thermal drift). Only empirically proven wins were merged onto `main`.

---

## 1. Combined Sprint M Results vs Baseline `a119470` (3-Round Paired ABAB)

All default runs use lossless FP16 KV cache, certified 248K exact greedy LM head, FMA-rearranged dequantization, 64-TG cooperative fused MoE router, ReplaySSM single-`S` GDN (`-60 MiB`), $O(1)$ SAM + Token Recycling, zero-dep `<tool_call>` jump-forward drafter, `MTLBinaryArchive` PSO disk cache, incremental delta-copy prefix cache, and ARM64 NEON LFU-LRU Engram paging.

| Workload | Baseline `a119470` | Sprint M (Default) | Decode Delta | Prefill Delta | MTP Acceptance | Output Parity |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`code128`** (128 tok Python) | `88.9 tok/s` *(warm `101.8`)* | **`90.0 tok/s`** *(warm **`109.2`**)* | **`+1.2%`** *(warm **`+7.2%`**)* | first-CB page-in* | `73% → 75%` | **EXACT** |
| **`prose128`** (128 tok technical prose) | `74.1 tok/s` *(warm `83.9`)* | **`84.2 tok/s`** *(warm **`90.9`**)* | **`+13.6%`** *(warm **`+8.3%`**)* | first-CB page-in* | `65% → 62%` | 1-ULP FMA tie |
| **`sp2600`** (2,600-tok sparse prefill + 64-tok decode) | `97.0 tok/s` dec / `545.4 tok/s` pre | **`105.8 tok/s` dec / `562.9 tok/s` pre** | **`+9.1%`** | **`+3.2%`** | `77% → 80%` | **EXACT** |
| **`tool48`** (live Qwen4 `<tool_call>` XML) | `131.2 tok/s` *(warm `133.3`)* | **`144.5 tok/s`** *(warm **`152.1`**)* | **`+10.1%`** *(warm **`+14.0%`**)* | first-CB page-in* | **`87% → 96%`** | **EXACT** |
| **`sp2600` (`MALM_KV_Q8=1` opt-in)** | `106.0 tok/s` dec / `586.8 tok/s` pre | **`117.8 tok/s` dec / `607.6 tok/s` pre** | **`+11.0%`** | **`+3.5%`** | `77% → 83%` | Q8 KV (`-330 MiB`) |

*\*First-CB driver note: On a cold single-shot CLI process with a 30-token prompt, `MALM_GPU_TIME=1` confirmed GPU compute is identical (`129.6 ms` vs `129.8 ms`); the short-prompt prefill delta is one-time macOS Metal driver page-in (`overhead = 68–129 ms`), which does not recur in `malm serve`.*

### Live `<tool_call>` Jump-Forward Trace (`MALM_SPEC_PROFILE=1`)
```text
[SPEC pos=106 src=TOOL_JUMP K=3 m0=99.00 acc=3/3 samL=0 rec=0] draft=0.39ms verify=27.56ms post=1.00ms total=28.95ms (138.2 tok/s)
[SPEC pos=133 src=TOOL_JUMP K=5 m0=99.00 acc=5/5 samL=0 rec=0] draft=0.08ms verify=31.51ms post=1.01ms total=32.60ms (184.0 tok/s)
```
Zero GPU draft FLOPs (`0.08–0.39 ms` vs `~3–6 ms` serial `blk.40`), `100%` acceptance (`3/3` and `5/5`), bit-exact output.

---

## 2. Per-Worker Empirical Scorecard (All 8 Isolated Worktrees)

| Worker | Techniques Tested | Isolated Microbench | Standalone Full-Model ABAB | Decision |
| :--- | :--- | :--- | :--- | :---: |
| **`w1_dequant_router`** | FMA-rearranged `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` (`flash-moe`) + 64-TG cooperative fused MoE router (`sinter`/`inferrax`) | `gemv_q6_k` **`+26.3%`**, `moe_iq4xs` **`+11.4%`**, `moe_down_q4k` **`+9.7%`**, 40L router `id_err=0` | `code128` **`+3.1%`** (EXACT), `prose128` **`+1.4%`**, prefill **`+10.4%`** | **MERGED** |
| **`w2_draft_slc`** | `MALM_DRAFT_VOCAB_N=32768/24576` SLC shortlist + GPU-chained multi-step drafting (`MALM_DRAFT_GPU_BATCH=2..4`) | Isolated `gemv_q4_0_soa` `3×` faster (`424 GB/s` SLC) | 32K/24K: **`-10.8%` to `-20.1%`** (Qwen4 vocab is NOT frequency-sorted; prose MTP crashed `65% → 54%`). 82K GPU-batch `2/3/4`: **`-0.5%` to `-2.9%`** | **REJECTED** |
| **`w3_certified_lm`** | 100% GPU-resident Certified Two-Stage Exact 248K LM Head (unified mid-riser `Q4_0` SoA sketch + Cauchy–Schwarz pruning + indirect `Q6_K`) | **`1.87×`** (`B=1`), **`2.34×`** (`B=2`), **`1.62×`** (`B=7`), `122/122` exact argmax | `code128` **`+2.9%`** (EXACT), `prose128` **`+4.6%`** (EXACT) | **MERGED** |
| **`w4_gdn_replay`** | ReplaySSM single-`S` non-mutating GDN verify (`-60 MiB`) + fused `conv1d+silu+l2norm` + parallel `B>=16` conv1d + 8-row ILP recurrence | **`1.84×`** `B=256` (`-11.4 ms`/chunk), **`1.42×`** `B=7` verify, `-60 MiB` RAM | `code128` **`+1.4%`** (EXACT), `sp2600` **`+12.0%`** dec / **`+2.0%`** pre (EXACT) *(after fixing `hc_up_collapse_q6_k` typo)* | **MERGED** |
| **`w5_sam_recycle`** | Header-only `metal/sam_draft.h` $O(1)$ Dynamic Suffix Automaton (`3.75 MiB`) + `<0.75 MiB` Bigram Token Recycling | **`11.6 ns`** vs `10.35 µs` at 32K (**`892×` faster** than linear 8-gram PLD) | Zero-regression host drop-in (`MALM_TOKEN_RECYCLE=1`, `MALM_SAM_MIN_LEN=8`) | **MERGED** |
| **`w6_kv_quant_archive`** | Persistent `MTLBinaryArchive` PSO disk cache + block-32 `Q8_0` QSA KV cache (`-330 MiB` wired GPU RAM, `-46.9%` prefix snapshots) | `MTLBinaryArchive`: **`9.36 ms`** warm; `Q8_0` attn: **`2.97×`** (`B=1`), **`2.87×`** (`B=7`) | `MTLBinaryArchive` always-on. `Q8_0` KV: `+6.2%` `code128` & `+11.0%` `sp2600`, but `-4.5%` on `prose128` (MTP `65% → 53%`) → made **opt-in via `MALM_KV_Q8=1`**, keeping lossless FP16 KV default | **MERGED** *(PSO default, `Q8_0` opt-in)* |
| **`w7_dspine_grammar`** | Zero-dep 14-state Qwen4 `<tool_call>` XML FSM jump-forward drafter + Blood BPE schema packer + `llguidance`/`Tencent/DSpine2` audit | **`49.2 ns`** `K=6` hit (`134,000×` faster than `blk.40`), **`0.31 ns`** non-structural reject | `<tool_call>` **`+10.1%` to `+14.0%`** (`131 → 152 tok/s`, EXACT, `100%` jump acceptance). DSpine2: **BF16 NO-GO** (`1,070 MiB`), **Q4_K Conditional GO Phase-2** (`361 MiB`, `2.67 → 4.24` tok/pass) | **MERGED** *(Tool-Jump)* |
| **`w8_engram_prefix`** | Incremental delta-copy prefix cache (`cap`-rounded per-layer arrays) + ARM64 NEON `vqtbl1q_s8` Engram dequant + scan-resistant LFU-LRU | Prefix save: **`6.6×–8.0×` faster** (`80×–247×` less memcpy); NEON: **`3.27×`** (0 bit diffs); LFU-LRU: **`0% → 85.4%`** hot survival after 18K scan; 0 TSan/ASan issues | Neutral on single-turn cold CLI, major multi-turn `pi`/`opencode` & 18K prefill cache-retention win | **MERGED** |

---

## 3. Memory Footprint Summary (`--ctx 32768`, 32 GB M2 Max)

- **Default mode (lossless FP16 KV):** `-60.0 MiB` (`w4` single `b_gdn_S`) `+ 179.5 MiB` (`w3` unified 248K `Q4_0` SoA sketch) = `+119.5 MiB` net (`~20.83 GiB` / `21.85 GiB` recommended max, `>1.0 GiB` wired headroom).
- **Compact mode (`MALM_KV_Q8=1`):** `-330.0 MiB` (`w6` `Q8_0` KV cache) `- 60.0 MiB` (`w4`) `+ 179.5 MiB` (`w3`) = **`-210.5 MiB` net wired Metal GPU RAM saved** (`~20.50 GiB`, `>1.34 GiB` wired headroom, `-46.9%` prefix cache snapshots).

---

## 4. Verification Gates

All verification gates passed on the final merged tree:
- `just check`: `ok: check`, `ok: 0 lint findings`
- `just test`: **`16/16`** Blood unit tests passed (including `qwen4 tool jump hint packer`)
- `just test-qsa`: Passed MTP pending row, FP16 + `Q8_0` QSA kvstore & attention (59 `(seq, B)` cases), incremental delta-copy `Q8_0` prefix cache, `MTLBinaryArchive` cold/warm/corrupt recovery, ReplaySSM GDN verify/commit/fusions (`B=1, 7, 24`, `m=0..6`), 14-state `<tool_call>` FSM, and 248K Certified Two-Stage Exact LM Head (`B=1..7`, ties, overflow fallback, shortlist reuse)
- `just release-build` & `just app-release-build`: Zero compiler warnings, bundled `dist/Malm.app`
