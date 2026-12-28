# Apple M2 Max Binary, Disassembly & Metal 3.1 Codegen Audit

**Date:** 2026-12-28  
**Hardware:** Apple M2 Max (12 CPU cores: 8P + 4E, 32 GiB unified memory, Apple8 / G14S GPU, 32 KiB threadgroup memory, 1024 max threads/TG, SIMD width 32)  
**OS / SDK:** macOS 15.6 (24G84), MacOSX26.2.sdk  
**Audited Artifacts:**
- `/Users/helge/code/malm/target/malm-release` (ARM64 Mach-O, 1,185,929 bytes, 891 functions in `LC_FUNCTION_STARTS`, 237,551 `__text` instructions)
- `/Users/helge/code/malm/target/kernels.air` (346,880 bytes, AIR v2.7 LLVM bitcode)
- `/Users/helge/code/malm/target/malm.metallib` (1,025,896 bytes, 159 compute kernels)
- Inspector probe: `/Users/helge/code/malm/probes/sprint_p/inspect_psos.m`

---

## Executive Summary (Top Findings)

1. **Objective-C ARC & Dynamic `objc_msgSend` Overhead in Hot Metal Encoding Loops (`qwen4_engine.m`):**
   - `package.blood` compiles all 4 C/ObjC sources with `c_flags: ["-O3", "-fobjc-arc"]`.
   - `encode_gemv` (`0x100014154`) is **not inlined** and executes **5× `_objc_retain` + 5× `_objc_release` = 10 atomic ARC calls** on every single call (400+ calls/step at `B=1` → **~4,000+ ARC calls/step** from `encode_gemv` alone).
   - `encode_layer_body_batch` (`0x100018bb8`, called 40×/step) contains **119 `_objc_msgSend` sites, 14 `_objc_retain`, 15 `_objc_release`**, plus 12 calls to `encode_gemv` and 3 calls to `encode_hc_mix` (`2 retain + 2 release`). Across 40 layers, every speculative verify step burns **~1,200–1,400 dynamic `objc_msgSend`** dispatches and **~800–1,600 atomic ARC calls** (~4,500+ ARC calls at `B=1`).
   - **Fix:** Mark hot internal helper parameters `__unsafe_unretained` (or split hot encoding into a `-fno-objc-arc` TU) + cache `MTLComputeCommandEncoder` `IMP` function pointers (`setComputePipelineState:`, `setBuffer:offset:atIndex:`, `setBytes:length:atIndex:`, `dispatchThreadgroups:threadsPerThreadgroup:`, `memoryBarrierWithScope:`).

2. **9× Uncached `getenv()` + up to 7× `atoi()` on Every Speculative Decode Step (`malm_qwen4_spec_step`):**
   - `0x10001e6f0` calls `_getenv` 9 times per step (`MALM_MTP_K`, `MALM_MTP_MARGIN`, `MALM_NO_TOOL_JUMP`, `MALM_NO_PLD`, `MALM_SAM_MIN_LEN`, `MALM_TOKEN_RECYCLE`, `MALM_RECYCLE_MIN_HITS`, `MALM_RECYCLE_MAX`, `MALM_SPEC_PROFILE`), linearly scanning `environ[]` with `strncmp` every step.
   - **Fix:** Parse all env toggles once in `malm_qwen4_create` into engine struct fields.

3. **Metal 3.1 Apple8 GPU Occupancy Cliffs — 42 of 159 Kernels `< 1024` `maxTotalThreadsPerThreadgroup` (6 CRITICAL `< 512`) + Two `> 16 KiB` Threadgroup-Memory Cliffs:**
   - **6 CRITICAL kernels (`< 512`):** `gemm_q5_k_batch` (**384**), `gemm_q4_k_batch` (**448**), `gemv_q4_k` (**448**), `gemv_q5_k` (**448**), `moe_down_sum_q5_k` (**448**), `moe_fused_gate_up_swiglu_q5_k` (**448**).
   - **Root cause:** Preloading **16 `float4`s (64 live 32-bit regs)** of `x`/`h_in` simultaneously across `q1`/`q2` (and `NR=2` rows). Empirical M2 Max silicon test (`/tmp/test_reg2.metal`) confirmed that adding a non-unrolled 2-half loop (`#pragma clang loop unroll(disable)`) immediately lifts `moe_down_sum_q4_k` from **`512 → 768` (+50% occupancy)** and `gemm_q5_k_batch` from **`384 → 448`**.
   - **Threadgroup-memory 1-TG/core cliff (`> 16,384 B` of 32 KiB):** `gemm_q5_k_sg64` allocates **`18,432 B`** (`smW[64*72] + smX[64*72]` for `BK=64`), capping M2 Max residency to **1 TG/core (256 threads = 25% occupancy)** vs `10,240 B` (**3 TGs/core = 75% occupancy**) in `gemm_q4_k_sg64` / `q6_k_sg64` / `q8_0_sg64` (`BK=32`). `dspine_shortlist_stage2` also hits **`17,456 B`** (1 TG/core).
   - **`-Os` vs `-O3` Metal finding:** Compiling with `-Os` lifts 4 kernels directly to `1024` (`gemm_q4_k_sg64` 896→1024, `gemm_q6_k_sg64` 896→1024, `dspine_bridge_top16_gather` 704→1024, `repack_q6k_to_q4_0_full` 640→1024) — confirming aggressive `-O3` unrolling/hoisting is spilling registers.

4. **`build_truncated_dist` (`0x100021e04`): Inline ASM Scan Loop Is Perfect, But Surrounding `expf` Loop Is a Vectorized-Then-Scalarized Spill Disaster:**
   - The raw inline ASM `ldp q0..q7` + `fmaxnm.4s` + `fmaxnmv.4s` loop (`0x100021fcc..0x10002200c`) emits **zero stack spills**.
   - However, clang auto-vectorized the softmax `expf` loop by VF=4×UF=4 (16 lanes) via `ld2.4s`/`fsub.4s`/`fmul.4s`, then scalarized every lane into **21 static `bl _expf` calls** with **32+ `q`-register stack spills & reloads** (`[sp, #0x90]..[sp, #0x170]`), creating a 2,448-byte stack frame and 913 instructions — plus an unnecessary `objc_retain`/`objc_release` on `MalmQwen4Engine *e`.

5. **Blood-Compiled Hot Paths (`tokenizer.blood`, `server.blood`):**
   - `json_escape` (`0x100074240`) runs scalar 1 byte/iter with **2× redundant capacity/bounds checks** per escaped char and re-escapes the constant `model` string on every SSE chunk; SSE chunk formatting (`0x100076354`) runs runtime UTF-8 boundary checks on the compile-time ASCII `"000102...99"` table.
   - `bpe_encode_chunk` is $O(L^2)$ with per-pair heap string interpolation `"${syms[i]} ${syms[i + 1]}"` and full `Vec<str>` deep-clones on every merge; `match_special_at` scans all special tokens at every codepoint.

---

## 1. Build Flags, Toolchains & Binary Layout

### 1.1 Configuration Inspection
- **`package.blood`:**
  ```blood
  c_sources: ["metal/bridge.m", "metal/engram.c", "metal/vision.m", "metal/qwen4_engine.m"]
  include_dirs: ["metal"]
  c_flags: ["-O3", "-fobjc-arc"]
  frameworks: ["Foundation", "Metal", "ImageIO", "CoreGraphics"]
  ```
- **`justfile`:**
  - Metal: `xcrun -sdk macosx metal -std=metal3.1 -O3 -c metal/kernels.metal -o target/kernels.air`
  - Release binary: `BLOOD_CPU=native blood build malm.main --opt 3 --lto thin -o target/malm-release`

### 1.2 Toolchain & Codegen Fingerprinting
| Component | Compiler / Driver | Verified Flags & Codegen Behavior |
|---|---|---|
| C / ObjC (`metal/*.c`, `metal/*.m`) | `/usr/bin/clang` → **Apple clang 21.0.0** (`swift-6.4.4-RELEASE.xctoolchain`, NOT Xcode Clang 17; fingerprinted via `engram_worker_fn`: 751 insns in `malm-release` vs 755 in Clang 21 vs 552 in Xcode Clang 17) | `-O3 -fobjc-arc`. Compiled as **standalone native `.o` files** (NOT `-flto=thin` merged with Blood — confirmed by contiguous TU ranges in `__text`). ARMv8.1+ LSE atomics enabled (`ldaddal` at `0x100003490`). FP16 scalar (`fcvt s, h`) & NEON enabled. **`-ffast-math` NOT enabled** (strict IEEE `fdiv`/`fcmp`/`_expf`). On `engram.c`, Clang 21 emits byte-identical code for default / `-mcpu=apple-m1` / `-mcpu=apple-m2`. |
| Blood (`*.blood`) | `/Users/helge/.blood/default/blood` (`--opt 3 --lto thin`, `BLOOD_CPU=native`) | ThinLTO + `-mcpu=native` (`apple-m2` on M2 Max; Blood defaults to `apple-m1` when `BLOOD_CPU` is unset). Emits 2,464 NEON vector ops, 598 `clz`, 560 `rbit`, 41 `cnt` across `__text`. |
| Metal Shaders (`metal/kernels.metal`) | Apple metal 32023.864 (`metalfe-32023.864`, `-triple air64_v27-apple-macosx15.0.0`) | `-std=metal3.1 -O3`. Driver (`-###`) confirms **`-ffast-math`, `-ffinite-math-only`, `-fmetal-math-fp32-functions=fast`, `-ffp-contract=fast`, `-menable-unsafe-fp-math`, `-freciprocal-math`, `-vectorize-loops`, `-vectorize-slp` are ALL ON by default.** |

### 1.3 `__text` Memory Map (`target/malm-release`)
- `0x100000f00 .. 0x100002668`: `metal/bridge.m` (23 functions)
- `0x100002668 .. 0x1000045dc`: `metal/engram.c` (11 functions)
- `0x1000045dc .. 0x100007230`: `metal/vision.m` (5 functions)
- `0x100007230 .. 0x100030180`: `metal/qwen4_engine.m` + `metal/dspine2_driver.h` (68 functions)
- `0x100030180 .. 0x1000e8df0`: Blood-compiled code & runtime (~784 functions)

---

## 2. ARM64 Disassembly Audit (`target/malm-release`)

### 2.1 `metal/engram.c` (`dequant_iq4_nl_row`, `cache_lookup`, `cache_insert`, `engram_worker_fn`, `malm_engram_fetch_batch_async`)

Overall, **`engram.c` produces very strong ARM64 codegen**, with only minor micro-optimizations left on the table:

1. **`dequant_iq4_nl_row` (inlined in 3 places: `0x100002eec`, `0x1000031d8`, `0x100004094`):**
   - Fully unrolled 4× (4 blocks × 32 floats = 128 floats) with zero branches and clean NEON:
   ```arm64
   100002eec: ldr      h0, [x10]
   100002ef0: fcvt     s0, h0
   100002ef4: ldur     q1, [x10, #0x2]
   100002ef8: movi.16b v6, #0xf
   100002efc: and.16b  v2, v1, v6
   100002f00: ushr.16b v1, v1, #0x4
   100002f04: ldr      q7, [sp, #0x40]       ; reloads kIq4NlI8 LUT from stack (L1 hit)
   100002f08: tbl.16b  v2, { v7 }, v2
   100002f0c: tbl.16b  v1, { v7 }, v1
   100002f10: sshll.8h v3, v2, #0x0
   100002f14: sshll2.8h v2, v2, #0x0
   100002f20: sshll.4s v5, v3, #0x0
   100002f24: scvtf.4s v5, v5
   100002f28: fmul.4s  v5, v5, v0[0]
   ...
   100002f38: stp      q5, q3, [x22]
   ```
   - Minor nit: in `engram_worker_fn`, `v7` (the 16-byte `kIq4NlI8` LUT) is reloaded from `[sp, #0x40]` per row because of intervening `memcpy`/`pread` calls, whereas in `malm_engram_fetch_batch_async` (`0x100003b34`) `v0` stays register-resident across all 16 heads.

2. **`malm_engram_fetch_batch_async` (`0x100003a84`, 693 insns) & `cache_lookup`:**
   - **Zero `udiv` instructions!** Clang fully unrolled `for (int g = 0; g < 8; ++g)` and lowered all 16 prime-vocab moduli (`mixed2 % kHeadVocab[g]`) to exact 64-bit magic-multiplier reciprocals:
   ```arm64
   100003f64: umulh x0, x7, x0
   100003f68: lsr   x0, x0, #23
   100003f74: msub  w0, w0, w30, w7
   100003f80: add   w30, w0, w30
   ```
   - `cache_lookup` is cleanly inlined with 4-way unrolled tag checks (`+0x0`, `+0x50`, `+0xa0`, `+0xf0`) and branchless `bfxil`/`csel` frequency-aging update (`0x100004054..0x100004090`).
   - Minor nit (`0x100004008..0x10000400c`): `cbz x0` (`p->slots == NULL`) and `ldr x11, [x20, #0x18]` (`p->num_sets`) are re-executed on every head inside the 16-head loop because `dst_f32` isn't marked `restrict` (clang cannot prove writes to `dst_f32` don't alias `p->num_sets`). Adding `float * __restrict dst_f32` hoists both out of the loop.

3. **`engram_worker_fn` (`0x100002b98`, 752 insns) & `cache_insert`:**
   - `atomic_fetch_sub_explicit(&p->remaining_workers, 1, memory_order_acq_rel)` cleanly lowers to single-instruction **ARMv8.1 LSE `ldaddal`** (not LL/SC `ldaxr`/`stlxr`):
   ```arm64
   10000348c: mov   w8, #-0x1
   100003490: .long 0xb8e802a8    ; ldaddal w8, w8, [x21]
   100003494: cmp   w8, #0x1
   ```
   - `cache_insert` (`0x1000034cc..0x100003710`) is inlined, unrolls all 4 ways cleanly, and copies the 72-byte row with 4 NEON vector ops + 1 scalar `x11` (`ldr q0`, `ldp q0, q1`, `ldr q2`, `ldr x11` → `stur q` at `+0x8..+0x38`).

---

### 2.2 `build_truncated_dist` (`0x100021e04`, 913 insns, 2,448-byte stack frame)

1. **Inline ASM `ldp q0..q7` + `fmaxnm` Scan Loop — VERIFIED CLEAN:**
   At `0x100021fcc..0x10002200c` (`k >= 2` hot path) and `0x100022204..0x100022244` (`k == 1` clone):
   ```arm64
   100021fcc: ldp       q0, q1, [x10]
   100021fd0: ldp       q2, q3, [x10, #0x20]
   100021fd4: ldp       q4, q5, [x10, #0x40]
   100021fd8: ldp       q6, q7, [x10, #0x60]
   100021fdc: fmaxnm.4s v0, v0, v1
   100021fe0: fmaxnm.4s v2, v2, v3
   100021fe4: fmaxnm.4s v4, v4, v5
   100021fe8: fmaxnm.4s v6, v6, v7
   100021fec: fmaxnm.4s v0, v0, v2
   100021ff0: fmaxnm.4s v4, v4, v6
   100021ff4: fmaxnm.4s v0, v0, v4
   100021ff8: fmaxnmv.4s s0, v0
   100021ffc: fcmp      s0, s16
   100022000: b.gt      0x100022010
   100022004: add       x10, x10, #0x80
   100022008: cmp       x10, x9
   10002200c: b.lo      0x100021fcc
   ```
   **Zero stack spills inside the scan loop!** Processes 128 bytes (32 `float`s) per 17-instruction iteration, saturating M2 Max L2/DRAM bandwidth.

2. **Surrounding Codegen Defects Found:**
   - **Defect A — Vectorized-Then-Scalarized `expf` Spill Explosion (`0x100022724..0x100022a60`):**
     Clang auto-vectorized the softmax loop (`for (i = 0; i < k; ++i) out_probs[i] = expf((top[i].score - max_l) * inv_t)`) at VF=4 × UF=4 = 16 lanes, then scalarized all 16 lanes into **21 static `bl _expf` calls** surrounded by **32+ `q`-register stack spills/reloads**:
     ```arm64
     100022754: fmul.4s v4, v0, v16[0]
     100022758: fmul.4s v0, v1, v16[0]
     10002275c: stp     q0, q4, [sp, #0x140]   ; spill 4 lanes x 2
     100022768: stp     q1, q0, [sp, #0x120]   ; spill 4 lanes x 2
     10002276c: mov     s0, v4[1]
     100022770: bl      _expf                  ; scalar libm call #1
     100022774: str     q0, [sp, #0x100]       ; spill scalar result!
     100022778: ldr     q0, [sp, #0x150]       ; reload lane 0 from stack!
     10002277c: bl      _expf                  ; scalar libm call #2
     100022780: str     q0, [sp, #0xc0]        ; spill again!
     ... (repeats 16x per iteration!)
     ```
     **Fix:** Replace the `expf` loop with an inline 4-wide NEON polynomial `expf4` (no `bl`, no spills, ~5× faster for `k=64..256`), or at minimum `#pragma clang loop vectorize(disable)` (or Accelerate `vvexpf`).
   - **Defect B — Unnecessary ARC `objc_retain`/`objc_release` (`0x100021e54`):**
     `build_truncated_dist` retains and releases `MalmQwen4Engine *e` on entry/exit solely to read 3 scalars (`e->top_k`, `e->temperature`, `e->top_p`). Pass `top_k, temperature, top_p` by value or mark `e` `__unsafe_unretained`.
   - **Defect C — `k == 1` Code-Size Cloning:**
     Clang cloned the entire scan + 32-way unrolled scalar loop for `k < 2` (`0x1000221f0..0x10002256c`), wasting ~350 instructions of I-cache. Guard `if (k == 1)` or mark `top_k` non-trivial.

---

### 2.3 Hot Metal Encoding Loops — ObjC ARC & `objc_msgSend` Audit

#### Static Call-Site Breakdown in `target/malm-release`
| Address | Function | Insns | Stack (B) | `objc_msgSend` | `objc_retain` | `objc_release` | `claimAutorel` | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `0x100014154` | `encode_gemv` | 176 | 192 | 6 | **5** | **5** | 0 | **NOT INLINED!** Retains & releases `e, enc, x, y, pso` on *every* call! |
| `0x100014414` | `encode_hc_mix*` | 272 | 368 | 27 | **2** | **2** | 0 | Called 2–3× per layer (80–120×/step) |
| `0x1000187b8` | `encode_qsa_*` helper | 256 | 288 | 19 | **4** | **4** | 0 | Called per QSA layer (10×/step) |
| `0x100013080` | `encode_layer_body` (`B=1`) | 1,077 | 928 | **104** | **12** | **13** | 0 | Called 40× per `B=1` step (+10 calls to `encode_gemv`!) |
| `0x100018bb8` | `encode_layer_body_batch` | 1,207 | 1,104 | **119** | **14** | **15** | 0 | Called 40× per verify/prefill pass (+12 calls to `encode_gemv` + 3× `encode_hc_mix`!) |
| `0x10001768c` | `run_trunk_batch_internal_ex` | 1,099 | 816 | **83** | **14** | **20** | **6** | Trunk driver + 2× `_getenv` |
| `0x100012338` | `malm_qwen4_step` | 846 | 2,560 | 55 | 11 | 16 | 6 | + `objc_autoreleasePoolPush/Pop` |
| `0x10001e6f0` | `malm_qwen4_spec_step` | 2,919 | ~1,600 | **70** | **12** | **30** | **10** | **+ 9× `_getenv` + 7× `_atoi` EVERY STEP!** |
| `0x100014854` | `encode_qsa_sparse_sync*` | 675 | 736 | **85** | 3 | 3 | 0 | Indirect/sparse QSA dispatch |
| `0x100021628` | `dspine`/MTP submit helper | 503 | 1,184 | 29 | 4 | 20 | 13 | + 3× `_getenv` |
| `0x100007344` | Helper (4-buf encode) | 95 | 160 | 7 | **4** | **4** | 0 | 8 ARC calls for 1 kernel dispatch |
| `0x1000074c0` | Helper (5-buf encode) | 123 | 192 | 8 | **5** | **5** | 0 | 10 ARC calls for 1 kernel dispatch |

#### Smoking-Gun Disassembly: `encode_gemv` (`0x100014154`)
```arm64
; Prologue: 4 atomic ARC retains before doing ANY work!
1000141ac: bl _objc_retain    ; retain e
1000141b4: bl _objc_retain    ; retain enc
1000141bc: bl _objc_retain    ; retain x
1000141c4: bl _objc_retain    ; retain y
...
1000142e0: bl _objc_retain    ; retain pso (loaded from e->p_gemv_*)
; Only 6 Metal encoder msgSends:
10001430c: bl _objc_msgSend   ; setComputePipelineState:
100014330: bl _objc_msgSend   ; setBuffer:offset:atIndex: 0
10001434c: bl _objc_msgSend   ; setBuffer:offset:atIndex: 1
100014364: bl _objc_msgSend   ; setBuffer:offset:atIndex: 2
100014380: bl _objc_msgSend   ; setBytes:length:atIndex:  3
1000143ac: bl _objc_msgSend   ; dispatchThreadgroups:threadsPerThreadgroup:
; Epilogue: 5 atomic ARC releases!
1000143b4: bl _objc_release   ; release pso
1000143bc: bl _objc_release   ; release y
1000143c4: bl _objc_release   ; release x
1000143cc: bl _objc_release   ; release enc
1000143d4: bl _objc_release   ; release e
```

#### Estimated Per-Step Dynamic Host Dispatch Cost (40 Layers = 30 GDN + 10 QSA)
- **Single-token decode (`malm_qwen4_step`, `B=1`):**
  - ~1,150–1,350 `objc_msgSend` calls per step
  - ~**3,800–4,600 atomic ARC calls** (`objc_retain` + `objc_release`) per step (mainly from 40× `encode_layer_body` + ~320× `encode_gemv` × 10 ARC calls + 80× `encode_hc_mix` × 4 ARC calls)
  - At ~8–15 ns per `objc_retain`/`objc_release` (non-tagged-pointer side-table/inline atomic refcount) and ~10–15 ns per `objc_msgSend` + Metal validation, that is **~60–110 µs/step of pure ObjC runtime tax** before Metal command encoding even runs.
- **Speculative verify step (`malm_qwen4_spec_step`, `B=5` + draft):**
  - ~1,200–1,450 `objc_msgSend` calls in trunk + ~250–400 in DSpine2/MTP draft
  - ~**1,400–2,200 atomic ARC calls** per step (higher when `B=1` fallback hits `encode_gemv`)
  - **9× uncached `getenv()` calls** (`0x10001e780`, `0x10001e7a8`, `0x10001e914`, `0x10001eb90`, `0x10001eba0`, `0x10001f254`, `0x10001f2a8`, `0x10001f2c8`, `0x1000207a4`), each linearly scanning `environ[]` (~5–15 µs/step wasted every single step).

---

### 2.4 Blood-Compiled Hot Paths (`0x100030180..0x1000e8df0`)

1. **SSE JSON Chunk Formatting (`0x100076354`, 242 insns) & `json_escape` (`0x100074240`):**
   - **Good:** Blood LLVM vectorizes static JSON template copies with `ldp q0, q1` / `stp q0, q1` (`0x100076470..0x10007647c`, `0x100076518..0x10007652c`).
   - **Suboptimal #1 (`json_escape` at `0x100074318..0x10007446c`):** Pure scalar byte-at-a-time loop (`ldrb w5, [x26], #0x1`) with **zero NEON fast-path** (99% of tokens need no escaping), AND **two redundant capacity/bounds checks** (`subs/b.lo/cmp/b.hi/csel/subs/b.lo/cmp/b.hi/cbz` = 10 insns) before every 2-byte `strh` escape write.
   - **Suboptimal #2 (redundant `model` escape):** `0x10007637c` and `0x100076398` call `json_escape` **twice** per SSE chunk — once on the invariant `model` name and once on `delta`.
   - **Suboptimal #3 (redundant UTF-8 checks on ASCII table):** `0x1000763e8..0x100076408` executes runtime UTF-8 continuation-byte checks (`ldrsb w11, [x1]; cmn w11, #0x40; b.lt panic`) when slicing the compile-time ASCII literal `"000102...99"`.

2. **Tokenizer (`tokenizer.blood`):**
   - `bpe_encode_chunk` (lines 393–431): $O(L^2)$ greedy merge loop allocating a fresh heap string `"${syms[i]} ${syms[i + 1]}"` for every adjacent pair on every merge step, plus allocating a fresh `Vec<str>` and deep-cloning every symbol string on each merge.
   - `match_special_at` (lines 433–441): Called at every UTF-8 character offset in `tokenizer_encode(..., allow_special=true)`, linearly scanning all `tok.specials` (`O(chars × |specials|)`). For an 18K-token prompt (~70K chars), this performs millions of `starts_with` checks when a single first-byte/Aho-Corasick filter (`b == '<'`) skips 99%+ of positions immediately.
   - `tokenizer_decode_token_bytes` (lines 479–502): Decodes GPT-2 Unicode codepoints via `std.text.decode_char` + table lookup per token on every decode step (could be pre-decoded once at startup into `Vec<Bytes>` for $O(1)$ slice copy per token!).

3. **Prefix Cache Matching (`malm_qwen4_prefill_cached_ex` `0x100019e94`, helpers `0x10001a8f4` & `0x10001c6a0`):**
   - Handled in `qwen4_engine.m` (not Blood). `0x10001a8f4` (1,899 insns) calls `-[MTLBuffer contents]` **36×**, `-[MTLBuffer length]` **8×**, `_memcpy` **146×**, `_memcmp` **12×**. Caching raw `void *` pointers from `-[MTLBuffer contents]` at buffer creation eliminates all 36+ ObjC dispatches during prefix restore/save.

---

## 3. Metal 3.1 Compiler & Apple M2 Max PSO Occupancy Audit

### 3.1 Compiler Flags Analysis
Running `xcrun -sdk macosx metal -std=metal3.1 -O3 -###` confirms:
- `-ffast-math`, `-ffinite-math-only`, `-fmetal-math-fp32-functions=fast`, `-ffp-contract=fast`, `-menable-unsafe-fp-math`, `-freciprocal-math`, `-mllvm -extra-vectorizer-passes`, `-vectorize-loops`, `-vectorize-slp` are **all enabled by default**.
- Testing `-std=metal3.2 -O3` on `metal/kernels.metal` produced **zero occupancy changes** across all 159 existing kernels.
- Testing `-std=metal3.1 -Os` **improved `maxTotalThreadsPerThreadgroup` to `1024` on 4 hot kernels**:
  - `gemm_q4_k_sg64`: `896 → 1024`
  - `gemm_q6_k_sg64`: `896 → 1024`
  - `dspine_bridge_top16_gather`: `704 → 1024`
  - `repack_q6k_to_q4_0_full`: `640 → 1024`
  - (Zero regressions on any other kernel!)

### 3.2 Complete PSO Occupancy Table (`maxTotalThreadsPerThreadgroup < 1024` or `staticTGMB > 16 KiB`)

Inspected via `/Users/helge/code/malm/probes/sprint_p/inspect_psos.m` on `target/malm.metallib` (Apple M2 Max, Apple8):  
**Total kernels: 159 | `== 1024`: 117 | `< 1024`: 42 (of which CRITICAL `< 512`: 6)**

#### A. CRITICAL (`maxTPTG < 512` — Severe Register Pressure / <45% Occupancy)
| Kernel | `maxTPTG` | SIMD | `staticTGMB` | Dispatched TG | Max Resident Threads/Core | Root Cause in `metal/kernels.metal` |
|---|---:|---:|---:|---:|---:|---|
| **`gemm_q5_k_batch`** | **384** | 32 | 0 B | 64 | 384 (37.5%) | Preloads 16 `float4` (`yl/ym/yh/yn` = 64 regs) + `NR=2` rows + unoptimized per-bit `qh` shift unpack |
| **`gemm_q4_k_batch`** | **448** | 32 | 0 B | 64 | 448 (43.8%) | Preloads 16 `float4` (64 live regs) across `NR=2` rows (`w0`, `w1`) |
| **`gemv_q4_k`** | **448** | 32 | 0 B | 64 | 448 (43.8%) | Preloads 16 `float4` (64 live regs) across `NR=2` rows (`w0`, `w1`) |
| **`gemv_q5_k`** | **448** | 32 | 0 B | 64 | 448 (43.8%) | Preloads 16 `float4` (64 live regs) + `q1l/q1h/q2l/q2h` (`NR=2`) |
| **`moe_down_sum_q5_k`** | **448** | 32 | 0 B | 64 | 448 (43.8%) | Preloads 16 `float4` (64 live regs) inside 8-expert loop |
| **`moe_fused_gate_up_swiglu_q5_k`** | **448** | 32 | 0 B | 64 | 448 (43.8%) | Preloads 16 `float4` (64 live regs) across gate + up (`NR=2`) |

#### B. Threadgroup-Memory Occupancy Cliffs (`staticTGMB > 16,384 B` of 32 KiB → Max 1 TG/Core!)
| Kernel | `maxTPTG` | `staticTGMB` | Dispatched TG | Max Resident TGs/Core | Root Cause |
|---|---:|---:|---:|---:|---|
| **`gemm_q5_k_sg64`** | **768** | **18,432 B** | 256 | **1 TG (256 thr = 25%!)** | Uses `BK=64` (`smW[64*72] + smX[64*72]` = 18 KiB) vs `BK=32` (`10,240 B` = 3 TGs/core = 75%) in `q4_k_sg64`/`q6_k_sg64`/`q8_0_sg64`! |
| **`dspine_shortlist_stage2`** | 1024 | **17,456 B** | 256 | **1 TG (256 thr = 25%!)** | Static TG scratch exceeds 16 KiB half-bank boundary by 1,072 B |

#### C. WARN (`512 <= maxTPTG < 1024` — Register Pressure Reducing Occupancy)
| Kernel | `maxTPTG` | `staticTGMB` | Dispatched TG | Root Cause |
|---|---:|---:|---:|---|
| **`moe_down_sum_q4_k`** | **512** | 0 B | 64 | Preloads 16 `float4` (64 regs) despite `NR=1` (no row reuse!). **Proven fix: non-unrolled 2-half loop → `768` (+50%)!** |
| **`moe_down_sum_q4_k_batch`** | **512** | 0 B | 64 | Same 16 `float4` preload with `NR=1` |
| **`gemm_q6_k_b5`** | **512** | 0 B | 128 | `#pragma unroll` on `half_i=0..1` + 5 accumulators `a0..a4` + live `w1,w2,w3,w4` (`float4`) |
| **`moe_fused_gate_up_swiglu_iq4_xs_grouped`** | **512** | 384 B | 128 | Large live state across grouped expert tile + 709 AIR IR lines (`79` loads) |
| **`dspine_qsa_attn_joint_fp16`** | **512** | 8,192 B | 256 | 5 `alloca`s (`sc[8]` etc.) + double `#pragma unroll` `k=0..7` + inlined `dspine_qsa_block_tile_update` |
| **`dspine_qsa_attn_joint_q8`** | **512** | 8,192 B | 256 | Same + Q8 scale dequant registers |
| **`gemm_q4_0_soa_b3`** | **576** | 0 B | 128 | `NR=4` × 2 `float4` (`u0l..u3h` = 32 weight regs) + 12 accumulators (`a0..c3`) + 4 pointers/scales |
| **`gemm_q6_k_batch`** | **576** | 0 B | 128 | `#pragma unroll` on `half_i=0..1` + `NR=2` + `q1..q4` + `xv0..3` |
| **`gemv_q6_k`** | **640** | 0 B | 128 | `#pragma unroll` on `half_i=0..1` + `NR=2` |
| **`qsa_attn_sparse_gqa8_batch`** | **640** | 8,192 B | 256 | Caps TG residency at 2 TGs/core (512 thr) instead of 3–4; `sc[8]` + dual `#pragma unroll` `k=0..7` |
| **`qsa_attn_sparse_gqa8_batch_q8`** | **640** | 8,192 B | 256 | Same + Q8 dequant |
| **`qsa_attn_sparse_gqa8_splitk`** | **640** | 8,192 B | 256 | Same |
| **`qsa_attn_sparse_gqa8_splitk_q8`** | **640** | 8,192 B | 256 | Same |
| **`dspine_qsa_attn_joint_splitk_q8`** | **640** | 8,192 B | 256 | Same |
| **`repack_q6k_to_q4_0_full`** | **640** | 16 B | 64 | `-O3` over-unrolling (`-Os` lifts directly to **1024**) |
| **`qsa_attn_causal_gqa8_batch`** / **`_q8`** / **`_splitk`** / **`_splitk_q8`** (4 kernels) | **704** | 8,192 B | 256 | Dual `#pragma unroll` `k=0..7` + `sc[8]`; caps residency at 2 TGs/core (512 thr, since `3×256=768 > 704`) |
| **`dspine_qsa_attn_joint_splitk_fp16`** | **704** | 8,192 B | 256 | Same |
| **`dspine_bridge_top16_gather`** | **704** | 272 B | 256 | `-O3` over-unrolling (`-Os` lifts directly to **1024**) |
| **`gdn_recurrence_batch`** | **768** | 2,048 B | 128 | Non-inlined/large template body (`gdn_recurrence_batch_impl`) |
| **`moe_fused_gate_up_swiglu_iq4_xs`** / **`_batch`** (2 kernels) | **768** | 128 B | 64 | 4× `IQ4XS_FAST_DOT` unrolled (`wg0, wu0, wg1, wu1`) + `y0..y3` (16 regs) |
| **`gemm_q8_0_batch`** | **832** | 0 B | 128 | 8 accumulators (`a00..a13`) + `qa0,qa1,qb0,qb1` (16 regs) + 4 unrolled `bc` branches |
| **`shexp_fused_gate_up_swiglu_q8_0_batch`** | **832** | 0 B | 128 | Fused gate+up with `B_TILE=8` live accumulators |
| **`vis_flash_attn`** | **832** | 15,888 B | 256 | High TG mem (just under 16 KiB: max 2 TGs/core) + MMA registers |
| **`vis_gemm_f16_bias`** / **`vis_gemm_f16_to_f32`** (2 kernels) | **832** | 8,192 B | 256 | 8×8 MMA accumulator register footprint |
| **`gdn_conv1d_silu_batch`** | **896** | 0 B | 32 | Moderate register footprint across 4-tap conv state |
| **`gemm_q4_k_sg64`** / **`gemm_q6_k_sg64`** (2 kernels) | **896** | 10,240 B | 256 | `-O3` unrolling (`-Os` lifts both directly to **1024**) |
| **`hc_up_collapse_q6_k`** | **896** | 0 B | 128 | Mild Q6_K unpack pressure |
| **`moe_router_gemv_topk8_q8_0_batch`** | **896** | 16 B | 256 | 8 batch accumulators + `vals[8]`/`chosen_w[8]`/`chosen_id[8]` |
| **`mtp_embed_hnorm_concat_batch`** | **896** | 64 B | 256 | Mild register pressure |

*(All other 117 kernels in `target/malm.metallib` compile cleanly to `maxTotalThreadsPerThreadgroup = 1024`, `threadExecutionWidth = 32`.)*

### 3.3 Empirical Silicon Verification on Apple M2 Max
Testing register-pressure fixes in `/tmp/test_reg2.metal` compiled with identical `xcrun -sdk macosx metal -std=metal3.1 -O3`:
- **`moe_down_sum_q4_k`:** Replacing the 16-`float4` preload with a `#pragma clang loop unroll(disable)` 2-half loop (`h = 0..1`) prevents the Apple8 scheduler from hoisting both halves live simultaneously and immediately lifts **`maxTPTG: 512 → 768` (+50% max occupancy)** with zero accuracy change.
- **`gemm_q5_k_batch`:** Same 2-half loop lifts **`maxTPTG: 384 → 448` (+16.7%)**; reducing `NR=2 → NR=1` (or 4-quarter non-unrolled loop) is needed to break past `768–1024`.

---

## 4. Prioritized Actionable Recommendations

| Priority | Target | Concrete Change | Expected Silicon Impact |
|---|---|---|---|
| **P0** | `metal/qwen4_engine.m` | **Eliminate hot-loop ARC retain/release & cache Metal `IMP`s:** Mark all internal `encode_*` helper parameters `__unsafe_unretained` (or move hot `encode_*` functions into a `-fno-objc-arc` TU) + cache `IMP` pointers for the 5 hot `MTLComputeCommandEncoder` selectors (`setComputePipelineState:`, `setBuffer:offset:atIndex:`, `setBytes:length:atIndex:`, `dispatchThreadgroups:threadsPerThreadgroup:`, `memoryBarrierWithScope:`) and raw `void *` buffer pointers for `-[MTLBuffer contents]`. | Removes **~1,400–4,600 atomic ARC calls/step** + **~1,200+ `objc_msgSend` dispatches/step** (~60–110 µs/step host latency win; directly boosts TTFT and decode tok/s). |
| **P0** | `metal/kernels.metal` | **Fix `gemm_q5_k_sg64` TG-memory cliff (`18,432 B → 10,240 B`):** Change `BK=64` (`smW[64*72] + smX[64*72]`) to `BK=32` (`SGH_STRIDE=40`, matching `q4_k_sg64`/`q6_k_sg64`/`q8_0_sg64`). | **3× TG-memory concurrency** on prefill Q5_K GEMMs (**1 TG/core → 3 TGs/core**, 25% → 75% occupancy). |
| **P0** | `metal/kernels.metal` | **Break 16-`float4` register-pressure wall on Q4_K / Q5_K decode & MoE kernels:** Apply `#pragma clang loop unroll(disable)` 2-half loop to `moe_down_sum_q4_k`, `moe_down_sum_q4_k_batch` (proven `512 → 768`), `moe_down_sum_q5_k`, `gemv_q4_k`, `gemv_q5_k`, `gemm_q4_k_batch`, `gemm_q5_k_batch`, and benchmark `NR=1` vs `NR=2` for Q5_K. | **+17% to +50% GPU occupancy** on hottest MoE-down & Q4_K/Q5_K decode kernels (`384/448/512 → 768+`). |
| **P1** | `metal/qwen4_engine.m` | **Cache all 9 `getenv()` toggles once in `malm_qwen4_create`** instead of calling `getenv()`+`atoi()` inside `malm_qwen4_spec_step` and `run_trunk_batch_internal_ex`. | Eliminates ~720 `environ[]` `strncmp` scans (~5–15 µs) on **every single speculative decode step**. |
| **P1** | `metal/kernels.metal` & `metal/dspine2_kernels.metal` | **Lift GQA-8 Attention (`640/704 → 768+`) & `dspine_qsa_attn_joint_*` (`512 → 768+`):** Tile `k` in chunks of 4 (`shK[4][64]`, `4 KiB`) or disable inner `k=0..7` full unroll so 3–4 TGs/core fit on Apple8 instead of 2 TGs/core. | **+50% to +100% attention concurrency** at long context (16K–32K) and during DSpine2 drafting. |
| **P1** | `metal/qwen4_engine.m` | **Fix `build_truncated_dist` `expf` vectorize-then-scalarize spill disaster:** Replace `expf(...)` loop with a 4-wide inline NEON polynomial `expf4` (or `#pragma clang loop vectorize(disable)` / `vvexpf`), and remove `e` ARC retain/release. | Eliminates 21 `bl _expf` calls + 32+ `q`-register stack spills per sampled distribution (~3–5× faster softmax truncation during `temp > 0` speculative verification). |
| **P2** | `justfile` / `metal/kernels.metal` | **Benchmark `-Os` (or per-kernel `-Os` / unroll pruning) on `gemm_q4_k_sg64`, `gemm_q6_k_sg64`, `dspine_bridge_top16_gather`, `repack_q6k_to_q4_0_full`:** All 4 jumped straight to `1024` under `-Os` with zero regressions. | Higher occupancy on prefill SG64 GEMMs & startup Q4_0 repack. |
| **P2** | `tokenizer.blood` & `server.blood` | **Optimize Blood host paths:** (1) Pre-decode `vocab` tokens to `Vec<Bytes>` at startup; (2) guard `match_special_at` on `b == '<'` (or first-byte bitmask); (3) replace `bpe_encode_chunk` per-pair string allocation with `(u32, u32)` pair-ID merges; (4) cache `json_escape(model)` once per request instead of per SSE chunk. | Major prompt-tokenization speedup on 18K–32K prompts and lower per-token SSE CPU jitter. |
| **P3** | `metal/engram.c` | Add `__restrict` to `dst_f32` in `malm_engram_fetch_batch_async` so clang hoists `p->slots` null check and `p->num_sets` load out of the 16-head loop. | Minor IPC cleanup in Engram cache-hit fast path (rest of `engram.c` is already near-optimal ARM64). |
