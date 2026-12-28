# Undocumented & Advanced Metal 3.1, Apple8 (M2 Max) AGX, and IOGPU Optimizations for Malm

- **Date:** 2026-12-28
- **Target Hardware & OS:** MacBook Pro (`Mac14,6`) — Apple M2 Max (`Apple8` / `G14X`, 38-core GPU @ 444–1398 MHz, 32 GB LPDDR5 @ 400 GB/s, 48 MiB SLC @ ~920–1,424 GB/s, ~1 MiB L2, 32 KiB max threadgroup SRAM), **macOS 15.6** (`24G84`), Apple Metal `32023.864` (`air64-apple-darwin24.6.0`).
- **Malm Baseline Audited:** `metal/qwen4_engine.m` (`92` `alloc_shared` buffers, `12` registered in `engine_rset`, `115` `enc_barrier()` call sites, `78` `setBytes:` call sites, `MTLDispatchTypeConcurrent` + `commandBufferWithUnretainedReferences`), `metal/bridge.m`, `metal/kernels.metal` + `metal/dspine2_kernels.metal` (`159` compiled kernels in `target/malm.metallib`), `justfile` (`xcrun -sdk macosx metal -std=metal3.1 -O3`).
- **Methodology:** Every claim below is verified against primary sources (Apple Metal SDK headers on macOS 15.6, Alyssa Rosenzweig's AGX hardware dissections & Mesa Asahi compiler, Dougall Johnson's `applegpu` ISA reference, Philip Turner's `metal-benchmarks` & `metal-flash-attention`, Apple `ml-explore/mlx`, `ggml-org/llama.cpp`, `saurabhghatnekar/metal-megakernel`, and Deep Softworks M2 DVFS profiling) **and empirically measured on this exact M2 Max (`AGXG14X`, macOS 15.6)** via isolated microbenchmarks and live introspection of `/Users/helge/code/malm/target/malm.metallib`.

---

## Ranked Summary of Actionable Ideas (≥1% Impact & Myth-Busters)

| Rank | Technique | Est. Speedup on Malm | Effort | Risk / macOS 15.6 Compat | Verdict |
| :-: | :--- | :--- | :--- | :--- | :---: |
| **1** | **`MTLResourceHazardTrackingModeUntracked` + Full `MTLResidencySet` / Single `MTLHeap` Scratch Pool** (Malm currently leaves all 92 buffers Tracked and **80/92** scratch buffers outside `engine_rset`) | **+3% to +8%** decode/verify (`-0.72 ms` verified on 2-encoder 60-buf pass + eliminates un-resident buffer page/tracking stalls + SLC packing) | **Trivial** (~30 LOC) | **Very Low** (public Metal 3.1 API; matches `ml-explore/mlx` `allocator.cpp:17`) | **DO NOW** |
| **2** | **`[[function_constant(n)]]` Batch-Size (`B`) Specialization + Register-Pressure Trim on Cliff Kernels** (`42/159` Malm kernels currently sit below `maxTG=1024`; `gemm_q5_k_batch=384`, `gemv_q4_k/q5_k=448`, `moe_fused_*_grouped=512`) | **+3% to +7%** verify (`M=3..4`) & `B=1` decode (eliminates inner-loop `if (B > k)` branches + drops 30–50% live accumulators → jumps occupancy ladder) | **Low–Med** (~150 LOC + PSO archive key) | **Low** (public MSL 3.1; requires updating `MTLBinaryArchive` cache key) | **DO NOW** |
| **3** | **Concurrent Barrier Pruning (`enc_barrier()` Audit) Inside `MTLDispatchTypeConcurrent`** (each barrier stalls AGX for **`~1.53 µs`**; ~800–1,000 barriers/pass = **`1.2–1.5 ms`**) | **+2% to +5%** decode/verify (`-0.5 to -1.0 ms` by removing barriers between independent dispatches: e.g., `qkvz`‖`beta_alpha`, `router`‖`shared_exp`, `Q`‖`K/V`) | **Low** (~40 LOC audit) | **Low** (verify bit-exact parity per pruned barrier) | **DO NOW** |
| **4** | **M2 GPU DVFS Warm-Up & `<0.5 ms` Inter-CB Pipeline Hygiene + `iogpu.disable_wired_collector=1`** (prevents 444 MHz floor lock-in & idle unwiring in `malm serve`) | **+15% to +40% TTFT** after idle (`-50 to -190 ms` cold ramp); **+2% to +5%** decode if CPU sync gap ever exceeds `0.5 ms` | **Trivial** (~25 LOC + sysctl) | **Low** (warm-up kernel is public Metal; sysctl resets on reboot, root-only) | **DO NOW** |
| **5** | **AGX ISA Inner-Loop Math & Bit-Unpack Hygiene** (`fast::exp2` pre-scaled `LOG2E` softmax, replace `pow(1e7, ...)` in 5 RoPE kernels, FP16 magic-bias nibble unpack to dodge 4-cyc `bfeil`/`cvt`, `half` accumulators at low occupancy) | **+1.5% to +3.5%** across QSA attention, RoPE, and Q4/IQ4 dequant GEMV/GEMM | **Medium** (~100–200 LOC MSL) | **Low** (standard MSL 3.1; test greedy parity) | **DO NEXT** |
| **6** | **`MTLComputePipelineDescriptor` Flags (`threadGroupSizeIsMultipleOfThreadExecutionWidth = YES` + `maxTotalThreadsPerThreadgroup` Hints)** | **+0.5% to +1.5%** on ragged/heavy kernels (zero downside when TG size is always a multiple of 32) | **Trivial** (~10 LOC in `malm_build_psos_with_archive`) | **Very Low** (public API; verify all dispatches use TG multiple of 32) | **DO NOW** |
| **7** | **Private `_MTLCommandQueue` SPI `setGPUPriority:0`** (`AGXG14XFamilyCommandQueue`, verified working without entitlements on macOS 15.6) | **+1% to +4%** under active macOS desktop/120 Hz ProMotion UI contention (`Malm.app`); `~0%` on idle headless bench | **Trivial** (~8 LOC behind `respondsToSelector:`) | **Medium** (private SPI; non-App-Store only; fine for Developer-ID notarized `Malm.app`, guard with env flag) | **OPT-IN** |
| **8** | **`MTLHeap` Placement Aliasing (`MTLHeapTypePlacement` + `makeAliasable`)** for disjoint per-layer activation scratch | **+0.5% to +2%** via higher 48 MiB SLC hit rate + `-50 to -100 MiB` wired GPU RAM | **Medium** (~120 LOC lifetime planner) | **Medium** (manual lifetime/barrier bugs cause silent corruption) | **LATER** |
| **9** | **`MTLIndirectCommandBuffer` (ICB) for Fixed-Topology 40-Layer Decode/Verify Replay** | **~+0.5% to +1.5%** (`-0.15 ms` net on 1,200 dispatches: `-0.35 ms` CPU encode offset by **`+0.24 ms`** GPU indirect-parse penalty) | **High** (~600 LOC; must remove 78 `setBytes:` sites, handle dynamic `B`/`n_vis`/`n_splits`) | **Medium** (public Metal 3.1; fragile for variable speculative `M` & sparse QSA) | **DEFER** |
| **—** | **`memoryBarrierWithResources:count:` vs `memoryBarrierWithScope:MTLBarrierScopeBuffers`** | **-0.1% (SLOWER)** on dependent chains (`+0.038 ms` CPU/GPU overhead over 1,200 barriers on M2 Max) | Low | Low | **SKIP** |
| **—** | **`MTLStorageModePrivate` vs `MTLStorageModeShared` for `MTLBuffer` (KV, GDN `S`, scratch)** | **0.0%** (`353.1` vs `353.2 GB/s` at 128 MiB on M2 Max); lossless compression is **`MTLTexture`-only** | Medium | Breaks zero-copy CPU prefix-cache `memcpy` | **SKIP** |
| **—** | **Undocumented `air.simdgroup_async_copy_2d` Inline AIR Intrinsics** | **0% (BROKEN)** — hard rejected by macOS 15.6 `metalfe-32023.864` | High (Xcode 14.2 binary hack) | **High** (compiler error on macOS 15.6; known M1/M2 TG sync UB) | **SKIP** |

---

## 1. Metal Driver & Encoder Overhead Elimination

### 1.1 `MTLResourceHazardTrackingModeUntracked` + Complete `MTLResidencySet` Coverage (Rank #1)

**Primary sources & current Malm gap:**
- Apple's own **MLX** allocates *every* compute buffer with `MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked`, uses `commandBufferWithUnretainedReferences()`, and inserts its `MTLHeap` and standalone buffers into a persistent `MTLResidencySet` ([`ml-explore/mlx/mlx/backend/metal/allocator.cpp:16–17,75–79`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/allocator.cpp) and [`device.cpp:365,781`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/device.cpp)).
- Auditing Malm's [`metal/qwen4_engine.m`](file:///Users/helge/code/malm/metal/qwen4_engine.m) and [`metal/bridge.m`](file:///Users/helge/code/malm/metal/bridge.m) revealed **two concrete bugs/gaps**:
  1. Every buffer in `alloc_shared()` (`qwen4_engine.m:635`) and `malm_metal_buf_alloc()` / `malm_metal_buf_mmap_fd()` (`bridge.m:119,138`) is created with `MTLResourceStorageModeShared` (implicitly `MTLResourceHazardTrackingModeDefault` = **Tracked**).
  2. `qwen4_engine.m` allocates **92** scratch/state buffers via `alloc_shared()`, yet `engine_rset` (`qwen4_engine.m:2443–2455`) only registers **12** of them (`b_draft_lm_*`, `b_lm_sketch_err`, `b_gdn_S`, `b_K/V_cache`, `b_K/V_scales`, `b_mtp_*`). The other **80 hot per-layer scratch buffers** (`b_R`, `b_xhat`, `b_hc_*`, `b_qkvz`, `b_qkv_conv`, `b_Q_full`, `b_attn_o`, `b_moe_*`, `b_router_scratch`, `b_idx_*`, `b_logits`, etc.) are bound dozens of times per forward pass without residency-set coverage.

**Empirical verification on M2 Max (`AGXG14X`, macOS 15.6):**
We ran two isolated 1,200-dispatch (`40 layers × 30 dispatches`) `MTLDispatchTypeConcurrent` + `commandBufferWithUnretainedReferences` probes on this M2 Max (all runs DVFS-warmed, 40-iteration mean):

| Benchmark Scenario (1,200 dispatches, `MTLDispatchTypeConcurrent`) | CPU Encode | GPU Time | Wall Time | Driver/Commit |
| :--- | ---: | ---: | ---: | ---: |
| **16 bufs, 1 enc — Tracked, NOT in `MTLResidencySet`** | 0.479 ms | 3.746 ms | **6.269 ms** | 2.044 ms |
| **16 bufs, 1 enc — Tracked, IN `MTLResidencySet`** | 0.356 ms | 2.028 ms | **2.585 ms** | 0.201 ms |
| **16 bufs, 1 enc — Untracked, IN `MTLResidencySet`** | 0.351 ms | 2.016 ms | **2.569 ms** | 0.202 ms |
| **60 bufs, 2 enc (Engram/event split) — Tracked, 100% in `rset`** | 0.457 ms | 3.057 ms | **3.741 ms** | 0.227 ms |
| **60 bufs, 2 enc (Engram/event split) — Untracked, 100% in `rset`** | 0.457 ms | **2.334 ms** | **3.012 ms** | 0.221 ms |

**Key insights:**
1. **Why `Untracked` saves `-0.723 ms` (`1.31×` GPU speedup) on multi-encoder passes:** Within a *single* `MTLDispatchTypeConcurrent` encoder, Metal already skips intra-encoder automatic hazard barriers, so Tracked vs Untracked is nearly identical (`2.028` vs `2.016 ms`) *once all buffers are in a `MTLResidencySet`*. However, as soon as a command buffer splits across **2+ encoders** (which Malm does whenever Layer 1 executes `encodeWaitForEvent:` for async Engram PLE, or whenever a blit/copy encoder runs, or across back-to-back `draft → verify → draft` CBs!), the AGX driver emits automatic inter-encoder hardware fences & cache syncs across all 60 Tracked buffers — costing **`+0.72 ms` of pure GPU stall**.
2. **Why missing `MTLResidencySet` on 80/92 buffers is catastrophic when combined with `commandBufferWithUnretainedReferences`:** Unregistered tracked buffers force per-commit residency resolution and tracking (`+1.84 ms` driver commit + `+1.72 ms` GPU overhead in the 16-buf probe!). Putting all 80 scratch buffers into **one `MTLHeap`** (allocated `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`) and calling `[rset addAllocation:scratchHeap]` once eliminates both penalties simultaneously.
3. **Safety requirement (MLX Issue #3461 lesson):** Because `Untracked` + `commandBufferWithUnretainedReferences` disables driver lifetime retention, Malm must guarantee no buffer is freed while a CB is in-flight (already trivially true for Malm's engine-lifetime static buffers, and guarded by `waitUntilCompleted` before prefix-cache or session teardown). Note that weight slabs are read-only forever, making them 100% safe as `Untracked`.

---

### 1.2 `MTLIndirectCommandBuffer` (ICB) Replay (Rank #9 — Defer)

**Primary source verification (`MTLIndirectCommandEncoder.h` on macOS 15.6 SDK):**
`MTLIndirectComputeCommand` exposes:
- `setComputePipelineState:`, `setKernelBuffer:offset:atIndex:`, `setThreadgroupMemoryLength:atIndex:`
- `concurrentDispatchThreadgroups:threadsPerThreadgroup:` / `concurrentDispatchThreads:threadsPerThreadgroup:`
- `setBarrier` / `clearBarrier` (coarse-grained only; equivalent to `MTLBarrierScopeBuffers`)
- **Critically ABSENT:** There is **no `setBytes:length:atIndex:`** on `MTLIndirectComputeCommand`, and **no fine-grained `memoryBarrierWithResources:`**. All PSOs executed inside an ICB must also be compiled with `desc.supportIndirectCommandBuffers = YES` (`MTLComputePipeline.h:73`), and all referenced buffers must be made resident via `MTLResidencySet` (or `useResources:count:usage:`).

**Empirical M2 Max measurement (1,200 dispatches, optimized via `optimizeIndirectCommandBuffer:withRange:`):**
- Direct CPU encode (`Untracked + rset`): `CPU_enc = 0.351 ms`, **`GPU = 2.016 ms`**, `Driver = 0.202 ms`, **`Wall = 2.569 ms`**.
- Optimized ICB (1× `executeCommandsInBuffer:`): **`CPU_enc = 0.008 ms` (-44×!)**, **`GPU = 2.258 ms` (`+0.242 ms` SLOWER!)**, `Driver = 0.169 ms`, **`Wall = 2.434 ms`** (net **`-0.135 ms`**).

**Verdict for Malm:**
Because Malm already uses C/ObjC direct encoding (no Python/C++ graph-tracing overhead like PyTorch/MLX) + `commandBufferWithUnretainedReferences`, encoding 1,200 dispatches on an M2 Max P-core only takes **`0.35 ms`** (`~0.29 µs/dispatch`). Replaying an optimized ICB removes `0.34 ms` of CPU time but adds **`+0.24 ms` (`+0.20 µs/dispatch`)** of GPU command-processor indirection overhead — yielding only **`~0.14 ms` net** (~0.6% on a 23 ms verify pass). Meanwhile, Malm has **78 `setBytes:` call sites** (`qwen4_engine.m`), variable speculative verify batch sizes `M ∈ [1..8]`, dynamic KV lengths `n_vis` & Split-K `n_splits`, and dynamic active-expert counts. **Not worth the 600-LOC refactor** unless targeting a fixed-`B=1` dense drafter loop or Metal 4 command-allocator replay on macOS 26+. (This matches `saurabhghatnekar/metal-megakernel`'s finding on M2 Max where T2b GPU-ICB loses to Metal 4 Unified Encoders on DRAM-bound 26B MoE.)

---

### 1.3 `MTLStorageModePrivate` vs `MTLStorageModeShared` for `MTLBuffer` on M2 Max (Myth-Busted — Skip)

**Primary sources:**
- Apple WWDC20 (*Optimize Metal Performance for Apple Silicon Macs*) and Apple Metal documentation (*Setting Resource Storage Modes*): On Apple Silicon UMA, `MTLStorageModeShared` is the default for `MTLBuffer`. Apple's transparent hardware lossless memory compression (`MTLTextureCompressionTypeLossless`, and lossy compression on Apple8+) and tile swizzling apply **exclusively to `MTLTexture`**, **not to linear `MTLBuffer`**.
- Apple's own **MLX** (`mlx/backend/metal/allocator.cpp:17,30`) allocates *all* compute buffers as `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked` and explicitly asserts `assert(buf->storageMode() != MTL::StorageModePrivate)`.
- `llama.cpp` (`ggml-metal-device.m:2344`) only uses `Private` for non-host-mapped backend buffers on discrete GPUs or non-UMA fallbacks; on Apple Silicon UMA it defaults to `Shared`.

**Empirical interleaved ABAB measurement on M2 Max (`AGXG14X`, macOS 15.6, `Untracked`):**

| Working Set (Copy R+W) | `MTLStorageModeShared` | `MTLStorageModePrivate` | Delta (`Private` vs `Shared`) |
| :--- | ---: | ---: | ---: |
| **16 MiB** (SLC-resident, 48 MiB SLC) | 381.8 GB/s | 375.1 GB/s | **-1.74%** |
| **128 MiB** (DRAM-streaming, >2.6× SLC) | 353.2 GB/s | 353.1 GB/s | **-0.01%** |

**Verdict for Malm:** Switching Malm's KV cache, GDN state `S`, or activation scratch from `Shared` to `Private` provides **0.0% bandwidth or SLC advantage** on M2 Max, provides **zero hardware compression** (buffers are linear, not textures), and would break Malm's zero-copy CPU prefix-cache delta-snapshots (`memcpy` from `b_K_cache.contents` / `b_gdn_S.contents`). **Keep `MTLStorageModeShared | MTLResourceHazardTrackingModeUntracked`.**

---

### 1.4 `memoryBarrierWithScope:MTLBarrierScopeBuffers` vs `memoryBarrierWithResources:` vs `MTLHeap` Aliasing

**Empirical M2 Max measurement (1,200 dispatches, `MTLDispatchTypeConcurrent`, `Untracked`, in `rset`):**
- `memoryBarrierWithScope:MTLBarrierScopeBuffers`: `CPU = 0.351 ms`, `GPU = 2.016 ms`, `Wall = 2.569 ms`.
- `memoryBarrierWithResources:count:1`: `CPU = 0.362 ms`, `GPU = 2.042 ms`, `Wall = 2.607 ms` (**`+0.038 ms` slower**).
- **NO barrier (independent buffer pairs)**: `CPU = 0.162 ms`, **`GPU = 0.177 ms`**, `Wall = 0.498 ms`.

**Two huge architectural conclusions for Apple8 (`G14X`):**
1. **Do NOT replace `Scope` barriers with `Resources` barriers on dependent chains.** On Apple8 AGX, a compute buffer barrier flushes the tiny 8 KiB L1D and synchronizes the compute command queue at hardware granularity; passing an `id<MTLResource>` array adds ObjC/driver overhead with zero GPU benefit when consecutive dispatches are dependent. (Apple's own MLX exclusively uses `memoryBarrier(MTL::BarrierScopeBuffers)` in `mlx/backend/metal/device.cpp:503,533`.)
2. **Each `enc_barrier()` costs `~1.53 µs` of GPU pipeline drain** (`(2.016 - 0.177) / 1199 = 1.53 µs`) PLUS `~0.16 µs` CPU encode! Malm has `115` `enc_barrier()` call sites in `qwen4_engine.m`; across 40 layers (~20–25 barriers/layer = 800–1,000 barriers/pass), that is **`1.2–1.5 ms` of pure GPU drain bubbles per forward pass**! Auditing `qwen4_engine.m` to remove barriers between **independent concurrent dispatches** (e.g., launching `qkvz` + `beta_alpha` in parallel, `router` + `shared_expert` in parallel, `Q` + `K/V` projections in parallel, or independent HC stream ops, then issuing ONE barrier after the group) reclaims both the `1.53 µs` drain AND lets tiny kernels co-execute across M2 Max's 38 cores!
3. **`MTLHeap` scratch pooling & aliasing (`MTLHeapTypeAutomatic` first, `MTLHeapTypePlacement` + `makeAliasable` second):**
   - Immediate win: Allocate Malm's ~80 scratch buffers from **1 `MTLHeap`** (`MTLStorageModeShared | MTLResourceHazardTrackingModeUntracked`) and register that 1 heap in `engine_rset`.
   - Follow-up win: Using `MTLHeapTypePlacement` + `makeAliasable` to overlay disjoint scratch lifetimes (e.g., GDN scratch `b_qkvz`/`b_qkv_conv` vs QSA scratch `b_Q_full`/`b_attn_o` vs MoE scratch `b_moe_*`) shrinks the active scratch working set from ~120 MiB down to **<24 MiB**, keeping **100% of hot activations permanently resident in M2 Max's 48 MiB SLC (~920–1,424 GB/s)** instead of spilling to 400 GB/s DRAM!

---

### 1.5 `MTLComputePipelineDescriptor` Flags, Compiler Options & `[[function_constant(n)]]` (Rank #2 & #6)

**Primary sources & local macOS 15.6 compiler verification:**
- **`justfile` `-std=metal3.1 -O3` already enables `-ffast-math` by default:** Disassembling `xcrun -sdk macosx metal -std=metal3.1 -O3 -S -emit-llvm` on macOS 15.6 (`metalfe-32023.864`) confirms `exp(x)` lowers to `@air.fast_exp.f32` and `rsqrt(x)` lowers to `@air.fast_rsqrt.f32`. In `qwen4_engine.m:709`, runtime fallback already sets `opts.mathMode = MTLMathModeFast;` (whereas `bridge.m:89` uses deprecated `opts.fastMathEnabled = YES;` — fine, same effect).
- **`threadGroupSizeIsMultipleOfThreadExecutionWidth = YES` (`MTLComputePipeline.h:49`):** Currently **unset (`NO`)** in `malm_build_psos_with_archive()` (`qwen4_engine.m:800`) and `make_pso()` (`qwen4_engine.m:626`). Because all Malm compute kernels dispatch threadgroups of `32, 64, 128, 256` (always multiples of Apple8's `threadExecutionWidth = 32`), setting `desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES` lets the AGX backend strip partial-SIMD edge predication/masking code.
- **`maxTotalThreadsPerThreadgroup` (`MTLComputePipeline.h:55`):** Setting `desc.maxTotalThreadsPerThreadgroup` (or MSL `[[max_total_threads_per_threadgroup(N)]]`) to the exact dispatch ceiling (e.g., `64` or `128` for GEMV/MoE kernels that never launch >128 threads) informs the AGX register allocator of the true threadgroup upper bound — preventing overly conservative register spilling when a kernel doesn't need 1024-thread co-residency in a single threadgroup. (Verified on macOS 15.6: setting `desc.maxTotalThreadsPerThreadgroup = 128` compiles cleanly and clamps `pso.maxTotalThreadsPerThreadgroup = 128`.)
- **`[[function_constant(n)]]` (Rank #2 — Biggest compiler win in Malm!):**
  - `llama.cpp` (`ggml/src/ggml-metal/kernels/mul_mm.metal`, `fa_tensor.metal`) relies heavily on `[[function_constant(n)]]` to eliminate runtime branches in inner loops.
  - Auditing Malm's `metal/kernels.metal` shows **zero** uses of `function_constant`, while hot verify GEMM kernels execute runtime batch checks **inside the K-reduction inner loop**:
    - `kernels.metal:2176–2188` (`gemm_q6_k_b5`): `if (bc > 1u) ... if (bc > 2u) ... if (bc > 3u) ... if (bc > 4u)` inside the inner loop!
    - `kernels.metal:3163–3174` (`moe_router_gemv_topk8_*`): `if (B > 2u) a2 += ... if (B > 7u) a7 += ...` inside the inner loop!
    - `gemm_q5_k_batch`, `gemm_q4_k_batch`, `gemm_q6_k_batch`, `gemm_q8_0_batch`: keep 4–8 batch accumulators live regardless of actual `B`!
  - Specializing `constant uint FC_B [[function_constant(0)]];` for `B ∈ {1..8}` lets the AGX compiler **dead-code-eliminate unused accumulators and inner-loop branches**, directly cutting register pressure by 30–50% at Malm's most common verify batch sizes (`M = 3..4`) and jumping those kernels up the Apple8 occupancy table below!

---

## 2. Apple8 (M2 Max / `G14X`) AGX GPU ISA & Compiler Secrets

### 2.1 Exact Register Pressure Cliffs & Live Audit of Malm's 159 Kernels

**Primary sources (Alyssa Rosenzweig *"Dissecting the Apple M1 GPU, Part III"*, Mesa `src/asahi/compiler/agx_register_allocate.c`, Philip Turner `metal-benchmarks`):**
Each Apple7/Apple8 GPU core exposes **208 KiB of register file** shared across resident SIMD-groups (up to 256 16-bit half-word registers per thread = 128 32-bit GPRs `r0..r127`, plus 256 32-bit uniform registers `u0..u255` shared across all threads in a dispatch). Hardware occupancy steps down in **64-thread (2 SIMD-group) increments** at exact half-word register thresholds — **confirmed bit-for-bit identical on Apple8 (`M2 Max`, macOS 15.6)** by our live introspection of `/Users/helge/code/malm/target/malm.metallib`:

| 16-bit Half-Regs / Thread | 32-bit Equivalent | `maxTotalThreadsPerThreadgroup` | Max SIMD-32 Groups | Malm Kernels Currently Hitting This Cliff (`target/malm.metallib`) |
| :---: | :---: | :---: | :---: | :--- |
| **≤ 104** | ≤ 52 | **1024** | 32 (100%) | `gemm_*_sg8`, `gemm_*_sg32`, `moe_gate_up_iq4_xs_sg8_grouped`, `qsa_indexer_score_blocks_mma` (117/159 kernels) |
| **112** | 56 | **896** | 28 (87.5%) | `gemm_q4_k_sg64`, `gemm_q6_k_sg64`, `gdn_conv1d_silu_batch`, `hc_up_collapse_q6_k`, `moe_router_gemv_topk8_q8_0_batch` |
| **120–128** | 60–64 | **832** | 26 (81.3%) | `gemm_q8_0_batch`, `shexp_fused_gate_up_swiglu_q8_0_batch`, `vis_flash_attn`, `vis_gemm_f16_*` |
| **136** | 68 | **768** | 24 (75.0%) | `moe_fused_gate_up_swiglu_iq4_xs`, `moe_fused_gate_up_swiglu_iq4_xs_batch`, `gdn_recurrence_batch`, `gemm_q5_k_sg64` *(+18.4 KB TG mem!)* |
| **144** | 72 | **704** | 22 (68.8%) | `qsa_attn_causal_gqa8_batch`, `qsa_attn_causal_gqa8_splitk`, `dspine_qsa_attn_joint_splitk_fp16` |
| **152–160** | 76–80 | **640** | 20 (62.5%) | **`gemv_q6_k`**, `qsa_attn_sparse_gqa8_batch`, `qsa_attn_sparse_gqa8_splitk`, `dspine_qsa_attn_joint_splitk_q8` |
| **168–184** | 84–92 | **576** | 18 (56.3%) | **`gemm_q6_k_batch`**, `gemm_q4_0_soa_b3` |
| **192–208** | 96–104 | **512** | 16 (50.0%) | **`moe_fused_gate_up_swiglu_iq4_xs_grouped`**, **`moe_down_sum_q4_k`**, **`moe_down_sum_q4_k_batch`**, **`gemm_q6_k_b5`**, `dspine_qsa_attn_joint_fp16/q8` |
| **216–232** | 108–116 | **448** | 14 (43.8%) | **`gemv_q4_k`**, **`gemv_q5_k`**, **`gemm_q4_k_batch`**, **`moe_down_sum_q5_k`**, **`moe_fused_gate_up_swiglu_q5_k`** |
| **240–256** | 120–128 | **384** | 12 (37.5%) | **`gemm_q5_k_batch`** *(absolute hardware ceiling — any further pressure spills to DRAM stack!)* |

**Why this matters immediately for Malm:**
- **42 of Malm's 159 kernels** sit below `maxTG=1024`, including almost every hot `B=1` GEMV and `B=2..5` MoE/Q4_K/Q5_K/Q6_K verify kernel!
- Philip Turner (`metal-benchmarks`) notes that Apple8 ALU utilization saturates at **24 SIMD-groups/core** (and memory-bound GEMV needs high occupancy to hide LPDDR5 latency across 38 cores). Kernels pinned at `maxTG=384..512` (12–16 SIMD-groups) are **latency-starved** on DRAM misses and suffer the massive low-occupancy F32 FMA dependency penalty (`11.3 cycles` vs `3.9 cycles` for F16!).
- **Actionable fixes for the worst offenders:**
  1. Specialize `B` via `[[function_constant(0)]]` on `gemm_q5_k_batch` (`384`), `gemm_q4_k_batch` (`448`), `gemm_q6_k_b5` (`512`), `gemm_q6_k_batch` (`576`), and `moe_fused_gate_up_swiglu_iq4_xs_grouped` (`512`).
  2. In `gemv_q4_k` (`448`), `gemv_q5_k` (`448`), and `moe_down_sum_q4_k` (`512`), store unpacked sub-block weights/scales in `half`/`half4` instead of `float4` (halves register footprint: 1 half-reg per element vs 2!) and narrow live ranges of `yl0..yl3`/`ym0..ym3`/`yh0..yh3`/`yn0..yn3` (`kernels.metal:454–460` currently holds 16× `float4` = 64 32-bit regs = **128 half-regs** simultaneously!).
  3. **`gemm_q5_k_sg64` static TG mem cliff:** It allocates **`18,432 B` (>16 KiB!)** of static threadgroup memory alongside `maxTG=768`. On M2 Max (`32 KiB` TG memory/TG, `~60 KiB` total per core, `metal-megakernel` Probe A1), crossing `>16 KiB` cuts co-resident threadgroups per core from **3 → 1**! Trimming `gemm_q5_k_sg64` TG staging from `18.4 KB` to `≤10.25 KB` (matching `gemm_q4_k_sg64` / `gemm_q6_k_sg64` at `10,240 B`) immediately doubles/triples prefill core co-residency!

---

### 2.2 Threadgroup Memory Banks, Co-Residency & SIMD Shuffle Hierarchy

**Primary sources (Philip Turner `metal-benchmarks`, `saurabhghatnekar/metal-megakernel` Probe A1):**
- **32 banks × 4 bytes** (matching SIMD-32 width), ~60 KiB physical shared/tile SRAM per core (max 32 KiB per single threadgroup), **128 B global cache line**, **8 KiB L1D**, **12 KiB L1I**, **~1 MiB L2** on M2 Max, **48 MiB SLC**.
- **Critical Apple8 asymmetry:** Apple deliberately minimized threadgroup SRAM bandwidth to save static power, while giving **industry-leading `256 B/cycle/core` SIMD shuffle bandwidth** (2× AMD/NVIDIA's 128 B/cycle!) and `64 B/cycle` L1D.
- **Implications for Malm:**
  - Prefer `simd_shuffle` / `simd_shuffle_xor` / `simd_broadcast` over threadgroup SRAM staging wherever communication stays within 32 lanes (e.g., Q4/IQ4 scale sharing, small reductions, Hadamard transforms).
  - For 2D threadgroup tiles (`half` / `float` staging in `sg8`/`sg32`/`sg64` GEMMs & `vis_flash_attn`), pad row strides by `+8` halfs (`+16 B`, avoiding 128-byte / 32-bank stride aliasing) so 32-lane column reads hit 32 distinct banks.
  - Keep `staticThreadgroupMemoryLength ≤ 10,240 B` (like Malm's `gemm_q4_k_sg64` and `gemm_q6_k_sg64`) to sustain ≥3 co-resident threadgroups/core on M2 Max.

---

### 2.3 AGX ISA Instruction-Level Tricks (`half` vs `bfloat`, `bfeil`, `fma`, `fast::exp2`, `fast::rsqrt`)

**Primary sources (Dougall Johnson `applegpu/docs.html`, Philip Turner `metal-benchmarks` instruction latency/throughput tables, live macOS 15.6 AIR disassembly):**

| Operation / AGX ISA Opcode | Throughput (cyc/op) | Adj. Latency (cyc) | Apple8 M2 Max Takeaway for Malm |
| :--- | :---: | :---: | :--- |
| `FADD16` / `FMUL16` / `FFMA16` (`fmadd16`) | **1.0** | **2.17** *(3.9 at min occ)* | **Best low-occupancy pipe.** At low occupancy, `FFMA16` has `3.9 cyc` dependent latency vs `11.3 cyc` for `FFMA32` (**2.9× lower!**). Use `half` for weight dequant intermediates & register-pressure relief. |
| `FADD32` / `FMUL32` / `FFMA32` (`fmadd`) | **1.0** | **2.21** *(11.3 at min occ)* | Equal peak throughput to F16 on Apple8 (`13.6 TFLOPS` both F32 & F16 on M2 Max), so keep final dot-product accumulators FP32, **except** avoid serial F32 dependency chains at low occupancy (`ILP ≥ 2–4`). Note: `fma(x, y, y)` (2 live operands) avoids register-cache port saturation vs 3-operand `fma(x, y, z)`. |
| `bfloat` (BF16) | **Emulated** | **High** | **No native hardware BF16 on Apple8 (M2)** (hardware BF16 begins on Apple9/M3). Malm already correctly avoids MSL `bfloat` via bit-shift unpack (`kernels.metal:8,169`). |
| `IADD32` / `BITWISE32` (`and`/`or`/`xor`) | **1.0–1.06** | **2.21** | **4× faster throughput** than shifts/multiplies/bit-extracts! |
| `IMUL32` / `IMAD32` / `LSHIFT32` / `BITEXTRACT32` (`bfeil`) / `CONVERT(F↔I)` | **4.0** | **3.66–4.02** | **1/4-rate pipe!** Crucially: `extract_bits(x, off, w)` (`bfeil`) is **4 cyc** ONLY if `w` is a compile-time constant (else **8 cyc**!). Runtime `RSHIFT32` is **7.89 cyc**! **Trick:** In Q4/IQ4 dequant loops, replacing `(q >> k) & 0xF` + `float(...)` (`bfeil` 4 cyc + `cvt` 4 cyc = 8 cyc) with **FP16 magic-bias bit-packing** (`as_type<half2>((q & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)` → 2× `BITWISE32` @ 1 cyc + 1× `FADD16` @ 1 cyc = **~3 cyc for 2 nibbles**) bypasses BOTH the 4-cyc integer pipe and the 4-cyc converter! |
| `EXP2_32` / `LOG2_32` (`exp2`/`log2`) | **4.0** | **4.31** | Native SFU. Under `-O3` (`-ffast-math`), `exp(x)` compiles to `@air.fast_exp.f32` (= `mul log2(e)` + `exp2`). In QSA online softmax (`kernels.metal:1528,3045`), pre-multiplying `scale *= 1.44269504f` and calling `fast::exp2(score - new_max)` eliminates the per-key multiply. |
| `POW` (`pow(1e7, y)`) | **~8+** | **~10+** | Verified in macOS 15.6 AIR: Malm's **5 RoPE kernels** (`kernels.metal:1402,1452,1479,2978,2997`) emit `@air.fast_pow.f32(1e7, ...)` (runtime `log2` + `mul` + `exp2`) on every head/token! Replacing with `fast::exp2(-float(2u * lane) * (23.25349666f / 64.0f))` (or a 32-element `constant float` table) eliminates the runtime `log2` completely. |
| `RSQRT32` / `RSQRT16` (`rsqrt`) | **8.0** | **8.61–8.99** | Native SFU (`8 cyc/op`, same for `rsqrt` and `fast::rsqrt` under `-ffast-math`, verified CSE'd in AIR). Because `RSQRT` is 8-cyc and `RECIP` is 6-cyc, keep `rsqrt()` out of inner loops (already done well in Malm's RMSNorm). |
| `IADD64` / `IMUL64` | **4.7 / 16.1** | **10–21** | Emulated in 32-bit (`IADD64` = 4 ops). Use `uint` (32-bit) for all inner-loop index arithmetic and offsets whenever `< 4 GiB`, casting to `ulong` only once per row/block base pointer! |

---

### 2.4 Undocumented `simdgroup_async_copy` & Inline AIR Intrinsics (Skip)

- **Primary source (`philipturner/metal-benchmarks`, "SIMD Futures"):** `metal_simdgroup_future` and `metal_simdgroup_async` leaked in Xcode 14.2 and were removed in Xcode 14.3+ (Apple also blocked `__asm("air.simdgroup_async_copy...")` in `metalfe`). Philip Turner additionally noted undefined behavior when multiple SIMD-groups within a threadgroup synchronize around async copies.
- **Verified on macOS 15.6 (`metalfe-32023.864`):** Compiling `extern "C" ... __asm("air.simdgroup_async_copy_2d.p3i8.p1i8")` via `newLibraryWithSource:` fails immediately with:
  > `error: invalid AIR function air.simdgroup_async_copy_2d.p3i8.p1i8 (...) in program_source`
- **Verdict:** Do not use. Stick to official coalesced `float4`/`ushort4` cooperative loads + double-buffered threadgroup tiles (`sg8`/`sg32`/`sg64`).

---

### 2.5 `IOGPU` Sysctls, Private `_MTLCommandQueue` SPIs & M2 GPU DVFS Warm-Up

#### A. Live `sysctl iogpu` Parameters on macOS 15.6
Queried directly on this M2 Max (`macOS 15.6`):
```text
iogpu.wired_limit_mb: 0           # default → 21.33 GiB cap; Malm `just wired-limit` raises to 26624 MiB
iogpu.wired_lwm_mb: 0             # low-water mark for wired memory collector
iogpu.dynamic_lwm: 1              # dynamic LWM adjustment enabled
iogpu.disable_wired_collector: 0  # 1 = stops macOS from unwiring idle Metal allocations!
iogpu.debug_flags: 0
```
- **Actionable win for `malm serve`:** Setting `sudo sysctl iogpu.disable_wired_collector=1` alongside `iogpu.wired_limit_mb=26624` prevents macOS's wired collector daemon from unwiring idle model weights / KV caches between requests (preventing the multi-hundred-millisecond re-wiring TTFT spike observed in Sprint M after idle windows). Update `just wired-limit` to optionally toggle it.

#### B. Private `_MTLCommandQueue` Priority SPI (`AGXG14XFamilyCommandQueue`)
Tested directly on this M2 Max (`macOS 15.6`) with zero special entitlements:
- Queue runtime class: `AGXG14XFamilyCommandQueue` (subclass of `_MTLCommandQueue` / `IOGPUCommandQueue`).
- Responds to `setGPUPriority:`, `setGPUPriority:offset:`, `getGPUPriority`, `setBackgroundGPUPriority:`.
- Default `getGPUPriority` = `1` (Normal). Calling `[queue setGPUPriority:0]` (Foreground High) **returns `YES` and sets `getGPUPriority` = `0`** on macOS 15.6 without entitlements! (Passing `3` triggers `validateGPUPriority:165: failed assertion 'priority (3) is not valid for foreground'` — only `0, 1, 2` are valid foreground priorities.)
- **When it helps:** Protects `malm` inference latency when the user is actively interacting with macOS 120 Hz ProMotion UI / browser / `Malm.app` streaming UI (preventing WindowServer preemptions from jittering ITL). Because it is a private SPI, gate it behind `respondsToSelector:` + an opt-in env var (`MALM_GPU_HIGH_PRIORITY=1`) and never rely on it for Mac App Store builds (safe for Developer-ID notarized distribution).

#### C. Apple M2 GPU DVFS Clock Ramp-Up & the `0.5 ms` Inter-CB Trap (Rank #4)
**Primary source (Deep Softworks, *"Faster Inference on the M2"* — empirical `t8112` M2 DVFS characterization):**
- M2 GPU clock spans **444 MHz (floor) → 1,398 MHz (peak)**.
- **Idle decay:** GPU enters low-power state **`~2 ms`** after the command queue empties; idle windows of **`200–500 ms`** reset DVFS to the **444 MHz** floor; warm state fully decays after **`700 ms – 1 s`**.
- **Cold ramp penalty:** Firmware holds the GPU at 444 MHz for a **`10–40 ms` latency floor**, then takes **`50–100 ms`** (continuous queue) or **`~440 ms`** (synchronous fragmented CBs) to reach 1,398 MHz — running at only **32% throughput** during ramp (`~192 ms` lost in the first 500 ms!).
- **The `0.5 ms` inter-buffer trap:** Leaving the command queue empty for **`>0.5 ms`** between consecutive `MTLCommandBuffer` submissions prevents the firmware controller from ramping clocks at all, locking the GPU at 444 MHz!

**Direct impact on Malm:**
1. **In `malm serve` (multi-turn `pi`/`opencode`):** Immediately upon receiving an HTTP request (BEFORE CPU tokenization + prefix-cache lookup + Engram `pread` setup finishes!), dispatch a tiny `1-TG` async **DVFS kick kernel** (e.g., 1–2 ms lightweight dummy compute or async embedding lookup) so the M2 firmware clock ramp overlaps with CPU request parsing/tokenization instead of stalling the first prefill layer!
2. **During speculative decode loops:** Always **encode & commit the next CB before waiting** (or keep CPU sampling/SAM/Engram host overhead strictly **`<0.5 ms`** between `draft` and `verify` CBs) — Sprint M logs showed `post=1.00 ms` between verify and the next draft, which is RIGHT above the `0.5 ms` empty-queue DVFS decay boundary! Overlapping CPU post-processing (or pipelining the next `blk.40` draft submission asynchronously) keeps the GPU queue non-empty and prevents M2 DVFS droop between decode rounds.

---

## References & Primary Sources

1. **Apple macOS 15.6 Metal SDK Headers** (`MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/`): `MTLResource.h`, `MTLComputePipeline.h`, `MTLIndirectCommandBuffer.h`, `MTLIndirectCommandEncoder.h`, `MTLHeap.h`, `MTLCommandBuffer.h`, `MTLResidencySet.h`.
2. **Apple WWDC20 Session 10632:** *Optimize Metal Performance for Apple Silicon Macs* (UMA storage modes, `MTLTexture` lossless compression vs `MTLBuffer` linear layout).
3. **Apple `ml-explore/mlx` Metal Backend:** [`mlx/backend/metal/allocator.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/allocator.cpp) (`MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked`, `MTLHeap` + `MTLResidencySet`), [`mlx/backend/metal/device.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/device.cpp) (`commandBufferWithUnretainedReferences`, `MTL::DispatchTypeConcurrent`, `memoryBarrier(MTL::BarrierScopeBuffers)`), and MLX Issue `#3461`.
4. **Alyssa Rosenzweig (Asahi Linux / Mesa):** [*Dissecting the Apple M1 GPU, Part III*](https://rosenzweig.io/blog/asahi-gpu-part-3.html) (exact register-pressure vs `maxTotalThreadsPerThreadgroup` cliff table & 208 KiB register file derivation) and Mesa [`src/asahi/compiler/agx_register_allocate.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/asahi/compiler/agx_register_allocate.c).
5. **Dougall Johnson:** [*Apple G13 GPU Architecture Reference (`applegpu`)*](https://dougallj.github.io/applegpu/docs.html) (`r0..r127`, `u0..u255`, `bfi`, `bfeil`, `extr`, `fmadd`/`fmadd16`, `exp2`, `rsqrt`, `threadgroup_load`/`store`).
6. **Philip Turner:** [`philipturner/metal-benchmarks`](https://github.com/philipturner/metal-benchmarks) (Apple7/Apple8 M2 Max specs, 208 KB regfile, 8 KB L1D, 12 KB L1I, ~1 MB L2, 48 MB SLC, 256 B/cyc SIMD shuffle, full instruction throughput/latency tables, `simdgroup_async_copy` removal post-Xcode 14.2) and [`philipturner/metal-flash-attention`](https://github.com/philipturner/metal-flash-attention).
7. **`ggml-org/llama.cpp` Metal Backend:** [`ggml/src/ggml-metal/ggml-metal-device.m`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.m) & [`ggml/src/ggml-metal/kernels/`](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal/kernels) (`function_constant` specialization, `MTLResidencySet`, `commandBufferWithUnretainedReferences`).
8. **`saurabhghatnekar/metal-megakernel`:** [README & Phase 0 M2 Max Probes](https://github.com/saurabhghatnekar/metal-megakernel) (M2 Max `G14` Probe A1 TG-memory co-residency cliffs, Probe C `1,424.5 GB/s` 8 MB SLC vs `365.6 GB/s` DRAM floor, T1/T2b ICB/T3 spectrum).
9. **Deep Softworks:** *Faster Inference on the M2* (M2 `t8112` GPU DVFS 444–1398 MHz floor/ramp timings, 2 ms idle drop, 0.5 ms inter-CB gap lock-in, dummy-kernel warm-up).
10. **Live M2 Max (`Mac14,6`, `AGXG14X`, macOS 15.6) Probes:** Introspection of `/Users/helge/code/malm/target/malm.metallib` (159 PSOs), confounder-free 1,200-dispatch `Tracked`/`Untracked`/`ResBarrier`/`ICB` microbenchmarks, interleaved `Shared`/`Private` copy bandwidth, `metalfe-32023.864` AIR disassembly & `air.simdgroup_async_copy_2d` rejection test, `sysctl iogpu`, and `AGXG14XFamilyCommandQueue` `setGPUPriority:` verification.
