# Apple Silicon / Metal 3 LLM Inference Runners & GPU Kernel Optimization Research

**Target Hardware:** Apple M2 Max (`Mac14,6`, `MTLGPUFamilyApple8` / Metal 3, 38-core GPU, 32-wide SIMDgroups, 32 GB LPDDR5 @ 400 GB/s peak, `maxBufferLength = 16 GiB`, `maxThreadgroupMemoryLength = 32 KiB`, default `recommendedMaxWorkingSetSize = 21.33 GiB`, macOS 15.6).  
**Target Model:** `Qwen4-35B-A3B` (`qwen4exp`, `UD-IQ4_XS` Shard 1 `19.10 GiB` + Shard 2 Engram `10.73 GiB`, 40 decoder layers + `blk.40` MTP, 30× Gated DeltaNet + 10× QSA `head_dim=256`, 8-of-256 MoE `d_ff=512` + 1 shared expert, 4-stream Hyper-Connections).  
**Measured M2 Max Baselines:** `336.4 GB/s` coalesced `float4` read (84.1% peak), `297.8 GB/s` Q4 GEMV proxy (74.4% peak, `~156.7 tok/s` raw decode roofline), vs `llama.cpp 1.2.0` baseline `25.89 tok/s` (`tg128`).

**Primary Source Snapshots Audited:**
- `ml-explore/mlx` @ [`eb476313de39`](https://github.com/ml-explore/mlx/tree/eb476313de39)
- `ml-explore/mlx-lm` @ [`bd0c171d51c5`](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5)
- `ggml-org/llama.cpp` @ [`fd36a77cf9f2`](https://github.com/ggml-org/llama.cpp/tree/fd36a77cf9f2)
- `Anemll/flash-moe` @ [`20f85917d96d`](https://github.com/Anemll/flash-moe/tree/20f85917d96d)
- `philipturner/metal-flash-attention` ([`main`](https://github.com/philipturner/metal-flash-attention))
- `tinygrad/tinygrad` ([`master`](https://github.com/tinygrad/tinygrad))
- `huggingface/candle` ([`main`](https://github.com/huggingface/candle)) & `EricLBuehler/mistral.rs` ([`master`](https://github.com/EricLBuehler/mistral.rs))

---

## 1. MLX (`ml-explore/mlx` & `mlx-lm`) Primary-Source Audit

MLX sustains ~75–85% of Apple Silicon's LPDDR5 bandwidth during decode by pairing register-minimal quantized GEMV kernels, concurrent Metal command encoding, bounded residency sets, and fused recurrent/MoE primitives. Notably, `mlx-lm` already contains a reference `qwen4_exp` model implementation ([`mlx_lm/models/qwen4_exp/layers.py`](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5/mlx_lm/models/qwen4_exp/layers.py)).

### 1.1 Quantized GEMV / Small-Batch MMA / MoE Gather Kernels

Source: [`mlx/backend/metal/kernels/quantized.h`](https://github.com/ml-explore/mlx/blob/eb476313de39/mlx/backend/metal/kernels/quantized.h), [`mlx/backend/metal/quantized.cpp`](https://github.com/ml-explore/mlx/blob/eb476313de39/mlx/backend/metal/quantized.cpp).

- **Zero-shift nibble extraction via pre-scaled activations (`load_vector` + `qdot`, `quantized.h:28-235`):**  
  For 4-bit weights, instead of shifting every nibble in the inner row loop (`(w >> 4) & 0xf`, `(w >> 8) & 0xf`, ...), `load_vector` pre-divides the activation vector once into registers: `x_thread[i]`, `x[i+1]/16.0f`, `x[i+2]/256.0f`, `x[i+3]/4096.0f`, while accumulating `sum` for the bias term. `qdot` then loads `uint16_t` (4 nibbles) and computes `x_thread[4*i] * (ws[i] & 0x000f) + ... + x_thread[4*i+3] * (ws[i] & 0xf000)` with **zero bit-shifts**, multiplying by `scale` once per group (`scale * accum + sum * bias`). This eliminates 3 integer shifts per 4 weights across all 4 output rows reused per activation load.
- **Decode GEMV geometry (`qmv_fast_impl`, `quantized.h:636-747`):**  
  Uses `num_simdgroups = 2` (64 threads/TG), `results_per_simdgroup = 4` (8 output rows/TG), `packs_per_thread = 2` (`values_per_thread = 16` for 4-bit → `block_size = 512` elements per SIMDgroup per K-step). Each SIMDgroup loads `x_thread[16]` once into registers and reuses it across 4 output rows (4× activation reuse, zero threadgroup memory, single `simd_sum` reduction). For small `K` (`D = 64` or `128`), `qmv_quad_impl` (`quantized.h:579-633`) drops to 4-lane quadgroups (`quad_sum`) so lanes never go idle.
- **Small-batch / Speculative-Decode Verification (`M = 2..16`) — TWO distinct kernels:**
  1. `qmv_wide_impl` (`quantized.h:909-1000`, `quantized.cpp:550-605`): streams `vecs_per_tg` (up to 8 for affine) input vectors against a single weight decode pass. Each lane decodes an 8-value sub-chunk into registers `w_dq[8]`, dots against all `vecs_per_tg` activations, and reduces over `k_lanes` (8 for affine, 16 for FP) via a `simd_shuffle_down` ladder.
  2. `affine_qmv_mma` (`quantized.h:1708-1923`, `quantized.cpp:711-764`): uses hardware `simdgroup_float8x8` (`mlx::steel::BaseMMAFrag<float, 8, 8>`) with `BK = 128`, `WK = 4` SIMDgroups splitting K, and the **FP16 magic-number bias trick** (`as_type<half2>(p[i] | 0x64006400) - half2(1024.0h)`) to convert packed unsigned nibbles to exact `half2` without integer-to-float ALU instructions. Crucially, `quantized.cpp:739-743` explicitly tunes for **M2 (`arch_gen < 15`)**: `BN = 32` when `TM == 1` (`M <= 8`) and `N % 32 == 0` (directly matching Malm's M4 MTP 2–4 token verification!).
- **MoE Gather-GEMV (`affine_gather_qmv_fast`, `quantized.h:2246-2305`; `GatherQMM::eval_gpu`, `quantized.cpp:2711-2770`):**  
  For decode (`M == 1`), MLX does **not** copy or repack routed expert weights: `adjust_matrix_offsets` reads `rhs_indices[expert]` in the kernel preamble, shifts `w`, `scales`, `biases` pointers straight into `[E, N, K]` storage, and invokes `qmv_fast_impl`. For batched prefill (`M == 1 && B >= 16 && right_sorted && B/E >= 4`), `gather_qmm_rhs` groups sorted token-expert pairs into GEMM tiles.
- **Prefill Steel GEMM (`steel/gemm/gemm.h:33-155`):**  
  Applies 16-byte threadgroup bank-conflict padding (`tgp_padding_a = 16 / sizeof(T)`) and Morton-like threadgroup tile swizzling (`swizzle_log`) to maximize 48 MiB SLC cache hit rates during prefill.

### 1.2 First-Class Gated DeltaNet Metal Kernels

Source: [`mlx/backend/metal/kernels/gated_delta_update.h`](https://github.com/ml-explore/mlx/blob/eb476313de39/mlx/backend/metal/kernels/gated_delta_update.h), [`mlx/backend/metal/gated_delta_update.cpp`](https://github.com/ml-explore/mlx/blob/eb476313de39/mlx/backend/metal/gated_delta_update.cpp).

MLX hard-specializes the exact Qwen4-35B-A3B Gated DeltaNet shape (`Dk = 128, Dv = 128, Hk = 16, Hv = 32`; `gated_delta_update.cpp:58-63`) into two Metal 3 kernels on M2 Max (note: `nax` / `C=16` is Apple10/M5-only):
1. **Decode / Short-T (`T <= 8`, `gated_delta_seq`, `gated_delta_update.h:269-396`):**  
   Grid `(32, Dv=128, B*Hv=32)`, threadgroup `(32, 4, 1)` → **1,024 threadgroups** across M2 Max's 38 cores. Each SIMDgroup owns one `dv` row of one head; each of the 32 lanes holds `n_per_t = Dk/32 = 4` FP32 state elements **entirely in registers** (`float state[4]`), using `simd_sum` for both `kv_mem = S @ k` and `out = S @ q`. Zero threadgroup memory; state is read once and written once per step (or across `T=2..4` MTP steps in registers!).
2. **Prefill (`T > 8`, `gated_delta_fused_chunk` with `C = 8`, `gated_delta_update.h:183-262`):**  
   Grid `(32, Dv/8=16, B*Hv=32)`, threadgroup `(32, 4, 1)`. Holds `simdgroup_float8x8 S_tile[16]` (all 128×8 elements for 8 `dv` rows) in registers, computes prefix decay via `simd_prefix_inclusive_sum(fast::log(g))`, forms the `8×8` WY-representation triangular inverse `Tinv = (I - strict_tril(beta * K K^T))^{-1}` in registers via **repeated squaring** (`for (step = 1; (1<<step) < 8; step++)`, only 2 `simdgroup_multiply` steps!), and updates `S_tile` with `simdgroup_multiply_accumulate`. Only `4 × 8` floats of threadgroup memory (`gamma_all`) are needed.

### 1.3 Command Buffer Batching & Sharded `MTLResidencySet`s

Source: [`mlx/backend/metal/device.cpp`](https://github.com/ml-explore/mlx/blob/eb476313de39/mlx/backend/metal/device.cpp), [`mlx/backend/metal/resident.cpp`](https://github.com/ml-explore/mlx/blob/eb476313de39/mlx/backend/metal/resident.cpp).

- **Concurrent encoding + aggressive batching (`device.cpp:642-825`):**  
  MLX uses `queue->commandBufferWithUnretainedReferences()` and `buffer->computeCommandEncoder(MTL::DispatchTypeConcurrent)` with `MTL::Fence`. On Apple Max (`arch == 's'`) and Ultra (`'d'`), `CommandEncoder::needs_commit()` batches up to `max_ops_per_buffer_ = 50` ops or `50 MiB` of temporary output before committing, keeping the GPU fed while the CPU encodes the next buffer.
- **Bounded multi-set `MTLResidencySet` (`resident.cpp:16-304`):**  
  Enabled on Metal 3 + macOS 15+. Crucially, MLX does **not** put all weights into one giant `MTLResidencySet`: it caps each set at `MLX_RESIDENCY_SET_MAX_PCT = 5%` of `recommendedMaxWorkingSetSize` (floored at 64 MiB), giving ~1 GiB sets on a 32 GB M2 Max. Each set calls `requestResidency()` once at creation, is attached to the command queue via `q->addResidencySets(...)` before commit, and supports an optional background refresh thread (`MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`) because **macOS can drop residency after GPU idle despite a standing `requestResidency()`**.
- **Qwen4 Hyper-Connection fusion in `mlx-lm` (`qwen4_exp/layers.py:689-712`):**  
  `GatedResidual` folds `input_mix_weight_down` (`[8192, 256]`) and `inject` (`[8192, 4]`) into a **single matmul** (`[8192, 260]`), halving Hyper-Connection GEMV launches.

---

## 2. `llama.cpp` (`ggml-metal`) Primary-Source Audit & Root Cause of `25.89 tok/s`

Source: [`ggml/src/ggml-metal/kernels/mul_mv.metal`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/ggml/src/ggml-metal/kernels/mul_mv.metal), [`mul_mv_mma.metal`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/ggml/src/ggml-metal/kernels/mul_mv_mma.metal), [`dequantize.h`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/ggml/src/ggml-metal/kernels/dequantize.h), [`gated_delta_net.metal`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/ggml/src/ggml-metal/kernels/gated_delta_net.metal), [`ggml-metal-device.cpp`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/ggml/src/ggml-metal/ggml-metal-device.cpp), [`ggml-metal-device.m`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/ggml/src/ggml-metal/ggml-metal-device.m), [`ggml-metal-ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/ggml/src/ggml-metal/ggml-metal-ops.cpp), [`ggml-metal-fusion.cpp`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/ggml/src/ggml-metal/ggml-metal-fusion.cpp), [`src/models/qwen4exp.cpp`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f2/src/models/qwen4exp.cpp).

### 2.1 How `ggml-metal` Implements Qwen4's Quant Formats & Ops

| Format / Op | Primary Kernel & Params (`ggml-metal-impl.h` / `ggml-metal-device.cpp`) | Inner-Loop Mechanics |
| :--- | :--- | :--- |
| **`IQ4_XS`** (`mul_mv` / `mul_mv_id`) | `kernel_mul_mv_iq4_xs_f32_impl` (`mul_mv.metal:3069-3162`); `N_SG=2`, `N_R0=2` (dense) / `N_R0_ID=4` (MoE), `smem=128B` | Copies 16-entry `kvalues_iq4nl_f` LUT into `shmem_f32[32]` + `threadgroup_barrier`. `ix = tiisg/16` (2 superblocks/iter = 512 elems); 16 scalar threadgroup-SRAM LUT loads per 8 weight bytes; 6-bit sub-block scale `(ls - 32) * xb.d`. |
| **`Q4_K`** (`mul_mv` / `mul_mv_id`) | `kernel_mul_mv_q4_K_f32_impl` (`mul_mv.metal:1631-1736`); `N_SG=2`, `N_R0=2` (dense) / `N_R0_ID=4` when `ne00 <= 1024` | `ix = tiisg/8` (**4 superblocks/iter = 1024 elems**). Uses shift-free nibble masking (`0x000F`, `0x0F00`, `0x00F0`, `0xF000`) with deferred `1/16` & `1/256` scaling. **NO `_rg2` variant for `ne00 == 512`!** |
| **`Q5_K`** (`mul_mv_id`) | `kernel_mul_mv_q5_K_f32_rg_impl<4, 2>` (`mul_mv.metal:1752`, `device.cpp:1551-1555`) | Explicitly adds `_rg2` (2 row-groups per SIMDgroup) **only** for `Q5_K` when `ne00 == 512`, acknowledging *"rows of 2 super-blocks leave half of the lanes idle"*. |
| **`Q6_K` / `Q8_0`** | `kernel_mul_mv_q6_K_f32_impl` (`N_SG=2, N_R0_ID=4`); `kernel_mul_mv_q8_0_f32_impl` (`N_SG=4, N_R0=2, smem=256B`) | `Q8_0` also has `mul_mv_mma.metal` (`0x6400` FP16 magic-bias + `simdgroup_float8x8` for `M=2..16`), whereas `IQ4_XS` has **neither** `mul_mv_ext` nor `mul_mv_mma` (`ggml-metal-ops.cpp:2878-2905`). |
| **`MUL_MAT_ID` (MoE)** | Decode: `kernel_mul_mv_id` (`mul_mv.metal:3685-3802`), grid `(ceil(N/(nr0*nsg)), 1, n_used * n_tok)`; Prefill: 3-kernel `map0` + `zero` + `mul_mm_id` (`ops.cpp:3103-3195`) | Decode indexes `src0s + i02 * nb02` directly (zero-copy). Prefill runs a single-TG `map0` histogram (`ne02` threads) + barrier + `mul_mm_id` tiled GEMM. |
| **`GATED_DELTA_NET`** | `kernel_gated_delta_net_impl<4>` (`gated_delta_net.metal:9-217`) | Register-resident `float ls[4]` (`NSG=4`, transposed state `[S_v, S_v, H, B]`, `simd_sum`), with cache write-through fusion (`GGML_METAL_FUSION_GDN_CACHE`, PR #25788). **Sequential-only (`for t = 0..ne22`) — no chunked `simdgroup_float8x8` prefill kernel.** |
| **`MTLResidencySet` & Sharding** | `ggml_metal_buffer_map` (`device.m:2376-2470`), `ggml_metal_rsets_init` (`device.m:976-1039`) | Files > `16 GiB` (`maxBufferLength`) are split into **overlapping** `newBufferWithBytesNoCopy:` views (`size_ovlp = max_tensor_size + 2 pages`) inside one `MTLResidencySet`. A 5 ms heartbeat thread calls `requestResidency()` for `keep_alive_s = 180`s, plus `ggml_metal_dummy_work()` works around a macOS 15 bug where residency memory isn't released if no GPU op ran (Apple Forums #839089 / `llama.cpp#25937`). |
| **Fusion & Encoding** | `ggml-metal-fusion.cpp:898-950`, `ggml-metal-context.m:565-610` | Fuses `RMS_NORM+MUL+ADD`, `SSM_CONV+SILU`, `GDN+CACHE_CPY`, `TOPK_MOE`, `MOE_REDUCE`, `ADD` chains. Default `n_cb=1` splits the graph into **256-node chunks** committed incrementally using `commandBufferWithUnretainedReferences` + concurrent compute encoder. |

### 2.2 Exact Diagnosis: Why `llama.cpp` Only Achieved `25.89 tok/s` (6× Below M2 Max Roofline)

Auditing `qwen4exp.cpp` + `ggml-metal` against the `Qwen4-35B-A3B` `UD-IQ4_XS` tensor layout exposes **six concrete, verified bottlenecks**:

1. **Unified Memory / Working-Set Thrashing on 32 GB (`iogpu.wired_limit_mb=0`):**  
   Shard 1 (`19.10 GiB`) exceeds M2 Max's `16 GiB` `maxBufferLength`, so `ggml_metal_buffer_map` creates two overlapping `newBufferWithBytesNoCopy:` buffers inside one `MTLResidencySet`. Combined with KV/state/activations, GPU wired memory sits right on macOS's `21.33 GiB` default `recommendedMaxWorkingSetSize` cap. Simultaneously, `-lm mmap -ot per_layer_token_embd=CPU` faults pages from the `10.73 GiB` Shard 2 through the OS unified page cache, competing directly with Metal's wired residency set and causing driver/pager stalls on every token.
2. **Synchronous, Uncached Host-Side Engram (`per_layer_token_embd`) Stalling Layer 1:**  
   In `qwen4exp.cpp:1759-1838`, `llm_graph_input_qwen4exp_ple::set_input` hashes n-grams on CPU and relies on `ggml_get_rows` on CPU over mmap'd Shard 2 (`16 × 72 B` random `IQ4_NL` rows/token). Without `F_NOCACHE` parallel `pread` overlapped with Layer 0 GPU execution or a Zipfian userspace LRU cache, random NVMe page faults (measured at **1.82 ms serial** in `probes/nvme_engram_probe.c`) sit on the critical path AND pollute the OS buffer cache.
3. **50% Idle SIMD Lanes on ALL 40 Layers of `ffn_down_exps` (`Q4_K`, `K = 512`):**  
   `ffn_down_exps` accounts for `5,760 MiB` (33% of all routed expert weights). In `ggml-metal-device.cpp:1538-1556`, `llama.cpp` implemented the `ne00 == 512` two-row-group fix (`_rg2`) **only for `GGML_TYPE_Q5_K`**, leaving `GGML_TYPE_Q4_K` on `kernel_mul_mv_id_q4_K_f32_r4`. In `mul_mv.metal:1647,1676`, `ix = tiisg/8` (`0..3`) loops `for (int ib = ix; ib < nb; ib += 4)`. With `K = 512` (`nb = 2`), **lanes 16–31 (50% of every SIMDgroup) execute zero iterations**, halving effective SIMD utilization and cutting active memory requests in half on every MoE down-projection.
4. **Unfused MoE & Hyper-Connection Dispatch Overhead:**  
   Per layer (`qwen4exp.cpp:589-640, 1600-1655`), `llama.cpp` dispatches separate kernels for: `ffn_gate_exps` (`mul_mv_id`), `ffn_up_exps` (`mul_mv_id`), SwiGLU, `ffn_down_exps` (`mul_mv_id`), `moe_reduce`, plus the entire shared expert (`gate`, `up`, SwiGLU, `down`, `shared_gate`, `sigmoid`, `mul`, `add`), plus two `GatedResidual` Hyper-Connection blocks (`build_hc_mix` + `build_hc_combine`). On `Qwen4-35B-A3B`'s small active expert matrices (`[512, 2048]` = only `544 KB` in `IQ4_XS` → ~1.8 µs at 300 GB/s!), launching `gate_exps` and `up_exps` separately doubles activation reads, intermediate DRAM writes, and GPU barrier overhead.
5. **`IQ4_XS` Kernel Overhead & Missing Small-Batch Specialization:**  
   `kernel_mul_mv_iq4_xs_f32_impl` executes a `threadgroup_barrier` to populate `shmem_f32[32]` on every threadgroup, performs 16 scalar threadgroup-memory LUT reads per 8 weight bytes, and dispatches only `512 / (4 × 2) = 64` TGs × 8 experts = 512 TGs per `gate`/`up` matrix. Furthermore, `IQ4_XS` lacks `mul_mv_ext` and `mul_mv_mma` kernels (`ops.cpp:2878-2905`), so any small-batch verification (MTP `M=2..4`) would fall back to either `M`× repeated `mul_mv` or padded 64×32 `mul_mm`!
6. **No Chunked WY-Form DeltaNet Prefill (`pp4096` drop) & No `blk.40` MTP:**  
   `gated_delta_net.metal` only loops sequentially over `t`, contributing to the `pp512` (`809 tok/s`) → `pp4096` (`291 tok/s`) degradation compared to MLX's `C=8` `simdgroup_float8x8` chunked kernel; and `blk.40` MTP (already resident inside Shard 1) is unused in `tg128`.

---

## 3. Custom Apple Silicon / Metal LLM Runners & Ecosystem Lessons

| Project / Source | Architecture & Quant Path | Verified Techniques Worth Adopting | Limitations / Dead-Ends |
| :--- | :--- | :--- | :--- |
| **`Anemll/flash-moe`** ([`shaders.metal`](https://github.com/Anemll/flash-moe/blob/20f85917d96d/metal_infer/shaders.metal), [`infer.m`](https://github.com/Anemll/flash-moe/blob/20f85917d96d/metal_infer/infer.m)) | Pure C/ObjC + raw Metal 3 MoE engine streaming experts from SSD | • **Fused `gate+up+SwiGLU`** (`shaders.metal:242-292`): reads `x` once, computes both projections + `silu(g)*u` in one kernel.<br>• **2 MiB buffer alignment for `pread` DMA** (`infer.m:1349-1350`): observed **3.6× faster DMA** vs 16 KB alignment.<br>• **Double-buffered async `pread` + batched single-CB multi-expert dispatch** (`infer.m:16-39`): 3 CBs/layer max, last CB submitted async.<br>• **`fma(nibble, scale*x, bias*x)`** (`shaders.metal:420-439`) + `uint4` 128-bit coalesced weight loads (`dequant_matvec_4bit_v4`). | • Per-thread `float lut[16]` rebuilt per group (`v5`, `shaders.metal:489-504`) burns 16 FP32 registers/thread, hurting occupancy vs MLX's zero-shift `qdot` or `0x6400` trick.<br>• Found naive cold-fd `F_NOCACHE` lost to OS page cache when streaming *repeated* experts without a userspace cache (`infer.m:313-315`) — reinforcing why Malm **must pair `F_NOCACHE` with its own 512 MiB–1 GiB Zipfian LRU**. |
| **`philipturner/metal-flash-attention`** ([`README.md`](https://github.com/philipturner/metal-flash-attention/blob/main/README.md)) | JIT-compiled Metal 3 FlashAttention with `simdgroup_matrix` | • Proves M1/M2 sustains **85–86% ALU utilization at `D = 256`** (exact Qwen4 QSA head dim!) by adding a **3rd blocking dimension along `D`** and warping attention tile aspect ratios (`16–32` parallel × `80–128` traversal) to minimize register spill bandwidth.<br>• Avoids FP32 atomics completely. | • **Metal `bfloat` trap on M1/M2 (`Apple7/Apple8`)**: Metal's `bfloat` uses IEEE-compliant software rounding on M1/M2 (hardware BF16 was introduced in M3/`Apple9`). Use `half` or bit-shifted `as_type<float>(uint(bf16) << 16)` in hot M2 Max kernels!<br>• No native FP32 `atomic<float>` (emulated CAS loop). |
| **`tinygrad`** ([`ops_metal.py`](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_metal.py)) | Python compiler lowering static compute graphs to Metal ICBs | • **`MTLIndirectCommandBuffer` (`MTLIndirectCommandTypeConcurrentDispatch`, `ops_metal.py:251-265`)**: encodes an entire decode graph once into an ICB and replays hundreds of kernels with a single `executeCommandsInBuffer:withRange:` call, eliminating per-token ObjC/CPU encoding latency.<br>• Direct `MTLCodeGenServiceBuildRequest` caching (`-fmodules-cache-path`) drops shader compile time from 250 ms → 8 ms. | • **Critical M2 Max (`Apple8`) ICB quirk (`ops_metal.py:105-110`):** On `gpu_tier < 9` (M1/M2), the encoder must still call `useResources:count:usage:` AND bind each pipeline with a 0-threadgroup dummy dispatch before `executeCommandsInBuffer`.<br>• Static ICBs cannot dynamically change grid sizes without patching an argument buffer. |
| **`huggingface/candle`** ([`quantized.metal`](https://github.com/huggingface/candle/blob/main/candle-metal-kernels/src/metal_src/quantized.metal)) & **`mistral.rs`** ([`quantized.metal`](https://github.com/EricLBuehler/mistral.rs/blob/master/mistralrs-quant/src/metal_kernels/quantized.metal)) | Rust Metal runners (`candle` = GGML port; `mistral.rs` = MLX Steel + GGML + PagedAttention) | • `mistral.rs` proves adapting MLX's Steel + affine quantized kernels into a non-Python native runtime works cleanly and pairs well with PagedAttention KV pools. | • `candle`'s `quantized.metal` is a direct port of `ggml-metal`, inheriting the exact same `Q4_K` `K=512` idle-lane and `IQ4_XS` unfused bottlenecks. |
| **Apple Neural Engine (`Anemll/anemll`, `maderix/ANE`)** | CoreML / private `_ANEClient` NPU execution | • Useful only for small, dense, static-shape models when GPU power budget is constrained. | **Dead-end for `Qwen4-35B-A3B`:** requires static compile-time shapes, cannot execute dynamic top-8-of-256 MoE gather/routing, forces CPU/GPU round-trips on unsupported ops (custom RMSNorm hacks), suffers 5–9% peak utilization on fragmented graphs (`maderix/ANE`), and cannot match M2 Max's 336 GB/s GPU memory bandwidth. |

---

## 4. Concrete Architectural Blueprint & Optimization Checklist for `malm` (M2 Max)

Directly mapping the verified primary-source findings onto `malm`'s `Qwen4-35B-A3B` (`UD-IQ4_XS`) runner:

1. **Fix `Q4_K` `K=512` Idle Lanes + Fuse MoE `gate_exps + up_exps + SwiGLU` (Highest Decode ROI):**
   - For `ffn_down_exps` (`Q4_K`, `K=512`, `nb=2`): assign **2 row-groups per SIMDgroup** (`RG=2`, 16 lanes per output row across the 2 superblocks, `simd_shuffle_down` over 16 lanes instead of `simd_sum` over 32) so 100% of SIMD lanes stay active—immediately eliminating `llama.cpp`'s 50% lane waste on 33% of MoE weights.
   - For `ffn_gate_exps` + `ffn_up_exps` (`IQ4_XS`, `K=2048, N=512`): build a **single fused `moe_gate_up_swiglu_iq4_xs` kernel** reading `x` once into registers, computing `gate` and `up` rows together per active expert (`z = 0..7`), applying `silu(gate) * up` in registers, and writing a single `[8, 512]` intermediate (eliminating 1 full kernel dispatch, 1 barrier, 1× `x` read, and 2× intermediate writes per layer × 40 layers).
   - For `IQ4_XS` LUT lookup: benchmark **`constant float kvalues_iq4nl_f[16]`** (Apple GPU constant-cache broadcast, zero `threadgroup_barrier` and zero `shmem` allocation) vs threadgroup SRAM, and consider **offline weight repacking** of `IQ4_XS` / `Q4_K` into MLX-style SoA / 128-bit `uint4`-coalesced tiles (or keeping GGUF zero-copy in M2 and benchmarking repacked MoE in M2.5).
2. **Eliminate Unified Memory Contention (`iogpu.wired_limit_mb` + Clean Sharded `MTLResidencySet` + `F_NOCACHE` Zipfian LRU):**
   - Raise `sudo sysctl iogpu.wired_limit_mb=26624` (~26 GiB wired budget, leaving 6 GiB for macOS).
   - Shard Shard 1 (`19.10 GiB`) into **non-overlapping 16 KB-aligned `MTLBuffer` slabs** (`<= 4 GiB` each, well under the `16 GiB` `maxBufferLength`, avoiding `llama.cpp`'s overlapping `newBufferWithBytesNoCopy:` regions).
   - Group slabs into **multiple ~1–2 GiB `MTLResidencySet`s** (following MLX `resident.cpp`'s 5% cap), attach via `addResidencySets:` on the `MTLCommandQueue`, keep alive with periodic `requestResidency()` if idle, and issue a minimal blit/compute op on init (`llama.cpp#25937` workaround).
   - Serve Shard 2 Engram (`10.73 GiB`) strictly via **`F_NOCACHE` 8-thread `pread` + 512 MiB–1 GiB userspace Zipfian LRU** overlapped with Layer 0 GPU execution so Engram reads **never** enter the OS page cache or evict wired Metal weights.
3. **Dual-Path Gated DeltaNet Kernels (Match MLX `gated_delta_update.h`):**
   - **Decode (`T <= 8`, incl. MTP verify):** 1 SIMDgroup per `(hv, dv)` (`grid = (32, 128, 32)`, `tg = (32, 4, 1)`), holding `float state[4]` in registers, computing `T` steps in-register with zero threadgroup memory and fused state write-back.
   - **Prefill (`T > 8`):** port MLX's `C=8` WY-form `simdgroup_float8x8` chunked kernel (`gated_delta_fused_chunk`) with repeated-squaring `Tinv` so `pp4096`+ scales cleanly instead of dropping like `llama.cpp`.
4. **M2-Specific Microarchitectural Rules (`MTLGPUFamilyApple8`):**
   - **Never use MSL `bfloat` in hot M2 Max kernels** (software-emulated on Apple8); unpack `BF16` tensors (`ple_key`, `ple_value`, `indexer.{q,k}_proj`) via `as_type<float>(uint(u16) << 16)` or convert to `half`/`float` on load.
   - **Fold Hyper-Connections (`GatedResidual`)** into a single `[8192, 260]` down+inject GEMV (`mlx-lm` pattern) + fused `RMSNorm + mix` and fused `inject` kernels.
   - **For M4 MTP Verification (`M = 2..4` draft tokens):** implement small-batch **`simdgroup_float8x8` MMA + `0x6400` FP16 magic-bias** (`BN=32`, `BK=128`, `WK=4`) for `Q4_K`/`Q8_0` and a register-reused `qmv_wide`-style kernel for `IQ4_XS` so verifying 3–4 draft tokens costs ~1.15× a single decode step instead of 3–4×.
   - **Command Encoding:** use `commandBufferWithUnretainedReferences` + `MTLDispatchTypeConcurrent` + `MTLFence`, committing ~1 command buffer per 1–2 layers (~40–50 ops) to overlap CPU encoding with GPU execution; explore `MTLIndirectCommandBuffer` (with the Apple8 `useResources` + dummy-bind preamble from `tinygrad`) only after kernel fusion if CPU encode still exceeds >3% of step time.
5. **QSA (`head_dim = 256`) Attention:**
   - Adopt `metal-flash-attention`'s `D`-blocking strategy (splitting `D=256` across register tiles to avoid register spills on M2 Max) for prefill and `mlx-lm`'s sparse gather-SDPA path for decode once `kv_len > 2048`.
