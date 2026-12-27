# SSD/NVMe Streaming, Engram Paging, and Memory-Constrained MoE Inference on Apple Silicon

**Target System:** `malm` running `Qwen4-35B-A3B` (`UD-IQ4_XS`) on a 32 GB Apple M2 Max (`Mac14,6`, macOS 15.6, 16 KB VM page size, 4 KB APFS block size, 400 GB/s unified memory).  
**Model Footprint:** Shard 1 MoE backbone = **19.10 GiB** (`19,565 MiB`, GPU-resident); Shard 2 Engram `per_layer_token_embd.weight` = **10.73 GiB** (`10,986 MiB`, `IQ4_NL`, `160,003,584` rows × `72` bytes/row, 16 lookup heads/token injected at **Layer 1**).  
**Hardware Probe Baseline (`probes/nvme_engram_probe.c`):** `F_NOCACHE` 16 KB random `pread` = **108.5 µs** p50 (1 row), **1,818.6 µs** p50 (16 rows serial), **379.2 µs** p50 (16 rows across 8 threads, including `pthread_create` overhead).  
**Engine Baseline:** `llama.cpp 1.2.0` (`llama-bench -lm mmap -lzm on -ot per_layer_token_embd=CPU`) = **25.89 tok/s** (`38.62 ms/tok`) vs M2 Max Q4 decode roofline of **~156.7 tok/s** (`6.38 ms/tok`).

---

## Executive Summary: Top 5 Actionable Findings for `malm`

1. **Never use `mmap` + `madvise(MADV_WILLNEED)` for Engram on macOS (why `llama.cpp` stalls).** XNU's `vm_map_willneed()` (`osfmk/vm/vm_map.c`) faults pages sequentially through the Unified Buffer Cache (UBC), polluting the 32 GB page cache against Metal's wired working set, while `llama.cpp` additionally schedules `ggml_get_rows` on `per_layer_token_embd` as **graph node 0** before Layer 0 starts (`src/models/qwen4exp.cpp` L550–555). Replace completely with a persistent **8-thread `pread` pool** using `F_NOCACHE` + `F_RDAHEAD(0)`.
2. **Enforce strict 4 KB alignment on every `F_NOCACHE` `pread` or XNU silently falls back to the UBC.** In XNU `bsd/vfs/vfs_cluster.c` (`cluster_read_direct`, L5503–5517), any `pread` whose file offset OR user buffer pointer is not aligned to `mnt_devblocksize` (4096 B on Apple Silicon APFS) sets `misaligned = 1` and routes the entire read through `cluster_read_copy` (cached I/O). Never call `pread(fd, buf, 72, row * 72)`; round down to 4 KB (or 8 KB on the 1.73% of rows straddling a 4 KB boundary) into a `posix_memalign(16384)` scratch slab, then slice the 72 bytes.
3. **Skip `dispatch_io` and POSIX `aio_read` on macOS.** `libdispatch`'s `dispatch_io` (`swift-corelibs-libdispatch/src/io.c`, `_dispatch_disk_perform`) enforces a per-disk `disk->io_active` lock (queue depth = 1), allocates per-op buffers via `posix_memalign`, and issues `F_RDADVISE` (UBC-polluting). macOS POSIX `aio_read` is kernel-thread-emulated and hard-capped at `kern.aiothreads = 4` and `kern.aioprocmax = 16` (`bsd/kern/kern_aio.c`, verified via `sysctl`), which halves concurrency and returns `EAGAIN` on MTP batches (>16 rows).
4. **A 512 MiB–1 GiB scan-resistant hot-row cache is mandatory to fit NVMe I/O inside Layer 0's ~160–220 µs compute window.** At 150 tok/s (`6.6 ms/tok`), Layer 0 takes only **~165–220 µs**—shorter than a cold 16-row burst (`379 µs` p50, `2.0 ms` p95). A 512 MiB 4-way set-associative **W-TinyLFU / SLRU** cache holds **~6.71M** `IQ4_NL` rows (80 B/slot with 8 B tag+freq) and achieves **~68–84% hit rate** under Zipfian $N$-gram skew ($s \in [0.9, 1.0]$), cutting NVMe misses from 16 to **2.5–5 rows/token** (~115–175 µs across 8 persistent threads) and hiding latency completely behind Layer 0.
5. **macOS memory safety requires `iogpu.wired_limit_mb=26624`, `MTLResidencySet` + idle keep-alive, and `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` (not `os_proc_available_memory`).** Apple's macOS 15.6 SDK marks `os_proc_available_memory()` as `API_UNAVAILABLE(macos)` (`<os/proc.h>` L85). Use `MTLDevice.recommendedMaxWorkingSetSize` / `currentAllocatedSize`, `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`, `task_info(TASK_VM_INFO)`, and `MTLResidencySet` (`requestResidency` + lightweight keep-alive heartbeat) while keeping Engram cold reads completely off the UBC (`F_NOCACHE`).

---

## 1. Primary-Source Audit: `llama.cpp`, `vLLM`, `SGLang`, and Unsloth

### 1.1 How `llama.cpp` Currently Implements `--lazy-mode` and `per_layer_token_embd`

Direct inspection of `ggml-org/llama.cpp` source and PR history reveals the exact mechanics of Engram/PLE offloading:

* **PR #27794** ([`llama: model_loader: add TENSOR_READ_LAZY`](https://github.com/ggml-org/llama.cpp/pull/27794), merged 2026-08-27, `ngxson`) and **PR #27837** ([`llama: improve TENSOR_READ_LAZY handling`](https://github.com/ggml-org/llama.cpp/pull/27837), merged 2026-08-30):
  * `src/models/qwen4exp.cpp` (L256–257) marks `per_layer_token_embd.weight` with `TENSOR_READ_LAZY`.
  * `src/llama-model-loader.cpp` (`llama_model_loader::lazy_read::add`, L1184–1212, L1369–1374): when `--lazy-mode on` (or `auto` and `ggml_nbytes(t) > 4 GiB`), forces the tensor onto the CPU host buffer type backed by `mmap`, excluding its byte range from eager startup prefetch (`ranges_complement` in `src/llama-mmap.cpp` L685–703) and issuing `posix_madvise(..., POSIX_MADV_RANDOM)` on the lazy range (`src/llama-mmap.cpp` L746–748).
  * Note: `-ot` overrides were silently ignored on lazy tensors until open **PR #35505** ([`llama : make -ot apply to TENSOR_READ_LAZY tensors`](https://github.com/ggml-org/llama.cpp/pull/35505)), and fit-memory calculations miscounted lazy weights until open **PR #35010** ([`common : exclude lazy weights from fit memory`](https://github.com/ggml-org/llama.cpp/pull/35010)).
* **PR #31185** ([`feat: external PLE file loading`](https://github.com/ggml-org/llama.cpp/pull/31185), merged 2026-11-09, `pwilkin`): adds `--ple` / `--shard` so the PLE GGUF shard can live on a separate NVMe drive and be shared across backbone quantizations.
* **PR #34074** ([`load_tensors: disable mmap prefetch on oversized models`](https://github.com/ggml-org/llama.cpp/pull/34074), merged 2026-12-16): stops startup `mmap` prefetch from evicting early shards when total model size exceeds RAM.
* **Per-step runtime lookup path in `llama.cpp` (`master`):**
  1. `llm_graph_input_qwen4exp_ple::set_input()` (`src/models/qwen4exp.cpp` L1688–1771) computes the 16 `uint64_t` multiplicative-XOR n-gram row indices on the CPU, then calls `llama_prefetch_rows(ple, idx.data(), idx.size())` (`src/llama-impl.cpp` L22–40).
  2. `llama_prefetch()` (`src/llama-mmap.cpp` L1065–1140) page-aligns and merges the 16 row addresses, then runs a **single-threaded loop** calling `madvise(range.addr, range.size, MADV_WILLNEED)` for each distinct 16 KB page (L1129–1135).
  3. Immediately afterward, `llama_model_qwen4exp::graph::graph()` (`src/models/qwen4exp.cpp` L550–555) places `ple_emb = build_inp_ple(mctx_hyb)` + `ggml_build_forward_expand(gf, ple_emb)` **before `build_inp_embd(model.tok_embd)` and before Layer 0**!
  4. `build_inp_ple` builds a CPU `ggml_get_rows(model.per_layer_tok_embd, rows)` node, which splits the compute graph across CPU and Metal, faults the 16 `mmap` pages synchronously on the CPU, dequantizes `IQ4_NL` → `F32`, and copies `ple_emb` to Metal before Layer 0 runs.

### 1.2 Forensic Breakdown: Why `llama-bench` Hit Only 25.89 tok/s (38.62 ms/tok) on 32 GB M2 Max

| Bottleneck | Exact Mechanism (Primary Source) | Impact on 32 GB M2 Max |
| :--- | :--- | :--- |
| **1. Serial, synchronous `MADV_WILLNEED` + Node-0 gather stall** | `src/llama-mmap.cpp` L1129–1135 issues 16 serial `madvise(MADV_WILLNEED)` calls; XNU's `vm_map_willneed()` (`osfmk/vm/vm_map.c` L16879) pre-faults pages serially via `vm_pre_fault_with_info`. Worse, `src/models/qwen4exp.cpp` L552–554 places `ggml_get_rows` at node 0 before Layer 0. | Adds ~1.8–4 ms/tok of unhidden NVMe + page-fault latency on cold rows (matches our serial 16-row probe: `1.82 ms` p50, `7.75 ms` p95). |
| **2. UBC page-cache pollution vs 21.33 GiB Metal cap** | Default `iogpu.wired_limit_mb=0` caps `recommendedMaxWorkingSetSize` at **21.33 GiB** (`21,845 MiB`). Backbone (`19.10 GiB`) + KV + Metal scratch sits at ~20.5–21.5 GiB. Every `mmap` fault into the 10.73 GiB Engram file inserts 16 KB pages into macOS's UBC, triggering VM compression/eviction and Metal residency churn. | Turns steady-state decode into intermittent page-in/re-wire stalls; drives `llama-bench` stddev to ±1.78 tok/s. |
| **3. No RAM hot-row cache & CPU/GPU graph split** | `llama.cpp` keeps zero quantized row cache in RAM for `per_layer_token_embd`, re-faulting and splitting the ggml backend scheduler on every step (`CPU` `GET_ROWS` → `Metal` transfer). | Eliminated in open **PR #33976** (`+14.6%` decode, `+31.8%` prefill even with a tiny 36 MiB 4-way cache on RTX 4070). |
| **4. Metal unified-memory blit overhead & unfused `qwen4exp` ops** | `ggml-metal` submits redundant GPU blit copies on idle shared-memory transfers (open **PR #34165**, up to `2.09×` speedup on 32 GB Apple M5 MoE offload) and dispatches separate Metal kernels for Hyper-Connections, DeltaNet, QSA, and 8-of-256 MoE without M2 Max fusion. | Major share of the remaining ~30+ ms/tok gap between 25.89 tok/s and the ~156.7 tok/s Q4 bandwidth roofline. |
| **5. Native `blk.40` MTP unused** | `Qwen4-35B-A3B` ships a 2B MTP draft layer (`blk.40`) already loaded inside Shard 1, unused in `tg128`. | Leaves a `1.7×–2.2×` speculative verification multiplier on the table. |

### 1.3 Emerging Optimizations Across `llama.cpp`, `vLLM`, `SGLang`, and Unsloth

* **`llama.cpp` Open PRs Directly Validating `malm`'s Design:**
  * **PR #33976** ([`qwen4exp : cache hot PLE rows in RAM and upload dequantized embeddings`](https://github.com/ggml-org/llama.cpp/pull/33976)): 4-way set-associative RAM cache (`131,072 × 4 = 524,288` rows = 36 MiB for `IQ4_NL`), host-side dequantization directly into an `F32` GPU input tensor, eliminating the CPU/GPU graph split and per-step `std::vector` allocations.
  * **PR #34015** ([`qwen4exp : defer PLE gather to first PLE layer when lazily prefetched`](https://github.com/ggml-org/llama.cpp/pull/34015)): defers `build_inp_ple` until immediately before Layer 1 (`hparams.is_ple(il)`), allowing prefetch to overlap with `tok_embd`, `hc_init`, and Layer 0.
  * **PR #34165** ([`metal : avoid redundant blit copies on unified memory`](https://github.com/ggml-org/llama.cpp/pull/34165)): replaces Metal blit command buffers with direct CPU `memcpy`/`memmove` when the Metal queue is idle on unified memory (`MTLStorageModeShared`), yielding `+7.1%` to `+109.2%` (`2.09×`) decode speedups on 32 GiB Apple Silicon.
  * **PR #34174** ([`llama : keep the K/V of sparse attention layers in a mapped file (--kv-offload-dir)`](https://github.com/ggml-org/llama.cpp/pull/34174), merged 2026-12-21): relevant if `malm` later scales QSA KV cache toward 256K–1M context.
* **`vLLM` (`vllm-project/vllm`):**
  * `Qwen4ExpPLEDiskOffloadEmbedding` (`vllm/models/qwen4_exp/nvidia/ngram_embedding.py` L98–196; docs: [`docs/features/engram.md`](https://github.com/vllm-project/vllm/blob/main/docs/features/engram.md)): allocates `torch.empty(0)` for the table, resolves shard file paths and offsets, **deduplicates and sorts row IDs** (`unique(return_inverse=True)`), merges contiguous page runs, issues `os.posix_fadvise(..., POSIX_FADV_WILLNEED)` across runs, then reads with `os.preadv()`.
  * Open **PR #74482** ([`Support Engram disk offload for DeepSeek V4.1`](https://github.com/vllm-project/vllm/pull/74482)): extends disk offload to DeepSeek-V4.1's 104 GiB NVFP4 Engram tables using `MADV_RANDOM` + a **small host thread pool** to gather distinct rows into a compact staging buffer and remap hash IDs, dropping pinned host RAM from ~120 GB to ~26 GB.
* **`SGLang` (`sgl-project/sglang`):**
  * Open **PR #59994** ([`Ssd engram offload`](https://github.com/sgl-project/sglang/pull/59994)) and **PR #61351** ([`Overlap single-node Engram offload work on a side stream`](https://github.com/sgl-project/sglang/pull/61351)): runs hashing, host gather, and even the Engram `WKV` projection on a dedicated side stream overlapped behind preceding decoder layers, joining via an event immediately before the Engram context gate.
* **Unsloth Qwen4-35B-A3B Guide:**
  * Quantizes Shard 2 (`per_layer_token_embd.weight`) to `IQ4_NL` (10.73 GiB) while keeping Shard 1 backbone in `UD-IQ4_XS` / `UD-Q4_K_XL` (19.10 GiB), and recommends `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` (or `--ple <custom_engram.gguf>`) so 24–32 GB machines keep the backbone GPU-resident and stream Engram from NVMe. However, Unsloth's guide relies on `llama.cpp`'s stock `mmap` path, inheriting all macOS UBC/serial-fault penalties above.

---

## 2. Primary Literature: Flash/NVMe Inference & Conditional Memory

### 2.1 Apple "LLM in a Flash" (Alizadeh et al., [arXiv:2312.11514v2](https://arxiv.org/abs/2312.11514))

Apple's foundational study benchmarked flash-backed LLM inference directly on **Apple Silicon (M1 Max 1 TB SSD & M2 MacBook Pro 2 TB SSD)** using `fcntl(fd, F_NOCACHE, 1)` + `purge` to measure true uncached NVMe performance:

* **Empirical Apple Silicon Flash Physics (§2.2):** An M2 2 TB NVMe sustains **>6 GiB/s** on 1 GiB sequential reads, but small random reads are dominated by fixed per-I/O latency (OS syscall, APFS extent lookup, NVMe driver, interrupt, NAND page read). Apple found that **multi-threaded reads of ≥32 KiB chunks** are required to saturate flash throughput; reading slightly more data in a single aligned chunk and discarding unused bytes often beats issuing multiple smaller random reads.
* **Core Techniques & Quantified Gains (Table 2, OPT-6.7B FP16 on M1 Max with 50% DRAM):**
  * Naive full streaming: `13.4 GB` read @ `6.10 GB/s` → `2,130 ms/tok`.
  * Hybrid (attention/embeddings resident) + Predictor + **Windowing** (caching last $k=5$ tokens' active neurons in DRAM, reducing flash transfer from `0.9 GB` → `0.2 GB`): drops I/O latency from `738 ms` → `164 ms`.
  * Adding **Row-Column Bundling** (concatenating up-proj column $i$ and down-proj row $i$ into a single contiguous `32 KiB` chunk): increases effective random throughput from `1.25 GB/s` → `2.25 GB/s`, halving I/O latency again to **`87 ms`** (4–5× CPU speedup, 20–25× GPU speedup overall).
* **DRAM Memory Management (§3.3):** Reallocating/rewriting active DRAM matrices on every token cost `65 ms/tok` on M1 Max—half the flash time! Apple's fix: **pre-allocate fixed-capacity slabs** at startup and use swap-with-last compaction so decode performs **zero heap allocations**.
* **What Transfers to `malm` (and What Does Not):**
  * *Transfers directly:* `F_NOCACHE` multi-threaded reads, pre-allocated zero-malloc cache slabs, and exploiting temporal reuse across tokens.
  * *Does NOT transfer:* Row-column / co-activation bundling does **not** work across `Qwen4-35B-A3B`'s 16 Engram heads because each head hashes the same n-gram modulo a distinct prime (~10M) into 16 disjoint table ranges; co-accessed rows are uncorrelated across heads.

### 2.2 DeepSeek "Engram" Paper (Cheng et al., [arXiv:2601.07372v1](https://arxiv.org/abs/2601.07372), GitHub: [`deepseek-ai/Engram`](https://github.com/deepseek-ai/Engram))

* **Deterministic Addressing & Early-Layer Co-Design (§2.5):** Unlike MoE routing (which depends on runtime hidden states), Engram indices depend **strictly on the input token IDs**. Placing Engram at early layers (Layer 2 in Engram-27B; **Layer 1 in `Qwen4-35B-A3B`**) is a deliberate accuracy-vs-latency trade-off: early injection relieves the backbone from reconstructing static lexical patterns, while preceding layer(s) create an async prefetch overlap window.
* **Zipfian Multi-Level Cache Hierarchy (§2.5):** Natural language $N$-grams follow a heavy-tailed Zipfian distribution (Piantadosi 2014; Chao & Zipf 1950), motivating a **GPU HBM / Unified RAM hot cache + NVMe SSD cold tail**.
* **Empirical Offload Overhead (§6.4, Table 4):** On NVIDIA H800, offloading a **100B-parameter Engram table** entirely to host DRAM (0% HBM cache, every lookup crossing PCIe, overlapped with Block 0) reduced throughput by only **1.9% on Dense-4B** (`9,031.62 → 8,858.28 tok/s`) and **2.8% on Dense-8B** (`6,315.52 → 6,140.02 tok/s`).

### 2.3 Follow-Up Offloading & Sparse Caching Systems

| System / Paper | Primary Source | Key Mechanism | Lesson for `malm` |
| :--- | :--- | :--- | :--- |
| **PowerInfer** | Song et al., SOSP 2024 ([arXiv:2312.12456](https://arxiv.org/abs/2312.12456)) | Power-law neuron locality: permanently pin hot neurons in GPU VRAM; execute cold tail on CPU. | Validate static/warm-pinned hot set + dynamic cache for Engram; keep CPU NEON dequant for the 16 fetched `IQ4_NL` rows (`16 × 128 = 2,048` floats = **8 KiB**!), avoiding Metal transfer of quantized rows. |
| **PowerInfer-2** | Xue et al., 2024 ([arXiv:2406.06282](https://arxiv.org/abs/2406.06282)) | Neuron-cluster flash I/O pipelining + segmented neuron cache + correlated gate/up/down bundling on mobile UFS flash (`11+ tok/s` for 47B MoE on smartphone). | Decouple dedicated persistent I/O threads from compute; overlap I/O with GPU execution using lock-free ring buffers and segmented caching (separate hot static vs recent dynamic segments). |
| **MoE-Infinity** | Xue et al., 2024 ([arXiv:2401.14361](https://arxiv.org/abs/2401.14361)) | Sequence-level Expert Activation Matrix (EAM) tracing + activation-aware caching/prefetching (3×–16× TPOT speedup over naive LRU). | Plain LRU suffers severe thrashing during long prompt prefill (a 4K-token prompt touches up to 65K unique rows, flushing hot decode n-grams). Use **frequency-admitted caching (SLRU / W-TinyLFU)** and bypass or rate-limit cache insertion during prefill. |
| **KTransformers** | Tsinghua / [`kvcache-ai/ktransformers`](https://github.com/kvcache-ai/ktransformers) (SOSP 2025) | Heterogeneous CPU (AMX/AVX) + GPU execution with async task scheduling and expert deferral. | On M2 Max, the 19.10 GiB backbone **fits entirely in Metal wired memory**—do **not** offload MoE experts to CPU/SSD. Offload *only* the 10.73 GiB Engram table. |
| **AirLLM** | [`lyogavin/airllm`](https://github.com/lyogavin/airllm) | Layer-by-layer full weight streaming from SSD per token. | Anti-pattern for interactive decode: streaming 19 GiB/tok at 6 GB/s caps speed at `0.3 tok/s`. Strictly keep Shard 1 100% resident in Metal. |

---

## 3. macOS / Darwin APFS NVMe I/O & Unified Memory Primitives

All kernel behaviors below were verified directly against **`apple-oss-distributions/xnu`** (`main`), **`swiftlang/swift-corelibs-libdispatch`**, macOS 15.6 SDK headers, and live `sysctl` probes on this M2 Max.

### 3.1 File Caching, Advisory I/O, and `mmap` Primitives in XNU

| Primitive | XNU Source & Constant | Actual Darwin/APFS Behavior | Verdict for `malm` Engram |
| :--- | :--- | :--- | :--- |
| **`fcntl(fd, F_NOCACHE, 1)`** | `bsd/sys/fcntl.h` (`48`); `bsd/kern/kern_descrip.c` L3600–3631 sets `FNOCACHE`; `bsd/vfs/vfs_cluster.c` L4617–4660 (`cluster_read_ext` → `cluster_read_direct`) | Routes user-space reads through **`IO_DIRECT`** (`CL_DIRECT_IO \| CL_NOCACHE`), bypassing the UBC **if and only if** both file offset and user buffer are aligned to `mnt_devblocksize` (4 KB on APFS) and the pages are not already cached. Otherwise **silently falls back to `cluster_read_copy` (cached UBC I/O)** (`vfs_cluster.c` L5503–5517). | **USE (Primary).** Pair with `F_RDAHEAD(0)` and strict 4 KB/16 KB alignment. Note: reads do *not* have the 16 KB `MIN_DIRECT_WRITE_SIZE` floor (`cluster_io_type(..., 0)` at L4639), so **4 KB aligned direct reads work!** |
| **`fcntl(fd, F_GLOBAL_NOCACHE, 1)`** | `bsd/sys/fcntl.h` (`55`); `kern_descrip.c` L3645–3660 calls `vnode_setnocache(vp)` | Sets `VNOCACHE_DATA` on the kernel **vnode** globally across all file descriptors and processes (`vfs_cluster.c` L4594). | **USE alongside `F_NOCACHE`** on the Engram shard fd so even if another handle/tool touches the file, it won't populate UBC pages that defeat `F_NOCACHE` on existing cached pages. |
| **`fcntl(fd, F_RDAHEAD, 0)`** | `bsd/sys/fcntl.h` (`45`); `kern_descrip.c` L3588–3598 sets `FNORDAHEAD` | Disables XNU's speculative sequential cluster read-ahead (`IO_RAOFF` in `vfs_cluster.c` L4597). | **USE (Mandatory).** Prevents APFS/VFS from wasting NVMe bandwidth reading trailing sequential clusters after random 4 KB/16 KB Engram lookups. |
| **`fcntl(fd, F_RDADVISE, &ra)`** | `bsd/sys/fcntl.h` (`44`); `kern_descrip.c` L3687–3710 → `VNOP_IOCTL` → `advisory_read()` (`vfs_cluster.c` L6294) | Issues async speculative reads whose completed pages are **released into the UBC VM cache** (`CL_PASSIVE`). Completely counterproductive with `F_NOCACHE`. | **DO NOT USE** for Engram. Pollutes the 32 GB UBC and competes with Metal wired weights. |
| **`mmap` + `MADV_RANDOM`** | `bsd/kern/kern_mman.c` L1431; `osfmk/vm/vm_map.c` L16730 | Disables VM page-in clustering on faults, but every faulted 16 KB page still enters the UBC, incurs hardware page-fault + TLB/VM lock overhead, and faults serially on CPU access. | **AVOID** for Shard 2 (Engram). Still fine for read-only startup loading of Shard 1 before copying/mapping into Metal buffers. |
| **`madvise(MADV_WILLNEED)`** | `osfmk/vm/vm_map.c` L16797–16896 (`vm_map_willneed`) | **Major macOS trap:** Unlike Linux's async readahead, XNU's `vm_map_willneed` loops page-by-page calling `vm_pre_fault_with_info()` with `.behavior = VM_BEHAVIOR_SEQUENTIAL`, `.stealth = true`, synchronously initiating page faults into the UBC. | **NEVER USE** for random Engram prefetching on macOS. |
| **`madvise(MADV_DONTNEED)` vs `MADV_FREE`** | `vm_map.c` L16749–16755 (`VM_SYNC_DEACTIVATE` vs `VM_SYNC_KILLPAGES`) | `MADV_DONTNEED` only moves pages to the inactive queue (reclaimable, not immediately freed); `MADV_FREE` (`MADV_FREE_REUSABLE` for anon) allows kernel to drop dirty anonymous pages without swap. Neither prevents initial UBC churn from `mmap` reads. | Use `MADV_FREE_REUSABLE` only if releasing transient anonymous CPU scratch buffers; irrelevant once Shard 2 uses `F_NOCACHE` `pread`. |

### 3.2 Async I/O Engines on Apple Silicon APFS: `pread` Pool vs `dispatch_io` vs `aio_read`

| Mechanism | Primary-Source Internals | Concurrency / Queue Depth | Per-Op Overhead & Verdict |
| :--- | :--- | :--- | :--- |
| **Persistent `pthread` `pread` Pool (8 threads)** | Direct POSIX `pread(2)` on a single `F_NOCACHE \| F_GLOBAL_NOCACHE \| F_RDAHEAD(0)` fd into pre-allocated 16 KB-aligned per-slot buffers. | Full NVMe queue depth up to $N_{\text{threads}}$ (8–16 simultaneous `cluster_read_direct` DMA transfers). | **WINNER.** Zero heap allocs, zero `pthread_create` overhead once persistent (eliminating ~40–80 µs from the `379 µs` probe!), lock-free futex/`os_unfair_lock`/Mach semaphore wakeup. Note: test **4 KB vs 16 KB** reads with persistent threads—Apple Silicon NVMe often hits ~80–95 µs p50 at 4 KB (`4×` less PCIe/NAND traffic than 16 KB). |
| **`dispatch_io` (`DISPATCH_IO_RANDOM`)** | [`swift-corelibs-libdispatch/src/io.c`](https://github.com/swiftlang/swift-corelibs-libdispatch/blob/main/src/io.c) (`_dispatch_disk_perform`, `_dispatch_operation_perform`) | **Serialized to QD = 1 per physical disk!** Uses a single `disk->io_active` boolean gate, issues `F_RDADVISE` ahead into the UBC, and calls `posix_memalign()` per read. | **REJECT.** Strictly slower than a `pread` pool for parallel random 4–16 KB bursts; violates zero-allocation decode budget and pollutes UBC. |
| **POSIX `aio_read` / `lio_listio`** | `apple-oss-distributions/xnu` `bsd/kern/kern_aio.c` L351–353, L442–455, L1165; verified live on this M2 Max via `sysctl` | Hard-capped by macOS defaults: **`kern.aiomax = 90`**, **`kern.aioprocmax = 16`**, **`kern.aiothreads = 4`**! Emulated by only 4 kernel worker threads. | **REJECT.** Capped at 4 worker threads (our probe showed 4 threads = `549 µs` vs 8 threads = `379 µs`), and any MTP batch of 2–4 tokens (32–64 rows) immediately hits `EAGAIN` at 16 requests. |

### 3.3 Unified Memory, Metal Wired Limits, and Avoiding macOS Compressor / Jetsam Thrashing

Live `sysctl` state on this 32 GB (`34,359,738,368` B) M2 Max running macOS 15.6 (`24G84`):
* `iogpu.wired_limit_mb: 0` → default `MTLDevice.recommendedMaxWorkingSetSize` = **21.33 GiB** (`21,845 MiB`, ~66.7% of 32 GiB).
* `iogpu.wired_lwm_mb: 0`, `iogpu.dynamic_lwm: 1`, `iogpu.disable_wired_collector: 0`, `vm.compressor_mode: 4` (compressor + swap enabled).

**Key Apple / Metal Primitives & Traps for a ~21–24 GiB Footprint on 32 GB:**

1. **`iogpu.wired_limit_mb` and `iogpu.wired_lwm_mb`:**
   * Setting `sudo sysctl iogpu.wired_limit_mb=26624` (26 GiB, leaving 6 GiB for macOS WindowServer, compressor, and Swift UI) raises `MTLDevice.recommendedMaxWorkingSetSize` above the 19.10 GiB backbone + 1–2 GiB KV cache + activations (~21.5–22.5 GiB Metal wired).
   * `iogpu.wired_lwm_mb` (Low Water Mark) controls when IOGPU's wired collector (`disable_wired_collector=0`) begins aggressively purging GPU allocations under pressure; leave `iogpu.dynamic_lwm=1` and do **not** set `wired_limit_mb` above 26–27 GiB on a 32 GB interactive MacBook or macOS will enter severe VM compression (`vm.compressor_mode=4`) and freeze WindowServer.
2. **`MTLResidencySet` (macOS 15+ / `<Metal/MTLResidencySet.h>`):**
   * Group all persistent backbone `MTLBuffer` shards (each ≤ 16 GiB due to `MTLDevice.maxBufferLength = 16.00 GiB`), DeltaNet recurrent states, and QSA KV buffers into a single `MTLResidencySet`, call `commit` + `requestResidency`, and attach it to the `MTLCommandQueue` (`addResidencySet:`). This eliminates per-command-encoder `useResource:` CPU overhead and pins weights cleanly in the GPU page tables.
   * **Idle Eviction Trap (from `llama.cpp` `ggml/src/ggml-metal/ggml-metal-device.m` L933–987):** Even with `MTLResidencySet`, macOS's IOGPU wired collector will reclaim wired Metal pages after a short idle period between chat turns, causing a multi-second re-fault stall on the next prompt. `llama.cpp` solves this with a lightweight heartbeat (`ggml_metal_dummy_work`) while the daemon is active—and calls `endResidency` cleanly when idle timeout expires or under memory pressure.
3. **`os_proc_available_memory()` Does NOT Exist on macOS!**
   * Verified directly in `/Applications/Xcode.app/.../MacOSX.sdk/usr/include/os/proc.h` L85:
     ```c
     API_UNAVAILABLE(macos) API_AVAILABLE(ios(13.0), tvos(13.0), watchos(6.0))
     extern size_t os_proc_available_memory(void);
     ```
   * **What to use on macOS instead:**
     * **Startup / dynamic Metal budget:** `MTLDevice.recommendedMaxWorkingSetSize` and `MTLDevice.currentAllocatedSize` (`<Metal/MTLDevice.h>` L502–613).
     * **Reactive pressure shedding:** `dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL, queue)`. On `WARN`, shrink the Engram RAM cache (e.g., 1 GiB → 256 MiB via `madvise(..., MADV_FREE_REUSABLE)` on unneeded arena pages) and release idle KV slots; on `CRITICAL`, drop cache to minimal 32 MiB and call `endResidency` on non-active context buffers.
     * **Telemetry & proactive throttling:** `task_info(mach_task_self(), TASK_VM_INFO, ...)` (`phys_footprint`, `compressed`) + `host_statistics64(mach_host_self(), HOST_VM_INFO64, ...)` (`free_count`, `inactive_count`, `compressor_page_count`, `wire_count`).
4. **Zero-Copy Shared Buffers Without UBC Duplication:**
   * Load Shard 1 backbone weights via **`F_NOCACHE` sequential `pread`** directly into `MTLStorageModeShared` Metal buffers (or `newBufferWithBytesNoCopy` over `vm_allocate`/`posix_memalign` pages) rather than `mmap`-ing Shard 1 into the UBC and copying to Metal—avoiding a transient 19 GiB UBC spike at startup that pushes macOS into swap before token 0 even runs!

---

## 4. Engram-Specific Engineering for 72-Byte `IQ4_NL` Rows

### 4.1 Exact Geometry & On-Disk Layout Trade-Offs

From `docs/qwen4-spec.md`:
* Tensor: `per_layer_token_embd.weight` (`IQ4_NL`, `[128, 160003584]`), `data_offset = 192` in Shard 2 GGUF.
* Row size: `128` elements = `4 × 18` bytes = **72 bytes/row** (`160,003,584 × 72 = 11,520,258,048` B = **10.729 GiB**).
* Lookup: `16` heads/token (`8` bigram heads + `8` trigram heads), each indexing a prime-sized disjoint slice of ~`10,000,000` rows.

Let's evaluate the four possible on-disk layouts against XNU's `cluster_read_direct` 4 KB alignment requirement:

| On-Disk Layout | File Size | Extra Disk | Straddle Rate | Read Size per Miss | Assessment |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **A. Direct GGUF Shard 2 (4 KB aligned window)** | **10.73 GiB** | **0 B** | **1.73%** (`71/4096`) | 4 KB (98.3%) / 8 KB (1.7%) | **RECOMMENDED DEFAULT.** Zero repacking step, zero extra SSD wear/space! Compute `byte_off = 192 + row_id * 72`, `aligned_off = byte_off & ~4095ULL`, `read_len = ((byte_off + 72 - aligned_off + 4095) & ~4095ULL)` (`4096` or `8192`). Satisfies XNU `cluster_read_direct` (`devblocksize = 4096`) 100% of the time! |
| **B. 4 KB Block-Packed (`56` rows/4 KB block + 64 B pad)** | 10.90 GiB | +10.9 GiB | **0.00%** | Always 4 KB | Only saves a 1.73% chance of an 8 KB read (negligible—<1 µs difference on NVMe) at the cost of doubling disk usage. Not worth it unless distributing a custom format. |
| **C. 16 KB Page-Packed (`227` rows/16 KB page + 40 B pad)** | 10.76 GiB | +10.8 GiB | **0.00%** | Always 4 KB or 16 KB | Only 0.24% size bloat, still unnecessary compared to Option A. |
| **D. 128 B / 4 KB Padded Slots** | 19.07 GiB / 610 GiB | Huge | 0.00% | 4 KB | **Anti-pattern.** NVMe NAND/controller minimum transfer is already ≥4 KB; padding rows to 128 B bloats SSD footprint by +78% with zero latency win. |

> **Important Bonus Check (4 KB vs 16 KB Direct Read Latency):** `probes/nvme_engram_probe.c` tested 16 KB reads (`108.5 µs` single, `379.2 µs` 16×8 threads). Because XNU `cluster_read_ext` sets `min_length = 0` for reads (`vfs_cluster.c` L4639) and APFS `devblocksize = 4096`, `malm` should benchmark **4 KB `F_NOCACHE` `pread`** on this M2 Max: reading 4 KB instead of 16 KB cuts SSD-to-RAM DMA bandwidth by **4×** (`64 KB/tok` vs `256 KB/tok` worst-case) and reduces NAND flash wear while staying 100% on XNU's `IO_DIRECT` path.

### 4.2 Zipfian Hit-Rate Modeling & Cache Architecture (512 MiB – 1 GiB)

Each cached `IQ4_NL` row is **72 bytes**. Storing it in a compact 4-way set-associative cache with an 8-byte metadata word (`uint32_t row_id` — 160M fits in 28 bits! — plus `uint32_t` frequency/recency/head bits) takes **80 bytes/entry** (or **76 bytes/entry** if packed as separate tag + payload arrays: `4 B` tag/meta + `72 B` payload = 76 B/slot, zero false sharing when aligned to 64 B cache lines!).

* **512 MiB cache:** `6,710,886` rows at 80 B/entry (**4.19%** of 160M; `7,064,091` rows at 76 B/entry = **4.41%**).
* **1 GiB cache:** `13,421,772` rows at 80 B/entry (**8.39%** of 160M; `14,128,182` rows at 76 B/entry = **8.83%**).

Using exact generalized harmonic sums $H(K, s) / H(N, s)$ over $N = 10{,}000{,}000$ buckets per head (natural language bigram/trigram Zipf exponents typically fall in $s \in [0.85, 1.05]$; bigrams are steeper $s \approx 0.95\text{–}1.10$ than trigrams $s \approx 0.80\text{–}0.95$, and hash collisions slightly flatten the tail while concentrating hot buckets):

| Cache Size | Capacity (rows @ 72 B / 80 B) | % of 160M | Zipf $s=0.80$ | Zipf $s=0.90$ | Zipf $s=1.00$ | Zipf $s=1.10$ | Expected Misses / 16 Heads ($s=0.90\text{–}1.00$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36 MiB (PR #33976) | 524K / 472K | 0.33% | 29.4% | 46.3% | 65.7% | 82.1% | **5.5 – 8.6 misses** |
| 256 MiB | 3.73M / 3.36M | 2.33% | 45.2% | 61.4% | 77.5% | 89.4% | **3.6 – 6.2 misses** |
| **512 MiB** | **7.46M / 6.71M** | **4.66%** | **52.5%** | **67.5%** | **81.6%** | **91.7%** | **2.9 – 5.2 misses** |
| **1 GiB** | **14.91M / 13.42M** | **9.32%** | **60.8%** | **74.0%** | **85.8%** | **93.8%** | **2.3 – 4.2 misses** |

**Four Critical Engram Cache Design Choices:**

1. **Bias Capacity Toward Bigram Heads Over Trigram Heads (or Let Frequency Policy Do It Automatically):** The 8 bigram heads have a dramatically smaller effective working set and steeper Zipf exponent than the 8 trigram heads. A **unified global cache** (keyed by global `row_id` $\in [0, 160\text{M})$) with frequency-aware admission naturally allocates ~65–75% of slots to hot bigrams (achieving >90% bigram hit rate) and ~25–35% to frequent trigrams (like code keywords, JSON/Markdown tokens, common phrases).
2. **Use Scan-Resistant W-TinyLFU or 2-Queue SLRU (Not Plain LRU):** During a 4,096-token prefill (`pp4096`), up to 65,536 lookups occur in ~5 ms. Plain LRU evicts hot decode rows on one-shot rare trigrams. Use a **4-way (or 8-way) set-associative cache with a 4-bit Count-Min Sketch / TinyLFU admission filter** (e.g., 16 MiB sketch) or **2-bit Clock-Pro / SLRU**: admit a newly fetched NVMe row only if its estimated frequency $\ge$ the victim's, and **disable cache eviction during prefill** (or only admit rows appearing $\ge 2$ times in the prompt).
3. **Store Quantized `IQ4_NL` (72 B) in the Cache, Dequantize on CPU/NEON Only on Hit/Completion:** Storing `F32` rows (`512 B`) would slash cache capacity by **7.1×** (from 6.71M rows down to 944K rows in 512 MiB!). Dequantizing 16 `IQ4_NL` rows (`16 × 128 = 2,048` elements) to `F16`/`F32` via ARM64 NEON LUT takes **< 2 µs** and produces only **4 KiB (`F16`) or 8 KiB (`F32`)** written directly into a shared `MTLBuffer` slot (`MTLStorageModeShared`)—zero Metal blit copy needed!
4. **Deduplicate Within Every Step & Prefill Batch (vLLM Pattern):** During prefill (`pp512`/`pp4096`) and MTP verification ($k=4$ tokens = 64 lookups), deduplicate and **sort missed `row_id`s by file offset** before dispatching to the 8-thread `pread` pool. Sorting improves APFS extent/NVMe spatial locality and eliminates duplicate disk reads for repeated bigrams/trigrams (e.g., indentation, punctuation, repeated identifiers).

### 4.3 Layer 0 Overlap Timing Budget & Reality Check

This is the most important quantitative constraint for `malm`:

* At `malm`'s M2/M3 target of **100–150 tok/s** (`6.7–10.0 ms/tok` across 40 layers), **Layer 0 (Gated DeltaNet + Top-8 MoE) executes in only ~165–250 µs** on the 38-core M2 Max GPU!
* Compare Layer 0's `~165–250 µs` window against NVMe latency:
  * **0% cache hit (16 misses, 8 persistent threads):** `~300–350 µs` p50 (probe was `379 µs` including `pthread_create`), `~1.9 ms` p95 → **OVERFLOWS Layer 0 by ~100–150 µs (p50) and stalls Layer 1!**
  * **75% cache hit (4 misses, 8 persistent threads):** 4 parallel 4 KB reads = **1 NVMe RTT ≈ `95–130 µs` p50** → **100% HIDDEN behind Layer 0 (~165–250 µs)!**
  * **85% cache hit (2–3 misses, 8 persistent threads):** **1 NVMe RTT ≈ `85–115 µs` p50** → **100% HIDDEN with comfortable p95 margin!**

**Pipeline Synchronization Pattern (Zero GPU-Idle Bubbles):**
1. **Immediately when token $t$ is sampled** (before or concurrently with encoding `tok_embd` + `hc_init` + Layer 0 Metal command buffer):
   * Compute the 16 `row_id`s for `(t-2, t-1, t)` in < 0.2 µs on CPU.
   * Probe the 512 MiB–1 GiB RAM cache (< 1 µs); immediately NEON-dequantize hits into the shared `MTLBuffer` `ple_staging[slot]` (`8 KiB` `F32`).
   * Dispatch only the **misses** (typically 2–5 rows, sorted by offset) to the **8 persistent `F_NOCACHE` `pread` workers** via a lock-free work slot + `os_unfair_lock`/futex wakeup.
2. **Simultaneously on the Metal Command Queue:**
   * Commit Command Buffer A (`tok_embd` → `hc_init` → **Layer 0**) immediately—do **not** wait for NVMe!
   * While GPU runs Layer 0 (~165–250 µs), the 8 I/O threads complete the 2–5 parallel 4 KB `pread`s (~95–130 µs), NEON-dequantize the missed rows into `ple_staging[slot]` (< 1 µs), and signal completion.
3. **Before Layer 1 PLE Fusion:**
   * Use either a **split command buffer** (commit CB B for Layers 1–39 once the CPU I/O completion flag is set—on M2 Max CB submission overhead is ~15–25 µs) OR an **`MTLSharedEvent`** (`encodeWaitForEvent:value:` right before Layer 1's `ple_key`/`ple_value` matmul, signaled from CPU via `sharedEvent.signaledValue = step` as soon as the last miss finishes NEON dequantization!).
   * **`MTLSharedEvent` is strictly superior** because `malm` can encode **all 40 layers into a single command buffer** (or 1 CB per token) while letting the GPU run Layer 0 uninterrupted and only pausing right before Layer 1 if an anomalous NVMe p99 tail (>250 µs) hasn't landed yet!

### 4.4 Speculative Prefetching Under `blk.40` MTP (and Top-$K$ Lookahead)

Native **`blk.40` MTP** transforms Engram I/O economics in **two** ways:

1. **Amortized Verification Overlap (Free Win):**
   * When verifying $D$ draft tokens (e.g., $D = 3$ or $4$, so $D+1 = 4\text{–}5$ tokens verified in one batched forward pass), Layer 0's compute time increases slightly (batched DeltaNet + MoE across 4–5 tokens ≈ `~250–400 µs`), while **all $(D+1) \times 16$ n-gram hashes are known up front before Layer 0 starts**.
   * After cache hits (~75–85%) and intra-batch deduplication, only **~10–16 total NVMe misses** remain across the entire 4–5 token verification pass—served in `~250–350 µs` across 8 threads, overlapping with batched Layer 0 and amortizing **~3–4× fewer NVMe stalls per accepted token**!
2. **Speculative Pre-Fetch During MTP Drafting (Hiding Cold p99 Tails):**
   * Even better: during step $t$'s `blk.40` MTP draft loop (which itself takes ~200–400 µs on GPU to generate draft tokens $d_1, d_2, d_3$), as soon as draft token $d_1$ is sampled, **immediately fire its missed Engram `pread`s onto the 8-thread pool while `blk.40` computes $d_2$ and $d_3$!**
   * By the time verification of `[t, d_1, d_2, d_3]` starts at Layer 0, the Engram rows for $d_1$ and $d_2$ are **already sitting in RAM**, eliminating even p99 NVMe tail spikes (`2–3 ms`) from the critical path.
3. **Top-$B$ Logit Speculation (Non-MTP / Greedy Fallback):**
   * Even without MTP, if the LM head (`output.weight`) finishes top-$B$ logits (e.g., $B=2$) slightly before final sampling or during post-processing, pre-fetching misses for the top-1 candidate costs zero extra bandwidth when greedy/high-confidence ($p_1 > 0.8$). Under MTP, `blk.40` provides a much cleaner, multi-token lookahead window.

---

## 5. Concrete M3 Implementation Blueprint for `malm`

1. **Shard 2 File Setup (Startup, Zero Repack Required):**
   * `open(shard2_path, O_RDONLY)` → `fcntl(fd, F_NOCACHE, 1)` + `fcntl(fd, F_GLOBAL_NOCACHE, 1)` + `fcntl(fd, F_RDAHEAD, 0)`.
   * Validate `st_size >= 192 + 160003584ULL * 72ULL` and read `f_frsize` / `devblocksize` (`4096`).
   * Keep an optional `malm cache-warm` path that pre-populates the 512 MiB cache from a compact saved hot-row index (`~25 MiB` file of top 6M `row_id`s from calibration corpus/past sessions) in <100 ms on daemon startup so token 1 already enjoys ~75%+ hit rate!
2. **Persistent 8-Thread Aligned Direct-Read Pool:**
   * Spawn 8 persistent `pthread`s at startup (pinned to P-cores via `QOS_CLASS_USER_INITIATED` or `USER_INTERACTIVE`), each owning a pre-allocated `posix_memalign(16384, 8192)` scratch buffer (handles both 4 KB normal reads and 8 KB straddling reads with **zero runtime heap allocations**).
   * Add a micro-benchmark to `probes/nvme_engram_probe.c` comparing **persistent 8-thread 4 KB vs 16 KB `F_NOCACHE` `pread`** to verify exact p50/p95 savings on this M2 Max.
3. **512 MiB (Configurable to 1 GiB) 4-Way Set-Associative Scan-Resistant `IQ4_NL` Cache:**
   * Pre-allocated contiguous arena (e.g., `1,677,728 sets × 4 ways × 80 B` = `512 MiB`, `6,710,912` rows) + compact TinyLFU / 2-bit frequency counter per way so prefill bursts never evict hot decode bigrams/trigrams.
   * Bypass cache admission during prefill for rows seen only once in the prompt (`seen_count == 1`).
4. **Zero-Copy Overlap With Layer 0 via `MTLSharedEvent`:**
   * Pre-allocate a double-buffered `MTLStorageModeShared` buffer (`ple_f32_staging`, `max_batch × 16 × 128 × 4 B`) and an `MTLSharedEvent`.
   * Encode Layers 0–39 into one command buffer with `[cmdBuf encodeWaitForEvent:pleEvent value:step]` placed right before Layer 1's PLE ops; CPU hashes → cache probes → parallel 4 KB `pread`s → NEON `IQ4_NL` dequant directly into `ple_f32_staging` → sets `pleEvent.signaledValue = step`.
5. **macOS Memory Guardrails:**
   * Keep `just wired-limit` (`sudo sysctl iogpu.wired_limit_mb=26624`) documented and checked at startup against `MTLDevice.recommendedMaxWorkingSetSize`.
   * Load Shard 1 via `F_NOCACHE` sequential `pread` directly into ≤4 GiB `MTLStorageModeShared` slabs registered in a single `MTLResidencySet` (with a lightweight idle keep-alive timer while serving).
   * Register `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` (`WARN | CRITICAL`) to dynamically downsize the Engram cache arena (`madvise(..., MADV_FREE_REUSABLE)`) before macOS compressor/Jetsam thrashing can degrade decode throughput.

---

## 6. Primary Sources Cited

* **ggml-org/llama.cpp Source & PRs:**
  * PR #27794: `llama: model_loader: add TENSOR_READ_LAZY` — https://github.com/ggml-org/llama.cpp/pull/27794
  * PR #27837: `llama: improve TENSOR_READ_LAZY handling` — https://github.com/ggml-org/llama.cpp/pull/27837
  * PR #31185: `feat: external PLE file loading` — https://github.com/ggml-org/llama.cpp/pull/31185
  * PR #33976 (open): `qwen4exp : cache hot PLE rows in RAM and upload dequantized embeddings` — https://github.com/ggml-org/llama.cpp/pull/33976
  * PR #34015 (open): `qwen4exp : defer PLE gather to first PLE layer when lazily prefetched` — https://github.com/ggml-org/llama.cpp/pull/34015
  * PR #34074: `load_tensors: disable mmap prefetch on oversized models` — https://github.com/ggml-org/llama.cpp/pull/34074
  * PR #34165 (open): `metal : avoid redundant blit copies on unified memory (up to 2x faster MoE offload)` — https://github.com/ggml-org/llama.cpp/pull/34165
  * PR #34174: `llama : keep the K/V of sparse attention layers in a mapped file (--kv-offload-dir)` — https://github.com/ggml-org/llama.cpp/pull/34174
  * PR #35010 (open): `common : exclude lazy weights from fit memory` — https://github.com/ggml-org/llama.cpp/pull/35010
  * PR #35505 (open): `llama : make -ot apply to TENSOR_READ_LAZY tensors` — https://github.com/ggml-org/llama.cpp/pull/35505
  * Source files: `src/models/qwen4exp.cpp`, `src/llama-mmap.cpp`, `src/llama-impl.cpp`, `src/llama-model-loader.cpp`, `ggml/src/ggml-metal/ggml-metal-device.m`
* **vLLM & SGLang Primary Sources:**
  * vLLM Engram documentation: https://github.com/vllm-project/vllm/blob/main/docs/features/engram.md
  * vLLM Qwen4Exp PLE disk offload: https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ngram_embedding.py
  * vLLM PR #74482: `[Model] Support Engram disk offload for DeepSeek V4.1` — https://github.com/vllm-project/vllm/pull/74482
  * SGLang PR #59994 (`Ssd engram offload`): https://github.com/sgl-project/sglang/pull/59994
  * SGLang PR #61351 (`Overlap single-node Engram offload work on a side stream`): https://github.com/sgl-project/sglang/pull/61351
* **Academic Papers:**
  * Alizadeh et al. (Apple), *"LLM in a flash: Efficient Large Language Model Inference with Limited Memory"*, arXiv:2312.11514v2 — https://arxiv.org/abs/2312.11514
  * Cheng et al. (DeepSeek-AI & PKU), *"Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"* (Engram), arXiv:2601.07372v1 — https://arxiv.org/abs/2601.07372 (Code: https://github.com/deepseek-ai/Engram)
  * Song et al., *"PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU"*, SOSP 2024, arXiv:2312.12456 — https://arxiv.org/abs/2312.12456
  * Xue et al., *"PowerInfer-2: Fast Large Language Model Inference on a Smartphone"*, arXiv:2406.06282 — https://arxiv.org/abs/2406.06282
  * Xue et al., *"MoE-Infinity: Activation-Aware Expert Offloading for Efficient MoE Serving"*, arXiv:2401.14361 — https://arxiv.org/abs/2401.14361
  * KTransformers (Tsinghua MADSys), SOSP 2025 — https://github.com/kvcache-ai/ktransformers
* **Apple / Darwin / XNU & SDK Primary Sources:**
  * XNU `bsd/sys/fcntl.h` (`F_RDADVISE=44`, `F_RDAHEAD=45`, `F_NOCACHE=48`, `F_GLOBAL_NOCACHE=55`) — https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/fcntl.h
  * XNU `bsd/kern/kern_descrip.c` (`fcntl` dispatch L3588–3710) — https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_descrip.c
  * XNU `bsd/vfs/vfs_cluster.c` (`cluster_read_ext` L4582–4673, `cluster_read_direct` L5359–5575, `cluster_io_type` L6214–6286) — https://github.com/apple-oss-distributions/xnu/blob/main/bsd/vfs/vfs_cluster.c
  * XNU `osfmk/vm/vm_map.c` (`vm_map_willneed` L16797–16906) & `bsd/kern/kern_mman.c` (`madvise` L1411–1505) — https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/vm/vm_map.c
  * XNU `bsd/kern/kern_aio.c` (`aio_max_requests`, `aio_max_requests_per_process`, `aio_worker_threads`) — https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_aio.c
  * `swift-corelibs-libdispatch/src/io.c` (`_dispatch_disk_perform`, `_dispatch_operation_perform`) — https://github.com/swiftlang/swift-corelibs-libdispatch/blob/main/src/io.c
  * macOS 15.6 SDK Headers: `<os/proc.h>` (L85: `os_proc_available_memory` `API_UNAVAILABLE(macos)`), `<Metal/MTLResidencySet.h>`, `<Metal/MTLDevice.h>`
