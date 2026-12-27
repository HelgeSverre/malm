---
status: accepted
---

# Blood host with raw Metal 3 compute bridge

We write the inference host, GGUF loader, Engram pager, scheduler, and HTTP server in [Blood](https://github.com/anomalyco/blood), while keeping all GPU tensor compute in raw Metal Shading Language (`.metal`) invoked through a thin ObjC/C bridge linked via Blood's `Ffi.macos`.

Blood already ships zero-allocation first-party packages (`pkg/gguf`, `pkg/gpu` `LruIndex`/`LeaseTracker`/`FrameRing`, `pkg/http`, `pkg/objc`), enforces `@budget(max_heap_allocs: 0)` on hot paths, and includes `blood profile --against` for interleaved benchmarking. However, neither `pkg/gpu` nor `pkg/shader` provides Metal compute kernels with `simdgroup_matrix` or threadgroup SRAM control. Splitting host orchestration (Blood) from raw `.metal` compute kernels captures Blood's zero-alloc host guarantees without sacrificing any of the M2 Max's 400 GB/s GPU roofline.

## Consequences

- Blood is pre-alpha (`v0.0.25`); low-level Darwin syscalls (`mmap`, `madvise`, `fcntl(F_NOCACHE)`, `pread`) and Metal command encoding stay isolated behind a small C/ObjC shim in `metal/`.
- Hot integer loops in Blood must annotate `@overflow(wrap)` since release builds trap on overflow by default.
- **Performance escape hatch:** ultimate M2 Max throughput takes precedence over language loyalty. If Blood's codegen, FFI boundary, or compiler maturity prevents hitting the hardware roofline, we migrate the host to **C++20 / ObjC++** or **Zig + C++** while keeping the `.metal` compute shaders, memory layout, and Swift app unchanged.
