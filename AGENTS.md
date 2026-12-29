# malm

Local LLM inference engine in Blood + raw Metal 3, built specifically for **Qwen4-35B-A3B** on an **Apple M2 Max (38-core GPU, 32 GB unified memory @ 400 GB/s)**, with a native Swift macOS menubar & chat app.

## Working rules

- **Blood & Swift toolchain:** run `blood test` in the inner loop; run `just check`, `just test`, and (when touching `app/`) `swift build --package-path app -c release` before committing. Consult `blood guide`, `blood guide std`, `blood guide ffi`, and `blood guide perf` when unsure about syntax, FFI, or stdlib signatures.
- **Git workflow:** commit each verified step to `main` and push. Open a branch only when Helge asks or when work stays broken across days. Never touch uncommitted changes you did not make.
- **Probes & scratch:** put exploratory scripts, throwaway benchmarks, and hardware probes in `probes/` (gitignored), never at the repository root.
- **Zero-alloc hot paths:** keep token decode loops allocation-free, verified with `@budget(max_heap_allocs: 0)` test wrappers. Use `@overflow(wrap)` explicitly on hot integer hashing/indexing math (Blood traps on overflow in release builds by default).
- **One heavy GPU/benchmark job at a time:** avoid overlapping benchmarks, Metal stress runs, or full release builds on this machine.
- **Metal compute boundary:** keep the **165** live Metal 3.1 compute shaders across the 9 domain `.metal` files (`metal/kernels.metal` + 8 domain includes) and the thin C/ObjC engine/bridge/engram/vision layer in `metal/` (linked via `Ffi.macos`). Keep CLI orchestration, GGUF slab planning, BPE/UTF-8 tokenization, chat/tool-call formatting, concurrent HTTP/SSE serving, and telemetry in Blood (`*.blood`), and native macOS UI in `app/`.
- **Desktop-friendly macOS memory & scheduling:** never hardcode `setGPUPriority:0` (keep opt-in via `MALM_GPU_PRIORITY`), never elevate threads to `QOS_CLASS_USER_INTERACTIVE`, keep active Metal RAM under stock macOS headroom via `MTLHeapTypePlacement` scratch aliasing + `4K↔64K` lazy KV grow/shrink, and keep idle unpin (`MALM_IDLE_UNPIN_SEC`, default `3s`) serialized on the GPU lane.
- **Versioning:** root `VERSION` is the single source of truth; use `just bump X.Y.Z` to update `VERSION`, `package.blood`, and `server.blood` (`MALM_VERSION`) together (`blood test` + CI enforce zero drift; Swift reads `CFBundleShortVersionString` dynamically).

## References (load when relevant)

- Architecture, 32 GB memory budget, and milestones → `docs/architecture.md`
- Ground-truth `Qwen4-35B-A3B` tensor/KV layout → `docs/qwen4-spec.md`
- Primary-source research (Metal kernels, exact `qwen4exp` math, XNU NVMe paging) → `docs/research/README.md`
- Architectural trade-offs and non-obvious constraints → `docs/adr/` (add an ADR only when a decision is hard to reverse, surprising without context, and a real trade-off)
- Standardized benchmark format and measurement protocol → `docs/benchmarks/README.md`
- Signing & notarization (when packaging `app/`): `Developer ID Application: Liseth Solutions AS (9Z2L5FBZS3)`, bundle ID `no.helgesverre.malm`, notary profile from `~/.config/terminal/release.json` (`$APPLE_NOTARY_PROFILE` override).
