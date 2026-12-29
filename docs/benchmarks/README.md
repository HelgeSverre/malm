# Malm Benchmarks

Every benchmark run committed here follows a single standardized format so regressions and speedups against `llama.cpp` / `mlx-lm` are directly comparable across commits.

Current reference baseline (`v0.5.0`): [`2026-12-29-sprint-u.md`](2026-12-29-sprint-u.md) (default `--ctx 65536` on stock `iogpu.wired_limit_mb=0`, auto-DFlash2 + Hybrid branching MTP tree, `B=4..8` deduplicated MoE, zero-copy async post-verify, unconditional `Q8_0_v2` KV, 165 Metal 3.1 kernels; prior `v0.3.0`/`v0.4.0` baseline: [`2026-12-29-sprint-t-v0.3.0.md`](2026-12-29-sprint-t-v0.3.0.md)).

## Naming

`docs/benchmarks/YYYY-MM-DD-<short-slug>.md` (e.g. `2026-12-28-llama-cpp-baseline.md`, `2026-12-29-sprint-t-v0.3.0.md`).

## Measurement Protocol

1. **Freeze the binary:** build with `just release-build` (`BLOOD_CPU=native --opt 3 --lto thin`), record git SHA and `shasum -a 256 target/malm`.
2. **Quiet machine:** run one heavy job at a time; plug into AC power; close GPU-heavy apps; record `sysctl iogpu.wired_limit_mb`.
3. **Warmup + interleaved rounds:** discard 1 warmup generation, then run at least 5 timed rounds (or compare two builds/metallibs with `just bench-qsa <baseline.metallib>` and `tools/bench-qsa.sh <baseline-dir> target`). Report **median**, **p95**, and **min/max**.
4. **Fixed prompt suite:** measure prefill at `512`, `4096`, `16384`–`18432`, and `32768`+ tokens and decode of `256` tokens (`temperature=0`, fixed seed) so results are deterministic and apples-to-apples.
5. **Memory & I/O accountability:** always capture peak Metal wired/allocated memory, process RSS, Engram LRU hit rate, speculative acceptance / `tokens_per_step`, and NVMe read bytes/latency per token.
6. **White-box kernel check:** run `just test-qsa` to verify numerical parity across all synthetic Metal kernel suites without model weights.

Use [`template.md`](template.md) for every new report.
