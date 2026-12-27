# Malm Benchmarks

Every benchmark run committed here follows a single standardized format so regressions and speedups against `llama.cpp` / `mlx-lm` are directly comparable across commits.

## Naming

`docs/benchmarks/YYYY-MM-DD-<short-slug>.md` (e.g. `2026-12-28-llama-cpp-baseline.md`, `2027-01-04-fused-moe-gemv.md`).

## Measurement Protocol

1. **Freeze the binary:** build with `just release-build` (`BLOOD_CPU=native --opt 3 --lto thin`), record git SHA and `shasum -a 256 target/malm-release`.
2. **Quiet machine:** run one heavy job at a time; plug into AC power; close GPU-heavy apps; record `sysctl iogpu.wired_limit_mb`.
3. **Warmup + interleaved rounds:** discard 1 warmup generation, then run at least 5 timed rounds (or interleaved pairs via `blood profile --against` when comparing two engines). Report **median**, **p95**, and **min/max**.
4. **Fixed prompt suite:** measure prefill at `512`, `4096`, `16384`, and `32768` tokens and decode of `256` tokens (`temperature=0`, fixed seed) so results are deterministic and apples-to-apples.
5. **Memory & I/O accountability:** always capture peak Metal wired memory, process RSS, Engram LRU hit rate, and NVMe read bytes/latency per token.

Use [`template.md`](template.md) for every new report.
