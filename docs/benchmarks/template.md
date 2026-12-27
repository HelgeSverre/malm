# Benchmark: <Short Title>

- **Date:** YYYY-MM-DD
- **Commit:** `<git rev-parse --short HEAD>`
- **Binary SHA-256:** `<shasum -a 256 target/malm-release>`
- **Toolchain:** `blood <version>`, `BLOOD_CPU=native --opt 3 --lto thin`, Xcode/Metal `<version>`
- **Hardware:** MacBook Pro `Mac14,6` — Apple M2 Max (38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS `<version>`
- **System State:** AC power, `iogpu.wired_limit_mb=<value>`
- **Model & Quant:** `Qwen4-35B-A3B` (`<backbone quant>`, `<engram quant>`, MTP `<on/off>`)
- **Baseline Compared Against:** `<e.g. llama.cpp commit / previous malm commit>`

## Summary

<1–3 sentences: what changed and the headline delta.>

## Prefill & Decode Throughput

Fixed prompt suite, `temperature=0`, 1 warmup + 5 timed runs (median / p95).

| Prompt Tokens | Gen Tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Baseline Decode (tok/s) | Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 256 | | | | | |
| 4096 | 256 | | | | | |
| 16384 | 256 | | | | | |
| 32768 | 256 | | | | | |

## Memory, Bandwidth & Subsystem Telemetry

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Peak Metal Wired Memory (GB) | | |
| Peak Process RSS (GB) | | |
| Effective Memory Bandwidth (GB/s) | | % of 400 GB/s peak |
| Engram LRU Hit Rate (%) | | Cache size: `<MB>` |
| Engram NVMe Read Latency p50 / p95 (µs) | | `F_NOCACHE` async overlap |
| MTP Mean Accepted Tokens / Step | | Draft length: `<n>` |
| Decode Loop Heap Allocations | `0` | Verified via `@budget` / profiler |

## Reproduction Command

```sh
# Exact command(s) used to produce the numbers above
```

## Notes & Next Bottleneck

- <Key profiler finding (Metal System Trace / `blood profile`) and next optimization target.>
