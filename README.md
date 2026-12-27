![malm](assets/banner.png)

# malm

Hyper-optimized local LLM inference engine for **Qwen4-35B-A3B**, built specifically around the memory hierarchy and Metal 3 GPU of an **Apple M2 Max (38-core GPU, 32 GB unified memory @ 400 GB/s)**.

- **Engine & daemon:** [Blood](https://github.com/anomalyco/blood) host + raw Metal 3 compute shaders (`metal/`)
- **Target model:** `Qwen/Qwen4-35B-A3B` (40L 3:1 Gated DeltaNet + Qwen Sparse Attention, 256-expert MoE / 8+1 active, 20.5B Engram table, 2B MTP head)
- **Interface:** Local OpenAI-compatible HTTP API + native macOS Swift menubar & chat app (`app/`)

## Quickstart

```sh
just --list     # available commands
just check      # blood check + blood lint
just test       # run test suite
just build      # build dev binary -> target/malm
```

## Layout

- `package.blood`, `*.blood` — Blood engine host, GGUF loader, Engram pager, scheduler, HTTP server
- `metal/` — Raw Metal 3 compute shaders (`.metal`) and thin ObjC/C Metal bridge
- `app/` — Native Swift macOS menubar status monitor + chat UI (`no.helgesverre.malm`)
- `docs/` — Architecture plans, ADRs (`docs/adr/`), and standardized benchmark reports (`docs/benchmarks/`)
- `tools/` — Packaging, signing, and developer utilities
- `probes/` — Gitignored scratch space for hardware probes and throwaway scripts
