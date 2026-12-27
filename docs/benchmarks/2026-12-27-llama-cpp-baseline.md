# Benchmark: `llama.cpp 1.2.0` Baseline (`Qwen4-35B-A3B` `UD-IQ4_XS`)

- **Date:** 2026-12-27
- **Commit:** `41c9c88`
- **Engine:** `llama.cpp 1.2.0` (build `13368`, commit `7b923e60a`, `ggml 1.3.0`, Homebrew `arm64-sequoia`)
- **Hardware:** MacBook Pro `Mac14,6` — Apple M2 Max (12-core CPU 8P+4E, 38-core GPU, 32 GB LPDDR5 @ 400 GB/s), macOS 15.6 (`24G84`)
- **System State:** `iogpu.wired_limit_mb=0` (default `recommendedMaxWorkingSetSize = 21.33 GiB` / `22906.50 MB` reported by Metal)
- **Model & Quant:** `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` (Shard 1 backbone `19,565 MiB` + Shard 2 Engram `10,986 MiB` `IQ4_NL`, `29.83 GiB` total, `56.38B` params), MTP off
- **Baseline Compared Against:** M2 Max Q4 hardware roofline ([2026-12-27-m2-max-hardware-roofline.md](2026-12-27-m2-max-hardware-roofline.md): `297.8 GB/s` → `~156.7 tok/s` raw decode ceiling)

## Summary

`llama.cpp 1.2.0` runs `Qwen4-35B-A3B` (`UD-IQ4_XS`) on this 32 GB M2 Max at **25.89 ± 1.78 tok/s decode** (`tg128`) and **809.04 / 291.54 tok/s prefill** (`pp512` / `pp4096`). That leaves a **~6× decode gap** below our measured M2 Max Q4 memory-bandwidth roofline (`~156.7 tok/s` raw, `250+ tok/s` with native `blk.40` MTP speculation).

## Prefill & Decode Throughput

3 repetitions via `llama-bench` (`-fa 1 -lm mmap -lzm on -ot per_layer_token_embd=CPU`).

| Test | Prompt / Gen Tokens | Throughput (tok/s) | Stddev | Effective ms/tok |
| :--- | ---: | ---: | ---: | ---: |
| `pp512` | 512 prefill | **809.04** | ± 1.45 | 1.24 ms |
| `pp4096` | 4096 prefill | **291.54** | ± 18.35 | 3.43 ms |
| `tg128` | 128 decode | **25.89** | ± 1.78 | **38.62 ms** |

## Reproduction Command

```sh
llama-bench \
  -m models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -lm mmap -lzm on -ot per_layer_token_embd=CPU -fa 1 \
  -p 512,4096 -n 128 -r 3
```

## Why `llama.cpp` Is Leaving 6× Decode Speed on the Table Here

1. **Working-set / page-cache contention on 32 GB:** Backbone (`19.10 GiB`) + Metal residency + KV/activations sits right against macOS's default `21.33 GiB` working-set cap, while cached `mmap` reads of the `10.73 GiB` Engram shard pollute the unified buffer cache and trigger paging/residency stalls.
2. **Synchronous, uncached Engram reads:** `llama.cpp` does not use a `F_NOCACHE` 8-thread NVMe pool overlapped with Layer 0 GPU execution, nor a 512 MiB Zipfian LRU cache (which holds **~7.4M** 72-byte `IQ4_NL` Engram rows in RAM!).
3. **No fused M2 Max `qwen4exp` pipeline & no MTP in `tg128`:** Generic per-op Metal kernel dispatches across Hyper-Connections, Gated DeltaNet, QSA + Lightning Indexer, and 8-of-256 MoE pay heavy launch/barrier overhead, and `blk.40` MTP (already inside Shard 1!) isn't utilized.

**Target to beat for Malm:**
- **M2/M3 target (no MTP):** `> 90–120 tok/s` decode (`3.5×–4.6×` over `llama.cpp`)
- **M4 target (with `blk.40` MTP):** `> 160–220 tok/s` decode (`6×–8.5×` over `llama.cpp`)
