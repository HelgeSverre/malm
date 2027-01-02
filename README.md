<p align="center">
  <img src="assets/banner.svg" alt="malm — Apple M2 Max Qwen4-35B-A3B Metal 3 LLM inference engine" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/anomalyco/blood"><img src="assets/badge-blood.svg" alt="Blood 0.0.28" /></a>
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/Qwen-4--35B--A3B-615CED?style=flat-square&labelColor=18181B&logo=qwen&logoColor=white" alt="Qwen4-35B-A3B" /></a>
  <a href="metal/kernels.metal"><img src="https://img.shields.io/badge/Metal-3.2%20%C2%B7%20177%20kernels-3F3F46?style=flat-square&labelColor=18181B&logo=apple&logoColor=white" alt="Metal 3.2 · 177 kernels" /></a>
  <a href="docs/benchmarks/2027-01-02-v0.6.4-reproducibility.md"><img src="https://img.shields.io/badge/decode-187%E2%80%93204%20greedy%20%C2%B7%20154%20sampled%20tok%2Fs-16A34A?style=flat-square&labelColor=18181B" alt="Decode 187–204 greedy · 154 sampled tok/s" /></a>
  <a href="docs/benchmarks/2027-01-02-v0.6.4-reproducibility.md"><img src="https://img.shields.io/badge/prefill-1%2C220%E2%80%931%2C282%20tok%2Fs-0D9488?style=flat-square&labelColor=18181B" alt="Prefill 1,220–1,282 tok/s" /></a>
  <a href="docs/benchmarks/2027-01-02-v0.6.4-reproducibility.md"><img src="https://img.shields.io/badge/context-64K%20QSA-0284C7?style=flat-square&labelColor=18181B" alt="Context 64K QSA" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-52525B?style=flat-square&labelColor=18181B" alt="MIT License" /></a>
</p>

Local Metal 3 LLM inference engine and native macOS app for **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS` 2-shard GGUF), built for the unified memory, NVMe SSD, and 38-core GPU of an **Apple M2 Max (32 GB LPDDR5 @ 400 GB/s)**.

- **Stack:** [Blood](https://github.com/anomalyco/blood) host and continuous-batching OpenAI + Anthropic HTTP/SSE server, thin ObjC/C Metal bridge, **177 hand-written Metal 3.2 compute shaders** across 10 modules, and a native SwiftUI menubar & chat app (`Malm.app`).
- **Model support:** Full Qwen4-35B-A3B architecture — 40-layer 3:1 Gated DeltaNet + Qwen Sparse Attention (64K `Q8_0_v2` KV + Lightning Indexer), 256-expert MoE (8+1 active), 4-stream Hyper-Connections, NVMe-paged 20.5B Engram PLE table, hybrid `DFlash2` + branching `blk.40` MTP tree speculation, and Qwen3-VL ViT + 3D Interleaved M-RoPE vision.
- **Zero-flag defaults:** `Malm.app` and `malm serve` auto-discover weights, `mmproj-F16.gguf`, and `dflash2-q4_k.gguf`, start unpinned with 0 MiB wired GPU RAM, release `~20.6 GiB` back to macOS after `60 s` idle, and serve a 64K context over `http://127.0.0.1:7420`.

---

## Quickstart

*Requires an Apple Silicon Mac (32 GB+ unified memory recommended) running macOS 15 Sequoia or later.*

```sh
# 1. Install signed, notarized Malm.app (/Applications) and the `malm` CLI
brew install --cask helgesverre/tap/malm

# 2. Download Qwen4-35B-A3B (UD-IQ4_XS), vision projector, and convert DFlash2 natively (~33 GB)
malm fetch

# 3. Launch Malm.app (menubar monitor, chat UI, and local API on 127.0.0.1:7420)
open -a Malm
```

Or run headless from the terminal and verify readiness:

```sh
malm serve --port 7420
curl -s http://127.0.0.1:7420/health
# {"status":"ready","engine":"malm","version":"0.6.4","gpu":"Apple M2 Max"}
```

`malm fetch` streams directly into `~/Library/Application Support/Malm/models/` using macOS's built-in `curl` with resumable atomic downloads and zero duplicate disk cache (set `MALM_FETCH_BACKEND=hf` to use `hf` instead), converts `DFlash2` to `dflash2-q4_k.gguf` natively with zero Python dependencies (lifting Gorilla-6 greedy decode from **168–177** to **187–204 tok/s**), and removes the temporary safetensors file afterward. Pass `--dry-run`, `--no-dflash`, `--no-vision`, or `--dir <path>` to customize.

<details>
<summary>Manual download with <code>hf</code> (exact files &amp; paths)</summary>

```sh
brew install hf

# 2-shard Qwen4-35B-A3B (UD-IQ4_XS, includes built-in blk.40 MTP) + Vision projector
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ4_XS/*.gguf" --include "mmproj-F16.gguf" \
  --local-dir "$HOME/Library/Application Support/Malm/models/Qwen4-35B-A3B"

# Optional DFlash2 drafter (+12–15% short-context decode)
DFLASH_DIR="$HOME/Library/Application Support/Malm/models/Qwen4-35B-A3B-DFlash2"
hf download incoai/Qwen4-35B-A3B-DFlash2 \
  --include "config.json" --include "model.safetensors" \
  --local-dir "$DFLASH_DIR"
malm convert-dflash2 "$DFLASH_DIR"
```

</details>

- **Existing weights:** Already have the shards in another folder? Set `MALM_MODEL_DIR=/path/to/models` or pass `--model-dir`.
- **Building from source?** See [Development](#development) below.

---

## Benchmarks (`Apple M2 Max · 32 GB`)

<p align="center">
  <img src="assets/benchmarks.svg" alt="Malm vs llama.cpp 1.2.0 matched benchmark leaderboard on Apple M2 Max 32 GB (Qwen4-35B-A3B UD-IQ4_XS)" width="100%" />
</p>

### Head-to-Head on Identical Hardware and GGUF

Measured sequentially on an **Apple M2 Max (38-core GPU, 32 GB, macOS 15.6)** with the identical `UD-IQ4_XS` shards (`temperature=0` greedy unless noted, thinking off, stock `iogpu.wired_limit_mb=0`, default `--ctx 65536` on `v0.5.0+`, one Metal process at a time). Reproduce directly with [`tools/bench_gorilla6.py`](tools/bench_gorilla6.py):

| Engine & Configuration | Gorilla-6 Mean | `prose` | `code` | `json` | `edit` | `math` | `sql` | **4K Prefill** | **18K Prefill** | **4K Decode** | **18K Decode** | Metal Alloc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Malm v0.6.4 (Homebrew default, active desktop, R1 / 2-rd med)** ([source](docs/benchmarks/2027-01-02-v0.6.4-reproducibility.md)) | **191.8 / 186.7 tok/s** *(4.19×)* | 105.2 | 181.6 | 190.3 | 240.3 | 221.6 | 181.3 | 1,124 | 1,220 *(2.57×)* | 112.9* | 122.5* | **20,342 MiB** |
| **Malm v0.6.4 (Homebrew default, `temp=0.6` sampled)** ([source](docs/benchmarks/2027-01-02-v0.6.4-reproducibility.md)) | **154.1 tok/s** *(3.36×)* | 94.0 | 171.3 | 175.6 | 158.4 | 179.5 | 145.6 | — | — | — | — | **20,342 MiB** |
| **Malm v0.6.4 (`--no-dflash`, `blk.40` MTP Tree, active desktop)** ([source](docs/benchmarks/2027-01-02-v0.6.4-reproducibility.md)) | **167.9 tok/s** *(3.67×)* | 102.9 | 157.0 | 184.9 | 187.7 | 204.3 | 170.7 | — | — | — | — | **20,116 MiB** |
| Malm v0.5.0 (default, quiet/idle desktop reference) ([source](docs/benchmarks/2026-12-29-sprint-u.md)) | **203.5 tok/s** *(4.44×)* | 103.5 | **200.8** | **213.2** | **241.1** | **240.1** | **222.4** | **1,203** | **1,240–1,282** *(2.70×)* | **117.4*** | **133.3–137.8*** | **20,342 MiB** |
| Malm v0.4.0 (default: DFlash2 + Hybrid MTP) ([source](docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md)) | 187.8 tok/s *(4.10×)* | 106.5 | 180.9 | 192.2 | 240.5 | 190.6 | 216.3 | 1,255 | 1,271 *(2.68×)* | 116.5* | 116.7* | 20,957 MiB |
| Malm v0.1.0 (`--dflash` Tree `B≤8`) ([source](docs/benchmarks/2026-12-28-v0.1.0-leaderboard.md)) | 127.4 tok/s *(2.78×)* | 79.9 | 122.3 | 130.5 | 148.5 | 142.5 | 140.4 | 690 *(878 iso)* | 762 *(1.61×)* | 74.4 | 83.9 | 20,957 MiB |
| `llama-server 1.2.0` (`--spec-type draft-mtp`) ([source](docs/benchmarks/2026-12-28-v0.1.0-leaderboard.md)) | 63.7 tok/s *(1.39×)* | 53.5 | 62.5 | 62.1 | 70.2 | 68.5 | 65.8 | 476 | 458 | 47.7 | 29.0 | — |
| `llama-server 1.2.0` (Spec OFF, `-fa on`) ([source](docs/benchmarks/2026-12-28-v0.1.0-leaderboard.md)) | 45.8 tok/s *(1.00×)* | 53.8 | 44.7 | 44.6 | 43.6 | 44.1 | 43.6 | 462 *(1.00×)* | 474 *(1.00×)* | 42.9 | 40.0 | — |

*\*Server `/v1/stats` and client-side SSE wall decode match within `0.1 tok/s`. On a quiet/idle 38-core M2 Max, greedy Gorilla-6 reaches `195–204 tok/s` (`v0.5.0` idle reference: `203.5` R1 / `204.3` 2-round median); on an active 32 GB desktop with Chrome/dev tools open (`~5 GiB` swap), Homebrew `v0.6.4` measures `186.7–191.8 tok/s` greedy and `154.1 tok/s` at `temperature=0.6`, switching from `DFlash2` to branching `blk.40` MTP trees past `pos > 2048` (`1,124 / 1,220 / 1,127 tok/s` cold prefill and `112.9 / 122.5 / 115.6 tok/s` decode at `4K / 18K / 36K` with 3/3 exact needle retrieval).*

Reproduce with the shipped Homebrew binary (records server + client SSE timings, `phys_footprint`, RSS, swap, SSD read bytes, and idle unpin):

```sh
python3 tools/bench_gorilla6.py --launch /opt/homebrew/bin/malm --port 7429 --ctx 65536 --rounds 2 --long --test-idle-unpin
```

### External M2 Max Reference Numbers

Published M2 Max results from other engines for context (RAM capacity, quantization, and macOS version vary across reports):

| Engine | Hardware / Quant | Decode tok/s | Cold Prefill tok/s |
| --- | --- | ---: | ---: |
| **Malm v0.6.4 / v0.5.0** ([v0.6.4](docs/benchmarks/2027-01-02-v0.6.4-reproducibility.md), [v0.5.0](docs/benchmarks/2026-12-29-sprint-u.md)) | **M2 Max 38c · 32 GB · macOS 15.6 · `UD-IQ4_XS`** | **187–204 greedy · 154 sampled · 123–138 @ 18K** | **1,124–1,203 @ 4K · 1,220–1,282 @ 18K · 1,127–1,272 @ 36K** |
| Splash-M1 1.8.2 ([source](https://petersmonoblog.net/1673/)) | M2 Max 64 GB · macOS 26.4+ · modified `UD-Q4_K_M` | 115 avg (21 turns) · 236 peak | 1,003 @ 18.6K |
| Splash-M1 ([source](https://www.reddit.com/r/oMLX/comments/1yi9ih4/177_toks_with_qwen4_35b_a3b_4bit_splashm1_on_m2/)) | M2 Max 32 GB · MLX 4-bit | ~96–100 median · 177 peak | — |
| oMLX ([source](https://omlx.ai/benchmarks/performance/lvm1y3s7)) | M2 Max 38c · 64 GB · `oQ4e` | 85.3 @ 4K · 99.2 @ 32K | 1,210 @ 4K |
| oMLX ([source](https://model2metal.dev/mac/mac-studio-m2-max-32gb/)) | M2 Max 30c · 32 GB · `oQ4h` | 63–82 multi-task mean | — |
| Strata ([source](https://github.com/Niko1221/Strata/issues/8487)) | M2 Max 38c · 96 GB · `UD-IQ4_XS` | 48.7–53.3 | 898 @ 4K |

### System Telemetry

<p align="center">
  <img src="assets/memory-residency.svg" alt="Malm 32 GB Unified Memory Budget and 60 s Idle Unpin" width="100%" />
</p>

| Metric | Measured | Notes |
| --- | ---: | --- |
| Warm weight load (`load=`) | **214–334 ms** | `RO MAP_SHARED` zero-copy mmap + 5× parallel `MTLResidencySet` |
| Cold NVMe weight load (`19.5 GiB`) | **3.95 s** | ~5.2 GB/s sustained NVMe throughput |
| `Malm.app` boot to `/health` | **1.1–1.3 s** | Unpinned boot (`resident: false`, `0 MiB` wired GPU RAM, `0` startup jetsam kills) |
| Idle unpin & warm wake | **−21.0 GiB wired in 72 ms / 353–396 ms wake** | `60 s` idle unpin drops system `vm_wired` `23.5 → 2.46 GiB` (`endResidency` + queue drop + purgeable scratch); `0` WindowServer OOMs |
| Process `phys_footprint` / system wired RAM | **147 MiB boot · 736 MiB 4K · 1.90 GiB @ 36K** | Total system `vm_wired` ~`23.5 GiB` active (incl. `19.5 GiB` `MAP_SHARED` weight slabs); ~`5.0 GiB` swap on active 32 GB desktop |
| SSD reads (`proc_pid_rusage`) | **19.6 GiB cold fault · 46 KiB / out-tok decode** | `~248 MiB` warm OS-cache wake; `223 MiB` over 4,996 Gorilla-6 tokens; `125 / 185 / 344 MiB` on cold `4K / 18K / 36K` Engram prompts |
| Multi-turn / `<think>`-stripped TTFT | **183–279 ms** | 6-slot LRU RAM prefix cache (`13,500–14,900 tok/s` effective prefill) |
| Post-restart 18K follow-up TTFT | **473–742 ms** | `24×–39×` faster than cold prefill via NVMe `.mpfx` v2 snapshots |
| New 18K OpenCode session TTFT | **871 ms** | `46.5×` faster than cold start via `is_sys_anchor` |
| Cold prefill (`4K / 18K / 36K / 58K`) | **1,203 / 1,276–1,282 / 1,228–1,272 / 1,175 tok/s** | 4-bucket MoE worklist + WY-32 GDN + Splash prefill + GQA-8 MMA sparse prefill (`B=1024`) |
| Vision ViT (`mmproj-F16.gguf`, `768²`) | **314 ms GPU / 336 ms wall** | `0 MiB` idle GPU RAM, `0%` UBC page-cache churn, `cos_sim = 0.999999` |
| Active Metal RAM (`4K / 24K / 40K / 64K`) | **20,342 / 20,365 / 20,289 / 20,586 MiB** | `113 MiB` `MTLHeap` scratch aliasing + `4K↔64K` lazy KV + zero-copy `mode=2` verify (`-3.1 MiB`) |
| Post-verify GPU idle gap | **<0.03 ms (`0.04 ms` host stall)** | Async `pending_post_cb` avoids M2 Max's `0.5 ms` GPU DVFS droop cliff |
| `/v1/stats` & `/health` under load | **0.051–0.059 ms p50** (`0.27 ms` active) | 32 HTTP workers, HTTP/1.1 Keep-Alive (16-conn cap), cached `recent_requests`/idle JSON + lock-free snapshot |
| Continuous batching (`S = 2` short / `S = 4` mixed) | **236–266 tok/s** (`S = 2`) · **253 tok/s** (`S = 4`) | Mode C1 batched `blk.40` MTP + unified `B ≤ 8` verify (`20,597 MiB`, `+5.5%–7.0%` faster than sequential DFlash2) |
| Continuous batching (`S = 2` shared 18K CoW) | **128–151 tok/s** agg · **346–525 ms** C2 TTFT | Unified 256-tok paged KV CoW sharing + Shared-KV MMA union (`20,695–20,761 MiB`, `30×–44×` faster C2 TTFT) |
| Cold 18K arrival while Client 1 decodes | **318–516 ms** max gap (`302–352 ms` p95) | `C = 256` chunked prefill interleaving eliminates 15–18 s head-of-line freezes; `C = 1024` resumes immediately when solo |

Full methodology and logs: [`v0.6.4` Reproducibility & Full Telemetry](docs/benchmarks/2027-01-02-v0.6.4-reproducibility.md) · [Mode C1 Continuous Batching (`S = 1..4`)](docs/benchmarks/2026-12-30-continuous-batching.md) · [v0.5.0 (Sprint U) Benchmarks](docs/benchmarks/2026-12-29-sprint-u.md) · [Sprint T (`v0.3.0`) Benchmarks](docs/benchmarks/2026-12-29-sprint-t-v0.3.0.md) · [Sprint S Long-Context](docs/benchmarks/2026-12-28-sprint-s-long-context.md) · [v0.1.0 Leaderboard](docs/benchmarks/2026-12-28-v0.1.0-leaderboard.md) · [M2 Max Hardware Research](docs/research/) · [All Benchmarks](docs/benchmarks/).

---

## Coding Agents & Clients

Verify `Malm.app` or `malm serve` is listening on `127.0.0.1:7420`:

```sh
curl -s http://127.0.0.1:7420/health
# {"status":"ready","engine":"malm","version":"0.6.4","gpu":"Apple M2 Max"}
```

### `pi` (`~/.pi/agent/models.json`)

```json
{
  "providers": {
    "malm": {
      "api": "openai-completions",
      "apiKey": "malm",
      "baseUrl": "http://127.0.0.1:7420/v1",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "contextWindow": 65536,
          "maxTokens": 8192,
          "input": ["text", "image"],
          "reasoning": true
        }
      ]
    }
  }
}
```

Launch with `pi --provider malm --model qwen4-35b-a3b` or pick `malm / qwen4-35b-a3b` in `/model`.

### OpenCode (`~/.config/opencode/opencode.json`)

```json
{
  "provider": {
    "malm": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Malm (Local M2 Max)",
      "options": {
        "baseURL": "http://127.0.0.1:7420/v1",
        "apiKey": "malm-local"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 35B-A3B (Malm)",
          "attachment": true,
          "reasoning": true,
          "modalities": {
            "input": ["text", "image"],
            "output": ["text"]
          },
          "limit": {
            "context": 65536,
            "output": 8192
          }
        }
      }
    }
  }
}
```

Malm's 64K default context matches OpenCode's `limit.context: 65536` (`limit.output: 8192`), leaving ample headroom past OpenCode's ~18K system+tools prompt before auto-compaction at ~49.5K tokens.

### `curl` & OpenAI SDKs

```sh
curl -N http://127.0.0.1:7420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "reasoning_effort": "low",
    "temperature": 0.0,
    "stream": true,
    "messages": [{"role": "user", "content": "Write a Python ring buffer class."}]
  }'
```

Point any OpenAI-compatible client (Cursor, Continue, Aider, Python `openai` SDK) at `base_url="http://127.0.0.1:7420/v1"`, `model="qwen4-35b-a3b"`, and any non-empty API key.

### Anthropic SDKs & Clients (`POST /v1/messages`)

Malm natively serves Anthropic's Messages API (`POST /v1/messages` and `POST /v1/messages/count_tokens`) with buffered JSON and Anthropic SSE (`message_start`, `content_block_start`/`delta`/`stop`, `message_delta`, `message_stop`), `thinking` budgets, `tools` / `tool_use` / `tool_result`, base64/URL `image` blocks, and `stop_sequences`:

```sh
curl -N http://127.0.0.1:7420/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 512,
    "thinking": {"type": "enabled", "budget_tokens": 2048},
    "stream": true,
    "messages": [{"role": "user", "content": "Write a Python ring buffer class."}]
  }'
```

Point Anthropic SDKs or Anthropic-compatible agents at `ANTHROPIC_BASE_URL=http://127.0.0.1:7420`, `ANTHROPIC_API_KEY=malm`, and `model="qwen4-35b-a3b"`.

---

## Features

- **Continuous Batching & Multi-Client Server (`S = 1..4`):** 32 HTTP workers (zero-alloc byte header parser, HTTP/1.1 `Keep-Alive` capped at 16 idle sockets, `Transfer-Encoding: chunked`, zero-copy `[u8]` single-pass JSON parsing, cached `/v1/stats`, and lock-free `PromptScaffold` + single-lock batched `PromptTokenCache`) feed a tick-driven continuous scheduler. Solo `S = 1` stays on the untouched `DFlash2` fast path (`0 MiB` overhead); arriving concurrent OpenAI/Anthropic text clients promote live via zero-copy unified 256-token paged KV + CoW prefix sharing (`<= 20.8 GiB` on 32 GB Macs), interleave cold prefills in `C = 256` chunks with zero head-of-line freezes, batch `blk.40` MTP drafting into unified `B ≤ 8` verification, isolate per-slot disconnect cancellations (`finish_reason: "cancelled"`), and cleanly release multislot buffers back to solo mode on drain.
- **Vision & Tool Calling:** Accepts OpenAI `image_url`, Responses `input_image`, and Anthropic `image.source` (`data:` URIs, base64, or `file://` paths) with dynamic resizing and cached image follow-ups; formats OpenAI and Anthropic `tools` into Qwen4 XML and streams `delta.tool_calls` (OpenAI) or `tool_use` / `input_json_delta` blocks (Anthropic) with truncated-call rejection.
- **Reasoning Controls:** Maps OpenAI `reasoning_effort` (`off`, `minimal`, `low`, `medium`, `high`, `max`) and Anthropic `thinking` (`disabled`, `adaptive`, `enabled` with `budget_tokens`) to Qwen4's reasoning tiers, separating `<think>...</think>` into `reasoning_content` or `thinking` blocks, with a live server default configurable via `--reasoning`, `MALM_REASONING_EFFORT`, `POST /v1/config`, or `Malm.app`.
- **Multi-Session Prefix Cache:** Alternates cleanly across `pi`, `opencode`, and `Malm.app` via a 6-slot RAM LRU and persistent NVMe `.mpfx` cache without re-prefilling 18K system prompts.
- **Desktop Responsiveness on 32 GB Macs:** Unpinned startup, `60 s` idle residency release (configurable in Settings or via `POST /v1/residency` + one-click **Unpin now**), `4K↔64K` lazy KV growth/shrink, yielding 4-layer prefill command buffers, stock GPU priority, and `QOS_CLASS_USER_INITIATED` Engram workers keep WindowServer at 120 Hz with zero Metal OOMs.
- **Native `Malm.app`:**
  - *Chat:* Free sticky-bottom scroll, jitter-free streaming markdown and syntax highlighting, up to `8,192`-token replies, image attach/drop/paste, and shortcuts (`⌘1` Monitor, `⌘2` Chat, `⌘N` New Chat, `⌘.` Stop, `⇧⌘C` Copy API URL).
  - *Monitor, MenuBar & Settings:* Icon-only menubar mark with animated busy equalizer dots (`0%` idle CPU, respects Reduce Motion), live external-client activity (including multi-slot `N slots · agg tok/s` pill) and queue depth, unpinned residency status, live **Default reasoning** (`Off`/`Low`/`High`/`Max`) and **Context cap** (`4K`–`64K`) controls, Engram hit rate, Prefix RAM/NVMe bars with one-click Clear popover, speculative `×/step` gain, Metal memory gauge, and per-request breakdowns.

---

## CLI, API & Configuration

### CLI Commands (`malm`)

```sh
malm                                           # Metal device info + compute self-check
malm --help                                    # usage & model search paths
malm fetch [--dir <dir>] [--quant UD-IQ4_XS]   # download model shards, vision mmproj, & natively convert DFlash2 (--no-dflash/--no-vision/--keep-safetensors/--dry-run)
malm convert-dflash2 <in_dir> [out.gguf]       # convert DFlash2 safetensors -> GGUF v3 natively (zero Python; --no-verify)
malm serve --port 7420                         # OpenAI & Anthropic HTTP/SSE server (--ctx 65536, --reasoning off, auto-DFlash2, auto-Vision)
malm serve --model-dir /path/to/models         # explicit model directory (--shard1/--shard2/--mmproj/--no-vision/--dflash/--no-dflash/--reasoning/--stub)
malm generate <shard1> <shard2> <prompt> [max_tokens] [--dflash [path]] [--no-dflash]
malm inspect <gguf...>                         # inspect GGUF headers & slab layout
malm load-check <shard1>                       # measure zero-copy mmap + residency load time
malm tokenize <shard1> <text>                  # encode + decode round-trip check
```

Without `--model-dir` or `MALM_MODEL_DIR`, `malm serve` searches `./models`, `~/Library/Application Support/Malm/models`, and `~/.cache/malm/models` in order.

### HTTP API (`http://127.0.0.1:7420`)

| Endpoint | Purpose |
| --- | --- |
| `GET /health`, `GET /v1/health` | Non-blocking readiness check (`<1 ms` during active inference) |
| `GET /v1/models` | OpenAI model listing (`qwen4-35b-a3b`) |
| `GET /v1/stats` | Non-blocking telemetry: residency, active stage/speed, `active_slots`, `aggregate_decode_tok_s`, queue depth, tok/s, TTFT, `tokens_per_step`, Engram hits, RAM/NVMe prefix usage, Metal MiB, vision readiness, and per-request history |
| `POST /v1/chat/completions` | OpenAI chat completions (SSE streaming & buffered, vision, tools, `reasoning_effort`) with Mode C1 continuous batching (`S = 1..4`) and per-slot disconnect cancellation |
| `POST /v1/messages` | Anthropic Messages API (SSE streaming & buffered, `system`, `thinking`, `tools`/`tool_use`/`tool_result`, base64/URL `image`, `stop_sequences`) sharing the same continuous batching slots, CoW paged KV, prefix cache, and telemetry |
| `POST /v1/messages/count_tokens` | Fast non-GPU prompt token counting for Anthropic Messages payloads (`{"input_tokens": N}`) |
| `GET /v1/config`, `POST /v1/config` | Read or live-update server default reasoning effort (`{"reasoning_effort_default": "off"\|"low"\|"high"\|"xhigh"}`) without restarting |
| `POST /v1/cache/clear` | Clear live KV + RAM prefix cache slots (pass `?disk=true` or `{"disk":true}` to also purge NVMe `.mpfx` snapshots) |
| `POST /v1/residency` | Release wired GPU memory immediately (`{"resident":false}`) and/or update the idle unpin timeout live (`{"idle_unpin_sec":60}`) |

### Environment Variables

#### Model & Speculation

| Variable | Default | Purpose |
| --- | --- | --- |
| `MALM_MODEL_DIR` | auto-discovered | Root, `Qwen4-35B-A3B/`, or flat shard directory for GGUF weights, `mmproj-F16.gguf`, and sibling `DFlash2` |
| `MALM_SHARD1` / `MALM_SHARD2` | auto-discovered | Explicit shard 1 and shard 2 GGUF paths |
| `MALM_MMPROJ` | auto-discovered | Explicit vision projector (`mmproj-F16.gguf`) path |
| `MALM_NO_VISION` | unset (`0`) | Set `1` to disable vision encoder auto-attach |
| `MALM_VISION_MAX_PIXELS` | `589824` (`768²`) | Max resized image pixels (`smart_resize` multiples of 32) |
| `MALM_DFLASH_PATH` | auto-discovered | Explicit converted `DFlash2` (`dflash2-q4_k.gguf`) path |
| `MALM_NO_DFLASH` | unset (`0`) | Set `1` to disable `DFlash2` and use `blk.40` MTP only |
| `MALM_MTP_K` | `6` | Speculative draft horizon (`0` disables speculation) |
| `MALM_MTP_TREE` | `1` | Adaptive branching `blk.40` MTP tree (`0` forces linear MTP chain) |
| `MALM_REASONING_EFFORT` | `off` | Default reasoning effort (`off`, `low`, `high`, `xhigh`) when requests omit reasoning/thinking fields (`--reasoning` overrides) |

#### Memory, Cache & Scheduling

| Variable | Default | Purpose |
| --- | --- | --- |
| `MALM_CACHE_MAX_MB` | `1024` | Max pageable CPU RAM (MiB) for the 6-slot LRU prefix cache |
| `MALM_DISK_CACHE_MB` | `4096` | NVMe persistent prefix cache budget in MiB (`0` disables) |
| `MALM_DISK_CACHE_DIR` | `~/Library/Caches/malm/prefix_cache` | Directory for `.mpfx` v2 prefix snapshots |
| `MALM_DISK_CACHE_THREADS` | `4` | Parallel `pread` worker threads for NVMe snapshot restore |
| `MALM_PSO_CACHE_DIR` | `~/Library/Caches/malm` | Directory for the `MTLBinaryArchive` PSO cache |
| `MALM_IDLE_UNPIN_SEC` | `60` | Idle seconds before unpinning Metal residency and dropping the command queue (`0` disables) |
| `MALM_MAX_SLOTS` | `4` | Max concurrent Mode C1 continuous-batching slots (`1` forces solo-only FIFO; `2..4` enables live promotion & paged KV CoW) |
| `MALM_PREFILL_CB_LAYERS` | `4` | Layers per pipelined prefill `MTLCommandBuffer` (`0` = single 40-layer CB) |
| `MALM_GPU_PRIORITY` | unset (normal `1`) | Opt-in Metal command queue priority (`0` high, `1` normal, `2` low) |

#### Diagnostics

| Variable | Default | Purpose |
| --- | --- | --- |
| `MALM_DEBUG` | unset (`0`) | Verbose engine and vision debug logging |
| `MALM_GPU_TIME` | unset (`0`) | Per-command-buffer GPU execution timings |
| `MALM_SPEC_PROFILE` | unset (`0`) | Per-round speculative draft/verify acceptance breakdown |
| `MALM_PREFIX_DEBUG` | unset (`0`) | RAM and NVMe prefix cache hits, misses, and evictions |

---

## Architecture & Techniques

<p align="center">
  <img src="assets/pipeline.svg" alt="Malm End-to-End Inference Pipeline" width="100%" />
</p>

| Area | Technique | Implementation | Impact |
| --- | --- | --- | --- |
| **Memory & Startup** | Zero-GPU unpinned boot (`queue=nil`, `resident=false`), `60 s` idle unpin (`endResidency` + queue drop + `MTLPurgeableStateEmpty`/`Volatile` scratch), and `RO MAP_SHARED` zero-copy `mmap` | `metal/bridge.m`, `metal/qwen4_engine.m`, `server.blood` | `1.1–1.3 s` boot (`0` startup jetsam kills); frees **`~20.6 GiB`** wired RAM + AGX spill pool idle (`232–280 ms` warm wake, `0` WindowServer OOMs) |
| **Memory & Startup** | `113 MiB` `MTLHeapTypePlacement` disjoint scratch aliasing, granular `4K↔64K` lazy KV + immediate shrink-back, proportional DFlash2 (`>8K`) / CertLM (`>24K`) shedding, and direct MoE/CertLM dispatches | `metal/qwen4_engine.m`, `metal/dflash2_driver.h` | Cuts `-363 MiB` scratch (`B=1024` intact), eliminates AGX indirect-compute pools (`0` `dispatchThreadgroupsWithIndirectBuffer`), and holds 4K–64K at `20,292–20,589 MiB` |
| **Memory & Startup** | Persistent `MTLBinaryArchive` PSO disk cache + parallel build + 512-slot `b_idx_k_raw_cache` ring | `metal/qwen4_engine.m`, `metal/kernels.metal` | Caches all 177 Metal PSOs in `~/Library/Caches/malm/` (`~9 ms` warm load, auto-recovers corrupt caches); frees `173.25 MiB` GPU RAM |
| **Continuous Batching** | Mode C1 tick-driven continuous scheduler (`S = 1..4`) with zero-copy solo→multislot live promotion, unified 256-tok paged KV + CoW prefix sharing, `C = 256` chunked prefill interleaving, batched `blk.40` MTP drafting, coalesced multi-slot Engram paging, and Shared-KV MMA physical-union verify (`qsa_indexer_union_topk512_multislot`) | `metal/multislot.metal`, `metal/paged_kv.h`, `metal/multislot_driver.h`, `metal/engram.c`, `server.blood` | `0 MiB` solo overhead; `236–266 tok/s` (`S=2`) & `253 tok/s` (`S=4` mixed OpenAI+Anthropic) peak aggregate; `346–525 ms` 18K CoW TTFT (`151 tok/s` agg); `<520 ms` max chunk gap during cold 18K arrival; `<= 20,761 MiB` on 32 GB Macs |
| **Scheduling & CPU** | Normal macOS GPU priority default, per-4-layer yielding prefill CBs, zero-copy `mode=2` async `pending_post_cb`, resident-only HTTP DVFS warm-up kick, `__unsafe_unretained` ARC elimination, `threadGroupSizeIsMultipleOfThreadExecutionWidth`, and ARM64 asm sampler | `metal/bridge.m`, `metal/qwen4_engine.m`, `server.blood` | Smooth 120 Hz WindowServer interleaving; `-3.10 MiB` wired RAM (no checkpoint copies); `<0.03 ms` post-verify GPU gap avoids M2 DVFS droop; `8.1×–29.7×` faster CPU sampling |
| **Dense & MoE Decode (`B=2..8`)** | Register-direct Strided K-Split Apple8 `sgmatrix` decode kernels with FP16 magic-bias nibble unpack + expert-deduplicated `B=4..8` MoE (`moe_dedup_b8`, TG-SRAM `*_b8_c12` at `maxTPTG=640`, `*_b8_sgmat`) | `metal/gemm_decode.metal`, `metal/qwen4_engine.m`, `metal/dflash2_driver.h` | Zero `smW`, 0 inner barriers, 0 indirect dispatches; `1.13×–1.39×` magic-bias dense/LM wins, `+6.7%–13.4%` bit-exact `c12` (`382.6 GB/s`), & `1.25×–1.50×` `B=8` MoE dedup → **`203.5–204.3 tok/s`** Gorilla-6 mean (`0 MiB` extra RAM) |
| **Dense Prefill** | Apple7/8 `sgmatrix::mma_acc` `BM=32, BN=64` zero-repack prefill GEMMs (`Q5_K`/`Q8_0`/`Q6_K`/`BF16`/`F32`) with coalesced `float4` epilogue, magic-bias `Q5_K`/`Q6_K`, `packed_char4` `Q8_0`, & `M<512` `swap_xy` | `metal/gemm_prefill.metal`, `metal/qwen4_engine.m` | Bit-exact FP32-acc (`-24.6 ms / 40L`, `+7.18%` dense Splash), 6 TGs/core, `0 MiB` repack RAM |
| **MoE Prefill** | 3-stage parallel order-preserving grouping + 4-bucket Dynamic Tile-Worklist MoE (`BN=64/32/16/8` `IQ4_XS` Gate+Up & `Q4_K` Down) | `metal/moe_prefill.metal`, `metal/qwen4_engine.m` | `44×` faster grouping (`-32 ms`) and eliminates Zipf stragglers (`-194 ms`/chunk, `56.1 KiB` scratch) → **`1,260–1,275 tok/s`** cold prefill |
| **GDN & HC Prefill** | Chunkwise WY-32 BF16 GDN recurrence (`gdn_wy32_prep_hk` + `gdn_recurrence_chunk_wy_bf16`), fused `Q6_K` `hc_up_collapse_q6_k_prefill_bm32`, and `gemm_q8_0_bm32_bn64_smallm` | `metal/gdn_prefill.metal`, `metal/qwen4_engine.m` | Reuses dead `b_hc_g` (`0 MiB` extra RAM); `2.18×` GDN prefill, `1.36×` bit-exact HC up+collapse, `2.73×` `ssm_beta_alpha` (`-43 ms`/chunk) |
| **Quantized `B=1` & Router** | FMA-rearranged `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS` GEMV/MoE kernels + 64-TG cooperative single-dispatch MoE router + Top-8 softmax | `metal/kernels.metal`, `metal/qwen4_engine.m` | Shiftless `0xF0` nibbles, `uint2`/`uint4` loads, hoisted `-32·Σx`; removes 41 router dispatches and barriers per pass |
| **LM Head** | GPU-resident Certified Two-Stage Exact 248K LM Head | `metal/kernels.metal`, `metal/qwen4_engine.m` | Mid-riser `Q4_0` SoA sketch + Cauchy–Schwarz pruning + exact `Q6_K` (`1.62×–2.34×`, 0-mismatch greedy, shared by `blk.40` & `DFlash2`) |
| **GDN Mixer** | Unconditional BF16 GDN recurrent state + lazy deferred tape folding + TG-SRAM tree snapshots (`3×8 KiB`) | `metal/kernels.metal`, `metal/spec_verify.metal` | Cuts `b_gdn_S` `60 → 30 MiB`, `0 DRAM` branching-tree rollback, `0.00 ms` post on full accept |
| **Speculative Decode** | Auto-detected `DFlash2` `B≤8` cost-optimal branching tree drafter (`Q4_K`/`Q8_0`, `201 MiB`) with EWMA `s_alpha`, adaptive stochastic `K`, Split-K MMA attention, & hybrid long-context `DFlash2 ↔ blk.40` MTP scheduler | `metal/dflash2_kernels.metal`, `metal/dflash2_driver.h`, `metal/hybrid_spec.h`, `metal/qwen4_engine.m` | 1-CB 7-token draft, `0 MiB` extra LM head RAM, `5.96×` DF2 attn at 2K ring (`1.13 → 0.19 ms`), `+4.6%` greedy & `+13.9%` `temp=0.6` decode, automatic `pos > 2048` MTP handoff |
| **Speculative Decode** | Embedded `blk.40` adaptive wavefront branching MTP tree (`B≤8`, `B_wave=1..3`, calibrated cost/margin gate) + $O(1)$ `SAM-Decoding` suffix automaton + Bigram Token Recycling + 14-state `<tool_call>` XML jump-forward drafter | `metal/mtp_tree.h`, `metal/sam_draft.h`, `metal/qwen4_engine.m`, `server.blood` | Lossless greedy & without-replacement stochastic tree rejection (`temp > 0`), `133–138 tok/s` @ 18K & `+5.5%` @ 36K, `11.6 ns` suffix lookup, `49 ns` tool jumps |
| **Long Context (QSA)** | 128K GPU-resident adaptive-radix Top-512 (`qsa_indexer_topk512_v2`) + unconditional `Q8_0_v2` FP16-ALU KV + exact GQA-8 MMA sparse prefill + adaptive Split-K policy | `metal/qsa_attention.metal`, `metal/qsa_splitk.h`, `metal/qwen4_engine.m` | Eliminates 32K GPU→CPU cliff up to 128K (`0 B` extra scratch, bit-exact ties), saves `248–660 MiB` RAM, `2.58×–2.74×` faster sparse prefill attn |
| **Long Context Verify** | 2-way D-split MMA Shared-KV verify (`B=4..8` in 1 KV pass) + GQA-8 Split-K `Q8_0_v2` tree sparse attention + state compaction | `metal/spec_verify.metal`, `metal/qwen4_engine.m` | Exact per-row union (lossless, `0 B` extra RAM) cuts sparse verify KV DRAM reads `4×–8×` |
| **Engram Paging** | Async 8-thread `QOS_CLASS_USER_INITIATED` `F_NOCACHE` 64 KiB-coalesced NVMe pager (`B=1024`) + double-buffered chunk overlap + NEON `vqtbl1q_s8` | `metal/engram.c`, `metal/qwen4_engine.m` | Keeps UI QoS and 4 CPU cores free for macOS; `0 ms` Engram stall on prefill chunk 1+; `3.27×` NEON dequant; `85.4%` hot n-gram survival |
| **Prefix Cache** | 6-slot LRU pageable CPU cache + crash-safe NVMe persistent cache (`F_NOCACHE`, XXH64, format v2 `Q8_0_v2` + BF16, atomic rename, `is_sys_anchor`) | `metal/qwen4_engine.m`, `metal/prefix_disk_cache.h` | `6.6×–8.0×` faster turn saves; `473–742 ms` post-restart 18K TTFT (`24×–39×` faster, bit-exact output) |
| **Multimodal Vision** | Native Metal 3.1 Qwen3-VL ViT (Direct-RGBA8 + `uint4` loads + FP16 `64×64` MMA + `simdgroup_half8x8` FA2 + 4 KiB-aligned `F_NOCACHE` parallel `pread`) + 3D IMROPE | `metal/vision.m`, `metal/vision_kernels.metal` | `0 MiB` idle GPU RAM, `0%` UBC churn, `314 ms` GPU / `336 ms` wall ViT (`cos_sim = 0.999999`) |
| **Streaming & Server** | 32 HTTP workers (zero-alloc byte HTTP header parser, Keep-Alive 16-conn cap, `Transfer-Encoding: chunked`, zero-copy `[u8]` single-pass JSON, syscall-deduped sockets, cached `/v1/stats` splice), lock-free `PromptScaffold` + batched `PromptTokenCache`, `u64`-packed in-place `u32` BPE + pure-ASCII byte pre-tokenizer, parallel tokenizer/Metal boot, and coalesced pre-formatted per-step SSE | `tokenizer.blood`, `server.blood`, `main.blood`, `gguf_loader.blood`, `weights.blood` | `0.051–0.059 ms` `/v1/stats` (0–96 reqs, `0.32 ms` p95 active), `2.8×` faster 5 MB vision POST, `3.98×` faster merge-heavy BPE (`15.5M tok/s`), `2.7–4.2 ms` 6.4K 16-tool host overhead, `100–120 ms` warm boot (`-14.5 MiB` RSS), `1` TCP write/spec step (`47→30` reads/180t) |

---

## Development

### Building from Source

Requires macOS 15+, Xcode Command Line Tools (`metal` 3.2 + Swift), [Blood](https://github.com/anomalyco/blood) `0.0.28`, and [`just`](https://github.com/casey/just).

```sh
git clone https://github.com/HelgeSverre/malm.git && cd malm
just fetch-model              # build engine, download Qwen4-35B-A3B + vision mmproj, and natively convert DFlash2 into ./models
just install                  # compile Metal 3.2 shaders + opt-3 Blood binary + Malm.app -> ~/Applications/Malm.app
open ~/Applications/Malm.app  # or run headless via `just serve`
```

### `just` Recipes

#### Setup, Build & Run

| Command | Description |
| --- | --- |
| `just fetch-model [quant] [dir]` | Build release binary and run `malm fetch` (downloads 2-shard GGUF, `mmproj-F16.gguf`, and natively converts `dflash2-q4_k.gguf`; defaults: `UD-IQ4_XS`, `models`) |
| `just install` / `just reinstall` | Build and install release `Malm.app` to `~/Applications` |
| `just uninstall` | Remove `~/Applications/Malm.app` |
| `just serve [port]` | Run optimized `./target/malm serve` in the foreground (default port `7420`) |
| `just dev` | Build and launch debug `dist/Malm.app` |
| `just metal` | Compile Metal 3.2 shaders → `target/malm.metallib` (`-std=metal3.2 -O3`) |
| `just build` | Build dev Blood binary → `target/debug/malm` |
| `just release-build` | Build M2-native optimized binary (`BLOOD_CPU=native --opt 3 --lto thin`) → `target/malm` |
| `just app-build` / `just app-release-build` | Build and bundle `dist/Malm.app` (debug or release) |
| `just inspect <gguf...>` | Print GGUF metadata, quant breakdown, and M2 Max slab plan |
| `just wired-limit [mb]` | Raise macOS `iogpu.wired_limit_mb` cap (default `26624` MiB) |
| `just clean` | Remove `target/`, `dist/`, `.build/`, and `app/.build/` |

#### Testing, Benchmarks & Releases

| Command | Description |
| --- | --- |
| `just check` / `just lint` | Run `blood check` and `blood lint` |
| `just test` | Run the Blood unit test suite (`72` tests: `VERSION` sync, model discovery, `fetch`/`convert-dflash2`, OpenAI + Anthropic `/v1/messages` & `/v1/config`, production HTTP pipeline & property tests, Mode C1 continuous batching, `/v1/residency`, Keep-Alive, chunked, `u64` BPE, stats cache, & `PromptTokenCache`) |
| `just app-test` | Run the native `Malm.app` Swift unit test suite (`33` tests: SSE parsing, `StreamChunk`, backward-compatible chat storage + corruption backup, config/stats/multi-slot pill/number formatting, and daemon lifecycle) |
| `just test-qsa` | Run white-box native CPU + Metal GPU numerical parity and memory/residency tests without model weights |
| `just test-mutations` | Verify test sensitivity against 6 injected regressions ([`docs/testing.md`](docs/testing.md)) |
| `just bench` | Run Blood microbenchmarks (`BLOOD_CPU=native blood bench`) |
| `just bench-qsa <baseline.metallib>` | Benchmark 108 `Q8_0_v2` attention workloads against a baseline metallib |
| `just profile` | Profile `malm.main` with Blood's profiler |
| `just visuals` | Regenerate data-driven README SVGs (`banner.svg`, `benchmarks.svg`, `memory-residency.svg`, `pipeline.svg`) from `docs/benchmarks/benchmarks.json` |
| `tools/bench-qsa.sh <base-dir> target` | Interleaved A/B benchmark and byte-exact output comparison between two builds |
| `just bump <version>` | Update `VERSION`, `package.blood`, and `server.blood` (`MALM_VERSION`) together |
| `just release-status` | Verify Developer ID signing identity and notary profile |
| `just package` | Sign and archive `Malm.app` with Developer ID (no notarization) |
| `just release` | Sign, notarize, staple, and archive `Malm.app` |

### Repository Layout

- `VERSION`, `CHANGELOG.md`, `package.blood`, `main.blood`, `server.blood`, `tokenizer.blood`, `gguf_loader.blood`, `weights.blood`, `engine.blood`, `metal.blood` — version source of truth (`just bump`), release history, Blood engine host, GGUF loader & slab planner, BPE + streaming UTF-8 tokenizer, concurrent OpenAI HTTP/SSE server, telemetry, and XML tool-call parser
- `metal/` — **177** Metal 3.2 compute shaders across 10 modules:
  - `kernels.metal` — shader hub + core `B=1` quantized GEMV/GEMM, GDN, QSA, MoE, and Certified LM Head (90 kernels)
  - `gemm_prefill.metal` — Apple7/8 `sgmatrix` `BM=32, BN=64` prefill GEMMs (5 kernels)
  - `gemm_decode.metal` — register-direct K-Split `B=2..8` dense decode, magic-bias LM/HC/shexp/router, & expert-deduplicated `B=4..8` MoE kernels (15 kernels)
  - `gdn_prefill.metal` — chunkwise WY-32 BF16 GDN prefill, fused `Q6_K` HC collapse, & small-`M` `Q8_0` GEMM (4 kernels)
  - `moe_prefill.metal` — 3-stage parallel grouping + 4-bucket Dynamic Tile-Worklist `IQ4_XS` / `Q4_K` MoE prefill (11 kernels)
  - `qsa_attention.metal` — 128K GPU-resident Top-512 radix selector + `Q8_0_v2` GQA-8 FlashAttention-2 & MMA sparse prefill (6 kernels)
  - `spec_verify.metal` — tree-aware PLE/GDN/QSA verify, state compaction, & multi-row shared-KV MMA verify (12 kernels)
  - `dflash2_kernels.metal` — `DFlash2` parallel block drafter, Split-K MMA attention, & tree candidate extractor (11 kernels)
  - `vision_kernels.metal` — Qwen3-VL ViT + 3D IMROPE `Q8_0_v2` KV store & indexer pooling (12 kernels)
  - `multislot.metal` — Mode C1 continuous-batching & paged-KV PLE/GDN/QSA/indexer/union-verify shaders (11 kernels)
  - Host C/ObjC engine: `qwen4_engine.{h,m}`, `multislot_meta.h`, `paged_kv.h`, `multislot_driver.h`, `dflash2_driver.h`, `dflash2_convert.m`, `mtp_tree.h`, `hybrid_spec.h`, `prefix_disk_cache.h`, `sam_draft.h`, `qsa_splitk.h`, `vision.{h,m}`, `bridge.{h,m}`, `engram.{h,c}`
- `app/` — Native Swift macOS menubar monitor & multimodal chat app (`no.helgesverre.malm`)
- `packaging/` — Homebrew cask template (`packaging/malm.rb`)
- `docs/` — Architecture notes, research (`docs/research/`), ADRs (`docs/adr/`), and benchmarks (`docs/benchmarks/`)
- `tools/` — `bench_gorilla6.py`, `test_mutations.py`, `convert_dflash2.py`, `generate_visuals.py`, `bundle.sh`, `release.sh`, and `bench-qsa.{m,sh}`
- `probes/` — Gitignored scratch directory for isolated GPU/CPU microbenchmarks and tests

---

## License

MIT — see [LICENSE](LICENSE).
