# Changelog

All notable changes to **malm** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.4] - 2027-01-01

### Added
- **Opt-In `Heretic v3` Model Variant & APFS CoW Delta-Fetch (`metal/dflash2_convert.m`, `main.blood`, `server.blood`):**
  - Added `--variant <stock|heretic-v3>` (and `MALM_VARIANT`) to both `malm fetch` and `malm serve`, supporting [`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF`](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF) (`UD-IQ4_XS`, 911/911 matching tensors; shares Stock Shard 2 Engram, `mmproj-F16.gguf`, and `dflash2-q4_k.gguf` unchanged).
  - Implemented native macOS `clonefile(2)` + 44-tensor HTTP Range-fetch (`~210.4 MiB` instead of `20.5 GB`) with full-file `CC_SHA256` verification against the upstream Hugging Face LFS digest whenever Stock Shard 1 is already present, falling back to full download with free-space checks otherwise.
  - Updated `GET /v1/models` and `GET /v1/stats` to report `qwen4-35b-a3b-heretic-v3` when active while remaining drop-in compatible with existing API clients.
- **`Malm.app` One-Click Variant Switcher (`app/Sources/MalmApp/MalmClient.swift`, `SettingsView.swift`, `MenuBarView.swift`, `ChatView.swift`):**
  - Added `Model variant` (`Stock` | `Heretic v3`) controls in Settings and a compact `Model` (`Stock` | `Heretic`) switcher in the MenuBar popover, with live download progress bars (`Cloning Stock Shard 1` → `Downloading delta` → `Verifying full SHA-256`), automatic daemon restart on idle (~1.1 s), amber `Heretic v3` active badges in the MenuBar & Chat headers, and one-click `Settings → Storage → Heretic v3 → Remove`.

### Testing
- Added Blood CLI/variant/model-list unit assertions in `server_tests.blood` (**72** Blood tests) and Swift `ModelVariant`, launch-env, fetch-progress parsing, and restart-detection coverage in `app/Tests/MalmAppTests/ServerModelsAndLifecycleTests.swift` (**33** Swift tests).

## [0.6.3] - 2026-12-31

### Changed
- **Blood `0.0.28` Toolchain Upgrade (`package.lock`, `.github/workflows/`, `README.md`, `assets/`):** Upgraded Blood toolchain, `gguf` lockfile pin, CI/Release workflows, README, and data-driven SVG badges from `0.0.26` to `0.0.28`.

### Fixed
- **Mandatory `tool_choice` & Error Diagnostics (`server.blood`):** Reject mandatory OpenAI (`required` / named function) and Anthropic (`any` / named tool) choices with an explicit HTTP `400` before generation (keeping `auto`, `none`, and `/v1/messages/count_tokens` working); reset `tool_choice` flags cleanly on duplicate JSON keys; and surface field names (`param`) and expected constraints on OpenAI `400` validation errors instead of generic syntax errors.
- **Prompt Cache Budgeting & `.\n\n` BPE Parity (`server.blood`):** Include tool schemas, encoded tool prompts, and jump hints in the shared 32 MiB prompt-cache budget, evict messages when admitting tools, skip caching oversized tool entries, clear stale cached tools when plain-chat message caching runs out of headroom, and pre-encode combined `effort_*_tools` scaffolds so `.\n\n` merges match full-prompt tokenization bit-for-bit.
- **Think/Tool-Call Isolation (`server.blood`):** Keep `<tool_call>` tokens emitted inside `<think>...</think>` strictly in reasoning across all four OpenAI/Anthropic buffered and streaming decode state machines, preventing post-call reasoning leaks and duplicate tool execution.
- **Vision EXIF Orientation & Fail-Closed Residency (`metal/vision.{h,m}`, `metal.blood`, `weights.blood`):** Swapped EXIF orientation `5` (Transpose) and `7` (Transverse) transforms in the CoreGraphics fallback path (`malm_vision_apply_exif_transform`), and restored fail-closed `MetalError.AllocFailed` handling when non-empty `MTLResidencySet` creation fails.
- **CLI Flag & `--help` Parsing (`main.blood`):** Properly handle `--model-dir`, `--`, and unknown `--*` options in `malm generate`, and scope `-h`/`--help` on `tokenize` and `generate` to `args[1]` so literal `"--help"` prompt/text arguments are not hijacked.

### Testing
- Expanded automated test coverage to **72 Blood tests** (production HTTP pipeline, deterministic framing/stop/UTF-8/pretokenizer/cached-prompt property tests, prompt-cache starvation, duplicate `tool_choice`, and `.\n\n` BPE parity), **33 Swift tests**, **8 native CPU + full Metal GPU suites** (including pixel-by-pixel EXIF `1..8` fallback checks), and **`just test-mutations`** regression-sensitivity verification (`docs/testing.md`).

## [0.6.2] - 2026-12-31

### Added
- **OpenAI `tool_choice` Support (`server.blood`):** Added full parsing and validation for OpenAI `tool_choice` (`"none"`, `"auto"`, `"required"`, and `{"type":"function","function":{"name":...}}` tool filtering) alongside stricter request validation across OpenAI and Anthropic endpoints (rejecting empty `messages`, `max_tokens: 0`, out-of-range/NaN `temperature` and `top_p`, and Anthropic `tool_choice: {"type":"any"}` with empty `tools`).

### Fixed
- **Metal Engine, Vision, DFlash2 & Prefix Cache Hardening (`metal/qwen4_engine.m`, `metal/vision.{h,m}`, `metal/dflash2_driver.h`, `metal/multislot_driver.h`, `metal/prefix_disk_cache.h`, `metal/kernels.metal`, `metal/bridge.m`):**
  - Guarded NULL MTP/QSA buffers during prefix restore and delta-save when running without MTP layers, and reconciled RAM prefix-cache byte totals after saving DFlash2 snapshots.
  - Checked every command buffer and encoder in `malm_vision_encode_url` so GPU failures return errors instead of caching zero embeddings; dropped the vision command queue on idle unpin with lazy recreation and applied EXIF orientation on the ImageIO fallback path.
  - Disabled DFlash2 tree drafting during multimodal (mRoPE) decode so draft and verify positions stay aligned; hashed recursive `#include` shader headers and enforced Metal 3.2 compilation in runtime shader loading; fingerprinted DFlash2 weights in the NVMe prefix index with anchor fallback; rejected null buffer handles and balanced `[MTLResidencySet endResidency]` on cleanup.
  - Recovered KV/CertLM/DFlash2 sizing and cleared stale error codes in multislot admission and OOM paths, and avoided partial CertLM/DFlash2 attachment state on allocation failure.
- **HTTP Availability, Continuous Batching & Prompt/Decode Parity (`server.blood`, `tokenizer.blood`, `weights.blood`, `gguf_loader.blood`, `metal.blood`, `main.blood`):**
  - Returned `503 Service Unavailable` and kept accepting connections when `conn_ch` is momentarily full instead of terminating the accept loop; separated unread GPU-channel depth from queued waiting requests so continuous batching keeps interleaving when requests are queued.
  - Moved engine telemetry reads inside `state_mu` for `/v1/stats`, fixed per-slot telemetry and acceptance-rate deltas, and gated prefill progress snapshots strictly to prefill stages.
  - Fixed cached prompt encoding for `tools` and `tool` messages so trailing punctuation + newline BPE merges (`}\n`) match uncached tokenization bit-for-bit; deduplicated repeated XML `<parameter=…>` keys (last-wins); and hardened all four OpenAI/Anthropic buffered and streaming decode state machines for `<tool_call>` inside unclosed `<think>` and unexpected `<think>` transitions.
  - Hardened chunked transfer-encoding size/trailer validation, HTTP request-line byte checks, loopback port bounds (`1..65535`), exact-context multimodal rejection (`400`), loopback CORS headers on `408`/`413`, Unicode §3.9 D93b maximal-subpart UTF-8 streaming recovery, first-ID vocab precedence, GGUF header-size/saturating accounting, duplicate/oversized tensor rejection, graceful no-op residency handles, and CLI `--help`/flag/prompt-length validation.

### Testing
- Expanded automated test coverage to **58 Blood tests** (`server_tests.blood`, `weights_tests.blood`), **33 Swift tests** (`app/Tests/MalmAppTests/`), and **Carbon R1 Metal/CPU white-box regressions** (`tests/qsa_test.m`).

## [0.6.1] - 2026-12-31

### Security
- **Loopback Host & CORS Enforcement (`server.blood`):** Reject non-loopback `Host` headers with `403 Forbidden` (DNS-rebinding protection), enforce required `Host` on HTTP/1.1 per RFC 9112 §3.2, reject bare CR/LF, obs-fold, invalid header names, duplicate `Host`/`Content-Length`/`Transfer-Encoding`, and conflicting `CL+TE`, and restrict `Access-Control-Allow-Origin` (+ `Vary: Origin`) exclusively to loopback origins across JSON, SSE, and error routes.
- **Vision & Converter Hardening (`metal/vision.m`, `metal/dflash2_convert.m`, `metal/prefix_disk_cache.h`, `metal/bridge.m`):** Disabled local file path image reads by default (opt in via `MALM_VISION_ALLOW_LOCAL_FILES=1`), added raster UTI allowlist and pixel-bomb preflight, moved `HF_TOKEN` off `curl` argv to `-K -` stdin, enforced `O_NOFOLLOW | O_NONBLOCK` + regular-file `fstat` checks, `0700` + `geteuid()` cache directory validation, and bounded GGUF/safetensors header & tensor parsing.

### Added
- **API Parity & Graceful Shutdown (`server.blood`, `engine.blood`, `metal/bridge.{h,m}`):** Implemented OpenAI `stop` sequences, Anthropic `tool_choice`, `POST /v1/residency {"resident": true}` wake-up, per-slot Mode C1 speculative telemetry (`malm_qwen4_slot_telemetry`), `SO_SNDTIMEO` client send timeouts, and `SIGTERM`/`SIGINT` signal-safe accept wakeup with clean channel/worker teardown.

### Fixed
- **Metal 3.2 Barriers, Speculative Math & GPU Error Isolation (`metal/kernels.metal`, `metal/gemm_decode.metal`, `metal/dflash2_kernels.metal`, `metal/mtp_tree.h`, `metal/qwen4_engine.m`, `metal/multislot_driver.h`, `metal/dflash2_driver.h`, `justfile`):** Compiled shaders with `-std=metal3.2` and explicit device-scope router barriers; clamped Q5_K embed & argmax indices; fixed duplicate/NaN draft guards, strict `<` rejection sampling, `NaN`/`Inf`/`top_p == 0` sampling sanitization, and `cert_lm_xnorm_reset` tiny-norm fallback; isolated GPU CB errors across `ms_flush_pending_gdn_tapes`, `ms_draft_mtp_waves`, `resolve_certified_lm_overflow`, `slot_prefill_chunk` MTP catch-up, and `Case B` solo-to-multislot promotion; skipped corrupt siblings during CoW admission; and retried CertLM rebuilds after transient allocation/purge failures.
- **NVMe Prefix Cache, Engram & Vision (`metal/prefix_disk_cache.h`, `metal/engram.c`, `metal/vision.m`):** Fixed a critical bug that rejected and unlinked valid `> 2048`-token DFlash2 `.mpfx` snapshots on load; treated truncated `.mpfx` section reads as corrupt and unlinked them; fixed `clear_gen` save races; made Engram hit/miss stats atomic with `EINTR` handling and DAG validation; fixed EXIF orientation 5–8 portrait rotation dimensions; and invalidated cached `mmproj` metadata on reload errors.
- **HTTP Streaming, Tokenizer & CLI (`server.blood`, `tokenizer.blood`, `weights.blood`, `gguf_loader.blood`, `main.blood`):** Added O(N) incremental chunked decoding with 30 s read deadline, `PromptTokenCache` byte caps, 256-byte BPE chunk bounds, strict Anthropic `tool_result` & non-user image validation, and strict CLI/GGUF overflow guards.
- **`Malm.app` Persistence, Attachments & Markdown (`app/Sources/MalmApp/`):** Preserved unreadable `chats.json` without overwriting, fixed EXIF orientation passthrough and opaque white alpha compositing for attached images, enforced `O_NOFOLLOW | O_NONBLOCK` regular-file reads, preserved `<tool_call>` inside fenced code blocks and inline backticks (CommonMark §4.5), stripped non-`http`/`https` Markdown link schemes, and fixed Mode C1 send-button availability.

### Testing
- Expanded automated test coverage to **54 Blood tests** (`server_tests.blood`), **32 Swift tests** (`app/Tests/MalmAppTests/`), and **Wave 1–3 Metal/CPU white-box regression suites** (`tests/qsa_test.m`).

## [0.6.0] - 2026-12-30

### Added
- **Mode C1 Continuous Batching & Unified Paged KV (`S = 1..4`) (`metal/multislot.metal`, `metal/multislot_meta.h`, `metal/paged_kv.h`, `metal/multislot_driver.h`, `metal/qwen4_engine.{h,m}`, `metal/engram.{h,c}`, `engine.blood`, `server.blood`):**
  - Added **11 hand-written Metal 3.1 multislot & paged-KV compute shaders** (**177** shaders total across 10 modules): per-slot PLE dilated conv, GDN Conv1D & BF16 recurrence with deferred tapes, paged `Q8_0_v2` QSA KV store and indexer pooling/scoring/Top-512 physical translation, post-verify history/cstate advances, and `qsa_indexer_union_topk512_multislot` feeding the zero-spill Multi-Row Shared-KV MMA kernel (`flags = 5`, `0 B` extra Metal RAM).
  - Implemented `MalmPagedKVPool` (256-token pages, overflow-safe atomic-rollback allocator, copy-on-write prefix page sharing across active sibling slots, refcount reclaim) and coalesced multi-slot async Engram paging (`malm_engram_fetch_multislot_async`).
  - Added 13 C FFI entry points (`MALM_MAX_SLOTS`, default `4`) with a **zero-overhead solo `S = 1` fast path** (untouched `DFlash2`, `0 MiB` extra RAM), seamless zero-copy live promotion (`malm_qwen4_slot_promote_live`, `884/884` bit-identical chars vs solo greedy reference), lazy `132.85 MiB` 4-slot buffers allocated only after DFlash2 shed (`-224 MiB`), batched `blk.40` MTP drafting (`S=2: K={3,3}`, `S=3: K={2,2,1}`, `S=4: K={1,1,1,1}`) verified in a single `B ≤ 8` trunk pass, and clean `exit_to_solo` teardown back to solo `4K` KV + DFlash2 + idle unpin.
  - Upgraded the Blood GPU scheduler to tick-driven continuous batching supporting simultaneous mixed OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) streams, `C = 256` chunked prefill interleaving (up to 4 decode ticks per multi-chunk prefill, returning immediately to `C = 1024` when solo), independent per-slot disconnect cancellation, and safe control-queue draining for `/v1/cache/clear` & `/v1/residency`.
- **Multi-Slot Telemetry & `Malm.app` Live Pill (`server.blood`, `app/Sources/MalmApp/MalmClient.swift`):** Exposed additive `active_slots` and `aggregate_decode_tok_s` in `GET /v1/stats` and rendered live multi-slot activity (`N slots · agg tok/s`) in `Malm.app`'s header activity pill while remaining fully backward-compatible with older servers.
- **Benchmark Report (`docs/benchmarks/2026-12-30-continuous-batching.md`):** Recorded live `UD-IQ4_XS` `S = 1 / 2 / 4` stress and throughput numbers on Apple M2 Max 32 GB (`236–266 tok/s` `S=2` & `253 tok/s` `S=4` mixed OpenAI+Anthropic peak aggregate, `128–151 tok/s` aggregate + `346–525 ms` C2 TTFT on shared 18K CoW prefixes, `318–516 ms` max inter-chunk gap during cold 18K arrival vs `15.8 s` freeze, and `20,597–20,761 MiB` peak Metal allocation).

### Testing
- Added 3 concurrent continuous-batching loopback tests in `server_tests.blood` (**49** Blood tests), white-box paged-KV CoW / lifecycle / `promote_live` / `B = 8` Shared-KV MMA tail-boundary / admission-control / EOS / solo-prefill-guard suites in `tests/qsa_test.m`, and multi-slot stats/pill/busy-state tests in `app/Tests/MalmAppTests/ServerModelsAndLifecycleTests.swift` (**28** Swift tests).

## [0.5.12] - 2026-12-30

### Fixed
- **Space Thousands Separators (`app/Sources/MalmApp/Theme.swift`, `ChatView.swift`):** Switched `MalmTheme` integer/MiB number formatting and chat reply-limit labels from commas (`65,536`, `1,024 MiB`) to spaces (`65 536`, `1 024 MiB`, `4 096 MiB`) across Monitor, Chat, MenuBar, and Settings.
- **Monitor Inspector & Settings Layout (`app/Sources/MalmApp/MonitorView.swift`, `ChatView.swift`, `SettingsView.swift`):** Widened the Monitor/Chat inspector sidebar (`245 → 264pt`, `215 → 228pt` narrow) and gave `RightPairRow` values layout priority so `Metal memory` (`19.9 / 21.3 GiB`) and `Context` (`65 536`) never truncate mid-string; widened Settings (`540×660`) so `http://127.0.0.1:7420/v1`, `Copy`, and `Saved chats` fit cleanly without wrapping or clipping.
- **Pointing-Hand Hover Cursors (`app/Sources/MalmApp/`):** Added native macOS 15 `.pointerStyle(.link)` hover cursors (`pointingHandCursor`) across header `Monitor`/`Chat` tabs, header controls, footer copy link, Monitor cards/rows, Settings buttons/pills, MenuBar actions, Chat controls, and dropdown menus.

### Testing
- Added space-separator unit coverage in `app/Tests/MalmAppTests/ServerModelsAndLifecycleTests.swift` (**26** Swift tests).

## [0.5.11] - 2026-12-30

### Added
- **Native Anthropic Messages API (`server.blood`, `server_tests.blood`):** Implemented `POST /v1/messages` (buffered JSON and Anthropic SSE: `message_start`, `content_block_start`/`delta`/`stop` for `thinking`, `text`, and `tool_use` with `input_json_delta`, `message_delta`, `message_stop`, and mid-stream `event: error`) and non-GPU `POST /v1/messages/count_tokens` across both live Metal and `--stub` modes. Supports string/block-array `system` (ignoring `cache_control`), `text`, base64/URL `image` (routed into Vision), `thinking` (`disabled`/`adaptive`/`enabled` with `budget_tokens` tiers), `tools` / `tool_choice` / `tool_use` / `tool_result` (with clean `tool`-before-`user` splitting and truncated tool-call rejection), UTF-8-safe cross-chunk `stop_sequences`, uncached `input_tokens` + `cache_read_input_tokens`, Anthropic error envelopes, and shared GPU queue / prefix cache / `/v1/stats` telemetry.
- **Live Server Config & Default Reasoning CLI (`server.blood`, `main.blood`):** Added instant non-GPU `GET /v1/config` and `POST /v1/config` (`{"reasoning_effort_default":"off"|"low"|"high"|"xhigh"}`) plus `--reasoning <level>` / `MALM_REASONING_EFFORT` startup defaults inherited by both OpenAI and Anthropic requests when reasoning/thinking is omitted.
- **`Malm.app` Controls & Native Swift Unit Test Suite (`app/`, `justfile`, `.github/workflows/ci.yml`):** Added **Default reasoning** (`Off`/`Low`/`High`/`Max`, live-synced via `POST /v1/config` and `MALM_REASONING_EFFORT`) and **Context cap** (`4K`/`8K`/`16K`/`32K`/`64K`, passed via `--ctx <N>` with inline restart indicator & safe `restartEngine()`) in Settings and the MenuBar popover; added `MalmAppTests` (`25` Swift tests, wired into `just app-test` and GitHub Actions CI) covering `StreamChunk`, split-CRLF/EOF SSE parsing (fixing a Swift grapheme-cluster CRLF split bug), backward-compatible chat storage + corruption backup, config/stats decoding, and daemon lifecycle transitions.

### Performance
- **`moe_down_q4_k_b8_c12` TG-SRAM Occupancy Lift (`metal/gemm_decode.metal`):** Cooperatively staged `h_in[p0]`/`h_in[p1]` into `4 KiB` FP32 threadgroup memory (`sh_y[2][128]`), disabled outer `rr` unrolling to prevent LLVM LICM register hoisting, and shared `uchar4` weight unpack across both tokens in `cnt == 2`. Lifts `maxTotalThreadsPerThreadgroup` from `448` (`CRITICAL <512`) to `640`, preserves `0.00e+00` bit-exact FP32 output with `0 B` extra RAM, and speeds up Bucket-A MoE down by **`+6.7%`** on `B=8` mix, **`+6.8%`** on `cnt=1` (`382.6 GB/s`, 95.6% of M2 Max DRAM roofline), and **`+13.4%`** on `cnt=2`.
- **DFlash2 Sprint-U Cost Calibration, EWMA `s_alpha`, & Adaptive Stochastic `K` (`metal/dflash2_driver.h`, `metal/qwen4_engine.m`):** Replaced stale pre-Sprint-T verify/draft timings (`18.4..33.6 ms` / `4.3 ms`) with empirical Sprint-U latencies (`14.2..22.3 ms` / `2.6 ms`), added closed-loop per-request EWMA `s_alpha` calibration (`0.45..0.96`), and added cost-optimal adaptive `K` truncation (with early EOS/reach cutoff skipping unneeded 96K logit scans) when `temperature > 0`. Interleaved `A/B/A/B` benchmarks measure **`+4.64%`** on Gorilla-6 greedy (`182.0 → 190.4 tok/s`, `math +12.0%`, `sql +4.6%`) and **`+13.89%`** on `temperature=0.6` sampled decode (`103.3 → 117.6 tok/s`, `s_prose +14.7%`, `s_code +13.4%`).

### Testing
- Expanded Blood test suite to **46 tests** (`server_tests.blood`), added **25 Swift tests** (`app/Tests/MalmAppTests/`), and added `moe_down_q4_k_b8_c12` `maxTotalThreadsPerThreadgroup >= 640` + DFlash2 EWMA convergence/clamping assertions to `tests/qsa_test.m`.

## [0.5.10] - 2026-12-29

### Fixed
- **Speculative & Async GPU State Invalidation (`metal/qwen4_engine.m`, `metal/dflash2_driver.h`):** Added `invalidate_live_state_on_spec_error` across all six error exits in `malm_qwen4_spec_step` so discarding `gdn_tape_pending` on GPU/Engram failure always clears `live_len`, `live_img_sig`, `mtp_ready`, and draft history; waited on in-flight Engram workers before early-returning on read error; invalidated `live_len` on `flush_pending_gdn_tape` CB errors; drained trailing previous-request `pending_post_cb` at entry to `malm_qwen4_prefill_cached_ex` and `malm_qwen4_prefill_multimodal`; and deferred DFlash2 `df_ring_len` / `df_pend_count` updates until after `[cb waitUntilCompleted]` succeeds (resetting the ring on error).
- **Live `mmproj` Hot-Reload & Strict GGUF Validation (`metal/vision.m`):** Added `stat`/`fstat` TOCTOU-safe metadata tracking in `malm_vision_encode_url` so replacing `mmproj` on disk while serving immediately reloads tensor offsets, flushes stale ViT LRU embeddings, and updates `mmproj_fingerprint`/`out_hash`; rejected duplicate tensor names and out-of-bounds tensor offsets in `vis_parse_gguf`.
- **NVMe Prefix Cache Safety & DFlash2 Fingerprinting (`metal/prefix_disk_cache.h`, `metal/qwen4_engine.m`):** Fixed unsigned underflow in section bounds validation, enforced mandatory/atomic MTP and DFlash2 section pairs plus `df_ring_len` bounds, fingerprinted attached DFlash2 weights (bumping format version to `3` and dropping stale drafter rings on swap while preserving trunk KV), evicted deleted/corrupt ghost index entries with automatic fallback to shorter prefixes, re-verified `img_sig`/`require_mtp_ready`/`max_match_len` on file load, widened `filename` buffers to 256 bytes, deduplicated against active async writes, and stopped cleaning up active same-PID temp files.
- **HTTP Server Overflow, Tool-Call, Escaping & Vision/Residency Hardening (`server.blood`):** Eliminated `u64` integer-overflow traps in `Content-Length`, chunked-encoding, and digit parsers (returning HTTP `413` / `400`); required `is_valid_json_value` to consume the entire trimmed value (preventing invalid unquoted tool arguments like `42 ms`); fixed `</parameter>` splitting inside parameter values, unparseable/unclosed/nested `<tool_call>` silent drops (falling back cleanly to `content`), and special-token `max_tokens` bypasses; escaped all control bytes `< 0x20` as `\b`/`\f`/`\u00XX`; stopped injecting raw `<|image_pad|>` tokens when `--no-vision`; returned `"code":"context_length_exceeded"` on multimodal overflow; validated `POST /v1/residency` with HTTP `400` on malformed/negative inputs; and included RAM/disk prefix byte changes in `stats_rev`.
- **Strict CLI Routing, Exit Codes & Serve Fallback (`main.blood`):** Routed every subcommand explicitly, exiting `2` on missing args or unknown subcommands and `1` (on `stderr`, after `defer` cleanup) on `inspect`/`tokenize`/`load-check`/`generate`/`serve` hard errors; restricted `malm serve` stub fallback strictly to missing default auto-discovered shards (eliminating the 20+ GiB leak on tokenizer failure); rejected empty `malm generate` prompts; and unified `SHARD1_IDENTITY_BYTES` across `serve` and `generate`.
- **Safetensors Converter & Fetcher Safety (`metal/dflash2_convert.m`):** Added overflow-safe header/shape/offset/byte-length checks and `fsync` + PID-qualified atomic output in `malm_io_convert_dflash2`; validated `.gguf`/`.safetensors` headers before skipping existing downloads; auto-retried `curl -C -` from byte 0 on HTTP 416/range errors; and tracked fetch-owned `model.safetensors` with a marker file so retries still clean up downloaded temp files without touching user-supplied ones.
- **Malm.app Lifecycle, Streaming & Persistence Races (`app/Sources/MalmApp/MalmClient.swift`):** Isolated cancelled `streamTask` cleanup by `turnID`/`chatID`; detected premature SSE EOF without `[DONE]`/`finish_reason` and made `StreamChunk.Choice.delta` optional; eliminated the 5 s Keep-Alive poll collision (4 s poll + retry + `daemonProcess?.isRunning` guard), orphaned daemon starts, and premature `stopEngine()` "External" lockouts; serialized GPU residency requests with decoded error/toast feedback; added backward-compatible `decodeIfPresent` decoding on `ChatTurn`; and matched turn telemetry by SSE request ID while resetting `seenRequestTimes` across restarts.

### Added
- **Expanded Regression Coverage (`server_tests.blood`, `tests/qsa_test.m`):** Added 6 Blood tests (`41` total) covering HTTP `Content-Length`/chunked overflow (`413`), trailing-token JSON tool args, embedded `</parameter>`, control-char JSON escaping, strict `/v1/residency` `400`, special-token `max_tokens` + tool-call fallback, and `--no-vision`; added Metal/CPU white-box tests for speculative Engram failure invalidating `live_len`, live `mmproj` tensor-payload hot-reload, duplicate-tensor `mmproj` rejection, NVMe DFlash2 fingerprint mismatch, ghost-entry fallback, and header underflow rejection.

## [0.5.9] - 2026-12-29

### Fixed
- **Engram Disk-Read Error Propagation (`metal/engram.h`, `metal/engram.c`, `metal/qwen4_engine.m`):** Made `io_errors` an atomic monotonic counter (`malm_engram_io_errors`) incremented immediately on any failed `read_row_direct` or short coalesced `pread`, and added `engine_check_engram_io_error` across `malm_qwen4_step`, `run_trunk_batch_internal_ex`, `malm_qwen4_prefill_batch`, `malm_qwen4_prefill_multimodal`, and `malm_qwen4_spec_step` so failed disk reads abort inference with `MALM_ERR_INVALID_STATE` instead of continuing with zero-valued embeddings.
- **DFlash2 KV Commit Error Handling (`metal/dflash2_driver.h`, `metal/qwen4_engine.m`):** Reset `df_ring_len`, `df_pend_count`, and `df_pend_pos0` while setting `last_cb_error` and `MALM_ERR_GPU_CB` on any `dflash2_commit_ctx_sync` command-buffer error so an incomplete DFlash2 ring can never be treated as valid, and propagated commit failures out of `malm_qwen4_step`.
- **Vision `mmproj` Weight Fingerprinting (`metal/vision.h`, `metal/vision.m`):** Computed `mmproj_fingerprint` (file identity + full GGUF header + first 64 bytes of all 334 parsed tensors + 32 strided 4 KiB slices) during `malm_vision_create` and mixed it into `out_hash`, invalidating RAM and NVMe multimodal prefix caches whenever `mmproj` weights are replaced while preserving text-only prefix reuse.
- **CLI Metal Init & `malm generate` Argument Exit Codes (`main.blood`):** Wrote `metal_init()`, `metal_device_info()`, and `metal_self_check()` errors to `stderr` with exit code `1`, and rejected incomplete `malm generate` invocations with usage on `stderr` and exit code `2`.
- **Safe `MalmQwen4Engine` Default Initializer (`metal/qwen4_engine.m`, `tests/qsa_test.m`):** Added `- (instancetype)init` initializing `cancel_fd = -1` and `env_mtp_k_override = -1`, fixing closed-stdin EOF cancellation in CI and ensuring synthetic speculative tests actually exercise the SAM draft → verify path.

### Added
- **Tightened White-Box Failure Tests (`tests/qsa_test.m`):** Verified SAM speculative verify error injection (`env_mtp_k_override == -1`, `sam_hits == 1`), live-prefix multimodal anchor-prefill one-shot error recovery (`prefix_hits == 1`), truncated-shard Engram I/O error propagation (no cache insertion + `MALM_ERR_INVALID_STATE`), DFlash2 commit CB error ring reset, and 1-byte `mmproj` weight flips invalidating `malm_vision_fingerprint` and `out_hash`.

## [0.5.8] - 2026-12-29

### Fixed
- **Airtight Async GPU Error Propagation (`metal/qwen4_engine.m`, `metal/dflash2_driver.h`):** Made `flush_pending_post_cb` return an explicit failure status and record `MALM_ERR_GPU_CB` while invalidating live state and draft history; checked it across `flush_pending_gdn_tape`, KV resizes, batched trunk execution, MTP tree drafting, and DFlash2 draft/commit paths. Removed mid-step `last_cb_error = 0` clears before speculative verification and inside prefill chunk loops so failed async command buffers can never be swallowed or fall back to single-step decode with invalid state.
- **Multimodal System-Prefix Anchor Failure Handling (`metal/qwen4_engine.m`):** Stopped `malm_qwen4_prefill_multimodal` (and `malm_qwen4_prefill_cached_ex`) from falling through when the system-prefix anchor prefill returns `0xFFFFFFFFu`, preserving `last_error_code`, resetting live GPU state cleanly, and returning `0xFFFFFFFFu` with `out_final_kv_len = 0`.
- **Engram Zero-Weight Substitution Prevention (`metal/engram.c`):** Added an aligned 8 KiB stack fallback in `read_row_direct` whenever worker/inline scratch allocation is unavailable, stopped spawning degraded `NULL`-scratch workers in `malm_engram_create`, and made `read_row_direct` return an explicit status so failed `pread` rows are counted in `io_errors` and never inserted into the Engram cache as zero weights.
- **Comprehensive Prefix-Cache Model Content Fingerprint (`metal/bridge.h`, `metal/bridge.m`, `gguf_loader.blood`, `engine.blood`, `metal/qwen4_engine.h`, `metal/qwen4_engine.m`, `main.blood`):** Added `malm_io_file_identity` (`stat` size/inode/mtime + full GGUF header via `F_NOCACHE`) for shard 1 and expanded `malm_compute_weight_content_digest` to mix `shard1_identity`, 32 strided 4 KiB slices per Metal weight slab, the first 64 bytes of every populated tensor across globals and all 41 layers, and shard 2's identity, header, and 32 strided slices.
- **Vision Error HTTP Status Classification (`metal/vision.h`, `metal/vision.m`, `metal/qwen4_engine.m`):** Distinguished `MALM_VIS_ERR_INVALID_INPUT` (HTTP `400`) from internal `MALM_VIS_ERR_GPU_CB`, `MALM_VIS_ERR_ALLOC`, and `MALM_VIS_ERR_IO` failures (HTTP `500` + error telemetry) via `malm_vision_last_error`.
- **CLI `malm generate` Error Exit Status & Stderr (`main.blood`):** Extracted `run_generate_cmd` so `defer` cleanup runs on every failure path, wrote all `malm generate` errors to `stderr`, and exited with code `1` instead of `0`.

### Added
- **Injected-Failure Regression Tests (`server.blood`, `server_tests.blood`, `tests/qsa_test.m`):** Added an end-to-end Blood HTTP/SSE test injecting GPU decode errors (`35` Blood tests total; verifies buffered HTTP `500`, streaming SSE `"finish_reason":"error"` / `"code":"gpu_inference_error"` / `[DONE]`, and `/v1/stats` telemetry) plus Metal/CPU white-box tests for injected async `pending_post_cb` failures, direct multimodal anchor-prefill failure recovery, synthetic 334-tensor `mmproj` Vision error classification, non-zero IQ4_NL Engram reads (`+113.0f` across 0/2/8 threads), and off-grid interior tensor byte-flip fingerprinting.

## [0.5.7] - 2026-12-29

### Fixed
- **Strict Context-Window Enforcement (`server.blood`, `main.blood`, `metal/qwen4_engine.m`):** Bounded decode steps and speculative draft lengths against the actual post-prefill context position (`pos` vs `ctx_cap`, including expanded multimodal tokens), returning `finish_reason: "length"` when exhausted and removing the silent `pos = max_ctx - 1` KV overwrite in `malm_qwen4_step`.
- **Complete XML Tool-Call Validation (`server.blood`):** Required closing `</parameter>` and `</function>` tags in `parse_qwen4_tool_call` (while preserving literal `</function>` inside parameter values), stopped parsing unfinished `<tool_call>` blocks at EOF/truncation, and ensured token/context exhaustion mid-call reports `finish_reason: "length"` instead of emitting truncated tool arguments.
- **KV Allocation Failure Invalidation & Recovery (`metal/qwen4_engine.m`):** Explicitly tracked KV buffer validity (`kv_alloc_invalid`), invalidated capacity before releasing old buffers on cold resizes, and added automatic fallback recovery to the baseline 4K KV tier on allocation failure so subsequent requests or prefix restores can never touch `nil` buffers.
- **GPU & Engine Error Propagation (`metal/qwen4_engine.h`, `metal/qwen4_engine.m`, `engine.blood`, `server.blood`, `MalmClient.swift`):** Exposed explicit `MALM_ERR_*` engine error codes via `malm_qwen4_last_error`; prefill and decode GPU/KV failures now surface HTTP `500` or SSE `"error"` / `finish_reason: "error"` frames, record `finish_reason: "error"` in telemetry, and display the failure in `Malm.app` instead of masquerading as `finish_reason: "stop"`.
- **GPU Wake-Up Cancellation Cleanup (`server.blood`):** Guaranteed active-request reset back to `"ready"`/`"idle"` on every exit path after entering `"waking"`, preventing `Malm.app` from getting stuck busy when a client disconnects mid-wake.
- **Pre-Existing `model.safetensors` Preservation & Quant Alignment (`metal/dflash2_convert.m`, `metal/qwen4_engine.m`):** Only delete `model.safetensors` after DFlash2 conversion when `malm fetch` downloaded it in the current run; reject unsupported `--quant` values up front (`UD-IQ4_XS` required by the fused Metal 3.1 kernels) and validate core tensor `elem_type`s in `malm_qwen4_create`.
- **Vision Content Hashing, Odd `--ctx` Strides, Prefix Model Fingerprint & Engram Thread Safety (`metal/vision.m`, `metal/qwen4_engine.m`, `metal/prefix_disk_cache.h`, `metal/engram.c`):** Hashed loaded image bytes + `max_pixels` instead of file paths in the Vision LRU cache; unified QSA indexer pool strides on `cap >> 2` (fixing non-multiple-of-4 `--ctx` values like `5001`); mixed sampled weight-slab and shard-2 content digests into the NVMe prefix-cache model fingerprint; checked `pthread_create` return values in Engram with safe worker-count clamping and a 0-thread synchronous inline fallback.
- **Safe Chat History Persistence (`app/Sources/MalmApp/MalmClient.swift`):** Backed up unreadable or schema-incompatible `chats.json` files to `chats.backup-<timestamp>.json` (and blocked overwrites if backup fails) instead of silently replacing history on the next save.

### Added
- **Expanded Regression & CI Coverage (`server_tests.blood`, `tests/qsa_test.m`, `.github/workflows/ci.yml`):** Added 6 Blood tests (`34` total, including live `POST /v1/residency` state transitions, mid-wake disconnect recovery, incomplete tool-call rejection, context-window draft bounds, error payloads, `--quant` validation, and a `@budget(max_heap_allocs: 0, runtime: true)` hot-path regression check), added white-box tests in `tests/qsa_test.m` for KV alloc recovery, odd `--ctx 5001` strides, vision content hashing, Engram thread/inline fallback, and weight content fingerprinting, and executed `./target/test-qsa` in CI.

## [0.5.6] - 2026-12-29

### Added
- **Live GPU Residency API & Settings Controls (`server.blood`, `MalmClient.swift`, `SettingsView.swift`, `MenuBarView.swift`):** Added `POST /v1/residency` (`{"resident": false}` for immediate unpin and/or `{"idle_unpin_sec": N}` to update the idle unpin timeout live without restarting), exposed `idle_unpin_sec` in `/v1/stats`, surfaced `"waking"` in `active_request.stage` (rendered as `"Waking GPU…"` in `Malm.app` Monitor & MenuBar), added a **GPU Residency** section in Settings (`15s` / `1m` / `5m` / `Off` idle unpin selector persisted in `UserDefaults` + one-click **Unpin now** button), and added unit tests (`28` Blood tests total).

### Fixed
- **Eliminated Per-Turn Idle-Unpin Thrashing (`metal/qwen4_engine.m`, `server.blood`):** Raised default `MALM_IDLE_UNPIN_SEC` from `3 s` to `60 s`. Under concurrent laptop memory pressure, unpinning after just `3 s` caused macOS to evict `mmap` weight pages between normal chat turns, triggering `0.4–4.5 s` residency wake stalls and `1.7×–4.3×` slower first-step decode (`20–28 tok/s` vs `88–182 tok/s` resident). Also included cold wake latency in reported `ttft_ms` (keeping `prefill_tok_s` / `cold_prefill_tok_s` pure prefill) so telemetry matches client-perceived latency.

## [0.5.5] - 2026-12-29

### Fixed
- **Zero-Cache `malm fetch` Default & Disk Preflight (`metal/dflash2_convert.m`, `README.md`):** Switched `malm fetch` to default to macOS's built-in `curl` (atomic `.part` resume, half the CPU, zero duplicate disk cache) instead of `hf`/`huggingface-cli`, eliminating the hidden `~12 GiB` `~/.cache/huggingface/xet` chunk-cache spike that could exhaust tight SSDs. Kept `hf`/`huggingface-cli` opt-in via `MALM_FETCH_BACKEND=hf` with `HF_HUB_DISABLE_XET=1` and `HF_XET_CHUNK_CACHE_SIZE_BYTES=0` injected automatically, and added a `statvfs` free-space warning before downloading.

## [0.5.4] - 2026-12-29

### Added
- **Native `malm fetch` & C `DFlash2` GGUF Converter (`metal/dflash2_convert.m`, `main.blood`, `gguf_loader.blood`):** Added zero-dependency native `malm convert-dflash2 <in_dir> [out.gguf]` (`libdispatch` + ARM64 `__fp16`/`rintf`, converts `754 MB` safetensors → `201.72 MiB` `dflash2-q4_k.gguf` in `~1.9 s` with cosine verification and exact greedy inference parity) and `malm fetch` (downloads 2-shard `Qwen4-35B-A3B`, `mmproj-F16.gguf`, and `DFlash2` into `~/Library/Application Support/Malm/models/` via `hf` → `huggingface-cli` → built-in macOS `curl -fL -C -`, converts `DFlash2` natively, and cleans up temporary `model.safetensors`). Added CLI flag parsing unit tests (`27` Blood tests total).

### Changed
- **3-Line Homebrew Quickstart & Recipes (`README.md`, `packaging/malm.rb`, `justfile`):** Simplified Quickstart and Homebrew `caveats` to `brew install --cask helgesverre/tap/malm` → `malm fetch` → `open -a Malm` (preserving the manual `hf download` + `malm convert-dflash2` steps as a collapsible reference), and switched `just fetch-model` to invoke `./target/malm fetch` natively (dropping the `uv` / Python prerequisite).

## [0.5.3] - 2026-12-29

### Added
- **Portable Model Auto-Discovery & CLI UX (`main.blood`):** Replaced hardcoded developer paths with portable search across `./models`, `~/Library/Application Support/Malm/models`, and `~/.cache/malm/models`, with full `--model-dir` / `MALM_MODEL_DIR` support across flat, `UD-IQ4_XS/`, and `Qwen4-35B-A3B/UD-IQ4_XS/` layouts (including auto-discovery of `mmproj-F16.gguf` and `dflash2-q4_k.gguf`), clear missing-model diagnostics before stub fallback, `--help` / `--version` CLI flags, and unit tests (`26` Blood tests total).
- **Data-Driven SVG Visuals (`tools/generate_visuals.py`, `just visuals`):** Added zero-dependency SVG generation from `docs/benchmarks/benchmarks.json` for `assets/banner.svg` (Swiss Monolith header), `assets/benchmarks.svg`, `assets/memory-residency.svg`, and `assets/pipeline.svg`.

### Changed
- **Consumer Quickstart & Homebrew Packaging (`README.md`, `packaging/malm.rb`, `justfile`):** Added an end-to-end Homebrew + `hf` Quickstart before Benchmarks, separated developer/contributor `just` recipes and source-build instructions into a dedicated `Development` section, linked all benchmark table rows to their primary sources, updated `just fetch-model` to support `hf` / `huggingface-cli` / `uvx` and drop the unused 1.5 GB standalone MTP file, and updated Homebrew `caveats`.

### Fixed
- **Symlink-Safe Metal Shader Lookup (`metal/qwen4_engine.m`):** Switched `load_kernels_library_ex` to `_NSGetExecutablePath` + symlink resolution so `/opt/homebrew/bin/malm` reliably finds `Malm.app/Contents/Resources/malm.metallib` regardless of `argv[0]`, and removed remaining hardcoded `/Users/helge` fallback paths across `metal/qwen4_engine.m`, `app/Sources/MalmApp/MalmClient.swift`, and `tools/convert_dflash2.py`.

## [0.5.2] - 2026-12-29

### Changed
- **Blood `0.0.26` Toolchain Migration:** Upgraded Blood toolchain, `gguf` lockfile pin, GitHub CI/Release workflows, and README badge from `0.0.25` to `0.0.26` (`1.13×–1.16×` faster tokenizer GGUF load and encode on identical source, SHA-256 bit-exact).
- **In-Place `Bytes.with_vec` Buffer Reservation (`server.blood`):** Replaced the `0.0.25` alloc-copy-swap growth workaround in `read_http_request_into` and pre-reserved response buffers in `write_http_json_response_ka` using Blood `0.0.26`'s `std.bytes.Bytes.with_vec` + `Vec.reserve` (`-3.8%` on 155 KB JSON POSTs at `0.354 ms`, `-2.7%` on 5 MB base64 image POSTs at `1.766 ms`).

## [0.5.1] - 2026-12-29

### Added
- **HTTP/1.1 Keep-Alive & Chunked Request Support:** Expanded HTTP worker pool to 32 workers with persistent `Keep-Alive` (`timeout=5, max=1000`, capped at 16 concurrent idle sockets to prevent worker starvation) and RFC-compliant `Transfer-Encoding: chunked` request decoding.
- **Parallel HTTP-Worker Tokenization & `PromptTokenCache`:** Moved prompt tokenization, `<tool_call>` jump-hint compilation, and `max_ctx` validation onto parallel HTTP workers ahead of the serialized GPU lane, backed by a lock-free immutable `PromptScaffold` and a single-lock batched 256-entry content-hashed message & tool token cache.
- **Unit & Live Server Regression Tests:** Added coverage for `u64`-packed BPE rank ordering, pure-ASCII byte pre-tokenizer parity, `stats_json_fast` cache invalidation/splicing, `Transfer-Encoding: chunked`, single-socket `Keep-Alive`, and `PromptTokenCache` anti-injection parity (`25` Blood tests total).

### Changed
- **Packed `u64` In-Place BPE & Byte-Direct Pre-Tokenizer (`tokenizer.blood`):** Replaced 247,587 heap-allocated merge strings (`Map<str, u32>`) with `Map<u64, u64>` packed ID merges + 256-entry `byte_to_id`, running BPE merges strictly in-place on `Vec<u32>` (`3.98×` faster merge-heavy BPE at `15.5M tok/s`; `-14.5 MiB` idle RSS; SHA-256 bit-exact across all corpora). Added byte-direct pure-ASCII pre-tokenization (`next_pretoken_end_ascii`) and fast `"Ġ"`/ASCII decode + zero-alloc ASCII `StreamUtf8Decoder` paths.
- **Parallel Tokenizer/Metal Startup & Adaptive GGUF Headers (`main.blood`, `gguf_loader.blood`, `weights.blood`, `metal.blood`):** Replaced the byte-by-byte `zero_bytes` loop with `Vec.filled`, added `64 KiB` adaptive GGUF header prefix reads, read `shard1`'s header once, and forked tokenizer construction in parallel with Metal slab/PSO/DFlash2/Vision initialization (`~370 ms → 100–120 ms` warm boot).
- **Zero-Copy HTTP Framing, Stats Caching & Coalesced SSE (`server.blood`):** Replaced 3× header splits with a single zero-allocation `[u8]` parser (`parse_http_head_bytes`), switched JSON parsing to single-pass `std.json.Cursor.next_field()` directly on `[u8]` slices with reusable per-connection buffers (`512 KiB` recv chunks, `2.81×` faster 5 MB base64 image POSTs, `2.1×–2.2×` faster 155 KB JSON), deduped `configure_client` syscalls, added idle/spliced `/v1/stats` caching (`0.051–0.059 ms` p50 across 0–96 requests; `0.324 ms` p95 during active 268 tok/s generation — `45×` tighter tail latency), and coalesced pre-formatted SSE deltas to 1 `send()` per speculative step (`47 → 30` TCP reads for 180 tokens) with `25 ms`-throttled live telemetry updates.

### Fixed
- Fixed `Transfer-Encoding: chunked` POST requests previously failing with `HTTP/1.1 400 Bad Request`.

## [0.5.0] - 2026-12-29

### Added
- **Expert-Deduplicated `B=4..8` MoE Decode (`metal/gemm_decode.metal`):** Added 5 register-direct `sgmatrix` expert-deduplicated MoE kernels (`165 == 165` live Metal kernels), delivering `1.25×–1.50×` faster `B=8` MoE decode with `0 MiB` extra RAM.
- **Adaptive Wavefront Branching `blk.40` MTP Tree (`metal/mtp_tree.h`):** Enabled branching MTP trees by default (`MALM_MTP_TREE=1`, `B≤8`, lossless greedy & without-replacement stochastic rejection), pushing 18K decode to `133.3–137.8 tok/s` and 36K decode `+5.5%`.
- **Zero-Copy `mode=2` Async Post-Verify & Resident-Only DVFS Warm-Up:** Eliminated `b_ple_hist_ckpt` and `b_gdn_cstate_ckpt` (`-3.10 MiB` wired Metal RAM), kept post-verify GPU idle gaps `<0.03 ms` to avoid M2 Max DVFS droop, and overlapped Apple8 clock ramp behind HTTP setup only when resident.

### Changed
- **Apple8 Splash Prefill & Decode Micro-Optimizations:** Bit-exact FP32-acc coalesced `float4` epilogue Splash prefill (`+7.18%` dense Splash), FP16 magic-bias decode unpack (`1.06×–1.39×`), zero runtime `pow()`, and `threadGroupSizeIsMultipleOfThreadExecutionWidth = YES` — lifting Gorilla-6 mean decode to **`203.5–204.3 tok/s`** (`326.1 tok/s` peak) at `20,342 MiB` active Metal RAM with `0` WindowServer OOMs.
- Renamed the compiled release CLI binary from `target/malm-release` to `target/malm` and refreshed `assets/benchmarks.png` and docs.

## [0.4.0] - 2026-12-29

### Added
- **Desktop Responsiveness & Dynamic Residency on 32 GB Macs:** Zero-GPU unpinned startup (`resident: false`, `0 MiB` wired GPU RAM), serialized `3 s` idle residency release (`MALM_IDLE_UNPIN_SEC=3`, freeing `~20.6 GiB` back to macOS with `232–280 ms` warm wake), `113 MiB` `MTLHeapTypePlacement` scratch aliasing (`-363 MiB`), `4K↔64K` granular lazy KV growth/shrink, proportional DFlash2 (`>8K`) / CertLM (`>24K`) shedding, per-4-layer yielding prefill CBs (`MALM_PREFILL_CB_LAYERS=4`), stock macOS GPU priority default (`MALM_GPU_PRIORITY`), and `QOS_CLASS_USER_INITIATED` Engram workers (`0` WindowServer OOMs).
- **Concurrent Multi-Client HTTP Server:** 12 HTTP workers feeding 1 serialized Metal GPU worker with FIFO queueing, `<1 ms` non-blocking `/health` & `/v1/stats`, instant socket-poll disconnect cancellation (`finish_reason: "cancelled"`), and `POST /v1/cache/clear` (`?disk=true` option).
- **Single-Source-of-Truth Versioning:** Added root `VERSION` file + `just bump X.Y.Z` + unit test and CI guards syncing `VERSION`, `package.blood`, `server.blood`, and `Info.plist`.
- **Native `Malm.app` Polish:** Free sticky-bottom Chat scroll, jitter-free streaming markdown/syntax highlighting, `8,192`-token reply cap, keyboard shortcuts (`⌘1`, `⌘2`, `⌘N`, `⌘.`, `⇧⌘C`), icon-only menubar mark with animated busy dots, and Monitor telemetry for residency, Engram hit rate, Prefix RAM/NVMe bars + Clear popover, queue depth, and `×/step` gain.

### Changed
- **Engine Consolidation:** Removed `-12,929` LOC of dead flags and legacy paths, reorganized shaders into 9 domain `.metal` modules (`160` live kernels), auto-enabled `DFlash2` by default, and consolidated model/vision/DFlash2 downloads into `just fetch-model`.

## [0.3.0] - 2026-12-29

### Added
- **Sprint T Decode & Prefill Kernels:** Register-direct Strided K-Split `B=2..8` dense decode (`188–195` mean / `326.1` peak tok/s), 4-bucket Dynamic Tile-Worklist MoE prefill (`1,260–1,275 tok/s` cold prefill), chunkwise WY-32 BF16 GDN prefill (`2.18×`), fused `Q6_K` HC collapse, `DFlash2` Split-K MMA attention (`5.96×`), and automatic hybrid `DFlash2 ↔ blk.40` MTP handoff past `pos > 2048`.
- **64K Default Context:** Raised default server context window to `65,536` tokens (`--ctx 65536`) to match `pi` and OpenCode without premature compaction.

### Fixed
- Emitted `finish_reason: "length"` accurately on `max_tokens` cutoffs and fixed single-token `decode_tok_s` spike calculations.

## [0.2.0] - 2026-12-28

### Added
- **Sprint S Long-Context Engine:** 128K GPU-resident adaptive-radix Top-512 QSA selector (`qsa_indexer_topk512_v2`, eliminating the 32K GPU→CPU cliff), exact GQA-8 MMA sparse prefill (`B=1024`, `2.58×–2.74×`), 2-way D-split MMA Shared-KV multi-row verify (`4×–8×` fewer KV DRAM reads), unconditional `Q8_0_v2` FP16-ALU KV and BF16 GDN state, and crash-safe NVMe persistent `.mpfx` v2 prefix cache (`F_NOCACHE`, XXH64, `473–742 ms` post-restart 18K TTFT).

## [0.1.0] - 2026-12-28

### Added
- **Initial Release:** Bare-metal Blood + Metal 3.1 inference engine for `Qwen/Qwen4-35B-A3B` (`UD-IQ4_XS`) on Apple M2 Max (32 GB):
  - 40-layer 3:1 Gated DeltaNet + Qwen Sparse Attention backbone, 256-expert MoE, 4-stream Hyper-Connections, and Certified Two-Stage Exact 248K LM Head.
  - Async NVMe Engram PLE pager with NEON `vqtbl1q_s8` dequantization (`F_NOCACHE`, 64 KiB coalescing).
  - Embedded `blk.40` MTP + native Metal 3.1 `DFlash2` branching-tree speculative decoding, `SAM-Decoding` suffix automaton, and 14-state `<tool_call>` XML jump-forward drafter.
  - Native Metal 3.1 Qwen3-VL Vision encoder (`mmproj-F16.gguf`) + 3D Interleaved M-RoPE (`0 MiB` idle GPU RAM).
  - 6-slot LRU CPU prefix cache with `is_sys_anchor`, OpenAI-compatible HTTP/SSE server (`pi` / OpenCode / Vision / XML tool calls / `<think>` reasoning / `StreamUtf8Decoder`), native SwiftUI `Malm.app` with image attachments, MIT license, GitHub CI & signed/notarized Release workflows, and Homebrew cask (`brew install --cask helgesverre/tap/malm`).

[0.5.6]: https://github.com/HelgeSverre/malm/compare/v0.5.5...v0.5.6
[0.5.5]: https://github.com/HelgeSverre/malm/compare/v0.5.4...v0.5.5
[0.5.4]: https://github.com/HelgeSverre/malm/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/HelgeSverre/malm/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/HelgeSverre/malm/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/HelgeSverre/malm/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/HelgeSverre/malm/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/HelgeSverre/malm/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/HelgeSverre/malm/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/HelgeSverre/malm/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/HelgeSverre/malm/releases/tag/v0.1.0
