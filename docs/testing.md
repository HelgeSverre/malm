# Testing

Run these checks from the repository root:

```sh
just check
just test
just test-cpu
just app-test
just test-mutations
just test-qsa
```

`test-qsa` requires a working Metal GPU and compiles the shaders. `test-cpu`
builds the native white-box binary and runs its CPU groups without initializing
a GPU or requiring the Metal shader compiler. Run GPU tests and release builds
sequentially on the development machine.

## What each layer verifies

| Layer | Behavior covered | Limits |
| --- | --- | --- |
| Blood unit and property tests | Parsing, tokenization, cached prompt parity, HTTP framing, stop handling, UTF-8 recovery, telemetry, queue bounds | Synthetic vocabularies exercise algorithms; they do not establish parity with every production vocabulary |
| Production HTTP pipeline tests | Real socket input through the production HTTP worker into the GPU job queue; mandatory tool choices, exact prompt IDs, defaults/options, context rejection, overload counters | The consumer captures the queued job and returns a fixed response; no inference or live scheduler runs |
| Stub HTTP integration tests | Scheduling, interleaved streams, control queues, cancellation, errors and protocol envelopes | The stub has a separate HTTP handler and scheduler, so these tests alone cannot establish production parity |
| Native CPU white-box groups | Prefix admission, sticky GPU-error state, tool jumps, disk snapshots, vision hashing, Engram, model fingerprints and paged-KV ownership | No shader execution |
| Native Metal white-box tests | Actual encoders and kernels against synthetic CPU/reference results, allocation failures, cache restore, vision, batching and residency | Requires hardware; synthetic dimensions and fixtures do not cover every real-model combination |
| Swift tests | SSE parsing, stream models, persistence ordering, lifecycle/configuration and helpers | No complete app-to-live-engine conversation or automated UI coverage |

## Regression sensitivity

`just test-mutations` copies the current Blood sources, native link inputs and
lockfile into an isolated package under ignored `probes/`. It first requires the
unchanged selected tests to pass. It then changes one production behavior at a
time and requires a test assertion to fail. The working source tree is never
mutated. Diffs, logs and `results.json` remain in the printed artifact directory.

The current checks deliberately break:

- The production OpenAI mandatory-tool guard, leaving the stub guard intact.
- The tool-cache admission budget.
- BPE merging across a tool schema's trailing newline.
- The cumulative chunked-body size limit.
- Stop-sequence holdback across output fragments.
- UTF-8 maximal-subpart recovery.

Run one check with `just test-mutations --case production-tool-choice`.
Compiler refusals, empty test selections, timeouts and crashes are errors; they
do not count as detected regressions. Source anchors are checked exactly and
must be updated when the relevant implementation changes. These six checks
measure sensitivity to six selected faults, not an overall mutation score.

## Audit, 2026-12-31

The starting suite had 62 Blood tests and 33 Swift tests, plus native CPU/GPU
white-box coverage. The main weakness was which behaviors the tests reached.
Several large Blood tests combine unrelated regressions, making the top-level
test count an unreliable measure of coverage.

A concrete negative control removed only the production OpenAI mandatory-tool
guard. The existing HTTP regression still passed because it exercised the stub
handler. The new production HTTP regression fails on that same mutation.

Ten additional named Blood tests address this seam and input combinations:

- Four production HTTP pipeline tests cover admission/rejection through real
  sockets, with assertions on the queued request and exact token IDs.
- Chunked framing tests examine every byte split in selected valid, malformed
  and oversized fixtures, including UTF-8 payloads, trailers and pipelined bytes.
- Stop handling checks selected multilingual inputs at every character split.
- Prompt-cache parity compares 128 cold/warm combinations across four reasoning
  modes, both tool states, message roles and lengths around 64 and 256 bytes.
- UTF-8 decoding checks 64 byte-split cases covering valid boundaries, invalid
  scalars, truncation and maximal-subpart replacement.
- ASCII pretokenization compares 352 deterministic generated inputs against the
  separate Unicode implementation, including control bytes and length boundaries.

All six selected injected faults were detected by assertions after a passing
unchanged baseline. CI runs this check in addition to the ordinary suite.

GPU reporting is now separate from CPU results. The native binary supports:

| Invocation | Behavior without a GPU |
| --- | --- |
| `--cpu-only` | Runs eight CPU groups and succeeds without probing Metal |
| `--gpu-only` | Prints an explicit skip and returns 77 |
| `--require-gpu` | Fails if GPU tests cannot run |

CI translates exit 77 into a warning and a job-summary entry stating that GPU
correctness was not verified. A passing CPU run does not imply shader coverage.

## Remaining gaps

The highest-value next layer is a hardware-gated live-engine smoke test with a
small, authorized model fixture: exercise actual generation, cancellation,
batch promotion, cache reuse and engine errors over both APIs. The current
production HTTP fixture intentionally stops at queue admission.

Further work should compare complete assembled streaming responses with
buffered responses through the actual scheduler, extend failure injection to
more Metal allocation/command-buffer sites, and incrementally split the large
historical regression tests by behavior. Keep fixed independent expectations
alongside differential tests so two implementations sharing a bug cannot both
serve as their own oracle.

No line-coverage percentage or complete live-model correctness claim is inferred
from test totals or the selected mutation checks.
