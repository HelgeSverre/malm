# QSA and speculative decoding on the M2 Max

Measured December 28, 2026 on a Mac14,6 with a 38-core M2 Max GPU, 32 GB unified memory and macOS 15.6. AC power, `iogpu.wired_limit_mb=0`. The app's engine was stopped for the tests. Only one benchmark ran at a time. Other desktop activity continued.

| Release | Git | SHA-256 of malm-release | SHA-256 of malm.metallib |
| --- | --- | --- | --- |
| Baseline | `0492a78` | `c64cb4f933eccd3a8fb1ed046556e87e63632a03020458af6f2cc503684336ab` | `a014523d903c0e0b33835e761435a65fffb51ff02e1e2feb0d1058d81ce3bf72` |
| QSA | `c093cb6` | `f9b34511f3da325d93d88128d299b2663464deab6919de71a685cef4ca4f21cd` | `d132c7c93ebd82a19b5cd9f79891b9c1d5437daac2033b843ca37bdf406c7bb2` |
| QSA + MTP | `a119470` | `180be3a86440ffbfea57ecef74c7ebc22583a85ebab19fdd3d04ca2da6a08334` | `d132c7c93ebd82a19b5cd9f79891b9c1d5437daac2033b843ca37bdf406c7bb2` |

All builds used Blood 0.0.25, `BLOOD_CPU=native --opt 3 --lto thin`, Xcode 26.3 and `-std=metal3.1 -O3`. The model was Qwen4-35B-A3B UD-IQ4_XS with IQ4_NL Engram, a 128 MiB cache and up to six MTP drafts.

## Summary

Median prefill time fell by 3.5%, 1.0% and 2.9% on the three repeated workloads. Median decode throughput fell by 2.2% on the shortest prompt and increased by 2.5% and 2.2% on the longer ones. The ranges overlap. Isolated attention showed larger, more consistent gains, and the server allocated 9 MiB less Metal memory.

## Full-model prefill and decode

One warmup pair per prompt, then five timed pairs, alternating which build ran first. Each release loaded its own shader library in a fresh process. The CLI used greedy generation, a context size of 8,192 and a 256-token cap. The 2,083-token prompt ended at EOS after 41 tokens in both builds. Its last 35 rows exercise the first sparse batch. The 4,096-token prompt repeats a sentence and has 100% draft acceptance, so its decode rate is specific to that workload.

Times exclude model loading and tokenization. CLI prefill ends at the first predicted token. Rates use token counts and the CLI's millisecond durations. Each cell gives the median and [minimum, maximum]. With five samples, nearest-rank p95 is the maximum.

| Prompt | Build | Prefill ms | Prefill tok/s | Decode ms | Decode tok/s | GPU prefill ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | Baseline | 923 [872, 957] | 554.71 [535, 587.16] | 1620 [1575, 1733] | 158.03 [147.72, 162.54] | 845.69 [835.62, 853.48] |
| 512 | QSA + MTP | 891 [875, 926] | 574.63 [552.92, 585.14] | 1657 [1573, 1675] | 154.5 [152.84, 162.75] | 842.57 [840.49, 847.72] |
| 2083 | Baseline | 3697 [3632, 3761] | 563.43 [553.84, 573.51] | 486 [478, 520] | 84.36 [78.85, 85.77] | 3603.98 [3564.31, 3625.81] |
| 2083 | QSA + MTP | 3659 [3570, 3666] | 569.28 [568.19, 583.47] | 474 [468, 505] | 86.5 [81.19, 87.61] | 3520.88 [3510.96, 3568.77] |
| 4096 | Baseline | 7698 [7453, 7973] | 532.09 [513.73, 549.58] | 1600 [1559, 1684] | 160 [152.02, 164.21] | 7509.43 [7314.65, 7856.23] |
| 4096 | QSA + MTP | 7477 [7316, 7751] | 547.81 [528.45, 559.87] | 1565 [1531, 1641] | 163.58 [156, 167.21] | 7339.41 [7125.74, 7613.32] |

All timed pairs produced identical answer text. The Norway, arithmetic and code prompts in `tests/golden/qwen4-golden.json` also gave identical completions against the previous Malm release with a 64-token cap. This comparison uses the fixture prompts and the Malm baseline. It does not validate parity against llama.cpp.

With prompt lookup disabled, the QSA and QSA + MTP builds matched on text, draft counts, acceptance and the logged first-draft margins at draft limits of 1 and 6. A four-request HTTP test alternated two system prompts. Both releases restored the expected 565-token prefix on the last two requests and generated the same text on all four.

### First pass with QSA changes alone

This series used a separate run of the baseline. Compare builds within each paired series because system load varied across runs.

| Prompt | Build | Prefill ms | Prefill tok/s | Decode ms | Decode tok/s | GPU prefill ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | Baseline | 881 [862, 934] | 581.16 [548.18, 593.97] | 1581 [1528, 1691] | 161.92 [151.39, 167.54] | 836.42 [825.78, 837.47] |
| 512 | QSA | 958 [870, 1002] | 534.45 [510.98, 588.51] | 1578 [1548, 1602] | 162.23 [159.8, 165.38] | 832.48 [822.93, 835.1] |
| 2083 | Baseline | 3717 [3645, 4462] | 560.4 [466.83, 571.47] | 507 [483, 679] | 80.87 [60.38, 84.89] | 3563.83 [3544.03, 3573.47] |
| 2083 | QSA | 3614 [3589, 3697] | 576.37 [563.43, 580.38] | 498 [465, 571] | 82.33 [71.8, 88.17] | 3483.92 [3475.09, 3493.68] |
| 4096 | Baseline | 7440 [7041, 7890] | 550.54 [519.14, 581.74] | 1597 [1478, 1633] | 160.3 [156.77, 173.21] | 7209.15 [6936.17, 7764.3] |
| 4096 | QSA | 7098 [6876, 7608] | 577.06 [538.38, 595.7] | 1504 [1445, 1606] | 170.21 [159.4, 177.16] | 6981.12 [6759.18, 7472] |
| 512 repeat | Baseline | 983 [954, 1059] | 520.86 [483.48, 536.69] | 1804 [1741, 1829] | 141.91 [139.97, 147.04] | 898.12 [872.89, 918.67] |
| 512 repeat | QSA | 943 [925, 955] | 542.95 [536.13, 553.51] | 1772 [1720, 1790] | 144.47 [143.02, 148.84] | 905.27 [879.08, 913.11] |

The median GPU time of the 35-row final prefill batch fell from 141.51 to 132.89 ms. The first 512-token series had higher wall time even with a lower GPU median. Time spent waiting before the first GPU batch varied widely. The repeat reversed the result. These runs do not establish a consistent 512-token gain.

An earlier build capped Split-K at 40 rows. Its first 4,096-token comparison regressed from 8,662 to 9,097 ms with wide ranges (7,127–10,089 and 7,147–9,955 ms). Repeating with the same two binaries gave 6,951 and 6,796 ms. Those exploratory timings are separate from the measured releases.

## Isolated attention

The GPU test uses synthetic K/V data, seeded queries and gates and either causal positions or 2,048–2,051 scattered positions. It excludes scoring, selection and projection. Each shape gets one warmup and seven interleaved pairs. GPU command buffer time includes reduction and barriers. Rows up to 64 measure ten attention calls. Larger batches measure two calls and scale by five. These are ten-layer equivalents in ms, with the same median and range convention.

| Context | Rows | Baseline ms | Optimized ms | Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 35 | 2.603 [2.590, 2.702] | 1.215 [1.203, 1.228] | 53.3% |
| 2048 | 35 | 10.759 [10.456, 10.936] | 4.758 [4.699, 4.903] | 55.8% |
| 8192 | 1 | 0.530 [0.527, 0.701] | 0.353 [0.353, 0.414] | 33.3% |
| 8192 | 3 | 1.211 [1.182, 1.329] | 0.701 [0.691, 0.827] | 42.1% |
| 8192 | 7 | 1.794 [1.784, 2.011] | 1.187 [1.114, 1.325] | 33.8% |
| 8192 | 16 | 3.618 [3.539, 3.694] | 2.569 [2.497, 2.838] | 29.0% |
| 8192 | 35 | 11.447 [11.302, 11.614] | 5.361 [5.245, 5.530] | 53.2% |
| 8192 | 40 | 11.436 [11.338, 11.524] | 7.159 [7.099, 7.255] | 37.4% |
| 8192 | 56 | 14.601 [14.368, 14.771] | 9.680 [9.584, 9.778] | 33.7% |
| 8192 | 72 | 21.795 [21.002, 23.134] | 11.059 [10.630, 11.224] | 49.3% |
| 8192 | 128 | 29.547 [28.442, 29.920] | 19.949 [18.461, 20.173] | 32.5% |
| 8192 | 256 | 52.455 [52.026, 53.173] | 39.396 [36.499, 39.969] | 24.9% |

All 108 tested shapes ran faster in median GPU time. Maximum absolute error was about 1.1 × 10⁻⁷. For every shape that retained the same split count, the outputs matched bit for bit. The separate `just test-qsa` check compares against the per-head reference, checks exact top-512 positions including ties and verifies contiguous and wrapping indexer writes.

The indexer writes K directly into the ring when the batch fits contiguously. K pooling can then overlap Q rotation. Batches that cross the ring boundary still scatter the projected keys before pooling.

The unrolled shader masks the last partial tile and preserves softmax accumulation order. Splitting changes the order of floating-point reductions. A trial splitting 256-row chunks cut kernel time further but changed the 2,083-token completion from 41 to 256 tokens. Full chunks therefore retain their original reduction order. The selected policy splits batches of 1–56 and 71–128 rows for contexts of at least 256 tokens.

## Residual copies during MTP

The batched embedding kernel now reads the previous trunk rows directly. A barrier lets the projection reuse that storage. Only the last accepted row (32 KiB) is staged. The host swaps it into the pending state after successful KV catch-up. Subsequent draft steps consume the previous draft buffer directly.

A local CPU microbenchmark timed only these copies using shared Metal buffers. It alternated the old copy sequence with the new staging and swap helpers for nine timed pairs after one warmup. Each pair used 200 iterations for prefill or 4,000 for decode. The source data stayed warm. The table excludes GPU execution.

| Workload | Old µs | New µs |
| --- | ---: | ---: |
| 256 prefill rows | 165.745 [157.831, 182.610] | 0.531 [0.505, 0.681] |
| 6 drafts, 7 emitted rows | 9.890 [9.118, 10.729] | 0.544 [0.523, 0.569] |
| 1 draft, 1 emitted row | 1.308 [1.199, 1.543] | 0.569 [0.519, 0.835] |

## Memory and subsystem telemetry

- Split-K now reuses Q and K projection buffers after normalization, removing 1,056,768 bytes of dedicated storage. The MTP change removes another 8 MiB. With a 32,768-token context, the server reported Metal allocations of 20,712 MiB at baseline, 20,711 MiB with QSA and 20,703 MiB with both changes.
- Peak CLI RSS from `/usr/bin/time -l` reached 319.3 and 316.8 MiB in the QSA comparison. In the combined comparison the peaks were 317.1 and 300.6 MiB.
- Whole-run Engram hit rates were 63%, 85% and 94% for 512, 2,083 and 4,096 tokens in both releases. The CLI reported MTP acceptance of 97%, 62% and 100% before and 97%, 64% and 100% after.
- Neither the timing logs nor the stats endpoint report peak wired memory, effective bandwidth or per-token NVMe read bytes and latency. Process RSS excludes much of the Metal allocation. No separate heap profile was collected.

## Long-context checks

Each release ran a single HTTP smoke check at each length with a 32,768-token context. The server rejects prompts of 32,768 tokens or more. At 32,767 tokens, the one remaining output slot fits only the first token of the answer. Each process ran one warmup, then both prompts with prefix caching disabled. Each non-streaming user message repeated ` a` followed by a newline and `What is the capital of Norway? Answer in one word.` The request used temperature 0, seed 42, reasoning off and an output cap of 16 or 1 tokens respectively. A warmup with 32 repetitions measured the 36-token chat overhead. All three releases returned the same text on each prompt.

| Input tokens | Output tokens | Baseline TTFT | QSA TTFT | QSA + MTP TTFT | Engram hit rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 2 | 36.41 s | 35.15 s | 31.40 s | 99.55% |
| 32,767 | 1 | 69.07 s | 73.99 s | 66.56 s | 99.85% |

These measurements check the context boundary and output under load. With one sample per build at each length, they cannot establish a speedup or regression.

## Reproduction

Run from the project root with both model shards present and no other engine loaded. To reproduce the intermediate series, use the release directory from `c093cb6` as the candidate. The kernel comparison only needs the baseline metallib.

```sh
mkdir -p probes
base=$(mktemp -d "$PWD/probes/baseline.XXXXXX")
git archive 0492a78 | tar -x -C "$base"
(cd "$base" && just release-build)
just release-build
just test-qsa
just bench-qsa "$base/target/malm.metallib"
tools/bench-qsa.sh "$base/target" target
tools/bench-qsa.sh "$base/target" target 512
```

For the HTTP checks, run each release separately with `MALM_NO_PREFIX_CACHE=1 MALM_GPU_TIME=1 ./target/malm-release serve --port 17426 --ctx 32768` and use the requests described above. Read TTFT and memory from `/v1/stats`.

The CLI harness saves output and `MALM_GPU_TIME=1` logs in `probes/qsa.*` and checks generated text byte for byte. The kernel harness assumes the baseline uses the shader bindings and split policy from `0492a78`.
