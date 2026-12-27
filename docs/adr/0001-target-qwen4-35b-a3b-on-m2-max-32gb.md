---
status: accepted
---

# Target Qwen4-35B-A3B on M2 Max 32 GB

We target `Qwen/Qwen4-35B-A3B` (Apache 2.0) as Malm's primary model rather than a dense model like `Qwen3.8-27B` or an earlier MoE like `Qwen3.6-35B-A3B`.

On a 32 GB M2 Max (400 GB/s unified memory), a 27B dense model at 4-bit is hard-capped around 20–24 tok/s by memory bandwidth, whereas Qwen4-35B-A3B activates only ~3–3.8B parameters per token (~150–180 tok/s bandwidth roofline), keeps KV cache tiny via its 3:1 Gated DeltaNet + Qwen Sparse Attention layout, and ships a native 2B MTP head for speculative decoding. Its 20.5B per-layer n-gram ("Engram") table is a pure sparse lookup that we can quantize, 16 KB-align, and stream asynchronously from the M2 Max's NVMe SSD during Layers 0–1 with a small Zipfian hot cache in RAM—fitting the entire 56.8B-parameter model comfortably inside a ~22–24 GB RAM budget.
