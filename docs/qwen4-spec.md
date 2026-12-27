# `Qwen4-35B-A3B` (`qwen4exp`) Ground-Truth GGUF Spec

Extracted directly from `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` split shards 1 & 2).

## Model Dimensions & Hyperparameters

- **Architecture:** `qwen4exp` (`general.name = Qwen4-35B-A3B`, Apache 2.0)
- **Layers:** `41` (`blk.0` .. `blk.39` main decoder + `blk.40` embedded native MTP `nextn` layer)
- **Hidden dim (`embedding_length`):** `2048`
- **Hyper-Connections:** `count = 4` streams (`4 × 2048 = 8192`), `low_rank = 256`
- **Context length:** `1,048,576` (1M native)
- **Vocab:** `248,320` tokens (`gpt2` BPE, `pre = qwen4`, `247,587` merges, `eos = 248046`, `pad = 248044`)
- **RMSNorm epsilon:** `1e-6`

## Attention Layout (3:1 Hybrid)

- **Full Attention Interval:** every 4th layer (`blk.3, 7, 11, ..., 39` = 10 QSA layers; plus `blk.40` MTP)
  - `head_count = 16`, `head_count_kv = 2` (GQA 8:1), `key_length = 256`, `value_length = 256`
  - MRoPE: `rope.dimension_count = 64`, `rope.dimension_sections = [11, 11, 10, 0]`, `freq_base = 10,000,000`
  - **Lightning Sparse Indexer:** `head_count = 4`, `key_length = 128`, `top_k = 2048`
- **Gated DeltaNet Recurrent Layers:** 30 layers (`blk.0, 1, 2`, `blk.4, 5, 6`, ...)
  - `ssm.conv_kernel = 4`, `ssm.state_size = 128`, `ssm.group_count = 16`, `ssm.time_step_rank = 32`, `ssm.inner_size = 4096`

## Mixture-of-Experts (Every Layer)

- **Experts:** `256` routed (`expert_used_count = 8` active) + `1` shared expert
- **Expert FFN dim:** `512` (both routed and shared)

## Per-Layer N-Gram Embedding ("Engram" / `ple`)

- **Injected at:** `ple.layers = [1]` (**Layer 1** — async NVMe prefetch overlaps with **Layer 0**!)
- **N-gram structure:** `ngram_size = 3` (bigrams + trigrams), `heads_per_ngram = 8` → **16 lookup heads/token**
- **Table shape (Shard 2):** `per_layer_token_embd.weight` — `IQ4_NL`, `[128, 160003584]`, `10,986 MiB`, `data_offset = 192`
  - **Row size:** `128` elements in `IQ4_NL` = `4 blocks × 18 bytes` = **72 bytes/row**
  - **512 MiB Zipfian LRU capacity:** **~7.4 million rows** resident in RAM
- **Hash parameters:** `ple.layer_multipliers = [23703573157769, 20109073645365, 8052911324071]`, 16 prime `head_vocab_sizes` (~10M each) & `head_offsets`
- **Layer 1 projection tensors:** `ple_conv1d.weight` (`F16`, `[4, 8192]`), `ple_key.weight` (`BF16`, `[2048, 8192]`), `ple_value.weight` (`BF16`, `[2048, 2048]`), `ple_norm_{conv,key,query}.weight` (`F32`, `[8192]`)

## Quantization Kernel Surface Needed (Shard 1 + Shard 2)

Only **8 tensor formats** exist across all 912 tensors:

| GGML Type | Shard | Tensors | Bytes | Role |
| :--- | :---: | ---: | ---: | :--- |
| `IQ4_XS` | 1 | 80 | 10,880 MiB | MoE `ffn_gate_exps`, `ffn_up_exps` (hot decode priority #1) |
| `Q4_K` | 1 | 40 | 5,760 MiB | MoE `ffn_down_exps` (hot decode priority #1) |
| `Q5_K` | 1 | 48 | 1,390 MiB | `attn_qkv_gate`, `token_embd`, `blk.40` MTP |
| `Q8_0` | 1 | 302 | 839 MiB | Shared experts, QSA Q/K/V/O, `ssm_out`, `hc_*_down_inject` |
| `Q6_K` | 1 | 81 | 529 MiB | `output.weight` (LM head), `hc_*_up` |
| `F32` | 1 | 335 | 88 MiB | RMSNorms, router gates, `ssm_a`/`ssm_conv1d`/`ssm_dt.bias` |
| `BF16` | 1 | 24 | 67 MiB | `ple_key`, `ple_value`, `indexer.{q,k}_proj` |
| `F16` | 1 | 1 | <1 MiB | `blk.1.ple_conv1d.weight` |
| `IQ4_NL` | 2 | 1 | 10,986 MiB | `per_layer_token_embd.weight` (NVMe-paged + CPU/NEON dequant) |
