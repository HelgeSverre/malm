# `Qwen4-35B-A3B` (`qwen4exp`) Forward-Pass Architecture & Reference Specification

**Status:** Verified against primary source code (`ggml-org/llama.cpp` `master`, `huggingface/transformers` `main`, and `Qwen/Qwen4-35B-A3B` on Hugging Face).  
**Target GGUF:** `unsloth/Qwen4-35B-A3B-GGUF` (architecture `qwen4exp`, 40 trunk layers `blk.0..39` + 1 native MTP layer `blk.40`).

---

## 0. Primary Sources & Global Conventions

### Primary Source Index

| Source | Path / URL | Key Symbols Verified |
| :--- | :--- | :--- |
| **llama.cpp model & graph** | `https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp` | `llama_model_qwen4exp::load_arch_hparams`, `load_arch_tensors`, `graph::build_hc_mix`, `build_hc_combine`, `build_qsa_sel`, `build_qsa_mask`, `build_layer_attn`, `build_layer_attn_linear`, `build_layer_ffn`, `build_inp_ple`, `build_ple`, `llm_graph_input_qwen4exp_ple::set_input`, `graph_mtp` |
| **llama.cpp GDN base** | `https://github.com/ggml-org/llama.cpp/blob/master/src/models/delta-net-base.cpp`, `src/models/models.h` | `build_gdn_l2_norm`, `llm_build_delta_net_base::build_delta_net`, `build_recurrent_attn`, `build_recurrent_attn_replay` |
| **llama.cpp QSA k-pool cache** | `https://github.com/ggml-org/llama.cpp/blob/master/src/llama-memory-hybrid-idx.cpp` | `kpool_layout_update`, `kpool_build_state`, `set_input_kpool` |
| **llama.cpp MoE / RoPE / FFN** | `https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp`, `src/llama-model.cpp` | `build_rope_impl`, `get_rope_params`, `build_moe_ffn`, `build_ffn`, `build_norm`, `LLAMA_ROPE_TYPE_IMROPE` |
| **llama.cpp CPU reference kernels** | `https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ops.cpp` | `ggml_compute_forward_gated_delta_net_one_chunk`, `ggml_compute_forward_dsv4_hc_pre_t`, `ggml_compute_forward_dsv4_hc_post_t`, `ggml_compute_forward_lightning_indexer`, `ggml_compute_forward_ssm_conv_t`, `ggml_mrope_cache_init`, `rotate_pairs`, `ggml_compute_forward_top_k_mask` |
| **llama.cpp GGUF converter** | `https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen4exp.py`, `conversion/qwen.py`, `gguf-py/gguf/tensor_mapping.py` | `Qwen4ExpTextModel`, `_LinearAttentionVReorderBase`, `_Qwen35MRopeMixin`, `Qwen3NextModel.modify_tensors`, `arch_block_mappings_cfg[MODEL_ARCH.QWEN4EXP]` |
| **llama.cpp MTP speculation** | `https://github.com/ggml-org/llama.cpp/blob/master/common/speculative.cpp` | `common_speculative_impl_draft_mtp` (`process`, `draft`, `accept`) |
| **llama.cpp tokenizer & template** | `https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp`, `models/templates/Qwen4-35B-A3B.jinja` | `LLAMA_VOCAB_PRE_TYPE_QWEN35`, `tokenizer_pre == "qwen4"` (`ignore_merges = true`) |
| **HF Transformers reference** | `https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, `configuration_qwen4_moe.py` | `Qwen4MoeTextRMSNorm`, `Qwen4MoeTextRMSNormGated`, `Qwen4MoeTextGatedDeltaNet`, `torch_recurrent_gated_delta_rule`, `torch_chunk_gated_delta_rule`, `Qwen4MoeTextTopKRouter`, `Qwen4MoeTextSparseMoeBlock`, `Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`, `Qwen4MoeTextRotaryEmbedding`, `Qwen4MoeTextQSAIndexer`, `Qwen4MoeTextAttention`, `Qwen4MoeTextGatedResidual`, `Qwen4MoeTextDecoderLayer`, `Qwen4MoeTextModel` |
| **HF Model Repo** | `https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json`, `tokenizer_config.json`, `tokenization_qwen4.py`, `encoding_qwen4.py` | Hyperparameters, special token IDs, `Qwen4Tokenizer`, `Qwen4ChatEncoder` |

### Tensor Shape & GGUF-Folding Conventions

* **GGML shape notation** `[ne0, ne1, ne2, ne3]` lists the **contiguous (fastest-varying) dimension first** — the exact reverse of PyTorch `(ne3, ne2, ne1, ne0)`. For a linear weight `W` with GGML shape `[in_dim, out_dim]`, matrix-vector multiplication computes $y = W x \in \mathbb{R}^{\text{out\_dim}}$ for $x \in \mathbb{R}^{\text{in\_dim}}$ (each row $o \in [0, \text{out\_dim})$ has `in_dim` contiguous elements).
* **Critical GGUF Conversion Transforms Already Baked Into Weights on Disk** (verified in `conversion/qwen.py` & `conversion/qwen4exp.py`):
  1. **Zero-centered RMSNorm (`1 + w`) is ALREADY folded into GGUF:** In PyTorch (`Qwen4MoeTextRMSNorm`), every RMSNorm except `linear_attn.norm` initializes `weight = 0` and multiplies by `(1.0 + weight)`. `conversion/qwen.py` (`Qwen3NextModel.modify_tensors`) and `conversion/qwen4exp.py` (`Qwen4ExpTextModel.modify_tensors`) add `+1.0` to all of them when writing GGUF:
     * Folded (`w_gguf = w_hf + 1`): `hc_{attn,ffn,head}_norm`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`, `ple_norm_{key,query,conv}`, `nextn.{enorm,hnorm,hc_head_norm}`.
     * Native 1-centered (`w_gguf = w_hf`): `blk.*.ssm_norm.weight` (`linear_attn.norm.weight`).
     * **Runtime rule:** For GGUF inference, **NEVER add `+1`** to any RMSNorm weight. Every RMSNorm simply computes:
       $$\text{RMSNorm}(x; w, \epsilon) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=0}^{d-1} x_i^2 + \epsilon}} \odot w, \quad \epsilon = 10^{-6}$$
  2. **GDN decay `ssm_a` is ALREADY `-exp(A_log)` in GGUF:** `Qwen3NextModel.modify_tensors` converts `A_log` via `data_torch = -torch.exp(data_torch)`. All entries in `blk.*.ssm_a` are strictly negative. At runtime, multiply directly by `ssm_a` (do NOT take `-exp(...)`).
  3. **GDN V-heads are ALREADY reordered from grouped to tiled order in GGUF:** See §2.1 below.
  4. **Merged shared-input weights in GGUF:** `hc_{attn,ffn}_down_inject`, `attn_qkv_gate`, and `ssm_beta_alpha` concatenate two projections along `ne1` (the output-row dimension). `blk.40.nextn.eh_proj` concatenates `[fc_embedding | fc_hidden]` along `ne0` (the input-column dimension).
  5. **1-based vs 0-based `ple_layer_ids`:** HF `config.json` has `"ple_layer_ids": [2]` (1-indexed). GGUF writes `qwen4exp.ple.layers = [1]` (0-indexed → `blk.1`).

### High-Level Trunk Dataflow (`blk.0` .. `blk.39`)

```text
token_ids [T]
   │
   ├─► token_embd.weight lookup ──► e [2048, T]
   │                                  │
   │                                  ▼ repeat ×4 across stream axis
   │                          R [2048, 4, T]   (hc = 4 parallel residual streams)
   │
   └─► (async prefetch during Layer 0) PLE n-gram hash + gather ──► emb_ple [2048, T]
                                                                          │
For il = 0 .. 39:                                                         │
   ├─ if il == 1: R = R + PLE(R, emb_ple) ◄───────────────────────────────┘
   ├─ (cur, inj_attn) = HC_Mix(R, hc_attn_{norm, down_inject, up})     # [2048, T], [4, T]
   ├─ cur = GatedDeltaNet(cur)   if (il + 1) % 4 != 0   (30 layers)
   │      | QSA_Attention(cur)   if (il + 1) % 4 == 0   (10 layers: 3,7,11,15,19,23,27,31,35,39)
   ├─ R = HC_Combine(R, cur, inj_attn)                                 # [2048, 4, T]
   ├─ (cur, inj_ffn) = HC_Mix(R, hc_ffn_{norm, down_inject, up})       # [2048, T], [4, T]
   ├─ cur = MoE_Routed(cur) + SharedExpert_Gated(cur)                  # [2048, T]
   └─ R = HC_Combine(R, cur, inj_ffn)                                  # [2048, 4, T]

h_nextn = flatten(R) [8192, T]   ──► saved for blk.40 MTP (before final mixer!)
cur     = HC_Mix_Head(R, hc_head_{norm, down, up})   # NO separate output_norm! [2048, T]
logits  = output.weight @ cur                        # [248320, T]
```

**Precision Policy** (from `qwen4exp.cpp` comments & `qwen4exp_compute_type`):
* Residual streams `R`, HC mixers, QSA Q/K/V/O projections, and MoE matmuls may run in BF16 (or F32).
* **Must run in F32:** RMSNorm variance reductions, GDN gates (`beta`, `alpha`, `g`) + `ssm_conv1d` + recurrent state $S$ + delta-rule recurrence, QSA Lightning Indexer (raw K, mean pooling, norm, RoPE, ReLU scores, top-k), PLE (key/value/norms/gate/dilated conv1d), and MoE router logits/softmax/top-k.

---

## 1. 4-Stream Hyper-Connections (`hc_*`)

**Primary sources:** `qwen4exp.cpp` (`build_hc_mix`, `build_hc_combine`), `ops.cpp` (`ggml_compute_forward_dsv4_hc_pre_t`, `ggml_compute_forward_dsv4_hc_post_t`), `modeling_qwen4_moe.py` (`Qwen4MoeTextGatedResidual`).

Hyper-connections replace **every** pre-attention LayerNorm, pre-FFN LayerNorm, and final `output_norm`. Unlike DeepSeek-V4's mHC (which learns a doubly-stochastic $4 \times 4$ Sinkhorn residual mixing matrix), Qwen4 uses **gated input mixing + scalar per-stream injection with identity residual routing** (`comb = nullptr` in `ggml_dsv4_hc_post`).

### 1.1 Dimensions & Tensors

* $D = 2048$ (`embedding_length`), $C = 4$ (`hyper_connection.count`), $D_{\text{hc}} = C \cdot D = 8192$, $r = 256$ (`hyper_connection.low_rank`).
* **Initialization** from token embedding $e_t \in \mathbb{R}^{2048}$ (`token_embd.weight` row):
  $$R^{(0)}_{t, s} = e_t \quad \forall s \in \{0, 1, 2, 3\}$$
  Layout in memory: $R_t \in \mathbb{R}^{C \times D}$ (GGML `[2048, 4, T]`; stream $s$ occupies elements `[2048*s .. 2048*(s+1))` when flattened to $\mathbb{R}^{8192}$).

| GGUF Tensor Name | GGML Shape | Role |
| :--- | :--- | :--- |
| `blk.{il}.hc_{attn,ffn}_norm.weight` | `[8192]` → reshaped `[2048, 4]` | Grouped RMSNorm gamma (4 independent 2048-dim gammas, `+1` folded) |
| `blk.{il}.hc_{attn,ffn}_down_inject.weight` | `[8192, 260]` | Merged `[W_down (rows 0..256) \| W_inject (rows 256..260)]` |
| `blk.{il}.hc_{attn,ffn}_up.weight` | `[256, 8192]` | Low-rank gate up-projection $W_{\text{up}}$ |
| `hc_head_norm.weight` | `[8192]` → reshaped `[2048, 4]` | Final readout grouped RMSNorm gamma (`+1` folded) |
| `hc_head_down.weight` | `[8192, 256]` | Final readout down-projection (no inject rows) |
| `hc_head_up.weight` | `[256, 8192]` | Final readout up-projection |

*(Note: Unmerged GGUFs may carry separate `hc_{attn,ffn}_down.weight` `[8192, 256]` and `hc_{attn,ffn}_inject.weight` `[8192, 4]`; `qwen4exp.cpp` falls back to them if `*_down_inject` is absent.)*

### 1.2 Exact Equations: `build_hc_mix` (Pre-Sublayer & Final Head)

Given residual $R_t = [R_{t,0}, R_{t,1}, R_{t,2}, R_{t,3}] \in \mathbb{R}^{4 \times 2048}$:

1. **Grouped RMSNorm (independently per stream $s \in \{0, 1, 2, 3\}$):**
   $$\hat{x}_{t, s} = \frac{R_{t, s}}{\sqrt{\frac{1}{2048}\sum_{d=0}^{2047} R_{t, s}[d]^2 + 10^{-6}}} \odot w_{\text{norm}, s} \in \mathbb{R}^{2048}$$
   Flatten streams in order $s = 0, 1, 2, 3$ into $\hat{x}_t = [\hat{x}_{t,0}; \hat{x}_{t,1}; \hat{x}_{t,2}; \hat{x}_{t,3}] \in \mathbb{R}^{8192}$.
2. **Merged low-rank + inject projection (scaled by $1/C = 1/4$):**
   $$u_t = \frac{1}{4} W_{\text{down\_inject}} \hat{x}_t \in \mathbb{R}^{260}$$
   $$\text{lo}_t = \text{SiLU}(u_t[0:256]) \in \mathbb{R}^{256}, \qquad \iota_t = u_t[256:260] \in \mathbb{R}^{4}$$
   *(For the final head `hc_head_*` and MTP `nextn.hc_head_*`, only $W_{\text{head\_down}}$ exists: $\text{lo}_t = \text{SiLU}\!\left(\frac{1}{4} W_{\text{head\_down}} \hat{x}_t\right)$ and $\iota_t$ is omitted.)*
3. **Elementwise stream gating & mean collapse:**
   $$g_t = W_{\text{up}} \text{lo}_t \in \mathbb{R}^{8192} \xrightarrow{\text{unflatten}} g_{t, s} \in \mathbb{R}^{2048} \quad (s = 0..3)$$
   $$x_{\text{mixed}, t}[d] = \frac{1}{4} \sum_{s=0}^{3} \hat{x}_{t, s}[d] \cdot \sigma(g_{t, s}[d]), \qquad d \in [0, 2048)$$
   where $\sigma(z) = \frac{1}{1 + e^{-z}}$.

### 1.3 Exact Equations: `build_hc_combine` (Post-Sublayer Residual Update)

Given sublayer output $y_t \in \mathbb{R}^{2048}$, pre-sublayer residual $R_t \in \mathbb{R}^{4 \times 2048}$, and injection logits $\iota_t \in \mathbb{R}^{4}$:

$$\alpha_{t, s} = 2 \cdot \sigma(\iota_{t, s}) \in (0, 2)$$
$$R'_{t, s}[d] = R_{t, s}[d] + \alpha_{t, s} \cdot y_t[d], \qquad \forall s \in \{0, 1, 2, 3\}, \; d \in [0, 2048)$$

Notice that $\iota_{t, s} = 0 \implies \alpha_{t, s} = 1$, reducing to a plain residual addition into each stream.

### 1.4 Final Collapse & LM Head

After `blk.39` FFN `build_hc_combine`:
1. Save $h_{\text{nextn}, t} = \text{flatten}(R^{(40)}_t) \in \mathbb{R}^{8192}$ (before final mixer) if MTP is active.
2. Collapse 4 streams to 1 via `build_hc_mix(R^{(40)}, hc_head_norm, hc_head_down, hc_head_up, nullptr, nullptr)` → $z_t \in \mathbb{R}^{2048}$.
3. **No `output_norm` exists.** Compute logits directly:
   $$\text{logits}_t = W_{\text{output}} z_t \in \mathbb{R}^{248320}$$
   (`tie_word_embeddings = false`; `output.weight` is separate from `token_embd.weight`).

---

## 2. Gated DeltaNet Layers (`blk.{0,1,2, 4,5,6, ..., 36,37,38}`)

**Primary sources:** `qwen4exp.cpp` (`build_qkvz`, `build_norm_gated`, `build_layer_attn_linear`), `delta-net-base.cpp`, `models.h` (`build_gdn_l2_norm`), `ops.cpp` (`ggml_compute_forward_gated_delta_net_one_chunk`, `ggml_compute_forward_ssm_conv_t`), `conversion/qwen.py` (`_LinearAttentionVReorderBase`), `modeling_qwen4_moe.py` (`Qwen4MoeTextGatedDeltaNet`).

Active on all **30 layers** where `(il + 1) % 4 != 0`.

### 2.1 Dimensions, Tensors & Critical GGUF V-Head Tiled Reordering

* $D = 2048$, $H_k = 16$ (`ssm.group_count`), $H_v = 32$ (`ssm.time_step_rank`), $d_k = d_v = 128$ (`ssm.state_size`), $K_{\text{conv}} = 4$ (`ssm.conv_kernel`).
* $D_k = H_k d_k = 2048$, $D_v = H_v d_v = 4096$ (`ssm.inner_size`), $D_{\text{conv}} = 2 D_k + D_v = 8192$.

> **CRITICAL GGUF LAYOUT INVARIANT (`_LinearAttentionVReorderBase`):**  
> In Hugging Face checkpoints, V heads are stored **grouped** by K head: `[K0_v0, K0_v1, K1_v0, K1_v1, ..., K15_v0, K15_v1]` (so V-head $h$ pairs with K-head $\lfloor h/2 \rfloor$).  
> During GGUF conversion, `conversion/qwen.py` permutes `(16, 2, d) -> (2, 16, d)` (**tiled** order: `[K0_v0, K1_v0, ..., K15_v0, K0_v1, K1_v1, ..., K15_v1]`) across **every** V-side tensor:
> * V rows `[4096..8192)` of `attn_qkv_gate.weight`
> * Z rows `[8192..12288)` of `attn_qkv_gate.weight`
> * V channels `[4096..8192)` of `ssm_conv1d.weight`
> * Both `beta` rows `[0..32)` and `alpha` rows `[32..64)` of `ssm_beta_alpha.weight`
> * All 32 elements of `ssm_a` and `ssm_dt.bias`
> * All 4096 input columns of `ssm_out.weight`
>
> **Consequence for GGUF inference:** V-head $h \in [0, 32)$ MUST pair with Q/K-head $h' = h \bmod 16$ (verified in `ops.cpp`: `iq1 = iv1 % neq1; ik1 = iv1 % nek1;`), **NOT** $h / 2$!

| GGUF Tensor Name | GGML Shape | Layout / Notes |
| :--- | :--- | :--- |
| `blk.{il}.attn_qkv_gate.weight` | `[2048, 12288]` | Merged output rows: `Q[0:2048] \| K[2048:4096] \| V_tiled[4096:8192] \| Z_tiled[8192:12288]` |
| `blk.{il}.ssm_conv1d.weight` | `[4, 8192]` | F32; kernel index `k=0` is oldest ($t-3$), `k=3` is current ($t$); channels `4096..8192` tiled |
| `blk.{il}.ssm_beta_alpha.weight` | `[2048, 64]` | Merged output rows: `beta_tiled[0:32] \| alpha_tiled[32:64]` |
| `blk.{il}.ssm_a` | `[32]` | F32; tiled; **already `-exp(A_log) < 0`** |
| `blk.{il}.ssm_dt.bias` | `[32]` | F32; tiled |
| `blk.{il}.ssm_norm.weight` | `[128]` | F32; shared across all 32 V-heads; native 1-centered gamma |
| `blk.{il}.ssm_out.weight` | `[4096, 2048]` | Input columns tiled to match V heads |

### 2.2 Exact Forward Pass Equations

Given mixed input $x_t \in \mathbb{R}^{2048}$ from `hc_attn_mix`:

1. **Input Projections:**
   $$[\text{qkv}_t \;|\; z_t] = W_{\text{qkv\_gate}} x_t \in \mathbb{R}^{8192 + 4096}$$
   $$[b_{\text{raw}, t} \;|\; a_{\text{raw}, t}] = W_{\text{beta\_alpha}} x_t \in \mathbb{R}^{32 + 32} \quad (\text{computed in F32})$$

2. **Causal Depthwise Conv1D + SiLU** (per-layer conv state $C_{\text{state}} \in \mathbb{R}^{3 \times 8192}$, zero-initialized):
   For each channel $c \in [0, 8192)$:
   $$u_t[c] = \sum_{k=0}^{3} W_{\text{conv}}[k, c] \cdot \text{qkv}_{t-(3-k)}[c], \qquad \tilde{u}_t[c] = \text{SiLU}(u_t[c])$$
   Update conv state to hold $[\text{qkv}_{t-2}, \text{qkv}_{t-1}, \text{qkv}_t]$.  
   Split $\tilde{u}_t$ into:
   * $q^{\text{raw}}_t = \tilde{u}_t[0:2048] \to \mathbb{R}^{16 \times 128}$
   * $k^{\text{raw}}_t = \tilde{u}_t[2048:4096] \to \mathbb{R}^{16 \times 128}$
   * $v_t = \tilde{u}_t[4096:8192] \to \mathbb{R}^{32 \times 128}$

3. **Q & K L2 Normalization** (`build_gdn_l2_norm` in `models.h` & `l2norm` in `modeling_qwen4_moe.py`, $\epsilon = 10^{-6}$):
   For each head $h' \in [0, 16)$:
   $$\hat{q}_{t, h'} = \frac{q^{\text{raw}}_{t, h'}}{\sqrt{\sum_{i=0}^{127} (q^{\text{raw}}_{t, h'}[i])^2 + 10^{-6}}}, \qquad \hat{k}_{t, h'} = \frac{k^{\text{raw}}_{t, h'}}{\sqrt{\sum_{i=0}^{127} (k^{\text{raw}}_{t, h'}[i])^2 + 10^{-6}}}$$
   *(Note: `build_gdn_l2_norm` implements this via `rms_norm(x, eps/n) / sqrt(n)`, which is algebraically identical to $x / \sqrt{\|x\|_2^2 + \epsilon}$.)*

4. **Decay & Learning-Rate Gates (F32):**
   For each V-head $h \in [0, 32)$:
   $$\beta_{t, h} = \sigma(b_{\text{raw}, t}[h]) \in (0, 1)$$
   $$g_{t, h} = \text{ssm\_a}[h] \cdot \ln\!\left(1 + \exp(a_{\text{raw}, t}[h] + \text{ssm\_dt.bias}[h])\right) \le 0$$

5. **Gated Delta Rule Recurrence (F32):**
   Per-layer recurrent state $S \in \mathbb{R}^{32 \times 128 \times 128}$ (zero-initialized; $2\text{ MiB/layer} = 60\text{ MiB}$ total for 30 layers).  
   For each V-head $h \in [0, 32)$, let $h' = h \bmod 16$, $q = \hat{q}_{t, h'}$, $k = \hat{k}_{t, h'}$, $v = v_{t, h}$, $\gamma = \exp(g_{t, h})$, $\beta = \beta_{t, h}$:
   $$\begin{aligned}
   S_h &\leftarrow \gamma \, S_h && \text{(exponential state decay)} \\
   m_h &= S_h^\top k \in \mathbb{R}^{128} && \left(m_h[j] = \textstyle\sum_{i=0}^{127} S_h[i, j] k[i]\right) \\
   \delta_h &= \beta \, (v - m_h) \in \mathbb{R}^{128} && \text{(delta error scaled by } \beta \text{)} \\
   S_h &\leftarrow S_h + k \delta_h^\top && \left(S_h[i, j] \mathrel{+}= k[i] \delta_h[j]\right) \\
   o_{t, h} &= \frac{1}{\sqrt{128}} \, S_h^\top q \in \mathbb{R}^{128} && \left(\text{query scaling } 1/\sqrt{d_k}\right)
   \end{aligned}$$
   *(Implementation note: storing $S_h$ transposed as $M_h[j, i] = S_h[i, j]$ makes $m_h[j] = \text{dot}(M_h[j], k)$, $M_h[j] \mathrel{+}= \delta_h[j] k$, and $o[j] = \frac{1}{\sqrt{128}}\text{dot}(M_h[j], q)$ contiguous row-wise SIMD ops — identical to `ggml_compute_forward_gated_delta_net_one_chunk`.)*

   **Chunked Prefill Equivalence (`torch_chunk_gated_delta_rule`):** For long prompts ($T \gg 1$), chunking into blocks of $B = 64$ tokens using the WY/UT lower-triangular solve (`solve_triangular(I + tril_strict(K_beta K^T * P), [V_beta, K_beta * exp(cum_g)])`) is algebraically identical to the token-by-token recurrence above while turning the inner loop into BLAS GEMMs.

6. **Sigmoid-Gated RMSNorm & Output Projection — CRITICAL DIFF VS QWEN3.5:**
   In `config.json`, `"output_gate_type": "sigmoid"` (Qwen3.5 used `"silu"`!).  
   Reshape $z_t \in \mathbb{R}^{4096} \to z_{t, h} \in \mathbb{R}^{128}$ for $h \in [0, 32)$:
   $$y_{t, h} = \text{RMSNorm}(o_{t, h}; w_{\text{ssm\_norm}}, \epsilon = 10^{-6}) \odot \sigma(z_{t, h})$$
   $$\text{out}_t = W_{\text{ssm\_out}} \cdot \text{concat}_{h=0}^{31}(y_{t, h}) \in \mathbb{R}^{2048}$$

---

## 3. Qwen Sparse Attention (QSA) + Lightning Indexer (`blk.{3,7,11,...,39}` & `blk.40`)

**Primary sources:** `qwen4exp.cpp` (`build_qsa_sel`, `build_qsa_mask`, `build_attn_qsa`, `build_layer_attn`), `llama-memory-hybrid-idx.cpp` (`kpool_layout_update`, `set_input_kpool`), `ops.cpp` (`ggml_compute_forward_lightning_indexer`, `ggml_mrope_cache_init`, `rotate_pairs`), `modeling_qwen4_moe.py` (`Qwen4MoeTextRotaryEmbedding`, `Qwen4MoeTextQSAIndexer`, `Qwen4MoeTextIndexerSelector`, `Qwen4MoeTextAttention`).

Active on the **10 full-attention trunk layers** (`blk.3, 7, 11, 15, 19, 23, 27, 31, 35, 39`) and the **MTP layer** (`blk.40`).

### 3.1 Dimensions & Tensors

* **Attention:** $H_q = 16$, $H_{kv} = 2$ (GQA 8:1), $d_{\text{head}} = 256$, attention scale $1/\sqrt{256} = 1/16$.
* **RoPE:** Interleaved partial MRoPE (`LLAMA_ROPE_TYPE_IMROPE`), `partial_rotary_factor = 0.25` → $d_{\text{rot}} = 64$, `freq_base = 10,000,000`, `rope_sections = [11, 11, 10, 0]`.
* **Lightning Indexer:** $H_{\text{idx}} = 4$, $H_{\text{idx\_kv}} = 1$, $d_{\text{idx}} = 128$, `compress_ratio` $R = 4$, `top_k` (`indexer_budget`) $K_{\text{tok}} = 2048$ (→ $B_{\text{top}} = 2048 / 4 = 512$ compressed blocks).

| GGUF Tensor Name | GGML Shape | Notes |
| :--- | :--- | :--- |
| `blk.{il}.attn_q.weight` | `[2048, 8192]` | **Interleaved per head**: `[q_0(256), gate_0(256), ..., q_15(256), gate_15(256)]` |
| `blk.{il}.attn_k.weight` | `[2048, 512]` | `2 × 256` |
| `blk.{il}.attn_v.weight` | `[2048, 512]` | `2 × 256` |
| `blk.{il}.attn_q_norm.weight` | `[256]` | Per-head RMSNorm (`+1` folded) |
| `blk.{il}.attn_k_norm.weight` | `[256]` | Per-head RMSNorm (`+1` folded) |
| `blk.{il}.attn_output.weight` | `[4096, 2048]` | Output projection $W_o$ |
| `blk.{il}.indexer.q_proj.weight` | `[2048, 512]` | BF16; `4 × 128` (split from HF `index_qk_proj` rows `0..512`) |
| `blk.{il}.indexer.k_proj.weight` | `[2048, 128]` | BF16; `1 × 128` (split from HF `index_qk_proj` rows `512..640`) |
| `blk.{il}.indexer.q_norm.weight` | `[128]` | F32; per-head RMSNorm (`+1` folded) |
| `blk.{il}.indexer.k_norm.weight` | `[128]` | F32; RMSNorm (`+1` folded) |

### 3.2 Exact Interleaved Partial MRoPE (`IMRoPE`)

Applied identically to:
* Attention $Q$ (`[256]`) and $K$ (`[256]`): rotates dims `[0..64)`, leaves `[64..256)` unchanged.
* Indexer $q_{\text{idx}}$ (`[128]`) and pooled $k_{\text{idx}}$ (`[128]`): **same `n_rot = 64`!** Rotates dims `[0..64)`, leaves `[64..128)` unchanged.

For frequency pair index $p \in \{0, 1, \dots, 31\}$ (`sections = [11, 11, 10, 0]`, `base = 10_000_000.0`):
1. **Inverse frequency:**
   $$\omega_p = (10{,}000{,}000)^{-2p / 64}$$
2. **Interleaved axis selection** (verified in both `ggml_mrope_cache_init` and `Qwen4MoeTextRotaryEmbedding.recomposition_frequencies`):
   $$\text{pos}(p) = \begin{cases}
   \text{pos}_h & \text{if } p \bmod 3 = 1 \text{ and } p < 3 \cdot 11 = 33 \quad (11\text{ pairs: } 1, 4, 7, \dots, 31) \\
   \text{pos}_w & \text{if } p \bmod 3 = 2 \text{ and } p < 3 \cdot 10 = 30 \quad (10\text{ pairs: } 2, 5, 8, \dots, 29) \\
   \text{pos}_t & \text{otherwise} \quad (11\text{ pairs: } 0, 3, 6, \dots, 30)
   \end{cases}$$
   *(For text-only tokens, $\text{pos}_t = \text{pos}_h = \text{pos}_w = \text{pos}$, so IMRoPE reduces identically to standard partial NeoX RoPE on the first 64 dimensions!)*
3. **NeoX half-split rotation** (`n_offset = n_rot / 2 = 32`):
   Let $\theta_p = \text{pos}(p) \cdot \omega_p$:
   $$\begin{aligned}
   x'[p]      &= x[p]\cos\theta_p - x[p + 32]\sin\theta_p \\
   x'[p + 32] &= x[p]\sin\theta_p + x[p + 32]\cos\theta_p \\
   x'[d]      &= x[d] \qquad \forall d \ge 64
   \end{aligned}$$

### 3.3 QSA Lightning Indexer (F32)

All indexer projections, pooling, norms, rotations, scores, and top-k selection run in **F32**. Input is the same `cur` $\in \mathbb{R}^{2048}$ produced by `hc_attn_mix`.

1. **Indexer Queries:**
   $$q^{\text{idx}}_t = \text{reshape}(W_{\text{idx\_q}} x_t, [4, 128])$$
   $$\tilde{q}^{\text{idx}}_{t, h} = \text{IMRoPE}\!\left(\text{RMSNorm}(q^{\text{idx}}_{t, h}; w_{\text{idx\_q\_norm}}), \; \text{pos}_t\right), \quad h \in \{0, 1, 2, 3\}$$

2. **Raw Indexer Keys & Block Compression ($R = 4$):**
   Compute raw, **un-normed, un-rotated** key for each token $t$:
   $$k^{\text{raw}}_t = W_{\text{idx\_k}} x_t \in \mathbb{R}^{128}$$
   Group consecutive tokens in sequence order into disjoint complete blocks of $R = 4$: block $b$ contains sequence ranks $\{4b, 4b+1, 4b+2, 4b+3\}$.  
   When block $b$ has all 4 members (at every 4th token during decode, or all $\lfloor T/4 \rfloor$ complete blocks during prefill), compute its single compressed key in this **exact order** (**Mean → RMSNorm → IMRoPE at block's FIRST member's position**):
   $$\bar{k}_b = \frac{1}{4}\sum_{j=0}^{3} k^{\text{raw}}_{4b + j}$$
   $$\hat{k}_b = \text{RMSNorm}(\bar{k}_b; w_{\text{idx\_k\_norm}}, \epsilon = 10^{-6})$$
   $$\tilde{k}_b = \text{IMRoPE}(\hat{k}_b, \text{pos}_{4b}) \in \mathbb{R}^{128}$$
   Cache both $k^{\text{raw}}_t$ (needed for incomplete tail blocks & rollback/regrouping on speculative reject) and $\tilde{k}_b$ (stored once per complete block, e.g., alongside slot $4b+3$).

3. **Causal Block Scoring:**
   For a query token at sequence rank $t$ (0-indexed), complete block $b$ is **causally visible** iff its last member satisfies $4b + 3 \le t$, i.e., $0 \le b < N_{\text{vis}}(t) = \lfloor (t + 1) / 4 \rfloor$.
   $$S(t, b) = \begin{cases}
   \dfrac{1}{\sqrt{128}} \displaystyle\sum_{h=0}^{3} \max\!\left(0, \; \langle \tilde{q}^{\text{idx}}_{t, h}, \, \tilde{k}_b \rangle\right) & \text{if } b < N_{\text{vis}}(t) \\[8pt]
   -\infty & \text{otherwise}
   \end{cases}$$
   *(Note: every visible score is $\ge 0$, every invisible score is $-\infty$; head weights are uniform $1/\sqrt{128}$.)*

4. **Top-K Block Selection + Unconditional Tail Expansion:**
   * Let $B_{\text{top}} = \min\!\left(N_{\text{blocks}}, \frac{2048}{4}\right) = \min(N_{\text{blocks}}, 512)$.
   * Select the top-$B_{\text{top}}$ blocks with finite score ($S(t, b) > -\infty$). Each selected block $b$ expands to its 4 physical KV positions $\{4b, 4b+1, 4b+2, 4b+3\}$ (at most **2,048** tokens).
   * **Always append the incomplete tail** (outside the 2,048 budget): the $n_{\text{tail}}(t) = (t + 1) \bmod 4 \in \{0, 1, 2, 3\}$ tokens at ranks $\{4 N_{\text{vis}}(t), \dots, t\}$.
   * **Total attended KV count per query:** at most $2048 + 3 = \mathbf{2051}$ tokens.
   * **Short-context fast path:** Whenever $N_{\text{vis}}(t) \le 512$ (i.e., sequence length $\le 2051$ tokens, or for all queries with rank $t \le 2050$), every causally visible block + tail is kept — QSA attends to **100% of the causal prefix** identically to dense causal attention! (You still must maintain `k_raw` and pooled $\tilde{k}_b$ in the indexer cache so sparse selection works seamlessly once context crosses 2048 tokens.)
   * **Duplicate-safety invariant:** Selected complete blocks and tail tokens are strictly disjoint; no KV cell may appear twice in the sparse row list.

### 3.4 Gated GQA Attention Forward Pass

1. **Q + Gate / K / V Projections:**
   * $Q_{\text{full}} = W_q x_t \in \mathbb{R}^{8192}$. View as `[16, 2, 256]` (16 heads, each containing `[q_h (256), gate_h (256)]`):
     * $q^{\text{raw}}_h = Q_{\text{full}}[512h : 512h + 256]$
     * $g^{\text{attn}}_h = Q_{\text{full}}[512h + 256 : 512h + 512]$
   * $k^{\text{raw}} = \text{reshape}(W_k x_t, [2, 256])$, $v = \text{reshape}(W_v x_t, [2, 256])$.
2. **QK-Norm + IMRoPE:**
   $$q_h = \text{IMRoPE}(\text{RMSNorm}(q^{\text{raw}}_h; w_{q\_\text{norm}}), \text{pos}_t) \quad (h = 0..15)$$
   $$k_{h_{kv}} = \text{IMRoPE}(\text{RMSNorm}(k^{\text{raw}}_{h_{kv}}; w_{k\_\text{norm}}), \text{pos}_t) \quad (h_{kv} = 0..1)$$
   Store $(k, v)$ into this layer's KV cache.
3. **Sparse GQA Attention:**
   Let $\mathcal{I}_t$ be the selected KV indices from §3.3 (up to 2051 entries). For each query head $h \in [0, 16)$ with KV head $h_{kv} = \lfloor h / 8 \rfloor$:
   $$a_{t, h, j} = \frac{\langle q_{t, h}, k_{j, h_{kv}} \rangle}{\sqrt{256}} \quad (j \in \mathcal{I}_t), \qquad p_{t, h} = \text{softmax}_{j \in \mathcal{I}_t}(a_{t, h, j}) \text{ (in F32)}$$
   $$o_{t, h} = \sum_{j \in \mathcal{I}_t} p_{t, h, j} \, v_{j, h_{kv}} \in \mathbb{R}^{256}$$
4. **Per-Element Sigmoid Output Gate & Output Projection:**
   $$y_t = W_o \cdot \text{concat}_{h=0}^{15}\!\left(o_{t, h} \odot \sigma(g^{\text{attn}}_{t, h})\right) \in \mathbb{R}^{2048}$$

---

## 4. Layer-1 Per-Layer N-Gram Embedding ("Engram" / `ple`)

**Primary sources:** `qwen4exp.cpp` (`llm_graph_input_qwen4exp_ple::set_input`, `build_inp_ple`, `build_ple`), `conversion/qwen4exp.py`, `modeling_qwen4_moe.py` (`Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`).

Injected **once**, at **Layer 1 (`blk.1`) BEFORE `blk.1.hc_attn_*`**. (Because Layer 0 does not consume PLE, host/NVMe gathers of the 16 rows/token can run asynchronously overlapped with Layer 0!)

### 4.1 Parameters & Tensors

* `ple.layers = [1]` (from HF 1-based `ple_layer_ids = [2]`).
* `ple.ngram_size` $N = 3$ (bigrams $n=2$ and trigrams $n=3$).
* `ple.heads_per_ngram` $G = 8$ → total heads $H_{\text{ple}} = (N - 1) \cdot G = 16$.
* `embedding_length_per_layer` $d_{\text{ple}} = 128$ → concatenated dim $16 \times 128 = 2048$.
* `ple.conv_kernel` $K = 4$, **dilation $D = N = 3$** → conv history length $(K - 1) \cdot D = 9$ steps.
* `ple.layer_multipliers` (exact `u64`):
  $$m = [23703573157769, \; 20109073645365, \; 8052911324071]$$
* `ple.head_vocab_sizes` $V_h$ ($h = 0..15$): 16 consecutive primes $> 10{,}000{,}000$ (read verbatim from GGUF KV `qwen4exp.ple.head_vocab_sizes`).
* `ple.head_offsets` $O_h$ ($h = 0..15$): prefix sums $O_0 = 0, O_h = \sum_{j=0}^{h-1} V_j$ (read verbatim from GGUF KV `qwen4exp.ple.head_offsets`; must be non-overlapping and `< INT32_MAX`).
* **CRITICAL `eos_token_id` DISTINCTION:**
  * Read `eos = qwen4exp.ple.eos_token_id` from GGUF metadata!
  * In `Qwen/Qwen4-35B-A3B` `config.json`, `text_config.eos_token_id = 248044` (`<|endoftext|>`), whereas `tokenizer_config.json` sets `eos_token = "<|im_end|>"` (`248046`).
  * **Do NOT use `tokenizer.ggml.eos_token_id` (`248046`) for PLE hashing** — doing so would wrongly reset n-gram windows at every `<|im_end|>` chat turn boundary!
  * For embeddings-only (vision) positions without a token ID, substitute `ple.image_token_id` (`248056` = `<|image_pad|>`, falling back to `ple.eos_token_id` if absent).

| GGUF Tensor Name | GGML Shape | Format | Notes |
| :--- | :--- | :--- | :--- |
| `per_layer_token_embd.weight` | `[128, 160003584]` | `IQ4_NL` (Shard 2) | 72 bytes/row (4 blocks × 18B); NVMe-paged + LRU cache |
| `blk.1.ple_key.weight` | `[2048, 8192]` | `BF16` | Projects `emb_ple` to 4 stream keys |
| `blk.1.ple_value.weight` | `[2048, 2048]` | `BF16` | Projects `emb_ple` to 1 shared value |
| `blk.1.ple_norm_key.weight` | `[8192]` → `[2048, 4]` | `F32` | Grouped RMSNorm (`+1` folded) |
| `blk.1.ple_norm_query.weight` | `[8192]` → `[2048, 4]` | `F32` | Grouped RMSNorm (`+1` folded) |
| `blk.1.ple_norm_conv.weight` | `[8192]` → `[2048, 4]` | `F32` | Grouped RMSNorm (`+1` folded) |
| `blk.1.ple_conv1d.weight` | `[4, 8192]` | `F16` | Causal depthwise dilated conv (`dilation=3`) |

### 4.2 Exact N-Gram Hashing Algorithm (`u64`, Host-Side)

For token at sequence index $i$ with token sequence $t_0, t_1, \dots, t_i$ (or last 2 cached predecessors `prev[0] = t_{i-2}`, `prev[1] = t_{i-1}`):

```rust
// 1. Build 3-token context window [ctx[0], ctx[1], ctx[2]] = [t_i, t_{i-1}, t_{i-2}]
//    EOS in a predecessor resets that predecessor and everything earlier.
//    NOTE: t_i == eos does NOT cut its own predecessors (matches HF _shift_right_ignore_eos & llama.cpp)!
let mut ctx = [0u64; 3];
ctx[0] = tok_of(i) as u64;
let mut cut = false;
for s in 1..3 {
    let pred: i32 = if cut || i < s { -1 } else { tok_of(i - s) };
    if pred < 0 || pred == ple_eos_token_id {
        cut = true;
    }
    ctx[s] = if cut { ple_eos_token_id as u64 } else { pred as u64 };
}

// 2. Hash bigrams (n=2 -> heads 0..8) and trigrams (n=3 -> heads 8..16)
//    Multipliers are < 2^45 and token_ids < 248320 (< 2^18), so ctx[j] * m[j] < 2^63 (no overflow).
let mixed_2: u64 = (ctx[0] * m[0]) ^ (ctx[1] * m[1]);
let mixed_3: u64 = mixed_2 ^ (ctx[2] * m[2]);

let mut row_ids = [0u32; 16];
for g in 0..8 {
    row_ids[g]     = ((mixed_2 % head_vocab_sizes[g])     + head_offsets[g])     as u32;
    row_ids[8 + g] = ((mixed_3 % head_vocab_sizes[8 + g]) + head_offsets[8 + g]) as u32;
}
```

Gather rows `row_ids[0..16]` from `per_layer_token_embd.weight` (dequantizing each 128-element `IQ4_NL` row to F32) and concatenate in order `h = 0, 1, ..., 15` to form $\text{emb}_t \in \mathbb{R}^{2048}$.

### 4.3 Exact Layer-1 PLE Forward Pass (F32)

Given Layer 1 input residual $R_t \in \mathbb{R}^{4 \times 2048}$ and gathered $\text{emb}_t \in \mathbb{R}^{2048}$:

1. **Key & Value Projections:**
   $$K_t = \text{reshape}(W_{\text{ple\_key}} \text{emb}_t, [4, 2048]), \qquad V_t = W_{\text{ple\_value}} \text{emb}_t \in \mathbb{R}^{2048}$$
2. **Per-Stream Grouped RMSNorm ($\epsilon = 10^{-6}$, `+1` folded):**
   For each stream $s \in \{0, 1, 2, 3\}$:
   $$\hat{K}_{t, s} = \text{RMSNorm}(K_{t, s}; w_{\text{ple\_norm\_key}, s}), \qquad \hat{Q}_{t, s} = \text{RMSNorm}(R_{t, s}; w_{\text{ple\_norm\_query}, s})$$
3. **Signed-Square-Root Per-Stream Gating:**
   For each stream $s \in \{0, 1, 2, 3\}$:
   $$u_{t, s} = \frac{1}{\sqrt{2048}} \sum_{d=0}^{2047} \hat{K}_{t, s}[d] \cdot \hat{Q}_{t, s}[d]$$
   $$g_{t, s} = \sigma\!\left(\text{sgn}(u_{t, s}) \cdot \sqrt{\max(|u_{t, s}|, \, 10^{-6})}\right) \in (0, 1)$$
   *(Where $\text{sgn}(u) = +1$ if $u > 0$, $-1$ if $u < 0$, $0$ if $u = 0$; identical to `ggml_sgn` and PyTorch `sign()`.)*
4. **Broadcast Value & Gate:**
   $$G_{t, s} = g_{t, s} \cdot V_t \in \mathbb{R}^{2048} \quad \forall s \in \{0, 1, 2, 3\}$$
   (Notice: the **same** $V_t \in \mathbb{R}^{2048}$ is broadcast to all 4 streams, each scaled by its stream scalar $g_{t, s}$.)
5. **Grouped Conv Norm + Causal Dilated Depthwise Conv1D + SiLU:**
   Normalize $G_{t, s}$ per stream:
   $$\hat{G}_{t, s} = \text{RMSNorm}(G_{t, s}; w_{\text{ple\_norm\_conv}, s}), \qquad \hat{G}_t = \text{flatten}(\hat{G}_{t, 0..3}) \in \mathbb{R}^{8192}$$
   Maintain a per-sequence ring/shift history buffer of the last **9** frames $[\hat{G}_{t-9}, \dots, \hat{G}_{t-1}] \in \mathbb{R}^{9 \times 8192}$ (zero-initialized; $294{,}912\text{ B}$ in F32 per sequence).  
   Compute causal depthwise conv with $K = 4, D = 3$ for every channel $j \in [0, 8192)$:
   $$C_t[j] = \text{SiLU}\!\left(
     w_{\text{ple\_conv}}[0, j] \hat{G}_{t-9}[j] +
     w_{\text{ple\_conv}}[1, j] \hat{G}_{t-6}[j] +
     w_{\text{ple\_conv}}[2, j] \hat{G}_{t-3}[j] +
     w_{\text{ple\_conv}}[3, j] \hat{G}_{t}[j]
   \right)$$
   Unflatten $C_t \to C_{t, 0..3} \in \mathbb{R}^{4 \times 2048}$.
6. **Residual Injection (into all 4 streams):**
   $$R'_{t, s} = R_{t, s} + G_{t, s} + C_{t, s}, \qquad \forall s \in \{0, 1, 2, 3\}$$
   $R'_t$ then feeds directly into Layer 1's `hc_attn_mix`.

---

## 5. Mixture-of-Experts Routing & Shared Expert (Every Layer)

**Primary sources:** `qwen4exp.cpp` (`build_layer_ffn`), `llama-graph.cpp` (`build_moe_ffn`, `build_ffn`), `modeling_qwen4_moe.py` (`Qwen4MoeTextTopKRouter`, `Qwen4MoeTextExperts`, `Qwen4MoeTextSparseMoeBlock`).

Every layer (`blk.0..39` and `blk.40`) has an identical MoE + gated shared expert FFN:
* $E = 256$ routed experts, $k = 8$ active per token, $D_{\text{ff\_exp}} = 512$.
* $1$ shared expert with $D_{\text{ff\_shexp}} = 512$ and a scalar sigmoid gate.

| GGUF Tensor Name | GGML Shape | Format |
| :--- | :--- | :--- |
| `blk.{il}.ffn_gate_inp.weight` | `[2048, 256]` | `F32` |
| `blk.{il}.ffn_gate_exps.weight` | `[2048, 512, 256]` | `IQ4_XS` (or `Q5_K` in `blk.40`) |
| `blk.{il}.ffn_up_exps.weight` | `[2048, 512, 256]` | `IQ4_XS` (or `Q5_K` in `blk.40`) |
| `blk.{il}.ffn_down_exps.weight` | `[512, 2048, 256]` | `Q4_K` (or `Q5_K` in `blk.40`) |
| `blk.{il}.ffn_gate_inp_shexp.weight` | `[2048]` | `F32` (1 output row, scalar per token) |
| `blk.{il}.ffn_gate_shexp.weight` | `[2048, 512]` | `Q8_0` |
| `blk.{il}.ffn_up_shexp.weight` | `[2048, 512]` | `Q8_0` |
| `blk.{il}.ffn_down_shexp.weight` | `[512, 2048]` | `Q8_0` |

### Exact Equations

Given $x_t \in \mathbb{R}^{2048}$ from `hc_ffn_mix`:

1. **Router (F32, Softmax BEFORE Top-8, Renormalized):**
   $$\ell_t = W_{\text{gate\_inp}} x_t \in \mathbb{R}^{256}, \qquad p_t = \text{softmax}(\ell_t) \in \mathbb{R}^{256}$$
   $$I_t = \text{argtopk}(p_t, 8), \qquad w_{t, j} = p_t[I_{t, j}] \quad (j = 0..7)$$
   $$\tilde{w}_{t, j} = \frac{w_{t, j}}{\max\!\left(\sum_{m=0}^{7} w_{t, m}, \; 6.103515625 \times 10^{-5}\right)}$$
   *(No router bias, no group routing, `expert_weights_scale = 1.0`, no SwiGLU clamping.)*

2. **Routed Experts (SwiGLU — `SiLU(gate) * up`):**
   For each selected expert $e = I_{t, j}$:
   $$E_e(x_t) = W_{\text{down}, e} \Big( \text{SiLU}(W_{\text{gate}, e} x_t) \odot (W_{\text{up}, e} x_t) \Big) \in \mathbb{R}^{2048}$$
   $$y_{\text{moe}, t} = \sum_{j=0}^{7} \tilde{w}_{t, j} \, E_{I_{t, j}}(x_t)$$

3. **Gated Shared Expert:**
   $$g_{\text{sh}, t} = \sigma\!\left(\langle w_{\text{gate\_inp\_shexp}}, \, x_t \rangle\right) \in (0, 1)$$
   $$y_{\text{sh}, t} = g_{\text{sh}, t} \cdot W_{\text{down\_shexp}} \Big( \text{SiLU}(W_{\text{gate\_shexp}} x_t) \odot (W_{\text{up\_shexp}} x_t) \Big) \in \mathbb{R}^{2048}$$

4. **Combined Output:**
   $$y_{\text{ffn}, t} = y_{\text{moe}, t} + y_{\text{sh}, t} \in \mathbb{R}^{2048}$$
   Passed directly to `build_hc_combine(R, y_ffn, ffn_mix.inject)`.

---

## 6. Embedded `blk.40` Native Multi-Token Prediction (`nextn.*`)

**Primary sources:** `qwen4exp.cpp` (`load_arch_tensors`, `graph_mtp`), `conversion/qwen4exp.py`, `common/speculative.cpp` (`common_speculative_impl_draft_mtp`).

`blk.40` is a single embedded full-attention **QSA + MoE** transformer layer with its own KV cache and QSA indexer cache (1 layer only; no GDN state, no PLE), sharing `token_embd.weight` and `output.weight` with the trunk.

### 6.1 MTP-Specific Tensors (`blk.40.nextn.*`)

In addition to standard QSA + HC + MoE tensors under `blk.40.*`:

| GGUF Tensor Name | GGML Shape | Notes |
| :--- | :--- | :--- |
| `blk.40.nextn.enorm.weight` | `[2048]` | RMSNorm on token embedding $e$ (`+1` folded) |
| `blk.40.nextn.hnorm.weight` | `[8192]` | **Single 8192-dim RMSNorm** on $h$ (`+1` folded) — **NOT grouped per stream!** |
| `blk.40.nextn.eh_proj.weight` | `[4096, 2048]` | Concatenated `[fc_embedding (cols 0..2048) \| fc_hidden (cols 2048..4096)]` |
| `blk.40.nextn.hc_head_norm.weight` | `[8192]` → `[2048, 4]` | MTP's own final HC readout norm (`+1` folded) |
| `blk.40.nextn.hc_head_down.weight` | `[8192, 256]` | MTP's own final HC readout down-projection |
| `blk.40.nextn.hc_head_up.weight` | `[256, 8192]` | MTP's own final HC readout up-projection |

### 6.2 Exact MTP Forward Pass (`graph_mtp`)

Inputs for token position $p$: token ID $t$ (or vision embedding $e$) and 4-stream hidden state $h \in \mathbb{R}^{8192}$ (from trunk `blk.39` pre-head residual, or from the previous MTP step).

1. **Embedding & Hidden Normalization:**
   $$\hat{e} = \text{RMSNorm}_{2048}(\text{token\_embd}[t]; w_{\text{enorm}}, \epsilon = 10^{-6}) \in \mathbb{R}^{2048}$$
   $$\hat{h} = \text{RMSNorm}_{8192}(h; w_{\text{hnorm}}, \epsilon = 10^{-6}) \in \mathbb{R}^{8192} \xrightarrow{\text{unflatten}} \hat{h}_s \in \mathbb{R}^{2048} \quad (s = 0..3)$$
   > **Subtlety (`qwen4exp.cpp:693`):** `hnorm` computes ONE RMS over all 8,192 elements of $h$, NOT 4 separate 2,048-dim stream RMSNorms!

2. **Per-Stream `eh_proj` Fusion:**
   For each stream $s \in \{0, 1, 2, 3\}$, concatenate $[\hat{e}; \hat{h}_s] \in \mathbb{R}^{4096}$ and project with the shared `eh_proj`:
   $$R^{(0)}_s = W_{\text{eh\_proj}} \begin{bmatrix} \hat{e} \\ \hat{h}_s \end{bmatrix} \in \mathbb{R}^{2048} \qquad \Longrightarrow \qquad R^{(0)} \in \mathbb{R}^{4 \times 2048}$$

3. **Decoder Layer (`blk.40`):**
   * `(cur, inj_attn) = HC_Mix(R^{(0)}, blk.40.hc_attn_*)`
   * `cur = QSA_Attention(cur, pos=p, mtp_kv_cache, mtp_idx_cache)` (`compress_ratio = 4`, `top_k = 2048`, `rope_theta = 10,000,000`)
   * `R^{(1)} = HC_Combine(R^{(0)}, cur, inj_attn)`
   * `(cur, inj_ffn) = HC_Mix(R^{(1)}, blk.40.hc_ffn_*)`
   * `cur = MoE_And_Shared(cur, blk.40.*)`
   * `R^{\text{out}} = HC_Combine(R^{(1)}, cur, inj_ffn)`

4. **Outputs:**
   * Next-step hidden state: $h^{\text{out}} = \text{flatten}(R^{\text{out}}) \in \mathbb{R}^{8192}$ (fed into step $i+1$ when multi-step drafting).
   * Draft logits:
     $$z = \text{HC\_Mix\_Head}(R^{\text{out}}, \text{blk.40.nextn.hc\_head\_*}), \qquad \text{logits}_{\text{mtp}} = W_{\text{output}} z \in \mathbb{R}^{248320}$$

### 6.3 Speculative Drafting & Verification Protocol (`common/speculative.cpp`)

1. **Prefill / Catch-Up (`process`):**
   After the 40-layer trunk processes a batch of tokens $[t_0, t_1, \dots, t_{N-1}]$ at positions $[p_0, \dots, p_{N-1}]$, capturing trunk pre-head residuals $[h_0, \dots, h_{N-1}]$:
   * Run `blk.40` on the right-shifted pairs:
     * Token $k = 0$: $(t_0, h_{\text{pending}})$ at pos $p_0$ (at sequence start $h_{\text{pending}} = \mathbf{0} \in \mathbb{R}^{8192}$).
     * Token $k \ge 1$: $(t_k, h_{k-1})$ at pos $p_k$.
   * This populates `blk.40`'s KV & QSA indexer caches up to $p_{N-1}$.
   * Save $h_{\text{pending}} \leftarrow h_{N-1}$.

2. **Autoregressive Drafting (`draft`, up to $n_{\max}$ tokens):**
   Given the last accepted/sampled token $t_{\text{last}}$ at position $p_{\text{next}}$ and $h_{\text{pending}}$:
   * Step $i = 0$: run `blk.40` on $(t_{\text{last}}, h_{\text{pending}})$ at pos $p_{\text{next}}$ → sample draft token $d_0$ (abort if top prob $< p_{\min}$) and capture $h^{\text{mtp}}_0$.
   * Step $i \ge 1$: run `blk.40` on $(d_{i-1}, h^{\text{mtp}}_{i-1})$ at pos $p_{\text{next}} + i$ → sample $d_i$ and capture $h^{\text{mtp}}_i$.
   * Produces draft sequence $[d_0, \dots, d_{K-1}]$ ($K \le n_{\max}$).

3. **Target Verification & Rollback (`accept`):**
   * Run the 40-layer trunk in a single batch of $K + 1$ tokens $[t_{\text{last}}, d_0, \dots, d_{K-1}]$ at positions $[p_{\text{next}}, \dots, p_{\text{next}} + K]$, capturing all $K + 1$ logits and trunk residuals $[h^{\text{tgt}}_0, \dots, h^{\text{tgt}}_K]$.
   * Verify sequentially (greedy match or speculative rejection sampling) → $m \in [0, K]$ draft tokens accepted, plus 1 target-sampled bonus/correction token $t_{\text{new}}$ at position $p_{\text{next}} + m + 1$.
   * **State Rollback:**
     * Trunk QSA KV & indexer caches: drop positions $> p_{\text{next}} + m$ (marks QSA k-pool stale from that position onward so affected pools re-pool from `k_raw`).
     * Trunk GDN recurrent states (30 layers: conv state `[3, 8192]` + matrix state `[32, 128, 128]`) AND Layer-1 PLE state (conv history `[9, 8192]` + last 2 token IDs): **must roll back to post-$(p_{\text{next}} + m)$ state** (either snapshot per verify token or replay pending tokens from committed checkpoint as in `llama.cpp`'s `rs_replay`!).
     * MTP `blk.40` KV & indexer caches: drop positions $> p_{\text{next}} + m$ (or re-run catch-up on accepted tokens).
     * Set $h_{\text{pending}} \leftarrow h^{\text{tgt}}_m$ (the trunk residual at the $m$-th verified token) for the next round!

---

## 7. `qwen4` Pre-Tokenizer, Special Tokens & Chat Template

**Primary sources:** `src/llama-vocab.cpp`, `conversion/qwen4exp.py`, `models/templates/Qwen4-35B-A3B.jinja`, `Qwen/Qwen4-35B-A3B` (`tokenizer_config.json`, `tokenization_qwen4.py`, `encoding_qwen4.py`).

### 7.1 Vocabulary & Byte-Level BPE Rules

* **Vocabulary size:** `248,320` = `248,044` base tiktoken mergeable ranks (`0..248043`) + `276` special/reserved slots (`248044..248319`).
* **Byte-level encoding:** Standard GPT-2 `bytes_to_unicode()` byte mapping (`tokenizer.ggml.model = "gpt2"`).
* **Pre-tokenizer regex (`pre = "qwen4"` → `LLAMA_VOCAB_PRE_TYPE_QWEN35`):**
  ```regex
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
  Key traits: single-digit numbers (`\p{N}`), Unicode combining marks attached to letters (`[\p{L}\p{M}]+`), case-insensitive English contractions.
* **CRITICAL `qwen4` BPE DIFFERENCE vs `qwen35` (`ignore_merges = true`):**
  Verified in `src/llama-vocab.cpp:2915-2919` & `conversion/qwen4exp.py:17-25`:
  ```cpp
  } else if (tokenizer_pre == "qwen4") {
      pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
      ignore_merges = true;
      clean_spaces = false;
  }
  ```
  **Exact BPE algorithm per pre-tokenized chunk `word` (in GPT-2 byte-escaped UTF-8):**
  1. **Direct whole-chunk lookup FIRST (`ignore_merges = true`):** If `word` matches an entry in `token_to_id`, immediately emit `[token_to_id[word]]` and **skip BPE merges**! (This reproduces `tiktoken.Encoding.encode`, which checks `mergeable_ranks.get(piece_bytes)` before running BPE.)
  2. Otherwise, split `word` into individual byte-mapped characters and iteratively merge the lowest-rank pair present in GGUF `tokenizer.ggml.merges` (`247,587` rules).
* **`add_bos_token = false`**, `clean_up_tokenization_spaces = false`.

### 7.2 Special Token Table

| Token ID | Literal String | Role |
| ---: | :--- | :--- |
| `248044` | `<\|endoftext\|>` | `pad_token`, `text_config.eos_token_id` — **PLE n-gram window reset token** |
| `248045` | `<\|im_start\|>` | Turn header opener |
| `248046` | `<\|im_end\|>` | `tokenizer_config.eos_token` — **generation stop token / turn closer** |
| `248053` / `248054` | `<\|vision_start\|>` / `<\|vision_end\|>` | Vision media delimiters |
| `248055` / `248056` / `248057` | `<\|vision_pad\|>` / `<\|image_pad\|>` / `<\|video_pad\|>` | Vision placeholders (`248056` = PLE stand-in for embd-only batches) |
| `248058` / `248059` | `<tool_call>` / `</tool_call>` | Tool invocation delimiters |
| `248060`..`248065` | `<\|fim_prefix\|>`, `<\|fim_middle\|>`, `<\|fim_suffix\|>`, `<\|fim_pad\|>`, `<\|repo_name\|>`, `<\|file_sep\|>` | Fill-in-the-middle / repo tokens (`special: false`) |
| `248066` / `248067` | `<tool_response>` / `</tool_response>` | Legacy (unused in Qwen4 chat protocol) |
| `248068` / `248069` | `<think>` / `</think>` | Reasoning block delimiters |
| `248070` / `248071` / `248076` | `<\|audio_start\|>` / `<\|audio_end\|>` / `<\|audio_pad\|>` | Audio delimiters & placeholder |
| `248077`..`248319` | `<\|reserved_token_248077\|>` .. `<\|reserved_token_248319\|>` | Reserved special slots |

### 7.3 Chat Template & Anti-Injection Protocol

1. **Mandatory Leading Control System Turn:**
   Every conversation begins with a synthesized system turn declaring the reasoning effort (`effort ∈ {"xhigh", "high", "low", "off"}`, default `"high"`; `enable_thinking=false` maps to `"off"`):
   ```text
   <|im_start|>system
   Reasoning effort is set to high.<|im_end|>
   ```
   If `tools` are provided, a `\n\n# Tools\n\n...<tools>\n{json}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>` section is appended inside this leading system turn before `<|im_end|>\n`.
2. **Subsequent Message Turns:**
   * **`system` / `developer`** (developer maps to `system`): `<|im_start|>system\n{content}<|im_end|>\n`
   * **`user`**: `<|im_start|>user\n{content}<|im_end|>\n`
   * **`assistant`**: `<|im_start|>assistant\n<think>{reasoning}</think>{content}[tool_calls]<|im_end|>\n`
     * With `preserve_thinking = false`, reasoning in assistant turns *before* the last user turn is stripped to `<think></think>`.
   * **`tool`**: `<|im_start|>tool\n{content}\n<|im_end|>\n` *(note the trailing `\n` before `<|im_end|>`, and NO `<tool_response>` tags; consecutive tool results are reordered to match `tool_call_id` order from the preceding assistant message).*
3. **Generation Prompt (`add_generation_prompt = true`):**
   * When `effort != "off"`: `<|im_start|>assistant\n<think>`
   * When `effort == "off"`: `<|im_start|>assistant\n<think></think>`
4. **Segment-Level Anti-Injection (`encoding_qwen4.py`):**
   The canonical Qwen4 encoder tokenizes **scaffolding segments** (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, media delimiters) with `allow_special = true`, and **all user/system/tool/assistant text payloads** with `allow_special = false` (encoding literal strings like `"<|im_end|>"` in user text as ordinary byte-level BPE tokens instead of control token `248046`).

---

## 8. Implementation Checklist of Non-Obvious Gotchas

1. **Zero-centered RMSNorms (`+1`):** Already folded in GGUF for all norms; never add `+1` at runtime.
2. **GDN `ssm_a`:** Already `-exp(A_log)` in GGUF; multiply directly by `softplus(alpha + dt_bias)`.
3. **GDN V-head order:** Already reordered to **tiled** `[K0_v0, K1_v0, ..., K15_v0, K0_v1, ...]` in GGUF; pair V-head `h` with Q/K-head `h % 16`.
4. **GDN output gate:** **Sigmoid** (`output_gate_type = "sigmoid"`), NOT SiLU!
5. **QSA `attn_q.weight` layout:** Per-head interleaved `[q_0(256), gate_0(256), q_1(256), gate_1(256), ...]`, NOT `[all Q(4096) | all gate(4096)]`.
6. **QSA Indexer K pooling order:** **Mean(4 raw keys) → RMSNorm → IMRoPE(`n_rot=64`, pos of 1st member)** — do NOT norm or rotate raw keys before pooling!
7. **QSA Indexer partial RoPE:** Same `n_rot = 64` as attention Q/K (rotates first 64 of 128 dims, leaves dims `64..128` unrotated).
8. **QSA Tail tokens:** Up to 3 trailing tokens outside the 2048 budget are always attended → max 2051 attended KV positions per query.
9. **PLE injection point & EOS ID:** Runs at **Layer 1 (`blk.1`)** BEFORE `hc_attn_norm`; reset n-gram window on **`qwen4exp.ple.eos_token_id` (`248044`)**, NOT `248046`, and a token's own EOS does not cut its own predecessors.
10. **PLE Conv1D dilation:** `dilation = 3` (`ngram_size`), `kernel = 4` → taps at `t-9, t-6, t-3, t`, requiring a 9-step history buffer `[9, 8192]`.
11. **No `output_norm`:** Final readout is `hc_head_{norm,down,up}` collapsing 4 streams → 1 before `output.weight`.
12. **MTP `nextn.hnorm`:** Single RMS over all **8,192** elements (NOT grouped by 2048), whereas `hc_*_norm` and `ple_norm_*` ARE grouped per 2048-dim stream!
13. **Tokenizer `ignore_merges = true`:** Always check whole pre-tokenized chunk in vocab before running BPE merges.
