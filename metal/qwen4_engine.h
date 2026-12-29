#ifndef MALM_QWEN4_ENGINE_H
#define MALM_QWEN4_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t slab_idx;
    uint32_t elem_type;
    uint64_t offset;
} MalmTensorRef;

// Exact flat table of tensor slots passed from Blood LoadedWeights into the Metal 3 engine.
// Global slots: 0..23
//   0: token_embd.weight
//   1: output_hc_norm.weight
//   2: output_hc_down.weight
//   3: output_hc_up.weight
//   4: output.weight
//   5: blk.1.ple_key.weight
//   6: blk.1.ple_value.weight
//   7: blk.1.ple_norm_key.weight
//   8: blk.1.ple_norm_query.weight
//   9: blk.1.ple_norm_conv.weight
//  10: blk.1.ple_conv1d.weight
//  11: blk.40.nextn.enorm.weight
//  12: blk.40.nextn.hnorm.weight
//  13: blk.40.nextn.eh_proj.weight
//  14: blk.40.nextn.hc_head_norm.weight
//  15: blk.40.nextn.hc_head_down.weight
//  16: blk.40.nextn.hc_head_up.weight
// Per-layer slots (layer il = 0..40, stride = 24 slots -> index = 24 + il * 24 + slot):
//   0: hc_attn_norm      1: hc_attn_down_inject  2: hc_attn_up
//   3: hc_ffn_norm       4: hc_ffn_down_inject   5: hc_ffn_up
//   6: ffn_gate_inp      7: ffn_gate_exps        8: ffn_up_exps       9: ffn_down_exps
//  10: ffn_gate_inp_shexp 11: ffn_gate_shexp    12: ffn_up_shexp     13: ffn_down_shexp
//  --- GDN layers (il < 40 && (il+1)%4 != 0) ---
//  14: attn_qkv_gate    15: ssm_conv1d          16: ssm_beta_alpha   17: ssm_a
//  18: ssm_dt.bias      19: ssm_norm            20: ssm_out
//  --- QSA layers (il == 40 || (il+1)%4 == 0) ---
//  14: attn_q           15: attn_k              16: attn_v           17: attn_q_norm
//  18: attn_k_norm      19: attn_output
//  20: indexer.q_proj   21: indexer.k_proj      22: indexer.q_norm   23: indexer.k_norm
#define MALM_GLOBAL_SLOTS 24
#define MALM_LAYER_STRIDE 24
#define MALM_NUM_LAYERS   40
#define MALM_TOTAL_LAYERS 41
#define MALM_TOTAL_TENSOR_SLOTS (MALM_GLOBAL_SLOTS + MALM_TOTAL_LAYERS * MALM_LAYER_STRIDE)

// Native Metal 3.1 Qwen4-35B-A3B-DFlash2 Drafter slot layout (81 tensors in 81 slots)
#define MALM_DFLASH2_GLOBAL_SLOTS 6u
#define MALM_DFLASH2_LAYER_STRIDE 15u
#define MALM_DFLASH2_NUM_LAYERS   5u
#define MALM_DFLASH2_TOTAL_SLOTS  (MALM_DFLASH2_GLOBAL_SLOTS + MALM_DFLASH2_NUM_LAYERS * MALM_DFLASH2_LAYER_STRIDE) // 81

uint64_t malm_qwen4_create(
    uint64_t metal_ctx_handle,
    const uint64_t *slab_handles, uint64_t n_slabs,
    const MalmTensorRef *refs, uint64_t n_refs,
    uint64_t shard1_identity,
    const uint8_t *shard2_path, uint64_t shard2_path_len,
    uint64_t shard2_data_offset,
    uint32_t max_ctx,
    uint64_t engram_cache_bytes
);

void     malm_qwen4_destroy(uint64_t eng_handle);
void     malm_qwen4_reset(uint64_t eng_handle);

// Run 1 token through all 40 layers (plus blk.40 MTP catch-up if enabled).
// If compute_logits != 0, returns next greedy token_id; otherwise returns 0.
uint32_t malm_qwen4_step(uint64_t eng_handle, uint32_t token_id, uint32_t pos, uint32_t compute_logits);

// Batched prompt prefill: processes `n_tokens` starting at `pos0` through all 40 layers
// + blk.40 MTP catch-up, returning the greedy next token predicted from the last token.
uint32_t malm_qwen4_prefill_batch(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t pos0,
    uint32_t compute_last_logits
);

// Prefix-cached multi-turn / multi-session prompt prefill: reuses live state or the
// longest matching LRU CPU session snapshot, optionally anchoring a system+tools prefix
// at `sys_prefix_len` so new sessions with the same system prompt cold-start in <1s.
uint32_t malm_qwen4_prefill_cached(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t compute_last_logits
);

uint32_t malm_qwen4_prefill_cached_ex(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t sys_prefix_len,
    uint32_t compute_last_logits
);

// Speculative decode round (DFlash2 + adaptive hybrid blk.40 MTP, exact greedy & lossless rejection sampling):
// Drafts up to `max_draft` tokens (clamped to 1..7), verifies all K+1 tokens in one
// batched 40-layer pass, rolls back GDN/PLE/Engram/QSA state on partial rejection, and writes
// 1..(max_draft+1) exact accepted tokens into `out_tokens`. Returns count of emitted tokens.
uint32_t malm_qwen4_spec_step(
    uint64_t eng_handle,
    uint32_t last_token,
    uint32_t pos,
    uint32_t max_draft,
    uint32_t *out_tokens,
    uint64_t out_cap
);

// Attach a loaded 1-slab DFlash2 GGUF (81-slot MalmTensorRef table) to the engine.
// Returns 1 if DFlash2 kernels & KV ring initialized cleanly, 0 otherwise (falls back to blk.40 MTP).
uint32_t malm_qwen4_attach_dflash2(
    uint64_t eng_handle,
    uint64_t dflash_slab_handle,
    const MalmTensorRef *refs,
    uint64_t n_refs
);
uint32_t malm_qwen4_has_dflash2(uint64_t eng_handle);

// Sprint P: Native Metal 3.1 Qwen4 Vision Encoder (mmproj-F16.gguf) + 3D Interleaved M-RoPE
// Attach an mmproj GGUF file (zero-copy RO mmap, 0 wired RAM when idle). Returns 1 on success.
uint32_t malm_qwen4_attach_vision(uint64_t eng_handle, const uint8_t *mmproj_path, uint64_t mmproj_path_len);
uint32_t malm_qwen4_has_vision(uint64_t eng_handle);

// Multimodal prefix-cached prefill:
//   tokens[0..n_tokens-1] contains one placeholder <|image_pad|> (248056) per image.
//   img_urls_packed contains `n_images` concatenated UTF-8 URL/path strings whose byte
//   lengths are given by img_url_lens[0..n_images-1] (Blood-FFI-friendly flat layout).
//   Expands each placeholder into ph*pw tokens with exact 3D IMROPE [11, 11, 10],
//   writes the final KV length into *out_final_kv_len, and returns the next token ID.
uint32_t malm_qwen4_prefill_multimodal(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t sys_prefix_len,
    const uint8_t *img_urls_packed, uint64_t img_urls_packed_len,
    const uint32_t *img_url_lens, uint64_t n_images,
    uint32_t compute_last_logits,
    uint32_t *out_final_kv_len
);

// Sampling helper: same as step/spec_step, plus temperature/top_p/top_k config (0 = exact greedy).
void     malm_qwen4_set_sampling(uint64_t eng_handle, float temperature, float top_p, uint32_t top_k, uint64_t seed);

// Optional per-request Qwen4 XML tool-call schema hints for zero-cost structural jump-forward drafting.
// Packed wire format:
//   [n_tools]
//   for each tool:
//     [fn_tok_len, fn_tok_0..fn_tok_{k-1}, n_params, n_required]
//     for each param (required params first):
//       [p_tok_len, p_tok_0..p_tok_{m-1}]
// Passing n_u32 == 0 clears schema hints (universal zero-config XML jump-forward remains active).
void     malm_qwen4_set_tool_hints(uint64_t eng_handle, const uint32_t *packed, uint64_t n_u32);

void     malm_qwen4_engram_stats(uint64_t eng_handle, uint64_t *hits_out, uint64_t *misses_out);
void     malm_qwen4_mtp_stats(uint64_t eng_handle, uint64_t *drafted_out, uint64_t *accepted_out);
void     malm_qwen4_tool_jump_stats(uint64_t eng_handle, uint64_t *rounds_out, uint64_t *drafted_out, uint64_t *accepted_out);

// Snapshot-safe telemetry structs (thread-safe reads while inference is running).
typedef struct {
    uint64_t prefix_ram_bytes;
    uint64_t prefix_ram_max_bytes;
    uint64_t prefix_ram_slots;
    uint64_t prefix_ram_max_slots;
    uint64_t prefix_disk_bytes;
    uint64_t prefix_disk_max_bytes;
    uint64_t prefix_disk_entries;
    uint64_t prefix_disk_hits;
    uint64_t prefix_tokens_saved;
    uint64_t sam_hits;
    uint64_t tool_jump_rounds;
    uint64_t tool_jump_drafted;
    uint64_t tool_jump_accepted;
    uint64_t mtp_drafted;
    uint64_t mtp_accepted;
    uint64_t df2_rounds;
    uint64_t mtp_rounds;
    uint64_t engram_hits;
    uint64_t engram_misses;
} MalmTelemetrySnapshot;

// Live prefill progress & per-request prefix-cache outcome.
// stage: 0 = idle, 1 = vision, 2 = prefill, 3 = decoding
// cache_source: 0 = cold, 1 = ram, 2 = nvme
typedef struct {
    uint32_t stage;
    uint32_t cache_source;
    uint32_t prompt_tokens;
    uint32_t cached_tokens;
    double   vision_ms;
} MalmPrefillProgress;

typedef struct {
    uint32_t cleared;
    uint32_t ram_cleared;
    uint32_t disk_cleared;
    uint32_t _pad;
    uint64_t ram_slots_freed;
    uint64_t ram_bytes_freed;
    uint64_t disk_entries_freed;
    uint64_t disk_bytes_freed;
} MalmCacheClearResult;

void     malm_qwen4_telemetry_snapshot(uint64_t eng_handle, MalmTelemetrySnapshot *out);
void     malm_qwen4_prefill_progress(uint64_t eng_handle, MalmPrefillProgress *out);
void     malm_qwen4_set_cancel_fd(uint64_t eng_handle, int32_t fd);
void     malm_qwen4_clear_prefix_cache(uint64_t eng_handle, uint32_t clear_disk, MalmCacheClearResult *out);
void     malm_qwen4_set_resident(uint64_t eng_handle, uint32_t resident);
uint32_t malm_qwen4_is_resident(uint64_t eng_handle);
uint32_t malm_qwen4_dvfs_warmup_async(uint64_t eng_handle, uint32_t hint_bytes);
uint64_t malm_qwen4_metal_allocated_bytes(uint64_t eng_handle);
uint32_t malm_qwen4_idle_unpin_sec(void);

// Explicit engine error codes cleared on each step/prefill/spec_step call.
#define MALM_ERR_NONE          0u
#define MALM_ERR_GPU_CB        1u
#define MALM_ERR_KV_ALLOC      2u
#define MALM_ERR_CTX_EXHAUSTED 3u
#define MALM_ERR_INVALID_STATE 4u

uint32_t malm_qwen4_last_error(uint64_t eng_handle);

#ifdef __cplusplus
}
#endif

#endif
