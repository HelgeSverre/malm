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
// Global slots: 0..9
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
// Per-layer slots (layer il = 0..39, stride = 24 slots -> index = 16 + il * 24 + slot):
//   0: hc_attn_norm      1: hc_attn_down_inject  2: hc_attn_up
//   3: hc_ffn_norm       4: hc_ffn_down_inject   5: hc_ffn_up
//   6: ffn_gate_inp      7: ffn_gate_exps        8: ffn_up_exps       9: ffn_down_exps
//  10: ffn_gate_inp_shexp 11: ffn_gate_shexp    12: ffn_up_shexp     13: ffn_down_shexp
//  --- GDN layers ((il+1)%4 != 0) ---
//  14: attn_qkv_gate    15: ssm_conv1d          16: ssm_beta_alpha   17: ssm_a
//  18: ssm_dt.bias      19: ssm_norm            20: ssm_out
//  --- QSA layers ((il+1)%4 == 0) ---
//  14: attn_q           15: attn_k              16: attn_v           17: attn_q_norm
//  18: attn_k_norm      19: attn_output
#define MALM_GLOBAL_SLOTS 16
#define MALM_LAYER_STRIDE 24
#define MALM_NUM_LAYERS   40
#define MALM_TOTAL_TENSOR_SLOTS (MALM_GLOBAL_SLOTS + MALM_NUM_LAYERS * MALM_LAYER_STRIDE)

uint64_t malm_qwen4_create(
    uint64_t metal_ctx_handle,
    const uint64_t *slab_handles, uint64_t n_slabs,
    const MalmTensorRef *refs, uint64_t n_refs,
    const uint8_t *shard2_path, uint64_t shard2_path_len,
    uint64_t shard2_data_offset,
    uint32_t max_ctx,
    uint64_t engram_cache_bytes
);

void     malm_qwen4_destroy(uint64_t eng_handle);
void     malm_qwen4_reset(uint64_t eng_handle);

// Run 1 token through all 40 layers in a single Metal command buffer with Layer-0 overlapped Engram.
// If compute_logits != 0, runs output_hc + output.weight + GPU argmax and returns next greedy token_id.
// If compute_logits == 0 (prefill token), skips LM head and returns 0.
uint32_t malm_qwen4_step(uint64_t eng_handle, uint32_t token_id, uint32_t pos, uint32_t compute_logits);

void     malm_qwen4_engram_stats(uint64_t eng_handle, uint64_t *hits_out, uint64_t *misses_out);

#ifdef __cplusplus
}
#endif

#endif
