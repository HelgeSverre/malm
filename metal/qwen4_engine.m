#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_engine.h"
#include "engram.h"
#include "qsa_splitk.h"
#include "sam_draft.h"
#include "vision.h"
#include "ane_offload.h"
#include "prefix_disk_cache.h"
#include "hybrid_spec.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mach/mach_time.h>
#include <pthread/qos.h>

static inline void malm_ensure_interactive_qos(void) {
    static _Thread_local int qos_set = 0;
    if (__builtin_expect(!qos_set, 0)) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        qos_set = 1;
    }
}

#define MALM_MAX_BATCH  1024u
#define MALM_MAX_SPEC_M 8u
#define MALM_QSA_TOP_BLOCKS 512u
#define MALM_QSA_MAX_SEL 2056u
#define MALM_IDX_RAW_RING 2048u
#define MALM_DRAFT_VOCAB_BASE      81920u
#define MALM_DRAFT_VOCAB_SPEC_BASE 248040u
#define MALM_DRAFT_VOCAB_SPEC_CNT  128u
#define MALM_DRAFT_VOCAB           (MALM_DRAFT_VOCAB_BASE + MALM_DRAFT_VOCAB_SPEC_CNT)
#define MALM_FULL_VOCAB            248320u
#define MALM_CERT_SURV_CAP         4096u
#define MALM_PREFIX_SLOTS          6u
#define MALM_PREFIX_MAX_BYTES      (1024ULL * 1024ULL * 1024ULL)

// Exact Qwen4-35B-A3B BPE & special token IDs for zero-dependency <tool_call> XML jump-forward
#define MALM_QWEN4_TOK_NL          198u     // "\n"
#define MALM_QWEN4_TOK_LT          27u      // "<"
#define MALM_QWEN4_TOK_GT          29u      // ">"
#define MALM_QWEN4_TOK_LT_SLASH    510u     // "</"
#define MALM_QWEN4_TOK_FUNCTION    1628u    // "function"
#define MALM_QWEN4_TOK_PARAM       15704u   // "parameter"
#define MALM_QWEN4_TOK_IM_START    248045u  // "<|im_start|>"
#define MALM_QWEN4_TOK_IM_END      248046u  // "<|im_end|>"
#define MALM_QWEN4_TOK_TC_START    248058u  // "<tool_call>"
#define MALM_QWEN4_TOK_TC_END      248059u  // "</tool_call>"
#define MALM_QWEN4_TOK_THINK_START 248068u  // "<think>"
#define MALM_QWEN4_TOK_THINK_END   248069u  // "</think>"

#define MALM_TJ_MAX_TOOLS          32u
#define MALM_TJ_MAX_PARAMS         16u
#define MALM_TJ_MAX_TOKS           12u
#define MALM_TJ_SCAN_LIMIT         2048u

typedef struct {
    uint32_t len;
    uint32_t toks[MALM_TJ_MAX_TOKS]; // exact BPE tokens between "<parameter" and ">" (includes "=" or "=name")
} MalmToolJumpParam;

typedef struct {
    uint32_t fn_len;
    uint32_t fn_toks[MALM_TJ_MAX_TOKS]; // exact BPE tokens between "<function" and ">" (includes "=" or "=name")
    uint32_t n_params;
    uint32_t n_required; // first n_required params in `params` are required by schema
    MalmToolJumpParam params[MALM_TJ_MAX_PARAMS];
} MalmToolJumpTool;

typedef struct {
    uint32_t N;
    uint32_t is_branched;
    uint32_t tokens[8];
    int32_t  parent[8];
    uint32_t depth[8];
    uint32_t anc_mask[8];
    uint32_t gdn_restore[8];
    uint32_t gdn_save[8];
} MalmSpecTree;

typedef struct {
    uint32_t B;
    uint32_t pos0;
    uint32_t pend_B;
    uint32_t pad0;
    int32_t  parent[8];
    uint32_t depth[8];
    uint32_t anc_mask[8];
    uint32_t gdn_restore[8];
    uint32_t gdn_save[8];
} MalmTreeMeta;

typedef struct {
    uint32_t n_emitted;
    uint32_t pos0;
    uint32_t max_ctx;
    uint32_t pad0;
    uint32_t win_nodes[8];
} MalmTreePath;

typedef struct {
    uint32_t B;
    uint32_t pos0;
    uint32_t n_splits;
    uint32_t flags;
    uint32_t tail_mask[8];
} MalmSharedVerifyParams;

typedef struct {
    uint32_t n_tools;
    MalmToolJumpTool tools[MALM_TJ_MAX_TOOLS];
} MalmToolJumpSchema;

typedef MalmPrefixSnapshot MalmPrefixSlot;

typedef struct {
    id<MTLDevice> __unsafe_unretained device;
    id<MTLCommandQueue> __unsafe_unretained queue;
} MalmMetalCtxView;

typedef struct {
    id<MTLSharedEvent> __unsafe_unretained event;
    uint64_t value;
} PleSignalCtx;

static void ple_signal_cb(void *arg) {
    PleSignalCtx *sc = (PleSignalCtx *)arg;
    sc->event.signaledValue = sc->value;
}

typedef struct {
    float score;
    uint32_t blk;
} ScoreIdx;

static int cmp_score_desc(const void *a, const void *b) {
    float sa = ((const ScoreIdx *)a)->score;
    float sb = ((const ScoreIdx *)b)->score;
    return (sb > sa) - (sb < sa);
}

static int cmp_u32_asc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

@interface MalmQwen4Engine : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    uint64_t lib_hash;

    // B=1 fast decode pipelines
    id<MTLComputePipelineState> p_embed_q5k;
    id<MTLComputePipelineState> p_gemv_f32;
    id<MTLComputePipelineState> p_gemv_bf16;
    id<MTLComputePipelineState> p_gemv_q8_0;
    id<MTLComputePipelineState> p_gemv_q8_0_small;
    id<MTLComputePipelineState> p_gemv_q4_k;
    id<MTLComputePipelineState> p_gemv_q5_k;
    id<MTLComputePipelineState> p_gemv_q6_k;
    id<MTLComputePipelineState> p_hc_rmsnorm;
    id<MTLComputePipelineState> p_hc_down_silu_q8;
    id<MTLComputePipelineState> p_hc_up_collapse_q6k;
    id<MTLComputePipelineState> p_hc_silu_inj;
    id<MTLComputePipelineState> p_hc_collapse;
    id<MTLComputePipelineState> p_hc_combine;
    id<MTLComputePipelineState> p_hc_combine_rmsnorm;
    id<MTLComputePipelineState> p_ffn_shexp_comb_norm;
    id<MTLComputePipelineState> p_ple_gate_norm;
    id<MTLComputePipelineState> p_ple_conv_inj;
    id<MTLComputePipelineState> p_gdn_conv1d;
    id<MTLComputePipelineState> p_gdn_recur;
    id<MTLComputePipelineState> p_gdn_recur_bf16;
    id<MTLComputePipelineState> p_gdn_gate_norm;
    id<MTLComputePipelineState> p_qsa_qknorm_rope;
    id<MTLComputePipelineState> p_qsa_attn_dense;
    id<MTLComputePipelineState> p_moe_router;
    id<MTLComputePipelineState> p_moe_gate_up_iq4xs;
    id<MTLComputePipelineState> p_moe_down_q4k;
    id<MTLComputePipelineState> p_shexp_gate_up_q8;
    id<MTLComputePipelineState> p_swiglu;
    id<MTLComputePipelineState> p_add_shexp;
    id<MTLComputePipelineState> p_argmax1;
    id<MTLComputePipelineState> p_argmax2;

    // Batched (B >= 1) + blk.40 MTP + QSA Indexer pipelines
    id<MTLComputePipelineState> p_embed_q5k_b;
    id<MTLComputePipelineState> p_gemm_f32_b;
    id<MTLComputePipelineState> p_gemm_bf16_b;
    id<MTLComputePipelineState> p_gemm_q8_0_b;
    id<MTLComputePipelineState> p_gemm_q4_k_b;
    id<MTLComputePipelineState> p_gemm_q5_k_b;
    id<MTLComputePipelineState> p_gemm_q6_k_b;
    id<MTLComputePipelineState> p_gemm_q6_k_b5;
    id<MTLComputePipelineState> p_gemm_f32_sg32;
    id<MTLComputePipelineState> p_gemm_q8_0_sg32;
    id<MTLComputePipelineState> p_gemm_q4_k_sg32;
    id<MTLComputePipelineState> p_gemm_q5_k_sg32;
    id<MTLComputePipelineState> p_gemm_q6_k_sg32;
    id<MTLComputePipelineState> p_gemm_q8_0_sg64;
    id<MTLComputePipelineState> p_gemm_q4_k_sg64;
    id<MTLComputePipelineState> p_gemm_q5_k_sg64;
    id<MTLComputePipelineState> p_gemm_q6_k_sg64;
    id<MTLComputePipelineState> p_gemm_q8_0_sg8;
    id<MTLComputePipelineState> p_gemm_q5_k_sg8;
    id<MTLComputePipelineState> p_gemm_q6_k_sg8;
    id<MTLComputePipelineState> p_hc_silu_inj_b;
    id<MTLComputePipelineState> p_hc_down_silu_q8_b;
    id<MTLComputePipelineState> p_hc_up_collapse_q6k_b;
    id<MTLComputePipelineState> p_hc_collapse_b;
    id<MTLComputePipelineState> p_shexp_gate_up_q8_b;
    id<MTLComputePipelineState> p_hc_rmsnorm_b;
    id<MTLComputePipelineState> p_hc_combine_rmsnorm_b;
    id<MTLComputePipelineState> p_ffn_shexp_comb_norm_b;
    id<MTLComputePipelineState> p_ple_gate_norm_b;
    id<MTLComputePipelineState> p_ple_conv_inj_b;
    id<MTLComputePipelineState> p_gdn_conv1d_b;
    id<MTLComputePipelineState> p_gdn_conv1d_par_b;
    id<MTLComputePipelineState> p_gdn_recur_b;
    id<MTLComputePipelineState> p_gdn_recur_b_bf16;
    id<MTLComputePipelineState> p_gdn_gate_norm_b;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_b;
    id<MTLComputePipelineState> p_qsa_attn_causal_b;
    id<MTLComputePipelineState> p_moe_router_b;
    id<MTLComputePipelineState> p_moe_gate_up_iq4xs_b;
    id<MTLComputePipelineState> p_moe_down_q4k_b;
    id<MTLComputePipelineState> p_moe_group_exp;
    id<MTLComputePipelineState> p_moe_gate_up_iq4xs_g;
    id<MTLComputePipelineState> p_moe_down_q4k_g;
    id<MTLComputePipelineState> p_moe_group_b256;
    id<MTLComputePipelineState> p_moe_gate_up_iq4xs_sg8_g;
    id<MTLComputePipelineState> p_moe_down_q4k_noat_g;
    id<MTLComputePipelineState> p_moe_down_q4k_sg16_h16_g;
    id<MTLComputePipelineState> p_moe_down_q4k_sg32_u4_g;
    id<MTLComputePipelineState> p_moe_down_q4k_bm64_g;
    id<MTLComputePipelineState> p_gemm_q5_k_splash_bm32;
    id<MTLComputePipelineState> p_gemm_q8_0_splash_bm32;
    id<MTLComputePipelineState> p_gemm_q6_k_splash_bm32;
    id<MTLComputePipelineState> p_gemm_bf16_splash_bm32;
    id<MTLComputePipelineState> p_gemm_f32_splash_bm32;
    id<MTLComputePipelineState> p_ane_stage_x;
    id<MTLComputePipelineState> p_ane_stage_w_q5k;
    id<MTLComputePipelineState> p_ane_stage_w_q8_qsa_g;
    id<MTLComputePipelineState> p_gdn_conv1d_par_s8192;
    id<MTLComputePipelineState> p_gdn_conv1d_tail_s8192;
    id<MTLComputePipelineState> p_gdn_gate_norm_ane_b;
    id<MTLComputePipelineState> p_ane_y_f16_T_to_f32;
    MalmAneState ane;
    id<MTLComputePipelineState> p_moe_reduce_top8_b;
    id<MTLComputePipelineState> p_zero_f32;
    id<MTLComputePipelineState> p_argmax1_b;
    id<MTLComputePipelineState> p_argmax2_b;

    id<MTLComputePipelineState> p_mtp_embed_hnorm;
    id<MTLComputePipelineState> p_mtp_embed_hnorm_b;
    id<MTLComputePipelineState> p_moe_gate_up_q5k;
    id<MTLComputePipelineState> p_moe_down_q5k;
    id<MTLComputePipelineState> p_repack_q4_0_draft;
    id<MTLComputePipelineState> p_gemv_q4_0_soa;

    id<MTLComputePipelineState> p_qsa_idx_qk_b;
    id<MTLComputePipelineState> p_qsa_idx_pool;
    id<MTLComputePipelineState> p_qsa_idx_score;
    id<MTLComputePipelineState> p_qsa_idx_score_mma;
    id<MTLComputePipelineState> p_qsa_idx_topk512;
    id<MTLComputePipelineState> p_qsa_attn_sparse_b;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_b;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_sk;
    id<MTLComputePipelineState> p_qsa_attn_causal_gqa8_b;
    id<MTLComputePipelineState> p_qsa_attn_causal_gqa8_sk;
    id<MTLComputePipelineState> p_qsa_attn_splitk_red;

    // Sprint M: Q8_0 Quantized QSA KV pipelines (aligned separate scale arrays)
    id<MTLComputePipelineState> p_qsa_qknorm_rope_q8;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_dense_q8;
    id<MTLComputePipelineState> p_qsa_attn_causal_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_sparse_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_sk_q8;
    id<MTLComputePipelineState> p_qsa_attn_causal_gqa8_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_causal_gqa8_sk_q8;

    // Sprint M: 64-TG cooperative fused MoE router pipelines
    id<MTLComputePipelineState> p_moe_router_gemv_b;
    id<MTLComputePipelineState> p_moe_router_gemv_bf16_b;
    id<MTLComputePipelineState> p_moe_router_gemv_q8_b;

    // Sprint M: Certified Two-Stage Exact 248K LM Head pipelines
    id<MTLComputePipelineState> p_repack_q4_0_full;
    id<MTLComputePipelineState> p_gemm_q4_0_b3;
    id<MTLComputePipelineState> p_gemm_q4_0_sg8;
    id<MTLComputePipelineState> p_cert_xnorm;
    id<MTLComputePipelineState> p_cert_lb_top4;
    id<MTLComputePipelineState> p_cert_collect;
    id<MTLComputePipelineState> p_cert_prep_ind;
    id<MTLComputePipelineState> p_cert_q6k_surv;
    id<MTLComputePipelineState> p_cert_q6k_fall;
    id<MTLComputePipelineState> p_cert_final_arg;

    id<MTLBuffer> slabs[16];
    uint64_t n_slabs;
    MalmTensorRef refs[MALM_TOTAL_TENSOR_SLOTS];
    uint32_t has_mtp;
    uint32_t has_indexer;

    // Trunk activation scratch (sized for MALM_MAX_BATCH = 256 tokens)
    id<MTLBuffer> b_tokens_in;
    id<MTLBuffer> b_R;
    id<MTLBuffer> b_xhat;
    id<MTLBuffer> b_hc_u;
    id<MTLBuffer> b_hc_lo;
    id<MTLBuffer> b_hc_inj;
    id<MTLBuffer> b_hc_g;
    id<MTLBuffer> b_cur;
    id<MTLBuffer> b_sub_out;

    id<MTLBuffer> b_emb_ple;
    id<MTLBuffer> b_emb_ple_alt;    // Double-buffered next-chunk Engram prefetch (4 MiB -> 0 ms NVMe stall on chunks 1..N!)
    id<MTLBuffer> b_ple_K;
    id<MTLBuffer> b_ple_V;
    id<MTLBuffer> b_ple_G;
    id<MTLBuffer> b_ple_Ghat;
    id<MTLBuffer> b_ple_hist;
    id<MTLBuffer> b_ple_hist_ckpt;

    id<MTLBuffer> b_qkvz;
    id<MTLBuffer> b_qkv_conv;
    id<MTLBuffer> b_beta_alpha;
    id<MTLBuffer> b_gdn_o;
    id<MTLBuffer> b_gdn_y;
    id<MTLBuffer> b_gdn_S;          // Single 30 MiB BF16 (or 60 MiB FP32) state + lazy deferred tape folding!
    id<MTLBuffer> b_gdn_cstate;
    id<MTLBuffer> b_gdn_cstate_ckpt;
    uint32_t gdn_bf16;              // 1 = BF16 state + lazy deferred tape folding (2x smaller, 0 post GDN replay!)
    uint32_t gdn_tape_pending;      // 0..MALM_MAX_SPEC_M accepted tokens in *_alt tape awaiting fold into b_gdn_S!

    // Speculative verify per-GDN-layer replay buffers (30 layers x MALM_MAX_SPEC_M=8 tokens, double-buffered for lazy fold!)
    id<MTLBuffer> b_spec_qkvz;          // [30, 8, 12288]
    id<MTLBuffer> b_spec_qkv_conv;      // [30, 8, 8192]
    id<MTLBuffer> b_spec_beta_alpha;    // [30, 8, 64]
    id<MTLBuffer> b_spec_qkv_conv_alt;  // [30, 8, 8192] previous step's pending tape for lazy fold
    id<MTLBuffer> b_spec_beta_alpha_alt;// [30, 8, 64]   previous step's pending tape for lazy fold

    // QSA buffers + KV cache (10 trunk layers + 1 blk.40 MTP layer = 11)
    id<MTLBuffer> b_Q_full;
    id<MTLBuffer> b_K_raw;
    id<MTLBuffer> b_V_raw;
    id<MTLBuffer> b_Q_rot;
    id<MTLBuffer> b_G_attn;
    id<MTLBuffer> b_attn_o;
    id<MTLBuffer> b_attn_part_o;    // [row * splits + split, 16, 256], aliases b_Q_full
    id<MTLBuffer> b_attn_part_ml;   // [row * splits + split, 16] float2, aliases b_K_raw
    id<MTLBuffer> b_K_cache;        // 10 trunk QSA layers (int8_t in Q8_0, half in FP16)
    id<MTLBuffer> b_V_cache;
    id<MTLBuffer> b_K_scales;       // 10 trunk QSA layers (half[max_ctx, 2, 8] in Q8_0, nil in FP16)
    id<MTLBuffer> b_V_scales;
    id<MTLBuffer> b_mtp_K_cache;    // 1 blk.40 QSA layer
    id<MTLBuffer> b_mtp_V_cache;
    id<MTLBuffer> b_mtp_K_scales;   // 1 blk.40 QSA layer (half[max_ctx, 2, 8] in Q8_0, nil in FP16)
    id<MTLBuffer> b_mtp_V_scales;
    uint32_t kv_q8;                 // 1 = Q8_0 KV cache (default), 0 = FP16 (MALM_KV_FP16=1)
    uint32_t max_ctx;

    // QSA Lightning Indexer buffers (11 QSA layers: 0..9 trunk, 10 blk.40)
    id<MTLBuffer> b_idx_q_raw;
    id<MTLBuffer> b_idx_k_raw_tmp;
    id<MTLBuffer> b_idx_q_rot;
    id<MTLBuffer> b_idx_k_raw_cache;
    id<MTLBuffer> b_idx_k_pool_cache;
    id<MTLBuffer> b_idx_scores;
    id<MTLBuffer> b_idx_sel_pos;
    id<MTLBuffer> b_idx_sel_len;

    // MoE + Shared Expert scratch
    id<MTLBuffer> b_router_logits;
    id<MTLBuffer> b_router_scratch;
    id<MTLBuffer> b_top_ids;
    id<MTLBuffer> b_top_w;
    id<MTLBuffer> b_moe_exp_pairs;
    id<MTLBuffer> b_moe_exp_cnt;
    id<MTLBuffer> b_moe_active_exps;
    id<MTLBuffer> b_moe_active_cnt;
    id<MTLBuffer> b_moe_h;
    id<MTLBuffer> b_moe_h_down;
    id<MTLBuffer> b_shexp_g;
    id<MTLBuffer> b_shexp_u;
    id<MTLBuffer> b_shexp_h;
    id<MTLBuffer> b_shexp_y;

    // Logits & Argmax scratch (sized for MALM_MAX_SPEC_M = 8)
    id<MTLBuffer> b_logits;
    id<MTLBuffer> b_arg_val;
    id<MTLBuffer> b_arg_idx;
    id<MTLBuffer> b_out_tok;

    // Embedded blk.40 MTP state
    id<MTLBuffer> b_mtp_h_pending;  // [8192]
    id<MTLBuffer> b_mtp_h_next;     // [8192] last accepted trunk row, staged until KV catch-up succeeds
    id<MTLBuffer> b_mtp_eh_cat;     // [4, 4096]
    id<MTLBuffer> b_mtp_R;          // [8192]
    id<MTLBuffer> b_draft_lm_qs;    // [248320 or MALM_DRAFT_VOCAB, 64] uint4 (shared by certified LM + blk.40 draft!)
    id<MTLBuffer> b_draft_lm_sc;    // [248320 or MALM_DRAFT_VOCAB, 64] half
    id<MTLBuffer> b_lm_sketch_err;  // [248320] float certified row error norms e_i
    id<MTLBuffer> b_cert_xnorm;     // [MALM_MAX_SPEC_M] float
    id<MTLBuffer> b_cert_lb_val;    // [MALM_MAX_SPEC_M] float
    id<MTLBuffer> b_cert_lb_idx;    // [MALM_MAX_SPEC_M] uint32_t
    id<MTLBuffer> b_cert_surv_cnt;  // [MALM_MAX_SPEC_M] uint32_t
    id<MTLBuffer> b_cert_surv_ids;  // [MALM_MAX_SPEC_M * MALM_CERT_SURV_CAP] uint32_t
    id<MTLBuffer> b_cert_surv_val;  // [MALM_MAX_SPEC_M * MALM_CERT_SURV_CAP] float
    id<MTLBuffer> b_cert_indirect;  // [8] uint32_t indirect dispatch args
    id            engine_rset;      // id<MTLResidencySet> for engine scratch/draft buffers (macOS 15+)
    uint32_t      use_draft_shortlist;
    uint32_t      use_certified_lm;
    uint32_t      mtp_ready;
    uint32_t      last_cb_error;
    uint64_t      mtp_drafted;
    uint64_t      mtp_accepted;

    // Zero-dependency Qwen4 <tool_call> structural jump-forward drafter state & telemetry
    MalmToolJumpSchema tool_hints;
    uint64_t      tool_jump_rounds;
    uint64_t      tool_jump_drafted;
    uint64_t      tool_jump_accepted;

    // Multi-session LRU prefix cache (pageable CPU RAM, 0 MiB Metal GPU wired!)
    uint32_t      *live_tokens;      // [max_ctx]
    uint32_t       live_len;
    uint64_t       live_img_sig;     // 0 for text-only; FNV-1a of image spans for multimodal
    MalmPrefixSlot prefix_slots[MALM_PREFIX_SLOTS];
    uint64_t       prefix_lru_tick;
    size_t         prefix_cache_bytes;
    uint64_t       prefix_hits;
    uint64_t       prefix_tokens_saved;
    uint64_t       prefix_delta_saves;
    uint64_t       prefix_kv_bytes_copied;

    // O(1) Dynamic Suffix Automaton (SAM-Decoding) + Bigram Token Recycling
    MalmSam          sam;
    MalmTokenRecycle recycle;
    uint64_t         sam_hits;
    uint64_t         recycle_drafted;
    uint64_t         recycle_accepted;

    // Sampling state (temperature <= 0 -> exact greedy argmax)
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint64_t rng_state;

    MalmEngramPager *engram;
    id<MTLSharedEvent> ple_event;
    uint64_t ple_event_val;
    PleSignalCtx sig_ctx;

    // Sprint O: Native Metal 3.1 Qwen4-35B-A3B-DSpine2-b8 Drafter state & trunk taps
    uint32_t      has_dspine2;
    uint32_t      dsp_taps_enabled;   // 1 when DSpine2 active (or white-box tap tests)
    uint32_t      dsp_taps_ready;     // 1 once committed trunk taps are populated
    uint32_t      dsp_bnd_valid;      // committed token count `a` for bnd_x[0..1]
    uint32_t      dsp_in_verify;      // 1 during save_spec_replay trunk verify pass
    uint32_t      dspine_slab_idx;    // slot in slabs[16] holding dspine_slab
    id<MTLBuffer> dspine_slab;
    MalmTensorRef dspine_refs[MALM_DSPINE_TOTAL_SLOTS];
    float         dsp_fusion_probs[5][6];
    float         dsp_bridge_beta[2];
    float         dsp_bridge_read_sc[2];
    float         dsp_bridge_write_sc[2];

    id<MTLBuffer> b_dsp_h_prev;
    id<MTLBuffer> b_dsp_h_stage;
    id<MTLBuffer> b_dsp_aux_prev;
    id<MTLBuffer> b_dsp_aux_stage;
    id<MTLBuffer> b_dsp_bnd_x;
    id<MTLBuffer> b_dsp_bnd_stage;
    id<MTLBuffer> b_dsp_sel_pos;
    id<MTLBuffer> b_dsp_sel_len;
    id<MTLBuffer> b_dsp_idx_scores_stage;

    id<MTLBuffer> b_dsp_emb_core;
    id<MTLBuffer> b_dsp_lm_core;
    id<MTLBuffer> b_dsp_raw_e;
    id<MTLBuffer> b_dsp_anc_rms;
    id<MTLBuffer> b_dsp_aux_cat;
    id<MTLBuffer> b_dsp_taps6;
    id<MTLBuffer> b_dsp_aux_lat;
    id<MTLBuffer> b_dsp_h_fused;
    id<MTLBuffer> b_dsp_eh_cat;
    id<MTLBuffer> b_dsp_eh_cat2;
    id<MTLBuffer> b_dsp_mtp_delta;
    id<MTLBuffer> b_dsp_si_lat;
    id<MTLBuffer> b_dsp_base_ctx;
    id<MTLBuffer> b_dsp_ctx5;
    id<MTLBuffer> b_dsp_ctx_delta;
    id<MTLBuffer> b_dsp_h;
    id<MTLBuffer> b_dsp_hn;
    id<MTLBuffer> b_dsp_hn_conv;
    id<MTLBuffer> b_dsp_conv_k;
    id<MTLBuffer> b_dsp_qsa_qg;
    id<MTLBuffer> b_dsp_qsa_q;
    id<MTLBuffer> b_dsp_qsa_g;
    id<MTLBuffer> b_dsp_qsa_k;
    id<MTLBuffer> b_dsp_qsa_k_blk;
    id<MTLBuffer> b_dsp_qsa_v;
    id<MTLBuffer> b_dsp_qsa_o;
    id<MTLBuffer> b_dsp_ao;
    id<MTLBuffer> b_dsp_adapt_lat;
    id<MTLBuffer> b_dsp_adapt_out;
    id<MTLBuffer> b_dsp_gdn_q;
    id<MTLBuffer> b_dsp_gdn_q_bnd;
    id<MTLBuffer> b_dsp_gdn_kv;
    id<MTLBuffer> b_dsp_gdn_kv_bnd;
    id<MTLBuffer> b_dsp_gdn_z;
    id<MTLBuffer> b_dsp_gdn_a;
    id<MTLBuffer> b_dsp_gdn_b;
    id<MTLBuffer> b_dsp_gdn_q_prep;
    id<MTLBuffer> b_dsp_gdn_k_prep;
    id<MTLBuffer> b_dsp_gdn_v_prep;
    id<MTLBuffer> b_dsp_gdn_g;
    id<MTLBuffer> b_dsp_gdn_beta;
    id<MTLBuffer> b_dsp_gdn_og;
    id<MTLBuffer> b_dsp_gdn_out;
    id<MTLBuffer> b_dsp_mlp_g;
    id<MTLBuffer> b_dsp_mlp_u;
    id<MTLBuffer> b_dsp_mlp_o;
    id<MTLBuffer> b_dsp_br_hq;
    id<MTLBuffer> b_dsp_br_g;
    id<MTLBuffer> b_dsp_br_d;
    id<MTLBuffer> b_dsp_br_u;
    id<MTLBuffer> b_dsp_br_logits;
    id<MTLBuffer> b_dsp_br_ein;
    id<MTLBuffer> b_dsp_br_sn;
    id<MTLBuffer> b_dsp_br_en;
    id<MTLBuffer> b_dsp_br_q;
    id<MTLBuffer> b_dsp_br_k;
    id<MTLBuffer> b_dsp_br_v;
    id<MTLBuffer> b_dsp_br_u_sp;
    id<MTLBuffer> b_dsp_br_delta;
    id<MTLBuffer> b_dsp_h_raw;
    id<MTLBuffer> b_dsp_h_tail;
    id<MTLBuffer> b_dsp_cand_tmp_ids;
    id<MTLBuffer> b_dsp_cand_tmp_val;
    id<MTLBuffer> b_dsp_cand_ids;
    id<MTLBuffer> b_dsp_tail_e;
    id<MTLBuffer> b_dsp_tail_g;
    id<MTLBuffer> b_dsp_tail_u;
    id<MTLBuffer> b_dsp_tail_x;
    id<MTLBuffer> b_dsp_tail_scores;
    id<MTLBuffer> b_dsp_tail_toks;
    id<MTLBuffer> b_dsp_tail_conf;

    id<MTLComputePipelineState> p_gemm_q4_k_sg8;
    id<MTLComputePipelineState> p_dsp_extract_core8k;
    id<MTLComputePipelineState> p_dsp_embed_q5k_row;
    id<MTLComputePipelineState> p_dsp_rmsnorm;
    id<MTLComputePipelineState> p_dsp_add_gate_scale;
    id<MTLComputePipelineState> p_dsp_silu_inplace;
    id<MTLComputePipelineState> p_dsp_slot_init_up_q4_k;
    id<MTLComputePipelineState> p_dsp_ctx_combine;
    id<MTLComputePipelineState> p_dsp_dflash_conv2;
    id<MTLComputePipelineState> p_dsp_qsa_qk_prep;
    id<MTLComputePipelineState> p_dsp_qsa_attn_joint_fp16;
    id<MTLComputePipelineState> p_dsp_qsa_attn_joint_q8;
    id<MTLComputePipelineState> p_dsp_qsa_attn_joint_splitk_fp16;
    id<MTLComputePipelineState> p_dsp_qsa_attn_joint_splitk_q8;
    id<MTLComputePipelineState> p_dsp_qsa_sel_wloc;
    id<MTLComputePipelineState> p_dsp_gdn_conv4_prep;
    id<MTLComputePipelineState> p_dsp_gdn_wy7_gate_norm;
    id<MTLComputePipelineState> p_dsp_bridge_top16_gather;
    id<MTLComputePipelineState> p_dsp_bridge_alibi_spine;
    id<MTLComputePipelineState> p_dsp_bridge_rms_writeback;
    id<MTLComputePipelineState> p_dsp_shortlist_stage1;
    id<MTLComputePipelineState> p_dsp_shortlist_stage2;
    id<MTLComputePipelineState> p_dsp_tail_q6k_gather_dot;
    id<MTLComputePipelineState> p_dsp_tail_argmax_conf;
    id<MTLComputePipelineState> p_dsp_copy_f32;

    // Sprint P: Native Metal 3.1 Vision Encoder (mmproj-F16.gguf) + 3D IMROPE state
    uint64_t       vision_handle;
    int32_t        rope_pos_delta;       // current (rope_pos - kv_pos) after images (0 for text-only)
    uint32_t       mrope_active;         // 1 during multimodal prefill chunk
    uint32_t       img_override_active;  // 1 when current chunk contains >= 1 image token
    id<MTLBuffer>  b_img_embd;           // [MALM_MAX_BATCH, 2048] FP32
    id<MTLBuffer>  b_img_is_img;         // [MALM_MAX_BATCH] uint8_t
    id<MTLBuffer>  b_mrope_pos;          // [MALM_MAX_BATCH] int4 (pos_t, pos_h, pos_w, kv_pos)
    id<MTLBuffer>  b_mrope_blk_pos;      // [MALM_MAX_BATCH / 4 + 2] int4 for QSA indexer pooling
    id<MTLComputePipelineState> p_embed_override_hc4_b;
    id<MTLComputePipelineState> p_mtp_override_eh_cat_b;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_mrope_b;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_mrope_b_q8;
    id<MTLComputePipelineState> p_qsa_idx_qk_mrope_b;
    id<MTLComputePipelineState> p_qsa_idx_pool_mrope;

    // Sprint Q1: Cached environment toggles (eliminates per-step getenv() linear scans!)
    int32_t        env_mtp_k_override;   // -1 = unset, >= 0 = cap
    float          env_mtp_margin;
    uint32_t       env_no_tool_jump;
    uint32_t       env_no_pld;
    uint32_t       env_sam_min_len;
    uint32_t       env_allow_recycle;
    uint32_t       env_recycle_min_hits;
    uint32_t       env_recycle_max;
    uint32_t       env_spec_profile;
    uint32_t       env_gpu_time;
    uint32_t       env_debug;

    // Sprint Q3: Native Metal 3.1 DFlash2 Parallel Block Diffusion Drafter
    uint32_t       has_dflash2;
    uint32_t       dflash_slab_idx;
    id<MTLBuffer>  dflash_slab;
    MalmTensorRef  dflash_refs[MALM_DFLASH2_TOTAL_SLOTS];
    uint32_t       df_ring_len;
    uint32_t       df_pend_pos0;
    uint32_t       df_pend_count;
    id<MTLBuffer>  b_df_tap;
    id<MTLBuffer>  b_df_hc0;
    id<MTLBuffer>  b_df_hc;
    id<MTLBuffer>  b_df_kraw;
    id<MTLBuffer>  b_df_vraw;
    id<MTLBuffer>  b_df_K_ring;
    id<MTLBuffer>  b_df_V_ring;
    id<MTLBuffer>  b_df_h;
    id<MTLBuffer>  b_df_xn;
    id<MTLBuffer>  b_df_dyn;
    id<MTLBuffer>  b_df_c0;
    id<MTLBuffer>  b_df_Q;
    id<MTLBuffer>  b_df_Qrot;
    id<MTLBuffer>  b_df_Kblk;
    id<MTLBuffer>  b_df_ao;
    id<MTLBuffer>  b_df_oout;
    id<MTLBuffer>  b_df_gate;
    id<MTLBuffer>  b_df_up;
    id<MTLBuffer>  b_df_hmlp;
    id<MTLBuffer>  b_df_hfin;
    id<MTLBuffer>  b_df_selh;
    id<MTLBuffer>  b_df_logits;
    id<MTLBuffer>  b_df_part_val;
    id<MTLBuffer>  b_df_part_idx;
    id<MTLBuffer>  b_df_out_toks;
    id<MTLComputePipelineState> p_df_tap_copy;
    id<MTLComputePipelineState> p_df_rmsnorm;
    id<MTLComputePipelineState> p_df_kv_ring;
    id<MTLComputePipelineState> p_df_embed_q5k;
    id<MTLComputePipelineState> p_df_dyn_conv;
    id<MTLComputePipelineState> p_df_qk_rope;
    id<MTLComputePipelineState> p_df_gqa_attn;
    id<MTLComputePipelineState> p_df_lm_narrow;
    id<MTLComputePipelineState> p_df_topk1;
    id<MTLComputePipelineState> p_df_sel_walk;
    id<MTLComputePipelineState> p_df_sel_tree;
    id<MTLBuffer>               b_df_tree_cand;

    // Sprint R2b: Zero-Extra-RAM Branching Tree Verification (B <= 8)
    uint32_t       env_df2_tree;
    uint32_t       tree_verify_active;
    MalmSpecTree   spec_tree;
    MalmTreeMeta   spec_tree_meta;
    id<MTLComputePipelineState> p_ple_conv_inj_tree;
    id<MTLComputePipelineState> p_ple_hist_adv_path;
    id<MTLComputePipelineState> p_gdn_conv1d_tree;
    id<MTLComputePipelineState> p_gdn_conv1d_adv_all30;
    id<MTLComputePipelineState> p_gdn_recur_tree_bf16;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_tree;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_tree_q8;
    id<MTLComputePipelineState> p_qsa_attn_tree_causal;
    id<MTLComputePipelineState> p_qsa_attn_tree_causal_q8;
    id<MTLComputePipelineState> p_qsa_attn_tree_sparse;
    id<MTLComputePipelineState> p_spec_compact_tree;
    id<MTLComputePipelineState> p_spec_compact_tree_q8;

    // Sprint S: 128K GPU Top-512, Shared-KV Speculative Verify, Exact MMA Sparse Prefill, NVMe Prefix Cache
    id<MTLComputePipelineState> p_qsa_attn_tree_sparse_gqa8;
    id<MTLComputePipelineState> p_qsa_attn_tree_sparse_gqa8_sk;
    id<MTLComputePipelineState> p_qsa_attn_tree_sparse_gqa8_q8;
    id<MTLComputePipelineState> p_qsa_attn_tree_sparse_gqa8_sk_q8;
    id<MTLComputePipelineState> p_qsa_attn_sparse_verify_sh;
    id<MTLComputePipelineState> p_qsa_attn_sparse_verify_sh_sk;
    id<MTLComputePipelineState> p_qsa_attn_sparse_verify_sh_q8;
    id<MTLComputePipelineState> p_qsa_attn_sparse_verify_sh_sk_q8;
    id<MTLComputePipelineState> p_qsa_idx_union_verify;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_mma;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_mma_q8;
    uint32_t                    env_prefill_chunk;
    uint32_t                    env_verify_shared_mode; // 0 = exact union (default), 1 = off, 2 = anchor
    MalmDiskCache              *disk_cache;

    // Sprint T: High-occupancy B=2..8 dense decode, 4-bucket worklist MoE prefill,
    //           WY-32 GDN + fused HC prefill, DFlash2 Split-K, 1-CB MTP, Hybrid Spec Scheduler
    id<MTLComputePipelineState> p_gemm_q5_k_b8_fast;
    id<MTLComputePipelineState> p_gemm_q8_0_b8_fast;
    id<MTLComputePipelineState> p_gemm_q4_k_b8_fast;
    id<MTLComputePipelineState> p_gemm_bf16_b8_fast;
    id<MTLComputePipelineState> p_hc_down_silu_q8_b8_fast;
    id<MTLComputePipelineState> p_hc_up_collapse_q6k_b8_fast;
    id<MTLComputePipelineState> p_shexp_gate_up_q8_b8_fast;
    id<MTLComputePipelineState> p_moe_router_gemv_b8_fast;
    id<MTLComputePipelineState> p_lm_head_q4_0_b8_fast;

    id<MTLComputePipelineState> p_moe_grp_hist;
    id<MTLComputePipelineState> p_moe_grp_scan;
    id<MTLComputePipelineState> p_moe_grp_scat;
    id<MTLComputePipelineState> p_moe_gu_wl_64;
    id<MTLComputePipelineState> p_moe_gu_wl_32;
    id<MTLComputePipelineState> p_moe_gu_wl_16;
    id<MTLComputePipelineState> p_moe_gu_wl_8;
    id<MTLComputePipelineState> p_moe_dn_wl_64;
    id<MTLComputePipelineState> p_moe_dn_wl_32;
    id<MTLComputePipelineState> p_moe_dn_wl_16;
    id<MTLComputePipelineState> p_moe_dn_wl_8;
    id<MTLBuffer>               b_moe_hist_part;   // 32 KiB
    id<MTLBuffer>               b_moe_work_pool;   // 24 KiB
    id<MTLBuffer>               b_moe_indirect;    // 128 B
    uint32_t                    env_no_moe_wl;

    id<MTLComputePipelineState> p_gdn_wy32_prep_hk;
    id<MTLComputePipelineState> p_gdn_recur_wy_bf16;
    id<MTLComputePipelineState> p_hc_up_col_prefill;
    id<MTLComputePipelineState> p_gemm_q8_0_smallm;

    id<MTLComputePipelineState> p_df_gqa_attn_v2_sk;
    id<MTLComputePipelineState> p_df_gqa_attn_v2_red;
    id<MTLComputePipelineState> p_df_lm_narrow_fast;

    id<MTLComputePipelineState> p_mtp_chain_embed;
    id<MTLComputePipelineState> p_mtp_chain_argmax1;
    id<MTLComputePipelineState> p_mtp_chain_argmax_margin;
    id<MTLComputePipelineState> p_mtp_chain_qknorm;
    id<MTLComputePipelineState> p_mtp_chain_qknorm_q8;
    id<MTLComputePipelineState> p_mtp_chain_qsa_dense;
    id<MTLComputePipelineState> p_mtp_chain_qsa_dense_q8;
    id<MTLComputePipelineState> p_mtp_chain_gemv_q4_0_soa;
    id<MTLBuffer>               b_mtp_chain_state; // 80 B shared
    MalmHybridSpecState         hybrid_spec;
    int32_t                     env_mtp_chain;     // -1=auto, 0=multi-CB, 1=1-CB fixed-K
    uint32_t                    env_mtp_chain_k;   // 0=use K_max, else fixed K for 1-CB
}
@end

typedef struct {
    uint32_t n_pairs;
    uint32_t p_stride;
    uint32_t n_parts;
    uint32_t swap_mask;
    uint32_t gu_b[4];
    uint32_t gu_m[4];
    uint32_t dn_b[4];
    uint32_t dn_m[4];
    uint32_t gu_t0_min;
    uint32_t dn_t0_min;
} MalmMoeGroupCfg;

typedef struct {
    uint32_t toks[8];
    float    margins[8];
    uint32_t drafted_k;
    uint32_t stopped;
    uint32_t pad[2];
} MalmMtpChainState;

typedef struct {
    uint32_t step;
    uint32_t k_max;
    uint32_t vocab;
    uint32_t shortlist_base;
    uint32_t spec_base;
    uint32_t slots_per_step;
    float    margin_thresh;
    float    margin_slope;
    uint32_t flags;
    uint32_t pad[3];
} MalmMtpChainArgmaxCfg;

typedef struct {
    uint32_t pos0;
    uint32_t step;
    uint32_t pad[2];
} MalmMtpChainStepParams;

static void free_prefix_slot(MalmPrefixSlot *s) {
    malm_prefix_snapshot_free(s);
}

@implementation MalmQwen4Engine
- (void)dealloc {
    if (disk_cache) {
        malm_disk_cache_free(disk_cache);
        disk_cache = NULL;
    }
    malm_ane_destroy(&ane);
    if (@available(macOS 15.0, *)) {
        if (engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)engine_rset;
            [queue removeResidencySet:rset];
            [rset endResidency];
            engine_rset = nil;
        }
    }
    free(live_tokens);
    malm_sam_free(&sam);
    malm_recycle_free(&recycle);
    for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
        free_prefix_slot(&prefix_slots[i]);
    }
    if (engram) {
        malm_engram_destroy(engram);
        engram = NULL;
    }
    if (vision_handle) {
        malm_vision_destroy(vision_handle);
        vision_handle = 0u;
    }
}
@end

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "malm_qwen4: missing Metal function '%s'\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "malm_qwen4: PSO '%s' failed: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes) {
    // Metal newBufferWithLength on macOS returns kernel-zeroed (ZFOD) pages; keep Tracked so
    // inter-encoder boundaries across encodeWaitForEvent (Layer 0 -> PLE) stay hazard-safe!
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static uint64_t malm_fnv1a64_bytes(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t malm_fnv1a64_str(uint64_t h, const char *s) {
    if (!s) return malm_fnv1a64_bytes(h, "", 1);
    return malm_fnv1a64_bytes(h, s, strlen(s) + 1);
}

static uint64_t malm_fnv1a64_u64(uint64_t h, uint64_t v) {
    return malm_fnv1a64_bytes(h, &v, sizeof(v));
}

static uint64_t malm_hash_file_fingerprint(const char *path) {
    uint64_t h = 14695981039346656037ULL;
    struct stat st;
    if (stat(path, &st) != 0) return 0ULL;
    h = malm_fnv1a64_u64(h, (uint64_t)st.st_size);
    h = malm_fnv1a64_u64(h, (uint64_t)st.st_mtimespec.tv_sec);
    h = malm_fnv1a64_u64(h, (uint64_t)st.st_mtimespec.tv_nsec);
    FILE *f = fopen(path, "rb");
    if (f) {
        uint8_t buf[4096];
        size_t n = fread(buf, 1, sizeof(buf), f);
        if (n > 0) h = malm_fnv1a64_bytes(h, buf, n);
        if (st.st_size > (off_t)sizeof(buf)) {
            if (fseeko(f, st.st_size - (off_t)sizeof(buf), SEEK_SET) == 0) {
                n = fread(buf, 1, sizeof(buf), f);
                if (n > 0) h = malm_fnv1a64_bytes(h, buf, n);
            }
        }
        fclose(f);
    }
    return h;
}

static double malm_engine_now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-6;
}

static id<MTLLibrary> load_kernels_library_ex(id<MTLDevice> dev, uint64_t *lib_hash_out) {
    NSError *err = nil;
    NSMutableArray<NSString *> *libPaths = [NSMutableArray array];
    NSString *resPath = NSBundle.mainBundle.resourcePath;
    if (resPath) [libPaths addObject:[resPath stringByAppendingPathComponent:@"malm.metallib"]];
    // Symlink-safe lookup for CLI invocation (e.g. /opt/homebrew/bin/malm -> Malm.app/Contents/MacOS/malm-engine).
    NSString *exeArg = NSProcessInfo.processInfo.arguments.firstObject;
    if (exeArg.length > 0) {
        NSString *realExe = [exeArg stringByResolvingSymlinksInPath];
        NSString *appRes = [[[realExe stringByDeletingLastPathComponent]
                              stringByDeletingLastPathComponent]
                             stringByAppendingPathComponent:@"Resources/malm.metallib"];
        if (![libPaths containsObject:appRes]) [libPaths addObject:appRes];
    }
    [libPaths addObject:@"target/malm.metallib"];
    [libPaths addObject:@"/Users/helge/code/malm/target/malm.metallib"];
    for (NSString *p in libPaths) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:p]) {
            id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
            if (lib) {
                if (lib_hash_out) *lib_hash_out = malm_hash_file_fingerprint(p.UTF8String);
                return lib;
            }
        }
    }
    NSArray<NSString *> *srcPaths = @[
        @"metal/kernels.metal",
        @"/Users/helge/code/malm/metal/kernels.metal"
    ];
    for (NSString *p in srcPaths) {
        NSString *src = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:nil];
        if (src) {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.mathMode = MTLMathModeFast;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) fprintf(stderr, "malm_qwen4: compile error: %s\n", err.localizedDescription.UTF8String);
            if (lib && lib_hash_out) *lib_hash_out = malm_hash_file_fingerprint(p.UTF8String);
            return lib;
        }
    }
    fprintf(stderr, "malm_qwen4: could not locate target/malm.metallib or metal/kernels.metal\n");
    return nil;
}

static id<MTLLibrary> load_kernels_library(id<MTLDevice> dev) {
    return load_kernels_library_ex(dev, NULL);
}

// Persistent Metal 3.1 MTLBinaryArchive PSO disk cache (~/Library/Caches/malm/pso-archive-<hash>.bin).
// Falls back cleanly to fresh compilation on missing, corrupt, or stale archives.
static NSArray *malm_build_psos_with_archive(
    id<MTLDevice> dev,
    id<MTLLibrary> lib,
    uint64_t lib_hash,
    NSArray<NSString *> *psoNames,
    uint32_t *out_hits,
    uint32_t *out_misses
) {
    double t0 = malm_engine_now_ms();
    NSUInteger nPsos = psoNames.count;
    NSMutableArray *psos = [NSMutableArray arrayWithCapacity:nPsos];
    for (NSUInteger i = 0; i < nPsos; ++i) [psos addObject:[NSNull null]];

    const char *noCacheEnv = getenv("MALM_NO_PSO_CACHE");
    BOOL useArchive = !(noCacheEnv && atoi(noCacheEnv) != 0) && (lib_hash != 0ULL);

    NSString *archivePath = nil;
    NSURL *archiveURL = nil;
    id<MTLBinaryArchive> archive = nil;
    BOOL hadArchive = NO;

    if (useArchive) {
        uint64_t h = 14695981039346656037ULL;
        h = malm_fnv1a64_str(h, "malm-pso-archive-v2-tg32");
        h = malm_fnv1a64_str(h, dev.name.UTF8String);
        h = malm_fnv1a64_str(h, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        h = malm_fnv1a64_u64(h, lib_hash);
        h = malm_fnv1a64_u64(h, (uint64_t)nPsos);
        for (NSString *name in psoNames) {
            h = malm_fnv1a64_str(h, name.UTF8String);
        }

        const char *dirEnv = getenv("MALM_PSO_CACHE_DIR");
        NSString *cacheDir = (dirEnv && dirEnv[0] != '\0')
            ? [NSString stringWithUTF8String:dirEnv]
            : [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/malm"];
        archivePath = [cacheDir stringByAppendingPathComponent:
            [NSString stringWithFormat:@"pso-archive-%016llx.bin", (unsigned long long)h]];
        archiveURL = [NSURL fileURLWithPath:archivePath];

        NSFileManager *fm = [NSFileManager defaultManager];
        if ([fm fileExistsAtPath:archivePath]) {
            MTLBinaryArchiveDescriptor *archDesc = [MTLBinaryArchiveDescriptor new];
            archDesc.url = archiveURL;
            NSError *archErr = nil;
            archive = [dev newBinaryArchiveWithDescriptor:archDesc error:&archErr];
            if (archive) {
                hadArchive = YES;
            } else {
                // Corrupt or incompatible archive (e.g. macOS/driver change): remove & rebuild cleanly.
                [fm removeItemAtPath:archivePath error:nil];
            }
        }
        if (!archive) {
            MTLBinaryArchiveDescriptor *emptyDesc = [MTLBinaryArchiveDescriptor new];
            emptyDesc.url = nil;
            NSError *emptyErr = nil;
            archive = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&emptyErr];
        }
    }

    NSMutableArray<MTLComputePipelineDescriptor *> *missedDescs = [NSMutableArray array];
    __block uint32_t hits = 0u, misses = 0u;
    NSArray<id<MTLBinaryArchive>> *archiveList = archive ? @[archive] : nil;

    dispatch_apply((size_t)nPsos, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
        @autoreleasepool {
            NSString *name = psoNames[idx];
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                fprintf(stderr, "malm_qwen4: missing Metal function '%s'\n", name.UTF8String);
                return;
            }
            id<MTLComputePipelineState> p = nil;
            NSError *err = nil;
            if (archive) {
                MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = fn;
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                desc.binaryArchives = archiveList;
                if (hadArchive) {
                    p = [dev newComputePipelineStateWithDescriptor:desc
                                                           options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                        reflection:nil
                                                             error:&err];
                }
                if (p) {
                    @synchronized(psos) { psos[idx] = p; hits++; }
                } else {
                    err = nil;
                    p = [dev newComputePipelineStateWithDescriptor:desc
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&err];
                    if (!p) {
                        fprintf(stderr, "malm_qwen4: PSO '%s' failed: %s\n",
                                name.UTF8String, err.localizedDescription.UTF8String);
                    } else {
                        @synchronized(psos) {
                            psos[idx] = p;
                            misses++;
                            [missedDescs addObject:desc];
                        }
                    }
                }
            } else {
                p = [dev newComputePipelineStateWithFunction:fn error:&err];
                if (!p) {
                    fprintf(stderr, "malm_qwen4: PSO '%s' failed: %s\n",
                            name.UTF8String, err.localizedDescription.UTF8String);
                } else {
                    @synchronized(psos) { psos[idx] = p; misses++; }
                }
            }
        }
    });

    // Populate and atomically serialize the binary archive if any PSOs were newly compiled.
    if (archive && archivePath && missedDescs.count > 0) {
        NSUInteger added = 0;
        for (MTLComputePipelineDescriptor *desc in missedDescs) {
            NSError *addErr = nil;
            if ([archive addComputePipelineFunctionsWithDescriptor:desc error:&addErr]) {
                added++;
            }
        }
        if (added > 0) {
            NSString *cacheDir = [archivePath stringByDeletingLastPathComponent];
            [[NSFileManager defaultManager] createDirectoryAtPath:cacheDir
                                      withIntermediateDirectories:YES
                                                       attributes:nil
                                                            error:nil];
            NSString *tmpPath = [archivePath stringByAppendingFormat:@".tmp.%d.%llu",
                                 (int)getpid(), (unsigned long long)mach_absolute_time()];
            NSURL *tmpURL = [NSURL fileURLWithPath:tmpPath];
            NSError *serErr = nil;
            if ([archive serializeToURL:tmpURL error:&serErr]) {
                if (rename(tmpPath.UTF8String, archivePath.UTF8String) != 0) {
                    unlink(tmpPath.UTF8String);
                }
            } else {
                unlink(tmpPath.UTF8String);
            }
        }
    }

    if (out_hits) *out_hits = hits;
    if (out_misses) *out_misses = misses;
    if (getenv("MALM_PSO_DEBUG")) {
        double dt = malm_engine_now_ms() - t0;
        fprintf(stderr, "[PSO-CACHE] %s hits=%u misses=%u time=%.2f ms path=%s\n",
                hadArchive ? (misses == 0 ? "WARM" : "PARTIAL") : (useArchive ? "COLD" : "DISABLED"),
                hits, misses, dt, archivePath ? archivePath.UTF8String : "(none)");
    }
    return psos;
}

static inline void enc_barrier(id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline id<MTLComputePipelineState> fused_router_pso(MalmQwen4Engine *e, MalmTensorRef wref) {
    if (!e->b_router_scratch) return nil;
    switch (wref.elem_type) {
        case 0:  return e->p_moe_router_gemv_b;
        case 30: return e->p_moe_router_gemv_bf16_b;
        case 8:  return e->p_moe_router_gemv_q8_b;
        default: return nil;
    }
}

static inline void encode_moe_router_fused(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    __unsafe_unretained id<MTLComputePipelineState> pso,
    MalmTensorRef wref,
    uint32_t B
) {
    if (wref.elem_type == 0u && B >= 2u && B <= 8u && e->p_moe_router_gemv_b8_fast) {
        [enc setComputePipelineState:e->p_moe_router_gemv_b8_fast];
        [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
        [enc setBuffer:e->b_cur            offset:0 atIndex:1];
        [enc setBuffer:e->b_router_scratch offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids        offset:0 atIndex:3];
        [enc setBuffer:e->b_top_w          offset:0 atIndex:4];
        [enc setBytes:&B length:sizeof(B) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        return;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
    [enc setBuffer:e->b_cur            offset:0 atIndex:1];
    [enc setBuffer:e->b_router_scratch offset:0 atIndex:2];
    [enc setBuffer:e->b_top_ids        offset:0 atIndex:3];
    [enc setBuffer:e->b_top_w          offset:0 atIndex:4];
    [enc setBytes:&B length:sizeof(B) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// ============================================================================
// B=1 Fast Decode Encoders (Sprint C — 69.3 tok/s baseline!)
// ============================================================================

static inline void encode_gemv(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    MalmTensorRef wref,
    __unsafe_unretained id<MTLBuffer> x, uint64_t x_off,
    __unsafe_unretained id<MTLBuffer> y, uint64_t y_off,
    uint32_t K, uint32_t M
) {
    __unsafe_unretained id<MTLComputePipelineState> pso = nil;
    uint32_t rows_per_tg = 4u, tg_threads = 128u;
    switch (wref.elem_type) {
        case 0:  pso = e->p_gemv_f32;  rows_per_tg = 2u; tg_threads = 64u;  break;
        case 8:
            if (M <= 4096u && e->p_gemv_q8_0_small) {
                pso = e->p_gemv_q8_0_small; rows_per_tg = 4u; tg_threads = 64u;
            } else {
                pso = e->p_gemv_q8_0;       rows_per_tg = 16u; tg_threads = 128u;
            }
            break;
        case 12: pso = e->p_gemv_q4_k; rows_per_tg = 4u; tg_threads = 64u;  break;
        case 13: pso = e->p_gemv_q5_k; rows_per_tg = 4u; tg_threads = 64u;  break;
        case 14: pso = e->p_gemv_q6_k; rows_per_tg = 8u; tg_threads = 128u; break;
        case 30: pso = e->p_gemv_bf16; rows_per_tg = 4u; tg_threads = 128u; break;
        default:
            fprintf(stderr, "malm_qwen4: unsupported GEMV elem_type %u\n", wref.elem_type);
            return;
    }
    uint32_t dims[2] = { K, M };
    uint32_t n_tg = (M + rows_per_tg - 1u) / rows_per_tg;
    [enc setComputePipelineState:pso];
    [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
    [enc setBuffer:x offset:x_off atIndex:1];
    [enc setBuffer:y offset:y_off atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
}

static inline void encode_gemm_batch(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    MalmTensorRef wref,
    __unsafe_unretained id<MTLBuffer> x, uint64_t x_off,
    __unsafe_unretained id<MTLBuffer> y, uint64_t y_off,
    uint32_t K, uint32_t M, uint32_t B
) {
    if (B == 1u) {
        encode_gemv(e, enc, wref, x, x_off, y, y_off, K, M);
        return;
    }
    // Sprint T: High-occupancy register-direct Strided K-Split sgmatrix GEMMs for B=2..8 verify & DFlash2!
    if (B >= 2u && B <= 8u) {
        if (wref.elem_type == 13u && (K & 255u) == 0u && e->p_gemm_q5_k_b8_fast) {
            uint32_t dims[4] = { K, M, B, 0u };
            [enc setComputePipelineState:e->p_gemm_q5_k_b8_fast];
            [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (wref.elem_type == 8u && (K & 31u) == 0u && e->p_gemm_q8_0_b8_fast) {
            uint32_t dims[4] = { K, M, B, 0u };
            [enc setComputePipelineState:e->p_gemm_q8_0_b8_fast];
            [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (wref.elem_type == 12u && (K & 255u) == 0u && e->p_gemm_q4_k_b8_fast) {
            uint32_t dims[4] = { K, M, B, 0u };
            [enc setComputePipelineState:e->p_gemm_q4_k_b8_fast];
            [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (wref.elem_type == 30u && (K & 31u) == 0u && e->p_gemm_bf16_b8_fast) {
            uint32_t dims[4] = { K, M, B, 0u };
            [enc setComputePipelineState:e->p_gemm_bf16_b8_fast];
            [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
    }
    // Small-batch & prefill simdgroup_half8x8 dispatch (empirically tuned per quant & B on Apple M2 Max!)
    if (wref.elem_type == 8u && B >= 5u && B <= 8u && M >= 256u && e->p_gemm_q8_0_sg8) {
        uint32_t dims[4] = { K, M, B, 0u };
        [enc setComputePipelineState:e->p_gemm_q8_0_sg8];
        [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (wref.elem_type == 12u && B >= 3u && B <= 8u && M >= 2048u && e->p_gemm_q4_k_sg8) {
        uint32_t dims[4] = { K, M, B, 0u };
        [enc setComputePipelineState:e->p_gemm_q4_k_sg8];
        [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (wref.elem_type == 13u && B >= 3u && B <= 8u && M >= 2048u && e->p_gemm_q5_k_sg8) {
        uint32_t dims[4] = { K, M, B, 0u };
        [enc setComputePipelineState:e->p_gemm_q5_k_sg8];
        [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    // Register-resident 1x-dequant Q6_K for B=2..5 (beats outer-t by 22-36% on ssm_out/qsa_out, and sg8 at B=2 LM head!)
    if (wref.elem_type == 14u && B >= 2u && B <= 5u && (M < 65536u || B == 2u) && e->p_gemm_q6_k_b5) {
        uint32_t dims[4] = { K, M, B, 0u };
        [enc setComputePipelineState:e->p_gemm_q6_k_b5];
        [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, (B + 4u) / 5u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (wref.elem_type == 14u && ((B >= 3u && B <= 5u && M >= 65536u) || (B >= 6u && B <= 8u && M >= 2048u)) && e->p_gemm_q6_k_sg8) {
        uint32_t dims[4] = { K, M, B, 0u };
        [enc setComputePipelineState:e->p_gemm_q6_k_sg8];
        [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    // Sprint T: Small-M Q8_0 prefill MMA (hits 30x ssm_beta_alpha M=64 & idx_k M=128 at 4.86 TF!)
    if (wref.elem_type == 8u && B >= 32u && M >= 32u && M < 256u && (K & 31u) == 0u && e->p_gemm_q8_0_smallm) {
        uint32_t dims[4] = { K, M, B, 0u };
        [enc setComputePipelineState:e->p_gemm_q8_0_smallm];
        [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
        [enc setBuffer:x offset:x_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, (B + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    // Sprint R: Splash Apple7/8 sgmatrix register-direct BM=32, BN=64 (6 TGs/core, 0 MiB extra RAM)
    // Hits dense Q5_K/Q8_0/Q6_K/F32 (including 80x hc_down M=260, 80x hc_up M=8192, 40x router M=256)
    // AND BF16 (ple_key/value, 20x indexer q/k — previously scalar!)
    if (B >= 32u && M >= 128u) {
        id<MTLComputePipelineState> sp_pso = nil;
        if (wref.elem_type == 30u && (K & 31u) == 0u) sp_pso = e->p_gemm_bf16_splash_bm32;
        else if (B >= 64u && M >= 256u) {
            switch (wref.elem_type) {
                case 0:  if ((K & 31u) == 0u)  sp_pso = e->p_gemm_f32_splash_bm32;  break;
                case 8:  if ((K & 31u) == 0u)  sp_pso = e->p_gemm_q8_0_splash_bm32; break;
                case 13: if ((K & 255u) == 0u) sp_pso = e->p_gemm_q5_k_splash_bm32; break;
                case 14: if ((K & 255u) == 0u) sp_pso = e->p_gemm_q6_k_splash_bm32; break;
                default: break;
            }
        }
        if (sp_pso) {
            uint32_t dims[4] = { K, M, B, 0u };
            [enc setComputePipelineState:sp_pso];
            [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }
    // Sprint J + R: BM=64, BN=64 simdgroup_half8x8 (FP32 accum) prefill GEMMs (M >= 512u fixes 150 small-M fallbacks!)
    if (B >= 32u && M >= 512u) {
        id<MTLComputePipelineState> sg64_pso = nil;
        switch (wref.elem_type) {
            case 8:  sg64_pso = e->p_gemm_q8_0_sg64; break;
            case 12: sg64_pso = e->p_gemm_q4_k_sg64; break;
            case 13: sg64_pso = e->p_gemm_q5_k_sg64; break;
            case 14: sg64_pso = e->p_gemm_q6_k_sg64; break;
            default: break;
        }
        if (sg64_pso) {
            uint32_t dims[4] = { K, M, B, 0u };
            [enc setComputePipelineState:sg64_pso];
            [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
    }
    if (B >= 8u && (M >= 2048u || (B >= 32u && M >= 256u))) {
        id<MTLComputePipelineState> sg_pso = nil;
        switch (wref.elem_type) {
            case 0:  sg_pso = e->p_gemm_f32_sg32;  break;
            case 8:  sg_pso = e->p_gemm_q8_0_sg32; break;
            case 12: sg_pso = e->p_gemm_q4_k_sg32; break;
            case 13: sg_pso = e->p_gemm_q5_k_sg32; break;
            case 14: sg_pso = e->p_gemm_q6_k_sg32; break;
            default: break;
        }
        if (sg_pso) {
            uint32_t dims[4] = { K, M, B, 0u };
            [enc setComputePipelineState:sg_pso];
            [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }
    id<MTLComputePipelineState> pso = nil;
    uint32_t rows_per_tg = 2u, tg_threads = 64u, b_tile = 4u;
    switch (wref.elem_type) {
        case 0:  pso = e->p_gemm_f32_b;  rows_per_tg = 2u; tg_threads = 64u;  b_tile = 7u; break;
        case 8:  pso = e->p_gemm_q8_0_b; rows_per_tg = 4u; tg_threads = 64u;  break;
        case 12: pso = e->p_gemm_q4_k_b; rows_per_tg = 4u; tg_threads = 64u;  break;
        case 13: pso = e->p_gemm_q5_k_b; rows_per_tg = 4u; tg_threads = 64u;  break;
        case 14: pso = e->p_gemm_q6_k_b; rows_per_tg = 8u; tg_threads = 128u; break;
        case 30: pso = e->p_gemm_bf16_b; rows_per_tg = 4u; tg_threads = 128u; b_tile = 7u; break;
        default:
            fprintf(stderr, "malm_qwen4: unsupported GEMM elem_type %u\n", wref.elem_type);
            return;
    }
    uint32_t dims[4] = { K, M, B, 0u };
    uint32_t n_tg_x = (M + rows_per_tg - 1u) / rows_per_tg;
    uint32_t n_tg_y = (B + b_tile - 1u) / b_tile;
    [enc setComputePipelineState:pso];
    [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
    [enc setBuffer:x offset:x_off atIndex:1];
    [enc setBuffer:y offset:y_off atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg_x, n_tg_y, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
}

static inline void encode_hc_mix_after_norm(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    MalmTensorRef r_down_inj,
    MalmTensorRef r_up,
    uint32_t has_inj
) {
    uint32_t out_m = has_inj ? 260u : 256u;
    if (r_down_inj.elem_type == 8u && e->p_hc_down_silu_q8) {
        [enc setComputePipelineState:e->p_hc_down_silu_q8];
        [enc setBuffer:e->slabs[r_down_inj.slab_idx] offset:r_down_inj.offset atIndex:0];
        [enc setBuffer:e->b_xhat   offset:0 atIndex:1];
        [enc setBuffer:e->b_hc_lo  offset:0 atIndex:2];
        [enc setBuffer:e->b_hc_inj offset:0 atIndex:3];
        [enc setBytes:&out_m length:sizeof(out_m) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((out_m + 1u) / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    } else {
        encode_gemv(e, enc, r_down_inj, e->b_xhat, 0, e->b_hc_u, 0, 8192u, out_m);
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_hc_silu_inj];
        [enc setBuffer:e->b_hc_u offset:0 atIndex:0];
        [enc setBuffer:e->b_hc_lo offset:0 atIndex:1];
        [enc setBuffer:e->b_hc_inj offset:0 atIndex:2];
        [enc setBytes:&has_inj length:sizeof(has_inj) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((out_m + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }

    if (r_up.elem_type == 14u && e->p_hc_up_collapse_q6k) {
        [enc setComputePipelineState:e->p_hc_up_collapse_q6k];
        [enc setBuffer:e->slabs[r_up.slab_idx] offset:r_up.offset atIndex:0];
        [enc setBuffer:e->b_hc_lo offset:0 atIndex:1];
        [enc setBuffer:e->b_xhat  offset:0 atIndex:2];
        [enc setBuffer:e->b_cur   offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
    } else {
        encode_gemv(e, enc, r_up, e->b_hc_lo, 0, e->b_hc_g, 0, 256u, 8192u);
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_hc_collapse];
        [enc setBuffer:e->b_xhat offset:0 atIndex:0];
        [enc setBuffer:e->b_hc_g offset:0 atIndex:1];
        [enc setBuffer:e->b_cur offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }
}

static inline void encode_hc_mix_single(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    __unsafe_unretained id<MTLBuffer> R_buf,
    MalmTensorRef r_norm,
    MalmTensorRef r_down_inj,
    MalmTensorRef r_up,
    uint32_t has_inj
) {
    [enc setComputePipelineState:e->p_hc_rmsnorm];
    [enc setBuffer:R_buf offset:0 atIndex:0];
    [enc setBuffer:e->slabs[r_norm.slab_idx] offset:r_norm.offset atIndex:1];
    [enc setBuffer:e->b_xhat offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
    encode_hc_mix_after_norm(e, enc, r_down_inj, r_up, has_inj);
}

static inline void encode_hc_mix_batch_after_norm(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    MalmTensorRef r_down_inj,
    MalmTensorRef r_up,
    uint32_t has_inj,
    uint32_t B
) {
    if (B == 1u) {
        encode_hc_mix_after_norm(e, enc, r_down_inj, r_up, has_inj);
        return;
    }
    uint32_t out_m = has_inj ? 260u : 256u;
    if (B >= 2u && B <= 8u && r_down_inj.elem_type == 8u && e->p_hc_down_silu_q8_b8_fast) {
        uint32_t params[2] = { out_m, B };
        [enc setComputePipelineState:e->p_hc_down_silu_q8_b8_fast];
        [enc setBuffer:e->slabs[r_down_inj.slab_idx] offset:r_down_inj.offset atIndex:0];
        [enc setBuffer:e->b_xhat   offset:0 atIndex:1];
        [enc setBuffer:e->b_hc_lo  offset:0 atIndex:2];
        [enc setBuffer:e->b_hc_inj offset:0 atIndex:3];
        [enc setBytes:params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((out_m + 7u) / 8u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        enc_barrier(enc);
    } else if (B < 32u && r_down_inj.elem_type == 8u && e->p_hc_down_silu_q8_b) {
        uint32_t params[2] = { out_m, B };
        [enc setComputePipelineState:e->p_hc_down_silu_q8_b];
        [enc setBuffer:e->slabs[r_down_inj.slab_idx] offset:r_down_inj.offset atIndex:0];
        [enc setBuffer:e->b_xhat   offset:0 atIndex:1];
        [enc setBuffer:e->b_hc_lo  offset:0 atIndex:2];
        [enc setBuffer:e->b_hc_inj offset:0 atIndex:3];
        [enc setBytes:params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(out_m, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    } else {
        encode_gemm_batch(e, enc, r_down_inj, e->b_xhat, 0, e->b_hc_u, 0, 8192u, out_m, B);
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_hc_silu_inj_b];
        [enc setBuffer:e->b_hc_u   offset:0 atIndex:0];
        [enc setBuffer:e->b_hc_lo  offset:0 atIndex:1];
        [enc setBuffer:e->b_hc_inj offset:0 atIndex:2];
        [enc setBytes:&out_m length:sizeof(out_m) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }

    if (B >= 2u && B <= 8u && r_up.elem_type == 14u && e->p_hc_up_collapse_q6k_b8_fast) {
        [enc setComputePipelineState:e->p_hc_up_collapse_q6k_b8_fast];
        [enc setBuffer:e->slabs[r_up.slab_idx] offset:r_up.offset atIndex:0];
        [enc setBuffer:e->b_hc_lo offset:0 atIndex:1];
        [enc setBuffer:e->b_xhat  offset:0 atIndex:2];
        [enc setBuffer:e->b_cur   offset:0 atIndex:3];
        [enc setBytes:&B length:sizeof(B) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    } else if (B > 8u && r_up.elem_type == 14u && e->p_hc_up_col_prefill) {
        [enc setComputePipelineState:e->p_hc_up_col_prefill];
        [enc setBuffer:e->slabs[r_up.slab_idx] offset:r_up.offset atIndex:0];
        [enc setBuffer:e->b_hc_lo offset:0 atIndex:1];
        [enc setBuffer:e->b_xhat  offset:0 atIndex:2];
        [enc setBuffer:e->b_cur   offset:0 atIndex:3];
        [enc setBytes:&B length:sizeof(B) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 32u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
    } else if (B > 8u || r_up.elem_type != 14u || !e->p_hc_up_collapse_q6k_b) {
        encode_gemm_batch(e, enc, r_up, e->b_hc_lo, 0, e->b_hc_g, 0, 256u, 8192u, B);
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_hc_collapse_b];
        [enc setBuffer:e->b_xhat offset:0 atIndex:0];
        [enc setBuffer:e->b_hc_g offset:0 atIndex:1];
        [enc setBuffer:e->b_cur  offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    } else {
        [enc setComputePipelineState:e->p_hc_up_collapse_q6k_b];
        [enc setBuffer:e->slabs[r_up.slab_idx] offset:r_up.offset atIndex:0];
        [enc setBuffer:e->b_hc_lo offset:0 atIndex:1];
        [enc setBuffer:e->b_xhat  offset:0 atIndex:2];
        [enc setBuffer:e->b_cur   offset:0 atIndex:3];
        [enc setBytes:&B length:sizeof(B) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 4u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
    }
}

static inline void encode_hc_mix_batch(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    MalmTensorRef r_norm,
    MalmTensorRef r_down_inj,
    MalmTensorRef r_up,
    uint32_t has_inj,
    uint32_t B
) {
    if (B == 1u) {
        encode_hc_mix_single(e, enc, e->b_R, r_norm, r_down_inj, r_up, has_inj);
        return;
    }
    [enc setComputePipelineState:e->p_hc_rmsnorm_b];
    [enc setBuffer:e->b_R offset:0 atIndex:0];
    [enc setBuffer:e->slabs[r_norm.slab_idx] offset:r_norm.offset atIndex:1];
    [enc setBuffer:e->b_xhat offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
    encode_hc_mix_batch_after_norm(e, enc, r_down_inj, r_up, has_inj, B);
}

// ============================================================================
// QSA Lightning Indexer Maintenance + >2051 Sparse Top-K Selection
// ============================================================================

static void encode_qsa_indexer_update(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    const MalmTensorRef *L,
    uint32_t qsa_layer_slot, // 0..9 trunk, 10 = blk.40
    uint32_t pos0,
    uint32_t B,
    uint32_t need_q_rot
) {
    if (!e->has_indexer || L[21].elem_type == 0u) {
        enc_barrier(enc);
        return;
    }
    if (need_q_rot) {
        encode_gemm_batch(e, enc, L[20], e->b_cur, 0, e->b_idx_q_raw, 0, 2048u, 512u, B);
    }
    uint64_t k_raw_off  = (uint64_t)qsa_layer_slot * (uint64_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float);
    uint64_t k_pool_off = (uint64_t)qsa_layer_slot * (uint64_t)(e->max_ctx / 4u) * 128ULL * sizeof(uint16_t);
    // Project directly into the ring unless the batch straddles its end.
    const uint32_t first = pos0 & (MALM_IDX_RAW_RING - 1u);
    const bool wraps = first + B > MALM_IDX_RAW_RING;
    encode_gemm_batch(e, enc, L[21], e->b_cur, 0,
                      wraps ? e->b_idx_k_raw_tmp : e->b_idx_k_raw_cache,
                      wraps ? 0 : k_raw_off + (uint64_t)first * 128u * sizeof(float),
                      2048u, 128u, B);
    enc_barrier(enc);

    // Group 0 rotates Q. Group 1 scatters K for the wraparound case.
    const uint32_t use_mrope = ((e->mrope_active || e->rope_pos_delta != 0) &&
                                e->p_qsa_idx_qk_mrope_b != nil) ? 1u : 0u;
    if (need_q_rot || wraps) {
        if (use_mrope) {
            int32_t cfg[4] = { (int32_t)e->mrope_active, (int32_t)pos0 + e->rope_pos_delta, (int32_t)pos0, 0 };
            [enc setComputePipelineState:e->p_qsa_idx_qk_mrope_b];
            [enc setBuffer:e->b_idx_q_raw       offset:0 atIndex:0];
            [enc setBuffer:e->b_idx_k_raw_tmp   offset:0 atIndex:1];
            [enc setBuffer:e->slabs[L[22].slab_idx] offset:L[22].offset atIndex:2];
            [enc setBuffer:e->slabs[L[23].slab_idx] offset:L[23].offset atIndex:3];
            [enc setBuffer:e->b_idx_q_rot       offset:0 atIndex:4];
            [enc setBuffer:e->b_idx_k_raw_cache offset:k_raw_off atIndex:5];
            [enc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:6];
            [enc setBuffer:e->b_mrope_pos       offset:0 atIndex:7];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:8];
        } else {
            [enc setComputePipelineState:e->p_qsa_idx_qk_b];
            [enc setBuffer:e->b_idx_q_raw       offset:0 atIndex:0];
            [enc setBuffer:e->b_idx_k_raw_tmp   offset:0 atIndex:1];
            [enc setBuffer:e->slabs[L[22].slab_idx] offset:L[22].offset atIndex:2];
            [enc setBuffer:e->slabs[L[23].slab_idx] offset:L[23].offset atIndex:3];
            [enc setBuffer:e->b_idx_q_rot       offset:0 atIndex:4];
            [enc setBuffer:e->b_idx_k_raw_cache offset:k_raw_off atIndex:5];
            [enc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:6];
            [enc setBytes:&pos0 length:sizeof(pos0) atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(wraps ? 2 : 1, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        // Only scattered K needs to finish before pooling. Otherwise Q
        // rotation and K pooling can run concurrently on separate buffers.
        if (wraps) enc_barrier(enc);
    }

    // Pool any 4-token blocks that are complete and touch [pos0 .. pos0+B-1]
    // (Skip pooling during tree verify; post-verify compacts the winning path and pools completed blocks!)
    uint32_t first_b = pos0 >> 2;
    uint32_t total_complete = e->tree_verify_active ? first_b : ((pos0 + B) >> 2);
    if (total_complete > first_b) {
        uint32_t n_pool = total_complete - first_b;
        if (use_mrope && e->p_qsa_idx_pool_mrope != nil) {
            int32_t pcfg[4] = { (int32_t)e->mrope_active, e->rope_pos_delta, (int32_t)first_b, 0 };
            [enc setComputePipelineState:e->p_qsa_idx_pool_mrope];
            [enc setBuffer:e->b_idx_k_raw_cache  offset:k_raw_off atIndex:0];
            [enc setBuffer:e->slabs[L[23].slab_idx] offset:L[23].offset atIndex:1];
            [enc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:2];
            [enc setBuffer:e->b_mrope_blk_pos    offset:0 atIndex:3];
            [enc setBytes:pcfg length:sizeof(pcfg) atIndex:4];
        } else {
            [enc setComputePipelineState:e->p_qsa_idx_pool];
            [enc setBuffer:e->b_idx_k_raw_cache  offset:k_raw_off atIndex:0];
            [enc setBuffer:e->slabs[L[23].slab_idx] offset:L[23].offset atIndex:1];
            [enc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:2];
            [enc setBytes:&first_b length:sizeof(first_b) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake(n_pool, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    if (total_complete > first_b || (need_q_rot && !wraps)) enc_barrier(enc);
}

// Strict total order matching GPU qsa_indexer_topk512_select:
// higher score wins; on equal score, lower block index wins (so higher block index is evicted first).
static inline int score_idx_worse(ScoreIdx a, ScoreIdx b) {
    if (a.score != b.score) return a.score < b.score;
    return a.blk > b.blk;
}

static void encode_qsa_qknorm_rope_kvstore(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    const MalmTensorRef *L,
    __unsafe_unretained id<MTLBuffer> K_cache,
    __unsafe_unretained id<MTLBuffer> V_cache,
    __unsafe_unretained id<MTLBuffer> K_scales,
    __unsafe_unretained id<MTLBuffer> V_scales,
    uint64_t kv_layer_off,
    uint64_t sc_layer_off,
    uint32_t pos0,
    uint32_t B,
    uint32_t is_batch
) {
    const uint32_t use_mrope = ((e->mrope_active || e->rope_pos_delta != 0) &&
                                e->p_qsa_qknorm_rope_mrope_b != nil &&
                                e->p_qsa_qknorm_rope_mrope_b_q8 != nil) ? 1u : 0u;
    if (e->tree_verify_active && !use_mrope) {
        if (e->kv_q8 && e->p_qsa_qknorm_rope_tree_q8) {
            [enc setComputePipelineState:e->p_qsa_qknorm_rope_tree_q8];
            [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
            [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
            [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:3];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:4];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:7];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:8];
            [enc setBuffer:K_scales    offset:sc_layer_off atIndex:9];
            [enc setBuffer:V_scales    offset:sc_layer_off atIndex:10];
            [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(5, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);
            return;
        }
        if (!e->kv_q8 && e->p_qsa_qknorm_rope_tree) {
            [enc setComputePipelineState:e->p_qsa_qknorm_rope_tree];
            [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
            [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
            [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:3];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:4];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:7];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:8];
            [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(5, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);
            return;
        }
    }
    if (use_mrope) {
        int32_t cfg[4] = { (int32_t)e->mrope_active, (int32_t)pos0 + e->rope_pos_delta, (int32_t)pos0, 0 };
        if (e->kv_q8) {
            [enc setComputePipelineState:e->p_qsa_qknorm_rope_mrope_b_q8];
            [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
            [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
            [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:3];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:4];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:7];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:8];
            [enc setBuffer:K_scales    offset:sc_layer_off atIndex:9];
            [enc setBuffer:V_scales    offset:sc_layer_off atIndex:10];
            [enc setBuffer:e->b_mrope_pos offset:0 atIndex:11];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:12];
        } else {
            [enc setComputePipelineState:e->p_qsa_qknorm_rope_mrope_b];
            [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
            [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
            [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:3];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:4];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:7];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:8];
            [enc setBuffer:e->b_mrope_pos offset:0 atIndex:9];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:10];
        }
    } else if (e->kv_q8) {
        [enc setComputePipelineState:is_batch ? e->p_qsa_qknorm_rope_b_q8 : e->p_qsa_qknorm_rope_q8];
        [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
        [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
        [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:3];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:4];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
        [enc setBuffer:K_cache     offset:kv_layer_off atIndex:7];
        [enc setBuffer:V_cache     offset:kv_layer_off atIndex:8];
        [enc setBuffer:K_scales    offset:sc_layer_off atIndex:9];
        [enc setBuffer:V_scales    offset:sc_layer_off atIndex:10];
        [enc setBytes:&pos0 length:sizeof(pos0) atIndex:11];
    } else {
        [enc setComputePipelineState:is_batch ? e->p_qsa_qknorm_rope_b : e->p_qsa_qknorm_rope];
        [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
        [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
        [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:3];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:4];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
        [enc setBuffer:K_cache     offset:kv_layer_off atIndex:7];
        [enc setBuffer:V_cache     offset:kv_layer_off atIndex:8];
        [enc setBytes:&pos0 length:sizeof(pos0) atIndex:9];
    }
    [enc dispatchThreadgroups:MTLSizeMake(5, is_batch ? B : 1u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_barrier(enc);
}

static void encode_qsa_dense_attn_ex(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    __unsafe_unretained id<MTLBuffer> K_cache,
    __unsafe_unretained id<MTLBuffer> V_cache,
    __unsafe_unretained id<MTLBuffer> K_scales,
    __unsafe_unretained id<MTLBuffer> V_scales,
    uint64_t kv_layer_off,
    uint64_t sc_layer_off,
    uint32_t pos0,
    uint32_t B
) {
    uint32_t max_seq = pos0 + B;
    if (e->tree_verify_active) {
        if (e->kv_q8 && e->p_qsa_attn_tree_causal_q8) {
            [enc setComputePipelineState:e->p_qsa_attn_tree_causal_q8];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
            [enc setBuffer:K_scales    offset:sc_layer_off atIndex:4];
            [enc setBuffer:V_scales    offset:sc_layer_off atIndex:5];
            [enc setBuffer:e->b_attn_o offset:0 atIndex:6];
            [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);
            return;
        }
        if (!e->kv_q8 && e->p_qsa_attn_tree_causal) {
            [enc setComputePipelineState:e->p_qsa_attn_tree_causal];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
            [enc setBuffer:e->b_attn_o offset:0 atIndex:4];
            [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);
            return;
        }
    }
    uint32_t n_splits = qsa_gqa8_splitk_count(B, max_seq);
    if (e->kv_q8) {
        if (!n_splits && (B >= 48u || (B >= 32u && B <= 34u)) &&
            max_seq >= 128u && e->p_qsa_attn_causal_gqa8_b_q8) {
            [enc setComputePipelineState:e->p_qsa_attn_causal_gqa8_b_q8];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
            [enc setBuffer:K_scales    offset:sc_layer_off atIndex:4];
            [enc setBuffer:V_scales    offset:sc_layer_off atIndex:5];
            [enc setBuffer:e->b_attn_o offset:0 atIndex:6];
            [enc setBytes:&pos0 length:sizeof(pos0) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);
            return;
        }
        if (n_splits && e->p_qsa_attn_causal_gqa8_sk_q8 && e->p_qsa_attn_splitk_red) {
            uint32_t sp_params[2] = { pos0, n_splits };
            [enc setComputePipelineState:e->p_qsa_attn_causal_gqa8_sk_q8];
            [enc setBuffer:e->b_Q_rot        offset:0 atIndex:0];
            [enc setBuffer:K_cache           offset:kv_layer_off atIndex:1];
            [enc setBuffer:V_cache           offset:kv_layer_off atIndex:2];
            [enc setBuffer:K_scales          offset:sc_layer_off atIndex:3];
            [enc setBuffer:V_scales          offset:sc_layer_off atIndex:4];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:5];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:6];
            [enc setBytes:sp_params length:sizeof(sp_params) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(2, B, n_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
            [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
            [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);
            return;
        }
        if (B == 1u) {
            uint32_t seq_len = pos0 + 1u;
            [enc setComputePipelineState:e->p_qsa_attn_dense_q8];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
            [enc setBuffer:K_scales    offset:sc_layer_off atIndex:4];
            [enc setBuffer:V_scales    offset:sc_layer_off atIndex:5];
            [enc setBuffer:e->b_attn_o offset:0 atIndex:6];
            [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);
        } else {
            [enc setComputePipelineState:e->p_qsa_attn_causal_b_q8];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
            [enc setBuffer:K_scales    offset:sc_layer_off atIndex:4];
            [enc setBuffer:V_scales    offset:sc_layer_off atIndex:5];
            [enc setBuffer:e->b_attn_o offset:0 atIndex:6];
            [enc setBytes:&pos0 length:sizeof(pos0) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);
        }
        return;
    }

    if (!n_splits && (B >= 48u || (B >= 32u && B <= 34u)) &&
        max_seq >= 128u && e->p_qsa_attn_causal_gqa8_b) {
        [enc setComputePipelineState:e->p_qsa_attn_causal_gqa8_b];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
        [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
        [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
        [enc setBuffer:e->b_attn_o offset:0 atIndex:4];
        [enc setBytes:&pos0 length:sizeof(pos0) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
        return;
    }
    if (n_splits && e->p_qsa_attn_causal_gqa8_sk && e->p_qsa_attn_splitk_red) {
        uint32_t sp_params[2] = { pos0, n_splits };
        [enc setComputePipelineState:e->p_qsa_attn_causal_gqa8_sk];
        [enc setBuffer:e->b_Q_rot        offset:0 atIndex:0];
        [enc setBuffer:K_cache           offset:kv_layer_off atIndex:1];
        [enc setBuffer:V_cache           offset:kv_layer_off atIndex:2];
        [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:3];
        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:4];
        [enc setBytes:sp_params length:sizeof(sp_params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2, B, n_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
        [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
        [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
        [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        enc_barrier(enc);
        return;
    }
    if (B == 1u) {
        uint32_t seq_len = pos0 + 1u;
        [enc setComputePipelineState:e->p_qsa_attn_dense];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
        [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
        [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
        [enc setBuffer:e->b_attn_o offset:0 atIndex:4];
        [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
    } else {
        [enc setComputePipelineState:e->p_qsa_attn_causal_b];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
        [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
        [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
        [enc setBuffer:e->b_attn_o offset:0 atIndex:4];
        [enc setBytes:&pos0 length:sizeof(pos0) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
    }
}

static void encode_qsa_dense_attn(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    __unsafe_unretained id<MTLBuffer> K_cache,
    __unsafe_unretained id<MTLBuffer> V_cache,
    uint64_t kv_layer_off,
    uint32_t pos0,
    uint32_t B
) {
    encode_qsa_dense_attn_ex(e, enc, K_cache, V_cache, nil, nil, kv_layer_off, 0ULL, pos0, B);
}

static void dspine2_maybe_capture_idx_scores(
    MalmQwen4Engine *e,
    id<MTLCommandBuffer> cb,
    id<MTLComputeCommandEncoder> *enc_io,
    uint32_t qsa_layer_slot,
    uint32_t B,
    uint32_t save_spec_replay
);

static void run_qsa_sparse_attention_sync_ex(
    MalmQwen4Engine *e,
    id<MTLCommandBuffer> *cb_io,
    id<MTLComputeCommandEncoder> *enc_io,
    const MalmTensorRef *L,
    uint32_t qsa_layer_slot,
    id<MTLBuffer> K_cache,
    id<MTLBuffer> V_cache,
    id<MTLBuffer> K_scales,
    id<MTLBuffer> V_scales,
    uint64_t kv_layer_off,
    uint64_t sc_layer_off,
    uint32_t pos0,
    uint32_t B
) {
    id<MTLComputeCommandEncoder> enc = *enc_io;
    id<MTLCommandBuffer> cb = *cb_io;
    uint32_t max_b = e->max_ctx >> 2;
    uint32_t n_vis_max = (pos0 + B) >> 2;
    uint64_t k_pool_off = (uint64_t)qsa_layer_slot * (uint64_t)max_b * 128ULL * sizeof(uint16_t);

    uint32_t params[4] = { pos0, max_b, B, 0u };
    if (B >= 3u && (max_b & 7u) == 0u && e->p_qsa_idx_score_mma) {
        [enc setComputePipelineState:e->p_qsa_idx_score_mma];
        [enc setBuffer:e->b_idx_q_rot        offset:0 atIndex:0];
        [enc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:1];
        [enc setBuffer:e->b_idx_scores       offset:0 atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_vis_max + 63u) / 64u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:e->p_qsa_idx_score];
        [enc setBuffer:e->b_idx_q_rot        offset:0 atIndex:0];
        [enc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:1];
        [enc setBuffer:e->b_idx_scores       offset:0 atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_vis_max + 7u) / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    enc_barrier(enc);

    // Sprint O: Capture QSA indexer scores for DSpine2 QSA layers (qsa_idx 5..9 = trunk layers 23,27,31,35,39)
    if (e->dsp_taps_enabled && qsa_layer_slot >= 5u && qsa_layer_slot <= 9u) {
        dspine2_maybe_capture_idx_scores(e, cb, enc_io, qsa_layer_slot, B, e->dsp_in_verify);
        enc = *enc_io;
    }

    // Sprint L/M/S Fast Path: 100% GPU-resident Top-512 selection (up to 128K+ ctx!) +
    // Shared-KV Speculative Verify / Tree GQA-8 Split-K / Exact GQA-8 MMA Sparse Prefill (ZERO GPU->CPU drain!)
    id<MTLComputePipelineState> p_sp_b    = e->kv_q8 ? e->p_qsa_attn_sparse_gqa8_b_q8        : e->p_qsa_attn_sparse_gqa8_b;
    id<MTLComputePipelineState> p_sp_sk   = e->kv_q8 ? e->p_qsa_attn_sparse_gqa8_sk_q8       : e->p_qsa_attn_sparse_gqa8_sk;
    id<MTLComputePipelineState> p_tree_b  = e->kv_q8 ? e->p_qsa_attn_tree_sparse_gqa8_q8     : e->p_qsa_attn_tree_sparse_gqa8;
    id<MTLComputePipelineState> p_tree_sk = e->kv_q8 ? e->p_qsa_attn_tree_sparse_gqa8_sk_q8  : e->p_qsa_attn_tree_sparse_gqa8_sk;
    id<MTLComputePipelineState> p_ver_sk  = e->kv_q8 ? e->p_qsa_attn_sparse_verify_sh_sk_q8  : e->p_qsa_attn_sparse_verify_sh_sk;
    id<MTLComputePipelineState> p_mma     = e->kv_q8 ? e->p_qsa_attn_sparse_gqa8_mma_q8      : e->p_qsa_attn_sparse_gqa8_mma;
    if (e->p_qsa_idx_topk512 && p_sp_b && p_sp_sk && e->p_qsa_attn_splitk_red) {
        [enc setComputePipelineState:e->p_qsa_idx_topk512];
        [enc setBuffer:e->b_idx_scores  offset:0 atIndex:0];
        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:1];
        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        // Scratch sub-ranges inside b_idx_sel_pos (valid whenever B <= 8; zero extra Metal RAM!)
        const uint64_t u_pos_off  = 8ULL  * MALM_QSA_MAX_SEL * sizeof(uint32_t);
        const uint64_t u_mask_off = 16ULL * MALM_QSA_MAX_SEL * sizeof(uint32_t);
        const uint64_t u_len_off  = 20ULL * MALM_QSA_MAX_SEL * sizeof(uint32_t);
        const uint32_t sh_mode    = e->env_verify_shared_mode; // 0 = exact union, 1 = off, 2 = anchor
        const uint32_t use_union  = (sh_mode == 0u) ? 1u : 0u;
        const uint32_t can_shared = (B >= 4u && B <= 8u && sh_mode != 1u && p_ver_sk != nil &&
                                     (!use_union || (pos0 <= 65536u && e->p_qsa_idx_union_verify != nil))) ? 1u : 0u;

        if (e->tree_verify_active) {
            if (can_shared) {
                if (use_union) {
                    uint32_t uparams[4] = { B, pos0, 0u, 0u };
                    [enc setComputePipelineState:e->p_qsa_idx_union_verify];
                    [enc setBuffer:e->b_idx_sel_pos offset:0          atIndex:0];
                    [enc setBuffer:e->b_idx_sel_len offset:0          atIndex:1];
                    [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:2];
                    [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:3];
                    [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:4];
                    [enc setBytes:uparams length:sizeof(uparams) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_barrier(enc);
                }
                const uint32_t n_splits = 16u;
                MalmSharedVerifyParams svp;
                memset(&svp, 0, sizeof(svp));
                svp.B        = B;
                svp.pos0     = pos0;
                svp.n_splits = n_splits;
                svp.flags    = use_union ? 3u : 2u;
                memcpy(svp.tail_mask, e->spec_tree_meta.anc_mask, sizeof(svp.tail_mask));

                [enc setComputePipelineState:p_ver_sk];
                [enc setBuffer:e->b_Q_rot offset:0 atIndex:0];
                [enc setBuffer:K_cache    offset:kv_layer_off atIndex:1];
                [enc setBuffer:V_cache    offset:kv_layer_off atIndex:2];
                if (e->kv_q8) {
                    [enc setBuffer:K_scales offset:sc_layer_off atIndex:3];
                    [enc setBuffer:V_scales offset:sc_layer_off atIndex:4];
                    [enc setBuffer:e->b_idx_sel_pos offset:(use_union ? u_pos_off : 0ULL) atIndex:5];
                    [enc setBuffer:(use_union ? e->b_idx_sel_pos : e->b_idx_sel_len) offset:(use_union ? u_len_off : 0ULL) atIndex:6];
                    [enc setBuffer:e->b_idx_sel_pos offset:(use_union ? u_mask_off : 0ULL) atIndex:7];
                    [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:8];
                    [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:9];
                    [enc setBytes:&svp length:sizeof(svp) atIndex:10];
                } else {
                    [enc setBuffer:e->b_idx_sel_pos offset:(use_union ? u_pos_off : 0ULL) atIndex:3];
                    [enc setBuffer:(use_union ? e->b_idx_sel_pos : e->b_idx_sel_len) offset:(use_union ? u_len_off : 0ULL) atIndex:4];
                    [enc setBuffer:e->b_idx_sel_pos offset:(use_union ? u_mask_off : 0ULL) atIndex:5];
                    [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:6];
                    [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:7];
                    [enc setBytes:&svp length:sizeof(svp) atIndex:8];
                }
                [enc dispatchThreadgroups:MTLSizeMake(2, 1, n_splits) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                enc_barrier(enc);

                [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
                [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
                [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
                [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
                [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                enc_barrier(enc);
                return;
            }
            if (p_tree_sk && p_tree_b) {
                uint32_t n_splits = qsa_gqa8_splitk_count(B, pos0 + B);
                if (n_splits) {
                    [enc setComputePipelineState:p_tree_sk];
                    [enc setBuffer:e->b_Q_rot offset:0 atIndex:0];
                    [enc setBuffer:K_cache    offset:kv_layer_off atIndex:1];
                    [enc setBuffer:V_cache    offset:kv_layer_off atIndex:2];
                    if (e->kv_q8) {
                        [enc setBuffer:K_scales          offset:sc_layer_off atIndex:3];
                        [enc setBuffer:V_scales          offset:sc_layer_off atIndex:4];
                        [enc setBuffer:e->b_idx_sel_pos  offset:0 atIndex:5];
                        [enc setBuffer:e->b_idx_sel_len  offset:0 atIndex:6];
                        [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:7];
                        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:8];
                        [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:9];
                        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:10];
                    } else {
                        [enc setBuffer:e->b_idx_sel_pos  offset:0 atIndex:3];
                        [enc setBuffer:e->b_idx_sel_len  offset:0 atIndex:4];
                        [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:5];
                        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:6];
                        [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:7];
                        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:8];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(2, B, n_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_barrier(enc);

                    [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
                    [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
                    [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
                    [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
                    [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
                    [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    enc_barrier(enc);
                } else {
                    [enc setComputePipelineState:p_tree_b];
                    [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
                    [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
                    [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
                    [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
                    if (e->kv_q8) {
                        [enc setBuffer:K_scales         offset:sc_layer_off atIndex:4];
                        [enc setBuffer:V_scales         offset:sc_layer_off atIndex:5];
                        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6];
                        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
                        [enc setBuffer:e->b_attn_o      offset:0 atIndex:8];
                        [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:9];
                    } else {
                        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:4];
                        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:5];
                        [enc setBuffer:e->b_attn_o      offset:0 atIndex:6];
                        [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:7];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_barrier(enc);
                }
                return;
            }
            if (!e->kv_q8 && e->p_qsa_attn_tree_sparse) {
                [enc setComputePipelineState:e->p_qsa_attn_tree_sparse];
                [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
                [enc setBuffer:e->b_G_attn      offset:0 atIndex:1];
                [enc setBuffer:K_cache          offset:kv_layer_off atIndex:2];
                [enc setBuffer:V_cache          offset:kv_layer_off atIndex:3];
                [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:4];
                [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:5];
                [enc setBuffer:e->b_attn_o      offset:0 atIndex:6];
                [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                enc_barrier(enc);
                return;
            }
        }

        // Causal Speculative Verify Shared-KV Multi-Row MMA (B = 4..8, 1 KV pass across all B rows!)
        if (!e->tree_verify_active && can_shared) {
            if (use_union) {
                uint32_t uparams[4] = { B, pos0, 1u, 0u };
                [enc setComputePipelineState:e->p_qsa_idx_union_verify];
                [enc setBuffer:e->b_idx_sel_pos offset:0          atIndex:0];
                [enc setBuffer:e->b_idx_sel_len offset:0          atIndex:1];
                [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:2];
                [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:3];
                [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:4];
                [enc setBytes:uparams length:sizeof(uparams) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_barrier(enc);
            }
            const uint32_t n_splits = 16u;
            MalmSharedVerifyParams svp;
            memset(&svp, 0, sizeof(svp));
            svp.B        = B;
            svp.pos0     = pos0;
            svp.n_splits = n_splits;
            svp.flags    = use_union ? 5u : 0u;

            [enc setComputePipelineState:p_ver_sk];
            [enc setBuffer:e->b_Q_rot offset:0 atIndex:0];
            [enc setBuffer:K_cache    offset:kv_layer_off atIndex:1];
            [enc setBuffer:V_cache    offset:kv_layer_off atIndex:2];
            if (e->kv_q8) {
                [enc setBuffer:K_scales offset:sc_layer_off atIndex:3];
                [enc setBuffer:V_scales offset:sc_layer_off atIndex:4];
                [enc setBuffer:e->b_idx_sel_pos offset:(use_union ? u_pos_off : 0ULL) atIndex:5];
                [enc setBuffer:(use_union ? e->b_idx_sel_pos : e->b_idx_sel_len) offset:(use_union ? u_len_off : 0ULL) atIndex:6];
                [enc setBuffer:e->b_idx_sel_pos offset:(use_union ? u_mask_off : 0ULL) atIndex:7];
                [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:8];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:9];
                [enc setBytes:&svp length:sizeof(svp) atIndex:10];
            } else {
                [enc setBuffer:e->b_idx_sel_pos offset:(use_union ? u_pos_off : 0ULL) atIndex:3];
                [enc setBuffer:(use_union ? e->b_idx_sel_pos : e->b_idx_sel_len) offset:(use_union ? u_len_off : 0ULL) atIndex:4];
                [enc setBuffer:e->b_idx_sel_pos offset:(use_union ? u_mask_off : 0ULL) atIndex:5];
                [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:6];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:7];
                [enc setBytes:&svp length:sizeof(svp) atIndex:8];
            }
            [enc dispatchThreadgroups:MTLSizeMake(2, 1, n_splits) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
            [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
            [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);
            return;
        }

        // Drop-in 100% Exact GQA-8 MMA Sparse Prefill Attention (B > 8, 2.6-2.7x faster, 0 B extra scratch!)
        if (!e->tree_verify_active && B > 8u && p_mma) {
            [enc setComputePipelineState:p_mma];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
            if (e->kv_q8) {
                [enc setBuffer:K_scales         offset:sc_layer_off atIndex:4];
                [enc setBuffer:V_scales         offset:sc_layer_off atIndex:5];
                [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6];
                [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
                [enc setBuffer:e->b_attn_o      offset:0 atIndex:8];
            } else {
                [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:4];
                [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:5];
                [enc setBuffer:e->b_attn_o      offset:0 atIndex:6];
            }
            [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);
            return;
        }

        uint32_t n_splits = qsa_gqa8_splitk_count(B, pos0 + B);
        if (n_splits) {
            [enc setComputePipelineState:p_sp_sk];
            [enc setBuffer:e->b_Q_rot offset:0 atIndex:0];
            [enc setBuffer:K_cache    offset:kv_layer_off atIndex:1];
            [enc setBuffer:V_cache    offset:kv_layer_off atIndex:2];
            if (e->kv_q8) {
                [enc setBuffer:K_scales          offset:sc_layer_off atIndex:3];
                [enc setBuffer:V_scales          offset:sc_layer_off atIndex:4];
                [enc setBuffer:e->b_idx_sel_pos  offset:0 atIndex:5];
                [enc setBuffer:e->b_idx_sel_len  offset:0 atIndex:6];
                [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:7];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:8];
                [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:9];
            } else {
                [enc setBuffer:e->b_idx_sel_pos  offset:0 atIndex:3];
                [enc setBuffer:e->b_idx_sel_len  offset:0 atIndex:4];
                [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:5];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:6];
                [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:7];
            }
            [enc dispatchThreadgroups:MTLSizeMake(2, B, n_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
            [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
            [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);
        } else {
            [enc setComputePipelineState:p_sp_b];
            [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
            [enc setBuffer:K_cache     offset:kv_layer_off atIndex:2];
            [enc setBuffer:V_cache     offset:kv_layer_off atIndex:3];
            if (e->kv_q8) {
                [enc setBuffer:K_scales         offset:sc_layer_off atIndex:4];
                [enc setBuffer:V_scales         offset:sc_layer_off atIndex:5];
                [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6];
                [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
                [enc setBuffer:e->b_attn_o      offset:0 atIndex:8];
            } else {
                [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:4];
                [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:5];
                [enc setBuffer:e->b_attn_o      offset:0 atIndex:6];
            }
            [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);
        }
        return;
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    // Parallel CPU top-512 min-heap selection + unconditional tail expansion (exact Qwen4 QSA!)
    const float *scores = (const float *)e->b_idx_scores.contents;
    uint32_t *sel_pos = (uint32_t *)e->b_idx_sel_pos.contents;
    uint32_t *sel_len = (uint32_t *)e->b_idx_sel_len.contents;

    void (^select_one)(size_t) = ^(size_t bi_sz) {
        uint32_t bi = (uint32_t)bi_sz;
        uint32_t pos = pos0 + bi;
        uint32_t n_vis = (pos + 1u) >> 2;
        uint32_t *dst = sel_pos + bi * MALM_QSA_MAX_SEL;
        uint32_t out_n = 0;
        if (n_vis <= MALM_QSA_TOP_BLOCKS) {
            for (uint32_t p = 0; p <= pos; ++p) dst[out_n++] = p;
        } else {
            const float *sb = scores + bi * max_b;
            ScoreIdx heap[MALM_QSA_TOP_BLOCKS];
            for (uint32_t k = 0; k < MALM_QSA_TOP_BLOCKS; ++k) {
                heap[k].score = sb[k];
                heap[k].blk = k;
            }
            // Build min-heap matching GPU tie-breaking (higher score wins; ties keep lower blk)
            for (int32_t start = (int32_t)(MALM_QSA_TOP_BLOCKS / 2u) - 1; start >= 0; --start) {
                uint32_t idx = (uint32_t)start;
                ScoreIdx v = heap[idx];
                for (;;) {
                    uint32_t lc = (idx << 1) + 1u;
                    if (lc >= MALM_QSA_TOP_BLOCKS) break;
                    uint32_t rc = lc + 1u;
                    uint32_t sm = (rc < MALM_QSA_TOP_BLOCKS && score_idx_worse(heap[rc], heap[lc])) ? rc : lc;
                    if (!score_idx_worse(heap[sm], v)) break;
                    heap[idx] = heap[sm];
                    idx = sm;
                }
                heap[idx] = v;
            }
            // Stream remaining blocks with 1-compare fast reject
            for (uint32_t b = MALM_QSA_TOP_BLOCKS; b < n_vis; ++b) {
                ScoreIdx v = { sb[b], b };
                if (!score_idx_worse(heap[0], v)) continue;
                uint32_t idx = 0u;
                for (;;) {
                    uint32_t lc = (idx << 1) + 1u;
                    if (lc >= MALM_QSA_TOP_BLOCKS) break;
                    uint32_t rc = lc + 1u;
                    uint32_t sm = (rc < MALM_QSA_TOP_BLOCKS && score_idx_worse(heap[rc], heap[lc])) ? rc : lc;
                    if (!score_idx_worse(heap[sm], v)) break;
                    heap[idx] = heap[sm];
                    idx = sm;
                }
                heap[idx] = v;
            }
            uint32_t chosen[MALM_QSA_TOP_BLOCKS];
            for (uint32_t k = 0; k < MALM_QSA_TOP_BLOCKS; ++k) chosen[k] = heap[k].blk;
            qsort(chosen, MALM_QSA_TOP_BLOCKS, sizeof(uint32_t), cmp_u32_asc);
            for (uint32_t k = 0; k < MALM_QSA_TOP_BLOCKS; ++k) {
                uint32_t p0 = chosen[k] * 4u;
                dst[out_n++] = p0 + 0u; dst[out_n++] = p0 + 1u;
                dst[out_n++] = p0 + 2u; dst[out_n++] = p0 + 3u;
            }
            for (uint32_t p = n_vis * 4u; p <= pos; ++p) dst[out_n++] = p;
        }
        sel_len[bi] = out_n;
    };

    if (B >= 8u) {
        dispatch_apply(B, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), select_one);
    } else {
        for (uint32_t bi = 0; bi < B; ++bi) select_one(bi);
    }

    // Resume command buffer with sparse attention kernel!
    cb = [e->queue commandBufferWithUnretainedReferences];
    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (e->kv_q8) {
        [enc setComputePipelineState:e->p_qsa_attn_sparse_b_q8];
        [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn      offset:0 atIndex:1];
        [enc setBuffer:K_cache          offset:kv_layer_off atIndex:2];
        [enc setBuffer:V_cache          offset:kv_layer_off atIndex:3];
        [enc setBuffer:K_scales         offset:sc_layer_off atIndex:4];
        [enc setBuffer:V_scales         offset:sc_layer_off atIndex:5];
        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6];
        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
        [enc setBuffer:e->b_attn_o      offset:0 atIndex:8];
    } else {
        [enc setComputePipelineState:e->p_qsa_attn_sparse_b];
        [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn      offset:0 atIndex:1];
        [enc setBuffer:K_cache          offset:kv_layer_off atIndex:2];
        [enc setBuffer:V_cache          offset:kv_layer_off atIndex:3];
        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:4];
        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:5];
        [enc setBuffer:e->b_attn_o      offset:0 atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_barrier(enc);
    *cb_io = cb;
    *enc_io = enc;
}

static void run_qsa_sparse_attention_sync(
    MalmQwen4Engine *e,
    id<MTLCommandBuffer> *cb_io,
    id<MTLComputeCommandEncoder> *enc_io,
    const MalmTensorRef *L,
    uint32_t qsa_layer_slot,
    id<MTLBuffer> K_cache,
    id<MTLBuffer> V_cache,
    uint64_t kv_layer_off,
    uint32_t pos0,
    uint32_t B
) {
    run_qsa_sparse_attention_sync_ex(e, cb_io, enc_io, L, qsa_layer_slot, K_cache, V_cache, nil, nil, kv_layer_off, 0ULL, pos0, B);
}

// ============================================================================
// Sampling (Greedy or Temperature / Top-K / Top-P)
// ============================================================================

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline double rng_uniform01(uint64_t *s) {
    return (double)(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static inline void topk_heap_replace_min(ScoreIdx *h, uint32_t k, float score, uint32_t blk) {
    h[0].score = score;
    h[0].blk = blk;
    uint32_t idx = 0u;
    for (;;) {
        uint32_t l = idx * 2u + 1u;
        if (l >= k) break;
        uint32_t r = l + 1u;
        uint32_t sm = (r < k && h[r].score < h[l].score) ? r : l;
        if (h[sm].score < h[idx].score) {
            ScoreIdx tmp = h[idx]; h[idx] = h[sm]; h[sm] = tmp;
            idx = sm;
        } else {
            break;
        }
    }
}

#if defined(__aarch64__)
// Raw ARM64 32-float (8x Q-reg LDP + FMAXNM tree + FMAXNMV) scanner: 6-8x faster than scalar!
static inline uint32_t arm64_scan_next_gt32(const float *logits, uint32_t start, uint32_t end32, float thresh) {
    const float *p = logits + start;
    const float *p_end = logits + end32;
    __asm__ volatile(
        "cmp   %[p], %[end]\n\t"
        "b.hs  2f\n\t"
        "1:\n\t"
        "ldp   q0, q1, [%[p]]\n\t"
        "ldp   q2, q3, [%[p], #32]\n\t"
        "ldp   q4, q5, [%[p], #64]\n\t"
        "ldp   q6, q7, [%[p], #96]\n\t"
        "fmaxnm v0.4s, v0.4s, v1.4s\n\t"
        "fmaxnm v2.4s, v2.4s, v3.4s\n\t"
        "fmaxnm v4.4s, v4.4s, v5.4s\n\t"
        "fmaxnm v6.4s, v6.4s, v7.4s\n\t"
        "fmaxnm v0.4s, v0.4s, v2.4s\n\t"
        "fmaxnm v4.4s, v4.4s, v6.4s\n\t"
        "fmaxnm v0.4s, v0.4s, v4.4s\n\t"
        "fmaxnmv s0, v0.4s\n\t"
        "fcmp  s0, %s[thr]\n\t"
        "b.gt  2f\n\t"
        "add   %[p], %[p], #128\n\t"
        "cmp   %[p], %[end]\n\t"
        "b.lo  1b\n\t"
        "2:\n\t"
        : [p] "+r" (p)
        : [end] "r" (p_end), [thr] "w" (thresh)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc"
    );
    return (uint32_t)(p - logits);
}
#endif

// Build normalized temperature + top-k + top-p discrete distribution (up to 256 tokens).
static uint32_t build_truncated_dist(
    __unsafe_unretained MalmQwen4Engine *e,
    const float *logits,
    uint32_t vocab,
    uint32_t is_shortlist,
    uint32_t out_ids[256],
    float out_probs[256]
) {
    uint32_t k = (e->top_k > 0u && e->top_k < vocab) ? e->top_k : 64u;
    if (k > 256u) k = 256u;
    if (k > vocab) k = vocab;
    ScoreIdx top[256];
    for (uint32_t i = 0; i < k; ++i) { top[i].score = -INFINITY; top[i].blk = 0u; }
    float min_top = -INFINITY;
    uint32_t i = 0u;
    uint32_t seed = (k < vocab) ? k : vocab;
    for (; i < seed; ++i) {
        float v = logits[i];
        if (v > min_top) {
            topk_heap_replace_min(top, k, v, i);
            min_top = top[0].score;
        }
    }
#if defined(__aarch64__)
    uint32_t end32 = i + ((vocab - i) & ~31u);
    while (i < end32) {
        i = arm64_scan_next_gt32(logits, i, end32, min_top);
        if (i >= end32) break;
        for (uint32_t j = 0u; j < 32u; ++j) {
            float v = logits[i + j];
            if (v > min_top) {
                topk_heap_replace_min(top, k, v, i + j);
                min_top = top[0].score;
            }
        }
        i += 32u;
    }
#endif
    for (; i < vocab; ++i) {
        float v = logits[i];
        if (v > min_top) {
            topk_heap_replace_min(top, k, v, i);
            min_top = top[0].score;
        }
    }
    qsort(top, k, sizeof(ScoreIdx), cmp_score_desc);
    float inv_t = 1.0f / e->temperature;
    float max_l = top[0].score;
    float sum = 0.0f;
#pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < k; ++i) {
        out_probs[i] = expf((top[i].score - max_l) * inv_t);
        sum += out_probs[i];
    }
    float inv_s = 1.0f / sum;
    float cum = 0.0f;
    float p_cut = (e->top_p > 0.0f && e->top_p < 1.0f) ? e->top_p : 1.0f;
    uint32_t keep = 0;
    for (uint32_t i = 0; i < k; ++i) {
        out_probs[i] *= inv_s;
        uint32_t tid = top[i].blk;
        if (is_shortlist && tid >= MALM_DRAFT_VOCAB_BASE) {
            tid = MALM_DRAFT_VOCAB_SPEC_BASE + (tid - MALM_DRAFT_VOCAB_BASE);
        }
        out_ids[i] = tid;
        cum += out_probs[i];
        keep = i + 1u;
        if (cum >= p_cut) break;
    }
    // Renormalize kept probabilities so sum == 1.0
    float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
    for (uint32_t i = 0; i < keep; ++i) out_probs[i] *= inv_cum;
    return keep;
}

static inline float lookup_dist_prob(const uint32_t *ids, const float *probs, uint32_t n, uint32_t tok) {
    for (uint32_t i = 0; i < n; ++i) {
        if (ids[i] == tok) return probs[i];
    }
    return 0.0f;
}

static uint32_t draw_from_dist(MalmQwen4Engine *e, const uint32_t *ids, const float *probs, uint32_t n, float *prob_out) {
    float target = (float)rng_uniform01(&e->rng_state);
    float acc = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        acc += probs[i];
        if (acc >= target) {
            if (prob_out) *prob_out = probs[i];
            return ids[i];
        }
    }
    if (prob_out) *prob_out = probs[n - 1u];
    return ids[n - 1u];
}

static uint32_t sample_from_logits(MalmQwen4Engine *e, const float *logits, uint32_t vocab) {
    if (e->temperature <= 0.0f) {
        uint32_t best_i = 0u;
        float best_v = -INFINITY;
        uint32_t i = 0u;
#if defined(__aarch64__)
        uint32_t end32 = vocab & ~31u;
        while (i < end32) {
            i = arm64_scan_next_gt32(logits, i, end32, best_v);
            if (i >= end32) break;
            for (uint32_t j = 0u; j < 32u; ++j) {
                float v = logits[i + j];
                if (v > best_v) { best_v = v; best_i = i + j; }
            }
            i += 32u;
        }
#endif
        for (; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }
    uint32_t ids[256];
    float probs[256];
    uint32_t keep = build_truncated_dist(e, logits, vocab, 0u, ids, probs);
    return draw_from_dist(e, ids, probs, keep, NULL);
}

#include "dspine2_driver.h"
#include "dflash2_driver.h"

// ============================================================================
// Engine Lifecycle
// ============================================================================

uint64_t malm_qwen4_create(
    uint64_t metal_ctx_handle,
    const uint64_t *slab_handles, uint64_t n_slabs,
    const MalmTensorRef *refs, uint64_t n_refs,
    const uint8_t *shard2_path, uint64_t shard2_path_len,
    uint64_t shard2_data_offset,
    uint32_t max_ctx,
    uint64_t engram_cache_bytes
) {
    if (!metal_ctx_handle || !slab_handles || n_slabs == 0 || n_slabs > 16 || !refs || n_refs < MALM_TOTAL_TENSOR_SLOTS) {
        return 0;
    }
    @autoreleasepool {
        MalmMetalCtxView *ctx = (MalmMetalCtxView *)(uintptr_t)metal_ctx_handle;
        uint64_t lib_hash = 0ULL;
        id<MTLLibrary> lib = load_kernels_library_ex(ctx->device, &lib_hash);
        if (!lib) return 0;

        char s2path[4096];
        if (!shard2_path || shard2_path_len == 0 || shard2_path_len >= sizeof(s2path)) return 0;
        memcpy(s2path, shard2_path, (size_t)shard2_path_len);
        s2path[shard2_path_len] = '\0';

        MalmEngramPager *engram = malm_engram_create(s2path, shard2_data_offset, engram_cache_bytes);
        if (!engram) return 0;

        MalmQwen4Engine *e = [MalmQwen4Engine new];
        e->device = ctx->device;
        e->queue = ctx->queue;
        e->lib = lib;
        e->lib_hash = lib_hash;
        e->engram = engram;
        e->max_ctx = max_ctx > 0 ? max_ctx : 4096u;
        e->n_slabs = n_slabs;
        for (uint64_t i = 0; i < n_slabs; ++i) {
            e->slabs[i] = (__bridge id<MTLBuffer>)(void *)(uintptr_t)slab_handles[i];
        }
        memcpy(e->refs, refs, MALM_TOTAL_TENSOR_SLOTS * sizeof(MalmTensorRef));
        e->has_mtp = (e->refs[13].elem_type != 0u && e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE + 14u].elem_type != 0u) ? 1u : 0u;
        e->has_indexer = (e->refs[MALM_GLOBAL_SLOTS + 3u * MALM_LAYER_STRIDE + 21u].elem_type != 0u) ? 1u : 0u;
        e->temperature = 0.0f;
        e->top_p = 1.0f;
        e->top_k = 40u;
        e->rng_state = 0xCAFEBABE12345678ULL;

        // Build all Metal compute pipelines in parallel via persistent MTLBinaryArchive PSO disk cache!
        NSArray<NSString *> *psoNames = @[
            // B=1 fast pipelines
            @"embed_q5_k_4stream", @"gemv_f32", @"gemv_bf16", @"gemv_q8_0",
            @"gemv_q8_0_small", @"gemv_q4_k", @"gemv_q5_k", @"gemv_q6_k",
            @"hc_grouped_rmsnorm", @"hc_down_inject_silu_q8_0", @"hc_up_collapse_q6_k", @"hc_silu_scale_inject",
            @"hc_gate_collapse", @"hc_combine", @"hc_combine_rmsnorm", @"ffn_shexp_combine_rmsnorm",
            @"ple_gate_norm", @"ple_dilated_conv_inject", @"gdn_conv1d_silu",
            @"gdn_recurrence_decode", @"gdn_recurrence_decode_bf16", @"gdn_rmsnorm_sigmoid_gate", @"qsa_qknorm_rope_kvstore", @"qsa_attn_decode_dense",
            @"moe_router_topk8", @"moe_fused_gate_up_swiglu_iq4_xs", @"moe_down_sum_q4_k", @"shexp_fused_gate_up_swiglu_q8_0",
            @"swiglu_vec", @"add_gated_shared_expert", @"argmax_vocab_stage1", @"argmax_vocab_stage2",
            // Batched + MTP + QSA Indexer pipelines
            @"embed_q5_k_4stream_batch", @"gemm_f32_batch", @"gemm_bf16_batch", @"gemm_q8_0_batch",
            @"gemm_q4_k_batch", @"gemm_q5_k_batch", @"gemm_q6_k_batch", @"gemm_q6_k_b5",
            @"gemm_f32_sg32", @"gemm_q8_0_sg32", @"gemm_q4_k_sg32", @"gemm_q5_k_sg32",
            @"gemm_q6_k_sg32", @"gemm_q8_0_sg64", @"gemm_q4_k_sg64", @"gemm_q5_k_sg64",
            @"gemm_q6_k_sg64", @"gemm_q8_0_sg8_splash", @"gemm_q5_k_sg8_splash", @"gemm_q6_k_sg8",
            @"hc_silu_scale_inject_batch", @"hc_down_inject_silu_q8_0_batch", @"hc_up_collapse_q6_k_batch", @"hc_gate_collapse_batch",
            @"shexp_fused_gate_up_swiglu_q8_0_batch", @"hc_grouped_rmsnorm_batch", @"hc_combine_rmsnorm_batch", @"ffn_shexp_combine_rmsnorm_batch",
            @"ple_gate_norm_batch", @"ple_dilated_conv_inject_batch", @"gdn_conv1d_silu_batch", @"gdn_conv1d_silu_par_batch",
            @"gdn_recurrence_batch", @"gdn_recurrence_batch_bf16", @"gdn_rmsnorm_sigmoid_gate_batch", @"qsa_qknorm_rope_kvstore_batch", @"qsa_attn_batch_causal",
            @"moe_router_topk8_batch", @"moe_fused_gate_up_swiglu_iq4_xs_batch", @"moe_down_sum_q4_k_batch", @"moe_group_tokens_by_expert",
            @"moe_fused_gate_up_swiglu_iq4_xs_grouped", @"moe_down_sum_q4_k_grouped", @"moe_group_b256", @"moe_gate_up_iq4_xs_sg8_grouped",
            @"moe_down_q4_k_noatomic_grouped", @"moe_down_q4_k_sg16_h16_grouped", @"moe_down_q4_k_sg32_u4_grouped",
            @"moe_down_q4_k_bm64_grouped", @"gemm_q5_k_splash_bm32", @"gemm_q8_0_splash_bm32",
            @"gemm_q6_k_splash_bm32", @"gemm_bf16_splash_bm32", @"gemm_f32_splash_bm32",
            @"ane_stage_x_f32_to_f16_T", @"ane_stage_w_q5k_to_f16", @"ane_stage_w_q8_0_qsa_g_to_f16",
            @"gdn_conv1d_silu_par_s8192", @"gdn_conv1d_tail_s8192", @"gdn_rmsnorm_sigmoid_gate_ane_batch", @"ane_y_f16_T_to_f32",
            @"ple_dilated_conv_inject_tree", @"ple_hist_advance_path", @"gdn_conv1d_silu_tree", @"gdn_conv1d_advance_path_all30",
            @"gdn_recurrence_tree_bf16", @"qsa_qknorm_rope_kvstore_tree", @"qsa_qknorm_rope_kvstore_tree_q8",
            @"qsa_attn_tree_causal", @"qsa_attn_tree_causal_q8", @"qsa_attn_tree_sparse",
            @"spec_compact_tree_state", @"spec_compact_tree_state_q8",
            @"moe_reduce_top8_batch", @"zero_f32_buf",
            @"argmax_vocab_stage1_batch", @"argmax_vocab_stage2_batch", @"mtp_embed_hnorm_concat", @"mtp_embed_hnorm_concat_batch",
            @"moe_fused_gate_up_swiglu_q5_k", @"moe_down_sum_q5_k", @"repack_q6k_to_q4_0_shortlist", @"gemv_q4_0_soa",
            @"qsa_indexer_qk_pool_batch", @"qsa_indexer_pool_blocks", @"qsa_indexer_score_blocks", @"qsa_indexer_score_blocks_mma", @"qsa_attn_sparse_batch",
            @"qsa_indexer_topk512_v2", @"qsa_attn_sparse_gqa8_batch", @"qsa_attn_sparse_gqa8_splitk",
            @"qsa_attn_causal_gqa8_batch", @"qsa_attn_causal_gqa8_splitk", @"qsa_attn_splitk_reduce",
            // Sprint M/S: Q8_0_v2 Quantized QSA KV pipelines
            @"qsa_qknorm_rope_kvstore_q8", @"qsa_qknorm_rope_kvstore_batch_q8",
            @"qsa_attn_decode_dense_q8", @"qsa_attn_batch_causal_q8", @"qsa_attn_sparse_batch_q8",
            @"qsa_attn_sparse_gqa8_batch_q8_v2", @"qsa_attn_sparse_gqa8_splitk_q8_v2",
            @"qsa_attn_causal_gqa8_batch_q8_v2", @"qsa_attn_causal_gqa8_splitk_q8_v2",
            // Sprint M: 64-TG cooperative fused MoE router pipelines
            @"moe_router_gemv_topk8_batch", @"moe_router_gemv_topk8_bf16_batch", @"moe_router_gemv_topk8_q8_0_batch",
            // Sprint M: Certified Two-Stage Exact 248K LM Head pipelines
            @"repack_q6k_to_q4_0_full", @"gemm_q4_0_soa_b3", @"gemm_q4_0_soa_sg8",
            @"cert_lm_xnorm_reset", @"cert_lm_lb_top4_exact", @"cert_lm_collect_survivors",
            @"cert_lm_prep_indirect", @"cert_lm_q6k_survivors", @"cert_lm_q6k_fallback", @"cert_lm_final_argmax",
            // Sprint S: Speculative Verify + Exact GQA-8 MMA Sparse Prefill pipelines
            @"qsa_attn_tree_sparse_gqa8", @"qsa_attn_tree_sparse_gqa8_sk",
            @"qsa_attn_tree_sparse_gqa8_q8", @"qsa_attn_tree_sparse_gqa8_sk_q8",
            @"qsa_attn_sparse_gqa8_verify_shared", @"qsa_attn_sparse_gqa8_verify_shared_sk",
            @"qsa_attn_sparse_gqa8_verify_shared_q8", @"qsa_attn_sparse_gqa8_verify_shared_sk_q8",
            @"qsa_indexer_union_topk512_verify",
            @"qsa_attn_sparse_gqa8_mma", @"qsa_attn_sparse_gqa8_mma_q8",
            // Sprint T: Dense decode B=2..8, Worklist MoE prefill, WY-32 GDN & HC prefill, 1-CB MTP
            @"gemm_q5_k_b8_fast", @"gemm_q8_0_b8_fast", @"gemm_q4_k_b8_fast", @"gemm_bf16_b8_fast",
            @"hc_down_silu_q8_0_b8_fast", @"hc_up_collapse_q6_k_b8_fast",
            @"shexp_fused_gate_up_swiglu_q8_0_b8_fast", @"moe_router_gemv_topk8_b8_fast",
            @"lm_head_q4_0_b8_fast",
            @"moe_group_hist_par", @"moe_group_scan_worklist", @"moe_group_scatter_par",
            @"moe_gate_up_iq4_xs_wl_bm16_bn64", @"moe_gate_up_iq4_xs_wl_bn32",
            @"moe_gate_up_iq4_xs_wl_bn16", @"moe_gate_up_iq4_xs_wl_bn8",
            @"moe_down_q4_k_wl_bm32_bn64", @"moe_down_q4_k_wl_bm64_bn32",
            @"moe_down_q4_k_wl_bm64_bn16", @"moe_down_q4_k_wl_bm64_bn8",
            @"gdn_wy32_prep_hk", @"gdn_recurrence_chunk_wy_bf16",
            @"hc_up_collapse_q6_k_prefill_bm32", @"gemm_q8_0_bm32_bn64_smallm",
            @"mtp_chain_embed_hnorm_concat", @"mtp_chain_argmax_stage1", @"mtp_chain_argmax_margin",
            @"mtp_chain_qknorm_rope_kvstore", @"mtp_chain_qknorm_rope_kvstore_q8",
            @"mtp_chain_qsa_dense", @"mtp_chain_qsa_dense_q8", @"mtp_chain_gemv_q4_0_soa"
        ];
        NSUInteger nPsos = psoNames.count;
        NSArray *psos = malm_build_psos_with_archive(e->device, lib, lib_hash, psoNames, NULL, NULL);
        NSUInteger pso_idx = 0;
        #define NEXT_PSO() ((psos[pso_idx] == [NSNull null]) ? (pso_idx++, (id<MTLComputePipelineState>)nil) : (id<MTLComputePipelineState>)psos[pso_idx++])
        e->p_embed_q5k           = NEXT_PSO();
        e->p_gemv_f32            = NEXT_PSO();
        e->p_gemv_bf16           = NEXT_PSO();
        e->p_gemv_q8_0           = NEXT_PSO();
        e->p_gemv_q8_0_small     = NEXT_PSO();
        e->p_gemv_q4_k           = NEXT_PSO();
        e->p_gemv_q5_k           = NEXT_PSO();
        e->p_gemv_q6_k           = NEXT_PSO();
        e->p_hc_rmsnorm          = NEXT_PSO();
        e->p_hc_down_silu_q8     = NEXT_PSO();
        e->p_hc_up_collapse_q6k  = NEXT_PSO();
        e->p_hc_silu_inj         = NEXT_PSO();
        e->p_hc_collapse         = NEXT_PSO();
        e->p_hc_combine          = NEXT_PSO();
        e->p_hc_combine_rmsnorm  = NEXT_PSO();
        e->p_ffn_shexp_comb_norm = NEXT_PSO();
        e->p_ple_gate_norm       = NEXT_PSO();
        e->p_ple_conv_inj        = NEXT_PSO();
        e->p_gdn_conv1d          = NEXT_PSO();
        e->p_gdn_recur           = NEXT_PSO();
        e->p_gdn_recur_bf16      = NEXT_PSO();
        e->p_gdn_gate_norm       = NEXT_PSO();
        e->p_qsa_qknorm_rope     = NEXT_PSO();
        e->p_qsa_attn_dense      = NEXT_PSO();
        e->p_moe_router          = NEXT_PSO();
        e->p_moe_gate_up_iq4xs   = NEXT_PSO();
        e->p_moe_down_q4k        = NEXT_PSO();
        e->p_shexp_gate_up_q8    = NEXT_PSO();
        e->p_swiglu              = NEXT_PSO();
        e->p_add_shexp           = NEXT_PSO();
        e->p_argmax1             = NEXT_PSO();
        e->p_argmax2             = NEXT_PSO();
        e->p_embed_q5k_b           = NEXT_PSO();
        e->p_gemm_f32_b            = NEXT_PSO();
        e->p_gemm_bf16_b           = NEXT_PSO();
        e->p_gemm_q8_0_b           = NEXT_PSO();
        e->p_gemm_q4_k_b           = NEXT_PSO();
        e->p_gemm_q5_k_b           = NEXT_PSO();
        e->p_gemm_q6_k_b           = NEXT_PSO();
        e->p_gemm_q6_k_b5          = NEXT_PSO();
        e->p_gemm_f32_sg32         = NEXT_PSO();
        e->p_gemm_q8_0_sg32        = NEXT_PSO();
        e->p_gemm_q4_k_sg32        = NEXT_PSO();
        e->p_gemm_q5_k_sg32        = NEXT_PSO();
        e->p_gemm_q6_k_sg32        = NEXT_PSO();
        e->p_gemm_q8_0_sg64        = NEXT_PSO();
        e->p_gemm_q4_k_sg64        = NEXT_PSO();
        e->p_gemm_q5_k_sg64        = NEXT_PSO();
        e->p_gemm_q6_k_sg64        = NEXT_PSO();
        e->p_gemm_q8_0_sg8         = NEXT_PSO();
        e->p_gemm_q5_k_sg8         = NEXT_PSO();
        e->p_gemm_q6_k_sg8         = NEXT_PSO();
        e->p_hc_silu_inj_b         = NEXT_PSO();
        e->p_hc_down_silu_q8_b     = NEXT_PSO();
        e->p_hc_up_collapse_q6k_b  = NEXT_PSO();
        e->p_hc_collapse_b         = NEXT_PSO();
        e->p_shexp_gate_up_q8_b    = NEXT_PSO();
        e->p_hc_rmsnorm_b          = NEXT_PSO();
        e->p_hc_combine_rmsnorm_b  = NEXT_PSO();
        e->p_ffn_shexp_comb_norm_b = NEXT_PSO();
        e->p_ple_gate_norm_b       = NEXT_PSO();
        e->p_ple_conv_inj_b        = NEXT_PSO();
        e->p_gdn_conv1d_b          = NEXT_PSO();
        e->p_gdn_conv1d_par_b      = NEXT_PSO();
        e->p_gdn_recur_b           = NEXT_PSO();
        e->p_gdn_recur_b_bf16      = NEXT_PSO();
        e->p_gdn_gate_norm_b       = NEXT_PSO();
        e->p_qsa_qknorm_rope_b     = NEXT_PSO();
        e->p_qsa_attn_causal_b     = NEXT_PSO();
        e->p_moe_router_b          = NEXT_PSO();
        e->p_moe_gate_up_iq4xs_b   = NEXT_PSO();
        e->p_moe_down_q4k_b        = NEXT_PSO();
        e->p_moe_group_exp         = NEXT_PSO();
        e->p_moe_gate_up_iq4xs_g   = NEXT_PSO();
        e->p_moe_down_q4k_g        = NEXT_PSO();
        e->p_moe_group_b256        = NEXT_PSO();
        e->p_moe_gate_up_iq4xs_sg8_g = NEXT_PSO();
        e->p_moe_down_q4k_noat_g   = NEXT_PSO();
        e->p_moe_down_q4k_sg16_h16_g = NEXT_PSO();
        e->p_moe_down_q4k_sg32_u4_g  = NEXT_PSO();
        e->p_moe_down_q4k_bm64_g     = NEXT_PSO();
        e->p_gemm_q5_k_splash_bm32   = NEXT_PSO();
        e->p_gemm_q8_0_splash_bm32   = NEXT_PSO();
        e->p_gemm_q6_k_splash_bm32   = NEXT_PSO();
        e->p_gemm_bf16_splash_bm32   = NEXT_PSO();
        e->p_gemm_f32_splash_bm32    = NEXT_PSO();
        e->p_ane_stage_x             = NEXT_PSO();
        e->p_ane_stage_w_q5k         = NEXT_PSO();
        e->p_ane_stage_w_q8_qsa_g    = NEXT_PSO();
        e->p_gdn_conv1d_par_s8192    = NEXT_PSO();
        e->p_gdn_conv1d_tail_s8192   = NEXT_PSO();
        e->p_gdn_gate_norm_ane_b     = NEXT_PSO();
        e->p_ane_y_f16_T_to_f32      = NEXT_PSO();
        e->p_ple_conv_inj_tree       = NEXT_PSO();
        e->p_ple_hist_adv_path       = NEXT_PSO();
        e->p_gdn_conv1d_tree         = NEXT_PSO();
        e->p_gdn_conv1d_adv_all30    = NEXT_PSO();
        e->p_gdn_recur_tree_bf16     = NEXT_PSO();
        e->p_qsa_qknorm_rope_tree    = NEXT_PSO();
        e->p_qsa_qknorm_rope_tree_q8 = NEXT_PSO();
        e->p_qsa_attn_tree_causal    = NEXT_PSO();
        e->p_qsa_attn_tree_causal_q8 = NEXT_PSO();
        e->p_qsa_attn_tree_sparse    = NEXT_PSO();
        e->p_spec_compact_tree       = NEXT_PSO();
        e->p_spec_compact_tree_q8    = NEXT_PSO();
        e->p_moe_reduce_top8_b       = NEXT_PSO();
        e->p_zero_f32              = NEXT_PSO();
        e->p_argmax1_b             = NEXT_PSO();
        e->p_argmax2_b             = NEXT_PSO();
        e->p_mtp_embed_hnorm       = NEXT_PSO();
        e->p_mtp_embed_hnorm_b     = NEXT_PSO();
        e->p_moe_gate_up_q5k       = NEXT_PSO();
        e->p_moe_down_q5k          = NEXT_PSO();
        e->p_repack_q4_0_draft     = NEXT_PSO();
        e->p_gemv_q4_0_soa         = NEXT_PSO();
        e->p_qsa_idx_qk_b          = NEXT_PSO();
        e->p_qsa_idx_pool          = NEXT_PSO();
        e->p_qsa_idx_score         = NEXT_PSO();
        e->p_qsa_idx_score_mma     = NEXT_PSO();
        e->p_qsa_attn_sparse_b     = NEXT_PSO();
        e->p_qsa_idx_topk512       = NEXT_PSO();
        e->p_qsa_attn_sparse_gqa8_b  = NEXT_PSO();
        e->p_qsa_attn_sparse_gqa8_sk = NEXT_PSO();
        e->p_qsa_attn_causal_gqa8_b  = NEXT_PSO();
        e->p_qsa_attn_causal_gqa8_sk = NEXT_PSO();
        e->p_qsa_attn_splitk_red     = NEXT_PSO();
        e->p_qsa_qknorm_rope_q8         = NEXT_PSO();
        e->p_qsa_qknorm_rope_b_q8       = NEXT_PSO();
        e->p_qsa_attn_dense_q8          = NEXT_PSO();
        e->p_qsa_attn_causal_b_q8       = NEXT_PSO();
        e->p_qsa_attn_sparse_b_q8       = NEXT_PSO();
        e->p_qsa_attn_sparse_gqa8_b_q8  = NEXT_PSO();
        e->p_qsa_attn_sparse_gqa8_sk_q8 = NEXT_PSO();
        e->p_qsa_attn_causal_gqa8_b_q8  = NEXT_PSO();
        e->p_qsa_attn_causal_gqa8_sk_q8 = NEXT_PSO();
        e->p_moe_router_gemv_b          = NEXT_PSO();
        e->p_moe_router_gemv_bf16_b     = NEXT_PSO();
        e->p_moe_router_gemv_q8_b       = NEXT_PSO();
        e->p_repack_q4_0_full           = NEXT_PSO();
        e->p_gemm_q4_0_b3               = NEXT_PSO();
        e->p_gemm_q4_0_sg8              = NEXT_PSO();
        e->p_cert_xnorm                 = NEXT_PSO();
        e->p_cert_lb_top4               = NEXT_PSO();
        e->p_cert_collect               = NEXT_PSO();
        e->p_cert_prep_ind              = NEXT_PSO();
        e->p_cert_q6k_surv              = NEXT_PSO();
        e->p_cert_q6k_fall              = NEXT_PSO();
        e->p_cert_final_arg             = NEXT_PSO();
        e->p_qsa_attn_tree_sparse_gqa8       = NEXT_PSO();
        e->p_qsa_attn_tree_sparse_gqa8_sk    = NEXT_PSO();
        e->p_qsa_attn_tree_sparse_gqa8_q8    = NEXT_PSO();
        e->p_qsa_attn_tree_sparse_gqa8_sk_q8 = NEXT_PSO();
        e->p_qsa_attn_sparse_verify_sh       = NEXT_PSO();
        e->p_qsa_attn_sparse_verify_sh_sk    = NEXT_PSO();
        e->p_qsa_attn_sparse_verify_sh_q8    = NEXT_PSO();
        e->p_qsa_attn_sparse_verify_sh_sk_q8 = NEXT_PSO();
        e->p_qsa_idx_union_verify            = NEXT_PSO();
        e->p_qsa_attn_sparse_gqa8_mma        = NEXT_PSO();
        e->p_qsa_attn_sparse_gqa8_mma_q8     = NEXT_PSO();
        e->p_gemm_q5_k_b8_fast               = NEXT_PSO();
        e->p_gemm_q8_0_b8_fast               = NEXT_PSO();
        e->p_gemm_q4_k_b8_fast               = NEXT_PSO();
        e->p_gemm_bf16_b8_fast               = NEXT_PSO();
        e->p_hc_down_silu_q8_b8_fast         = NEXT_PSO();
        e->p_hc_up_collapse_q6k_b8_fast      = NEXT_PSO();
        e->p_shexp_gate_up_q8_b8_fast        = NEXT_PSO();
        e->p_moe_router_gemv_b8_fast         = NEXT_PSO();
        e->p_lm_head_q4_0_b8_fast            = NEXT_PSO();
        e->p_moe_grp_hist                    = NEXT_PSO();
        e->p_moe_grp_scan                    = NEXT_PSO();
        e->p_moe_grp_scat                    = NEXT_PSO();
        e->p_moe_gu_wl_64                    = NEXT_PSO();
        e->p_moe_gu_wl_32                    = NEXT_PSO();
        e->p_moe_gu_wl_16                    = NEXT_PSO();
        e->p_moe_gu_wl_8                     = NEXT_PSO();
        e->p_moe_dn_wl_64                    = NEXT_PSO();
        e->p_moe_dn_wl_32                    = NEXT_PSO();
        e->p_moe_dn_wl_16                    = NEXT_PSO();
        e->p_moe_dn_wl_8                     = NEXT_PSO();
        e->p_gdn_wy32_prep_hk                = NEXT_PSO();
        e->p_gdn_recur_wy_bf16               = NEXT_PSO();
        e->p_hc_up_col_prefill               = NEXT_PSO();
        e->p_gemm_q8_0_smallm                = NEXT_PSO();
        e->p_mtp_chain_embed                 = NEXT_PSO();
        e->p_mtp_chain_argmax1               = NEXT_PSO();
        e->p_mtp_chain_argmax_margin         = NEXT_PSO();
        e->p_mtp_chain_qknorm                = NEXT_PSO();
        e->p_mtp_chain_qknorm_q8             = NEXT_PSO();
        e->p_mtp_chain_qsa_dense             = NEXT_PSO();
        e->p_mtp_chain_qsa_dense_q8          = NEXT_PSO();
        e->p_mtp_chain_gemv_q4_0_soa         = NEXT_PSO();
        #undef NEXT_PSO
        if (pso_idx != nPsos) {
            fprintf(stderr, "malm_qwen4: PSO table mismatch (%lu != %lu)\n",
                    (unsigned long)pso_idx, (unsigned long)nPsos);
            return 0;
        }

        const char *env_kv_q8   = getenv("MALM_KV_Q8");
        const char *env_kv_fp16 = getenv("MALM_KV_FP16");
        uint32_t want_q8 = 0u;
        if (env_kv_fp16 && atoi(env_kv_fp16) != 0) {
            want_q8 = 0u;
        } else if (env_kv_q8 != NULL) {
            want_q8 = (atoi(env_kv_q8) != 0) ? 1u : 0u;
        } else if (e->max_ctx >= 24576u) {
            // Auto-enable Q8_0_v2 KV at >=24K ctx: saves 248-660 MiB (keeps 24K-64K under 21.8 GiB Metal cap)
            // with cos_sim >= 0.99995 and faster 32K prefill; override via MALM_KV_FP16=1 or MALM_KV_Q8=0.
            want_q8 = 1u;
        }
        e->kv_q8 = (want_q8 &&
            e->p_qsa_qknorm_rope_q8 && e->p_qsa_qknorm_rope_b_q8 &&
            e->p_qsa_attn_dense_q8 && e->p_qsa_attn_causal_b_q8 && e->p_qsa_attn_sparse_b_q8 &&
            e->p_qsa_attn_sparse_gqa8_b_q8 && e->p_qsa_attn_sparse_gqa8_sk_q8 &&
            e->p_qsa_attn_causal_gqa8_b_q8 && e->p_qsa_attn_causal_gqa8_sk_q8) ? 1u : 0u;

        // Cache hot-path environment flags once at engine creation
        const char *env_k = getenv("MALM_MTP_K");
        e->env_mtp_k_override = env_k ? (atoi(env_k) <= 0 ? 0 : atoi(env_k)) : -1;
        const char *env_m = getenv("MALM_MTP_MARGIN");
        e->env_mtp_margin = env_m ? (float)atof(env_m) : 2.0f;
        const char *env_no_tj = getenv("MALM_NO_TOOL_JUMP");
        e->env_no_tool_jump = (env_no_tj && atoi(env_no_tj) != 0) ? 1u : 0u;
        const char *env_no_pld = getenv("MALM_NO_PLD");
        e->env_no_pld = (env_no_pld && atoi(env_no_pld) != 0) ? 1u : 0u;
        const char *env_sam_min = getenv("MALM_SAM_MIN_LEN");
        e->env_sam_min_len = env_sam_min ? ((atoi(env_sam_min) >= 2) ? (uint32_t)atoi(env_sam_min) : 2u) : 8u;
        const char *env_rec = getenv("MALM_TOKEN_RECYCLE");
        e->env_allow_recycle = (!env_rec || atoi(env_rec) != 0) ? 1u : 0u;
        const char *env_rh = getenv("MALM_RECYCLE_MIN_HITS");
        e->env_recycle_min_hits = (env_rh && atoi(env_rh) >= 1) ? (uint32_t)atoi(env_rh) : 2u;
        const char *env_rm = getenv("MALM_RECYCLE_MAX");
        e->env_recycle_max = (env_rm && atoi(env_rm) >= 0) ? (uint32_t)atoi(env_rm) : 2u;
        e->env_spec_profile = getenv("MALM_SPEC_PROFILE") ? 1u : 0u;
        e->env_gpu_time     = getenv("MALM_GPU_TIME") ? 1u : 0u;
        e->env_debug        = getenv("MALM_DEBUG") ? 1u : 0u;
        const char *env_tree = getenv("MALM_DF2_TREE");
        e->env_df2_tree     = (!env_tree || atoi(env_tree) != 0) ? 1u : 0u;
        const char *env_pchunk = getenv("MALM_PREFILL_CHUNK");
        uint32_t pchunk = (env_pchunk && atoi(env_pchunk) > 0) ? (uint32_t)atoi(env_pchunk) : MALM_MAX_BATCH;
        if (pchunk > MALM_MAX_BATCH) pchunk = MALM_MAX_BATCH;
        e->env_prefill_chunk = pchunk;
        const char *env_vsh = getenv("MALM_VERIFY_SHARED");
        if (!env_vsh || strcmp(env_vsh, "1") == 0 || strcmp(env_vsh, "union") == 0) {
            e->env_verify_shared_mode = 0u; // exact union (lossless default)
        } else if (strcmp(env_vsh, "0") == 0 || strcmp(env_vsh, "off") == 0) {
            e->env_verify_shared_mode = 1u; // off
        } else if (strcmp(env_vsh, "2") == 0 || strcmp(env_vsh, "anchor") == 0) {
            e->env_verify_shared_mode = 2u; // anchor
        } else {
            e->env_verify_shared_mode = 0u;
        }
        const char *env_no_wl = getenv("MALM_NO_MOE_WL");
        e->env_no_moe_wl = (env_no_wl && atoi(env_no_wl) != 0) ? 1u : 0u;
        const char *env_mc = getenv("MALM_MTP_CHAIN");
        e->env_mtp_chain = (env_mc && atoi(env_mc) != 0) ? 1 : 0; // 0 = adaptive multi-CB default (faster on real workloads; 1 = opt-in fixed-K 1-CB)
        const char *env_mck = getenv("MALM_MTP_CHAIN_K");
        e->env_mtp_chain_k = (env_mck && atoi(env_mck) > 0) ? (uint32_t)atoi(env_mck) : 0u;
        malm_hybrid_spec_init(&e->hybrid_spec, e->has_dflash2, e->has_mtp);
        malm_ane_init(&e->ane, e->device);

        size_t MB = (size_t)MALM_MAX_BATCH;
        e->b_tokens_in     = alloc_shared(e->device, MB * sizeof(uint32_t));
        e->b_R             = alloc_shared(e->device, MB * 8192 * sizeof(float));
        e->b_xhat          = alloc_shared(e->device, MB * 8192 * sizeof(float));
        e->b_hc_u          = alloc_shared(e->device, MB * 260 * sizeof(float));
        e->b_hc_lo         = alloc_shared(e->device, MB * 256 * sizeof(float));
        e->b_hc_inj        = alloc_shared(e->device, MB * 4 * sizeof(float));
        e->b_hc_g          = alloc_shared(e->device, MB * 8192 * sizeof(float));
        e->b_cur           = alloc_shared(e->device, MB * 2048 * sizeof(float));
        e->b_sub_out       = alloc_shared(e->device, MB * 2048 * sizeof(float));

        e->b_emb_ple       = alloc_shared(e->device, MB * 2048 * sizeof(float));
        e->b_emb_ple_alt   = alloc_shared(e->device, MB * 2048 * sizeof(float));
        e->b_ple_V         = alloc_shared(e->device, MB * 2048 * sizeof(float));
        e->b_ple_G         = alloc_shared(e->device, MB * 8192 * sizeof(float));
        e->b_ple_Ghat      = alloc_shared(e->device, MB * 8192 * sizeof(float));
        e->b_ple_hist      = alloc_shared(e->device, 9 * 8192 * sizeof(float));
        e->b_ple_hist_ckpt = alloc_shared(e->device, 9 * 8192 * sizeof(float));

        e->b_qkvz          = alloc_shared(e->device, MB * 12288 * sizeof(float));
        e->b_qkv_conv      = alloc_shared(e->device, MB * 8192 * sizeof(float));
        e->b_beta_alpha    = alloc_shared(e->device, MB * 64 * sizeof(float));
        e->b_gdn_o         = alloc_shared(e->device, MB * 4096 * sizeof(float));
        e->b_gdn_y         = alloc_shared(e->device, MB * 4096 * sizeof(float));
        // Alias PLE K (only Layer 1 before GDN) over b_qkvz (-16 MiB permanent wired GPU RAM!)
        e->b_ple_K         = e->b_qkvz;
        const char *env_gdn_fp32 = getenv("MALM_GDN_FP32");
        e->gdn_bf16 = (!(env_gdn_fp32 && atoi(env_gdn_fp32) != 0) &&
                       e->p_gdn_recur_bf16 != nil && e->p_gdn_recur_b_bf16 != nil) ? 1u : 0u;
        e->gdn_tape_pending = 0u;

        size_t S_bytes     = 30ULL * 32ULL * 128ULL * 128ULL * (e->gdn_bf16 ? sizeof(uint16_t) : sizeof(float));
        e->b_gdn_S         = alloc_shared(e->device, S_bytes);
        size_t cs_bytes    = 30ULL * 3ULL * 8192ULL * sizeof(float);
        e->b_gdn_cstate    = alloc_shared(e->device, cs_bytes);
        e->b_gdn_cstate_ckpt = alloc_shared(e->device, cs_bytes);

        e->b_spec_qkvz           = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 12288ULL * sizeof(float));
        e->b_spec_qkv_conv       = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 8192ULL * sizeof(float));
        e->b_spec_beta_alpha     = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 64ULL * sizeof(float));
        e->b_spec_qkv_conv_alt   = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 8192ULL * sizeof(float));
        e->b_spec_beta_alpha_alt = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 64ULL * sizeof(float));

        // Alias disjoint QSA activation buffers over GDN buffers (-32 MiB permanent wired GPU RAM!)
        e->b_Q_full        = e->b_qkvz;
        e->b_K_raw         = alloc_shared(e->device, MB * 512 * sizeof(float));
        e->b_V_raw         = alloc_shared(e->device, MB * 512 * sizeof(float));
        e->b_Q_rot         = e->b_gdn_o;
        e->b_G_attn        = e->b_gdn_y;
        e->b_attn_o        = alloc_shared(e->device, MB * 4096 * sizeof(float));
        // Q/K normalization has finished reading both projections at the barrier
        // before attention. Reuse their storage until the reduction's final barrier.
        _Static_assert(MALM_QSA_PARTIAL_SLOTS * 16u * 256u <= MALM_MAX_BATCH * 8192u, "Q scratch");
        _Static_assert(MALM_QSA_PARTIAL_SLOTS * 16u * 2u <= MALM_MAX_BATCH * 512u, "K scratch");
        e->b_attn_part_o   = e->b_Q_full;
        e->b_attn_part_ml  = e->b_K_raw;
        if (e->kv_q8) {
            size_t kv_1layer = (size_t)e->max_ctx * 2ULL * 256ULL * sizeof(int8_t);
            size_t sc_1layer = (size_t)e->max_ctx * 2ULL * 8ULL * sizeof(uint16_t);
            e->b_K_cache      = alloc_shared(e->device, 10ULL * kv_1layer);
            e->b_V_cache      = alloc_shared(e->device, 10ULL * kv_1layer);
            e->b_K_scales     = alloc_shared(e->device, 10ULL * sc_1layer);
            e->b_V_scales     = alloc_shared(e->device, 10ULL * sc_1layer);
            e->b_mtp_K_cache  = alloc_shared(e->device, kv_1layer);
            e->b_mtp_V_cache  = alloc_shared(e->device, kv_1layer);
            e->b_mtp_K_scales = alloc_shared(e->device, sc_1layer);
            e->b_mtp_V_scales = alloc_shared(e->device, sc_1layer);
        } else {
            size_t kv_1layer = (size_t)e->max_ctx * 2ULL * 256ULL * sizeof(uint16_t);
            e->b_K_cache      = alloc_shared(e->device, 10ULL * kv_1layer);
            e->b_V_cache      = alloc_shared(e->device, 10ULL * kv_1layer);
            e->b_K_scales     = nil;
            e->b_V_scales     = nil;
            e->b_mtp_K_cache  = alloc_shared(e->device, kv_1layer);
            e->b_mtp_V_cache  = alloc_shared(e->device, kv_1layer);
            e->b_mtp_K_scales = nil;
            e->b_mtp_V_scales = nil;
        }

        uint32_t max_blocks = (e->max_ctx + 3u) >> 2;
        e->b_idx_q_raw        = alloc_shared(e->device, MB * 512 * sizeof(float));
        e->b_idx_k_raw_tmp    = alloc_shared(e->device, MB * 128 * sizeof(float));
        e->b_idx_q_rot        = alloc_shared(e->device, MB * 512 * sizeof(float));
        e->b_idx_k_raw_cache  = alloc_shared(e->device, 11ULL * (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float));
        e->b_idx_k_pool_cache = alloc_shared(e->device, 11ULL * (size_t)max_blocks * 128ULL * sizeof(uint16_t));
        e->b_idx_scores       = alloc_shared(e->device, MB * (size_t)max_blocks * sizeof(float));
        e->b_idx_sel_pos      = alloc_shared(e->device, MB * MALM_QSA_MAX_SEL * sizeof(uint32_t));
        e->b_idx_sel_len      = alloc_shared(e->device, MB * sizeof(uint32_t));

        e->b_router_logits  = alloc_shared(e->device, MB * 256 * sizeof(float));
        e->b_router_scratch = alloc_shared(e->device, (MALM_MAX_SPEC_M * 256u + 16u) * sizeof(uint32_t));
        e->b_top_ids       = alloc_shared(e->device, MB * 8 * sizeof(uint32_t));
        e->b_top_w         = alloc_shared(e->device, MB * 8 * sizeof(float));
        e->b_moe_exp_pairs   = alloc_shared(e->device, 256ULL * MB * sizeof(uint32_t));
        e->b_moe_exp_cnt     = alloc_shared(e->device, 256ULL * sizeof(uint32_t));
        e->b_moe_active_exps = alloc_shared(e->device, 256ULL * sizeof(uint32_t));
        e->b_moe_active_cnt  = alloc_shared(e->device, sizeof(uint32_t));
        e->b_moe_hist_part   = alloc_shared(e->device, 64ULL * 256ULL * sizeof(uint16_t)); // 32 KiB
        e->b_moe_work_pool   = alloc_shared(e->device, 3072ULL * 8ULL);                    // 24 KiB
        e->b_moe_indirect    = alloc_shared(e->device, 8ULL * 16ULL);                      // 128 B
        e->b_moe_h         = alloc_shared(e->device, MB * 8 * 512 * sizeof(float));
        e->b_moe_h_down    = alloc_shared(e->device, MB * 8 * 2048 * sizeof(float));
        e->b_shexp_g       = alloc_shared(e->device, MB * 512 * sizeof(float));
        e->b_shexp_u       = alloc_shared(e->device, MB * 512 * sizeof(float));
        e->b_shexp_h       = alloc_shared(e->device, MB * 512 * sizeof(float));
        e->b_shexp_y       = alloc_shared(e->device, MB * 2048 * sizeof(float));

        e->b_logits        = alloc_shared(e->device, MALM_MAX_SPEC_M * 248320ULL * sizeof(float));
        e->b_arg_val       = alloc_shared(e->device, MALM_MAX_SPEC_M * 256ULL * sizeof(float));
        e->b_arg_idx       = alloc_shared(e->device, MALM_MAX_SPEC_M * 256ULL * sizeof(uint32_t));
        e->b_out_tok       = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));

        e->b_mtp_h_pending = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_mtp_h_next    = alloc_shared(e->device, 8192 * sizeof(float));
        // Alias blk.40 eh_cat (only after trunk finishes!) over b_moe_h_down (-32 MiB permanent wired GPU RAM!)
        e->b_mtp_eh_cat    = e->b_moe_h_down;
        e->b_mtp_R         = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_mtp_chain_state = alloc_shared(e->device, 256ULL); // 80 B MalmMtpChainState (aligned)

        // Allocate live token mirror (multi-session LRU slots allocate lazily on demand in pageable CPU RAM!)
        e->live_tokens = (uint32_t *)calloc(e->max_ctx, sizeof(uint32_t));
        malm_sam_init(&e->sam, e->max_ctx);
        malm_recycle_init(&e->recycle);
        memset(e->prefix_slots, 0, sizeof(e->prefix_slots));
        e->prefix_lru_tick = 0;
        e->prefix_cache_bytes = 0;

        // Sprint S: Crash-safe NVMe persistent prefix cache (header-only startup scan, F_NOCACHE, XXH64)
        {
            uint64_t slab_sizes[16] = {0};
            for (uint64_t si = 0; si < e->n_slabs; ++si) {
                slab_sizes[si] = (uint64_t)e->slabs[si].length;
            }
            struct stat s2st;
            uint64_t s2_size = (stat(s2path, &s2st) == 0) ? (uint64_t)s2st.st_size : 0ULL;
            MalmDiskCacheCompat dc_compat;
            memset(&dc_compat, 0, sizeof(dc_compat));
            dc_compat.model_fingerprint = malm_disk_cache_compute_model_fingerprint(
                slab_sizes, e->n_slabs, e->refs, sizeof(e->refs), shard2_data_offset, s2_size
            );
            dc_compat.kv_q8       = e->kv_q8;
            dc_compat.gdn_bf16    = e->gdn_bf16;
            dc_compat.has_indexer = (e->has_indexer && e->max_ctx > 2051u) ? 1u : 0u;
            dc_compat.has_mtp     = e->has_mtp;
            dc_compat.ctx_cap     = e->max_ctx;
            e->disk_cache         = NULL;
            (void)malm_disk_cache_init(&e->disk_cache, &dc_compat, NULL);
        }

        // Build Certified Full-248K Q4_0 SoA Sketch (273.8 MiB) reused by BOTH exact greedy LM head
        // AND blk.40 draft shortlist (eliminates separate 94.5 MiB draft buffer -> +179 MiB net RAM,
        // more than offset by -330 MiB Q8 KV cache and -60 MiB ReplaySSM single-S = -210 MiB net!).
        // Escape hatch: MALM_NO_CERTIFIED_LM=1 reverts to legacy 82K draft shortlist + full Q6_K LM head.
        const char *env_full_draft = getenv("MALM_DRAFT_FULL_VOCAB");
        e->use_draft_shortlist = (
            e->has_mtp &&
            e->refs[4].elem_type == 14u &&
            e->p_repack_q4_0_draft != nil &&
            e->p_gemv_q4_0_soa != nil &&
            !(env_full_draft && atoi(env_full_draft) != 0)
        ) ? 1u : 0u;

        const char *env_no_cert = getenv("MALM_NO_CERTIFIED_LM");
        e->use_certified_lm = (
            e->refs[4].elem_type == 14u &&
            e->p_repack_q4_0_full != nil &&
            e->p_gemv_q4_0_soa != nil &&
            e->p_gemm_q4_0_b3 != nil &&
            e->p_gemm_q4_0_sg8 != nil &&
            e->p_cert_xnorm != nil &&
            e->p_cert_lb_top4 != nil &&
            e->p_cert_collect != nil &&
            e->p_cert_prep_ind != nil &&
            e->p_cert_q6k_surv != nil &&
            e->p_cert_q6k_fall != nil &&
            e->p_cert_final_arg != nil &&
            !(env_no_cert && atoi(env_no_cert) != 0)
        ) ? 1u : 0u;

        if (e->use_certified_lm) {
            e->b_draft_lm_qs   = alloc_shared(e->device, (size_t)MALM_FULL_VOCAB * 64ULL * 16ULL);
            e->b_draft_lm_sc   = alloc_shared(e->device, (size_t)MALM_FULL_VOCAB * 64ULL * sizeof(uint16_t));
            e->b_lm_sketch_err = alloc_shared(e->device, (size_t)MALM_FULL_VOCAB * sizeof(float));
            e->b_cert_xnorm    = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(float));
            e->b_cert_lb_val   = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(float));
            e->b_cert_lb_idx   = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));
            e->b_cert_surv_cnt = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));
            e->b_cert_surv_ids = alloc_shared(e->device, (size_t)MALM_MAX_SPEC_M * MALM_CERT_SURV_CAP * sizeof(uint32_t));
            e->b_cert_surv_val = alloc_shared(e->device, (size_t)MALM_MAX_SPEC_M * MALM_CERT_SURV_CAP * sizeof(float));
            e->b_cert_indirect = alloc_shared(e->device, 8ULL * sizeof(uint32_t));

            if (!e->b_draft_lm_qs || !e->b_draft_lm_sc || !e->b_lm_sketch_err ||
                !e->b_cert_xnorm || !e->b_cert_lb_val || !e->b_cert_lb_idx ||
                !e->b_cert_surv_cnt || !e->b_cert_surv_ids || !e->b_cert_surv_val || !e->b_cert_indirect) {
                fprintf(stderr, "malm_qwen4: certified 248K sketch alloc failed; falling back to full Q6_K LM head\n");
                e->b_draft_lm_qs = nil; e->b_draft_lm_sc = nil; e->b_lm_sketch_err = nil;
                e->b_cert_xnorm = nil; e->b_cert_lb_val = nil; e->b_cert_lb_idx = nil;
                e->b_cert_surv_cnt = nil; e->b_cert_surv_ids = nil; e->b_cert_surv_val = nil; e->b_cert_indirect = nil;
                e->use_certified_lm = 0u;
            } else {
                uint32_t cfg[4] = { MALM_FULL_VOCAB, 0u, 0u, 0u };
                id<MTLCommandBuffer> rcb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> renc = [rcb computeCommandEncoder];
                [renc setComputePipelineState:e->p_repack_q4_0_full];
                [renc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:0];
                [renc setBuffer:e->b_draft_lm_qs   offset:0 atIndex:1];
                [renc setBuffer:e->b_draft_lm_sc   offset:0 atIndex:2];
                [renc setBuffer:e->b_lm_sketch_err offset:0 atIndex:3];
                [renc setBytes:cfg length:sizeof(cfg) atIndex:4];
                [renc dispatchThreadgroups:MTLSizeMake(MALM_FULL_VOCAB, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [renc endEncoding];
                [rcb commit];
                [rcb waitUntilCompleted];
                uint32_t nonzero_sc = 0u;
                const uint16_t *sc_ptr = (const uint16_t *)e->b_draft_lm_sc.contents;
                for (uint32_t i = 0u; i < 256u; ++i) {
                    if (sc_ptr[i] != 0u) { nonzero_sc = 1u; break; }
                }
                if (rcb.error || !nonzero_sc) {
                    fprintf(stderr, "malm_qwen4: certified 248K sketch repack failed (%s); falling back to full Q6_K LM head\n",
                            rcb.error ? rcb.error.localizedDescription.UTF8String : "all-zero scales");
                    e->b_draft_lm_qs = nil; e->b_draft_lm_sc = nil; e->b_lm_sketch_err = nil;
                    e->b_cert_xnorm = nil; e->b_cert_lb_val = nil; e->b_cert_lb_idx = nil;
                    e->b_cert_surv_cnt = nil; e->b_cert_surv_ids = nil; e->b_cert_surv_val = nil; e->b_cert_indirect = nil;
                    e->use_certified_lm = 0u;
                }
            }
        }

        // Legacy 82K shortlist fallback if certified 248K sketch is disabled or failed to allocate
        if (!e->use_certified_lm && e->use_draft_shortlist) {
            e->b_draft_lm_qs = alloc_shared(e->device, (size_t)MALM_DRAFT_VOCAB * 64ULL * 16ULL);
            e->b_draft_lm_sc = alloc_shared(e->device, (size_t)MALM_DRAFT_VOCAB * 64ULL * sizeof(uint16_t));
            if (!e->b_draft_lm_qs || !e->b_draft_lm_sc) {
                fprintf(stderr, "malm_qwen4: draft shortlist alloc failed; falling back to full Q6_K LM head\n");
                e->b_draft_lm_qs = nil;
                e->b_draft_lm_sc = nil;
                e->use_draft_shortlist = 0u;
            } else {
                uint32_t cfg[4] = { MALM_DRAFT_VOCAB_BASE, MALM_DRAFT_VOCAB_SPEC_BASE, MALM_DRAFT_VOCAB, 0u };
                id<MTLCommandBuffer> rcb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> renc = [rcb computeCommandEncoder];
                [renc setComputePipelineState:e->p_repack_q4_0_draft];
                [renc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:0];
                [renc setBuffer:e->b_draft_lm_qs offset:0 atIndex:1];
                [renc setBuffer:e->b_draft_lm_sc offset:0 atIndex:2];
                [renc setBytes:cfg length:sizeof(cfg) atIndex:3];
                [renc dispatchThreadgroups:MTLSizeMake(MALM_DRAFT_VOCAB, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [renc endEncoding];
                [rcb commit];
                [rcb waitUntilCompleted];
                uint32_t nonzero_sc = 0u;
                const uint16_t *sc_ptr = (const uint16_t *)e->b_draft_lm_sc.contents;
                for (uint32_t i = 0u; i < 256u; ++i) {
                    if (sc_ptr[i] != 0u) { nonzero_sc = 1u; break; }
                }
                if (rcb.error || !nonzero_sc) {
                    fprintf(stderr, "malm_qwen4: draft shortlist repack failed (%s); falling back to full Q6_K LM head\n",
                            rcb.error ? rcb.error.localizedDescription.UTF8String : "all-zero scales");
                    e->b_draft_lm_qs = nil;
                    e->b_draft_lm_sc = nil;
                    e->use_draft_shortlist = 0u;
                }
            }
        }

        // Allocate multimodal scratch BEFORE residency set so 100% of ALL engine buffers are resident!
        e->p_embed_override_hc4_b       = make_pso(e->device, lib, @"embed_override_hc4_batch");
        e->p_mtp_override_eh_cat_b      = make_pso(e->device, lib, @"mtp_override_eh_cat_batch");
        e->p_qsa_qknorm_rope_mrope_b    = make_pso(e->device, lib, @"qsa_qknorm_rope_kvstore_mrope_batch");
        e->p_qsa_qknorm_rope_mrope_b_q8 = make_pso(e->device, lib, @"qsa_qknorm_rope_kvstore_mrope_batch_q8");
        e->p_qsa_idx_qk_mrope_b         = make_pso(e->device, lib, @"qsa_indexer_qk_pool_mrope_batch");
        e->p_qsa_idx_pool_mrope         = make_pso(e->device, lib, @"qsa_indexer_pool_blocks_mrope");
        e->b_img_embd      = alloc_shared(e->device, (size_t)MALM_MAX_BATCH * 2048ULL * sizeof(float));
        e->b_img_is_img    = alloc_shared(e->device, (size_t)MALM_MAX_BATCH * sizeof(uint8_t));
        e->b_mrope_pos     = alloc_shared(e->device, (size_t)MALM_MAX_BATCH * 4ULL * sizeof(int32_t));
        e->b_mrope_blk_pos = alloc_shared(e->device, (size_t)(MALM_MAX_BATCH / 4u + 2u) * 4ULL * sizeof(int32_t));

        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *rdesc = [MTLResidencySetDescriptor new];
            rdesc.initialCapacity = 112;
            NSError *rerr = nil;
            id<MTLResidencySet> rset = [e->device newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                id<MTLBuffer> all_bufs[] = {
                    e->b_tokens_in, e->b_R, e->b_xhat, e->b_hc_u, e->b_hc_lo, e->b_hc_inj, e->b_hc_g,
                    e->b_cur, e->b_sub_out, e->b_emb_ple, e->b_emb_ple_alt, e->b_ple_K, e->b_ple_V,
                    e->b_ple_G, e->b_ple_Ghat, e->b_ple_hist, e->b_ple_hist_ckpt,
                    e->b_qkvz, e->b_qkv_conv, e->b_beta_alpha, e->b_gdn_o, e->b_gdn_y,
                    e->b_gdn_S, e->b_gdn_cstate, e->b_gdn_cstate_ckpt,
                    e->b_spec_qkvz, e->b_spec_qkv_conv, e->b_spec_beta_alpha,
                    e->b_spec_qkv_conv_alt, e->b_spec_beta_alpha_alt,
                    e->b_Q_full, e->b_K_raw, e->b_V_raw, e->b_Q_rot, e->b_G_attn, e->b_attn_o,
                    e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                    e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
                    e->b_idx_q_raw, e->b_idx_k_raw_tmp, e->b_idx_q_rot, e->b_idx_k_raw_cache,
                    e->b_idx_k_pool_cache, e->b_idx_scores, e->b_idx_sel_pos, e->b_idx_sel_len,
                    e->b_router_logits, e->b_router_scratch, e->b_top_ids, e->b_top_w,
                    e->b_moe_exp_pairs, e->b_moe_exp_cnt, e->b_moe_active_exps, e->b_moe_active_cnt,
                    e->b_moe_hist_part, e->b_moe_work_pool, e->b_moe_indirect,
                    e->b_moe_h, e->b_moe_h_down, e->b_shexp_g, e->b_shexp_u, e->b_shexp_h, e->b_shexp_y,
                    e->b_logits, e->b_arg_val, e->b_arg_idx, e->b_out_tok,
                    e->b_mtp_h_pending, e->b_mtp_h_next, e->b_mtp_eh_cat, e->b_mtp_R, e->b_mtp_chain_state,
                    e->b_draft_lm_qs, e->b_draft_lm_sc, e->b_lm_sketch_err,
                    e->b_cert_xnorm, e->b_cert_lb_val, e->b_cert_lb_idx, e->b_cert_surv_ids,
                    e->b_cert_surv_cnt, e->b_cert_indirect, e->b_cert_surv_val,
                    e->b_img_embd, e->b_img_is_img, e->b_mrope_pos, e->b_mrope_blk_pos
                };
                for (size_t bi = 0; bi < sizeof(all_bufs) / sizeof(all_bufs[0]); ++bi) {
                    if (all_bufs[bi]) [rset addAllocation:all_bufs[bi]];
                }
                [rset commit];
                [rset requestResidency];
                [e->queue addResidencySet:rset];
                e->engine_rset = rset;
            }
        }

        e->ple_event       = [e->device newSharedEvent];
        e->ple_event_val   = 0;

        // Load Splash FP16-MMA gemm_q4_k_sg8_splash for B=3..8 Q4_K GEMMs
        id<MTLFunction> fn_q4k_sg8 = [lib newFunctionWithName:@"gemm_q4_k_sg8_splash"];
        if (fn_q4k_sg8) {
            NSError *q4err = nil;
            e->p_gemm_q4_k_sg8 = [e->device newComputePipelineStateWithFunction:fn_q4k_sg8 error:&q4err];
        }

        return (uint64_t)(uintptr_t)(__bridge_retained void *)e;
    }
}

uint32_t malm_qwen4_attach_dspine2(
    uint64_t eng_handle,
    uint64_t dspine_slab_handle,
    const MalmTensorRef *refs,
    uint64_t n_refs
) {
    if (!eng_handle || !dspine_slab_handle || !refs || n_refs < MALM_DSPINE_TOTAL_SLOTS) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        uint32_t ds_idx = (e->dspine_slab_idx != 0u) ? e->dspine_slab_idx : (uint32_t)e->n_slabs;
        if (ds_idx >= 16u) return 0u;

        id<MTLBuffer> slab = (__bridge id<MTLBuffer>)(void *)(uintptr_t)dspine_slab_handle;
        if (!slab) return 0u;

        e->slabs[ds_idx]   = slab;
        e->dspine_slab     = slab;
        e->dspine_slab_idx = ds_idx;
        memcpy(e->dspine_refs, refs, MALM_DSPINE_TOTAL_SLOTS * sizeof(MalmTensorRef));
        for (uint32_t i = 0u; i < MALM_DSPINE_TOTAL_SLOTS; ++i) {
            e->dspine_refs[i].slab_idx = ds_idx;
        }

        if (dspine2_init_core_and_psos(e)) {
            e->has_dspine2      = 1u;
            e->dsp_taps_enabled = 1u;
            dspine2_reset_live_taps(e);
            return 1u;
        }
        e->has_dspine2      = 0u;
        e->dsp_taps_enabled = 0u;
        return 0u;
    }
}

uint32_t malm_qwen4_has_dspine2(uint64_t eng_handle) {
    if (!eng_handle) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        return e->has_dspine2 ? 1u : 0u;
    }
}

uint32_t malm_qwen4_attach_dflash2(
    uint64_t eng_handle,
    uint64_t dflash_slab_handle,
    const MalmTensorRef *refs,
    uint64_t n_refs
) {
    if (!eng_handle || !dflash_slab_handle || !refs || n_refs < MALM_DFLASH2_TOTAL_SLOTS) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        uint32_t df_idx = (e->dflash_slab_idx != 0u) ? e->dflash_slab_idx : (uint32_t)e->n_slabs;
        if (df_idx >= 16u) return 0u;

        id<MTLBuffer> slab = (__bridge id<MTLBuffer>)(void *)(uintptr_t)dflash_slab_handle;
        if (!slab) return 0u;

        e->slabs[df_idx]   = slab;
        e->dflash_slab     = slab;
        e->dflash_slab_idx = df_idx;
        if (df_idx == e->n_slabs) e->n_slabs++;
        memcpy(e->dflash_refs, refs, MALM_DFLASH2_TOTAL_SLOTS * sizeof(MalmTensorRef));
        for (uint32_t i = 0u; i < MALM_DFLASH2_TOTAL_SLOTS; ++i) {
            e->dflash_refs[i].slab_idx = df_idx;
        }

        if (dflash2_init_core_and_psos(e)) {
            e->has_dflash2 = 1u;
            dflash2_reset_live(e);
            malm_hybrid_spec_init(&e->hybrid_spec, e->has_dflash2, e->has_mtp);
            return 1u;
        }
        e->has_dflash2 = 0u;
        malm_hybrid_spec_init(&e->hybrid_spec, e->has_dflash2, e->has_mtp);
        return 0u;
    }
}

uint32_t malm_qwen4_has_dflash2(uint64_t eng_handle) {
    if (!eng_handle) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        return e->has_dflash2 ? 1u : 0u;
    }
}

uint32_t malm_qwen4_attach_vision(uint64_t eng_handle, const uint8_t *mmproj_path, uint64_t mmproj_path_len) {
    if (!eng_handle || !mmproj_path || mmproj_path_len == 0) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (!e->p_embed_override_hc4_b || !e->p_qsa_qknorm_rope_mrope_b || !e->p_qsa_qknorm_rope_mrope_b_q8) {
            fprintf(stderr, "malm_qwen4: vision IMROPE Metal pipelines unavailable\n");
            return 0u;
        }
        char path_buf[2048];
        if (mmproj_path_len >= sizeof(path_buf)) return 0u;
        memcpy(path_buf, mmproj_path, (size_t)mmproj_path_len);
        path_buf[mmproj_path_len] = '\0';

        if (e->vision_handle) {
            malm_vision_destroy(e->vision_handle);
            e->vision_handle = 0u;
        }
        uint64_t vh = malm_vision_create(
            (uint64_t)(uintptr_t)(__bridge void *)e->device,
            (__bridge void *)e->lib,
            (__bridge void *)e->queue,
            path_buf
        );
        if (!vh) return 0u;
        e->vision_handle = vh;
        return 1u;
    }
}

uint32_t malm_qwen4_has_vision(uint64_t eng_handle) {
    if (!eng_handle) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        return e->vision_handle ? 1u : 0u;
    }
}

void malm_qwen4_destroy(uint64_t eng_handle) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge_transfer MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        (void)e;
    }
}

static inline void sync_draft_history_reset(MalmQwen4Engine *e) {
    malm_sam_reset(&e->sam);
    malm_recycle_reset(&e->recycle);
}

static inline void sync_draft_history_rebuild(MalmQwen4Engine *e) {
    malm_sam_rebuild(&e->sam, e->live_tokens, e->live_len);
    malm_recycle_rebuild(&e->recycle, e->live_tokens, e->live_len);
}

static inline void sync_draft_history_append(MalmQwen4Engine *e, uint32_t start_pos, uint32_t count) {
    if (!e->live_tokens || e->live_len != start_pos + count) {
        sync_draft_history_reset(e);
        return;
    }
    if (e->sam.built_len != start_pos && start_pos < e->sam.max_ctx) {
        sync_draft_history_rebuild(e);
        return;
    }
    for (uint32_t j = 0u; j < count; ++j) {
        uint32_t p = start_pos + j;
        uint32_t tok = e->live_tokens[p];
        malm_sam_extend(&e->sam, tok, p);
        if (p >= 2u) {
            malm_recycle_update(&e->recycle, e->live_tokens[p - 2u], e->live_tokens[p - 1u], tok);
        }
    }
}

static void reset_live_state(MalmQwen4Engine *e) {
    malm_engram_reset(e->engram);
    memset(e->b_ple_hist.contents, 0, e->b_ple_hist.length);
    memset(e->b_gdn_S.contents, 0, e->b_gdn_S.length);
    memset(e->b_gdn_cstate.contents, 0, e->b_gdn_cstate.length);
    memset(e->b_mtp_h_pending.contents, 0, e->b_mtp_h_pending.length);
    if (e->b_router_scratch) memset(e->b_router_scratch.contents, 0, e->b_router_scratch.length);
    e->mtp_ready = 0u;
    e->gdn_tape_pending = 0u;
    e->last_cb_error = 0u;
    e->live_len = 0u;
    e->live_img_sig = 0u;
    e->rope_pos_delta = 0;
    e->mrope_active = 0u;
    e->img_override_active = 0u;
    dspine2_reset_live_taps(e);
    dflash2_reset_live(e);
    malm_hybrid_spec_reset(&e->hybrid_spec);
    sync_draft_history_reset(e);
}

void malm_qwen4_reset(uint64_t eng_handle) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        reset_live_state(e);
        for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
            free_prefix_slot(&e->prefix_slots[i]);
        }
        e->prefix_cache_bytes = 0;
        e->mtp_drafted = 0u;
        e->mtp_accepted = 0u;
        e->tool_hints.n_tools = 0u;
        e->tool_jump_rounds = 0u;
        e->tool_jump_drafted = 0u;
        e->tool_jump_accepted = 0u;
        e->sam_hits = 0u;
        e->recycle_drafted = 0u;
        e->recycle_accepted = 0u;
    }
}

static void parse_tool_jump_hints(MalmToolJumpSchema *dst, const uint32_t *packed, uint64_t n_u32) {
    if (!dst) return;
    dst->n_tools = 0u;
    if (!packed || n_u32 == 0u) return;
    uint64_t p = 0u;
    uint32_t n_tools = packed[p++];
    if (n_tools == 0u) return;
    uint32_t kept = 0u;
    for (uint32_t t = 0u; t < n_tools && p < n_u32; ++t) {
        uint32_t fn_len = packed[p++];
        if (p + fn_len + 2u > n_u32) {
            dst->n_tools = 0u;
            return;
        }
        uint32_t store_tool = (kept < MALM_TJ_MAX_TOOLS && fn_len > 0u && fn_len <= MALM_TJ_MAX_TOKS) ? 1u : 0u;
        MalmToolJumpTool *tool = store_tool ? &dst->tools[kept] : NULL;
        if (tool) {
            tool->fn_len = fn_len;
            memcpy(tool->fn_toks, packed + p, (size_t)fn_len * sizeof(uint32_t));
            tool->n_params = 0u;
            tool->n_required = 0u;
        }
        p += fn_len;
        uint32_t n_params = packed[p++];
        uint32_t n_required = packed[p++];
        if (n_required > n_params) n_required = n_params;
        uint32_t kept_p = 0u;
        uint32_t kept_req = 0u;
        for (uint32_t j = 0u; j < n_params; ++j) {
            if (p >= n_u32) {
                dst->n_tools = 0u;
                return;
            }
            uint32_t pl = packed[p++];
            if (p + pl > n_u32) {
                dst->n_tools = 0u;
                return;
            }
            if (tool && kept_p < MALM_TJ_MAX_PARAMS && pl > 0u && pl <= MALM_TJ_MAX_TOKS) {
                tool->params[kept_p].len = pl;
                memcpy(tool->params[kept_p].toks, packed + p, (size_t)pl * sizeof(uint32_t));
                if (j < n_required && kept_p == kept_req) kept_req++;
                kept_p++;
            }
            p += pl;
        }
        if (tool) {
            tool->n_params = kept_p;
            tool->n_required = kept_req;
            kept++;
        }
    }
    dst->n_tools = kept;
}

void malm_qwen4_set_tool_hints(uint64_t eng_handle, const uint32_t *packed, uint64_t n_u32) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        parse_tool_jump_hints(&e->tool_hints, packed, n_u32);
    }
}

typedef enum {
    TC_ST_START = 0,
    TC_ST_EXPECT_FN_KW,
    TC_ST_IN_FN_NAME,
    TC_ST_AFTER_FN_OPEN,
    TC_ST_EXPECT_PARAM_KW,
    TC_ST_IN_PARAM_NAME,
    TC_ST_IN_PARAM_VAL,
    TC_ST_IN_PARAM_CLOSE_KW,
    TC_ST_IN_PARAM_CLOSE_GT,
    TC_ST_AFTER_PARAM_CLOSE,
    TC_ST_IN_FN_CLOSE_KW,
    TC_ST_IN_FN_CLOSE_GT,
    TC_ST_AFTER_FN_CLOSE,
    TC_ST_INVALID
} MalmToolJumpState;

static inline void tj_push(uint32_t *out, uint32_t *cnt, uint32_t cap, uint32_t tok) {
    if (*cnt < cap) out[(*cnt)++] = tok;
}

static inline void tj_push_slice(uint32_t *out, uint32_t *cnt, uint32_t cap, const uint32_t *src, uint32_t n) {
    for (uint32_t i = 0u; i < n && *cnt < cap; ++i) out[(*cnt)++] = src[i];
}

static int32_t tj_match_tool(const MalmToolJumpSchema *schema, const uint32_t *toks, uint32_t len) {
    if (!schema || len == 0u) return -1;
    for (uint32_t i = 0u; i < schema->n_tools; ++i) {
        if (schema->tools[i].fn_len == len &&
            memcmp(schema->tools[i].fn_toks, toks, (size_t)len * sizeof(uint32_t)) == 0) {
            return (int32_t)i;
        }
    }
    return -1;
}

static int32_t tj_match_param(const MalmToolJumpTool *tool, const uint32_t *toks, uint32_t len) {
    if (!tool || len == 0u) return -1;
    for (uint32_t i = 0u; i < tool->n_params; ++i) {
        if (tool->params[i].len == len &&
            memcmp(tool->params[i].toks, toks, (size_t)len * sizeof(uint32_t)) == 0) {
            return (int32_t)i;
        }
    }
    return -1;
}

static int32_t tj_next_required_param(const MalmToolJumpTool *tool, uint32_t seen_mask) {
    if (!tool) return -1;
    for (uint32_t i = 0u; i < tool->n_required; ++i) {
        if ((seen_mask & (1u << i)) == 0u) return (int32_t)i;
    }
    return -1;
}

static uint32_t propose_qwen4_tool_jump(
    const uint32_t *hist,
    uint32_t hist_len,
    uint32_t last_token,
    uint32_t max_draft,
    const MalmToolJumpSchema *schema,
    uint32_t *out_draft
) {
    if (max_draft == 0u || !out_draft) return 0u;

    if (last_token != MALM_QWEN4_TOK_TC_START &&
        last_token != MALM_QWEN4_TOK_GT &&
        last_token != MALM_QWEN4_TOK_LT_SLASH &&
        last_token != MALM_QWEN4_TOK_NL &&
        last_token != MALM_QWEN4_TOK_LT &&
        last_token != MALM_QWEN4_TOK_PARAM &&
        last_token != MALM_QWEN4_TOK_FUNCTION) {
        return 0u;
    }

    uint32_t body_start = 0u;
    uint32_t body_hist_len = 0u;
    uint32_t has_body = 0u;
    if (last_token == MALM_QWEN4_TOK_TC_START) {
        has_body = 0u;
    } else {
        if (!hist || hist_len == 0u) return 0u;
        uint32_t min_idx = (hist_len > MALM_TJ_SCAN_LIMIT) ? (hist_len - MALM_TJ_SCAN_LIMIT) : 0u;
        int32_t found = -1;
        for (int32_t i = (int32_t)hist_len - 1; i >= (int32_t)min_idx; --i) {
            uint32_t t = hist[i];
            if (t == MALM_QWEN4_TOK_TC_START) {
                found = i;
                break;
            }
            if (t == MALM_QWEN4_TOK_TC_END ||
                t == MALM_QWEN4_TOK_IM_START ||
                t == MALM_QWEN4_TOK_IM_END ||
                t == MALM_QWEN4_TOK_THINK_START ||
                t == MALM_QWEN4_TOK_THINK_END) {
                return 0u;
            }
        }
        if (found < 0) return 0u;
        body_start = (uint32_t)found + 1u;
        body_hist_len = hist_len - body_start;
        has_body = 1u;
    }

    MalmToolJumpState st = TC_ST_START;
    uint32_t trailing_nl = 0u;
    uint32_t fn_toks[MALM_TJ_MAX_TOKS];
    uint32_t fn_len = 0u;
    uint32_t fn_overflow = 0u;
    int32_t  matched_tool = -1;
    uint32_t cur_p_toks[MALM_TJ_MAX_TOKS];
    uint32_t cur_p_len = 0u;
    uint32_t cur_p_overflow = 0u;
    uint32_t seen_param_mask = 0u;

    uint32_t total_body = has_body ? (body_hist_len + 1u) : 0u;
    for (uint32_t k = 0u; k < total_body; ++k) {
        uint32_t t = (k < body_hist_len) ? hist[body_start + k] : last_token;
        switch (st) {
            case TC_ST_START:
                if (t == MALM_QWEN4_TOK_NL && !trailing_nl) { trailing_nl = 1u; }
                else if (t == MALM_QWEN4_TOK_LT) { st = TC_ST_EXPECT_FN_KW; trailing_nl = 0u; }
                else { st = TC_ST_INVALID; }
                break;
            case TC_ST_EXPECT_FN_KW:
                if (t == MALM_QWEN4_TOK_FUNCTION) { st = TC_ST_IN_FN_NAME; fn_len = 0u; fn_overflow = 0u; }
                else { st = TC_ST_INVALID; }
                break;
            case TC_ST_IN_FN_NAME:
                if (t == MALM_QWEN4_TOK_GT) {
                    if (!fn_overflow) matched_tool = tj_match_tool(schema, fn_toks, fn_len);
                    st = TC_ST_AFTER_FN_OPEN;
                    trailing_nl = 0u;
                } else {
                    if (fn_len < MALM_TJ_MAX_TOKS) fn_toks[fn_len++] = t;
                    else fn_overflow = 1u;
                }
                break;
            case TC_ST_AFTER_FN_OPEN:
                if (t == MALM_QWEN4_TOK_NL && !trailing_nl) { trailing_nl = 1u; }
                else if (t == MALM_QWEN4_TOK_LT) { st = TC_ST_EXPECT_PARAM_KW; trailing_nl = 0u; }
                else if (t == MALM_QWEN4_TOK_LT_SLASH) { st = TC_ST_IN_FN_CLOSE_KW; trailing_nl = 0u; }
                else { st = TC_ST_INVALID; }
                break;
            case TC_ST_EXPECT_PARAM_KW:
                if (t == MALM_QWEN4_TOK_PARAM) { st = TC_ST_IN_PARAM_NAME; cur_p_len = 0u; cur_p_overflow = 0u; }
                else { st = TC_ST_INVALID; }
                break;
            case TC_ST_IN_PARAM_NAME:
                if (t == MALM_QWEN4_TOK_GT) {
                    if (matched_tool >= 0 && !cur_p_overflow) {
                        int32_t pi = tj_match_param(&schema->tools[matched_tool], cur_p_toks, cur_p_len);
                        if (pi >= 0 && pi < 32) seen_param_mask |= (1u << (uint32_t)pi);
                    }
                    st = TC_ST_IN_PARAM_VAL;
                    trailing_nl = 0u;
                } else {
                    if (cur_p_len < MALM_TJ_MAX_TOKS) cur_p_toks[cur_p_len++] = t;
                    else cur_p_overflow = 1u;
                }
                break;
            case TC_ST_IN_PARAM_VAL:
                if (t == MALM_QWEN4_TOK_LT_SLASH) { st = TC_ST_IN_PARAM_CLOSE_KW; }
                break;
            case TC_ST_IN_PARAM_CLOSE_KW:
                if (t == MALM_QWEN4_TOK_PARAM) { st = TC_ST_IN_PARAM_CLOSE_GT; }
                else if (t == MALM_QWEN4_TOK_LT_SLASH) { st = TC_ST_IN_PARAM_CLOSE_KW; }
                else { st = TC_ST_IN_PARAM_VAL; }
                break;
            case TC_ST_IN_PARAM_CLOSE_GT:
                if (t == MALM_QWEN4_TOK_GT) { st = TC_ST_AFTER_PARAM_CLOSE; trailing_nl = 0u; }
                else if (t == MALM_QWEN4_TOK_LT_SLASH) { st = TC_ST_IN_PARAM_CLOSE_KW; }
                else { st = TC_ST_IN_PARAM_VAL; }
                break;
            case TC_ST_AFTER_PARAM_CLOSE:
                if (t == MALM_QWEN4_TOK_NL && !trailing_nl) { trailing_nl = 1u; }
                else if (t == MALM_QWEN4_TOK_LT) { st = TC_ST_EXPECT_PARAM_KW; trailing_nl = 0u; }
                else if (t == MALM_QWEN4_TOK_LT_SLASH) { st = TC_ST_IN_FN_CLOSE_KW; trailing_nl = 0u; }
                else { st = TC_ST_INVALID; }
                break;
            case TC_ST_IN_FN_CLOSE_KW:
                if (t == MALM_QWEN4_TOK_FUNCTION) { st = TC_ST_IN_FN_CLOSE_GT; }
                else { st = TC_ST_INVALID; }
                break;
            case TC_ST_IN_FN_CLOSE_GT:
                if (t == MALM_QWEN4_TOK_GT) { st = TC_ST_AFTER_FN_CLOSE; trailing_nl = 0u; }
                else { st = TC_ST_INVALID; }
                break;
            case TC_ST_AFTER_FN_CLOSE:
                if (t == MALM_QWEN4_TOK_NL && !trailing_nl) { trailing_nl = 1u; }
                else { st = TC_ST_INVALID; }
                break;
            case TC_ST_INVALID:
                break;
        }
        if (st == TC_ST_INVALID) return 0u;
    }

    const MalmToolJumpTool *tool = (matched_tool >= 0 && schema && (uint32_t)matched_tool < schema->n_tools)
        ? &schema->tools[matched_tool] : NULL;

    uint32_t cnt = 0u;
    uint32_t min_emit = 2u;

    switch (st) {
        case TC_ST_START:
            if (!trailing_nl) tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_LT);
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_FUNCTION);
            if (schema && schema->n_tools == 1u) {
                const MalmToolJumpTool *only = &schema->tools[0];
                tj_push_slice(out_draft, &cnt, max_draft, only->fn_toks, only->fn_len);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            }
            break;

        case TC_ST_EXPECT_FN_KW:
            if (schema && schema->n_tools == 1u) {
                const MalmToolJumpTool *only = &schema->tools[0];
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_FUNCTION);
                tj_push_slice(out_draft, &cnt, max_draft, only->fn_toks, only->fn_len);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            }
            break;

        case TC_ST_AFTER_FN_OPEN:
            if (!trailing_nl) tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            if (tool && tool->n_params == 0u) {
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_LT_SLASH);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_FUNCTION);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_TC_END);
            } else {
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_LT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_PARAM);
                if (tool && (tool->n_required >= 1u || tool->n_params == 1u)) {
                    tj_push_slice(out_draft, &cnt, max_draft, tool->params[0].toks, tool->params[0].len);
                    tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                    tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
                }
            }
            break;

        case TC_ST_EXPECT_PARAM_KW: {
            int32_t next_p = tj_next_required_param(tool, seen_param_mask);
            if (next_p < 0 && tool && tool->n_params == 1u && seen_param_mask == 0u) next_p = 0;
            if (next_p >= 0) {
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_PARAM);
                tj_push_slice(out_draft, &cnt, max_draft, tool->params[next_p].toks, tool->params[next_p].len);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            }
            break;
        }

        case TC_ST_IN_PARAM_CLOSE_KW:
        case TC_ST_IN_PARAM_CLOSE_GT:
        case TC_ST_AFTER_PARAM_CLOSE: {
            if (st == TC_ST_IN_PARAM_CLOSE_KW) {
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_PARAM);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            } else if (st == TC_ST_IN_PARAM_CLOSE_GT) {
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            } else if (!trailing_nl) {
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            }
            int32_t next_p = tj_next_required_param(tool, seen_param_mask);
            if (next_p >= 0) {
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_LT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_PARAM);
                tj_push_slice(out_draft, &cnt, max_draft, tool->params[next_p].toks, tool->params[next_p].len);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            } else {
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_LT_SLASH);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_FUNCTION);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
                tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_TC_END);
            }
            break;
        }

        case TC_ST_IN_FN_CLOSE_KW:
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_FUNCTION);
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_TC_END);
            break;

        case TC_ST_IN_FN_CLOSE_GT:
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_GT);
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_TC_END);
            break;

        case TC_ST_AFTER_FN_CLOSE:
            if (!trailing_nl) tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_NL);
            tj_push(out_draft, &cnt, max_draft, MALM_QWEN4_TOK_TC_END);
            min_emit = 1u;
            break;

        default:
            break;
    }

    return (cnt >= min_emit) ? cnt : 0u;
}

void malm_qwen4_set_sampling(uint64_t eng_handle, float temperature, float top_p, uint32_t top_k, uint64_t seed) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->temperature = temperature;
        e->top_p = top_p;
        e->top_k = top_k;
        if (seed != 0) e->rng_state = seed;
    }
}

// ============================================================================
// Single-Token Layer Body (B=1 Ultra-Fast Path)
// ============================================================================

static void encode_layer_body_single(
    __unsafe_unretained MalmQwen4Engine *e,
    id<MTLCommandBuffer> *cb_io,
    id<MTLComputeCommandEncoder> *enc_io,
    uint32_t il,
    uint32_t gdn_idx,
    uint32_t qsa_idx,
    uint32_t pos,
    uint32_t attn_norm_already_done,
    uint32_t fuse_next_norm,
    MalmTensorRef next_norm_ref
) {
    __unsafe_unretained id<MTLComputeCommandEncoder> enc = *enc_io;
    const MalmTensorRef *L = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];

    if (attn_norm_already_done) encode_hc_mix_after_norm(e, enc, L[1], L[2], 1u);
    else encode_hc_mix_single(e, enc, e->b_R, L[0], L[1], L[2], 1u);

    if (e->dsp_taps_enabled) {
        dspine2_maybe_capture_layer_tap(e, *cb_io, enc_io, il, 1u, 0u);
        enc = *enc_io;
    }
    if (e->has_dflash2) {
        dflash2_maybe_capture_layer_tap(e, enc, il, 1u);
    }

    if (((il + 1u) % 4u) != 0u) {
        encode_gemv(e, enc, L[14], e->b_cur, 0, e->b_qkvz, 0, 2048u, 12288u);
        encode_gemv(e, enc, L[16], e->b_cur, 0, e->b_beta_alpha, 0, 2048u, 64u);
        enc_barrier(enc);

        uint64_t cstate_off = (uint64_t)gdn_idx * 3ULL * 8192ULL * sizeof(float);
        [enc setComputePipelineState:e->p_gdn_conv1d];
        [enc setBuffer:e->b_qkvz offset:0 atIndex:0];
        [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
        [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
        [enc setBuffer:e->b_qkv_conv offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        enc_barrier(enc);

        uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * (e->gdn_bf16 ? sizeof(uint16_t) : sizeof(float));
        [enc setComputePipelineState:(e->gdn_bf16 ? e->p_gdn_recur_bf16 : e->p_gdn_recur)];
        [enc setBuffer:e->b_qkv_conv offset:0 atIndex:0];
        [enc setBuffer:e->b_beta_alpha offset:0 atIndex:1];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
        [enc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
        [enc setBuffer:e->b_gdn_o offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_gdn_gate_norm];
        [enc setBuffer:e->b_gdn_o offset:0 atIndex:0];
        [enc setBuffer:e->b_qkvz offset:0 atIndex:1];
        [enc setBuffer:e->slabs[L[19].slab_idx] offset:L[19].offset atIndex:2];
        [enc setBuffer:e->b_gdn_y offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);

        encode_gemv(e, enc, L[20], e->b_gdn_y, 0, e->b_sub_out, 0, 4096u, 2048u);
        enc_barrier(enc);
    } else {
        uint32_t use_sparse = (e->has_indexer && (pos + 1u) > 2051u) ? 1u : 0u;
        encode_gemv(e, enc, L[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u);
        encode_gemv(e, enc, L[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u);
        encode_gemv(e, enc, L[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u);
        if (e->has_indexer && e->max_ctx > 2051u) {
            encode_qsa_indexer_update(e, enc, L, qsa_idx, pos, 1u, use_sparse);
        } else {
            enc_barrier(enc);
        }

        uint64_t kv_layer_off = (uint64_t)qsa_idx * (uint64_t)e->max_ctx * 2ULL * 256ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t));
        uint64_t sc_layer_off = e->kv_q8 ? ((uint64_t)qsa_idx * (uint64_t)e->max_ctx * 2ULL * 8ULL * sizeof(uint16_t)) : 0ULL;
        encode_qsa_qknorm_rope_kvstore(
            e, enc, L, e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
            kv_layer_off, sc_layer_off, pos, 1u, 0u
        );

        if (use_sparse) {
            e->dsp_in_verify = 0u;
            run_qsa_sparse_attention_sync_ex(
                e, cb_io, enc_io, L, qsa_idx,
                e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                kv_layer_off, sc_layer_off, pos, 1u
            );
            enc = *enc_io;
        } else {
            encode_qsa_dense_attn_ex(
                e, enc, e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                kv_layer_off, sc_layer_off, pos, 1u
            );
        }

        encode_gemv(e, enc, L[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u);
        enc_barrier(enc);
    }

    [enc setComputePipelineState:e->p_hc_combine_rmsnorm];
    [enc setBuffer:e->b_R       offset:0 atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L[3].slab_idx] offset:L[3].offset atIndex:3];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    encode_hc_mix_after_norm(e, enc, L[4], L[5], 1u);

    id<MTLComputePipelineState> r_pso = fused_router_pso(e, L[6]);
    if (r_pso) {
        encode_moe_router_fused(e, enc, r_pso, L[6], 1u);
        [enc setComputePipelineState:e->p_shexp_gate_up_q8];
        [enc setBuffer:e->slabs[L[11].slab_idx] offset:L[11].offset atIndex:0];
        [enc setBuffer:e->slabs[L[12].slab_idx] offset:L[12].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_moe_gate_up_iq4xs];
        [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 4u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        encode_gemv(e, enc, L[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u);
        enc_barrier(enc);
    } else {
        encode_gemv(e, enc, L[6], e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u);
        [enc setComputePipelineState:e->p_shexp_gate_up_q8];
        [enc setBuffer:e->slabs[L[11].slab_idx] offset:L[11].offset atIndex:0];
        [enc setBuffer:e->slabs[L[12].slab_idx] offset:L[12].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_moe_router];
        [enc setBuffer:e->b_router_logits offset:0 atIndex:0];
        [enc setBuffer:e->b_top_ids       offset:0 atIndex:1];
        [enc setBuffer:e->b_top_w         offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        encode_gemv(e, enc, L[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_moe_gate_up_iq4xs];
        [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 4u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    }

    [enc setComputePipelineState:e->p_moe_down_q4k];
    [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
    [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
    [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
    [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    enc_barrier(enc);

    [enc setComputePipelineState:e->p_ffn_shexp_comb_norm];
    [enc setBuffer:e->b_R       offset:0 atIndex:0];
    [enc setBuffer:e->b_cur     offset:0 atIndex:1];
    [enc setBuffer:e->slabs[L[10].slab_idx] offset:L[10].offset atIndex:2];
    [enc setBuffer:e->b_shexp_y offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:5];
    [enc setBuffer:e->slabs[next_norm_ref.slab_idx] offset:next_norm_ref.offset atIndex:6];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:7];
    [enc setBytes:&fuse_next_norm length:sizeof(fuse_next_norm) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
}

// ============================================================================
// Batched Layer Body (B >= 1: Used for BOTH MTP Verify AND Batched Prefill!)
// ============================================================================

static void encode_layer_body_batch(
    __unsafe_unretained MalmQwen4Engine *e,
    id<MTLCommandBuffer> *cb_io,
    id<MTLComputeCommandEncoder> *enc_io,
    uint32_t il,
    uint32_t gdn_idx,
    uint32_t qsa_idx,
    uint32_t pos0,
    uint32_t B,
    uint32_t attn_norm_already_done,
    uint32_t fuse_next_norm,
    MalmTensorRef next_norm_ref,
    uint32_t save_spec_replay // 1 during MTP verify (writes to b_spec_* and S[1-cur], leaves S[cur] intact!)
) {
    __unsafe_unretained id<MTLComputeCommandEncoder> enc = *enc_io;
    const MalmTensorRef *L = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];

    if (attn_norm_already_done) encode_hc_mix_batch_after_norm(e, enc, L[1], L[2], 1u, B);
    else encode_hc_mix_batch(e, enc, L[0], L[1], L[2], 1u, B);

    if (e->dsp_taps_enabled) {
        dspine2_maybe_capture_layer_tap(e, *cb_io, enc_io, il, B, save_spec_replay);
        enc = *enc_io;
    }
    if (e->has_dflash2) {
        dflash2_maybe_capture_layer_tap(e, enc, il, B);
    }

    if (((il + 1u) % 4u) != 0u) {
        id<MTLBuffer> qkvz_buf = save_spec_replay ? e->b_spec_qkvz       : e->b_qkvz;
        id<MTLBuffer> conv_buf = save_spec_replay ? e->b_spec_qkv_conv   : e->b_qkv_conv;
        id<MTLBuffer> ba_buf   = save_spec_replay ? e->b_spec_beta_alpha : e->b_beta_alpha;
        uint64_t qkvz_off = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 12288ULL * sizeof(float)) : 0ULL;
        uint64_t conv_off = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL  * sizeof(float)) : 0ULL;
        uint64_t ba_off   = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL    * sizeof(float)) : 0ULL;

        int ane_slot = 0;
        uint64_t ane_seq = (!save_spec_replay && L[14].elem_type == 13u && malm_ane_can_run(&e->ane, B))
            ? malm_ane_submit_layer(&e->ane, B, &ane_slot) : 0ULL;

        if (ane_seq != 0ULL) {
            id<MTLBuffer> ane_X = (B == 512u) ? e->ane.mtlX512 : e->ane.mtlX256;
            id<MTLBuffer> ane_Y = (B == 512u) ? e->ane.mtlY512 : e->ane.mtlY256;
            id<MTLBuffer> ane_W = e->ane.mtlW[ane_slot];
            uint32_t row0 = 8192u;
            [enc setComputePipelineState:e->p_ane_stage_x];
            [enc setBuffer:e->b_cur offset:0 atIndex:0];
            [enc setBuffer:ane_X    offset:0 atIndex:1];
            [enc setBytes:&B length:sizeof(B) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(B, 2048u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc setComputePipelineState:e->p_ane_stage_w_q5k];
            [enc setBuffer:e->slabs[L[14].slab_idx] offset:L[14].offset atIndex:0];
            [enc setBuffer:ane_W offset:0 atIndex:1];
            [enc setBytes:&row0 length:sizeof(row0) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(8u, 4096u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];

            [(*cb_io) encodeSignalEvent:e->ane.ev_ready value:ane_seq];
            [(*cb_io) encodeWaitForEvent:e->ane.ev_ready value:ane_seq];
            enc = *enc_io = [(*cb_io) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // GPU computes only Q/K/V (8192 rows) while ANE computes Z (4096 rows) concurrently!
            encode_gemm_batch(e, enc, L[14], e->b_cur, 0, qkvz_buf, qkvz_off, 2048u, 8192u, B);
            encode_gemm_batch(e, enc, L[16], e->b_cur, 0, ba_buf,   ba_off,   2048u, 64u, B);
            enc_barrier(enc);

            uint64_t cstate_off = (uint64_t)gdn_idx * 3ULL * 8192ULL * sizeof(float);
            [enc setComputePipelineState:e->p_gdn_conv1d_par_s8192];
            [enc setBuffer:qkvz_buf offset:qkvz_off atIndex:0];
            [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf offset:conv_off atIndex:3];
            [enc setBytes:&B length:sizeof(B) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_gdn_conv1d_tail_s8192];
            [enc setBuffer:qkvz_buf offset:qkvz_off atIndex:0];
            [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBytes:&B length:sizeof(B) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (e->gdn_bf16 && !save_spec_replay && !e->tree_verify_active && B >= 64u &&
                e->p_gdn_wy32_prep_hk && e->p_gdn_recur_wy_bf16) {
                uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
                uint32_t Nc = (B + 31u) / 32u;
                uint32_t wy_p[4] = { B, Nc, 0u, 0u };
                [enc setComputePipelineState:e->p_gdn_wy32_prep_hk];
                [enc setBuffer:conv_buf offset:conv_off atIndex:0];
                [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
                [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
                [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
                [enc setBuffer:e->b_hc_g offset:0 atIndex:4];
                [enc setBytes:wy_p length:sizeof(wy_p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Nc, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                enc_barrier(enc);

                [enc setComputePipelineState:e->p_gdn_recur_wy_bf16];
                [enc setBuffer:conv_buf offset:conv_off atIndex:0];
                [enc setBuffer:e->b_hc_g offset:0 atIndex:1];
                [enc setBuffer:e->b_gdn_S offset:S_off atIndex:2];
                [enc setBuffer:e->b_gdn_o offset:0 atIndex:3];
                [enc setBytes:wy_p length:sizeof(wy_p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (e->gdn_bf16) {
                uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
                uint32_t rparams4[4] = { B, 0u, 0u, 0u };
                uint64_t p_conv_off = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL * sizeof(float);
                uint64_t p_ba_off   = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL   * sizeof(float);
                [enc setComputePipelineState:e->p_gdn_recur_b_bf16];
                [enc setBuffer:conv_buf offset:conv_off atIndex:0];
                [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
                [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
                [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
                [enc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
                [enc setBuffer:e->b_gdn_o offset:0 atIndex:5];
                [enc setBytes:rparams4 length:sizeof(rparams4) atIndex:6];
                [enc setBuffer:e->b_spec_qkv_conv_alt   offset:p_conv_off atIndex:7];
                [enc setBuffer:e->b_spec_beta_alpha_alt offset:p_ba_off   atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(float);
                uint32_t rparams[2] = { B, 0u };
                [enc setComputePipelineState:e->p_gdn_recur_b];
                [enc setBuffer:conv_buf offset:conv_off atIndex:0];
                [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
                [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
                [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
                [enc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
                [enc setBuffer:e->b_gdn_o offset:0 atIndex:5];
                [enc setBytes:rparams length:sizeof(rparams) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];

            [(*cb_io) encodeWaitForEvent:e->ane.ev_done value:ane_seq];
            enc = *enc_io = [(*cb_io) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            [enc setComputePipelineState:e->p_gdn_gate_norm_ane_b];
            [enc setBuffer:e->b_gdn_o        offset:0 atIndex:0];
            [enc setBuffer:ane_Y             offset:0 atIndex:1];
            [enc setBuffer:e->slabs[L[19].slab_idx] offset:L[19].offset atIndex:2];
            [enc setBuffer:e->b_gdn_y        offset:0 atIndex:3];
            [enc setBuffer:e->ane.mtlNanFlag offset:0 atIndex:4];
            [enc setBytes:&B length:sizeof(B) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);

            encode_gemm_batch(e, enc, L[20], e->b_gdn_y, 0, e->b_sub_out, 0, 4096u, 2048u, B);
            enc_barrier(enc);
        } else {
        encode_gemm_batch(e, enc, L[14], e->b_cur, 0, qkvz_buf, qkvz_off, 2048u, 12288u, B);
        encode_gemm_batch(e, enc, L[16], e->b_cur, 0, ba_buf,   ba_off,   2048u, 64u, B);
        enc_barrier(enc);

        uint64_t cstate_off = (uint64_t)gdn_idx * 3ULL * 8192ULL * sizeof(float);
        if (e->tree_verify_active && save_spec_replay && e->p_gdn_conv1d_tree) {
            [enc setComputePipelineState:e->p_gdn_conv1d_tree];
            [enc setBuffer:qkvz_buf offset:qkvz_off atIndex:0];
            [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf offset:conv_off atIndex:3];
            [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);
        } else if (B >= 16u && e->p_gdn_conv1d_par_b != nil) {
            [enc setComputePipelineState:e->p_gdn_conv1d_par_b];
            [enc setBuffer:qkvz_buf offset:qkvz_off atIndex:0];
            [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf offset:conv_off atIndex:3];
            [enc setBytes:&B length:sizeof(B) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);

            // Concurrent O(1) cstate tail copy alongside gdn_recurrence_batch (touches disjoint buffers!)
            uint32_t tail_p[2] = { B, 1u };
            [enc setComputePipelineState:e->p_gdn_conv1d_b];
            [enc setBuffer:qkvz_buf offset:qkvz_off atIndex:0];
            [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf offset:conv_off atIndex:3];
            [enc setBytes:tail_p length:sizeof(tail_p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            uint32_t cparams[2] = { B, 0u };
            [enc setComputePipelineState:e->p_gdn_conv1d_b];
            [enc setBuffer:qkvz_buf offset:qkvz_off atIndex:0];
            [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf offset:conv_off atIndex:3];
            [enc setBytes:cparams length:sizeof(cparams) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);
        }

        if (e->tree_verify_active && save_spec_replay && e->gdn_bf16 && e->p_gdn_recur_tree_bf16) {
            uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
            uint64_t p_conv_off = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL * sizeof(float);
            uint64_t p_ba_off   = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL   * sizeof(float);
            [enc setComputePipelineState:e->p_gdn_recur_tree_bf16];
            [enc setBuffer:conv_buf offset:conv_off atIndex:0];
            [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
            [enc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
            [enc setBuffer:e->b_gdn_o offset:0 atIndex:5];
            [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:6];
            [enc setBuffer:e->b_spec_qkv_conv_alt   offset:p_conv_off atIndex:7];
            [enc setBuffer:e->b_spec_beta_alpha_alt offset:p_ba_off   atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (e->gdn_bf16 && !save_spec_replay && !e->tree_verify_active && B >= 64u &&
                   e->p_gdn_wy32_prep_hk && e->p_gdn_recur_wy_bf16) {
            uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
            uint32_t Nc = (B + 31u) / 32u;
            uint32_t wy_p[4] = { B, Nc, 0u, 0u };
            [enc setComputePipelineState:e->p_gdn_wy32_prep_hk];
            [enc setBuffer:conv_buf offset:conv_off atIndex:0];
            [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
            [enc setBuffer:e->b_hc_g offset:0 atIndex:4];
            [enc setBytes:wy_p length:sizeof(wy_p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Nc, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_gdn_recur_wy_bf16];
            [enc setBuffer:conv_buf offset:conv_off atIndex:0];
            [enc setBuffer:e->b_hc_g offset:0 atIndex:1];
            [enc setBuffer:e->b_gdn_S offset:S_off atIndex:2];
            [enc setBuffer:e->b_gdn_o offset:0 atIndex:3];
            [enc setBytes:wy_p length:sizeof(wy_p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (e->gdn_bf16) {
            uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
            uint32_t pend_B = save_spec_replay ? e->gdn_tape_pending : 0u;
            uint32_t rparams4[4] = { B, save_spec_replay ? 2u : 0u, pend_B, 0u };
            uint64_t p_conv_off = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL * sizeof(float);
            uint64_t p_ba_off   = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL   * sizeof(float);
            [enc setComputePipelineState:e->p_gdn_recur_b_bf16];
            [enc setBuffer:conv_buf offset:conv_off atIndex:0];
            [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
            [enc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
            [enc setBuffer:e->b_gdn_o offset:0 atIndex:5];
            [enc setBytes:rparams4 length:sizeof(rparams4) atIndex:6];
            [enc setBuffer:e->b_spec_qkv_conv_alt   offset:p_conv_off atIndex:7];
            [enc setBuffer:e->b_spec_beta_alpha_alt offset:p_ba_off   atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(float);
            uint32_t rparams[2] = { B, save_spec_replay ? 2u : 0u }; // 2 = ReplaySSM readonly_state!
            [enc setComputePipelineState:e->p_gdn_recur_b];
            [enc setBuffer:conv_buf offset:conv_off atIndex:0];
            [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
            [enc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
            [enc setBuffer:e->b_gdn_o offset:0 atIndex:5];
            [enc setBytes:rparams length:sizeof(rparams) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_gdn_gate_norm_b];
        [enc setBuffer:e->b_gdn_o offset:0 atIndex:0];
        [enc setBuffer:qkvz_buf offset:qkvz_off atIndex:1];
        [enc setBuffer:e->slabs[L[19].slab_idx] offset:L[19].offset atIndex:2];
        [enc setBuffer:e->b_gdn_y offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);

        encode_gemm_batch(e, enc, L[20], e->b_gdn_y, 0, e->b_sub_out, 0, 4096u, 2048u, B);
        enc_barrier(enc);
        }
    } else {
        uint32_t use_sparse = (e->has_indexer && (pos0 + B) > 2051u) ? 1u : 0u;
        int ane_slot = 0;
        uint64_t ane_seq = (!save_spec_replay && L[14].elem_type == 8u && malm_ane_can_run(&e->ane, B))
            ? malm_ane_submit_layer(&e->ane, B, &ane_slot) : 0ULL;

        if (ane_seq != 0ULL) {
            id<MTLBuffer> ane_X = (B == 512u) ? e->ane.mtlX512 : e->ane.mtlX256;
            id<MTLBuffer> ane_Y = (B == 512u) ? e->ane.mtlY512 : e->ane.mtlY256;
            id<MTLBuffer> ane_W = e->ane.mtlW[ane_slot];
            [enc setComputePipelineState:e->p_ane_stage_x];
            [enc setBuffer:e->b_cur offset:0 atIndex:0];
            [enc setBuffer:ane_X    offset:0 atIndex:1];
            [enc setBytes:&B length:sizeof(B) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(B, 2048u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc setComputePipelineState:e->p_ane_stage_w_q8_qsa_g];
            [enc setBuffer:e->slabs[L[14].slab_idx] offset:L[14].offset atIndex:0];
            [enc setBuffer:ane_W offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(64u, 4096u, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
            [enc endEncoding];

            [(*cb_io) encodeSignalEvent:e->ane.ev_ready value:ane_seq];
            [(*cb_io) encodeWaitForEvent:e->ane.ev_ready value:ane_seq];
            enc = *enc_io = [(*cb_io) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // GPU computes Q-only (4096 rows, scattered into b_Q_full's Q slots) while ANE computes G (4096 rows)!
            uint32_t qdims[4] = { 2048u, 4096u, B, 1u };
            [enc setComputePipelineState:e->p_gemm_q8_0_splash_bm32];
            [enc setBuffer:e->slabs[L[14].slab_idx] offset:L[14].offset atIndex:0];
            [enc setBuffer:e->b_cur    offset:0 atIndex:1];
            [enc setBuffer:e->b_Q_full offset:0 atIndex:2];
            [enc setBytes:qdims length:sizeof(qdims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((4096u + 31u) / 32u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encode_gemm_batch(e, enc, L[15], e->b_cur, 0, e->b_K_raw, 0, 2048u, 512u, B);
            encode_gemm_batch(e, enc, L[16], e->b_cur, 0, e->b_V_raw, 0, 2048u, 512u, B);
            if (e->has_indexer && e->max_ctx > 2051u) {
                encode_qsa_indexer_update(e, enc, L, qsa_idx, pos0, B, use_sparse);
            } else {
                enc_barrier(enc);
            }

            uint64_t kv_layer_off = (uint64_t)qsa_idx * (uint64_t)e->max_ctx * 2ULL * 256ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t));
            uint64_t sc_layer_off = e->kv_q8 ? ((uint64_t)qsa_idx * (uint64_t)e->max_ctx * 2ULL * 8ULL * sizeof(uint16_t)) : 0ULL;
            encode_qsa_qknorm_rope_kvstore(
                e, enc, L, e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                kv_layer_off, sc_layer_off, pos0, B, 1u
            );
            [enc endEncoding];

            [(*cb_io) encodeWaitForEvent:e->ane.ev_done value:ane_seq];
            enc = *enc_io = [(*cb_io) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            [enc setComputePipelineState:e->p_ane_y_f16_T_to_f32];
            [enc setBuffer:ane_Y             offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn       offset:0 atIndex:1];
            [enc setBuffer:e->ane.mtlNanFlag offset:0 atIndex:2];
            [enc setBytes:&B length:sizeof(B) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(B, 4096u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            enc_barrier(enc);

            if (use_sparse) {
                e->dsp_in_verify = save_spec_replay;
                run_qsa_sparse_attention_sync_ex(
                    e, cb_io, enc_io, L, qsa_idx,
                    e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                    kv_layer_off, sc_layer_off, pos0, B
                );
                enc = *enc_io;
            } else {
                encode_qsa_dense_attn_ex(
                    e, enc, e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                    kv_layer_off, sc_layer_off, pos0, B
                );
            }

            encode_gemm_batch(e, enc, L[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u, B);
            enc_barrier(enc);
        } else {
        encode_gemm_batch(e, enc, L[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u, B);
        encode_gemm_batch(e, enc, L[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u, B);
        encode_gemm_batch(e, enc, L[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u, B);
        if (e->has_indexer && e->max_ctx > 2051u) {
            encode_qsa_indexer_update(e, enc, L, qsa_idx, pos0, B, use_sparse);
        } else {
            enc_barrier(enc);
        }

        uint64_t kv_layer_off = (uint64_t)qsa_idx * (uint64_t)e->max_ctx * 2ULL * 256ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t));
        uint64_t sc_layer_off = e->kv_q8 ? ((uint64_t)qsa_idx * (uint64_t)e->max_ctx * 2ULL * 8ULL * sizeof(uint16_t)) : 0ULL;
        encode_qsa_qknorm_rope_kvstore(
            e, enc, L, e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
            kv_layer_off, sc_layer_off, pos0, B, 1u
        );

        if (use_sparse) {
            e->dsp_in_verify = save_spec_replay;
            run_qsa_sparse_attention_sync_ex(
                e, cb_io, enc_io, L, qsa_idx,
                e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                kv_layer_off, sc_layer_off, pos0, B
            );
            enc = *enc_io;
        } else {
            encode_qsa_dense_attn_ex(
                e, enc, e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                kv_layer_off, sc_layer_off, pos0, B
            );
        }

        encode_gemm_batch(e, enc, L[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u, B);
        enc_barrier(enc);
        }
    }

    [enc setComputePipelineState:e->p_hc_combine_rmsnorm_b];
    [enc setBuffer:e->b_R       offset:0 atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L[3].slab_idx] offset:L[3].offset atIndex:3];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    encode_hc_mix_batch_after_norm(e, enc, L[4], L[5], 1u, B);

    // Concurrent: MoE router AND Shared Expert gate+up+SwiGLU (native B <= 8 in 1 tile!)
    id<MTLComputePipelineState> r_pso = (B <= 8u) ? fused_router_pso(e, L[6]) : nil;
    if (r_pso) {
        encode_moe_router_fused(e, enc, r_pso, L[6], B);
        if (B >= 2u && B <= 8u && e->p_shexp_gate_up_q8_b8_fast) {
            [enc setComputePipelineState:e->p_shexp_gate_up_q8_b8_fast];
            [enc setBuffer:e->slabs[L[11].slab_idx] offset:L[11].offset atIndex:0];
            [enc setBuffer:e->slabs[L[12].slab_idx] offset:L[12].offset atIndex:1];
            [enc setBuffer:e->b_cur     offset:0 atIndex:2];
            [enc setBuffer:e->b_shexp_h offset:0 atIndex:3];
            [enc setBytes:&B length:sizeof(B) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        } else {
            [enc setComputePipelineState:e->p_shexp_gate_up_q8_b];
            [enc setBuffer:e->slabs[L[11].slab_idx] offset:L[11].offset atIndex:0];
            [enc setBuffer:e->slabs[L[12].slab_idx] offset:L[12].offset atIndex:1];
            [enc setBuffer:e->b_cur     offset:0 atIndex:2];
            [enc setBuffer:e->b_shexp_h offset:0 atIndex:3];
            [enc setBytes:&B length:sizeof(B) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(512u / 4u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        enc_barrier(enc);

        // Concurrent: MoE Gate+Up+SwiGLU (top_ids ready!) || Shared Expert Down (saves 40 barriers/verify pass!)
        [enc setComputePipelineState:e->p_moe_gate_up_iq4xs_b];
        [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 4u, 8u, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        encode_gemm_batch(e, enc, L[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u, B);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_moe_down_q4k_b];
        [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    } else {
        encode_gemm_batch(e, enc, L[6], e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u, B);
        if (B >= 32u) {
            encode_gemm_batch(e, enc, L[11], e->b_cur, 0, e->b_shexp_g, 0, 2048u, 512u, B);
            encode_gemm_batch(e, enc, L[12], e->b_cur, 0, e->b_shexp_u, 0, 2048u, 512u, B);
            enc_barrier(enc);
            uint32_t shexp_n = 512u * B;
            [enc setComputePipelineState:e->p_swiglu];
            [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
            [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
            [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
            [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(shexp_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:e->p_moe_router_b];
            [enc setBuffer:e->b_router_logits offset:0 atIndex:0];
            [enc setBuffer:e->b_top_ids       offset:0 atIndex:1];
            [enc setBuffer:e->b_top_w         offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);
            encode_gemm_batch(e, enc, L[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u, B);
        } else {
            if (B >= 2u && B <= 8u && e->p_shexp_gate_up_q8_b8_fast) {
                [enc setComputePipelineState:e->p_shexp_gate_up_q8_b8_fast];
                [enc setBuffer:e->slabs[L[11].slab_idx] offset:L[11].offset atIndex:0];
                [enc setBuffer:e->slabs[L[12].slab_idx] offset:L[12].offset atIndex:1];
                [enc setBuffer:e->b_cur     offset:0 atIndex:2];
                [enc setBuffer:e->b_shexp_h offset:0 atIndex:3];
                [enc setBytes:&B length:sizeof(B) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(64u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            } else {
                [enc setComputePipelineState:e->p_shexp_gate_up_q8_b];
                [enc setBuffer:e->slabs[L[11].slab_idx] offset:L[11].offset atIndex:0];
                [enc setBuffer:e->slabs[L[12].slab_idx] offset:L[12].offset atIndex:1];
                [enc setBuffer:e->b_cur     offset:0 atIndex:2];
                [enc setBuffer:e->b_shexp_h offset:0 atIndex:3];
                [enc setBytes:&B length:sizeof(B) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(512u / 4u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_moe_router_b];
            [enc setBuffer:e->b_router_logits offset:0 atIndex:0];
            [enc setBuffer:e->b_top_ids       offset:0 atIndex:1];
            [enc setBuffer:e->b_top_w         offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            encode_gemm_batch(e, enc, L[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u, B);
            enc_barrier(enc);
        }

        if (!e->env_no_moe_wl && B >= 64u &&
            e->p_moe_grp_hist && e->p_moe_grp_scan && e->p_moe_grp_scat &&
            e->p_moe_gu_wl_64 && e->p_moe_gu_wl_32 && e->p_moe_gu_wl_16 && e->p_moe_gu_wl_8 &&
            e->p_moe_dn_wl_64 && e->p_moe_dn_wl_32 && e->p_moe_dn_wl_16 && e->p_moe_dn_wl_8 &&
            e->b_moe_hist_part && e->b_moe_work_pool && e->b_moe_indirect &&
            e->p_moe_reduce_top8_b && e->b_moe_h_down) {
            // Sprint T: Parallel 3-stage grouping + 4-bucket Dynamic Tile-Worklist IQ4_XS Gate+Up & Q4_K Down!
            uint32_t p_stride = MALM_MAX_BATCH;
            uint32_t n_pairs = B * 8u;
            uint32_t n_parts = (n_pairs + 255u) / 256u;
            MalmMoeGroupCfg gcfg = {
                .n_pairs   = n_pairs,
                .p_stride  = p_stride,
                .n_parts   = n_parts,
                .swap_mask = (1u << 0) | (1u << 4),
                .gu_b      = { 64u, 32u, 16u, 8u },
                .gu_m      = { 32u, 16u, 16u, 16u },
                .dn_b      = { 64u, 32u, 16u, 8u },
                .dn_m      = { 64u, 32u, 32u, 32u },
                .gu_t0_min = 41u,
                .dn_t0_min = 49u
            };
            [enc setComputePipelineState:e->p_moe_grp_hist];
            [enc setBuffer:e->b_top_ids       offset:0 atIndex:0];
            [enc setBuffer:e->b_moe_hist_part offset:0 atIndex:1];
            [enc setBytes:&gcfg length:sizeof(gcfg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_moe_grp_scan];
            [enc setBuffer:e->b_moe_hist_part   offset:0 atIndex:0];
            [enc setBuffer:e->b_moe_exp_cnt     offset:0 atIndex:1];
            [enc setBuffer:e->b_moe_active_exps offset:0 atIndex:2];
            [enc setBuffer:e->b_moe_active_cnt  offset:0 atIndex:3];
            [enc setBuffer:e->b_moe_work_pool   offset:0 atIndex:4];
            [enc setBuffer:e->b_moe_indirect    offset:0 atIndex:5];
            [enc setBytes:&gcfg length:sizeof(gcfg) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_moe_grp_scat];
            [enc setBuffer:e->b_top_ids       offset:0 atIndex:0];
            [enc setBuffer:e->b_moe_hist_part offset:0 atIndex:1];
            [enc setBuffer:e->b_moe_exp_pairs offset:0 atIndex:2];
            [enc setBytes:&gcfg length:sizeof(gcfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);

            id<MTLComputePipelineState> gu_ps[4] = {
                e->p_moe_gu_wl_64, e->p_moe_gu_wl_32, e->p_moe_gu_wl_16, e->p_moe_gu_wl_8
            };
            const uint64_t gu_wo[4] = { 0ULL, 512ULL * 8ULL, 1024ULL * 8ULL, 1280ULL * 8ULL };
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t kc[2] = { p_stride, (k == 0u) ? 1u : 0u };
                [enc setComputePipelineState:gu_ps[k]];
                [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
                [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
                [enc setBuffer:e->b_cur           offset:0 atIndex:2];
                [enc setBuffer:e->b_moe_exp_pairs offset:0 atIndex:3];
                [enc setBuffer:e->b_moe_work_pool offset:gu_wo[k] atIndex:4];
                [enc setBuffer:e->b_moe_indirect  offset:(uint64_t)k * 16ULL atIndex:5];
                [enc setBuffer:e->b_moe_h         offset:0 atIndex:6];
                [enc setBytes:kc length:sizeof(kc) atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_moe_indirect
                                       indirectBufferOffset:(uint64_t)k * 16ULL
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);

            id<MTLComputePipelineState> dn_ps[4] = {
                e->p_moe_dn_wl_64, e->p_moe_dn_wl_32, e->p_moe_dn_wl_16, e->p_moe_dn_wl_8
            };
            const uint64_t dn_wo[4] = { 1536ULL * 8ULL, 2048ULL * 8ULL, 2560ULL * 8ULL, 2816ULL * 8ULL };
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t kc[2] = { p_stride, (k == 0u) ? 1u : 0u };
                [enc setComputePipelineState:dn_ps[k]];
                [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
                [enc setBuffer:e->b_moe_h         offset:0 atIndex:1];
                [enc setBuffer:e->b_moe_exp_pairs offset:0 atIndex:2];
                [enc setBuffer:e->b_moe_work_pool offset:dn_wo[k] atIndex:3];
                [enc setBuffer:e->b_moe_indirect  offset:(uint64_t)(4u + k) * 16ULL atIndex:4];
                [enc setBuffer:e->b_moe_h_down    offset:0 atIndex:5];
                [enc setBytes:kc length:sizeof(kc) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_moe_indirect
                                       indirectBufferOffset:(uint64_t)(4u + k) * 16ULL
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_moe_reduce_top8_b];
            [enc setBuffer:e->b_moe_h_down offset:0 atIndex:0];
            [enc setBuffer:e->b_top_w      offset:0 atIndex:1];
            [enc setBuffer:e->b_sub_out    offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(2048u / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);
        } else if (B >= 64u && e->p_moe_group_b256 && e->p_moe_gate_up_iq4xs_sg8_g &&
            e->p_moe_down_q4k_noat_g && e->p_moe_reduce_top8_b && e->b_moe_h_down) {
            // Zero-Atomic Grouped MoE Prefill (B=64..512: Splash half2[256] pair-table BN=16 Gate+Up & BN=32 Q4_K Down!)
            uint32_t p_stride = MALM_MAX_BATCH;
            uint32_t grp_cfg[2] = { B * 8u, p_stride };
            [enc setComputePipelineState:e->p_moe_group_b256];
            [enc setBuffer:e->b_top_ids         offset:0 atIndex:0];
            [enc setBuffer:e->b_moe_exp_pairs   offset:0 atIndex:1];
            [enc setBuffer:e->b_moe_exp_cnt     offset:0 atIndex:2];
            [enc setBuffer:e->b_moe_active_exps offset:0 atIndex:3];
            [enc setBuffer:e->b_moe_active_cnt  offset:0 atIndex:4];
            [enc setBytes:grp_cfg length:sizeof(grp_cfg) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_moe_gate_up_iq4xs_sg8_g];
            [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
            [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
            [enc setBuffer:e->b_cur             offset:0 atIndex:2];
            [enc setBuffer:e->b_moe_exp_pairs   offset:0 atIndex:3];
            [enc setBuffer:e->b_moe_exp_cnt     offset:0 atIndex:4];
            [enc setBuffer:e->b_moe_active_exps offset:0 atIndex:5];
            [enc setBuffer:e->b_moe_active_cnt  offset:0 atIndex:6];
            [enc setBuffer:e->b_moe_h           offset:0 atIndex:7];
            [enc setBytes:&p_stride length:sizeof(p_stride) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(512u / 32u, 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);

            if (B >= 128u && e->p_moe_down_q4k_bm64_g) {
                [enc setComputePipelineState:e->p_moe_down_q4k_bm64_g];
                [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
                [enc setBuffer:e->b_moe_h           offset:0 atIndex:1];
                [enc setBuffer:e->b_moe_exp_pairs   offset:0 atIndex:2];
                [enc setBuffer:e->b_moe_exp_cnt     offset:0 atIndex:3];
                [enc setBuffer:e->b_moe_active_exps offset:0 atIndex:4];
                [enc setBuffer:e->b_moe_active_cnt  offset:0 atIndex:5];
                [enc setBuffer:e->b_moe_h_down      offset:0 atIndex:6];
                [enc setBytes:&p_stride length:sizeof(p_stride) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 64u, 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (B >= 256u && e->p_moe_down_q4k_sg32_u4_g) {
                [enc setComputePipelineState:e->p_moe_down_q4k_sg32_u4_g];
                [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
                [enc setBuffer:e->b_moe_h           offset:0 atIndex:1];
                [enc setBuffer:e->b_moe_exp_pairs   offset:0 atIndex:2];
                [enc setBuffer:e->b_moe_exp_cnt     offset:0 atIndex:3];
                [enc setBuffer:e->b_moe_active_exps offset:0 atIndex:4];
                [enc setBuffer:e->b_moe_active_cnt  offset:0 atIndex:5];
                [enc setBuffer:e->b_moe_h_down      offset:0 atIndex:6];
                [enc setBytes:&p_stride length:sizeof(p_stride) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 32u, 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (B >= 96u && e->p_moe_down_q4k_sg16_h16_g) {
                [enc setComputePipelineState:e->p_moe_down_q4k_sg16_h16_g];
                [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
                [enc setBuffer:e->b_moe_h           offset:0 atIndex:1];
                [enc setBuffer:e->b_moe_exp_pairs   offset:0 atIndex:2];
                [enc setBuffer:e->b_moe_exp_cnt     offset:0 atIndex:3];
                [enc setBuffer:e->b_moe_active_exps offset:0 atIndex:4];
                [enc setBuffer:e->b_moe_active_cnt  offset:0 atIndex:5];
                [enc setBuffer:e->b_moe_h_down      offset:0 atIndex:6];
                [enc setBytes:&p_stride length:sizeof(p_stride) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 32u, 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:e->p_moe_down_q4k_noat_g];
                [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
                [enc setBuffer:e->b_moe_h           offset:0 atIndex:1];
                [enc setBuffer:e->b_moe_exp_pairs   offset:0 atIndex:2];
                [enc setBuffer:e->b_moe_exp_cnt     offset:0 atIndex:3];
                [enc setBuffer:e->b_moe_active_exps offset:0 atIndex:4];
                [enc setBuffer:e->b_moe_active_cnt  offset:0 atIndex:5];
                [enc setBuffer:e->b_moe_h_down      offset:0 atIndex:6];
                [enc setBytes:&p_stride length:sizeof(p_stride) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(2048u / 4u, 256u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_moe_reduce_top8_b];
            [enc setBuffer:e->b_moe_h_down offset:0 atIndex:0];
            [enc setBuffer:e->b_top_w      offset:0 atIndex:1];
            [enc setBuffer:e->b_sub_out    offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(2048u / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);
        } else {
            // Batched IQ4_XS + Q4_K MoE (optimal for small B=2..63 where SLC deduplicates hot experts!)
            [enc setComputePipelineState:e->p_moe_gate_up_iq4xs_b];
            [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
            [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
            [enc setBuffer:e->b_cur     offset:0 atIndex:2];
            [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
            [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(512u / 4u, 8u, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_moe_down_q4k_b];
            [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
            [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
            [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
            [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
            [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            enc_barrier(enc);
        }
    }

    [enc setComputePipelineState:e->p_ffn_shexp_comb_norm_b];
    [enc setBuffer:e->b_R       offset:0 atIndex:0];
    [enc setBuffer:e->b_cur     offset:0 atIndex:1];
    [enc setBuffer:e->slabs[L[10].slab_idx] offset:L[10].offset atIndex:2];
    [enc setBuffer:e->b_shexp_y offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:5];
    [enc setBuffer:e->slabs[next_norm_ref.slab_idx] offset:next_norm_ref.offset atIndex:6];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:7];
    [enc setBytes:&fuse_next_norm length:sizeof(fuse_next_norm) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
}

// ============================================================================
// Embedded blk.40 Native MTP Single-Step Runner (Exact Qwen4 graph_mtp!)
// ============================================================================

static void encode_mtp_step_in_cb(
    __unsafe_unretained MalmQwen4Engine *e,
    id<MTLCommandBuffer> *cb_io,
    id<MTLComputeCommandEncoder> *enc_io,
    uint32_t tok,
    __unsafe_unretained id<MTLBuffer> h_in_buf,
    uint64_t h_in_off,
    __unsafe_unretained id<MTLBuffer> R_out_buf,
    uint64_t R_out_off,
    uint32_t pos,
    uint32_t compute_draft_token
) {
    __unsafe_unretained id<MTLComputeCommandEncoder> enc = *enc_io;
    const MalmTensorRef *L40 = &e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE];

    // 1. e_hat = RMSNorm_2048(embd[tok], enorm); h_hat = RMSNorm_8192(h_in, hnorm); eh_cat[4, 4096]
    [enc setComputePipelineState:e->p_mtp_embed_hnorm];
    [enc setBuffer:e->slabs[e->refs[0].slab_idx]  offset:e->refs[0].offset  atIndex:0];
    [enc setBuffer:h_in_buf                       offset:h_in_off           atIndex:1];
    [enc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset atIndex:2];
    [enc setBuffer:e->slabs[e->refs[12].slab_idx] offset:e->refs[12].offset atIndex:3];
    [enc setBuffer:e->b_mtp_eh_cat                offset:0                  atIndex:4];
    [enc setBytes:&tok length:sizeof(tok) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    // 2. R_out[4, 2048] = eh_proj([4096, 2048]) @ eh_cat[4, 4096] (1 batched B=4 Q5_K GEMM!)
    encode_gemm_batch(e, enc, e->refs[13], e->b_mtp_eh_cat, 0, R_out_buf, R_out_off, 4096u, 2048u, 4u);
    enc_barrier(enc);

    // 3. blk.40 HC Attn Mix
    encode_hc_mix_single(e, enc, R_out_buf, L40[0], L40[1], L40[2], 1u);

    // 4. blk.40 QSA Attention (its own 1-layer KV + Indexer cache!)
    uint32_t use_sparse = (compute_draft_token && e->has_indexer && (pos + 1u) > 2051u) ? 1u : 0u;
    if (compute_draft_token) {
        encode_gemv(e, enc, L40[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u);
    }
    encode_gemv(e, enc, L40[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u);
    encode_gemv(e, enc, L40[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u);
    if (e->has_indexer && e->max_ctx > 2051u) {
        encode_qsa_indexer_update(e, enc, L40, 10u, pos, 1u, use_sparse);
    } else {
        enc_barrier(enc);
    }

    encode_qsa_qknorm_rope_kvstore(
        e, enc, L40, e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
        0ULL, 0ULL, pos, 1u, 0u
    );

    // KV-catch-up-only mode (prefill & post-accept): K/V + Indexer are now updated; skip attn/FFN/MoE!
    if (!compute_draft_token) return;

    if (use_sparse) {
        run_qsa_sparse_attention_sync_ex(
            e, cb_io, enc_io, L40, 10u,
            e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
            0ULL, 0ULL, pos, 1u
        );
        enc = *enc_io;
    } else {
        encode_qsa_dense_attn_ex(
            e, enc, e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
            0ULL, 0ULL, pos, 1u
        );
    }

    encode_gemv(e, enc, L40[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u);
    enc_barrier(enc);

    // 5. Post-Attn HC Combine + FFN RMSNorm
    [enc setComputePipelineState:e->p_hc_combine_rmsnorm];
    [enc setBuffer:R_out_buf    offset:R_out_off atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L40[3].slab_idx] offset:L40[3].offset atIndex:3];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    encode_hc_mix_after_norm(e, enc, L40[4], L40[5], 1u);

    // 6. blk.40 MoE (Q5_K routed experts) + Shared Expert (Q5_K)
    id<MTLComputePipelineState> r40_pso = fused_router_pso(e, L40[6]);
    if (r40_pso) {
        encode_moe_router_fused(e, enc, r40_pso, L40[6], 1u);
        encode_gemv(e, enc, L40[11], e->b_cur, 0, e->b_shexp_g, 0, 2048u, 512u);
        encode_gemv(e, enc, L40[12], e->b_cur, 0, e->b_shexp_u, 0, 2048u, 512u);
        enc_barrier(enc);

        uint32_t shexp_n = 512u;
        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:e->p_moe_gate_up_q5k];
        [enc setBuffer:e->slabs[L40[7].slab_idx] offset:L40[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L40[8].slab_idx] offset:L40[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 2u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);

        encode_gemv(e, enc, L40[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u);
        [enc setComputePipelineState:e->p_moe_down_q5k];
        [enc setBuffer:e->slabs[L40[9].slab_idx] offset:L40[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    } else {
        encode_gemv(e, enc, L40[6],  e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u);
        encode_gemv(e, enc, L40[11], e->b_cur, 0, e->b_shexp_g,       0, 2048u, 512u);
        encode_gemv(e, enc, L40[12], e->b_cur, 0, e->b_shexp_u,       0, 2048u, 512u);
        enc_barrier(enc);

        uint32_t shexp_n = 512u;
        [enc setComputePipelineState:e->p_moe_router];
        [enc setBuffer:e->b_router_logits offset:0 atIndex:0];
        [enc setBuffer:e->b_top_ids       offset:0 atIndex:1];
        [enc setBuffer:e->b_top_w         offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        encode_gemv(e, enc, L40[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u);
        [enc setComputePipelineState:e->p_moe_gate_up_q5k];
        [enc setBuffer:e->slabs[L40[7].slab_idx] offset:L40[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L40[8].slab_idx] offset:L40[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 2u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_moe_down_q5k];
        [enc setBuffer:e->slabs[L40[9].slab_idx] offset:L40[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    }

    // 7. Post-FFN combine + optional blk.40.nextn.hc_head_norm!
    uint32_t do_head = compute_draft_token ? 1u : 0u;
    [enc setComputePipelineState:e->p_ffn_shexp_comb_norm];
    [enc setBuffer:R_out_buf    offset:R_out_off atIndex:0];
    [enc setBuffer:e->b_cur     offset:0 atIndex:1];
    [enc setBuffer:e->slabs[L40[10].slab_idx] offset:L40[10].offset atIndex:2];
    [enc setBuffer:e->b_shexp_y offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:5];
    [enc setBuffer:e->slabs[e->refs[14].slab_idx] offset:e->refs[14].offset atIndex:6];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:7];
    [enc setBytes:&do_head length:sizeof(do_head) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    if (compute_draft_token) {
        encode_hc_mix_after_norm(e, enc, e->refs[15], e->refs[16], 0u);
        uint32_t vocab = MALM_FULL_VOCAB;
        if (e->use_draft_shortlist) {
            vocab = MALM_DRAFT_VOCAB;
            // Reuse rows [0..81919] + [248040..248167] directly from the 248K certified sketch when active!
            uint32_t n_base    = e->use_certified_lm ? MALM_DRAFT_VOCAB_BASE : vocab;
            uint32_t spec_base = e->use_certified_lm ? MALM_DRAFT_VOCAB_SPEC_BASE : vocab;
            uint32_t dims[4]   = { 2048u, vocab, n_base, spec_base };
            [enc setComputePipelineState:e->p_gemv_q4_0_soa];
            [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
            [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
            [enc setBuffer:e->b_cur         offset:0 atIndex:2];
            [enc setBuffer:e->b_logits      offset:0 atIndex:3];
            [enc setBytes:dims length:sizeof(dims) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            encode_gemv(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, vocab);
        }
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_argmax1];
        [enc setBuffer:e->b_logits  offset:0 atIndex:0];
        [enc setBuffer:e->b_arg_val offset:0 atIndex:1];
        [enc setBuffer:e->b_arg_idx offset:0 atIndex:2];
        [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_argmax2];
        [enc setBuffer:e->b_arg_val offset:0 atIndex:0];
        [enc setBuffer:e->b_arg_idx offset:0 atIndex:1];
        [enc setBuffer:e->b_out_tok offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }
}

// ============================================================================
// Sprint T: Single-CB Chained blk.40 MTP Draft Step (Fixed-K, 0 Mid-Draft CPU Sync)
// Direct-dispatched (slots_per_step=0 -> 100% OOM-proof at 99% VRAM / 64K ctx).
// Reads tok from GPU-resident b_mtp_chain_state->toks[step] and writes toks[step+1].
// ============================================================================
static void encode_mtp_chain_step_in_cb(
    MalmQwen4Engine *e,
    id<MTLCommandBuffer> *cb_io,
    id<MTLComputeCommandEncoder> *enc_io,
    uint32_t pos0,
    uint32_t step,
    uint32_t k_max
) {
    __unsafe_unretained id<MTLComputeCommandEncoder> enc = *enc_io;
    const MalmTensorRef *L40 = &e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE];
    id<MTLBuffer> h_in_buf = (step == 0u) ? e->b_mtp_h_pending : e->b_mtp_R;
    uint32_t pos = pos0 + step;

    // 1. Read toks[step] on GPU, RMSNorm embd + h_in -> eh_cat[4, 4096]
    [enc setComputePipelineState:e->p_mtp_chain_embed];
    [enc setBuffer:e->slabs[e->refs[0].slab_idx]  offset:e->refs[0].offset  atIndex:0];
    [enc setBuffer:h_in_buf                       offset:0                  atIndex:1];
    [enc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset atIndex:2];
    [enc setBuffer:e->slabs[e->refs[12].slab_idx] offset:e->refs[12].offset atIndex:3];
    [enc setBuffer:e->b_mtp_eh_cat                offset:0                  atIndex:4];
    [enc setBuffer:e->b_mtp_chain_state           offset:0                  atIndex:5];
    [enc setBytes:&step length:sizeof(step) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    // 2. b_mtp_R[4, 2048] = eh_proj([4096, 2048]) @ eh_cat[4, 4096]
    encode_gemm_batch(e, enc, e->refs[13], e->b_mtp_eh_cat, 0, e->b_mtp_R, 0, 4096u, 2048u, 4u);
    enc_barrier(enc);

    // 3. blk.40 HC Attn Mix
    encode_hc_mix_single(e, enc, e->b_mtp_R, L40[0], L40[1], L40[2], 1u);

    // 4. blk.40 QSA Attention (its own 1-layer KV + Indexer cache!)
    uint32_t use_sparse = (e->has_indexer && (pos + 1u) > 2051u) ? 1u : 0u;
    encode_gemv(e, enc, L40[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u);
    encode_gemv(e, enc, L40[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u);
    encode_gemv(e, enc, L40[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u);
    if (e->has_indexer && e->max_ctx > 2051u) {
        encode_qsa_indexer_update(e, enc, L40, 10u, pos, 1u, use_sparse);
    } else {
        enc_barrier(enc);
    }

    MalmMtpChainStepParams sp = { pos0, step, { 0u, 0u } };
    if (e->kv_q8) {
        [enc setComputePipelineState:e->p_mtp_chain_qknorm_q8];
        [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
        [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
        [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
        [enc setBuffer:e->slabs[L40[17].slab_idx] offset:L40[17].offset atIndex:3];
        [enc setBuffer:e->slabs[L40[18].slab_idx] offset:L40[18].offset atIndex:4];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
        [enc setBuffer:e->b_mtp_K_cache  offset:0 atIndex:7];
        [enc setBuffer:e->b_mtp_V_cache  offset:0 atIndex:8];
        [enc setBuffer:e->b_mtp_K_scales offset:0 atIndex:9];
        [enc setBuffer:e->b_mtp_V_scales offset:0 atIndex:10];
        [enc setBuffer:e->b_mtp_chain_state offset:0 atIndex:11];
        [enc setBytes:&sp length:sizeof(sp) atIndex:12];
    } else {
        [enc setComputePipelineState:e->p_mtp_chain_qknorm];
        [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
        [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
        [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
        [enc setBuffer:e->slabs[L40[17].slab_idx] offset:L40[17].offset atIndex:3];
        [enc setBuffer:e->slabs[L40[18].slab_idx] offset:L40[18].offset atIndex:4];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
        [enc setBuffer:e->b_mtp_K_cache offset:0 atIndex:7];
        [enc setBuffer:e->b_mtp_V_cache offset:0 atIndex:8];
        [enc setBuffer:e->b_mtp_chain_state offset:0 atIndex:9];
        [enc setBytes:&sp length:sizeof(sp) atIndex:10];
    }
    [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_barrier(enc);

    if (use_sparse) {
        run_qsa_sparse_attention_sync_ex(
            e, cb_io, enc_io, L40, 10u,
            e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
            0ULL, 0ULL, pos, 1u
        );
        enc = *enc_io;
    } else if (e->kv_q8) {
        [enc setComputePipelineState:e->p_mtp_chain_qsa_dense_q8];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
        [enc setBuffer:e->b_mtp_K_cache  offset:0 atIndex:2];
        [enc setBuffer:e->b_mtp_V_cache  offset:0 atIndex:3];
        [enc setBuffer:e->b_mtp_K_scales offset:0 atIndex:4];
        [enc setBuffer:e->b_mtp_V_scales offset:0 atIndex:5];
        [enc setBuffer:e->b_attn_o offset:0 atIndex:6];
        [enc setBuffer:e->b_mtp_chain_state offset:0 atIndex:7];
        [enc setBytes:&sp length:sizeof(sp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
    } else {
        [enc setComputePipelineState:e->p_mtp_chain_qsa_dense];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
        [enc setBuffer:e->b_mtp_K_cache offset:0 atIndex:2];
        [enc setBuffer:e->b_mtp_V_cache offset:0 atIndex:3];
        [enc setBuffer:e->b_attn_o offset:0 atIndex:4];
        [enc setBuffer:e->b_mtp_chain_state offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
    }

    encode_gemv(e, enc, L40[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u);
    enc_barrier(enc);

    // 5. Post-Attn HC Combine + FFN RMSNorm
    [enc setComputePipelineState:e->p_hc_combine_rmsnorm];
    [enc setBuffer:e->b_mtp_R   offset:0 atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L40[3].slab_idx] offset:L40[3].offset atIndex:3];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    encode_hc_mix_after_norm(e, enc, L40[4], L40[5], 1u);

    // 6. blk.40 MoE (Q5_K) + Shared Expert (Q5_K)
    id<MTLComputePipelineState> r40_pso = fused_router_pso(e, L40[6]);
    if (r40_pso) {
        encode_moe_router_fused(e, enc, r40_pso, L40[6], 1u);
        encode_gemv(e, enc, L40[11], e->b_cur, 0, e->b_shexp_g, 0, 2048u, 512u);
        encode_gemv(e, enc, L40[12], e->b_cur, 0, e->b_shexp_u, 0, 2048u, 512u);
        enc_barrier(enc);

        uint32_t shexp_n = 512u;
        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:e->p_moe_gate_up_q5k];
        [enc setBuffer:e->slabs[L40[7].slab_idx] offset:L40[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L40[8].slab_idx] offset:L40[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 2u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);

        encode_gemv(e, enc, L40[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u);
        [enc setComputePipelineState:e->p_moe_down_q5k];
        [enc setBuffer:e->slabs[L40[9].slab_idx] offset:L40[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    } else {
        encode_gemv(e, enc, L40[6],  e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u);
        encode_gemv(e, enc, L40[11], e->b_cur, 0, e->b_shexp_g,       0, 2048u, 512u);
        encode_gemv(e, enc, L40[12], e->b_cur, 0, e->b_shexp_u,       0, 2048u, 512u);
        enc_barrier(enc);

        uint32_t shexp_n = 512u;
        [enc setComputePipelineState:e->p_moe_router];
        [enc setBuffer:e->b_router_logits offset:0 atIndex:0];
        [enc setBuffer:e->b_top_ids       offset:0 atIndex:1];
        [enc setBuffer:e->b_top_w         offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        encode_gemv(e, enc, L40[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u);
        [enc setComputePipelineState:e->p_moe_gate_up_q5k];
        [enc setBuffer:e->slabs[L40[7].slab_idx] offset:L40[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L40[8].slab_idx] offset:L40[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 2u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_moe_down_q5k];
        [enc setBuffer:e->slabs[L40[9].slab_idx] offset:L40[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    }

    // 7. Post-FFN combine + blk.40.nextn.hc_head_norm + LM Head + GPU-resident Argmax into b_mtp_chain_state
    uint32_t do_head = 1u;
    [enc setComputePipelineState:e->p_ffn_shexp_comb_norm];
    [enc setBuffer:e->b_mtp_R   offset:0 atIndex:0];
    [enc setBuffer:e->b_cur     offset:0 atIndex:1];
    [enc setBuffer:e->slabs[L40[10].slab_idx] offset:L40[10].offset atIndex:2];
    [enc setBuffer:e->b_shexp_y offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:5];
    [enc setBuffer:e->slabs[e->refs[14].slab_idx] offset:e->refs[14].offset atIndex:6];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:7];
    [enc setBytes:&do_head length:sizeof(do_head) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    encode_hc_mix_after_norm(e, enc, e->refs[15], e->refs[16], 0u);

    uint32_t vocab = MALM_FULL_VOCAB;
    uint32_t sl_base = MALM_FULL_VOCAB;
    uint32_t sp_base = MALM_FULL_VOCAB;
    if (e->use_draft_shortlist && e->p_mtp_chain_gemv_q4_0_soa) {
        vocab   = MALM_DRAFT_VOCAB;
        sl_base = MALM_DRAFT_VOCAB_BASE;
        sp_base = MALM_DRAFT_VOCAB_SPEC_BASE;
        uint32_t n_base    = e->use_certified_lm ? MALM_DRAFT_VOCAB_BASE : vocab;
        uint32_t spec_base = e->use_certified_lm ? MALM_DRAFT_VOCAB_SPEC_BASE : vocab;
        uint32_t dims[4]   = { 2048u, vocab, n_base, spec_base };
        [enc setComputePipelineState:e->p_mtp_chain_gemv_q4_0_soa];
        [enc setBuffer:e->b_draft_lm_qs     offset:0 atIndex:0];
        [enc setBuffer:e->b_draft_lm_sc     offset:0 atIndex:1];
        [enc setBuffer:e->b_cur             offset:0 atIndex:2];
        [enc setBuffer:e->b_logits          offset:0 atIndex:3];
        [enc setBuffer:e->b_mtp_chain_state offset:0 atIndex:4];
        [enc setBytes:dims length:sizeof(dims) atIndex:5];
        [enc setBytes:&step length:sizeof(step) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((vocab + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_gemv(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, vocab);
    }
    enc_barrier(enc);

    uint32_t a1_cfg[2] = { vocab, step };
    [enc setComputePipelineState:e->p_mtp_chain_argmax1];
    [enc setBuffer:e->b_logits          offset:0 atIndex:0];
    [enc setBuffer:e->b_arg_val         offset:0 atIndex:1];
    [enc setBuffer:e->b_arg_idx         offset:0 atIndex:2];
    [enc setBuffer:e->b_mtp_chain_state offset:0 atIndex:3];
    [enc setBytes:a1_cfg length:sizeof(a1_cfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    // Fixed-K in 1-CB direct-dispatch mode (margin_thresh=0, slots_per_step=0 -> zero wasted unguarded work, 0 OOM risk!)
    MalmMtpChainArgmaxCfg acfg = {
        .step           = step,
        .k_max          = k_max,
        .vocab          = vocab,
        .shortlist_base = sl_base,
        .spec_base      = sp_base,
        .slots_per_step = 0u,
        .margin_thresh  = 0.0f,
        .margin_slope   = 0.30f,
        .flags          = 0u,
        .pad            = { 0u, 0u, 0u }
    };
    [enc setComputePipelineState:e->p_mtp_chain_argmax_margin];
    [enc setBuffer:e->b_arg_val         offset:0 atIndex:0];
    [enc setBuffer:e->b_arg_idx         offset:0 atIndex:1];
    [enc setBuffer:e->b_mtp_chain_state offset:0 atIndex:2];
    [enc setBuffer:e->b_mtp_chain_state offset:0 atIndex:3]; // unused when slots_per_step == 0
    [enc setBytes:&acfg length:sizeof(acfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
}

// ============================================================================
// Sprint M: Certified Two-Stage Exact 248K Greedy LM Head (B = 1..7, Zero CPU Sync!)
// ============================================================================

static void encode_certified_lm_head(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    __unsafe_unretained id<MTLBuffer> x_buf,
    uint64_t x_off,
    uint32_t B
) {
    const uint32_t K = 2048u;
    const uint32_t vocab = MALM_FULL_VOCAB;
    const uint32_t cap = MALM_CERT_SURV_CAP;

    uint32_t xcfg[2] = { K, cap };
    [enc setComputePipelineState:e->p_cert_xnorm];
    [enc setBuffer:x_buf              offset:x_off atIndex:0];
    [enc setBuffer:e->b_cert_xnorm    offset:0 atIndex:1];
    [enc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:2];
    [enc setBytes:xcfg length:sizeof(xcfg) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (B == 1u) {
        uint32_t dims[4] = { K, vocab, vocab, vocab };
        [enc setComputePipelineState:e->p_gemv_q4_0_soa];
        [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
        [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
        [enc setBuffer:x_buf            offset:x_off atIndex:2];
        [enc setBuffer:e->b_logits      offset:0 atIndex:3];
        [enc setBytes:dims length:sizeof(dims) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((vocab + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (B <= 3u) {
        uint32_t dims[4] = { K, vocab, B, 0u };
        [enc setComputePipelineState:e->p_gemm_q4_0_b3];
        [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
        [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
        [enc setBuffer:x_buf            offset:x_off atIndex:2];
        [enc setBuffer:e->b_logits      offset:0 atIndex:3];
        [enc setBytes:dims length:sizeof(dims) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((vocab + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (e->p_lm_head_q4_0_b8_fast) {
        uint32_t dims[4] = { K, vocab, B, 0u };
        [enc setComputePipelineState:e->p_lm_head_q4_0_b8_fast];
        [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
        [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
        [enc setBuffer:x_buf            offset:x_off atIndex:2];
        [enc setBuffer:e->b_logits      offset:0 atIndex:3];
        [enc setBytes:dims length:sizeof(dims) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((vocab + 31u) / 32u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t dims[4] = { K, vocab, B, 0u };
        [enc setComputePipelineState:e->p_gemm_q4_0_sg8];
        [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
        [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
        [enc setBuffer:x_buf            offset:x_off atIndex:2];
        [enc setBuffer:e->b_logits      offset:0 atIndex:3];
        [enc setBytes:dims length:sizeof(dims) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((vocab + 31u) / 32u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    enc_barrier(enc);

    [enc setComputePipelineState:e->p_argmax1_b];
    [enc setBuffer:e->b_logits  offset:0 atIndex:0];
    [enc setBuffer:e->b_arg_val offset:0 atIndex:1];
    [enc setBuffer:e->b_arg_idx offset:0 atIndex:2];
    [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    [enc setComputePipelineState:e->p_cert_lb_top4];
    [enc setBuffer:e->b_arg_val offset:0 atIndex:0];
    [enc setBuffer:e->b_arg_idx offset:0 atIndex:1];
    [enc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:2];
    [enc setBuffer:x_buf            offset:x_off atIndex:3];
    [enc setBuffer:e->b_cert_lb_val offset:0 atIndex:4];
    [enc setBuffer:e->b_cert_lb_idx offset:0 atIndex:5];
    [enc setBytes:&K length:sizeof(K) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    uint32_t c_cfg[2] = { vocab, cap };
    [enc setComputePipelineState:e->p_cert_collect];
    [enc setBuffer:e->b_logits        offset:0 atIndex:0];
    [enc setBuffer:e->b_lm_sketch_err offset:0 atIndex:1];
    [enc setBuffer:e->b_cert_xnorm    offset:0 atIndex:2];
    [enc setBuffer:e->b_cert_lb_val   offset:0 atIndex:3];
    [enc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:4];
    [enc setBuffer:e->b_cert_surv_ids offset:0 atIndex:5];
    [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    uint32_t i_cfg[4] = { B, vocab, cap, 0u };
    [enc setComputePipelineState:e->p_cert_prep_ind];
    [enc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:0];
    [enc setBuffer:e->b_cert_indirect offset:0 atIndex:1];
    [enc setBytes:i_cfg length:sizeof(i_cfg) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    enc_barrier(enc);

    uint32_t s_cfg[2] = { K, cap };
    [enc setComputePipelineState:e->p_cert_q6k_surv];
    [enc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:0];
    [enc setBuffer:x_buf              offset:x_off atIndex:1];
    [enc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:2];
    [enc setBuffer:e->b_cert_surv_ids offset:0 atIndex:3];
    [enc setBuffer:e->b_cert_surv_val offset:0 atIndex:4];
    [enc setBytes:s_cfg length:sizeof(s_cfg) atIndex:5];
    [enc dispatchThreadgroupsWithIndirectBuffer:e->b_cert_indirect indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    uint32_t f_cfg[4] = { K, vocab, cap, 0u };
    [enc setComputePipelineState:e->p_cert_q6k_fall];
    [enc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:0];
    [enc setBuffer:x_buf              offset:x_off atIndex:1];
    [enc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:2];
    [enc setBuffer:e->b_logits        offset:0 atIndex:3];
    [enc setBytes:f_cfg length:sizeof(f_cfg) atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:e->b_cert_indirect indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_barrier(enc);

    [enc setComputePipelineState:e->p_cert_final_arg];
    [enc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:0];
    [enc setBuffer:e->b_cert_surv_ids offset:0 atIndex:1];
    [enc setBuffer:e->b_cert_surv_val offset:0 atIndex:2];
    [enc setBuffer:e->b_logits        offset:0 atIndex:3];
    [enc setBuffer:e->b_cert_lb_val   offset:0 atIndex:4];
    [enc setBuffer:e->b_cert_lb_idx   offset:0 atIndex:5];
    [enc setBuffer:e->b_out_tok       offset:0 atIndex:6];
    [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Flush any lazy deferred GDN speculative tape into BF16 b_gdn_S before non-spec step/prefill/snapshot!
static void flush_pending_gdn_tape(MalmQwen4Engine *e) {
    if (!e || !e->gdn_bf16 || e->gdn_tape_pending == 0u) return;
    uint32_t n_pend = e->gdn_tape_pending;
    e->gdn_tape_pending = 0u;
    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    uint32_t rparams4[4] = { n_pend, 1u, 0u, 0u }; // mode=1 replay_only into BF16 b_gdn_S
    uint32_t gdn_idx = 0u;
    for (uint32_t il = 0u; il < MALM_NUM_LAYERS; ++il) {
        if (((il + 1u) % 4u) == 0u) continue;
        const MalmTensorRef *L = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];
        uint64_t conv_off = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL * sizeof(float);
        uint64_t ba_off   = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL   * sizeof(float);
        uint64_t S_off    = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
        [enc setComputePipelineState:e->p_gdn_recur_b_bf16];
        [enc setBuffer:e->b_spec_qkv_conv_alt   offset:conv_off atIndex:0];
        [enc setBuffer:e->b_spec_beta_alpha_alt offset:ba_off   atIndex:1];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
        [enc setBuffer:e->b_gdn_S               offset:S_off    atIndex:4];
        [enc setBuffer:e->b_gdn_o               offset:0        atIndex:5];
        [enc setBytes:rparams4 length:sizeof(rparams4) atIndex:6];
        [enc setBuffer:e->b_spec_qkv_conv_alt   offset:conv_off atIndex:7];
        [enc setBuffer:e->b_spec_beta_alpha_alt offset:ba_off   atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        gdn_idx++;
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        fprintf(stderr, "malm_qwen4: flush_pending_gdn_tape CB error: %s\n", cb.error.localizedDescription.UTF8String);
        e->last_cb_error = 1u;
    }
}

// ============================================================================
// Public Entry Point 1: Single-Token Decode Step
// ============================================================================

uint32_t malm_qwen4_step(uint64_t eng_handle, uint32_t token_id, uint32_t pos, uint32_t compute_logits) {
    if (!eng_handle) return 0;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        flush_pending_gdn_tape(e);
        if (pos >= e->max_ctx) pos = e->max_ctx - 1u;

        uint64_t wait_val = ++e->ple_event_val;
        e->sig_ctx.event = e->ple_event;
        e->sig_ctx.value = wait_val;
        malm_engram_fetch_async(e->engram, token_id, (float *)e->b_emb_ple.contents, ple_signal_cb, &e->sig_ctx);

        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        uint32_t dim = 2048u;
        [enc setComputePipelineState:e->p_embed_q5k];
        [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
        [enc setBuffer:e->b_R offset:0 atIndex:1];
        [enc setBytes:&token_id length:sizeof(token_id) atIndex:2];
        [enc setBytes:&dim length:sizeof(dim) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        encode_layer_body_single(e, &cb, &enc, 0u, 0u, 0u, pos, 0u, 0u, e->refs[1]);
        [enc endEncoding];

        [cb encodeWaitForEvent:e->ple_event value:wait_val];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        encode_gemv(e, enc, e->refs[5], e->b_emb_ple, 0, e->b_ple_K, 0, 2048u, 8192u);
        encode_gemv(e, enc, e->refs[6], e->b_emb_ple, 0, e->b_ple_V, 0, 2048u, 2048u);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_ple_gate_norm];
        [enc setBuffer:e->b_R offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_K offset:0 atIndex:1];
        [enc setBuffer:e->b_ple_V offset:0 atIndex:2];
        [enc setBuffer:e->slabs[e->refs[7].slab_idx] offset:e->refs[7].offset atIndex:3];
        [enc setBuffer:e->slabs[e->refs[8].slab_idx] offset:e->refs[8].offset atIndex:4];
        [enc setBuffer:e->slabs[e->refs[9].slab_idx] offset:e->refs[9].offset atIndex:5];
        [enc setBuffer:e->b_ple_G    offset:0 atIndex:6];
        [enc setBuffer:e->b_ple_Ghat offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_ple_conv_inj];
        [enc setBuffer:e->b_R        offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_G    offset:0 atIndex:1];
        [enc setBuffer:e->b_ple_Ghat offset:0 atIndex:2];
        [enc setBuffer:e->b_ple_hist offset:0 atIndex:3];
        [enc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        uint32_t need_out_hc = (compute_logits || e->dsp_taps_enabled) ? 1u : 0u;
        uint32_t gdn_idx = 1u, qsa_idx = 0u;
        for (uint32_t il = 1u; il < MALM_NUM_LAYERS; ++il) {
            uint32_t attn_norm_done = (il > 1u) ? 1u : 0u;
            uint32_t fuse_next = (il + 1u < MALM_NUM_LAYERS) ? 1u : need_out_hc;
            MalmTensorRef next_norm = (il + 1u < MALM_NUM_LAYERS)
                ? e->refs[MALM_GLOBAL_SLOTS + (il + 1u) * MALM_LAYER_STRIDE]
                : e->refs[1];
            encode_layer_body_single(e, &cb, &enc, il, gdn_idx, qsa_idx, pos, attn_norm_done, fuse_next, next_norm);
            if (((il + 1u) % 4u) != 0u) gdn_idx++;
            else qsa_idx++;
        }

        if (need_out_hc) {
            encode_hc_mix_after_norm(e, enc, e->refs[2], e->refs[3], 0u);
            if (e->dsp_taps_enabled) {
                dspine2_maybe_capture_h_tap(e, cb, &enc, 1u, 0u);
            }
        }
        if (compute_logits) {
            if (e->use_certified_lm && e->temperature <= 0.0f) {
                encode_certified_lm_head(e, enc, e->b_cur, 0ULL, 1u);
            } else {
                encode_gemv(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, 248320u);
                enc_barrier(enc);

                if (e->temperature <= 0.0f) {
                    uint32_t vocab = 248320u;
                    [enc setComputePipelineState:e->p_argmax1];
                    [enc setBuffer:e->b_logits  offset:0 atIndex:0];
                    [enc setBuffer:e->b_arg_val offset:0 atIndex:1];
                    [enc setBuffer:e->b_arg_idx offset:0 atIndex:2];
                    [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_barrier(enc);

                    [enc setComputePipelineState:e->p_argmax2];
                    [enc setBuffer:e->b_arg_val offset:0 atIndex:0];
                    [enc setBuffer:e->b_arg_idx offset:0 atIndex:1];
                    [enc setBuffer:e->b_out_tok offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        malm_engram_wait(e->engram);
        if (cb.error) {
            e->last_cb_error = 1u;
            e->live_len = 0u;
            sync_draft_history_reset(e);
            fprintf(stderr, "malm_qwen4: step CB error: %s\n", cb.error.localizedDescription.UTF8String);
            return 0xFFFFFFFFu;
        }
        e->mtp_ready = 0u; // single-step does not advance blk.40 KV cache
        if (e->dsp_taps_enabled) {
            dspine2_commit_taps_after_cb(e, 0u, 0u, 1u, pos + 1u);
        }
        if (e->has_dflash2) {
            dflash2_commit_ctx_sync(e, 0u, 1u, pos);
        }
        if (e->live_tokens && pos == e->live_len && pos < e->max_ctx) {
            e->live_tokens[pos] = token_id;
            e->live_len = pos + 1u;
            sync_draft_history_append(e, pos, 1u);
        } else {
            e->live_len = 0u;
            sync_draft_history_reset(e);
        }

        if (compute_logits) {
            if (e->temperature <= 0.0f) return *(const uint32_t *)e->b_out_tok.contents;
            return sample_from_logits(e, (const float *)e->b_logits.contents, 248320u);
        }
        return 0u;
    }
}

// ============================================================================
// Internal Batched Trunk Forward Pass (Shared by Prefill AND MTP Verify!)
// ============================================================================

static void run_trunk_batch_internal_ex(
    MalmQwen4Engine *e,
    const uint32_t *tokens,
    uint32_t B,
    uint32_t pos0,
    uint32_t logits_mode,       // 0 = none, 1 = last token only (prefill), 2 = ALL B tokens (MTP verify!)
    uint32_t save_spec_replay,  // 1 = MTP verify (ping-pong S[cur]->S[1-cur], save b_spec_*)
    uint32_t engram_prefetched, // count of leading tokens ALREADY fetched into b_emb_ple!
    uint64_t pre_wait_val,      // if non-zero, b_emb_ple is already in-flight on ple_event == pre_wait_val!
    const uint32_t *next_tokens,// optional next prefill chunk to prefetch into b_emb_ple_alt while GPU runs!
    uint32_t next_B,
    uint64_t *next_wait_out
) {
    if (next_wait_out) *next_wait_out = 0ULL;
    memcpy(e->b_tokens_in.contents, tokens, (size_t)B * sizeof(uint32_t));

    uint64_t wait_val = pre_wait_val;
    if (pre_wait_val == 0ULL) {
        wait_val = ++e->ple_event_val;
        e->sig_ctx.event = e->ple_event;
        e->sig_ctx.value = wait_val;
        if (e->tree_verify_active) {
            malm_engram_fetch_tree_async(
                e->engram,
                tokens,
                e->spec_tree.parent,
                B,
                (float *)e->b_emb_ple.contents,
                ple_signal_cb,
                &e->sig_ctx
            );
        } else if (engram_prefetched < B) {
            malm_engram_fetch_batch_async(
                e->engram,
                tokens + engram_prefetched,
                B - engram_prefetched,
                (float *)e->b_emb_ple.contents + (size_t)engram_prefetched * 2048ULL,
                ple_signal_cb,
                &e->sig_ctx
            );
        } else {
            malm_engram_wait(e->engram);
            e->ple_event.signaledValue = wait_val;
        }
    }

    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    uint32_t dim = 2048u;
    [enc setComputePipelineState:e->p_embed_q5k_b];
    [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
    [enc setBuffer:e->b_R offset:0 atIndex:1];
    [enc setBuffer:e->b_tokens_in offset:0 atIndex:2];
    [enc setBytes:&dim length:sizeof(dim) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    if (e->img_override_active && e->p_embed_override_hc4_b != nil) {
        [enc setComputePipelineState:e->p_embed_override_hc4_b];
        [enc setBuffer:e->b_R          offset:0 atIndex:0];
        [enc setBuffer:e->b_img_embd   offset:0 atIndex:1];
        [enc setBuffer:e->b_img_is_img offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }

    encode_layer_body_batch(e, &cb, &enc, 0u, 0u, 0u, pos0, B, 0u, 0u, e->refs[1], save_spec_replay);
    [enc endEncoding];

    [cb encodeWaitForEvent:e->ple_event value:wait_val];
    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    encode_gemm_batch(e, enc, e->refs[5], e->b_emb_ple, 0, e->b_ple_K, 0, 2048u, 8192u, B);
    encode_gemm_batch(e, enc, e->refs[6], e->b_emb_ple, 0, e->b_ple_V, 0, 2048u, 2048u, B);
    enc_barrier(enc);

    [enc setComputePipelineState:e->p_ple_gate_norm_b];
    [enc setBuffer:e->b_R offset:0 atIndex:0];
    [enc setBuffer:e->b_ple_K offset:0 atIndex:1];
    [enc setBuffer:e->b_ple_V offset:0 atIndex:2];
    [enc setBuffer:e->slabs[e->refs[7].slab_idx] offset:e->refs[7].offset atIndex:3];
    [enc setBuffer:e->slabs[e->refs[8].slab_idx] offset:e->refs[8].offset atIndex:4];
    [enc setBuffer:e->slabs[e->refs[9].slab_idx] offset:e->refs[9].offset atIndex:5];
    [enc setBuffer:e->b_ple_G    offset:0 atIndex:6];
    [enc setBuffer:e->b_ple_Ghat offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    if (e->tree_verify_active && e->p_ple_conv_inj_tree) {
        [enc setComputePipelineState:e->p_ple_conv_inj_tree];
        [enc setBuffer:e->b_R        offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_G    offset:0 atIndex:1];
        [enc setBuffer:e->b_ple_Ghat offset:0 atIndex:2];
        [enc setBuffer:e->b_ple_hist offset:0 atIndex:3];
        [enc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
        [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    } else {
        uint32_t ple_p[2] = { B, 0u };
        [enc setComputePipelineState:e->p_ple_conv_inj_b];
        [enc setBuffer:e->b_R        offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_G    offset:0 atIndex:1];
        [enc setBuffer:e->b_ple_Ghat offset:0 atIndex:2];
        [enc setBuffer:e->b_ple_hist offset:0 atIndex:3];
        [enc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
        [enc setBytes:ple_p length:sizeof(ple_p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }

    uint32_t gdn_idx = 1u, qsa_idx = 0u;
    for (uint32_t il = 1u; il < MALM_NUM_LAYERS; ++il) {
        uint32_t attn_norm_done = (il > 1u) ? 1u : 0u;
        uint32_t fuse_next = (il + 1u < MALM_NUM_LAYERS) ? 1u : (logits_mode != 0u ? 1u : 0u);
        MalmTensorRef next_norm = (il + 1u < MALM_NUM_LAYERS)
            ? e->refs[MALM_GLOBAL_SLOTS + (il + 1u) * MALM_LAYER_STRIDE]
            : e->refs[1];
        encode_layer_body_batch(e, &cb, &enc, il, gdn_idx, qsa_idx, pos0, B, attn_norm_done, fuse_next, next_norm, save_spec_replay);
        if (((il + 1u) % 4u) != 0u) gdn_idx++;
        else qsa_idx++;
    }

    if (logits_mode == 1u) {
        // Compute logits ONLY for the last token (index B - 1)
        encode_hc_mix_batch_after_norm(e, enc, e->refs[2], e->refs[3], 0u, B);
        if (e->dsp_taps_enabled) {
            dspine2_maybe_capture_h_tap(e, cb, &enc, B, 0u);
        }
        uint64_t last_cur_off = (uint64_t)(B - 1u) * 2048ULL * sizeof(float);
        if (e->use_certified_lm && e->temperature <= 0.0f) {
            encode_certified_lm_head(e, enc, e->b_cur, last_cur_off, 1u);
        } else {
            encode_gemv(e, enc, e->refs[4], e->b_cur, last_cur_off, e->b_logits, 0, 2048u, 248320u);
            enc_barrier(enc);
            if (e->temperature <= 0.0f) {
                uint32_t vocab = 248320u;
                [enc setComputePipelineState:e->p_argmax1];
                [enc setBuffer:e->b_logits  offset:0 atIndex:0];
                [enc setBuffer:e->b_arg_val offset:0 atIndex:1];
                [enc setBuffer:e->b_arg_idx offset:0 atIndex:2];
                [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_barrier(enc);

                [enc setComputePipelineState:e->p_argmax2];
                [enc setBuffer:e->b_arg_val offset:0 atIndex:0];
                [enc setBuffer:e->b_arg_idx offset:0 atIndex:1];
                [enc setBuffer:e->b_out_tok offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    } else if (logits_mode == 2u) {
        // Compute logits + GPU argmax for ALL B tokens (B <= MALM_MAX_SPEC_M = 8)
        encode_hc_mix_batch_after_norm(e, enc, e->refs[2], e->refs[3], 0u, B);
        if (e->dsp_taps_enabled) {
            dspine2_maybe_capture_h_tap(e, cb, &enc, B, save_spec_replay);
        }
        if (e->use_certified_lm && e->temperature <= 0.0f && B <= MALM_MAX_SPEC_M) {
            encode_certified_lm_head(e, enc, e->b_cur, 0ULL, B);
        } else {
            encode_gemm_batch(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, 248320u, B);
            enc_barrier(enc);

            uint32_t vocab = 248320u;
            [enc setComputePipelineState:e->p_argmax1_b];
            [enc setBuffer:e->b_logits  offset:0 atIndex:0];
            [enc setBuffer:e->b_arg_val offset:0 atIndex:1];
            [enc setBuffer:e->b_arg_idx offset:0 atIndex:2];
            [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_argmax2_b];
            [enc setBuffer:e->b_arg_val offset:0 atIndex:0];
            [enc setBuffer:e->b_arg_idx offset:0 atIndex:1];
            [enc setBuffer:e->b_out_tok offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else if (logits_mode == 3u) {
        // Anchor prefill tap capture for DSpine2: run final output_hc collapse, skip 248K LM head
        encode_hc_mix_batch_after_norm(e, enc, e->refs[2], e->refs[3], 0u, B);
        if (e->dsp_taps_enabled) {
            dspine2_maybe_capture_h_tap(e, cb, &enc, B, 0u);
        }
    }

    [enc endEncoding];
    double t_commit = CFAbsoluteTimeGetCurrent();
    [cb commit];
    // Overlap next prefill chunk's NVMe Engram reads with current chunk's ~550ms GPU execution!
    malm_engram_wait(e->engram);
    if (next_tokens && next_B > 0u && e->b_emb_ple_alt) {
        uint64_t nval = ++e->ple_event_val;
        e->sig_ctx.event = e->ple_event;
        e->sig_ctx.value = nval;
        malm_engram_fetch_batch_async(
            e->engram,
            next_tokens,
            next_B,
            (float *)e->b_emb_ple_alt.contents,
            ple_signal_cb,
            &e->sig_ctx
        );
        if (next_wait_out) *next_wait_out = nval;
    }
    [cb waitUntilCompleted];
    malm_ane_finish_chunk(&e->ane);
    double t_done = CFAbsoluteTimeGetCurrent();
    if (cb.error) {
        e->last_cb_error = 1u;
        fprintf(stderr, "malm_qwen4: batch CB error: %s\n", cb.error.localizedDescription.UTF8String);
    }
    if (e->env_gpu_time) {
        double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        double kern_ms = (cb.kernelEndTime - cb.kernelStartTime) * 1e3;
        double wall_ms = (t_done - t_commit) * 1e3;
        fprintf(stderr, "[GPU B=%u pos0=%u mode=%u] wall=%.2fms gpu=%.2fms kern=%.2fms overhead=%.2fms\n",
                B, pos0, logits_mode, wall_ms, gpu_ms, kern_ms, wall_ms - gpu_ms);
    }
    if (e->env_debug) {
        const float *rf = (const float *)e->b_R.contents;
        const float *cf = (const float *)e->b_cur.contents;
        const float *lf = (const float *)e->b_logits.contents;
        const uint32_t *ot = (const uint32_t *)e->b_out_tok.contents;
        fprintf(stderr, "[DBG batch B=%u pos0=%u mode=%u tok0=%u tokLast=%u] R[0]=%.4f Rlast=%.4f curLast=%.4f logit0=%.4f out0=%u\n",
                B, pos0, logits_mode, tokens[0], tokens[B-1],
                rf[0], rf[(B-1)*8192], cf[(B-1)*2048], lf[0], ot[0]);
    }
    if (!next_tokens || next_B == 0u) {
        malm_engram_wait(e->engram);
    }
}

static void run_trunk_batch_internal(
    MalmQwen4Engine *e,
    const uint32_t *tokens,
    uint32_t B,
    uint32_t pos0,
    uint32_t logits_mode,
    uint32_t save_spec_replay,
    uint32_t engram_prefetched
) {
    run_trunk_batch_internal_ex(e, tokens, B, pos0, logits_mode, save_spec_replay, engram_prefetched, 0ULL, NULL, 0u, NULL);
}

// ============================================================================
// Batched blk.40 Prefill KV Catch-Up (B <= MALM_MAX_BATCH = 256 in ~10 dispatches vs serial!)
// ============================================================================

static void encode_mtp_kv_catchup_batch_in_cb(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    uint32_t B,
    uint32_t pos0,
    __unsafe_unretained id<MTLBuffer> h0_buf,
    uint64_t h0_off,
    __unsafe_unretained id<MTLBuffer> hrest_buf,
    uint64_t hrest_off
) {
    const MalmTensorRef *L40 = &e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE];

    // 1. Build eh_cat[B * 4, 4096] from (tokens[bi], bi==0 ? h0 : hrest[bi-1])
    [enc setComputePipelineState:e->p_mtp_embed_hnorm_b];
    [enc setBuffer:e->slabs[e->refs[0].slab_idx]  offset:e->refs[0].offset  atIndex:0];
    [enc setBuffer:h0_buf                         offset:h0_off             atIndex:1];
    [enc setBuffer:hrest_buf                      offset:hrest_off          atIndex:2];
    [enc setBuffer:e->b_tokens_in                 offset:0                  atIndex:3];
    [enc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset atIndex:4];
    [enc setBuffer:e->slabs[e->refs[12].slab_idx] offset:e->refs[12].offset atIndex:5];
    [enc setBuffer:e->b_mtp_eh_cat                offset:0                  atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    if (e->img_override_active && e->p_mtp_override_eh_cat_b != nil) {
        [enc setComputePipelineState:e->p_mtp_override_eh_cat_b];
        [enc setBuffer:e->b_mtp_eh_cat                offset:0                  atIndex:0];
        [enc setBuffer:e->b_img_embd                  offset:0                  atIndex:1];
        [enc setBuffer:e->b_img_is_img                offset:0                  atIndex:2];
        [enc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }

    // 2. The barrier above finishes all reads of the trunk rows in b_R.
    // Only the last accepted row survives this projection, in b_mtp_h_next.
    encode_gemm_batch(e, enc, e->refs[13], e->b_mtp_eh_cat, 0, e->b_R, 0, 4096u, 2048u, B * 4u);
    enc_barrier(enc);

    // 3. blk.40 HC Attn Mix (batched B)
    encode_hc_mix_batch(e, enc, L40[0], L40[1], L40[2], 1u, B);

    // 4. blk.40 K, V + Indexer K (batched B)
    encode_gemm_batch(e, enc, L40[15], e->b_cur, 0, e->b_K_raw, 0, 2048u, 512u, B);
    encode_gemm_batch(e, enc, L40[16], e->b_cur, 0, e->b_V_raw, 0, 2048u, 512u, B);
    if (e->has_indexer && e->max_ctx > 2051u) {
        encode_qsa_indexer_update(e, enc, L40, 10u, pos0, B, 0u);
    } else {
        enc_barrier(enc);
    }

    // 5. Store K_rot & V into b_mtp_K_cache / b_mtp_V_cache for all B positions [pos0 .. pos0+B-1]
    encode_qsa_qknorm_rope_kvstore(
        e, enc, L40, e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
        0ULL, 0ULL, pos0, B, 1u
    );
}

// KV catch-up reads the previous pending row and the trunk rows in b_R.
// Keep the next pending row separate until the command buffer succeeds.
static inline void stage_mtp_row(MalmQwen4Engine *e, uint32_t row) {
    const size_t bytes = 8192u * sizeof(float);
    memcpy(e->b_mtp_h_next.contents, (const uint8_t *)e->b_R.contents + row * bytes, bytes);
}

static inline void commit_mtp_row(MalmQwen4Engine *e) {
    id<MTLBuffer> old = e->b_mtp_h_pending;
    e->b_mtp_h_pending = e->b_mtp_h_next;
    e->b_mtp_h_next = old;
}

// ============================================================================
// Public Entry Point 2: Batched Prompt Prefill + blk.40 MTP Catch-Up
// ============================================================================

uint32_t malm_qwen4_prefill_batch(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t pos0,
    uint32_t compute_last_logits
) {
    if (!eng_handle || !tokens || n_tokens == 0) return 0u;
    malm_ensure_interactive_qos();
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        flush_pending_gdn_tape(e);
        if (e->has_dflash2) dflash2_flush_pending(e);
        if ((uint64_t)pos0 + n_tokens > (uint64_t)e->max_ctx) {
            fprintf(stderr, "malm_qwen4: prefill range [%u..%llu) exceeds max_ctx=%u\n",
                    pos0, (unsigned long long)((uint64_t)pos0 + n_tokens), e->max_ctx);
            e->live_len = 0u;
            sync_draft_history_reset(e);
            return 0xFFFFFFFFu;
        }
        uint32_t mtp_env_disable = (e->env_mtp_k_override == 0) ? 1u : 0u;
        // Keep blk.40 KV warm during prefill when hybrid DFlash2<->MTP is enabled (seamless pos > 2048 takeover!),
        // but NEVER mark mtp_ready=1 on a suffix prefill (pos0 > 0) if blk.40 KV [0..pos0) was not populated!
        uint32_t need_mtp = malm_hybrid_spec_need_mtp_state(&e->hybrid_spec);
        uint32_t do_mtp = (need_mtp && !e->has_dspine2 && !mtp_env_disable && (pos0 == 0u || e->mtp_ready)) ? 1u : 0u;
        uint32_t total_end = pos0 + (uint32_t)n_tokens;

        uint32_t max_chunk = (e->env_prefill_chunk > 0u) ? e->env_prefill_chunk : MALM_MAX_BATCH;
        uint32_t ane_cap = malm_ane_active_max_batch(&e->ane);
        if (ane_cap > 0u && max_chunk > ane_cap) max_chunk = ane_cap;

        uint64_t done = 0;
        uint64_t pending_engram_wait = 0ULL;
        while (done < n_tokens) {
            uint32_t chunk = (uint32_t)((n_tokens - done > max_chunk) ? max_chunk : (n_tokens - done));
            uint32_t is_last_chunk = (done + chunk == n_tokens) ? 1u : 0u;
            uint32_t logits_mode = (is_last_chunk && compute_last_logits) ? 1u
                                 : ((is_last_chunk && e->dsp_taps_enabled) ? 3u : 0u);
            uint32_t p0 = pos0 + (uint32_t)done;

            uint64_t rem_after = n_tokens - (done + chunk);
            uint32_t next_chunk = (uint32_t)((rem_after > max_chunk) ? max_chunk : rem_after);
            const uint32_t *next_toks = (next_chunk > 0u) ? (tokens + done + chunk) : NULL;
            uint64_t next_engram_wait = 0ULL;

            e->last_cb_error = 0u;
            run_trunk_batch_internal_ex(
                e, tokens + done, chunk, p0, logits_mode, 0u,
                (pending_engram_wait != 0ULL) ? chunk : 0u,
                pending_engram_wait,
                next_toks, next_chunk, &next_engram_wait
            );
            if (e->last_cb_error) {
                malm_engram_wait(e->engram);
                e->live_len = 0u;
                sync_draft_history_reset(e);
                return 0xFFFFFFFFu;
            }
            if (e->dsp_taps_enabled) {
                dspine2_commit_taps_after_cb(e, 0u, 0u, chunk, p0 + chunk);
            }
            if (e->has_dflash2 && (p0 + chunk + MALM_DF2_RING_SIZE > total_end)) {
                uint32_t win_lo = (total_end > MALM_DF2_RING_SIZE) ? (total_end - MALM_DF2_RING_SIZE) : 0u;
                uint32_t skip = (p0 < win_lo) ? (win_lo - p0) : 0u;
                dflash2_commit_ctx_sync(e, skip, chunk - skip, p0 + skip);
            }

            if (do_mtp) {
                stage_mtp_row(e, chunk - 1u);

                id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (chunk > 1u && e->p_mtp_embed_hnorm_b != nil) {
                    encode_mtp_kv_catchup_batch_in_cb(e, enc, chunk, p0, e->b_mtp_h_pending, 0ULL, e->b_R, 0ULL);
                } else {
                    for (uint32_t k = 0; k < chunk; ++k) {
                        id<MTLBuffer> h_buf = (k == 0u) ? e->b_mtp_h_pending : e->b_R;
                        uint64_t      h_off = (k == 0u) ? 0ULL : ((uint64_t)(k - 1u) * 8192ULL * sizeof(float));
                        encode_mtp_step_in_cb(e, &cb, &enc, tokens[done + k], h_buf, h_off, e->b_mtp_R, 0ULL, p0 + k, 0u);
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                    fprintf(stderr, "malm_qwen4: prefill MTP catch-up CB error: %s\n", cb.error.localizedDescription.UTF8String);
                    e->mtp_ready = 0u;
                    do_mtp = 0u;
                } else {
                    commit_mtp_row(e);
                    e->mtp_ready = 1u;
                }
            }
            if (next_engram_wait != 0ULL) {
                id<MTLBuffer> tmp = e->b_emb_ple;
                e->b_emb_ple = e->b_emb_ple_alt;
                e->b_emb_ple_alt = tmp;
                pending_engram_wait = next_engram_wait;
            } else {
                pending_engram_wait = 0ULL;
            }
            done += chunk;
        }
        malm_engram_wait(e->engram);

        if (e->live_tokens && pos0 == e->live_len && pos0 + n_tokens <= (uint64_t)e->max_ctx) {
            memcpy(e->live_tokens + pos0, tokens, (size_t)n_tokens * sizeof(uint32_t));
            e->live_len = pos0 + (uint32_t)n_tokens;
            sync_draft_history_append(e, pos0, (uint32_t)n_tokens);
        } else {
            e->live_len = 0u;
            sync_draft_history_reset(e);
        }

        if (compute_last_logits) {
            if (e->temperature <= 0.0f) return *(const uint32_t *)e->b_out_tok.contents;
            return sample_from_logits(e, (const float *)e->b_logits.contents, 248320u);
        }
        return 0u;
    }
}

static int32_t find_lru_victim_slot(MalmQwen4Engine *e, uint32_t protect_anchors, int32_t protected_slot) {
    int32_t best = -1;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
        if ((int32_t)i == protected_slot) continue;
        MalmPrefixSlot *s = &e->prefix_slots[i];
        if (s->len == 0u) return (int32_t)i;
        if (protect_anchors && s->is_sys_anchor) continue;
        if (s->last_used < oldest) {
            oldest = s->last_used;
            best = (int32_t)i;
        }
    }
    return best;
}

static void evict_slot(MalmQwen4Engine *e, uint32_t idx) {
    MalmPrefixSlot *s = &e->prefix_slots[idx];
    if (e->prefix_cache_bytes >= s->bytes_used) e->prefix_cache_bytes -= s->bytes_used;
    else e->prefix_cache_bytes = 0;
    if (e->disk_cache && s->len >= 64u && s->tokens) {
        // Zero-copy ownership transfer to NVMe async writer (also frees & zeroes *s on skip/error)
        (void)malm_disk_cache_save_async_take(e->disk_cache, s);
        return;
    }
    free_prefix_slot(s);
}

static inline uint32_t prefix_round_cap(uint32_t len) {
    return (len + 255u) & ~255u;
}

static size_t prefix_slot_bytes_for_cap(MalmQwen4Engine *e, uint32_t cap) {
    size_t tok_bytes = (size_t)cap * sizeof(uint32_t);
    size_t S_bytes   = e->b_gdn_S.length;
    size_t cs_bytes  = e->b_gdn_cstate.length;
    size_t ple_bytes = e->b_ple_hist.length;
    size_t mtp_bytes = e->b_mtp_h_pending.length;
    size_t kv_1l     = (size_t)cap * 2ULL * 256ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t));
    size_t sc_1l     = e->kv_q8 ? ((size_t)cap * 2ULL * 8ULL * sizeof(uint16_t)) : 0ULL;
    uint32_t has_idx = (e->has_indexer && e->max_ctx > 2051u) ? 1u : 0u;
    size_t idx_raw   = has_idx ? (11ULL * 3ULL * 128ULL * sizeof(float)) : 0ULL;
    size_t idx_pl_1l = has_idx ? ((size_t)(cap >> 2) * 128ULL * sizeof(uint16_t)) : 0ULL;
    size_t dsp_bytes = e->dsp_taps_enabled ? dspine2_prefix_tap_bytes() : 0ULL;
    size_t df_bytes  = e->has_dflash2 ? (2ULL * dflash2_ring_bytes()) : 0ULL;
    return tok_bytes + S_bytes + cs_bytes + ple_bytes + mtp_bytes +
           22ULL * (kv_1l + sc_1l) + idx_raw + 11ULL * idx_pl_1l + dsp_bytes + df_bytes;
}

static int prefix_realloc_buf(void **ptr, size_t new_bytes) {
    void *q = realloc(*ptr, new_bytes);
    if (!q) return 0;
    *ptr = q;
    return 1;
}

static int prefix_grow_slot_cap(MalmQwen4Engine *e, MalmPrefixSlot *dst, uint32_t new_cap) {
    size_t tok_bytes = (size_t)new_cap * sizeof(uint32_t);
    size_t kv_1l     = (size_t)new_cap * 2ULL * 256ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t));
    size_t sc_1l     = e->kv_q8 ? ((size_t)new_cap * 2ULL * 8ULL * sizeof(uint16_t)) : 0ULL;
    uint32_t has_idx = (e->has_indexer && e->max_ctx > 2051u) ? 1u : 0u;
    size_t idx_pl_1l = has_idx ? ((size_t)(new_cap >> 2) * 128ULL * sizeof(uint16_t)) : 0ULL;

    if (!prefix_realloc_buf((void **)&dst->tokens, tok_bytes)) return 0;
    for (uint32_t l = 0; l < 10u; ++l) {
        if (!prefix_realloc_buf(&dst->K_cache[l], kv_1l)) return 0;
        if (!prefix_realloc_buf(&dst->V_cache[l], kv_1l)) return 0;
        if (sc_1l) {
            if (!prefix_realloc_buf(&dst->K_scales[l], sc_1l)) return 0;
            if (!prefix_realloc_buf(&dst->V_scales[l], sc_1l)) return 0;
        }
    }
    if (!prefix_realloc_buf(&dst->mtp_K_cache, kv_1l)) return 0;
    if (!prefix_realloc_buf(&dst->mtp_V_cache, kv_1l)) return 0;
    if (sc_1l) {
        if (!prefix_realloc_buf(&dst->mtp_K_scales, sc_1l)) return 0;
        if (!prefix_realloc_buf(&dst->mtp_V_scales, sc_1l)) return 0;
    }
    if (has_idx) {
        for (uint32_t l = 0; l < 11u; ++l) {
            if (!prefix_realloc_buf(&dst->idx_k_pool[l], idx_pl_1l)) return 0;
        }
    }
    return 1;
}

static int prefix_evict_until_fits(
    MalmQwen4Engine *e,
    size_t extra_bytes,
    size_t max_bytes,
    uint32_t is_sys_anchor,
    int32_t target,
    int32_t protected_slot
) {
    while (e->prefix_cache_bytes + extra_bytes > max_bytes) {
        int32_t vic = -1;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
            MalmPrefixSlot *s = &e->prefix_slots[i];
            if (s->len == 0u || (int32_t)i == target || (int32_t)i == protected_slot) continue;
            if (!is_sys_anchor && s->is_sys_anchor) continue;
            if (s->last_used < oldest) { oldest = s->last_used; vic = (int32_t)i; }
        }
        if (vic < 0) {
            for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
                MalmPrefixSlot *s = &e->prefix_slots[i];
                if (s->len == 0u || (int32_t)i == target || (int32_t)i == protected_slot) continue;
                if (s->last_used < oldest) { oldest = s->last_used; vic = (int32_t)i; }
            }
        }
        if (vic < 0) return 0;
        evict_slot(e, (uint32_t)vic);
    }
    return 1;
}

static void save_live_to_prefix_cache(MalmQwen4Engine *e, uint32_t is_sys_anchor, int32_t protected_slot) {
    if (!e->live_tokens || e->live_len < 64u || e->live_len > e->max_ctx || e->last_cb_error) return;
    flush_pending_gdn_tape(e);
    if (e->last_cb_error) return;
    uint32_t len = e->live_len;

    // 1. Exact dedup: if an existing slot already holds this exact token sequence, just bump LRU!
    for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
        MalmPrefixSlot *s = &e->prefix_slots[i];
        if (s->len == len && s->img_sig == e->live_img_sig && s->rope_pos_delta == e->rope_pos_delta &&
            s->tokens && memcmp(s->tokens, e->live_tokens, (size_t)len * sizeof(uint32_t)) == 0) {
            s->last_used = ++e->prefix_lru_tick;
            if (is_sys_anchor && !s->is_sys_anchor) {
                s->is_sys_anchor = 1u;
                if (e->disk_cache) (void)malm_disk_cache_save_async(e->disk_cache, s);
            }
            return;
        }
    }

    size_t S_bytes    = e->b_gdn_S.length;
    size_t cs_bytes   = e->b_gdn_cstate.length;
    size_t ple_bytes  = e->b_ple_hist.length;
    size_t mtp_bytes  = e->b_mtp_h_pending.length;
    uint32_t has_idx  = (e->has_indexer && e->max_ctx > 2051u) ? 1u : 0u;
    uint32_t raw_rem  = has_idx ? (len & 3u) : 0u;
    size_t kv_tok_sz  = 2ULL * 256ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t)); // 512 B (Q8) or 1024 B (FP16)
    size_t sc_tok_sz  = e->kv_q8 ? (2ULL * 8ULL * sizeof(uint16_t)) : 0ULL;             // 32 B (Q8) or 0 B (FP16)
    size_t kv_stride  = (size_t)e->max_ctx * kv_tok_sz;
    size_t sc_stride  = (size_t)e->max_ctx * sc_tok_sz;
    size_t pl_stride  = (size_t)(e->max_ctx >> 2) * 128ULL * sizeof(uint16_t);
    size_t raw_stride = (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float);
    size_t raw_slot_s = 3ULL * 128ULL * sizeof(float);

    size_t max_bytes = MALM_PREFIX_MAX_BYTES;
    const char *env_mb = getenv("MALM_CACHE_MAX_MB");
    if (env_mb && atol(env_mb) >= 256) max_bytes = (size_t)atol(env_mb) * 1024ULL * 1024ULL;
    size_t prot_bytes = (protected_slot >= 0 && protected_slot < (int32_t)MALM_PREFIX_SLOTS)
        ? e->prefix_slots[protected_slot].bytes_used : 0ULL;

    // 2. Choose target slot: if saving a non-anchor turn, update the longest non-anchor prefix of this same
    //    conversation IN-PLACE via incremental delta-copy (never touching `protected_slot`, and never
    //    overwriting a pre-</think> turn checkpoint with a post-</think> live tail!).
    int32_t target = -1;
    if (!is_sys_anchor) {
        uint32_t best_len = 0u;
        for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
            if ((int32_t)i == protected_slot) continue;
            MalmPrefixSlot *s = &e->prefix_slots[i];
            if (s->len > 0u && !s->is_sys_anchor && s->len < len && s->len > best_len &&
                s->img_sig == e->live_img_sig && s->rope_pos_delta == e->rope_pos_delta &&
                s->tokens && memcmp(s->tokens, e->live_tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
                uint32_t has_think_end = 0u;
                for (uint32_t k = s->len; k < len; ++k) {
                    if (e->live_tokens[k] == 248069u) { has_think_end = 1u; break; }
                }
                if (has_think_end) continue;
                best_len = s->len;
                target = (int32_t)i;
            }
        }
    }

    // 3A. In-place incremental delta-copy path: reuse buffers & copy ONLY [old_len .. len-1]!
    if (target >= 0) {
        MalmPrefixSlot *dst = &e->prefix_slots[target];
        uint32_t old_len = dst->len;
        uint32_t new_cap = (len <= dst->cap) ? dst->cap : prefix_round_cap(len);
        size_t new_bytes = prefix_slot_bytes_for_cap(e, new_cap);
        if (new_bytes + prot_bytes > max_bytes) return;

        size_t grow_bytes = (new_bytes > dst->bytes_used) ? (new_bytes - dst->bytes_used) : 0ULL;
        if (grow_bytes > 0ULL &&
            !prefix_evict_until_fits(e, grow_bytes, max_bytes, is_sys_anchor, target, protected_slot)) {
            return;
        }

        if (new_cap > dst->cap) {
            if (!prefix_grow_slot_cap(e, dst, new_cap)) {
                evict_slot(e, (uint32_t)target);
                return;
            }
            if (e->prefix_cache_bytes >= dst->bytes_used) e->prefix_cache_bytes -= dst->bytes_used;
            else e->prefix_cache_bytes = 0ULL;
            dst->bytes_used = new_bytes;
            dst->cap = new_cap;
            e->prefix_cache_bytes += new_bytes;
        }

        uint32_t delta_len = len - old_len;
        memcpy(dst->tokens + old_len, e->live_tokens + old_len, (size_t)delta_len * sizeof(uint32_t));
        memcpy(dst->gdn_S, e->b_gdn_S.contents, S_bytes);
        memcpy(dst->gdn_cstate, e->b_gdn_cstate.contents, cs_bytes);
        memcpy(dst->ple_hist, e->b_ple_hist.contents, ple_bytes);
        memcpy(dst->mtp_h_pending, e->b_mtp_h_pending.contents, mtp_bytes);
        if (e->engram) malm_engram_save_state(e->engram, dst->engram);

        size_t kv_off   = (size_t)old_len * kv_tok_sz;
        size_t kv_delta = (size_t)delta_len * kv_tok_sz;
        const uint8_t *srcK = (const uint8_t *)e->b_K_cache.contents;
        const uint8_t *srcV = (const uint8_t *)e->b_V_cache.contents;
        for (uint32_t l = 0; l < 10u; ++l) {
            memcpy((uint8_t *)dst->K_cache[l] + kv_off, srcK + (size_t)l * kv_stride + kv_off, kv_delta);
            memcpy((uint8_t *)dst->V_cache[l] + kv_off, srcV + (size_t)l * kv_stride + kv_off, kv_delta);
        }
        size_t copied_kv = 20ULL * kv_delta;
        if (!e->has_mtp || dst->mtp_ready == e->mtp_ready) {
            memcpy((uint8_t *)dst->mtp_K_cache + kv_off, (const uint8_t *)e->b_mtp_K_cache.contents + kv_off, kv_delta);
            memcpy((uint8_t *)dst->mtp_V_cache + kv_off, (const uint8_t *)e->b_mtp_V_cache.contents + kv_off, kv_delta);
            copied_kv += 2ULL * kv_delta;
        } else {
            size_t kv_full = (size_t)len * kv_tok_sz;
            memcpy(dst->mtp_K_cache, e->b_mtp_K_cache.contents, kv_full);
            memcpy(dst->mtp_V_cache, e->b_mtp_V_cache.contents, kv_full);
            copied_kv += 2ULL * kv_full;
        }
        if (sc_tok_sz) {
            size_t sc_off   = (size_t)old_len * sc_tok_sz;
            size_t sc_delta = (size_t)delta_len * sc_tok_sz;
            const uint8_t *srcKs = (const uint8_t *)e->b_K_scales.contents;
            const uint8_t *srcVs = (const uint8_t *)e->b_V_scales.contents;
            for (uint32_t l = 0; l < 10u; ++l) {
                memcpy((uint8_t *)dst->K_scales[l] + sc_off, srcKs + (size_t)l * sc_stride + sc_off, sc_delta);
                memcpy((uint8_t *)dst->V_scales[l] + sc_off, srcVs + (size_t)l * sc_stride + sc_off, sc_delta);
            }
            copied_kv += 20ULL * sc_delta;
            if (!e->has_mtp || dst->mtp_ready == e->mtp_ready) {
                memcpy((uint8_t *)dst->mtp_K_scales + sc_off, (const uint8_t *)e->b_mtp_K_scales.contents + sc_off, sc_delta);
                memcpy((uint8_t *)dst->mtp_V_scales + sc_off, (const uint8_t *)e->b_mtp_V_scales.contents + sc_off, sc_delta);
                copied_kv += 2ULL * sc_delta;
            } else {
                size_t sc_full = (size_t)len * sc_tok_sz;
                memcpy(dst->mtp_K_scales, e->b_mtp_K_scales.contents, sc_full);
                memcpy(dst->mtp_V_scales, e->b_mtp_V_scales.contents, sc_full);
                copied_kv += 2ULL * sc_full;
            }
        }

        if (has_idx && raw_rem > 0u) {
            size_t idx_raw_1l = (size_t)raw_rem * 128ULL * sizeof(float);
            size_t tail_off   = (size_t)((len - raw_rem) & (MALM_IDX_RAW_RING - 1u)) * 128ULL * sizeof(float);
            const uint8_t *srcR = (const uint8_t *)e->b_idx_k_raw_cache.contents;
            for (uint32_t l = 0; l < 11u; ++l) {
                memcpy((uint8_t *)dst->idx_k_raw + (size_t)l * raw_slot_s,
                       srcR + (size_t)l * raw_stride + tail_off,
                       idx_raw_1l);
            }
            copied_kv += 11ULL * idx_raw_1l;
        }
        if (has_idx) {
            uint32_t old_pool = old_len >> 2;
            uint32_t new_pool = len >> 2;
            if (new_pool > old_pool) {
                size_t pl_off   = (size_t)old_pool * 128ULL * sizeof(uint16_t);
                size_t pl_delta = (size_t)(new_pool - old_pool) * 128ULL * sizeof(uint16_t);
                const uint8_t *srcP = (const uint8_t *)e->b_idx_k_pool_cache.contents;
                for (uint32_t l = 0; l < 11u; ++l) {
                    memcpy((uint8_t *)dst->idx_k_pool[l] + pl_off,
                           srcP + (size_t)l * pl_stride + pl_off,
                           pl_delta);
                }
                copied_kv += 11ULL * pl_delta;
            }
        }

        dst->len       = len;
        dst->mtp_ready = e->mtp_ready;
        if (e->dsp_taps_enabled) dspine2_prefix_slot_save(e, dst);
        if (e->has_dflash2) dflash2_prefix_slot_save(e, dst);
        dst->last_used = ++e->prefix_lru_tick;
        e->prefix_delta_saves++;
        e->prefix_kv_bytes_copied += copied_kv;
        if (e->disk_cache && (dst->is_sys_anchor || dst->len >= 2048u)) {
            (void)malm_disk_cache_save_async(e->disk_cache, dst);
        }
        return;
    }

    // 3B. New slot / anchor / unrelated conversation: allocate with 256-token rounded capacity.
    uint32_t new_cap = prefix_round_cap(len);
    size_t need_bytes = prefix_slot_bytes_for_cap(e, new_cap);
    if (need_bytes + prot_bytes > max_bytes) return;

    target = find_lru_victim_slot(e, 1u, protected_slot);
    if (target < 0) target = find_lru_victim_slot(e, 0u, protected_slot);
    if (target < 0) return;

    evict_slot(e, (uint32_t)target);
    if (!prefix_evict_until_fits(e, need_bytes, max_bytes, is_sys_anchor, target, protected_slot)) {
        return;
    }

    MalmPrefixSlot *dst = &e->prefix_slots[target];
    size_t tok_cap_bytes = (size_t)new_cap * sizeof(uint32_t);
    size_t kv_cap_1l     = (size_t)new_cap * kv_tok_sz;
    size_t sc_cap_1l     = (size_t)new_cap * sc_tok_sz;
    size_t idx_pl_cap_1l = has_idx ? ((size_t)(new_cap >> 2) * 128ULL * sizeof(uint16_t)) : 0ULL;

    int ok = 1;
    dst->tokens        = (uint32_t *)malloc(tok_cap_bytes);
    dst->gdn_S         = malloc(S_bytes);
    dst->gdn_cstate    = malloc(cs_bytes);
    dst->ple_hist      = malloc(ple_bytes);
    dst->mtp_h_pending = malloc(mtp_bytes);
    dst->mtp_K_cache   = malloc(kv_cap_1l);
    dst->mtp_V_cache   = malloc(kv_cap_1l);
    if (sc_cap_1l) {
        dst->mtp_K_scales = malloc(sc_cap_1l);
        dst->mtp_V_scales = malloc(sc_cap_1l);
    }
    if (!dst->tokens || !dst->gdn_S || !dst->gdn_cstate || !dst->ple_hist || !dst->mtp_h_pending ||
        !dst->mtp_K_cache || !dst->mtp_V_cache || (sc_cap_1l && (!dst->mtp_K_scales || !dst->mtp_V_scales))) {
        ok = 0;
    }
    for (uint32_t l = 0; ok && l < 10u; ++l) {
        dst->K_cache[l] = malloc(kv_cap_1l);
        dst->V_cache[l] = malloc(kv_cap_1l);
        if (!dst->K_cache[l] || !dst->V_cache[l]) ok = 0;
        if (ok && sc_cap_1l) {
            dst->K_scales[l] = malloc(sc_cap_1l);
            dst->V_scales[l] = malloc(sc_cap_1l);
            if (!dst->K_scales[l] || !dst->V_scales[l]) ok = 0;
        }
    }
    if (ok && has_idx) {
        dst->idx_k_raw = calloc(1u, 11ULL * raw_slot_s);
        if (!dst->idx_k_raw) ok = 0;
        for (uint32_t l = 0; ok && l < 11u; ++l) {
            dst->idx_k_pool[l] = malloc(idx_pl_cap_1l);
            if (!dst->idx_k_pool[l]) ok = 0;
        }
    }
    if (!ok) {
        free_prefix_slot(dst);
        return;
    }

    size_t kv_1l = (size_t)len * kv_tok_sz;
    memcpy(dst->tokens, e->live_tokens, (size_t)len * sizeof(uint32_t));
    memcpy(dst->gdn_S, e->b_gdn_S.contents, S_bytes);
    memcpy(dst->gdn_cstate, e->b_gdn_cstate.contents, cs_bytes);
    memcpy(dst->ple_hist, e->b_ple_hist.contents, ple_bytes);
    memcpy(dst->mtp_h_pending, e->b_mtp_h_pending.contents, mtp_bytes);
    if (e->engram) malm_engram_save_state(e->engram, dst->engram);

    const uint8_t *srcK = (const uint8_t *)e->b_K_cache.contents;
    const uint8_t *srcV = (const uint8_t *)e->b_V_cache.contents;
    for (uint32_t l = 0; l < 10u; ++l) {
        memcpy(dst->K_cache[l], srcK + (size_t)l * kv_stride, kv_1l);
        memcpy(dst->V_cache[l], srcV + (size_t)l * kv_stride, kv_1l);
    }
    memcpy(dst->mtp_K_cache, e->b_mtp_K_cache.contents, kv_1l);
    memcpy(dst->mtp_V_cache, e->b_mtp_V_cache.contents, kv_1l);
    size_t copied_kv = 22ULL * kv_1l;

    if (sc_tok_sz) {
        size_t sc_1l = (size_t)len * sc_tok_sz;
        const uint8_t *srcKs = (const uint8_t *)e->b_K_scales.contents;
        const uint8_t *srcVs = (const uint8_t *)e->b_V_scales.contents;
        for (uint32_t l = 0; l < 10u; ++l) {
            memcpy(dst->K_scales[l], srcKs + (size_t)l * sc_stride, sc_1l);
            memcpy(dst->V_scales[l], srcVs + (size_t)l * sc_stride, sc_1l);
        }
        memcpy(dst->mtp_K_scales, e->b_mtp_K_scales.contents, sc_1l);
        memcpy(dst->mtp_V_scales, e->b_mtp_V_scales.contents, sc_1l);
        copied_kv += 22ULL * sc_1l;
    }

    if (has_idx && raw_rem > 0u) {
        size_t idx_raw_1l = (size_t)raw_rem * 128ULL * sizeof(float);
        size_t tail_off   = (size_t)((len - raw_rem) & (MALM_IDX_RAW_RING - 1u)) * 128ULL * sizeof(float);
        const uint8_t *srcR = (const uint8_t *)e->b_idx_k_raw_cache.contents;
        for (uint32_t l = 0; l < 11u; ++l) {
            memcpy((uint8_t *)dst->idx_k_raw + (size_t)l * raw_slot_s,
                   srcR + (size_t)l * raw_stride + tail_off,
                   idx_raw_1l);
        }
        copied_kv += 11ULL * idx_raw_1l;
    }
    if (has_idx && (len >> 2) > 0u) {
        size_t idx_pl_1l = (size_t)(len >> 2) * 128ULL * sizeof(uint16_t);
        const uint8_t *srcP = (const uint8_t *)e->b_idx_k_pool_cache.contents;
        for (uint32_t l = 0; l < 11u; ++l) {
            memcpy(dst->idx_k_pool[l], srcP + (size_t)l * pl_stride, idx_pl_1l);
        }
        copied_kv += 11ULL * idx_pl_1l;
    }

    dst->len            = len;
    dst->cap            = new_cap;
    dst->mtp_ready      = e->mtp_ready;
    dst->rope_pos_delta = e->rope_pos_delta;
    dst->img_sig        = e->live_img_sig;
    if (e->dsp_taps_enabled) dspine2_prefix_slot_save(e, dst);
    if (e->has_dflash2) dflash2_prefix_slot_save(e, dst);
    dst->is_sys_anchor = is_sys_anchor;
    dst->last_used     = ++e->prefix_lru_tick;
    dst->bytes_used    = need_bytes;
    e->prefix_cache_bytes += need_bytes;
    e->prefix_kv_bytes_copied += copied_kv;
    if (e->disk_cache && (dst->is_sys_anchor || dst->len >= 2048u)) {
        int drc = malm_disk_cache_save_async(e->disk_cache, dst);
        if (getenv("MALM_PREFIX_DEBUG")) {
            fprintf(stderr, "[PREFIX] disk_save_async len=%u anchor=%u df=%u rc=%d\n",
                    dst->len, dst->is_sys_anchor, dst->df_valid, drc);
        }
    }
}

static void restore_prefix_slot(MalmQwen4Engine *e, uint32_t slot_idx) {
    MalmPrefixSlot *src = &e->prefix_slots[slot_idx];
    uint32_t len = src->len;
    size_t kv_1l = (size_t)len * 2ULL * 256ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t));
    size_t kv_stride = (size_t)e->max_ctx * 2ULL * 256ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t));

    e->gdn_tape_pending = 0u;
    memcpy(e->b_gdn_S.contents, src->gdn_S, e->b_gdn_S.length);
    memcpy(e->b_gdn_cstate.contents, src->gdn_cstate, e->b_gdn_cstate.length);
    memcpy(e->b_ple_hist.contents, src->ple_hist, e->b_ple_hist.length);
    memcpy(e->b_mtp_h_pending.contents, src->mtp_h_pending, e->b_mtp_h_pending.length);
    if (e->engram) malm_engram_restore_state(e->engram, src->engram);

    uint8_t *dstK = (uint8_t *)e->b_K_cache.contents;
    uint8_t *dstV = (uint8_t *)e->b_V_cache.contents;
    for (uint32_t l = 0; l < 10u; ++l) {
        memcpy(dstK + (size_t)l * kv_stride, src->K_cache[l], kv_1l);
        memcpy(dstV + (size_t)l * kv_stride, src->V_cache[l], kv_1l);
    }
    memcpy(e->b_mtp_K_cache.contents, src->mtp_K_cache, kv_1l);
    memcpy(e->b_mtp_V_cache.contents, src->mtp_V_cache, kv_1l);
    if (e->kv_q8 && src->K_scales[0] && src->V_scales[0] && src->mtp_K_scales && src->mtp_V_scales) {
        size_t sc_1l = (size_t)len * 2ULL * 8ULL * sizeof(uint16_t);
        size_t sc_stride = (size_t)e->max_ctx * 2ULL * 8ULL * sizeof(uint16_t);
        uint8_t *dstKs = (uint8_t *)e->b_K_scales.contents;
        uint8_t *dstVs = (uint8_t *)e->b_V_scales.contents;
        for (uint32_t l = 0; l < 10u; ++l) {
            memcpy(dstKs + (size_t)l * sc_stride, src->K_scales[l], sc_1l);
            memcpy(dstVs + (size_t)l * sc_stride, src->V_scales[l], sc_1l);
        }
        memcpy(e->b_mtp_K_scales.contents, src->mtp_K_scales, sc_1l);
        memcpy(e->b_mtp_V_scales.contents, src->mtp_V_scales, sc_1l);
    }

    uint32_t raw_rem = len & 3u;
    if (src->idx_k_raw && raw_rem > 0u) {
        size_t idx_raw_1l = (size_t)raw_rem * 128ULL * sizeof(float);
        size_t raw_slot_s = 3ULL * 128ULL * sizeof(float);
        size_t raw_stride = (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float);
        size_t tail_off   = (size_t)((len - raw_rem) & (MALM_IDX_RAW_RING - 1u)) * 128ULL * sizeof(float);
        uint8_t *dstR = (uint8_t *)e->b_idx_k_raw_cache.contents;
        for (uint32_t l = 0; l < 11u; ++l) {
            memcpy(dstR + (size_t)l * raw_stride + tail_off,
                   (const uint8_t *)src->idx_k_raw + (size_t)l * raw_slot_s,
                   idx_raw_1l);
        }
    }
    uint32_t n_pool = len >> 2;
    if (src->idx_k_pool[0] && n_pool > 0u) {
        size_t idx_pl_1l = (size_t)n_pool * 128ULL * sizeof(uint16_t);
        size_t pl_stride = (size_t)(e->max_ctx >> 2) * 128ULL * sizeof(uint16_t);
        uint8_t *dstP = (uint8_t *)e->b_idx_k_pool_cache.contents;
        for (uint32_t l = 0; l < 11u; ++l) {
            memcpy(dstP + (size_t)l * pl_stride, src->idx_k_pool[l], idx_pl_1l);
        }
    }

    e->mtp_ready      = src->mtp_ready;
    e->rope_pos_delta = src->rope_pos_delta;
    e->live_img_sig   = src->img_sig;
    if (e->dsp_taps_enabled) dspine2_prefix_slot_restore(e, src);
    if (e->has_dflash2) dflash2_prefix_slot_restore(e, src);
    malm_hybrid_spec_reset(&e->hybrid_spec);
    e->last_cb_error = 0u;
    memcpy(e->live_tokens, src->tokens, (size_t)len * sizeof(uint32_t));
    e->live_len = len;
    sync_draft_history_rebuild(e);
    src->last_used = ++e->prefix_lru_tick;
}

uint32_t malm_qwen4_prefill_cached_ex(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t sys_prefix_len,
    uint32_t compute_last_logits
) {
    if (!eng_handle || !tokens || n_tokens == 0) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        uint32_t start_pos = 0u;
        const char *env_nocache = getenv("MALM_NO_PREFIX_CACHE");
        uint32_t allow_cache = !(env_nocache && atoi(env_nocache) != 0);

        // 1. Check live GPU state first (0 ms copy!)
        uint32_t live_draft_ok = e->has_dflash2 ? 1u : (e->has_dspine2 ? e->dsp_taps_ready : (!e->has_mtp || e->mtp_ready));
        uint32_t disk_hit = 0u;
        if (allow_cache &&
            e->live_len > 0u &&
            e->live_img_sig == 0u &&
            (uint64_t)e->live_len < n_tokens &&
            e->live_len < e->max_ctx &&
            live_draft_ok &&
            e->live_tokens &&
            memcmp(e->live_tokens, tokens, (size_t)e->live_len * sizeof(uint32_t)) == 0) {
            start_pos = e->live_len;
            e->prefix_hits++;
            e->prefix_tokens_saved += (uint64_t)start_pos;
        } else {
            // 2. Search all LRU CPU slots FIRST so we protect `best_slot` from overwrite/eviction!
            int32_t best_slot = -1;
            uint32_t best_len = 0u;
            if (allow_cache) {
                for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
                    MalmPrefixSlot *s = &e->prefix_slots[i];
                    uint32_t slot_draft_ok = e->has_dflash2 ? 1u : (e->has_dspine2 ? s->dsp_taps_valid : (!e->has_mtp || s->mtp_ready));
                    if (s->len > best_len && s->img_sig == 0u && (uint64_t)s->len < n_tokens && s->len < e->max_ctx &&
                        slot_draft_ok && s->tokens &&
                        memcmp(s->tokens, tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
                        best_len = s->len;
                        best_slot = (int32_t)i;
                    }
                }
            }
            // 3. Save outgoing live session BEFORE switching/resetting — unless the incoming request is
            //    continuing from a non-anchor checkpoint of this SAME conversation whose live tail contains
            //    a </think> block (so we neither lose interleaved sessions sharing a sys_anchor nor save a dead <think> tail!).
            if (allow_cache && e->live_len >= 64u && live_draft_ok) {
                uint32_t is_same_conv_think_strip = 0u;
                if (best_slot >= 0 && !e->prefix_slots[best_slot].is_sys_anchor &&
                    e->live_tokens && e->live_len > best_len &&
                    memcmp(e->live_tokens, e->prefix_slots[best_slot].tokens, (size_t)best_len * sizeof(uint32_t)) == 0) {
                    for (uint32_t k = best_len; k < e->live_len; ++k) {
                        if (e->live_tokens[k] == 248069u) { is_same_conv_think_strip = 1u; break; }
                    }
                }
                if (!is_same_conv_think_strip) {
                    save_live_to_prefix_cache(e, 0u, best_slot);
                }
            }
            // 3B. Check NVMe persistent prefix cache if it has a longer match than RAM!
            if (allow_cache && e->disk_cache && n_tokens > 64u) {
                uint32_t max_match = (uint32_t)(n_tokens - 1u);
                if (max_match >= e->max_ctx) max_match = e->max_ctx - 1u;
                uint32_t req_mtp = (!e->has_dspine2 && !e->has_dflash2 && e->has_mtp) ? 1u : 0u;
                uint32_t req_dsp = e->has_dspine2 ? 1u : 0u;
                MalmDiskCacheMatch dm;
                if (max_match > best_len &&
                    malm_disk_cache_find_best_ex(e->disk_cache, tokens, (uint32_t)n_tokens,
                                                 max_match, 0ULL, req_mtp, req_dsp, &dm) &&
                    dm.n_tokens > best_len && dm.n_tokens < e->max_ctx) {
                    MalmPrefixSnapshot loaded;
                    memset(&loaded, 0, sizeof(loaded));
                    if (malm_disk_cache_find_and_load_ex(e->disk_cache, tokens, (uint32_t)n_tokens,
                                                         max_match, 0ULL, req_mtp, req_dsp, &loaded) == MALM_DISK_CACHE_OK &&
                        loaded.len > best_len && loaded.len < e->max_ctx) {
                        size_t max_bytes = MALM_PREFIX_MAX_BYTES;
                        const char *env_mb = getenv("MALM_CACHE_MAX_MB");
                        if (env_mb && atol(env_mb) >= 256) max_bytes = (size_t)atol(env_mb) * 1024ULL * 1024ULL;
                        int32_t vic = find_lru_victim_slot(e, 1u, -1);
                        if (vic < 0) vic = find_lru_victim_slot(e, 0u, -1);
                        if (vic >= 0) {
                            evict_slot(e, (uint32_t)vic);
                            prefix_evict_until_fits(e, loaded.bytes_used, max_bytes, loaded.is_sys_anchor, vic, -1);
                            e->prefix_slots[vic] = loaded;
                            e->prefix_slots[vic].last_used = ++e->prefix_lru_tick;
                            e->prefix_cache_bytes += loaded.bytes_used;
                            best_slot = vic;
                            best_len  = loaded.len;
                            disk_hit  = 1u;
                        } else {
                            malm_prefix_snapshot_free(&loaded);
                        }
                    } else {
                        malm_prefix_snapshot_free(&loaded);
                    }
                }
            }
            if (best_slot >= 0) {
                restore_prefix_slot(e, (uint32_t)best_slot);
                start_pos = best_len;
                e->prefix_hits++;
                e->prefix_tokens_saved += (uint64_t)start_pos;
            } else {
                reset_live_state(e);
                start_pos = 0u;
            }
        }

        if (getenv("MALM_PREFIX_DEBUG")) {
            fprintf(stderr, "[PREFIX] total=%llu cached=%u new=%llu sys=%u disk_hit=%u cache_mb=%.1f hits=%llu saved_tot=%llu\n",
                    (unsigned long long)n_tokens, start_pos, (unsigned long long)(n_tokens - start_pos),
                    sys_prefix_len, disk_hit, (double)e->prefix_cache_bytes / (1024.0 * 1024.0),
                    (unsigned long long)e->prefix_hits, (unsigned long long)e->prefix_tokens_saved);
        }

        // 4. Optional system+tools anchor snapshot: split prefill at sys_prefix_len once so ANY future
        //    new session with the same OpenCode/pi system prompt cold-starts in <1s!
        if (allow_cache && sys_prefix_len >= 512u && (uint64_t)sys_prefix_len < n_tokens && start_pos < sys_prefix_len) {
            uint32_t anchor_rc = malm_qwen4_prefill_batch(
                eng_handle, tokens + start_pos, (uint64_t)(sys_prefix_len - start_pos), start_pos, 0u
            );
            if (anchor_rc == 0xFFFFFFFFu) return 0xFFFFFFFFu;
            save_live_to_prefix_cache(e, 1u, -1);
            start_pos = sys_prefix_len;
        }

        uint32_t next_tok = malm_qwen4_prefill_batch(
            eng_handle, tokens + start_pos, n_tokens - (uint64_t)start_pos, start_pos, compute_last_logits
        );

        // 5. Save turn-boundary checkpoint so Thinking: Low/High/Medium follow-ups survive <think> stripping!
        if (allow_cache && next_tok != 0xFFFFFFFFu && e->live_len == (uint32_t)n_tokens) {
            save_live_to_prefix_cache(e, 0u, -1);
        }
        return next_tok;
    }
}

uint32_t malm_qwen4_prefill_cached(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t compute_last_logits
) {
    return malm_qwen4_prefill_cached_ex(eng_handle, tokens, n_tokens, 0u, compute_last_logits);
}

// ============================================================================
// Sprint P: Multimodal Vision + 3D Interleaved M-RoPE Prefix-Cached Prefill
// ============================================================================

typedef struct {
    uint32_t start_kv;
    uint32_t n_toks;
    uint32_t ph;
    uint32_t pw;
    uint64_t hash;
    float   *embd;
} MalmImgSpan;

static uint64_t compute_img_sig_upto(const MalmImgSpan *spans, uint32_t n_spans, uint32_t limit_len, int *out_straddles) {
    if (out_straddles) *out_straddles = 0;
    uint64_t h = 14695981039346656037ULL;
    uint32_t count = 0u;
    for (uint32_t i = 0u; i < n_spans; ++i) {
        uint32_t s = spans[i].start_kv;
        uint32_t e = s + spans[i].n_toks;
        if (s >= limit_len) break;
        if (e > limit_len) {
            if (out_straddles) *out_straddles = 1;
            return 0u;
        }
        uint64_t rec[3] = {
            ((uint64_t)s << 32) | (uint64_t)spans[i].n_toks,
            ((uint64_t)spans[i].ph << 32) | (uint64_t)spans[i].pw,
            spans[i].hash
        };
        h = malm_fnv1a64_bytes(h, rec, sizeof(rec));
        count++;
    }
    if (count == 0u) return 0u;
    return (h == 0u) ? 1ULL : h;
}

uint32_t malm_qwen4_prefill_multimodal(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t sys_prefix_len,
    const uint8_t *img_urls_packed, uint64_t img_urls_packed_len,
    const uint32_t *img_url_lens, uint64_t n_images,
    uint32_t compute_last_logits,
    uint32_t *out_final_kv_len
) {
    if (!eng_handle || !tokens || n_tokens == 0) {
        if (out_final_kv_len) *out_final_kv_len = 0u;
        return 0u;
    }
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        flush_pending_gdn_tape(e);
        if (n_images == 0 || !img_urls_packed || !img_url_lens || !e->vision_handle) {
            if (out_final_kv_len) *out_final_kv_len = (uint32_t)n_tokens;
            return malm_qwen4_prefill_cached_ex(eng_handle, tokens, n_tokens, sys_prefix_len, compute_last_logits);
        }

        // 1. Encode each image URL/path via Metal 3.1 Qwen3-VL ViT + merger (with 8-slot LRU cache)
        uint32_t n_img = (uint32_t)n_images;
        MalmImgSpan *spans = (MalmImgSpan *)calloc(n_img, sizeof(MalmImgSpan));
        if (!spans) {
            if (out_final_kv_len) *out_final_kv_len = 0u;
            return 0xFFFFFFFFu;
        }
        uint64_t url_off = 0u;
        uint32_t ok_encode = 1u;
        for (uint32_t i = 0u; i < n_img; ++i) {
            uint32_t ulen = img_url_lens[i];
            if (url_off + ulen > img_urls_packed_len || ulen == 0u) {
                ok_encode = 0u;
                break;
            }
            const char *uptr = (const char *)(img_urls_packed + url_off);
            url_off += ulen;
            if (!malm_vision_encode_url(
                    e->vision_handle, uptr, (size_t)ulen,
                    &spans[i].embd, &spans[i].n_toks, &spans[i].ph, &spans[i].pw, &spans[i].hash)) {
                fprintf(stderr, "malm_qwen4: vision encode failed for image %u (len=%u)\n", i, ulen);
                ok_encode = 0u;
                break;
            }
        }
        if (!ok_encode) {
            for (uint32_t i = 0u; i < n_img; ++i) free(spans[i].embd);
            free(spans);
            if (out_final_kv_len) *out_final_kv_len = 0u;
            return 0xFFFFFFFFu;
        }

        // 2. Compute expanded token length & check context budget
        const uint32_t kImagePadTok = 248056u; // <|image_pad|>
        uint64_t exp_len = 0u;
        uint32_t used_imgs = 0u;
        for (uint64_t t = 0u; t < n_tokens; ++t) {
            if (tokens[t] == kImagePadTok && used_imgs < n_img) {
                exp_len += spans[used_imgs++].n_toks;
            } else {
                exp_len += 1u;
            }
        }
        if (exp_len == 0u || exp_len > (uint64_t)e->max_ctx) {
            fprintf(stderr, "malm_qwen4: multimodal prompt (%llu tokens) exceeds max_ctx=%u\n",
                    (unsigned long long)exp_len, e->max_ctx);
            for (uint32_t i = 0u; i < n_img; ++i) free(spans[i].embd);
            free(spans);
            if (out_final_kv_len) *out_final_kv_len = 0u;
            return 0xFFFFFFFFu;
        }

        // 3. Expand tokens + exact 3D IMROPE coordinates (pos_t, pos_h, pos_w, kv_pos)
        uint32_t *exp_tokens  = (uint32_t *)malloc((size_t)exp_len * sizeof(uint32_t));
        int32_t  *exp_mrope   = (int32_t *)malloc((size_t)exp_len * 4ULL * sizeof(int32_t));
        int32_t  *exp_img_idx = (int32_t *)malloc((size_t)exp_len * sizeof(int32_t));
        uint32_t *exp_img_sub = (uint32_t *)malloc((size_t)exp_len * sizeof(uint32_t));
        if (!exp_tokens || !exp_mrope || !exp_img_idx || !exp_img_sub) {
            free(exp_tokens); free(exp_mrope); free(exp_img_idx); free(exp_img_sub);
            for (uint32_t i = 0u; i < n_img; ++i) free(spans[i].embd);
            free(spans);
            if (out_final_kv_len) *out_final_kv_len = 0u;
            return 0xFFFFFFFFu;
        }

        int32_t  cur_rope = 0;
        uint32_t cur_kv   = 0u;
        uint32_t icur     = 0u;
        uint32_t eff_sys  = 0u;
        for (uint64_t t = 0u; t < n_tokens; ++t) {
            if (t == (uint64_t)sys_prefix_len) eff_sys = cur_kv;
            if (tokens[t] == kImagePadTok && icur < n_img) {
                uint32_t ii = icur++;
                uint32_t ph = spans[ii].ph;
                uint32_t pw = spans[ii].pw;
                spans[ii].start_kv = cur_kv;
                for (uint32_t ty = 0u; ty < ph; ++ty) {
                    for (uint32_t tx = 0u; tx < pw; ++tx) {
                        exp_tokens[cur_kv]         = kImagePadTok;
                        exp_mrope[cur_kv * 4u + 0] = cur_rope;
                        exp_mrope[cur_kv * 4u + 1] = cur_rope + (int32_t)ty;
                        exp_mrope[cur_kv * 4u + 2] = cur_rope + (int32_t)tx;
                        exp_mrope[cur_kv * 4u + 3] = (int32_t)cur_kv;
                        exp_img_idx[cur_kv]        = (int32_t)ii;
                        exp_img_sub[cur_kv]        = ty * pw + tx;
                        cur_kv++;
                    }
                }
                cur_rope += (int32_t)((ph > pw) ? ph : pw);
            } else {
                exp_tokens[cur_kv]         = tokens[t];
                exp_mrope[cur_kv * 4u + 0] = cur_rope;
                exp_mrope[cur_kv * 4u + 1] = cur_rope;
                exp_mrope[cur_kv * 4u + 2] = cur_rope;
                exp_mrope[cur_kv * 4u + 3] = (int32_t)cur_kv;
                exp_img_idx[cur_kv]        = -1;
                exp_img_sub[cur_kv]        = 0u;
                cur_kv++;
                cur_rope++;
            }
        }
        int32_t final_rope_delta = cur_rope - (int32_t)cur_kv;
        int dummy_straddle = 0;
        uint64_t full_img_sig = compute_img_sig_upto(spans, icur, cur_kv, &dummy_straddle);

        // 4. Multimodal-aware Prefix Cache lookup (reuses live GPU state, system anchor, OR prior image turn!)
        uint32_t start_pos = 0u;
        const char *env_nocache = getenv("MALM_NO_PREFIX_CACHE");
        uint32_t allow_cache = !(env_nocache && atoi(env_nocache) != 0);
        uint32_t live_draft_ok = e->has_dflash2 ? 1u : (e->has_dspine2 ? e->dsp_taps_ready : (!e->has_mtp || e->mtp_ready));
        int live_strad = 0;
        uint64_t live_want_sig = (allow_cache && e->live_len > 0u && e->live_len < cur_kv)
            ? compute_img_sig_upto(spans, icur, e->live_len, &live_strad) : 0u;

        if (allow_cache &&
            e->live_len > 0u &&
            e->live_len < cur_kv &&
            e->live_len < e->max_ctx &&
            !live_strad &&
            e->live_img_sig == live_want_sig &&
            live_draft_ok &&
            e->live_tokens &&
            memcmp(e->live_tokens, exp_tokens, (size_t)e->live_len * sizeof(uint32_t)) == 0) {
            start_pos = e->live_len;
            e->prefix_hits++;
            e->prefix_tokens_saved += (uint64_t)start_pos;
        } else {
            int32_t best_slot = -1;
            uint32_t best_len = 0u;
            if (allow_cache) {
                for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
                    MalmPrefixSlot *s = &e->prefix_slots[i];
                    uint32_t slot_draft_ok = e->has_dflash2 ? 1u : (e->has_dspine2 ? s->dsp_taps_valid : (!e->has_mtp || s->mtp_ready));
                    if (s->len > best_len && s->len < cur_kv && s->len < e->max_ctx &&
                        slot_draft_ok && s->tokens &&
                        memcmp(s->tokens, exp_tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
                        int strad = 0;
                        uint64_t want_sig = compute_img_sig_upto(spans, icur, s->len, &strad);
                        if (!strad && s->img_sig == want_sig) {
                            best_len = s->len;
                            best_slot = (int32_t)i;
                        }
                    }
                }
            }
            if (allow_cache && e->live_len >= 64u && live_draft_ok) {
                uint32_t is_same_conv_think_strip = 0u;
                if (best_slot >= 0 && !e->prefix_slots[best_slot].is_sys_anchor &&
                    e->live_tokens && e->live_len > best_len &&
                    memcmp(e->live_tokens, e->prefix_slots[best_slot].tokens, (size_t)best_len * sizeof(uint32_t)) == 0) {
                    for (uint32_t k = best_len; k < e->live_len; ++k) {
                        if (e->live_tokens[k] == 248069u) { is_same_conv_think_strip = 1u; break; }
                    }
                }
                if (!is_same_conv_think_strip) {
                    save_live_to_prefix_cache(e, 0u, best_slot);
                }
            }
            // Check NVMe persistent prefix cache (matching full_img_sig or pre-image text anchor)
            if (allow_cache && e->disk_cache && cur_kv > 64u) {
                uint32_t max_match = cur_kv - 1u;
                if (max_match >= e->max_ctx) max_match = e->max_ctx - 1u;
                uint32_t req_mtp = (!e->has_dspine2 && !e->has_dflash2 && e->has_mtp) ? 1u : 0u;
                uint32_t req_dsp = e->has_dspine2 ? 1u : 0u;
                uint64_t cand_sigs[2] = { full_img_sig, 0ULL };
                uint32_t cand_max[2]  = { max_match, (icur > 0u && spans[0].start_kv < max_match) ? spans[0].start_kv : max_match };
                uint32_t n_cands = (full_img_sig != 0ULL) ? 2u : 1u;
                for (uint32_t ci = 0u; ci < n_cands; ++ci) {
                    MalmDiskCacheMatch dm;
                    if (cand_max[ci] > best_len &&
                        malm_disk_cache_find_best_ex(e->disk_cache, exp_tokens, cur_kv,
                                                     cand_max[ci], cand_sigs[ci], req_mtp, req_dsp, &dm) &&
                        dm.n_tokens > best_len && dm.n_tokens < e->max_ctx) {
                        int dstrad = 0;
                        uint64_t want_sig = compute_img_sig_upto(spans, icur, dm.n_tokens, &dstrad);
                        if (!dstrad && dm.img_sig == want_sig) {
                            MalmPrefixSnapshot loaded;
                            memset(&loaded, 0, sizeof(loaded));
                            if (malm_disk_cache_find_and_load_ex(e->disk_cache, exp_tokens, cur_kv,
                                                                 cand_max[ci], cand_sigs[ci], req_mtp, req_dsp, &loaded) == MALM_DISK_CACHE_OK &&
                                loaded.len > best_len && loaded.len < e->max_ctx) {
                                size_t max_bytes = MALM_PREFIX_MAX_BYTES;
                                const char *env_mb = getenv("MALM_CACHE_MAX_MB");
                                if (env_mb && atol(env_mb) >= 256) max_bytes = (size_t)atol(env_mb) * 1024ULL * 1024ULL;
                                int32_t vic = find_lru_victim_slot(e, 1u, -1);
                                if (vic < 0) vic = find_lru_victim_slot(e, 0u, -1);
                                if (vic >= 0) {
                                    evict_slot(e, (uint32_t)vic);
                                    prefix_evict_until_fits(e, loaded.bytes_used, max_bytes, loaded.is_sys_anchor, vic, -1);
                                    e->prefix_slots[vic] = loaded;
                                    e->prefix_slots[vic].last_used = ++e->prefix_lru_tick;
                                    e->prefix_cache_bytes += loaded.bytes_used;
                                    best_slot = vic;
                                    best_len  = loaded.len;
                                } else {
                                    malm_prefix_snapshot_free(&loaded);
                                }
                            } else {
                                malm_prefix_snapshot_free(&loaded);
                            }
                        }
                    }
                }
            }
            if (best_slot >= 0) {
                restore_prefix_slot(e, (uint32_t)best_slot);
                start_pos = best_len;
                e->prefix_hits++;
                e->prefix_tokens_saved += (uint64_t)start_pos;
            } else {
                reset_live_state(e);
                start_pos = 0u;
            }
        }

        // Optional system+tools anchor snapshot (strictly before first image)
        if (allow_cache && eff_sys >= 512u && eff_sys < cur_kv && start_pos < eff_sys &&
            (icur == 0u || eff_sys <= spans[0].start_kv)) {
            uint32_t anchor_rc = malm_qwen4_prefill_batch(
                eng_handle, exp_tokens + start_pos, (uint64_t)(eff_sys - start_pos), start_pos, 0u
            );
            if (anchor_rc != 0xFFFFFFFFu) {
                save_live_to_prefix_cache(e, 1u, -1);
                start_pos = eff_sys;
            }
        }

        // 5. Stream remaining tokens [start_pos .. cur_kv) through batched trunk + blk.40 MTP with 3D IMROPE!
        uint32_t mtp_env_disable = (e->env_mtp_k_override == 0) ? 1u : 0u;
        uint32_t need_mtp = malm_hybrid_spec_need_mtp_state(&e->hybrid_spec);
        uint32_t do_mtp = (need_mtp && !e->has_dspine2 && !mtp_env_disable && (start_pos == 0u || e->mtp_ready)) ? 1u : 0u;
        uint32_t failed = 0u;

        uint32_t mm_max_chunk = (e->env_prefill_chunk > 0u) ? e->env_prefill_chunk : MALM_MAX_BATCH;
        uint32_t mm_ane_cap = malm_ane_active_max_batch(&e->ane);
        if (mm_ane_cap > 0u && mm_max_chunk > mm_ane_cap) mm_max_chunk = mm_ane_cap;

        uint32_t pos = start_pos;
        while (pos < cur_kv) {
            uint32_t chunk = (cur_kv - pos > mm_max_chunk) ? mm_max_chunk : (cur_kv - pos);
            uint32_t is_last_chunk = (pos + chunk == cur_kv) ? 1u : 0u;
            uint32_t logits_mode = (is_last_chunk && compute_last_logits) ? 1u
                                 : ((is_last_chunk && e->dsp_taps_enabled) ? 3u : 0u);

            // Upload per-token 3D IMROPE coordinates & image embeddings for this chunk
            memcpy(e->b_mrope_pos.contents, exp_mrope + (size_t)pos * 4ULL, (size_t)chunk * 4ULL * sizeof(int32_t));
            uint32_t first_b = pos >> 2;
            uint32_t total_complete = (pos + chunk) >> 2;
            if (total_complete > first_b) {
                int32_t *blk_dst = (int32_t *)e->b_mrope_blk_pos.contents;
                for (uint32_t b = first_b; b < total_complete; ++b) {
                    uint32_t bpos = b * 4u;
                    memcpy(blk_dst + (size_t)(b - first_b) * 4ULL,
                           exp_mrope + (size_t)bpos * 4ULL,
                           4ULL * sizeof(int32_t));
                }
            }

            uint8_t *is_img_dst = (uint8_t *)e->b_img_is_img.contents;
            float   *emb_dst    = (float *)e->b_img_embd.contents;
            uint32_t chunk_has_img = 0u;
            for (uint32_t bi = 0u; bi < chunk; ++bi) {
                int32_t ii = exp_img_idx[pos + bi];
                if (ii >= 0) {
                    is_img_dst[bi] = 1u;
                    memcpy(emb_dst + (size_t)bi * 2048ULL,
                           spans[ii].embd + (size_t)exp_img_sub[pos + bi] * 2048ULL,
                           2048ULL * sizeof(float));
                    chunk_has_img = 1u;
                } else {
                    is_img_dst[bi] = 0u;
                }
            }

            e->mrope_active        = 1u;
            e->img_override_active = chunk_has_img;
            e->last_cb_error       = 0u;
            run_trunk_batch_internal(e, exp_tokens + pos, chunk, pos, logits_mode, 0u, 0u);
            if (e->last_cb_error) {
                e->mrope_active        = 0u;
                e->img_override_active = 0u;
                e->live_len            = 0u;
                e->live_img_sig        = 0u;
                e->rope_pos_delta      = 0;
                sync_draft_history_reset(e);
                failed = 1u;
                break;
            }
            if (e->dsp_taps_enabled) {
                dspine2_commit_taps_after_cb(e, 0u, 0u, chunk, pos + chunk);
            }
            if (e->has_dflash2 && (pos + chunk + MALM_DF2_RING_SIZE > cur_kv)) {
                uint32_t win_lo = (cur_kv > MALM_DF2_RING_SIZE) ? (cur_kv - MALM_DF2_RING_SIZE) : 0u;
                uint32_t skip = (pos < win_lo) ? (win_lo - pos) : 0u;
                dflash2_commit_ctx_sync(e, skip, chunk - skip, pos + skip);
            }

            if (do_mtp) {
                stage_mtp_row(e, chunk - 1u);
                id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_mtp_kv_catchup_batch_in_cb(e, enc, chunk, pos, e->b_mtp_h_pending, 0ULL, e->b_R, 0ULL);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                    fprintf(stderr, "malm_qwen4: multimodal prefill MTP catch-up CB error: %s\n",
                            cb.error.localizedDescription.UTF8String);
                    e->mtp_ready = 0u;
                    do_mtp = 0u;
                } else {
                    commit_mtp_row(e);
                    e->mtp_ready = 1u;
                }
            }
            pos += chunk;
        }

        e->mrope_active        = 0u;
        e->img_override_active = 0u;

        uint32_t next_tok = 0xFFFFFFFFu;
        if (!failed) {
            e->rope_pos_delta = final_rope_delta;
            e->live_img_sig   = full_img_sig;
            if (e->live_tokens && cur_kv <= e->max_ctx) {
                memcpy(e->live_tokens + start_pos, exp_tokens + start_pos, (size_t)(cur_kv - start_pos) * sizeof(uint32_t));
                e->live_len = cur_kv;
                sync_draft_history_append(e, start_pos, cur_kv - start_pos);
            }
            if (compute_last_logits) {
                if (e->temperature <= 0.0f) next_tok = *(const uint32_t *)e->b_out_tok.contents;
                else next_tok = sample_from_logits(e, (const float *)e->b_logits.contents, 248320u);
            } else {
                next_tok = 0u;
            }
            if (allow_cache && next_tok != 0xFFFFFFFFu && e->live_len == cur_kv) {
                save_live_to_prefix_cache(e, 0u, -1);
            }
        }

        free(exp_tokens);
        free(exp_mrope);
        free(exp_img_idx);
        free(exp_img_sub);
        for (uint32_t i = 0u; i < n_img; ++i) free(spans[i].embd);
        free(spans);

        if (out_final_kv_len) *out_final_kv_len = failed ? 0u : cur_kv;
        return next_tok;
    }
}

// ============================================================================
// Public Entry Point 3: Embedded blk.40 Native MTP Speculative Decode Round
// ============================================================================

uint32_t malm_qwen4_spec_step(
    uint64_t eng_handle,
    uint32_t last_token,
    uint32_t pos,
    uint32_t max_draft,
    uint32_t *out_tokens,
    uint64_t out_cap
) {
    if (!eng_handle || !out_tokens || out_cap == 0) return 0u;
    malm_ensure_interactive_qos();
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;

        // Cached env overrides for A/B benchmarking:
        if (e->env_mtp_k_override >= 0) {
            if (e->env_mtp_k_override == 0) max_draft = 0u;
            else if ((uint32_t)e->env_mtp_k_override < max_draft) max_draft = (uint32_t)e->env_mtp_k_override;
        }
        float margin_thresh = e->env_mtp_margin;

        uint32_t need_mtp_state = malm_hybrid_spec_need_mtp_state(&e->hybrid_spec);
        uint32_t df2_ready = (e->has_dflash2 && (e->df_ring_len + e->df_pend_count == pos)) ? 1u : 0u;
        uint32_t mtp_ready = (e->has_mtp && e->mtp_ready) ? 1u : 0u;
        uint32_t drafter_ready = e->has_dflash2
            ? (need_mtp_state ? (df2_ready || mtp_ready) : df2_ready)
            : (e->has_dspine2 ? e->dsp_taps_ready : mtp_ready);
        if (!drafter_ready || max_draft == 0u || pos + 2u >= e->max_ctx) {
            uint32_t t = malm_qwen4_step(eng_handle, last_token, pos, 1u);
            if (t == 0xFFFFFFFFu) return 0u;
            out_tokens[0] = t;
            return 1u;
        }
        uint32_t do_sample = (e->temperature > 0.0f) ? 1u : 0u;

        uint32_t K_max = max_draft;
        if (K_max > MALM_MAX_SPEC_M - 1u) K_max = MALM_MAX_SPEC_M - 1u;
        if (K_max + 1u > (uint32_t)out_cap) K_max = (uint32_t)out_cap - 1u;
        if (pos + K_max >= e->max_ctx) K_max = e->max_ctx - 1u - pos;
        if (K_max == 0u) {
            uint32_t t = malm_qwen4_step(eng_handle, last_token, pos, 1u);
            if (t == 0xFFFFFFFFu) return 0u;
            out_tokens[0] = t;
            return 1u;
        }

        // 1. Snapshot small states BEFORE overlapped Engram prefetch & drafting!
        double t_s0 = CFAbsoluteTimeGetCurrent();
        int32_t engram_ckpt[2] = { -1, -1 };
        malm_engram_save_state(e->engram, engram_ckpt);
        memcpy(e->b_ple_hist_ckpt.contents, e->b_ple_hist.contents, e->b_ple_hist.length);
        memcpy(e->b_gdn_cstate_ckpt.contents, e->b_gdn_cstate.contents, e->b_gdn_cstate.length);

        // 2. Autoregressively draft K = 1..K_max tokens using blk.40 WHILE overlapping Engram NVMe reads!
        uint32_t verify_toks[MALM_MAX_SPEC_M];
        uint32_t draft_q_ids[MALM_MAX_SPEC_M][256];
        float    draft_q_probs[MALM_MAX_SPEC_M][256];
        uint32_t draft_q_keep[MALM_MAX_SPEC_M];
        float    draft_q_chosen_p[MALM_MAX_SPEC_M];
        verify_toks[0] = last_token;

        uint32_t K = 0u;
        uint32_t used_fast_draft = 0u; // 0 = blk.40 MTP, 1 = Tool-Call Jump, 2 = O(1) SAM, 3 = DSpine2-b8
        uint32_t sam_match_len = 0u;
        uint32_t engram_prefetched = 0u;
        uint32_t recycle_added = 0u;
        float margin0 = 0.0f;
        float last_margin = 0.0f;

        // 2a-1. Zero-cost Qwen4 <tool_call> Structural Jump-Forward Drafter (<1 us CPU, greedy & sampled!)
        if (!e->env_no_tool_jump) {
            const uint32_t *tj_hist = (e->live_tokens && e->live_len == pos) ? e->live_tokens : NULL;
            uint32_t tj_hist_len = tj_hist ? pos : 0u;
            uint32_t tj_k = propose_qwen4_tool_jump(
                tj_hist, tj_hist_len, last_token, K_max, &e->tool_hints, verify_toks + 1u
            );
            if (tj_k > 0u) {
                K = tj_k;
                used_fast_draft = 1u;
                margin0 = 99.0f;
                if (do_sample) {
                    for (uint32_t j = 0u; j < K; ++j) {
                        draft_q_keep[j] = 1u;
                        draft_q_ids[j][0] = verify_toks[j + 1u];
                        draft_q_probs[j][0] = 1.0f;
                        draft_q_chosen_p[j] = 1.0f;
                    }
                }
            }
        }

        // 2a-2. Zero-cost O(1) Dynamic Suffix Automaton (SAM-Decoding) for greedy RAG/code-edit/quote spans!
        uint32_t sam_min_len = e->env_sam_min_len;
        if (!used_fast_draft && !do_sample && !e->env_no_pld &&
            e->live_tokens && e->live_len == pos && pos >= sam_min_len) {
            uint32_t mlen = 0u, end_pos = 0u;
            if (malm_sam_match_suffix(&e->sam, last_token, e->live_tokens, pos, &mlen, &end_pos) &&
                mlen >= sam_min_len && end_pos + 2u < pos) {
                uint32_t avail = pos - 1u - end_pos;
                uint32_t take = (avail > K_max) ? K_max : avail;
                for (uint32_t j = 0u; j < take; ++j) {
                    verify_toks[j + 1u] = e->live_tokens[end_pos + 1u + j];
                }
                K = take;
                used_fast_draft = 2u;
                sam_match_len = mlen;
                margin0 = 99.0f;
                e->sam_hits++;
            }
        }

        // Sprint T: Adaptive Hybrid DFlash2 <-> blk.40 MTP drafter selection
        MalmHybridDrafter hybrid_choice = malm_hybrid_spec_choose(&e->hybrid_spec, pos, df2_ready, mtp_ready);

        // 2a-3. Native Metal 3.1 DFlash2 parallel block drafter (1-CB 7-token draft, overlaps anchor Engram read!)
        if (!used_fast_draft && e->has_dflash2 && df2_ready && hybrid_choice == MALM_HYBRID_DRAFT_DFLASH2) {
            malm_engram_fetch_async(
                e->engram,
                verify_toks[0],
                (float *)e->b_emb_ple.contents,
                NULL,
                NULL
            );
            engram_prefetched = 1u;

            uint32_t df_k = 0u;
            if (encode_dflash2_draft_round(
                    e, last_token, pos, K_max, do_sample,
                    verify_toks + 1u, draft_q_ids, draft_q_probs, draft_q_keep, draft_q_chosen_p,
                    &df_k) && df_k > 0u) {
                K = df_k;
                used_fast_draft = 4u;
                margin0 = 1.0f;
            } else {
                malm_engram_wait(e->engram);
                malm_engram_restore_state(e->engram, engram_ckpt);
                uint32_t t = malm_qwen4_step(eng_handle, last_token, pos, 1u);
                if (t == 0xFFFFFFFFu) return 0u;
                out_tokens[0] = t;
                return 1u;
            }
        }

        // 2a-4. Native Metal 3.1 DSpine2-b8 drafter (1-CB 7-token draft, overlaps anchor Engram read!)
        if (!used_fast_draft && e->has_dspine2) {
            malm_engram_fetch_async(
                e->engram,
                verify_toks[0],
                (float *)e->b_emb_ple.contents,
                NULL,
                NULL
            );
            engram_prefetched = 1u;

            uint32_t dsp_k = 0u;
            if (encode_dspine2_draft_round(
                    e, last_token, pos, K_max, do_sample,
                    verify_toks + 1u, draft_q_ids, draft_q_probs, draft_q_keep, draft_q_chosen_p,
                    &dsp_k) && dsp_k > 0u) {
                K = dsp_k;
                used_fast_draft = 3u;
                margin0 = 1.0f;
            } else {
                // DSpine2 failed unexpectedly -> fall back cleanly to 1-token step!
                malm_engram_wait(e->engram);
                malm_engram_restore_state(e->engram, engram_ckpt);
                uint32_t t = malm_qwen4_step(eng_handle, last_token, pos, 1u);
                if (t == 0xFFFFFFFFu) return 0u;
                out_tokens[0] = t;
                return 1u;
            }
        }

        // 2b. Otherwise draft K = 1..K_max tokens via blk.40 WHILE overlapping Engram NVMe reads!
        // Sprint T: 1-CB Chained Fixed-K blk.40 MTP for greedy (eliminates K-1 mid-draft CPU waits!)
        uint32_t can_mtp_chain = (
            !used_fast_draft && !do_sample && e->env_mtp_chain != 0 &&
            e->rope_pos_delta == 0 && !e->mrope_active &&
            e->b_mtp_chain_state != nil &&
            e->p_mtp_chain_embed != nil &&
            e->p_mtp_chain_argmax1 != nil &&
            e->p_mtp_chain_argmax_margin != nil &&
            (e->kv_q8 ? (e->p_mtp_chain_qknorm_q8 != nil && e->p_mtp_chain_qsa_dense_q8 != nil)
                      : (e->p_mtp_chain_qknorm != nil && e->p_mtp_chain_qsa_dense != nil))
        ) ? 1u : 0u;

        if (can_mtp_chain) {
            uint32_t ck = (e->env_mtp_chain_k > 0u && e->env_mtp_chain_k < K_max) ? e->env_mtp_chain_k : K_max;
            // Overlap anchor Engram read while GPU executes all ck blk.40 steps in ONE command buffer!
            malm_engram_fetch_async(
                e->engram,
                verify_toks[0],
                (float *)e->b_emb_ple.contents,
                NULL,
                NULL
            );
            engram_prefetched = 1u;

            MalmMtpChainState *cst = (MalmMtpChainState *)e->b_mtp_chain_state.contents;
            memset(cst, 0, sizeof(*cst));
            cst->toks[0] = verify_toks[0];

            id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (uint32_t step = 0u; step < ck; ++step) {
                encode_mtp_chain_step_in_cb(e, &cb, &enc, pos, step, ck);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                fprintf(stderr, "malm_qwen4: 1-CB chained draft CB error: %s\n", cb.error.localizedDescription.UTF8String);
                malm_engram_wait(e->engram);
                malm_engram_restore_state(e->engram, engram_ckpt);
                e->mtp_ready = 0u;
                uint32_t t = malm_qwen4_step(eng_handle, last_token, pos, 1u);
                if (t == 0xFFFFFFFFu) return 0u;
                out_tokens[0] = t;
                return 1u;
            }
            K = cst->drafted_k;
            if (K > ck) K = ck;
            for (uint32_t i = 0u; i < K; ++i) {
                verify_toks[i + 1u] = cst->toks[i + 1u];
            }
            if (K > 0u) {
                margin0 = cst->margins[0];
                last_margin = cst->margins[K - 1u];
            }
        } else {
        uint32_t draft_vocab = e->use_draft_shortlist ? MALM_DRAFT_VOCAB : 248320u;
        for (uint32_t i = 0u; !used_fast_draft && i < K_max; ++i) {
            // Overlap NVMe Engram prefetch for verify_toks[i] with blk.40 GPU draft i (~1.15ms >> ~0.35ms)!
            malm_engram_fetch_async(
                e->engram,
                verify_toks[i],
                (float *)e->b_emb_ple.contents + (size_t)i * 2048ULL,
                NULL,
                NULL
            );
            engram_prefetched = i + 1u;

            id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            // The embedding kernel consumes the previous draft before the
            // projection writes b_mtp_R, separated by an encoder barrier.
            id<MTLBuffer> h_in = i == 0u ? e->b_mtp_h_pending : e->b_mtp_R;
            encode_mtp_step_in_cb(e, &cb, &enc, verify_toks[i], h_in, 0ULL, e->b_mtp_R, 0ULL, pos + i, 1u);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                fprintf(stderr, "malm_qwen4: draft CB error: %s\n", cb.error.localizedDescription.UTF8String);
                malm_engram_wait(e->engram);
                malm_engram_restore_state(e->engram, engram_ckpt);
                e->mtp_ready = 0u;
                uint32_t t = malm_qwen4_step(eng_handle, last_token, pos, 1u);
                if (t == 0xFFFFFFFFu) return 0u;
                out_tokens[0] = t;
                return 1u;
            }

            K = i + 1u;
            if (!do_sample) {
                const uint32_t *out_u = (const uint32_t *)e->b_out_tok.contents;
                uint32_t raw_tok = out_u[0];
                if (e->use_draft_shortlist && raw_tok >= MALM_DRAFT_VOCAB_BASE) {
                    raw_tok = MALM_DRAFT_VOCAB_SPEC_BASE + (raw_tok - MALM_DRAFT_VOCAB_BASE);
                }
                verify_toks[i + 1u] = raw_tok;
                float margin = 0.0f;
                memcpy(&margin, &out_u[1], sizeof(float));
                if (i == 0u) margin0 = margin;
                last_margin = margin;

                if (margin_thresh > 0.0f && i + 1u < K_max) {
                    float req_margin = margin_thresh + 0.30f * (float)i;
                    if (margin < req_margin) break;
                }
            } else {
                // Exact speculative sampling draft distribution q_i from blk.40 logits
                draft_q_keep[i] = build_truncated_dist(
                    e, (const float *)e->b_logits.contents, draft_vocab, e->use_draft_shortlist,
                    draft_q_ids[i], draft_q_probs[i]
                );
                float qp = 0.0f;
                verify_toks[i + 1u] = draw_from_dist(e, draft_q_ids[i], draft_q_probs[i], draft_q_keep[i], &qp);
                draft_q_chosen_p[i] = qp;
                if (i == 0u) margin0 = qp;
                if (margin_thresh > 0.0f && i + 1u < K_max && qp < 0.72f) break;
            }
        }
        }

        // 2c. Zero-cost Token Recycling continuation for idle M <= 7 wave lanes when blk.40 stopped early!
        uint32_t allow_recycle = e->env_allow_recycle;
        if (!do_sample && !used_fast_draft && allow_recycle && K >= 1u && K < K_max && last_margin >= 0.5f) {
            uint32_t min_hits = e->env_recycle_min_hits;
            uint32_t max_rec = e->env_recycle_max;

            for (uint32_t r = 0u; r < max_rec && K < K_max; ++r) {
                uint32_t prev1 = verify_toks[K];
                if (prev1 == 248046u || prev1 == 248044u) break;
                uint32_t prev2 = verify_toks[K - 1u];
                uint32_t rec_tok = 0u;
                uint16_t hits = 0u;
                if (!malm_recycle_lookup(&e->recycle, prev2, prev1, &rec_tok, &hits) ||
                    hits < min_hits || rec_tok == 248046u || rec_tok == 248044u) {
                    break;
                }
                verify_toks[K + 1u] = rec_tok;
                K++;
                recycle_added++;
            }
        }
        double t_s1 = CFAbsoluteTimeGetCurrent();

        // If a zero-cost fast drafter (TOOL_JUMP/SAM) bypassed encode_dflash2_draft_round, flush any pending DFlash2 taps before verify overwrites b_df_tap!
        if (e->has_dflash2 && e->df_pend_count > 0u) {
            dflash2_flush_pending(e);
        }

        // 3. Verify all M = K + 1 tokens (either Branching Tree when DFlash2 branched, OR fast straight chain!)
        const uint32_t tree_kv_ok = (!e->kv_q8) ||
            (e->p_qsa_qknorm_rope_tree_q8 != nil && e->p_qsa_attn_tree_causal_q8 != nil &&
             e->p_qsa_attn_tree_sparse_gqa8_sk_q8 != nil && e->p_spec_compact_tree_q8 != nil);
        if (used_fast_draft == 4u && e->spec_tree.is_branched && !do_sample &&
            e->gdn_bf16 && tree_kv_ok && !e->mrope_active && e->p_gdn_recur_tree_bf16) {
            MalmSpecTree tr = e->spec_tree;
            malm_engram_wait(e->engram);
            malm_engram_restore_state(e->engram, engram_ckpt);

            MalmTreeMeta tm;
            memset(&tm, 0, sizeof(tm));
            tm.B = tr.N;
            tm.pos0 = pos;
            tm.pend_B = e->gdn_tape_pending;
            for (uint32_t i = 0u; i < 8u; ++i) {
                tm.parent[i]      = tr.parent[i];
                tm.depth[i]       = tr.depth[i];
                tm.anc_mask[i]    = tr.anc_mask[i];
                tm.gdn_restore[i] = tr.gdn_restore[i];
                tm.gdn_save[i]    = tr.gdn_save[i];
            }
            e->spec_tree_meta = tm;
            e->tree_verify_active = 1u;
            e->last_cb_error = 0u;
            run_trunk_batch_internal(e, tr.tokens, tr.N, pos, 2u, 1u, 0u);
            e->tree_verify_active = 0u;
            if (e->last_cb_error) {
                e->gdn_tape_pending = 0u;
                malm_engram_restore_state(e->engram, engram_ckpt);
                memcpy(e->b_ple_hist.contents, e->b_ple_hist_ckpt.contents, e->b_ple_hist.length);
                memcpy(e->b_gdn_cstate.contents, e->b_gdn_cstate_ckpt.contents, e->b_gdn_cstate.length);
                return 0u;
            }
            e->gdn_tape_pending = 0u;
            double t_s2 = CFAbsoluteTimeGetCurrent();

            const uint32_t *out_tok = (const uint32_t *)e->b_out_tok.contents;
            uint32_t win_nodes[8];
            uint32_t win_in_toks[8];
            uint32_t n_emitted = 0u;
            uint32_t u = 0u;
            while (n_emitted < 8u) {
                uint32_t pred = out_tok[u];
                win_nodes[n_emitted]   = u;
                win_in_toks[n_emitted] = tr.tokens[u];
                out_tokens[n_emitted]  = pred;
                n_emitted++;
                if (pred == 248046u || pred == 248044u) break;
                int found = -1;
                for (uint32_t v = u + 1u; v < tr.N; ++v) {
                    if (tr.parent[v] == (int32_t)u && tr.tokens[v] == pred) {
                        found = (int)v;
                        break;
                    }
                }
                if (found < 0) break;
                u = (uint32_t)found;
            }
            uint32_t m = (n_emitted > 0u) ? (n_emitted - 1u) : 0u;

            int32_t new_eng[2];
            if (n_emitted == 1u) {
                new_eng[0] = engram_ckpt[1];
                new_eng[1] = (int32_t)win_in_toks[0];
            } else {
                new_eng[0] = (int32_t)win_in_toks[n_emitted - 2u];
                new_eng[1] = (int32_t)win_in_toks[n_emitted - 1u];
            }
            malm_engram_restore_state(e->engram, new_eng);

            e->df_pend_pos0  = pos;
            e->df_pend_count = n_emitted;
            {
                id<MTLBuffer> tmp_c = e->b_spec_qkv_conv;
                e->b_spec_qkv_conv = e->b_spec_qkv_conv_alt;
                e->b_spec_qkv_conv_alt = tmp_c;
                id<MTLBuffer> tmp_b = e->b_spec_beta_alpha;
                e->b_spec_beta_alpha = e->b_spec_beta_alpha_alt;
                e->b_spec_beta_alpha_alt = tmp_b;
                e->gdn_tape_pending = n_emitted;
            }

            MalmTreePath tp;
            memset(&tp, 0, sizeof(tp));
            tp.n_emitted = n_emitted;
            tp.pos0      = pos;
            tp.max_ctx   = e->max_ctx;
            uint32_t need_compact = 0u;
            for (uint32_t k = 0u; k < n_emitted; ++k) {
                tp.win_nodes[k] = win_nodes[k];
                if (win_nodes[k] != k) need_compact = 1u;
            }

            id<MTLCommandBuffer> pcb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            [penc setComputePipelineState:e->p_ple_hist_adv_path];
            [penc setBuffer:e->b_ple_Ghat offset:0 atIndex:0];
            [penc setBuffer:e->b_ple_hist offset:0 atIndex:1];
            [penc setBytes:&tp length:sizeof(tp) atIndex:2];
            [penc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [penc setComputePipelineState:e->p_gdn_conv1d_adv_all30];
            [penc setBuffer:e->b_spec_qkvz  offset:0 atIndex:0];
            [penc setBuffer:e->b_gdn_cstate offset:0 atIndex:1];
            [penc setBytes:&tp length:sizeof(tp) atIndex:2];
            [penc dispatchThreadgroups:MTLSizeMake(64, 30, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (need_compact) {
                if (e->kv_q8 && e->p_spec_compact_tree_q8) {
                    [penc setComputePipelineState:e->p_spec_compact_tree_q8];
                    [penc setBuffer:e->b_K_cache             offset:0 atIndex:0];
                    [penc setBuffer:e->b_V_cache             offset:0 atIndex:1];
                    [penc setBuffer:e->b_K_scales            offset:0 atIndex:2];
                    [penc setBuffer:e->b_V_scales            offset:0 atIndex:3];
                    [penc setBuffer:e->b_idx_k_raw_cache     offset:0 atIndex:4];
                    [penc setBuffer:e->b_spec_qkv_conv_alt   offset:0 atIndex:5];
                    [penc setBuffer:e->b_spec_beta_alpha_alt offset:0 atIndex:6];
                    [penc setBuffer:e->b_df_tap              offset:0 atIndex:7];
                    [penc setBytes:&tp length:sizeof(tp) atIndex:8];
                    [penc dispatchThreadgroups:MTLSizeMake(50, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [penc setComputePipelineState:e->p_spec_compact_tree];
                    [penc setBuffer:e->b_K_cache             offset:0 atIndex:0];
                    [penc setBuffer:e->b_V_cache             offset:0 atIndex:1];
                    [penc setBuffer:e->b_idx_k_raw_cache     offset:0 atIndex:2];
                    [penc setBuffer:e->b_spec_qkv_conv_alt   offset:0 atIndex:3];
                    [penc setBuffer:e->b_spec_beta_alpha_alt offset:0 atIndex:4];
                    [penc setBuffer:e->b_df_tap              offset:0 atIndex:5];
                    [penc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [penc dispatchThreadgroups:MTLSizeMake(50, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            uint32_t first_b = pos >> 2;
            uint32_t tot_b   = (pos + n_emitted) >> 2;
            if (e->has_indexer && e->max_ctx > 2051u && tot_b > first_b) {
                if (need_compact) enc_barrier(penc);
                uint32_t n_pool = tot_b - first_b;
                uint32_t max_b = e->max_ctx >> 2;
                for (uint32_t ql = 0u; ql < 10u; ++ql) {
                    uint32_t il = ql * 4u + 3u;
                    const MalmTensorRef *Lq = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];
                    uint64_t k_raw_off  = (uint64_t)ql * (uint64_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float);
                    uint64_t k_pool_off = (uint64_t)ql * (uint64_t)max_b * 128ULL * sizeof(uint16_t);
                    [penc setComputePipelineState:e->p_qsa_idx_pool];
                    [penc setBuffer:e->b_idx_k_raw_cache  offset:k_raw_off atIndex:0];
                    [penc setBuffer:e->slabs[Lq[23].slab_idx] offset:Lq[23].offset atIndex:1];
                    [penc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:2];
                    [penc setBytes:&first_b length:sizeof(first_b) atIndex:3];
                    [penc dispatchThreadgroups:MTLSizeMake(n_pool, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }

            uint32_t keep_mtp_tree = (!e->has_dspine2 && need_mtp_state && e->mtp_ready) ? 1u : 0u;
            if (keep_mtp_tree) {
                stage_mtp_row(e, win_nodes[n_emitted - 1u]);
            }
            if (keep_mtp_tree) {
                if (!need_compact && n_emitted >= 2u && e->p_mtp_embed_hnorm_b != nil) {
                    memcpy(e->b_tokens_in.contents, win_in_toks, (size_t)n_emitted * sizeof(uint32_t));
                    encode_mtp_kv_catchup_batch_in_cb(
                        e, penc, n_emitted, pos,
                        e->b_mtp_h_pending, 0ULL,
                        e->b_R, 0ULL
                    );
                } else {
                    for (uint32_t k = 0u; k < n_emitted; ++k) {
                        id<MTLBuffer> h_buf = (k == 0u) ? e->b_mtp_h_pending : e->b_R;
                        uint64_t      h_off = (k == 0u) ? 0ULL : ((uint64_t)win_nodes[k - 1u] * 8192ULL * sizeof(float));
                        encode_mtp_step_in_cb(e, &pcb, &penc, win_in_toks[k], h_buf, h_off, e->b_mtp_R, 0ULL, pos + k, 0u);
                    }
                }
            }

            [penc endEncoding];
            [pcb commit];
            [pcb waitUntilCompleted];
            if (pcb.error) {
                fprintf(stderr, "malm_qwen4: tree post-verify CB error: %s\n", pcb.error.localizedDescription.UTF8String);
                e->gdn_tape_pending = 0u;
                e->live_len = 0u;
                sync_draft_history_reset(e);
                return 0u;
            }
            if (keep_mtp_tree) {
                commit_mtp_row(e);
            }

            e->mtp_drafted  += (uint64_t)(tr.N - 1u);
            e->mtp_accepted += (uint64_t)m;
            if (e->live_tokens && pos == e->live_len && pos + n_emitted <= e->max_ctx) {
                memcpy(e->live_tokens + pos, win_in_toks, (size_t)n_emitted * sizeof(uint32_t));
                e->live_len = pos + n_emitted;
                sync_draft_history_append(e, pos, n_emitted);
            } else {
                e->live_len = 0u;
                sync_draft_history_reset(e);
            }
            double t_s3 = CFAbsoluteTimeGetCurrent();
            malm_hybrid_spec_observe(
                &e->hybrid_spec, MALM_HYBRID_DRAFT_DFLASH2, pos,
                tr.N - 1u, m, n_emitted, (float)((t_s3 - t_s0) * 1e3)
            );
            if (e->env_spec_profile) {
                fprintf(stderr, "[SPEC pos=%u src=DF2_TREE N=%u acc=%u/%u side=%u] draft=%.2fms verify=%.2fms post=%.2fms total=%.2fms (%.1f tok/s)\n",
                        pos, tr.N, m, tr.N - 1u, need_compact,
                        (t_s1 - t_s0) * 1e3, (t_s2 - t_s1) * 1e3, (t_s3 - t_s2) * 1e3, (t_s3 - t_s0) * 1e3,
                        (double)n_emitted / (t_s3 - t_s0));
            }
            return n_emitted;
        }

        // 3. Verify all M = K + 1 tokens in ONE batched 40-layer pass (first `engram_prefetched` rows ALREADY fetched!)
        uint32_t M = K + 1u;
        e->last_cb_error = 0u;
        run_trunk_batch_internal(e, verify_toks, M, pos, 2u, 1u, engram_prefetched);
        if (e->last_cb_error) {
            e->gdn_tape_pending = 0u;
            malm_engram_restore_state(e->engram, engram_ckpt);
            memcpy(e->b_ple_hist.contents, e->b_ple_hist_ckpt.contents, e->b_ple_hist.length);
            memcpy(e->b_gdn_cstate.contents, e->b_gdn_cstate_ckpt.contents, e->b_gdn_cstate.length);
            return 0u;
        }
        // Previous step's pending GDN tape was folded & committed into b_gdn_S during verify!
        e->gdn_tape_pending = 0u;
        double t_s2 = CFAbsoluteTimeGetCurrent();

        // 4. Exact verification: greedy argmax OR lossless Leviathan rejection sampling!
        // Stop accepting right before EOS/PAD (248046 / 248044) so live_tokens stays an exact prefix for follow-ups!
        uint32_t m = 0u;
        if (!do_sample) {
            const uint32_t *preds = (const uint32_t *)e->b_out_tok.contents;
            while (m < K && preds[m] == verify_toks[m + 1u] &&
                   verify_toks[m + 1u] != 248046u && verify_toks[m + 1u] != 248044u) {
                out_tokens[m] = verify_toks[m + 1u];
                m++;
            }
            out_tokens[m] = preds[m]; // exact bonus or corrected target token!
        } else {
            const float *all_logits = (const float *)e->b_logits.contents;
            uint32_t p_ids[256];
            float    p_probs[256];
            uint32_t rejected = 0u;
            while (m < K) {
                uint32_t p_keep = build_truncated_dist(e, all_logits + (size_t)m * 248320ULL, 248320u, 0u, p_ids, p_probs);
                uint32_t cand = verify_toks[m + 1u];
                float p_x = lookup_dist_prob(p_ids, p_probs, p_keep, cand);
                float q_x = draft_q_chosen_p[m];
                float u   = (float)rng_uniform01(&e->rng_state);
                if (q_x > 0.0f && u * q_x <= p_x) {
                    out_tokens[m] = cand;
                    if (cand == 248046u || cand == 248044u) {
                        rejected = 1u;
                        break;
                    }
                    m++;
                } else {
                    // Sample exact residual distribution norm(max(0, p(v) - q(v)))!
                    float res_probs[256];
                    float res_sum = 0.0f;
                    for (uint32_t a = 0u; a < p_keep; ++a) {
                        float qv = lookup_dist_prob(draft_q_ids[m], draft_q_probs[m], draft_q_keep[m], p_ids[a]);
                        float diff = p_probs[a] - qv;
                        res_probs[a] = (diff > 0.0f) ? diff : 0.0f;
                        res_sum += res_probs[a];
                    }
                    if (res_sum > 1e-12f) {
                        float inv_r = 1.0f / res_sum;
                        for (uint32_t a = 0u; a < p_keep; ++a) res_probs[a] *= inv_r;
                        out_tokens[m] = draw_from_dist(e, p_ids, res_probs, p_keep, NULL);
                    } else {
                        out_tokens[m] = draw_from_dist(e, p_ids, p_probs, p_keep, NULL);
                    }
                    rejected = 1u;
                    break;
                }
            }
            if (!rejected) {
                // All K drafts accepted -> sample bonus token from target distribution at position K!
                uint32_t p_keep = build_truncated_dist(e, all_logits + (size_t)K * 248320ULL, 248320u, 0u, p_ids, p_probs);
                out_tokens[K] = draw_from_dist(e, p_ids, p_probs, p_keep, NULL);
            }
        }
        uint32_t n_emitted = m + 1u;

        e->mtp_drafted  += (uint64_t)K;
        e->mtp_accepted += (uint64_t)m;
        if (used_fast_draft == 1u) {
            e->tool_jump_rounds   += 1u;
            e->tool_jump_drafted  += (uint64_t)K;
            e->tool_jump_accepted += (uint64_t)m;
        }
        if (recycle_added > 0u) {
            uint32_t k_mtp = K - recycle_added;
            e->recycle_drafted += (uint64_t)recycle_added;
            if (m > k_mtp) e->recycle_accepted += (uint64_t)(m - k_mtp);
        }

        uint32_t keep_mtp = (!e->has_dspine2 && need_mtp_state && e->mtp_ready) ? 1u : 0u;
        if (keep_mtp) {
            stage_mtp_row(e, m);
        }

        // 5+6. Lazy GDN tape folding (BF16 S -> 0 GDN replay in post!), rollback PLE/cstate if m < K, refresh blk.40 KV!
        uint32_t need_rollback = (m < K) ? 1u : 0u;
        uint32_t need_mtp_kv   = (keep_mtp && (used_fast_draft || m >= 1u)) ? 1u : 0u;
        uint32_t need_gdn_post = e->gdn_bf16 ? 0u : 1u;
        if (e->has_dflash2) {
            // Defer committing the n_emitted accepted rows from b_df_tap into DFlash2 KV ring to start of next draft CB (0 post CB on full accept!)
            e->df_pend_pos0  = pos;
            e->df_pend_count = n_emitted;
        }
        if (e->gdn_bf16) {
            // Defer folding n_emitted rows into b_gdn_S to the start of the NEXT verify pass (0 post GDN CB!)
            id<MTLBuffer> tmp_c = e->b_spec_qkv_conv;
            e->b_spec_qkv_conv = e->b_spec_qkv_conv_alt;
            e->b_spec_qkv_conv_alt = tmp_c;
            id<MTLBuffer> tmp_b = e->b_spec_beta_alpha;
            e->b_spec_beta_alpha = e->b_spec_beta_alpha_alt;
            e->b_spec_beta_alpha_alt = tmp_b;
            e->gdn_tape_pending = n_emitted;
        }
        if (need_rollback) {
            int32_t cur_prev[2] = { engram_ckpt[0], engram_ckpt[1] };
            for (uint32_t t = 0u; t < n_emitted; ++t) {
                cur_prev[0] = cur_prev[1];
                cur_prev[1] = (int32_t)verify_toks[t];
            }
            malm_engram_restore_state(e->engram, cur_prev);
            memcpy(e->b_ple_hist.contents, e->b_ple_hist_ckpt.contents, e->b_ple_hist.length);
            memcpy(e->b_gdn_cstate.contents, e->b_gdn_cstate_ckpt.contents, e->b_gdn_cstate.length);
        }

        if (need_rollback || need_gdn_post || need_mtp_kv) {
            id<MTLCommandBuffer> pcb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            uint32_t replay_p[2] = { n_emitted, 1u };

            if (need_rollback) {
                [penc setComputePipelineState:e->p_ple_conv_inj_b];
                [penc setBuffer:e->b_R        offset:0 atIndex:0];
                [penc setBuffer:e->b_ple_G    offset:0 atIndex:1];
                [penc setBuffer:e->b_ple_Ghat offset:0 atIndex:2];
                [penc setBuffer:e->b_ple_hist offset:0 atIndex:3];
                [penc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
                [penc setBytes:replay_p length:sizeof(replay_p) atIndex:5];
                [penc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (need_rollback || need_gdn_post) {
                uint32_t gdn_idx = 0u;
                for (uint32_t il = 0u; il < MALM_NUM_LAYERS; ++il) {
                    if (((il + 1u) % 4u) == 0u) continue;
                    const MalmTensorRef *L = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];
                    uint64_t qkvz_off   = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 12288ULL * sizeof(float);
                    uint64_t conv_off   = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL  * sizeof(float);
                    uint64_t ba_off     = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL    * sizeof(float);
                    uint64_t cstate_off = (uint64_t)gdn_idx * 3ULL * 8192ULL * sizeof(float);
                    uint64_t S_off      = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(float);

                    if (need_rollback) {
                        [penc setComputePipelineState:e->p_gdn_conv1d_b];
                        [penc setBuffer:e->b_spec_qkvz   offset:qkvz_off atIndex:0];
                        [penc setBuffer:e->b_gdn_cstate  offset:cstate_off atIndex:1];
                        [penc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
                        [penc setBuffer:e->b_qkv_conv    offset:0 atIndex:3];
                        [penc setBytes:replay_p length:sizeof(replay_p) atIndex:4];
                        [penc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }

                    if (need_gdn_post) {
                        [penc setComputePipelineState:e->p_gdn_recur_b];
                        [penc setBuffer:e->b_spec_qkv_conv   offset:conv_off atIndex:0];
                        [penc setBuffer:e->b_spec_beta_alpha offset:ba_off   atIndex:1];
                        [penc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
                        [penc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
                        [penc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
                        [penc setBuffer:e->b_gdn_o offset:0 atIndex:5];
                        [penc setBytes:replay_p length:sizeof(replay_p) atIndex:6];
                        [penc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    gdn_idx++;
                }
            }

            // Refresh blk.40 KV cache for accepted positions using EXACT trunk residuals!
            if (need_mtp_kv) {
                if (used_fast_draft) {
                    if (n_emitted >= 2u && e->p_mtp_embed_hnorm_b != nil) {
                        memcpy(e->b_tokens_in.contents, verify_toks, (size_t)n_emitted * sizeof(uint32_t));
                        encode_mtp_kv_catchup_batch_in_cb(
                            e, penc, n_emitted, pos,
                            e->b_mtp_h_pending, 0ULL,
                            e->b_R, 0ULL
                        );
                    } else {
                        encode_mtp_step_in_cb(e, &pcb, &penc, verify_toks[0], e->b_mtp_h_pending, 0ULL, e->b_mtp_R, 0ULL, pos, 0u);
                    }
                } else if (m >= 2u && e->p_mtp_embed_hnorm_b != nil) {
                    memcpy(e->b_tokens_in.contents, verify_toks + 1u, (size_t)m * sizeof(uint32_t));
                    encode_mtp_kv_catchup_batch_in_cb(
                        e, penc, m, pos + 1u,
                        e->b_R, 0ULL,
                        e->b_R, 8192ULL * sizeof(float)
                    );
                } else {
                    for (uint32_t j = 0u; j < m; ++j) {
                        uint64_t h_off = (uint64_t)j * 8192ULL * sizeof(float);
                        encode_mtp_step_in_cb(e, &pcb, &penc, verify_toks[j + 1u], e->b_R, h_off, e->b_mtp_R, 0ULL, pos + 1u + j, 0u);
                    }
                }
            }

            [penc endEncoding];
            [pcb commit];
            [pcb waitUntilCompleted];
            if (pcb.error) {
                fprintf(stderr, "malm_qwen4: post-verify commit CB error: %s\n", pcb.error.localizedDescription.UTF8String);
                e->gdn_tape_pending = 0u;
                e->live_len = 0u;
                sync_draft_history_reset(e);
                return 0u;
            }
        }
        if (keep_mtp) {
            commit_mtp_row(e);
        }
        if (e->dsp_taps_enabled) {
            dspine2_commit_taps_after_cb(e, 1u, m, n_emitted, pos + n_emitted);
        }

        if (e->live_tokens && pos == e->live_len && pos + n_emitted <= e->max_ctx) {
            memcpy(e->live_tokens + pos, verify_toks, (size_t)n_emitted * sizeof(uint32_t));
            e->live_len = pos + n_emitted;
            sync_draft_history_append(e, pos, n_emitted);
        } else {
            e->live_len = 0u;
            sync_draft_history_reset(e);
        }

        double t_s3 = CFAbsoluteTimeGetCurrent();
        {
            MalmHybridDrafter obs_d = (used_fast_draft == 4u) ? MALM_HYBRID_DRAFT_DFLASH2
                                    : ((used_fast_draft == 0u) ? MALM_HYBRID_DRAFT_MTP : MALM_HYBRID_DRAFT_OTHER);
            malm_hybrid_spec_observe(
                &e->hybrid_spec, obs_d, pos, K, m, n_emitted, (float)((t_s3 - t_s0) * 1e3)
            );
        }
        if (e->env_spec_profile) {
            const char *src_tag = (used_fast_draft == 1u) ? "TOOL_JUMP"
                                : ((used_fast_draft == 2u) ? "SAM"
                                : ((used_fast_draft == 3u) ? "DSPINE2"
                                : ((used_fast_draft == 4u) ? "DFLASH2" : "MTP")));
            fprintf(stderr, "[SPEC pos=%u src=%s K=%u m0=%.2f acc=%u/%u samL=%u rec=%u] draft=%.2fms verify=%.2fms post=%.2fms total=%.2fms (%.1f tok/s)\n",
                    pos, src_tag, K, margin0, m, K, sam_match_len, recycle_added, (t_s1 - t_s0)*1e3, (t_s2 - t_s1)*1e3, (t_s3 - t_s2)*1e3, (t_s3 - t_s0)*1e3,
                    (double)n_emitted / (t_s3 - t_s0));
        }

        return n_emitted;
    }
}

void malm_qwen4_engram_stats(uint64_t eng_handle, uint64_t *hits_out, uint64_t *misses_out) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        malm_engram_stats(e->engram, hits_out, misses_out);
    }
}

void malm_qwen4_mtp_stats(uint64_t eng_handle, uint64_t *drafted_out, uint64_t *accepted_out) {
    if (!eng_handle) {
        if (drafted_out) *drafted_out = 0;
        if (accepted_out) *accepted_out = 0;
        return;
    }
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (drafted_out) *drafted_out = e->mtp_drafted;
        if (accepted_out) *accepted_out = e->mtp_accepted;
    }
}

void malm_qwen4_tool_jump_stats(uint64_t eng_handle, uint64_t *rounds_out, uint64_t *drafted_out, uint64_t *accepted_out) {
    if (!eng_handle) {
        if (rounds_out) *rounds_out = 0;
        if (drafted_out) *drafted_out = 0;
        if (accepted_out) *accepted_out = 0;
        return;
    }
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (rounds_out) *rounds_out = e->tool_jump_rounds;
        if (drafted_out) *drafted_out = e->tool_jump_drafted;
        if (accepted_out) *accepted_out = e->tool_jump_accepted;
    }
}
