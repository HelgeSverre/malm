#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_engine.h"
#include "engram.h"
#include "qsa_splitk.h"
#include "sam_draft.h"
#include "vision.h"
#include "prefix_disk_cache.h"
#include "hybrid_spec.h"
#include "mtp_tree.h"
#include "paged_kv.h"
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mach-o/dyld.h>
#include <mach/mach_time.h>
#include <pthread/qos.h>

static inline int malm_eng_peer_closed(int32_t fd) {
    if (fd < 0) return 0;
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN | POLLRDNORM;
    pfd.revents = 0;
    int rc = poll(&pfd, 1, 0);
    if (rc < 0) return (errno == EINTR) ? 0 : 1;
    if (rc == 0) return 0;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return 1;
    if (pfd.revents & (POLLIN | POLLRDNORM)) {
        char b = 0;
        ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return 1;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
    }
    return 0;
}

static inline void malm_ensure_interactive_qos(void) {
    static _Thread_local int qos_set = 0;
    if (__builtin_expect(!qos_set, 0)) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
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

static inline size_t malm_prefix_max_bytes_limit(void) {
    size_t max_bytes = MALM_PREFIX_MAX_BYTES;
    const char *env_mb = getenv("MALM_CACHE_MAX_MB");
    if (env_mb && atol(env_mb) >= 256) {
        max_bytes = (size_t)atol(env_mb) * 1024ULL * 1024ULL;
    }
    return max_bytes;
}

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
    uint32_t kv_off;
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

typedef struct {
    uint32_t *tokens;           // [max_ctx], allocated lazily on slot activation
    uint32_t  len;
    int32_t   engram_prev[2];
    uint32_t  mtp_ready;
    uint32_t  gdn_pend_cnt;
    uint32_t  gdn_pend_row0;
    float     temperature;
    float     top_p;
    uint32_t  top_k;
    uint64_t  rng_state;
    MalmToolJumpSchema tool_hints;
    uint32_t  sys_prefix_len;
    uint32_t  sys_anchored;
    uint32_t  reserved_end;
    uint32_t  active;
    uint32_t  corrupt;
    uint64_t  mtp_drafted;
    uint64_t  mtp_accepted;
    uint64_t  mtp_rounds;
} MalmSlotState;

typedef MalmPrefixSnapshot MalmPrefixSlot;

typedef struct {
    id<MTLDevice> __unsafe_unretained device;
    id<MTLCommandQueue> __unsafe_unretained queue;
    void *rsets_opaque;
    uint32_t is_resident;
    void *(*set_residency_fn)(void *ctx, uint32_t resident);
    void *rset_bufs_opaque;
    void *rset_shed_opaque;
    void (*set_buf_shed_fn)(void *ctx, void *buf_ptr, uint32_t shed);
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
    id<MTLComputePipelineState> p_hc_combine_rmsnorm;
    id<MTLComputePipelineState> p_ffn_shexp_comb_norm;
    id<MTLComputePipelineState> p_ple_gate_norm;
    id<MTLComputePipelineState> p_ple_conv_inj;
    id<MTLComputePipelineState> p_gdn_conv1d;
    id<MTLComputePipelineState> p_gdn_recur_bf16;
    id<MTLComputePipelineState> p_gdn_gate_norm;
    id<MTLComputePipelineState> p_moe_router;
    id<MTLComputePipelineState> p_moe_gate_up_iq4xs;
    id<MTLComputePipelineState> p_moe_down_q4k;
    id<MTLComputePipelineState> p_shexp_gate_up_q8;
    id<MTLComputePipelineState> p_swiglu;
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
    id<MTLComputePipelineState> p_gemm_q6_k_sg8;
    id<MTLComputePipelineState> p_hc_silu_inj_b;
    id<MTLComputePipelineState> p_hc_down_silu_q8_b;
    id<MTLComputePipelineState> p_hc_collapse_b;
    id<MTLComputePipelineState> p_shexp_gate_up_q8_b;
    id<MTLComputePipelineState> p_hc_rmsnorm_b;
    id<MTLComputePipelineState> p_hc_combine_rmsnorm_b;
    id<MTLComputePipelineState> p_ffn_shexp_comb_norm_b;
    id<MTLComputePipelineState> p_ple_gate_norm_b;
    id<MTLComputePipelineState> p_ple_conv_inj_b;
    id<MTLComputePipelineState> p_gdn_conv1d_b;
    id<MTLComputePipelineState> p_gdn_conv1d_par_b;
    id<MTLComputePipelineState> p_gdn_recur_b_bf16;
    id<MTLComputePipelineState> p_gdn_gate_norm_b;
    id<MTLComputePipelineState> p_moe_router_b;
    id<MTLComputePipelineState> p_moe_gate_up_iq4xs_b;
    id<MTLComputePipelineState> p_moe_down_q4k_b;
    id<MTLComputePipelineState> p_gemm_q5_k_splash_bm32;
    id<MTLComputePipelineState> p_gemm_q8_0_splash_bm32;
    id<MTLComputePipelineState> p_gemm_q6_k_splash_bm32;
    id<MTLComputePipelineState> p_gemm_bf16_splash_bm32;
    id<MTLComputePipelineState> p_gemm_f32_splash_bm32;
    id<MTLComputePipelineState> p_moe_reduce_top8_b;
    id<MTLComputePipelineState> p_argmax1_b;
    id<MTLComputePipelineState> p_argmax2_b;

    id<MTLComputePipelineState> p_mtp_embed_hnorm;
    id<MTLComputePipelineState> p_mtp_embed_hnorm_b;
    id<MTLComputePipelineState> p_moe_gate_up_q5k;
    id<MTLComputePipelineState> p_moe_down_q5k;
    id<MTLComputePipelineState> p_gemv_q4_0_soa;

    id<MTLComputePipelineState> p_qsa_idx_qk_b;
    id<MTLComputePipelineState> p_qsa_idx_pool;
    id<MTLComputePipelineState> p_qsa_idx_score;
    id<MTLComputePipelineState> p_qsa_idx_score_mma;
    id<MTLComputePipelineState> p_qsa_idx_topk512;
    id<MTLComputePipelineState> p_qsa_attn_splitk_red;

    // Q8_0_v2 Quantized QSA KV pipelines (unconditional at all context lengths)
    id<MTLComputePipelineState> p_qsa_qknorm_rope_q8;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_dense_q8;
    id<MTLComputePipelineState> p_qsa_attn_causal_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_sk_q8;
    id<MTLComputePipelineState> p_qsa_attn_causal_gqa8_b_q8;
    id<MTLComputePipelineState> p_qsa_attn_causal_gqa8_sk_q8;

    // 64-TG cooperative fused MoE router pipelines
    id<MTLComputePipelineState> p_moe_router_gemv_b;
    id<MTLComputePipelineState> p_moe_router_gemv_bf16_b;
    id<MTLComputePipelineState> p_moe_router_gemv_q8_b;

    // Certified Two-Stage Exact 248K LM Head pipelines
    id<MTLComputePipelineState> p_repack_q4_0_full;
    id<MTLComputePipelineState> p_gemm_q4_0_b3;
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
    id<MTLBuffer> b_ple_Ghat_spec;  // Dedicated 256 KiB [8, 8192] for spec-verify advance (survives layers 1..39!)
    id<MTLBuffer> b_ple_hist;

    id<MTLBuffer> b_qkvz;
    id<MTLBuffer> b_qkv_conv;
    id<MTLBuffer> b_beta_alpha;
    id<MTLBuffer> b_gdn_o;
    id<MTLBuffer> b_gdn_y;
    id<MTLBuffer> b_gdn_wy_scratch; // 16.25 MiB WY-32 GDN prefill scratch inside scratch_heap
    id<MTLBuffer> b_gdn_S;          // Single 30 MiB BF16 state + lazy deferred tape folding
    id<MTLBuffer> b_gdn_cstate;
    uint32_t gdn_tape_pending;      // 0..MALM_MAX_SPEC_M accepted tokens in *_alt tape awaiting fold into b_gdn_S!
    id<MTLCommandBuffer> pending_post_cb;       // Async post-verify state-advance CB (eliminates DVFS gap!)
    uint32_t             pending_post_uses_tokens_in;
    id<MTLCommandBuffer> pending_warmup_cb;     // Async HTTP DVFS warm-up kick CB (0 extra wired RAM)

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
    id<MTLBuffer> b_K_cache;        // 10 trunk QSA layers (Q8_0_v2 int8_t)
    id<MTLBuffer> b_V_cache;
    id<MTLBuffer> b_K_scales;       // 10 trunk QSA layers (half[max_ctx, 2, 8])
    id<MTLBuffer> b_V_scales;
    id<MTLBuffer> b_mtp_K_cache;    // 1 blk.40 QSA layer (Q8_0_v2 int8_t)
    id<MTLBuffer> b_mtp_V_cache;
    id<MTLBuffer> b_mtp_K_scales;   // 1 blk.40 QSA layer (half[kv_alloc_cap, 2, 8])
    id<MTLBuffer> b_mtp_V_scales;
    uint32_t max_ctx;               // Logical maximum context (e.g. 65536)
    uint32_t kv_alloc_cap;          // Physical allocated KV/indexer-pool capacity (grows lazily 4K->8K->...->64K)
    uint32_t kv_alloc_invalid;      // 1 if KV buffers were dropped and not yet reallocated
    uint32_t test_fail_kv_alloc_cap;// White-box test hook: fail KV resize when new_cap >= this (0 = off)
    uint32_t test_force_post_cb_err;// White-box test hook: simulate failed async pending_post_cb (0 = off)
    uint32_t test_force_df2_commit_err;// White-box test hook: simulate failed dflash2_commit_ctx_sync CB (0 = off)
    uint32_t test_force_prefill_batch_err_once;// White-box test hook: one-shot prefill_batch GPU error (0 = off)
    uint64_t engram_err_seen;       // Monotonic Engram io_errors watermark for detecting failed disk reads
    uint32_t idx_scores_in_heap;    // 1 when b_idx_scores is sub-allocated inside scratch_heap (<=64K)

    // Shared 113 MiB MTLHeapTypePlacement for strictly disjoint sublayer prefill scratch
    id<MTLHeap>   scratch_heap;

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
    void         *metal_ctx_raw;    // Opaque MalmMetalCtx* for toggling slab residency sets
    void       *(*set_slab_residency_fn)(void *ctx, uint32_t resident);
    void        (*set_slab_buf_shed_fn)(void *ctx, void *buf_ptr, uint32_t shed);
    uint32_t      is_resident;      // Atomic 1=pinned, 0=idle-unpinned
    uint32_t      prefill_cb_layers;// Layers per pipelined prefill MTLCommandBuffer (default 4, 0=monolithic)
    uint32_t      use_draft_shortlist;
    uint32_t      use_certified_lm;
    uint32_t      cert_lm_capable;
    uint32_t      cert_lm_shed;
    uint32_t      cert_lm_needs_rebuild;
    uint32_t      prefill_min_kv_tokens;
    uint32_t      mtp_ready;
    uint32_t      last_cb_error;
    uint32_t      last_error_code;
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

    // Native Metal 3.1 Vision Encoder (mmproj-F16.gguf) + 3D Interleaved M-RoPE state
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
    id<MTLComputePipelineState> p_qsa_qknorm_rope_mrope_b_q8;
    id<MTLComputePipelineState> p_qsa_idx_qk_mrope_b;
    id<MTLComputePipelineState> p_qsa_idx_pool_mrope;

    // Cached environment toggles
    int32_t        env_mtp_k_override;   // -1 = unset, >= 0 = cap
    uint32_t       env_mtp_tree;         // MALM_MTP_TREE (default 1 = branching tree, 0 = legacy linear)
    uint32_t       env_spec_profile;
    uint32_t       env_gpu_time;
    uint32_t       env_debug;

    // Native Metal 3.1 DFlash2 Parallel Block Diffusion Drafter
    uint32_t       has_dflash2;
    uint32_t       dflash_slab_idx;
    id<MTLBuffer>  dflash_slab;
    MalmTensorRef  dflash_refs[MALM_DFLASH2_TOTAL_SLOTS];
    uint32_t       df_ring_len;
    uint32_t       df_pend_pos0;
    uint32_t       df_pend_count;
    float          df_alpha_ema;
    float          df_last_pred_accept;
    uint32_t       df_tap_cap;
    uint32_t       df2_shed;
    uint32_t       df_skip_tap_capture;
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
    id<MTLComputePipelineState> p_df_tap_copy;
    id<MTLComputePipelineState> p_df_rmsnorm;
    id<MTLComputePipelineState> p_df_kv_ring;
    id<MTLComputePipelineState> p_df_embed_q5k;
    id<MTLComputePipelineState> p_df_dyn_conv;
    id<MTLComputePipelineState> p_df_qk_rope;
    id<MTLComputePipelineState> p_df_gqa_attn;
    id<MTLComputePipelineState> p_df_topk1;
    id<MTLComputePipelineState> p_df_sel_tree;
    id<MTLBuffer>               b_df_tree_cand;

    // Zero-Extra-RAM Branching Tree Verification (B <= 8)
    uint32_t       tree_verify_active;
    MalmSpecTree   spec_tree;
    MalmTreeMeta   spec_tree_meta;
    id<MTLComputePipelineState> p_ple_conv_inj_tree;
    id<MTLComputePipelineState> p_ple_hist_adv_path;
    id<MTLComputePipelineState> p_gdn_conv1d_tree;
    id<MTLComputePipelineState> p_gdn_conv1d_adv_all30;
    id<MTLComputePipelineState> p_gdn_recur_tree_bf16;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_tree_q8;
    id<MTLComputePipelineState> p_qsa_attn_tree_causal_q8;
    id<MTLComputePipelineState> p_spec_compact_tree_q8;

    // 128K GPU Top-512, Shared-KV Speculative Verify, Exact MMA Sparse Prefill, NVMe Prefix Cache
    id<MTLComputePipelineState> p_qsa_attn_tree_sparse_gqa8_q8;
    id<MTLComputePipelineState> p_qsa_attn_tree_sparse_gqa8_sk_q8;
    id<MTLComputePipelineState> p_qsa_attn_sparse_verify_sh_sk_q8;
    id<MTLComputePipelineState> p_qsa_idx_union_verify;
    id<MTLComputePipelineState> p_qsa_attn_sparse_gqa8_mma_q8;
    MalmDiskCache              *disk_cache;

    // High-occupancy B=2..8 dense decode, 4-bucket worklist MoE prefill,
    // WY-32 GDN + fused HC prefill, DFlash2 Split-K, Hybrid Spec Scheduler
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

    id<MTLComputePipelineState> p_gdn_wy32_prep_hk;
    id<MTLComputePipelineState> p_gdn_recur_wy_bf16;
    id<MTLComputePipelineState> p_hc_up_col_prefill;
    id<MTLComputePipelineState> p_gemm_q8_0_smallm;

    // Sprint U: Expert-Deduplicated Register-Direct sgmatrix MoE for B=2..8 Speculative Verify
    id<MTLComputePipelineState> p_moe_dedup_b8;
    id<MTLComputePipelineState> p_moe_gu_iq4xs_b8_c12;
    id<MTLComputePipelineState> p_moe_gu_iq4xs_b8_sgmat;
    id<MTLComputePipelineState> p_moe_dn_q4k_b8_c12;
    id<MTLComputePipelineState> p_moe_dn_q4k_b8_sgmat;

    id<MTLComputePipelineState> p_df_gqa_attn_v2_sk;
    id<MTLComputePipelineState> p_df_gqa_attn_v2_red;
    id<MTLComputePipelineState> p_df_lm_narrow_fast;

    MalmHybridSpecState         hybrid_spec;

    // Zero-cost snapshot-safe telemetry & cooperative disconnect cancellation
    size_t          prefix_max_bytes;
    uint64_t        df2_rounds;
    uint64_t        mtp_rounds;
    int32_t         cancel_fd;
    uint64_t        stat_prefix_ram_bytes;
    uint64_t        stat_prefix_ram_slots;
    uint64_t        stat_prefix_tokens_saved;
    uint64_t        stat_sam_hits;
    uint64_t        stat_tool_jump_rounds;
    uint64_t        stat_tool_jump_drafted;
    uint64_t        stat_tool_jump_accepted;
    uint64_t        stat_mtp_drafted;
    uint64_t        stat_mtp_accepted;
    uint64_t        stat_df2_rounds;
    uint64_t        stat_mtp_rounds;
    uint64_t        stat_engram_hits;
    uint64_t        stat_engram_misses;
    pthread_mutex_t progress_mu;
    uint32_t        progress_mu_init;
    MalmPrefillProgress progress;

    // Mode C1 Continuous Batching & Unified Paged KV (S = 1..4)
    id<MTLComputePipelineState> p_ple_conv_inject_ms;
    id<MTLComputePipelineState> p_gdn_conv1d_ms;
    id<MTLComputePipelineState> p_gdn_recur_ms_bf16;
    id<MTLComputePipelineState> p_qsa_qknorm_rope_kvstore_ms_q8;
    id<MTLComputePipelineState> p_qsa_idx_qk_store_ms;
    id<MTLComputePipelineState> p_qsa_idx_pool_ms;
    id<MTLComputePipelineState> p_qsa_idx_score_ms;
    id<MTLComputePipelineState> p_qsa_idx_topk512_ms;
    id<MTLComputePipelineState> p_qsa_idx_union_ms;
    id<MTLComputePipelineState> p_ple_hist_adv_ms;
    id<MTLComputePipelineState> p_gdn_conv1d_adv_all30_ms;

    uint32_t        ms_max_slots;
    uint32_t        ms_active;
    uint32_t        ms_post_cb_error; // Shared state is unusable until multislot teardown.
    MalmPagedKVPool ms_pool;
    MalmSlotState   ms_slots[MALM_MS_MAX_SLOTS];

    id<MTLBuffer>   b_ms_page_table;
    id<MTLBuffer>   b_ms_ple_hist;
    id<MTLBuffer>   b_ms_gdn_cstate;
    id<MTLBuffer>   b_ms_gdn_S;
    id<MTLBuffer>   b_ms_idx_k_raw;
    id<MTLBuffer>   b_ms_mtp_h_pending;
    id<MTLBuffer>   b_ms_pool_items;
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

static void free_prefix_slot(MalmPrefixSlot *s) {
    malm_prefix_snapshot_free(s);
}

@implementation MalmQwen4Engine
- (instancetype)init {
    self = [super init];
    if (self) {
        cancel_fd = -1;
        env_mtp_k_override = -1;
        ms_max_slots = MALM_MS_MAX_SLOTS;
    }
    return self;
}

- (void)dealloc {
    if (pending_post_cb) {
        if (pending_post_cb.status < MTLCommandBufferStatusCompleted) {
            [pending_post_cb waitUntilCompleted];
        }
        pending_post_cb = nil;
    }
    if (pending_warmup_cb) {
        if (pending_warmup_cb.status < MTLCommandBufferStatusCompleted) {
            [pending_warmup_cb waitUntilCompleted];
        }
        pending_warmup_cb = nil;
    }
    if (disk_cache) {
        malm_disk_cache_free(disk_cache);
        disk_cache = NULL;
    }
    if (@available(macOS 15.0, *)) {
        if (engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)engine_rset;
            if (queue) [queue removeResidencySet:rset];
            if (__atomic_load_n(&is_resident, __ATOMIC_ACQUIRE)) {
                [rset endResidency];
            }
            engine_rset = nil;
        }
    }
    free(live_tokens);
    for (uint32_t i = 0; i < MALM_MS_MAX_SLOTS; ++i) {
        free(ms_slots[i].tokens);
        ms_slots[i].tokens = NULL;
    }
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
    if (progress_mu_init) {
        pthread_mutex_destroy(&progress_mu);
        progress_mu_init = 0u;
    }
}
@end

static inline void sync_prefix_ram_stats(MalmQwen4Engine *e) {
    uint64_t used_slots = 0u;
    for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
        if (e->prefix_slots[i].len > 0u) used_slots++;
    }
    __atomic_store_n(&e->stat_prefix_ram_bytes, (uint64_t)e->prefix_cache_bytes, __ATOMIC_RELEASE);
    __atomic_store_n(&e->stat_prefix_ram_slots, used_slots, __ATOMIC_RELEASE);
    __atomic_store_n(&e->stat_prefix_tokens_saved, e->prefix_tokens_saved, __ATOMIC_RELEASE);
}

static inline void sync_decode_telemetry_stats(MalmQwen4Engine *e) {
    __atomic_store_n(&e->stat_sam_hits, e->sam_hits, __ATOMIC_RELAXED);
    __atomic_store_n(&e->stat_tool_jump_rounds, e->tool_jump_rounds, __ATOMIC_RELAXED);
    __atomic_store_n(&e->stat_tool_jump_drafted, e->tool_jump_drafted, __ATOMIC_RELAXED);
    __atomic_store_n(&e->stat_tool_jump_accepted, e->tool_jump_accepted, __ATOMIC_RELAXED);
    __atomic_store_n(&e->stat_mtp_drafted, e->mtp_drafted, __ATOMIC_RELAXED);
    __atomic_store_n(&e->stat_mtp_accepted, e->mtp_accepted, __ATOMIC_RELAXED);
    __atomic_store_n(&e->stat_df2_rounds, e->df2_rounds, __ATOMIC_RELAXED);
    __atomic_store_n(&e->stat_mtp_rounds, e->mtp_rounds, __ATOMIC_RELAXED);
}

static inline void sync_engram_telemetry_stats(MalmQwen4Engine *e) {
    if (!e->engram) return;
    uint64_t h = 0u, m = 0u;
    malm_engram_stats(e->engram, &h, &m);
    __atomic_store_n(&e->stat_engram_hits, h, __ATOMIC_RELAXED);
    __atomic_store_n(&e->stat_engram_misses, m, __ATOMIC_RELAXED);
}

static inline void set_prefill_progress(
    MalmQwen4Engine *e,
    uint32_t stage,
    uint32_t cache_source,
    uint32_t prompt_tokens,
    uint32_t cached_tokens,
    double vision_ms
) {
    if (e->progress_mu_init) pthread_mutex_lock(&e->progress_mu);
    e->progress.stage = stage;
    e->progress.cache_source = cache_source;
    e->progress.prompt_tokens = prompt_tokens;
    e->progress.cached_tokens = cached_tokens;
    e->progress.vision_ms = vision_ms;
    if (e->progress_mu_init) pthread_mutex_unlock(&e->progress_mu);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "malm_qwen4: missing Metal function '%s'\n", name.UTF8String);
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&err];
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

#define MALM_SCRATCH_HEAP_MIB 113ULL
#define MALM_SCRATCH_HEAP_BYTES (MALM_SCRATCH_HEAP_MIB * 1024ULL * 1024ULL)

static inline uint32_t engine_kv_cap(const MalmQwen4Engine *e) {
    if (!e || e->kv_alloc_invalid) return 0u;
    return (e->kv_alloc_cap > 0u) ? e->kv_alloc_cap : e->max_ctx;
}

static inline uint32_t engine_idx_pool_blocks(uint32_t cap) {
    return cap >> 2;
}

static inline int malm_qwen4_kv_buffers_present(const MalmQwen4Engine *e) {
    return (e && !e->kv_alloc_invalid &&
            e->b_K_cache && e->b_V_cache && e->b_K_scales && e->b_V_scales &&
            e->b_mtp_K_cache && e->b_mtp_V_cache && e->b_mtp_K_scales && e->b_mtp_V_scales &&
            (!e->has_indexer || e->b_idx_k_pool_cache)) ? 1 : 0;
}

static inline uint32_t malm_initial_kv_cap(uint32_t max_ctx) {
    // Start lean at 4K KV (49.5 MiB) for short chats, growing granularly on demand and
    // shrinking back to 4K on idle or when switching back to a short prompt!
    uint32_t cap = (max_ctx > 4096u) ? 4096u : max_ctx;
    if (cap > 2051u && (cap & 31u) != 0u) {
        cap = (cap + 31u) & ~31u;
        if (cap > max_ctx) cap = max_ctx;
    }
    return cap;
}

static inline uint32_t malm_kv_cap_for_tokens(uint32_t max_ctx, uint32_t needed_tokens) {
    uint32_t init_cap = malm_initial_kv_cap(max_ctx);
    if (needed_tokens <= init_cap) return init_cap;
    if (needed_tokens >= max_ctx) return max_ctx;
    uint32_t cap = init_cap;
    if (needed_tokens <= 8192u && 8192u <= max_ctx) {
        cap = 8192u;
    } else {
        // 8K-granular tiers above 8K: 16K, 24K, 32K, 40K, 48K, 56K, 64K...
        // Every tier is a multiple of 8192 (so max_b = cap >> 2 is MMA-aligned!).
        cap = ((needed_tokens + 8191u) / 8192u) * 8192u;
        if (cap < 16384u) cap = 16384u;
        if (cap > max_ctx) cap = max_ctx;
    }
    if (cap > 2051u && (cap & 31u) != 0u) {
        cap = (cap + 31u) & ~31u;
        if (cap > max_ctx) cap = max_ctx;
    }
    return cap;
}

static inline int malm_qwen4_is_tight_gpu_budget(const MalmQwen4Engine *e) {
    if (!e || !e->device) return 1;
    // 32 GB Apple Silicon reports recommendedMaxWorkingSetSize == 21,845 MiB (<= 24 GiB).
    return ((uint64_t)e->device.recommendedMaxWorkingSetSize <= (24ULL * 1024ULL * 1024ULL * 1024ULL)) ? 1 : 0;
}

static int  dflash2_set_shed_buffers(MalmQwen4Engine *e, uint32_t shed);
static int  dflash2_set_tap_rows(MalmQwen4Engine *e, uint32_t target_rows);
static uint32_t flush_pending_post_cb(MalmQwen4Engine *e);
static void flush_pending_warmup_cb(MalmQwen4Engine *e);
static uint32_t ms_active_slot_count(const MalmQwen4Engine *e);
static void ms_force_exit_for_solo(MalmQwen4Engine *e);
static void sync_draft_history_reset(MalmQwen4Engine *e);

static inline int malm_ref_present(MalmTensorRef r) {
    return (r.elem_type != 0u || r.offset != 0ULL || r.slab_idx != 0u) ? 1 : 0;
}

static inline void engine_reset_router_scratch(MalmQwen4Engine *e) {
    if (e && e->b_router_scratch && e->b_router_scratch.contents) {
        memset(e->b_router_scratch.contents, 0, e->b_router_scratch.length);
    }
}

static inline void engine_invalidate_solo_metadata(MalmQwen4Engine *e) {
    if (!e) return;
    e->live_len = 0u;
    e->live_img_sig = 0u;
    e->rope_pos_delta = 0;
    e->mrope_active = 0u;
    e->mtp_ready = 0u;
    e->gdn_tape_pending = 0u;
    e->df_ring_len = 0u;
    e->df_pend_count = 0u;
    e->df_pend_pos0 = 0u;
    sync_draft_history_reset(e);
    engine_reset_router_scratch(e);
}

static inline id<MTLBuffer> heap_buf(id<MTLHeap> heap, size_t off_bytes, size_t len_bytes) {
    return [heap newBufferWithLength:len_bytes options:MTLResourceStorageModeShared offset:off_bytes];
}

// Allocate ONE shared 113 MiB MTLHeapTypePlacement and alias strictly disjoint phase buffers:
//   Phase 1 (PLE, between L0->L1):        b_ple_K[0..32) b_ple_V[32..40) b_ple_G[40..72) b_ple_Ghat[72..104)
//   Phase 2 (HC Mix):                     b_xhat[0..32) b_hc_g[32..64) b_hc_u[64..65.1) b_hc_lo[66..67)
//   Phase 3 (GDN):                        b_qkvz[0..48) b_qkv_conv[48..80) b_gdn_o[80..96)
//                                         b_gdn_wy_scratch[96..112.25) b_beta_alpha[112.5..112.75)
//                                         b_gdn_y[48..64) (after b_qkv_conv dies)
//   Phase 4 (QSA):                        b_Q_full[0..32) b_K_raw[32..34) b_V_raw[34..36)
//                                         b_idx_q_raw[36..38) b_idx_k_raw_tmp[38..38.5)
//                                         b_Q_rot[64..80) b_G_attn[80..96) b_idx_q_rot[96..98)
//                                         b_idx_scores[0..64) (<=64K, after Q_full/K/V die)
//                                         b_idx_sel_pos[96..104.04) b_idx_sel_len[104.5..104.51) (after idx_q_rot dies)
//                                         b_attn_o[0..16) b_attn_part_o[16..20) b_attn_part_ml[20..20.04) (after idx_scores dies)
//   Phase 5 (MoE + ShExp):                b_moe_h_down[0..64) b_moe_h[64..80) b_shexp_y[80..88)
//                                         b_shexp_g[88..90) b_shexp_u[90..92) b_shexp_h[92..94)
//                                         b_router_logits[94..95) b_moe_exp_pairs[95..96)
//                                         b_top_ids[96..96.04) b_top_w[96.5..96.54)
//                                         (b_shexp_y[80..88) is disjoint from b_xhat[0..32) in ffn_shexp_comb_norm!)
//   Phase 6 (blk.40 MTP catchup):         b_mtp_eh_cat[0..64) (runs after trunk finishes)
//   Phase 7 (DFlash2 ctx KV commit):      b_df_hc0[0..8) b_df_hc[8..16) b_df_kraw[16..17) b_df_vraw[17..18)
//   Phase 8 (Spec-verify B<=8 only):      b_spec_qkvz[20.5..31.75) (all B<=8 phase bufs end <=20.06 MiB or start >=32 MiB!)
//   Sublayer output (end of GDN/QSA/MoE): b_sub_out[105..113) (disjoint from all sublayer outputs & b_xhat/b_shexp_y!)
static int malm_init_scratch_heap(MalmQwen4Engine *e) {
    const size_t MB = (size_t)MALM_MAX_BATCH;
    const size_t kMiB = 1024ULL * 1024ULL;
    const size_t kKiB = 1024ULL;

    _Static_assert(MALM_MAX_BATCH == 1024u, "Scratch heap layout assumes MALM_MAX_BATCH == 1024");
    _Static_assert(MALM_QSA_PARTIAL_SLOTS * 16u * 256u * sizeof(float) <= 4ULL * 1024ULL * 1024ULL, "attn_part_o fits 4 MiB");
    _Static_assert(MALM_QSA_PARTIAL_SLOTS * 16u * 2u * sizeof(float) <= 64ULL * 1024ULL, "attn_part_ml fits 64 KiB");
    _Static_assert(MALM_MAX_BATCH * MALM_QSA_MAX_SEL * sizeof(uint32_t) <= 8500ULL * 1024ULL, "idx_sel_pos fits 8.5 MiB");
    _Static_assert(16384ULL * MALM_MAX_BATCH * sizeof(float) == 64ULL * 1024ULL * 1024ULL, "idx_scores 64K == 64 MiB");
    _Static_assert(30ULL * MALM_MAX_SPEC_M * 12288ULL * sizeof(float) <= 11ULL * 1024ULL * 1024ULL + 512ULL * 1024ULL, "b_spec_qkvz fits [20.5..32) MiB");

    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.storageMode = MTLStorageModeShared;
    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
    hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
    hd.size = MALM_SCRATCH_HEAP_BYTES;

    id<MTLHeap> heap = [e->device newHeapWithDescriptor:hd];
    if (!heap) {
        fprintf(stderr, "malm_qwen4: failed to create %llu MiB placement scratch heap\n",
                (unsigned long long)MALM_SCRATCH_HEAP_MIB);
        return 0;
    }
    e->scratch_heap = heap;

    // Phase 1: PLE
    e->b_ple_K          = heap_buf(heap,  0ULL * kMiB, MB * 8192ULL * sizeof(float));
    e->b_ple_V          = heap_buf(heap, 32ULL * kMiB, MB * 2048ULL * sizeof(float));
    e->b_ple_G          = heap_buf(heap, 40ULL * kMiB, MB * 8192ULL * sizeof(float));
    e->b_ple_Ghat       = heap_buf(heap, 72ULL * kMiB, MB * 8192ULL * sizeof(float));

    // Phase 2: HC Mix
    e->b_xhat           = heap_buf(heap,  0ULL * kMiB, MB * 8192ULL * sizeof(float));
    e->b_hc_g           = heap_buf(heap, 32ULL * kMiB, MB * 8192ULL * sizeof(float));
    e->b_hc_u           = heap_buf(heap, 64ULL * kMiB, MB * 260ULL  * sizeof(float));
    e->b_hc_lo          = heap_buf(heap, 66ULL * kMiB, MB * 256ULL  * sizeof(float));

    // Phase 3: GDN
    // WY-32 scratch exact size at B=1024 (N_c=32): 16.25 MiB = 17,039,360 B
    const size_t wy_bytes = 17039360ULL;
    e->b_qkvz           = heap_buf(heap,  0ULL * kMiB, MB * 12288ULL * sizeof(float));
    e->b_qkv_conv       = heap_buf(heap, 48ULL * kMiB, MB * 8192ULL  * sizeof(float));
    e->b_gdn_o          = heap_buf(heap, 80ULL * kMiB, MB * 4096ULL  * sizeof(float));
    e->b_gdn_wy_scratch = heap_buf(heap, 96ULL * kMiB, wy_bytes);
    e->b_beta_alpha     = heap_buf(heap, 112ULL * kMiB + 512ULL * kKiB, MB * 64ULL * sizeof(float));
    e->b_gdn_y          = heap_buf(heap, 48ULL * kMiB, MB * 4096ULL  * sizeof(float));

    // Phase 4: QSA
    e->b_Q_full         = heap_buf(heap,  0ULL * kMiB, MB * 8192ULL * sizeof(float));
    e->b_K_raw          = heap_buf(heap, 32ULL * kMiB, MB * 512ULL  * sizeof(float));
    e->b_V_raw          = heap_buf(heap, 34ULL * kMiB, MB * 512ULL  * sizeof(float));
    e->b_idx_q_raw      = heap_buf(heap, 36ULL * kMiB, MB * 512ULL  * sizeof(float));
    e->b_idx_k_raw_tmp  = heap_buf(heap, 38ULL * kMiB, MB * 128ULL  * sizeof(float));
    e->b_Q_rot          = heap_buf(heap, 64ULL * kMiB, MB * 4096ULL * sizeof(float));
    e->b_G_attn         = heap_buf(heap, 80ULL * kMiB, MB * 4096ULL * sizeof(float));
    e->b_idx_q_rot      = heap_buf(heap, 96ULL * kMiB, MB * 512ULL  * sizeof(float));
    e->b_idx_scores     = heap_buf(heap,  0ULL * kMiB, 64ULL * kMiB);
    e->idx_scores_in_heap = 1u;
    e->b_idx_sel_pos    = heap_buf(heap, 96ULL * kMiB, MB * MALM_QSA_MAX_SEL * sizeof(uint32_t));
    e->b_idx_sel_len    = heap_buf(heap, 104ULL * kMiB + 512ULL * kKiB, MB * sizeof(uint32_t));
    e->b_attn_o         = heap_buf(heap,  0ULL * kMiB, MB * 4096ULL * sizeof(float));
    e->b_attn_part_o    = heap_buf(heap, 16ULL * kMiB, (size_t)MALM_QSA_PARTIAL_SLOTS * 16ULL * 256ULL * sizeof(float));
    e->b_attn_part_ml   = heap_buf(heap, 20ULL * kMiB, (size_t)MALM_QSA_PARTIAL_SLOTS * 16ULL * 2ULL * sizeof(float));

    // Phase 5: MoE + Shared Expert
    e->b_moe_h_down     = heap_buf(heap,  0ULL * kMiB, MB * 8ULL * 2048ULL * sizeof(float));
    e->b_moe_h          = heap_buf(heap, 64ULL * kMiB, MB * 8ULL * 512ULL  * sizeof(float));
    e->b_shexp_y        = heap_buf(heap, 80ULL * kMiB, MB * 2048ULL * sizeof(float));
    e->b_shexp_g        = heap_buf(heap, 88ULL * kMiB, MB * 512ULL  * sizeof(float));
    e->b_shexp_u        = heap_buf(heap, 90ULL * kMiB, MB * 512ULL  * sizeof(float));
    e->b_shexp_h        = heap_buf(heap, 92ULL * kMiB, MB * 512ULL  * sizeof(float));
    e->b_router_logits  = heap_buf(heap, 94ULL * kMiB, MB * 256ULL  * sizeof(float));
    e->b_moe_exp_pairs  = heap_buf(heap, 95ULL * kMiB, 256ULL * MB  * sizeof(uint32_t));
    e->b_top_ids        = heap_buf(heap, 96ULL * kMiB, MB * 8ULL * sizeof(uint32_t));
    e->b_top_w          = heap_buf(heap, 96ULL * kMiB + 512ULL * kKiB, MB * 8ULL * sizeof(float));

    // Phase 6: blk.40 MTP eh_cat
    e->b_mtp_eh_cat     = e->b_moe_h_down;

    // Phase 8: Spec-verify replay qkvz (B <= 8 only, strictly disjoint from all B <= 8 buffers!)
    e->b_spec_qkvz      = heap_buf(heap, 20ULL * kMiB + 512ULL * kKiB, 30ULL * MALM_MAX_SPEC_M * 12288ULL * sizeof(float));

    // Shared sublayer output tail
    e->b_sub_out        = heap_buf(heap, 105ULL * kMiB, MB * 2048ULL * sizeof(float));

    if (!e->b_ple_K || !e->b_ple_V || !e->b_ple_G || !e->b_ple_Ghat ||
        !e->b_xhat || !e->b_hc_g || !e->b_hc_u || !e->b_hc_lo ||
        !e->b_qkvz || !e->b_qkv_conv || !e->b_gdn_o || !e->b_gdn_wy_scratch || !e->b_beta_alpha || !e->b_gdn_y ||
        !e->b_Q_full || !e->b_K_raw || !e->b_V_raw || !e->b_idx_q_raw || !e->b_idx_k_raw_tmp ||
        !e->b_Q_rot || !e->b_G_attn || !e->b_idx_q_rot || !e->b_idx_scores ||
        !e->b_idx_sel_pos || !e->b_idx_sel_len || !e->b_attn_o || !e->b_attn_part_o || !e->b_attn_part_ml ||
        !e->b_moe_h_down || !e->b_moe_h || !e->b_shexp_y || !e->b_shexp_g || !e->b_shexp_u ||
        !e->b_shexp_h || !e->b_router_logits || !e->b_moe_exp_pairs || !e->b_top_ids || !e->b_top_w ||
        !e->b_spec_qkvz || !e->b_sub_out) {
        fprintf(stderr, "malm_qwen4: placement heap sub-buffer allocation failed\n");
        return 0;
    }
    return 1;
}

static int malm_qwen4_ensure_vision_scratch(MalmQwen4Engine *e) {
    if (!e) return 0;
    if (e->b_img_embd && e->b_img_is_img && e->b_mrope_pos && e->b_mrope_blk_pos) return 1;
    id<MTLBuffer> b_emb = e->b_img_embd      ? e->b_img_embd      : alloc_shared(e->device, (size_t)MALM_MAX_BATCH * 2048ULL * sizeof(float));
    id<MTLBuffer> b_flg = e->b_img_is_img    ? e->b_img_is_img    : alloc_shared(e->device, (size_t)MALM_MAX_BATCH * sizeof(uint8_t));
    id<MTLBuffer> b_pos = e->b_mrope_pos     ? e->b_mrope_pos     : alloc_shared(e->device, (size_t)MALM_MAX_BATCH * 4ULL * sizeof(int32_t));
    id<MTLBuffer> b_blk = e->b_mrope_blk_pos ? e->b_mrope_blk_pos : alloc_shared(e->device, (size_t)(MALM_MAX_BATCH / 4u + 2u) * 4ULL * sizeof(int32_t));
    if (!b_emb || !b_flg || !b_pos || !b_blk) return 0;
    e->b_img_embd = b_emb;
    e->b_img_is_img = b_flg;
    e->b_mrope_pos = b_pos;
    e->b_mrope_blk_pos = b_blk;
    if (@available(macOS 15.0, *)) {
        if (e->engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            [rset addAllocation:b_emb];
            [rset addAllocation:b_flg];
            [rset addAllocation:b_pos];
            [rset addAllocation:b_blk];
            [rset commit];
            if (__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE)) {
                [rset requestResidency];
            }
        }
    }
    return 1;
}

// Build (or rebuild after purge or shrinking from >24K) the 273.8 MiB Q4_0 SoA certified LM head sketch.
static int malm_qwen4_build_cert_lm_sketch(MalmQwen4Engine *e, id<MTLCommandQueue> q) {
    if (!e || !e->cert_lm_capable || !e->device || !q) return 0;
    if (e->b_draft_lm_qs && e->b_draft_lm_sc && e->b_lm_sketch_err &&
        e->use_certified_lm && !e->cert_lm_needs_rebuild) {
        e->cert_lm_shed = 0u;
        e->use_draft_shortlist = e->has_mtp ? 1u : 0u;
        return 1;
    }

    int newly_alloc_cert_ctrl = (!e->b_cert_xnorm || !e->b_cert_lb_val || !e->b_cert_lb_idx ||
                               !e->b_cert_surv_cnt || !e->b_cert_surv_ids || !e->b_cert_surv_val ||
                               !e->b_cert_indirect) ? 1 : 0;
    id<MTLBuffer> cx  = e->b_cert_xnorm    ? e->b_cert_xnorm    : alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(float));
    id<MTLBuffer> clv = e->b_cert_lb_val   ? e->b_cert_lb_val   : alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(float));
    id<MTLBuffer> cli = e->b_cert_lb_idx   ? e->b_cert_lb_idx   : alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));
    id<MTLBuffer> csc = e->b_cert_surv_cnt ? e->b_cert_surv_cnt : alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));
    id<MTLBuffer> csi = e->b_cert_surv_ids ? e->b_cert_surv_ids : alloc_shared(e->device, (size_t)MALM_MAX_SPEC_M * MALM_CERT_SURV_CAP * sizeof(uint32_t));
    id<MTLBuffer> csv = e->b_cert_surv_val ? e->b_cert_surv_val : alloc_shared(e->device, (size_t)MALM_MAX_SPEC_M * MALM_CERT_SURV_CAP * sizeof(float));
    id<MTLBuffer> cin = e->b_cert_indirect ? e->b_cert_indirect : alloc_shared(e->device, 8ULL * sizeof(uint32_t));

    int newly_alloc_sketch = (!e->b_draft_lm_qs || !e->b_draft_lm_sc || !e->b_lm_sketch_err) ? 1 : 0;
    id<MTLBuffer> qs  = e->b_draft_lm_qs   ? e->b_draft_lm_qs   : alloc_shared(e->device, (size_t)MALM_FULL_VOCAB * 64ULL * 16ULL);
    id<MTLBuffer> sc  = e->b_draft_lm_sc   ? e->b_draft_lm_sc   : alloc_shared(e->device, (size_t)MALM_FULL_VOCAB * 64ULL * sizeof(uint16_t));
    id<MTLBuffer> err = e->b_lm_sketch_err ? e->b_lm_sketch_err : alloc_shared(e->device, (size_t)MALM_FULL_VOCAB * sizeof(float));

    if (!qs || !sc || !err || !cx || !clv || !cli || !csc || !csi || !csv || !cin) {
        fprintf(stderr, "malm_qwen4: certified 248K sketch alloc failed; falling back to full Q6_K LM head\n");
        if (@available(macOS 15.0, *)) {
            if (e->engine_rset) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                id<MTLBuffer> drop[] = { e->b_draft_lm_qs, e->b_draft_lm_sc, e->b_lm_sketch_err };
                for (size_t i = 0; i < sizeof(drop) / sizeof(drop[0]); ++i) {
                    if (drop[i]) [rset removeAllocation:drop[i]];
                }
                [rset commit];
            }
        }
        e->b_draft_lm_qs = nil; e->b_draft_lm_sc = nil; e->b_lm_sketch_err = nil;
        e->use_certified_lm = 0u;
        e->use_draft_shortlist = 0u;
        e->cert_lm_needs_rebuild = 1u;
        return 0;
    }

    uint32_t cfg[4] = { MALM_FULL_VOCAB, 0u, 0u, 0u };
    id<MTLCommandBuffer> rcb = [q commandBuffer];
    id<MTLComputeCommandEncoder> renc = rcb ? [rcb computeCommandEncoder] : nil;
    if (!rcb || !renc) {
        fprintf(stderr, "malm_qwen4: certified 248K sketch CB alloc failed; falling back to full Q6_K LM head\n");
        e->use_certified_lm = 0u;
        e->use_draft_shortlist = 0u;
        e->cert_lm_needs_rebuild = 1u;
        return 0;
    }
    [renc setComputePipelineState:e->p_repack_q4_0_full];
    [renc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:0];
    [renc setBuffer:qs  offset:0 atIndex:1];
    [renc setBuffer:sc  offset:0 atIndex:2];
    [renc setBuffer:err offset:0 atIndex:3];
    [renc setBytes:cfg length:sizeof(cfg) atIndex:4];
    [renc dispatchThreadgroups:MTLSizeMake(MALM_FULL_VOCAB, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [renc endEncoding];
    [rcb commit];
    [rcb waitUntilCompleted];
    uint32_t nonzero_sc = 0u;
    const uint16_t *sc_ptr = (const uint16_t *)sc.contents;
    for (uint32_t i = 0u; i < 256u; ++i) {
        if (sc_ptr[i] != 0u) { nonzero_sc = 1u; break; }
    }
    if (rcb.error || !nonzero_sc) {
        fprintf(stderr, "malm_qwen4: certified 248K sketch repack failed (%s); falling back to full Q6_K LM head\n",
                rcb.error ? rcb.error.localizedDescription.UTF8String : "all-zero scales");
        if (@available(macOS 15.0, *)) {
            if (e->engine_rset) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                id<MTLBuffer> drop[] = { e->b_draft_lm_qs, e->b_draft_lm_sc, e->b_lm_sketch_err };
                for (size_t i = 0; i < sizeof(drop) / sizeof(drop[0]); ++i) {
                    if (drop[i]) [rset removeAllocation:drop[i]];
                }
                [rset commit];
            }
        }
        e->b_draft_lm_qs = nil; e->b_draft_lm_sc = nil; e->b_lm_sketch_err = nil;
        e->use_certified_lm = 0u;
        e->use_draft_shortlist = 0u;
        e->cert_lm_needs_rebuild = 1u;
        return 0;
    }

    e->b_cert_xnorm    = cx;
    e->b_cert_lb_val   = clv;
    e->b_cert_lb_idx   = cli;
    e->b_cert_surv_cnt = csc;
    e->b_cert_surv_ids = csi;
    e->b_cert_surv_val = csv;
    e->b_cert_indirect = cin;
    e->b_draft_lm_qs   = qs;
    e->b_draft_lm_sc   = sc;
    e->b_lm_sketch_err = err;
    e->use_certified_lm = 1u;
    e->use_draft_shortlist = e->has_mtp ? 1u : 0u;
    e->cert_lm_shed = 0u;
    e->cert_lm_needs_rebuild = 0u;

    if ((newly_alloc_sketch || newly_alloc_cert_ctrl) && e->engine_rset) {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            id<MTLBuffer> add[] = {
                newly_alloc_sketch ? qs  : nil,
                newly_alloc_sketch ? sc  : nil,
                newly_alloc_sketch ? err : nil,
                newly_alloc_cert_ctrl ? e->b_cert_xnorm    : nil,
                newly_alloc_cert_ctrl ? e->b_cert_lb_val   : nil,
                newly_alloc_cert_ctrl ? e->b_cert_lb_idx   : nil,
                newly_alloc_cert_ctrl ? e->b_cert_surv_cnt : nil,
                newly_alloc_cert_ctrl ? e->b_cert_surv_ids : nil,
                newly_alloc_cert_ctrl ? e->b_cert_surv_val : nil,
                newly_alloc_cert_ctrl ? e->b_cert_indirect : nil
            };
            for (size_t i = 0; i < sizeof(add) / sizeof(add[0]); ++i) {
                if (add[i]) [rset addAllocation:add[i]];
            }
            [rset commit];
            if (__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE)) {
                [rset requestResidency];
            }
        }
    }
    return 1;
}

static void ms_flush_pending_gdn_tapes(MalmQwen4Engine *e, uint32_t slot_mask);
static void ms_teardown_buffers(MalmQwen4Engine *e);
static uint32_t ms_active_slot_count(const MalmQwen4Engine *e);
static void ms_force_reset_all(MalmQwen4Engine *e);

// Mark ~208 MiB of dead scratch MTLPurgeableStateEmpty and 274 MiB CertLM MTLPurgeableStateVolatile
// while idle so macOS NEVER swaps dead GPU scratch to SSD (eliminates ~1.4s swap-in wake stalls!).
static void malm_qwen4_mark_idle_purgeable(MalmQwen4Engine *e) {
    if (!e) return;
    if (e->scratch_heap) {
        [e->scratch_heap setPurgeableState:MTLPurgeableStateEmpty];
    }
    id<MTLBuffer> dead_scratch[] = {
        e->b_R, e->b_cur, e->b_emb_ple, e->b_emb_ple_alt, e->b_logits,
        e->b_arg_val, e->b_arg_idx, e->b_out_tok,
        e->b_df_tap, e->b_df_logits,
        e->b_spec_qkv_conv, e->b_spec_qkv_conv_alt,
        e->b_spec_beta_alpha, e->b_spec_beta_alpha_alt,
        e->b_ple_Ghat_spec,
        e->b_cert_surv_ids, e->b_cert_surv_val,
        e->b_ms_pool_items
    };
    for (size_t i = 0; i < sizeof(dead_scratch) / sizeof(dead_scratch[0]); ++i) {
        if (dead_scratch[i]) [dead_scratch[i] setPurgeableState:MTLPurgeableStateEmpty];
    }
    // Regenerable CertLM Q4_0 sketch (273.8 MiB): Volatile avoids swap writes and stays 0ms warm
    // when RAM is free, or gets discarded cleanly and repacked on GPU in 12 ms under pressure!
    id<MTLBuffer> cert_bufs[] = { e->b_draft_lm_qs, e->b_draft_lm_sc, e->b_lm_sketch_err };
    for (size_t i = 0; i < sizeof(cert_bufs) / sizeof(cert_bufs[0]); ++i) {
        if (cert_bufs[i]) [cert_bufs[i] setPurgeableState:MTLPurgeableStateVolatile];
    }
    // When no live KV session is held (e.g. startup or after >4K shrink-back), discard live state too!
    if (e->live_len == 0u && ms_active_slot_count(e) == 0u) {
        id<MTLBuffer> state_bufs[] = {
            e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
            e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
            e->b_idx_k_raw_cache, e->b_idx_k_pool_cache,
            e->b_gdn_S, e->b_gdn_cstate, e->b_ple_hist,
            e->b_df_K_ring, e->b_df_V_ring,
            e->b_ms_page_table, e->b_ms_ple_hist, e->b_ms_gdn_cstate,
            e->b_ms_gdn_S, e->b_ms_idx_k_raw, e->b_ms_mtp_h_pending
        };
        for (size_t i = 0; i < sizeof(state_bufs) / sizeof(state_bufs[0]); ++i) {
            if (state_bufs[i]) [state_bufs[i] setPurgeableState:MTLPurgeableStateEmpty];
        }
    }
}

static void malm_qwen4_restore_nonvolatile(MalmQwen4Engine *e) {
    if (!e) return;
    if (e->scratch_heap) {
        [e->scratch_heap setPurgeableState:MTLPurgeableStateNonVolatile];
    }
    id<MTLBuffer> restore_bufs[] = {
        e->b_R, e->b_cur, e->b_emb_ple, e->b_emb_ple_alt, e->b_logits,
        e->b_arg_val, e->b_arg_idx, e->b_out_tok,
        e->b_df_tap, e->b_df_logits,
        e->b_spec_qkv_conv, e->b_spec_qkv_conv_alt,
        e->b_spec_beta_alpha, e->b_spec_beta_alpha_alt,
        e->b_ple_Ghat_spec,
        e->b_cert_surv_ids, e->b_cert_surv_val,
        e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
        e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
        e->b_idx_k_raw_cache, e->b_idx_k_pool_cache,
        e->b_gdn_S, e->b_gdn_cstate, e->b_ple_hist,
        e->b_df_K_ring, e->b_df_V_ring,
        e->b_ms_page_table, e->b_ms_ple_hist, e->b_ms_gdn_cstate,
        e->b_ms_gdn_S, e->b_ms_idx_k_raw, e->b_ms_mtp_h_pending, e->b_ms_pool_items
    };
    for (size_t i = 0; i < sizeof(restore_bufs) / sizeof(restore_bufs[0]); ++i) {
        if (!restore_bufs[i]) continue;
        MTLPurgeableState st = [restore_bufs[i] setPurgeableState:MTLPurgeableStateNonVolatile];
        if (st == MTLPurgeableStateEmpty &&
            (restore_bufs[i] == e->b_gdn_S || restore_bufs[i] == e->b_gdn_cstate ||
             restore_bufs[i] == e->b_ple_hist || restore_bufs[i] == e->b_mtp_h_pending)) {
            if (restore_bufs[i].contents) {
                memset(restore_bufs[i].contents, 0, restore_bufs[i].length);
            }
        }
    }
    if (e->cert_lm_capable && !e->cert_lm_shed && e->b_draft_lm_qs && e->b_draft_lm_sc && e->b_lm_sketch_err) {
        MTLPurgeableState s1 = [e->b_draft_lm_qs   setPurgeableState:MTLPurgeableStateNonVolatile];
        MTLPurgeableState s2 = [e->b_draft_lm_sc   setPurgeableState:MTLPurgeableStateNonVolatile];
        MTLPurgeableState s3 = [e->b_lm_sketch_err setPurgeableState:MTLPurgeableStateNonVolatile];
        if (s1 == MTLPurgeableStateEmpty || s2 == MTLPurgeableStateEmpty || s3 == MTLPurgeableStateEmpty) {
            e->cert_lm_needs_rebuild = 1u;
            e->use_certified_lm = 0u;
            e->use_draft_shortlist = 0u;
        }
    }
}

static void malm_qwen4_set_df2_shed(MalmQwen4Engine *e, uint32_t shed) {
    if (!e || !e->has_dflash2) return;
    uint32_t want = shed ? 1u : 0u;
    if (__atomic_load_n(&e->df2_shed, __ATOMIC_RELAXED) == want) return;
    if (!dflash2_set_shed_buffers(e, want)) {
        if (!want) {
            if (e->set_slab_buf_shed_fn && e->dflash_slab) {
                e->set_slab_buf_shed_fn(e->metal_ctx_raw, (__bridge void *)e->dflash_slab, 1u);
            }
            __atomic_store_n(&e->df2_shed, 1u, __ATOMIC_RELEASE);
        }
        return;
    }
    if (e->set_slab_buf_shed_fn && e->dflash_slab) {
        e->set_slab_buf_shed_fn(e->metal_ctx_raw, (__bridge void *)e->dflash_slab, want);
    }
    __atomic_store_n(&e->df2_shed, want, __ATOMIC_RELEASE);
}

static void malm_qwen4_set_cert_lm_shed(MalmQwen4Engine *e, uint32_t shed, uint32_t defer_rebuild) {
    if (!e || !e->cert_lm_capable) return;
    uint32_t want = shed ? 1u : 0u;
    if (want) {
        if (e->cert_lm_shed && !e->b_draft_lm_qs) return;
        @autoreleasepool {
            if (@available(macOS 15.0, *)) {
                if (e->engine_rset) {
                    id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                    id<MTLBuffer> drop[] = { e->b_draft_lm_qs, e->b_draft_lm_sc, e->b_lm_sketch_err };
                    for (size_t i = 0; i < sizeof(drop) / sizeof(drop[0]); ++i) {
                        if (drop[i]) [rset removeAllocation:drop[i]];
                    }
                    [rset commit];
                }
            }
            e->b_draft_lm_qs   = nil;
            e->b_draft_lm_sc   = nil;
            e->b_lm_sketch_err = nil;
        }
        e->use_certified_lm = 0u;
        e->use_draft_shortlist = 0u;
        e->cert_lm_shed = 1u;
        e->cert_lm_needs_rebuild = 0u;
    } else {
        if (!e->cert_lm_shed && !e->cert_lm_needs_rebuild && e->b_draft_lm_qs) return;
        e->cert_lm_shed = 0u;
        if (defer_rebuild || !__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE) || !e->queue) {
            e->cert_lm_needs_rebuild = 1u;
        } else {
            (void)malm_qwen4_build_cert_lm_sketch(e, e->queue);
        }
    }
}

// Resize KV + scale + indexer pool buffers up OR down (4K <-> 8K <-> 16K <-> 24K <-> 32K <-> ... <-> 64K).
// Sheds DFlash2 (>8K, -224 MiB) and CertLM Q4_0 sketch (>24K on <=24 GiB working-set Macs, -274 MiB)
// BEFORE allocating larger KV, and restores them AFTER shrinking back so active wired RAM stays safely
// below the 21,845 MiB IOGPU cap across EVERY context tier!
static int malm_qwen4_resize_kv_cap_inner(
    MalmQwen4Engine *e,
    uint32_t new_cap,
    uint32_t preserve_len,
    uint32_t defer_cert_rebuild,
    int allow_recover
) {
    if (!e || new_cap == 0u || new_cap > e->max_ctx) {
        if (e) e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
        return 0;
    }
    uint32_t post_err = flush_pending_post_cb(e);
    if (post_err && preserve_len > 0u) {
        e->last_error_code = MALM_ERR_GPU_CB;
        return 0;
    }
    uint32_t old_cap = engine_kv_cap(e);
    uint32_t cert_shed_thresh = e->ms_active ? 32768u : 24576u;
    int had_valid = malm_qwen4_kv_buffers_present(e);
    if (had_valid && new_cap == old_cap) {
        if (new_cap <= cert_shed_thresh && (e->cert_lm_shed || e->cert_lm_needs_rebuild)) {
            malm_qwen4_set_cert_lm_shed(e, 0u, defer_cert_rebuild);
        }
        if (!e->ms_active && new_cap <= 8192u && e->df2_shed) {
            malm_qwen4_set_df2_shed(e, 0u);
        }
        return 1;
    }

    int growing = (new_cap > old_cap) ? 1 : 0;
    uint32_t copy_len = had_valid ? preserve_len : 0u;
    if (copy_len > old_cap) copy_len = old_cap;
    if (copy_len > new_cap) copy_len = new_cap;

    // 1. Shed optional drafter/sketch memory BEFORE growing KV so peak wired RAM never spikes!
    if (growing) {
        if (new_cap > 8192u) {
            malm_qwen4_set_df2_shed(e, 1u);
        }
        if (new_cap > cert_shed_thresh && malm_qwen4_is_tight_gpu_budget(e)) {
            malm_qwen4_set_cert_lm_shed(e, 1u, 0u);
        }
    }

    size_t old_kv_1l = (size_t)old_cap * 2ULL * 256ULL * sizeof(int8_t);
    size_t new_kv_1l = (size_t)new_cap * 2ULL * 256ULL * sizeof(int8_t);
    size_t old_sc_1l = (size_t)old_cap * 2ULL * 8ULL * sizeof(uint16_t);
    size_t new_sc_1l = (size_t)new_cap * 2ULL * 8ULL * sizeof(uint16_t);
    uint32_t old_blocks = engine_idx_pool_blocks(old_cap);
    uint32_t new_blocks = engine_idx_pool_blocks(new_cap);
    size_t old_pl_1l = (size_t)old_blocks * 128ULL * sizeof(uint16_t);
    size_t new_pl_1l = (size_t)new_blocks * 128ULL * sizeof(uint16_t);
    size_t new_pl_bytes = (new_blocks > 0u) ? (11ULL * new_pl_1l) : 256ULL;

    size_t score_blocks = (new_blocks > 0u) ? (size_t)new_blocks : 1ULL;
    size_t need_scores = (size_t)MALM_MAX_BATCH * score_blocks * sizeof(float);
    int had_scores = (e->b_idx_scores != nil) ? 1 : 0;
    int scores_grow = (had_scores && need_scores > (size_t)e->b_idx_scores.length) ? 1 : 0;
    int scores_reheap = (!e->idx_scores_in_heap && e->scratch_heap && need_scores <= 64ULL * 1024ULL * 1024ULL && had_scores) ? 1 : 0;
    // If a prior failed cold resize dropped b_idx_scores (e->b_idx_scores == nil), re-allocate it on recovery!
    int scores_restore_heap = (!had_scores && e->scratch_heap && need_scores <= 64ULL * 1024ULL * 1024ULL) ? 1 : 0;
    int scores_restore_shared = (!had_scores && !scores_restore_heap && e->has_indexer && e->b_idx_sel_pos != nil) ? 1 : 0;
    int want_scores_shared = (scores_grow || scores_restore_shared) ? 1 : 0;
    int want_scores_heap = (!want_scores_shared && (scores_reheap || scores_restore_heap)) ? 1 : 0;

    // 2. When copy_len == 0 (cold prefill, slot restore, or idle shrink), release old KV buffers FIRST
    //    so old + new KV NEVER overlap in wired memory! Invalidate capacity BEFORE dropping buffers so
    //    an allocation failure never leaves stale kv_alloc_cap pointing at nil buffers.
    int dropped_old = 0;
    if (copy_len == 0u) {
        e->kv_alloc_cap = 0u;
        e->kv_alloc_invalid = 1u;
        engine_invalidate_solo_metadata(e);
        dropped_old = 1;
        @autoreleasepool {
            if (@available(macOS 15.0, *)) {
                if (e->engine_rset) {
                    id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                    id<MTLBuffer> old_bufs[] = {
                        e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                        e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
                        e->b_idx_k_pool_cache,
                        ((want_scores_shared || want_scores_heap) && !e->idx_scores_in_heap) ? e->b_idx_scores : nil
                    };
                    for (size_t i = 0; i < sizeof(old_bufs) / sizeof(old_bufs[0]); ++i) {
                        if (old_bufs[i]) [rset removeAllocation:old_bufs[i]];
                    }
                    [rset commit];
                }
            }
            e->b_K_cache = nil; e->b_V_cache = nil; e->b_K_scales = nil; e->b_V_scales = nil;
            e->b_mtp_K_cache = nil; e->b_mtp_V_cache = nil; e->b_mtp_K_scales = nil; e->b_mtp_V_scales = nil;
            e->b_idx_k_pool_cache = nil;
            if ((want_scores_shared || want_scores_heap) && !e->idx_scores_in_heap) {
                e->b_idx_scores = nil;
            }
        }
    }

    int sim_fail = (e->test_fail_kv_alloc_cap > 0u && new_cap >= e->test_fail_kv_alloc_cap) ? 1 : 0;
    id<MTLBuffer> nK = nil, nV = nil, nKs = nil, nVs = nil;
    id<MTLBuffer> nmK = nil, nmV = nil, nmKs = nil, nmVs = nil;
    id<MTLBuffer> nPl = nil, nScores = nil;

    if (!sim_fail) {
        nK   = alloc_shared(e->device, 10ULL * new_kv_1l);
        nV   = alloc_shared(e->device, 10ULL * new_kv_1l);
        nKs  = alloc_shared(e->device, 10ULL * new_sc_1l);
        nVs  = alloc_shared(e->device, 10ULL * new_sc_1l);
        nmK  = alloc_shared(e->device, new_kv_1l);
        nmV  = alloc_shared(e->device, new_kv_1l);
        nmKs = alloc_shared(e->device, new_sc_1l);
        nmVs = alloc_shared(e->device, new_sc_1l);
        nPl  = alloc_shared(e->device, new_pl_bytes);
        nScores = want_scores_shared
            ? alloc_shared(e->device, need_scores)
            : (want_scores_heap ? heap_buf(e->scratch_heap, 0ULL, 64ULL * 1024ULL * 1024ULL) : nil);
    }

    if (sim_fail || !nK || !nV || !nKs || !nVs || !nmK || !nmV || !nmKs || !nmVs || !nPl ||
        ((want_scores_shared || want_scores_heap) && !nScores)) {
        nK = nil; nV = nil; nKs = nil; nVs = nil;
        nmK = nil; nmV = nil; nmKs = nil; nmVs = nil;
        nPl = nil; nScores = nil;
        fprintf(stderr, "malm_qwen4: KV resize %u -> %u failed (Metal alloc)\n", old_cap, new_cap);
        if (dropped_old && allow_recover) {
            uint32_t init_cap = malm_initial_kv_cap(e->max_ctx);
            if (init_cap > 0u && init_cap < new_cap) {
                if (malm_qwen4_resize_kv_cap_inner(e, init_cap, 0u, 1u, 0)) {
                    fprintf(stderr, "malm_qwen4: recovered KV cache to %u tokens after failed resize to %u\n",
                            init_cap, new_cap);
                }
            }
        }
        e->last_error_code = MALM_ERR_KV_ALLOC;
        return 0;
    }

    if (copy_len > 0u) {
        size_t copy_kv = (size_t)copy_len * 2ULL * 256ULL * sizeof(int8_t);
        size_t copy_sc = (size_t)copy_len * 2ULL * 8ULL * sizeof(uint16_t);
        if (e->b_K_cache && e->b_V_cache) {
            const uint8_t *srcK = (const uint8_t *)e->b_K_cache.contents;
            const uint8_t *srcV = (const uint8_t *)e->b_V_cache.contents;
            uint8_t *dstK = (uint8_t *)nK.contents;
            uint8_t *dstV = (uint8_t *)nV.contents;
            for (uint32_t l = 0u; l < 10u; ++l) {
                memcpy(dstK + (size_t)l * new_kv_1l, srcK + (size_t)l * old_kv_1l, copy_kv);
                memcpy(dstV + (size_t)l * new_kv_1l, srcV + (size_t)l * old_kv_1l, copy_kv);
            }
        }
        if (e->b_K_scales && e->b_V_scales) {
            const uint8_t *srcKs = (const uint8_t *)e->b_K_scales.contents;
            const uint8_t *srcVs = (const uint8_t *)e->b_V_scales.contents;
            uint8_t *dstKs = (uint8_t *)nKs.contents;
            uint8_t *dstVs = (uint8_t *)nVs.contents;
            for (uint32_t l = 0u; l < 10u; ++l) {
                memcpy(dstKs + (size_t)l * new_sc_1l, srcKs + (size_t)l * old_sc_1l, copy_sc);
                memcpy(dstVs + (size_t)l * new_sc_1l, srcVs + (size_t)l * old_sc_1l, copy_sc);
            }
        }
        if (e->b_mtp_K_cache && e->b_mtp_V_cache) {
            memcpy(nmK.contents, e->b_mtp_K_cache.contents, copy_kv);
            memcpy(nmV.contents, e->b_mtp_V_cache.contents, copy_kv);
        }
        if (e->b_mtp_K_scales && e->b_mtp_V_scales) {
            memcpy(nmKs.contents, e->b_mtp_K_scales.contents, copy_sc);
            memcpy(nmVs.contents, e->b_mtp_V_scales.contents, copy_sc);
        }
        uint32_t copy_blocks = engine_idx_pool_blocks(copy_len);
        if (copy_blocks > old_blocks) copy_blocks = old_blocks;
        if (copy_blocks > new_blocks) copy_blocks = new_blocks;
        if (copy_blocks > 0u && e->b_idx_k_pool_cache) {
            size_t copy_pl = (size_t)copy_blocks * 128ULL * sizeof(uint16_t);
            const uint8_t *srcP = (const uint8_t *)e->b_idx_k_pool_cache.contents;
            uint8_t *dstP = (uint8_t *)nPl.contents;
            for (uint32_t l = 0u; l < 11u; ++l) {
                memcpy(dstP + (size_t)l * new_pl_1l, srcP + (size_t)l * old_pl_1l, copy_pl);
            }
        }

        // Remove and release old KV buffers BEFORE pinning the new KV buffers!
        @autoreleasepool {
            if (@available(macOS 15.0, *)) {
                if (e->engine_rset) {
                    id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                    id<MTLBuffer> old_bufs[] = {
                        e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                        e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
                        e->b_idx_k_pool_cache,
                        ((want_scores_shared || want_scores_heap) && !e->idx_scores_in_heap) ? e->b_idx_scores : nil
                    };
                    for (size_t i = 0; i < sizeof(old_bufs) / sizeof(old_bufs[0]); ++i) {
                        if (old_bufs[i]) [rset removeAllocation:old_bufs[i]];
                    }
                    [rset commit];
                }
            }
            e->b_K_cache = nil; e->b_V_cache = nil; e->b_K_scales = nil; e->b_V_scales = nil;
            e->b_mtp_K_cache = nil; e->b_mtp_V_cache = nil; e->b_mtp_K_scales = nil; e->b_mtp_V_scales = nil;
            e->b_idx_k_pool_cache = nil;
            if ((want_scores_shared || want_scores_heap) && !e->idx_scores_in_heap) {
                e->b_idx_scores = nil;
            }
        }
    }

    e->b_K_cache          = nK;
    e->b_V_cache          = nV;
    e->b_K_scales         = nKs;
    e->b_V_scales         = nVs;
    e->b_mtp_K_cache      = nmK;
    e->b_mtp_V_cache      = nmV;
    e->b_mtp_K_scales     = nmKs;
    e->b_mtp_V_scales     = nmVs;
    e->b_idx_k_pool_cache = nPl;
    if (want_scores_shared) {
        e->b_idx_scores = nScores;
        e->idx_scores_in_heap = 0u;
    } else if (want_scores_heap) {
        e->b_idx_scores = nScores;
        e->idx_scores_in_heap = 1u;
    }

    // 3. Register and pin new KV allocations cleanly
    if (@available(macOS 15.0, *)) {
        if (e->engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            id<MTLBuffer> new_bufs[] = {
                nK, nV, nKs, nVs, nmK, nmV, nmKs, nmVs, nPl,
                want_scores_shared ? nScores : nil
            };
            for (size_t i = 0; i < sizeof(new_bufs) / sizeof(new_bufs[0]); ++i) {
                if (new_bufs[i]) [rset addAllocation:new_bufs[i]];
            }
            [rset commit];
            if (__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE)) {
                [rset requestResidency];
            }
        }
    }

    e->kv_alloc_cap = new_cap;
    e->kv_alloc_invalid = 0u;

    // 4. Restore optional sketch/drafter AFTER shrinking large KV so active wired RAM stays flat!
    if (!growing) {
        if (new_cap <= cert_shed_thresh) {
            malm_qwen4_set_cert_lm_shed(e, 0u, defer_cert_rebuild);
        }
        if (!e->ms_active && new_cap <= 8192u) {
            malm_qwen4_set_df2_shed(e, 0u);
        }
    }

    double active_mib = (double)e->device.currentAllocatedSize / (1024.0 * 1024.0);
    if (e->df2_shed && e->dflash_slab) {
        active_mib -= (double)e->dflash_slab.length / (1024.0 * 1024.0);
    }
    fprintf(stderr, "malm_qwen4: %s KV cache %u -> %u tokens (copied %u, df2_shed=%u, cert_shed=%u, active %.1f MiB)\n",
            growing ? "grew" : "shrank", old_cap, new_cap, copy_len, e->df2_shed, e->cert_lm_shed, active_mib);
    return 1;
}

static int malm_qwen4_resize_kv_cap(
    MalmQwen4Engine *e,
    uint32_t new_cap,
    uint32_t preserve_len,
    uint32_t defer_cert_rebuild
) {
    return malm_qwen4_resize_kv_cap_inner(e, new_cap, preserve_len, defer_cert_rebuild, 1);
}

static int malm_qwen4_ensure_kv_cap(MalmQwen4Engine *e, uint32_t needed_tokens, uint32_t preserve_len) {
    if (!e) return 0;
    if (needed_tokens == 0u) return malm_qwen4_kv_buffers_present(e) ? 1 : malm_qwen4_resize_kv_cap(e, malm_initial_kv_cap(e->max_ctx), 0u, 0u);
    if (needed_tokens > e->max_ctx) {
        e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
        return 0;
    }
    uint32_t old_cap = engine_kv_cap(e);
    if (malm_qwen4_kv_buffers_present(e) && needed_tokens <= old_cap) return 1;
    uint32_t new_cap = malm_kv_cap_for_tokens(e->max_ctx, needed_tokens);
    return malm_qwen4_resize_kv_cap(e, new_cap, preserve_len, 0u);
}

static int malm_qwen4_fit_kv_cap_reset(MalmQwen4Engine *e, uint32_t needed_tokens, uint32_t defer_cert_rebuild) {
    if (!e) return 0;
    if (needed_tokens > e->max_ctx) {
        e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
        return 0;
    }
    uint32_t target_cap = malm_kv_cap_for_tokens(e->max_ctx, needed_tokens);
    return malm_qwen4_resize_kv_cap(e, target_cap, 0u, defer_cert_rebuild);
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

static uint64_t malm_compute_weight_content_digest(
    const id<MTLBuffer> *slabs,
    uint64_t n_slabs,
    const MalmTensorRef *refs,
    uint64_t n_refs,
    uint64_t shard1_identity,
    const char *shard2_path,
    uint64_t shard2_data_offset,
    uint64_t shard2_file_size
) {
    MalmXXH64State st;
    malm_xxh64_init(&st, 0x4D414C4D57474855ULL);
    malm_xxh64_update(&st, &shard1_identity, sizeof(shard1_identity));

    // 1. Sample 32 evenly-spaced 4 KiB slices across EVERY weight slab (128 KiB/slab)
    const size_t sample_len = 4096ULL;
    const uint64_t n_slab_samples = 32ULL;
    for (uint64_t si = 0; si < n_slabs; ++si) {
        id<MTLBuffer> buf = slabs[si];
        uint64_t len = buf ? (uint64_t)buf.length : 0ULL;
        malm_xxh64_update(&st, &len, sizeof(len));
        const uint8_t *p = buf ? (const uint8_t *)buf.contents : NULL;
        if (!p || len == 0ULL) continue;
        if (len <= sample_len * n_slab_samples) {
            malm_xxh64_update(&st, p, (size_t)len);
        } else {
            uint64_t span = len - sample_len;
            for (uint64_t k = 0; k < n_slab_samples; ++k) {
                uint64_t off = (span * k) / (n_slab_samples - 1ULL);
                malm_xxh64_update(&st, p + off, sample_len);
            }
        }
    }

    // 2. Sample the first 64 bytes of EVERY populated tensor across globals + all 41 layers
    if (refs && n_refs > 0) {
        for (uint64_t ri = 0; ri < n_refs; ++ri) {
            if (refs[ri].elem_type == 0u || refs[ri].slab_idx >= n_slabs) continue;
            id<MTLBuffer> buf = slabs[refs[ri].slab_idx];
            if (!buf) continue;
            uint64_t blen = (uint64_t)buf.length;
            if (refs[ri].offset >= blen) continue;
            size_t want = (blen - refs[ri].offset < 64ULL) ? (size_t)(blen - refs[ri].offset) : 64ULL;
            const uint8_t *p = (const uint8_t *)buf.contents;
            if (p && want > 0) {
                malm_xxh64_update(&st, p + refs[ri].offset, want);
            }
        }
    }

    // 3. Mix shard2 file metadata (size/inode/mtime), GGUF header, and 32 strided 4 KiB slices (F_NOCACHE)
    if (shard2_path && shard2_file_size > 0ULL) {
        struct stat s2st;
        if (stat(shard2_path, &s2st) == 0) {
            uint64_t s2meta[4] = {
                (uint64_t)s2st.st_size,
                (uint64_t)s2st.st_ino,
                (uint64_t)s2st.st_mtimespec.tv_sec,
                (uint64_t)s2st.st_mtimespec.tv_nsec
            };
            malm_xxh64_update(&st, s2meta, sizeof(s2meta));
        }
        int fd = open(shard2_path, O_RDONLY);
        if (fd >= 0) {
            (void)fcntl(fd, F_NOCACHE, 1);
            uint8_t buf[4096];
            // Hash shard2 GGUF header (up to 256 KiB)
            uint64_t hdr_lim = (shard2_data_offset > 0ULL && shard2_data_offset < shard2_file_size)
                ? shard2_data_offset : shard2_file_size;
            if (hdr_lim > 262144ULL) hdr_lim = 262144ULL;
            for (uint64_t off = 0ULL; off < hdr_lim; off += sample_len) {
                size_t want = (hdr_lim - off < sample_len) ? (size_t)(hdr_lim - off) : sample_len;
                ssize_t nr = pread(fd, buf, want, (off_t)off);
                if (nr <= 0) break;
                malm_xxh64_update(&st, buf, (size_t)nr);
            }
            // Hash 32 evenly-spaced 4 KiB slices across shard2 data
            const uint64_t n_s2_samples = 32ULL;
            uint64_t span = (shard2_file_size > sample_len) ? (shard2_file_size - sample_len) : 0ULL;
            for (uint64_t k = 0; k < n_s2_samples; ++k) {
                uint64_t off = (span > 0ULL) ? ((span * k) / (n_s2_samples - 1ULL)) : 0ULL;
                size_t want = (shard2_file_size - off < sample_len)
                    ? (size_t)(shard2_file_size - off) : sample_len;
                ssize_t nr = pread(fd, buf, want, (off_t)off);
                if (nr > 0) {
                    malm_xxh64_update(&st, &off, sizeof(off));
                    malm_xxh64_update(&st, buf, (size_t)nr);
                }
            }
            close(fd);
        }
    }
    return malm_xxh64_digest(&st);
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
    // Symlink-safe executable lookup for CLI invocation (e.g. /opt/homebrew/bin/malm -> Malm.app/Contents/MacOS/malm-engine).
    char rawExe[4096];
    uint32_t exeSize = (uint32_t)sizeof(rawExe);
    NSString *exePath = nil;
    if (_NSGetExecutablePath(rawExe, &exeSize) == 0) {
        exePath = [NSString stringWithUTF8String:rawExe];
    } else {
        exePath = NSProcessInfo.processInfo.arguments.firstObject;
    }
    if (exePath.length > 0) {
        NSString *realExe = [exePath stringByResolvingSymlinksInPath];
        NSString *exeDir = [realExe stringByDeletingLastPathComponent];
        NSString *appRes = [[exeDir stringByDeletingLastPathComponent]
                            stringByAppendingPathComponent:@"Resources/malm.metallib"];
        NSString *siblingLib = [exeDir stringByAppendingPathComponent:@"malm.metallib"];
        if (![libPaths containsObject:appRes]) [libPaths addObject:appRes];
        if (![libPaths containsObject:siblingLib]) [libPaths addObject:siblingLib];
    }
    [libPaths addObject:@"target/malm.metallib"];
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
        @"metal/kernels.metal"
    ];
    for (NSString *p in srcPaths) {
        if (![[NSFileManager defaultManager] fileExistsAtPath:p]) continue;
        __block uint64_t combined_hash = 14695981039346656037ULL;
        NSMutableSet<NSString *> *seen = [NSMutableSet set];
        __block NSString *(^expandIncludes)(NSString *, int) = nil;
        __weak __block NSString *(^weakExpand)(NSString *, int) = nil;
        expandIncludes = ^NSString *(NSString *filePath, int depth) {
            if (depth > 16) return nil;
            NSString *canon = [filePath stringByStandardizingPath];
            NSString *raw = [NSString stringWithContentsOfFile:canon encoding:NSUTF8StringEncoding error:nil];
            if (!raw) return nil;
            uint64_t fh = malm_hash_file_fingerprint(canon.UTF8String);
            combined_hash ^= fh;
            combined_hash *= 1099511628211ULL;
            NSString *dir = [canon stringByDeletingLastPathComponent];
            NSMutableString *out = [NSMutableString stringWithCapacity:raw.length];
            NSArray<NSString *> *lines = [raw componentsSeparatedByString:@"\n"];
            for (NSUInteger i = 0; i < lines.count; ++i) {
                NSString *line = lines[i];
                NSString *trimmed = [line stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
                if ([trimmed hasPrefix:@"#include \""] && [trimmed hasSuffix:@"\""] && trimmed.length > 11) {
                    NSString *rel = [trimmed substringWithRange:NSMakeRange(10, trimmed.length - 11)];
                    NSString *incPath = [[dir stringByAppendingPathComponent:rel] stringByStandardizingPath];
                    if (![seen containsObject:incPath]) {
                        [seen addObject:incPath];
                        NSString *expanded = weakExpand ? weakExpand(incPath, depth + 1) : nil;
                        if (!expanded) return nil;
                        [out appendString:expanded];
                        [out appendString:@"\n"];
                    }
                } else {
                    [out appendString:line];
                    if (i + 1 < lines.count) [out appendString:@"\n"];
                }
            }
            return out;
        };
        weakExpand = expandIncludes;
        NSString *src = expandIncludes(p, 0);
        if (src) {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.mathMode = MTLMathModeFast;
            if (@available(macOS 15.0, *)) {
                opts.languageVersion = MTLLanguageVersion3_2;
            }
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) fprintf(stderr, "malm_qwen4: compile error: %s\n", err.localizedDescription.UTF8String);
            if (lib && lib_hash_out) *lib_hash_out = combined_hash ? combined_hash : 1ULL;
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

    BOOL useArchive = (lib_hash != 0ULL);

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
    if (getenv("MALM_DEBUG")) {
        double dt = malm_engine_now_ms() - t0;
        fprintf(stderr, "[PSO-CACHE] %s hits=%u misses=%u time=%.2f ms path=%s\n",
                hadArchive ? (misses == 0 ? "WARM" : "PARTIAL") : (useArchive ? "COLD" : "DISABLED"),
                hits, misses, dt, archivePath ? archivePath.UTF8String : "(none)");
    }
    return psos;
}

static inline void enc_barrier(__unsafe_unretained id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline id<MTLComputePipelineState> fused_router_pso(
    __unsafe_unretained MalmQwen4Engine *e,
    MalmTensorRef wref
) {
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
            // Sprint U: swap (M, B) grid axes when M < 512 (80x hc_down M=260, 40x router M=256,
            // 10x idx_k M=128) so consecutive TGs share weight rows in L2/SLC (+6..18.7%)!
            uint32_t swap_xy = (M < 512u) ? 2u : 0u;
            uint32_t dims[4] = { K, M, B, swap_xy };
            [enc setComputePipelineState:sp_pso];
            [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
            [enc setBuffer:x offset:x_off atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            MTLSize grid = swap_xy
                ? MTLSizeMake((B + 63u) / 64u, (M + 31u) / 32u, 1)
                : MTLSizeMake((M + 31u) / 32u, (B + 63u) / 64u, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
    } else {
        encode_gemm_batch(e, enc, r_up, e->b_hc_lo, 0, e->b_hc_g, 0, 256u, 8192u, B);
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_hc_collapse_b];
        [enc setBuffer:e->b_xhat offset:0 atIndex:0];
        [enc setBuffer:e->b_hc_g offset:0 atIndex:1];
        [enc setBuffer:e->b_cur  offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }
}

static inline void encode_hc_mix_batch_buf(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    __unsafe_unretained id<MTLBuffer> R_buf,
    uint64_t R_off,
    MalmTensorRef r_norm,
    MalmTensorRef r_down_inj,
    MalmTensorRef r_up,
    uint32_t has_inj,
    uint32_t B
) {
    if (B == 1u) {
        [enc setComputePipelineState:e->p_hc_rmsnorm];
        [enc setBuffer:R_buf offset:R_off atIndex:0];
        [enc setBuffer:e->slabs[r_norm.slab_idx] offset:r_norm.offset atIndex:1];
        [enc setBuffer:e->b_xhat offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
        encode_hc_mix_after_norm(e, enc, r_down_inj, r_up, has_inj);
        return;
    }
    [enc setComputePipelineState:e->p_hc_rmsnorm_b];
    [enc setBuffer:R_buf offset:R_off atIndex:0];
    [enc setBuffer:e->slabs[r_norm.slab_idx] offset:r_norm.offset atIndex:1];
    [enc setBuffer:e->b_xhat offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
    encode_hc_mix_batch_after_norm(e, enc, r_down_inj, r_up, has_inj, B);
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
    encode_hc_mix_batch_buf(e, enc, e->b_R, 0ULL, r_norm, r_down_inj, r_up, has_inj, B);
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
    uint64_t k_pool_off = (uint64_t)qsa_layer_slot * (uint64_t)engine_idx_pool_blocks(engine_kv_cap(e)) * 128ULL * sizeof(uint16_t);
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
                                e->p_qsa_qknorm_rope_mrope_b_q8 != nil) ? 1u : 0u;
    if (e->tree_verify_active && !use_mrope) {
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
    if (use_mrope) {
        int32_t cfg[4] = { (int32_t)e->mrope_active, (int32_t)pos0 + e->rope_pos_delta, (int32_t)pos0, 0 };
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
    uint32_t n_splits = qsa_gqa8_splitk_count(B, max_seq);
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
}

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
    (void)cb_io;
    (void)L;
    id<MTLComputeCommandEncoder> enc = *enc_io;
    uint32_t max_b = engine_idx_pool_blocks(engine_kv_cap(e));
    uint32_t tree_prefix = (e->tree_verify_active && pos0 > 0u) ? 1u : 0u;
    uint32_t n_vis_max = tree_prefix ? (pos0 >> 2) : ((pos0 + B) >> 2);
    uint64_t k_pool_off = (uint64_t)qsa_layer_slot * (uint64_t)max_b * 128ULL * sizeof(uint16_t);

    uint32_t params[4] = { tree_prefix ? (pos0 - 1u) : pos0, max_b, B, tree_prefix };
    if (n_vis_max > 0u) {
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
    }

    // 100% GPU-resident Top-512 selection (up to 128K+ ctx) + Q8_0_v2 Shared-KV / Tree / Exact MMA Sparse Attention
    [enc setComputePipelineState:e->p_qsa_idx_topk512];
    [enc setBuffer:e->b_idx_scores  offset:0 atIndex:0];
    [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:1];
    [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:2];
    [enc setBytes:params length:sizeof(params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    // Scratch sub-ranges inside b_idx_sel_pos (valid whenever B <= 8; zero extra Metal RAM)
    const uint64_t u_pos_off  = 8ULL  * MALM_QSA_MAX_SEL * sizeof(uint32_t);
    const uint64_t u_mask_off = 16ULL * MALM_QSA_MAX_SEL * sizeof(uint32_t);
    const uint64_t u_len_off  = 20ULL * MALM_QSA_MAX_SEL * sizeof(uint32_t);
    const uint32_t can_shared = (B >= 4u && B <= 8u && pos0 <= 65536u &&
                                 e->p_qsa_attn_sparse_verify_sh_sk_q8 != nil &&
                                 e->p_qsa_idx_union_verify != nil) ? 1u : 0u;

    if (e->tree_verify_active) {
        if (can_shared) {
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

            const uint32_t n_splits = 16u;
            MalmSharedVerifyParams svp;
            memset(&svp, 0, sizeof(svp));
            svp.B        = B;
            svp.pos0     = pos0;
            svp.n_splits = n_splits;
            svp.flags    = 3u;
            memcpy(svp.tail_mask, e->spec_tree_meta.anc_mask, sizeof(svp.tail_mask));

            [enc setComputePipelineState:e->p_qsa_attn_sparse_verify_sh_sk_q8];
            [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
            [enc setBuffer:K_cache          offset:kv_layer_off atIndex:1];
            [enc setBuffer:V_cache          offset:kv_layer_off atIndex:2];
            [enc setBuffer:K_scales         offset:sc_layer_off atIndex:3];
            [enc setBuffer:V_scales         offset:sc_layer_off atIndex:4];
            [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:5];
            [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:6];
            [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:7];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:8];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:9];
            [enc setBytes:&svp length:sizeof(svp) atIndex:10];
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
        uint32_t n_splits = qsa_gqa8_splitk_count(B, pos0 + B);
        if (n_splits) {
            [enc setComputePipelineState:e->p_qsa_attn_tree_sparse_gqa8_sk_q8];
            [enc setBuffer:e->b_Q_rot        offset:0 atIndex:0];
            [enc setBuffer:K_cache           offset:kv_layer_off atIndex:1];
            [enc setBuffer:V_cache           offset:kv_layer_off atIndex:2];
            [enc setBuffer:K_scales          offset:sc_layer_off atIndex:3];
            [enc setBuffer:V_scales          offset:sc_layer_off atIndex:4];
            [enc setBuffer:e->b_idx_sel_pos  offset:0 atIndex:5];
            [enc setBuffer:e->b_idx_sel_len  offset:0 atIndex:6];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:7];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:8];
            [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:9];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:10];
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
            [enc setComputePipelineState:e->p_qsa_attn_tree_sparse_gqa8_q8];
            [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
            [enc setBuffer:e->b_G_attn      offset:0 atIndex:1];
            [enc setBuffer:K_cache          offset:kv_layer_off atIndex:2];
            [enc setBuffer:V_cache          offset:kv_layer_off atIndex:3];
            [enc setBuffer:K_scales         offset:sc_layer_off atIndex:4];
            [enc setBuffer:V_scales         offset:sc_layer_off atIndex:5];
            [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6];
            [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
            [enc setBuffer:e->b_attn_o      offset:0 atIndex:8];
            [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);
        }
        return;
    }

    // Causal Speculative Verify Shared-KV Multi-Row MMA (B = 4..8, lossless union!)
    if (can_shared) {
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

        const uint32_t n_splits = 16u;
        MalmSharedVerifyParams svp;
        memset(&svp, 0, sizeof(svp));
        svp.B        = B;
        svp.pos0     = pos0;
        svp.n_splits = n_splits;
        svp.flags    = 5u;

        [enc setComputePipelineState:e->p_qsa_attn_sparse_verify_sh_sk_q8];
        [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
        [enc setBuffer:K_cache          offset:kv_layer_off atIndex:1];
        [enc setBuffer:V_cache          offset:kv_layer_off atIndex:2];
        [enc setBuffer:K_scales         offset:sc_layer_off atIndex:3];
        [enc setBuffer:V_scales         offset:sc_layer_off atIndex:4];
        [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:5];
        [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:6];
        [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:7];
        [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:8];
        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:9];
        [enc setBytes:&svp length:sizeof(svp) atIndex:10];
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

    // Exact GQA-8 MMA Sparse Prefill Attention (B > 8)
    if (B > 8u && e->p_qsa_attn_sparse_gqa8_mma_q8) {
        [enc setComputePipelineState:e->p_qsa_attn_sparse_gqa8_mma_q8];
        [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn      offset:0 atIndex:1];
        [enc setBuffer:K_cache          offset:kv_layer_off atIndex:2];
        [enc setBuffer:V_cache          offset:kv_layer_off atIndex:3];
        [enc setBuffer:K_scales         offset:sc_layer_off atIndex:4];
        [enc setBuffer:V_scales         offset:sc_layer_off atIndex:5];
        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6];
        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
        [enc setBuffer:e->b_attn_o      offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
        return;
    }

    uint32_t n_splits = qsa_gqa8_splitk_count(B, pos0 + B);
    if (n_splits) {
        [enc setComputePipelineState:e->p_qsa_attn_sparse_gqa8_sk_q8];
        [enc setBuffer:e->b_Q_rot        offset:0 atIndex:0];
        [enc setBuffer:K_cache           offset:kv_layer_off atIndex:1];
        [enc setBuffer:V_cache           offset:kv_layer_off atIndex:2];
        [enc setBuffer:K_scales          offset:sc_layer_off atIndex:3];
        [enc setBuffer:V_scales          offset:sc_layer_off atIndex:4];
        [enc setBuffer:e->b_idx_sel_pos  offset:0 atIndex:5];
        [enc setBuffer:e->b_idx_sel_len  offset:0 atIndex:6];
        [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:7];
        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:8];
        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:9];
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
        [enc setComputePipelineState:e->p_qsa_attn_sparse_gqa8_b_q8];
        [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn      offset:0 atIndex:1];
        [enc setBuffer:K_cache          offset:kv_layer_off atIndex:2];
        [enc setBuffer:V_cache          offset:kv_layer_off atIndex:3];
        [enc setBuffer:K_scales         offset:sc_layer_off atIndex:4];
        [enc setBuffer:V_scales         offset:sc_layer_off atIndex:5];
        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6];
        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
        [enc setBuffer:e->b_attn_o      offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }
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
    uint32_t k = (e->top_k > 0u && e->top_k < vocab) ? e->top_k : 256u;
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
        float v = expf((top[i].score - max_l) * inv_t);
        out_probs[i] = isfinite(v) ? v : 0.0f;
        sum += out_probs[i];
    }
    if (!(sum > 0.0f) || !isfinite(sum)) {
        uint32_t tid0 = top[0].blk;
        if (is_shortlist && tid0 >= MALM_DRAFT_VOCAB_BASE) {
            tid0 = MALM_DRAFT_VOCAB_SPEC_BASE + (tid0 - MALM_DRAFT_VOCAB_BASE);
        }
        out_ids[0] = tid0;
        out_probs[0] = 1.0f;
        return 1u;
    }
    float inv_s = 1.0f / sum;
    float cum = 0.0f;
    float p_cut = (e->top_p >= 0.0f && e->top_p < 1.0f) ? e->top_p : 1.0f;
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
    float inv_cum = (cum > 0.0f && isfinite(cum)) ? (1.0f / cum) : 1.0f;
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
    if (!ids || !probs || n == 0u) {
        if (prob_out) *prob_out = 0.0f;
        return 0u;
    }
    float target = (float)rng_uniform01(&e->rng_state);
    float acc = 0.0f;
    uint32_t last_pos = 0u;
    int has_pos = 0;
    for (uint32_t i = 0; i < n; ++i) {
        float p = probs[i];
        if (p > 0.0f && isfinite(p)) {
            last_pos = i;
            has_pos = 1;
            acc += p;
            if (acc >= target) {
                if (prob_out) *prob_out = p;
                return ids[i];
            }
        }
    }
    uint32_t fb = has_pos ? last_pos : 0u;
    if (prob_out) *prob_out = has_pos ? probs[fb] : 0.0f;
    return ids[fb];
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

#include "dflash2_driver.h"

// ============================================================================
// Engine Lifecycle
// ============================================================================

uint64_t malm_qwen4_create(
    uint64_t metal_ctx_handle,
    const uint64_t *slab_handles, uint64_t n_slabs,
    const MalmTensorRef *refs, uint64_t n_refs,
    uint64_t shard1_identity,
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

        // Validate every present tensor reference points to an existing slab within its allocated length.
        for (uint64_t i = 0; i < n_slabs; ++i) {
            if (!slab_handles[i]) {
                fprintf(stderr, "malm_qwen4: null slab handle at index %llu\n", (unsigned long long)i);
                return 0;
            }
        }
        for (uint64_t i = 0; i < MALM_TOTAL_TENSOR_SLOTS; ++i) {
            if (!malm_ref_present(refs[i])) continue;
            if ((uint64_t)refs[i].slab_idx >= n_slabs) {
                fprintf(stderr, "malm_qwen4: tensor ref %llu slab_idx %u out of range (n_slabs=%llu)\n",
                        (unsigned long long)i, refs[i].slab_idx, (unsigned long long)n_slabs);
                return 0;
            }
            id<MTLBuffer> sb = (__bridge id<MTLBuffer>)(void *)(uintptr_t)slab_handles[refs[i].slab_idx];
            if (!sb || refs[i].offset >= (uint64_t)sb.length) {
                fprintf(stderr, "malm_qwen4: tensor ref %llu offset %llu out of slab bounds (%llu)\n",
                        (unsigned long long)i, (unsigned long long)refs[i].offset,
                        sb ? (unsigned long long)sb.length : 0ULL);
                return 0;
            }
        }

        // Validate fused UD-IQ4_XS kernel quant expectations up front so incompatible quants fail cleanly.
        if (refs[0].elem_type != 13u) {
            fprintf(stderr, "malm_qwen4: unsupported token_embd quant type %u (expected Q5_K=13 from UD-IQ4_XS)\n",
                    refs[0].elem_type);
            return 0;
        }
        for (uint32_t il = 0u; il < MALM_NUM_LAYERS; ++il) {
            const MalmTensorRef *L = &refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];
            if (L[7].elem_type != 23u || L[8].elem_type != 23u || L[9].elem_type != 12u) {
                fprintf(stderr,
                        "malm_qwen4: unsupported MoE quant types at layer %u (gate=%u up=%u down=%u; expected IQ4_XS=23, IQ4_XS=23, Q4_K=12 from UD-IQ4_XS)\n",
                        il, L[7].elem_type, L[8].elem_type, L[9].elem_type);
                return 0;
            }
        }

        MalmEngramPager *engram = malm_engram_create(s2path, shard2_data_offset, engram_cache_bytes);
        if (!engram) return 0;

        MalmQwen4Engine *e = [MalmQwen4Engine new];
        e->device = ctx->device;
        e->queue = ctx->queue;
        e->metal_ctx_raw = (void *)ctx;
        e->set_slab_residency_fn = ctx->set_residency_fn;
        e->set_slab_buf_shed_fn = ctx->set_buf_shed_fn;
        e->is_resident = 0u;
        e->lib = lib;
        e->lib_hash = lib_hash;
        e->engram = engram;
        e->max_ctx = max_ctx > 0 ? max_ctx : 4096u;
        e->kv_alloc_cap = malm_initial_kv_cap(e->max_ctx);
        e->n_slabs = n_slabs;
        for (uint64_t i = 0; i < n_slabs; ++i) {
            e->slabs[i] = (__bridge id<MTLBuffer>)(void *)(uintptr_t)slab_handles[i];
        }
        memcpy(e->refs, refs, MALM_TOTAL_TENSOR_SLOTS * sizeof(MalmTensorRef));
        e->has_mtp = (malm_ref_present(e->refs[13]) &&
                      malm_ref_present(e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE + 14u])) ? 1u : 0u;
        {
            uint32_t idx_ok = 1u;
            for (uint32_t il = 3u; il < MALM_NUM_LAYERS; il += 4u) {
                const MalmTensorRef *Lq = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];
                if (!malm_ref_present(Lq[20]) || !malm_ref_present(Lq[21]) ||
                    !malm_ref_present(Lq[22]) || !malm_ref_present(Lq[23])) {
                    idx_ok = 0u;
                    break;
                }
            }
            e->has_indexer = idx_ok;
        }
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
            @"hc_gate_collapse", @"hc_combine_rmsnorm", @"ffn_shexp_combine_rmsnorm",
            @"ple_gate_norm", @"ple_dilated_conv_inject", @"gdn_conv1d_silu",
            @"gdn_recurrence_decode_bf16", @"gdn_rmsnorm_sigmoid_gate",
            @"moe_router_topk8", @"moe_fused_gate_up_swiglu_iq4_xs", @"moe_down_sum_q4_k", @"shexp_fused_gate_up_swiglu_q8_0",
            @"swiglu_vec", @"argmax_vocab_stage1", @"argmax_vocab_stage2",
            // Batched + MTP + QSA Indexer pipelines
            @"embed_q5_k_4stream_batch", @"gemm_f32_batch", @"gemm_bf16_batch", @"gemm_q8_0_batch",
            @"gemm_q4_k_batch", @"gemm_q5_k_batch", @"gemm_q6_k_batch", @"gemm_q6_k_b5",
            @"gemm_f32_sg32", @"gemm_q8_0_sg32", @"gemm_q4_k_sg32", @"gemm_q5_k_sg32",
            @"gemm_q6_k_sg32", @"gemm_q8_0_sg64", @"gemm_q4_k_sg64", @"gemm_q5_k_sg64",
            @"gemm_q6_k_sg64", @"gemm_q6_k_sg8",
            @"hc_silu_scale_inject_batch", @"hc_down_inject_silu_q8_0_batch", @"hc_gate_collapse_batch",
            @"shexp_fused_gate_up_swiglu_q8_0_batch", @"hc_grouped_rmsnorm_batch", @"hc_combine_rmsnorm_batch", @"ffn_shexp_combine_rmsnorm_batch",
            @"ple_gate_norm_batch", @"ple_dilated_conv_inject_batch", @"gdn_conv1d_silu_batch", @"gdn_conv1d_silu_par_batch",
            @"gdn_recurrence_batch_bf16", @"gdn_rmsnorm_sigmoid_gate_batch",
            @"moe_router_topk8_batch", @"moe_fused_gate_up_swiglu_iq4_xs_batch", @"moe_down_sum_q4_k_batch",
            @"gemm_q5_k_splash_bm32", @"gemm_q8_0_splash_bm32",
            @"gemm_q6_k_splash_bm32", @"gemm_bf16_splash_bm32", @"gemm_f32_splash_bm32",
            @"ple_dilated_conv_inject_tree", @"ple_hist_advance_path", @"gdn_conv1d_silu_tree", @"gdn_conv1d_advance_path_all30",
            @"gdn_recurrence_tree_bf16", @"qsa_qknorm_rope_kvstore_tree_q8",
            @"qsa_attn_tree_causal_q8", @"spec_compact_tree_state_q8",
            @"moe_reduce_top8_batch",
            @"argmax_vocab_stage1_batch", @"argmax_vocab_stage2_batch", @"mtp_embed_hnorm_concat", @"mtp_embed_hnorm_concat_batch",
            @"moe_fused_gate_up_swiglu_q5_k", @"moe_down_sum_q5_k", @"gemv_q4_0_soa",
            @"qsa_indexer_qk_pool_batch", @"qsa_indexer_pool_blocks", @"qsa_indexer_score_blocks", @"qsa_indexer_score_blocks_mma",
            @"qsa_indexer_topk512_v2", @"qsa_attn_splitk_reduce",
            // Q8_0_v2 Quantized QSA KV pipelines
            @"qsa_qknorm_rope_kvstore_q8", @"qsa_qknorm_rope_kvstore_batch_q8",
            @"qsa_attn_decode_dense_q8", @"qsa_attn_batch_causal_q8",
            @"qsa_attn_sparse_gqa8_batch_q8_v2", @"qsa_attn_sparse_gqa8_splitk_q8_v2",
            @"qsa_attn_causal_gqa8_batch_q8_v2", @"qsa_attn_causal_gqa8_splitk_q8_v2",
            // 64-TG cooperative fused MoE router pipelines
            @"moe_router_gemv_topk8_batch", @"moe_router_gemv_topk8_bf16_batch", @"moe_router_gemv_topk8_q8_0_batch",
            // Certified Two-Stage Exact 248K LM Head pipelines
            @"repack_q6k_to_q4_0_full", @"gemm_q4_0_soa_b3",
            @"cert_lm_xnorm_reset", @"cert_lm_lb_top4_exact", @"cert_lm_collect_survivors",
            @"cert_lm_prep_indirect", @"cert_lm_q6k_survivors", @"cert_lm_q6k_fallback", @"cert_lm_final_argmax",
            // Speculative Verify + Exact GQA-8 MMA Sparse Prefill pipelines (Q8_0_v2)
            @"qsa_attn_tree_sparse_gqa8_q8", @"qsa_attn_tree_sparse_gqa8_sk_q8",
            @"qsa_attn_sparse_gqa8_verify_shared_sk_q8",
            @"qsa_indexer_union_topk512_verify",
            @"qsa_attn_sparse_gqa8_mma_q8",
            // Dense decode B=2..8, Worklist MoE prefill, WY-32 GDN & HC prefill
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
            // Expert-deduplicated register-direct sgmatrix MoE for B=2..8 verify
            @"moe_dedup_b8",
            @"moe_gate_up_swiglu_iq4_xs_b8_c12", @"moe_gate_up_swiglu_iq4_xs_b8_sgmat",
            @"moe_down_q4_k_b8_c12", @"moe_down_q4_k_b8_sgmat",
            @"df2_lm_head_narrow_q4_0_b8_fast",
            // Mode C1 Continuous Batching & Unified Paged KV (S = 1..4)
            @"ple_dilated_conv_inject_multislot",
            @"gdn_conv1d_silu_multislot",
            @"gdn_recurrence_multislot_bf16",
            @"qsa_qknorm_rope_kvstore_multislot_q8",
            @"qsa_indexer_qk_store_multislot",
            @"qsa_indexer_pool_blocks_multislot",
            @"qsa_indexer_score_blocks_multislot",
            @"qsa_indexer_topk512_multislot",
            @"qsa_indexer_union_topk512_multislot",
            @"ple_hist_advance_multislot",
            @"gdn_conv1d_adv_all30_multislot"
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
        e->p_hc_combine_rmsnorm  = NEXT_PSO();
        e->p_ffn_shexp_comb_norm = NEXT_PSO();
        e->p_ple_gate_norm       = NEXT_PSO();
        e->p_ple_conv_inj        = NEXT_PSO();
        e->p_gdn_conv1d          = NEXT_PSO();
        e->p_gdn_recur_bf16      = NEXT_PSO();
        e->p_gdn_gate_norm       = NEXT_PSO();
        e->p_moe_router          = NEXT_PSO();
        e->p_moe_gate_up_iq4xs   = NEXT_PSO();
        e->p_moe_down_q4k        = NEXT_PSO();
        e->p_shexp_gate_up_q8    = NEXT_PSO();
        e->p_swiglu              = NEXT_PSO();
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
        e->p_gemm_q6_k_sg8         = NEXT_PSO();
        e->p_hc_silu_inj_b         = NEXT_PSO();
        e->p_hc_down_silu_q8_b     = NEXT_PSO();
        e->p_hc_collapse_b         = NEXT_PSO();
        e->p_shexp_gate_up_q8_b    = NEXT_PSO();
        e->p_hc_rmsnorm_b          = NEXT_PSO();
        e->p_hc_combine_rmsnorm_b  = NEXT_PSO();
        e->p_ffn_shexp_comb_norm_b = NEXT_PSO();
        e->p_ple_gate_norm_b       = NEXT_PSO();
        e->p_ple_conv_inj_b        = NEXT_PSO();
        e->p_gdn_conv1d_b          = NEXT_PSO();
        e->p_gdn_conv1d_par_b      = NEXT_PSO();
        e->p_gdn_recur_b_bf16      = NEXT_PSO();
        e->p_gdn_gate_norm_b       = NEXT_PSO();
        e->p_moe_router_b          = NEXT_PSO();
        e->p_moe_gate_up_iq4xs_b   = NEXT_PSO();
        e->p_moe_down_q4k_b        = NEXT_PSO();
        e->p_gemm_q5_k_splash_bm32   = NEXT_PSO();
        e->p_gemm_q8_0_splash_bm32   = NEXT_PSO();
        e->p_gemm_q6_k_splash_bm32   = NEXT_PSO();
        e->p_gemm_bf16_splash_bm32   = NEXT_PSO();
        e->p_gemm_f32_splash_bm32    = NEXT_PSO();
        e->p_ple_conv_inj_tree       = NEXT_PSO();
        e->p_ple_hist_adv_path       = NEXT_PSO();
        e->p_gdn_conv1d_tree         = NEXT_PSO();
        e->p_gdn_conv1d_adv_all30    = NEXT_PSO();
        e->p_gdn_recur_tree_bf16     = NEXT_PSO();
        e->p_qsa_qknorm_rope_tree_q8 = NEXT_PSO();
        e->p_qsa_attn_tree_causal_q8 = NEXT_PSO();
        e->p_spec_compact_tree_q8    = NEXT_PSO();
        e->p_moe_reduce_top8_b       = NEXT_PSO();
        e->p_argmax1_b             = NEXT_PSO();
        e->p_argmax2_b             = NEXT_PSO();
        e->p_mtp_embed_hnorm       = NEXT_PSO();
        e->p_mtp_embed_hnorm_b     = NEXT_PSO();
        e->p_moe_gate_up_q5k       = NEXT_PSO();
        e->p_moe_down_q5k          = NEXT_PSO();
        e->p_gemv_q4_0_soa         = NEXT_PSO();
        e->p_qsa_idx_qk_b          = NEXT_PSO();
        e->p_qsa_idx_pool          = NEXT_PSO();
        e->p_qsa_idx_score         = NEXT_PSO();
        e->p_qsa_idx_score_mma     = NEXT_PSO();
        e->p_qsa_idx_topk512       = NEXT_PSO();
        e->p_qsa_attn_splitk_red   = NEXT_PSO();
        e->p_qsa_qknorm_rope_q8         = NEXT_PSO();
        e->p_qsa_qknorm_rope_b_q8       = NEXT_PSO();
        e->p_qsa_attn_dense_q8          = NEXT_PSO();
        e->p_qsa_attn_causal_b_q8       = NEXT_PSO();
        e->p_qsa_attn_sparse_gqa8_b_q8  = NEXT_PSO();
        e->p_qsa_attn_sparse_gqa8_sk_q8 = NEXT_PSO();
        e->p_qsa_attn_causal_gqa8_b_q8  = NEXT_PSO();
        e->p_qsa_attn_causal_gqa8_sk_q8 = NEXT_PSO();
        e->p_moe_router_gemv_b          = NEXT_PSO();
        e->p_moe_router_gemv_bf16_b     = NEXT_PSO();
        e->p_moe_router_gemv_q8_b       = NEXT_PSO();
        e->p_repack_q4_0_full           = NEXT_PSO();
        e->p_gemm_q4_0_b3               = NEXT_PSO();
        e->p_cert_xnorm                 = NEXT_PSO();
        e->p_cert_lb_top4               = NEXT_PSO();
        e->p_cert_collect               = NEXT_PSO();
        e->p_cert_prep_ind              = NEXT_PSO();
        e->p_cert_q6k_surv              = NEXT_PSO();
        e->p_cert_q6k_fall              = NEXT_PSO();
        e->p_cert_final_arg             = NEXT_PSO();
        e->p_qsa_attn_tree_sparse_gqa8_q8    = NEXT_PSO();
        e->p_qsa_attn_tree_sparse_gqa8_sk_q8 = NEXT_PSO();
        e->p_qsa_attn_sparse_verify_sh_sk_q8 = NEXT_PSO();
        e->p_qsa_idx_union_verify            = NEXT_PSO();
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
        e->p_moe_dedup_b8                    = NEXT_PSO();
        e->p_moe_gu_iq4xs_b8_c12             = NEXT_PSO();
        e->p_moe_gu_iq4xs_b8_sgmat           = NEXT_PSO();
        e->p_moe_dn_q4k_b8_c12               = NEXT_PSO();
        e->p_moe_dn_q4k_b8_sgmat             = NEXT_PSO();
        e->p_df_lm_narrow_fast               = NEXT_PSO();
        e->p_ple_conv_inject_ms              = NEXT_PSO();
        e->p_gdn_conv1d_ms                   = NEXT_PSO();
        e->p_gdn_recur_ms_bf16               = NEXT_PSO();
        e->p_qsa_qknorm_rope_kvstore_ms_q8   = NEXT_PSO();
        e->p_qsa_idx_qk_store_ms             = NEXT_PSO();
        e->p_qsa_idx_pool_ms                 = NEXT_PSO();
        e->p_qsa_idx_score_ms                = NEXT_PSO();
        e->p_qsa_idx_topk512_ms              = NEXT_PSO();
        e->p_qsa_idx_union_ms                = NEXT_PSO();
        e->p_ple_hist_adv_ms                 = NEXT_PSO();
        e->p_gdn_conv1d_adv_all30_ms         = NEXT_PSO();
        #undef NEXT_PSO
        if (pso_idx != nPsos) {
            fprintf(stderr, "malm_qwen4: PSO table mismatch (%lu != %lu)\n",
                    (unsigned long)pso_idx, (unsigned long)nPsos);
            malm_engram_destroy(e->engram);
            e->engram = NULL;
            return 0;
        }

        // Cache hot-path environment flags once at engine creation
        e->ms_max_slots = MALM_MS_MAX_SLOTS;
        const char *env_ms = getenv("MALM_MAX_SLOTS");
        if (env_ms && env_ms[0] != '\0') {
            int v = atoi(env_ms);
            if (v < 1) v = 1;
            if (v > (int)MALM_MS_MAX_SLOTS) v = (int)MALM_MS_MAX_SLOTS;
            e->ms_max_slots = (uint32_t)v;
        }
        const char *env_k = getenv("MALM_MTP_K");
        e->env_mtp_k_override = env_k ? (atoi(env_k) <= 0 ? 0 : atoi(env_k)) : -1;
        e->env_mtp_tree       = malm_mtp_tree_env_enabled(getenv("MALM_MTP_TREE"));
        e->env_spec_profile   = getenv("MALM_SPEC_PROFILE") ? 1u : 0u;
        e->env_gpu_time       = getenv("MALM_GPU_TIME") ? 1u : 0u;
        e->env_debug          = getenv("MALM_DEBUG") ? 1u : 0u;
        // Split monolithic B>=64 prefill CBs into per-N-layer pipelined CBs so WindowServer
        // can interleave 120 Hz display compositing frames every ~80 ms (default 4 layers/CB).
        e->prefill_cb_layers  = 4u;
        const char *env_cbl = getenv("MALM_PREFILL_CB_LAYERS");
        if (env_cbl && env_cbl[0] != '\0') {
            int v = atoi(env_cbl);
            if (v <= 0) e->prefill_cb_layers = 0u;
            else if (v >= (int)MALM_NUM_LAYERS) e->prefill_cb_layers = 0u;
            else e->prefill_cb_layers = (uint32_t)v;
        }
        malm_hybrid_spec_init(&e->hybrid_spec, e->has_dflash2, e->has_mtp);

        size_t MB = (size_t)MALM_MAX_BATCH;
        if (!malm_init_scratch_heap(e)) {
            malm_engram_destroy(e->engram);
            e->engram = NULL;
            return 0;
        }

        // Dedicated non-aliased trunk buffers (live across layers or async CPU/GPU overlap)
        e->b_tokens_in     = alloc_shared(e->device, MB * sizeof(uint32_t));
        e->b_R             = alloc_shared(e->device, MB * 8192 * sizeof(float));
        e->b_hc_inj        = alloc_shared(e->device, MB * 4 * sizeof(float));
        e->b_cur           = alloc_shared(e->device, MB * 2048 * sizeof(float));

        e->b_emb_ple       = alloc_shared(e->device, MB * 2048 * sizeof(float));
        e->b_emb_ple_alt   = alloc_shared(e->device, MB * 2048 * sizeof(float));
        e->b_ple_Ghat_spec = alloc_shared(e->device, (size_t)MALM_MAX_SPEC_M * 8192ULL * sizeof(float));
        e->b_ple_hist      = alloc_shared(e->device, 9 * 8192 * sizeof(float));
        e->gdn_tape_pending = 0u;

        size_t S_bytes     = 30ULL * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
        e->b_gdn_S         = alloc_shared(e->device, S_bytes);
        size_t cs_bytes    = 30ULL * 3ULL * 8192ULL * sizeof(float);
        e->b_gdn_cstate    = alloc_shared(e->device, cs_bytes);

        e->b_spec_qkv_conv       = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 8192ULL * sizeof(float));
        e->b_spec_beta_alpha     = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 64ULL * sizeof(float));
        e->b_spec_qkv_conv_alt   = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 8192ULL * sizeof(float));
        e->b_spec_beta_alpha_alt = alloc_shared(e->device, 30ULL * MALM_MAX_SPEC_M * 64ULL * sizeof(float));

        // Lazy KV + scale + indexer pool buffers: initially allocated for kv_alloc_cap = min(max_ctx, 4096),
        // scaling granularly on demand (4K -> 8K -> 16K -> 24K -> ... -> 64K) and shrinking back to 4K!
        {
            uint32_t init_cap = e->kv_alloc_cap;
            size_t kv_1layer = (size_t)init_cap * 2ULL * 256ULL * sizeof(int8_t);
            size_t sc_1layer = (size_t)init_cap * 2ULL * 8ULL * sizeof(uint16_t);
            e->b_K_cache      = alloc_shared(e->device, 10ULL * kv_1layer);
            e->b_V_cache      = alloc_shared(e->device, 10ULL * kv_1layer);
            e->b_K_scales     = alloc_shared(e->device, 10ULL * sc_1layer);
            e->b_V_scales     = alloc_shared(e->device, 10ULL * sc_1layer);
            e->b_mtp_K_cache  = alloc_shared(e->device, kv_1layer);
            e->b_mtp_V_cache  = alloc_shared(e->device, kv_1layer);
            e->b_mtp_K_scales = alloc_shared(e->device, sc_1layer);
            e->b_mtp_V_scales = alloc_shared(e->device, sc_1layer);
        }

        uint32_t init_blocks = engine_idx_pool_blocks(e->kv_alloc_cap);
        size_t init_pl_bytes = (init_blocks > 0u) ? (11ULL * (size_t)init_blocks * 128ULL * sizeof(uint16_t)) : 256ULL;
        e->b_idx_k_raw_cache  = alloc_shared(e->device, 11ULL * (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float));
        e->b_idx_k_pool_cache = alloc_shared(e->device, init_pl_bytes);
        if (!e->b_K_cache || !e->b_V_cache || !e->b_K_scales || !e->b_V_scales ||
            !e->b_mtp_K_cache || !e->b_mtp_V_cache || !e->b_mtp_K_scales || !e->b_mtp_V_scales ||
            !e->b_idx_k_raw_cache || !e->b_idx_k_pool_cache) {
            fprintf(stderr, "malm_qwen4: initial KV cache allocation failed (init_cap=%u)\n", e->kv_alloc_cap);
            malm_engram_destroy(e->engram);
            e->engram = NULL;
            return 0;
        }
        e->kv_alloc_invalid = 0u;

        // Tiny persistent MoE control/worklist buffers (<64 KiB total)
        e->b_router_scratch  = alloc_shared(e->device, (MALM_MAX_SPEC_M * 256u + 16u) * sizeof(uint32_t));
        e->b_moe_exp_cnt     = alloc_shared(e->device, 256ULL * sizeof(uint32_t));
        e->b_moe_active_exps = alloc_shared(e->device, 256ULL * sizeof(uint32_t));
        e->b_moe_active_cnt  = alloc_shared(e->device, sizeof(uint32_t));
        e->b_moe_hist_part   = alloc_shared(e->device, 64ULL * 256ULL * sizeof(uint16_t)); // 32 KiB
        e->b_moe_work_pool   = alloc_shared(e->device, 3072ULL * 8ULL);                    // 24 KiB
        e->b_moe_indirect    = alloc_shared(e->device, 8ULL * 16ULL);                      // 128 B

        e->b_logits        = alloc_shared(e->device, MALM_MAX_SPEC_M * 248320ULL * sizeof(float));
        e->b_arg_val       = alloc_shared(e->device, MALM_MAX_SPEC_M * 256ULL * sizeof(float));
        e->b_arg_idx       = alloc_shared(e->device, MALM_MAX_SPEC_M * 256ULL * sizeof(uint32_t));
        e->b_out_tok       = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));

        e->b_mtp_h_pending = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_mtp_h_next    = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_mtp_R         = alloc_shared(e->device, 8192 * sizeof(float));

        // Allocate live token mirror (multi-session LRU slots allocate lazily on demand in pageable CPU RAM!)
        e->live_tokens = (uint32_t *)calloc(e->max_ctx, sizeof(uint32_t));
        if (!e->b_tokens_in || !e->b_R || !e->b_hc_inj || !e->b_cur ||
            !e->b_emb_ple || !e->b_emb_ple_alt || !e->b_ple_Ghat_spec || !e->b_ple_hist ||
            !e->b_gdn_S || !e->b_gdn_cstate ||
            !e->b_spec_qkv_conv || !e->b_spec_beta_alpha ||
            !e->b_spec_qkv_conv_alt || !e->b_spec_beta_alpha_alt ||
            !e->b_router_scratch || !e->b_moe_exp_cnt || !e->b_moe_active_exps ||
            !e->b_moe_active_cnt || !e->b_moe_hist_part || !e->b_moe_work_pool || !e->b_moe_indirect ||
            !e->b_logits || !e->b_arg_val || !e->b_arg_idx || !e->b_out_tok ||
            !e->b_mtp_h_pending || !e->b_mtp_h_next || !e->b_mtp_R || !e->live_tokens) {
            fprintf(stderr, "malm_qwen4: core activation/scratch allocation failed\n");
            free(e->live_tokens);
            e->live_tokens = NULL;
            malm_engram_destroy(e->engram);
            e->engram = NULL;
            return 0;
        }
        malm_sam_init(&e->sam, e->max_ctx);
        malm_recycle_init(&e->recycle);
        memset(e->prefix_slots, 0, sizeof(e->prefix_slots));
        e->prefix_lru_tick = 0;
        e->prefix_cache_bytes = 0;
        e->prefix_max_bytes = malm_prefix_max_bytes_limit();
        e->cancel_fd = -1;
        pthread_mutex_init(&e->progress_mu, NULL);
        e->progress_mu_init = 1u;
        memset(&e->progress, 0, sizeof(e->progress));

        // Crash-safe NVMe persistent prefix cache (header-only startup scan, F_NOCACHE, XXH64)
        {
            uint64_t slab_sizes[16] = {0};
            for (uint64_t si = 0; si < e->n_slabs; ++si) {
                slab_sizes[si] = (uint64_t)e->slabs[si].length;
            }
            struct stat s2st;
            uint64_t s2_size = (stat(s2path, &s2st) == 0) ? (uint64_t)s2st.st_size : 0ULL;
            uint64_t content_digest = malm_compute_weight_content_digest(
                e->slabs, e->n_slabs, e->refs, MALM_TOTAL_TENSOR_SLOTS,
                shard1_identity, s2path, shard2_data_offset, s2_size
            );
            MalmDiskCacheCompat dc_compat;
            memset(&dc_compat, 0, sizeof(dc_compat));
            dc_compat.model_fingerprint = malm_disk_cache_compute_model_fingerprint_ex(
                slab_sizes, e->n_slabs, e->refs, sizeof(e->refs), shard2_data_offset, s2_size, content_digest
            );
            dc_compat.kv_q8       = 1u;
            dc_compat.gdn_bf16    = 1u;
            dc_compat.has_indexer = (e->has_indexer && e->max_ctx > 2051u) ? 1u : 0u;
            dc_compat.has_mtp     = e->has_mtp;
            dc_compat.ctx_cap     = e->max_ctx;
            e->disk_cache         = NULL;
            (void)malm_disk_cache_init(&e->disk_cache, &dc_compat, NULL);
        }

        // Certified Full-248K Q4_0 SoA Sketch (273.8 MiB) is built lazily on first wake (~12 ms)
        // so opening Malm.app executes ZERO GPU command buffers and leaves IOAccelerator at baseline (~880 MiB)!
        e->cert_lm_capable = (
            e->refs[4].elem_type == 14u &&
            e->p_repack_q4_0_full != nil &&
            e->p_gemv_q4_0_soa != nil &&
            e->p_gemm_q4_0_b3 != nil &&
            e->p_lm_head_q4_0_b8_fast != nil &&
            e->p_cert_xnorm != nil &&
            e->p_cert_lb_top4 != nil &&
            e->p_cert_collect != nil &&
            e->p_cert_prep_ind != nil &&
            e->p_cert_q6k_surv != nil &&
            e->p_cert_q6k_fall != nil &&
            e->p_cert_final_arg != nil
        ) ? 1u : 0u;
        e->cert_lm_needs_rebuild = e->cert_lm_capable;
        e->use_certified_lm = 0u;
        e->use_draft_shortlist = 0u;

        // Multimodal pipelines (vision scratch buffers allocate lazily on first image request to save 8 MiB!)
        e->p_embed_override_hc4_b       = make_pso(e->device, lib, @"embed_override_hc4_batch");
        e->p_mtp_override_eh_cat_b      = make_pso(e->device, lib, @"mtp_override_eh_cat_batch");
        e->p_qsa_qknorm_rope_mrope_b_q8 = make_pso(e->device, lib, @"qsa_qknorm_rope_kvstore_mrope_batch_q8");
        e->p_qsa_idx_qk_mrope_b         = make_pso(e->device, lib, @"qsa_indexer_qk_pool_mrope_batch");
        e->p_qsa_idx_pool_mrope         = make_pso(e->device, lib, @"qsa_indexer_pool_blocks_mrope");

        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *rdesc = [MTLResidencySetDescriptor new];
            rdesc.initialCapacity = 96;
            NSError *rerr = nil;
            id<MTLResidencySet> rset = [e->device newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                // Add the single 113 MiB placement heap ONCE (covers all aliased sublayer scratch + b_spec_qkvz!)
                if (e->scratch_heap) [rset addAllocation:e->scratch_heap];
                id<MTLBuffer> all_bufs[] = {
                    e->b_tokens_in, e->b_R, e->b_hc_inj, e->b_cur,
                    e->b_emb_ple, e->b_emb_ple_alt, e->b_ple_Ghat_spec, e->b_ple_hist,
                    e->b_gdn_S, e->b_gdn_cstate,
                    e->b_spec_qkv_conv, e->b_spec_beta_alpha,
                    e->b_spec_qkv_conv_alt, e->b_spec_beta_alpha_alt,
                    e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
                    e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
                    e->b_idx_k_raw_cache, e->b_idx_k_pool_cache,
                    e->b_router_scratch, e->b_moe_exp_cnt, e->b_moe_active_exps, e->b_moe_active_cnt,
                    e->b_moe_hist_part, e->b_moe_work_pool, e->b_moe_indirect,
                    e->b_logits, e->b_arg_val, e->b_arg_idx, e->b_out_tok,
                    e->b_mtp_h_pending, e->b_mtp_h_next, e->b_mtp_R,
                    e->b_draft_lm_qs, e->b_draft_lm_sc, e->b_lm_sketch_err,
                    e->b_cert_xnorm, e->b_cert_lb_val, e->b_cert_lb_idx, e->b_cert_surv_ids,
                    e->b_cert_surv_cnt, e->b_cert_indirect, e->b_cert_surv_val
                };
                for (size_t bi = 0; bi < sizeof(all_bufs) / sizeof(all_bufs[0]); ++bi) {
                    if (all_bufs[bi]) [rset addAllocation:all_bufs[bi]];
                }
                // Commit without calling requestResidency: engine starts UNPINNED so opening Malm.app
                // leaves ~20 GiB free for macOS until the first inference request wakes it!
                [rset commit];
                e->engine_rset = rset;
            }
        }

        // Engine starts 100% UNPINNED with zero command queue and purgeable dead scratch (0 startup jetsam!).
        e->queue = nil;
        __atomic_store_n(&e->is_resident, 0u, __ATOMIC_RELEASE);
        malm_qwen4_mark_idle_purgeable(e);
        if (e->set_slab_residency_fn) {
            e->set_slab_residency_fn(e->metal_ctx_raw, 0u);
        }

        e->ple_event       = [e->device newSharedEvent];
        e->ple_event_val   = 0;

        return (uint64_t)(uintptr_t)(__bridge_retained void *)e;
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
        uint64_t slab_len = (uint64_t)slab.length;
        for (uint32_t i = 0u; i < MALM_DFLASH2_TOTAL_SLOTS; ++i) {
            if (malm_ref_present(refs[i]) && refs[i].offset >= slab_len) {
                fprintf(stderr, "malm_qwen4: dflash2 ref %u offset %llu out of slab bounds (%llu)\n",
                        i, (unsigned long long)refs[i].offset, (unsigned long long)slab_len);
                return 0u;
            }
        }

        uint32_t prev_n_slabs = e->n_slabs;
        uint32_t prev_df_idx  = e->dflash_slab_idx;
        id<MTLBuffer> prev_df_slab = e->dflash_slab;
        id<MTLBuffer> prev_slot_slab = e->slabs[df_idx];
        MalmTensorRef prev_refs[MALM_DFLASH2_TOTAL_SLOTS];
        memcpy(prev_refs, e->dflash_refs, sizeof(prev_refs));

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
            if (e->disk_cache) {
                id<MTLBuffer> df_slabs[1] = { slab };
                // The digest sees only the drafter slab, so use slab-local indices.
                // Keep the engine-global references intact for GPU dispatches.
                MalmTensorRef df_refs[MALM_DFLASH2_TOTAL_SLOTS];
                memcpy(df_refs, e->dflash_refs, sizeof(df_refs));
                for (uint32_t i = 0u; i < MALM_DFLASH2_TOTAL_SLOTS; ++i) {
                    df_refs[i].slab_idx = 0u;
                }
                uint64_t df_fp = malm_compute_weight_content_digest(
                    df_slabs, 1u, df_refs, MALM_DFLASH2_TOTAL_SLOTS,
                    (uint64_t)slab.length, NULL, 0ULL, 0ULL
                );
                malm_disk_cache_set_dflash2_fingerprint(e->disk_cache, df_fp);
            }
            return 1u;
        }
        e->slabs[df_idx]   = prev_slot_slab;
        e->dflash_slab     = prev_df_slab;
        e->dflash_slab_idx = prev_df_idx;
        e->n_slabs         = prev_n_slabs;
        memcpy(e->dflash_refs, prev_refs, sizeof(prev_refs));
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
        if (!e->p_embed_override_hc4_b || !e->p_qsa_qknorm_rope_mrope_b_q8) {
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
        // Give the vision encoder its own lightweight command queue so idle unpin can drop
        // e->queue cleanly (releasing AGX's ~660 MiB compute spill pool back to macOS).
        id<MTLCommandQueue> vis_queue = [e->device newCommandQueue];
        if (!vis_queue) vis_queue = e->queue;
        uint64_t vh = malm_vision_create(
            (uint64_t)(uintptr_t)(__bridge void *)e->device,
            (__bridge void *)e->lib,
            (__bridge void *)vis_queue,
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
        flush_pending_post_cb(e);
        flush_pending_warmup_cb(e);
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
    flush_pending_post_cb(e);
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
    dflash2_reset_live(e);
    malm_hybrid_spec_reset(&e->hybrid_spec);
    sync_draft_history_reset(e);
}

void malm_qwen4_reset(uint64_t eng_handle) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        ms_force_reset_all(e);
        reset_live_state(e);
        uint32_t defer = __atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE) ? 0u : 1u;
        (void)malm_qwen4_fit_kv_cap_reset(e, malm_initial_kv_cap(e->max_ctx), defer);
        for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
            free_prefix_slot(&e->prefix_slots[i]);
        }
        e->prefix_cache_bytes = 0;
        e->mtp_drafted = 0u;
        e->mtp_accepted = 0u;
        e->df2_rounds = 0u;
        e->mtp_rounds = 0u;
        e->tool_hints.n_tools = 0u;
        e->tool_jump_rounds = 0u;
        e->tool_jump_drafted = 0u;
        e->tool_jump_accepted = 0u;
        e->sam_hits = 0u;
        e->recycle_drafted = 0u;
        e->recycle_accepted = 0u;
        sync_prefix_ram_stats(e);
        sync_decode_telemetry_stats(e);
        sync_engram_telemetry_stats(e);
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
        e->temperature = (!isfinite(temperature) || temperature <= 0.0f) ? 0.0f : temperature;
        if (!isfinite(top_p)) {
            e->top_p = 1.0f;
        } else if (top_p < 0.0f) {
            e->top_p = 0.0f;
        } else if (top_p > 1.0f) {
            e->top_p = 1.0f;
        } else {
            e->top_p = top_p;
        }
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

    if (e->has_dflash2 && !e->df2_shed) {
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

        uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
        [enc setComputePipelineState:e->p_gdn_recur_bf16];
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

        uint64_t kv_layer_off = (uint64_t)qsa_idx * (uint64_t)engine_kv_cap(e) * 2ULL * 256ULL * sizeof(int8_t);
        uint64_t sc_layer_off = (uint64_t)qsa_idx * (uint64_t)engine_kv_cap(e) * 2ULL * 8ULL * sizeof(uint16_t);
        encode_qsa_qknorm_rope_kvstore(
            e, enc, L, e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
            kv_layer_off, sc_layer_off, pos, 1u, 0u
        );

        if (use_sparse) {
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

    __unsafe_unretained id<MTLComputePipelineState> r_pso = fused_router_pso(e, L[6]);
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

static inline int can_use_moe_b8_dedup(__unsafe_unretained MalmQwen4Engine *e, uint32_t B) {
    // Empirically tuned on Apple M2 Max Qwen4-35B-A3B: B=2..3 have low expert overlap so
    // dedup + reduce barriers cost +0.55..0.78 ms/40L vs moe_batch; B=4..8 win +7..50%!
    return (B >= 4u && B <= 8u &&
            e->p_moe_dedup_b8 && e->p_moe_gu_iq4xs_b8_c12 && e->p_moe_gu_iq4xs_b8_sgmat &&
            e->p_moe_dn_q4k_b8_c12 && e->p_moe_dn_q4k_b8_sgmat && e->p_moe_reduce_top8_b &&
            e->b_moe_work_pool && e->b_moe_indirect && e->b_moe_h_down);
}

// Expert-deduplicated B=2..8 MoE: 1-TG bitmask dedup into Bucket A (cnt=1..2) &
// Bucket B (cnt>=3, sgmatrix), reusing existing b_moe_work_pool (1,408 B / 24 KiB)
// and b_moe_indirect (8 B / 128 B) with 0 MiB extra wired RAM and exact direct
// dispatch bounds (ZERO dispatchThreadgroupsWithIndirectBuffer calls).
static void encode_moe_b8_dedup(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    const MalmTensorRef *L,
    uint32_t B,
    uint32_t run_shexp_down)
{
    const uint32_t max_u12 = B * 8u;
    const uint32_t max_u3p = max_u12 / 3u;
    const NSUInteger b3p_off = 64ULL * 16ULL;

    [enc setComputePipelineState:e->p_moe_dedup_b8];
    [enc setBuffer:e->b_top_ids       offset:0 atIndex:0];
    [enc setBuffer:e->b_moe_work_pool offset:0 atIndex:1];
    [enc setBuffer:e->b_moe_indirect  offset:0 atIndex:2];
    [enc setBytes:&B length:sizeof(B) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    // Concurrent: MoE Gate+Up Bucket A (cnt=1..2) || Bucket B (cnt>=3, sgmatrix) || Shared Expert Down
    [enc setComputePipelineState:e->p_moe_gu_iq4xs_b8_c12];
    [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
    [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
    [enc setBuffer:e->b_cur           offset:0 atIndex:2];
    [enc setBuffer:e->b_moe_work_pool offset:0 atIndex:3];
    [enc setBuffer:e->b_moe_indirect  offset:0 atIndex:4];
    [enc setBuffer:e->b_moe_h         offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(64u, max_u12, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (B >= 3u) {
        [enc setComputePipelineState:e->p_moe_gu_iq4xs_b8_sgmat];
        [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
        [enc setBuffer:e->b_cur           offset:0       atIndex:2];
        [enc setBuffer:e->b_moe_work_pool offset:b3p_off atIndex:3];
        [enc setBuffer:e->b_moe_indirect  offset:4ULL    atIndex:4];
        [enc setBuffer:e->b_moe_h         offset:0       atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(64u, max_u3p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    if (run_shexp_down) {
        encode_gemm_batch(e, enc, L[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u, B);
    }
    enc_barrier(enc);

    // Concurrent: MoE Down Bucket A (cnt=1..2) || Bucket B (cnt>=3, sgmatrix 2x8)
    // Writes b_moe_h_down[0 .. B*8*2048*4 <= 0.5 MiB), strictly disjoint from b_spec_qkvz[20.5..31.75) MiB!
    [enc setComputePipelineState:e->p_moe_dn_q4k_b8_c12];
    [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
    [enc setBuffer:e->b_moe_h         offset:0 atIndex:1];
    [enc setBuffer:e->b_moe_work_pool offset:0 atIndex:2];
    [enc setBuffer:e->b_moe_indirect  offset:0 atIndex:3];
    [enc setBuffer:e->b_moe_h_down    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(64u, max_u12, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    if (B >= 3u) {
        [enc setComputePipelineState:e->p_moe_dn_q4k_b8_sgmat];
        [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h         offset:0       atIndex:1];
        [enc setBuffer:e->b_moe_work_pool offset:b3p_off atIndex:2];
        [enc setBuffer:e->b_moe_indirect  offset:4ULL    atIndex:3];
        [enc setBuffer:e->b_moe_h_down    offset:0       atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32u, max_u3p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    enc_barrier(enc);

    [enc setComputePipelineState:e->p_moe_reduce_top8_b];
    [enc setBuffer:e->b_moe_h_down offset:0 atIndex:0];
    [enc setBuffer:e->b_top_w      offset:0 atIndex:1];
    [enc setBuffer:e->b_sub_out    offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(2048u / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
}

// Shared Batched Post-Attn HC Combine + FFN HC Mix + MoE/ShExp + Post-FFN HC Combine.
// Used identically by solo encode_layer_body_batch AND Mode C1 multislot ms_encode_layer_body!
static void encode_layer_ffn_batch(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    const MalmTensorRef *L,
    uint32_t B,
    uint32_t fuse_next_norm,
    MalmTensorRef next_norm_ref
) {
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
    __unsafe_unretained id<MTLComputePipelineState> r_pso = (B <= 8u) ? fused_router_pso(e, L[6]) : nil;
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

        if (can_use_moe_b8_dedup(e, B)) {
            encode_moe_b8_dedup(e, enc, L, B, 1u);
        } else {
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
        }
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

        if (B >= 64u &&
            e->p_moe_grp_hist && e->p_moe_grp_scan && e->p_moe_grp_scat &&
            e->p_moe_gu_wl_64 && e->p_moe_gu_wl_32 && e->p_moe_gu_wl_16 && e->p_moe_gu_wl_8 &&
            e->p_moe_dn_wl_64 && e->p_moe_dn_wl_32 && e->p_moe_dn_wl_16 && e->p_moe_dn_wl_8 &&
            e->b_moe_hist_part && e->b_moe_work_pool && e->b_moe_indirect &&
            e->p_moe_reduce_top8_b && e->b_moe_h_down) {
            // Parallel 3-stage grouping + 4-bucket Dynamic Tile-Worklist IQ4_XS Gate+Up & Q4_K Down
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

            // Direct dispatch with exact mathematical upper bounds on work_cnt (all 8 kernels
            // immediately early-return on w_idx >= ind->work_cnt!). Avoids AGX's ~238-456 MiB
            // hidden permanent wired memory pool triggered by dispatchThreadgroupsWithIndirectBuffer!
            const uint32_t gu_wmax[4] = {
                (n_pairs / 41u) < 512u ? (n_pairs / 41u) : 512u,
                (n_pairs / 17u) < 256u ? (n_pairs / 17u) : 256u,
                (n_pairs /  9u) < 256u ? (n_pairs /  9u) : 256u,
                n_pairs         < 256u ? n_pairs         : 256u
            };
            __unsafe_unretained id<MTLComputePipelineState> gu_ps[4] = {
                e->p_moe_gu_wl_64, e->p_moe_gu_wl_32, e->p_moe_gu_wl_16, e->p_moe_gu_wl_8
            };
            const uint64_t gu_wo[4] = { 0ULL, 512ULL * 8ULL, 1024ULL * 8ULL, 1280ULL * 8ULL };
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (gu_wmax[k] == 0u) continue;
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
                MTLSize gsz = (k == 0u)
                    ? MTLSizeMake(gu_wmax[k], gcfg.gu_m[k], 1)
                    : MTLSizeMake(gcfg.gu_m[k], gu_wmax[k], 1);
                [enc dispatchThreadgroups:gsz threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);

            const uint32_t dn_wmax[4] = {
                (n_pairs / 49u) < 512u ? (n_pairs / 49u) : 512u,
                (n_pairs / 17u) < 256u ? (n_pairs / 17u) : 256u,
                (n_pairs /  9u) < 256u ? (n_pairs /  9u) : 256u,
                n_pairs         < 256u ? n_pairs         : 256u
            };
            __unsafe_unretained id<MTLComputePipelineState> dn_ps[4] = {
                e->p_moe_dn_wl_64, e->p_moe_dn_wl_32, e->p_moe_dn_wl_16, e->p_moe_dn_wl_8
            };
            const uint64_t dn_wo[4] = { 1536ULL * 8ULL, 2048ULL * 8ULL, 2560ULL * 8ULL, 2816ULL * 8ULL };
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (dn_wmax[k] == 0u) continue;
                uint32_t kc[2] = { p_stride, (k == 0u) ? 1u : 0u };
                [enc setComputePipelineState:dn_ps[k]];
                [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
                [enc setBuffer:e->b_moe_h         offset:0 atIndex:1];
                [enc setBuffer:e->b_moe_exp_pairs offset:0 atIndex:2];
                [enc setBuffer:e->b_moe_work_pool offset:dn_wo[k] atIndex:3];
                [enc setBuffer:e->b_moe_indirect  offset:(uint64_t)(4u + k) * 16ULL atIndex:4];
                [enc setBuffer:e->b_moe_h_down    offset:0 atIndex:5];
                [enc setBytes:kc length:sizeof(kc) atIndex:6];
                MTLSize gsz = (k == 0u)
                    ? MTLSizeMake(dn_wmax[k], gcfg.dn_m[k], 1)
                    : MTLSizeMake(gcfg.dn_m[k], dn_wmax[k], 1);
                [enc dispatchThreadgroups:gsz threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_moe_reduce_top8_b];
            [enc setBuffer:e->b_moe_h_down offset:0 atIndex:0];
            [enc setBuffer:e->b_top_w      offset:0 atIndex:1];
            [enc setBuffer:e->b_sub_out    offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(2048u / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);
        } else if (can_use_moe_b8_dedup(e, B)) {
            encode_moe_b8_dedup(e, enc, L, B, 0u);
        } else {
            // Batched IQ4_XS + Q4_K MoE (B == 1 or B = 9..63 fallback)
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

    if (e->has_dflash2 && !e->df2_shed) {
        dflash2_maybe_capture_layer_tap(e, enc, il, B);
    }

    if (((il + 1u) % 4u) != 0u) {
        __unsafe_unretained id<MTLBuffer> qkvz_buf = save_spec_replay ? e->b_spec_qkvz       : e->b_qkvz;
        __unsafe_unretained id<MTLBuffer> conv_buf = save_spec_replay ? e->b_spec_qkv_conv   : e->b_qkv_conv;
        __unsafe_unretained id<MTLBuffer> ba_buf   = save_spec_replay ? e->b_spec_beta_alpha : e->b_beta_alpha;
        uint64_t qkvz_off = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 12288ULL * sizeof(float)) : 0ULL;
        uint64_t conv_off = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL  * sizeof(float)) : 0ULL;
        uint64_t ba_off   = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL    * sizeof(float)) : 0ULL;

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
        } else if (!save_spec_replay && B >= 16u && e->p_gdn_conv1d_par_b != nil) {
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
            uint32_t c_mode = (save_spec_replay && e->p_gdn_conv1d_adv_all30) ? 2u : 0u;
            uint32_t cparams[2] = { B, c_mode };
            [enc setComputePipelineState:e->p_gdn_conv1d_b];
            [enc setBuffer:qkvz_buf offset:qkvz_off atIndex:0];
            [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf offset:conv_off atIndex:3];
            [enc setBytes:cparams length:sizeof(cparams) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_barrier(enc);
        }

        uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
        if (e->tree_verify_active && save_spec_replay && e->p_gdn_recur_tree_bf16) {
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
        } else if (!save_spec_replay && !e->tree_verify_active && B >= 64u &&
                   e->p_gdn_wy32_prep_hk && e->p_gdn_recur_wy_bf16) {
            uint32_t Nc = (B + 31u) / 32u;
            uint32_t wy_p[4] = { B, Nc, 0u, 0u };
            __unsafe_unretained id<MTLBuffer> wy_buf = e->b_gdn_wy_scratch ? e->b_gdn_wy_scratch : e->b_hc_g;
            [enc setComputePipelineState:e->p_gdn_wy32_prep_hk];
            [enc setBuffer:conv_buf offset:conv_off atIndex:0];
            [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
            [enc setBuffer:wy_buf offset:0 atIndex:4];
            [enc setBytes:wy_p length:sizeof(wy_p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Nc, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_gdn_recur_wy_bf16];
            [enc setBuffer:conv_buf offset:conv_off atIndex:0];
            [enc setBuffer:wy_buf offset:0 atIndex:1];
            [enc setBuffer:e->b_gdn_S offset:S_off atIndex:2];
            [enc setBuffer:e->b_gdn_o offset:0 atIndex:3];
            [enc setBytes:wy_p length:sizeof(wy_p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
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
    } else {
        uint32_t use_sparse = (e->has_indexer && (pos0 + B) > 2051u) ? 1u : 0u;
        encode_gemm_batch(e, enc, L[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u, B);
        encode_gemm_batch(e, enc, L[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u, B);
        encode_gemm_batch(e, enc, L[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u, B);
        if (e->has_indexer && e->max_ctx > 2051u) {
            encode_qsa_indexer_update(e, enc, L, qsa_idx, pos0, B, use_sparse);
        } else {
            enc_barrier(enc);
        }

        uint64_t kv_layer_off = (uint64_t)qsa_idx * (uint64_t)engine_kv_cap(e) * 2ULL * 256ULL * sizeof(int8_t);
        uint64_t sc_layer_off = (uint64_t)qsa_idx * (uint64_t)engine_kv_cap(e) * 2ULL * 8ULL * sizeof(uint16_t);
        encode_qsa_qknorm_rope_kvstore(
            e, enc, L, e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
            kv_layer_off, sc_layer_off, pos0, B, 1u
        );

        if (use_sparse) {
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

    encode_layer_ffn_batch(e, enc, L, B, fuse_next_norm, next_norm_ref);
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
    __unsafe_unretained id<MTLComputePipelineState> r40_pso = fused_router_pso(e, L40[6]);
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
// Sprint U: Batched blk.40 MTP Wavefront Draft Runner (B_wave = 1..3, 0 extra RAM)
// ============================================================================

static int run_mtp_tree_wave_sync(
    MalmQwen4Engine *e,
    const MalmMtpWavePlan *wave,
    uint32_t pos0,
    uint32_t *out_vocab,
    uint32_t *out_n_base,
    uint32_t *out_spec_base
) {
    if (!e || !wave || wave->count == 0u || wave->count > MALM_MTP_TREE_MAX_WAVE) return 0;
    const uint32_t B = wave->count;
    const uint32_t is_root_wave = (wave->wave_kv_base == 0u && B == 1u) ? 1u : 0u;
    const uint64_t R_row_bytes  = 8192ULL * sizeof(float);
    const uint64_t R_wave_off   = (uint64_t)wave->wave_kv_base * R_row_bytes;
    const MalmTensorRef *L40    = &e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE];

    // Stage wave tokens & parent blk.40 hidden states (in free b_R[16..18]) before CB encoding.
    // B == 1 passes tok0 via setBytes and never touches b_tokens_in/b_R on CPU, so Wave 0 queues
    // immediately behind any in-flight async pending_post_cb with <0.03 ms DVFS gap!
    if (B >= 2u) {
        if ((e->pending_post_cb || e->test_force_post_cb_err) && flush_pending_post_cb(e)) {
            return 0;
        }
        memcpy(e->b_tokens_in.contents, wave->tok, (size_t)B * sizeof(uint32_t));
        if (!is_root_wave) {
            uint8_t *R_base = (uint8_t *)e->b_R.contents;
            for (uint32_t bi = 0u; bi < B; ++bi) {
                uint32_t pslot = wave->parent_kv_slot[bi];
                const void *src = (pslot == 0xFFu)
                    ? e->b_mtp_h_pending.contents
                    : (const void *)(R_base + (size_t)pslot * R_row_bytes);
                memcpy(R_base + (size_t)(16u + bi) * R_row_bytes, src, (size_t)R_row_bytes);
            }
        }
    }

    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    // 1. Input fusion: e_hat = RMSNorm(embd[tok]), h_hat = RMSNorm_8192(h_parent) -> eh_cat[B*4, 4096]
    if (B == 1u) {
        __unsafe_unretained id<MTLBuffer> h_buf = is_root_wave ? e->b_mtp_h_pending : e->b_R;
        uint64_t      h_off = is_root_wave ? 0ULL : ((uint64_t)wave->parent_kv_slot[0] * R_row_bytes);
        uint32_t tok0 = wave->tok[0];
        [enc setComputePipelineState:e->p_mtp_embed_hnorm];
        [enc setBuffer:e->slabs[e->refs[0].slab_idx]  offset:e->refs[0].offset  atIndex:0];
        [enc setBuffer:h_buf                          offset:h_off              atIndex:1];
        [enc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset atIndex:2];
        [enc setBuffer:e->slabs[e->refs[12].slab_idx] offset:e->refs[12].offset atIndex:3];
        [enc setBuffer:e->b_mtp_eh_cat                offset:0                  atIndex:4];
        [enc setBytes:&tok0 length:sizeof(tok0) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:e->p_mtp_embed_hnorm_b];
        [enc setBuffer:e->slabs[e->refs[0].slab_idx]  offset:e->refs[0].offset  atIndex:0];
        [enc setBuffer:e->b_R                         offset:16ULL * R_row_bytes atIndex:1];
        [enc setBuffer:e->b_R                         offset:17ULL * R_row_bytes atIndex:2];
        [enc setBuffer:e->b_tokens_in                 offset:0                  atIndex:3];
        [enc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset atIndex:4];
        [enc setBuffer:e->slabs[e->refs[12].slab_idx] offset:e->refs[12].offset atIndex:5];
        [enc setBuffer:e->b_mtp_eh_cat                offset:0                  atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    enc_barrier(enc);

    // 2. eh_proj: [4096, 2048] x (B*4) rows -> b_R[wave_kv_base .. wave_kv_base + B - 1]
    encode_gemm_batch(e, enc, e->refs[13], e->b_mtp_eh_cat, 0, e->b_R, R_wave_off, 4096u, 2048u, B * 4u);
    enc_barrier(enc);

    // 3. blk.40 HC Attn Mix (batched B via fast B=2..8 kernels!)
    encode_hc_mix_batch_buf(e, enc, e->b_R, R_wave_off, L40[0], L40[1], L40[2], 1u, B);

    // 4. blk.40 QSA Attention (exact committed KV on Wave 0; exact-RoPE tree KV/attention on Wave >= 1!)
    uint32_t max_d = 0u;
    for (uint32_t bi = 0u; bi < B; ++bi) {
        if (wave->depth[bi] > max_d) max_d = wave->depth[bi];
    }
    uint32_t use_sparse = (e->has_indexer && (pos0 + max_d + 1u) > 2051u) ? 1u : 0u;

    encode_gemm_batch(e, enc, L40[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u, B);
    encode_gemm_batch(e, enc, L40[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u,  B);
    encode_gemm_batch(e, enc, L40[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u,  B);

    if (is_root_wave) {
        if (e->has_indexer && e->max_ctx > 2051u) {
            encode_qsa_indexer_update(e, enc, L40, 10u, pos0, 1u, use_sparse);
        } else {
            enc_barrier(enc);
        }
        encode_qsa_qknorm_rope_kvstore(
            e, enc, L40, e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
            0ULL, 0ULL, pos0, 1u, 0u
        );
        if (use_sparse) {
            run_qsa_sparse_attention_sync_ex(
                e, &cb, &enc, L40, 10u,
                e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
                0ULL, 0ULL, pos0, 1u
            );
        } else {
            encode_qsa_dense_attn_ex(
                e, enc, e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
                0ULL, 0ULL, pos0, 1u
            );
        }
    } else {
        if (use_sparse && L40[20].elem_type != 0u) {
            encode_gemm_batch(e, enc, L40[20], e->b_cur, 0, e->b_idx_q_raw, 0, 2048u, 512u, B);
            enc_barrier(enc);
            // Rotate Q_idx ONLY (group 0, exact pos0 + depth[bi]) without mutating K_raw / K_pool!
            uint64_t k_raw_off  = 10ULL * (uint64_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float);
            uint64_t k_pool_off = 10ULL * (uint64_t)engine_idx_pool_blocks(engine_kv_cap(e)) * 128ULL * sizeof(uint16_t);
            for (uint32_t bi = 0u; bi < B; ++bi) {
                uint32_t rpos = pos0 + wave->depth[bi];
                [enc setComputePipelineState:e->p_qsa_idx_qk_b];
                [enc setBuffer:e->b_idx_q_raw        offset:(uint64_t)bi * 512ULL * sizeof(float) atIndex:0];
                [enc setBuffer:e->b_idx_k_raw_tmp    offset:0 atIndex:1];
                [enc setBuffer:e->slabs[L40[22].slab_idx] offset:L40[22].offset atIndex:2];
                [enc setBuffer:e->slabs[L40[23].slab_idx] offset:L40[23].offset atIndex:3];
                [enc setBuffer:e->b_idx_q_rot        offset:(uint64_t)bi * 512ULL * sizeof(float) atIndex:4];
                [enc setBuffer:e->b_idx_k_raw_cache  offset:k_raw_off  atIndex:5];
                [enc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:6];
                [enc setBytes:&rpos length:sizeof(rpos) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);
        } else {
            enc_barrier(enc);
        }

        MalmTreeMeta tm_kv;
        memset(&tm_kv, 0, sizeof(tm_kv));
        tm_kv.B      = B;
        tm_kv.pos0   = pos0;
        tm_kv.kv_off = wave->wave_kv_base;
        for (uint32_t bi = 0u; bi < B; ++bi) tm_kv.depth[bi] = wave->depth[bi];
        e->spec_tree_meta     = tm_kv;
        e->tree_verify_active = 1u;
        encode_qsa_qknorm_rope_kvstore(
            e, enc, L40, e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
            0ULL, 0ULL, pos0, B, 1u
        );

        MalmTreeMeta tm_attn;
        memset(&tm_attn, 0, sizeof(tm_attn));
        tm_attn.B    = wave->total_kv_slots;
        tm_attn.pos0 = pos0;
        for (uint32_t bi = 0u; bi < B; ++bi) tm_attn.anc_mask[bi] = wave->eval_anc_mask[bi];
        e->spec_tree_meta = tm_attn;
        if (use_sparse) {
            run_qsa_sparse_attention_sync_ex(
                e, &cb, &enc, L40, 10u,
                e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
                0ULL, 0ULL, pos0, B
            );
        } else {
            encode_qsa_dense_attn_ex(
                e, enc, e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
                0ULL, 0ULL, pos0, B
            );
        }
        e->tree_verify_active = 0u;
    }

    encode_gemm_batch(e, enc, L40[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u, B);
    enc_barrier(enc);

    // 5. Post-Attn HC Combine + FFN RMSNorm
    [enc setComputePipelineState:(B == 1u) ? e->p_hc_combine_rmsnorm : e->p_hc_combine_rmsnorm_b];
    [enc setBuffer:e->b_R       offset:R_wave_off atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L40[3].slab_idx] offset:L40[3].offset atIndex:3];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    encode_hc_mix_batch_after_norm(e, enc, L40[4], L40[5], 1u, B);

    // 6. blk.40 Batched Q5_K MoE + Shared Expert
    __unsafe_unretained id<MTLComputePipelineState> r40_pso = fused_router_pso(e, L40[6]);
    uint32_t shexp_n = 512u * B;
    if (r40_pso) {
        encode_moe_router_fused(e, enc, r40_pso, L40[6], B);
        encode_gemm_batch(e, enc, L40[11], e->b_cur, 0, e->b_shexp_g, 0, 2048u, 512u, B);
        encode_gemm_batch(e, enc, L40[12], e->b_cur, 0, e->b_shexp_u, 0, 2048u, 512u, B);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(shexp_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:e->p_moe_gate_up_q5k];
        [enc setBuffer:e->slabs[L40[7].slab_idx] offset:L40[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L40[8].slab_idx] offset:L40[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 2u, 8u, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);

        encode_gemm_batch(e, enc, L40[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u, B);
        [enc setComputePipelineState:e->p_moe_down_q5k];
        [enc setBuffer:e->slabs[L40[9].slab_idx] offset:L40[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    } else {
        encode_gemm_batch(e, enc, L40[6],  e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u, B);
        encode_gemm_batch(e, enc, L40[11], e->b_cur, 0, e->b_shexp_g,       0, 2048u, 512u, B);
        encode_gemm_batch(e, enc, L40[12], e->b_cur, 0, e->b_shexp_u,       0, 2048u, 512u, B);
        enc_barrier(enc);

        [enc setComputePipelineState:(B == 1u) ? e->p_moe_router : e->p_moe_router_b];
        [enc setBuffer:e->b_router_logits offset:0 atIndex:0];
        [enc setBuffer:e->b_top_ids       offset:0 atIndex:1];
        [enc setBuffer:e->b_top_w         offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(shexp_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        encode_gemm_batch(e, enc, L40[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u, B);
        [enc setComputePipelineState:e->p_moe_gate_up_q5k];
        [enc setBuffer:e->slabs[L40[7].slab_idx] offset:L40[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L40[8].slab_idx] offset:L40[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 2u, 8u, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_moe_down_q5k];
        [enc setBuffer:e->slabs[L40[9].slab_idx] offset:L40[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        enc_barrier(enc);
    }

    // 7. Post-FFN combine + blk.40.nextn.hc_head_norm (updates b_R[wave_kv_base..+B-1] for next depth!)
    uint32_t do_head = 1u;
    [enc setComputePipelineState:(B == 1u) ? e->p_ffn_shexp_comb_norm : e->p_ffn_shexp_comb_norm_b];
    [enc setBuffer:e->b_R       offset:R_wave_off atIndex:0];
    [enc setBuffer:e->b_cur     offset:0 atIndex:1];
    [enc setBuffer:e->slabs[L40[10].slab_idx] offset:L40[10].offset atIndex:2];
    [enc setBuffer:e->b_shexp_y offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:5];
    [enc setBuffer:e->slabs[e->refs[14].slab_idx] offset:e->refs[14].offset atIndex:6];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:7];
    [enc setBytes:&do_head length:sizeof(do_head) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    encode_hc_mix_batch_after_norm(e, enc, e->refs[15], e->refs[16], 0u, B);

    // 8. Batched Draft LM Head (Q4_0 narrow 82K via gemm_decode.metal OR full Q6_K fallback!)
    uint32_t vocab = MALM_FULL_VOCAB;
    uint32_t n_base = MALM_FULL_VOCAB;
    uint32_t spec_base = MALM_FULL_VOCAB;
    if (e->use_draft_shortlist && e->use_certified_lm && e->b_draft_lm_qs && e->b_draft_lm_sc) {
        if (B == 1u) {
            vocab     = MALM_MTP_TREE_NARROW_VOCAB;
            n_base    = MALM_MTP_TREE_NARROW_BASE;
            spec_base = MALM_MTP_TREE_NARROW_SPEC;
            uint32_t dims[4] = { 2048u, vocab, n_base, spec_base };
            [enc setComputePipelineState:e->p_gemv_q4_0_soa];
            [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
            [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
            [enc setBuffer:e->b_cur         offset:0 atIndex:2];
            [enc setBuffer:e->b_logits      offset:0 atIndex:3];
            [enc setBytes:dims length:sizeof(dims) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (e->p_df_lm_narrow_fast != nil) {
            vocab     = MALM_MTP_TREE_NARROW_VOCAB;
            n_base    = MALM_MTP_TREE_NARROW_BASE;
            spec_base = MALM_MTP_TREE_NARROW_SPEC;
            uint32_t dims[4] = { 2048u, vocab, B, n_base };
            [enc setComputePipelineState:e->p_df_lm_narrow_fast];
            [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
            [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
            [enc setBuffer:e->b_cur         offset:0 atIndex:2];
            [enc setBuffer:e->b_logits      offset:0 atIndex:3];
            [enc setBytes:dims length:sizeof(dims) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab + 31u) / 32u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_gemm_batch(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, vocab, B);
        }
    } else {
        encode_gemm_batch(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, vocab, B);
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    uint32_t post_err = flush_pending_post_cb(e);
    if (cb.error || post_err) {
        if (cb.error) {
            e->last_cb_error = 1u;
            if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
            engine_reset_router_scratch(e);
            fprintf(stderr, "malm_qwen4: mtp tree wave CB error (B=%u kv=%u): %s\n",
                    B, wave->wave_kv_base, cb.error.localizedDescription.UTF8String);
        }
        return 0;
    }

    if (out_vocab)     *out_vocab = vocab;
    if (out_n_base)    *out_n_base = n_base;
    if (out_spec_base) *out_spec_base = spec_base;
    return 1;
}

static int draft_mtp_tree_round(
    MalmQwen4Engine *e,
    uint32_t root_tok,
    uint32_t pos0,
    uint32_t max_nodes,
    uint32_t max_depth,
    uint32_t do_sample,
    MalmMtpTreeFinal *out_final,
    MalmMtpStochDist draft_q_by_dfs[MALM_MTP_TREE_MAX_NODES],
    float *out_margin0,
    float *out_last_margin,
    uint32_t *out_n_waves
) {
    MalmMtpTreeConfig cfg = malm_mtp_tree_default_config();
    uint32_t has_narrow_lm = (e->use_draft_shortlist && e->use_certified_lm &&
                              e->b_draft_lm_qs && e->b_draft_lm_sc) ? 1u : 0u;
    if (!has_narrow_lm) {
        // >24K context (full 248K Q6_K LM head): wave draft & verify costs are higher
        cfg.draft_wave_ms[0] = 2.05f;
        cfg.draft_wave_ms[1] = 3.45f;
        cfg.draft_wave_ms[2] = 3.60f;
        const float v24k[8] = { 16.5f, 18.2f, 20.2f, 22.0f, 23.6f, 25.0f, 26.2f, 27.4f };
        for (uint32_t i = 0u; i < 8u; ++i) cfg.verify_ms[i] = v24k[i];
    }
    MalmMtpTreeBuilder builder;
    malm_mtp_tree_init(&builder, root_tok, max_nodes, max_depth, &cfg);

    MalmMtpStochDist raw_q[MALM_MTP_TREE_MAX_NODES];
    memset(raw_q, 0, sizeof(raw_q));
    float m0 = 0.0f, m_last = 0.0f;

    while (builder.cur_wave.count > 0u) {
        uint32_t vocab = 0u, n_base = 0u, spec_base = 0u;
        if (!run_mtp_tree_wave_sync(e, &builder.cur_wave, pos0, &vocab, &n_base, &spec_base)) {
            return 0;
        }

        const float *all_l = (const float *)e->b_logits.contents;
        MalmMtpNodeCands wcands[MALM_MTP_TREE_MAX_WAVE];
        for (uint32_t w = 0u; w < builder.cur_wave.count; ++w) {
            const float *row_l = all_l + (size_t)w * (size_t)vocab;
            uint32_t ri = builder.cur_wave.raw_idx[w];
            if (!do_sample) {
                malm_mtp_tree_extract_greedy_cands(row_l, vocab, n_base, spec_base, &wcands[w]);
            } else {
                MalmMtpStochDist *qd = &raw_q[ri];
                qd->keep = build_truncated_dist(e, row_l, vocab, 0u, qd->ids, qd->probs);
                if (n_base < vocab) {
                    for (uint32_t k = 0u; k < qd->keep; ++k) {
                        qd->ids[k] = malm_mtp_tree_remap_tok(qd->ids[k], n_base, spec_base);
                    }
                }
                malm_mtp_tree_sample_stoch_cands(qd, &e->rng_state, &wcands[w]);
            }
            if (builder.n_waves == 0u && w == 0u) m0 = do_sample ? wcands[w].dist_p1 : wcands[w].margin12;
            m_last = do_sample ? wcands[w].dist_p1 : wcands[w].margin12;
        }
        malm_mtp_tree_step_wave(&builder, wcands, do_sample);
    }

    malm_mtp_tree_finalize(&builder, out_final);
    if (do_sample && draft_q_by_dfs) {
        for (uint32_t i = 0u; i < MALM_MTP_TREE_MAX_NODES; ++i) draft_q_by_dfs[i].keep = 0u;
        for (uint32_t i = 0u; i < out_final->N; ++i) {
            uint32_t ri = out_final->dfs_to_raw[i];
            draft_q_by_dfs[i] = raw_q[ri];
        }
    }
    if (out_margin0)     *out_margin0 = m0;
    if (out_last_margin) *out_last_margin = m_last;
    if (out_n_waves)     *out_n_waves = builder.n_waves;
    return (out_final->N >= 2u) ? 1 : 0;
}

// ============================================================================
// Certified Two-Stage Exact 248K Greedy LM Head (B = 1..8, Zero CPU Sync)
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
    } else {
        uint32_t dims[4] = { K, vocab, B, 0u };
        [enc setComputePipelineState:e->p_lm_head_q4_0_b8_fast];
        [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
        [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
        [enc setBuffer:x_buf            offset:x_off atIndex:2];
        [enc setBuffer:e->b_logits      offset:0 atIndex:3];
        [enc setBytes:dims length:sizeof(dims) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((vocab + 31u) / 32u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

    // Direct dispatch avoids AGX's ~238-456 MiB permanent wired memory pool triggered by
    // dispatchThreadgroupsWithIndirectBuffer! cert_lm_q6k_survivors early-returns on slot0 >= cnt.
    // The ultra-rare surv_count[bi] > cap overflow case is resolved post-CB via resolve_certified_lm_overflow().
    uint32_t s_cfg[2] = { K, cap };
    [enc setComputePipelineState:e->p_cert_q6k_surv];
    [enc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:0];
    [enc setBuffer:x_buf              offset:x_off atIndex:1];
    [enc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:2];
    [enc setBuffer:e->b_cert_surv_ids offset:0 atIndex:3];
    [enc setBuffer:e->b_cert_surv_val offset:0 atIndex:4];
    [enc setBytes:s_cfg length:sizeof(s_cfg) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((cap + 7u) / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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

// Exact Q6_K fallback for the ultra-rare case where any token exceeded MALM_CERT_SURV_CAP survivors.
// Runs in 2 ns (zero GPU work) on the 99.999% fast path while preserving 100% bit-exact greedy parity!
static void resolve_certified_lm_overflow(
    MalmQwen4Engine *e,
    id<MTLBuffer> x_buf,
    uint64_t x_off,
    uint32_t B
) {
    if (!e || !e->use_certified_lm || B == 0u) return;
    const uint32_t cap = MALM_CERT_SURV_CAP;
    const uint32_t *sc = (const uint32_t *)e->b_cert_surv_cnt.contents;
    int any_overflow = 0;
    for (uint32_t bi = 0u; bi < B; ++bi) {
        if (sc[bi] > cap) { any_overflow = 1; break; }
    }
    if (__builtin_expect(!any_overflow, 1)) return;

    const uint32_t K = 2048u;
    const uint32_t vocab = MALM_FULL_VOCAB;
    uint32_t f_cfg[4] = { K, vocab, cap, 0u };
    uint32_t c_cfg[2] = { vocab, cap };
    id<MTLCommandBuffer> fcb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> fenc = [fcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [fenc setComputePipelineState:e->p_cert_q6k_fall];
    [fenc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:0];
    [fenc setBuffer:x_buf              offset:x_off atIndex:1];
    [fenc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:2];
    [fenc setBuffer:e->b_logits        offset:0 atIndex:3];
    [fenc setBytes:f_cfg length:sizeof(f_cfg) atIndex:4];
    [fenc dispatchThreadgroups:MTLSizeMake((vocab + 7u) / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_barrier(fenc);

    [fenc setComputePipelineState:e->p_cert_final_arg];
    [fenc setBuffer:e->b_cert_surv_cnt offset:0 atIndex:0];
    [fenc setBuffer:e->b_cert_surv_ids offset:0 atIndex:1];
    [fenc setBuffer:e->b_cert_surv_val offset:0 atIndex:2];
    [fenc setBuffer:e->b_logits        offset:0 atIndex:3];
    [fenc setBuffer:e->b_cert_lb_val   offset:0 atIndex:4];
    [fenc setBuffer:e->b_cert_lb_idx   offset:0 atIndex:5];
    [fenc setBuffer:e->b_out_tok       offset:0 atIndex:6];
    [fenc setBytes:c_cfg length:sizeof(c_cfg) atIndex:7];
    [fenc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [fenc endEncoding];
    [fcb commit];
    [fcb waitUntilCompleted];
    if (fcb.error) {
        e->last_cb_error = 1u;
        fprintf(stderr, "malm_qwen4: cert_lm overflow CB error: %s\n",
                fcb.error.localizedDescription.UTF8String);
    }
}

// Drain any in-flight async post-verify state-advance CB before CPU reads/writes shared buffers.
static uint32_t flush_pending_post_cb(MalmQwen4Engine *e) {
    if (!e) return 0u;
    if (e->ms_post_cb_error) {
        e->last_cb_error = 1u;
        e->last_error_code = MALM_ERR_GPU_CB;
        return 1u;
    }
    if (e->test_force_post_cb_err) {
        e->test_force_post_cb_err = 0u;
        e->pending_post_cb = nil;
        e->pending_post_uses_tokens_in = 0u;
        e->last_cb_error = 1u;
        e->last_error_code = MALM_ERR_GPU_CB;
        e->ms_post_cb_error = e->ms_active;
        engine_invalidate_solo_metadata(e);
        return 1u;
    }
    if (!e->pending_post_cb) return 0u;
    id<MTLCommandBuffer> cb = e->pending_post_cb;
    e->pending_post_cb = nil;
    e->pending_post_uses_tokens_in = 0u;
    if (cb.status < MTLCommandBufferStatusCompleted) {
        [cb waitUntilCompleted];
    }
    if (cb.error) {
        fprintf(stderr, "malm_qwen4: async post-verify CB error: %s\n",
                cb.error.localizedDescription.UTF8String);
        e->last_cb_error = 1u;
        e->last_error_code = MALM_ERR_GPU_CB;
        e->ms_post_cb_error = e->ms_active;
        engine_invalidate_solo_metadata(e);
        return 1u;
    }
    return 0u;
}

static void flush_pending_warmup_cb(MalmQwen4Engine *e) {
    if (!e || !e->pending_warmup_cb) return;
    id<MTLCommandBuffer> cb = e->pending_warmup_cb;
    e->pending_warmup_cb = nil;
    if (cb.status < MTLCommandBufferStatusCompleted) {
        [cb waitUntilCompleted];
    }
}

// Flush any lazy deferred GDN speculative tape into BF16 b_gdn_S before non-spec step/prefill/snapshot!
static void flush_pending_gdn_tape(MalmQwen4Engine *e) {
    if (!e) return;
    if (flush_pending_post_cb(e)) {
        e->gdn_tape_pending = 0u;
        return;
    }
    if (e->gdn_tape_pending == 0u) return;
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
        e->last_error_code = MALM_ERR_GPU_CB;
        engine_invalidate_solo_metadata(e);
    }
}

// ============================================================================
// Public Entry Point 1: Single-Token Decode Step
// ============================================================================

static void invalidate_live_state_on_spec_error(MalmQwen4Engine *e, const int32_t engram_ckpt[2]) {
    if (!e) return;
    malm_engram_wait(e->engram);
    malm_engram_restore_state(e->engram, engram_ckpt);
    engine_invalidate_solo_metadata(e);
    if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
}

static int engine_check_engram_io_error(MalmQwen4Engine *e) {
    if (!e || !e->engram) return 0;
    uint64_t cur = malm_engram_io_errors(e->engram);
    if (cur != e->engram_err_seen) {
        e->engram_err_seen = cur;
        e->last_cb_error = 1u;
        if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_INVALID_STATE;
        fprintf(stderr, "malm_qwen4: Engram disk read failed (io_errors=%llu)\n",
                (unsigned long long)cur);
        return 1;
    }
    return 0;
}

uint32_t malm_qwen4_step(uint64_t eng_handle, uint32_t token_id, uint32_t pos, uint32_t compute_logits) {
    if (!eng_handle) return 0xFFFFFFFFu;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        e->last_cb_error = 0u;
        e->engram_err_seen = malm_engram_io_errors(e->engram);
        if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
            malm_qwen4_set_resident(eng_handle, 1u);
        }
        if (e->ms_active) {
            if (ms_active_slot_count(e) > 0u) {
                e->last_error_code = MALM_ERR_INVALID_STATE;
                return 0xFFFFFFFFu;
            }
            ms_force_exit_for_solo(e);
        }
        flush_pending_gdn_tape(e);
        if (e->has_dflash2 && !e->df2_shed && !e->last_cb_error) {
            dflash2_flush_pending(e);
        }
        if (e->last_cb_error) {
            e->last_error_code = MALM_ERR_GPU_CB;
            return 0xFFFFFFFFu;
        }
        if (pos >= e->max_ctx) {
            e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
            fprintf(stderr, "malm_qwen4: step pos=%u >= max_ctx=%u\n", pos, e->max_ctx);
            return 0xFFFFFFFFu;
        }
        if (!malm_qwen4_ensure_kv_cap(e, pos + 1u, pos)) {
            if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_KV_ALLOC;
            return 0xFFFFFFFFu;
        }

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

        uint32_t need_out_hc = compute_logits ? 1u : 0u;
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

        if (compute_logits) {
            encode_hc_mix_after_norm(e, enc, e->refs[2], e->refs[3], 0u);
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
        if (cb.error || engine_check_engram_io_error(e)) {
            e->last_cb_error = 1u;
            if (cb.error) {
                e->last_error_code = MALM_ERR_GPU_CB;
                fprintf(stderr, "malm_qwen4: step CB error: %s\n", cb.error.localizedDescription.UTF8String);
            }
            engine_invalidate_solo_metadata(e);
            return 0xFFFFFFFFu;
        }
        if (compute_logits && e->use_certified_lm && e->temperature <= 0.0f) {
            resolve_certified_lm_overflow(e, e->b_cur, 0ULL, 1u);
            if (e->last_cb_error) {
                e->last_error_code = MALM_ERR_GPU_CB;
                engine_invalidate_solo_metadata(e);
                return 0xFFFFFFFFu;
            }
        }
        e->mtp_ready = 0u; // single-step does not advance blk.40 KV cache
        if (e->has_dflash2 && !e->df2_shed) {
            if (e->live_tokens && pos == e->live_len && pos < e->max_ctx && e->df_ring_len == pos) {
                dflash2_commit_ctx_sync(e, 0u, 1u, pos);
                if (e->last_cb_error) {
                    if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
                    engine_invalidate_solo_metadata(e);
                    return 0xFFFFFFFFu;
                }
            } else {
                dflash2_reset_live(e);
            }
        }
        if (e->live_tokens && pos == e->live_len && pos < e->max_ctx) {
            e->live_tokens[pos] = token_id;
            e->live_len = pos + 1u;
            sync_draft_history_append(e, pos, 1u);
        } else {
            e->live_len = 0u;
            sync_draft_history_reset(e);
        }

        sync_engram_telemetry_stats(e);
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
    if ((e->pending_post_cb && e->pending_post_uses_tokens_in) || e->test_force_post_cb_err) {
        if (flush_pending_post_cb(e)) {
            return;
        }
    }
    if (e->last_cb_error) {
        return;
    }
    memcpy(e->b_tokens_in.contents, tokens, (size_t)B * sizeof(uint32_t));

    uint64_t wait_val = pre_wait_val;
    if (pre_wait_val == 0ULL) {
        if (!e->tree_verify_active && engram_prefetched > 0u) {
            malm_engram_wait(e->engram);
            if (engine_check_engram_io_error(e)) {
                return;
            }
        }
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
        if (engine_check_engram_io_error(e)) {
            malm_engram_wait(e->engram);
            return;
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

    __unsafe_unretained id<MTLBuffer> ple_ghat_buf = (save_spec_replay && e->b_ple_Ghat_spec) ? e->b_ple_Ghat_spec : e->b_ple_Ghat;

    [enc setComputePipelineState:e->p_ple_gate_norm_b];
    [enc setBuffer:e->b_R offset:0 atIndex:0];
    [enc setBuffer:e->b_ple_K offset:0 atIndex:1];
    [enc setBuffer:e->b_ple_V offset:0 atIndex:2];
    [enc setBuffer:e->slabs[e->refs[7].slab_idx] offset:e->refs[7].offset atIndex:3];
    [enc setBuffer:e->slabs[e->refs[8].slab_idx] offset:e->refs[8].offset atIndex:4];
    [enc setBuffer:e->slabs[e->refs[9].slab_idx] offset:e->refs[9].offset atIndex:5];
    [enc setBuffer:e->b_ple_G    offset:0 atIndex:6];
    [enc setBuffer:ple_ghat_buf  offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    if (e->tree_verify_active && e->p_ple_conv_inj_tree) {
        [enc setComputePipelineState:e->p_ple_conv_inj_tree];
        [enc setBuffer:e->b_R        offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_G    offset:0 atIndex:1];
        [enc setBuffer:ple_ghat_buf  offset:0 atIndex:2];
        [enc setBuffer:e->b_ple_hist offset:0 atIndex:3];
        [enc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
        [enc setBytes:&e->spec_tree_meta length:sizeof(MalmTreeMeta) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    } else {
        uint32_t ple_mode = (save_spec_replay && e->p_ple_hist_adv_path) ? 2u : 0u;
        uint32_t ple_p[2] = { B, ple_mode };
        [enc setComputePipelineState:e->p_ple_conv_inj_b];
        [enc setBuffer:e->b_R        offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_G    offset:0 atIndex:1];
        [enc setBuffer:ple_ghat_buf  offset:0 atIndex:2];
        [enc setBuffer:e->b_ple_hist offset:0 atIndex:3];
        [enc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
        [enc setBytes:ple_p length:sizeof(ple_p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }

    // Pipeline prefill into per-N-layer MTLCommandBuffers (default 4 layers/CB for B>=64) so macOS
    // AGX scheduler can interleave WindowServer 120 Hz frames between CBs without stalling CPU!
    const uint32_t split_layers = (!save_spec_replay && B >= 64u &&
                                   e->prefill_cb_layers > 0u && e->prefill_cb_layers < MALM_NUM_LAYERS)
        ? e->prefill_cb_layers : 0u;
    id<MTLCommandBuffer> cbs[42];
    uint32_t n_cbs = 0u;
    double t_commit = 0.0;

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

        if (split_layers && ((il + 1u) % split_layers) == 0u && (il + 1u) < MALM_NUM_LAYERS && n_cbs < 41u) {
            [enc endEncoding];
            if (n_cbs == 0u) t_commit = CFAbsoluteTimeGetCurrent();
            [cb commit];
            cbs[n_cbs++] = cb;
            cb = [e->queue commandBufferWithUnretainedReferences];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        }
    }

    if (logits_mode == 1u) {
        // Compute logits ONLY for the last token (index B - 1)
        encode_hc_mix_batch_after_norm(e, enc, e->refs[2], e->refs[3], 0u, B);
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
    }

    [enc endEncoding];
    if (n_cbs == 0u) t_commit = CFAbsoluteTimeGetCurrent();
    [cb commit];
    cbs[n_cbs++] = cb;
    // Overlap next prefill chunk's NVMe Engram reads with current chunk's GPU execution!
    malm_engram_wait(e->engram);
    int cur_engram_err = engine_check_engram_io_error(e);
    if (!cur_engram_err && next_tokens && next_B > 0u && e->b_emb_ple_alt) {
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
    [cbs[n_cbs - 1u] waitUntilCompleted];
    flush_pending_post_cb(e);
    if (e->pending_warmup_cb && e->pending_warmup_cb.status >= MTLCommandBufferStatusCompleted) {
        e->pending_warmup_cb = nil;
    }
    double t_done = CFAbsoluteTimeGetCurrent();
    for (uint32_t ci = 0u; ci < n_cbs; ++ci) {
        if (cbs[ci].error) {
            e->last_cb_error = 1u;
            fprintf(stderr, "malm_qwen4: batch CB[%u/%u] error: %s\n",
                    ci, n_cbs, cbs[ci].error.localizedDescription.UTF8String);
        }
    }
    if (!e->last_cb_error && e->use_certified_lm && e->temperature <= 0.0f) {
        if (logits_mode == 1u) {
            uint64_t last_cur_off = (uint64_t)(B - 1u) * 2048ULL * sizeof(float);
            resolve_certified_lm_overflow(e, e->b_cur, last_cur_off, 1u);
        } else if (logits_mode == 2u && B <= MALM_MAX_SPEC_M) {
            resolve_certified_lm_overflow(e, e->b_cur, 0ULL, B);
        }
    }
    if (e->env_gpu_time) {
        double gpu_ms = 0.0, kern_ms = 0.0;
        for (uint32_t ci = 0u; ci < n_cbs; ++ci) {
            gpu_ms  += (cbs[ci].GPUEndTime - cbs[ci].GPUStartTime) * 1e3;
            kern_ms += (cbs[ci].kernelEndTime - cbs[ci].kernelStartTime) * 1e3;
        }
        double wall_ms = (t_done - t_commit) * 1e3;
        fprintf(stderr, "[GPU B=%u pos0=%u mode=%u cbs=%u] wall=%.2fms gpu=%.2fms kern=%.2fms overhead=%.2fms\n",
                B, pos0, logits_mode, n_cbs, wall_ms, gpu_ms, kern_ms, wall_ms - gpu_ms);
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
    if (!eng_handle) return 0xFFFFFFFFu;
    if (!tokens || n_tokens == 0) {
        @autoreleasepool {
            MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
            e->last_error_code = MALM_ERR_INVALID_STATE;
        }
        return 0xFFFFFFFFu;
    }
    malm_ensure_interactive_qos();
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        e->last_cb_error = 0u;
        e->engram_err_seen = malm_engram_io_errors(e->engram);
        if (e->test_force_prefill_batch_err_once) {
            e->test_force_prefill_batch_err_once = 0u;
            e->last_cb_error = 1u;
            e->last_error_code = MALM_ERR_GPU_CB;
            return 0xFFFFFFFFu;
        }
        if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
            malm_qwen4_set_resident(eng_handle, 1u);
        }
        if (e->ms_active) {
            if (ms_active_slot_count(e) > 0u) {
                e->last_error_code = MALM_ERR_INVALID_STATE;
                return 0xFFFFFFFFu;
            }
            ms_force_exit_for_solo(e);
        }
        flush_pending_gdn_tape(e);
        flush_pending_warmup_cb(e);
        if (e->has_dflash2 && !e->df2_shed && !e->last_cb_error) dflash2_flush_pending(e);
        if (e->last_cb_error) {
            e->last_error_code = MALM_ERR_GPU_CB;
            engine_invalidate_solo_metadata(e);
            return 0xFFFFFFFFu;
        }
        if ((uint64_t)pos0 + n_tokens > (uint64_t)e->max_ctx) {
            fprintf(stderr, "malm_qwen4: prefill range [%u..%llu) exceeds max_ctx=%u\n",
                    pos0, (unsigned long long)((uint64_t)pos0 + n_tokens), e->max_ctx);
            e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
            engine_invalidate_solo_metadata(e);
            return 0xFFFFFFFFu;
        }
        uint32_t total_end = pos0 + (uint32_t)n_tokens;
        uint32_t fit_tokens = (total_end > e->prefill_min_kv_tokens) ? total_end : e->prefill_min_kv_tokens;
        int kv_ok = (pos0 == 0u)
            ? malm_qwen4_fit_kv_cap_reset(e, fit_tokens, 0u)
            : malm_qwen4_ensure_kv_cap(e, fit_tokens, pos0);
        if (!kv_ok) {
            if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_KV_ALLOC;
            engine_invalidate_solo_metadata(e);
            return 0xFFFFFFFFu;
        }
        uint32_t mtp_env_disable = (e->env_mtp_k_override == 0) ? 1u : 0u;
        // Keep blk.40 KV warm during prefill when hybrid DFlash2<->MTP is enabled (seamless pos > 2048 takeover!),
        // but NEVER mark mtp_ready=1 on a suffix prefill (pos0 > 0) if blk.40 KV [0..pos0) was not populated!
        uint32_t need_mtp = malm_hybrid_spec_need_mtp_state(&e->hybrid_spec);
        uint32_t do_mtp = (need_mtp && !mtp_env_disable && (pos0 == 0u || e->mtp_ready)) ? 1u : 0u;

        uint32_t max_chunk = MALM_MAX_BATCH;
        uint32_t df2_win_lo = (total_end > MALM_DF2_RING_SIZE) ? (total_end - MALM_DF2_RING_SIZE) : 0u;
        uint32_t df2_ring_complete = (e->df_ring_len >= pos0 || pos0 <= df2_win_lo) ? 1u : 0u;
        if (e->has_dflash2 && !e->df2_shed && !df2_ring_complete) {
            // Prefix hit lacked DFlash2 ring KV and suffix is shorter than the full ring window:
            // keep ring invalidated so spec_step never drafts over stale/zeroed slots [0..pos0).
            dflash2_reset_live(e);
        }

        uint64_t done = 0;
        uint64_t pending_engram_wait = 0ULL;
        while (done < n_tokens) {
            if (e->cancel_fd >= 0 && malm_eng_peer_closed(e->cancel_fd)) {
                malm_engram_wait(e->engram);
                reset_live_state(e);
                sync_engram_telemetry_stats(e);
                return 0xFFFFFFFEu;
            }
            uint32_t chunk = (uint32_t)((n_tokens - done > max_chunk) ? max_chunk : (n_tokens - done));
            uint32_t is_last_chunk = (done + chunk == n_tokens) ? 1u : 0u;
            uint32_t logits_mode = (is_last_chunk && compute_last_logits) ? 1u : 0u;
            uint32_t p0 = pos0 + (uint32_t)done;

            uint64_t rem_after = n_tokens - (done + chunk);
            uint32_t next_chunk = (uint32_t)((rem_after > max_chunk) ? max_chunk : rem_after);
            const uint32_t *next_toks = (next_chunk > 0u) ? (tokens + done + chunk) : NULL;
            uint64_t next_engram_wait = 0ULL;

            uint32_t need_df2_tap = (e->has_dflash2 && !e->df2_shed && df2_ring_complete && (p0 + chunk + MALM_DF2_RING_SIZE > total_end)) ? 1u : 0u;
            if (need_df2_tap && !dflash2_ensure_tap_cap(e, chunk)) {
                need_df2_tap = 0u;
            }
            e->df_skip_tap_capture = need_df2_tap ? 0u : 1u;
            run_trunk_batch_internal_ex(
                e, tokens + done, chunk, p0, logits_mode, 0u,
                (pending_engram_wait != 0ULL) ? chunk : 0u,
                pending_engram_wait,
                next_toks, next_chunk, &next_engram_wait
            );
            e->df_skip_tap_capture = 0u;
            if (e->last_cb_error) {
                if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
                malm_engram_wait(e->engram);
                if (e->has_dflash2 && !e->df2_shed && e->df_tap_cap > MALM_DF2_TAP_MIN_ROWS) {
                    (void)dflash2_set_tap_rows(e, MALM_DF2_TAP_MIN_ROWS);
                }
                engine_invalidate_solo_metadata(e);
                return 0xFFFFFFFFu;
            }
            if (need_df2_tap) {
                uint32_t win_lo = (total_end > MALM_DF2_RING_SIZE) ? (total_end - MALM_DF2_RING_SIZE) : 0u;
                uint32_t skip = (p0 < win_lo) ? (win_lo - p0) : 0u;
                dflash2_commit_ctx_sync(e, skip, chunk - skip, p0 + skip);
                if (e->last_cb_error) {
                    e->last_error_code = MALM_ERR_GPU_CB;
                    malm_engram_wait(e->engram);
                    if (e->df_tap_cap > MALM_DF2_TAP_MIN_ROWS) {
                        (void)dflash2_set_tap_rows(e, MALM_DF2_TAP_MIN_ROWS);
                    }
                    engine_invalidate_solo_metadata(e);
                    return 0xFFFFFFFFu;
                }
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
        if (engine_check_engram_io_error(e)) {
            if (e->has_dflash2 && !e->df2_shed && e->df_tap_cap > MALM_DF2_TAP_MIN_ROWS) {
                (void)dflash2_set_tap_rows(e, MALM_DF2_TAP_MIN_ROWS);
            }
            engine_invalidate_solo_metadata(e);
            return 0xFFFFFFFFu;
        }
        sync_engram_telemetry_stats(e);
        if (e->has_dflash2 && !e->df2_shed && e->df_tap_cap > MALM_DF2_TAP_MIN_ROWS) {
            (void)dflash2_set_tap_rows(e, MALM_DF2_TAP_MIN_ROWS);
        }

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
        sync_prefix_ram_stats(e);
        return;
    }
    free_prefix_slot(s);
    sync_prefix_ram_stats(e);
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
    size_t kv_1l     = (size_t)cap * 2ULL * 256ULL * sizeof(int8_t);
    size_t sc_1l     = (size_t)cap * 2ULL * 8ULL * sizeof(uint16_t);
    uint32_t has_idx = (e->has_indexer && e->max_ctx > 2051u) ? 1u : 0u;
    size_t idx_raw   = has_idx ? (11ULL * 3ULL * 128ULL * sizeof(float)) : 0ULL;
    size_t idx_pl_1l = has_idx ? ((size_t)(cap >> 2) * 128ULL * sizeof(uint16_t)) : 0ULL;
    size_t df_bytes  = (e->has_dflash2 && !e->df2_shed) ? (2ULL * dflash2_ring_bytes()) : 0ULL;
    return tok_bytes + S_bytes + cs_bytes + ple_bytes + mtp_bytes +
           22ULL * (kv_1l + sc_1l) + idx_raw + 11ULL * idx_pl_1l + df_bytes;
}

static size_t prefix_slot_actual_bytes(MalmQwen4Engine *e, const MalmPrefixSlot *s) {
    if (!e || !s || s->cap == 0u) return 0ULL;
    size_t tok_bytes = (size_t)s->cap * sizeof(uint32_t);
    size_t S_bytes   = s->gdn_S ? e->b_gdn_S.length : 0ULL;
    size_t cs_bytes  = s->gdn_cstate ? e->b_gdn_cstate.length : 0ULL;
    size_t ple_bytes = s->ple_hist ? e->b_ple_hist.length : 0ULL;
    size_t mtp_bytes = s->mtp_h_pending ? e->b_mtp_h_pending.length : 0ULL;
    size_t kv_1l     = (size_t)s->cap * 2ULL * 256ULL * sizeof(int8_t);
    size_t sc_1l     = (size_t)s->cap * 2ULL * 8ULL * sizeof(uint16_t);
    size_t total = tok_bytes + S_bytes + cs_bytes + ple_bytes + mtp_bytes;
    for (uint32_t l = 0; l < 10u; ++l) {
        if (s->K_cache[l])  total += kv_1l;
        if (s->V_cache[l])  total += kv_1l;
        if (s->K_scales[l]) total += sc_1l;
        if (s->V_scales[l]) total += sc_1l;
    }
    if (s->mtp_K_cache)  total += kv_1l;
    if (s->mtp_V_cache)  total += kv_1l;
    if (s->mtp_K_scales) total += sc_1l;
    if (s->mtp_V_scales) total += sc_1l;
    if (s->idx_k_raw)    total += 11ULL * 3ULL * 128ULL * sizeof(float);
    size_t idx_pl_1l = (size_t)(s->cap >> 2) * 128ULL * sizeof(uint16_t);
    for (uint32_t l = 0; l < 11u; ++l) {
        if (s->idx_k_pool[l]) total += idx_pl_1l;
    }
    if (s->df_K_ring) total += dflash2_ring_bytes();
    if (s->df_V_ring) total += dflash2_ring_bytes();
    return total;
}

static void prefix_slot_reconcile_bytes(MalmQwen4Engine *e, MalmPrefixSlot *dst) {
    size_t actual = prefix_slot_actual_bytes(e, dst);
    if (e->prefix_cache_bytes >= dst->bytes_used) e->prefix_cache_bytes -= dst->bytes_used;
    else e->prefix_cache_bytes = 0ULL;
    dst->bytes_used = actual;
    e->prefix_cache_bytes += actual;
}

static int prefix_realloc_buf(void **ptr, size_t new_bytes) {
    void *q = realloc(*ptr, new_bytes);
    if (!q) return 0;
    *ptr = q;
    return 1;
}

static int prefix_grow_slot_cap(MalmQwen4Engine *e, MalmPrefixSlot *dst, uint32_t new_cap) {
    size_t tok_bytes = (size_t)new_cap * sizeof(uint32_t);
    size_t kv_1l     = (size_t)new_cap * 2ULL * 256ULL * sizeof(int8_t);
    size_t sc_1l     = (size_t)new_cap * 2ULL * 8ULL * sizeof(uint16_t);
    uint32_t has_idx = (e->has_indexer && e->max_ctx > 2051u) ? 1u : 0u;
    size_t idx_pl_1l = has_idx ? ((size_t)(new_cap >> 2) * 128ULL * sizeof(uint16_t)) : 0ULL;

    if (!prefix_realloc_buf((void **)&dst->tokens, tok_bytes)) return 0;
    for (uint32_t l = 0; l < 10u; ++l) {
        if (!prefix_realloc_buf(&dst->K_cache[l], kv_1l)) return 0;
        if (!prefix_realloc_buf(&dst->V_cache[l], kv_1l)) return 0;
        if (!prefix_realloc_buf(&dst->K_scales[l], sc_1l)) return 0;
        if (!prefix_realloc_buf(&dst->V_scales[l], sc_1l)) return 0;
    }
    if (!prefix_realloc_buf(&dst->mtp_K_cache, kv_1l)) return 0;
    if (!prefix_realloc_buf(&dst->mtp_V_cache, kv_1l)) return 0;
    if (!prefix_realloc_buf(&dst->mtp_K_scales, sc_1l)) return 0;
    if (!prefix_realloc_buf(&dst->mtp_V_scales, sc_1l)) return 0;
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
    if (!malm_qwen4_kv_buffers_present(e)) return;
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
    uint32_t kv_cap   = engine_kv_cap(e);
    size_t kv_tok_sz  = 2ULL * 256ULL * sizeof(int8_t);   // 512 B/tok (Q8_0_v2)
    size_t sc_tok_sz  = 2ULL * 8ULL * sizeof(uint16_t);   // 32 B/tok (Q8_0_v2)
    size_t kv_stride  = (size_t)kv_cap * kv_tok_sz;
    size_t sc_stride  = (size_t)kv_cap * sc_tok_sz;
    size_t pl_stride  = (size_t)engine_idx_pool_blocks(kv_cap) * 128ULL * sizeof(uint16_t);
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

        if (e->has_mtp) {
            // Lazily allocate optional MTP buffers if slot originated from a !has_mtp disk snapshot.
            size_t kv_cap_1l = (size_t)dst->cap * kv_tok_sz;
            size_t sc_cap_1l = (size_t)dst->cap * sc_tok_sz;
            if (!dst->mtp_h_pending) dst->mtp_h_pending = malloc(mtp_bytes);
            if (!dst->mtp_K_cache)   dst->mtp_K_cache   = malloc(kv_cap_1l);
            if (!dst->mtp_V_cache)   dst->mtp_V_cache   = malloc(kv_cap_1l);
            if (sc_cap_1l && !dst->mtp_K_scales) dst->mtp_K_scales = malloc(sc_cap_1l);
            if (sc_cap_1l && !dst->mtp_V_scales) dst->mtp_V_scales = malloc(sc_cap_1l);
            if (!dst->mtp_h_pending || !dst->mtp_K_cache || !dst->mtp_V_cache ||
                (sc_cap_1l && (!dst->mtp_K_scales || !dst->mtp_V_scales))) {
                evict_slot(e, (uint32_t)target);
                return;
            }
        }

        uint32_t delta_len = len - old_len;
        memcpy(dst->tokens + old_len, e->live_tokens + old_len, (size_t)delta_len * sizeof(uint32_t));
        memcpy(dst->gdn_S, e->b_gdn_S.contents, S_bytes);
        memcpy(dst->gdn_cstate, e->b_gdn_cstate.contents, cs_bytes);
        memcpy(dst->ple_hist, e->b_ple_hist.contents, ple_bytes);
        if (dst->mtp_h_pending && e->b_mtp_h_pending) {
            memcpy(dst->mtp_h_pending, e->b_mtp_h_pending.contents, mtp_bytes);
        }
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
        if (dst->mtp_K_cache && dst->mtp_V_cache && e->b_mtp_K_cache && e->b_mtp_V_cache) {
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
            if (dst->mtp_K_scales && dst->mtp_V_scales && e->b_mtp_K_scales && e->b_mtp_V_scales) {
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
        if (e->has_dflash2) dflash2_prefix_slot_save(e, dst);
        prefix_slot_reconcile_bytes(e, dst);
        dst->last_used = ++e->prefix_lru_tick;
        e->prefix_delta_saves++;
        e->prefix_kv_bytes_copied += copied_kv;
        sync_prefix_ram_stats(e);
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
    if (e->has_dflash2) dflash2_prefix_slot_save(e, dst);
    dst->is_sys_anchor = is_sys_anchor;
    dst->last_used     = ++e->prefix_lru_tick;
    dst->bytes_used    = 0ULL;
    prefix_slot_reconcile_bytes(e, dst);
    e->prefix_kv_bytes_copied += copied_kv;
    sync_prefix_ram_stats(e);
    if (e->disk_cache && (dst->is_sys_anchor || dst->len >= 2048u)) {
        int drc = malm_disk_cache_save_async(e->disk_cache, dst);
        if (getenv("MALM_PREFIX_DEBUG")) {
            fprintf(stderr, "[PREFIX] disk_save_async len=%u anchor=%u df=%u rc=%d\n",
                    dst->len, dst->is_sys_anchor, dst->df_valid, drc);
        }
    }
}

static int restore_prefix_slot_for_target(MalmQwen4Engine *e, uint32_t slot_idx, uint32_t target_tokens) {
    flush_pending_post_cb(e);
    MalmPrefixSlot *src = &e->prefix_slots[slot_idx];
    uint32_t len = src->len;
    uint32_t want = (target_tokens > len) ? target_tokens : len;
    if (!malm_qwen4_fit_kv_cap_reset(e, want, 0u)) {
        return 0;
    }
    if (!malm_qwen4_kv_buffers_present(e)) {
        e->last_error_code = MALM_ERR_INVALID_STATE;
        return 0;
    }
    uint32_t kv_cap = engine_kv_cap(e);
    size_t kv_1l = (size_t)len * 2ULL * 256ULL * sizeof(int8_t);
    size_t kv_stride = (size_t)kv_cap * 2ULL * 256ULL * sizeof(int8_t);

    e->gdn_tape_pending = 0u;
    memcpy(e->b_gdn_S.contents, src->gdn_S, e->b_gdn_S.length);
    memcpy(e->b_gdn_cstate.contents, src->gdn_cstate, e->b_gdn_cstate.length);
    memcpy(e->b_ple_hist.contents, src->ple_hist, e->b_ple_hist.length);
    if (src->mtp_h_pending && e->b_mtp_h_pending) {
        memcpy(e->b_mtp_h_pending.contents, src->mtp_h_pending, e->b_mtp_h_pending.length);
    } else if (e->b_mtp_h_pending) {
        memset(e->b_mtp_h_pending.contents, 0, e->b_mtp_h_pending.length);
    }
    if (e->engram) malm_engram_restore_state(e->engram, src->engram);

    uint8_t *dstK = (uint8_t *)e->b_K_cache.contents;
    uint8_t *dstV = (uint8_t *)e->b_V_cache.contents;
    for (uint32_t l = 0; l < 10u; ++l) {
        memcpy(dstK + (size_t)l * kv_stride, src->K_cache[l], kv_1l);
        memcpy(dstV + (size_t)l * kv_stride, src->V_cache[l], kv_1l);
    }
    if (src->mtp_K_cache && src->mtp_V_cache && e->b_mtp_K_cache && e->b_mtp_V_cache) {
        memcpy(e->b_mtp_K_cache.contents, src->mtp_K_cache, kv_1l);
        memcpy(e->b_mtp_V_cache.contents, src->mtp_V_cache, kv_1l);
    }
    size_t sc_1l = (size_t)len * 2ULL * 8ULL * sizeof(uint16_t);
    size_t sc_stride = (size_t)kv_cap * 2ULL * 8ULL * sizeof(uint16_t);
    if (src->K_scales[0] && src->V_scales[0]) {
        uint8_t *dstKs = (uint8_t *)e->b_K_scales.contents;
        uint8_t *dstVs = (uint8_t *)e->b_V_scales.contents;
        for (uint32_t l = 0; l < 10u; ++l) {
            if (src->K_scales[l] && src->V_scales[l]) {
                memcpy(dstKs + (size_t)l * sc_stride, src->K_scales[l], sc_1l);
                memcpy(dstVs + (size_t)l * sc_stride, src->V_scales[l], sc_1l);
            }
        }
    }
    if (src->mtp_K_scales && src->mtp_V_scales && e->b_mtp_K_scales && e->b_mtp_V_scales) {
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
        size_t pl_stride = (size_t)engine_idx_pool_blocks(kv_cap) * 128ULL * sizeof(uint16_t);
        uint8_t *dstP = (uint8_t *)e->b_idx_k_pool_cache.contents;
        for (uint32_t l = 0; l < 11u; ++l) {
            memcpy(dstP + (size_t)l * pl_stride, src->idx_k_pool[l], idx_pl_1l);
        }
    }

    e->mtp_ready      = src->mtp_ready;
    e->rope_pos_delta = src->rope_pos_delta;
    e->live_img_sig   = src->img_sig;
    if (e->has_dflash2 && !e->df2_shed) dflash2_prefix_slot_restore(e, src);
    malm_hybrid_spec_reset(&e->hybrid_spec);
    e->last_cb_error = 0u;
    if (e->live_tokens && src->tokens) {
        memcpy(e->live_tokens, src->tokens, (size_t)len * sizeof(uint32_t));
    }
    e->live_len = e->live_tokens ? len : 0u;
    sync_draft_history_rebuild(e);
    src->last_used = ++e->prefix_lru_tick;
    return 1;
}

static int restore_prefix_slot(MalmQwen4Engine *e, uint32_t slot_idx) {
    return restore_prefix_slot_for_target(e, slot_idx, e->prefix_slots[slot_idx].len);
}

uint32_t malm_qwen4_prefill_cached_ex(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t sys_prefix_len,
    uint32_t compute_last_logits
) {
    if (!eng_handle) return 0xFFFFFFFFu;
    if (!tokens || n_tokens == 0) {
        @autoreleasepool {
            MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
            e->last_error_code = MALM_ERR_INVALID_STATE;
        }
        return 0xFFFFFFFFu;
    }
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
            malm_qwen4_set_resident(eng_handle, 1u);
        }
        // Drain any trailing async post-verify CB from the PREVIOUS request before inspecting live_len!
        // If that trailing CB errored, discard the previous request's stale live GPU state cleanly so
        // this new request restores from a clean RAM/NVMe slot or cold-prefills instead of failing.
        if (flush_pending_post_cb(e)) {
            reset_live_state(e);
            e->last_error_code = MALM_ERR_NONE;
        }
        flush_pending_warmup_cb(e);
        if (e->ms_active) {
            ms_force_exit_for_solo(e);
        }
        dflash2_reset_alpha(e);
        uint32_t start_pos = 0u;
        set_prefill_progress(e, 2u, 0u, (uint32_t)n_tokens, 0u, 0.0);

        // 1. Check live GPU state first (0 ms copy!)
        uint32_t df2_covers = (e->has_dflash2 && !e->df2_shed && n_tokens <= 8192u) ? 1u : 0u;
        uint32_t live_df2_ok = (df2_covers &&
            ((e->df_ring_len == e->live_len && e->df_pend_count == 0u) ||
             (n_tokens > (uint64_t)e->live_len && n_tokens - (uint64_t)e->live_len >= MALM_DF2_RING_SIZE))) ? 1u : 0u;
        uint32_t live_draft_ok = live_df2_ok ? 1u : (!e->has_mtp || e->mtp_ready);
        uint32_t disk_hit = 0u;
        if (e->live_len > 0u &&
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
            for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
                MalmPrefixSlot *s = &e->prefix_slots[i];
                uint32_t slot_df2_ok = (df2_covers &&
                    ((s->df_valid && s->df_ring_len == s->len) ||
                     (n_tokens > (uint64_t)s->len && n_tokens - (uint64_t)s->len >= MALM_DF2_RING_SIZE))) ? 1u : 0u;
                uint32_t slot_draft_ok = slot_df2_ok ? 1u : (!e->has_mtp || s->mtp_ready);
                if (s->len > best_len && s->img_sig == 0u && (uint64_t)s->len < n_tokens && s->len < e->max_ctx &&
                    slot_draft_ok && s->tokens &&
                    memcmp(s->tokens, tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
                    best_len = s->len;
                    best_slot = (int32_t)i;
                }
            }
            // 3. Save outgoing live session BEFORE switching/resetting — unless the incoming request is
            //    continuing from a non-anchor checkpoint of this SAME conversation whose live tail contains
            //    a </think> block (so we neither lose interleaved sessions sharing a sys_anchor nor save a dead <think> tail!).
            if (e->live_len >= 64u && live_draft_ok) {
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
            if (e->disk_cache && n_tokens > 64u) {
                uint32_t max_match = (uint32_t)(n_tokens - 1u);
                if (max_match >= e->max_ctx) max_match = e->max_ctx - 1u;
                uint32_t req_mtp = (!df2_covers && e->has_mtp) ? 1u : 0u;
                uint32_t eff_req_mtp = req_mtp;
                MalmDiskCacheMatch dm;
                int found_dm = (max_match > best_len) ? malm_disk_cache_find_best_ex(
                    e->disk_cache, tokens, (uint32_t)n_tokens, max_match, 0ULL, eff_req_mtp, &dm
                ) : 0;
                if (found_dm && eff_req_mtp == 0u && e->has_mtp && !dm.mtp_ready &&
                    !(df2_covers && (dm.df_valid || (n_tokens > (uint64_t)dm.n_tokens && n_tokens - (uint64_t)dm.n_tokens >= MALM_DF2_RING_SIZE)))) {
                    // Longest entry has stale DFlash2 ring and no MTP KV: fall back to longest mtp_ready anchor!
                    eff_req_mtp = 1u;
                    found_dm = malm_disk_cache_find_best_ex(
                        e->disk_cache, tokens, (uint32_t)n_tokens, max_match, 0ULL, eff_req_mtp, &dm
                    );
                }
                if (found_dm &&
                    dm.n_tokens > best_len && dm.n_tokens < e->max_ctx &&
                    (!e->has_mtp || dm.mtp_ready ||
                     (df2_covers && (dm.df_valid || (n_tokens > (uint64_t)dm.n_tokens && n_tokens - (uint64_t)dm.n_tokens >= MALM_DF2_RING_SIZE))))) {
                    MalmPrefixSnapshot loaded;
                    memset(&loaded, 0, sizeof(loaded));
                    if (malm_disk_cache_find_and_load_ex(e->disk_cache, tokens, (uint32_t)n_tokens,
                                                         max_match, 0ULL, eff_req_mtp, &loaded) == MALM_DISK_CACHE_OK &&
                        loaded.len > best_len && loaded.len < e->max_ctx &&
                        (!e->has_mtp || loaded.mtp_ready ||
                         (df2_covers && ((loaded.df_valid && loaded.df_ring_len == loaded.len) ||
                                         (n_tokens > (uint64_t)loaded.len && n_tokens - (uint64_t)loaded.len >= MALM_DF2_RING_SIZE))))) {
                        size_t max_bytes = MALM_PREFIX_MAX_BYTES;
                        const char *env_mb = getenv("MALM_CACHE_MAX_MB");
                        if (env_mb && atol(env_mb) >= 256) max_bytes = (size_t)atol(env_mb) * 1024ULL * 1024ULL;
                        int32_t vic = find_lru_victim_slot(e, 1u, -1);
                        if (vic < 0) vic = find_lru_victim_slot(e, 0u, -1);
                        if (vic >= 0) {
                            evict_slot(e, (uint32_t)vic);
                            if (prefix_evict_until_fits(e, loaded.bytes_used, max_bytes, loaded.is_sys_anchor, vic, -1)) {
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
                    } else {
                        malm_prefix_snapshot_free(&loaded);
                    }
                }
            }
            if (best_slot >= 0 && restore_prefix_slot_for_target(e, (uint32_t)best_slot, (uint32_t)n_tokens)) {
                start_pos = best_len;
                e->prefix_hits++;
                e->prefix_tokens_saved += (uint64_t)start_pos;
            } else {
                reset_live_state(e);
                start_pos = 0u;
                disk_hit = 0u;
            }
        }

        sync_prefix_ram_stats(e);
        {
            uint32_t csrc = (start_pos == 0u) ? 0u : (disk_hit ? 2u : 1u);
            set_prefill_progress(e, 2u, csrc, (uint32_t)n_tokens, start_pos, 0.0);
        }

        if (getenv("MALM_PREFIX_DEBUG")) {
            fprintf(stderr, "[PREFIX] total=%llu cached=%u new=%llu sys=%u disk_hit=%u cache_mb=%.1f hits=%llu saved_tot=%llu\n",
                    (unsigned long long)n_tokens, start_pos, (unsigned long long)(n_tokens - start_pos),
                    sys_prefix_len, disk_hit, (double)e->prefix_cache_bytes / (1024.0 * 1024.0),
                    (unsigned long long)e->prefix_hits, (unsigned long long)e->prefix_tokens_saved);
        }

        // 4. Optional system+tools anchor snapshot: split prefill at sys_prefix_len once so ANY future
        //    new session with the same OpenCode/pi system prompt cold-starts in <1s!
        e->prefill_min_kv_tokens = (n_tokens <= (uint64_t)e->max_ctx) ? (uint32_t)n_tokens : e->max_ctx;
        if (sys_prefix_len >= 512u && (uint64_t)sys_prefix_len < n_tokens && start_pos < sys_prefix_len) {
            uint32_t anchor_rc = malm_qwen4_prefill_batch(
                eng_handle, tokens + start_pos, (uint64_t)(sys_prefix_len - start_pos), start_pos, 0u
            );
            if (anchor_rc == 0xFFFFFFFFu || anchor_rc == 0xFFFFFFFEu) {
                e->prefill_min_kv_tokens = 0u;
                if (anchor_rc == 0xFFFFFFFFu) {
                    uint32_t err_keep = (e->last_error_code != MALM_ERR_NONE) ? e->last_error_code : MALM_ERR_GPU_CB;
                    reset_live_state(e);
                    e->last_error_code = err_keep;
                }
                return anchor_rc;
            }
            save_live_to_prefix_cache(e, 1u, -1);
            start_pos = sys_prefix_len;
        }

        uint32_t next_tok = malm_qwen4_prefill_batch(
            eng_handle, tokens + start_pos, n_tokens - (uint64_t)start_pos, start_pos, compute_last_logits
        );
        e->prefill_min_kv_tokens = 0u;

        // 5. Save turn-boundary checkpoint so Thinking: Low/High/Medium follow-ups survive <think> stripping!
        if (next_tok != 0xFFFFFFFFu && next_tok != 0xFFFFFFFEu && e->live_len == (uint32_t)n_tokens) {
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
    if (!eng_handle) {
        if (out_final_kv_len) *out_final_kv_len = 0u;
        return 0xFFFFFFFFu;
    }
    if (!tokens || n_tokens == 0) {
        if (out_final_kv_len) *out_final_kv_len = 0u;
        @autoreleasepool {
            MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
            e->last_error_code = MALM_ERR_INVALID_STATE;
        }
        return 0xFFFFFFFFu;
    }
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        e->last_cb_error = 0u;
        e->engram_err_seen = malm_engram_io_errors(e->engram);
        if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
            malm_qwen4_set_resident(eng_handle, 1u);
        }
        // Drain any trailing async post-verify CB from the PREVIOUS request: if it errored,
        // discard the stale live state cleanly so this new multimodal request can proceed safely.
        if (flush_pending_post_cb(e)) {
            reset_live_state(e);
            e->last_error_code = MALM_ERR_NONE;
        } else {
            flush_pending_gdn_tape(e);
            if (e->last_cb_error) {
                reset_live_state(e);
                e->last_error_code = MALM_ERR_NONE;
            }
        }
        flush_pending_warmup_cb(e);
        if (e->ms_active) {
            ms_force_exit_for_solo(e);
        }
        if (n_images == 0 || !img_urls_packed || !img_url_lens || !e->vision_handle) {
            if (out_final_kv_len) *out_final_kv_len = (uint32_t)n_tokens;
            return malm_qwen4_prefill_cached_ex(eng_handle, tokens, n_tokens, sys_prefix_len, compute_last_logits);
        }
        if (!malm_qwen4_ensure_vision_scratch(e)) {
            e->last_error_code = MALM_ERR_KV_ALLOC;
            if (out_final_kv_len) *out_final_kv_len = 0u;
            return 0xFFFFFFFFu;
        }

        // 1. Encode each image URL/path via Metal 3.1 Qwen3-VL ViT + merger (with 8-slot LRU cache)
        set_prefill_progress(e, 1u, 0u, (uint32_t)n_tokens, 0u, 0.0);
        double t_vis0 = CFAbsoluteTimeGetCurrent();
        uint32_t n_img = (uint32_t)n_images;
        MalmImgSpan *spans = (MalmImgSpan *)calloc(n_img, sizeof(MalmImgSpan));
        if (!spans) {
            e->last_error_code = MALM_ERR_KV_ALLOC;
            if (out_final_kv_len) *out_final_kv_len = 0u;
            return 0xFFFFFFFFu;
        }
        uint64_t url_off = 0u;
        uint32_t ok_encode = 1u;
        uint32_t vis_cancelled = 0u;
        for (uint32_t i = 0u; i < n_img; ++i) {
            if (e->cancel_fd >= 0 && malm_eng_peer_closed(e->cancel_fd)) {
                vis_cancelled = 1u;
                ok_encode = 0u;
                break;
            }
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
                uint32_t ve = malm_vision_last_error(e->vision_handle);
                if (ve == MALM_VIS_ERR_GPU_CB) {
                    e->last_error_code = MALM_ERR_GPU_CB;
                } else if (ve == MALM_VIS_ERR_ALLOC) {
                    e->last_error_code = MALM_ERR_KV_ALLOC;
                } else if (ve == MALM_VIS_ERR_IO) {
                    e->last_error_code = MALM_ERR_INVALID_STATE;
                } else {
                    e->last_error_code = MALM_ERR_INVALID_INPUT;
                }
                fprintf(stderr, "malm_qwen4: vision encode failed for image %u (len=%u, vis_err=%u)\n", i, ulen, ve);
                ok_encode = 0u;
                break;
            }
        }
        double vis_ms = (CFAbsoluteTimeGetCurrent() - t_vis0) * 1000.0;
        if (!ok_encode) {
            for (uint32_t i = 0u; i < n_img; ++i) free(spans[i].embd);
            free(spans);
            if (out_final_kv_len) *out_final_kv_len = 0u;
            return vis_cancelled ? 0xFFFFFFFEu : 0xFFFFFFFFu;
        }
        set_prefill_progress(e, 2u, 0u, (uint32_t)n_tokens, 0u, vis_ms);
        dflash2_reset_alpha(e);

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
        if (exp_len == 0u || exp_len >= (uint64_t)e->max_ctx) {
            fprintf(stderr, "malm_qwen4: multimodal prompt (%llu tokens) exceeds max_ctx=%u\n",
                    (unsigned long long)exp_len, e->max_ctx);
            e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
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
            e->last_error_code = MALM_ERR_KV_ALLOC;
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
        uint32_t disk_hit = 0u;
        uint32_t df2_covers = (e->has_dflash2 && !e->df2_shed && cur_kv <= 8192u) ? 1u : 0u;
        uint32_t live_df2_ok = (df2_covers &&
            ((e->df_ring_len == e->live_len && e->df_pend_count == 0u) ||
             (cur_kv > e->live_len && cur_kv - e->live_len >= MALM_DF2_RING_SIZE))) ? 1u : 0u;
        uint32_t live_draft_ok = live_df2_ok ? 1u : (!e->has_mtp || e->mtp_ready);
        int live_strad = 0;
        uint64_t live_want_sig = (e->live_len > 0u && e->live_len < cur_kv)
            ? compute_img_sig_upto(spans, icur, e->live_len, &live_strad) : 0u;

        if (e->live_len > 0u &&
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
            for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
                MalmPrefixSlot *s = &e->prefix_slots[i];
                uint32_t slot_df2_ok = (df2_covers &&
                    ((s->df_valid && s->df_ring_len == s->len) ||
                     (cur_kv > s->len && cur_kv - s->len >= MALM_DF2_RING_SIZE))) ? 1u : 0u;
                uint32_t slot_draft_ok = slot_df2_ok ? 1u : (!e->has_mtp || s->mtp_ready);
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
            if (e->live_len >= 64u && live_draft_ok) {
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
            if (e->disk_cache && cur_kv > 64u) {
                uint32_t max_match = cur_kv - 1u;
                if (max_match >= e->max_ctx) max_match = e->max_ctx - 1u;
                uint32_t req_mtp = (!df2_covers && e->has_mtp) ? 1u : 0u;
                uint64_t cand_sigs[2] = { full_img_sig, 0ULL };
                uint32_t cand_max[2]  = { max_match, (icur > 0u && spans[0].start_kv < max_match) ? spans[0].start_kv : max_match };
                uint32_t n_cands = (full_img_sig != 0ULL) ? 2u : 1u;
                for (uint32_t ci = 0u; ci < n_cands; ++ci) {
                    uint32_t eff_req_mtp = req_mtp;
                    MalmDiskCacheMatch dm;
                    int found_dm = (cand_max[ci] > best_len) ? malm_disk_cache_find_best_ex(
                        e->disk_cache, exp_tokens, cur_kv, cand_max[ci], cand_sigs[ci], eff_req_mtp, &dm
                    ) : 0;
                    if (found_dm && eff_req_mtp == 0u && e->has_mtp && !dm.mtp_ready &&
                        !(df2_covers && (dm.df_valid || (cur_kv > dm.n_tokens && cur_kv - dm.n_tokens >= MALM_DF2_RING_SIZE)))) {
                        eff_req_mtp = 1u;
                        found_dm = malm_disk_cache_find_best_ex(
                            e->disk_cache, exp_tokens, cur_kv, cand_max[ci], cand_sigs[ci], eff_req_mtp, &dm
                        );
                    }
                    if (found_dm &&
                        dm.n_tokens > best_len && dm.n_tokens < e->max_ctx &&
                        (!e->has_mtp || dm.mtp_ready ||
                         (df2_covers && (dm.df_valid || (cur_kv > dm.n_tokens && cur_kv - dm.n_tokens >= MALM_DF2_RING_SIZE))))) {
                        int dstrad = 0;
                        uint64_t want_sig = compute_img_sig_upto(spans, icur, dm.n_tokens, &dstrad);
                        if (!dstrad && dm.img_sig == want_sig) {
                            MalmPrefixSnapshot loaded;
                            memset(&loaded, 0, sizeof(loaded));
                            if (malm_disk_cache_find_and_load_ex(e->disk_cache, exp_tokens, cur_kv,
                                                                 cand_max[ci], cand_sigs[ci], eff_req_mtp, &loaded) == MALM_DISK_CACHE_OK &&
                                loaded.len > best_len && loaded.len < e->max_ctx &&
                                (!e->has_mtp || loaded.mtp_ready ||
                                 (df2_covers && ((loaded.df_valid && loaded.df_ring_len == loaded.len) ||
                                                 (cur_kv > loaded.len && cur_kv - loaded.len >= MALM_DF2_RING_SIZE))))) {
                                size_t max_bytes = MALM_PREFIX_MAX_BYTES;
                                const char *env_mb = getenv("MALM_CACHE_MAX_MB");
                                if (env_mb && atol(env_mb) >= 256) max_bytes = (size_t)atol(env_mb) * 1024ULL * 1024ULL;
                                int32_t vic = find_lru_victim_slot(e, 1u, -1);
                                if (vic < 0) vic = find_lru_victim_slot(e, 0u, -1);
                                if (vic >= 0) {
                                    evict_slot(e, (uint32_t)vic);
                                    if (prefix_evict_until_fits(e, loaded.bytes_used, max_bytes, loaded.is_sys_anchor, vic, -1)) {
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
                            } else {
                                malm_prefix_snapshot_free(&loaded);
                            }
                        }
                    }
                }
            }
            if (best_slot >= 0 && restore_prefix_slot_for_target(e, (uint32_t)best_slot, cur_kv)) {
                start_pos = best_len;
                e->prefix_hits++;
                e->prefix_tokens_saved += (uint64_t)start_pos;
            } else {
                reset_live_state(e);
                start_pos = 0u;
                disk_hit = 0u;
            }
        }

        sync_prefix_ram_stats(e);
        {
            uint32_t csrc = (start_pos == 0u) ? 0u : (disk_hit ? 2u : 1u);
            set_prefill_progress(e, 2u, csrc, cur_kv, start_pos, vis_ms);
        }

        // Optional system+tools anchor snapshot (strictly before first image)
        uint32_t cancelled = 0u;
        uint32_t failed = 0u;
        if (eff_sys >= 512u && eff_sys < cur_kv && start_pos < eff_sys &&
            (icur == 0u || eff_sys <= spans[0].start_kv)) {
            e->prefill_min_kv_tokens = cur_kv;
            uint32_t anchor_rc = malm_qwen4_prefill_batch(
                eng_handle, exp_tokens + start_pos, (uint64_t)(eff_sys - start_pos), start_pos, 0u
            );
            e->prefill_min_kv_tokens = 0u;
            if (anchor_rc == 0xFFFFFFFEu) {
                cancelled = 1u;
            } else if (anchor_rc == 0xFFFFFFFFu) {
                uint32_t err_keep = (e->last_error_code != MALM_ERR_NONE) ? e->last_error_code : MALM_ERR_GPU_CB;
                reset_live_state(e);
                e->last_error_code = err_keep;
                failed = 1u;
            } else {
                save_live_to_prefix_cache(e, 1u, -1);
                start_pos = eff_sys;
            }
        }

        // 5. Stream remaining tokens [start_pos .. cur_kv) through batched trunk + blk.40 MTP with 3D IMROPE!
        uint32_t mtp_env_disable = (e->env_mtp_k_override == 0) ? 1u : 0u;
        uint32_t need_mtp = malm_hybrid_spec_need_mtp_state(&e->hybrid_spec);
        uint32_t do_mtp = (need_mtp && !mtp_env_disable && (start_pos == 0u || e->mtp_ready)) ? 1u : 0u;
        if (!cancelled && !failed) {
            int kv_ok = (start_pos == 0u)
                ? malm_qwen4_fit_kv_cap_reset(e, cur_kv, 0u)
                : malm_qwen4_ensure_kv_cap(e, cur_kv, start_pos);
            if (!kv_ok) {
                if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_KV_ALLOC;
                failed = 1u;
            }
        }

        uint32_t mm_max_chunk = MALM_MAX_BATCH;
        uint32_t mm_df2_win_lo = (cur_kv > MALM_DF2_RING_SIZE) ? (cur_kv - MALM_DF2_RING_SIZE) : 0u;
        uint32_t mm_df2_ring_complete = (e->df_ring_len >= start_pos || start_pos <= mm_df2_win_lo) ? 1u : 0u;
        if (!cancelled && !failed && e->has_dflash2 && !e->df2_shed && !mm_df2_ring_complete) {
            dflash2_reset_live(e);
        }

        uint32_t pos = start_pos;
        while (!cancelled && !failed && pos < cur_kv) {
            if (e->cancel_fd >= 0 && malm_eng_peer_closed(e->cancel_fd)) {
                cancelled = 1u;
                reset_live_state(e);
                break;
            }
            uint32_t chunk = (cur_kv - pos > mm_max_chunk) ? mm_max_chunk : (cur_kv - pos);
            uint32_t is_last_chunk = (pos + chunk == cur_kv) ? 1u : 0u;
            uint32_t logits_mode = (is_last_chunk && compute_last_logits) ? 1u : 0u;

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

            uint32_t need_df2_tap = (e->has_dflash2 && !e->df2_shed && mm_df2_ring_complete && (pos + chunk + MALM_DF2_RING_SIZE > cur_kv)) ? 1u : 0u;
            if (need_df2_tap && !dflash2_ensure_tap_cap(e, chunk)) {
                need_df2_tap = 0u;
            }
            e->df_skip_tap_capture = need_df2_tap ? 0u : 1u;
            e->mrope_active        = 1u;
            e->img_override_active = chunk_has_img;
            run_trunk_batch_internal(e, exp_tokens + pos, chunk, pos, logits_mode, 0u, 0u);
            e->df_skip_tap_capture = 0u;
            if (e->last_cb_error) {
                if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
                malm_engram_wait(e->engram);
                e->mrope_active        = 0u;
                e->img_override_active = 0u;
                e->live_len            = 0u;
                e->live_img_sig        = 0u;
                e->rope_pos_delta      = 0;
                sync_draft_history_reset(e);
                failed = 1u;
                break;
            }
            if (need_df2_tap) {
                uint32_t win_lo = (cur_kv > MALM_DF2_RING_SIZE) ? (cur_kv - MALM_DF2_RING_SIZE) : 0u;
                uint32_t skip = (pos < win_lo) ? (win_lo - pos) : 0u;
                dflash2_commit_ctx_sync(e, skip, chunk - skip, pos + skip);
                if (e->last_cb_error) {
                    if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
                    malm_engram_wait(e->engram);
                    e->mrope_active        = 0u;
                    e->img_override_active = 0u;
                    e->live_len            = 0u;
                    e->live_img_sig        = 0u;
                    e->rope_pos_delta      = 0;
                    sync_draft_history_reset(e);
                    failed = 1u;
                    break;
                }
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
        sync_engram_telemetry_stats(e);
        if (e->has_dflash2 && !e->df2_shed && e->df_tap_cap > MALM_DF2_TAP_MIN_ROWS) {
            (void)dflash2_set_tap_rows(e, MALM_DF2_TAP_MIN_ROWS);
        }

        uint32_t next_tok = cancelled ? 0xFFFFFFFEu : 0xFFFFFFFFu;
        if (!failed && !cancelled) {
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
            if (next_tok != 0xFFFFFFFFu && next_tok != 0xFFFFFFFEu && e->live_len == cur_kv) {
                save_live_to_prefix_cache(e, 0u, -1);
            }
        }

        free(exp_tokens);
        free(exp_mrope);
        free(exp_img_idx);
        free(exp_img_sub);
        for (uint32_t i = 0u; i < n_img; ++i) free(spans[i].embd);
        free(spans);

        if (out_final_kv_len) *out_final_kv_len = (failed || cancelled) ? 0u : cur_kv;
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
        e->last_error_code = MALM_ERR_NONE;
        e->last_cb_error = 0u;
        e->engram_err_seen = malm_engram_io_errors(e->engram);
        if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
            malm_qwen4_set_resident(eng_handle, 1u);
        }
        if (e->ms_active) {
            if (ms_active_slot_count(e) > 0u) {
                e->last_error_code = MALM_ERR_INVALID_STATE;
                return 0u;
            }
            ms_force_exit_for_solo(e);
        }
        if (pos >= e->max_ctx) {
            e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
            return 0u;
        }

        // Cached env overrides for spec-off / cap benchmarking:
        if (e->env_mtp_k_override >= 0) {
            if (e->env_mtp_k_override == 0) max_draft = 0u;
            else if ((uint32_t)e->env_mtp_k_override < max_draft) max_draft = (uint32_t)e->env_mtp_k_override;
        }
        const float margin_thresh = 2.0f;

        uint32_t need_mtp_state = malm_hybrid_spec_need_mtp_state(&e->hybrid_spec);
        uint32_t df2_ready = (e->has_dflash2 && !e->df2_shed && e->b_df_tap && e->b_df_K_ring &&
                              (e->df_ring_len + e->df_pend_count == pos)) ? 1u : 0u;
        uint32_t mtp_ready = (e->has_mtp && e->mtp_ready) ? 1u : 0u;
        uint32_t drafter_ready = (e->has_dflash2 && !e->df2_shed)
            ? (need_mtp_state ? (df2_ready || mtp_ready) : df2_ready)
            : mtp_ready;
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
        uint32_t tree_max_nodes = K_max + 1u;
        if (e->env_mtp_tree && K_max >= 6u && e->env_mtp_k_override < 0 &&
            pos + MALM_MAX_SPEC_M <= e->max_ctx) {
            tree_max_nodes = MALM_MAX_SPEC_M;
        }
        if (!malm_qwen4_ensure_kv_cap(e, pos + tree_max_nodes, pos)) {
            if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_KV_ALLOC;
            return 0u;
        }

        // 1. Snapshot Engram n-gram state BEFORE overlapped Engram prefetch & drafting!
        //    PLE hist and GDN cstate stay read-only during verify (mode=2 / tree kernels) ->
        //    ZERO 3.1 MiB CPU memcpy overhead and -3.10 MiB wired Metal RAM!
        double t_s0 = CFAbsoluteTimeGetCurrent();
        int32_t engram_ckpt[2] = { -1, -1 };
        malm_engram_save_state(e->engram, engram_ckpt);

        // 2. Autoregressively draft K = 1..K_max tokens using blk.40 WHILE overlapping Engram NVMe reads!
        uint32_t verify_toks[MALM_MAX_SPEC_M];
        uint32_t draft_q_ids[MALM_MAX_SPEC_M][256];
        float    draft_q_probs[MALM_MAX_SPEC_M][256];
        uint32_t draft_q_keep[MALM_MAX_SPEC_M];
        float    draft_q_chosen_p[MALM_MAX_SPEC_M];
        verify_toks[0] = last_token;

        uint32_t K = 0u;
        uint32_t used_fast_draft = 0u; // 0 = blk.40 MTP, 1 = Tool-Call Jump, 2 = O(1) SAM, 4 = DFlash2
        uint32_t sam_match_len = 0u;
        uint32_t engram_prefetched = 0u;
        uint32_t recycle_added = 0u;
        float margin0 = 0.0f;
        float last_margin = 0.0f;

        // 2a-1. Zero-cost Qwen4 <tool_call> Structural Jump-Forward Drafter (<1 us CPU, greedy & sampled!)
        {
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
        const uint32_t sam_min_len = 8u;
        if (!used_fast_draft && !do_sample &&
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

        // Adaptive Hybrid DFlash2 <-> blk.40 MTP drafter selection
        MalmHybridDrafter hybrid_choice = malm_hybrid_spec_choose(&e->hybrid_spec, pos, df2_ready, mtp_ready);

        const uint32_t tree_kv_ok = (e->p_qsa_qknorm_rope_tree_q8 != nil && e->p_qsa_attn_tree_causal_q8 != nil &&
             e->p_qsa_attn_tree_sparse_gqa8_sk_q8 != nil && e->p_spec_compact_tree_q8 != nil) ? 1u : 0u;
        const uint32_t allow_df2_tree = (tree_kv_ok && !e->mrope_active && e->rope_pos_delta == 0 &&
             e->p_gdn_recur_tree_bf16 != nil) ? 1u : 0u;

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
                    e, last_token, pos, K_max, do_sample, allow_df2_tree,
                    verify_toks + 1u, draft_q_ids, draft_q_probs, draft_q_keep, draft_q_chosen_p,
                    &df_k) && df_k > 0u) {
                K = df_k;
                used_fast_draft = 4u;
                margin0 = 1.0f;
            } else {
                malm_engram_wait(e->engram);
                malm_engram_restore_state(e->engram, engram_ckpt);
                if (e->last_cb_error) {
                    invalidate_live_state_on_spec_error(e, engram_ckpt);
                    return 0u;
                }
                uint32_t t = malm_qwen4_step(eng_handle, last_token, pos, 1u);
                if (t == 0xFFFFFFFFu) return 0u;
                out_tokens[0] = t;
                return 1u;
            }
        }

        // 2b. Otherwise draft via blk.40: Adaptive Branching Tree (MALM_MTP_TREE=1) OR legacy linear chain (=0)!
        const uint32_t can_mtp_tree = (e->env_mtp_tree && allow_df2_tree) ? 1u : 0u;
        MalmMtpTreeFinal mtp_tree_final;
        memset(&mtp_tree_final, 0, sizeof(mtp_tree_final));
        MalmMtpStochDist mtp_tree_q[MALM_MTP_TREE_MAX_NODES];
        uint32_t mtp_tree_waves = 0u;

        if (!used_fast_draft && can_mtp_tree) {
            // Overlap root Engram NVMe prefetch with Wave 0 of blk.40!
            malm_engram_fetch_async(
                e->engram,
                verify_toks[0],
                (float *)e->b_emb_ple.contents,
                NULL,
                NULL
            );
            engram_prefetched = 1u;

            uint32_t max_d = (K_max < MALM_MTP_TREE_MAX_DEPTH) ? K_max : MALM_MTP_TREE_MAX_DEPTH;
            if (!draft_mtp_tree_round(
                    e, last_token, pos, tree_max_nodes, max_d, do_sample,
                    &mtp_tree_final, do_sample ? mtp_tree_q : NULL,
                    &margin0, &last_margin, &mtp_tree_waves)) {
                malm_engram_wait(e->engram);
                malm_engram_restore_state(e->engram, engram_ckpt);
                e->mtp_ready = 0u;
                if (e->last_cb_error) {
                    invalidate_live_state_on_spec_error(e, engram_ckpt);
                    return 0u;
                }
                uint32_t t = malm_qwen4_step(eng_handle, last_token, pos, 1u);
                if (t == 0xFFFFFFFFu) return 0u;
                out_tokens[0] = t;
                return 1u;
            }

            e->spec_tree.N           = mtp_tree_final.N;
            e->spec_tree.is_branched = mtp_tree_final.is_branched;
            for (uint32_t i = 0u; i < MALM_MTP_TREE_MAX_NODES; ++i) {
                e->spec_tree.tokens[i]      = mtp_tree_final.tokens[i];
                e->spec_tree.parent[i]      = mtp_tree_final.parent[i];
                e->spec_tree.depth[i]       = mtp_tree_final.depth[i];
                e->spec_tree.anc_mask[i]    = mtp_tree_final.anc_mask[i];
                e->spec_tree.gdn_restore[i] = mtp_tree_final.gdn_restore[i];
                e->spec_tree.gdn_save[i]    = mtp_tree_final.gdn_save[i];
            }

            K = mtp_tree_final.N - 1u;
            if (!mtp_tree_final.is_branched) {
                for (uint32_t j = 0u; j < K; ++j) {
                    verify_toks[j + 1u] = mtp_tree_final.tokens[j + 1u];
                    if (do_sample) {
                        draft_q_keep[j] = mtp_tree_q[j].keep;
                        memcpy(draft_q_ids[j],   mtp_tree_q[j].ids,   (size_t)mtp_tree_q[j].keep * sizeof(uint32_t));
                        memcpy(draft_q_probs[j], mtp_tree_q[j].probs, (size_t)mtp_tree_q[j].keep * sizeof(float));
                        draft_q_chosen_p[j] = malm_mtp_dist_lookup(
                            mtp_tree_q[j].ids, mtp_tree_q[j].probs, mtp_tree_q[j].keep, verify_toks[j + 1u]
                        );
                    }
                }
            }
        } else if (!used_fast_draft) {
            e->spec_tree.N = 0u;
            e->spec_tree.is_branched = 0u;
            uint32_t draft_vocab = e->use_draft_shortlist ? MALM_DRAFT_VOCAB : 248320u;
            for (uint32_t i = 0u; i < K_max; ++i) {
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
                __unsafe_unretained id<MTLBuffer> h_in = i == 0u ? e->b_mtp_h_pending : e->b_mtp_R;
                encode_mtp_step_in_cb(e, &cb, &enc, verify_toks[i], h_in, 0ULL, e->b_mtp_R, 0ULL, pos + i, 1u);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                uint32_t post_err = flush_pending_post_cb(e);
                if (post_err || e->last_cb_error) {
                    invalidate_live_state_on_spec_error(e, engram_ckpt);
                    return 0u;
                }
                if (cb.error) {
                    fprintf(stderr, "malm_qwen4: draft CB error: %s\n", cb.error.localizedDescription.UTF8String);
                    e->last_cb_error = 1u;
                    e->last_error_code = MALM_ERR_GPU_CB;
                    invalidate_live_state_on_spec_error(e, engram_ckpt);
                    return 0u;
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

        // 2c. Zero-cost Token Recycling continuation for idle M <= 7 wave lanes when linear blk.40 stopped early!
        if (!do_sample && !used_fast_draft && !e->spec_tree.is_branched &&
            K >= 1u && K < K_max && last_margin >= 0.5f) {
            const uint32_t min_hits = 2u;
            const uint32_t max_rec = 2u;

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

        // If a zero-cost fast drafter (TOOL_JUMP/SAM) or MTP bypassed encode_dflash2_draft_round, flush pending DFlash2 taps before verify overwrites b_df_tap!
        if (e->has_dflash2 && !e->df2_shed && e->df_pend_count > 0u) {
            dflash2_flush_pending(e);
        }
        if (e->last_cb_error) {
            invalidate_live_state_on_spec_error(e, engram_ckpt);
            return 0u;
        }

        // 3. Verify all M = K + 1 tokens (Branching Tree for DFlash2 or blk.40 MTP, OR fast straight chain!)
        const uint32_t run_tree_verify = (
            (used_fast_draft == 4u || used_fast_draft == 0u) &&
            e->spec_tree.is_branched &&
            (used_fast_draft == 0u || !do_sample) &&
            tree_kv_ok && !e->mrope_active && e->rope_pos_delta == 0 && e->p_gdn_recur_tree_bf16 != nil
        ) ? 1u : 0u;
        if (run_tree_verify) {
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
            run_trunk_batch_internal(e, tr.tokens, tr.N, pos, 2u, 1u, 0u);
            e->tree_verify_active = 0u;
            if (e->last_cb_error) {
                invalidate_live_state_on_spec_error(e, engram_ckpt);
                return 0u;
            }
            e->gdn_tape_pending = 0u;
            double t_s2 = CFAbsoluteTimeGetCurrent();

            MalmMtpTreeFinal vtree;
            memset(&vtree, 0, sizeof(vtree));
            vtree.N           = tr.N;
            vtree.is_branched = tr.is_branched;
            for (uint32_t i = 0u; i < tr.N; ++i) {
                vtree.tokens[i]   = tr.tokens[i];
                vtree.parent[i]   = tr.parent[i];
                vtree.depth[i]    = tr.depth[i];
                vtree.anc_mask[i] = tr.anc_mask[i];
            }

            MalmMtpTreeVerifyOut vout;
            if (!do_sample) {
                malm_mtp_tree_verify_greedy(&vtree, (const uint32_t *)e->b_out_tok.contents, &vout);
            } else {
                const float *all_logits = (const float *)e->b_logits.contents;
                MalmMtpStochDist target_p[MALM_MTP_TREE_MAX_NODES];
                for (uint32_t i = 0u; i < tr.N; ++i) {
                    target_p[i].keep = build_truncated_dist(
                        e, all_logits + (size_t)i * (size_t)MALM_FULL_VOCAB,
                        MALM_FULL_VOCAB, 0u, target_p[i].ids, target_p[i].probs
                    );
                }
                malm_mtp_tree_verify_stochastic(&vtree, target_p, mtp_tree_q, &e->rng_state, &vout);
            }

            uint32_t n_emitted    = vout.n_emitted;
            uint32_t m            = vout.accepted;
            uint32_t need_compact = vout.need_compact;
            for (uint32_t k = 0u; k < n_emitted; ++k) {
                out_tokens[k] = vout.out_tokens[k];
            }

            int32_t new_eng[2];
            if (n_emitted == 1u) {
                new_eng[0] = engram_ckpt[1];
                new_eng[1] = (int32_t)vout.win_in_toks[0];
            } else {
                new_eng[0] = (int32_t)vout.win_in_toks[n_emitted - 2u];
                new_eng[1] = (int32_t)vout.win_in_toks[n_emitted - 1u];
            }
            malm_engram_restore_state(e->engram, new_eng);

            if (e->has_dflash2 && !e->df2_shed) {
                e->df_pend_pos0  = pos;
                e->df_pend_count = n_emitted;
            }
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
            tp.max_ctx   = engine_kv_cap(e);
            for (uint32_t k = 0u; k < n_emitted; ++k) {
                tp.win_nodes[k] = vout.win_nodes[k];
            }

            // Prepare blk.40 MTP KV catch-up staging on CPU before launching post-verify CB
            uint32_t keep_mtp_tree = (need_mtp_state && e->mtp_ready) ? 1u : 0u;
            uint32_t need_mtp_kv_tree = (keep_mtp_tree && (used_fast_draft != 0u || m >= 1u)) ? 1u : 0u;
            uint32_t post_uses_toks = 0u;
            if (keep_mtp_tree) {
                stage_mtp_row(e, vout.win_nodes[n_emitted - 1u]);
            }
            if (need_mtp_kv_tree && need_compact && e->p_mtp_embed_hnorm_b != nil) {
                const size_t R_row_bytes = 8192ULL * sizeof(float);
                uint8_t *R_base = (uint8_t *)e->b_R.contents;
                if (used_fast_draft == 0u && m >= 2u) {
                    memcpy(e->b_tokens_in.contents, vout.win_in_toks + 1u, (size_t)m * sizeof(uint32_t));
                    post_uses_toks = 1u;
                    for (uint32_t j = 0u; j < m; ++j) {
                        memcpy(R_base + (size_t)(8u + j) * R_row_bytes,
                               R_base + (size_t)vout.win_nodes[j] * R_row_bytes, R_row_bytes);
                    }
                } else if (used_fast_draft != 0u && n_emitted >= 2u) {
                    memcpy(e->b_tokens_in.contents, vout.win_in_toks, (size_t)n_emitted * sizeof(uint32_t));
                    post_uses_toks = 1u;
                    for (uint32_t j = 0u; j + 1u < n_emitted; ++j) {
                        memcpy(R_base + (size_t)(8u + j) * R_row_bytes,
                               R_base + (size_t)vout.win_nodes[j] * R_row_bytes, R_row_bytes);
                    }
                }
            }

            id<MTLCommandBuffer> pcb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            __unsafe_unretained id<MTLBuffer> spec_ghat = e->b_ple_Ghat_spec ? e->b_ple_Ghat_spec : e->b_ple_Ghat;
            [penc setComputePipelineState:e->p_ple_hist_adv_path];
            [penc setBuffer:spec_ghat     offset:0 atIndex:0];
            [penc setBuffer:e->b_ple_hist offset:0 atIndex:1];
            [penc setBytes:&tp length:sizeof(tp) atIndex:2];
            [penc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [penc setComputePipelineState:e->p_gdn_conv1d_adv_all30];
            [penc setBuffer:e->b_spec_qkvz  offset:0 atIndex:0];
            [penc setBuffer:e->b_gdn_cstate offset:0 atIndex:1];
            [penc setBytes:&tp length:sizeof(tp) atIndex:2];
            [penc dispatchThreadgroups:MTLSizeMake(64, 30, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (need_compact) {
                // Only launch TGs 40..49 (b_df_tap compaction) when DFlash2 tap buffer is live!
                uint32_t compact_tgs = (e->has_dflash2 && !e->df2_shed && e->b_df_tap) ? 50u : 40u;
                id<MTLBuffer> df_tap_arg = (compact_tgs == 50u) ? e->b_df_tap : e->b_R;
                [penc setComputePipelineState:e->p_spec_compact_tree_q8];
                [penc setBuffer:e->b_K_cache             offset:0 atIndex:0];
                [penc setBuffer:e->b_V_cache             offset:0 atIndex:1];
                [penc setBuffer:e->b_K_scales            offset:0 atIndex:2];
                [penc setBuffer:e->b_V_scales            offset:0 atIndex:3];
                [penc setBuffer:e->b_idx_k_raw_cache     offset:0 atIndex:4];
                [penc setBuffer:e->b_spec_qkv_conv_alt   offset:0 atIndex:5];
                [penc setBuffer:e->b_spec_beta_alpha_alt offset:0 atIndex:6];
                [penc setBuffer:df_tap_arg               offset:0 atIndex:7];
                [penc setBytes:&tp length:sizeof(tp) atIndex:8];
                [penc dispatchThreadgroups:MTLSizeMake(compact_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            uint32_t first_b = pos >> 2;
            uint32_t tot_b   = (pos + n_emitted) >> 2;
            if (e->has_indexer && e->max_ctx > 2051u && tot_b > first_b) {
                if (need_compact) enc_barrier(penc);
                uint32_t n_pool = tot_b - first_b;
                uint32_t max_b = engine_idx_pool_blocks(engine_kv_cap(e));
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

            if (need_mtp_kv_tree) {
                // Barrier: p_gdn_conv1d_adv_all30 reads b_spec_qkvz [20.5..31.75) MiB,
                // which aliases b_mtp_eh_cat [0..64) MiB in scratch_heap!
                enc_barrier(penc);
                const uint64_t R_row_bytes = 8192ULL * sizeof(float);
                if (used_fast_draft == 0u) {
                    // Wave 0 already committed exact pos+0 into blk.40 KV & indexer; refresh pos+1..pos+m!
                    if (m >= 2u && e->p_mtp_embed_hnorm_b != nil) {
                        if (!need_compact) {
                            memcpy(e->b_tokens_in.contents, vout.win_in_toks + 1u, (size_t)m * sizeof(uint32_t));
                            post_uses_toks = 1u;
                            encode_mtp_kv_catchup_batch_in_cb(
                                e, penc, m, pos + 1u,
                                e->b_R, 0ULL,
                                e->b_R, R_row_bytes
                            );
                        } else {
                            encode_mtp_kv_catchup_batch_in_cb(
                                e, penc, m, pos + 1u,
                                e->b_R, 8ULL * R_row_bytes,
                                e->b_R, 9ULL * R_row_bytes
                            );
                        }
                    } else {
                        for (uint32_t j = 0u; j < m; ++j) {
                            uint64_t h_off = (uint64_t)vout.win_nodes[j] * R_row_bytes;
                            encode_mtp_step_in_cb(e, &pcb, &penc, vout.win_in_toks[j + 1u], e->b_R, h_off, e->b_mtp_R, 0ULL, pos + 1u + j, 0u);
                        }
                    }
                } else {
                    if (n_emitted >= 2u && e->p_mtp_embed_hnorm_b != nil) {
                        if (!need_compact) {
                            memcpy(e->b_tokens_in.contents, vout.win_in_toks, (size_t)n_emitted * sizeof(uint32_t));
                            post_uses_toks = 1u;
                            encode_mtp_kv_catchup_batch_in_cb(
                                e, penc, n_emitted, pos,
                                e->b_mtp_h_pending, 0ULL,
                                e->b_R, 0ULL
                            );
                        } else {
                            encode_mtp_kv_catchup_batch_in_cb(
                                e, penc, n_emitted, pos,
                                e->b_mtp_h_pending, 0ULL,
                                e->b_R, 8ULL * R_row_bytes
                            );
                        }
                    } else {
                        for (uint32_t k = 0u; k < n_emitted; ++k) {
                            __unsafe_unretained id<MTLBuffer> h_buf = (k == 0u) ? e->b_mtp_h_pending : e->b_R;
                            uint64_t      h_off = (k == 0u) ? 0ULL : ((uint64_t)vout.win_nodes[k - 1u] * R_row_bytes);
                            encode_mtp_step_in_cb(e, &pcb, &penc, vout.win_in_toks[k], h_buf, h_off, e->b_mtp_R, 0ULL, pos + k, 0u);
                        }
                    }
                }
            }

            // Commit async on FIFO e->queue: keeps GPU busy across return/SSE/next-draft encode
            // (<0.03 ms empty-queue gap -> eliminates M2 Max 0.5 ms DVFS clock droop!).
            [penc endEncoding];
            [pcb commit];
            e->pending_post_cb = pcb;
            e->pending_post_uses_tokens_in = post_uses_toks;
            if (keep_mtp_tree) {
                commit_mtp_row(e);
            }

            e->mtp_drafted  += (uint64_t)(tr.N - 1u);
            e->mtp_accepted += (uint64_t)m;
            if (used_fast_draft == 4u) {
                e->df2_rounds += 1u;
                dflash2_observe_round(e, m);
            } else {
                e->mtp_rounds += 1u;
            }
            sync_decode_telemetry_stats(e);
            sync_engram_telemetry_stats(e);
            if (e->live_tokens && pos == e->live_len && pos + n_emitted <= e->max_ctx) {
                memcpy(e->live_tokens + pos, vout.win_in_toks, (size_t)n_emitted * sizeof(uint32_t));
                e->live_len = pos + n_emitted;
                sync_draft_history_append(e, pos, n_emitted);
            } else {
                e->live_len = 0u;
                sync_draft_history_reset(e);
            }
            double t_s3 = CFAbsoluteTimeGetCurrent();
            malm_hybrid_spec_observe(
                &e->hybrid_spec,
                (used_fast_draft == 4u) ? MALM_HYBRID_DRAFT_DFLASH2 : MALM_HYBRID_DRAFT_MTP,
                pos, tr.N - 1u, m, n_emitted, (float)((t_s3 - t_s0) * 1e3)
            );
            if (e->env_spec_profile) {
                fprintf(stderr, "[SPEC pos=%u src=%s N=%u w=%u acc=%u/%u side=%u] draft=%.2fms verify=%.2fms post=%.2fms total=%.2fms (%.1f tok/s)\n",
                        pos, (used_fast_draft == 4u) ? "DF2_TREE" : "MTP_TREE",
                        tr.N, mtp_tree_waves, m, tr.N - 1u, need_compact,
                        (t_s1 - t_s0) * 1e3, (t_s2 - t_s1) * 1e3, (t_s3 - t_s2) * 1e3, (t_s3 - t_s0) * 1e3,
                        (double)n_emitted / (t_s3 - t_s0));
            }
            return n_emitted;
        }

        // 3. Verify all M = K + 1 tokens in ONE batched 40-layer pass (first `engram_prefetched` rows ALREADY fetched!)
        uint32_t M = K + 1u;
        run_trunk_batch_internal(e, verify_toks, M, pos, 2u, 1u, engram_prefetched);
        if (e->last_cb_error) {
            invalidate_live_state_on_spec_error(e, engram_ckpt);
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
                if (q_x > 0.0f && u * q_x < p_x) {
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
        if (used_fast_draft == 4u) {
            e->df2_rounds += 1u;
            dflash2_observe_round(e, m);
        } else if (used_fast_draft == 0u) {
            e->mtp_rounds += 1u;
        }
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
        sync_decode_telemetry_stats(e);
        sync_engram_telemetry_stats(e);

        uint32_t keep_mtp = (need_mtp_state && e->mtp_ready) ? 1u : 0u;
        if (keep_mtp) {
            stage_mtp_row(e, m);
        }

        // 5+6. Lazy GDN tape folding + 2-dispatch async PLE/cstate advance (0 CPU memcpy, 0 sync stall!)
        uint32_t need_engram_rb = (m < K) ? 1u : 0u;
        uint32_t need_mtp_kv    = (keep_mtp && (used_fast_draft || m >= 1u)) ? 1u : 0u;
        if (e->has_dflash2 && !e->df2_shed) {
            // Defer committing the n_emitted accepted rows from b_df_tap into DFlash2 KV ring to start of next draft CB!
            e->df_pend_pos0  = pos;
            e->df_pend_count = n_emitted;
        }
        // Defer folding n_emitted rows into BF16 b_gdn_S to the start of the NEXT verify pass (0 post GDN CB!)
        {
            id<MTLBuffer> tmp_c = e->b_spec_qkv_conv;
            e->b_spec_qkv_conv = e->b_spec_qkv_conv_alt;
            e->b_spec_qkv_conv_alt = tmp_c;
            id<MTLBuffer> tmp_b = e->b_spec_beta_alpha;
            e->b_spec_beta_alpha = e->b_spec_beta_alpha_alt;
            e->b_spec_beta_alpha_alt = tmp_b;
            e->gdn_tape_pending = n_emitted;
        }
        if (need_engram_rb) {
            int32_t cur_prev[2] = { engram_ckpt[0], engram_ckpt[1] };
            for (uint32_t t = 0u; t < n_emitted; ++t) {
                cur_prev[0] = cur_prev[1];
                cur_prev[1] = (int32_t)verify_toks[t];
            }
            malm_engram_restore_state(e->engram, cur_prev);
        }

        // Advance b_ple_hist + all 30 b_gdn_cstate layers via 2 GPU dispatches (instead of 2x 3.1 MiB CPU memcpy
        // + 31 dispatches!) and commit asynchronously so GPU stays busy across SSE streaming & next draft encode!
        {
            MalmTreePath tp;
            memset(&tp, 0, sizeof(tp));
            tp.n_emitted = n_emitted;
            tp.pos0      = pos;
            tp.max_ctx   = engine_kv_cap(e);
            for (uint32_t k = 0u; k < n_emitted; ++k) tp.win_nodes[k] = k;

            id<MTLCommandBuffer> pcb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            __unsafe_unretained id<MTLBuffer> spec_ghat = e->b_ple_Ghat_spec ? e->b_ple_Ghat_spec : e->b_ple_Ghat;
            [penc setComputePipelineState:e->p_ple_hist_adv_path];
            [penc setBuffer:spec_ghat     offset:0 atIndex:0];
            [penc setBuffer:e->b_ple_hist offset:0 atIndex:1];
            [penc setBytes:&tp length:sizeof(tp) atIndex:2];
            [penc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [penc setComputePipelineState:e->p_gdn_conv1d_adv_all30];
            [penc setBuffer:e->b_spec_qkvz  offset:0 atIndex:0];
            [penc setBuffer:e->b_gdn_cstate offset:0 atIndex:1];
            [penc setBytes:&tp length:sizeof(tp) atIndex:2];
            [penc dispatchThreadgroups:MTLSizeMake(64, 30, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // Refresh blk.40 KV cache for accepted positions using EXACT trunk residuals!
            uint32_t post_uses_toks = 0u;
            if (need_mtp_kv) {
                // Barrier: p_gdn_conv1d_adv_all30 reads b_spec_qkvz [20.5..31.75) MiB,
                // which aliases b_mtp_eh_cat [0..64) MiB in scratch_heap!
                enc_barrier(penc);
                if (used_fast_draft) {
                    if (n_emitted >= 2u && e->p_mtp_embed_hnorm_b != nil) {
                        memcpy(e->b_tokens_in.contents, verify_toks, (size_t)n_emitted * sizeof(uint32_t));
                        post_uses_toks = 1u;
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
                    post_uses_toks = 1u;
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
            e->pending_post_cb = pcb;
            e->pending_post_uses_tokens_in = post_uses_toks;
        }
        if (keep_mtp) {
            commit_mtp_row(e);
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
                                : ((used_fast_draft == 4u) ? "DFLASH2" : "MTP"));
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
        if (drafted_out) *drafted_out = __atomic_load_n(&e->stat_mtp_drafted, __ATOMIC_RELAXED);
        if (accepted_out) *accepted_out = __atomic_load_n(&e->stat_mtp_accepted, __ATOMIC_RELAXED);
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
        if (rounds_out) *rounds_out = __atomic_load_n(&e->stat_tool_jump_rounds, __ATOMIC_RELAXED);
        if (drafted_out) *drafted_out = __atomic_load_n(&e->stat_tool_jump_drafted, __ATOMIC_RELAXED);
        if (accepted_out) *accepted_out = __atomic_load_n(&e->stat_tool_jump_accepted, __ATOMIC_RELAXED);
    }
}

void malm_qwen4_telemetry_snapshot(uint64_t eng_handle, MalmTelemetrySnapshot *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        out->prefix_ram_bytes     = __atomic_load_n(&e->stat_prefix_ram_bytes, __ATOMIC_ACQUIRE);
        out->prefix_ram_max_bytes = (uint64_t)(e->prefix_max_bytes ? e->prefix_max_bytes : MALM_PREFIX_MAX_BYTES);
        out->prefix_ram_slots     = __atomic_load_n(&e->stat_prefix_ram_slots, __ATOMIC_ACQUIRE);
        out->prefix_ram_max_slots = (uint64_t)MALM_PREFIX_SLOTS;
        out->prefix_tokens_saved  = __atomic_load_n(&e->stat_prefix_tokens_saved, __ATOMIC_ACQUIRE);
        malm_disk_cache_stats(
            e->disk_cache,
            &out->prefix_disk_bytes,
            &out->prefix_disk_max_bytes,
            &out->prefix_disk_entries,
            &out->prefix_disk_hits
        );
        out->sam_hits           = __atomic_load_n(&e->stat_sam_hits, __ATOMIC_RELAXED);
        out->tool_jump_rounds   = __atomic_load_n(&e->stat_tool_jump_rounds, __ATOMIC_RELAXED);
        out->tool_jump_drafted  = __atomic_load_n(&e->stat_tool_jump_drafted, __ATOMIC_RELAXED);
        out->tool_jump_accepted = __atomic_load_n(&e->stat_tool_jump_accepted, __ATOMIC_RELAXED);
        out->mtp_drafted        = __atomic_load_n(&e->stat_mtp_drafted, __ATOMIC_RELAXED);
        out->mtp_accepted       = __atomic_load_n(&e->stat_mtp_accepted, __ATOMIC_RELAXED);
        out->df2_rounds         = __atomic_load_n(&e->stat_df2_rounds, __ATOMIC_RELAXED);
        out->mtp_rounds         = __atomic_load_n(&e->stat_mtp_rounds, __ATOMIC_RELAXED);
        out->engram_hits        = __atomic_load_n(&e->stat_engram_hits, __ATOMIC_RELAXED);
        out->engram_misses      = __atomic_load_n(&e->stat_engram_misses, __ATOMIC_RELAXED);
    }
}

void malm_qwen4_prefill_progress(uint64_t eng_handle, MalmPrefillProgress *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (e->progress_mu_init) pthread_mutex_lock(&e->progress_mu);
        *out = e->progress;
        if (e->progress_mu_init) pthread_mutex_unlock(&e->progress_mu);
    }
}

void malm_qwen4_set_cancel_fd(uint64_t eng_handle, int32_t fd) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->cancel_fd = fd;
    }
}

void malm_qwen4_clear_prefix_cache(uint64_t eng_handle, uint32_t clear_disk, MalmCacheClearResult *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        uint64_t ram_slots_freed = 0u;
        uint64_t ram_bytes_freed = (uint64_t)e->prefix_cache_bytes;
        flush_pending_gdn_tape(e);
        flush_pending_warmup_cb(e);
        if (e->has_dflash2 && !e->df2_shed) dflash2_flush_pending(e);
        ms_force_reset_all(e);
        reset_live_state(e);
        {
            uint32_t defer = __atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE) ? 0u : 1u;
            (void)malm_qwen4_fit_kv_cap_reset(e, malm_initial_kv_cap(e->max_ctx), defer);
        }
        for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) {
            if (e->prefix_slots[i].len > 0u) ram_slots_freed++;
            free_prefix_slot(&e->prefix_slots[i]);
        }
        e->prefix_cache_bytes = 0;
        sync_prefix_ram_stats(e);

        uint64_t disk_entries_freed = 0u;
        uint64_t disk_bytes_freed = 0u;
        uint32_t disk_cleared = 0u;
        if (clear_disk && e->disk_cache) {
            if (malm_disk_cache_clear(e->disk_cache, &disk_entries_freed, &disk_bytes_freed)) {
                disk_cleared = 1u;
            }
        }
        if (out) {
            out->cleared            = 1u;
            out->ram_cleared        = 1u;
            out->disk_cleared       = disk_cleared;
            out->ram_slots_freed    = ram_slots_freed;
            out->ram_bytes_freed    = ram_bytes_freed;
            out->disk_entries_freed = disk_entries_freed;
            out->disk_bytes_freed   = disk_bytes_freed;
        }
    }
}

void malm_qwen4_set_resident(uint64_t eng_handle, uint32_t resident) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        uint32_t want = resident ? 1u : 0u;
        if (__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE) == want) return;

        double t0 = malm_engine_now_ms();
        if (want == 0u) {
            // 1. Quiesce any deferred GPU work & save any >4K live session while still resident!
            flush_pending_gdn_tape(e);
            flush_pending_warmup_cb(e);
            if (e->has_dflash2 && !e->df2_shed) dflash2_flush_pending(e);
            if (e->ms_active) {
                ms_flush_pending_gdn_tapes(e, 0xFu);
                if (ms_active_slot_count(e) == 0u) {
                    ms_teardown_buffers(e);
                }
            }

            uint32_t init_cap = malm_initial_kv_cap(e->max_ctx);
            int need_shrink = (!e->ms_active && engine_kv_cap(e) > init_cap) ? 1 : 0;
            if (need_shrink && e->live_len >= 64u && !e->last_cb_error) {
                save_live_to_prefix_cache(e, 0u, -1);
            }

            // 2. Unpin engine_rset & slabs and drop command queues FIRST so shrink-back does ZERO
            //    redundant requestResidency work and releases AGX's ~660 MiB compute pool immediately!
            if (@available(macOS 15.0, *)) {
                if (e->engine_rset) {
                    id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                    if (e->queue) [e->queue removeResidencySet:rset];
                    [rset endResidency];
                }
            }
            e->queue = nil;
            if (e->vision_handle) {
                malm_vision_set_resident(e->vision_handle, 0u);
            }
            if (e->set_slab_residency_fn) {
                e->set_slab_residency_fn(e->metal_ctx_raw, 0u);
            }
            __atomic_store_n(&e->is_resident, 0u, __ATOMIC_RELEASE);

            // 3. Shrink grown >4K KV back to 4K & trim b_df_tap to 256 rows while unpinned (0 wiring!).
            if (need_shrink) {
                reset_live_state(e);
                (void)malm_qwen4_fit_kv_cap_reset(e, init_cap, 1u);
            }
            if (e->has_dflash2 && !e->df2_shed && e->df_tap_cap > MALM_DF2_TAP_MIN_ROWS) {
                (void)dflash2_set_tap_rows(e, MALM_DF2_TAP_MIN_ROWS);
            }

            // 4. Mark ~208 MiB dead scratch Empty and 274 MiB CertLM Volatile so macOS never swaps them!
            malm_qwen4_mark_idle_purgeable(e);
            fprintf(stderr, "malm_qwen4: released Metal residency (idle, %.1f ms)\n",
                    malm_engine_now_ms() - t0);
        } else {
            // Restore NonVolatile BEFORE requestResidency (detects if Volatile CertLM was purged!).
            malm_qwen4_restore_nonvolatile(e);

            // Re-pin engine_rset and all active slab residency sets in parallel on GCD for fast warm wake!
            __block double engine_ms = 0.0;
            dispatch_group_t grp = dispatch_group_create();
            dispatch_queue_t gq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            if (@available(macOS 15.0, *)) {
                if (e->engine_rset) {
                    id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                    dispatch_group_async(grp, gq, ^{
                        @autoreleasepool {
                            double te0 = malm_engine_now_ms();
                            [rset requestResidency];
                            engine_ms = malm_engine_now_ms() - te0;
                        }
                    });
                }
            }
            double ts0 = malm_engine_now_ms();
            void *q_ptr = NULL;
            if (e->set_slab_residency_fn) {
                q_ptr = e->set_slab_residency_fn(e->metal_ctx_raw, 1u);
            }
            double slabs_ms = malm_engine_now_ms() - ts0;
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);

            // Re-acquire fresh command queue created by bridge (or create one in standalone tests)
            if (q_ptr) {
                e->queue = (__bridge id<MTLCommandQueue>)q_ptr;
            }
            if (!e->queue && e->device) {
                e->queue = [e->device newCommandQueue];
            }
            if (@available(macOS 15.0, *)) {
                if (e->queue && e->engine_rset) {
                    [e->queue addResidencySet:(id<MTLResidencySet>)e->engine_rset];
                }
            }
            __atomic_store_n(&e->is_resident, 1u, __ATOMIC_RELEASE);

            // Rebuild certified Q4_0 LM sketch if deferred during an idle 64K->4K shrink (~12 ms).
            if (e->cert_lm_needs_rebuild && !e->cert_lm_shed && e->cert_lm_capable && e->queue) {
                (void)malm_qwen4_build_cert_lm_sketch(e, e->queue);
            }

            fprintf(stderr, "malm_qwen4: restored Metal residency (wake %.1f ms: slabs=%.1f ms engine=%.1f ms, allocated %.1f MiB)\n",
                    malm_engine_now_ms() - t0, slabs_ms, engine_ms,
                    (double)malm_qwen4_metal_allocated_bytes(eng_handle) / (1024.0 * 1024.0));
        }
    }
}

uint32_t malm_qwen4_is_resident(uint64_t eng_handle) {
    if (!eng_handle) return 0u;
    MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
    return __atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE);
}

// Lightweight async GPU DVFS warm-up kick overlapping HTTP chat tokenization/prefix matching.
// STRICTLY a zero-wake no-op when unpinned (is_resident == 0) — NEVER pins GPU, NEVER fights
// the 3s idle unpin, uses 0 extra wired Metal RAM and 0 extra PSOs!
uint32_t malm_qwen4_dvfs_warmup_async(uint64_t eng_handle, uint32_t hint_bytes) {
    if (!eng_handle) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE) || !e->queue) {
            return 0u;
        }
        // Calibrated to M2 Max AGX DVFS ramp (444 -> 1398 MHz): scale MMA kick duration smoothly
        // with prompt byte size so short prompts never overshoot while medium/long prompts cut
        // cold first-CB GPU TTFT by 25-49%!
        const MalmTensorRef *L0 = &e->refs[MALM_GLOBAL_SLOTS];
        if (e->p_shexp_gate_up_q8_b8_fast && e->b_cur && e->b_shexp_h &&
            L0[11].elem_type == 8u && L0[12].elem_type == 8u &&
            L0[11].slab_idx < e->n_slabs && L0[12].slab_idx < e->n_slabs &&
            e->slabs[L0[11].slab_idx] && e->slabs[L0[12].slab_idx]) {
            uint32_t n_disp = (hint_bytes < 512u) ? 64u : ((hint_bytes < 4096u) ? 160u : 256u);
            uint32_t B = 8u;
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:e->p_shexp_gate_up_q8_b8_fast];
            [enc setBuffer:e->slabs[L0[11].slab_idx] offset:L0[11].offset atIndex:0];
            [enc setBuffer:e->slabs[L0[12].slab_idx] offset:L0[12].offset atIndex:1];
            [enc setBuffer:e->b_cur     offset:0 atIndex:2];
            [enc setBuffer:e->b_shexp_h offset:0 atIndex:3];
            [enc setBytes:&B length:sizeof(B) atIndex:4];
            MTLSize grid = MTLSizeMake(64u, 1u, 1u);
            MTLSize tg   = MTLSizeMake(512u, 1u, 1u);
            for (uint32_t i = 0u; i < n_disp; ++i) {
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            e->pending_warmup_cb = cb;
            return 1u;
        }
        if (e->p_swiglu && e->b_shexp_g && e->b_shexp_u && e->b_shexp_h) {
            uint32_t n_elems = 512u * 8u;
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:e->p_swiglu];
            [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
            [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
            [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_elems, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            e->pending_warmup_cb = cb;
            return 1u;
        }
        return 0u;
    }
}

uint64_t malm_qwen4_metal_allocated_bytes(uint64_t eng_handle) {
    if (!eng_handle) return 0ULL;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        uint64_t total = e->device ? (uint64_t)e->device.currentAllocatedSize : 0ULL;
        if (__atomic_load_n(&e->df2_shed, __ATOMIC_ACQUIRE) && e->dflash_slab) {
            uint64_t df_len = (uint64_t)e->dflash_slab.length;
            total = (total > df_len) ? (total - df_len) : 0ULL;
        }
        return total;
    }
}

uint32_t malm_qwen4_idle_unpin_sec(void) {
    const char *env = getenv("MALM_IDLE_UNPIN_SEC");
    if (!env || env[0] == '\0') return 60u;
    char *endp = NULL;
    long v = strtol(env, &endp, 10);
    if (endp == env || v < 0) return 60u;
    if (v > 86400) return 86400u;
    return (uint32_t)v;
}

uint32_t malm_qwen4_last_error(uint64_t eng_handle) {
    if (!eng_handle) return MALM_ERR_INVALID_STATE;
    MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
    return e->last_error_code;
}

#include "multislot_driver.h"
