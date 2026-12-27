#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_engine.h"
#include "engram.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

@interface MalmQwen4Engine : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;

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
    id<MTLComputePipelineState> p_gdn_l2norm;
    id<MTLComputePipelineState> p_gdn_recur;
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

    id<MTLBuffer> slabs[16];
    uint64_t n_slabs;
    MalmTensorRef refs[MALM_TOTAL_TENSOR_SLOTS];

    id<MTLBuffer> b_R;
    id<MTLBuffer> b_xhat;
    id<MTLBuffer> b_hc_u;
    id<MTLBuffer> b_hc_lo;
    id<MTLBuffer> b_hc_inj;
    id<MTLBuffer> b_hc_g;
    id<MTLBuffer> b_cur;
    id<MTLBuffer> b_sub_out;

    id<MTLBuffer> b_emb_ple;
    id<MTLBuffer> b_ple_K;
    id<MTLBuffer> b_ple_V;
    id<MTLBuffer> b_ple_G;
    id<MTLBuffer> b_ple_Ghat;
    id<MTLBuffer> b_ple_hist;

    id<MTLBuffer> b_qkvz;
    id<MTLBuffer> b_qkv_conv;
    id<MTLBuffer> b_beta_alpha;
    id<MTLBuffer> b_gdn_o;
    id<MTLBuffer> b_gdn_y;
    id<MTLBuffer> b_gdn_S;
    id<MTLBuffer> b_gdn_cstate;

    id<MTLBuffer> b_Q_full;
    id<MTLBuffer> b_K_raw;
    id<MTLBuffer> b_V_raw;
    id<MTLBuffer> b_Q_rot;
    id<MTLBuffer> b_G_attn;
    id<MTLBuffer> b_attn_o;
    id<MTLBuffer> b_K_cache;
    id<MTLBuffer> b_V_cache;
    uint32_t max_ctx;

    id<MTLBuffer> b_router_logits;
    id<MTLBuffer> b_top_ids;
    id<MTLBuffer> b_top_w;
    id<MTLBuffer> b_moe_h;
    id<MTLBuffer> b_shexp_g;
    id<MTLBuffer> b_shexp_u;
    id<MTLBuffer> b_shexp_h;
    id<MTLBuffer> b_shexp_y;

    id<MTLBuffer> b_logits;
    id<MTLBuffer> b_arg_val;
    id<MTLBuffer> b_arg_idx;
    id<MTLBuffer> b_out_tok;

    MalmEngramPager *engram;
    id<MTLSharedEvent> ple_event;
    uint64_t ple_event_val;
    PleSignalCtx sig_ctx;
}
@end

@implementation MalmQwen4Engine
- (void)dealloc {
    if (engram) {
        malm_engram_destroy(engram);
        engram = NULL;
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
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b) memset(b.contents, 0, bytes);
    return b;
}

static id<MTLLibrary> load_kernels_library(id<MTLDevice> dev) {
    NSError *err = nil;
    NSMutableArray<NSString *> *libPaths = [NSMutableArray array];
    NSString *resPath = NSBundle.mainBundle.resourcePath;
    if (resPath) {
        [libPaths addObject:[resPath stringByAppendingPathComponent:@"malm.metallib"]];
    }
    [libPaths addObject:@"target/malm.metallib"];
    [libPaths addObject:@"/Users/helge/code/malm/target/malm.metallib"];
    for (NSString *p in libPaths) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:p]) {
            id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
            if (lib) return lib;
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
            opts.fastMathEnabled = YES;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "malm_qwen4: compile error: %s\n", err.localizedDescription.UTF8String);
            }
            return lib;
        }
    }
    fprintf(stderr, "malm_qwen4: could not locate target/malm.metallib or metal/kernels.metal\n");
    return nil;
}

static inline void enc_barrier(id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline void encode_gemv(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    MalmTensorRef wref,
    id<MTLBuffer> x, uint64_t x_off,
    id<MTLBuffer> y, uint64_t y_off,
    uint32_t K, uint32_t M
) {
    id<MTLComputePipelineState> pso = nil;
    uint32_t rows_per_tg = 4u;
    uint32_t tg_threads  = 128u;
    switch (wref.elem_type) {
        case 0:  pso = e->p_gemv_f32;  rows_per_tg = 2u;  tg_threads = 64u;  break;
        case 8:
            if (M <= 4096u && e->p_gemv_q8_0_small) {
                pso = e->p_gemv_q8_0_small; rows_per_tg = 4u; tg_threads = 64u;
            } else {
                pso = e->p_gemv_q8_0;       rows_per_tg = 16u; tg_threads = 128u;
            }
            break;
        case 12: pso = e->p_gemv_q4_k; rows_per_tg = 4u;  tg_threads = 64u;  break;
        case 13: pso = e->p_gemv_q5_k; rows_per_tg = 4u;  tg_threads = 64u;  break;
        case 14: pso = e->p_gemv_q6_k; rows_per_tg = 8u;  tg_threads = 128u; break;
        case 30: pso = e->p_gemv_bf16; rows_per_tg = 4u;  tg_threads = 128u; break;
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

static inline void encode_hc_mix_after_norm(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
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
        [enc dispatchThreads:MTLSizeMake(out_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

static inline void encode_hc_mix(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    MalmTensorRef r_norm,
    MalmTensorRef r_down_inj,
    MalmTensorRef r_up,
    uint32_t has_inj
) {
    [enc setComputePipelineState:e->p_hc_rmsnorm];
    [enc setBuffer:e->b_R offset:0 atIndex:0];
    [enc setBuffer:e->slabs[r_norm.slab_idx] offset:r_norm.offset atIndex:1];
    [enc setBuffer:e->b_xhat offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
    encode_hc_mix_after_norm(e, enc, r_down_inj, r_up, has_inj);
}

static inline void encode_hc_combine(MalmQwen4Engine *e, id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:e->p_hc_combine];
    [enc setBuffer:e->b_R offset:0 atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
}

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
        id<MTLLibrary> lib = load_kernels_library(ctx->device);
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
        e->engram = engram;
        e->max_ctx = max_ctx > 0 ? max_ctx : 4096u;
        e->n_slabs = n_slabs;
        for (uint64_t i = 0; i < n_slabs; ++i) {
            e->slabs[i] = (__bridge id<MTLBuffer>)(void *)(uintptr_t)slab_handles[i];
        }
        memcpy(e->refs, refs, MALM_TOTAL_TENSOR_SLOTS * sizeof(MalmTensorRef));

        e->p_embed_q5k         = make_pso(e->device, lib, @"embed_q5_k_4stream");
        e->p_gemv_f32          = make_pso(e->device, lib, @"gemv_f32");
        e->p_gemv_bf16         = make_pso(e->device, lib, @"gemv_bf16");
        e->p_gemv_q8_0         = make_pso(e->device, lib, @"gemv_q8_0");
        e->p_gemv_q8_0_small   = make_pso(e->device, lib, @"gemv_q8_0_small");
        e->p_gemv_q4_k         = make_pso(e->device, lib, @"gemv_q4_k");
        e->p_gemv_q5_k         = make_pso(e->device, lib, @"gemv_q5_k");
        e->p_gemv_q6_k         = make_pso(e->device, lib, @"gemv_q6_k");
        e->p_hc_rmsnorm        = make_pso(e->device, lib, @"hc_grouped_rmsnorm");
        e->p_hc_down_silu_q8   = make_pso(e->device, lib, @"hc_down_inject_silu_q8_0");
        e->p_hc_up_collapse_q6k= make_pso(e->device, lib, @"hc_up_collapse_q6_k");
        e->p_hc_silu_inj       = make_pso(e->device, lib, @"hc_silu_scale_inject");
        e->p_hc_collapse       = make_pso(e->device, lib, @"hc_gate_collapse");
        e->p_hc_combine        = make_pso(e->device, lib, @"hc_combine");
        e->p_hc_combine_rmsnorm= make_pso(e->device, lib, @"hc_combine_rmsnorm");
        e->p_ffn_shexp_comb_norm= make_pso(e->device, lib, @"ffn_shexp_combine_rmsnorm");
        e->p_ple_gate_norm     = make_pso(e->device, lib, @"ple_gate_norm");
        e->p_ple_conv_inj      = make_pso(e->device, lib, @"ple_dilated_conv_inject");
        e->p_gdn_conv1d        = make_pso(e->device, lib, @"gdn_conv1d_silu");
        e->p_gdn_l2norm        = make_pso(e->device, lib, @"gdn_l2norm_qk");
        e->p_gdn_recur         = make_pso(e->device, lib, @"gdn_recurrence_decode");
        e->p_gdn_gate_norm     = make_pso(e->device, lib, @"gdn_rmsnorm_sigmoid_gate");
        e->p_qsa_qknorm_rope   = make_pso(e->device, lib, @"qsa_qknorm_rope_kvstore");
        e->p_qsa_attn_dense    = make_pso(e->device, lib, @"qsa_attn_decode_dense");
        e->p_moe_router        = make_pso(e->device, lib, @"moe_router_topk8");
        e->p_moe_gate_up_iq4xs = make_pso(e->device, lib, @"moe_fused_gate_up_swiglu_iq4_xs");
        e->p_moe_down_q4k      = make_pso(e->device, lib, @"moe_down_sum_q4_k");
        e->p_shexp_gate_up_q8  = make_pso(e->device, lib, @"shexp_fused_gate_up_swiglu_q8_0");
        e->p_swiglu            = make_pso(e->device, lib, @"swiglu_vec");
        e->p_add_shexp         = make_pso(e->device, lib, @"add_gated_shared_expert");
        e->p_argmax1           = make_pso(e->device, lib, @"argmax_vocab_stage1");
        e->p_argmax2           = make_pso(e->device, lib, @"argmax_vocab_stage2");

        e->b_R             = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_xhat          = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_hc_u          = alloc_shared(e->device, 260 * sizeof(float));
        e->b_hc_lo         = alloc_shared(e->device, 256 * sizeof(float));
        e->b_hc_inj        = alloc_shared(e->device, 4 * sizeof(float));
        e->b_hc_g          = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_cur           = alloc_shared(e->device, 2048 * sizeof(float));
        e->b_sub_out       = alloc_shared(e->device, 2048 * sizeof(float));

        e->b_emb_ple       = alloc_shared(e->device, 2048 * sizeof(float));
        e->b_ple_K         = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_ple_V         = alloc_shared(e->device, 2048 * sizeof(float));
        e->b_ple_G         = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_ple_Ghat      = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_ple_hist      = alloc_shared(e->device, 9 * 8192 * sizeof(float));

        e->b_qkvz          = alloc_shared(e->device, 12288 * sizeof(float));
        e->b_qkv_conv      = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_beta_alpha    = alloc_shared(e->device, 64 * sizeof(float));
        e->b_gdn_o         = alloc_shared(e->device, 4096 * sizeof(float));
        e->b_gdn_y         = alloc_shared(e->device, 4096 * sizeof(float));
        e->b_gdn_S         = alloc_shared(e->device, 30ULL * 32ULL * 128ULL * 128ULL * sizeof(float));
        e->b_gdn_cstate    = alloc_shared(e->device, 30ULL * 3ULL * 8192ULL * sizeof(float));

        e->b_Q_full        = alloc_shared(e->device, 8192 * sizeof(float));
        e->b_K_raw         = alloc_shared(e->device, 512 * sizeof(float));
        e->b_V_raw         = alloc_shared(e->device, 512 * sizeof(float));
        e->b_Q_rot         = alloc_shared(e->device, 4096 * sizeof(float));
        e->b_G_attn        = alloc_shared(e->device, 4096 * sizeof(float));
        e->b_attn_o        = alloc_shared(e->device, 4096 * sizeof(float));
        size_t kv_bytes    = 10ULL * (size_t)e->max_ctx * 2ULL * 256ULL * sizeof(uint16_t);
        e->b_K_cache       = alloc_shared(e->device, kv_bytes);
        e->b_V_cache       = alloc_shared(e->device, kv_bytes);

        e->b_router_logits = alloc_shared(e->device, 256 * sizeof(float));
        e->b_top_ids       = alloc_shared(e->device, 8 * sizeof(uint32_t));
        e->b_top_w         = alloc_shared(e->device, 8 * sizeof(float));
        e->b_moe_h         = alloc_shared(e->device, 8 * 512 * sizeof(float));
        e->b_shexp_g       = alloc_shared(e->device, 512 * sizeof(float));
        e->b_shexp_u       = alloc_shared(e->device, 512 * sizeof(float));
        e->b_shexp_h       = alloc_shared(e->device, 512 * sizeof(float));
        e->b_shexp_y       = alloc_shared(e->device, 2048 * sizeof(float));

        e->b_logits        = alloc_shared(e->device, 248320 * sizeof(float));
        e->b_arg_val       = alloc_shared(e->device, 256 * sizeof(float));
        e->b_arg_idx       = alloc_shared(e->device, 256 * sizeof(uint32_t));
        e->b_out_tok       = alloc_shared(e->device, sizeof(uint32_t));

        e->ple_event       = [e->device newSharedEvent];
        e->ple_event_val   = 0;

        return (uint64_t)(uintptr_t)(__bridge_retained void *)e;
    }
}

void malm_qwen4_destroy(uint64_t eng_handle) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge_transfer MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        (void)e;
    }
}

void malm_qwen4_reset(uint64_t eng_handle) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        malm_engram_reset(e->engram);
        memset(e->b_ple_hist.contents, 0, e->b_ple_hist.length);
        memset(e->b_gdn_S.contents, 0, e->b_gdn_S.length);
        memset(e->b_gdn_cstate.contents, 0, e->b_gdn_cstate.length);
    }
}

static void encode_layer_body(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    uint32_t il,
    uint32_t gdn_idx,
    uint32_t qsa_idx,
    uint32_t pos,
    uint32_t attn_norm_already_done,
    uint32_t fuse_next_norm,
    MalmTensorRef next_norm_ref
) {
    const MalmTensorRef *L = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];

    if (attn_norm_already_done) {
        encode_hc_mix_after_norm(e, enc, L[1], L[2], 1u);
    } else {
        encode_hc_mix(e, enc, L[0], L[1], L[2], 1u);
    }

    if (((il + 1u) % 4u) != 0u) {
        // Concurrent: attn_qkv_gate AND ssm_beta_alpha share b_cur and write disjoint outputs!
        encode_gemv(e, enc, L[14], e->b_cur, 0, e->b_qkvz, 0, 2048u, 12288u);
        encode_gemv(e, enc, L[16], e->b_cur, 0, e->b_beta_alpha, 0, 2048u, 64u);
        enc_barrier(enc);

        uint64_t cstate_off = (uint64_t)gdn_idx * 3ULL * 8192ULL * sizeof(float);
        [enc setComputePipelineState:e->p_gdn_conv1d];
        [enc setBuffer:e->b_qkvz offset:0 atIndex:0];
        [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
        [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
        [enc setBuffer:e->b_qkv_conv offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_gdn_l2norm];
        [enc setBuffer:e->b_qkv_conv offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);

        uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(float);
        [enc setComputePipelineState:e->p_gdn_recur];
        [enc setBuffer:e->b_qkv_conv offset:0 atIndex:0];
        [enc setBuffer:e->b_beta_alpha offset:0 atIndex:1];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
        [enc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
        [enc setBuffer:e->b_gdn_o offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
        // Concurrent: Q, K, V projections all read b_cur and write disjoint buffers!
        encode_gemv(e, enc, L[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u);
        encode_gemv(e, enc, L[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u);
        encode_gemv(e, enc, L[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u);
        enc_barrier(enc);

        uint64_t kv_layer_off = (uint64_t)qsa_idx * (uint64_t)e->max_ctx * 2ULL * 256ULL * sizeof(uint16_t);
        [enc setComputePipelineState:e->p_qsa_qknorm_rope];
        [enc setBuffer:e->b_Q_full offset:0 atIndex:0];
        [enc setBuffer:e->b_K_raw  offset:0 atIndex:1];
        [enc setBuffer:e->b_V_raw  offset:0 atIndex:2];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:3];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:4];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:5];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:6];
        [enc setBuffer:e->b_K_cache offset:kv_layer_off atIndex:7];
        [enc setBuffer:e->b_V_cache offset:kv_layer_off atIndex:8];
        [enc setBytes:&pos length:sizeof(pos) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);

        uint32_t seq_len = pos + 1u;
        [enc setComputePipelineState:e->p_qsa_attn_dense];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
        [enc setBuffer:e->b_K_cache offset:kv_layer_off atIndex:2];
        [enc setBuffer:e->b_V_cache offset:kv_layer_off atIndex:3];
        [enc setBuffer:e->b_attn_o offset:0 atIndex:4];
        [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        enc_barrier(enc);

        encode_gemv(e, enc, L[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u);
        enc_barrier(enc);
    }

    // Fused: Post-Attention HC Combine + FFN Grouped RMSNorm (saves 40 dispatches + 40 barriers!)
    [enc setComputePipelineState:e->p_hc_combine_rmsnorm];
    [enc setBuffer:e->b_R       offset:0 atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L[3].slab_idx] offset:L[3].offset atIndex:3];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);

    encode_hc_mix_after_norm(e, enc, L[4], L[5], 1u);

    // Concurrent: MoE router GEMV AND Shared Expert gate+up+SwiGLU run in parallel!
    encode_gemv(e, enc, L[6], e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u);
    if (L[11].elem_type == 8u && L[12].elem_type == 8u && e->p_shexp_gate_up_q8) {
        [enc setComputePipelineState:e->p_shexp_gate_up_q8];
        [enc setBuffer:e->slabs[L[11].slab_idx] offset:L[11].offset atIndex:0];
        [enc setBuffer:e->slabs[L[12].slab_idx] offset:L[12].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
    } else {
        encode_gemv(e, enc, L[11], e->b_cur, 0, e->b_shexp_g, 0, 2048u, 512u);
        encode_gemv(e, enc, L[12], e->b_cur, 0, e->b_shexp_u, 0, 2048u, 512u);
        enc_barrier(enc);
        uint32_t shexp_n = 512u;
        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }

    // Concurrent: MoE top-k8 router (1 TG) AND Shared Expert down GEMV (512 TGs) run in parallel!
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

    [enc setComputePipelineState:e->p_moe_down_q4k];
    [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
    [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
    [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
    [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(2048u / 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    enc_barrier(enc);

    // Fused: Gated Shared Expert Add + HC Combine + Optional Next-Layer Grouped RMSNorm!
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

uint32_t malm_qwen4_step(uint64_t eng_handle, uint32_t token_id, uint32_t pos, uint32_t compute_logits) {
    if (!eng_handle) return 0;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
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

        // Layer 0 runs on GPU while CPU/NVMe Engram fetch executes in parallel!
        // (Cannot fuse Layer 1 norm yet because PLE injects into R before blk.1.hc_attn_norm!)
        encode_layer_body(e, enc, 0u, 0u, 0u, pos, 0u, 0u, e->refs[1]);
        [enc endEncoding];

        // GPU synchronizes with Engram pager right before Layer 1 PLE
        [cb encodeWaitForEvent:e->ple_event value:wait_val];

        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // Concurrent: PLE K and V projections!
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

        uint32_t gdn_idx = 1u;
        uint32_t qsa_idx = 0u;
        for (uint32_t il = 1u; il < MALM_NUM_LAYERS; ++il) {
            uint32_t attn_norm_done = (il > 1u) ? 1u : 0u;
            uint32_t fuse_next = (il + 1u < MALM_NUM_LAYERS) ? 1u : (compute_logits ? 1u : 0u);
            MalmTensorRef next_norm = (il + 1u < MALM_NUM_LAYERS)
                ? e->refs[MALM_GLOBAL_SLOTS + (il + 1u) * MALM_LAYER_STRIDE]
                : e->refs[1];
            encode_layer_body(e, enc, il, gdn_idx, qsa_idx, pos, attn_norm_done, fuse_next, next_norm);
            if (((il + 1u) % 4u) != 0u) gdn_idx++;
            else qsa_idx++;
        }

        if (compute_logits) {
            encode_hc_mix_after_norm(e, enc, e->refs[2], e->refs[3], 0u);
            encode_gemv(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, 248320u);
            enc_barrier(enc);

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

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        malm_engram_wait(e->engram);

        if (compute_logits && pos == 30u && getenv("MALM_PROFILE")) {
            // Measure exact GPU time per phase on a single live step (zero overhead when MALM_PROFILE unset)
            double t_hc = 0, t_gdn_qkv = 0, t_gdn_core = 0, t_gdn_out = 0;
            double t_qsa_qkv = 0, t_qsa_core = 0, t_qsa_out = 0;
            double t_moe_r = 0, t_moe_gu = 0, t_moe_dn = 0, t_shexp = 0, t_head = 0, t_ple = 0;
            double t_single_cb = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            #define TIME_OP(ACC, BODY) do { \
                id<MTLCommandBuffer> pcb = [e->queue commandBufferWithUnretainedReferences]; \
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; \
                { BODY; } \
                [penc endEncoding]; \
                [pcb commit]; \
                [pcb waitUntilCompleted]; \
                ACC += (pcb.GPUEndTime - pcb.GPUStartTime) * 1000.0; \
            } while (0)
            // Measure 1 representative GDN layer (il=2), 1 QSA layer (il=3), 1 PLE, and LM head, scaled to 40 layers!
            {
                const MalmTensorRef *Lg = &e->refs[MALM_GLOBAL_SLOTS + 2u * MALM_LAYER_STRIDE];
                const MalmTensorRef *Lq = &e->refs[MALM_GLOBAL_SLOTS + 3u * MALM_LAYER_STRIDE];
                // Warmup + average 5x
                for (int rep = 0; rep < 5; ++rep) {
                    TIME_OP(t_hc,       { encode_hc_mix(e, penc, Lg[0], Lg[1], Lg[2], 1u); encode_hc_combine(e, penc); });
                    TIME_OP(t_gdn_qkv,  { encode_gemv(e, penc, Lg[14], e->b_cur, 0, e->b_qkvz, 0, 2048u, 12288u); encode_gemv(e, penc, Lg[16], e->b_cur, 0, e->b_beta_alpha, 0, 2048u, 64u); });
                    TIME_OP(t_gdn_core, {
                        [penc setComputePipelineState:e->p_gdn_l2norm]; [penc setBuffer:e->b_qkv_conv offset:0 atIndex:0];
                        [penc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [penc setComputePipelineState:e->p_gdn_recur];
                        [penc setBuffer:e->b_qkv_conv offset:0 atIndex:0]; [penc setBuffer:e->b_beta_alpha offset:0 atIndex:1];
                        [penc setBuffer:e->slabs[Lg[17].slab_idx] offset:Lg[17].offset atIndex:2];
                        [penc setBuffer:e->slabs[Lg[18].slab_idx] offset:Lg[18].offset atIndex:3];
                        [penc setBuffer:e->b_gdn_S offset:0 atIndex:4]; [penc setBuffer:e->b_gdn_o offset:0 atIndex:5];
                        [penc dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [penc setComputePipelineState:e->p_gdn_gate_norm];
                        [penc setBuffer:e->b_gdn_o offset:0 atIndex:0]; [penc setBuffer:e->b_qkvz offset:0 atIndex:1];
                        [penc setBuffer:e->slabs[Lg[19].slab_idx] offset:Lg[19].offset atIndex:2]; [penc setBuffer:e->b_gdn_y offset:0 atIndex:3];
                        [penc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    TIME_OP(t_gdn_out,  { encode_gemv(e, penc, Lg[20], e->b_gdn_y, 0, e->b_sub_out, 0, 4096u, 2048u); });
                    TIME_OP(t_qsa_qkv,  { encode_gemv(e, penc, Lq[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u); encode_gemv(e, penc, Lq[15], e->b_cur, 0, e->b_K_raw, 0, 2048u, 512u); encode_gemv(e, penc, Lq[16], e->b_cur, 0, e->b_V_raw, 0, 2048u, 512u); });
                    TIME_OP(t_qsa_core, {
                        uint32_t sl = pos + 1u;
                        [penc setComputePipelineState:e->p_qsa_attn_dense];
                        [penc setBuffer:e->b_Q_rot offset:0 atIndex:0]; [penc setBuffer:e->b_G_attn offset:0 atIndex:1];
                        [penc setBuffer:e->b_K_cache offset:0 atIndex:2]; [penc setBuffer:e->b_V_cache offset:0 atIndex:3];
                        [penc setBuffer:e->b_attn_o offset:0 atIndex:4]; [penc setBytes:&sl length:sizeof(sl) atIndex:5];
                        [penc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    });
                    TIME_OP(t_qsa_out,  { encode_gemv(e, penc, Lq[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u); });
                    TIME_OP(t_moe_r,    {
                        encode_gemv(e, penc, Lg[6], e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u);
                        [penc setComputePipelineState:e->p_moe_router]; [penc setBuffer:e->b_router_logits offset:0 atIndex:0];
                        [penc setBuffer:e->b_top_ids offset:0 atIndex:1]; [penc setBuffer:e->b_top_w offset:0 atIndex:2];
                        [penc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    });
                    TIME_OP(t_moe_gu,   {
                        [penc setComputePipelineState:e->p_moe_gate_up_iq4xs];
                        [penc setBuffer:e->slabs[Lg[7].slab_idx] offset:Lg[7].offset atIndex:0];
                        [penc setBuffer:e->slabs[Lg[8].slab_idx] offset:Lg[8].offset atIndex:1];
                        [penc setBuffer:e->b_cur offset:0 atIndex:2]; [penc setBuffer:e->b_top_ids offset:0 atIndex:3]; [penc setBuffer:e->b_moe_h offset:0 atIndex:4];
                        [penc dispatchThreadgroups:MTLSizeMake(512u/4u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    });
                    TIME_OP(t_moe_dn,   {
                        [penc setComputePipelineState:e->p_moe_down_q4k];
                        [penc setBuffer:e->slabs[Lg[9].slab_idx] offset:Lg[9].offset atIndex:0];
                        [penc setBuffer:e->b_moe_h offset:0 atIndex:1]; [penc setBuffer:e->b_top_ids offset:0 atIndex:2];
                        [penc setBuffer:e->b_top_w offset:0 atIndex:3]; [penc setBuffer:e->b_sub_out offset:0 atIndex:4];
                        [penc dispatchThreadgroups:MTLSizeMake(2048u/4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    });
                    TIME_OP(t_shexp,    {
                        [penc setComputePipelineState:e->p_shexp_gate_up_q8];
                        [penc setBuffer:e->slabs[Lg[11].slab_idx] offset:Lg[11].offset atIndex:0];
                        [penc setBuffer:e->slabs[Lg[12].slab_idx] offset:Lg[12].offset atIndex:1];
                        [penc setBuffer:e->b_cur offset:0 atIndex:2]; [penc setBuffer:e->b_shexp_h offset:0 atIndex:3];
                        [penc dispatchThreadgroups:MTLSizeMake(512u/8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        encode_gemv(e, penc, Lg[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u);
                        [penc setComputePipelineState:e->p_add_shexp];
                        [penc setBuffer:e->b_cur offset:0 atIndex:0]; [penc setBuffer:e->slabs[Lg[10].slab_idx] offset:Lg[10].offset atIndex:1];
                        [penc setBuffer:e->b_shexp_y offset:0 atIndex:2]; [penc setBuffer:e->b_sub_out offset:0 atIndex:3];
                        [penc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    TIME_OP(t_ple,      { encode_gemv(e, penc, e->refs[5], e->b_emb_ple, 0, e->b_ple_K, 0, 2048u, 8192u); encode_gemv(e, penc, e->refs[6], e->b_emb_ple, 0, e->b_ple_V, 0, 2048u, 2048u); });
                    TIME_OP(t_head,     { encode_gemv(e, penc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, 248320u); });
                }
            }
            #undef TIME_OP
            fprintf(stderr,
                "\n[MALM_PROFILE pos=%u] full_CB=%.2f ms (%.1f tok/s) | Scaled 40-layer breakdown (5x avg):\n"
                "  hc_mix+comb (x80): %5.2f ms | gdn_qkv (x30): %5.2f ms | gdn_core(x30): %5.2f ms | gdn_out (x30): %5.2f ms\n"
                "  qsa_qkv     (x10): %5.2f ms | qsa_core(x10): %5.2f ms | qsa_out (x10): %5.2f ms\n"
                "  moe_router  (x40): %5.2f ms | moe_gu  (x40): %5.2f ms | moe_down(x40): %5.2f ms | shexp   (x40): %5.2f ms\n"
                "  ple_kv      (x1) : %5.2f ms | lm_head (x1) : %5.2f ms\n",
                pos, t_single_cb, 1000.0 / t_single_cb,
                (t_hc/5.0)*80.0, (t_gdn_qkv/5.0)*30.0, (t_gdn_core/5.0)*30.0, (t_gdn_out/5.0)*30.0,
                (t_qsa_qkv/5.0)*10.0, (t_qsa_core/5.0)*10.0, (t_qsa_out/5.0)*10.0,
                (t_moe_r/5.0)*40.0, (t_moe_gu/5.0)*40.0, (t_moe_dn/5.0)*40.0, (t_shexp/5.0)*40.0,
                (t_ple/5.0), (t_head/5.0));
        }

        if (compute_logits) {
            return *(const uint32_t *)e->b_out_tok.contents;
        }
        return 0u;
    }
}

void malm_qwen4_engram_stats(uint64_t eng_handle, uint64_t *hits_out, uint64_t *misses_out) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        malm_engram_stats(e->engram, hits_out, misses_out);
    }
}
