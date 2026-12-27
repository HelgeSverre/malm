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
    id<MTLComputePipelineState> p_gemv_q4_k;
    id<MTLComputePipelineState> p_gemv_q5_k;
    id<MTLComputePipelineState> p_gemv_q6_k;
    id<MTLComputePipelineState> p_hc_rmsnorm;
    id<MTLComputePipelineState> p_hc_silu_inj;
    id<MTLComputePipelineState> p_hc_collapse;
    id<MTLComputePipelineState> p_hc_combine;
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

static inline void encode_gemv(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    MalmTensorRef wref,
    id<MTLBuffer> x, uint64_t x_off,
    id<MTLBuffer> y, uint64_t y_off,
    uint32_t K, uint32_t M
) {
    id<MTLComputePipelineState> pso = nil;
    switch (wref.elem_type) {
        case 0:  pso = e->p_gemv_f32;  break;
        case 8:  pso = e->p_gemv_q8_0; break;
        case 12: pso = e->p_gemv_q4_k; break;
        case 13: pso = e->p_gemv_q5_k; break;
        case 14: pso = e->p_gemv_q6_k; break;
        case 30: pso = e->p_gemv_bf16; break;
        default:
            fprintf(stderr, "malm_qwen4: unsupported GEMV elem_type %u\n", wref.elem_type);
            return;
    }
    uint32_t dims[2] = { K, M };
    uint32_t n_tg = (M + 3u) / 4u;
    [enc setComputePipelineState:pso];
    [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
    [enc setBuffer:x offset:x_off atIndex:1];
    [enc setBuffer:y offset:y_off atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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

    uint32_t out_m = has_inj ? 260u : 256u;
    encode_gemv(e, enc, r_down_inj, e->b_xhat, 0, e->b_hc_u, 0, 8192u, out_m);

    [enc setComputePipelineState:e->p_hc_silu_inj];
    [enc setBuffer:e->b_hc_u offset:0 atIndex:0];
    [enc setBuffer:e->b_hc_lo offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj offset:0 atIndex:2];
    [enc setBytes:&has_inj length:sizeof(has_inj) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(out_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    encode_gemv(e, enc, r_up, e->b_hc_lo, 0, e->b_hc_g, 0, 256u, 8192u);

    [enc setComputePipelineState:e->p_hc_collapse];
    [enc setBuffer:e->b_xhat offset:0 atIndex:0];
    [enc setBuffer:e->b_hc_g offset:0 atIndex:1];
    [enc setBuffer:e->b_cur offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void encode_hc_combine(MalmQwen4Engine *e, id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:e->p_hc_combine];
    [enc setBuffer:e->b_R offset:0 atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
        e->p_gemv_q4_k         = make_pso(e->device, lib, @"gemv_q4_k");
        e->p_gemv_q5_k         = make_pso(e->device, lib, @"gemv_q5_k");
        e->p_gemv_q6_k         = make_pso(e->device, lib, @"gemv_q6_k");
        e->p_hc_rmsnorm        = make_pso(e->device, lib, @"hc_grouped_rmsnorm");
        e->p_hc_silu_inj       = make_pso(e->device, lib, @"hc_silu_scale_inject");
        e->p_hc_collapse       = make_pso(e->device, lib, @"hc_gate_collapse");
        e->p_hc_combine        = make_pso(e->device, lib, @"hc_combine");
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
    uint32_t pos
) {
    const MalmTensorRef *L = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];

    encode_hc_mix(e, enc, L[0], L[1], L[2], 1u);

    if (((il + 1u) % 4u) != 0u) {
        encode_gemv(e, enc, L[14], e->b_cur, 0, e->b_qkvz, 0, 2048u, 12288u);
        encode_gemv(e, enc, L[16], e->b_cur, 0, e->b_beta_alpha, 0, 2048u, 64u);

        uint64_t cstate_off = (uint64_t)gdn_idx * 3ULL * 8192ULL * sizeof(float);
        [enc setComputePipelineState:e->p_gdn_conv1d];
        [enc setBuffer:e->b_qkvz offset:0 atIndex:0];
        [enc setBuffer:e->b_gdn_cstate offset:cstate_off atIndex:1];
        [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
        [enc setBuffer:e->b_qkv_conv offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:e->p_gdn_l2norm];
        [enc setBuffer:e->b_qkv_conv offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint64_t S_off = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(float);
        [enc setComputePipelineState:e->p_gdn_recur];
        [enc setBuffer:e->b_qkv_conv offset:0 atIndex:0];
        [enc setBuffer:e->b_beta_alpha offset:0 atIndex:1];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
        [enc setBuffer:e->b_gdn_S offset:S_off atIndex:4];
        [enc setBuffer:e->b_gdn_o offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:e->p_gdn_gate_norm];
        [enc setBuffer:e->b_gdn_o offset:0 atIndex:0];
        [enc setBuffer:e->b_qkvz offset:0 atIndex:1];
        [enc setBuffer:e->slabs[L[19].slab_idx] offset:L[19].offset atIndex:2];
        [enc setBuffer:e->b_gdn_y offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_gemv(e, enc, L[20], e->b_gdn_y, 0, e->b_sub_out, 0, 4096u, 2048u);
    } else {
        encode_gemv(e, enc, L[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u);
        encode_gemv(e, enc, L[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u);
        encode_gemv(e, enc, L[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u);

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

        uint32_t seq_len = pos + 1u;
        [enc setComputePipelineState:e->p_qsa_attn_dense];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
        [enc setBuffer:e->b_K_cache offset:kv_layer_off atIndex:2];
        [enc setBuffer:e->b_V_cache offset:kv_layer_off atIndex:3];
        [enc setBuffer:e->b_attn_o offset:0 atIndex:4];
        [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        encode_gemv(e, enc, L[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u);
    }

    encode_hc_combine(e, enc);

    encode_hc_mix(e, enc, L[3], L[4], L[5], 1u);

    encode_gemv(e, enc, L[6], e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u);
    [enc setComputePipelineState:e->p_moe_router];
    [enc setBuffer:e->b_router_logits offset:0 atIndex:0];
    [enc setBuffer:e->b_top_ids       offset:0 atIndex:1];
    [enc setBuffer:e->b_top_w         offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:e->p_moe_gate_up_iq4xs];
    [enc setBuffer:e->slabs[L[7].slab_idx] offset:L[7].offset atIndex:0];
    [enc setBuffer:e->slabs[L[8].slab_idx] offset:L[8].offset atIndex:1];
    [enc setBuffer:e->b_cur     offset:0 atIndex:2];
    [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
    [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(512u / 4u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:e->p_moe_down_q4k];
    [enc setBuffer:e->slabs[L[9].slab_idx] offset:L[9].offset atIndex:0];
    [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
    [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
    [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(2048u / 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    encode_gemv(e, enc, L[11], e->b_cur, 0, e->b_shexp_g, 0, 2048u, 512u);
    encode_gemv(e, enc, L[12], e->b_cur, 0, e->b_shexp_u, 0, 2048u, 512u);
    uint32_t shexp_n = 512u;
    [enc setComputePipelineState:e->p_swiglu];
    [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
    [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
    [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
    [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    encode_gemv(e, enc, L[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u);

    [enc setComputePipelineState:e->p_add_shexp];
    [enc setBuffer:e->b_cur offset:0 atIndex:0];
    [enc setBuffer:e->slabs[L[10].slab_idx] offset:L[10].offset atIndex:1];
    [enc setBuffer:e->b_shexp_y offset:0 atIndex:2];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    encode_hc_combine(e, enc);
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
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t dim = 2048u;
        [enc setComputePipelineState:e->p_embed_q5k];
        [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
        [enc setBuffer:e->b_R offset:0 atIndex:1];
        [enc setBytes:&token_id length:sizeof(token_id) atIndex:2];
        [enc setBytes:&dim length:sizeof(dim) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Layer 0 runs on GPU while CPU/NVMe Engram fetch executes in parallel!
        encode_layer_body(e, enc, 0u, 0u, 0u, pos);
        [enc endEncoding];

        // GPU synchronizes with Engram pager right before Layer 1 PLE
        [cb encodeWaitForEvent:e->ple_event value:wait_val];

        enc = [cb computeCommandEncoder];

        encode_gemv(e, enc, e->refs[5], e->b_emb_ple, 0, e->b_ple_K, 0, 2048u, 8192u);
        encode_gemv(e, enc, e->refs[6], e->b_emb_ple, 0, e->b_ple_V, 0, 2048u, 2048u);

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

        [enc setComputePipelineState:e->p_ple_conv_inj];
        [enc setBuffer:e->b_R        offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_G    offset:0 atIndex:1];
        [enc setBuffer:e->b_ple_Ghat offset:0 atIndex:2];
        [enc setBuffer:e->b_ple_hist offset:0 atIndex:3];
        [enc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t gdn_idx = 1u;
        uint32_t qsa_idx = 0u;
        for (uint32_t il = 1u; il < MALM_NUM_LAYERS; ++il) {
            encode_layer_body(e, enc, il, gdn_idx, qsa_idx, pos);
            if (((il + 1u) % 4u) != 0u) gdn_idx++;
            else qsa_idx++;
        }

        if (compute_logits) {
            encode_hc_mix(e, enc, e->refs[1], e->refs[2], e->refs[3], 0u);
            encode_gemv(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, 248320u);

            uint32_t vocab = 248320u;
            [enc setComputePipelineState:e->p_argmax1];
            [enc setBuffer:e->b_logits  offset:0 atIndex:0];
            [enc setBuffer:e->b_arg_val offset:0 atIndex:1];
            [enc setBuffer:e->b_arg_idx offset:0 atIndex:2];
            [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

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
