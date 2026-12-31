// ============================================================================
// Sprint Q3: Native Metal 3.1 DFlash2 Parallel Block Diffusion Drafter Driver
// Included by metal/qwen4_engine.m after MalmQwen4Engine & encode_gemm_batch.
// ============================================================================

#define MALM_DF2_LAYERS         5u
#define MALM_DF2_RING_SIZE      2048u
#define MALM_DF2_TAP_MIN_ROWS   256u
#define MALM_DF2_MASK_TOK       248077u
#define MALM_DF2_NARROW_BASE    95744u
#define MALM_DF2_NARROW_SPEC    248000u
#define MALM_DF2_NARROW_VOCAB   96064u

static inline size_t dflash2_ring_bytes(void) {
    // 5 layers * 2048 slots * 2 KV heads * 128 head_dim * sizeof(half) = 5 MiB per K or V
    return (size_t)MALM_DF2_LAYERS * (size_t)MALM_DF2_RING_SIZE * 2ULL * 128ULL * sizeof(uint16_t);
}

static inline void dflash2_reset_alpha(MalmQwen4Engine *e) {
    if (!e) return;
    e->df_alpha_ema = 0.88f;
    e->df_last_pred_accept = 0.0f;
}

static inline void dflash2_observe_round(MalmQwen4Engine *e, uint32_t accepted) {
    if (!e || !e->has_dflash2) return;
    float cur = e->df_alpha_ema;
    if (cur < 0.45f || cur > 0.96f) cur = 0.88f;
    float pred = e->df_last_pred_accept;
    if (pred < 0.15f) return;
    float ratio = ((float)accepted + 0.35f) / (pred + 0.35f);
    if (ratio < 0.55f) ratio = 0.55f;
    if (ratio > 1.30f) ratio = 1.30f;
    // Damped multiplier: tree expected accepted tokens scale super-linearly (~alpha^1.5..2)
    float implied = cur * (0.5f + 0.5f * ratio);
    float next_a = 0.80f * cur + 0.20f * implied;
    if (next_a < 0.45f) next_a = 0.45f;
    if (next_a > 0.96f) next_a = 0.96f;
    e->df_alpha_ema = next_a;
}

static void dflash2_reset_live(MalmQwen4Engine *e) {
    if (!e || !e->has_dflash2) return;
    e->df_ring_len   = 0u;
    e->df_pend_count = 0u;
    e->df_pend_pos0  = 0u;
    dflash2_reset_alpha(e);
}

static int dflash2_set_tap_rows(MalmQwen4Engine *e, uint32_t target_rows) {
    if (!e || !e->device) return 0;
    flush_pending_post_cb(e);
    if (target_rows == 0u) {
        if (e->b_df_tap) {
            if (@available(macOS 15.0, *)) {
                if (e->engine_rset) {
                    id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                    [rset removeAllocation:e->b_df_tap];
                    [rset commit];
                }
            }
            e->b_df_tap = nil;
        }
        e->df_tap_cap = 0u;
        return 1;
    }
    if (e->b_df_tap && e->df_tap_cap == target_rows) return 1;
    // Remove and release old b_df_tap FIRST (dead whenever resizing) so wired RAM never spikes!
    if (e->b_df_tap) {
        if (@available(macOS 15.0, *)) {
            if (e->engine_rset) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                [rset removeAllocation:e->b_df_tap];
                [rset commit];
            }
        }
        e->b_df_tap = nil;
        e->df_tap_cap = 0u;
    }
    id<MTLBuffer> nt = alloc_shared(e->device, (size_t)target_rows * 10240ULL * sizeof(float));
    if (!nt) {
        if (target_rows > MALM_DF2_TAP_MIN_ROWS) {
            // Preserve working 256-row decode buffer if transient 1024-row prefill growth fails.
            id<MTLBuffer> fb = alloc_shared(e->device, (size_t)MALM_DF2_TAP_MIN_ROWS * 10240ULL * sizeof(float));
            if (fb) {
                e->b_df_tap = fb;
                e->df_tap_cap = MALM_DF2_TAP_MIN_ROWS;
                if (@available(macOS 15.0, *)) {
                    if (e->engine_rset) {
                        id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                        [rset addAllocation:fb];
                        [rset commit];
                        if (__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE)) {
                            [rset requestResidency];
                        }
                    }
                }
            }
        }
        return 0;
    }
    e->b_df_tap = nt;
    e->df_tap_cap = target_rows;
    if (@available(macOS 15.0, *)) {
        if (e->engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            [rset addAllocation:nt];
            [rset commit];
            if (__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE)) {
                [rset requestResidency];
            }
        }
    }
    return 1;
}

static int dflash2_ensure_tap_cap(MalmQwen4Engine *e, uint32_t need_rows) {
    if (!e || !e->has_dflash2 || e->df2_shed) return 0;
    if (e->b_df_tap && need_rows <= e->df_tap_cap) return 1;
    uint32_t cap = (need_rows <= MALM_DF2_TAP_MIN_ROWS) ? MALM_DF2_TAP_MIN_ROWS : MALM_MAX_BATCH;
    return dflash2_set_tap_rows(e, cap);
}

static int dflash2_set_shed_buffers(MalmQwen4Engine *e, uint32_t shed) {
    if (!e || !e->device) return 0;
    flush_pending_post_cb(e);
    dflash2_reset_live(e);
    if (shed) {
        if (@available(macOS 15.0, *)) {
            if (e->engine_rset) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                id<MTLBuffer> drop[] = { e->b_df_tap, e->b_df_K_ring, e->b_df_V_ring, e->b_df_logits };
                for (size_t i = 0; i < sizeof(drop) / sizeof(drop[0]); ++i) {
                    if (drop[i]) [rset removeAllocation:drop[i]];
                }
                [rset commit];
            }
        }
        e->b_df_tap    = nil;
        e->b_df_K_ring = nil;
        e->b_df_V_ring = nil;
        e->b_df_logits = nil;
        e->df_tap_cap  = 0u;
        return 1;
    } else {
        size_t rb = dflash2_ring_bytes();
        id<MTLBuffer> tap = e->b_df_tap    ? e->b_df_tap    : alloc_shared(e->device, (size_t)MALM_DF2_TAP_MIN_ROWS * 10240ULL * sizeof(float));
        id<MTLBuffer> kr  = e->b_df_K_ring ? e->b_df_K_ring : alloc_shared(e->device, rb);
        id<MTLBuffer> vr  = e->b_df_V_ring ? e->b_df_V_ring : alloc_shared(e->device, rb);
        id<MTLBuffer> lg  = e->b_df_logits ? e->b_df_logits : alloc_shared(e->device, 7ULL * (size_t)MALM_DF2_NARROW_VOCAB * sizeof(float));
        if (!tap || !kr || !vr || !lg) {
            fprintf(stderr, "malm_dflash2: failed to reallocate DFlash2 buffers on unshed; keeping DFlash2 shed\n");
            if (@available(macOS 15.0, *)) {
                if (e->engine_rset) {
                    id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                    id<MTLBuffer> drop[] = { e->b_df_tap, e->b_df_K_ring, e->b_df_V_ring, e->b_df_logits };
                    for (size_t i = 0; i < sizeof(drop) / sizeof(drop[0]); ++i) {
                        if (drop[i]) [rset removeAllocation:drop[i]];
                    }
                    [rset commit];
                }
            }
            e->b_df_tap    = nil;
            e->b_df_K_ring = nil;
            e->b_df_V_ring = nil;
            e->b_df_logits = nil;
            e->df_tap_cap  = 0u;
            return 0;
        }
        e->b_df_tap    = tap;
        e->b_df_K_ring = kr;
        e->b_df_V_ring = vr;
        e->b_df_logits = lg;
        e->df_tap_cap  = MALM_DF2_TAP_MIN_ROWS;
        if (@available(macOS 15.0, *)) {
            if (e->engine_rset) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                id<MTLBuffer> add[] = { e->b_df_tap, e->b_df_K_ring, e->b_df_V_ring, e->b_df_logits };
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
}

static inline void dflash2_maybe_capture_layer_tap(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    uint32_t il,
    uint32_t B
) {
    if (!e->has_dflash2 || e->df2_shed || e->df_skip_tap_capture || !e->b_df_tap || B > e->df_tap_cap) return;
    // target_layer_ids = [19, 23, 27, 31, 35] -> next-layer HC-mixed b_cur at il in {20, 24, 28, 32, 36}
    if (il < 20u || il > 36u || ((il - 20u) & 3u) != 0u) return;
    uint32_t slot = (il - 20u) >> 2;
    [enc setComputePipelineState:e->p_df_tap_copy];
    [enc setBuffer:e->b_cur    offset:0 atIndex:0];
    [enc setBuffer:e->b_df_tap offset:0 atIndex:1];
    [enc setBytes:&slot length:sizeof(slot) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(2u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// Encode context KV update into an active concurrent compute encoder:
// Reads `n_rows` from `e->b_df_tap` starting at row `tap_row0`, projects through `fc` + `hidden_norm`,
// and writes per-layer RoPE'd K and V into the 2048-slot sliding ring at positions `pos0 .. pos0+n_rows-1`.
static void dflash2_encode_ctx_kv_commit_in_cb(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    uint32_t tap_row0,
    uint32_t n_rows,
    uint32_t pos0
) {
    if (n_rows == 0u) return;
    const MalmTensorRef *R = e->dflash_refs;
    uint64_t tap_off = (uint64_t)tap_row0 * 10240ULL * sizeof(float);

    // 1. p = fc(tap) [n_rows, 2048]
    encode_gemm_batch(e, enc, R[0], e->b_df_tap, tap_off, e->b_df_hc0, 0ULL, 10240u, 2048u, n_rows);
    enc_barrier(enc);

    // 2. hc = RMSNorm(p, hidden_norm) [n_rows, 2048]
    [enc setComputePipelineState:e->p_df_rmsnorm];
    [enc setBuffer:e->b_df_hc0 offset:0 atIndex:0];
    [enc setBuffer:e->dflash_slab offset:R[1].offset atIndex:1];
    [enc setBuffer:e->b_df_hc  offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_barrier(enc);

    // 3. For each of 5 draft layers: k_proj, v_proj -> k_norm + NeoX RoPE -> K_ring, V_ring
    for (uint32_t li = 0u; li < MALM_DF2_LAYERS; ++li) {
        const MalmTensorRef *L = &R[MALM_DFLASH2_GLOBAL_SLOTS + li * MALM_DFLASH2_LAYER_STRIDE];
        encode_gemm_batch(e, enc, L[4], e->b_df_hc, 0ULL, e->b_df_kraw, 0ULL, 2048u, 256u, n_rows);
        encode_gemm_batch(e, enc, L[5], e->b_df_hc, 0ULL, e->b_df_vraw, 0ULL, 2048u, 256u, n_rows);
        enc_barrier(enc);

        uint64_t roff = (uint64_t)li * (uint64_t)MALM_DF2_RING_SIZE * 2ULL * 128ULL * sizeof(uint16_t);
        [enc setComputePipelineState:e->p_df_kv_ring];
        [enc setBuffer:e->b_df_kraw   offset:0 atIndex:0];
        [enc setBuffer:e->b_df_vraw   offset:0 atIndex:1];
        [enc setBuffer:e->dflash_slab offset:L[7].offset atIndex:2];
        [enc setBuffer:e->b_df_K_ring offset:roff atIndex:3];
        [enc setBuffer:e->b_df_V_ring offset:roff atIndex:4];
        [enc setBytes:&pos0 length:sizeof(pos0) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2u, n_rows, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        enc_barrier(enc);
    }
}

// Synchronously commit context rows after prefill chunk (or before prefix-cache save)
static void dflash2_commit_ctx_sync(MalmQwen4Engine *e, uint32_t tap_row0, uint32_t n_rows, uint32_t pos0) {
    if (!e || !e->has_dflash2 || e->df2_shed || !e->b_df_tap || !e->b_df_K_ring || !e->b_df_V_ring || n_rows == 0u) return;
    if (n_rows > e->df_tap_cap || tap_row0 > e->df_tap_cap - n_rows) {
        e->df_ring_len = 0u;
        e->df_pend_count = 0u;
        e->df_pend_pos0 = 0u;
        return;
    }
    if (e->test_force_df2_commit_err) {
        e->test_force_df2_commit_err = 0u;
        (void)flush_pending_post_cb(e);
        e->df_ring_len = 0u;
        e->df_pend_count = 0u;
        e->df_pend_pos0 = 0u;
        e->last_cb_error = 1u;
        if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
        return;
    }
    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    dflash2_encode_ctx_kv_commit_in_cb(e, enc, tap_row0, n_rows, pos0);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    uint32_t post_err = flush_pending_post_cb(e);
    if (!cb.error && !post_err) {
        e->df_ring_len = pos0 + n_rows;
        e->df_pend_count = 0u;
    } else {
        e->df_ring_len = 0u;
        e->df_pend_count = 0u;
        e->df_pend_pos0 = 0u;
        e->last_cb_error = 1u;
        if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
        if (cb.error) {
            fprintf(stderr, "malm_dflash2: ctx KV commit CB error: %s\n", cb.error.localizedDescription.UTF8String);
        }
    }
}

static void dflash2_flush_pending(MalmQwen4Engine *e) {
    if (!e || !e->has_dflash2 || e->df2_shed || e->df_pend_count == 0u) return;
    dflash2_commit_ctx_sync(e, 0u, e->df_pend_count, e->df_pend_pos0);
}

// Prefix cache snapshot helpers (10 MiB max per slot)
static void dflash2_prefix_slot_save(MalmQwen4Engine *e, MalmPrefixSlot *dst) {
    if (!e || !e->has_dflash2 || e->df2_shed || !e->b_df_K_ring || !e->b_df_V_ring) {
        dst->df_valid = 0u;
        dst->df_ring_len = 0u;
        return;
    }
    dflash2_flush_pending(e);
    if (e->last_cb_error || e->df_pend_count > 0u || dst->len == 0u || e->df_ring_len != dst->len) {
        dst->df_valid = 0u;
        dst->df_ring_len = 0u;
        return;
    }
    size_t rb = dflash2_ring_bytes();
    if (!dst->df_K_ring) dst->df_K_ring = malloc(rb);
    if (!dst->df_V_ring) dst->df_V_ring = malloc(rb);
    if (!dst->df_K_ring || !dst->df_V_ring) {
        free(dst->df_K_ring); dst->df_K_ring = NULL;
        free(dst->df_V_ring); dst->df_V_ring = NULL;
        dst->df_valid = 0u;
        return;
    }
    memcpy(dst->df_K_ring, e->b_df_K_ring.contents, rb);
    memcpy(dst->df_V_ring, e->b_df_V_ring.contents, rb);
    dst->df_ring_len = e->df_ring_len;
    dst->df_valid = 1u;
}

static void dflash2_prefix_slot_restore(MalmQwen4Engine *e, const MalmPrefixSlot *src) {
    if (!e || !e->has_dflash2 || e->df2_shed || !e->b_df_K_ring || !e->b_df_V_ring) return;
    if (src->df_valid && src->df_K_ring && src->df_V_ring) {
        size_t rb = dflash2_ring_bytes();
        memcpy(e->b_df_K_ring.contents, src->df_K_ring, rb);
        memcpy(e->b_df_V_ring.contents, src->df_V_ring, rb);
        e->df_ring_len = src->df_ring_len;
        e->df_pend_count = 0u;
        e->df_pend_pos0 = 0u;
    } else {
        dflash2_reset_live(e);
    }
}

static void dflash2_release_all_buffers(MalmQwen4Engine *e) {
    if (!e) return;
    if (@available(macOS 15.0, *)) {
        if (e->engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            id<MTLBuffer> drop[] = {
                e->b_df_tap, e->b_df_hc0, e->b_df_hc, e->b_df_kraw, e->b_df_vraw,
                e->b_df_K_ring, e->b_df_V_ring, e->b_df_h, e->b_df_xn, e->b_df_dyn, e->b_df_c0,
                e->b_df_Q, e->b_df_Qrot, e->b_df_Kblk, e->b_df_ao, e->b_df_oout,
                e->b_df_gate, e->b_df_up, e->b_df_hmlp, e->b_df_hfin, e->b_df_selh,
                e->b_df_logits, e->b_df_part_val, e->b_df_part_idx, e->b_df_tree_cand
            };
            int any = 0;
            for (size_t i = 0; i < sizeof(drop) / sizeof(drop[0]); ++i) {
                if (drop[i] && (!e->scratch_heap || drop[i].heap != e->scratch_heap)) {
                    [rset removeAllocation:drop[i]];
                    any = 1;
                }
            }
            if (any) [rset commit];
        }
    }
    e->b_df_tap = nil; e->b_df_hc0 = nil; e->b_df_hc = nil; e->b_df_kraw = nil; e->b_df_vraw = nil;
    e->b_df_K_ring = nil; e->b_df_V_ring = nil; e->b_df_h = nil; e->b_df_xn = nil; e->b_df_dyn = nil;
    e->b_df_c0 = nil; e->b_df_Q = nil; e->b_df_Qrot = nil; e->b_df_Kblk = nil; e->b_df_ao = nil;
    e->b_df_oout = nil; e->b_df_gate = nil; e->b_df_up = nil; e->b_df_hmlp = nil; e->b_df_hfin = nil;
    e->b_df_selh = nil; e->b_df_logits = nil; e->b_df_part_val = nil; e->b_df_part_idx = nil;
    e->b_df_tree_cand = nil;
    e->df_tap_cap = 0u;
}

static int dflash2_init_core_and_psos(MalmQwen4Engine *e) {
    // Requires certified full-248K Q4_0 LM head sketch capability (built lazily on first wake!)
    // so we reuse it with 0 extra LM head RAM and 0 startup GPU dispatches.
    if (!e->cert_lm_capable && (!e->b_draft_lm_qs || !e->b_draft_lm_sc)) {
        fprintf(stderr, "malm_dflash2: requires certified 248K Q4_0 LM head sketch\n");
        return 0;
    }
    id<MTLLibrary> lib = e->lib ? e->lib : load_kernels_library(e->device);
    if (!lib) {
        fprintf(stderr, "malm_dflash2: failed to load metallib\n");
        return 0;
    }

    // Release any previous DFlash2 buffers from engine_rset before (re-)attaching
    dflash2_release_all_buffers(e);

    e->p_df_tap_copy        = make_pso(e->device, lib, @"df2_tap_copy_f32");
    e->p_df_rmsnorm         = make_pso(e->device, lib, @"df2_rmsnorm_batch");
    e->p_df_kv_ring         = make_pso(e->device, lib, @"df2_kv_norm_rope_ring_store");
    e->p_df_embed_q5k       = make_pso(e->device, lib, @"df2_block_embed_q5k");
    e->p_df_dyn_conv        = make_pso(e->device, lib, @"df2_dyn_conv_b8");
    e->p_df_qk_rope         = make_pso(e->device, lib, @"df2_qk_norm_rope_b8");
    e->p_df_gqa_attn        = make_pso(e->device, lib, @"df2_gqa_attn_b8");
    e->p_df_gqa_attn_v2_sk  = make_pso(e->device, lib, @"df2_gqa_attn_b8_v2_sk");
    e->p_df_gqa_attn_v2_red = make_pso(e->device, lib, @"df2_gqa_attn_b8_v2_sk_red");
    if (!e->p_df_lm_narrow_fast) e->p_df_lm_narrow_fast = make_pso(e->device, lib, @"df2_lm_head_narrow_q4_0_b8_fast");
    e->p_df_topk1           = make_pso(e->device, lib, @"df2_topk16_stage1");
    e->p_df_sel_tree        = make_pso(e->device, lib, @"df2_selector_tree_extract");

    if (!e->p_df_tap_copy || !e->p_df_rmsnorm || !e->p_df_kv_ring || !e->p_df_embed_q5k ||
        !e->p_df_dyn_conv || !e->p_df_qk_rope || !e->p_df_gqa_attn ||
        !e->p_df_gqa_attn_v2_sk || !e->p_df_gqa_attn_v2_red || !e->p_df_lm_narrow_fast ||
        !e->p_df_topk1 || !e->p_df_sel_tree) {
        fprintf(stderr, "malm_dflash2: one or more DFlash2 PSOs missing\n");
        return 0;
    }

    size_t MB = (size_t)MALM_MAX_BATCH;
    size_t rb = dflash2_ring_bytes();
    // Start with 256-row tap buffer (10 MiB, saves -30 MiB vs 1024-row!); grows lazily to 1024 only
    // during 257..8192-token prefill chunks and shrinks right back to 256 rows for decode & idle.
    e->b_df_tap      = alloc_shared(e->device, (size_t)MALM_DF2_TAP_MIN_ROWS * 10240ULL * sizeof(float));
    e->df_tap_cap    = e->b_df_tap ? MALM_DF2_TAP_MIN_ROWS : 0u;
    e->df2_shed      = 0u;
    // Alias transient DFlash2 context-projection scratch (18 MiB) onto trunk scratch_heap:
    // ONLY used in dflash2_encode_ctx_kv_commit_in_cb / encode_dflash2_draft_round when trunk is 100% idle!
    int df_proj_in_heap = (e->scratch_heap != nil) ? 1 : 0;
    if (df_proj_in_heap) {
        const size_t kMiB = 1024ULL * 1024ULL;
        e->b_df_hc0  = [e->scratch_heap newBufferWithLength:MB * 2048ULL * sizeof(float) options:MTLResourceStorageModeShared offset:0ULL];
        e->b_df_hc   = [e->scratch_heap newBufferWithLength:MB * 2048ULL * sizeof(float) options:MTLResourceStorageModeShared offset:8ULL * kMiB];
        e->b_df_kraw = [e->scratch_heap newBufferWithLength:MB * 256ULL  * sizeof(float) options:MTLResourceStorageModeShared offset:16ULL * kMiB];
        e->b_df_vraw = [e->scratch_heap newBufferWithLength:MB * 256ULL  * sizeof(float) options:MTLResourceStorageModeShared offset:17ULL * kMiB];
    } else {
        e->b_df_hc0  = alloc_shared(e->device, MB * 2048ULL * sizeof(float));
        e->b_df_hc   = alloc_shared(e->device, MB * 2048ULL * sizeof(float));
        e->b_df_kraw = alloc_shared(e->device, MB * 256ULL  * sizeof(float));
        e->b_df_vraw = alloc_shared(e->device, MB * 256ULL  * sizeof(float));
    }
    e->b_df_K_ring   = alloc_shared(e->device, rb);                            // 5 MiB
    e->b_df_V_ring   = alloc_shared(e->device, rb);                            // 5 MiB

    // B=8 block scratch (~1.5 MiB total!)
    e->b_df_h        = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    e->b_df_xn       = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    e->b_df_dyn      = alloc_shared(e->device, 8ULL * 512ULL * sizeof(float));
    e->b_df_c0       = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    e->b_df_Q        = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    e->b_df_Qrot     = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    e->b_df_Kblk     = alloc_shared(e->device, 8ULL * 256ULL * sizeof(uint16_t));
    e->b_df_ao       = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    e->b_df_oout     = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    e->b_df_gate     = alloc_shared(e->device, 8ULL * 6144ULL * sizeof(float));
    e->b_df_up       = alloc_shared(e->device, 8ULL * 6144ULL * sizeof(float));
    e->b_df_hmlp     = alloc_shared(e->device, 8ULL * 6144ULL * sizeof(float));
    e->b_df_hfin     = alloc_shared(e->device, 7ULL * 2048ULL * sizeof(float));
    e->b_df_selh     = alloc_shared(e->device, 7ULL * 256ULL * sizeof(float));
    e->b_df_logits   = alloc_shared(e->device, 7ULL * (size_t)MALM_DF2_NARROW_VOCAB * sizeof(float)); // 2.57 MiB
    e->b_df_part_val = alloc_shared(e->device, 7ULL * 1024ULL * sizeof(float));
    e->b_df_part_idx = alloc_shared(e->device, 7ULL * 1024ULL * sizeof(uint32_t));
    e->b_df_tree_cand = alloc_shared(e->device, 256ULL * sizeof(uint32_t));

    if (!e->b_df_tap || !e->b_df_hc0 || !e->b_df_hc || !e->b_df_kraw || !e->b_df_vraw ||
        !e->b_df_K_ring || !e->b_df_V_ring || !e->b_df_h || !e->b_df_xn || !e->b_df_dyn ||
        !e->b_df_c0 || !e->b_df_Q || !e->b_df_Qrot || !e->b_df_Kblk || !e->b_df_ao ||
        !e->b_df_oout || !e->b_df_gate || !e->b_df_up || !e->b_df_hmlp || !e->b_df_hfin ||
        !e->b_df_selh || !e->b_df_logits || !e->b_df_part_val || !e->b_df_part_idx || !e->b_df_tree_cand) {
        fprintf(stderr, "malm_dflash2: scratch buffer allocation failed\n");
        dflash2_release_all_buffers(e);
        return 0;
    }

    // Add DFlash2 dedicated buffers into engine residency set (macOS 15+).
    // Skip e->dflash_slab (already managed in its own MTLResidencySet by load_weights_to_metal)
    // and skip heap-aliased b_df_hc0/hc/kraw/vraw (covered by e->scratch_heap in engine_rset!).
    if (@available(macOS 15.0, *)) {
        if (e->engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            id<MTLBuffer> df_bufs[] = {
                e->b_df_tap,
                df_proj_in_heap ? nil : e->b_df_hc0,
                df_proj_in_heap ? nil : e->b_df_hc,
                df_proj_in_heap ? nil : e->b_df_kraw,
                df_proj_in_heap ? nil : e->b_df_vraw,
                e->b_df_K_ring, e->b_df_V_ring, e->b_df_h, e->b_df_xn, e->b_df_dyn, e->b_df_c0,
                e->b_df_Q, e->b_df_Qrot, e->b_df_Kblk, e->b_df_ao, e->b_df_oout,
                e->b_df_gate, e->b_df_up, e->b_df_hmlp, e->b_df_hfin, e->b_df_selh,
                e->b_df_logits, e->b_df_part_val, e->b_df_part_idx, e->b_df_tree_cand
            };
            for (size_t i = 0; i < sizeof(df_bufs) / sizeof(df_bufs[0]); ++i) {
                if (df_bufs[i]) [rset addAllocation:df_bufs[i]];
            }
            [rset commit];
            if (__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE)) {
                [rset requestResidency];
            }
        }
    }
    // Start idle/purgeable when engine is still unpinned at startup so macOS never swaps dead scratch!
    if (!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE)) {
        [e->b_df_tap setPurgeableState:MTLPurgeableStateEmpty];
        [e->b_df_logits setPurgeableState:MTLPurgeableStateEmpty];
        [e->b_df_K_ring setPurgeableState:MTLPurgeableStateEmpty];
        [e->b_df_V_ring setPurgeableState:MTLPurgeableStateEmpty];
    }
    dflash2_reset_alpha(e);
    return 1;
}

// Helper for exact narrow-vocab truncated distribution when sampling (temperature > 0)
static uint32_t build_narrow_truncated_dist(
    MalmQwen4Engine *e,
    const float *logits,
    uint32_t *out_ids,
    float *out_probs
) {
    uint32_t keep = build_truncated_dist(e, logits, MALM_DF2_NARROW_VOCAB, 0u, out_ids, out_probs);
    for (uint32_t i = 0u; i < keep; ++i) {
        if (out_ids[i] >= MALM_DF2_NARROW_BASE) {
            out_ids[i] = MALM_DF2_NARROW_SPEC + (out_ids[i] - MALM_DF2_NARROW_BASE);
        }
    }
    return keep;
}

// Execute ONE complete DFlash2 parallel block draft round in ONE single Metal command buffer:
//   [optional deferred ctx KV commit] -> [B=8 embed] -> [5 dense layers] -> [norm + sel_proj]
//   -> [96K narrow Q4_0 LM head] -> [exact top-16 + 7-step bilinear selector walk]
// Writes `K = min(max_draft, 7)` draft tokens to `out_draft_toks[0..K-1]`. Returns 1 on success.
static int encode_dflash2_draft_round(
    MalmQwen4Engine *e,
    uint32_t anchor_tok,
    uint32_t anchor_pos,
    uint32_t max_draft,
    uint32_t do_sample,
    uint32_t allow_tree,
    uint32_t *out_draft_toks,
    uint32_t draft_q_ids[MALM_MAX_SPEC_M][256],
    float    draft_q_probs[MALM_MAX_SPEC_M][256],
    uint32_t *draft_q_keep,
    float    *draft_q_chosen_p,
    uint32_t *out_k
) {
    if (!e || !e->has_dflash2 || e->df2_shed || !e->b_df_K_ring || !e->b_df_V_ring || !e->b_df_logits ||
        !e->b_draft_lm_qs || !e->b_draft_lm_sc || max_draft == 0u || !out_draft_toks || !out_k) return 0;
    uint32_t K = (max_draft > 7u) ? 7u : max_draft;

    const MalmTensorRef *R = e->dflash_refs;
    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    // 0. Fold any deferred context rows from previous verify step directly into the KV ring!
    //    Commit host df_ring_len / df_pend_count ONLY after [cb waitUntilCompleted] succeeds.
    uint32_t pend_cnt  = e->df_pend_count;
    uint32_t pend_pos0 = e->df_pend_pos0;
    if (pend_cnt > 0u) {
        dflash2_encode_ctx_kv_commit_in_cb(e, enc, 0u, pend_cnt, pend_pos0);
    }

    uint32_t cache_len = anchor_pos; // exact number of context tokens strictly before anchor_pos

    // 1. Gather target Q5_K embeddings for [anchor_tok, <|MASK|> x 7] -> b_df_h [8, 2048]
    uint32_t emb_p[2] = { anchor_tok, MALM_DF2_MASK_TOK };
    [enc setComputePipelineState:e->p_df_embed_q5k];
    [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
    [enc setBuffer:e->b_df_h offset:0 atIndex:1];
    [enc setBytes:emb_p length:sizeof(emb_p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(8u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_barrier(enc);

    // 2. 5 Dense DFlash2 layers (B = 8 parallel block!)
    uint32_t cp0[2] = { 0u, 0u };
    uint32_t cp1[2] = { 1u, 1u };
    uint32_t n_sw = 8u * 6144u;
    for (uint32_t li = 0u; li < MALM_DF2_LAYERS; ++li) {
        const MalmTensorRef *L = &R[MALM_DFLASH2_GLOBAL_SLOTS + li * MALM_DFLASH2_LAYER_STRIDE];

        // 2a. input_layernorm
        [enc setComputePipelineState:e->p_df_rmsnorm];
        [enc setBuffer:e->b_df_h      offset:0 atIndex:0];
        [enc setBuffer:e->dflash_slab offset:L[0].offset atIndex:1];
        [enc setBuffer:e->b_df_xn     offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        // 2b. attention_conv.kernel_projection [512, 2048] (Q8_0)
        encode_gemm_batch(e, enc, L[2], e->b_df_xn, 0ULL, e->b_df_dyn, 0ULL, 2048u, 512u, 8u);
        enc_barrier(enc);

        // 2c. attention_conv stage 0 (prepare)
        [enc setComputePipelineState:e->p_df_dyn_conv];
        [enc setBuffer:e->b_df_xn     offset:0 atIndex:0];
        [enc setBuffer:e->dflash_slab offset:L[1].offset atIndex:1];
        [enc setBuffer:e->b_df_dyn    offset:0 atIndex:2];
        [enc setBuffer:e->b_df_h      offset:0 atIndex:3];
        [enc setBuffer:e->b_df_c0     offset:0 atIndex:4];
        [enc setBytes:cp0 length:sizeof(cp0) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(8u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        // 2d. Q, K, V projections (concurrent!)
        encode_gemm_batch(e, enc, L[3], e->b_df_c0, 0ULL, e->b_df_Q,    0ULL, 2048u, 2048u, 8u);
        encode_gemm_batch(e, enc, L[4], e->b_df_c0, 0ULL, e->b_df_kraw, 0ULL, 2048u, 256u,  8u);
        encode_gemm_batch(e, enc, L[5], e->b_df_c0, 0ULL, e->b_df_vraw, 0ULL, 2048u, 256u,  8u);
        enc_barrier(enc);

        // 2e. Block QK-norm + NeoX RoPE (pos = cache_len + 0..7)
        [enc setComputePipelineState:e->p_df_qk_rope];
        [enc setBuffer:e->b_df_Q      offset:0 atIndex:0];
        [enc setBuffer:e->b_df_kraw   offset:0 atIndex:1];
        [enc setBuffer:e->dflash_slab offset:L[6].offset atIndex:2];
        [enc setBuffer:e->dflash_slab offset:L[7].offset atIndex:3];
        [enc setBuffer:e->b_df_Qrot   offset:0 atIndex:4];
        [enc setBuffer:e->b_df_Kblk   offset:0 atIndex:5];
        [enc setBytes:&cache_len length:sizeof(cache_len) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(18u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        enc_barrier(enc);

        // 2f. Causal + sliding-window-2048 GQA 16:2 attention over [ring; block]
        // Sprint T: Split-K MMA (reuses dead b_df_logits, 0 extra RAM) for cache_len >= 128!
        uint64_t roff = (uint64_t)li * (uint64_t)MALM_DF2_RING_SIZE * 2ULL * 128ULL * sizeof(uint16_t);
        if (cache_len >= 128u && e->p_df_gqa_attn_v2_sk && e->p_df_gqa_attn_v2_red) {
            uint32_t n_splits = (cache_len >= 1536u) ? 32u : 16u;
            uint64_t ml_off   = (uint64_t)n_splits * 65536ULL;
            uint32_t sk_p[2]  = { cache_len, n_splits };
            [enc setComputePipelineState:e->p_df_gqa_attn_v2_sk];
            [enc setBuffer:e->b_df_Qrot   offset:0 atIndex:0];
            [enc setBuffer:e->b_df_K_ring offset:roff atIndex:1];
            [enc setBuffer:e->b_df_V_ring offset:roff atIndex:2];
            [enc setBuffer:e->b_df_Kblk   offset:0 atIndex:3];
            [enc setBuffer:e->b_df_vraw   offset:0 atIndex:4];
            [enc setBuffer:e->b_df_logits offset:0 atIndex:5];
            [enc setBuffer:e->b_df_logits offset:ml_off atIndex:6];
            [enc setBytes:sk_p length:sizeof(sk_p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(2u, n_splits, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_df_gqa_attn_v2_red];
            [enc setBuffer:e->b_df_logits offset:0 atIndex:0];
            [enc setBuffer:e->b_df_logits offset:ml_off atIndex:1];
            [enc setBuffer:e->b_df_ao     offset:0 atIndex:2];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(16u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            enc_barrier(enc);
        } else {
            [enc setComputePipelineState:e->p_df_gqa_attn];
            [enc setBuffer:e->b_df_Qrot   offset:0 atIndex:0];
            [enc setBuffer:e->b_df_K_ring offset:roff atIndex:1];
            [enc setBuffer:e->b_df_V_ring offset:roff atIndex:2];
            [enc setBuffer:e->b_df_Kblk   offset:0 atIndex:3];
            [enc setBuffer:e->b_df_vraw   offset:0 atIndex:4];
            [enc setBuffer:e->b_df_ao     offset:0 atIndex:5];
            [enc setBytes:&cache_len length:sizeof(cache_len) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(16u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            enc_barrier(enc);
        }

        // 2g. o_proj + attention_conv stage 1 + residual -> b_df_h
        encode_gemm_batch(e, enc, L[8], e->b_df_ao, 0ULL, e->b_df_oout, 0ULL, 2048u, 2048u, 8u);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_df_dyn_conv];
        [enc setBuffer:e->b_df_oout   offset:0 atIndex:0];
        [enc setBuffer:e->dflash_slab offset:L[1].offset atIndex:1];
        [enc setBuffer:e->b_df_dyn    offset:0 atIndex:2];
        [enc setBuffer:e->b_df_h      offset:0 atIndex:3];
        [enc setBuffer:e->b_df_h      offset:0 atIndex:4];
        [enc setBytes:cp1 length:sizeof(cp1) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(8u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        // 2h. post_attention_layernorm
        [enc setComputePipelineState:e->p_df_rmsnorm];
        [enc setBuffer:e->b_df_h      offset:0 atIndex:0];
        [enc setBuffer:e->dflash_slab offset:L[9].offset atIndex:1];
        [enc setBuffer:e->b_df_xn     offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        // 2i. mlp_conv.kernel_projection [512, 2048] (Q8_0) + stage 0 prepare
        encode_gemm_batch(e, enc, L[11], e->b_df_xn, 0ULL, e->b_df_dyn, 0ULL, 2048u, 512u, 8u);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_df_dyn_conv];
        [enc setBuffer:e->b_df_xn     offset:0 atIndex:0];
        [enc setBuffer:e->dflash_slab offset:L[10].offset atIndex:1];
        [enc setBuffer:e->b_df_dyn    offset:0 atIndex:2];
        [enc setBuffer:e->b_df_h      offset:0 atIndex:3];
        [enc setBuffer:e->b_df_c0     offset:0 atIndex:4];
        [enc setBytes:cp0 length:sizeof(cp0) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(8u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        // 2j. gate_proj, up_proj (concurrent!) -> SwiGLU -> down_proj -> mlp_conv stage 1 + residual
        encode_gemm_batch(e, enc, L[12], e->b_df_c0, 0ULL, e->b_df_gate, 0ULL, 2048u, 6144u, 8u);
        encode_gemm_batch(e, enc, L[13], e->b_df_c0, 0ULL, e->b_df_up,   0ULL, 2048u, 6144u, 8u);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_df_gate offset:0 atIndex:0];
        [enc setBuffer:e->b_df_up   offset:0 atIndex:1];
        [enc setBuffer:e->b_df_hmlp offset:0 atIndex:2];
        [enc setBytes:&n_sw length:sizeof(n_sw) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_sw, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        encode_gemm_batch(e, enc, L[14], e->b_df_hmlp, 0ULL, e->b_df_oout, 0ULL, 6144u, 2048u, 8u);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_df_dyn_conv];
        [enc setBuffer:e->b_df_oout   offset:0 atIndex:0];
        [enc setBuffer:e->dflash_slab offset:L[10].offset atIndex:1];
        [enc setBuffer:e->b_df_dyn    offset:0 atIndex:2];
        [enc setBuffer:e->b_df_h      offset:0 atIndex:3];
        [enc setBuffer:e->b_df_h      offset:0 atIndex:4];
        [enc setBytes:cp1 length:sizeof(cp1) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(8u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);
    }

    // 3. Final RMSNorm on proposal rows 1..7 (7 rows)
    [enc setComputePipelineState:e->p_df_rmsnorm];
    [enc setBuffer:e->b_df_h      offset:2048ULL * sizeof(float) atIndex:0];
    [enc setBuffer:e->dflash_slab offset:R[2].offset atIndex:1];
    [enc setBuffer:e->b_df_hfin   offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(7u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_barrier(enc);

    // 4. Narrow 96,064-vocab Q4_0 SoA LM Head + selector hidden_projection (concurrent!)
    uint32_t lm_dims[4] = { 2048u, MALM_DF2_NARROW_VOCAB, 7u, MALM_DF2_NARROW_BASE };
    [enc setComputePipelineState:e->p_df_lm_narrow_fast];
    [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
    [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
    [enc setBuffer:e->b_df_hfin     offset:0 atIndex:2];
    [enc setBuffer:e->b_df_logits   offset:0 atIndex:3];
    [enc setBytes:lm_dims length:sizeof(lm_dims) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((MALM_DF2_NARROW_VOCAB + 31u) / 32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (!do_sample) {
        encode_gemm_batch(e, enc, R[3], e->b_df_hfin, 0ULL, e->b_df_selh, 0ULL, 2048u, 256u, 7u);
    }
    enc_barrier(enc);

    // 5. Greedy: Exact Top-16 + 7-step Bilinear Candidate Selector Tree Extractor
    if (!do_sample) {
        uint32_t vnar = MALM_DF2_NARROW_VOCAB;
        [enc setComputePipelineState:e->p_df_topk1];
        [enc setBuffer:e->b_df_logits   offset:0 atIndex:0];
        [enc setBuffer:e->b_df_part_val offset:0 atIndex:1];
        [enc setBuffer:e->b_df_part_idx offset:0 atIndex:2];
        [enc setBytes:&vnar length:sizeof(vnar) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64u, 7u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_df_sel_tree];
        [enc setBuffer:e->b_df_part_val  offset:0 atIndex:0];
        [enc setBuffer:e->b_df_part_idx  offset:0 atIndex:1];
        [enc setBuffer:e->b_df_selh      offset:0 atIndex:2];
        [enc setBuffer:e->dflash_slab    offset:R[4].offset atIndex:3];
        [enc setBuffer:e->dflash_slab    offset:R[5].offset atIndex:4];
        [enc setBuffer:e->b_df_tree_cand offset:0 atIndex:5];
        [enc setBytes:&anchor_tok length:sizeof(anchor_tok) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    uint32_t post_err = flush_pending_post_cb(e);
    if (post_err) {
        e->df_ring_len = 0u;
        e->df_pend_count = 0u;
        e->df_pend_pos0 = 0u;
        return 0;
    }
    if (cb.error) {
        fprintf(stderr, "malm_dflash2: draft CB error: %s\n", cb.error.localizedDescription.UTF8String);
        e->df_ring_len = 0u;
        e->df_pend_count = 0u;
        e->df_pend_pos0 = 0u;
        e->last_cb_error = 1u;
        if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
        return 0;
    }
    if (pend_cnt > 0u) {
        e->df_ring_len = pend_pos0 + pend_cnt;
        e->df_pend_count = 0u;
    }

    e->spec_tree.N = 0u;
    e->spec_tree.is_branched = 0u;

    // Calibrated to empirical M2 Max Sprint U 40L verify & 5L DFlash2 draft timings:
    // verify(B=1..8) = 14.2..22.3 ms (matching mtp_tree.h), t_draft = 2.6 ms.
    static const float kVerifyMs[8] = { 14.2f, 15.4f, 16.9f, 18.3f, 19.4f, 20.4f, 21.4f, 22.3f };
    const float t_draft = 2.6f;
    const float s_alpha = (e->df_alpha_ema >= 0.45f && e->df_alpha_ema <= 0.96f) ? e->df_alpha_ema : 0.88f;

    if (!do_sample) {
        // Cost-Optimal Best-First Speculative Tree Builder (N <= 8, max 3 branch points -> fits 24 KiB TG SRAM!)
        const uint32_t *tc = (const uint32_t *)e->b_df_tree_cand.contents;
        uint32_t max_nodes = (K + 1u < 8u) ? (K + 1u) : 8u;

        typedef struct {
            uint32_t tok;
            int32_t  parent;
            uint32_t depth;
            uint32_t is_spine;
            uint32_t u_slot;
            uint32_t next_r;
            uint32_t n_children;
            float    reach_prob;
            float    cond_prob;
        } RawTreeNode;

        RawTreeNode raw[8];
        memset(raw, 0, sizeof(raw));
        raw[0].tok = anchor_tok;
        raw[0].parent = -1;
        raw[0].depth = 0u;
        raw[0].is_spine = 1u;
        raw[0].u_slot = 0u;
        raw[0].reach_prob = 1.0f;
        raw[0].cond_prob = 1.0f;

        uint32_t n_raw = 1u;
        uint32_t n_branch_pts = 0u;
        float exp_toks = 1.0f;
        float best_tps = 0.0f;
        float best_exp_toks = 1.0f;
        uint32_t best_n = 2u;

        while (n_raw < max_nodes) {
            int best_par = -1;
            uint32_t best_tok = 0xFFFFFFFFu;
            uint32_t best_r = 0u;
            float best_gain = -1.0f;
            float best_pcond = 0.0f;

            for (uint32_t v = 0u; v < n_raw; ++v) {
                if (raw[v].depth >= 7u) continue;
                if (!raw[v].is_spine && raw[v].u_slot >= 4u) continue;
                if (raw[v].tok == 248046u || raw[v].tok == 248044u) continue;
                if (raw[v].n_children == 1u && n_branch_pts >= 3u) continue;

                uint32_t p_idx = raw[v].depth;
                uint32_t u_idx = raw[v].is_spine ? 0u : raw[v].u_slot;
                // Only branch to a strong #2 runner-up (r_limit = 2) on spine nodes when tree verify is eligible;
                // off-spine nodes (or linear-only multimodal decode) take their exact top-1 continuation (r == 0).
                uint32_t r_limit = (allow_tree && raw[v].is_spine) ? 2u : 1u;
                while (raw[v].next_r < r_limit) {
                    uint32_t r = raw[v].next_r;
                    uint32_t off = ((p_idx * 4u + u_idx) * 4u + r) * 2u;
                    uint32_t ctok = tc[off + 0u];
                    float cp = 0.0f;
                    memcpy(&cp, &tc[off + 1u], sizeof(float));
                    if (ctok == 0xFFFFFFFFu) { raw[v].next_r++; continue; }
                    // Top-16 softmax inflates runner-up mass on high-entropy prose: require >=0.28 raw prob
                    // and a conservative discount for side branches (r >= 1) so diffuse steps stay lean!
                    if (r >= 1u && cp < 0.28f) { raw[v].next_r++; continue; }
                    int dup = 0;
                    for (uint32_t j = 1u; j < n_raw; ++j) {
                        if (raw[j].parent == (int32_t)v && raw[j].tok == ctok) { dup = 1; break; }
                    }
                    if (dup) { raw[v].next_r++; continue; }
                    float eff_alpha = (r == 0u && raw[v].is_spine) ? s_alpha : (s_alpha * 0.55f);
                    float q = cp * eff_alpha;
                    if (q > 0.96f) q = 0.96f;
                    if (q < 0.0f)  q = 0.0f;
                    float gain = raw[v].reach_prob * q;
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_par = (int)v;
                        best_tok = ctok;
                        best_r = r;
                        best_pcond = q;
                    }
                    break;
                }
            }
            if (best_par < 0 || best_gain <= 0.0f) break;

            uint32_t v = (uint32_t)best_par;
            raw[v].next_r = best_r + 1u;
            if (raw[v].n_children == 1u) n_branch_pts++;
            raw[v].n_children++;

            RawTreeNode *cn = &raw[n_raw];
            cn->tok = best_tok;
            cn->parent = (int32_t)v;
            cn->depth = raw[v].depth + 1u;
            cn->is_spine = (raw[v].is_spine && best_r == 0u) ? 1u : 0u;
            cn->u_slot = (raw[v].is_spine && best_r >= 1u && best_r < 4u) ? best_r : 0xFFu;
            cn->next_r = 0u;
            cn->n_children = 0u;
            cn->reach_prob = best_gain;
            cn->cond_prob = best_pcond;
            n_raw++;

            exp_toks += best_gain;
            float tps = exp_toks / (t_draft + kVerifyMs[n_raw - 1u]);
            if (tps > best_tps) {
                best_tps = tps;
                best_exp_toks = exp_toks;
                best_n = n_raw;
            }
        }
        if (best_n > n_raw) best_n = n_raw;
        if (best_n < 2u) best_n = n_raw;
        e->df_last_pred_accept = (best_exp_toks > 1.0f) ? (best_exp_toks - 1.0f) : 0.0f;

        uint32_t dfs_raw[8];
        int32_t  raw_to_dfs[8];
        for (uint32_t i = 0u; i < 8u; ++i) raw_to_dfs[i] = -1;
        uint32_t stack[8];
        uint32_t sp = 0u;
        stack[sp++] = 0u;
        uint32_t n_dfs = 0u;
        while (sp > 0u) {
            uint32_t r_idx = stack[--sp];
            raw_to_dfs[r_idx] = (int32_t)n_dfs;
            dfs_raw[n_dfs++] = r_idx;
            uint32_t kids[8];
            uint32_t nk = 0u;
            for (uint32_t j = 1u; j < best_n; ++j) {
                if (raw[j].parent == (int32_t)r_idx) kids[nk++] = j;
            }
            for (uint32_t a = 0u; a < nk; ++a) {
                for (uint32_t b = a + 1u; b < nk; ++b) {
                    if (raw[kids[b]].cond_prob > raw[kids[a]].cond_prob) {
                        uint32_t tmp = kids[a]; kids[a] = kids[b]; kids[b] = tmp;
                    }
                }
            }
            for (int k = (int)nk - 1; k >= 0; --k) {
                stack[sp++] = kids[k];
            }
        }

        MalmSpecTree *tr = &e->spec_tree;
        memset(tr, 0, sizeof(*tr));
        tr->N = n_dfs;
        tr->is_branched = 0u;
        uint32_t child_cnt[8] = {0};
        for (uint32_t i = 0u; i < n_dfs; ++i) {
            uint32_t ri = dfs_raw[i];
            tr->tokens[i] = raw[ri].tok;
            tr->parent[i] = (raw[ri].parent < 0) ? -1 : raw_to_dfs[raw[ri].parent];
            tr->depth[i]  = raw[ri].depth;
            tr->anc_mask[i] = (tr->parent[i] < 0) ? (1u << i) : (tr->anc_mask[tr->parent[i]] | (1u << i));
            tr->gdn_restore[i] = 0xFFu;
            tr->gdn_save[i]    = 0xFFu;
            if (i > 0u) {
                if (tr->parent[i] != (int32_t)(i - 1u)) tr->is_branched = 1u;
                child_cnt[tr->parent[i]]++;
            }
        }

        if (tr->is_branched) {
            uint32_t slot_free[3] = { 1u, 1u, 1u };
            uint32_t par_slot[8];
            uint32_t par_rem[8];
            for (uint32_t i = 0u; i < 8u; ++i) { par_slot[i] = 0xFFu; par_rem[i] = child_cnt[i]; }
            for (uint32_t i = 0u; i < n_dfs; ++i) {
                if (i > 0u) {
                    uint32_t p = (uint32_t)tr->parent[i];
                    if (p != i - 1u && par_slot[p] < 3u) {
                        tr->gdn_restore[i] = par_slot[p];
                    }
                    if (par_rem[p] > 0u) {
                        par_rem[p]--;
                        if (par_rem[p] == 0u && par_slot[p] < 3u) {
                            slot_free[par_slot[p]] = 1u;
                        }
                    }
                }
                if (child_cnt[i] >= 2u) {
                    uint32_t chosen = 0xFFu;
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        if (slot_free[s]) { chosen = s; slot_free[s] = 0u; break; }
                    }
                    if (chosen < 3u) {
                        tr->gdn_save[i] = chosen;
                        par_slot[i] = chosen;
                    } else {
                        tr->is_branched = 0u;
                        break;
                    }
                }
            }
        }

        if (tr->N < 2u) {
            return 0;
        }
        K = tr->N - 1u;
        for (uint32_t i = 0u; i < K; ++i) out_draft_toks[i] = tr->tokens[i + 1u];
    } else {
        // Exact lossless speculative sampling from narrow 96K draft logits with cost-optimal adaptive K!
        const float *all_l = (const float *)e->b_df_logits.contents;
        float reach = 1.0f;
        float exp_toks = 1.0f;
        float best_tps = 0.0f;
        float best_exp_toks = 1.0f;
        uint32_t best_k = 1u;
        for (uint32_t i = 0u; i < K; ++i) {
            draft_q_keep[i] = build_narrow_truncated_dist(
                e, all_l + (size_t)i * (size_t)MALM_DF2_NARROW_VOCAB,
                draft_q_ids[i], draft_q_probs[i]
            );
            float qp = 0.0f;
            out_draft_toks[i] = draw_from_dist(e, draft_q_ids[i], draft_q_probs[i], draft_q_keep[i], &qp);
            draft_q_chosen_p[i] = qp;

            float p_top1 = (draft_q_keep[i] > 0u) ? draft_q_probs[i][0] : qp;
            float step_p = (0.35f + 0.65f * p_top1) * s_alpha;
            if (step_p > 0.96f) step_p = 0.96f;
            if (step_p < 0.05f) step_p = 0.05f;
            reach *= step_p;
            exp_toks += reach;
            uint32_t n_nodes = i + 2u;
            float tps = exp_toks / (t_draft + kVerifyMs[n_nodes - 1u]);
            if (i == 0u || tps > best_tps) {
                best_tps = tps;
                best_exp_toks = exp_toks;
                best_k = i + 1u;
            }
            if (out_draft_toks[i] == 248046u || out_draft_toks[i] == 248044u || reach < 0.05f) {
                break;
            }
        }
        K = best_k;
        e->df_last_pred_accept = (best_exp_toks > 1.0f) ? (best_exp_toks - 1.0f) : 0.0f;
    }
    *out_k = K;
    return 1;
}
