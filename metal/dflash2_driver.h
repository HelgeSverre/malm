// ============================================================================
// Sprint Q3: Native Metal 3.1 DFlash2 Parallel Block Diffusion Drafter Driver
// Included by metal/qwen4_engine.m after MalmQwen4Engine & encode_gemm_batch.
// ============================================================================

#define MALM_DF2_LAYERS         5u
#define MALM_DF2_RING_SIZE      2048u
#define MALM_DF2_MASK_TOK       248077u
#define MALM_DF2_NARROW_BASE    95744u
#define MALM_DF2_NARROW_SPEC    248000u
#define MALM_DF2_NARROW_VOCAB   96064u

static inline size_t dflash2_ring_bytes(void) {
    // 5 layers * 2048 slots * 2 KV heads * 128 head_dim * sizeof(half) = 5 MiB per K or V
    return (size_t)MALM_DF2_LAYERS * (size_t)MALM_DF2_RING_SIZE * 2ULL * 128ULL * sizeof(uint16_t);
}

static void dflash2_reset_live(MalmQwen4Engine *e) {
    if (!e || !e->has_dflash2) return;
    e->df_ring_len   = 0u;
    e->df_pend_count = 0u;
    e->df_pend_pos0  = 0u;
}

static inline void dflash2_maybe_capture_layer_tap(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    uint32_t il,
    uint32_t B
) {
    if (!e->has_dflash2) return;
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
    if (!e || !e->has_dflash2 || n_rows == 0u) return;
    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    dflash2_encode_ctx_kv_commit_in_cb(e, enc, tap_row0, n_rows, pos0);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (!cb.error) {
        e->df_ring_len = pos0 + n_rows;
        e->df_pend_count = 0u;
    } else {
        fprintf(stderr, "malm_dflash2: ctx KV commit CB error: %s\n", cb.error.localizedDescription.UTF8String);
    }
}

static void dflash2_flush_pending(MalmQwen4Engine *e) {
    if (!e || !e->has_dflash2 || e->df_pend_count == 0u) return;
    dflash2_commit_ctx_sync(e, 0u, e->df_pend_count, e->df_pend_pos0);
}

// Prefix cache snapshot helpers (10 MiB max per slot)
static void dflash2_prefix_slot_save(MalmQwen4Engine *e, MalmPrefixSlot *dst) {
    if (!e || !e->has_dflash2) {
        dst->df_valid = 0u;
        return;
    }
    dflash2_flush_pending(e);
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
    if (!e || !e->has_dflash2) return;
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

static int dflash2_init_core_and_psos(MalmQwen4Engine *e) {
    // Requires certified full-248K Q4_0 LM head sketch so we reuse it with 0 extra LM head RAM!
    if (!e->use_certified_lm || !e->b_draft_lm_qs || !e->b_draft_lm_sc) {
        fprintf(stderr, "malm_dflash2: requires certified 248K Q4_0 LM head sketch (unset MALM_NO_CERTIFIED_LM)\n");
        return 0;
    }
    NSError *err = nil;
    NSString *libPath = @"target/malm.metallib";
    if (![[NSFileManager defaultManager] fileExistsAtPath:libPath]) {
        NSString *resPath = [[NSBundle mainBundle] pathForResource:@"malm" ofType:@"metallib"];
        if (resPath) libPath = resPath;
    }
    id<MTLLibrary> lib = [e->device newLibraryWithURL:[NSURL fileURLWithPath:libPath] error:&err];
    if (!lib) {
        fprintf(stderr, "malm_dflash2: failed to load metallib: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
        return 0;
    }

    e->p_df_tap_copy  = make_pso(e->device, lib, @"df2_tap_copy_f32");
    e->p_df_rmsnorm   = make_pso(e->device, lib, @"df2_rmsnorm_batch");
    e->p_df_kv_ring   = make_pso(e->device, lib, @"df2_kv_norm_rope_ring_store");
    e->p_df_embed_q5k = make_pso(e->device, lib, @"df2_block_embed_q5k");
    e->p_df_dyn_conv  = make_pso(e->device, lib, @"df2_dyn_conv_b8");
    e->p_df_qk_rope   = make_pso(e->device, lib, @"df2_qk_norm_rope_b8");
    e->p_df_gqa_attn  = make_pso(e->device, lib, @"df2_gqa_attn_b8");
    e->p_df_lm_narrow = make_pso(e->device, lib, @"df2_lm_head_narrow_q4_0_sg8");
    e->p_df_topk1     = make_pso(e->device, lib, @"df2_topk16_stage1");
    e->p_df_sel_walk  = make_pso(e->device, lib, @"df2_selector_chain_walk");

    if (!e->p_df_tap_copy || !e->p_df_rmsnorm || !e->p_df_kv_ring || !e->p_df_embed_q5k ||
        !e->p_df_dyn_conv || !e->p_df_qk_rope || !e->p_df_gqa_attn || !e->p_df_lm_narrow ||
        !e->p_df_topk1 || !e->p_df_sel_walk) {
        fprintf(stderr, "malm_dflash2: one or more DFlash2 PSOs missing\n");
        return 0;
    }

    size_t MB = (size_t)MALM_MAX_BATCH;
    size_t rb = dflash2_ring_bytes();
    e->b_df_tap      = alloc_shared(e->device, MB * 10240ULL * sizeof(float)); // 20 MiB
    e->b_df_hc0      = alloc_shared(e->device, MB * 2048ULL * sizeof(float));  // 4 MiB
    e->b_df_hc       = alloc_shared(e->device, MB * 2048ULL * sizeof(float));  // 4 MiB
    e->b_df_kraw     = alloc_shared(e->device, MB * 256ULL * sizeof(float));   // 0.5 MiB
    e->b_df_vraw     = alloc_shared(e->device, MB * 256ULL * sizeof(float));   // 0.5 MiB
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
    e->b_df_out_toks = alloc_shared(e->device, 16ULL * sizeof(uint32_t)); // [0..6]=toks, [7..13]=probs

    if (!e->b_df_tap || !e->b_df_hc0 || !e->b_df_hc || !e->b_df_kraw || !e->b_df_vraw ||
        !e->b_df_K_ring || !e->b_df_V_ring || !e->b_df_h || !e->b_df_xn || !e->b_df_dyn ||
        !e->b_df_c0 || !e->b_df_Q || !e->b_df_Qrot || !e->b_df_Kblk || !e->b_df_ao ||
        !e->b_df_oout || !e->b_df_gate || !e->b_df_up || !e->b_df_hmlp || !e->b_df_hfin ||
        !e->b_df_selh || !e->b_df_logits || !e->b_df_part_val || !e->b_df_part_idx || !e->b_df_out_toks) {
        fprintf(stderr, "malm_dflash2: scratch buffer allocation failed\n");
        return 0;
    }

    // Add DFlash2 slab + buffers into engine residency set (macOS 15+)
    if (@available(macOS 15.0, *)) {
        if (e->engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            id<MTLBuffer> df_bufs[] = {
                e->dflash_slab, e->b_df_tap, e->b_df_hc0, e->b_df_hc, e->b_df_kraw, e->b_df_vraw,
                e->b_df_K_ring, e->b_df_V_ring, e->b_df_h, e->b_df_xn, e->b_df_dyn, e->b_df_c0,
                e->b_df_Q, e->b_df_Qrot, e->b_df_Kblk, e->b_df_ao, e->b_df_oout,
                e->b_df_gate, e->b_df_up, e->b_df_hmlp, e->b_df_hfin, e->b_df_selh,
                e->b_df_logits, e->b_df_part_val, e->b_df_part_idx, e->b_df_out_toks
            };
            for (size_t i = 0; i < sizeof(df_bufs) / sizeof(df_bufs[0]); ++i) {
                if (df_bufs[i]) [rset addAllocation:df_bufs[i]];
            }
            [rset commit];
            [rset requestResidency];
        }
    }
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
    uint32_t *out_draft_toks,
    uint32_t draft_q_ids[MALM_MAX_SPEC_M][256],
    float    draft_q_probs[MALM_MAX_SPEC_M][256],
    uint32_t *draft_q_keep,
    float    *draft_q_chosen_p,
    uint32_t *out_k
) {
    if (!e || !e->has_dflash2 || max_draft == 0u || !out_draft_toks || !out_k) return 0;
    uint32_t K = (max_draft > 7u) ? 7u : max_draft;

    const MalmTensorRef *R = e->dflash_refs;
    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    // 0. Fold any deferred context rows from previous verify step directly into the KV ring!
    if (e->df_pend_count > 0u) {
        dflash2_encode_ctx_kv_commit_in_cb(e, enc, 0u, e->df_pend_count, e->df_pend_pos0);
        e->df_ring_len = e->df_pend_pos0 + e->df_pend_count;
        e->df_pend_count = 0u;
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
        uint64_t roff = (uint64_t)li * (uint64_t)MALM_DF2_RING_SIZE * 2ULL * 128ULL * sizeof(uint16_t);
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
    [enc setComputePipelineState:e->p_df_lm_narrow];
    [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
    [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
    [enc setBuffer:e->b_df_hfin     offset:0 atIndex:2];
    [enc setBuffer:e->b_df_logits   offset:0 atIndex:3];
    [enc setBytes:lm_dims length:sizeof(lm_dims) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((MALM_DF2_NARROW_VOCAB + 31u) / 32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (!do_sample) {
        encode_gemm_batch(e, enc, R[3], e->b_df_hfin, 0ULL, e->b_df_selh, 0ULL, 2048u, 256u, 7u);
    }
    enc_barrier(enc);

    // 5. Greedy: Exact Top-16 + 7-step Bilinear Candidate Selector Lattice Walk on GPU!
    if (!do_sample) {
        uint32_t vnar = MALM_DF2_NARROW_VOCAB;
        [enc setComputePipelineState:e->p_df_topk1];
        [enc setBuffer:e->b_df_logits   offset:0 atIndex:0];
        [enc setBuffer:e->b_df_part_val offset:0 atIndex:1];
        [enc setBuffer:e->b_df_part_idx offset:0 atIndex:2];
        [enc setBytes:&vnar length:sizeof(vnar) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64u, 7u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_df_sel_walk];
        [enc setBuffer:e->b_df_part_val offset:0 atIndex:0];
        [enc setBuffer:e->b_df_part_idx offset:0 atIndex:1];
        [enc setBuffer:e->b_df_selh     offset:0 atIndex:2];
        [enc setBuffer:e->dflash_slab   offset:R[4].offset atIndex:3];
        [enc setBuffer:e->dflash_slab   offset:R[5].offset atIndex:4];
        [enc setBuffer:e->b_df_out_toks offset:0 atIndex:5];
        [enc setBytes:&anchor_tok length:sizeof(anchor_tok) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        fprintf(stderr, "malm_dflash2: draft CB error: %s\n", cb.error.localizedDescription.UTF8String);
        return 0;
    }

    if (!do_sample) {
        const uint32_t *ot = (const uint32_t *)e->b_df_out_toks.contents;
        for (uint32_t i = 0u; i < K; ++i) out_draft_toks[i] = ot[i];

        // Cost-optimal adaptive verify length K_opt in [1..K] maximizing E[toks(k)] / (T_draft + T_verify(k+1))!
        // Calibrated M2 Max verify latency curve (ms) for B = 2..8:
        static const float kVerifyMs[8] = { 0.0f, 18.0f, 22.0f, 25.5f, 28.5f, 31.0f, 33.2f, 35.5f };
        static float s_alpha = -1.0f;
        if (s_alpha < 0.0f) {
            const char *ea = getenv("MALM_DF2_ALPHA");
            s_alpha = ea ? (float)atof(ea) : 0.90f;
        }
        if (s_alpha > 0.0f && K > 1u) {
            float t_draft = 4.2f;
            float surv = 1.0f;
            float exp_toks = 1.0f;
            uint32_t best_k = 1u;
            float best_tps = 0.0f;
            for (uint32_t k = 1u; k <= K; ++k) {
                float p1 = 0.0f;
                memcpy(&p1, &ot[7u + k - 1u], sizeof(float));
                float q = p1 * s_alpha;
                if (q > 0.96f) q = 0.96f;
                if (q < 0.0f)  q = 0.0f;
                surv *= q;
                exp_toks += surv;
                float tps = exp_toks / (t_draft + kVerifyMs[k]);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_k = k;
                }
            }
            K = best_k;
        }
    } else {
        // Exact lossless speculative sampling from narrow 96K draft logits!
        const float *all_l = (const float *)e->b_df_logits.contents;
        for (uint32_t i = 0u; i < K; ++i) {
            draft_q_keep[i] = build_narrow_truncated_dist(
                e, all_l + (size_t)i * (size_t)MALM_DF2_NARROW_VOCAB,
                draft_q_ids[i], draft_q_probs[i]
            );
            float qp = 0.0f;
            out_draft_toks[i] = draw_from_dist(e, draft_q_ids[i], draft_q_probs[i], draft_q_keep[i], &qp);
            draft_q_chosen_p[i] = qp;
        }
    }
    *out_k = K;
    return 1;
}
