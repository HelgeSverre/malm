#ifndef MALM_DSPINE2_DRIVER_H
#define MALM_DSPINE2_DRIVER_H

// ============================================================================
// Sprint O: Native Metal 3.1 Qwen4-35B-A3B-DSpine2-b8 Drafter Driver
// Included by metal/qwen4_engine.m after MalmQwen4Engine + core encoders.
// Aligned 1:1 to verified kernels in metal/dspine2_kernels.metal.
// ============================================================================

#define MALM_DSPINE_B            7u
#define MALM_DSPINE_H            2048u
#define MALM_DSPINE_CORE_K       8192u
#define MALM_DSPINE_K_SEL        2048u
#define MALM_DSPINE_W_LOC        512u
#define MALM_DSPINE_TOP_BLOCKS   384u  // (K_SEL - W_LOC) / 4 = 1536 / 4
#define MALM_DSPINE_CAND_K       1024u
#define MALM_DSPINE_CAND_TILES   243u  // ceil(248320 / 1024)

// Exact DSpine2 trunk tap byte sizes (used by alloc + MalmPrefixSlot save/restore)
static inline size_t dspine2_prefix_tap_bytes(void) {
    return (size_t)MALM_DSPINE_H * sizeof(float)             // h_prev:    8 KiB
         + (size_t)5u * MALM_DSPINE_H * sizeof(float)        // aux_prev: 40 KiB
         + (size_t)2u * 3u * MALM_DSPINE_H * sizeof(float)   // bnd_x:    48 KiB
         + (size_t)5u * MALM_DSPINE_K_SEL * sizeof(uint32_t) // sel_pos:  40 KiB
         + (size_t)5u * sizeof(uint32_t);                    // sel_len:  20 B
}

// Allocate the lightweight trunk tap + verify staging buffers (safe to call even
// when DSpine2 GPU kernels are not yet compiled into `lib`, e.g. for white-box tests).
static int dspine2_alloc_tap_buffers(MalmQwen4Engine *e) {
    if (!e || !e->device) return 0;
    uint32_t max_blocks = (e->max_ctx + 3u) >> 2;
    if (max_blocks == 0u) max_blocks = 1u;

    if (!e->b_dsp_h_prev)           e->b_dsp_h_prev           = alloc_shared(e->device, (size_t)MALM_DSPINE_H * sizeof(float));
    if (!e->b_dsp_h_stage)          e->b_dsp_h_stage          = alloc_shared(e->device, (size_t)MALM_MAX_SPEC_M * MALM_DSPINE_H * sizeof(float));
    if (!e->b_dsp_aux_prev)         e->b_dsp_aux_prev         = alloc_shared(e->device, (size_t)5u * MALM_DSPINE_H * sizeof(float));
    if (!e->b_dsp_aux_stage)        e->b_dsp_aux_stage        = alloc_shared(e->device, (size_t)5u * MALM_MAX_SPEC_M * MALM_DSPINE_H * sizeof(float));
    if (!e->b_dsp_bnd_x)            e->b_dsp_bnd_x            = alloc_shared(e->device, (size_t)2u * 3u * MALM_DSPINE_H * sizeof(float));
    if (!e->b_dsp_bnd_stage)        e->b_dsp_bnd_stage        = alloc_shared(e->device, (size_t)2u * MALM_MAX_SPEC_M * MALM_DSPINE_H * sizeof(float));
    if (!e->b_dsp_sel_pos)          e->b_dsp_sel_pos          = alloc_shared(e->device, (size_t)5u * MALM_DSPINE_K_SEL * sizeof(uint32_t));
    if (!e->b_dsp_sel_len)          e->b_dsp_sel_len          = alloc_shared(e->device, (size_t)5u * sizeof(uint32_t));
    if (!e->b_dsp_idx_scores_stage) e->b_dsp_idx_scores_stage = alloc_shared(e->device, (size_t)5u * MALM_MAX_SPEC_M * max_blocks * sizeof(float));

    return (e->b_dsp_h_prev && e->b_dsp_h_stage && e->b_dsp_aux_prev && e->b_dsp_aux_stage &&
            e->b_dsp_bnd_x && e->b_dsp_bnd_stage && e->b_dsp_sel_pos && e->b_dsp_sel_len &&
            e->b_dsp_idx_scores_stage) ? 1 : 0;
}

static void dspine2_reset_live_taps(MalmQwen4Engine *e) {
    if (!e) return;
    e->dsp_taps_ready = 0u;
    e->dsp_bnd_valid  = 0u;
    if (e->b_dsp_h_prev)   memset(e->b_dsp_h_prev.contents,   0, e->b_dsp_h_prev.length);
    if (e->b_dsp_aux_prev) memset(e->b_dsp_aux_prev.contents, 0, e->b_dsp_aux_prev.length);
    if (e->b_dsp_bnd_x)    memset(e->b_dsp_bnd_x.contents,    0, e->b_dsp_bnd_x.length);
    if (e->b_dsp_sel_len)  memset(e->b_dsp_sel_len.contents,  0, e->b_dsp_sel_len.length);
}

// Shift 3-row rolling boundary window [a-3, a-2, a-1] in-place after committing `n_new` staged rows.
static inline void dspine2_shift_bnd_window(float *dst3, const float *src, uint32_t n_new) {
    const size_t row_bytes = (size_t)MALM_DSPINE_H * sizeof(float);
    if (n_new == 0u) return;
    if (n_new >= 3u) {
        memcpy(dst3, src + (size_t)(n_new - 3u) * MALM_DSPINE_H, 3ULL * row_bytes);
    } else if (n_new == 2u) {
        memcpy(dst3, dst3 + 2ULL * MALM_DSPINE_H, row_bytes);
        memcpy(dst3 + 1ULL * MALM_DSPINE_H, src, 2ULL * row_bytes);
    } else {
        memmove(dst3, dst3 + 1ULL * MALM_DSPINE_H, 2ULL * row_bytes);
        memcpy(dst3 + 2ULL * MALM_DSPINE_H, src, row_bytes);
    }
}

// Exact DSpine2 w_loc = 512 QSA prefix selector on CPU (matches Blueprint §3.1 & target.py:_select_positions).
static void dspine2_select_wloc_cpu(
    const float *scores,   // [max_blocks] (only needed when committed_len >= 2052)
    uint32_t committed_len,// `a` (positions 0 .. a-1)
    uint32_t *dst_pos,     // [2048]
    uint32_t *dst_len
) {
    if (committed_len <= MALM_DSPINE_K_SEL) {
        for (uint32_t p = 0u; p < committed_len; ++p) dst_pos[p] = p;
        *dst_len = committed_len;
        return;
    }

    uint32_t tail_start  = committed_len - MALM_DSPINE_W_LOC;
    uint32_t tail_blocks = tail_start >> 2;
    uint32_t out_n = 0u;

    if (tail_blocks <= MALM_DSPINE_TOP_BLOCKS || !scores) {
        for (uint32_t b = 0u; b < tail_blocks && out_n + 4u <= (MALM_DSPINE_K_SEL - MALM_DSPINE_W_LOC); ++b) {
            uint32_t p0 = b * 4u;
            dst_pos[out_n++] = p0 + 0u;
            dst_pos[out_n++] = p0 + 1u;
            dst_pos[out_n++] = p0 + 2u;
            dst_pos[out_n++] = p0 + 3u;
        }
    } else {
        ScoreIdx heap[MALM_DSPINE_TOP_BLOCKS];
        for (uint32_t k = 0u; k < MALM_DSPINE_TOP_BLOCKS; ++k) {
            heap[k].score = scores[k];
            heap[k].blk   = k;
        }
        for (int32_t start = (int32_t)(MALM_DSPINE_TOP_BLOCKS / 2u) - 1; start >= 0; --start) {
            uint32_t idx = (uint32_t)start;
            ScoreIdx v = heap[idx];
            for (;;) {
                uint32_t lc = (idx << 1) + 1u;
                if (lc >= MALM_DSPINE_TOP_BLOCKS) break;
                uint32_t rc = lc + 1u;
                uint32_t sm = (rc < MALM_DSPINE_TOP_BLOCKS && score_idx_worse(heap[rc], heap[lc])) ? rc : lc;
                if (!score_idx_worse(heap[sm], v)) break;
                heap[idx] = heap[sm];
                idx = sm;
            }
            heap[idx] = v;
        }
        for (uint32_t b = MALM_DSPINE_TOP_BLOCKS; b < tail_blocks; ++b) {
            ScoreIdx v = { scores[b], b };
            if (!score_idx_worse(heap[0], v)) continue;
            uint32_t idx = 0u;
            for (;;) {
                uint32_t lc = (idx << 1) + 1u;
                if (lc >= MALM_DSPINE_TOP_BLOCKS) break;
                uint32_t rc = lc + 1u;
                uint32_t sm = (rc < MALM_DSPINE_TOP_BLOCKS && score_idx_worse(heap[rc], heap[lc])) ? rc : lc;
                if (!score_idx_worse(heap[sm], v)) break;
                heap[idx] = heap[sm];
                idx = sm;
            }
            heap[idx] = v;
        }
        uint32_t chosen[MALM_DSPINE_TOP_BLOCKS];
        for (uint32_t k = 0u; k < MALM_DSPINE_TOP_BLOCKS; ++k) chosen[k] = heap[k].blk;
        qsort(chosen, MALM_DSPINE_TOP_BLOCKS, sizeof(uint32_t), cmp_u32_asc);
        for (uint32_t k = 0u; k < MALM_DSPINE_TOP_BLOCKS; ++k) {
            uint32_t p0 = chosen[k] * 4u;
            dst_pos[out_n++] = p0 + 0u;
            dst_pos[out_n++] = p0 + 1u;
            dst_pos[out_n++] = p0 + 2u;
            dst_pos[out_n++] = p0 + 3u;
        }
    }

    for (uint32_t p = tail_start; p < committed_len; ++p) {
        dst_pos[out_n++] = p;
    }
    *dst_len = out_n;
}

// Zero-encoder-switch GPU copy inside concurrent compute encoder (falls back to blit only if PSO absent in unit tests).
static inline void dspine2_blit_copy_in_cb(
    MalmQwen4Engine *e,
    id<MTLCommandBuffer> cb,
    id<MTLComputeCommandEncoder> *enc_io,
    id<MTLBuffer> src, uint64_t src_off,
    id<MTLBuffer> dst, uint64_t dst_off,
    uint64_t bytes
) {
    if (e && e->p_dsp_copy_f32 && (bytes & 15ULL) == 0ULL && bytes > 0ULL) {
        id<MTLComputeCommandEncoder> enc = *enc_io;
        uint32_t n4 = (uint32_t)(bytes >> 4);
        [enc setComputePipelineState:e->p_dsp_copy_f32];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [*enc_io endEncoding];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:bytes];
    [blit endEncoding];
    *enc_io = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

// Capture aux tap (layers 20,24,28,32,36) or bnd tap (layers 34,38) right after attn HC mix!
static inline void dspine2_maybe_capture_layer_tap(
    MalmQwen4Engine *e,
    id<MTLCommandBuffer> cb,
    id<MTLComputeCommandEncoder> *enc_io,
    uint32_t il,
    uint32_t B,
    uint32_t save_spec_replay
) {
    if (!e->dsp_taps_enabled) return;

    if (il >= 20u && il <= 36u && ((il - 20u) & 3u) == 0u) {
        uint32_t aux_slot = (il - 20u) >> 2;
        if (save_spec_replay) {
            uint64_t dst_off = (uint64_t)aux_slot * MALM_MAX_SPEC_M * MALM_DSPINE_H * sizeof(float);
            dspine2_blit_copy_in_cb(e, cb, enc_io, e->b_cur, 0ULL, e->b_dsp_aux_stage, dst_off,
                                    (uint64_t)B * MALM_DSPINE_H * sizeof(float));
        } else {
            uint64_t src_off = (uint64_t)(B - 1u) * MALM_DSPINE_H * sizeof(float);
            uint64_t dst_off = (uint64_t)aux_slot * MALM_DSPINE_H * sizeof(float);
            dspine2_blit_copy_in_cb(e, cb, enc_io, e->b_cur, src_off, e->b_dsp_aux_prev, dst_off,
                                    (uint64_t)MALM_DSPINE_H * sizeof(float));
        }
    } else if (il == 34u || il == 38u) {
        uint32_t bnd_slot = (il == 38u) ? 1u : 0u;
        uint64_t dst_off  = (uint64_t)bnd_slot * MALM_MAX_SPEC_M * MALM_DSPINE_H * sizeof(float);
        if (save_spec_replay) {
            dspine2_blit_copy_in_cb(e, cb, enc_io, e->b_cur, 0ULL, e->b_dsp_bnd_stage, dst_off,
                                    (uint64_t)B * MALM_DSPINE_H * sizeof(float));
        } else {
            uint32_t take    = (B < 3u) ? B : 3u;
            uint64_t src_off = (uint64_t)(B - take) * MALM_DSPINE_H * sizeof(float);
            dspine2_blit_copy_in_cb(e, cb, enc_io, e->b_cur, src_off, e->b_dsp_bnd_stage, dst_off,
                                    (uint64_t)take * MALM_DSPINE_H * sizeof(float));
        }
    }
}

// Capture QSA indexer scores for trunk layers 23,27,31,35,39 (qsa_idx 5..9) when sparse!
static void dspine2_maybe_capture_idx_scores(
    MalmQwen4Engine *e,
    id<MTLCommandBuffer> cb,
    id<MTLComputeCommandEncoder> *enc_io,
    uint32_t qsa_layer_slot,
    uint32_t B,
    uint32_t save_spec_replay
) {
    if (!e->dsp_taps_enabled || qsa_layer_slot < 5u || qsa_layer_slot > 9u) return;
    uint32_t dsp_qsa = qsa_layer_slot - 5u;
    uint32_t max_b   = e->max_ctx >> 2;
    if (max_b == 0u) return;

    if (save_spec_replay) {
        uint64_t dst_off = (uint64_t)dsp_qsa * MALM_MAX_SPEC_M * max_b * sizeof(float);
        dspine2_blit_copy_in_cb(e, cb, enc_io, e->b_idx_scores, 0ULL, e->b_dsp_idx_scores_stage, dst_off,
                                (uint64_t)B * max_b * sizeof(float));
    } else {
        uint64_t src_off = (uint64_t)(B - 1u) * max_b * sizeof(float);
        uint64_t dst_off = (uint64_t)dsp_qsa * MALM_MAX_SPEC_M * max_b * sizeof(float);
        dspine2_blit_copy_in_cb(e, cb, enc_io, e->b_idx_scores, src_off, e->b_dsp_idx_scores_stage, dst_off,
                                (uint64_t)max_b * sizeof(float));
    }
}

// Capture final output_hc collapsed hidden state `b_cur` right before LM head!
static inline void dspine2_maybe_capture_h_tap(
    MalmQwen4Engine *e,
    id<MTLCommandBuffer> cb,
    id<MTLComputeCommandEncoder> *enc_io,
    uint32_t B,
    uint32_t save_spec_replay
) {
    if (!e->dsp_taps_enabled) return;
    if (save_spec_replay) {
        dspine2_blit_copy_in_cb(e, cb, enc_io, e->b_cur, 0ULL, e->b_dsp_h_stage, 0ULL,
                                (uint64_t)B * MALM_DSPINE_H * sizeof(float));
    } else {
        uint64_t src_off = (uint64_t)(B - 1u) * MALM_DSPINE_H * sizeof(float);
        dspine2_blit_copy_in_cb(e, cb, enc_io, e->b_cur, src_off, e->b_dsp_h_prev, 0ULL,
                                (uint64_t)MALM_DSPINE_H * sizeof(float));
    }
}

// Commit staged taps after prefill chunk (`from_verify == 0`), B=1 step (`from_verify == 0`),
// or speculative verify commit (`from_verify == 1`, accepted row `acc_row = m`, `n_committed = m + 1`).
static void dspine2_commit_taps_after_cb(
    MalmQwen4Engine *e,
    uint32_t from_verify,
    uint32_t acc_row,       // 0..7 when from_verify==1; ignored when from_verify==0
    uint32_t n_committed,   // B for prefill/step; m+1 for verify
    uint32_t committed_len  // new total committed length `a = pos0 + n_committed`
) {
    if (!e || !e->dsp_taps_enabled || n_committed == 0u) return;

    const size_t row_bytes = (size_t)MALM_DSPINE_H * sizeof(float);
    if (from_verify) {
        memcpy(e->b_dsp_h_prev.contents,
               (const uint8_t *)e->b_dsp_h_stage.contents + (size_t)acc_row * row_bytes,
               row_bytes);
        for (uint32_t s = 0u; s < 5u; ++s) {
            size_t src_off = ((size_t)s * MALM_MAX_SPEC_M + acc_row) * row_bytes;
            memcpy((uint8_t *)e->b_dsp_aux_prev.contents + (size_t)s * row_bytes,
                   (const uint8_t *)e->b_dsp_aux_stage.contents + src_off,
                   row_bytes);
        }
    }

    uint32_t n_bnd_staged = from_verify ? n_committed : ((n_committed < 3u) ? n_committed : 3u);
    float *bnd_dst = (float *)e->b_dsp_bnd_x.contents;
    const float *bnd_src = (const float *)e->b_dsp_bnd_stage.contents;
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        dspine2_shift_bnd_window(
            bnd_dst + (size_t)slot * 3ULL * MALM_DSPINE_H,
            bnd_src + (size_t)slot * MALM_MAX_SPEC_M * MALM_DSPINE_H,
            n_bnd_staged
        );
    }
    e->dsp_bnd_valid = committed_len;

    uint32_t max_b = e->max_ctx >> 2;
    const float *sc_stage = (const float *)e->b_dsp_idx_scores_stage.contents;
    uint32_t *sel_pos = (uint32_t *)e->b_dsp_sel_pos.contents;
    uint32_t *sel_len = (uint32_t *)e->b_dsp_sel_len.contents;
    uint32_t sc_row = from_verify ? acc_row : 0u;
    for (uint32_t li = 0u; li < 5u; ++li) {
        const float *sc = (committed_len >= 2052u && sc_stage && max_b > 0u)
            ? (sc_stage + ((size_t)li * MALM_MAX_SPEC_M + sc_row) * max_b)
            : NULL;
        dspine2_select_wloc_cpu(sc, committed_len, sel_pos + (size_t)li * MALM_DSPINE_K_SEL, &sel_len[li]);
    }

    e->dsp_taps_ready = 1u;
}

// ============================================================================
// Prefix Cache Save / Restore Helpers for DSpine2 Taps (~136 KiB per slot)
// ============================================================================

static int dspine2_prefix_slot_alloc(MalmPrefixSlot *dst) {
    if (!dst->dsp_h_prev)   dst->dsp_h_prev   = malloc((size_t)MALM_DSPINE_H * sizeof(float));
    if (!dst->dsp_aux_prev) dst->dsp_aux_prev = malloc((size_t)5u * MALM_DSPINE_H * sizeof(float));
    if (!dst->dsp_bnd_x)    dst->dsp_bnd_x    = malloc((size_t)2u * 3u * MALM_DSPINE_H * sizeof(float));
    if (!dst->dsp_sel_pos)  dst->dsp_sel_pos  = malloc((size_t)5u * MALM_DSPINE_K_SEL * sizeof(uint32_t));
    if (!dst->dsp_sel_len)  dst->dsp_sel_len  = malloc((size_t)5u * sizeof(uint32_t));
    return (dst->dsp_h_prev && dst->dsp_aux_prev && dst->dsp_bnd_x &&
            dst->dsp_sel_pos && dst->dsp_sel_len) ? 1 : 0;
}

static void dspine2_prefix_slot_save(MalmQwen4Engine *e, MalmPrefixSlot *dst) {
    if (!e || !e->dsp_taps_enabled || !dst) return;
    if (!dspine2_prefix_slot_alloc(dst)) {
        dst->dsp_taps_valid = 0u;
        return;
    }
    memcpy(dst->dsp_h_prev,   e->b_dsp_h_prev.contents,   (size_t)MALM_DSPINE_H * sizeof(float));
    memcpy(dst->dsp_aux_prev, e->b_dsp_aux_prev.contents, (size_t)5u * MALM_DSPINE_H * sizeof(float));
    memcpy(dst->dsp_bnd_x,    e->b_dsp_bnd_x.contents,    (size_t)2u * 3u * MALM_DSPINE_H * sizeof(float));
    memcpy(dst->dsp_sel_pos,  e->b_dsp_sel_pos.contents,  (size_t)5u * MALM_DSPINE_K_SEL * sizeof(uint32_t));
    memcpy(dst->dsp_sel_len,  e->b_dsp_sel_len.contents,  (size_t)5u * sizeof(uint32_t));
    dst->dsp_bnd_valid  = e->dsp_bnd_valid;
    dst->dsp_taps_valid = e->dsp_taps_ready;
}

static void dspine2_prefix_slot_restore(MalmQwen4Engine *e, const MalmPrefixSlot *src) {
    if (!e || !e->dsp_taps_enabled || !src) return;
    if (!src->dsp_taps_valid || !src->dsp_h_prev || !src->dsp_aux_prev ||
        !src->dsp_bnd_x || !src->dsp_sel_pos || !src->dsp_sel_len) {
        dspine2_reset_live_taps(e);
        return;
    }
    memcpy(e->b_dsp_h_prev.contents,   src->dsp_h_prev,   (size_t)MALM_DSPINE_H * sizeof(float));
    memcpy(e->b_dsp_aux_prev.contents, src->dsp_aux_prev, (size_t)5u * MALM_DSPINE_H * sizeof(float));
    memcpy(e->b_dsp_bnd_x.contents,    src->dsp_bnd_x,    (size_t)2u * 3u * MALM_DSPINE_H * sizeof(float));
    memcpy(e->b_dsp_sel_pos.contents,  src->dsp_sel_pos,  (size_t)5u * MALM_DSPINE_K_SEL * sizeof(uint32_t));
    memcpy(e->b_dsp_sel_len.contents,  src->dsp_sel_len,  (size_t)5u * sizeof(uint32_t));
    e->dsp_bnd_valid  = src->dsp_bnd_valid;
    e->dsp_taps_ready = 1u;
}

// ============================================================================
// DSpine2 Init: PSO Dynamic Resolution + Core-8192 GPU Extract (< 1 ms)
// ============================================================================

static int dspine2_init_core_and_psos(MalmQwen4Engine *e) {
    if (!e || !e->device || !e->queue || !e->lib || !e->dspine_slab) return 0;

    NSArray<NSString *> *reqNames = @[
        @"gemm_q4_k_sg8",
        @"dspine_extract_core8k",
        @"dspine_embed_q5k_row",
        @"dspine_rmsnorm",
        @"dspine_add_gate_scale",
        @"dspine_silu_inplace",
        @"dspine_slot_init_up_q4_k",
        @"dspine_ctx_combine",
        @"dspine_dflash_conv2",
        @"dspine_qsa_qk_prep",
        @"dspine_qsa_attn_joint_fp16",
        @"dspine_qsa_attn_joint_q8",
        @"dspine_qsa_attn_joint_splitk_fp16",
        @"dspine_qsa_attn_joint_splitk_q8",
        @"dspine_qsa_sel_wloc",
        @"dspine_gdn_conv4_prep",
        @"dspine_gdn_wy7_gate_norm",
        @"dspine_bridge_top16_gather",
        @"dspine_bridge_alibi_spine",
        @"dspine_bridge_rms_writeback",
        @"dspine_shortlist_stage1",
        @"dspine_shortlist_stage2",
        @"dspine_tail_q6k_gather_dot",
        @"dspine_tail_argmax_conf",
        @"dspine_copy_f32"
    ];

    for (NSString *fnName in reqNames) {
        if (![e->lib newFunctionWithName:fnName]) {
            fprintf(stderr, "malm_qwen4: missing DSpine2 Metal kernel: %s\n", fnName.UTF8String);
            return 0;
        }
    }

    NSArray *psos = malm_build_psos_with_archive(e->device, e->lib, e->lib_hash, reqNames, NULL, NULL);
    for (NSUInteger i = 0; i < reqNames.count; ++i) {
        if (psos[i] == [NSNull null]) {
            fprintf(stderr, "malm_qwen4: failed to build DSpine2 PSO: %s\n", reqNames[i].UTF8String);
            return 0;
        }
    }

    NSUInteger idx = 0;
    if (!e->p_gemm_q4_k_sg8) e->p_gemm_q4_k_sg8 = psos[idx];
    idx++;
    e->p_dsp_extract_core8k             = psos[idx++];
    e->p_dsp_embed_q5k_row              = psos[idx++];
    e->p_dsp_rmsnorm                    = psos[idx++];
    e->p_dsp_add_gate_scale             = psos[idx++];
    e->p_dsp_silu_inplace               = psos[idx++];
    e->p_dsp_slot_init_up_q4_k          = psos[idx++];
    e->p_dsp_ctx_combine                = psos[idx++];
    e->p_dsp_dflash_conv2               = psos[idx++];
    e->p_dsp_qsa_qk_prep                = psos[idx++];
    e->p_dsp_qsa_attn_joint_fp16        = psos[idx++];
    e->p_dsp_qsa_attn_joint_q8          = psos[idx++];
    e->p_dsp_qsa_attn_joint_splitk_fp16 = psos[idx++];
    e->p_dsp_qsa_attn_joint_splitk_q8   = psos[idx++];
    e->p_dsp_qsa_sel_wloc               = psos[idx++];
    e->p_dsp_gdn_conv4_prep             = psos[idx++];
    e->p_dsp_gdn_wy7_gate_norm          = psos[idx++];
    e->p_dsp_bridge_top16_gather        = psos[idx++];
    e->p_dsp_bridge_alibi_spine         = psos[idx++];
    e->p_dsp_bridge_rms_writeback       = psos[idx++];
    e->p_dsp_shortlist_stage1           = psos[idx++];
    e->p_dsp_shortlist_stage2           = psos[idx++];
    e->p_dsp_tail_q6k_gather_dot        = psos[idx++];
    e->p_dsp_tail_argmax_conf           = psos[idx++];
    e->p_dsp_copy_f32                   = psos[idx++];

    // Allocate Core-8192 (49 MiB) + Tap buffers (~0.6 MiB) + Drafter scratch (~3.4 MiB)
    if (!dspine2_alloc_tap_buffers(e)) return 0;

    e->b_dsp_emb_core     = alloc_shared(e->device, (size_t)MALM_DSPINE_CORE_K * MALM_DSPINE_H * sizeof(uint16_t));
    e->b_dsp_lm_core      = alloc_shared(e->device, (size_t)MALM_DSPINE_CORE_K * 64ULL * 34ULL);
    e->b_dsp_raw_e        = alloc_shared(e->device, (size_t)MALM_DSPINE_H * sizeof(float));
    e->b_dsp_anc_rms      = alloc_shared(e->device, 16ULL);
    e->b_dsp_aux_cat      = alloc_shared(e->device, 10240ULL * sizeof(float));
    e->b_dsp_taps6        = alloc_shared(e->device, 12288ULL * sizeof(float));
    e->b_dsp_aux_lat      = alloc_shared(e->device, 512ULL * sizeof(float));
    e->b_dsp_h_fused      = alloc_shared(e->device, (size_t)MALM_DSPINE_H * sizeof(float));
    e->b_dsp_eh_cat       = alloc_shared(e->device, 4096ULL * sizeof(float));
    e->b_dsp_eh_cat2      = alloc_shared(e->device, 4096ULL * sizeof(float));
    e->b_dsp_mtp_delta    = alloc_shared(e->device, (size_t)MALM_DSPINE_H * sizeof(float));
    e->b_dsp_si_lat       = alloc_shared(e->device, 3072ULL * sizeof(float));
    e->b_dsp_base_ctx     = alloc_shared(e->device, (size_t)MALM_DSPINE_H * sizeof(float));
    e->b_dsp_ctx5         = alloc_shared(e->device, 5ULL * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_ctx_delta    = alloc_shared(e->device, 5ULL * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_h            = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_hn           = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_hn_conv      = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_conv_k       = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 512ULL * sizeof(float));
    e->b_dsp_qsa_qg       = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 8192ULL * sizeof(float));
    e->b_dsp_qsa_q        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 4096ULL * sizeof(float));
    e->b_dsp_qsa_g        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 4096ULL * sizeof(float));
    e->b_dsp_qsa_k        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 512ULL * sizeof(float));
    e->b_dsp_qsa_k_blk    = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 512ULL * sizeof(float));
    e->b_dsp_qsa_v        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 512ULL * sizeof(float));
    e->b_dsp_qsa_o        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 4096ULL * sizeof(float));
    e->b_dsp_ao           = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_adapt_lat    = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 256ULL * sizeof(float));
    e->b_dsp_adapt_out    = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_gdn_q        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 2048ULL * sizeof(float));
    e->b_dsp_gdn_q_bnd    = alloc_shared(e->device, 3ULL * 2048ULL * sizeof(float));
    e->b_dsp_gdn_kv       = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 6144ULL * sizeof(float));
    e->b_dsp_gdn_kv_bnd   = alloc_shared(e->device, 3ULL * 6144ULL * sizeof(float));
    e->b_dsp_gdn_z        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 4096ULL * sizeof(float));
    e->b_dsp_gdn_a        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 32ULL * sizeof(float));
    e->b_dsp_gdn_b        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 32ULL * sizeof(float));
    e->b_dsp_gdn_q_prep   = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 2048ULL * sizeof(float));
    e->b_dsp_gdn_k_prep   = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 2048ULL * sizeof(float));
    e->b_dsp_gdn_v_prep   = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 4096ULL * sizeof(float));
    e->b_dsp_gdn_g        = alloc_shared(e->device, 32ULL * MALM_DSPINE_B * sizeof(float));
    e->b_dsp_gdn_beta     = alloc_shared(e->device, 32ULL * MALM_DSPINE_B * sizeof(float));
    e->b_dsp_gdn_og       = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 4096ULL * sizeof(float));
    e->b_dsp_gdn_out      = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 2048ULL * sizeof(float));
    e->b_dsp_mlp_g        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 6144ULL * sizeof(float));
    e->b_dsp_mlp_u        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 6144ULL * sizeof(float));
    e->b_dsp_mlp_o        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 2048ULL * sizeof(float));
    e->b_dsp_br_hq        = alloc_shared(e->device, 6ULL * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_br_g         = alloc_shared(e->device, 6ULL * 384ULL * sizeof(float));
    e->b_dsp_br_d         = alloc_shared(e->device, 6ULL * 384ULL * sizeof(float));
    e->b_dsp_br_u         = alloc_shared(e->device, 6ULL * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_br_logits    = alloc_shared(e->device, 6ULL * MALM_DSPINE_CORE_K * sizeof(float));
    e->b_dsp_br_ein       = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_br_sn        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_br_en        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_br_q         = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 512ULL * sizeof(float));
    e->b_dsp_br_k         = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 512ULL * sizeof(float));
    e->b_dsp_br_v         = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 512ULL * sizeof(float));
    e->b_dsp_br_u_sp      = alloc_shared(e->device, (size_t)MALM_DSPINE_B * 512ULL * sizeof(float));
    e->b_dsp_br_delta     = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_h_raw        = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_h_tail       = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_H * sizeof(float));
    e->b_dsp_cand_tmp_ids = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_CAND_TILES * 8ULL * sizeof(uint32_t));
    e->b_dsp_cand_tmp_val = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_CAND_TILES * 8ULL * sizeof(float));
    e->b_dsp_cand_ids     = alloc_shared(e->device, (size_t)MALM_DSPINE_B * MALM_DSPINE_CAND_K * sizeof(uint32_t));
    e->b_dsp_tail_e       = alloc_shared(e->device, (size_t)MALM_DSPINE_H * sizeof(float));
    e->b_dsp_tail_g       = alloc_shared(e->device, 4096ULL * sizeof(float));
    e->b_dsp_tail_u       = alloc_shared(e->device, 4096ULL * sizeof(float));
    e->b_dsp_tail_x       = alloc_shared(e->device, (size_t)MALM_DSPINE_H * sizeof(float));
    e->b_dsp_tail_scores  = alloc_shared(e->device, (size_t)MALM_DSPINE_CAND_K * sizeof(float));
    e->b_dsp_tail_toks    = alloc_shared(e->device, (size_t)MALM_DSPINE_B * sizeof(uint32_t));
    e->b_dsp_tail_conf    = alloc_shared(e->device, (size_t)MALM_DSPINE_B * sizeof(float));

    if (!e->b_dsp_emb_core || !e->b_dsp_lm_core || !e->b_dsp_raw_e || !e->b_dsp_anc_rms ||
        !e->b_dsp_h || !e->b_dsp_cand_ids || !e->b_dsp_tail_scores || !e->b_dsp_tail_toks ||
        !e->b_dsp_qsa_k_blk || !e->b_dsp_adapt_out || !e->b_dsp_gdn_g || !e->b_dsp_gdn_beta) {
        return 0;
    }

    // Register DSpine2 slab + Core-8192 buffers in MTLResidencySet (macOS 15+)
    if (@available(macOS 15.0, *)) {
        if (e->engine_rset) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            [rset addAllocation:e->dspine_slab];
            [rset addAllocation:e->b_dsp_emb_core];
            [rset addAllocation:e->b_dsp_lm_core];
            [rset commit];
            [rset requestResidency];
        }
    }

    // Stage 1: One-time GPU Core-8192 extraction (~0.65 ms)
    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    uint32_t core_k = MALM_DSPINE_CORE_K;
    [enc setComputePipelineState:e->p_dsp_extract_core8k];
    [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
    [enc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:1];
    [enc setBuffer:e->dspine_slab offset:e->dspine_refs[20].offset atIndex:2];
    [enc setBuffer:e->b_dsp_emb_core offset:0 atIndex:3];
    [enc setBuffer:e->b_dsp_lm_core  offset:0 atIndex:4];
    [enc setBytes:&core_k length:sizeof(core_k) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(core_k, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        fprintf(stderr, "malm_qwen4: dspine_extract_core8k failed: %s\n", cb.error.localizedDescription.UTF8String);
        return 0;
    }

    return 1;
}

// ============================================================================
// Single-CB Concurrent DSpine2-b8 Draft Round (Stages 2 -> 3 -> 4 -> 5)
// ============================================================================

static inline void dsp_enc_gemm_sg8(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    MalmTensorRef wref,
    id<MTLBuffer> x, uint64_t x_off,
    id<MTLBuffer> y, uint64_t y_off,
    uint32_t K, uint32_t M, uint32_t B
) {
    uint32_t dims[4] = { K, M, B, 0u };
    if (wref.elem_type == 12u) {
        [enc setComputePipelineState:e->p_gemm_q4_k_sg8];
    } else if (wref.elem_type == 8u) {
        [enc setComputePipelineState:e->p_gemm_q8_0_sg8];
    } else {
        encode_gemm_batch(e, enc, wref, x, x_off, y, y_off, K, M, B);
        return;
    }
    [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:0];
    [enc setBuffer:x offset:x_off atIndex:1];
    [enc setBuffer:y offset:y_off atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, (B + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void dsp_enc_rmsnorm(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x, uint64_t x_off,
    MalmTensorRef wref,
    id<MTLBuffer> out, uint64_t out_off,
    uint32_t dim, uint32_t B, uint32_t force_zero
) {
    uint32_t cfg[4] = { dim, 0u, force_zero, 0u };
    [enc setComputePipelineState:e->p_dsp_rmsnorm];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:e->slabs[wref.slab_idx] offset:wref.offset atIndex:1];
    [enc setBuffer:out offset:out_off atIndex:2];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void dsp_enc_add_gate(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> base, uint64_t base_off,
    id<MTLBuffer> x, uint64_t x_off,
    id<MTLBuffer> sw, uint64_t sw_off,
    id<MTLBuffer> out, uint64_t out_off,
    uint32_t dim, uint32_t B, uint32_t mode
) {
    uint32_t cfg[4] = { dim, B, mode, 0u };
    [enc setComputePipelineState:e->p_dsp_add_gate_scale];
    [enc setBuffer:base offset:base_off atIndex:0];
    [enc setBuffer:x    offset:x_off    atIndex:1];
    [enc setBuffer:sw   offset:sw_off   atIndex:2];
    [enc setBuffer:out  offset:out_off  atIndex:3];
    [enc setBytes:cfg   length:sizeof(cfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, B, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void dsp_enc_silu(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x,
    uint32_t n
) {
    [enc setComputePipelineState:e->p_dsp_silu_inplace];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBytes:&n length:sizeof(n) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void dsp_enc_swiglu(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> g,
    id<MTLBuffer> u,
    id<MTLBuffer> out,
    uint32_t n
) {
    [enc setComputePipelineState:e->p_swiglu];
    [enc setBuffer:g   offset:0 atIndex:0];
    [enc setBuffer:u   offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&n   length:sizeof(n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void dsp_enc_dflash_conv2(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> k_buf,
    MalmTensorRef base_ref,
    id<MTLBuffer> res_buf,
    id<MTLBuffer> out_buf,
    uint32_t phase
) {
    uint32_t cfg[4] = { MALM_DSPINE_H, MALM_DSPINE_B, phase, 0u };
    [enc setComputePipelineState:e->p_dsp_dflash_conv2];
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:k_buf offset:0 atIndex:1];
    [enc setBuffer:e->slabs[base_ref.slab_idx] offset:base_ref.offset atIndex:2];
    [enc setBuffer:res_buf offset:0 atIndex:3];
    [enc setBuffer:out_buf offset:0 atIndex:4];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(MALM_DSPINE_H / 256u, MALM_DSPINE_B, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Encode Stages 2, 3, and 4 + precompute h_tail into a concurrent `enc` (shared by greedy and sampled modes).
static void dspine2_encode_stages_2_to_4(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    uint32_t anc_tok,
    uint32_t anc_pos,
    uint32_t valid
) {
    const MalmTensorRef *G = e->dspine_refs;

    // Pack taps6 = [aux_prev[0..4], h_prev] on unified shared memory (< 1 us)
    memcpy(e->b_dsp_taps6.contents, e->b_dsp_aux_prev.contents, 5ULL * MALM_DSPINE_H * sizeof(float));
    memcpy((uint8_t *)e->b_dsp_taps6.contents + 5ULL * MALM_DSPINE_H * sizeof(float),
           e->b_dsp_h_prev.contents, (size_t)MALM_DSPINE_H * sizeof(float));

    // Compute exact 3-bit bnd_valid_mask: bit t=1 means bnd[t] is valid (a >= 3 - t)
    uint32_t bnd_mask = 0u;
    if (valid) {
        if (e->dsp_bnd_valid >= 3u) bnd_mask |= 1u;
        if (e->dsp_bnd_valid >= 2u) bnd_mask |= 2u;
        if (e->dsp_bnd_valid >= 1u) bnd_mask |= 4u;
    }

    // --- Stage 2: Entry & Per-Layer Context Injection (concurrent waves) ---
    // Wave A: embed(anc_tok) || 5x aux_fusion.norms || context_proj(taps6 -> base_ctx)
    {
        uint32_t ecfg[4] = { anc_tok, 0u, 1u, MALM_DSPINE_H };
        [enc setComputePipelineState:e->p_dsp_embed_q5k_row];
        [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
        [enc setBuffer:e->b_dsp_raw_e   offset:0 atIndex:1];
        [enc setBuffer:e->b_dsp_anc_rms offset:0 atIndex:2];
        [enc setBuffer:e->b_dsp_tail_toks offset:0 atIndex:3];
        [enc setBytes:ecfg length:sizeof(ecfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    for (uint32_t i = 0u; i < 5u; ++i) {
        uint64_t off = (uint64_t)i * MALM_DSPINE_H * sizeof(float);
        dsp_enc_rmsnorm(e, enc, e->b_dsp_aux_prev, off, G[i], e->b_dsp_aux_cat, off,
                        MALM_DSPINE_H, 1u, valid ? 0u : 1u);
    }
    encode_gemv(e, enc, G[16], e->b_dsp_taps6, 0, e->b_dsp_base_ctx, 0, 12288u, 2048u);
    enc_barrier(enc);

    // Wave B: aux_fusion.down (10240->512) || ctx_combine -> ctx5[0..4]
    encode_gemv(e, enc, G[5], e->b_dsp_aux_cat, 0, e->b_dsp_aux_lat, 0, 10240u, 512u);
    {
        uint32_t ccfg[4] = { MALM_DSPINE_H, 0u, valid, 0u };
        [enc setComputePipelineState:e->p_dsp_ctx_combine];
        [enc setBuffer:e->b_dsp_base_ctx offset:0 atIndex:0];
        [enc setBuffer:e->b_dsp_taps6    offset:0 atIndex:1];
        [enc setBuffer:e->dspine_slab    offset:G[18].offset atIndex:2]; // layer_fusion_weights
        [enc setBuffer:e->dspine_slab    offset:G[17].offset atIndex:3]; // context_norm.weight
        [enc setBuffer:e->b_dsp_ctx5     offset:0 atIndex:4];
        [enc setBytes:ccfg length:sizeof(ccfg) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    enc_barrier(enc);

    // Wave C: silu(aux_lat) || 5x ctx_inject_proj (2048->2048)
    dsp_enc_silu(e, enc, e->b_dsp_aux_lat, 512u);
    for (uint32_t l = 0u; l < 5u; ++l) {
        const MalmTensorRef *L = &e->dspine_refs[MALM_DSPINE_GLOBAL_SLOTS + l * MALM_DSPINE_LAYER_STRIDE];
        uint64_t off = (uint64_t)l * MALM_DSPINE_H * sizeof(float);
        encode_gemv(e, enc, L[2], e->b_dsp_ctx5, off, e->b_dsp_ctx_delta, off, 2048u, 2048u);
    }
    enc_barrier(enc);

    // Wave D: aux_fusion.up (512->2048) || 5x ctx_delta[l] *= ctx_inject_gate[l]
    encode_gemv(e, enc, G[6], e->b_dsp_aux_lat, 0, e->b_dsp_h_fused, 0, 512u, 2048u);
    for (uint32_t l = 0u; l < 5u; ++l) {
        const MalmTensorRef *L = &e->dspine_refs[MALM_DSPINE_GLOBAL_SLOTS + l * MALM_DSPINE_LAYER_STRIDE];
        uint64_t off = (uint64_t)l * MALM_DSPINE_H * sizeof(float);
        dsp_enc_add_gate(e, enc, e->b_dsp_ctx_delta, off, e->b_dsp_ctx_delta, off,
                         e->dspine_slab, L[3].offset, e->b_dsp_ctx_delta, off,
                         MALM_DSPINE_H, 1u, 8u);
    }
    enc_barrier(enc);

    // Wave E: h_fused = h_prev + h_fused
    dsp_enc_add_gate(e, enc, e->b_dsp_h_prev, 0, e->b_dsp_h_fused, 0,
                     e->b_dsp_h_prev, 0, e->b_dsp_h_fused, 0, MALM_DSPINE_H, 1u, 4u);
    enc_barrier(enc);

    // Wave F: 4x RMSNorm for mtp_slot0 (eh_cat) and slot_init (eh_cat2)
    dsp_enc_rmsnorm(e, enc, e->b_dsp_raw_e,   0, G[7],  e->b_dsp_eh_cat,  0,                   MALM_DSPINE_H, 1u, 0u);
    dsp_enc_rmsnorm(e, enc, e->b_dsp_h_fused, 0, G[8],  e->b_dsp_eh_cat,  MALM_DSPINE_H * 4u,  MALM_DSPINE_H, 1u, valid ? 0u : 1u);
    dsp_enc_rmsnorm(e, enc, e->b_dsp_raw_e,   0, G[11], e->b_dsp_eh_cat2, 0,                   MALM_DSPINE_H, 1u, 0u);
    dsp_enc_rmsnorm(e, enc, e->b_dsp_h_fused, 0, G[12], e->b_dsp_eh_cat2, MALM_DSPINE_H * 4u,  MALM_DSPINE_H, 1u, valid ? 0u : 1u);
    enc_barrier(enc);

    // Wave G: mtp_slot0.eh_proj (4096->2048) || slot_init.down (4096->3072)
    encode_gemv(e, enc, G[9],  e->b_dsp_eh_cat,  0, e->b_dsp_mtp_delta, 0, 4096u, 2048u);
    encode_gemv(e, enc, G[13], e->b_dsp_eh_cat2, 0, e->b_dsp_si_lat,    0, 4096u, 3072u);
    enc_barrier(enc);

    // Wave H: h[0] (MTP slot 0) || h[1..6] (slot_init_up_q4_k)
    if (valid) {
        dsp_enc_add_gate(e, enc, e->b_dsp_raw_e, 0, e->b_dsp_mtp_delta, 0,
                         e->dspine_slab, G[10].offset, e->b_dsp_h, 0, MALM_DSPINE_H, 1u, 0u);
    } else {
        dsp_enc_add_gate(e, enc, e->b_dsp_raw_e, 0, e->b_dsp_raw_e, 0,
                         e->b_dsp_raw_e, 0, e->b_dsp_h, 0, MALM_DSPINE_H, 1u, 8u | 4u);
    }
    {
        uint32_t sicfg[4] = { 512u, MALM_DSPINE_H, 1u, 0u }; // apply_silu = 1
        [enc setComputePipelineState:e->p_dsp_slot_init_up_q4_k];
        [enc setBuffer:e->b_dsp_si_lat  offset:0            atIndex:0];
        [enc setBuffer:e->dspine_slab   offset:G[14].offset atIndex:1]; // slot_init.up
        [enc setBuffer:e->dspine_slab   offset:G[15].offset atIndex:2]; // slot_init.slot_embed
        [enc setBuffer:e->b_dsp_anc_rms offset:0            atIndex:3];
        [enc setBuffer:e->b_dsp_h       offset:0            atIndex:4];
        [enc setBytes:sicfg length:sizeof(sicfg) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(8, 6, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    enc_barrier(enc);

    // Wave I: Inject layer-0 ctx_delta (if valid) + initial RMSNorm
    if (valid) {
        dsp_enc_add_gate(e, enc, e->b_dsp_h, 0, e->b_dsp_ctx_delta, 0,
                         e->b_dsp_h, 0, e->b_dsp_h, 0, MALM_DSPINE_H, MALM_DSPINE_B, 2u | 4u);
        enc_barrier(enc);
    }
    const MalmTensorRef *L0 = &e->dspine_refs[MALM_DSPINE_GLOBAL_SLOTS];
    dsp_enc_rmsnorm(e, enc, e->b_dsp_h, 0, L0[0], e->b_dsp_hn, 0, MALM_DSPINE_H, MALM_DSPINE_B, 0u);
    enc_barrier(enc);

    const uint32_t *sel_lens_cpu = (const uint32_t *)e->b_dsp_sel_len.contents;

    // --- Stage 3: 5 Drafter Layers (li = 0..4, B = 7) ---
    for (uint32_t li = 0u; li < MALM_DSPINE_NUM_LAYERS; ++li) {
        const MalmTensorRef *L = &e->dspine_refs[MALM_DSPINE_GLOBAL_SLOTS + li * MALM_DSPINE_LAYER_STRIDE];
        const uint32_t has_gdn  = (li >= 2u) ? 1u : 0u;
        const uint32_t is_wy    = (li >= 3u) ? 1u : 0u;
        const uint32_t bnd_slot = (li == 4u) ? 1u : 0u;
        const uint32_t gdn_idx  = (li == 4u) ? 29u : 26u;
        const uint64_t bnd_off  = (uint64_t)bnd_slot * 3ULL * MALM_DSPINE_H * sizeof(float);
        const uint64_t S_off    = (uint64_t)gdn_idx * 32ULL * 128ULL * 128ULL * sizeof(float);

        // 1. DFlashConv2 Prepare (attn_conv)
        dsp_enc_gemm_sg8(e, enc, L[5], e->b_dsp_hn, 0, e->b_dsp_conv_k, 0, 2048u, 512u, MALM_DSPINE_B);
        enc_barrier(enc);
        dsp_enc_dflash_conv2(e, enc, e->b_dsp_hn, e->b_dsp_conv_k, L[4], e->b_dsp_h, e->b_dsp_hn_conv, 0u);
        enc_barrier(enc);

        // 2+3 Wave A (OVERLAPPED!): All QSA + CLSM GDN input projections concurrently!
        dsp_enc_gemm_sg8(e, enc, L[8],  e->b_dsp_hn_conv, 0, e->b_dsp_qsa_qg, 0, 2048u, 8192u, MALM_DSPINE_B);
        dsp_enc_gemm_sg8(e, enc, L[9],  e->b_dsp_hn_conv, 0, e->b_dsp_qsa_k,  0, 2048u, 512u,  MALM_DSPINE_B);
        dsp_enc_gemm_sg8(e, enc, L[10], e->b_dsp_hn_conv, 0, e->b_dsp_qsa_v,  0, 2048u, 512u,  MALM_DSPINE_B);
        if (has_gdn) {
            dsp_enc_gemm_sg8(e, enc, L[22], e->b_dsp_hn_conv, 0,       e->b_dsp_gdn_q,     0, 2048u, 2048u, MALM_DSPINE_B);
            dsp_enc_gemm_sg8(e, enc, L[22], e->b_dsp_bnd_x,   bnd_off, e->b_dsp_gdn_q_bnd, 0, 2048u, 2048u, 3u);
            dsp_enc_gemm_sg8(e, enc, L[23], e->b_dsp_hn_conv, 0,       e->b_dsp_gdn_z,     0, 2048u, 4096u, MALM_DSPINE_B);
            if (is_wy) {
                dsp_enc_gemm_sg8(e, enc, L[27], e->b_dsp_hn_conv, 0,       e->b_dsp_gdn_kv,     0, 2048u, 6144u, MALM_DSPINE_B);
                dsp_enc_gemm_sg8(e, enc, L[27], e->b_dsp_bnd_x,   bnd_off, e->b_dsp_gdn_kv_bnd, 0, 2048u, 6144u, 3u);
                dsp_enc_gemm_sg8(e, enc, L[28], e->b_dsp_hn_conv, 0,       e->b_dsp_gdn_a,      0, 2048u, 32u,   MALM_DSPINE_B);
                dsp_enc_gemm_sg8(e, enc, L[29], e->b_dsp_hn_conv, 0,       e->b_dsp_gdn_b,      0, 2048u, 32u,   MALM_DSPINE_B);
            }
        }
        enc_barrier(enc);

        // 2+3 Wave B (OVERLAPPED!): QSA qk_prep || GDN conv4_prep
        {
            uint32_t qkcfg[4] = { anc_pos, MALM_DSPINE_B, 0u, 0u };
            [enc setComputePipelineState:e->p_dsp_qsa_qk_prep];
            [enc setBuffer:e->b_dsp_qsa_qg    offset:0 atIndex:0];
            [enc setBuffer:e->b_dsp_qsa_k     offset:0 atIndex:1];
            [enc setBuffer:e->dspine_slab     offset:L[12].offset atIndex:2]; // q_norm
            [enc setBuffer:e->dspine_slab     offset:L[13].offset atIndex:3]; // k_norm
            [enc setBuffer:e->dspine_slab     offset:L[14].offset atIndex:4]; // q_scale
            [enc setBuffer:e->b_dsp_qsa_q     offset:0 atIndex:5];
            [enc setBuffer:e->b_dsp_qsa_g     offset:0 atIndex:6];
            [enc setBuffer:e->b_dsp_qsa_k_blk offset:0 atIndex:7];
            [enc setBytes:qkcfg length:sizeof(qkcfg) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(18, MALM_DSPINE_B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (has_gdn) {
            uint32_t gcfg[4] = { MALM_DSPINE_B, is_wy, bnd_mask, 0u };
            [enc setComputePipelineState:e->p_dsp_gdn_conv4_prep];
            [enc setBuffer:e->b_dsp_gdn_q_bnd  offset:0 atIndex:0];
            [enc setBuffer:e->b_dsp_gdn_q      offset:0 atIndex:1];
            [enc setBuffer:e->dspine_slab      offset:L[24].offset atIndex:2];
            [enc setBuffer:e->b_dsp_gdn_kv_bnd offset:0 atIndex:3];
            [enc setBuffer:e->b_dsp_gdn_kv     offset:0 atIndex:4];
            [enc setBuffer:e->dspine_slab      offset:(is_wy ? L[30].offset : L[24].offset) atIndex:5];
            [enc setBuffer:e->b_dsp_gdn_a      offset:0 atIndex:6];
            [enc setBuffer:e->b_dsp_gdn_b      offset:0 atIndex:7];
            [enc setBuffer:e->dspine_slab      offset:(is_wy ? L[32].offset : L[24].offset) atIndex:8]; // A_log
            [enc setBuffer:e->dspine_slab      offset:(is_wy ? L[31].offset : L[24].offset) atIndex:9]; // dt_bias
            [enc setBuffer:e->b_dsp_gdn_q_prep offset:0 atIndex:10];
            [enc setBuffer:e->b_dsp_gdn_k_prep offset:0 atIndex:11];
            [enc setBuffer:e->b_dsp_gdn_v_prep offset:0 atIndex:12];
            [enc setBuffer:e->b_dsp_gdn_g      offset:0 atIndex:13];
            [enc setBuffer:e->b_dsp_gdn_beta   offset:0 atIndex:14];
            [enc setBytes:gcfg length:sizeof(gcfg) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        enc_barrier(enc);

        // 2+3 Wave C (OVERLAPPED!): QSA Joint Attention (Split-K sk=4 when sel_len > 256) || GDN WY7/readonly
        uint32_t qsa_idx  = 5u + li;
        uint32_t sel_len  = valid ? sel_lens_cpu[li] : 0u;
        uint32_t n_splits = (sel_len > 256u) ? 4u : 1u;
        uint64_t kv_off   = (uint64_t)qsa_idx * (uint64_t)e->max_ctx * 512ULL * (e->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t));
        uint64_t sc_off   = e->kv_q8 ? ((uint64_t)qsa_idx * (uint64_t)e->max_ctx * 16ULL * sizeof(uint16_t)) : 0ULL;
        uint64_t sp_off   = (uint64_t)li * MALM_DSPINE_K_SEL * sizeof(uint32_t);
        uint64_t sl_off   = (uint64_t)li * sizeof(uint32_t);

        if (n_splits <= 1u) {
            if (!e->kv_q8) {
                [enc setComputePipelineState:e->p_dsp_qsa_attn_joint_fp16];
                [enc setBuffer:e->b_dsp_qsa_q     offset:0 atIndex:0];
                [enc setBuffer:e->b_dsp_qsa_g     offset:0 atIndex:1];
                [enc setBuffer:e->b_K_cache       offset:kv_off atIndex:2];
                [enc setBuffer:e->b_V_cache       offset:kv_off atIndex:3];
                [enc setBuffer:e->b_dsp_qsa_k_blk offset:0 atIndex:4];
                [enc setBuffer:e->b_dsp_qsa_v     offset:0 atIndex:5];
                [enc setBuffer:e->b_dsp_sel_pos   offset:sp_off atIndex:6];
                [enc setBuffer:e->b_dsp_sel_len   offset:sl_off atIndex:7];
                [enc setBuffer:e->dspine_slab     offset:L[15].offset atIndex:8];
                [enc setBuffer:e->b_dsp_qsa_o     offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(2, MALM_DSPINE_B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:e->p_dsp_qsa_attn_joint_q8];
                [enc setBuffer:e->b_dsp_qsa_q     offset:0 atIndex:0];
                [enc setBuffer:e->b_dsp_qsa_g     offset:0 atIndex:1];
                [enc setBuffer:e->b_K_cache       offset:kv_off atIndex:2];
                [enc setBuffer:e->b_V_cache       offset:kv_off atIndex:3];
                [enc setBuffer:e->b_K_scales      offset:sc_off atIndex:4];
                [enc setBuffer:e->b_V_scales      offset:sc_off atIndex:5];
                [enc setBuffer:e->b_dsp_qsa_k_blk offset:0 atIndex:6];
                [enc setBuffer:e->b_dsp_qsa_v     offset:0 atIndex:7];
                [enc setBuffer:e->b_dsp_sel_pos   offset:sp_off atIndex:8];
                [enc setBuffer:e->b_dsp_sel_len   offset:sl_off atIndex:9];
                [enc setBuffer:e->dspine_slab     offset:L[15].offset atIndex:10];
                [enc setBuffer:e->b_dsp_qsa_o     offset:0 atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(2, MALM_DSPINE_B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            if (!e->kv_q8) {
                [enc setComputePipelineState:e->p_dsp_qsa_attn_joint_splitk_fp16];
                [enc setBuffer:e->b_dsp_qsa_q     offset:0 atIndex:0];
                [enc setBuffer:e->b_K_cache       offset:kv_off atIndex:1];
                [enc setBuffer:e->b_V_cache       offset:kv_off atIndex:2];
                [enc setBuffer:e->b_dsp_qsa_k_blk offset:0 atIndex:3];
                [enc setBuffer:e->b_dsp_qsa_v     offset:0 atIndex:4];
                [enc setBuffer:e->b_dsp_sel_pos   offset:sp_off atIndex:5];
                [enc setBuffer:e->b_dsp_sel_len   offset:sl_off atIndex:6];
                [enc setBuffer:e->dspine_slab     offset:L[15].offset atIndex:7];
                [enc setBuffer:e->b_attn_part_o   offset:0 atIndex:8];
                [enc setBuffer:e->b_attn_part_ml  offset:0 atIndex:9];
                [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(2, MALM_DSPINE_B, n_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:e->p_dsp_qsa_attn_joint_splitk_q8];
                [enc setBuffer:e->b_dsp_qsa_q     offset:0 atIndex:0];
                [enc setBuffer:e->b_K_cache       offset:kv_off atIndex:1];
                [enc setBuffer:e->b_V_cache       offset:kv_off atIndex:2];
                [enc setBuffer:e->b_K_scales      offset:sc_off atIndex:3];
                [enc setBuffer:e->b_V_scales      offset:sc_off atIndex:4];
                [enc setBuffer:e->b_dsp_qsa_k_blk offset:0 atIndex:5];
                [enc setBuffer:e->b_dsp_qsa_v     offset:0 atIndex:6];
                [enc setBuffer:e->b_dsp_sel_pos   offset:sp_off atIndex:7];
                [enc setBuffer:e->b_dsp_sel_len   offset:sl_off atIndex:8];
                [enc setBuffer:e->dspine_slab     offset:L[15].offset atIndex:9];
                [enc setBuffer:e->b_attn_part_o   offset:0 atIndex:10];
                [enc setBuffer:e->b_attn_part_ml  offset:0 atIndex:11];
                [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(2, MALM_DSPINE_B, n_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        if (has_gdn) {
            uint32_t wcfg[4] = { MALM_DSPINE_B, is_wy, valid, 0u };
            [enc setComputePipelineState:e->p_dsp_gdn_wy7_gate_norm];
            [enc setBuffer:e->b_dsp_gdn_q_prep offset:0 atIndex:0];
            [enc setBuffer:e->b_dsp_gdn_k_prep offset:0 atIndex:1];
            [enc setBuffer:e->b_dsp_gdn_v_prep offset:0 atIndex:2];
            [enc setBuffer:e->b_dsp_gdn_z      offset:0 atIndex:3];
            [enc setBuffer:e->b_dsp_gdn_g      offset:0 atIndex:4];
            [enc setBuffer:e->b_dsp_gdn_beta   offset:0 atIndex:5];
            [enc setBuffer:e->b_gdn_S          offset:S_off atIndex:6];
            [enc setBuffer:e->dspine_slab      offset:L[25].offset atIndex:7]; // gdn_reader.norm
            [enc setBuffer:e->b_dsp_gdn_og     offset:0 atIndex:8];
            [enc setBytes:wcfg length:sizeof(wcfg) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        enc_barrier(enc);

        if (n_splits > 1u) {
            [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
            [enc setBuffer:e->b_dsp_qsa_g    offset:0 atIndex:2];
            [enc setBuffer:e->b_dsp_qsa_o    offset:0 atIndex:3];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, MALM_DSPINE_B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            // Overlap GDN out_proj right here while splitk_reduce finishes!
            if (has_gdn) {
                dsp_enc_gemm_sg8(e, enc, L[26], e->b_dsp_gdn_og, 0, e->b_dsp_gdn_out, 0, 4096u, 2048u, MALM_DSPINE_B);
            }
            enc_barrier(enc);
            dsp_enc_gemm_sg8(e, enc, L[11], e->b_dsp_qsa_o, 0, e->b_dsp_ao, 0, 4096u, 2048u, MALM_DSPINE_B);
            enc_barrier(enc);
        } else {
            dsp_enc_gemm_sg8(e, enc, L[11], e->b_dsp_qsa_o, 0, e->b_dsp_ao, 0, 4096u, 2048u, MALM_DSPINE_B);
            if (has_gdn) {
                dsp_enc_gemm_sg8(e, enc, L[26], e->b_dsp_gdn_og, 0, e->b_dsp_gdn_out, 0, 4096u, 2048u, MALM_DSPINE_B);
            }
            enc_barrier(enc);
        }

        // LoRA o_adapt residual: ao += o_adapt_up @ SiLU(o_adapt_down @ ao)
        dsp_enc_gemm_sg8(e, enc, L[16], e->b_dsp_ao, 0, e->b_dsp_adapt_lat, 0, 2048u, 256u, MALM_DSPINE_B);
        enc_barrier(enc);
        dsp_enc_silu(e, enc, e->b_dsp_adapt_lat, MALM_DSPINE_B * 256u);
        enc_barrier(enc);
        dsp_enc_gemm_sg8(e, enc, L[17], e->b_dsp_adapt_lat, 0, e->b_dsp_adapt_out, 0, 256u, 2048u, MALM_DSPINE_B);
        enc_barrier(enc);
        dsp_enc_add_gate(e, enc, e->b_dsp_ao, 0, e->b_dsp_adapt_out, 0,
                         e->b_dsp_ao, 0, e->b_dsp_ao, 0, MALM_DSPINE_H, MALM_DSPINE_B, 4u);
        enc_barrier(enc);

        if (has_gdn) {
            dsp_enc_add_gate(e, enc, e->b_dsp_ao, 0, e->b_dsp_gdn_out, 0,
                             e->dspine_slab, L[21].offset, e->b_dsp_ao, 0, MALM_DSPINE_H, MALM_DSPINE_B, 0u);
            enc_barrier(enc);
        }

        // 4. DFlashConv2 Finish (attn_conv, phase=1) + residual -> b_dsp_h
        dsp_enc_dflash_conv2(e, enc, e->b_dsp_ao, e->b_dsp_conv_k, L[4], e->b_dsp_h, e->b_dsp_h, 1u);
        enc_barrier(enc);

        // 5. Pre-MLP QSP Bridge Hop (li == 3 -> hop 0, li == 4 -> hop 1)
        if (li >= 3u) {
            uint32_t hop = li - 3u;
            uint32_t hb  = 27u + hop * 7u;

            dsp_enc_rmsnorm(e, enc, e->b_dsp_h, 0, G[hb + 0u], e->b_dsp_br_hq, 0, MALM_DSPINE_H, 6u, 0u);
            enc_barrier(enc);
            dsp_enc_gemm_sg8(e, enc, G[hb + 1u], e->b_dsp_br_hq, 0, e->b_dsp_br_g, 0, 2048u, 384u, 6u);
            dsp_enc_gemm_sg8(e, enc, G[hb + 2u], e->b_dsp_br_hq, 0, e->b_dsp_br_d, 0, 2048u, 384u, 6u);
            enc_barrier(enc);
            dsp_enc_swiglu(e, enc, e->b_dsp_br_g, e->b_dsp_br_d, e->b_dsp_br_g, 6u * 384u);
            enc_barrier(enc);
            dsp_enc_gemm_sg8(e, enc, G[hb + 3u], e->b_dsp_br_g, 0, e->b_dsp_br_u, 0, 384u, 2048u, 6u);
            enc_barrier(enc);
            dsp_enc_add_gate(e, enc, e->b_dsp_br_hq, 0, e->b_dsp_br_u, 0,
                             e->dspine_slab, G[22].offset + (uint64_t)hop * sizeof(float),
                             e->b_dsp_br_hq, 0, MALM_DSPINE_H, 6u, 16u);
            enc_barrier(enc);

            // core_logits = h_q @ lm_core^T ([6, 8192] via gemm_q8_0_sg8)
            uint32_t lm_dims[4] = { 2048u, MALM_DSPINE_CORE_K, 6u, 0u };
            [enc setComputePipelineState:e->p_gemm_q8_0_sg8];
            [enc setBuffer:e->b_dsp_lm_core   offset:0 atIndex:0];
            [enc setBuffer:e->b_dsp_br_hq     offset:0 atIndex:1];
            [enc setBuffer:e->b_dsp_br_logits offset:0 atIndex:2];
            [enc setBytes:lm_dims length:sizeof(lm_dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(MALM_DSPINE_CORE_K / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            // Concurrently norm h (state_norms) -> br_sn!
            dsp_enc_rmsnorm(e, enc, e->b_dsp_h, 0, G[hb + 5u], e->b_dsp_br_sn, 0, MALM_DSPINE_H, MALM_DSPINE_B, 0u);
            enc_barrier(enc);

            uint32_t t16[4] = { MALM_DSPINE_CORE_K, hop, MALM_DSPINE_H, 0u };
            [enc setComputePipelineState:e->p_dsp_bridge_top16_gather];
            [enc setBuffer:e->b_dsp_br_logits offset:0 atIndex:0];
            [enc setBuffer:e->b_dsp_emb_core  offset:0 atIndex:1];
            [enc setBuffer:e->b_dsp_raw_e     offset:0 atIndex:2];
            [enc setBuffer:e->dspine_slab     offset:G[21].offset atIndex:3]; // bridge.raw_inv_temp
            [enc setBuffer:e->b_dsp_br_ein    offset:0 atIndex:4];
            [enc setBytes:t16 length:sizeof(t16) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(6, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            // Concurrently project pfx_q from br_sn!
            dsp_enc_gemm_sg8(e, enc, G[24], e->b_dsp_br_sn, 0, e->b_dsp_br_q, 0, 2048u, 512u, MALM_DSPINE_B);
            enc_barrier(enc);

            dsp_enc_rmsnorm(e, enc, e->b_dsp_br_ein, 0, G[hb + 4u], e->b_dsp_br_en, 0, MALM_DSPINE_H, MALM_DSPINE_B, 0u);
            enc_barrier(enc);
            dsp_enc_gemm_sg8(e, enc, G[25], e->b_dsp_br_en, 0, e->b_dsp_br_k, 0, 2048u, 512u, MALM_DSPINE_B);
            dsp_enc_gemm_sg8(e, enc, G[26], e->b_dsp_br_en, 0, e->b_dsp_br_v, 0, 2048u, 512u, MALM_DSPINE_B);
            enc_barrier(enc);

            uint32_t acfg[4] = { MALM_DSPINE_B, 0u, 0u, 0u };
            [enc setComputePipelineState:e->p_dsp_bridge_alibi_spine];
            [enc setBuffer:e->b_dsp_br_q    offset:0 atIndex:0];
            [enc setBuffer:e->b_dsp_br_k    offset:0 atIndex:1];
            [enc setBuffer:e->b_dsp_br_v    offset:0 atIndex:2];
            [enc setBuffer:e->b_dsp_br_u_sp offset:0 atIndex:3];
            [enc setBytes:acfg length:sizeof(acfg) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            enc_barrier(enc);

            dsp_enc_gemm_sg8(e, enc, G[hb + 6u], e->b_dsp_br_u_sp, 0, e->b_dsp_br_delta, 0, 512u, 2048u, MALM_DSPINE_B);
            enc_barrier(enc);

            uint32_t wbcfg[4] = { MALM_DSPINE_H, hop, 0u, 0u };
            [enc setComputePipelineState:e->p_dsp_bridge_rms_writeback];
            [enc setBuffer:e->b_dsp_h        offset:0 atIndex:0];
            [enc setBuffer:e->b_dsp_br_delta offset:0 atIndex:1];
            [enc setBuffer:e->dspine_slab    offset:G[23].offset atIndex:2]; // bridge.write_scales
            [enc setBytes:wbcfg length:sizeof(wbcfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(MALM_DSPINE_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);
        }

        // 6. Post-Attn Norm + DFlashConv2 MLP (mlp_conv)
        dsp_enc_rmsnorm(e, enc, e->b_dsp_h, 0, L[1], e->b_dsp_hn, 0, MALM_DSPINE_H, MALM_DSPINE_B, 0u);
        enc_barrier(enc);
        dsp_enc_gemm_sg8(e, enc, L[7], e->b_dsp_hn, 0, e->b_dsp_conv_k, 0, 2048u, 512u, MALM_DSPINE_B);
        enc_barrier(enc);
        dsp_enc_dflash_conv2(e, enc, e->b_dsp_hn, e->b_dsp_conv_k, L[6], e->b_dsp_h, e->b_dsp_hn_conv, 0u);
        enc_barrier(enc);

        dsp_enc_gemm_sg8(e, enc, L[18], e->b_dsp_hn_conv, 0, e->b_dsp_mlp_g, 0, 2048u, 6144u, MALM_DSPINE_B);
        dsp_enc_gemm_sg8(e, enc, L[19], e->b_dsp_hn_conv, 0, e->b_dsp_mlp_u, 0, 2048u, 6144u, MALM_DSPINE_B);
        enc_barrier(enc);
        dsp_enc_swiglu(e, enc, e->b_dsp_mlp_g, e->b_dsp_mlp_u, e->b_dsp_mlp_g, MALM_DSPINE_B * 6144u);
        enc_barrier(enc);
        dsp_enc_gemm_sg8(e, enc, L[20], e->b_dsp_mlp_g, 0, e->b_dsp_mlp_o, 0, 6144u, 2048u, MALM_DSPINE_B);
        enc_barrier(enc);
        dsp_enc_dflash_conv2(e, enc, e->b_dsp_mlp_o, e->b_dsp_conv_k, L[6], e->b_dsp_h, e->b_dsp_h, 1u);
        enc_barrier(enc);

        // 7. Next-Layer Context Injection & Norm (or Final Norm on li == 4)
        if (li + 1u < MALM_DSPINE_NUM_LAYERS) {
            const MalmTensorRef *Ln = &e->dspine_refs[MALM_DSPINE_GLOBAL_SLOTS + (li + 1u) * MALM_DSPINE_LAYER_STRIDE];
            if (valid) {
                dsp_enc_add_gate(e, enc, e->b_dsp_h, 0,
                                 e->b_dsp_ctx_delta, (uint64_t)(li + 1u) * MALM_DSPINE_H * sizeof(float),
                                 e->b_dsp_h, 0, e->b_dsp_h, 0, MALM_DSPINE_H, MALM_DSPINE_B, 2u | 4u);
                enc_barrier(enc);
            }
            dsp_enc_rmsnorm(e, enc, e->b_dsp_h, 0, Ln[0], e->b_dsp_hn, 0, MALM_DSPINE_H, MALM_DSPINE_B, 0u);
            enc_barrier(enc);
        } else {
            dsp_enc_rmsnorm(e, enc, e->b_dsp_h, 0, G[19], e->b_dsp_h_raw, 0, MALM_DSPINE_H, MALM_DSPINE_B, 0u);
            enc_barrier(enc);
        }
    }

    // --- Stage 4: Pass-1 Full-Vocab Top-1024 Shortlist (B = 7) ---
    if (e->use_certified_lm && e->b_draft_lm_qs && e->b_draft_lm_sc && e->p_gemm_q4_0_sg8) {
        uint32_t dims[4] = { MALM_DSPINE_H, MALM_FULL_VOCAB, MALM_DSPINE_B, 0u };
        [enc setComputePipelineState:e->p_gemm_q4_0_sg8];
        [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
        [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
        [enc setBuffer:e->b_dsp_h_raw   offset:0 atIndex:2];
        [enc setBuffer:e->b_logits      offset:0 atIndex:3];
        [enc setBytes:dims length:sizeof(dims) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((MALM_FULL_VOCAB + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_gemm_batch(e, enc, e->refs[4], e->b_dsp_h_raw, 0, e->b_logits, 0, MALM_DSPINE_H, MALM_FULL_VOCAB, MALM_DSPINE_B);
    }
    // Concurrently precompute h_tail[0..6] = RMSNorm(h_raw, tail_corrector.h_norm)!
    dsp_enc_rmsnorm(e, enc, e->b_dsp_h_raw, 0, G[41], e->b_dsp_h_tail, 0, MALM_DSPINE_H, MALM_DSPINE_B, 0u);
    enc_barrier(enc);

    uint32_t s1cfg[4] = { MALM_FULL_VOCAB, MALM_DSPINE_CAND_TILES, 0u, 0u };
    [enc setComputePipelineState:e->p_dsp_shortlist_stage1];
    [enc setBuffer:e->b_logits           offset:0 atIndex:0];
    [enc setBuffer:e->b_dsp_cand_tmp_val offset:0 atIndex:1];
    [enc setBuffer:e->b_dsp_cand_tmp_ids offset:0 atIndex:2];
    [enc setBytes:s1cfg length:sizeof(s1cfg) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(MALM_DSPINE_CAND_TILES, MALM_DSPINE_B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_barrier(enc);

    uint32_t s2cfg[4] = { MALM_DSPINE_CAND_TILES * 8u, MALM_DSPINE_CAND_K, 0u, 0u };
    [enc setComputePipelineState:e->p_dsp_shortlist_stage2];
    [enc setBuffer:e->b_dsp_cand_tmp_val offset:0 atIndex:0];
    [enc setBuffer:e->b_dsp_cand_tmp_ids offset:0 atIndex:1];
    [enc setBuffer:e->b_dsp_cand_ids     offset:0 atIndex:2];
    [enc setBytes:s2cfg length:sizeof(s2cfg) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(MALM_DSPINE_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
}

static void dspine2_encode_tail_step(
    MalmQwen4Engine *e,
    id<MTLComputeCommandEncoder> enc,
    uint32_t s,
    uint32_t tok_or_idx,
    uint32_t use_tok_buf,
    uint32_t do_gpu_argmax
) {
    const MalmTensorRef *G = e->dspine_refs;
    uint64_t h_off = (uint64_t)s * MALM_DSPINE_H * sizeof(float);

    // 1. Embed cur token || copy h_tail[s] -> eh_cat[0..2047]
    {
        uint32_t ecfg[4] = { tok_or_idx, use_tok_buf, 0u, MALM_DSPINE_H };
        [enc setComputePipelineState:e->p_dsp_embed_q5k_row];
        [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
        [enc setBuffer:e->b_dsp_tail_e    offset:0 atIndex:1];
        [enc setBuffer:e->b_dsp_anc_rms   offset:0 atIndex:2];
        [enc setBuffer:e->b_dsp_tail_toks offset:0 atIndex:3];
        [enc setBytes:ecfg length:sizeof(ecfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    dsp_enc_add_gate(e, enc, e->b_dsp_h_tail, h_off, e->b_dsp_h_tail, h_off,
                     e->b_dsp_h_tail, 0, e->b_dsp_eh_cat, 0, MALM_DSPINE_H, 1u, 8u | 4u);
    enc_barrier(enc);

    // RMSNorm(tail_e, tail_corrector.embed_norm) -> eh_cat[2048..4095]
    dsp_enc_rmsnorm(e, enc, e->b_dsp_tail_e, 0, G[42], e->b_dsp_eh_cat, MALM_DSPINE_H * 4u, MALM_DSPINE_H, 1u, 0u);
    enc_barrier(enc);

    // 2. SwiGLU Tail Corrector (Q4_K: 4096 -> 4096 -> 2048) + h_raw[s]
    encode_gemv(e, enc, G[43], e->b_dsp_eh_cat, 0, e->b_dsp_tail_g, 0, 4096u, 4096u);
    encode_gemv(e, enc, G[44], e->b_dsp_eh_cat, 0, e->b_dsp_tail_u, 0, 4096u, 4096u);
    enc_barrier(enc);
    dsp_enc_swiglu(e, enc, e->b_dsp_tail_g, e->b_dsp_tail_u, e->b_dsp_tail_g, 4096u);
    enc_barrier(enc);
    encode_gemv(e, enc, G[45], e->b_dsp_tail_g, 0, e->b_dsp_tail_x, 0, 4096u, 2048u);
    enc_barrier(enc);
    dsp_enc_add_gate(e, enc, e->b_dsp_h_raw, h_off, e->b_dsp_tail_x, 0,
                     e->b_dsp_tail_x, 0, e->b_dsp_tail_x, 0, MALM_DSPINE_H, 1u, 4u);
    enc_barrier(enc);

    // 3. Exact Q6_K Gather-Dot on 1024 candidates (< 10 us!)
    uint32_t dcfg[4] = { MALM_DSPINE_H, MALM_DSPINE_CAND_K, s, 0u };
    [enc setComputePipelineState:e->p_dsp_tail_q6k_gather_dot];
    [enc setBuffer:e->slabs[e->refs[4].slab_idx] offset:e->refs[4].offset atIndex:0];
    [enc setBuffer:e->b_dsp_tail_x      offset:0 atIndex:1];
    [enc setBuffer:e->b_dsp_cand_ids    offset:0 atIndex:2];
    [enc setBuffer:e->b_dsp_tail_scores offset:0 atIndex:3];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(MALM_DSPINE_CAND_K / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    enc_barrier(enc);

    if (do_gpu_argmax) {
        uint32_t mcfg[4] = { MALM_DSPINE_CAND_K, s, 0u, 0u };
        [enc setComputePipelineState:e->p_dsp_tail_argmax_conf];
        [enc setBuffer:e->b_dsp_tail_scores offset:0 atIndex:0];
        [enc setBuffer:e->b_dsp_cand_ids    offset:0 atIndex:1];
        [enc setBuffer:e->b_dsp_tail_toks   offset:0 atIndex:2];
        [enc setBuffer:e->b_dsp_tail_conf   offset:0 atIndex:3];
        [enc setBytes:mcfg length:sizeof(mcfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
    }
}

static int encode_dspine2_draft_round(
    MalmQwen4Engine *e,
    uint32_t anc_tok,
    uint32_t anc_pos,
    uint32_t max_draft,
    uint32_t do_sample,
    uint32_t *out_draft_toks,
    uint32_t draft_q_ids[MALM_MAX_SPEC_M][256],
    float    draft_q_probs[MALM_MAX_SPEC_M][256],
    uint32_t draft_q_keep[MALM_MAX_SPEC_M],
    float    draft_q_chosen_p[MALM_MAX_SPEC_M],
    uint32_t *out_k
) {
    if (!e || !e->has_dspine2 || max_draft == 0u || !out_draft_toks || !out_k) return 0;
    uint32_t n_draft = (max_draft > MALM_DSPINE_B) ? MALM_DSPINE_B : max_draft;
    const char *env_mk = getenv("MALM_DSPINE_MAX_K");
    if (env_mk) {
        int mk = atoi(env_mk);
        if (mk >= 1 && (uint32_t)mk < n_draft) n_draft = (uint32_t)mk;
    }
    uint32_t valid   = (anc_pos > 0u && e->dsp_taps_ready) ? 1u : 0u;

    if (!do_sample) {
        // Greedy: ENTIRE Stages 2 -> 3 -> 4 -> 5 (all K <= 7 tail steps) in 1 SINGLE MTLCommandBuffer!
        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        dspine2_encode_stages_2_to_4(e, enc, anc_tok, anc_pos, valid);
        for (uint32_t s = 0u; s < n_draft; ++s) {
            uint32_t tok_or_idx  = (s == 0u) ? anc_tok : (s - 1u);
            uint32_t use_tok_buf = (s == 0u) ? 0u : 1u;
            dspine2_encode_tail_step(e, enc, s, tok_or_idx, use_tok_buf, 1u);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "malm_qwen4: DSpine2 greedy draft CB error: %s\n", cb.error.localizedDescription.UTF8String);
            return 0;
        }

        float min_conf = 0.0f;
        const char *env_mc = getenv("MALM_DSPINE_MIN_CONF");
        if (env_mc) min_conf = (float)atof(env_mc);
        const uint32_t *draft_out = (const uint32_t *)e->b_dsp_tail_toks.contents;
        const float    *confs     = (const float *)e->b_dsp_tail_conf.contents;

        uint32_t K = 0u;
        for (uint32_t s = 0u; s < n_draft; ++s) {
            if (min_conf > 0.0f && s >= 1u && confs[s] < min_conf) break;
            out_draft_toks[s] = draft_out[s];
            K = s + 1u;
        }
        *out_k = K;
        return (K > 0u) ? 1 : 0;
    }

    // Stochastic sampling: Stages 2 -> 4 in 1 CB, then exact 1024-candidate Q6_K distribution per tail step!
    {
        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        dspine2_encode_stages_2_to_4(e, enc, anc_tok, anc_pos, valid);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "malm_qwen4: DSpine2 sampled backbone CB error: %s\n", cb.error.localizedDescription.UTF8String);
            return 0;
        }
    }

    float min_conf = 0.0f;
    const char *env_mc = getenv("MALM_DSPINE_MIN_CONF");
    if (env_mc) min_conf = (float)atof(env_mc);

    const uint32_t *all_cids = (const uint32_t *)e->b_dsp_cand_ids.contents;
    const float    *sc       = (const float *)e->b_dsp_tail_scores.contents;
    uint32_t cur_tok = anc_tok;
    uint32_t K = 0u;
    for (uint32_t s = 0u; s < n_draft; ++s) {
        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        dspine2_encode_tail_step(e, enc, s, cur_tok, 0u, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "malm_qwen4: DSpine2 sampled tail CB error: %s\n", cb.error.localizedDescription.UTF8String);
            break;
        }

        const uint32_t *cids = all_cids + (size_t)s * MALM_DSPINE_CAND_K;
        uint32_t local_ids[256];
        uint32_t keep = build_truncated_dist(e, sc, MALM_DSPINE_CAND_K, 0u, local_ids, draft_q_probs[s]);
        for (uint32_t j = 0u; j < keep; ++j) {
            draft_q_ids[s][j] = cids[local_ids[j]];
        }
        draft_q_keep[s] = keep;
        float qp = 0.0f;
        uint32_t tok = draw_from_dist(e, draft_q_ids[s], draft_q_probs[s], keep, &qp);
        draft_q_chosen_p[s] = qp;
        out_draft_toks[s]   = tok;
        cur_tok             = tok;
        K = s + 1u;
        if (min_conf > 0.0f && s >= 1u && qp < min_conf) break;
    }

    *out_k = K;
    return (K > 0u) ? 1 : 0;
}

#endif
