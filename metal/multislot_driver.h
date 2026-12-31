// ============================================================================
// Mode C1 Continuous Batching & Unified Paged KV Driver (S = 1..4)
// Included at the bottom of metal/qwen4_engine.m (matches dflash2_driver.h).
//
// Zero-overhead solo S=1 invariant:
//   - All 7 b_ms_* GPU buffers (~132.85 MiB total for 4 slots) are allocated
//     LAZILY inside malm_qwen4_multislot_ensure_ready() and released cleanly on
//     malm_qwen4_multislot_exit_to_solo() / idle set_resident(0) when 0 slots
//     are active.
//   - DFlash2 (-224 MiB) is shed BEFORE allocating multislot buffers / growing
//     the unified paged KV pool, keeping 32K 4-slot Mode C1 safely below 20.6 GiB
//     on 32 GB Apple Silicon while keeping CertLM + 82K narrow MTP draft fast!
// ============================================================================

#ifndef MALM_MULTISLOT_DRIVER_H
#define MALM_MULTISLOT_DRIVER_H

static inline size_t ms_gdn_s_slot_bytes(void) {
    return 30ULL * 32ULL * 128ULL * 128ULL * sizeof(uint16_t); // 30.0 MiB/slot
}

static inline size_t ms_gdn_cstate_slot_bytes(void) {
    return 30ULL * 3ULL * 8192ULL * sizeof(float); // 2.8125 MiB/slot
}

static inline size_t ms_ple_hist_slot_bytes(void) {
    return 9ULL * 8192ULL * sizeof(float); // 288 KiB/slot
}

static inline size_t ms_idx_k_raw_slot_bytes(void) {
    return 11ULL * (size_t)MALM_MS_IDX_RAW_SLOTS * 128ULL * sizeof(float); // 88 KiB/slot
}

static inline size_t ms_mtp_h_slot_bytes(void) {
    return 8192ULL * sizeof(float); // 32 KiB/slot
}

static inline uint32_t ms_max_logical_ctx(const MalmQwen4Engine *e) {
    if (!e) return 0u;
    uint32_t hard_cap = e->has_indexer
        ? (MALM_MS_MAX_PAGES_SLOT * MALM_MS_PAGE_TOKENS) // 65536
        : 2048u; // Without QSA indexer, keep n_vis <= 512 so topk512 uses exact dense path
    uint32_t lim = (e->max_ctx < hard_cap) ? e->max_ctx : hard_cap;
    return lim & ~MALM_MS_PAGE_MASK;
}

static uint32_t ms_active_slot_count(const MalmQwen4Engine *e) {
    if (!e || !e->ms_active) return 0u;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < MALM_MS_MAX_SLOTS; ++i) {
        if (e->ms_pool.slot_active[i]) cnt++;
    }
    return cnt;
}

static inline void ms_clear_slot_cpu(MalmSlotState *sl) {
    if (!sl) return;
    free(sl->tokens);
    memset(sl, 0, sizeof(*sl));
    sl->engram_prev[0] = -1;
    sl->engram_prev[1] = -1;
    sl->top_p = 1.0f;
    sl->top_k = 40u;
    sl->rng_state = 0xCAFEBABE12345678ULL;
}

static void ms_teardown_buffers(MalmQwen4Engine *e) {
    if (!e) return;
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            if (e->engine_rset) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
                id<MTLBuffer> drop[] = {
                    e->b_ms_page_table, e->b_ms_ple_hist, e->b_ms_gdn_cstate,
                    e->b_ms_gdn_S, e->b_ms_idx_k_raw, e->b_ms_mtp_h_pending,
                    e->b_ms_pool_items
                };
                int removed = 0;
                for (size_t i = 0; i < sizeof(drop) / sizeof(drop[0]); ++i) {
                    if (drop[i]) {
                        [rset removeAllocation:drop[i]];
                        removed = 1;
                    }
                }
                if (removed) [rset commit];
            }
        }
        e->b_ms_page_table    = nil;
        e->b_ms_ple_hist      = nil;
        e->b_ms_gdn_cstate    = nil;
        e->b_ms_gdn_S         = nil;
        e->b_ms_idx_k_raw     = nil;
        e->b_ms_mtp_h_pending = nil;
        e->b_ms_pool_items    = nil;
    }
    for (uint32_t i = 0u; i < MALM_MS_MAX_SLOTS; ++i) {
        ms_clear_slot_cpu(&e->ms_slots[i]);
    }
    memset(&e->ms_pool, 0, sizeof(e->ms_pool));
    e->ms_active = 0u;
    e->ms_post_cb_error = 0u;
}

static inline void ms_invalidate_solo_live_state(MalmQwen4Engine *e) {
    if (!e) return;
    e->live_len         = 0u;
    e->live_img_sig     = 0ULL;
    e->rope_pos_delta   = 0;
    e->mrope_active     = 0u;
    e->mtp_ready        = 0u;
    e->gdn_tape_pending = 0u;
    e->df_ring_len      = 0u;
    e->df_pend_count    = 0u;
    e->df_pend_pos0     = 0u;
    sync_draft_history_reset(e);
}

static void ms_force_reset_all(MalmQwen4Engine *e) {
    if (!e || !e->ms_active) return;
    (void)flush_pending_post_cb(e);
    ms_teardown_buffers(e);
    ms_invalidate_solo_live_state(e);
}

static inline void ms_sync_page_table(MalmQwen4Engine *e) {
    if (!e || !e->b_ms_page_table) return;
    malm_pkv_sync_table(&e->ms_pool, (uint32_t *)e->b_ms_page_table.contents);
}

// Flush deferred lazy GDN tapes for any active slots in `slot_mask` whose gdn_pend_cnt > 0.
static void ms_flush_pending_gdn_tapes(MalmQwen4Engine *e, uint32_t slot_mask) {
    if (!e || !e->ms_active) return;
    if (flush_pending_post_cb(e)) {
        for (uint32_t sid = 0u; sid < MALM_MS_MAX_SLOTS; ++sid) {
            if (e->ms_pool.slot_active[sid] && e->ms_slots[sid].active) {
                e->ms_slots[sid].corrupt = 1u;
            }
            e->ms_slots[sid].gdn_pend_cnt = 0u;
            e->ms_slots[sid].gdn_pend_row0 = 0u;
        }
        e->ms_post_cb_error = 1u;
        engine_reset_router_scratch(e);
        return;
    }

    uint32_t flush_sids[MALM_MS_MAX_SLOTS];
    uint32_t flush_cnts[MALM_MS_MAX_SLOTS];
    uint32_t flush_r0[MALM_MS_MAX_SLOTS];
    uint32_t nf = 0u;
    for (uint32_t sid = 0u; sid < MALM_MS_MAX_SLOTS; ++sid) {
        if ((slot_mask & (1u << sid)) == 0u) continue;
        if (e->ms_pool.slot_active[sid] && e->ms_slots[sid].gdn_pend_cnt > 0u) {
            flush_sids[nf] = sid;
            flush_cnts[nf] = e->ms_slots[sid].gdn_pend_cnt;
            flush_r0[nf]   = e->ms_slots[sid].gdn_pend_row0;
            nf++;
        }
    }
    if (nf == 0u) return;

    if (!e->queue || !e->p_gdn_recur_ms_bf16 || !e->b_ms_gdn_S ||
        !e->b_spec_qkv_conv_alt || !e->b_spec_beta_alpha_alt) {
        for (uint32_t i = 0u; i < nf; ++i) {
            e->ms_slots[flush_sids[i]].gdn_pend_cnt = 0u;
            e->ms_slots[flush_sids[i]].gdn_pend_row0 = 0u;
        }
        return;
    }

    MalmBatchMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.n_slots = nf;
    meta.mode    = 1u; // replay pend_B into BF16 b_ms_gdn_S with cnt == 0
    uint32_t prev_row0[4] = { 0u, 0u, 0u, 0u };
    for (uint32_t s = 0u; s < nf; ++s) {
        meta.slot_ids[s]  = flush_sids[s];
        meta.slot_cnt[s]  = 0u;
        meta.slot_pend[s] = flush_cnts[s];
        prev_row0[s]      = flush_r0[s];
    }

    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    uint32_t gdn_idx = 0u;
    for (uint32_t il = 0u; il < MALM_NUM_LAYERS; ++il) {
        if (((il + 1u) % 4u) == 0u) continue;
        const MalmTensorRef *L = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];
        uint64_t conv_off = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL * sizeof(float);
        uint64_t ba_off   = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL   * sizeof(float);
        meta.layer_idx    = gdn_idx;
        [enc setComputePipelineState:e->p_gdn_recur_ms_bf16];
        [enc setBuffer:e->b_spec_qkv_conv_alt   offset:conv_off atIndex:0];
        [enc setBuffer:e->b_spec_beta_alpha_alt offset:ba_off   atIndex:1];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
        [enc setBuffer:e->b_ms_gdn_S            offset:0        atIndex:4];
        [enc setBuffer:e->b_gdn_o               offset:0        atIndex:5];
        [enc setBytes:&meta length:sizeof(meta) atIndex:6];
        [enc setBuffer:e->b_spec_qkv_conv_alt   offset:conv_off atIndex:7];
        [enc setBuffer:e->b_spec_beta_alpha_alt offset:ba_off   atIndex:8];
        [enc setBytes:prev_row0 length:sizeof(prev_row0) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(4u, 32u, nf) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        gdn_idx++;
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    for (uint32_t i = 0u; i < nf; ++i) {
        e->ms_slots[flush_sids[i]].gdn_pend_cnt = 0u;
        e->ms_slots[flush_sids[i]].gdn_pend_row0 = 0u;
    }
    if (cb.error) {
        fprintf(stderr, "malm_multislot: flush_pending_gdn_tapes CB error: %s\n",
                cb.error.localizedDescription.UTF8String);
        for (uint32_t i = 0u; i < nf; ++i) {
            e->ms_slots[flush_sids[i]].corrupt = 1u;
        }
        e->ms_post_cb_error = 1u;
        e->last_cb_error = 1u;
        if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
        engine_reset_router_scratch(e);
    }
}

// ============================================================================
// CoW Partial Page Copy & Slot State Memory Helpers
// ============================================================================

static void ms_exec_page_copy(MalmQwen4Engine *e, const MalmPageCopyOp *op) {
    if (!e || !op || op->n_toks == 0u || op->src_phys_page == op->dst_phys_page) return;
    if (!malm_qwen4_kv_buffers_present(e)) return;

    uint32_t kv_cap = engine_kv_cap(e);
    uint32_t n_toks = (op->n_toks > MALM_MS_PAGE_TOKENS) ? MALM_MS_PAGE_TOKENS : op->n_toks;
    size_t kv_1l_stride = (size_t)kv_cap * 512ULL;
    size_t sc_1l_stride = (size_t)kv_cap * 32ULL;
    size_t src_kv_off   = (size_t)op->src_phys_page * MALM_MS_PAGE_TOKENS * 512ULL;
    size_t dst_kv_off   = (size_t)op->dst_phys_page * MALM_MS_PAGE_TOKENS * 512ULL;
    size_t copy_kv      = (size_t)n_toks * 512ULL;
    size_t src_sc_off   = (size_t)op->src_phys_page * MALM_MS_PAGE_TOKENS * 32ULL;
    size_t dst_sc_off   = (size_t)op->dst_phys_page * MALM_MS_PAGE_TOKENS * 32ULL;
    size_t copy_sc      = (size_t)n_toks * 32ULL;

    uint8_t *K  = (uint8_t *)e->b_K_cache.contents;
    uint8_t *V  = (uint8_t *)e->b_V_cache.contents;
    uint8_t *Ks = (uint8_t *)e->b_K_scales.contents;
    uint8_t *Vs = (uint8_t *)e->b_V_scales.contents;
    for (uint32_t l = 0u; l < 10u; ++l) {
        size_t kl = (size_t)l * kv_1l_stride;
        size_t sl = (size_t)l * sc_1l_stride;
        memcpy(K  + kl + dst_kv_off, K  + kl + src_kv_off, copy_kv);
        memcpy(V  + kl + dst_kv_off, V  + kl + src_kv_off, copy_kv);
        memcpy(Ks + sl + dst_sc_off, Ks + sl + src_sc_off, copy_sc);
        memcpy(Vs + sl + dst_sc_off, Vs + sl + src_sc_off, copy_sc);
    }

    memcpy((uint8_t *)e->b_mtp_K_cache.contents  + dst_kv_off, (const uint8_t *)e->b_mtp_K_cache.contents  + src_kv_off, copy_kv);
    memcpy((uint8_t *)e->b_mtp_V_cache.contents  + dst_kv_off, (const uint8_t *)e->b_mtp_V_cache.contents  + src_kv_off, copy_kv);
    memcpy((uint8_t *)e->b_mtp_K_scales.contents + dst_sc_off, (const uint8_t *)e->b_mtp_K_scales.contents + src_sc_off, copy_sc);
    memcpy((uint8_t *)e->b_mtp_V_scales.contents + dst_sc_off, (const uint8_t *)e->b_mtp_V_scales.contents + src_sc_off, copy_sc);

    uint32_t n_blks = n_toks >> 2;
    if (n_blks > 0u && e->has_indexer && e->b_idx_k_pool_cache) {
        size_t pl_1l_stride = (size_t)engine_idx_pool_blocks(kv_cap) * 128ULL * sizeof(uint16_t);
        size_t src_pl_off   = (size_t)op->src_phys_page * MALM_MS_PAGE_BLOCKS * 128ULL * sizeof(uint16_t);
        size_t dst_pl_off   = (size_t)op->dst_phys_page * MALM_MS_PAGE_BLOCKS * 128ULL * sizeof(uint16_t);
        size_t copy_pl      = (size_t)n_blks * 128ULL * sizeof(uint16_t);
        uint8_t *P = (uint8_t *)e->b_idx_k_pool_cache.contents;
        for (uint32_t l = 0u; l < 11u; ++l) {
            size_t pl = (size_t)l * pl_1l_stride;
            memcpy(P + pl + dst_pl_off, P + pl + src_pl_off, copy_pl);
        }
    }
}

static void ms_zero_slot_gpu_state(MalmQwen4Engine *e, uint32_t sid) {
    if (!e || sid >= MALM_MS_MAX_SLOTS) return;
    if (e->b_ms_gdn_S)         memset((uint8_t *)e->b_ms_gdn_S.contents         + (size_t)sid * ms_gdn_s_slot_bytes(),      0, ms_gdn_s_slot_bytes());
    if (e->b_ms_gdn_cstate)    memset((uint8_t *)e->b_ms_gdn_cstate.contents    + (size_t)sid * ms_gdn_cstate_slot_bytes(), 0, ms_gdn_cstate_slot_bytes());
    if (e->b_ms_ple_hist)      memset((uint8_t *)e->b_ms_ple_hist.contents      + (size_t)sid * ms_ple_hist_slot_bytes(),   0, ms_ple_hist_slot_bytes());
    if (e->b_ms_idx_k_raw)     memset((uint8_t *)e->b_ms_idx_k_raw.contents     + (size_t)sid * ms_idx_k_raw_slot_bytes(),  0, ms_idx_k_raw_slot_bytes());
    if (e->b_ms_mtp_h_pending) memset((uint8_t *)e->b_ms_mtp_h_pending.contents + (size_t)sid * ms_mtp_h_slot_bytes(),      0, ms_mtp_h_slot_bytes());
}

static void ms_copy_slot_gpu_state(MalmQwen4Engine *e, uint32_t dst_sid, uint32_t src_sid) {
    if (!e || dst_sid >= MALM_MS_MAX_SLOTS || src_sid >= MALM_MS_MAX_SLOTS || dst_sid == src_sid) return;
    if (e->b_ms_gdn_S) {
        size_t nb = ms_gdn_s_slot_bytes();
        memcpy((uint8_t *)e->b_ms_gdn_S.contents + (size_t)dst_sid * nb,
               (const uint8_t *)e->b_ms_gdn_S.contents + (size_t)src_sid * nb, nb);
    }
    if (e->b_ms_gdn_cstate) {
        size_t nb = ms_gdn_cstate_slot_bytes();
        memcpy((uint8_t *)e->b_ms_gdn_cstate.contents + (size_t)dst_sid * nb,
               (const uint8_t *)e->b_ms_gdn_cstate.contents + (size_t)src_sid * nb, nb);
    }
    if (e->b_ms_ple_hist) {
        size_t nb = ms_ple_hist_slot_bytes();
        memcpy((uint8_t *)e->b_ms_ple_hist.contents + (size_t)dst_sid * nb,
               (const uint8_t *)e->b_ms_ple_hist.contents + (size_t)src_sid * nb, nb);
    }
    if (e->b_ms_idx_k_raw) {
        size_t nb = ms_idx_k_raw_slot_bytes();
        memcpy((uint8_t *)e->b_ms_idx_k_raw.contents + (size_t)dst_sid * nb,
               (const uint8_t *)e->b_ms_idx_k_raw.contents + (size_t)src_sid * nb, nb);
    }
    if (e->b_ms_mtp_h_pending) {
        size_t nb = ms_mtp_h_slot_bytes();
        memcpy((uint8_t *)e->b_ms_mtp_h_pending.contents + (size_t)dst_sid * nb,
               (const uint8_t *)e->b_ms_mtp_h_pending.contents + (size_t)src_sid * nb, nb);
    }
}

static void ms_copy_idx_raw_slot_to_ring(MalmQwen4Engine *e, uint32_t sid, uint32_t up_to_pos) {
    if (!e || !e->has_indexer || !e->b_idx_k_raw_cache || !e->b_ms_idx_k_raw || up_to_pos == 0u) return;
    if (e->b_idx_k_raw_cache.length < 11ULL * (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float)) return;
    uint32_t n_copy = (up_to_pos < MALM_MS_IDX_RAW_SLOTS) ? up_to_pos : MALM_MS_IDX_RAW_SLOTS;
    uint32_t p0 = up_to_pos - n_copy;
    const float *src_base = (const float *)e->b_ms_idx_k_raw.contents + (size_t)sid * 11ULL * MALM_MS_IDX_RAW_SLOTS * 128ULL;
    float       *dst_base = (float *)e->b_idx_k_raw_cache.contents;
    for (uint32_t l = 0u; l < 11u; ++l) {
        const float *sl = src_base + (size_t)l * MALM_MS_IDX_RAW_SLOTS * 128ULL;
        float       *dl = dst_base + (size_t)l * MALM_IDX_RAW_RING * 128ULL;
        for (uint32_t p = p0; p < up_to_pos; ++p) {
            memcpy(dl + (size_t)(p & (MALM_IDX_RAW_RING - 1u)) * 128ULL,
                   sl + (size_t)(p & MALM_MS_IDX_RAW_MASK) * 128ULL,
                   128ULL * sizeof(float));
        }
    }
}

static void ms_copy_idx_raw_ring_to_slot(MalmQwen4Engine *e, uint32_t sid, uint32_t up_to_pos) {
    if (!e || !e->has_indexer || !e->b_idx_k_raw_cache || !e->b_ms_idx_k_raw || up_to_pos == 0u) return;
    if (e->b_idx_k_raw_cache.length < 11ULL * (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float)) return;
    uint32_t n_copy = (up_to_pos < MALM_MS_IDX_RAW_SLOTS) ? up_to_pos : MALM_MS_IDX_RAW_SLOTS;
    uint32_t p0 = up_to_pos - n_copy;
    const float *src_base = (const float *)e->b_idx_k_raw_cache.contents;
    float       *dst_base = (float *)e->b_ms_idx_k_raw.contents + (size_t)sid * 11ULL * MALM_MS_IDX_RAW_SLOTS * 128ULL;
    for (uint32_t l = 0u; l < 11u; ++l) {
        const float *sl = src_base + (size_t)l * MALM_IDX_RAW_RING * 128ULL;
        float       *dl = dst_base + (size_t)l * MALM_MS_IDX_RAW_SLOTS * 128ULL;
        for (uint32_t p = p0; p < up_to_pos; ++p) {
            memcpy(dl + (size_t)(p & MALM_MS_IDX_RAW_MASK) * 128ULL,
                   sl + (size_t)(p & (MALM_IDX_RAW_RING - 1u)) * 128ULL,
                   128ULL * sizeof(float));
        }
    }
}

// ============================================================================
// Per-Slot Sampling Helpers (Independent Temperature / Top-P / Top-K / RNG)
// ============================================================================

static uint32_t ms_argmax_f32(const float *logits, uint32_t vocab) {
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

static uint32_t ms_build_truncated_dist_slot(
    const MalmSlotState *slot,
    const float *logits,
    uint32_t vocab,
    uint32_t n_base,
    uint32_t spec_base,
    uint32_t out_ids[256],
    float out_probs[256]
) {
    uint32_t k = (slot->top_k > 0u && slot->top_k < vocab) ? slot->top_k : 256u;
    if (k > 256u) k = 256u;
    if (k > vocab) k = vocab;
    ScoreIdx top[256];
    for (uint32_t i = 0u; i < k; ++i) { top[i].score = -INFINITY; top[i].blk = 0u; }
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
    float inv_t = 1.0f / slot->temperature;
    float max_l = top[0].score;
    float sum = 0.0f;
#pragma clang loop vectorize(disable)
    for (uint32_t j = 0u; j < k; ++j) {
        float v = expf((top[j].score - max_l) * inv_t);
        out_probs[j] = isfinite(v) ? v : 0.0f;
        sum += out_probs[j];
    }
    if (!(sum > 0.0f) || !isfinite(sum)) {
        uint32_t tid0 = top[0].blk;
        if (n_base < vocab && tid0 >= n_base) {
            tid0 = spec_base + (tid0 - n_base);
        }
        out_ids[0] = tid0;
        out_probs[0] = 1.0f;
        return 1u;
    }
    float inv_s = 1.0f / sum;
    float cum = 0.0f;
    float p_cut = (slot->top_p >= 0.0f && slot->top_p < 1.0f) ? slot->top_p : 1.0f;
    uint32_t keep = 0u;
    for (uint32_t j = 0u; j < k; ++j) {
        out_probs[j] *= inv_s;
        uint32_t tid = top[j].blk;
        if (n_base < vocab && tid >= n_base) {
            tid = spec_base + (tid - n_base);
        }
        out_ids[j] = tid;
        cum += out_probs[j];
        keep = j + 1u;
        if (cum >= p_cut) break;
    }
    float inv_cum = (cum > 0.0f && isfinite(cum)) ? (1.0f / cum) : 1.0f;
    for (uint32_t j = 0u; j < keep; ++j) out_probs[j] *= inv_cum;
    return keep;
}

static uint32_t ms_draw_from_dist_slot(
    MalmSlotState *slot,
    const uint32_t *ids,
    const float *probs,
    uint32_t n,
    float *prob_out
) {
    if (!ids || !probs || n == 0u) {
        if (prob_out) *prob_out = 0.0f;
        return 0u;
    }
    float target = (float)rng_uniform01(&slot->rng_state);
    float acc = 0.0f;
    uint32_t last_pos = 0u;
    int has_pos = 0;
    for (uint32_t i = 0u; i < n; ++i) {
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

static uint32_t ms_sample_from_logits_slot(MalmSlotState *slot, const float *logits, uint32_t vocab) {
    if (!(slot->temperature > 0.0f)) {
        return ms_argmax_f32(logits, vocab);
    }
    uint32_t ids[256];
    float probs[256];
    uint32_t keep = ms_build_truncated_dist_slot(slot, logits, vocab, vocab, vocab, ids, probs);
    return ms_draw_from_dist_slot(slot, ids, probs, keep, NULL);
}

// ============================================================================
// Paged Slot <-> RAM/NVMe Prefix Cache Helpers
// ============================================================================

static void ms_restore_prefix_state_only(MalmQwen4Engine *e, uint32_t sid, const MalmPrefixSlot *src) {
    if (!e || !src || sid >= MALM_MS_MAX_SLOTS) return;
    size_t s_nb   = ms_gdn_s_slot_bytes();
    size_t cs_nb  = ms_gdn_cstate_slot_bytes();
    size_t ple_nb = ms_ple_hist_slot_bytes();
    size_t mtp_nb = ms_mtp_h_slot_bytes();

    if (e->b_ms_gdn_S && src->gdn_S)
        memcpy((uint8_t *)e->b_ms_gdn_S.contents + (size_t)sid * s_nb, src->gdn_S, s_nb);
    if (e->b_ms_gdn_cstate && src->gdn_cstate)
        memcpy((uint8_t *)e->b_ms_gdn_cstate.contents + (size_t)sid * cs_nb, src->gdn_cstate, cs_nb);
    if (e->b_ms_ple_hist && src->ple_hist)
        memcpy((uint8_t *)e->b_ms_ple_hist.contents + (size_t)sid * ple_nb, src->ple_hist, ple_nb);
    if (e->b_ms_mtp_h_pending && src->mtp_h_pending)
        memcpy((uint8_t *)e->b_ms_mtp_h_pending.contents + (size_t)sid * mtp_nb, src->mtp_h_pending, mtp_nb);

    if (e->b_ms_idx_k_raw) {
        size_t raw_nb = ms_idx_k_raw_slot_bytes();
        uint8_t *dst_slot = (uint8_t *)e->b_ms_idx_k_raw.contents + (size_t)sid * raw_nb;
        memset(dst_slot, 0, raw_nb);
        uint32_t raw_rem = src->len & 3u;
        if (src->idx_k_raw && raw_rem > 0u) {
            size_t raw_slot_s = 3ULL * 128ULL * sizeof(float);
            for (uint32_t l = 0u; l < 11u; ++l) {
                const float *src_l = (const float *)((const uint8_t *)src->idx_k_raw + (size_t)l * raw_slot_s);
                float *dst_l = (float *)dst_slot + (size_t)l * MALM_MS_IDX_RAW_SLOTS * 128ULL;
                for (uint32_t k = 0u; k < raw_rem; ++k) {
                    uint32_t p = src->len - raw_rem + k;
                    memcpy(dst_l + (size_t)(p & MALM_MS_IDX_RAW_MASK) * 128ULL,
                           src_l + (size_t)k * 128ULL,
                           128ULL * sizeof(float));
                }
            }
        }
    }

    MalmSlotState *sl = &e->ms_slots[sid];
    sl->engram_prev[0] = src->engram[0];
    sl->engram_prev[1] = src->engram[1];
    sl->mtp_ready      = src->mtp_ready;
    sl->gdn_pend_cnt   = 0u;
    sl->gdn_pend_row0  = 0u;
}

static void ms_scatter_prefix_kv_to_slot(MalmQwen4Engine *e, uint32_t sid, const MalmPrefixSlot *src) {
    if (!e || !src || sid >= MALM_MS_MAX_SLOTS || src->len == 0u) return;
    if (!malm_qwen4_kv_buffers_present(e)) return;

    uint32_t kv_cap = engine_kv_cap(e);
    size_t kv_stride = (size_t)kv_cap * 512ULL;
    size_t sc_stride = (size_t)kv_cap * 32ULL;
    size_t pl_stride = (size_t)engine_idx_pool_blocks(kv_cap) * 128ULL * sizeof(uint16_t);
    uint32_t n_pages = malm_pkv_pages_for_toks(src->len);

    uint8_t *dstK   = (uint8_t *)e->b_K_cache.contents;
    uint8_t *dstV   = (uint8_t *)e->b_V_cache.contents;
    uint8_t *dstKs  = (uint8_t *)e->b_K_scales.contents;
    uint8_t *dstVs  = (uint8_t *)e->b_V_scales.contents;
    uint8_t *dstmK  = (uint8_t *)e->b_mtp_K_cache.contents;
    uint8_t *dstmV  = (uint8_t *)e->b_mtp_V_cache.contents;
    uint8_t *dstmKs = (uint8_t *)e->b_mtp_K_scales.contents;
    uint8_t *dstmVs = (uint8_t *)e->b_mtp_V_scales.contents;
    uint8_t *dstP   = (e->has_indexer && e->b_idx_k_pool_cache) ? (uint8_t *)e->b_idx_k_pool_cache.contents : NULL;

    for (uint32_t lp = 0u; lp < n_pages; ++lp) {
        uint32_t pp = e->ms_pool.slot_pages[sid][lp];
        uint32_t l_tok0 = lp << MALM_MS_PAGE_SHIFT;
        uint32_t rem = src->len - l_tok0;
        uint32_t pt = (rem > MALM_MS_PAGE_TOKENS) ? MALM_MS_PAGE_TOKENS : rem;
        size_t src_kv_off = (size_t)l_tok0 * 512ULL;
        size_t dst_kv_off = (size_t)pp * MALM_MS_PAGE_TOKENS * 512ULL;
        size_t kv_bytes   = (size_t)pt * 512ULL;
        size_t src_sc_off = (size_t)l_tok0 * 32ULL;
        size_t dst_sc_off = (size_t)pp * MALM_MS_PAGE_TOKENS * 32ULL;
        size_t sc_bytes   = (size_t)pt * 32ULL;

        for (uint32_t l = 0u; l < 10u; ++l) {
            memcpy(dstK + (size_t)l * kv_stride + dst_kv_off, (const uint8_t *)src->K_cache[l] + src_kv_off, kv_bytes);
            memcpy(dstV + (size_t)l * kv_stride + dst_kv_off, (const uint8_t *)src->V_cache[l] + src_kv_off, kv_bytes);
            if (src->K_scales[l] && src->V_scales[l]) {
                memcpy(dstKs + (size_t)l * sc_stride + dst_sc_off, (const uint8_t *)src->K_scales[l] + src_sc_off, sc_bytes);
                memcpy(dstVs + (size_t)l * sc_stride + dst_sc_off, (const uint8_t *)src->V_scales[l] + src_sc_off, sc_bytes);
            }
        }
        if (src->mtp_K_cache && src->mtp_V_cache) {
            memcpy(dstmK + dst_kv_off, (const uint8_t *)src->mtp_K_cache + src_kv_off, kv_bytes);
            memcpy(dstmV + dst_kv_off, (const uint8_t *)src->mtp_V_cache + src_kv_off, kv_bytes);
        }
        if (src->mtp_K_scales && src->mtp_V_scales) {
            memcpy(dstmKs + dst_sc_off, (const uint8_t *)src->mtp_K_scales + src_sc_off, sc_bytes);
            memcpy(dstmVs + dst_sc_off, (const uint8_t *)src->mtp_V_scales + src_sc_off, sc_bytes);
        }
        uint32_t pb = pt >> 2;
        if (dstP && pb > 0u && src->idx_k_pool[0]) {
            size_t src_pl_off = (size_t)(lp << MALM_MS_PAGE_BLK_SHIFT) * 128ULL * sizeof(uint16_t);
            size_t dst_pl_off = (size_t)(pp << MALM_MS_PAGE_BLK_SHIFT) * 128ULL * sizeof(uint16_t);
            size_t pl_bytes   = (size_t)pb * 128ULL * sizeof(uint16_t);
            for (uint32_t l = 0u; l < 11u; ++l) {
                if (src->idx_k_pool[l]) {
                    memcpy(dstP + (size_t)l * pl_stride + dst_pl_off,
                           (const uint8_t *)src->idx_k_pool[l] + src_pl_off, pl_bytes);
                }
            }
        }
    }
}

static void ms_save_slot_to_prefix_cache(MalmQwen4Engine *e, uint32_t sid, uint32_t is_sys_anchor) {
    if (!e || !e->ms_active || sid >= MALM_MS_MAX_SLOTS || !e->ms_pool.slot_active[sid]) return;
    MalmSlotState *sl = &e->ms_slots[sid];
    if (!sl->tokens || sl->len < 64u || sl->len > e->max_ctx || e->last_cb_error) return;
    if (!malm_qwen4_kv_buffers_present(e)) return;

    ms_flush_pending_gdn_tapes(e, 1u << sid);
    if (e->last_cb_error) return;

    uint32_t len = sl->len;
    // Exact dedup against existing RAM slots
    for (uint32_t i = 0u; i < MALM_PREFIX_SLOTS; ++i) {
        MalmPrefixSlot *s = &e->prefix_slots[i];
        if (s->len == len && s->img_sig == 0ULL && s->rope_pos_delta == 0 &&
            s->tokens && memcmp(s->tokens, sl->tokens, (size_t)len * sizeof(uint32_t)) == 0) {
            s->last_used = ++e->prefix_lru_tick;
            if (is_sys_anchor && !s->is_sys_anchor) {
                s->is_sys_anchor = 1u;
                if (e->disk_cache) (void)malm_disk_cache_save_async(e->disk_cache, s);
            }
            return;
        }
    }

    size_t S_bytes    = ms_gdn_s_slot_bytes();
    size_t cs_bytes   = ms_gdn_cstate_slot_bytes();
    size_t ple_bytes  = ms_ple_hist_slot_bytes();
    size_t mtp_bytes  = ms_mtp_h_slot_bytes();
    uint32_t has_idx  = (e->has_indexer && e->max_ctx > 2051u && e->b_idx_k_pool_cache != nil) ? 1u : 0u;
    uint32_t raw_rem  = has_idx ? (len & 3u) : 0u;
    uint32_t kv_cap   = engine_kv_cap(e);
    size_t kv_tok_sz  = 512ULL;
    size_t sc_tok_sz  = 32ULL;
    size_t kv_stride  = (size_t)kv_cap * kv_tok_sz;
    size_t sc_stride  = (size_t)kv_cap * sc_tok_sz;
    size_t pl_stride  = (size_t)engine_idx_pool_blocks(kv_cap) * 128ULL * sizeof(uint16_t);
    size_t raw_slot_s = 3ULL * 128ULL * sizeof(float);

    size_t max_bytes = malm_prefix_max_bytes_limit();
    uint32_t new_cap = prefix_round_cap(len);
    size_t tok_cap_bytes = (size_t)new_cap * sizeof(uint32_t);
    size_t kv_cap_1l     = (size_t)new_cap * kv_tok_sz;
    size_t sc_cap_1l     = (size_t)new_cap * sc_tok_sz;
    size_t idx_pl_cap_1l = has_idx ? ((size_t)(new_cap >> 2) * 128ULL * sizeof(uint16_t)) : 0ULL;
    size_t need_bytes = tok_cap_bytes + S_bytes + cs_bytes + ple_bytes + mtp_bytes +
                        22ULL * (kv_cap_1l + sc_cap_1l) +
                        (has_idx ? (11ULL * raw_slot_s + 11ULL * idx_pl_cap_1l) : 0ULL);
    if (need_bytes > max_bytes) return;

    int32_t target = find_lru_victim_slot(e, 1u, -1);
    if (target < 0) target = find_lru_victim_slot(e, 0u, -1);
    if (target < 0) return;

    evict_slot(e, (uint32_t)target);
    if (!prefix_evict_until_fits(e, need_bytes, max_bytes, is_sys_anchor, target, -1)) {
        return;
    }

    MalmPrefixSlot *dst = &e->prefix_slots[target];
    int ok = 1;
    dst->tokens        = (uint32_t *)malloc(tok_cap_bytes);
    dst->gdn_S         = malloc(S_bytes);
    dst->gdn_cstate    = malloc(cs_bytes);
    dst->ple_hist      = malloc(ple_bytes);
    dst->mtp_h_pending = malloc(mtp_bytes);
    dst->mtp_K_cache   = malloc(kv_cap_1l);
    dst->mtp_V_cache   = malloc(kv_cap_1l);
    dst->mtp_K_scales  = malloc(sc_cap_1l);
    dst->mtp_V_scales  = malloc(sc_cap_1l);
    if (!dst->tokens || !dst->gdn_S || !dst->gdn_cstate || !dst->ple_hist || !dst->mtp_h_pending ||
        !dst->mtp_K_cache || !dst->mtp_V_cache || !dst->mtp_K_scales || !dst->mtp_V_scales) {
        ok = 0;
    }
    for (uint32_t l = 0u; ok && l < 10u; ++l) {
        dst->K_cache[l]  = malloc(kv_cap_1l);
        dst->V_cache[l]  = malloc(kv_cap_1l);
        dst->K_scales[l] = malloc(sc_cap_1l);
        dst->V_scales[l] = malloc(sc_cap_1l);
        if (!dst->K_cache[l] || !dst->V_cache[l] || !dst->K_scales[l] || !dst->V_scales[l]) ok = 0;
    }
    if (ok && has_idx) {
        dst->idx_k_raw = calloc(1u, 11ULL * raw_slot_s);
        if (!dst->idx_k_raw) ok = 0;
        for (uint32_t l = 0u; ok && l < 11u; ++l) {
            dst->idx_k_pool[l] = malloc(idx_pl_cap_1l);
            if (!dst->idx_k_pool[l]) ok = 0;
        }
    }
    if (!ok) {
        free_prefix_slot(dst);
        return;
    }

    memcpy(dst->tokens, sl->tokens, (size_t)len * sizeof(uint32_t));
    memcpy(dst->gdn_S,         (const uint8_t *)e->b_ms_gdn_S.contents         + (size_t)sid * S_bytes,   S_bytes);
    memcpy(dst->gdn_cstate,    (const uint8_t *)e->b_ms_gdn_cstate.contents    + (size_t)sid * cs_bytes,  cs_bytes);
    memcpy(dst->ple_hist,      (const uint8_t *)e->b_ms_ple_hist.contents      + (size_t)sid * ple_bytes, ple_bytes);
    memcpy(dst->mtp_h_pending, (const uint8_t *)e->b_ms_mtp_h_pending.contents + (size_t)sid * mtp_bytes, mtp_bytes);
    dst->engram[0] = sl->engram_prev[0];
    dst->engram[1] = sl->engram_prev[1];

    const uint8_t *srcK   = (const uint8_t *)e->b_K_cache.contents;
    const uint8_t *srcV   = (const uint8_t *)e->b_V_cache.contents;
    const uint8_t *srcKs  = (const uint8_t *)e->b_K_scales.contents;
    const uint8_t *srcVs  = (const uint8_t *)e->b_V_scales.contents;
    const uint8_t *srcmK  = (const uint8_t *)e->b_mtp_K_cache.contents;
    const uint8_t *srcmV  = (const uint8_t *)e->b_mtp_V_cache.contents;
    const uint8_t *srcmKs = (const uint8_t *)e->b_mtp_K_scales.contents;
    const uint8_t *srcmVs = (const uint8_t *)e->b_mtp_V_scales.contents;
    const uint8_t *srcP   = has_idx ? (const uint8_t *)e->b_idx_k_pool_cache.contents : NULL;

    uint32_t n_pages = malm_pkv_pages_for_toks(len);
    size_t copied_kv = 0ULL;
    for (uint32_t lp = 0u; lp < n_pages; ++lp) {
        uint32_t pp = e->ms_pool.slot_pages[sid][lp];
        uint32_t l_tok0 = lp << MALM_MS_PAGE_SHIFT;
        uint32_t rem = len - l_tok0;
        uint32_t pt = (rem > MALM_MS_PAGE_TOKENS) ? MALM_MS_PAGE_TOKENS : rem;
        size_t dst_kv_off = (size_t)l_tok0 * kv_tok_sz;
        size_t src_kv_off = (size_t)pp * MALM_MS_PAGE_TOKENS * kv_tok_sz;
        size_t kv_bytes   = (size_t)pt * kv_tok_sz;
        size_t dst_sc_off = (size_t)l_tok0 * sc_tok_sz;
        size_t src_sc_off = (size_t)pp * MALM_MS_PAGE_TOKENS * sc_tok_sz;
        size_t sc_bytes   = (size_t)pt * sc_tok_sz;

        for (uint32_t l = 0u; l < 10u; ++l) {
            memcpy((uint8_t *)dst->K_cache[l]  + dst_kv_off, srcK  + (size_t)l * kv_stride + src_kv_off, kv_bytes);
            memcpy((uint8_t *)dst->V_cache[l]  + dst_kv_off, srcV  + (size_t)l * kv_stride + src_kv_off, kv_bytes);
            memcpy((uint8_t *)dst->K_scales[l] + dst_sc_off, srcKs + (size_t)l * sc_stride + src_sc_off, sc_bytes);
            memcpy((uint8_t *)dst->V_scales[l] + dst_sc_off, srcVs + (size_t)l * sc_stride + src_sc_off, sc_bytes);
        }
        memcpy((uint8_t *)dst->mtp_K_cache  + dst_kv_off, srcmK  + src_kv_off, kv_bytes);
        memcpy((uint8_t *)dst->mtp_V_cache  + dst_kv_off, srcmV  + src_kv_off, kv_bytes);
        memcpy((uint8_t *)dst->mtp_K_scales + dst_sc_off, srcmKs + src_sc_off, sc_bytes);
        memcpy((uint8_t *)dst->mtp_V_scales + dst_sc_off, srcmVs + src_sc_off, sc_bytes);
        copied_kv += 22ULL * (kv_bytes + sc_bytes);

        uint32_t pb = pt >> 2;
        if (has_idx && pb > 0u) {
            size_t dst_pl_off = (size_t)(lp << MALM_MS_PAGE_BLK_SHIFT) * 128ULL * sizeof(uint16_t);
            size_t src_pl_off = (size_t)(pp << MALM_MS_PAGE_BLK_SHIFT) * 128ULL * sizeof(uint16_t);
            size_t pl_bytes   = (size_t)pb * 128ULL * sizeof(uint16_t);
            for (uint32_t l = 0u; l < 11u; ++l) {
                memcpy((uint8_t *)dst->idx_k_pool[l] + dst_pl_off, srcP + (size_t)l * pl_stride + src_pl_off, pl_bytes);
            }
            copied_kv += 11ULL * pl_bytes;
        }
    }

    if (has_idx && raw_rem > 0u && e->b_ms_idx_k_raw) {
        const float *raw_slot = (const float *)e->b_ms_idx_k_raw.contents + (size_t)sid * 11ULL * MALM_MS_IDX_RAW_SLOTS * 128ULL;
        for (uint32_t l = 0u; l < 11u; ++l) {
            const float *sl_r = raw_slot + (size_t)l * MALM_MS_IDX_RAW_SLOTS * 128ULL;
            float *dl_r = (float *)((uint8_t *)dst->idx_k_raw + (size_t)l * raw_slot_s);
            for (uint32_t k = 0u; k < raw_rem; ++k) {
                uint32_t p = len - raw_rem + k;
                memcpy(dl_r + (size_t)k * 128ULL,
                       sl_r + (size_t)(p & MALM_MS_IDX_RAW_MASK) * 128ULL,
                       128ULL * sizeof(float));
            }
        }
    }

    dst->len            = len;
    dst->cap            = new_cap;
    dst->mtp_ready      = sl->mtp_ready;
    dst->rope_pos_delta = 0;
    dst->img_sig        = 0ULL;
    dst->df_valid       = 0u;
    dst->is_sys_anchor  = is_sys_anchor;
    dst->last_used      = ++e->prefix_lru_tick;
    dst->bytes_used     = need_bytes;
    e->prefix_cache_bytes += need_bytes;
    e->prefix_kv_bytes_copied += copied_kv;
    sync_prefix_ram_stats(e);
    if (e->disk_cache && (dst->is_sys_anchor || dst->len >= 2048u)) {
        (void)malm_disk_cache_save_async(e->disk_cache, dst);
    }
}

// ============================================================================
// Multislot GPU Compute Encoders (Paged Chunk Prefill + Unified Mode C1 Verify)
// ============================================================================

static void ms_encode_qsa_attention(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    uint32_t qsa_idx,
    __unsafe_unretained id<MTLBuffer> K_cache,
    __unsafe_unretained id<MTLBuffer> V_cache,
    __unsafe_unretained id<MTLBuffer> K_scales,
    __unsafe_unretained id<MTLBuffer> V_scales,
    uint64_t kv_layer_off,
    uint64_t sc_layer_off,
    const MalmBatchMeta *meta,
    uint32_t any_sparse,
    uint32_t max_n_vis,
    uint32_t max_seq,
    uint32_t is_prefill_chunk
) {
    uint32_t B = meta->B;
    if (any_sparse && e->has_indexer && max_n_vis > 0u) {
        uint64_t k_pool_off = (uint64_t)qsa_idx * (uint64_t)meta->idx_pool_stride_blks * 128ULL * sizeof(uint16_t);
        [enc setComputePipelineState:e->p_qsa_idx_score_ms];
        [enc setBuffer:e->b_idx_q_rot        offset:0 atIndex:0];
        [enc setBuffer:e->b_idx_k_pool_cache offset:k_pool_off atIndex:1];
        [enc setBuffer:e->b_idx_scores       offset:0 atIndex:2];
        [enc setBuffer:e->b_ms_page_table    offset:0 atIndex:3];
        [enc setBytes:meta length:sizeof(*meta) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((max_n_vis + 7u) / 8u, B, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        enc_barrier(enc);
    }

    // Always run qsa_indexer_topk512_multislot: for n_vis <= 512 it emits exact dense physical token
    // indices [0..pos] without reading scores; for n_vis > 512 it selects exact Top-512 physical IDs!
    [enc setComputePipelineState:e->p_qsa_idx_topk512_ms];
    [enc setBuffer:e->b_idx_scores    offset:0 atIndex:0];
    [enc setBuffer:e->b_idx_sel_pos   offset:0 atIndex:1];
    [enc setBuffer:e->b_idx_sel_len   offset:0 atIndex:2];
    [enc setBuffer:e->b_ms_page_table offset:0 atIndex:3];
    [enc setBytes:meta length:sizeof(*meta) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_barrier(enc);

    // Unmodified sparse GQA-8 attention kernels operate directly on translated physical sel_pos!
    if (is_prefill_chunk && B >= 32u && e->p_qsa_attn_sparse_gqa8_mma_q8) {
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
        [enc dispatchThreadgroups:MTLSizeMake(2u, B, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        enc_barrier(enc);
        return;
    }

    // Lossless Shared-KV Multi-Row Apple8 MMA verify on deduplicated physical union!
    // Collapses 4x-8x redundant KV DRAM reads across speculative rows & CoW-shared sibling pages
    // using zero extra Metal RAM (reuses the same b_idx_sel_pos scratch sub-ranges as solo verify).
    if (!is_prefill_chunk && B >= 2u && B <= 8u &&
        (any_sparse || (B >= 4u && max_seq >= 256u)) &&
        meta->kv_stride_toks <= 65536u &&
        e->p_qsa_idx_union_ms && e->p_qsa_attn_sparse_verify_sh_sk_q8 && e->p_qsa_attn_splitk_red) {
        const uint64_t u_pos_off  = 8ULL  * MALM_QSA_MAX_SEL * sizeof(uint32_t);
        const uint64_t u_mask_off = 16ULL * MALM_QSA_MAX_SEL * sizeof(uint32_t);
        const uint64_t u_len_off  = 20ULL * MALM_QSA_MAX_SEL * sizeof(uint32_t);

        uint32_t uparams[4] = { B, meta->kv_stride_toks >> 2, 0u, 0u };
        [enc setComputePipelineState:e->p_qsa_idx_union_ms];
        [enc setBuffer:e->b_idx_sel_pos offset:0          atIndex:0];
        [enc setBuffer:e->b_idx_sel_len offset:0          atIndex:1];
        [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:2];
        [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:3];
        [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:4];
        [enc setBytes:uparams length:sizeof(uparams) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        const uint32_t n_splits = (any_sparse || max_seq >= 1024u) ? 16u : 8u;
        MalmSharedVerifyParams svp;
        memset(&svp, 0, sizeof(svp));
        svp.B        = B;
        svp.pos0     = 0u;
        svp.n_splits = n_splits;
        svp.flags    = 5u; // use_union_mask (1) | tail_in_shared (4)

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
        [enc dispatchThreadgroups:MTLSizeMake(2u, 1u, n_splits) threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
        [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
        [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
        [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16u, B, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        enc_barrier(enc);
        return;
    }

    uint32_t eff_seq = (max_seq > 2051u) ? 2051u : max_seq;
    uint32_t n_splits = qsa_gqa8_splitk_count(B, eff_seq);
    if (n_splits && e->p_qsa_attn_sparse_gqa8_sk_q8 && e->p_qsa_attn_splitk_red) {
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
        [enc dispatchThreadgroups:MTLSizeMake(2u, B, n_splits) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
        [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
        [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
        [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16u, B, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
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
        [enc dispatchThreadgroups:MTLSizeMake(2u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);
    }
}

static void ms_encode_layer_body(
    __unsafe_unretained MalmQwen4Engine *e,
    __unsafe_unretained id<MTLComputeCommandEncoder> enc,
    uint32_t il,
    uint32_t gdn_idx,
    uint32_t qsa_idx,
    const MalmBatchMeta *base_meta,
    const uint32_t prev_row0[4],
    uint32_t n_pool_items,
    uint32_t any_sparse,
    uint32_t max_n_vis,
    uint32_t max_seq,
    uint32_t attn_norm_already_done,
    uint32_t fuse_next_norm,
    MalmTensorRef next_norm_ref,
    uint32_t save_spec_replay
) {
    const MalmTensorRef *L = &e->refs[MALM_GLOBAL_SLOTS + il * MALM_LAYER_STRIDE];
    uint32_t B = base_meta->B;
    MalmBatchMeta meta = *base_meta;

    if (attn_norm_already_done) encode_hc_mix_batch_after_norm(e, enc, L[1], L[2], 1u, B);
    else encode_hc_mix_batch(e, enc, L[0], L[1], L[2], 1u, B);

    if (((il + 1u) % 4u) != 0u) {
        __unsafe_unretained id<MTLBuffer> qkvz_buf = save_spec_replay ? e->b_spec_qkvz       : e->b_qkvz;
        __unsafe_unretained id<MTLBuffer> conv_buf = save_spec_replay ? e->b_spec_qkv_conv   : e->b_qkv_conv;
        __unsafe_unretained id<MTLBuffer> ba_buf   = save_spec_replay ? e->b_spec_beta_alpha : e->b_beta_alpha;
        uint64_t qkvz_off = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 12288ULL * sizeof(float)) : 0ULL;
        uint64_t conv_off = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL  * sizeof(float)) : 0ULL;
        uint64_t ba_off   = save_spec_replay ? ((uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL    * sizeof(float)) : 0ULL;

        encode_gemm_batch(e, enc, L[14], e->b_cur, 0, qkvz_buf, qkvz_off, 2048u, 12288u, B);
        encode_gemm_batch(e, enc, L[16], e->b_cur, 0, ba_buf,   ba_off,   2048u, 64u,    B);
        enc_barrier(enc);

        meta.layer_idx = gdn_idx;
        if (meta.chunk_mode && !save_spec_replay && B >= 16u && e->p_gdn_conv1d_par_b != nil) {
            uint32_t sid = meta.slot_ids[0];
            uint64_t cstate_off = ((uint64_t)sid * 30ULL + (uint64_t)gdn_idx) * 3ULL * 8192ULL * sizeof(float);
            [enc setComputePipelineState:e->p_gdn_conv1d_par_b];
            [enc setBuffer:qkvz_buf         offset:qkvz_off   atIndex:0];
            [enc setBuffer:e->b_ms_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf         offset:conv_off   atIndex:3];
            [enc setBytes:&B length:sizeof(B) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64u, (B + 7u) / 8u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            enc_barrier(enc);

            // Concurrent O(1) cstate tail update alongside WY-32 / GDN recurrence
            uint32_t tail_p[2] = { B, 1u };
            [enc setComputePipelineState:e->p_gdn_conv1d_b];
            [enc setBuffer:qkvz_buf         offset:qkvz_off   atIndex:0];
            [enc setBuffer:e->b_ms_gdn_cstate offset:cstate_off atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf         offset:conv_off   atIndex:3];
            [enc setBytes:tail_p length:sizeof(tail_p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:e->p_gdn_conv1d_ms];
            [enc setBuffer:qkvz_buf           offset:qkvz_off atIndex:0];
            [enc setBuffer:e->b_ms_gdn_cstate offset:0        atIndex:1];
            [enc setBuffer:e->slabs[L[15].slab_idx] offset:L[15].offset atIndex:2];
            [enc setBuffer:conv_buf           offset:conv_off atIndex:3];
            [enc setBytes:&meta length:sizeof(meta) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64u, meta.n_slots, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            enc_barrier(enc);
        }

        if (meta.chunk_mode && !save_spec_replay && B >= 64u &&
            e->p_gdn_wy32_prep_hk && e->p_gdn_recur_wy_bf16) {
            // Full 2.18x WY-32 chunkwise MMA GDN prefill directly on slot_id's slice of b_ms_gdn_S!
            uint32_t sid = meta.slot_ids[0];
            uint64_t S_off = ((uint64_t)sid * 30ULL + (uint64_t)gdn_idx) * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
            uint32_t Nc = (B + 31u) / 32u;
            uint32_t wy_p[4] = { B, Nc, 0u, 0u };
            __unsafe_unretained id<MTLBuffer> wy_buf = e->b_gdn_wy_scratch ? e->b_gdn_wy_scratch : e->b_hc_g;

            [enc setComputePipelineState:e->p_gdn_wy32_prep_hk];
            [enc setBuffer:conv_buf offset:conv_off atIndex:0];
            [enc setBuffer:ba_buf   offset:ba_off   atIndex:1];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
            [enc setBuffer:wy_buf   offset:0        atIndex:4];
            [enc setBytes:wy_p length:sizeof(wy_p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Nc, 16u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_gdn_recur_wy_bf16];
            [enc setBuffer:conv_buf      offset:conv_off atIndex:0];
            [enc setBuffer:wy_buf        offset:0        atIndex:1];
            [enc setBuffer:e->b_ms_gdn_S offset:S_off    atIndex:2];
            [enc setBuffer:e->b_gdn_o    offset:0        atIndex:3];
            [enc setBytes:wy_p length:sizeof(wy_p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(4u, 32u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            uint64_t p_conv_off = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 8192ULL * sizeof(float);
            uint64_t p_ba_off   = (uint64_t)gdn_idx * MALM_MAX_SPEC_M * 64ULL   * sizeof(float);
            uint32_t pr4[4]     = { prev_row0[0], prev_row0[1], prev_row0[2], prev_row0[3] };
            [enc setComputePipelineState:e->p_gdn_recur_ms_bf16];
            [enc setBuffer:conv_buf               offset:conv_off   atIndex:0];
            [enc setBuffer:ba_buf                 offset:ba_off     atIndex:1];
            [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:2];
            [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:3];
            [enc setBuffer:e->b_ms_gdn_S          offset:0          atIndex:4];
            [enc setBuffer:e->b_gdn_o             offset:0          atIndex:5];
            [enc setBytes:&meta length:sizeof(meta) atIndex:6];
            [enc setBuffer:e->b_spec_qkv_conv_alt   offset:p_conv_off atIndex:7];
            [enc setBuffer:e->b_spec_beta_alpha_alt offset:p_ba_off   atIndex:8];
            [enc setBytes:pr4 length:sizeof(pr4) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(4u, 32u, meta.n_slots) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_gdn_gate_norm_b];
        [enc setBuffer:e->b_gdn_o offset:0        atIndex:0];
        [enc setBuffer:qkvz_buf   offset:qkvz_off atIndex:1];
        [enc setBuffer:e->slabs[L[19].slab_idx] offset:L[19].offset atIndex:2];
        [enc setBuffer:e->b_gdn_y offset:0        atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8u, B, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        enc_barrier(enc);

        encode_gemm_batch(e, enc, L[20], e->b_gdn_y, 0, e->b_sub_out, 0, 4096u, 2048u, B);
        enc_barrier(enc);
    } else {
        meta.layer_idx = qsa_idx;
        encode_gemm_batch(e, enc, L[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u, B);
        encode_gemm_batch(e, enc, L[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u,  B);
        encode_gemm_batch(e, enc, L[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u,  B);

        if (e->has_indexer && e->max_ctx > 2051u && L[21].elem_type != 0u) {
            if (any_sparse && L[20].elem_type != 0u) {
                encode_gemm_batch(e, enc, L[20], e->b_cur, 0, e->b_idx_q_raw, 0, 2048u, 512u, B);
            }
            encode_gemm_batch(e, enc, L[21], e->b_cur, 0, e->b_idx_k_raw_tmp, 0, 2048u, 128u, B);
            enc_barrier(enc);

            uint32_t op_flags = (any_sparse && L[20].elem_type != 0u) ? 3u : 2u;
            __unsafe_unretained id<MTLBuffer> kraw_buf = meta.chunk_mode ? e->b_idx_k_raw_cache : e->b_ms_idx_k_raw;
            uint64_t kraw_off = meta.chunk_mode
                ? ((uint64_t)qsa_idx * (uint64_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float)) : 0ULL;

            [enc setComputePipelineState:e->p_qsa_idx_qk_store_ms];
            [enc setBuffer:e->b_idx_q_raw           offset:0        atIndex:0];
            [enc setBuffer:e->b_idx_k_raw_tmp       offset:0        atIndex:1];
            [enc setBuffer:e->slabs[L[22].slab_idx] offset:L[22].offset atIndex:2];
            [enc setBuffer:e->b_idx_q_rot           offset:0        atIndex:3];
            [enc setBuffer:kraw_buf                 offset:kraw_off atIndex:4];
            [enc setBytes:&meta length:sizeof(meta) atIndex:5];
            [enc setBytes:&op_flags length:sizeof(op_flags) atIndex:6];
            if (op_flags == 3u) {
                [enc dispatchThreadgroups:MTLSizeMake(2u, B, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(1u, B, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }
            enc_barrier(enc);

            if (n_pool_items > 0u) {
                uint64_t k_pool_off = (uint64_t)qsa_idx * (uint64_t)meta.idx_pool_stride_blks * 128ULL * sizeof(uint16_t);
                [enc setComputePipelineState:e->p_qsa_idx_pool_ms];
                [enc setBuffer:kraw_buf                 offset:kraw_off   atIndex:0];
                [enc setBuffer:e->slabs[L[23].slab_idx] offset:L[23].offset atIndex:1];
                [enc setBuffer:e->b_idx_k_pool_cache    offset:k_pool_off atIndex:2];
                [enc setBuffer:e->b_ms_pool_items       offset:0          atIndex:3];
                [enc setBytes:&n_pool_items length:sizeof(n_pool_items)   atIndex:4];
                [enc setBytes:&meta length:sizeof(meta) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_pool_items, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                enc_barrier(enc);
            }
        } else {
            enc_barrier(enc);
        }

        uint64_t kv_layer_off = (uint64_t)qsa_idx * (uint64_t)meta.kv_stride_toks * 512ULL;
        uint64_t sc_layer_off = (uint64_t)qsa_idx * (uint64_t)meta.kv_stride_toks * 32ULL;

        [enc setComputePipelineState:e->p_qsa_qknorm_rope_kvstore_ms_q8];
        [enc setBuffer:e->b_Q_full              offset:0 atIndex:0];
        [enc setBuffer:e->b_K_raw               offset:0 atIndex:1];
        [enc setBuffer:e->b_V_raw               offset:0 atIndex:2];
        [enc setBuffer:e->slabs[L[17].slab_idx] offset:L[17].offset atIndex:3];
        [enc setBuffer:e->slabs[L[18].slab_idx] offset:L[18].offset atIndex:4];
        [enc setBuffer:e->b_Q_rot               offset:0 atIndex:5];
        [enc setBuffer:e->b_G_attn              offset:0 atIndex:6];
        [enc setBuffer:e->b_K_cache             offset:kv_layer_off atIndex:7];
        [enc setBuffer:e->b_V_cache             offset:kv_layer_off atIndex:8];
        [enc setBuffer:e->b_K_scales            offset:sc_layer_off atIndex:9];
        [enc setBuffer:e->b_V_scales            offset:sc_layer_off atIndex:10];
        [enc setBuffer:e->b_ms_page_table       offset:0 atIndex:11];
        [enc setBytes:&meta length:sizeof(meta) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(5u, B, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        enc_barrier(enc);

        ms_encode_qsa_attention(
            e, enc, qsa_idx,
            e->b_K_cache, e->b_V_cache, e->b_K_scales, e->b_V_scales,
            kv_layer_off, sc_layer_off,
            &meta, any_sparse, max_n_vis, max_seq, meta.chunk_mode
        );

        encode_gemm_batch(e, enc, L[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u, B);
        enc_barrier(enc);
    }

    encode_layer_ffn_batch(e, enc, L, B, fuse_next_norm, next_norm_ref);
}

// Synchronous paged blk.40 MTP KV catch-up for a prefill chunk [start_pos .. start_pos + B).
// Caller has already staged b_tokens_in[0..B-1], b_R[0..B-1], and b_ms_pool_items[0..n_pool_items-1].
static int ms_encode_mtp_kv_catchup_chunk_sync(
    MalmQwen4Engine *e,
    uint32_t slot_id,
    uint32_t B,
    const MalmBatchMeta *chunk_meta,
    uint32_t n_pool_items
) {
    const MalmTensorRef *L40 = &e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE];
    MalmBatchMeta meta = *chunk_meta;
    meta.layer_idx = 10u;

    uint64_t h0_off = (uint64_t)slot_id * ms_mtp_h_slot_bytes();
    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    [enc setComputePipelineState:e->p_mtp_embed_hnorm_b];
    [enc setBuffer:e->slabs[e->refs[0].slab_idx]  offset:e->refs[0].offset  atIndex:0];
    [enc setBuffer:e->b_ms_mtp_h_pending          offset:h0_off             atIndex:1];
    [enc setBuffer:e->b_R                         offset:0                  atIndex:2];
    [enc setBuffer:e->b_tokens_in                 offset:0                  atIndex:3];
    [enc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset atIndex:4];
    [enc setBuffer:e->slabs[e->refs[12].slab_idx] offset:e->refs[12].offset atIndex:5];
    [enc setBuffer:e->b_mtp_eh_cat                offset:0                  atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_barrier(enc);

    encode_gemm_batch(e, enc, e->refs[13], e->b_mtp_eh_cat, 0, e->b_R, 0, 4096u, 2048u, B * 4u);
    enc_barrier(enc);

    encode_hc_mix_batch(e, enc, L40[0], L40[1], L40[2], 1u, B);

    encode_gemm_batch(e, enc, L40[15], e->b_cur, 0, e->b_K_raw, 0, 2048u, 512u, B);
    encode_gemm_batch(e, enc, L40[16], e->b_cur, 0, e->b_V_raw, 0, 2048u, 512u, B);
    if (e->has_indexer && e->max_ctx > 2051u && L40[21].elem_type != 0u) {
        encode_gemm_batch(e, enc, L40[21], e->b_cur, 0, e->b_idx_k_raw_tmp, 0, 2048u, 128u, B);
        enc_barrier(enc);

        uint32_t op_flags = 2u;
        uint64_t kraw_off = 10ULL * (uint64_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float);
        [enc setComputePipelineState:e->p_qsa_idx_qk_store_ms];
        [enc setBuffer:e->b_idx_q_raw             offset:0        atIndex:0];
        [enc setBuffer:e->b_idx_k_raw_tmp         offset:0        atIndex:1];
        [enc setBuffer:e->slabs[L40[22].slab_idx] offset:L40[22].offset atIndex:2];
        [enc setBuffer:e->b_idx_q_rot             offset:0        atIndex:3];
        [enc setBuffer:e->b_idx_k_raw_cache       offset:kraw_off atIndex:4];
        [enc setBytes:&meta length:sizeof(meta) atIndex:5];
        [enc setBytes:&op_flags length:sizeof(op_flags) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1u, B, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        enc_barrier(enc);

        if (n_pool_items > 0u) {
            uint64_t k_pool_off = 10ULL * (uint64_t)meta.idx_pool_stride_blks * 128ULL * sizeof(uint16_t);
            [enc setComputePipelineState:e->p_qsa_idx_pool_ms];
            [enc setBuffer:e->b_idx_k_raw_cache       offset:kraw_off   atIndex:0];
            [enc setBuffer:e->slabs[L40[23].slab_idx] offset:L40[23].offset atIndex:1];
            [enc setBuffer:e->b_idx_k_pool_cache      offset:k_pool_off atIndex:2];
            [enc setBuffer:e->b_ms_pool_items         offset:0          atIndex:3];
            [enc setBytes:&n_pool_items length:sizeof(n_pool_items)     atIndex:4];
            [enc setBytes:&meta length:sizeof(meta) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_pool_items, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            enc_barrier(enc);
        }
    } else {
        enc_barrier(enc);
    }

    [enc setComputePipelineState:e->p_qsa_qknorm_rope_kvstore_ms_q8];
    [enc setBuffer:e->b_Q_full                offset:0 atIndex:0];
    [enc setBuffer:e->b_K_raw                 offset:0 atIndex:1];
    [enc setBuffer:e->b_V_raw                 offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L40[17].slab_idx] offset:L40[17].offset atIndex:3];
    [enc setBuffer:e->slabs[L40[18].slab_idx] offset:L40[18].offset atIndex:4];
    [enc setBuffer:e->b_Q_rot                 offset:0 atIndex:5];
    [enc setBuffer:e->b_G_attn                offset:0 atIndex:6];
    [enc setBuffer:e->b_mtp_K_cache           offset:0 atIndex:7];
    [enc setBuffer:e->b_mtp_V_cache           offset:0 atIndex:8];
    [enc setBuffer:e->b_mtp_K_scales          offset:0 atIndex:9];
    [enc setBuffer:e->b_mtp_V_scales          offset:0 atIndex:10];
    [enc setBuffer:e->b_ms_page_table         offset:0 atIndex:11];
    [enc setBytes:&meta length:sizeof(meta) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(5u, B, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        e->last_cb_error = 1u;
        if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
        engine_reset_router_scratch(e);
        fprintf(stderr, "malm_multislot: prefill blk.40 MTP catch-up CB error: %s\n",
                cb.error.localizedDescription.UTF8String);
        return 0;
    }
    return 1;
}

// Execute ONE batched blk.40 MTP draft wave across B_w = 1..4 active slots in ONE Metal CB.
// Caller has staged b_tokens_in[0..B_w-1] and b_R[16..16+B_w-1] (parent hidden states).
// Output hidden states are written to b_R[0..B_w-1], draft logits to b_logits[0..B_w*vocab).
static int ms_run_mtp_wave_sync(
    MalmQwen4Engine *e,
    const uint32_t *w_sids,
    const uint32_t *w_pos,
    uint32_t B_w,
    uint32_t *out_vocab,
    uint32_t *out_n_base,
    uint32_t *out_spec_base
) {
    const MalmTensorRef *L40 = &e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE];
    const uint64_t R_row_bytes = 8192ULL * sizeof(float);

    MalmBatchMeta wmeta;
    memset(&wmeta, 0, sizeof(wmeta));
    wmeta.B                    = B_w;
    wmeta.n_slots              = B_w;
    wmeta.chunk_mode           = 0u;
    wmeta.mode                 = 0u;
    wmeta.max_pages_per_slot   = MALM_MS_MAX_PAGES_SLOT;
    wmeta.max_ctx_pages        = e->ms_pool.total_pages;
    wmeta.kv_stride_toks       = engine_kv_cap(e);
    wmeta.idx_pool_stride_blks = engine_idx_pool_blocks(engine_kv_cap(e));
    wmeta.raw_ring_stride      = MALM_MS_IDX_RAW_SLOTS;
    wmeta.raw_ring_mask        = MALM_MS_IDX_RAW_MASK;
    wmeta.layer_idx            = 10u;

    uint32_t max_pos = 0u;
    MalmIdxPoolItem *pitems = (MalmIdxPoolItem *)e->b_ms_pool_items.contents;
    uint32_t n_pool_w = 0u;
    for (uint32_t bi = 0u; bi < B_w; ++bi) {
        uint32_t sid = w_sids[bi];
        uint32_t pos = w_pos[bi];
        wmeta.slot_id[bi]     = sid;
        wmeta.pos[bi]         = pos;
        wmeta.row_in_slot[bi] = 0u;
        wmeta.slot_ids[bi]    = sid;
        wmeta.slot_row0[bi]   = bi;
        wmeta.slot_cnt[bi]    = 1u;
        wmeta.slot_pos0[bi]   = pos;
        if (pos > max_pos) max_pos = pos;
        if ((pos & 3u) == 3u && e->has_indexer && e->max_ctx > 2051u) {
            uint32_t lb = pos >> 2;
            pitems[n_pool_w].slot_id     = sid;
            pitems[n_pool_w].logical_blk = lb;
            pitems[n_pool_w].phys_blk    = malm_pkv_phys_blk(&e->ms_pool, sid, lb);
            pitems[n_pool_w]._pad        = 0u;
            n_pool_w++;
        }
    }
    uint32_t max_seq   = max_pos + 1u;
    uint32_t max_n_vis = max_seq >> 2;
    uint32_t max_b_sc  = (max_n_vis + 7u) & ~7u;
    if (max_b_sc < 8u) max_b_sc = 8u;
    wmeta.max_b_scores = max_b_sc;
    uint32_t any_sparse = (e->has_indexer && max_seq > 2051u) ? 1u : 0u;

    id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

    // 1. Input fusion: e_hat = RMSNorm(embd[tok]), h_hat = RMSNorm_8192(h_parent) -> eh_cat[B_w*4, 4096]
    [enc setComputePipelineState:e->p_mtp_embed_hnorm_b];
    [enc setBuffer:e->slabs[e->refs[0].slab_idx]  offset:e->refs[0].offset      atIndex:0];
    [enc setBuffer:e->b_R                         offset:16ULL * R_row_bytes    atIndex:1];
    [enc setBuffer:e->b_R                         offset:17ULL * R_row_bytes    atIndex:2];
    [enc setBuffer:e->b_tokens_in                 offset:0                      atIndex:3];
    [enc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset     atIndex:4];
    [enc setBuffer:e->slabs[e->refs[12].slab_idx] offset:e->refs[12].offset     atIndex:5];
    [enc setBuffer:e->b_mtp_eh_cat                offset:0                      atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_barrier(enc);

    // 2. eh_proj -> b_R[0..B_w-1]
    encode_gemm_batch(e, enc, e->refs[13], e->b_mtp_eh_cat, 0, e->b_R, 0, 4096u, 2048u, B_w * 4u);
    enc_barrier(enc);

    // 3. blk.40 HC Attn Mix
    encode_hc_mix_batch(e, enc, L40[0], L40[1], L40[2], 1u, B_w);

    // 4. blk.40 QSA Projections + Paged Indexer + Paged KV Store + Attention
    encode_gemm_batch(e, enc, L40[14], e->b_cur, 0, e->b_Q_full, 0, 2048u, 8192u, B_w);
    encode_gemm_batch(e, enc, L40[15], e->b_cur, 0, e->b_K_raw,  0, 2048u, 512u,  B_w);
    encode_gemm_batch(e, enc, L40[16], e->b_cur, 0, e->b_V_raw,  0, 2048u, 512u,  B_w);
    if (e->has_indexer && e->max_ctx > 2051u && L40[21].elem_type != 0u) {
        if (any_sparse && L40[20].elem_type != 0u) {
            encode_gemm_batch(e, enc, L40[20], e->b_cur, 0, e->b_idx_q_raw, 0, 2048u, 512u, B_w);
        }
        encode_gemm_batch(e, enc, L40[21], e->b_cur, 0, e->b_idx_k_raw_tmp, 0, 2048u, 128u, B_w);
        enc_barrier(enc);

        uint32_t op_flags = (any_sparse && L40[20].elem_type != 0u) ? 3u : 2u;
        [enc setComputePipelineState:e->p_qsa_idx_qk_store_ms];
        [enc setBuffer:e->b_idx_q_raw             offset:0 atIndex:0];
        [enc setBuffer:e->b_idx_k_raw_tmp         offset:0 atIndex:1];
        [enc setBuffer:e->slabs[L40[22].slab_idx] offset:L40[22].offset atIndex:2];
        [enc setBuffer:e->b_idx_q_rot             offset:0 atIndex:3];
        [enc setBuffer:e->b_ms_idx_k_raw          offset:0 atIndex:4];
        [enc setBytes:&wmeta length:sizeof(wmeta) atIndex:5];
        [enc setBytes:&op_flags length:sizeof(op_flags) atIndex:6];
        if (op_flags == 3u) {
            [enc dispatchThreadgroups:MTLSizeMake(2u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(1u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }
        enc_barrier(enc);

        if (n_pool_w > 0u) {
            uint64_t k_pool_off = 10ULL * (uint64_t)wmeta.idx_pool_stride_blks * 128ULL * sizeof(uint16_t);
            [enc setComputePipelineState:e->p_qsa_idx_pool_ms];
            [enc setBuffer:e->b_ms_idx_k_raw          offset:0          atIndex:0];
            [enc setBuffer:e->slabs[L40[23].slab_idx] offset:L40[23].offset atIndex:1];
            [enc setBuffer:e->b_idx_k_pool_cache      offset:k_pool_off atIndex:2];
            [enc setBuffer:e->b_ms_pool_items         offset:0          atIndex:3];
            [enc setBytes:&n_pool_w length:sizeof(n_pool_w)             atIndex:4];
            [enc setBytes:&wmeta length:sizeof(wmeta) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_pool_w, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            enc_barrier(enc);
        }
    } else {
        enc_barrier(enc);
    }

    [enc setComputePipelineState:e->p_qsa_qknorm_rope_kvstore_ms_q8];
    [enc setBuffer:e->b_Q_full                offset:0 atIndex:0];
    [enc setBuffer:e->b_K_raw                 offset:0 atIndex:1];
    [enc setBuffer:e->b_V_raw                 offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L40[17].slab_idx] offset:L40[17].offset atIndex:3];
    [enc setBuffer:e->slabs[L40[18].slab_idx] offset:L40[18].offset atIndex:4];
    [enc setBuffer:e->b_Q_rot                 offset:0 atIndex:5];
    [enc setBuffer:e->b_G_attn                offset:0 atIndex:6];
    [enc setBuffer:e->b_mtp_K_cache           offset:0 atIndex:7];
    [enc setBuffer:e->b_mtp_V_cache           offset:0 atIndex:8];
    [enc setBuffer:e->b_mtp_K_scales          offset:0 atIndex:9];
    [enc setBuffer:e->b_mtp_V_scales          offset:0 atIndex:10];
    [enc setBuffer:e->b_ms_page_table         offset:0 atIndex:11];
    [enc setBytes:&wmeta length:sizeof(wmeta) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(5u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    enc_barrier(enc);

    ms_encode_qsa_attention(
        e, enc, 10u,
        e->b_mtp_K_cache, e->b_mtp_V_cache, e->b_mtp_K_scales, e->b_mtp_V_scales,
        0ULL, 0ULL,
        &wmeta, any_sparse, max_n_vis, max_seq, 0u
    );

    encode_gemm_batch(e, enc, L40[19], e->b_attn_o, 0, e->b_sub_out, 0, 4096u, 2048u, B_w);
    enc_barrier(enc);

    // 5. Post-Attn HC Combine + FFN RMSNorm + Mix
    [enc setComputePipelineState:(B_w == 1u) ? e->p_hc_combine_rmsnorm : e->p_hc_combine_rmsnorm_b];
    [enc setBuffer:e->b_R       offset:0 atIndex:0];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:1];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:2];
    [enc setBuffer:e->slabs[L40[3].slab_idx] offset:L40[3].offset atIndex:3];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_barrier(enc);

    encode_hc_mix_batch_after_norm(e, enc, L40[4], L40[5], 1u, B_w);

    // 6. blk.40 Batched Q5_K MoE + Shared Expert
    __unsafe_unretained id<MTLComputePipelineState> r40_pso = fused_router_pso(e, L40[6]);
    uint32_t shexp_n = 512u * B_w;
    if (r40_pso) {
        encode_moe_router_fused(e, enc, r40_pso, L40[6], B_w);
        encode_gemm_batch(e, enc, L40[11], e->b_cur, 0, e->b_shexp_g, 0, 2048u, 512u, B_w);
        encode_gemm_batch(e, enc, L40[12], e->b_cur, 0, e->b_shexp_u, 0, 2048u, 512u, B_w);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(shexp_n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:e->p_moe_gate_up_q5k];
        [enc setBuffer:e->slabs[L40[7].slab_idx] offset:L40[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L40[8].slab_idx] offset:L40[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 2u, 8u, B_w) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        enc_barrier(enc);

        encode_gemm_batch(e, enc, L40[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u, B_w);
        [enc setComputePipelineState:e->p_moe_down_q5k];
        [enc setBuffer:e->slabs[L40[9].slab_idx] offset:L40[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        enc_barrier(enc);
    } else {
        encode_gemm_batch(e, enc, L40[6],  e->b_cur, 0, e->b_router_logits, 0, 2048u, 256u, B_w);
        encode_gemm_batch(e, enc, L40[11], e->b_cur, 0, e->b_shexp_g,       0, 2048u, 512u, B_w);
        encode_gemm_batch(e, enc, L40[12], e->b_cur, 0, e->b_shexp_u,       0, 2048u, 512u, B_w);
        enc_barrier(enc);

        [enc setComputePipelineState:(B_w == 1u) ? e->p_moe_router : e->p_moe_router_b];
        [enc setBuffer:e->b_router_logits offset:0 atIndex:0];
        [enc setBuffer:e->b_top_ids       offset:0 atIndex:1];
        [enc setBuffer:e->b_top_w         offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        [enc setComputePipelineState:e->p_swiglu];
        [enc setBuffer:e->b_shexp_g offset:0 atIndex:0];
        [enc setBuffer:e->b_shexp_u offset:0 atIndex:1];
        [enc setBuffer:e->b_shexp_h offset:0 atIndex:2];
        [enc setBytes:&shexp_n length:sizeof(shexp_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(shexp_n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        encode_gemm_batch(e, enc, L40[13], e->b_shexp_h, 0, e->b_shexp_y, 0, 512u, 2048u, B_w);
        [enc setComputePipelineState:e->p_moe_gate_up_q5k];
        [enc setBuffer:e->slabs[L40[7].slab_idx] offset:L40[7].offset atIndex:0];
        [enc setBuffer:e->slabs[L40[8].slab_idx] offset:L40[8].offset atIndex:1];
        [enc setBuffer:e->b_cur     offset:0 atIndex:2];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:3];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 2u, 8u, B_w) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_moe_down_q5k];
        [enc setBuffer:e->slabs[L40[9].slab_idx] offset:L40[9].offset atIndex:0];
        [enc setBuffer:e->b_moe_h   offset:0 atIndex:1];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_top_w   offset:0 atIndex:3];
        [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 8u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        enc_barrier(enc);
    }

    // 7. Post-FFN combine + blk.40.nextn.hc_head_norm (updates b_R[0..B_w-1] for next wave!)
    uint32_t do_head = 1u;
    [enc setComputePipelineState:(B_w == 1u) ? e->p_ffn_shexp_comb_norm : e->p_ffn_shexp_comb_norm_b];
    [enc setBuffer:e->b_R       offset:0 atIndex:0];
    [enc setBuffer:e->b_cur     offset:0 atIndex:1];
    [enc setBuffer:e->slabs[L40[10].slab_idx] offset:L40[10].offset atIndex:2];
    [enc setBuffer:e->b_shexp_y offset:0 atIndex:3];
    [enc setBuffer:e->b_sub_out offset:0 atIndex:4];
    [enc setBuffer:e->b_hc_inj  offset:0 atIndex:5];
    [enc setBuffer:e->slabs[e->refs[14].slab_idx] offset:e->refs[14].offset atIndex:6];
    [enc setBuffer:e->b_xhat    offset:0 atIndex:7];
    [enc setBytes:&do_head length:sizeof(do_head) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4u, B_w, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    enc_barrier(enc);

    encode_hc_mix_batch_after_norm(e, enc, e->refs[15], e->refs[16], 0u, B_w);

    // 8. Batched Draft LM Head (narrow 82K Q4_0 SoA when CertLM is live, else full Q6_K)
    uint32_t vocab     = MALM_FULL_VOCAB;
    uint32_t n_base    = MALM_FULL_VOCAB;
    uint32_t spec_base = MALM_FULL_VOCAB;
    if (e->use_draft_shortlist && e->use_certified_lm && e->b_draft_lm_qs && e->b_draft_lm_sc) {
        if (B_w == 1u) {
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
            [enc dispatchThreadgroups:MTLSizeMake((vocab + 15u) / 16u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (e->p_df_lm_narrow_fast != nil) {
            vocab     = MALM_MTP_TREE_NARROW_VOCAB;
            n_base    = MALM_MTP_TREE_NARROW_BASE;
            spec_base = MALM_MTP_TREE_NARROW_SPEC;
            uint32_t dims[4] = { 2048u, vocab, B_w, n_base };
            [enc setComputePipelineState:e->p_df_lm_narrow_fast];
            [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
            [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
            [enc setBuffer:e->b_cur         offset:0 atIndex:2];
            [enc setBuffer:e->b_logits      offset:0 atIndex:3];
            [enc setBytes:dims length:sizeof(dims) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((vocab + 31u) / 32u, (B_w + 7u) / 8u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            encode_gemm_batch(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, vocab, B_w);
        }
    } else {
        encode_gemm_batch(e, enc, e->refs[4], e->b_cur, 0, e->b_logits, 0, 2048u, vocab, B_w);
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        e->last_cb_error = 1u;
        if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
        engine_reset_router_scratch(e);
        fprintf(stderr, "malm_multislot: blk.40 wave CB error (B_w=%u): %s\n",
                B_w, cb.error.localizedDescription.UTF8String);
        return 0;
    }

    if (out_vocab)     *out_vocab     = vocab;
    if (out_n_base)    *out_n_base    = n_base;
    if (out_spec_base) *out_spec_base = spec_base;
    return 1;
}

// ============================================================================
// Public C FFI Implementation (13 Mode C1 Multislot Entry Points)
// ============================================================================

static void ms_force_exit_for_solo(MalmQwen4Engine *e) {
    if (!e || !e->ms_active) return;
    for (uint32_t s = 0u; s < MALM_MS_MAX_SLOTS; ++s) {
        if (e->ms_pool.slot_active[s]) {
            malm_pkv_slot_release(&e->ms_pool, s);
        }
        ms_clear_slot_cpu(&e->ms_slots[s]);
    }
    ms_teardown_buffers(e);
    ms_invalidate_solo_live_state(e);
    engine_reset_router_scratch(e);
    if (engine_kv_cap(e) <= 8192u) {
        malm_qwen4_set_df2_shed(e, 0u);
    }
}

uint32_t malm_qwen4_max_slots(uint64_t eng_handle) {
    if (!eng_handle) return 1u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        return (e->ms_max_slots >= 1u && e->ms_max_slots <= MALM_MS_MAX_SLOTS)
            ? e->ms_max_slots : MALM_MS_MAX_SLOTS;
    }
}

static uint32_t ms_ensure_ready_internal(
    uint64_t eng_handle,
    MalmQwen4Engine *e,
    uint32_t min_pool_tokens,
    uint32_t preserve_solo_live
) {
    if (!e || !e->device) return 0u;
    e->last_error_code = MALM_ERR_NONE;
    if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
        malm_qwen4_set_resident(eng_handle, 1u);
    }
    if (flush_pending_post_cb(e)) return 0u;
    flush_pending_warmup_cb(e);

    uint32_t max_paged_ctx = ms_max_logical_ctx(e);
    if (max_paged_ctx < MALM_MS_PAGE_TOKENS) {
        e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
        return 0u;
    }
    uint32_t want = (min_pool_tokens == 0u) ? 32768u : min_pool_tokens;
    want = (want + MALM_MS_PAGE_MASK) & ~MALM_MS_PAGE_MASK;
    if (min_pool_tokens == 0u && want > max_paged_ctx) {
        want = max_paged_ctx;
    }
    if (want > max_paged_ctx) {
        e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
        return 0u;
    }

    // Fast path: already active and backing KV pool is large enough
    if (e->ms_active &&
        e->b_ms_page_table && e->b_ms_ple_hist && e->b_ms_gdn_cstate &&
        e->b_ms_gdn_S && e->b_ms_idx_k_raw && e->b_ms_mtp_h_pending && e->b_ms_pool_items &&
        malm_qwen4_kv_buffers_present(e) && engine_kv_cap(e) >= want) {
        uint32_t cur_pages = engine_kv_cap(e) >> MALM_MS_PAGE_SHIFT;
        if (e->ms_pool.total_pages < cur_pages) {
            (void)malm_pkv_resize_pool(&e->ms_pool, cur_pages);
        }
        return 1u;
    }

    uint32_t prev_active = e->ms_active;

    // On direct entry from idle (not slot_promote_live), invalidate any stale solo live metadata
    // immediately so an unchanged-capacity 4K batch can never leave stale solo cache state behind.
    if (!prev_active && !preserve_solo_live) {
        ms_invalidate_solo_live_state(e);
    }

    // 1. Shed DFlash2 (-224 MiB) BEFORE allocating multislot buffers / growing unified KV pool!
    malm_qwen4_set_df2_shed(e, 1u);

    // 2. Mark ms_active=1 before KV resize so 32K unified pool retains CertLM on 32 GB Macs!
    e->ms_active = 1u;

    // Preserve live tokens ONLY if promoting from solo, or up to highest referenced physical page if growing.
    uint32_t preserve = 0u;
    if (prev_active) {
        for (uint32_t pg = 0u; pg < e->ms_pool.total_pages; ++pg) {
            if (e->ms_pool.refcnt[pg] > 0u) {
                preserve = (pg + 1u) * MALM_MS_PAGE_TOKENS;
            }
        }
    }
    if (preserve_solo_live && e->live_len > preserve) {
        preserve = e->live_len;
    }

    uint32_t cur_cap = engine_kv_cap(e);
    uint32_t target_cap = (malm_qwen4_kv_buffers_present(e) && cur_cap >= want && (cur_cap & MALM_MS_PAGE_MASK) == 0u)
        ? cur_cap : want;
    if (!malm_qwen4_kv_buffers_present(e) || cur_cap != target_cap) {
        if (!malm_qwen4_resize_kv_cap(e, target_cap, preserve, 0u)) {
            e->ms_active = prev_active;
            if (prev_active) {
                uint32_t rec_pages = malm_qwen4_kv_buffers_present(e)
                    ? (engine_kv_cap(e) >> MALM_MS_PAGE_SHIFT) : 0u;
                (void)malm_pkv_resize_pool(&e->ms_pool, rec_pages);
                ms_sync_page_table(e);
            } else if (engine_kv_cap(e) <= 8192u) {
                malm_qwen4_set_df2_shed(e, 0u);
            }
            if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_KV_ALLOC;
            return 0u;
        }
    }

    // 3. Lazily allocate the 7 multislot GPU state buffers (~132.85 MiB total for 4 slots)
    int newly_alloc = (!e->b_ms_gdn_S) ? 1 : 0;
    id<MTLBuffer> b_pt  = e->b_ms_page_table    ? e->b_ms_page_table    : alloc_shared(e->device, (size_t)MALM_MS_MAX_SLOTS * MALM_MS_MAX_PAGES_SLOT * sizeof(uint32_t));
    id<MTLBuffer> b_ple = e->b_ms_ple_hist      ? e->b_ms_ple_hist      : alloc_shared(e->device, (size_t)MALM_MS_MAX_SLOTS * ms_ple_hist_slot_bytes());
    id<MTLBuffer> b_cs  = e->b_ms_gdn_cstate    ? e->b_ms_gdn_cstate    : alloc_shared(e->device, (size_t)MALM_MS_MAX_SLOTS * ms_gdn_cstate_slot_bytes());
    id<MTLBuffer> b_S   = e->b_ms_gdn_S         ? e->b_ms_gdn_S         : alloc_shared(e->device, (size_t)MALM_MS_MAX_SLOTS * ms_gdn_s_slot_bytes());
    id<MTLBuffer> b_raw = e->b_ms_idx_k_raw     ? e->b_ms_idx_k_raw     : alloc_shared(e->device, (size_t)MALM_MS_MAX_SLOTS * ms_idx_k_raw_slot_bytes());
    id<MTLBuffer> b_mtp = e->b_ms_mtp_h_pending ? e->b_ms_mtp_h_pending : alloc_shared(e->device, (size_t)MALM_MS_MAX_SLOTS * ms_mtp_h_slot_bytes());
    id<MTLBuffer> b_pi  = e->b_ms_pool_items    ? e->b_ms_pool_items    : alloc_shared(e->device, 260ULL * sizeof(MalmIdxPoolItem));

    if (!b_pt || !b_ple || !b_cs || !b_S || !b_raw || !b_mtp || !b_pi) {
        fprintf(stderr, "malm_multislot: GPU buffer allocation failed\n");
        e->ms_active = prev_active;
        if (!prev_active) {
            ms_teardown_buffers(e);
            uint32_t restore_cap = malm_kv_cap_for_tokens(e->max_ctx, preserve);
            if (engine_kv_cap(e) != restore_cap) {
                (void)malm_qwen4_resize_kv_cap(e, restore_cap, preserve, 0u);
            }
            if (engine_kv_cap(e) > 24576u && malm_qwen4_is_tight_gpu_budget(e)) {
                malm_qwen4_set_cert_lm_shed(e, 1u, 1u);
            }
            if (engine_kv_cap(e) <= 8192u) malm_qwen4_set_df2_shed(e, 0u);
        }
        e->last_error_code = MALM_ERR_KV_ALLOC;
        return 0u;
    }

    e->b_ms_page_table    = b_pt;
    e->b_ms_ple_hist      = b_ple;
    e->b_ms_gdn_cstate    = b_cs;
    e->b_ms_gdn_S         = b_S;
    e->b_ms_idx_k_raw     = b_raw;
    e->b_ms_mtp_h_pending = b_mtp;
    e->b_ms_pool_items    = b_pi;

    if (newly_alloc && e->engine_rset) {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)e->engine_rset;
            id<MTLBuffer> add[] = { b_pt, b_ple, b_cs, b_S, b_raw, b_mtp, b_pi };
            for (size_t i = 0; i < sizeof(add) / sizeof(add[0]); ++i) {
                if (add[i]) [rset addAllocation:add[i]];
            }
            [rset commit];
            if (__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE)) {
                [rset requestResidency];
            }
        }
    }

    // 4. Initialize or grow MalmPagedKVPool
    uint32_t total_pages = engine_kv_cap(e) >> MALM_MS_PAGE_SHIFT;
    if (!prev_active) {
        malm_pkv_init(&e->ms_pool, total_pages);
        for (uint32_t i = 0u; i < MALM_MS_MAX_SLOTS; ++i) {
            ms_clear_slot_cpu(&e->ms_slots[i]);
        }
    } else {
        if (!malm_pkv_resize_pool(&e->ms_pool, total_pages)) {
            e->last_error_code = MALM_ERR_KV_ALLOC;
            return 0u;
        }
    }
    ms_sync_page_table(e);
    return 1u;
}

uint32_t malm_qwen4_multislot_ensure_ready(uint64_t eng_handle, uint32_t min_pool_tokens) {
    if (!eng_handle) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        return ms_ensure_ready_internal(eng_handle, e, min_pool_tokens, 0u);
    }
}

uint32_t malm_qwen4_slot_promote_live(uint64_t eng_handle, uint32_t *out_slot_id) {
    if (!eng_handle || !out_slot_id) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
            malm_qwen4_set_resident(eng_handle, 1u);
        }
        // Cannot promote solo live state if multislot is already active with live slots
        // or if the solo session uses multimodal 3D M-RoPE (multislot kernels use 1D RoPE).
        if ((e->ms_active && ms_active_slot_count(e) > 0u) ||
            e->live_img_sig != 0ULL || e->rope_pos_delta != 0 || e->mrope_active != 0u) {
            e->last_error_code = MALM_ERR_INVALID_STATE;
            return 0u;
        }
        uint32_t prev_active = e->ms_active;

        // Drain async post-verify CB AND materialize any deferred solo GDN tape into b_gdn_S!
        flush_pending_gdn_tape(e);
        if (e->last_cb_error) {
            e->last_error_code = MALM_ERR_GPU_CB;
            return 0u;
        }

        uint32_t live_len = e->live_len;
        uint32_t max_paged_ctx = ms_max_logical_ctx(e);
        if (live_len > max_paged_ctx) {
            e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
            return 0u;
        }

        uint32_t want_pool = (live_len > 32768u) ? ((live_len + MALM_MS_PAGE_MASK) & ~MALM_MS_PAGE_MASK) : 32768u;
        if (want_pool > max_paged_ctx) want_pool = max_paged_ctx;

        // Ensures multislot buffers & unified paged KV pool while preserving [0..live_len) in KV!
        if (!ms_ensure_ready_internal(eng_handle, e, want_pool, 1u)) {
            return 0u;
        }

        if (!malm_pkv_slot_adopt_identity(&e->ms_pool, 0u, live_len)) {
            if (!prev_active) {
                ms_teardown_buffers(e);
                if (engine_kv_cap(e) <= 8192u) malm_qwen4_set_df2_shed(e, 0u);
            }
            e->last_error_code = MALM_ERR_INVALID_STATE;
            return 0u;
        }
        ms_sync_page_table(e);

        // Copy solo Slot 0 recurrent & history state into b_ms_*[0] (<0.5 ms on Unified Memory!)
        ms_zero_slot_gpu_state(e, 0u);
        if (live_len > 0u) {
            if (e->b_gdn_S && e->b_gdn_S.length >= ms_gdn_s_slot_bytes()) {
                memcpy(e->b_ms_gdn_S.contents, e->b_gdn_S.contents, ms_gdn_s_slot_bytes());
            }
            if (e->b_gdn_cstate && e->b_gdn_cstate.length >= ms_gdn_cstate_slot_bytes()) {
                memcpy(e->b_ms_gdn_cstate.contents, e->b_gdn_cstate.contents, ms_gdn_cstate_slot_bytes());
            }
            if (e->b_ple_hist && e->b_ple_hist.length >= ms_ple_hist_slot_bytes()) {
                memcpy(e->b_ms_ple_hist.contents, e->b_ple_hist.contents, ms_ple_hist_slot_bytes());
            }
            if (e->b_mtp_h_pending && e->b_mtp_h_pending.length >= ms_mtp_h_slot_bytes()) {
                memcpy(e->b_ms_mtp_h_pending.contents, e->b_mtp_h_pending.contents, ms_mtp_h_slot_bytes());
            }
            ms_copy_idx_raw_ring_to_slot(e, 0u, live_len);
        }

        MalmSlotState *sl = &e->ms_slots[0];
        ms_clear_slot_cpu(sl);
        sl->tokens = (uint32_t *)calloc(e->max_ctx, sizeof(uint32_t));
        if (!sl->tokens) {
            malm_pkv_slot_release(&e->ms_pool, 0u);
            ms_sync_page_table(e);
            if (!prev_active) {
                ms_teardown_buffers(e);
                if (engine_kv_cap(e) <= 8192u) malm_qwen4_set_df2_shed(e, 0u);
            }
            e->last_error_code = MALM_ERR_KV_ALLOC;
            return 0u;
        }
        if (live_len > 0u && e->live_tokens) {
            memcpy(sl->tokens, e->live_tokens, (size_t)live_len * sizeof(uint32_t));
        }
        sl->len = live_len;
        if (e->engram) {
            malm_engram_save_state(e->engram, sl->engram_prev);
        } else {
            sl->engram_prev[0] = -1;
            sl->engram_prev[1] = -1;
        }
        sl->mtp_ready      = e->mtp_ready;
        sl->gdn_pend_cnt   = 0u;
        sl->gdn_pend_row0  = 0u;
        sl->temperature    = e->temperature;
        sl->top_p          = e->top_p;
        sl->top_k          = e->top_k;
        sl->rng_state      = e->rng_state;
        sl->tool_hints     = e->tool_hints;
        sl->sys_prefix_len = 0u;
        sl->sys_anchored   = 0u;
        sl->reserved_end   = live_len;
        sl->active         = 1u;

        // Transfer ownership out of solo live state
        ms_invalidate_solo_live_state(e);

        *out_slot_id = 0u;
        return 1u;
    }
}

void malm_qwen4_multislot_exit_to_solo(uint64_t eng_handle) {
    if (!eng_handle) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (!e->ms_active) return;
        (void)flush_pending_post_cb(e);
        if (ms_active_slot_count(e) > 0u) {
            return; // Keep active slots intact until caller releases them!
        }
        ms_teardown_buffers(e);
        // Unconditionally invalidate solo live metadata even if KV capacity stays at 4K!
        ms_invalidate_solo_live_state(e);
        // Shrink unified KV pool back to lean solo 4K (unshedding DFlash2 & restoring CertLM!)
        uint32_t defer = __atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE) ? 0u : 1u;
        (void)malm_qwen4_fit_kv_cap_reset(e, malm_initial_kv_cap(e->max_ctx), defer);
    }
}

uint32_t malm_qwen4_slot_acquire(uint64_t eng_handle, uint32_t *out_slot_id) {
    if (!eng_handle || !out_slot_id) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        if (flush_pending_post_cb(e)) return 0u;
        if (!e->ms_active) {
            if (!malm_qwen4_multislot_ensure_ready(eng_handle, 0u)) return 0u;
        }
        uint32_t lim = (e->ms_max_slots >= 1u && e->ms_max_slots <= MALM_MS_MAX_SLOTS)
            ? e->ms_max_slots : MALM_MS_MAX_SLOTS;
        if (ms_active_slot_count(e) >= lim) return 0u;

        uint32_t sid = 0u;
        if (!malm_pkv_slot_acquire(&e->ms_pool, &sid)) return 0u;
        if (sid >= lim) {
            malm_pkv_slot_release(&e->ms_pool, sid);
            return 0u;
        }

        MalmSlotState *sl = &e->ms_slots[sid];
        ms_clear_slot_cpu(sl);
        sl->tokens = (uint32_t *)calloc(e->max_ctx, sizeof(uint32_t));
        if (!sl->tokens) {
            malm_pkv_slot_release(&e->ms_pool, sid);
            e->last_error_code = MALM_ERR_KV_ALLOC;
            return 0u;
        }
        sl->rng_state = 0xCAFEBABE12345678ULL ^ ((uint64_t)(sid + 1u) * 0x9E3779B97F4A7C15ULL);
        sl->active    = 1u;
        ms_sync_page_table(e);
        *out_slot_id = sid;
        return 1u;
    }
}

void malm_qwen4_slot_release(uint64_t eng_handle, uint32_t slot_id, uint32_t save_prefix) {
    if (!eng_handle || slot_id >= MALM_MS_MAX_SLOTS) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (!e->ms_active || !e->ms_pool.slot_active[slot_id]) return;
        (void)flush_pending_post_cb(e);
        if (save_prefix && e->ms_slots[slot_id].len >= 64u &&
            !e->ms_slots[slot_id].corrupt && !e->last_cb_error && !e->ms_post_cb_error) {
            ms_save_slot_to_prefix_cache(e, slot_id, 0u);
        }
        malm_pkv_slot_release(&e->ms_pool, slot_id);
        ms_clear_slot_cpu(&e->ms_slots[slot_id]);
        ms_sync_page_table(e);
    }
}

void malm_qwen4_slot_set_sampling(
    uint64_t eng_handle,
    uint32_t slot_id,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed
) {
    if (!eng_handle || slot_id >= MALM_MS_MAX_SLOTS) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        MalmSlotState *sl = &e->ms_slots[slot_id];
        sl->temperature = (!isfinite(temperature) || temperature <= 0.0f) ? 0.0f : temperature;
        if (!isfinite(top_p)) {
            sl->top_p = 1.0f;
        } else if (top_p < 0.0f) {
            sl->top_p = 0.0f;
        } else if (top_p > 1.0f) {
            sl->top_p = 1.0f;
        } else {
            sl->top_p = top_p;
        }
        sl->top_k       = top_k;
        if (seed != 0ULL) sl->rng_state = seed;
    }
}

void malm_qwen4_slot_telemetry(
    uint64_t eng_handle,
    uint32_t slot_id,
    uint64_t *drafted_out,
    uint64_t *accepted_out,
    uint64_t *rounds_out
) {
    uint64_t dr = 0ULL, ac = 0ULL, rd = 0ULL;
    if (eng_handle && slot_id < MALM_MS_MAX_SLOTS) {
        @autoreleasepool {
            MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
            dr = e->ms_slots[slot_id].mtp_drafted;
            ac = e->ms_slots[slot_id].mtp_accepted;
            rd = e->ms_slots[slot_id].mtp_rounds;
        }
    }
    if (drafted_out)  *drafted_out  = dr;
    if (accepted_out) *accepted_out = ac;
    if (rounds_out)   *rounds_out   = rd;
}

void malm_qwen4_slot_set_tool_hints(
    uint64_t eng_handle,
    uint32_t slot_id,
    const uint32_t *packed,
    uint64_t n_u32
) {
    if (!eng_handle || slot_id >= MALM_MS_MAX_SLOTS) return;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        parse_tool_jump_hints(&e->ms_slots[slot_id].tool_hints, packed, n_u32);
    }
}

uint32_t malm_qwen4_multislot_can_admit(
    uint64_t eng_handle,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t max_total_toks
) {
    if (!eng_handle || !tokens || n_tokens == 0ULL) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        if (!e->ms_active) return 0u;
        uint32_t lim = (e->ms_max_slots >= 1u && e->ms_max_slots <= MALM_MS_MAX_SLOTS)
            ? e->ms_max_slots : MALM_MS_MAX_SLOTS;
        if (ms_active_slot_count(e) >= lim) return 0u;

        uint32_t max_paged_ctx  = ms_max_logical_ctx(e);
        uint32_t max_pool_pages = max_paged_ctx >> MALM_MS_PAGE_SHIFT;
        if (max_pool_pages == 0u || n_tokens > (uint64_t)max_paged_ctx) return 0u;

        uint32_t eff_end = (max_total_toks > max_paged_ctx) ? max_paged_ctx : max_total_toks;
        if ((uint64_t)eff_end < n_tokens) eff_end = (uint32_t)n_tokens;
        uint32_t new_pages = malm_pkv_pages_for_toks(eff_end);

        // Compute existing active slots' used + reserved future pages
        uint32_t used_pages   = e->ms_pool.total_pages - e->ms_pool.free_count;
        uint32_t future_pages = 0u;
        for (uint32_t s = 0u; s < MALM_MS_MAX_SLOTS; ++s) {
            if (!e->ms_pool.slot_active[s] || !e->ms_slots[s].active) continue;
            uint32_t s_end = e->ms_slots[s].reserved_end;
            if (s_end < e->ms_slots[s].len) s_end = e->ms_slots[s].len;
            uint32_t cur_p  = e->ms_pool.slot_num_pages[s];
            uint32_t want_p = malm_pkv_pages_for_toks(s_end);
            if (want_p > cur_p) future_pages += (want_p - cur_p);
            if (cur_p > 0u && (e->ms_slots[s].len & MALM_MS_PAGE_MASK) != 0u) {
                uint32_t last_pp = e->ms_pool.slot_pages[s][cur_p - 1u];
                if (last_pp < e->ms_pool.total_pages && e->ms_pool.refcnt[last_pp] > 1u) {
                    future_pages += 1u;
                }
            }
        }

        // Fast path: fits even without CoW sharing
        if (used_pages + future_pages + new_pages <= max_pool_pages) {
            return 1u;
        }

        // Estimate zero-copy CoW full-page savings against live siblings (exact match OR RAM snapshot match)
        uint32_t cow_full_pages = 0u;
        for (uint32_t other = 0u; other < MALM_MS_MAX_SLOTS; ++other) {
            if (!e->ms_pool.slot_active[other] || !e->ms_slots[other].active || e->ms_slots[other].corrupt || !e->ms_slots[other].tokens) continue;
            uint32_t olen = e->ms_slots[other].len;
            if (olen < MALM_MS_PAGE_TOKENS || olen != e->ms_pool.slot_len[other]) continue;
            if (e->has_mtp && !e->ms_slots[other].mtp_ready) continue;
            // Case 1a: exact sibling length match
            if ((uint64_t)olen < n_tokens &&
                memcmp(e->ms_slots[other].tokens, tokens, (size_t)olen * sizeof(uint32_t)) == 0) {
                uint32_t fp = olen >> MALM_MS_PAGE_SHIFT;
                if (fp > cow_full_pages) cow_full_pages = fp;
            }
            // Case 1b: RAM prefix snapshot held by this live sibling
            for (uint32_t i = 0u; i < MALM_PREFIX_SLOTS; ++i) {
                const MalmPrefixSlot *ps = &e->prefix_slots[i];
                if (ps->len >= MALM_MS_PAGE_TOKENS && ps->len <= olen && (uint64_t)ps->len < n_tokens &&
                    ps->img_sig == 0ULL && ps->rope_pos_delta == 0 && (!e->has_mtp || ps->mtp_ready) &&
                    ps->tokens &&
                    memcmp(ps->tokens, tokens, (size_t)ps->len * sizeof(uint32_t)) == 0 &&
                    memcmp(e->ms_slots[other].tokens, tokens, (size_t)ps->len * sizeof(uint32_t)) == 0) {
                    uint32_t fp = ps->len >> MALM_MS_PAGE_SHIFT;
                    if (fp > cow_full_pages) cow_full_pages = fp;
                }
            }
        }
        uint32_t eff_new = (new_pages > cow_full_pages) ? (new_pages - cow_full_pages) : 0u;
        return (used_pages + future_pages + eff_new <= max_pool_pages) ? 1u : 0u;
    }
}

uint32_t malm_qwen4_slot_commit_budget(uint64_t eng_handle, uint32_t slot_id, uint32_t max_total_toks) {
    if (!eng_handle || slot_id >= MALM_MS_MAX_SLOTS) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        if (!e->ms_active || !e->ms_pool.slot_active[slot_id] || !e->ms_slots[slot_id].active) {
            return 0u;
        }
        uint32_t max_paged_ctx  = ms_max_logical_ctx(e);
        uint32_t max_pool_pages = max_paged_ctx >> MALM_MS_PAGE_SHIFT;
        if (max_pool_pages == 0u) return 0u;

        uint32_t eff_end = (max_total_toks > max_paged_ctx) ? max_paged_ctx : max_total_toks;
        if (eff_end < e->ms_slots[slot_id].len) eff_end = e->ms_slots[slot_id].len;

        uint32_t prev_reserved = e->ms_slots[slot_id].reserved_end;
        e->ms_slots[slot_id].reserved_end = eff_end;

        uint32_t used_pages   = e->ms_pool.total_pages - e->ms_pool.free_count;
        uint32_t future_pages = 0u;
        for (uint32_t s = 0u; s < MALM_MS_MAX_SLOTS; ++s) {
            if (!e->ms_pool.slot_active[s] || !e->ms_slots[s].active) continue;
            uint32_t s_end = e->ms_slots[s].reserved_end;
            if (s_end < e->ms_slots[s].len) s_end = e->ms_slots[s].len;
            uint32_t cur_p  = e->ms_pool.slot_num_pages[s];
            uint32_t want_p = malm_pkv_pages_for_toks(s_end);
            if (want_p > cur_p) future_pages += (want_p - cur_p);
            if (cur_p > 0u && (e->ms_slots[s].len & MALM_MS_PAGE_MASK) != 0u) {
                uint32_t last_pp = e->ms_pool.slot_pages[s][cur_p - 1u];
                if (last_pp < e->ms_pool.total_pages && e->ms_pool.refcnt[last_pp] > 1u) {
                    future_pages += 1u;
                }
            }
        }

        uint32_t need_total_pages = used_pages + future_pages;
        if (need_total_pages > max_pool_pages) {
            e->ms_slots[slot_id].reserved_end = prev_reserved;
            e->last_error_code = MALM_ERR_NONE;
            return 0u;
        }
        if (need_total_pages > e->ms_pool.total_pages) {
            uint32_t want_toks = need_total_pages << MALM_MS_PAGE_SHIFT;
            if (!ms_ensure_ready_internal(eng_handle, e, want_toks, 0u)) {
                // Keep eff_end reserved if this is the sole active slot so can_admit cannot
                // undercount its future pages and admit a sibling onto a memory-starved pool.
                if (ms_active_slot_count(e) > 1u) {
                    e->ms_slots[slot_id].reserved_end = prev_reserved;
                }
                return 0u;
            }
        }
        return 1u;
    }
}

uint32_t malm_qwen4_slot_prepare_prefix(
    uint64_t eng_handle,
    uint32_t slot_id,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t sys_prefix_len,
    uint32_t *out_matched_toks,
    uint32_t *out_cache_source
) {
    if (out_matched_toks) *out_matched_toks = 0u;
    if (out_cache_source) *out_cache_source = 0u;
    if (!eng_handle || slot_id >= MALM_MS_MAX_SLOTS || !tokens || n_tokens == 0ULL) return 0u;
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        if (!e->ms_active || !e->ms_pool.slot_active[slot_id] || !e->ms_slots[slot_id].active) {
            e->last_error_code = MALM_ERR_INVALID_STATE;
            return 0u;
        }
        uint32_t max_paged_ctx = ms_max_logical_ctx(e);
        if (n_tokens > (uint64_t)max_paged_ctx) {
            e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
            return 0u;
        }
        if (flush_pending_post_cb(e)) return 0u;

        // If slot_id already held pages from a prior attempt, release & re-activate cleanly
        if (e->ms_pool.slot_num_pages[slot_id] > 0u || e->ms_pool.slot_len[slot_id] > 0u) {
            malm_pkv_slot_release(&e->ms_pool, slot_id);
            e->ms_pool.slot_active[slot_id] = 1u;
            e->ms_pool.slot_num_pages[slot_id] = 0u;
            e->ms_pool.slot_len[slot_id] = 0u;
        }

        MalmSlotState *sl = &e->ms_slots[slot_id];
        sl->sys_prefix_len = sys_prefix_len;
        sl->sys_anchored   = 0u;
        sl->len            = 0u;
        sl->corrupt        = 0u;
        sl->gdn_pend_cnt   = 0u;
        sl->gdn_pend_row0  = 0u;

        // 1. Search RAM prefix cache for longest match strictly < n_tokens,
        //    and also track the longest RAM match currently held by a live sibling (CoW fallback!).
        int32_t  best_ram = -1;
        uint32_t best_len = 0u;
        int32_t  best_cow_ram = -1;
        int32_t  best_cow_sib = -1;
        uint32_t best_cow_len = 0u;
        uint32_t disk_hit = 0u;
        for (uint32_t i = 0u; i < MALM_PREFIX_SLOTS; ++i) {
            MalmPrefixSlot *s = &e->prefix_slots[i];
            if (s->len > 0u && s->img_sig == 0ULL && s->rope_pos_delta == 0 &&
                (uint64_t)s->len < n_tokens && s->len < max_paged_ctx &&
                (!e->has_mtp || s->mtp_ready) && s->tokens &&
                memcmp(s->tokens, tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
                if (s->len > best_len) {
                    best_len = s->len;
                    best_ram = (int32_t)i;
                }
                if (s->len >= MALM_MS_PAGE_TOKENS && s->len > best_cow_len) {
                    for (uint32_t other = 0u; other < MALM_MS_MAX_SLOTS; ++other) {
                        if (other == slot_id) continue;
                        if (!e->ms_pool.slot_active[other] || !e->ms_slots[other].active ||
                            e->ms_slots[other].corrupt || !e->ms_slots[other].tokens) continue;
                        if (e->ms_slots[other].len >= s->len && e->ms_pool.slot_len[other] >= s->len &&
                            (!e->has_mtp || e->ms_slots[other].mtp_ready) &&
                            memcmp(e->ms_slots[other].tokens, tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
                            best_cow_ram = (int32_t)i;
                            best_cow_sib = (int32_t)other;
                            best_cow_len = s->len;
                            break;
                        }
                    }
                }
            }
        }

        // 2. Check NVMe persistent prefix cache for an even longer match
        if (e->disk_cache && n_tokens > 64ULL) {
            uint32_t max_match = (uint32_t)(n_tokens - 1ULL);
            if (max_match >= max_paged_ctx) max_match = max_paged_ctx - 1u;
            uint32_t max_pool_pages = max_paged_ctx >> MALM_MS_PAGE_SHIFT;
            uint32_t avail_pool_pages = e->ms_pool.free_count +
                ((max_pool_pages > e->ms_pool.total_pages) ? (max_pool_pages - e->ms_pool.total_pages) : 0u);
            uint32_t req_mtp = e->has_mtp ? 1u : 0u;
            MalmDiskCacheMatch dm;
            if (max_match > best_len &&
                malm_disk_cache_find_best_ex(e->disk_cache, tokens, (uint32_t)n_tokens,
                                             max_match, 0ULL, req_mtp, &dm) &&
                dm.n_tokens > best_len && dm.n_tokens < max_paged_ctx) {
                // Only load & evict RAM cache if the disk match can actually be materialized in the pool
                // (either via CoW sharing with an active sibling or via available/growable pool pages).
                int dm_can_cow = 0;
                if (dm.n_tokens >= MALM_MS_PAGE_TOKENS) {
                    for (uint32_t other = 0u; other < MALM_MS_MAX_SLOTS; ++other) {
                        if (other == slot_id) continue;
                        if (!e->ms_pool.slot_active[other] || !e->ms_slots[other].active ||
                            e->ms_slots[other].corrupt || !e->ms_slots[other].tokens) continue;
                        if (e->ms_slots[other].len >= dm.n_tokens && e->ms_pool.slot_len[other] >= dm.n_tokens &&
                            (!e->has_mtp || e->ms_slots[other].mtp_ready) &&
                            memcmp(e->ms_slots[other].tokens, tokens, (size_t)dm.n_tokens * sizeof(uint32_t)) == 0) {
                            dm_can_cow = 1;
                            break;
                        }
                    }
                }
                uint32_t dm_need_pages = dm_can_cow
                    ? (((dm.n_tokens & MALM_MS_PAGE_MASK) > 0u) ? 1u : 0u)
                    : malm_pkv_pages_for_toks(dm.n_tokens);
                if (dm_need_pages <= avail_pool_pages) {
                    size_t max_bytes = malm_prefix_max_bytes_limit();
                    MalmPrefixSnapshot loaded;
                    memset(&loaded, 0, sizeof(loaded));
                    if (malm_disk_cache_find_and_load_ex(e->disk_cache, tokens, (uint32_t)n_tokens,
                                                         max_match, 0ULL, req_mtp, &loaded) == MALM_DISK_CACHE_OK &&
                        loaded.len > best_len && loaded.len < max_paged_ctx &&
                        loaded.bytes_used <= max_bytes &&
                        (best_cow_ram < 0 || e->prefix_slots[best_cow_ram].bytes_used <= max_bytes - loaded.bytes_used)) {
                        // Preflight the protected CoW fallback too: a rejected import must not
                        // evict best_ram and leave its old match length pointing at empty state.
                        int32_t vic = find_lru_victim_slot(e, 1u, best_cow_ram);
                        if (vic < 0) vic = find_lru_victim_slot(e, 0u, best_cow_ram);
                        if (vic >= 0) {
                            evict_slot(e, (uint32_t)vic);
                            if (prefix_evict_until_fits(e, loaded.bytes_used, max_bytes, loaded.is_sys_anchor, vic, best_cow_ram)) {
                                e->prefix_slots[vic] = loaded;
                                e->prefix_slots[vic].last_used = ++e->prefix_lru_tick;
                                e->prefix_cache_bytes += loaded.bytes_used;
                                best_ram = vic;
                                best_len = loaded.len;
                                disk_hit = 1u;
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

        if (best_ram >= 0 && e->prefix_slots[best_ram].len != best_len) {
            best_ram = best_cow_ram;
            best_len = best_cow_len;
        }

        // 3. Check live sibling slots for exact-length match (sibling's GDN state IS at exact_len!)
        int32_t  exact_sib     = -1;
        uint32_t exact_sib_len = 0u;
        for (uint32_t other = 0u; other < MALM_MS_MAX_SLOTS; ++other) {
            if (other == slot_id) continue;
            if (!e->ms_pool.slot_active[other] || !e->ms_slots[other].active ||
                e->ms_slots[other].corrupt || !e->ms_slots[other].tokens) continue;
            uint32_t olen = e->ms_slots[other].len;
            if (olen >= MALM_MS_PAGE_TOKENS && olen > exact_sib_len && (uint64_t)olen < n_tokens &&
                olen == e->ms_pool.slot_len[other] && (!e->has_mtp || e->ms_slots[other].mtp_ready) &&
                memcmp(e->ms_slots[other].tokens, tokens, (size_t)olen * sizeof(uint32_t)) == 0) {
                exact_sib_len = olen;
                exact_sib = (int32_t)other;
            }
        }

        uint32_t matched_len  = 0u;
        uint32_t cache_source = 0u;

        // Case 1a: Live sibling has strictly longer exact-length match -> direct CoW share + GPU state copy!
        if (exact_sib >= 0 && exact_sib_len > best_len) {
            uint32_t other = (uint32_t)exact_sib;
            uint32_t need_free = ((exact_sib_len & MALM_MS_PAGE_MASK) > 0u) ? 1u : 0u;
            if (e->ms_pool.free_count < need_free) {
                uint32_t want_toks = (e->ms_pool.total_pages + need_free) << MALM_MS_PAGE_SHIFT;
                if (want_toks <= max_paged_ctx) {
                    (void)malm_qwen4_multislot_ensure_ready(eng_handle, want_toks);
                }
            }
            MalmPageCopyOp tail_op;
            uint32_t has_tail = 0u;
            if (malm_pkv_slot_share_prefix(&e->ms_pool, slot_id, other, exact_sib_len, &tail_op, &has_tail)) {
                ms_flush_pending_gdn_tapes(e, 1u << other);
                if (!e->last_cb_error) {
                    if (has_tail) ms_exec_page_copy(e, &tail_op);
                    ms_copy_slot_gpu_state(e, slot_id, other);
                    sl->engram_prev[0] = e->ms_slots[other].engram_prev[0];
                    sl->engram_prev[1] = e->ms_slots[other].engram_prev[1];
                    sl->mtp_ready      = e->ms_slots[other].mtp_ready;
                    matched_len  = exact_sib_len;
                    cache_source = 1u;
                } else {
                    malm_pkv_slot_release(&e->ms_pool, slot_id);
                    e->ms_pool.slot_active[slot_id] = 1u;
                    ms_sync_page_table(e);
                    return 0u;
                }
            }
        }

        // Case 1b: RAM/Disk snapshot matches AND a live sibling holds those exact KV pages ->
        //          Zero-copy CoW share of all full 256-tok KV pages + copy only 33.2 MiB mutable GDN/PLE state!
        if (matched_len == 0u && best_ram >= 0) {
            MalmPrefixSlot *src = &e->prefix_slots[best_ram];
            int32_t cow_sib = -1;
            if (best_len >= MALM_MS_PAGE_TOKENS) {
                for (uint32_t other = 0u; other < MALM_MS_MAX_SLOTS; ++other) {
                    if (other == slot_id) continue;
                    if (!e->ms_pool.slot_active[other] || !e->ms_slots[other].active || e->ms_slots[other].corrupt || !e->ms_slots[other].tokens) continue;
                    if (e->ms_slots[other].len >= best_len && e->ms_pool.slot_len[other] >= best_len &&
                        (!e->has_mtp || e->ms_slots[other].mtp_ready) &&
                        memcmp(e->ms_slots[other].tokens, tokens, (size_t)best_len * sizeof(uint32_t)) == 0) {
                        cow_sib = (int32_t)other;
                        break;
                    }
                }
            }

            if (cow_sib >= 0) {
                uint32_t need_free = ((best_len & MALM_MS_PAGE_MASK) > 0u) ? 1u : 0u;
                if (e->ms_pool.free_count < need_free) {
                    uint32_t want_toks = (e->ms_pool.total_pages + need_free) << MALM_MS_PAGE_SHIFT;
                    if (want_toks <= max_paged_ctx) {
                        (void)malm_qwen4_multislot_ensure_ready(eng_handle, want_toks);
                    }
                }
                MalmPageCopyOp tail_op;
                uint32_t has_tail = 0u;
                if (malm_pkv_slot_share_prefix(&e->ms_pool, slot_id, (uint32_t)cow_sib, best_len, &tail_op, &has_tail)) {
                    if (has_tail) ms_exec_page_copy(e, &tail_op);
                    ms_restore_prefix_state_only(e, slot_id, src);
                    src->last_used = ++e->prefix_lru_tick;
                    matched_len  = best_len;
                    cache_source = disk_hit ? 2u : 1u;
                }
            }

            // Case 2: RAM/Disk snapshot matches, no live sibling shares those pages -> scatter-copy into fresh pages!
            if (matched_len == 0u) {
                uint32_t need_pages = malm_pkv_pages_for_toks(best_len);
                if (e->ms_pool.free_count < need_pages) {
                    uint32_t extra = need_pages - e->ms_pool.free_count;
                    uint32_t want_toks = (e->ms_pool.total_pages + extra) << MALM_MS_PAGE_SHIFT;
                    if (want_toks <= max_paged_ctx) {
                        (void)malm_qwen4_multislot_ensure_ready(eng_handle, want_toks);
                    }
                }
                MalmPageCopyOp cow_op;
                uint32_t has_cow = 0u;
                if (malm_pkv_slot_ensure_writable(&e->ms_pool, slot_id, 0u, best_len, &cow_op, &has_cow)) {
                    ms_scatter_prefix_kv_to_slot(e, slot_id, src);
                    ms_restore_prefix_state_only(e, slot_id, src);
                    e->ms_pool.slot_len[slot_id] = best_len;
                    src->last_used = ++e->prefix_lru_tick;
                    matched_len  = best_len;
                    cache_source = disk_hit ? 2u : 1u;
                }
            }
            // Case 2b: If Case 2 could not materialize a longer unshared snapshot under tight pool budget,
            //          fall back to zero-copy CoW share against the longest live-sibling RAM snapshot!
            if (matched_len == 0u && best_cow_ram >= 0 && best_cow_ram != best_ram && best_cow_sib >= 0) {
                MalmPrefixSlot *csrc = &e->prefix_slots[best_cow_ram];
                uint32_t need_free = ((best_cow_len & MALM_MS_PAGE_MASK) > 0u) ? 1u : 0u;
                if (e->ms_pool.free_count < need_free) {
                    uint32_t want_toks = (e->ms_pool.total_pages + need_free) << MALM_MS_PAGE_SHIFT;
                    if (want_toks <= max_paged_ctx) {
                        (void)malm_qwen4_multislot_ensure_ready(eng_handle, want_toks);
                    }
                }
                MalmPageCopyOp tail_op;
                uint32_t has_tail = 0u;
                if (malm_pkv_slot_share_prefix(&e->ms_pool, slot_id, (uint32_t)best_cow_sib, best_cow_len, &tail_op, &has_tail)) {
                    if (has_tail) ms_exec_page_copy(e, &tail_op);
                    ms_restore_prefix_state_only(e, slot_id, csrc);
                    csrc->last_used = ++e->prefix_lru_tick;
                    matched_len  = best_cow_len;
                    cache_source = 1u;
                }
            }
        }

        // Case 3: Cold start (matched_len == 0)
        if (matched_len == 0u) {
            ms_zero_slot_gpu_state(e, slot_id);
            sl->engram_prev[0] = -1;
            sl->engram_prev[1] = -1;
            sl->mtp_ready      = 0u;
            sl->len            = 0u;
            e->ms_pool.slot_len[slot_id] = 0u;
        } else {
            if (sl->tokens) memcpy(sl->tokens, tokens, (size_t)matched_len * sizeof(uint32_t));
            sl->len = matched_len;
            e->ms_pool.slot_len[slot_id] = matched_len;
            e->prefix_hits++;
            e->prefix_tokens_saved += (uint64_t)matched_len;
        }

        ms_sync_page_table(e);
        sync_prefix_ram_stats(e);
        e->last_error_code = MALM_ERR_NONE;
        if (out_matched_toks) *out_matched_toks = matched_len;
        if (out_cache_source) *out_cache_source = cache_source;
        return 1u;
    }
}

int32_t malm_qwen4_slot_prefill_chunk(
    uint64_t eng_handle,
    uint32_t slot_id,
    const uint32_t *tokens, uint64_t n_tokens,
    uint32_t start_pos,
    uint32_t chunk_size,
    uint32_t *out_new_pos,
    uint32_t *out_first_tok
) {
    if (out_new_pos)   *out_new_pos   = start_pos;
    if (out_first_tok) *out_first_tok = 0u;
    if (!eng_handle || slot_id >= MALM_MS_MAX_SLOTS || !tokens || n_tokens == 0ULL ||
        (uint64_t)start_pos >= n_tokens) {
        return -1;
    }
    malm_ensure_interactive_qos();
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        e->last_cb_error   = 0u;
        e->engram_err_seen = malm_engram_io_errors(e->engram);

        if (!e->ms_active || !e->ms_pool.slot_active[slot_id] || !e->ms_slots[slot_id].active) {
            e->last_error_code = MALM_ERR_INVALID_STATE;
            return -1;
        }
        if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
            malm_qwen4_set_resident(eng_handle, 1u);
        }
        if (e->cancel_fd >= 0 && malm_eng_peer_closed(e->cancel_fd)) {
            return 2;
        }
        if (flush_pending_post_cb(e)) return -1;
        flush_pending_warmup_cb(e);
        ms_flush_pending_gdn_tapes(e, 1u << slot_id);
        if (e->last_cb_error) {
            e->last_error_code = MALM_ERR_GPU_CB;
            return -1;
        }

        uint32_t max_paged_ctx = ms_max_logical_ctx(e);
        if (n_tokens > (uint64_t)max_paged_ctx) {
            e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
            return -1;
        }
        if (!e->queue || !e->p_ple_conv_inject_ms || !e->p_gdn_conv1d_ms || !e->p_gdn_recur_ms_bf16 ||
            !e->p_qsa_qknorm_rope_kvstore_ms_q8 || !e->p_qsa_idx_topk512_ms) {
            e->last_error_code = MALM_ERR_INVALID_STATE;
            return -1;
        }

        MalmSlotState *slot = &e->ms_slots[slot_id];
        if (slot->corrupt || start_pos != slot->len) {
            e->last_error_code = MALM_ERR_INVALID_STATE;
            return -1;
        }
        uint32_t cs  = (chunk_size == 0u || chunk_size > MALM_MAX_BATCH) ? MALM_MAX_BATCH : chunk_size;
        uint32_t rem = (uint32_t)(n_tokens - (uint64_t)start_pos);
        uint32_t B   = (rem > cs) ? cs : rem;
        // Split cleanly at sys_prefix_len if requested so concurrent siblings share the anchor via CoW!
        if (slot->sys_prefix_len >= 512u && !slot->sys_anchored &&
            (uint64_t)slot->sys_prefix_len < n_tokens &&
            start_pos < slot->sys_prefix_len && start_pos + B > slot->sys_prefix_len) {
            B = slot->sys_prefix_len - start_pos;
        }
        uint32_t end_pos       = start_pos + B;
        uint32_t is_last_chunk = ((uint64_t)end_pos == n_tokens) ? 1u : 0u;

        // 1. Ensure writable physical KV pages for [start_pos .. end_pos), breaking CoW if needed!
        MalmPageCopyOp cow_op;
        uint32_t has_cow = 0u;
        if (!malm_pkv_slot_ensure_writable(&e->ms_pool, slot_id, start_pos, end_pos, &cow_op, &has_cow)) {
            uint32_t need_pages = malm_pkv_pages_for_toks(end_pos);
            uint32_t cur_pages  = e->ms_pool.slot_num_pages[slot_id];
            uint32_t extra = (need_pages > cur_pages) ? (need_pages - cur_pages + 1u) : 1u;
            uint32_t want_toks = (e->ms_pool.total_pages + extra) << MALM_MS_PAGE_SHIFT;
            if (want_toks > max_paged_ctx) want_toks = max_paged_ctx;
            if (want_toks <= (e->ms_pool.total_pages << MALM_MS_PAGE_SHIFT) ||
                !malm_qwen4_multislot_ensure_ready(eng_handle, want_toks) ||
                !malm_pkv_slot_ensure_writable(&e->ms_pool, slot_id, start_pos, end_pos, &cow_op, &has_cow)) {
                e->last_error_code = MALM_ERR_KV_ALLOC;
                return -1;
            }
        }
        if (has_cow) ms_exec_page_copy(e, &cow_op);
        ms_sync_page_table(e);

        // 2. Seed shared 2048-slot raw indexer K ring from slot's 16-slot decode ring
        if (start_pos > 0u) {
            ms_copy_idx_raw_slot_to_ring(e, slot_id, start_pos);
        }

        // 3. Prepare MalmBatchMeta & indexer pool items for [start_pos .. end_pos)
        MalmBatchMeta meta;
        memset(&meta, 0, sizeof(meta));
        meta.B                    = B;
        meta.n_slots              = 1u;
        meta.chunk_mode           = 1u;
        meta.mode                 = 0u;
        meta.max_pages_per_slot   = MALM_MS_MAX_PAGES_SLOT;
        meta.max_ctx_pages        = e->ms_pool.total_pages;
        meta.kv_stride_toks       = engine_kv_cap(e);
        meta.idx_pool_stride_blks = engine_idx_pool_blocks(engine_kv_cap(e));
        meta.raw_ring_stride      = MALM_IDX_RAW_RING;
        meta.raw_ring_mask        = MALM_IDX_RAW_RING - 1u;
        uint32_t max_n_vis        = end_pos >> 2;
        uint32_t max_b_sc         = (max_n_vis + 7u) & ~7u;
        if (max_b_sc < 8u) max_b_sc = 8u;
        meta.max_b_scores         = max_b_sc;
        meta.slot_ids[0]          = slot_id;
        meta.slot_row0[0]         = 0u;
        meta.slot_cnt[0]          = B;
        meta.slot_pend[0]         = 0u;
        meta.slot_emit[0]         = 0u;
        meta.slot_pos0[0]         = start_pos;

        uint32_t first_b      = start_pos >> 2;
        uint32_t tot_b        = end_pos >> 2;
        uint32_t n_pool_items = (tot_b > first_b && e->has_indexer && e->max_ctx > 2051u) ? (tot_b - first_b) : 0u;
        if (n_pool_items > 0u) {
            MalmIdxPoolItem *items = (MalmIdxPoolItem *)e->b_ms_pool_items.contents;
            for (uint32_t k = 0u; k < n_pool_items; ++k) {
                uint32_t lb = first_b + k;
                items[k].slot_id     = slot_id;
                items[k].logical_blk = lb;
                items[k].phys_blk    = malm_pkv_phys_blk(&e->ms_pool, slot_id, lb);
                items[k]._pad        = 0u;
            }
        }
        uint32_t any_sparse = (e->has_indexer && end_pos > 2051u) ? 1u : 0u;

        // 4. Upload chunk tokens & start overlapped async Engram fetch
        memcpy(e->b_tokens_in.contents, tokens + start_pos, (size_t)B * sizeof(uint32_t));
        uint32_t s_row0[1]   = { 0u };
        uint32_t s_cnt[1]    = { B };
        int32_t  s_prev[1][2] = { { slot->engram_prev[0], slot->engram_prev[1] } };
        uint64_t wait_val    = ++e->ple_event_val;
        malm_engram_fetch_multislot_async(
            e->engram, 1u, s_row0, s_cnt, s_prev,
            tokens + start_pos, B, 1u,
            (float *)e->b_emb_ple.contents,
            (__bridge void *)e->ple_event, wait_val
        );

        // 5. Encode 40-layer paged trunk forward pass (pipelined CBs for B >= 64!)
        uint32_t zero_prev4[4] = { 0u, 0u, 0u, 0u };
        const uint32_t split_layers = (B >= 64u && e->prefill_cb_layers > 0u && e->prefill_cb_layers < MALM_NUM_LAYERS)
            ? e->prefill_cb_layers : 0u;
        id<MTLCommandBuffer> cbs[42];
        uint32_t n_cbs = 0u;

        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        uint32_t dim = 2048u;
        [enc setComputePipelineState:e->p_embed_q5k_b];
        [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
        [enc setBuffer:e->b_R         offset:0 atIndex:1];
        [enc setBuffer:e->b_tokens_in offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(dim) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        ms_encode_layer_body(
            e, enc, 0u, 0u, 0u, &meta, zero_prev4, n_pool_items, any_sparse, max_n_vis, end_pos,
            0u, 0u, e->refs[1], 0u
        );
        [enc endEncoding];

        [cb encodeWaitForEvent:e->ple_event value:wait_val];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        encode_gemm_batch(e, enc, e->refs[5], e->b_emb_ple, 0, e->b_ple_K, 0, 2048u, 8192u, B);
        encode_gemm_batch(e, enc, e->refs[6], e->b_emb_ple, 0, e->b_ple_V, 0, 2048u, 2048u, B);
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_ple_gate_norm_b];
        [enc setBuffer:e->b_R        offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_K    offset:0 atIndex:1];
        [enc setBuffer:e->b_ple_V    offset:0 atIndex:2];
        [enc setBuffer:e->slabs[e->refs[7].slab_idx] offset:e->refs[7].offset atIndex:3];
        [enc setBuffer:e->slabs[e->refs[8].slab_idx] offset:e->refs[8].offset atIndex:4];
        [enc setBuffer:e->slabs[e->refs[9].slab_idx] offset:e->refs[9].offset atIndex:5];
        [enc setBuffer:e->b_ple_G    offset:0 atIndex:6];
        [enc setBuffer:e->b_ple_Ghat offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_ple_conv_inject_ms];
        [enc setBuffer:e->b_R           offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_G       offset:0 atIndex:1];
        [enc setBuffer:e->b_ple_Ghat    offset:0 atIndex:2];
        [enc setBuffer:e->b_ms_ple_hist offset:0 atIndex:3];
        [enc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
        [enc setBytes:&meta length:sizeof(meta) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        uint32_t gdn_idx = 1u, qsa_idx = 0u;
        for (uint32_t il = 1u; il < MALM_NUM_LAYERS; ++il) {
            uint32_t attn_norm_done = (il > 1u) ? 1u : 0u;
            uint32_t fuse_next = (il + 1u < MALM_NUM_LAYERS) ? 1u : (is_last_chunk ? 1u : 0u);
            MalmTensorRef next_norm = (il + 1u < MALM_NUM_LAYERS)
                ? e->refs[MALM_GLOBAL_SLOTS + (il + 1u) * MALM_LAYER_STRIDE]
                : e->refs[1];
            ms_encode_layer_body(
                e, enc, il, gdn_idx, qsa_idx, &meta, zero_prev4, n_pool_items, any_sparse, max_n_vis, end_pos,
                attn_norm_done, fuse_next, next_norm, 0u
            );
            if (((il + 1u) % 4u) != 0u) gdn_idx++;
            else qsa_idx++;

            if (split_layers && ((il + 1u) % split_layers) == 0u && (il + 1u) < MALM_NUM_LAYERS && n_cbs < 41u) {
                [enc endEncoding];
                [cb commit];
                cbs[n_cbs++] = cb;
                cb = [e->queue commandBufferWithUnretainedReferences];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
        }

        if (is_last_chunk) {
            encode_hc_mix_batch_after_norm(e, enc, e->refs[2], e->refs[3], 0u, B);
            uint64_t last_cur_off = (uint64_t)(B - 1u) * 2048ULL * sizeof(float);
            if (e->use_certified_lm && !(slot->temperature > 0.0f)) {
                encode_certified_lm_head(e, enc, e->b_cur, last_cur_off, 1u);
            } else {
                encode_gemv(e, enc, e->refs[4], e->b_cur, last_cur_off, e->b_logits, 0, 2048u, 248320u);
                enc_barrier(enc);
                if (!(slot->temperature > 0.0f)) {
                    uint32_t vocab = 248320u;
                    [enc setComputePipelineState:e->p_argmax1];
                    [enc setBuffer:e->b_logits  offset:0 atIndex:0];
                    [enc setBuffer:e->b_arg_val offset:0 atIndex:1];
                    [enc setBuffer:e->b_arg_idx offset:0 atIndex:2];
                    [enc setBytes:&vocab length:sizeof(vocab) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(256u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    enc_barrier(enc);

                    [enc setComputePipelineState:e->p_argmax2];
                    [enc setBuffer:e->b_arg_val offset:0 atIndex:0];
                    [enc setBuffer:e->b_arg_idx offset:0 atIndex:1];
                    [enc setBuffer:e->b_out_tok offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
            }
        }

        [enc endEncoding];
        [cb commit];
        cbs[n_cbs++] = cb;
        [cbs[n_cbs - 1u] waitUntilCompleted];
        malm_engram_wait(e->engram);

        for (uint32_t ci = 0u; ci < n_cbs; ++ci) {
            if (cbs[ci].error) {
                e->last_cb_error = 1u;
                e->last_error_code = MALM_ERR_GPU_CB;
                fprintf(stderr, "malm_multislot: prefill chunk CB[%u/%u] error: %s\n",
                        ci, n_cbs, cbs[ci].error.localizedDescription.UTF8String);
            }
        }
        if (e->last_cb_error || engine_check_engram_io_error(e)) {
            slot->corrupt = 1u;
            engine_reset_router_scratch(e);
            return -1;
        }
        if (is_last_chunk && e->use_certified_lm && slot->temperature <= 0.0f) {
            uint64_t last_cur_off = (uint64_t)(B - 1u) * 2048ULL * sizeof(float);
            resolve_certified_lm_overflow(e, e->b_cur, last_cur_off, 1u);
            if (e->last_cb_error) {
                slot->corrupt = 1u;
                e->last_error_code = MALM_ERR_GPU_CB;
                return -1;
            }
        }

        // 6. Stage last trunk row b_R[B-1] into b_mtp_h_next before blk.40 catch-up overwrites b_R!
        const size_t row_bytes = ms_mtp_h_slot_bytes();
        memcpy(e->b_mtp_h_next.contents,
               (const uint8_t *)e->b_R.contents + (size_t)(B - 1u) * row_bytes,
               row_bytes);

        uint32_t mtp_env_disable = (e->env_mtp_k_override == 0) ? 1u : 0u;
        if (e->has_mtp && !mtp_env_disable && (start_pos == 0u || slot->mtp_ready)) {
            if (ms_encode_mtp_kv_catchup_chunk_sync(e, slot_id, B, &meta, n_pool_items)) {
                memcpy((uint8_t *)e->b_ms_mtp_h_pending.contents + (size_t)slot_id * row_bytes,
                       e->b_mtp_h_next.contents, row_bytes);
                slot->mtp_ready = 1u;
            } else {
                slot->mtp_ready = 0u;
                if (e->last_cb_error) {
                    slot->corrupt = 1u;
                    if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
                    return -1;
                }
            }
        } else {
            memcpy((uint8_t *)e->b_ms_mtp_h_pending.contents + (size_t)slot_id * row_bytes,
                   e->b_mtp_h_next.contents, row_bytes);
        }

        // 7. Save trailing <= 16 raw indexer K vectors from shared ring back to slot's compact ring
        ms_copy_idx_raw_ring_to_slot(e, slot_id, end_pos);

        // 8. Commit slot CPU metadata
        if (slot->tokens) {
            memcpy(slot->tokens + start_pos, tokens + start_pos, (size_t)B * sizeof(uint32_t));
        }
        slot->len                  = end_pos;
        e->ms_pool.slot_len[slot_id] = end_pos;
        slot->engram_prev[0]       = s_prev[0][0];
        slot->engram_prev[1]       = s_prev[0][1];
        sync_engram_telemetry_stats(e);
        if (out_new_pos) *out_new_pos = end_pos;

        // 9. Optional system-prefix anchor snapshot so concurrent siblings CoW-share immediately!
        if (slot->sys_prefix_len >= 512u && !slot->sys_anchored &&
            end_pos == slot->sys_prefix_len && (uint64_t)end_pos < n_tokens) {
            ms_save_slot_to_prefix_cache(e, slot_id, 1u);
            slot->sys_anchored = 1u;
        }

        if (is_last_chunk) {
            uint32_t first_tok = (slot->temperature <= 0.0f)
                ? *(const uint32_t *)e->b_out_tok.contents
                : ms_sample_from_logits_slot(slot, (const float *)e->b_logits.contents, 248320u);
            if (out_first_tok) *out_first_tok = first_tok;
            if (end_pos >= 256u) {
                ms_save_slot_to_prefix_cache(e, slot_id, 0u);
            }
            if (e->cancel_fd >= 0 && malm_eng_peer_closed(e->cancel_fd)) return 2;
            return 1;
        }

        if (e->cancel_fd >= 0 && malm_eng_peer_closed(e->cancel_fd)) return 2;
        return 0;
    }
}

typedef int (*MalmMsMtpWaveFn)(
    MalmQwen4Engine *e,
    const uint32_t *w_sids,
    const uint32_t *w_pos,
    uint32_t B_w,
    uint32_t *out_vocab,
    uint32_t *out_n_base,
    uint32_t *out_spec_base
);

// Run up to max_K batched blk.40 MTP draft waves across active slots, permanently stopping any slot
// that drafts EOS (248046 / 248044) so it can never resume from uninitialized draft slots in later waves.
static void ms_draft_mtp_waves(
    MalmQwen4Engine *e,
    MalmMsMtpWaveFn wave_fn,
    const uint32_t *slot_ids,
    uint32_t ns,
    const uint32_t pos0[MALM_MS_MAX_SLOTS],
    const uint32_t K_slot[MALM_MS_MAX_SLOTS],
    uint32_t max_K,
    const uint32_t tj_used[MALM_MS_MAX_SLOTS],
    uint32_t draft_toks[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH],
    uint32_t draft_q_ids[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH][256],
    float    draft_q_probs[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH][256],
    uint32_t draft_q_keep[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH],
    float    draft_q_chosen_p[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH],
    uint32_t actual_K[MALM_MS_MAX_SLOTS],
    uint32_t ran_mtp_wave0[MALM_MS_MAX_SLOTS]
) {
    uint32_t draft_done[MALM_MS_MAX_SLOTS] = { 0u, 0u, 0u, 0u };
    for (uint32_t s = 0u; s < ns; ++s) {
        if (tj_used[s] || K_slot[s] == 0u ||
            draft_toks[s][0] == 248046u || draft_toks[s][0] == 248044u) {
            draft_done[s] = 1u;
        }
    }

    const size_t R_row_bytes = ms_mtp_h_slot_bytes();
    uint8_t *R_base = (uint8_t *)e->b_R.contents;
    const uint8_t *H_pend = (const uint8_t *)e->b_ms_mtp_h_pending.contents;

    for (uint32_t w = 0u; w < max_K; ++w) {
        uint32_t w_idx[MALM_MS_MAX_SLOTS];
        uint32_t w_sids[MALM_MS_MAX_SLOTS];
        uint32_t w_pos[MALM_MS_MAX_SLOTS];
        uint32_t w_toks[MALM_MS_MAX_SLOTS];
        uint32_t B_w = 0u;

        for (uint32_t s = 0u; s < ns; ++s) {
            if (draft_done[s] || w >= K_slot[s] || w != actual_K[s]) continue;
            uint32_t sid = slot_ids[s];
            w_idx[B_w]  = s;
            w_sids[B_w] = sid;
            w_pos[B_w]  = pos0[s] + w;
            w_toks[B_w] = draft_toks[s][w];
            const void *h_src = (w == 0u)
                ? (const void *)(H_pend + (size_t)sid * R_row_bytes)
                : (const void *)(R_base + (size_t)(24u + s) * R_row_bytes);
            memcpy(R_base + (size_t)(16u + B_w) * R_row_bytes, h_src, R_row_bytes);
            B_w++;
        }
        if (B_w == 0u) break;

        memcpy(e->b_tokens_in.contents, w_toks, (size_t)B_w * sizeof(uint32_t));
        uint32_t vocab = 0u, n_base = 0u, spec_base = 0u;
        if (!wave_fn(e, w_sids, w_pos, B_w, &vocab, &n_base, &spec_base)) {
            for (uint32_t bi = 0u; bi < B_w; ++bi) {
                uint32_t s = w_idx[bi];
                e->ms_slots[slot_ids[s]].mtp_ready = 0u;
                draft_done[s] = 1u;
            }
            break;
        }

        const float *all_l = (const float *)e->b_logits.contents;
        for (uint32_t bi = 0u; bi < B_w; ++bi) {
            uint32_t s   = w_idx[bi];
            MalmSlotState *slot = &e->ms_slots[slot_ids[s]];
            const float *row_l = all_l + (size_t)bi * (size_t)vocab;
            if (!(slot->temperature > 0.0f)) {
                uint32_t raw_tok = ms_argmax_f32(row_l, vocab);
                if (n_base < vocab && raw_tok >= n_base) {
                    raw_tok = spec_base + (raw_tok - n_base);
                }
                draft_toks[s][w + 1u] = raw_tok;
            } else {
                draft_q_keep[s][w] = ms_build_truncated_dist_slot(
                    slot, row_l, vocab, n_base, spec_base,
                    draft_q_ids[s][w], draft_q_probs[s][w]
                );
                float qp = 0.0f;
                draft_toks[s][w + 1u] = ms_draw_from_dist_slot(
                    slot, draft_q_ids[s][w], draft_q_probs[s][w], draft_q_keep[s][w], &qp
                );
                draft_q_chosen_p[s][w] = qp;
            }
            actual_K[s] = w + 1u;
            if (w == 0u) ran_mtp_wave0[s] = 1u;
            uint32_t drafted = draft_toks[s][w + 1u];
            if (drafted == 248046u || drafted == 248044u) {
                draft_done[s] = 1u;
            } else if (w + 1u < K_slot[s]) {
                // Save blk.40 output row b_R[bi] into scratch b_R[24 + s] for wave w + 1
                memcpy(R_base + (size_t)(24u + s) * R_row_bytes,
                       R_base + (size_t)bi * R_row_bytes, R_row_bytes);
            }
        }
    }
}

uint32_t malm_qwen4_step_batch(
    uint64_t eng_handle,
    const uint32_t *slot_ids, uint64_t n_slots,
    const uint32_t *last_toks, uint64_t last_toks_len,
    const uint32_t *max_new, uint64_t max_new_len,
    uint32_t *out_toks, uint64_t out_toks_cap,
    uint32_t *out_counts, uint64_t out_counts_cap,
    uint32_t *out_pos, uint64_t out_pos_cap
) {
    if (!eng_handle || !slot_ids || n_slots == 0ULL || n_slots > (uint64_t)MALM_MS_MAX_SLOTS) return 0u;
    if (!last_toks || last_toks_len < n_slots || !max_new || max_new_len < n_slots) return 0u;
    if (!out_toks || out_toks_cap < n_slots * 8ULL ||
        !out_counts || out_counts_cap < n_slots ||
        !out_pos || out_pos_cap < n_slots) {
        return 0u;
    }
    malm_ensure_interactive_qos();
    @autoreleasepool {
        MalmQwen4Engine *e = (__bridge MalmQwen4Engine *)(void *)(uintptr_t)eng_handle;
        e->last_error_code = MALM_ERR_NONE;
        e->last_cb_error   = 0u;
        e->engram_err_seen = malm_engram_io_errors(e->engram);

        if (!e->ms_active) {
            e->last_error_code = MALM_ERR_INVALID_STATE;
            return 0u;
        }
        if (__builtin_expect(!__atomic_load_n(&e->is_resident, __ATOMIC_ACQUIRE), 0)) {
            malm_qwen4_set_resident(eng_handle, 1u);
        }
        if (flush_pending_post_cb(e)) return 0u;
        flush_pending_warmup_cb(e);

        if (!e->queue || !e->p_ple_conv_inject_ms || !e->p_gdn_conv1d_ms || !e->p_gdn_recur_ms_bf16 ||
            !e->p_qsa_qknorm_rope_kvstore_ms_q8 || !e->p_qsa_idx_topk512_ms ||
            !e->p_ple_hist_adv_ms || !e->p_gdn_conv1d_adv_all30_ms) {
            e->last_error_code = MALM_ERR_INVALID_STATE;
            return 0u;
        }

        const uint32_t ns = (uint32_t)n_slots;
        const uint32_t max_paged_ctx = ms_max_logical_ctx(e);
        uint32_t batch_mask = 0u;
        uint32_t pos0[MALM_MS_MAX_SLOTS];
        for (uint32_t s = 0u; s < ns; ++s) {
            uint32_t sid = slot_ids[s];
            if (sid >= MALM_MS_MAX_SLOTS || (batch_mask & (1u << sid)) != 0u ||
                !e->ms_pool.slot_active[sid] || !e->ms_slots[sid].active || e->ms_slots[sid].corrupt) {
                e->last_error_code = MALM_ERR_INVALID_STATE;
                return 0u;
            }
            batch_mask |= (1u << sid);
            pos0[s] = e->ms_slots[sid].len;
            if (pos0[s] >= max_paged_ctx) {
                e->last_error_code = MALM_ERR_CTX_EXHAUSTED;
                return 0u;
            }
        }

        // 1. Determine per-slot Mode C1 draft budget K_slot[s] (total verify B = sum(1 + K_slot[s]) <= 8!)
        uint32_t mtp_env_disable = (e->env_mtp_k_override == 0) ? 1u : 0u;
        uint32_t K_cap[MALM_MS_MAX_SLOTS] = { 0u, 0u, 0u, 0u };
        if (ns == 1u) {
            K_cap[0] = 5u;
        } else if (ns == 2u) {
            K_cap[0] = 3u; K_cap[1] = 3u;
        } else if (ns == 3u) {
            K_cap[0] = 2u; K_cap[1] = 2u; K_cap[2] = 1u;
        } else {
            K_cap[0] = 1u; K_cap[1] = 1u; K_cap[2] = 1u; K_cap[3] = 1u;
        }

        uint32_t K_slot[MALM_MS_MAX_SLOTS] = { 0u, 0u, 0u, 0u };
        uint32_t max_K = 0u;
        for (uint32_t s = 0u; s < ns; ++s) {
            MalmSlotState *slot = &e->ms_slots[slot_ids[s]];
            if (!e->has_mtp || mtp_env_disable || !slot->mtp_ready || max_new[s] <= 1u) {
                K_slot[s] = 0u;
                continue;
            }
            uint32_t k = K_cap[s];
            if (e->env_mtp_k_override > 0 && k > (uint32_t)e->env_mtp_k_override) {
                k = (uint32_t)e->env_mtp_k_override;
            }
            if (k > max_new[s] - 1u) k = max_new[s] - 1u;
            uint32_t room = (max_paged_ctx > pos0[s] + 1u) ? (max_paged_ctx - 1u - pos0[s]) : 0u;
            if (k > room) k = room;
            K_slot[s] = k;
            if (k > max_K) max_K = k;
        }

        // 2. Ensure writable physical KV pages for every slot's [pos0[s] .. pos0[s] + 1 + K_slot[s])
        for (uint32_t s = 0u; s < ns; ++s) {
            uint32_t sid = slot_ids[s];
            uint32_t need_end = pos0[s] + 1u + K_slot[s];
            MalmPageCopyOp cow_op;
            uint32_t has_cow = 0u;
            if (!malm_pkv_slot_ensure_writable(&e->ms_pool, sid, pos0[s], need_end, &cow_op, &has_cow)) {
                uint32_t want_toks = (e->ms_pool.total_pages + 16u) << MALM_MS_PAGE_SHIFT;
                if (want_toks > max_paged_ctx) want_toks = max_paged_ctx;
                int ok = 0;
                if (want_toks > (e->ms_pool.total_pages << MALM_MS_PAGE_SHIFT) &&
                    malm_qwen4_multislot_ensure_ready(eng_handle, want_toks)) {
                    ok = malm_pkv_slot_ensure_writable(&e->ms_pool, sid, pos0[s], need_end, &cow_op, &has_cow);
                }
                if (!ok && K_slot[s] > 0u) {
                    K_slot[s] = 0u;
                    ok = malm_pkv_slot_ensure_writable(&e->ms_pool, sid, pos0[s], pos0[s] + 1u, &cow_op, &has_cow);
                }
                if (!ok) {
                    e->last_error_code = MALM_ERR_KV_ALLOC;
                    return 0u;
                }
            }
            if (has_cow) ms_exec_page_copy(e, &cow_op);
        }
        ms_sync_page_table(e);

        max_K = 0u;
        for (uint32_t s = 0u; s < ns; ++s) {
            if (K_slot[s] > max_K) max_K = K_slot[s];
        }

        // 3. Flush deferred GDN tapes of any active slot NOT in this batch before speculative verify swaps *_alt!
        if (max_K > 0u) {
            ms_flush_pending_gdn_tapes(e, ~batch_mask);
            if (e->last_cb_error) return 0u;
        }

        // 4. Draft tokens per slot: zero-cost XML tool-jump OR batched blk.40 MTP waves!
        uint32_t draft_toks[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH];
        memset(draft_toks, 0, sizeof(draft_toks));
        uint32_t draft_q_ids[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH][256];
        float    draft_q_probs[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH][256];
        uint32_t draft_q_keep[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH];
        float    draft_q_chosen_p[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH];
        uint32_t actual_K[MALM_MS_MAX_SLOTS]      = { 0u, 0u, 0u, 0u };
        uint32_t ran_mtp_wave0[MALM_MS_MAX_SLOTS] = { 0u, 0u, 0u, 0u };
        uint32_t tj_used[MALM_MS_MAX_SLOTS]       = { 0u, 0u, 0u, 0u };

        for (uint32_t s = 0u; s < ns; ++s) {
            draft_toks[s][0] = last_toks[s];
            if (K_slot[s] == 0u) continue;
            MalmSlotState *slot = &e->ms_slots[slot_ids[s]];
            uint32_t tj_k = propose_qwen4_tool_jump(
                slot->tokens, slot->len, last_toks[s], K_slot[s], &slot->tool_hints, draft_toks[s] + 1u
            );
            if (tj_k > 0u) {
                actual_K[s] = tj_k;
                tj_used[s]  = 1u;
                if (slot->temperature > 0.0f) {
                    for (uint32_t j = 0u; j < tj_k; ++j) {
                        draft_q_keep[s][j]     = 1u;
                        draft_q_ids[s][j][0]   = draft_toks[s][j + 1u];
                        draft_q_probs[s][j][0] = 1.0f;
                        draft_q_chosen_p[s][j] = 1.0f;
                    }
                }
            }
        }

        const double t_ms_p0 = e->env_spec_profile ? CFAbsoluteTimeGetCurrent() : 0.0;
        const size_t R_row_bytes = ms_mtp_h_slot_bytes();
        ms_draft_mtp_waves(
            e, ms_run_mtp_wave_sync, slot_ids, ns, pos0, K_slot, max_K, tj_used,
            draft_toks, draft_q_ids, draft_q_probs, draft_q_keep, draft_q_chosen_p,
            actual_K, ran_mtp_wave0
        );
        if (e->last_cb_error) {
            for (uint32_t s = 0u; s < ns; ++s) {
                e->ms_slots[slot_ids[s]].corrupt = 1u;
                e->ms_slots[slot_ids[s]].gdn_pend_cnt = 0u;
                e->ms_slots[slot_ids[s]].gdn_pend_row0 = 0u;
            }
            if (e->last_error_code == MALM_ERR_NONE) e->last_error_code = MALM_ERR_GPU_CB;
            return 0u;
        }

        // 5. Pack unified B <= 8 batch across all n_slots for 40-layer trunk forward/verify!
        MalmBatchMeta meta;
        memset(&meta, 0, sizeof(meta));
        uint32_t verify_toks[MALM_MS_MAX_BATCH];
        uint32_t prev_row0[4] = { 0u, 0u, 0u, 0u };
        uint32_t B          = 0u;
        uint32_t any_spec   = 0u;
        uint32_t any_sample = 0u;
        uint32_t max_pos    = 0u;
        MalmIdxPoolItem *pitems = (MalmIdxPoolItem *)e->b_ms_pool_items.contents;
        uint32_t n_pool_items   = 0u;

        for (uint32_t s = 0u; s < ns; ++s) {
            uint32_t sid = slot_ids[s];
            MalmSlotState *slot = &e->ms_slots[sid];
            uint32_t cnt = 1u + actual_K[s];
            if (actual_K[s] > 0u) any_spec = 1u;
            if (slot->temperature > 0.0f) any_sample = 1u;

            meta.slot_ids[s]  = sid;
            meta.slot_row0[s] = B;
            meta.slot_cnt[s]  = cnt;
            meta.slot_pend[s] = slot->gdn_pend_cnt;
            prev_row0[s]      = slot->gdn_pend_row0;
            meta.slot_pos0[s] = pos0[s];

            for (uint32_t k = 0u; k < cnt; ++k) {
                uint32_t bi = B++;
                uint32_t p  = pos0[s] + k;
                verify_toks[bi]       = draft_toks[s][k];
                meta.slot_id[bi]      = sid;
                meta.pos[bi]          = p;
                meta.row_in_slot[bi]  = k;
                if (p > max_pos) max_pos = p;
                if ((p & 3u) == 3u && e->has_indexer && e->max_ctx > 2051u) {
                    uint32_t lb = p >> 2;
                    pitems[n_pool_items].slot_id     = sid;
                    pitems[n_pool_items].logical_blk = lb;
                    pitems[n_pool_items].phys_blk    = malm_pkv_phys_blk(&e->ms_pool, sid, lb);
                    pitems[n_pool_items]._pad        = 0u;
                    n_pool_items++;
                }
            }
        }

        uint32_t max_seq   = max_pos + 1u;
        uint32_t max_n_vis = max_seq >> 2;
        uint32_t max_b_sc  = (max_n_vis + 7u) & ~7u;
        if (max_b_sc < 8u) max_b_sc = 8u;

        meta.B                    = B;
        meta.n_slots              = ns;
        meta.chunk_mode           = 0u;
        meta.mode                 = any_spec ? 2u : 0u;
        meta.max_pages_per_slot   = MALM_MS_MAX_PAGES_SLOT;
        meta.max_ctx_pages        = e->ms_pool.total_pages;
        meta.kv_stride_toks       = engine_kv_cap(e);
        meta.idx_pool_stride_blks = engine_idx_pool_blocks(engine_kv_cap(e));
        meta.raw_ring_stride      = MALM_MS_IDX_RAW_SLOTS;
        meta.raw_ring_mask        = MALM_MS_IDX_RAW_MASK;
        meta.max_b_scores         = max_b_sc;

        uint32_t any_sparse = (e->has_indexer && max_seq > 2051u) ? 1u : 0u;

        // 6. Coalesced async Engram fetch across all B rows (overlapped with Layer 0!)
        memcpy(e->b_tokens_in.contents, verify_toks, (size_t)B * sizeof(uint32_t));
        int32_t s_prev[MALM_MS_MAX_SLOTS][2];
        for (uint32_t s = 0u; s < ns; ++s) {
            s_prev[s][0] = e->ms_slots[slot_ids[s]].engram_prev[0];
            s_prev[s][1] = e->ms_slots[slot_ids[s]].engram_prev[1];
        }
        uint64_t wait_val = ++e->ple_event_val;
        malm_engram_fetch_multislot_async(
            e->engram, ns, meta.slot_row0, meta.slot_cnt, s_prev,
            verify_toks, B, any_spec ? 0u : 1u,
            (float *)e->b_emb_ple.contents,
            (__bridge void *)e->ple_event, wait_val
        );

        // 7. Execute ONE single 40-layer concurrent Metal command buffer!
        const double t_ms_p1 = e->env_spec_profile ? CFAbsoluteTimeGetCurrent() : 0.0;
        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        uint32_t dim = 2048u;
        [enc setComputePipelineState:e->p_embed_q5k_b];
        [enc setBuffer:e->slabs[e->refs[0].slab_idx] offset:e->refs[0].offset atIndex:0];
        [enc setBuffer:e->b_R         offset:0 atIndex:1];
        [enc setBuffer:e->b_tokens_in offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(dim) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        ms_encode_layer_body(
            e, enc, 0u, 0u, 0u, &meta, prev_row0, n_pool_items, any_sparse, max_n_vis, max_seq,
            0u, 0u, e->refs[1], any_spec
        );
        [enc endEncoding];

        [cb encodeWaitForEvent:e->ple_event value:wait_val];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        encode_gemm_batch(e, enc, e->refs[5], e->b_emb_ple, 0, e->b_ple_K, 0, 2048u, 8192u, B);
        encode_gemm_batch(e, enc, e->refs[6], e->b_emb_ple, 0, e->b_ple_V, 0, 2048u, 2048u, B);
        enc_barrier(enc);

        __unsafe_unretained id<MTLBuffer> ple_ghat_buf = (any_spec && e->b_ple_Ghat_spec) ? e->b_ple_Ghat_spec : e->b_ple_Ghat;
        [enc setComputePipelineState:e->p_ple_gate_norm_b];
        [enc setBuffer:e->b_R       offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_K   offset:0 atIndex:1];
        [enc setBuffer:e->b_ple_V   offset:0 atIndex:2];
        [enc setBuffer:e->slabs[e->refs[7].slab_idx] offset:e->refs[7].offset atIndex:3];
        [enc setBuffer:e->slabs[e->refs[8].slab_idx] offset:e->refs[8].offset atIndex:4];
        [enc setBuffer:e->slabs[e->refs[9].slab_idx] offset:e->refs[9].offset atIndex:5];
        [enc setBuffer:e->b_ple_G   offset:0 atIndex:6];
        [enc setBuffer:ple_ghat_buf offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        [enc setComputePipelineState:e->p_ple_conv_inject_ms];
        [enc setBuffer:e->b_R           offset:0 atIndex:0];
        [enc setBuffer:e->b_ple_G       offset:0 atIndex:1];
        [enc setBuffer:ple_ghat_buf     offset:0 atIndex:2];
        [enc setBuffer:e->b_ms_ple_hist offset:0 atIndex:3];
        [enc setBuffer:e->slabs[e->refs[10].slab_idx] offset:e->refs[10].offset atIndex:4];
        [enc setBytes:&meta length:sizeof(meta) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32u, ns, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        enc_barrier(enc);

        uint32_t gdn_idx = 1u, qsa_idx = 0u;
        for (uint32_t il = 1u; il < MALM_NUM_LAYERS; ++il) {
            uint32_t attn_norm_done = (il > 1u) ? 1u : 0u;
            uint32_t fuse_next = 1u;
            MalmTensorRef next_norm = (il + 1u < MALM_NUM_LAYERS)
                ? e->refs[MALM_GLOBAL_SLOTS + (il + 1u) * MALM_LAYER_STRIDE]
                : e->refs[1];
            ms_encode_layer_body(
                e, enc, il, gdn_idx, qsa_idx, &meta, prev_row0, n_pool_items, any_sparse, max_n_vis, max_seq,
                attn_norm_done, fuse_next, next_norm, any_spec
            );
            if (((il + 1u) % 4u) != 0u) gdn_idx++;
            else qsa_idx++;
        }

        // Final HC + LM head across all B rows
        encode_hc_mix_batch_after_norm(e, enc, e->refs[2], e->refs[3], 0u, B);
        if (!any_sample && e->use_certified_lm) {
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
            [enc dispatchThreadgroups:MTLSizeMake(256u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            enc_barrier(enc);

            [enc setComputePipelineState:e->p_argmax2_b];
            [enc setBuffer:e->b_arg_val offset:0 atIndex:0];
            [enc setBuffer:e->b_arg_idx offset:0 atIndex:1];
            [enc setBuffer:e->b_out_tok offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        malm_engram_wait(e->engram);
        const double t_ms_p2 = e->env_spec_profile ? CFAbsoluteTimeGetCurrent() : 0.0;

        if (cb.error || engine_check_engram_io_error(e)) {
            e->last_cb_error = 1u;
            engine_reset_router_scratch(e);
            for (uint32_t s = 0u; s < ns; ++s) {
                e->ms_slots[slot_ids[s]].corrupt       = 1u;
                e->ms_slots[slot_ids[s]].gdn_pend_cnt  = 0u;
                e->ms_slots[slot_ids[s]].gdn_pend_row0 = 0u;
            }
            if (cb.error) {
                e->last_error_code = MALM_ERR_GPU_CB;
                fprintf(stderr, "malm_multislot: step_batch verify CB error: %s\n",
                        cb.error.localizedDescription.UTF8String);
            }
            return 0u;
        }
        if (!any_sample && e->use_certified_lm) {
            resolve_certified_lm_overflow(e, e->b_cur, 0ULL, B);
            if (e->last_cb_error) {
                for (uint32_t s = 0u; s < ns; ++s) {
                    e->ms_slots[slot_ids[s]].corrupt = 1u;
                    e->ms_slots[slot_ids[s]].gdn_pend_cnt = 0u;
                    e->ms_slots[slot_ids[s]].gdn_pend_row0 = 0u;
                }
                e->last_error_code = MALM_ERR_GPU_CB;
                return 0u;
            }
        }

        // Previous step's deferred GDN tapes for all slots in this batch are now folded into b_ms_gdn_S!
        for (uint32_t s = 0u; s < ns; ++s) {
            e->ms_slots[slot_ids[s]].gdn_pend_cnt  = 0u;
            e->ms_slots[slot_ids[s]].gdn_pend_row0 = 0u;
        }

        // 8. Per-slot exact verification (greedy argmax OR lossless Leviathan rejection sampling!)
        const uint32_t *all_preds  = (const uint32_t *)e->b_out_tok.contents;
        const float    *all_logits = (const float *)e->b_logits.contents;
        uint32_t accepted_m[MALM_MS_MAX_SLOTS] = { 0u, 0u, 0u, 0u };

        for (uint32_t s = 0u; s < ns; ++s) {
            uint32_t sid = slot_ids[s];
            MalmSlotState *slot = &e->ms_slots[sid];
            uint32_t r0 = meta.slot_row0[s];
            uint32_t K  = actual_K[s];
            uint32_t m  = 0u;
            uint32_t *slot_out = out_toks + (size_t)s * 8ULL;

            if (!(slot->temperature > 0.0f)) {
                const uint32_t *preds = all_preds + r0;
                while (m < K && preds[m] == draft_toks[s][m + 1u] &&
                       draft_toks[s][m + 1u] != 248046u && draft_toks[s][m + 1u] != 248044u) {
                    slot_out[m] = draft_toks[s][m + 1u];
                    m++;
                }
                slot_out[m] = preds[m];
            } else {
                uint32_t p_ids[256];
                float    p_probs[256];
                uint32_t rejected = 0u;
                while (m < K) {
                    uint32_t p_keep = ms_build_truncated_dist_slot(
                        slot, all_logits + (size_t)(r0 + m) * 248320ULL,
                        248320u, 248320u, 248320u, p_ids, p_probs
                    );
                    uint32_t cand = draft_toks[s][m + 1u];
                    float p_x = lookup_dist_prob(p_ids, p_probs, p_keep, cand);
                    float q_x = draft_q_chosen_p[s][m];
                    float u   = (float)rng_uniform01(&slot->rng_state);
                    if (q_x > 0.0f && u * q_x < p_x) {
                        slot_out[m] = cand;
                        if (cand == 248046u || cand == 248044u) {
                            rejected = 1u;
                            break;
                        }
                        m++;
                    } else {
                        float res_probs[256];
                        float res_sum = 0.0f;
                        for (uint32_t a = 0u; a < p_keep; ++a) {
                            float qv = lookup_dist_prob(draft_q_ids[s][m], draft_q_probs[s][m], draft_q_keep[s][m], p_ids[a]);
                            float diff = p_probs[a] - qv;
                            res_probs[a] = (diff > 0.0f) ? diff : 0.0f;
                            res_sum += res_probs[a];
                        }
                        if (res_sum > 1e-12f) {
                            float inv_r = 1.0f / res_sum;
                            for (uint32_t a = 0u; a < p_keep; ++a) res_probs[a] *= inv_r;
                            slot_out[m] = ms_draw_from_dist_slot(slot, p_ids, res_probs, p_keep, NULL);
                        } else {
                            slot_out[m] = ms_draw_from_dist_slot(slot, p_ids, p_probs, p_keep, NULL);
                        }
                        rejected = 1u;
                        break;
                    }
                }
                if (!rejected) {
                    uint32_t p_keep = ms_build_truncated_dist_slot(
                        slot, all_logits + (size_t)(r0 + K) * 248320ULL,
                        248320u, 248320u, 248320u, p_ids, p_probs
                    );
                    slot_out[K] = ms_draw_from_dist_slot(slot, p_ids, p_probs, p_keep, NULL);
                }
            }

            uint32_t n_emit = m + 1u;
            accepted_m[s]      = m;
            meta.slot_emit[s]  = n_emit;
            out_counts[s]      = n_emit;
            out_pos[s]         = pos0[s] + n_emit;

            if (any_spec) {
                for (uint32_t t = 0u; t < n_emit; ++t) {
                    slot->engram_prev[0] = slot->engram_prev[1];
                    slot->engram_prev[1] = (int32_t)draft_toks[s][t];
                }
            } else {
                slot->engram_prev[0] = s_prev[s][0];
                slot->engram_prev[1] = s_prev[s][1];
            }
            if (slot->tokens && pos0[s] + n_emit <= e->max_ctx) {
                memcpy(slot->tokens + pos0[s], draft_toks[s], (size_t)n_emit * sizeof(uint32_t));
            }
            slot->len                 = pos0[s] + n_emit;
            e->ms_pool.slot_len[sid]  = pos0[s] + n_emit;

            slot->mtp_drafted  += (uint64_t)K;
            slot->mtp_accepted += (uint64_t)m;
            if (K > 0u) slot->mtp_rounds += 1u;

            e->mtp_drafted  += (uint64_t)K;
            e->mtp_accepted += (uint64_t)m;
            if (tj_used[s]) {
                e->tool_jump_rounds   += 1u;
                e->tool_jump_drafted  += (uint64_t)K;
                e->tool_jump_accepted += (uint64_t)m;
            }
        }
        if (any_spec) e->mtp_rounds += 1u;
        if (e->env_spec_profile) {
            uint32_t tot_emit = 0u;
            for (uint32_t s = 0u; s < ns; ++s) tot_emit += meta.slot_emit[s];
            fprintf(stderr, "ms_prof: ns=%u B=%u pos0=%u emit=%u draft=%.2fms trunk=%.2fms\n",
                    ns, B, pos0[0], tot_emit,
                    (t_ms_p1 - t_ms_p0) * 1e3,
                    (t_ms_p2 - t_ms_p1) * 1e3);
        }
        sync_decode_telemetry_stats(e);
        sync_engram_telemetry_stats(e);

        // 9. Stage blk.40 MTP KV catch-up rows (for accepted positions not yet exact in blk.40)
        //    and update each slot's b_ms_mtp_h_pending[sid] from its last accepted trunk row b_R[r0 + m]!
        uint32_t mtp_toks[MALM_MS_MAX_BATCH];
        uint32_t mtp_sids[MALM_MS_MAX_BATCH];
        uint32_t mtp_pos[MALM_MS_MAX_BATCH];
        uint32_t n_mtp_catchup = 0u;
        uint8_t *R_base = (uint8_t *)e->b_R.contents;
        uint8_t *H_pend = (uint8_t *)e->b_ms_mtp_h_pending.contents;

        for (uint32_t s = 0u; s < ns; ++s) {
            uint32_t sid    = slot_ids[s];
            uint32_t r0     = meta.slot_row0[s];
            uint32_t n_emit = meta.slot_emit[s];
            MalmSlotState *slot = &e->ms_slots[sid];
            if (e->has_mtp && slot->mtp_ready) {
                uint32_t j_start = ran_mtp_wave0[s] ? 1u : 0u;
                for (uint32_t j = j_start; j < n_emit && n_mtp_catchup < MALM_MS_MAX_BATCH; ++j) {
                    const void *h_src = (j == 0u)
                        ? (const void *)(H_pend + (size_t)sid * R_row_bytes)
                        : (const void *)(R_base + (size_t)(r0 + j - 1u) * R_row_bytes);
                    memcpy(R_base + (size_t)(16u + n_mtp_catchup) * R_row_bytes, h_src, R_row_bytes);
                    mtp_toks[n_mtp_catchup] = draft_toks[s][j];
                    mtp_sids[n_mtp_catchup] = sid;
                    mtp_pos[n_mtp_catchup]  = pos0[s] + j;
                    n_mtp_catchup++;
                }
            }
        }
        // Commit next b_ms_mtp_h_pending[sid] AFTER staging any j==0 old pending rows above!
        for (uint32_t s = 0u; s < ns; ++s) {
            uint32_t sid = slot_ids[s];
            uint32_t r0  = meta.slot_row0[s];
            memcpy(H_pend + (size_t)sid * R_row_bytes,
                   R_base + (size_t)(r0 + accepted_m[s]) * R_row_bytes,
                   R_row_bytes);
        }

        // 10. Commit async post-verify state advance CB (pending_post_cb) + swap lazy GDN tape!
        if (any_spec) {
            id<MTLBuffer> tmp_c = e->b_spec_qkv_conv;
            e->b_spec_qkv_conv = e->b_spec_qkv_conv_alt;
            e->b_spec_qkv_conv_alt = tmp_c;
            id<MTLBuffer> tmp_b = e->b_spec_beta_alpha;
            e->b_spec_beta_alpha = e->b_spec_beta_alpha_alt;
            e->b_spec_beta_alpha_alt = tmp_b;
            for (uint32_t s = 0u; s < ns; ++s) {
                uint32_t sid = slot_ids[s];
                e->ms_slots[sid].gdn_pend_cnt  = meta.slot_emit[s];
                e->ms_slots[sid].gdn_pend_row0 = meta.slot_row0[s];
            }
        }

        if (any_spec || n_mtp_catchup > 0u) {
            uint32_t n_mtp_pool = 0u;
            MalmBatchMeta pmeta;
            memset(&pmeta, 0, sizeof(pmeta));
            if (n_mtp_catchup > 0u) {
                memcpy(e->b_tokens_in.contents, mtp_toks, (size_t)n_mtp_catchup * sizeof(uint32_t));
                pmeta.B                    = n_mtp_catchup;
                pmeta.n_slots              = ns;
                pmeta.chunk_mode           = 0u;
                pmeta.mode                 = 0u;
                pmeta.max_pages_per_slot   = MALM_MS_MAX_PAGES_SLOT;
                pmeta.max_ctx_pages        = e->ms_pool.total_pages;
                pmeta.kv_stride_toks       = engine_kv_cap(e);
                pmeta.idx_pool_stride_blks = engine_idx_pool_blocks(engine_kv_cap(e));
                pmeta.raw_ring_stride      = MALM_MS_IDX_RAW_SLOTS;
                pmeta.raw_ring_mask        = MALM_MS_IDX_RAW_MASK;
                pmeta.layer_idx            = 10u;
                MalmIdxPoolItem *mpitems   = (MalmIdxPoolItem *)e->b_ms_pool_items.contents;
                for (uint32_t bi = 0u; bi < n_mtp_catchup; ++bi) {
                    pmeta.slot_id[bi] = mtp_sids[bi];
                    pmeta.pos[bi]     = mtp_pos[bi];
                    if ((mtp_pos[bi] & 3u) == 3u && e->has_indexer && e->max_ctx > 2051u) {
                        uint32_t lb = mtp_pos[bi] >> 2;
                        mpitems[n_mtp_pool].slot_id     = mtp_sids[bi];
                        mpitems[n_mtp_pool].logical_blk = lb;
                        mpitems[n_mtp_pool].phys_blk    = malm_pkv_phys_blk(&e->ms_pool, mtp_sids[bi], lb);
                        mpitems[n_mtp_pool]._pad        = 0u;
                        n_mtp_pool++;
                    }
                }
            }

            id<MTLCommandBuffer> pcb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            if (any_spec) {
                __unsafe_unretained id<MTLBuffer> spec_ghat = e->b_ple_Ghat_spec ? e->b_ple_Ghat_spec : e->b_ple_Ghat;
                [penc setComputePipelineState:e->p_ple_hist_adv_ms];
                [penc setBuffer:spec_ghat        offset:0 atIndex:0];
                [penc setBuffer:e->b_ms_ple_hist offset:0 atIndex:1];
                [penc setBytes:&meta length:sizeof(meta) atIndex:2];
                [penc dispatchThreadgroups:MTLSizeMake(32u, ns, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                [penc setComputePipelineState:e->p_gdn_conv1d_adv_all30_ms];
                [penc setBuffer:e->b_spec_qkvz     offset:0 atIndex:0];
                [penc setBuffer:e->b_ms_gdn_cstate offset:0 atIndex:1];
                [penc setBytes:&meta length:sizeof(meta) atIndex:2];
                [penc dispatchThreadgroups:MTLSizeMake(64u, 30u, ns) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }

            if (n_mtp_catchup > 0u) {
                // Barrier: p_gdn_conv1d_adv_all30_ms reads b_spec_qkvz [20.5..31.75) MiB,
                // which aliases b_mtp_eh_cat [0..64) MiB in scratch_heap!
                if (any_spec) enc_barrier(penc);

                const MalmTensorRef *L40 = &e->refs[MALM_GLOBAL_SLOTS + 40u * MALM_LAYER_STRIDE];
                [penc setComputePipelineState:e->p_mtp_embed_hnorm_b];
                [penc setBuffer:e->slabs[e->refs[0].slab_idx]  offset:e->refs[0].offset      atIndex:0];
                [penc setBuffer:e->b_R                         offset:16ULL * R_row_bytes    atIndex:1];
                [penc setBuffer:e->b_R                         offset:17ULL * R_row_bytes    atIndex:2];
                [penc setBuffer:e->b_tokens_in                 offset:0                      atIndex:3];
                [penc setBuffer:e->slabs[e->refs[11].slab_idx] offset:e->refs[11].offset     atIndex:4];
                [penc setBuffer:e->slabs[e->refs[12].slab_idx] offset:e->refs[12].offset     atIndex:5];
                [penc setBuffer:e->b_mtp_eh_cat                offset:0                      atIndex:6];
                [penc dispatchThreadgroups:MTLSizeMake(1u, n_mtp_catchup, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                enc_barrier(penc);

                encode_gemm_batch(e, penc, e->refs[13], e->b_mtp_eh_cat, 0, e->b_R, 0, 4096u, 2048u, n_mtp_catchup * 4u);
                enc_barrier(penc);

                encode_hc_mix_batch(e, penc, L40[0], L40[1], L40[2], 1u, n_mtp_catchup);

                encode_gemm_batch(e, penc, L40[15], e->b_cur, 0, e->b_K_raw, 0, 2048u, 512u, n_mtp_catchup);
                encode_gemm_batch(e, penc, L40[16], e->b_cur, 0, e->b_V_raw, 0, 2048u, 512u, n_mtp_catchup);
                if (e->has_indexer && e->max_ctx > 2051u && L40[21].elem_type != 0u) {
                    encode_gemm_batch(e, penc, L40[21], e->b_cur, 0, e->b_idx_k_raw_tmp, 0, 2048u, 128u, n_mtp_catchup);
                    enc_barrier(penc);

                    uint32_t op_flags = 2u;
                    [penc setComputePipelineState:e->p_qsa_idx_qk_store_ms];
                    [penc setBuffer:e->b_idx_q_raw             offset:0 atIndex:0];
                    [penc setBuffer:e->b_idx_k_raw_tmp         offset:0 atIndex:1];
                    [penc setBuffer:e->slabs[L40[22].slab_idx] offset:L40[22].offset atIndex:2];
                    [penc setBuffer:e->b_idx_q_rot             offset:0 atIndex:3];
                    [penc setBuffer:e->b_ms_idx_k_raw          offset:0 atIndex:4];
                    [penc setBytes:&pmeta length:sizeof(pmeta) atIndex:5];
                    [penc setBytes:&op_flags length:sizeof(op_flags) atIndex:6];
                    [penc dispatchThreadgroups:MTLSizeMake(1u, n_mtp_catchup, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                    enc_barrier(penc);

                    if (n_mtp_pool > 0u) {
                        uint64_t k_pool_off = 10ULL * (uint64_t)pmeta.idx_pool_stride_blks * 128ULL * sizeof(uint16_t);
                        [penc setComputePipelineState:e->p_qsa_idx_pool_ms];
                        [penc setBuffer:e->b_ms_idx_k_raw          offset:0          atIndex:0];
                        [penc setBuffer:e->slabs[L40[23].slab_idx] offset:L40[23].offset atIndex:1];
                        [penc setBuffer:e->b_idx_k_pool_cache      offset:k_pool_off atIndex:2];
                        [penc setBuffer:e->b_ms_pool_items         offset:0          atIndex:3];
                        [penc setBytes:&n_mtp_pool length:sizeof(n_mtp_pool)         atIndex:4];
                        [penc setBytes:&pmeta length:sizeof(pmeta) atIndex:5];
                        [penc dispatchThreadgroups:MTLSizeMake(n_mtp_pool, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                        enc_barrier(penc);
                    }
                } else {
                    enc_barrier(penc);
                }

                [penc setComputePipelineState:e->p_qsa_qknorm_rope_kvstore_ms_q8];
                [penc setBuffer:e->b_Q_full                offset:0 atIndex:0];
                [penc setBuffer:e->b_K_raw                 offset:0 atIndex:1];
                [penc setBuffer:e->b_V_raw                 offset:0 atIndex:2];
                [penc setBuffer:e->slabs[L40[17].slab_idx] offset:L40[17].offset atIndex:3];
                [penc setBuffer:e->slabs[L40[18].slab_idx] offset:L40[18].offset atIndex:4];
                [penc setBuffer:e->b_Q_rot                 offset:0 atIndex:5];
                [penc setBuffer:e->b_G_attn                offset:0 atIndex:6];
                [penc setBuffer:e->b_mtp_K_cache           offset:0 atIndex:7];
                [penc setBuffer:e->b_mtp_V_cache           offset:0 atIndex:8];
                [penc setBuffer:e->b_mtp_K_scales          offset:0 atIndex:9];
                [penc setBuffer:e->b_mtp_V_scales          offset:0 atIndex:10];
                [penc setBuffer:e->b_ms_page_table         offset:0 atIndex:11];
                [penc setBytes:&pmeta length:sizeof(pmeta) atIndex:12];
                [penc dispatchThreadgroups:MTLSizeMake(5u, n_mtp_catchup, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }

            [penc endEncoding];
            [pcb commit];
            e->pending_post_cb = pcb;
            e->pending_post_uses_tokens_in = (n_mtp_catchup > 0u) ? 1u : 0u;
        }

        return 1u;
    }
}

#endif // MALM_MULTISLOT_DRIVER_H
