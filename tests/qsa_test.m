// White-box Metal test. Use the actual encoders, including barriers and the CPU
// selection fallback, without loading model weights or exporting a test ABI.
#import "../metal/qwen4_engine.m"
#include <assert.h>

static void finish(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc) {
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
}

static void test_mtp_pending_row(MalmQwen4Engine *e) {
    const size_t stride = 8192 * sizeof(float);
    e->b_R = alloc_shared(e->device, MALM_MAX_BATCH * stride);
    e->b_mtp_h_pending = alloc_shared(e->device, stride);
    e->b_mtp_h_next = alloc_shared(e->device, stride);
    memset(e->b_mtp_h_pending.contents, 0, stride);
    const uint32_t rows[] = {255, 0, 6, 2};
    uint8_t expected = 0;
    for (size_t i = 0; i < sizeof(rows)/sizeof(rows[0]); i++) {
        uint8_t *trunk = e->b_R.contents;
        memset(trunk, 0xff, e->b_R.length);
        memset(trunk + rows[i] * stride, i + 1, stride);
        stage_mtp_row(e, rows[i]);
        // The projection clobbers the trunk while PLD still needs the old row.
        memset(trunk, 0, e->b_R.length);
        const uint8_t *pending = e->b_mtp_h_pending.contents;
        for (size_t j = 0; j < stride; j++) assert(pending[j] == expected);
        if (i == 1) continue; // Simulate failure before the command buffer completes.
        commit_mtp_row(e);
        expected = i + 1;
        pending = e->b_mtp_h_pending.contents;
        for (size_t j = 0; j < stride; j++) assert(pending[j] == expected);
    }
}

static void test_ring(MalmQwen4Engine *e) {
    // An identity projection makes each expected K row directly observable.
    MalmTensorRef layer[MALM_LAYER_STRIDE] = {0};
    layer[20].elem_type = layer[21].elem_type = 30; // BF16
    layer[22].slab_idx = layer[23].slab_idx = 1;
    e->slabs[0] = alloc_shared(e->device, 512 * 2048 * sizeof(uint16_t));
    e->slabs[1] = alloc_shared(e->device, 128 * sizeof(float));
    memset(e->slabs[0].contents, 0, e->slabs[0].length);
    for (int i = 0; i < 512; i++) ((uint16_t *)e->slabs[0].contents)[i * 2048 + i] = 0x3f80;
    for (int i = 0; i < 128; i++) ((float *)e->slabs[1].contents)[i] = 1.f;

    float *x = e->b_cur.contents;
    for (int i = 0; i < MALM_MAX_BATCH * 2048; i++) x[i] = (float)(i + 1);
    const uint32_t cases[][3] = {
        // pos0, batch, need Q
        {256, 256, 0}, {511, 1, 0}, {511, 3, 0}, {512, 40, 1}, {1022, 7, 1},
        {2046, 7, 1}, {1536, 768, 1},
    };
    for (int c = 0; c < sizeof(cases)/sizeof(cases[0]); c++) {
        uint32_t pos = cases[c][0], B = cases[c][1];
        memset(e->b_idx_k_raw_cache.contents, 0, e->b_idx_k_raw_cache.length);
        memset(e->b_idx_k_pool_cache.contents, 0, e->b_idx_k_pool_cache.length);
        memset(e->b_idx_q_rot.contents, 0, e->b_idx_q_rot.length);
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_qsa_indexer_update(e, enc, layer, 1, pos, B, cases[c][2]);
        finish(cb, enc);
        const float *raw = e->b_idx_k_raw_cache.contents;
        for (uint32_t row = 0; row < B; row++) {
            size_t slot = MALM_IDX_RAW_RING + (pos + row) % MALM_IDX_RAW_RING;
            assert(!memcmp(raw + slot * 128, x + row * 2048, 128 * sizeof(float)));
        }
        assert(raw[0] == 0.f);
        assert(raw[(MALM_IDX_RAW_RING + (pos + B) % MALM_IDX_RAW_RING) * 128] == 0.f);
        // The last 64 channels are normalized but do not use rotary embeddings.
        // Check the output of the downstream FP16 pool, including a wrap at slot 511.
        const __fp16 *pool = e->b_idx_k_pool_cache.contents;
        for (uint32_t block = pos / 4; block < (pos + B) / 4; block++) {
            size_t start = MALM_IDX_RAW_RING + (block * 4) % MALM_IDX_RAW_RING;
            float ss = 0.f, last = 0.f;
            for (size_t i = 0; i < 128; i++) {
                float mean = 0.f;
                for (size_t j = 0; j < 4; j++) mean += raw[(start + j) * 128 + i] * 0.25f;
                ss += mean * mean;
                last = mean;
            }
            float expected = last / sqrtf(ss / 128.f + 1e-6f);
            assert(fabsf((float)pool[(e->max_ctx / 4 + block) * 128 + 127] - expected) < 2e-3f);
        }
        if (cases[c][2]) assert(((const float *)e->b_idx_q_rot.contents)[127] > 0.f);
    }
}

static void quantize_fp16_to_q8(
    const __fp16 *src, int8_t *dst_q, __fp16 *dst_sc, size_t n_heads_total
) {
    for (size_t h = 0; h < n_heads_total; h++) {
        for (size_t blk = 0; blk < 8; blk++) {
            const __fp16 *in = src + h * 256 + blk * 32;
            int8_t *out = dst_q + h * 256 + blk * 32;
            float amax = 0.f;
            for (size_t i = 0; i < 32; i++) {
                float a = fabsf((float)in[i]);
                if (a > amax) amax = a;
            }
            __fp16 hsc = (__fp16)(amax * (1.f / 127.f));
            float fsc = (float)hsc;
            float inv = fsc > 0.f ? (1.f / fsc) : 0.f;
            dst_sc[h * 8 + blk] = hsc;
            for (size_t i = 0; i < 32; i++) {
                float v = (float)in[i] * inv;
                if (v > 127.f) v = 127.f;
                if (v < -127.f) v = -127.f;
                out[i] = (int8_t)lrintf(v);
            }
        }
    }
}

static void test_kvstore_q8(MalmQwen4Engine *e) {
    MalmTensorRef layer[MALM_LAYER_STRIDE] = {0};
    layer[17].slab_idx = 0; layer[17].offset = 0;
    layer[18].slab_idx = 0; layer[18].offset = 256 * sizeof(float);
    e->slabs[0] = alloc_shared(e->device, 512 * sizeof(float));
    float *w = e->slabs[0].contents;
    for (int i = 0; i < 512; i++) w[i] = 0.5f + 0.5f * ((float)(i % 31) / 31.f);

    const uint32_t Bmax = 8;
    e->b_Q_full = alloc_shared(e->device, Bmax * 8192 * sizeof(float));
    e->b_K_raw  = alloc_shared(e->device, Bmax * 512 * sizeof(float));
    e->b_V_raw  = alloc_shared(e->device, Bmax * 512 * sizeof(float));
    srand(123);
    for (size_t i = 0; i < Bmax * 8192; i++) ((float *)e->b_Q_full.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
    for (size_t i = 0; i < Bmax * 512; i++) {
        ((float *)e->b_K_raw.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
        ((float *)e->b_V_raw.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
    }
    // Zero out one 32-element block in V to test amax == 0 edge case.
    for (size_t i = 64; i < 96; i++) ((float *)e->b_V_raw.contents)[i] = 0.f;

    id<MTLBuffer> k_fp16 = alloc_shared(e->device, 256 * 512 * sizeof(__fp16));
    id<MTLBuffer> v_fp16 = alloc_shared(e->device, 256 * 512 * sizeof(__fp16));
    id<MTLBuffer> k_q8   = alloc_shared(e->device, 256 * 512 * sizeof(int8_t));
    id<MTLBuffer> v_q8   = alloc_shared(e->device, 256 * 512 * sizeof(int8_t));
    id<MTLBuffer> k_sc   = alloc_shared(e->device, 256 * 16 * sizeof(__fp16));
    id<MTLBuffer> v_sc   = alloc_shared(e->device, 256 * 16 * sizeof(__fp16));
    float *q_ref = malloc(Bmax * 4096 * sizeof(float));
    float *g_ref = malloc(Bmax * 4096 * sizeof(float));
    assert(q_ref && g_ref);

    const uint32_t cases[][3] = { {0, 1, 0}, {17, 1, 0}, {100, 7, 1} };
    for (size_t c = 0; c < sizeof(cases)/sizeof(cases[0]); c++) {
        uint32_t pos0 = cases[c][0], B = cases[c][1], is_batch = cases[c][2];
        e->kv_q8 = 0;
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_qsa_qknorm_rope_kvstore(e, enc, layer, k_fp16, v_fp16, nil, nil, 0, 0, pos0, B, is_batch);
        finish(cb, enc);
        memcpy(q_ref, e->b_Q_rot.contents, B * 4096 * sizeof(float));
        memcpy(g_ref, e->b_G_attn.contents, B * 4096 * sizeof(float));

        e->kv_q8 = 1;
        cb = [e->queue commandBuffer];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_qsa_qknorm_rope_kvstore(e, enc, layer, k_q8, v_q8, k_sc, v_sc, 0, 0, pos0, B, is_batch);
        finish(cb, enc);

        assert(!memcmp(q_ref, e->b_Q_rot.contents, B * 4096 * sizeof(float)));
        assert(!memcmp(g_ref, e->b_G_attn.contents, B * 4096 * sizeof(float)));

        const __fp16 *kf = k_fp16.contents, *vf = v_fp16.contents;
        const int8_t *kq = k_q8.contents, *vq = v_q8.contents;
        const __fp16 *ks = k_sc.contents, *vs = v_sc.contents;
        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t p = pos0 + bi;
            for (uint32_t hk = 0; hk < 2; hk++) {
                for (uint32_t d = 0; d < 256; d++) {
                    size_t idx = (p * 2u + hk) * 256u + d;
                    size_t sidx = (p * 2u + hk) * 8u + (d >> 5);
                    float kd = (float)kq[idx] * (float)ks[sidx];
                    float vd = (float)vq[idx] * (float)vs[sidx];
                    float ke = fabsf(kd - (float)kf[idx]);
                    float ve = fabsf(vd - (float)vf[idx]);
                    assert(isfinite(ke) && ke < 1e-2f);
                    assert(isfinite(ve) && ve < 1e-2f);
                }
            }
        }
    }
    e->kv_q8 = 0;
    free(q_ref);
    free(g_ref);
}

static void test_attention(MalmQwen4Engine *e, id<MTLBuffer> k_q8, id<MTLBuffer> v_q8,
                           id<MTLBuffer> k_sc, id<MTLBuffer> v_sc, uint32_t seq, uint32_t B) {
    const bool sparse = seq > 2051;
    const size_t bytes = B * 4096 * sizeof(float);
    float *reference = malloc(bytes);
    float *q8_ref = malloc(bytes);
    uint32_t *positions = malloc(B * MALM_QSA_MAX_SEL * sizeof(uint32_t));
    assert(reference && q8_ref && positions);
    id topk = e->p_qsa_idx_topk512;
    id batch = e->p_qsa_attn_causal_gqa8_b;
    id split = e->p_qsa_attn_causal_gqa8_sk;
    id batch_q8 = e->p_qsa_attn_causal_gqa8_b_q8;
    id split_q8 = e->p_qsa_attn_causal_gqa8_sk_q8;

    // 1. FP16 exact path (reference vs fast GQA-8)
    e->kv_q8 = 0;
    for (int fast = 0; fast <= 1; fast++) {
        e->p_qsa_idx_topk512 = fast ? topk : nil;
        e->p_qsa_attn_causal_gqa8_b = fast ? batch : nil;
        e->p_qsa_attn_causal_gqa8_sk = fast ? split : nil;
        memset(e->b_attn_o.contents, 0xff, bytes);
        memset(e->b_idx_sel_pos.contents, 0xff, e->b_idx_sel_pos.length);
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (sparse) {
            run_qsa_sparse_attention_sync(e, &cb, &enc, NULL, 0, e->b_K_cache, e->b_V_cache, 0, seq-B, B);
        } else {
            encode_qsa_dense_attn(e, enc, e->b_K_cache, e->b_V_cache, 0, seq-B, B);
        }
        finish(cb, enc);
        if (!fast) {
            memcpy(reference, e->b_attn_o.contents, bytes);
            memcpy(positions, e->b_idx_sel_pos.contents, B * MALM_QSA_MAX_SEL * sizeof(uint32_t));
        }
    }
    if (sparse) assert(!memcmp(positions, e->b_idx_sel_pos.contents, B * MALM_QSA_MAX_SEL * sizeof(uint32_t)));
    const float *actual = e->b_attn_o.contents;
    for (size_t i = 0; i < bytes / sizeof(float); i++) {
        float d = fabsf(actual[i] - reference[i]);
        if (!isfinite(d) || d > 2e-4f) {
            fprintf(stderr, "QSA FP16 seq=%u batch=%u index=%zu diff=%g\n", seq, B, i, d);
            exit(1);
        }
    }

    // 2. Q8_0 path (per-head Q8_0 reference vs GQA-8 Q8_0 fast path AND vs FP16 reference)
    e->kv_q8 = 1;
    for (int fast = 0; fast <= 1; fast++) {
        e->p_qsa_idx_topk512 = fast ? topk : nil;
        e->p_qsa_attn_causal_gqa8_b_q8 = fast ? batch_q8 : nil;
        e->p_qsa_attn_causal_gqa8_sk_q8 = fast ? split_q8 : nil;
        memset(e->b_attn_o.contents, 0xff, bytes);
        memset(e->b_idx_sel_pos.contents, 0xff, e->b_idx_sel_pos.length);
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (sparse) {
            run_qsa_sparse_attention_sync_ex(e, &cb, &enc, NULL, 0, k_q8, v_q8, k_sc, v_sc, 0, 0, seq-B, B);
        } else {
            encode_qsa_dense_attn_ex(e, enc, k_q8, v_q8, k_sc, v_sc, 0, 0, seq-B, B);
        }
        finish(cb, enc);
        if (!fast) memcpy(q8_ref, e->b_attn_o.contents, bytes);
    }
    if (sparse) assert(!memcmp(positions, e->b_idx_sel_pos.contents, B * MALM_QSA_MAX_SEL * sizeof(uint32_t)));
    const float *q8_actual = e->b_attn_o.contents;
    for (size_t i = 0; i < bytes / sizeof(float); i++) {
        float d_self = fabsf(q8_actual[i] - q8_ref[i]);
        if (!isfinite(d_self) || d_self > 5e-4f) {
            fprintf(stderr, "QSA Q8_0 self-check seq=%u batch=%u index=%zu diff=%g\n", seq, B, i, d_self);
            exit(1);
        }
        float d_fp16 = fabsf(q8_actual[i] - reference[i]);
        if (!isfinite(d_fp16) || d_fp16 > 1e-2f) {
            fprintf(stderr, "QSA Q8_0 vs FP16 seq=%u batch=%u index=%zu diff=%g\n", seq, B, i, d_fp16);
            exit(1);
        }
    }

    e->kv_q8 = 0;
    e->p_qsa_idx_topk512 = topk;
    e->p_qsa_attn_causal_gqa8_b = batch;
    e->p_qsa_attn_causal_gqa8_sk = split;
    e->p_qsa_attn_causal_gqa8_b_q8 = batch_q8;
    e->p_qsa_attn_causal_gqa8_sk_q8 = split_q8;
    free(reference);
    free(q8_ref);
    free(positions);
}

static void test_prefix_cache_q8(id<MTLDevice> dev) {
    MalmQwen4Engine *p = [MalmQwen4Engine new];
    p->device = dev;
    p->max_ctx = 128;
    p->kv_q8 = 1;
    p->has_indexer = 0;
    p->b_gdn_S = alloc_shared(dev, 4096);
    p->b_gdn_cstate = alloc_shared(dev, 1024);
    p->b_ple_hist = alloc_shared(dev, 1024);
    p->b_mtp_h_pending = alloc_shared(dev, 1024);
    size_t kv_1l = (size_t)p->max_ctx * 512;
    size_t sc_1l = (size_t)p->max_ctx * 32;
    p->b_K_cache = alloc_shared(dev, 10 * kv_1l);
    p->b_V_cache = alloc_shared(dev, 10 * kv_1l);
    p->b_K_scales = alloc_shared(dev, 10 * sc_1l);
    p->b_V_scales = alloc_shared(dev, 10 * sc_1l);
    p->b_mtp_K_cache = alloc_shared(dev, kv_1l);
    p->b_mtp_V_cache = alloc_shared(dev, kv_1l);
    p->b_mtp_K_scales = alloc_shared(dev, sc_1l);
    p->b_mtp_V_scales = alloc_shared(dev, sc_1l);
    p->live_tokens = calloc(p->max_ctx, sizeof(uint32_t));
    p->live_len = 80;
    for (uint32_t i = 0; i < p->live_len; i++) p->live_tokens[i] = 1000u + i;
    for (size_t i = 0; i < 10 * kv_1l; i++) {
        ((uint8_t *)p->b_K_cache.contents)[i] = (uint8_t)(i * 13 + 7);
        ((uint8_t *)p->b_V_cache.contents)[i] = (uint8_t)(i * 29 + 3);
    }
    for (size_t i = 0; i < 10 * sc_1l; i++) {
        ((uint8_t *)p->b_K_scales.contents)[i] = (uint8_t)(i * 7 + 11);
        ((uint8_t *)p->b_V_scales.contents)[i] = (uint8_t)(i * 19 + 5);
    }
    for (size_t i = 0; i < kv_1l; i++) {
        ((uint8_t *)p->b_mtp_K_cache.contents)[i] = (uint8_t)(i * 31 + 1);
        ((uint8_t *)p->b_mtp_V_cache.contents)[i] = (uint8_t)(i * 37 + 2);
    }
    for (size_t i = 0; i < sc_1l; i++) {
        ((uint8_t *)p->b_mtp_K_scales.contents)[i] = (uint8_t)(i * 41 + 3);
        ((uint8_t *)p->b_mtp_V_scales.contents)[i] = (uint8_t)(i * 43 + 4);
    }

    save_live_to_prefix_cache(p, 0u, -1);
    assert(p->prefix_slots[0].len == 80u);
    assert(p->prefix_slots[0].cap == 256u);
    assert(p->prefix_slots[0].K_scales[0] != NULL && p->prefix_slots[0].mtp_V_scales != NULL);
    // Verify exact 46.875% KV snapshot reduction on rounded cap=256 (22 * 256 * 544 vs 22 * 256 * 1024).
    size_t expected_kv = 22ULL * 256ULL * (512ULL + 32ULL);
    size_t expected_total = 256 * sizeof(uint32_t) + 4096 + 1024 + 1024 + 1024 + expected_kv;
    assert(p->prefix_slots[0].bytes_used == expected_total);

    // Also test incremental delta-copy 80 -> 100 with poisoned [0..79] in live buffers!
    for (uint32_t i = 80; i < 100; i++) p->live_tokens[i] = 1000u + i;
    p->live_len = 100;
    for (uint32_t l = 0; l < 10u; l++) {
        memset((uint8_t *)p->b_K_cache.contents + (size_t)l * kv_1l, 0x55, 80 * 512);
        memset((uint8_t *)p->b_K_scales.contents + (size_t)l * sc_1l, 0x55, 80 * 32);
    }
    save_live_to_prefix_cache(p, 0u, -1);
    assert(p->prefix_slots[0].len == 100u && p->prefix_slots[0].cap == 256u && p->prefix_delta_saves == 1u);

    memset(p->b_K_cache.contents, 0xaa, p->b_K_cache.length);
    memset(p->b_V_cache.contents, 0xaa, p->b_V_cache.length);
    memset(p->b_K_scales.contents, 0xaa, p->b_K_scales.length);
    memset(p->b_V_scales.contents, 0xaa, p->b_V_scales.length);
    memset(p->b_mtp_K_cache.contents, 0xaa, p->b_mtp_K_cache.length);
    memset(p->b_mtp_V_cache.contents, 0xaa, p->b_mtp_V_cache.length);
    memset(p->b_mtp_K_scales.contents, 0xaa, p->b_mtp_K_scales.length);
    memset(p->b_mtp_V_scales.contents, 0xaa, p->b_mtp_V_scales.length);

    restore_prefix_slot(p, 0u);
    for (uint32_t l = 0; l < 10u; l++) {
        for (size_t i = 0; i < 100 * 512; i++) {
            size_t off = (size_t)l * kv_1l + i;
            assert(((uint8_t *)p->b_K_cache.contents)[off] == (uint8_t)(off * 13 + 7));
            assert(((uint8_t *)p->b_V_cache.contents)[off] == (uint8_t)(off * 29 + 3));
        }
        for (size_t i = 0; i < 100 * 32; i++) {
            size_t off = (size_t)l * sc_1l + i;
            assert(((uint8_t *)p->b_K_scales.contents)[off] == (uint8_t)(off * 7 + 11));
            assert(((uint8_t *)p->b_V_scales.contents)[off] == (uint8_t)(off * 19 + 5));
        }
    }
    for (size_t i = 0; i < 100 * 512; i++) {
        assert(((uint8_t *)p->b_mtp_K_cache.contents)[i] == (uint8_t)(i * 31 + 1));
        assert(((uint8_t *)p->b_mtp_V_cache.contents)[i] == (uint8_t)(i * 37 + 2));
    }
    for (size_t i = 0; i < 100 * 32; i++) {
        assert(((uint8_t *)p->b_mtp_K_scales.contents)[i] == (uint8_t)(i * 41 + 3));
        assert(((uint8_t *)p->b_mtp_V_scales.contents)[i] == (uint8_t)(i * 43 + 4));
    }
}

static void test_pso_binary_archive(id<MTLDevice> dev, id<MTLLibrary> lib, uint64_t lib_hash) {
    assert(lib_hash != 0ULL);
    NSString *tmpDir = [NSString stringWithFormat:@"/tmp/malm_pso_test_%d", (int)getpid()];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm removeItemAtPath:tmpDir error:nil];
    setenv("MALM_PSO_CACHE_DIR", tmpDir.UTF8String, 1);

    NSArray<NSString *> *names = @[
        @"qsa_qknorm_rope_kvstore_q8", @"qsa_qknorm_rope_kvstore_batch_q8",
        @"qsa_attn_decode_dense_q8", @"qsa_attn_batch_causal_q8", @"qsa_attn_sparse_batch_q8",
        @"qsa_attn_sparse_gqa8_batch_q8", @"qsa_attn_sparse_gqa8_splitk_q8",
        @"qsa_attn_causal_gqa8_batch_q8", @"qsa_attn_causal_gqa8_splitk_q8",
        @"qsa_attn_splitk_reduce"
    ];

    uint32_t hits = 0, misses = 0;
    NSArray *cold = malm_build_psos_with_archive(dev, lib, lib_hash, names, &hits, &misses);
    assert(hits == 0u && misses == names.count);
    for (id p in cold) assert(p != [NSNull null]);

    NSArray *warm = malm_build_psos_with_archive(dev, lib, lib_hash, names, &hits, &misses);
    assert(hits == names.count && misses == 0u);
    for (id p in warm) assert(p != [NSNull null]);

    // Corrupt archive file and confirm clean recovery + rebuild.
    NSArray<NSString *> *files = [fm contentsOfDirectoryAtPath:tmpDir error:nil];
    assert(files.count == 1);
    NSString *archFile = [tmpDir stringByAppendingPathComponent:files[0]];
    [@"CORRUPT_MALM_BINARY_ARCHIVE" writeToFile:archFile atomically:YES encoding:NSUTF8StringEncoding error:nil];

    NSArray *recov = malm_build_psos_with_archive(dev, lib, lib_hash, names, &hits, &misses);
    assert(hits == 0u && misses == names.count);
    for (id p in recov) assert(p != [NSNull null]);

    NSArray *warm2 = malm_build_psos_with_archive(dev, lib, lib_hash, names, &hits, &misses);
    assert(hits == names.count && misses == 0u);
    for (id p in warm2) assert(p != [NSNull null]);

    unsetenv("MALM_PSO_CACHE_DIR");
    [fm removeItemAtPath:tmpDir error:nil];
}

static void gdn_cpu_step(
    const float *qkvz, const float *ba, const float *w_conv,
    const float *ssm_a, const float *dt_bias, const float *ssm_norm,
    float *cstate, float *S, float *y_out
) {
    float qkv[8192];
    for (uint32_t c = 0; c < 8192; ++c) {
        float s0 = cstate[0 * 8192 + c];
        float s1 = cstate[1 * 8192 + c];
        float s2 = cstate[2 * 8192 + c];
        float cur = qkvz[c];
        const float *wc = w_conv + c * 4;
        float y = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * cur;
        qkv[c] = y / (1.0f + expf(-y));
        cstate[0 * 8192 + c] = s1;
        cstate[1 * 8192 + c] = s2;
        cstate[2 * 8192 + c] = cur;
    }
    for (uint32_t h = 0; h < 32; ++h) {
        float *v = qkv + h * 128;
        float ss = 0.0f;
        for (uint32_t i = 0; i < 128; ++i) ss += v[i] * v[i];
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        for (uint32_t i = 0; i < 128; ++i) v[i] *= inv;
    }
    float o[4096];
    float inv_sqrt_d = 1.0f / sqrtf(128.0f);
    for (uint32_t hv = 0; hv < 32; ++hv) {
        uint32_t hk = hv & 15u;
        const float *q = qkv + hk * 128;
        const float *k = qkv + 2048 + hk * 128;
        float beta = 1.0f / (1.0f + expf(-ba[hv]));
        float x = ba[32 + hv] + dt_bias[hv];
        float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
        float decay = expf(ssm_a[hv] * sp);
        for (uint32_t dv = 0; dv < 128; ++dv) {
            float *s_row = S + (hv * 128 + dv) * 128;
            float m = 0.0f;
            for (uint32_t dk = 0; dk < 128; ++dk) {
                s_row[dk] *= decay;
                m += s_row[dk] * k[dk];
            }
            float delta = beta * (qkv[4096 + hv * 128 + dv] - m);
            float ov = 0.0f;
            for (uint32_t dk = 0; dk < 128; ++dk) {
                s_row[dk] += delta * k[dk];
                ov += s_row[dk] * q[dk];
            }
            o[hv * 128 + dv] = ov * inv_sqrt_d;
        }
        float ss = 0.0f;
        for (uint32_t dv = 0; dv < 128; ++dv) ss += o[hv * 128 + dv] * o[hv * 128 + dv];
        float inv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
        for (uint32_t dv = 0; dv < 128; ++dv) {
            float z = qkvz[8192 + hv * 128 + dv];
            float g = 1.0f / (1.0f + expf(-z));
            y_out[hv * 128 + dv] = (o[hv * 128 + dv] * inv * ssm_norm[dv]) * g;
        }
    }
}

static void assert_close(const char *tag, const float *a, const float *b, size_t n, float tol) {
    float md = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (!isfinite(d) || d > md) md = d;
    }
    if (!isfinite(md) || md > tol) {
        fprintf(stderr, "GDN check FAILED (%s): max_diff=%g > %g\n", tag, md, tol);
        exit(1);
    }
}

static void test_gdn_replay_and_fusions(MalmQwen4Engine *e) {
    const uint32_t maxB = 32; // Tests B=1, B=7 (seq), B=24 (par_batch >= 16)
    id<MTLBuffer> b_qkvz = alloc_shared(e->device, maxB * 12288 * sizeof(float));
    id<MTLBuffer> b_conv = alloc_shared(e->device, maxB * 8192 * sizeof(float));
    id<MTLBuffer> b_ba   = alloc_shared(e->device, maxB * 64 * sizeof(float));
    id<MTLBuffer> b_o    = alloc_shared(e->device, maxB * 4096 * sizeof(float));
    id<MTLBuffer> b_y    = alloc_shared(e->device, maxB * 4096 * sizeof(float));
    id<MTLBuffer> b_S    = alloc_shared(e->device, 32 * 128 * 128 * sizeof(float));
    id<MTLBuffer> b_cs   = alloc_shared(e->device, 3 * 8192 * sizeof(float));
    id<MTLBuffer> b_wc   = alloc_shared(e->device, 4 * 8192 * sizeof(float));
    id<MTLBuffer> b_a    = alloc_shared(e->device, 32 * sizeof(float));
    id<MTLBuffer> b_dt   = alloc_shared(e->device, 32 * sizeof(float));
    id<MTLBuffer> b_norm = alloc_shared(e->device, 128 * sizeof(float));

    srand(1337);
    void (^fill_r)(id<MTLBuffer>, float, float) = ^(id<MTLBuffer> buf, float scale, float bias) {
        float *p = (float *)buf.contents;
        for (size_t i = 0; i < buf.length / sizeof(float); ++i)
            p[i] = bias + scale * (2.f * rand() / (float)RAND_MAX - 1.f);
    };
    fill_r(b_qkvz, 0.5f, 0.0f);
    fill_r(b_ba,   0.5f, 0.0f);
    fill_r(b_wc,   0.3f, 0.0f);
    for (uint32_t i = 0; i < 32; ++i)
        ((float *)b_a.contents)[i] = -expf(-1.0f + 0.5f * (2.f * rand() / (float)RAND_MAX - 1.f));
    fill_r(b_dt,   0.2f, 0.0f);
    fill_r(b_norm, 0.1f, 1.0f);

    float *S_init = malloc(b_S.length);
    float *cs_init = malloc(b_cs.length);
    float *ref_S = malloc(b_S.length);
    float *ref_cs = malloc(b_cs.length);
    float *ref_y = malloc(maxB * 4096 * sizeof(float));
    assert(S_init && cs_init && ref_S && ref_cs && ref_y);
    for (size_t i = 0; i < b_S.length / 4; ++i) S_init[i] = 0.05f * (2.f * rand() / (float)RAND_MAX - 1.f);
    for (size_t i = 0; i < b_cs.length / 4; ++i) cs_init[i] = 0.25f * (2.f * rand() / (float)RAND_MAX - 1.f);

    // 1. Test B=1, B=7 (sequential conv+l2), B=24 (parallel conv+l2 + concurrent cstate tail) vs exact CPU ref
    const uint32_t test_Bs[] = { 1, 7, 24 };
    for (size_t bi = 0; bi < 3; ++bi) {
        uint32_t B = test_Bs[bi];
        memcpy(ref_S, S_init, b_S.length);
        memcpy(ref_cs, cs_init, b_cs.length);
        for (uint32_t t = 0; t < B; ++t) {
            gdn_cpu_step((const float *)b_qkvz.contents + t * 12288,
                         (const float *)b_ba.contents + t * 64,
                         (const float *)b_wc.contents, (const float *)b_a.contents,
                         (const float *)b_dt.contents, (const float *)b_norm.contents,
                         ref_cs, ref_S, ref_y + t * 4096);
        }

        memcpy(b_S.contents, S_init, b_S.length);
        memcpy(b_cs.contents, cs_init, b_cs.length);
        memset(b_y.contents, 0, b_y.length);
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (B == 1) {
            [enc setComputePipelineState:e->p_gdn_conv1d];
            [enc setBuffer:b_qkvz offset:0 atIndex:0]; [enc setBuffer:b_cs offset:0 atIndex:1];
            [enc setBuffer:b_wc offset:0 atIndex:2];   [enc setBuffer:b_conv offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            enc_barrier(enc);
            [enc setComputePipelineState:e->p_gdn_recur];
            [enc setBuffer:b_conv offset:0 atIndex:0]; [enc setBuffer:b_ba offset:0 atIndex:1];
            [enc setBuffer:b_a offset:0 atIndex:2];    [enc setBuffer:b_dt offset:0 atIndex:3];
            [enc setBuffer:b_S offset:0 atIndex:4];    [enc setBuffer:b_o offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(32,32,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            enc_barrier(enc);
            [enc setComputePipelineState:e->p_gdn_gate_norm];
            [enc setBuffer:b_o offset:0 atIndex:0];    [enc setBuffer:b_qkvz offset:0 atIndex:1];
            [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_y offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else {
            if (B >= 16u) {
                [enc setComputePipelineState:e->p_gdn_conv1d_par_b];
                [enc setBuffer:b_qkvz offset:0 atIndex:0]; [enc setBuffer:b_cs offset:0 atIndex:1];
                [enc setBuffer:b_wc offset:0 atIndex:2];   [enc setBuffer:b_conv offset:0 atIndex:3];
                [enc setBytes:&B length:sizeof(B) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(64, (B+7u)/8u, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                enc_barrier(enc);
                uint32_t tail_p[2] = { B, 1u };
                [enc setComputePipelineState:e->p_gdn_conv1d_b];
                [enc setBuffer:b_qkvz offset:0 atIndex:0]; [enc setBuffer:b_cs offset:0 atIndex:1];
                [enc setBuffer:b_wc offset:0 atIndex:2];   [enc setBuffer:b_conv offset:0 atIndex:3];
                [enc setBytes:tail_p length:sizeof(tail_p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            } else {
                uint32_t cp[2] = { B, 0u };
                [enc setComputePipelineState:e->p_gdn_conv1d_b];
                [enc setBuffer:b_qkvz offset:0 atIndex:0]; [enc setBuffer:b_cs offset:0 atIndex:1];
                [enc setBuffer:b_wc offset:0 atIndex:2];   [enc setBuffer:b_conv offset:0 atIndex:3];
                [enc setBytes:cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                enc_barrier(enc);
            }
            uint32_t rp[2] = { B, 0u };
            [enc setComputePipelineState:e->p_gdn_recur_b];
            [enc setBuffer:b_conv offset:0 atIndex:0]; [enc setBuffer:b_ba offset:0 atIndex:1];
            [enc setBuffer:b_a offset:0 atIndex:2];    [enc setBuffer:b_dt offset:0 atIndex:3];
            [enc setBuffer:b_S offset:0 atIndex:4];    [enc setBuffer:b_o offset:0 atIndex:5];
            [enc setBytes:rp length:sizeof(rp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(4,32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            enc_barrier(enc);
            [enc setComputePipelineState:e->p_gdn_gate_norm_b];
            [enc setBuffer:b_o offset:0 atIndex:0];    [enc setBuffer:b_qkvz offset:0 atIndex:1];
            [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_y offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(8,B,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        finish(cb, enc);
        assert_close("y_out", ref_y, (const float *)b_y.contents, (size_t)B * 4096, 1e-5f);
        assert_close("S",     ref_S, (const float *)b_S.contents, 32 * 128 * 128, 1e-5f);
        assert_close("cstate",ref_cs,(const float *)b_cs.contents, 3 * 8192, 0.0f);
    }

    // 2. Test ReplaySSM non-mutating verify (M=7, mode=2) + commit (mode=1) for EVERY m=0..6!
    const uint32_t K = 6, M = K + 1;
    for (uint32_t m = 0; m <= K; ++m) {
        uint32_t n_emit = m + 1u;
        memcpy(b_S.contents, S_init, b_S.length);
        memcpy(b_cs.contents, cs_init, b_cs.length);
        memset(b_y.contents, 0, b_y.length);

        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        uint32_t cp[2] = { M, 0u };
        [enc setComputePipelineState:e->p_gdn_conv1d_b];
        [enc setBuffer:b_qkvz offset:0 atIndex:0]; [enc setBuffer:b_cs offset:0 atIndex:1];
        [enc setBuffer:b_wc offset:0 atIndex:2];   [enc setBuffer:b_conv offset:0 atIndex:3];
        [enc setBytes:cp length:sizeof(cp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        enc_barrier(enc);
        uint32_t rp_ro[2] = { M, 2u };
        [enc setComputePipelineState:e->p_gdn_recur_b];
        [enc setBuffer:b_conv offset:0 atIndex:0]; [enc setBuffer:b_ba offset:0 atIndex:1];
        [enc setBuffer:b_a offset:0 atIndex:2];    [enc setBuffer:b_dt offset:0 atIndex:3];
        [enc setBuffer:b_S offset:0 atIndex:4];    [enc setBuffer:b_o offset:0 atIndex:5];
        [enc setBytes:rp_ro length:sizeof(rp_ro) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(4,32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_gdn_gate_norm_b];
        [enc setBuffer:b_o offset:0 atIndex:0];    [enc setBuffer:b_qkvz offset:0 atIndex:1];
        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_y offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8,M,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        finish(cb, enc);

        // S MUST remain BIT-IDENTICAL to S_init!
        assert(memcmp(b_S.contents, S_init, b_S.length) == 0);

        // Post-verify commit (concurrent cstate rollback if m < K + unconditional in-place S commit!)
        uint32_t need_rollback = (m < K) ? 1u : 0u;
        if (need_rollback) memcpy(b_cs.contents, cs_init, b_cs.length);
        cb = [e->queue commandBuffer];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        uint32_t rp_cm[2] = { n_emit, 1u };
        if (need_rollback) {
            [enc setComputePipelineState:e->p_gdn_conv1d_b];
            [enc setBuffer:b_qkvz offset:0 atIndex:0]; [enc setBuffer:b_cs offset:0 atIndex:1];
            [enc setBuffer:b_wc offset:0 atIndex:2];   [enc setBuffer:b_conv offset:0 atIndex:3];
            [enc setBytes:rp_cm length:sizeof(rp_cm) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        [enc setComputePipelineState:e->p_gdn_recur_b];
        [enc setBuffer:b_conv offset:0 atIndex:0]; [enc setBuffer:b_ba offset:0 atIndex:1];
        [enc setBuffer:b_a offset:0 atIndex:2];    [enc setBuffer:b_dt offset:0 atIndex:3];
        [enc setBuffer:b_S offset:0 atIndex:4];    [enc setBuffer:b_o offset:0 atIndex:5];
        [enc setBytes:rp_cm length:sizeof(rp_cm) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(4,32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        finish(cb, enc);

        memcpy(ref_S, S_init, b_S.length);
        memcpy(ref_cs, cs_init, b_cs.length);
        for (uint32_t t = 0; t < n_emit; ++t) {
            gdn_cpu_step((const float *)b_qkvz.contents + t * 12288,
                         (const float *)b_ba.contents + t * 64,
                         (const float *)b_wc.contents, (const float *)b_a.contents,
                         (const float *)b_dt.contents, (const float *)b_norm.contents,
                         ref_cs, ref_S, ref_y + t * 4096);
        }
        assert_close("replay_y", ref_y, (const float *)b_y.contents, (size_t)n_emit * 4096, 1e-5f);
        assert_close("replay_S", ref_S, (const float *)b_S.contents, 32 * 128 * 128, 1e-5f);
        assert(memcmp(b_cs.contents, ref_cs, b_cs.length) == 0);

        // Follow-up B=1 step at n_emit to prove committed state continuity!
        gdn_cpu_step((const float *)b_qkvz.contents + n_emit * 12288,
                     (const float *)b_ba.contents + n_emit * 64,
                     (const float *)b_wc.contents, (const float *)b_a.contents,
                     (const float *)b_dt.contents, (const float *)b_norm.contents,
                     ref_cs, ref_S, ref_y);
        cb = [e->queue commandBuffer];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:e->p_gdn_conv1d];
        [enc setBuffer:b_qkvz offset:(size_t)n_emit * 12288 * 4 atIndex:0]; [enc setBuffer:b_cs offset:0 atIndex:1];
        [enc setBuffer:b_wc offset:0 atIndex:2]; [enc setBuffer:b_conv offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_gdn_recur];
        [enc setBuffer:b_conv offset:0 atIndex:0]; [enc setBuffer:b_ba offset:(size_t)n_emit * 64 * 4 atIndex:1];
        [enc setBuffer:b_a offset:0 atIndex:2];    [enc setBuffer:b_dt offset:0 atIndex:3];
        [enc setBuffer:b_S offset:0 atIndex:4];    [enc setBuffer:b_o offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32,32,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_gdn_gate_norm];
        [enc setBuffer:b_o offset:0 atIndex:0];    [enc setBuffer:b_qkvz offset:(size_t)n_emit * 12288 * 4 atIndex:1];
        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_y offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        finish(cb, enc);
        assert_close("followup_y", ref_y, (const float *)b_y.contents, 4096, 1e-5f);
    }

    free(S_init); free(cs_init); free(ref_S); free(ref_cs); free(ref_y);
}

typedef struct {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} TestBlockQ6K;

static void fill_q6k_row(TestBlockQ6K *dst, uint32_t seed) {
    uint32_t s = seed ? seed : 1u;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        TestBlockQ6K *b = &dst[ib];
        __fp16 dh = (__fp16)(0.00025f * (1.0f + (float)((s >> 16) & 15u) * 0.08f));
        memcpy(&b->d, &dh, 2);
        for (uint32_t j = 0; j < 16u; ++j) {
            s = s * 1664525u + 1013904223u;
            b->scales[j] = (int8_t)(20 + (int)((s >> 24) & 63u));
        }
        for (uint32_t j = 0; j < 128u; ++j) {
            s = s * 1664525u + 1013904223u;
            b->ql[j] = (uint8_t)(s >> 24);
        }
        for (uint32_t j = 0; j < 64u; ++j) {
            s = s * 1664525u + 1013904223u;
            b->qh[j] = (uint8_t)(s >> 24);
        }
    }
}

static void dequant_q6k_row(const TestBlockQ6K *src, float *dst) {
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const TestBlockQ6K *b = &src[ib];
        __fp16 dh; memcpy(&dh, &b->d, 2);
        float d = (float)dh;
        float *out = dst + ib * 256u;
        for (uint32_t half_i = 0; half_i < 2u; ++half_i) {
            const uint8_t *ql = b->ql + half_i * 64u, *qh = b->qh + half_i * 32u;
            const int8_t *sc = b->scales + half_i * 8u;
            float *oh = out + half_i * 128u;
            for (uint32_t l = 0; l < 32u; ++l) {
                uint32_t is = l >> 4;
                oh[l +  0] = d * sc[is + 0] * (float)((int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                oh[l + 32] = d * sc[is + 2] * (float)((int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                oh[l + 64] = d * sc[is + 4] * (float)((int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                oh[l + 96] = d * sc[is + 6] * (float)((int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
        }
    }
}

static void test_certified_lm_head(MalmQwen4Engine *e) {
    @autoreleasepool {
        const uint32_t M = MALM_FULL_VOCAB;
        const uint32_t K = 2048u;
#define PIPE(field, name) e->field = make_pso(e->device, e->lib, @#name); assert(e->field)
        PIPE(p_gemv_q6_k, gemv_q6_k);
        PIPE(p_gemm_q6_k_b5, gemm_q6_k_b5);
        PIPE(p_gemm_q6_k_sg8, gemm_q6_k_sg8);
        PIPE(p_argmax1_b, argmax_vocab_stage1_batch);
        PIPE(p_argmax2_b, argmax_vocab_stage2_batch);
        PIPE(p_repack_q4_0_full, repack_q6k_to_q4_0_full);
        PIPE(p_gemv_q4_0_soa, gemv_q4_0_soa);
        PIPE(p_gemm_q4_0_b3, gemm_q4_0_soa_b3);
        PIPE(p_gemm_q4_0_sg8, gemm_q4_0_soa_sg8);
        PIPE(p_cert_xnorm, cert_lm_xnorm_reset);
        PIPE(p_cert_lb_top4, cert_lm_lb_top4_exact);
        PIPE(p_cert_collect, cert_lm_collect_survivors);
        PIPE(p_cert_prep_ind, cert_lm_prep_indirect);
        PIPE(p_cert_q6k_surv, cert_lm_q6k_survivors);
        PIPE(p_cert_q6k_fall, cert_lm_q6k_fallback);
        PIPE(p_cert_final_arg, cert_lm_final_argmax);
#undef PIPE

        id<MTLBuffer> w_q6k = alloc_shared(e->device, (size_t)M * 8ULL * sizeof(TestBlockQ6K));
        assert(w_q6k);
        e->slabs[2] = w_q6k;
        e->refs[4] = (MalmTensorRef){ .slab_idx = 2u, .elem_type = 14u, .offset = 0ULL };

        const uint32_t N_PROTO = 256u;
        TestBlockQ6K *protos = (TestBlockQ6K *)malloc((size_t)N_PROTO * 8u * sizeof(TestBlockQ6K));
        assert(protos);
        for (uint32_t r = 0; r < N_PROTO; ++r) fill_q6k_row(protos + r * 8u, 1009u + r * 7919u);
        TestBlockQ6K *wp = (TestBlockQ6K *)w_q6k.contents;
        uint32_t st = 0xDEADBEEFu;
        for (uint32_t r = 0; r < M; ++r) {
            if (r < N_PROTO) {
                memcpy(wp + r * 8u, protos + r * 8u, 8u * sizeof(TestBlockQ6K));
            } else {
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    st = st * 1664525u + 1013904223u;
                    wp[r * 8u + ib] = protos[((st >> 24) & (N_PROTO - 1u)) * 8u + ib];
                }
            }
        }
        // Exact tie rows (12345 == 54321) + all-zero edge row
        memcpy(wp + 54321u * 8u, wp + 12345u * 8u, 8u * sizeof(TestBlockQ6K));
        memset(wp + (M - 1u) * 8u, 0, 8u * sizeof(TestBlockQ6K));
        free(protos);

        e->b_draft_lm_qs   = alloc_shared(e->device, (size_t)M * 64ULL * 16ULL);
        e->b_draft_lm_sc   = alloc_shared(e->device, (size_t)M * 64ULL * sizeof(uint16_t));
        e->b_lm_sketch_err = alloc_shared(e->device, (size_t)M * sizeof(float));
        e->b_logits        = alloc_shared(e->device, MALM_MAX_SPEC_M * (size_t)M * sizeof(float));
        e->b_arg_val       = alloc_shared(e->device, MALM_MAX_SPEC_M * 256ULL * sizeof(float));
        e->b_arg_idx       = alloc_shared(e->device, MALM_MAX_SPEC_M * 256ULL * sizeof(uint32_t));
        e->b_out_tok       = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));
        e->b_cert_xnorm    = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(float));
        e->b_cert_lb_val   = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(float));
        e->b_cert_lb_idx   = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));
        e->b_cert_surv_cnt = alloc_shared(e->device, MALM_MAX_SPEC_M * sizeof(uint32_t));
        e->b_cert_surv_ids = alloc_shared(e->device, (size_t)MALM_MAX_SPEC_M * MALM_CERT_SURV_CAP * sizeof(uint32_t));
        e->b_cert_surv_val = alloc_shared(e->device, (size_t)MALM_MAX_SPEC_M * MALM_CERT_SURV_CAP * sizeof(float));
        e->b_cert_indirect = alloc_shared(e->device, 8ULL * sizeof(uint32_t));
        assert(e->b_draft_lm_qs && e->b_draft_lm_sc && e->b_lm_sketch_err && e->b_logits);

        // 1. Run full-248K GPU repack
        {
            uint32_t cfg[4] = { M, 0u, 0u, 0u };
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:e->p_repack_q4_0_full];
            [enc setBuffer:w_q6k              offset:0 atIndex:0];
            [enc setBuffer:e->b_draft_lm_qs   offset:0 atIndex:1];
            [enc setBuffer:e->b_draft_lm_sc   offset:0 atIndex:2];
            [enc setBuffer:e->b_lm_sketch_err offset:0 atIndex:3];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            finish(cb, enc);
        }

        // 2. Build 8 diverse test inputs: confident, tight, exact-tie (12345==54321), flat-noise (overflow!), + 8th slot
        float *xp = (float *)e->b_cur.contents;
        const uint32_t targets[8] = { 77u, 81919u, 248050u, 12345u, 200000u, 500u, 0u, 163840u };
        float wtmp[2048];
        for (uint32_t t = 0; t < 8u; ++t) {
            if (t == 6u) {
                // Pure random noise -> triggers overflow fallback (>4096 survivors)!
                for (uint32_t k = 0; k < K; ++k) {
                    st = st * 1664525u + 1013904223u;
                    xp[t * K + k] = ((float)(int32_t)st) * (1.0f / 2147483648.0f);
                }
            } else {
                dequant_q6k_row(wp + targets[t] * 8u, wtmp);
                double n2 = 0.0;
                for (uint32_t k = 0; k < K; ++k) n2 += (double)wtmp[k] * wtmp[k];
                float inv_n = 1.0f / (float)sqrt(n2);
                for (uint32_t k = 0; k < K; ++k) {
                    st = st * 1664525u + 1013904223u;
                    float noise = ((float)(int32_t)st) * (1.0f / 2147483648.0f) * 0.6f;
                    xp[t * K + k] = 14.0f * wtmp[k] * inv_n + noise;
                }
            }
        }

        // 3. Test exact argmax parity across B = 1, 2, 3, 4, 7, 8 (plus non-zero offset for B=1!)
        const uint32_t test_Bs[] = { 1u, 2u, 3u, 4u, 7u, 8u };
        for (size_t bi = 0; bi < sizeof(test_Bs)/sizeof(test_Bs[0]); ++bi) {
            uint32_t B = test_Bs[bi];
            uint32_t ref_toks[8] = {0};

            // Reference: exact Q6_K GEMV/GEMM + argmax
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_gemm_batch(e, enc, e->refs[4], e->b_cur, 0ULL, e->b_logits, 0ULL, K, M, B);
                enc_barrier(enc);
                uint32_t vocab = M;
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
                finish(cb, enc);
                memcpy(ref_toks, e->b_out_tok.contents, B * sizeof(uint32_t));
            }

            // Certified two-stage exact LM head
            memset(e->b_out_tok.contents, 0xff, B * sizeof(uint32_t));
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_certified_lm_head(e, enc, e->b_cur, 0ULL, B);
                finish(cb, enc);
            }
            const uint32_t *cert_toks = (const uint32_t *)e->b_out_tok.contents;
            const uint32_t *scnt = (const uint32_t *)e->b_cert_surv_cnt.contents;
            for (uint32_t t = 0; t < B; ++t) {
                if (cert_toks[t] != ref_toks[t]) {
                    fprintf(stderr, "Certified LM mismatch B=%u t=%u: cert=%u ref=%u surv=%u\n",
                            B, t, cert_toks[t], ref_toks[t], scnt[t]);
                    exit(1);
                }
            }
            if (B == 8u) {
                // Verify exact tie broke to lower index (12345, not 54321), noise triggered fallback, and 8th lane exact!
                assert(cert_toks[3] == 12345u);
                assert(cert_toks[7] == 163840u);
                assert(scnt[0] <= 32u);
                assert(scnt[6] > MALM_CERT_SURV_CAP);
                assert(scnt[7] <= 32u);
            }
        }

        // 4. Verify non-zero x_off (logits_mode == 1u last-token prefill path) on token index 2 (row 248050)
        {
            uint64_t off2 = 2ULL * K * sizeof(float);
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_certified_lm_head(e, enc, e->b_cur, off2, 1u);
            finish(cb, enc);
            assert(((const uint32_t *)e->b_out_tok.contents)[0] == 248050u);
        }

        // 5. Verify blk.40 shortlist reuse directly on the 248K sketch (rows 0..81919 + 248040..248167)
        {
            uint64_t off2 = 2ULL * K * sizeof(float); // targets row 248050 -> shortlist slot 81920 + 10 = 81930!
            uint32_t dims[4] = { K, MALM_DRAFT_VOCAB, MALM_DRAFT_VOCAB_BASE, MALM_DRAFT_VOCAB_SPEC_BASE };
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:e->p_gemv_q4_0_soa];
            [enc setBuffer:e->b_draft_lm_qs offset:0 atIndex:0];
            [enc setBuffer:e->b_draft_lm_sc offset:0 atIndex:1];
            [enc setBuffer:e->b_cur         offset:off2 atIndex:2];
            [enc setBuffer:e->b_logits      offset:0 atIndex:3];
            [enc setBytes:dims length:sizeof(dims) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((MALM_DRAFT_VOCAB + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            finish(cb, enc);
            const float *yl = (const float *)e->b_logits.contents;
            uint32_t best_i = 0; float best_v = -INFINITY;
            for (uint32_t i = 0; i < MALM_DRAFT_VOCAB; ++i) {
                if (yl[i] > best_v) { best_v = yl[i]; best_i = i; }
            }
            uint32_t mapped = (best_i >= MALM_DRAFT_VOCAB_BASE)
                ? (MALM_DRAFT_VOCAB_SPEC_BASE + (best_i - MALM_DRAFT_VOCAB_BASE)) : best_i;
            assert(mapped == 248050u);
        }

        // Release large test buffers immediately
        e->slabs[2] = nil;
        e->b_draft_lm_qs = nil; e->b_draft_lm_sc = nil; e->b_lm_sketch_err = nil;
        e->b_logits = nil; e->b_cert_surv_ids = nil; e->b_cert_surv_val = nil;
    }
}

static void assert_toks(const uint32_t *got, uint32_t n, const uint32_t *exp, uint32_t exp_n) {
    assert(n == exp_n);
    for (uint32_t i = 0; i < exp_n; ++i) assert(got[i] == exp[i]);
}

static void test_tool_jump_drafter(void) {
    // Exact verified Qwen4-35B-A3B token IDs from tiktoken.model:
    const uint32_t NL   = 198u;    // "\n"
    const uint32_t LT   = 27u;     // "<"
    const uint32_t EQ   = 28u;     // "="
    const uint32_t GT   = 29u;     // ">"
    const uint32_t CLOS = 510u;    // "</"
    const uint32_t FN   = 1628u;   // "function"
    const uint32_t PM   = 15704u;  // "parameter"
    const uint32_t TCS  = 248058u; // "<tool_call>"
    const uint32_t TCE  = 248059u; // "</tool_call>"
    const uint32_t THKS = 248068u; // "<think>"
    const uint32_t THKE = 248069u; // "</think>"
    const uint32_t T_EXECUTE  = 9951u;  // "execute"
    const uint32_t T_CMD      = 8445u;  // "cmd"
    const uint32_t T_TIMEOUT  = 13745u; // "timeout"
    const uint32_t T_EQ_READ  = 86779u; // "=read" (merged BPE token!)
    const uint32_t T_FILE     = 2378u;  // "_file"
    const uint32_t T_EQ_PATH  = 79114u; // "=path" (merged BPE token!)
    const uint32_t T_EDIT     = 3468u;  // "edit"
    const uint32_t T_OLD      = 787u;   // "old"
    const uint32_t T_STR      = 3773u;  // "_string"
    const uint32_t T_EQ_NEW   = 8083u;  // "=new" (merged BPE token!)
    const uint32_t T_PING     = 17597u; // "ping"
    const uint32_t T_LS       = 4577u;  // "ls"

    MalmToolJumpSchema empty = {0};
    uint32_t out[8] = {0};

    // 1. Outside <tool_call> and inside <think>: must NEVER fire (0 false triggers)
    const uint32_t h_think[] = { THKS, LT, FN, GT, NL, CLOS, PM, GT };
    assert(propose_qwen4_tool_jump(h_think, 8, GT, 6, &empty, out) == 0u);
    assert(propose_qwen4_tool_jump(h_think, 8, CLOS, 6, &empty, out) == 0u);
    assert(propose_qwen4_tool_jump(h_think, 8, NL, 6, &empty, out) == 0u);
    const uint32_t h_closed[] = { THKS, THKE, TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, CLOS, FN, GT, NL, TCE };
    assert(propose_qwen4_tool_jump(h_closed, 15, GT, 6, &empty, out) == 0u);
    assert(propose_qwen4_tool_jump(h_closed, 15, TCE, 6, &empty, out) == 0u);

    // 2. Zero-config universal transitions (works even with no schema registered)
    // 2a. <tool_call> -> \n<function (3 canonical tokens, avoids '=' BPE merge clash)
    {
        const uint32_t exp[] = { NL, LT, FN };
        uint32_t k = propose_qwen4_tool_jump(NULL, 0, TCS, 6, &empty, out);
        assert_toks(out, k, exp, 3);
    }
    // 2b. <tool_call>\n -> <function (2 canonical tokens)
    {
        const uint32_t h[] = { TCS };
        const uint32_t exp[] = { LT, FN };
        uint32_t k = propose_qwen4_tool_jump(h, 1, NL, 6, &empty, out);
        assert_toks(out, k, exp, 2);
    }
    // 2c. <tool_call>\n<function=read_file> -> \n<parameter (3 canonical tokens)
    {
        const uint32_t h[] = { TCS, NL, LT, FN, T_EQ_READ, T_FILE };
        const uint32_t exp[] = { NL, LT, PM };
        uint32_t k = propose_qwen4_tool_jump(h, 6, GT, 6, &empty, out);
        assert_toks(out, k, exp, 3);
    }
    // 2d. Inside parameter open '>' -> must return 0 (do NOT undercut blk.40 for 1-token '\n')
    {
        const uint32_t h[] = { TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, LT, PM, EQ, T_CMD };
        assert(propose_qwen4_tool_jump(h, 12, GT, 6, &empty, out) == 0u);
    }
    // 2e. Inside parameter value after HTML </div> then real '</' -> parameter>\n</function> (6 tokens!)
    {
        const uint32_t h[] = { TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, LT, PM, EQ, T_CMD, GT, NL, CLOS, 999u, GT, T_LS, NL };
        const uint32_t exp[] = { PM, GT, NL, CLOS, FN, GT };
        uint32_t k = propose_qwen4_tool_jump(h, 19, CLOS, 6, &empty, out);
        assert_toks(out, k, exp, 6);
    }
    // 2f. After </parameter> ('>') -> \n</function>\n</tool_call> (6 tokens!)
    {
        const uint32_t h[] = { TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, LT, PM, EQ, T_CMD, GT, NL, T_LS, NL, CLOS, PM };
        const uint32_t exp[] = { NL, CLOS, FN, GT, NL, TCE };
        uint32_t k = propose_qwen4_tool_jump(h, 18, GT, 6, &empty, out);
        assert_toks(out, k, exp, 6);
    }
    // 2g. After </parameter>\n -> </function>\n</tool_call> (5 tokens!)
    {
        const uint32_t h[] = { TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, LT, PM, EQ, T_CMD, GT, NL, T_LS, NL, CLOS, PM, GT };
        const uint32_t exp[] = { CLOS, FN, GT, NL, TCE };
        uint32_t k = propose_qwen4_tool_jump(h, 19, NL, 6, &empty, out);
        assert_toks(out, k, exp, 5);
    }
    // 2h. After </parameter>\n</ -> function>\n</tool_call> (4 tokens!)
    {
        const uint32_t h[] = { TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, LT, PM, EQ, T_CMD, GT, NL, T_LS, NL, CLOS, PM, GT, NL };
        const uint32_t exp[] = { FN, GT, NL, TCE };
        uint32_t k = propose_qwen4_tool_jump(h, 20, CLOS, 6, &empty, out);
        assert_toks(out, k, exp, 4);
    }
    // 2i. After </function> ('>') -> \n</tool_call> (2 tokens!) and after </function>\n -> </tool_call> (1 terminal token!)
    {
        const uint32_t h[] = { TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, CLOS, FN };
        const uint32_t exp[] = { NL, TCE };
        uint32_t k = propose_qwen4_tool_jump(h, 10, GT, 6, &empty, out);
        assert_toks(out, k, exp, 2);
        const uint32_t h2[] = { TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, CLOS, FN, GT };
        const uint32_t exp2[] = { TCE };
        uint32_t k2 = propose_qwen4_tool_jump(h2, 11, NL, 6, &empty, out);
        assert_toks(out, k2, exp2, 1);
    }
    // 2j. max_draft cap respected
    {
        const uint32_t exp[] = { NL, LT };
        uint32_t k = propose_qwen4_tool_jump(NULL, 0, TCS, 2, &empty, out);
        assert_toks(out, k, exp, 2);
        assert(propose_qwen4_tool_jump(NULL, 0, TCS, 1, &empty, out) == 0u);
    }

    // 3. Single-tool schema hints: execute(required=[cmd], optional=[timeout])
    {
        const uint32_t packed[] = {
            1u,                     // n_tools
            2u, EQ, T_EXECUTE,      // fn_toks: "=execute"
            2u, 1u,                 // n_params=2, n_required=1
            2u, EQ, T_CMD,          // param 0 (required): "=cmd"
            2u, EQ, T_TIMEOUT,      // param 1 (optional): "=timeout"
        };
        MalmToolJumpSchema sch = {0};
        parse_tool_jump_hints(&sch, packed, sizeof(packed)/sizeof(packed[0]));
        assert(sch.n_tools == 1u);
        assert(sch.tools[0].n_params == 2u && sch.tools[0].n_required == 1u);

        // <tool_call> -> \n<function=execute> (6 tokens in 1 pass!)
        const uint32_t exp1[] = { NL, LT, FN, EQ, T_EXECUTE, GT };
        assert_toks(out, propose_qwen4_tool_jump(NULL, 0, TCS, 6, &sch, out), exp1, 6);

        // <function=execute> -> \n<parameter=cmd> (6 tokens in 1 pass!)
        const uint32_t h2[] = { TCS, NL, LT, FN, EQ, T_EXECUTE };
        const uint32_t exp2[] = { NL, LT, PM, EQ, T_CMD, GT };
        assert_toks(out, propose_qwen4_tool_jump(h2, 6, GT, 6, &sch, out), exp2, 6);

        // After required `cmd` closes with '</', optional `timeout` is NOT forced -> closes </function>!
        const uint32_t h3[] = { TCS, NL, LT, FN, EQ, T_EXECUTE, GT, NL, LT, PM, EQ, T_CMD, GT, NL, T_LS, NL };
        const uint32_t exp3[] = { PM, GT, NL, CLOS, FN, GT };
        assert_toks(out, propose_qwen4_tool_jump(h3, 16, CLOS, 6, &sch, out), exp3, 6);
    }

    // 4. Multi-tool schema hints: [read_file(req=[path]), edit_file(req=[path, old_string, new_string]), ping(0 params)]
    {
        const uint32_t packed[] = {
            3u,
            // tool 0: read_file(path)
            2u, T_EQ_READ, T_FILE,
            1u, 1u,
            1u, T_EQ_PATH,
            // tool 1: edit_file(path, old_string, new_string)
            3u, EQ, T_EDIT, T_FILE,
            3u, 3u,
            1u, T_EQ_PATH,
            3u, EQ, T_OLD, T_STR,
            2u, T_EQ_NEW, T_STR,
            // tool 2: ping() (0 params)
            2u, EQ, T_PING,
            0u, 0u,
        };
        MalmToolJumpSchema sch = {0};
        parse_tool_jump_hints(&sch, packed, sizeof(packed)/sizeof(packed[0]));
        assert(sch.n_tools == 3u);

        // Multi-tool <tool_call> stays universal: \n<function (3 tokens)
        const uint32_t exp_open[] = { NL, LT, FN };
        assert_toks(out, propose_qwen4_tool_jump(NULL, 0, TCS, 6, &sch, out), exp_open, 3);

        // read_file matches merged BPE token '=read' + '_file' -> \n<parameter=path>\n (6 tokens!)
        const uint32_t h_rf[] = { TCS, NL, LT, FN, T_EQ_READ, T_FILE };
        const uint32_t exp_rf[] = { NL, LT, PM, T_EQ_PATH, GT, NL };
        assert_toks(out, propose_qwen4_tool_jump(h_rf, 6, GT, 6, &sch, out), exp_rf, 6);

        // edit_file after `path` closes with '</' -> jumps into `old_string`!
        const uint32_t h_ef1[] = {
            TCS, NL, LT, FN, EQ, T_EDIT, T_FILE, GT, NL,
            LT, PM, T_EQ_PATH, GT, NL, T_LS, NL
        };
        const uint32_t exp_ef1[] = { PM, GT, NL, LT, PM, EQ };
        assert_toks(out, propose_qwen4_tool_jump(h_ef1, 16, CLOS, 6, &sch, out), exp_ef1, 6);

        // edit_file out-of-order: `old_string` emitted first, `path` still required -> jumps to `=path`!
        const uint32_t h_ef_ooo[] = {
            TCS, NL, LT, FN, EQ, T_EDIT, T_FILE, GT, NL,
            LT, PM, EQ, T_OLD, T_STR, GT, NL, T_LS, NL, CLOS, PM
        };
        const uint32_t exp_ef_ooo[] = { NL, LT, PM, T_EQ_PATH, GT, NL };
        assert_toks(out, propose_qwen4_tool_jump(h_ef_ooo, 20, GT, 6, &sch, out), exp_ef_ooo, 6);

        // 0-arg tool ping() after <function=ping> -> \n</function>\n</tool_call> (6 tokens!)
        const uint32_t h_ping[] = { TCS, NL, LT, FN, EQ, T_PING };
        const uint32_t exp_ping[] = { NL, CLOS, FN, GT, NL, TCE };
        assert_toks(out, propose_qwen4_tool_jump(h_ping, 6, GT, 6, &sch, out), exp_ping, 6);
    }

    // 5. Truncated/malformed packed hints fail safely without crashing
    {
        const uint32_t bad[] = { 2u, 5u, 1u, 2u };
        MalmToolJumpSchema sch = {0};
        parse_tool_jump_hints(&sch, bad, 4);
        assert(sch.n_tools == 0u);
    }
}

static void cpu_topk512_ref(
    const float *sb, uint32_t pos, uint32_t *dst, uint32_t *out_len
) {
    uint32_t n_vis = (pos + 1u) >> 2;
    uint32_t out_n = 0;
    if (n_vis <= MALM_QSA_TOP_BLOCKS) {
        for (uint32_t p = 0; p <= pos; ++p) dst[out_n++] = p;
        *out_len = out_n;
        return;
    }
    ScoreIdx heap[MALM_QSA_TOP_BLOCKS];
    for (uint32_t k = 0; k < MALM_QSA_TOP_BLOCKS; ++k) {
        heap[k].score = sb[k];
        heap[k].blk = k;
    }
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
    *out_len = out_n;
}

static void test_fp16_indexer_and_prefix(MalmQwen4Engine *e) {
    // 1. Score accuracy vs FP32 reference across vector (B=1,2) and MMA (B=3,7,8,9,256)
    //    plus strict causal -INFINITY masking across block boundaries.
    const uint32_t max_b = e->max_ctx >> 2;
    float *k_f32 = malloc((size_t)max_b * 128u * sizeof(float));
    assert(k_f32);
    srand(2026);
    float *q_ptr = (float *)e->b_idx_q_rot.contents;
    for (uint32_t h = 0; h < MALM_MAX_BATCH * 4u; ++h) {
        float ss = 0.0f;
        for (uint32_t d = 0; d < 128u; ++d) {
            float v = 2.f * rand() / (float)RAND_MAX - 1.f;
            q_ptr[h * 128u + d] = v;
            ss += v * v;
        }
        float inv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
        for (uint32_t d = 0; d < 128u; ++d) q_ptr[h * 128u + d] *= inv;
    }
    __fp16 *k_f16 = (__fp16 *)e->b_idx_k_pool_cache.contents;
    for (uint32_t b = 0; b < max_b; ++b) {
        float ss = 0.0f;
        for (uint32_t d = 0; d < 128u; ++d) {
            float v = 2.f * rand() / (float)RAND_MAX - 1.f;
            k_f32[b * 128u + d] = v;
            ss += v * v;
        }
        float inv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
        for (uint32_t d = 0; d < 128u; ++d) {
            float v = k_f32[b * 128u + d] * inv;
            k_f32[b * 128u + d] = v;
            k_f16[b * 128u + d] = (__fp16)v;
        }
    }

    const uint32_t score_cases[][2] = {
        {2050, 1}, {2050, 2}, {2047, 3}, {2047, 7}, {2045, 9}, {7936, 256}
    };
    const float kScale = 1.0f / sqrtf(128.0f);
    for (size_t c = 0; c < sizeof(score_cases)/sizeof(score_cases[0]); ++c) {
        uint32_t pos0 = score_cases[c][0], B = score_cases[c][1];
        uint32_t n_vis_max = (pos0 + B) >> 2;
        uint32_t params[4] = { pos0, max_b, B, 0u };
        memset(e->b_idx_scores.contents, 0, (size_t)B * max_b * sizeof(float));
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (B >= 3u) {
            [enc setComputePipelineState:e->p_qsa_idx_score_mma];
            [enc setBuffer:e->b_idx_q_rot offset:0 atIndex:0];
            [enc setBuffer:e->b_idx_k_pool_cache offset:0 atIndex:1];
            [enc setBuffer:e->b_idx_scores offset:0 atIndex:2];
            [enc setBytes:params length:sizeof(params) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n_vis_max + 63u) / 64u, (B + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:e->p_qsa_idx_score];
            [enc setBuffer:e->b_idx_q_rot offset:0 atIndex:0];
            [enc setBuffer:e->b_idx_k_pool_cache offset:0 atIndex:1];
            [enc setBuffer:e->b_idx_scores offset:0 atIndex:2];
            [enc setBytes:params length:sizeof(params) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n_vis_max + 7u) / 8u, B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        finish(cb, enc);

        const float *got = (const float *)e->b_idx_scores.contents;
        uint32_t check_B = B <= 16u ? B : 4u; // check first 2 + last 2 rows for B=256
        for (uint32_t ci = 0; ci < check_B; ++ci) {
            uint32_t bi = (B <= 16u) ? ci : (ci < 2u ? ci : (B - 2u + (ci - 2u)));
            uint32_t n_vis = (pos0 + bi + 1u) >> 2;
            for (uint32_t b = 0; b < n_vis_max; ++b) {
                float gv = got[bi * max_b + b];
                if (b >= n_vis) {
                    assert(isinf(gv) && gv < 0.0f);
                } else {
                    float total = 0.0f;
                    for (uint32_t h = 0; h < 4u; ++h) {
                        float dp = 0.0f;
                        const float *qh = q_ptr + bi * 512u + h * 128u;
                        const float *kb = k_f32 + b * 128u;
                        for (uint32_t d = 0; d < 128u; ++d) dp += qh[d] * kb[d];
                        if (dp > 0.0f) total += dp;
                    }
                    float ref = total * kScale;
                    float diff = fabsf(gv - ref);
                    if (!isfinite(diff) || diff > 2.5e-3f) {
                        fprintf(stderr, "FP16 score mismatch pos0=%u B=%u bi=%u b=%u got=%g ref=%g diff=%g\n",
                                pos0, B, bi, b, gv, ref, diff);
                        exit(1);
                    }
                }
            }
        }
    }
    free(k_f32);

    // 2. Exact BIT-IDENTICAL qsa_indexer_topk512_select parity on ties, -0.0f, negatives, odd n_vis!
    {
        float *sc = (float *)e->b_idx_scores.contents;
        const uint32_t test_pos[] = { 2051, 2055, 3110, 8189, 8191 };
        uint32_t ref_pos[MALM_QSA_MAX_SEL];
        for (size_t pi = 0; pi < sizeof(test_pos)/sizeof(test_pos[0]); ++pi) {
            uint32_t pos = test_pos[pi];
            uint32_t n_vis = (pos + 1u) >> 2;
            for (int mode = 0; mode < 4; ++mode) {
                for (uint32_t b = 0; b < n_vis; ++b) {
                    if (mode == 0) sc[b] = 5.0f * (2.f * rand() / (float)RAND_MAX - 1.f); // distinct mixed signs
                    else if (mode == 1) sc[b] = (b & 1u) ? -0.0f : +0.0f;                 // all equal +/-0.0f
                    else if (mode == 2) sc[b] = (b < 450u) ? 9.0f : ((b < 650u) ? 3.5f : 1.0f); // 200-way boundary tie
                    else sc[b] = (float)(b % 17u) - 8.0f;                                 // many ties + negatives
                }
                uint32_t params[4] = { pos, max_b, 1u, 0u };
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:e->p_qsa_idx_topk512];
                [enc setBuffer:e->b_idx_scores offset:0 atIndex:0];
                [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:1];
                [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:2];
                [enc setBytes:params length:sizeof(params) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                finish(cb, enc);

                uint32_t ref_len = 0;
                cpu_topk512_ref(sc, pos, ref_pos, &ref_len);
                uint32_t got_len = ((const uint32_t *)e->b_idx_sel_len.contents)[0];
                assert(got_len == ref_len);
                assert(memcmp(ref_pos, e->b_idx_sel_pos.contents, ref_len * sizeof(uint32_t)) == 0);
            }
        }
    }

    // 3. Prefix cache incremental delta-copy + restore round-trip WITH FP16 idx_k_pool (has_indexer=1)
    {
        MalmQwen4Engine *p = [MalmQwen4Engine new];
        p->device = e->device;
        p->max_ctx = 4096;
        p->kv_q8 = 1;
        p->has_indexer = 1;
        p->b_gdn_S = alloc_shared(e->device, 1024);
        p->b_gdn_cstate = alloc_shared(e->device, 256);
        p->b_ple_hist = alloc_shared(e->device, 256);
        p->b_mtp_h_pending = alloc_shared(e->device, 256);
        size_t kv_1l = (size_t)p->max_ctx * 512ULL;
        size_t sc_1l = (size_t)p->max_ctx * 32ULL;
        size_t max_blk = (size_t)(p->max_ctx >> 2);
        size_t pl_1l = max_blk * 128ULL * sizeof(uint16_t);
        size_t raw_1l = (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float);
        p->b_K_cache = alloc_shared(e->device, 10 * kv_1l);
        p->b_V_cache = alloc_shared(e->device, 10 * kv_1l);
        p->b_K_scales = alloc_shared(e->device, 10 * sc_1l);
        p->b_V_scales = alloc_shared(e->device, 10 * sc_1l);
        p->b_mtp_K_cache = alloc_shared(e->device, kv_1l);
        p->b_mtp_V_cache = alloc_shared(e->device, kv_1l);
        p->b_mtp_K_scales = alloc_shared(e->device, sc_1l);
        p->b_mtp_V_scales = alloc_shared(e->device, sc_1l);
        p->b_idx_k_raw_cache = alloc_shared(e->device, 11 * raw_1l);
        p->b_idx_k_pool_cache = alloc_shared(e->device, 11 * pl_1l);
        p->live_tokens = calloc(p->max_ctx, sizeof(uint32_t));

        // Fill deterministic patterns for all 11 layers of FP16 idx_k_pool + idx_k_raw
        uint8_t *pl_buf = (uint8_t *)p->b_idx_k_pool_cache.contents;
        for (size_t i = 0; i < 11 * pl_1l; ++i) pl_buf[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
        uint8_t *rw_buf = (uint8_t *)p->b_idx_k_raw_cache.contents;
        for (size_t i = 0; i < 11 * raw_1l; ++i) rw_buf[i] = (uint8_t)((i * 53u + 7u) & 0xFFu);

        p->live_len = 2501; // 625 complete blocks + 1 trailing raw token
        for (uint32_t i = 0; i < p->live_len; ++i) p->live_tokens[i] = 5000u + i;
        save_live_to_prefix_cache(p, 0u, -1);
        assert(p->prefix_slots[0].len == 2501u);
        assert(p->prefix_slots[0].cap == 2560u);
        // Verify exact FP16 idx_k_pool accounting (256 B/block, NOT 512 B/block!)
        size_t exp_pool_bytes = 11ULL * (2560ULL >> 2) * 128ULL * sizeof(uint16_t);
        size_t exp_raw_bytes  = 11ULL * 3ULL * 128ULL * sizeof(float);
        size_t exp_kv_bytes   = 22ULL * 2560ULL * (512ULL + 32ULL);
        size_t exp_total      = 2560ULL * 4ULL + 1024 + 256 + 256 + 256 + exp_kv_bytes + exp_raw_bytes + exp_pool_bytes;
        assert(p->prefix_slots[0].bytes_used == exp_total);

        // Incremental delta-copy 2501 -> 2802 (grows cap 2560 -> 2816) with poisoned [0..624] blocks!
        for (uint32_t i = 2501; i < 2802; ++i) p->live_tokens[i] = 5000u + i;
        p->live_len = 2802; // 700 complete blocks + 2 trailing raw tokens
        for (uint32_t l = 0; l < 11u; ++l) {
            memset(pl_buf + (size_t)l * pl_1l, 0x55, (2501u >> 2) * 128ULL * sizeof(uint16_t));
        }
        save_live_to_prefix_cache(p, 0u, -1);
        assert(p->prefix_slots[0].len == 2802u && p->prefix_slots[0].cap == 2816u && p->prefix_delta_saves == 1u);

        // Poison entire live FP16 pool & raw cache, then restore and verify every single byte!
        memset(pl_buf, 0xaa, 11 * pl_1l);
        memset(rw_buf, 0xaa, 11 * raw_1l);
        restore_prefix_slot(p, 0u);
        for (uint32_t l = 0; l < 11u; ++l) {
            size_t n_bytes = (size_t)(2802u >> 2) * 128ULL * sizeof(uint16_t);
            for (size_t i = 0; i < n_bytes; ++i) {
                size_t off = (size_t)l * pl_1l + i;
                assert(pl_buf[off] == (uint8_t)((off * 37u + 13u) & 0xFFu));
            }
            size_t tail_off = (size_t)((2802u - 2u) & (MALM_IDX_RAW_RING - 1u)) * 128ULL * sizeof(float);
            size_t raw_bytes = 2ULL * 128ULL * sizeof(float);
            for (size_t i = 0; i < raw_bytes; ++i) {
                size_t off = (size_t)l * raw_1l + tail_off + i;
                assert(rw_buf[off] == (uint8_t)((off * 53u + 7u) & 0xFFu));
            }
        }
    }
}

static void test_dspine2_taps_and_prefix(MalmQwen4Engine *e) {
    // 1. Verify MALM_MAX_SPEC_M == 8 and exact DSpine2 slot count constants
    _Static_assert(MALM_MAX_SPEC_M == 8u, "MALM_MAX_SPEC_M must be 8 for DSpine2-b8");
    _Static_assert(MALM_DSPINE_TOTAL_SLOTS == 216, "MALM_DSPINE_TOTAL_SLOTS must be 216");
    assert(MALM_MAX_SPEC_M == 8u);

    MalmQwen4Engine *p = [MalmQwen4Engine new];
    p->device = e->device;
    p->queue  = e->queue;
    p->lib    = e->lib;
    p->max_ctx = 4096u;
    p->kv_q8 = 1u;
    p->has_indexer = 1u;
    p->b_cur = alloc_shared(e->device, MALM_MAX_BATCH * 2048ULL * sizeof(float));
    p->b_idx_scores = alloc_shared(e->device, MALM_MAX_BATCH * (size_t)(p->max_ctx >> 2) * sizeof(float));
    p->b_gdn_S = alloc_shared(e->device, 1024);
    p->b_gdn_cstate = alloc_shared(e->device, 256);
    p->b_ple_hist = alloc_shared(e->device, 256);
    p->b_mtp_h_pending = alloc_shared(e->device, 256);
    size_t kv_1l = (size_t)p->max_ctx * 512ULL;
    size_t sc_1l = (size_t)p->max_ctx * 32ULL;
    size_t pl_1l = (size_t)(p->max_ctx >> 2) * 128ULL * sizeof(uint16_t);
    size_t raw_1l = (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float);
    p->b_K_cache = alloc_shared(e->device, 10 * kv_1l);
    p->b_V_cache = alloc_shared(e->device, 10 * kv_1l);
    p->b_K_scales = alloc_shared(e->device, 10 * sc_1l);
    p->b_V_scales = alloc_shared(e->device, 10 * sc_1l);
    p->b_mtp_K_cache = alloc_shared(e->device, kv_1l);
    p->b_mtp_V_cache = alloc_shared(e->device, kv_1l);
    p->b_mtp_K_scales = alloc_shared(e->device, sc_1l);
    p->b_mtp_V_scales = alloc_shared(e->device, sc_1l);
    p->b_idx_k_raw_cache = alloc_shared(e->device, 11 * raw_1l);
    p->b_idx_k_pool_cache = alloc_shared(e->device, 11 * pl_1l);
    p->live_tokens = calloc(p->max_ctx, sizeof(uint32_t));
    assert(dspine2_alloc_tap_buffers(p));
    p->dsp_taps_enabled = 1u;
    dspine2_reset_live_taps(p);

    // 2. Verify graceful attach returns 0 when DSpine2 kernels are not compiled into `lib`
    {
        id<MTLBuffer> dummy_slab = alloc_shared(e->device, 65536);
        MalmTensorRef dummy_refs[MALM_DSPINE_TOTAL_SLOTS];
        memset(dummy_refs, 0, sizeof(dummy_refs));
        uint64_t h = (uint64_t)(uintptr_t)(__bridge void *)p;
        uint64_t sh = (uint64_t)(uintptr_t)(__bridge void *)dummy_slab;
        uint32_t attached = malm_qwen4_attach_dspine2(h, sh, dummy_refs, MALM_DSPINE_TOTAL_SLOTS);
        if (![e->lib newFunctionWithName:@"dspine_extract_core8k"]) {
            assert(attached == 0u);
            assert(malm_qwen4_has_dspine2(h) == 0u);
        }
        // Re-enable white-box tap capture for the tap & prefix-cache tests below
        p->dsp_taps_enabled = 1u;
        dspine2_reset_live_taps(p);
    }

    // 3. Test GPU blit tap staging + b_dsp_bnd_x 3-row rolling window across prefill + m=0..7 verify commits!
    const float *bnd_x    = (const float *)p->b_dsp_bnd_x.contents;
    const float *h_prev   = (const float *)p->b_dsp_h_prev.contents;
    const float *aux_prev = (const float *)p->b_dsp_aux_prev.contents;
    float *cur_ptr        = (float *)p->b_cur.contents;

    // 3a. Prefill B = 1 (token id marker 101.0f) -> bnd_x[slot] = [0, 0, 101]
    for (uint32_t d = 0; d < 2048u; ++d) cur_ptr[d] = 101.0f + (float)d * 0.001f;
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        const uint32_t tap_layers[] = { 20u, 24u, 28u, 32u, 34u, 36u, 38u };
        for (size_t i = 0; i < sizeof(tap_layers)/sizeof(tap_layers[0]); ++i) {
            dspine2_maybe_capture_layer_tap(p, cb, &enc, tap_layers[i], 1u, 0u);
        }
        dspine2_maybe_capture_h_tap(p, cb, &enc, 1u, 0u);
        finish(cb, enc);
    }
    dspine2_commit_taps_after_cb(p, 0u, 0u, 1u, 1u);
    assert(p->dsp_taps_ready == 1u && p->dsp_bnd_valid == 1u);
    assert(bnd_x[0 * 2048u] == 0.0f && bnd_x[1 * 2048u] == 0.0f && fabsf(bnd_x[2 * 2048u] - 101.0f) < 1e-6f);
    assert(fabsf(bnd_x[(3 + 2) * 2048u] - 101.0f) < 1e-6f);
    assert(fabsf(h_prev[0] - 101.0f) < 1e-6f);
    for (uint32_t s = 0; s < 5u; ++s) assert(fabsf(aux_prev[s * 2048u] - 101.0f) < 1e-6f);

    // 3b. Verify pass M = 8, commit m = 1 (n_emitted = 2: markers 201, 202) -> bnd_x = [101, 201, 202], a = 3
    for (uint32_t row = 0; row < 8u; ++row) {
        for (uint32_t d = 0; d < 2048u; ++d) cur_ptr[row * 2048u + d] = (float)(201u + row) + (float)d * 0.001f;
    }
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        const uint32_t tap_layers[] = { 20u, 24u, 28u, 32u, 34u, 36u, 38u };
        for (size_t i = 0; i < sizeof(tap_layers)/sizeof(tap_layers[0]); ++i) {
            dspine2_maybe_capture_layer_tap(p, cb, &enc, tap_layers[i], 8u, 1u);
        }
        dspine2_maybe_capture_h_tap(p, cb, &enc, 8u, 1u);
        finish(cb, enc);
    }
    dspine2_commit_taps_after_cb(p, 1u, 1u, 2u, 3u);
    assert(p->dsp_bnd_valid == 3u);
    assert(fabsf(bnd_x[0 * 2048u] - 101.0f) < 1e-6f);
    assert(fabsf(bnd_x[1 * 2048u] - 201.0f) < 1e-6f);
    assert(fabsf(bnd_x[2 * 2048u] - 202.0f) < 1e-6f);
    assert(fabsf(h_prev[0] - 202.0f) < 1e-6f);
    for (uint32_t s = 0; s < 5u; ++s) assert(fabsf(aux_prev[s * 2048u] - 202.0f) < 1e-6f);

    // 3c. Verify pass M = 8, commit m = 0 (n_emitted = 1: marker 301) -> bnd_x = [201, 202, 301], a = 4
    for (uint32_t row = 0; row < 8u; ++row) {
        for (uint32_t d = 0; d < 2048u; ++d) cur_ptr[row * 2048u + d] = (float)(301u + row);
    }
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        dspine2_maybe_capture_layer_tap(p, cb, &enc, 34u, 8u, 1u);
        dspine2_maybe_capture_layer_tap(p, cb, &enc, 38u, 8u, 1u);
        dspine2_maybe_capture_h_tap(p, cb, &enc, 8u, 1u);
        finish(cb, enc);
    }
    dspine2_commit_taps_after_cb(p, 1u, 0u, 1u, 4u);
    assert(p->dsp_bnd_valid == 4u);
    assert(fabsf(bnd_x[0 * 2048u] - 201.0f) < 1e-6f);
    assert(fabsf(bnd_x[1 * 2048u] - 202.0f) < 1e-6f);
    assert(fabsf(bnd_x[2 * 2048u] - 301.0f) < 1e-6f);
    assert(fabsf(h_prev[0] - 301.0f) < 1e-6f);

    // 3d. Verify pass M = 8, commit ALL m = 7 (n_emitted = 8: markers 401..408) -> bnd_x = [406, 407, 408], a = 12
    for (uint32_t row = 0; row < 8u; ++row) {
        for (uint32_t d = 0; d < 2048u; ++d) cur_ptr[row * 2048u + d] = (float)(401u + row) + (float)d * 0.002f;
    }
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        const uint32_t tap_layers[] = { 20u, 24u, 28u, 32u, 34u, 36u, 38u };
        for (size_t i = 0; i < sizeof(tap_layers)/sizeof(tap_layers[0]); ++i) {
            dspine2_maybe_capture_layer_tap(p, cb, &enc, tap_layers[i], 8u, 1u);
        }
        dspine2_maybe_capture_h_tap(p, cb, &enc, 8u, 1u);
        finish(cb, enc);
    }
    dspine2_commit_taps_after_cb(p, 1u, 7u, 8u, 12u);
    assert(p->dsp_bnd_valid == 12u);
    assert(fabsf(bnd_x[0 * 2048u] - 406.0f) < 1e-6f);
    assert(fabsf(bnd_x[1 * 2048u] - 407.0f) < 1e-6f);
    assert(fabsf(bnd_x[2 * 2048u] - 408.0f) < 1e-6f);
    assert(fabsf(bnd_x[(3 + 0) * 2048u] - 406.0f) < 1e-6f);
    assert(fabsf(bnd_x[(3 + 1) * 2048u] - 407.0f) < 1e-6f);
    assert(fabsf(bnd_x[(3 + 2) * 2048u] - 408.0f) < 1e-6f);
    assert(fabsf(h_prev[0] - 408.0f) < 1e-6f);
    for (uint32_t s = 0; s < 5u; ++s) assert(fabsf(aux_prev[s * 2048u] - 408.0f) < 1e-6f);

    // 3e. Prefill B = 256 -> only last 3 rows [253, 254, 255] land in bnd_x
    dspine2_reset_live_taps(p);
    for (uint32_t row = 0; row < 256u; ++row) cur_ptr[row * 2048u] = (float)(1000u + row);
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        dspine2_maybe_capture_layer_tap(p, cb, &enc, 34u, 256u, 0u);
        dspine2_maybe_capture_layer_tap(p, cb, &enc, 38u, 256u, 0u);
        dspine2_maybe_capture_h_tap(p, cb, &enc, 256u, 0u);
        finish(cb, enc);
    }
    dspine2_commit_taps_after_cb(p, 0u, 0u, 256u, 256u);
    assert(p->dsp_bnd_valid == 256u);
    assert(fabsf(bnd_x[0 * 2048u] - 1253.0f) < 1e-6f);
    assert(fabsf(bnd_x[1 * 2048u] - 1254.0f) < 1e-6f);
    assert(fabsf(bnd_x[2 * 2048u] - 1255.0f) < 1e-6f);
    assert(fabsf(h_prev[0] - 1255.0f) < 1e-6f);

    // 4. Verify exact w_loc = 512 QSA prefix selection (a <= 2048, a = 2050 edge, and a = 3000 sparse!)
    {
        uint32_t sel[MALM_DSPINE_K_SEL];
        uint32_t slen = 0u;
        dspine2_select_wloc_cpu(NULL, 128u, sel, &slen);
        assert(slen == 128u && sel[0] == 0u && sel[127] == 127u);

        dspine2_select_wloc_cpu(NULL, 2050u, sel, &slen);
        assert(slen == 2048u && sel[0] == 0u && sel[1535] == 1535u && sel[1536] == 1538u && sel[2047] == 2049u);

        float scores[1024];
        for (uint32_t b = 0; b < 1024u; ++b) {
            // Make blocks 622..750 (overlapping local tail [2488..2999]) huge to prove they are masked out!
            scores[b] = (b >= 622u) ? 9999.0f : (float)b;
        }
        dspine2_select_wloc_cpu(scores, 3000u, sel, &slen);
        assert(slen == 2048u);
        // Highest 384 blocks in [0..621] are blocks [238..621] -> positions [952..2487], then tail [2488..2999]!
        assert(sel[0] == 238u * 4u);
        assert(sel[1535] == 621u * 4u + 3u);
        assert(sel[1536] == 2488u);
        assert(sel[2047] == 2999u);
        for (uint32_t i = 1u; i < slen; ++i) assert(sel[i] > sel[i - 1u]);
    }

    // 5. Verify MalmPrefixSlot save/restore (new slot + incremental delta save) of all DSpine2 taps!
    {
        float *hp = (float *)p->b_dsp_h_prev.contents;
        float *ap = (float *)p->b_dsp_aux_prev.contents;
        float *bp = (float *)p->b_dsp_bnd_x.contents;
        uint32_t *sp = (uint32_t *)p->b_dsp_sel_pos.contents;
        uint32_t *sl = (uint32_t *)p->b_dsp_sel_len.contents;
        for (uint32_t i = 0; i < 2048u; ++i) hp[i] = 1.5f + (float)i;
        for (uint32_t i = 0; i < 5u * 2048u; ++i) ap[i] = 2.5f + (float)i;
        for (uint32_t i = 0; i < 6u * 2048u; ++i) bp[i] = 3.5f + (float)i;
        for (uint32_t l = 0; l < 5u; ++l) {
            sl[l] = 300u + l;
            for (uint32_t i = 0; i < 2048u; ++i) sp[l * 2048u + i] = l * 10000u + i;
        }
        p->dsp_bnd_valid  = 300u;
        p->dsp_taps_ready = 1u;
        p->live_len = 300u;
        for (uint32_t i = 0; i < 300u; ++i) p->live_tokens[i] = 9000u + i;

        save_live_to_prefix_cache(p, 0u, -1);
        assert(p->prefix_slots[0].len == 300u);
        assert(p->prefix_slots[0].dsp_taps_valid == 1u);
        assert(p->prefix_slots[0].dsp_bnd_valid == 300u);

        // Update taps and do incremental delta-save (300 -> 340)
        hp[0] = 777.0f; ap[4 * 2048u + 7] = 888.0f; bp[5 * 2048u + 9] = 999.0f;
        sl[4] = 340u; sp[4 * 2048u + 339] = 339u;
        p->dsp_bnd_valid = 340u;
        for (uint32_t i = 300u; i < 340u; ++i) p->live_tokens[i] = 9000u + i;
        p->live_len = 340u;
        save_live_to_prefix_cache(p, 0u, -1);
        assert(p->prefix_delta_saves == 1u);
        assert(p->prefix_slots[0].dsp_bnd_valid == 340u);

        // Reset/poison live taps, restore slot 0, and verify exact bit-for-bit restoration!
        dspine2_reset_live_taps(p);
        assert(p->dsp_taps_ready == 0u && p->dsp_bnd_valid == 0u && hp[0] == 0.0f);
        restore_prefix_slot(p, 0u);
        assert(p->dsp_taps_ready == 1u && p->dsp_bnd_valid == 340u);
        assert(hp[0] == 777.0f && hp[2047] == 1.5f + 2047.0f);
        assert(ap[4 * 2048u + 7] == 888.0f);
        assert(bp[5 * 2048u + 9] == 999.0f);
        assert(sl[0] == 300u && sl[4] == 340u && sp[4 * 2048u + 339] == 339u);
    }
}

// Lightweight unit tests for Wave 2 (Sprint O) DSpine2 Metal 3.1 kernels (0 model RAM!)
static void test_dspine2_kernels(MalmQwen4Engine *e) {
    id<MTLDevice> dev = e->device;
    id<MTLLibrary> lib = e->lib;
    id<MTLCommandQueue> q = e->queue;

    // 1. gemm_q4_k_sg8 vs exact CPU dequant (K=256, M=40, B=7)
    {
        id<MTLComputePipelineState> pso = make_pso(dev, lib, @"gemm_q4_k_sg8");
        assert(pso);
        const uint32_t K = 256, M = 40, B = 7;
        id<MTLBuffer> bW = alloc_shared(dev, M * 144);
        id<MTLBuffer> bX = alloc_shared(dev, B * K * sizeof(float));
        id<MTLBuffer> bY = alloc_shared(dev, B * M * sizeof(float));
        uint8_t *wp = bW.contents;
        float *xp = bX.contents;
        srand(701);
        for (uint32_t m = 0; m < M; ++m) {
            uint8_t *blk = wp + m * 144;
            __fp16 d = (__fp16)(0.02f + 0.01f * (m & 3));
            __fp16 dm = (__fp16)(0.01f + 0.005f * (m & 3));
            memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
            for (int i = 4; i < 144; ++i) blk[i] = (uint8_t)(rand() & 0xFF);
        }
        for (uint32_t i = 0; i < B * K; ++i) xp[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
        uint32_t dims[4] = { K, M, B, 0 };
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bW offset:0 atIndex:0];
        [enc setBuffer:bX offset:0 atIndex:1];
        [enc setBuffer:bY offset:0 atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);
        const float *yp = bY.contents;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t m = 0; m < M; ++m) {
                const uint8_t *blk = wp + m * 144;
                __fp16 dh, dmh; memcpy(&dh, blk, 2); memcpy(&dmh, blk + 2, 2);
                float d = (float)dh, dm = (float)dmh;
                const uint8_t *scb = blk + 4;
                const uint8_t *qsb = blk + 16;
                float ref = 0.f;
                for (uint32_t sub = 0; sub < 8; ++sub) {
                    uint8_t sc, mn;
                    if (sub < 4) { sc = scb[sub] & 63; mn = scb[sub + 4] & 63; }
                    else { sc = (scb[sub + 4] & 0xF) | ((scb[sub - 4] >> 6) << 4); mn = (scb[sub + 4] >> 4) | ((scb[sub] >> 6) << 4); }
                    uint32_t pair = sub >> 1, hi = sub & 1;
                    for (uint32_t l = 0; l < 32; ++l) {
                        uint8_t qv = hi ? (qsb[pair * 32 + l] >> 4) : (qsb[pair * 32 + l] & 0xF);
                        float wv = d * sc * qv - dm * mn;
                        ref += wv * xp[b * K + sub * 32 + l];
                    }
                }
                assert(fabsf(yp[b * M + m] - ref) < 1e-3f);
            }
        }
    }

    // 2. dspine_qsa_sel_wloc (a=512 <= 2048 and a=4096 > 2048)
    {
        id<MTLComputePipelineState> pso = make_pso(dev, lib, @"dspine_qsa_sel_wloc");
        assert(pso);
        id<MTLBuffer> bSc = alloc_shared(dev, 5 * 1024 * sizeof(float));
        id<MTLBuffer> bPos = alloc_shared(dev, 5 * 2048 * sizeof(uint32_t));
        id<MTLBuffer> bLen = alloc_shared(dev, 5 * sizeof(uint32_t));
        float *sc = bSc.contents;
        for (int li = 0; li < 5; ++li) {
            for (int b = 0; b < 1024; ++b) sc[li * 1024 + b] = sinf((float)(li * 1009 + b * 17));
        }
        {
            uint32_t sp[4] = { 512, 1024, 2048, 512 };
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bSc offset:0 atIndex:0];
            [enc setBuffer:bPos offset:0 atIndex:1];
            [enc setBuffer:bLen offset:0 atIndex:2];
            [enc setBytes:sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            finish(cb, enc);
            const uint32_t *lp = bLen.contents, *pp = bPos.contents;
            for (int li = 0; li < 5; ++li) {
                assert(lp[li] == 512u);
                for (uint32_t i = 0; i < 512u; ++i) assert(pp[li * 2048 + i] == i);
            }
        }
        {
            uint32_t sp[4] = { 4096, 1024, 2048, 512 };
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bSc offset:0 atIndex:0];
            [enc setBuffer:bPos offset:0 atIndex:1];
            [enc setBuffer:bLen offset:0 atIndex:2];
            [enc setBytes:sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            finish(cb, enc);
            const uint32_t *lp = bLen.contents, *pp = bPos.contents;
            for (int li = 0; li < 5; ++li) {
                assert(lp[li] == 2048u);
                const uint32_t *row = pp + li * 2048;
                for (uint32_t i = 1; i < 2048u; ++i) assert(row[i - 1] < row[i]);
                for (uint32_t i = 0; i < 512u; ++i) assert(row[1536u + i] == 3584u + i);
                uint8_t picked[896] = {0};
                float min_picked = 1e30f, max_unpicked = -1e30f;
                for (uint32_t i = 0; i < 384u; ++i) {
                    uint32_t blk = row[i * 4u] / 4u;
                    assert(blk < 896u);
                    picked[blk] = 1;
                    if (sc[li * 1024 + blk] < min_picked) min_picked = sc[li * 1024 + blk];
                }
                for (uint32_t b = 0; b < 896u; ++b) {
                    if (!picked[b] && sc[li * 1024 + b] > max_unpicked) max_unpicked = sc[li * 1024 + b];
                }
                assert(min_picked >= max_unpicked);
            }
        }
    }

    // 3. dspine_gdn_wy7_gate_norm V-head remap & exact 7x7 WY inverse vs CPU
    {
        id<MTLComputePipelineState> pso = make_pso(dev, lib, @"dspine_gdn_wy7_gate_norm");
        assert(pso);
        id<MTLBuffer> bQ = alloc_shared(dev, 7 * 2048 * sizeof(float));
        id<MTLBuffer> bK = alloc_shared(dev, 7 * 2048 * sizeof(float));
        id<MTLBuffer> bV = alloc_shared(dev, 7 * 4096 * sizeof(float));
        id<MTLBuffer> bZ = alloc_shared(dev, 7 * 4096 * sizeof(float));
        id<MTLBuffer> bG = alloc_shared(dev, 32 * 7 * sizeof(float));
        id<MTLBuffer> bBeta = alloc_shared(dev, 32 * 7 * sizeof(float));
        id<MTLBuffer> bS = alloc_shared(dev, 32 * 128 * 128 * sizeof(float));
        id<MTLBuffer> bNorm = alloc_shared(dev, 128 * sizeof(float));
        id<MTLBuffer> bOut = alloc_shared(dev, 7 * 4096 * sizeof(float));
        float *qp = bQ.contents, *kp = bK.contents, *vp = bV.contents, *zp = bZ.contents;
        float *gp = bG.contents, *bp = bBeta.contents, *Sp = bS.contents, *np = bNorm.contents;
        srand(702);
        for (int i = 0; i < 7 * 2048; ++i) { qp[i] = 0.08f * (2.f * rand() / (float)RAND_MAX - 1.f); kp[i] = 0.08f * (2.f * rand() / (float)RAND_MAX - 1.f); }
        for (int i = 0; i < 7 * 4096; ++i) { vp[i] = 0.5f * (2.f * rand() / (float)RAND_MAX - 1.f); zp[i] = 2.f * rand() / (float)RAND_MAX - 1.f; }
        for (int i = 0; i < 32 * 7; ++i) { gp[i] = -0.05f - 0.1f * (rand() / (float)RAND_MAX); bp[i] = 0.1f + 0.4f * (rand() / (float)RAND_MAX); }
        for (int i = 0; i < 32 * 128 * 128; ++i) Sp[i] = 0.1f * (2.f * rand() / (float)RAND_MAX - 1.f);
        for (int i = 0; i < 128; ++i) np[i] = 1.2f + 0.1f * sinf((float)i);

        uint32_t cfg[4] = { 7, 1, 1, 0 };
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2]; [enc setBuffer:bZ offset:0 atIndex:3];
        [enc setBuffer:bG offset:0 atIndex:4]; [enc setBuffer:bBeta offset:0 atIndex:5];
        [enc setBuffer:bS offset:0 atIndex:6]; [enc setBuffer:bNorm offset:0 atIndex:7];
        [enc setBuffer:bOut offset:0 atIndex:8];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);

        const uint32_t hv_pt = 3u, hk = hv_pt >> 1, hv_t = ((hv_pt & 1u) << 4) | (hv_pt >> 1);
        float S_cur[128][128];
        for (int dv = 0; dv < 128; ++dv)
            for (int dk = 0; dk < 128; ++dk)
                S_cur[dv][dk] = Sp[(hv_t * 128 + dv) * 128 + dk];
        const float scale = 1.0f / sqrtf(128.0f);
        const float *op = bOut.contents;
        for (int s = 0; s < 7; ++s) {
            float dec = expf(gp[hv_pt * 7 + s]);
            float bt  = bp[hv_pt * 7 + s];
            float o_ref[128], ss = 0.f;
            for (int dv = 0; dv < 128; ++dv) {
                float sk = 0.f;
                for (int dk = 0; dk < 128; ++dk) { S_cur[dv][dk] *= dec; sk += S_cur[dv][dk] * kp[s * 2048 + hk * 128 + dk]; }
                float err = bt * (vp[s * 4096 + hv_pt * 128 + dv] - sk);
                float oq = 0.f;
                for (int dk = 0; dk < 128; ++dk) { S_cur[dv][dk] += err * kp[s * 2048 + hk * 128 + dk]; oq += S_cur[dv][dk] * qp[s * 2048 + hk * 128 + dk]; }
                o_ref[dv] = oq * scale;
                ss += o_ref[dv] * o_ref[dv];
            }
            float inv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
            for (int dv = 0; dv < 128; ++dv) {
                float zv = zp[s * 4096 + hv_pt * 128 + dv];
                float expected = (o_ref[dv] * inv * np[dv]) * (1.0f / (1.0f + expf(-zv)));
                assert(fabsf(op[s * 4096 + hv_pt * 128 + dv] - expected) < 1e-4f);
            }
        }
    }

    // 4. dspine_bridge_alibi_spine + dspine_shortlist_stage1/2
    {
        id<MTLComputePipelineState> pAlibi = make_pso(dev, lib, @"dspine_bridge_alibi_spine");
        id<MTLComputePipelineState> pS1    = make_pso(dev, lib, @"dspine_shortlist_stage1");
        id<MTLComputePipelineState> pS2    = make_pso(dev, lib, @"dspine_shortlist_stage2");
        assert(pAlibi && pS1 && pS2);
        id<MTLBuffer> bQ = alloc_shared(dev, 7 * 512 * sizeof(float));
        id<MTLBuffer> bK = alloc_shared(dev, 7 * 512 * sizeof(float));
        id<MTLBuffer> bV = alloc_shared(dev, 7 * 512 * sizeof(float));
        id<MTLBuffer> bU = alloc_shared(dev, 7 * 512 * sizeof(float));
        float *qp = bQ.contents, *kp = bK.contents, *vp = bV.contents;
        srand(703);
        for (int i = 0; i < 7 * 512; ++i) {
            qp[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
            kp[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
            vp[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
        }
        uint32_t acfg[4] = { 7, 0, 0, 0 };
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pAlibi];
        [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2]; [enc setBuffer:bU offset:0 atIndex:3];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        finish(cb, enc);
        const float *up = bU.contents;
        for (int h = 0; h < 8; ++h) {
            float slope = -0.25f * powf(2.0f, (float)h / 7.0f);
            for (int s = 0; s < 7; ++s) {
                float sc[7], mx = -1e30f;
                for (int j = 0; j <= s; ++j) {
                    float d = 0.f;
                    for (int k = 0; k < 64; ++k) d += qp[s * 512 + h * 64 + k] * kp[j * 512 + h * 64 + k];
                    sc[j] = d * 0.125f + slope * (float)(s - j);
                    if (sc[j] > mx) mx = sc[j];
                }
                float sumw = 0.f, w[7];
                for (int j = 0; j <= s; ++j) { w[j] = expf(sc[j] - mx); sumw += w[j]; }
                for (int k = 0; k < 64; ++k) {
                    float ref = 0.f;
                    for (int j = 0; j <= s; ++j) ref += (w[j] / sumw) * vp[j * 512 + h * 64 + k];
                    assert(fabsf(up[s * 512 + h * 64 + k] - ref) < 1e-5f);
                }
            }
        }
        const uint32_t V = 248320;
        id<MTLBuffer> bLog = alloc_shared(dev, V * sizeof(float));
        id<MTLBuffer> bS1v = alloc_shared(dev, 243 * 8 * sizeof(float));
        id<MTLBuffer> bS1i = alloc_shared(dev, 243 * 8 * sizeof(uint32_t));
        id<MTLBuffer> bCid = alloc_shared(dev, 1024 * sizeof(uint32_t));
        float *lp = bLog.contents;
        for (uint32_t i = 0; i < V; ++i) lp[i] = -10.f + (float)(i & 1023) * 0.001f;
        for (uint32_t k = 0; k < 1024; ++k) lp[k * 241u + 7u] = 100.f + (float)k;
        uint32_t s1c[4] = { V, 243, 0, 0 }, s2c[4] = { 243 * 8, 1024, 0, 0 };
        cb = [q commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pS1];
        [enc setBuffer:bLog offset:0 atIndex:0]; [enc setBuffer:bS1v offset:0 atIndex:1]; [enc setBuffer:bS1i offset:0 atIndex:2];
        [enc setBytes:s1c length:sizeof(s1c) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(243, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:pS2];
        [enc setBuffer:bS1v offset:0 atIndex:0]; [enc setBuffer:bS1i offset:0 atIndex:1]; [enc setBuffer:bCid offset:0 atIndex:2];
        [enc setBytes:s2c length:sizeof(s2c) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        const uint32_t *cp = bCid.contents;
        uint32_t hits = 0;
        for (uint32_t k = 0; k < 1024; ++k) {
            uint32_t id = cp[k];
            assert(id < V);
            if (lp[id] >= 100.f) hits++;
        }
        assert(hits == 1024u);
    }
}

static void test_vision_mrope_and_override(MalmQwen4Engine *e) {
    id<MTLDevice> dev = e->device;
    id<MTLLibrary> lib = e->lib;
    id<MTLCommandQueue> q = e->queue;

    // 1. embed_override_hc4_batch: overwrites all 4 HC streams ONLY for is_img[bi] != 0
    {
        id<MTLComputePipelineState> pso = make_pso(dev, lib, @"embed_override_hc4_batch");
        assert(pso);
        const uint32_t B = 4u;
        id<MTLBuffer> bR   = alloc_shared(dev, B * 8192u * sizeof(float));
        id<MTLBuffer> bImg = alloc_shared(dev, B * 2048u * sizeof(float));
        id<MTLBuffer> bFlg = alloc_shared(dev, B * sizeof(uint8_t));
        float   *rp = bR.contents;
        float   *ip = bImg.contents;
        uint8_t *fp = bFlg.contents;
        for (uint32_t i = 0; i < B * 8192u; ++i) rp[i] = 100.0f + (float)(i % 97u);
        for (uint32_t bi = 0; bi < B; ++bi) {
            fp[bi] = (bi == 1u || bi == 2u) ? 1u : 0u;
            for (uint32_t d = 0; d < 2048u; ++d) ip[bi * 2048u + d] = -3.0f - (float)bi - (float)d * 0.001f;
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bR   offset:0 atIndex:0];
        [enc setBuffer:bImg offset:0 atIndex:1];
        [enc setBuffer:bFlg offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        for (uint32_t bi = 0; bi < B; ++bi) {
            for (uint32_t s = 0; s < 4u; ++s) {
                for (uint32_t d = 0; d < 2048u; ++d) {
                    float got = rp[bi * 8192u + s * 2048u + d];
                    float exp = fp[bi] ? ip[bi * 2048u + d] : (100.0f + (float)((bi * 8192u + s * 2048u + d) % 97u));
                    assert(fabsf(got - exp) < 1e-6f);
                }
            }
        }
    }

    // 2. qsa_qknorm_rope_kvstore_mrope_batch: exact [11, 11, 10] IMROPE + shifted post-image RoPE
    {
        id<MTLComputePipelineState> pso = make_pso(dev, lib, @"qsa_qknorm_rope_kvstore_mrope_batch");
        assert(pso);
        const uint32_t B = 4u;
        const uint32_t max_ctx = 64u;
        id<MTLBuffer> bQ  = alloc_shared(dev, B * 8192u * sizeof(float));
        id<MTLBuffer> bK  = alloc_shared(dev, B * 512u  * sizeof(float));
        id<MTLBuffer> bV  = alloc_shared(dev, B * 512u  * sizeof(float));
        id<MTLBuffer> bWq = alloc_shared(dev, 256u * sizeof(float));
        id<MTLBuffer> bWk = alloc_shared(dev, 256u * sizeof(float));
        id<MTLBuffer> bQo = alloc_shared(dev, B * 4096u * sizeof(float));
        id<MTLBuffer> bGo = alloc_shared(dev, B * 4096u * sizeof(float));
        id<MTLBuffer> bKc = alloc_shared(dev, max_ctx * 512u * sizeof(__fp16));
        id<MTLBuffer> bVc = alloc_shared(dev, max_ctx * 512u * sizeof(__fp16));
        id<MTLBuffer> bMp = alloc_shared(dev, B * 4u * sizeof(int32_t));

        srand(909);
        float *qp = bQ.contents, *kp = bK.contents, *vp = bV.contents;
        float *wqp = bWq.contents, *wkp = bWk.contents;
        for (uint32_t i = 0; i < B * 8192u; ++i) qp[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
        for (uint32_t i = 0; i < B * 512u; ++i)  { kp[i] = 2.f * rand() / (float)RAND_MAX - 1.f; vp[i] = 2.f * rand() / (float)RAND_MAX - 1.f; }
        for (uint32_t i = 0; i < 256u; ++i) { wqp[i] = 0.8f + 0.4f * (float)i / 256.f; wkp[i] = 1.1f - 0.3f * (float)i / 256.f; }

        // Test 2x2 image starting at rope=5, kv=10..13 -> coords (5,5,5,10), (5,5,6,11), (5,6,5,12), (5,6,6,13)
        int32_t coords[16] = {
            5, 5, 5, 10,
            5, 5, 6, 11,
            5, 6, 5, 12,
            5, 6, 6, 13
        };
        memcpy(bMp.contents, coords, sizeof(coords));
        int32_t cfg[4] = { 1, 0, 0, 0 };

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bQ  offset:0 atIndex:0];
        [enc setBuffer:bK  offset:0 atIndex:1];
        [enc setBuffer:bV  offset:0 atIndex:2];
        [enc setBuffer:bWq offset:0 atIndex:3];
        [enc setBuffer:bWk offset:0 atIndex:4];
        [enc setBuffer:bQo offset:0 atIndex:5];
        [enc setBuffer:bGo offset:0 atIndex:6];
        [enc setBuffer:bKc offset:0 atIndex:7];
        [enc setBuffer:bVc offset:0 atIndex:8];
        [enc setBuffer:bMp offset:0 atIndex:9];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(5, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);

        const float *qout = bQo.contents;
        const __fp16 *kcache = bKc.contents;
        for (uint32_t bi = 0; bi < B; ++bi) {
            int32_t pt = coords[bi * 4 + 0], ph = coords[bi * 4 + 1], pw = coords[bi * 4 + 2], kv = coords[bi * 4 + 3];
            // Verify head 0 Q IMROPE [11, 11, 10]
            const float *qh = qp + bi * 8192u;
            float ss = 0.0f;
            for (uint32_t i = 0; i < 256u; ++i) ss += qh[i] * qh[i];
            float inv = 1.0f / sqrtf(ss / 256.0f + 1e-6f);
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                uint32_t m = lane % 3u;
                int32_t rp = (m == 1u) ? ph : ((m == 2u && lane < 30u) ? pw : pt);
                float freq = powf(10000000.0f, -((float)(2u * lane)) / 64.0f);
                float th = (float)rp * freq;
                float c = cosf(th), s = sinf(th);
                float x0 = qh[lane] * inv * wqp[lane];
                float x1 = qh[lane + 32u] * inv * wqp[lane + 32u];
                assert(fabsf(qout[bi * 4096u + lane] - (x0 * c - x1 * s)) < 1e-5f);
                assert(fabsf(qout[bi * 4096u + lane + 32u] - (x0 * s + x1 * c)) < 1e-5f);
            }
            // Verify K written to exact kv slot (10..13), NOT rope slot (5..6)!
            const float *kh = kp + bi * 512u;
            float kss = 0.0f;
            for (uint32_t i = 0; i < 256u; ++i) kss += kh[i] * kh[i];
            float kinv = 1.0f / sqrtf(kss / 256.0f + 1e-6f);
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                uint32_t m = lane % 3u;
                int32_t rp = (m == 1u) ? ph : ((m == 2u && lane < 30u) ? pw : pt);
                float freq = powf(10000000.0f, -((float)(2u * lane)) / 64.0f);
                float th = (float)rp * freq;
                float c = cosf(th), s = sinf(th);
                float x0 = kh[lane] * kinv * wkp[lane];
                float x1 = kh[lane + 32u] * kinv * wkp[lane + 32u];
                assert(fabsf((float)kcache[kv * 512u + lane] - (x0 * c - x1 * s)) < 2e-3f);
                assert(fabsf((float)kcache[kv * 512u + lane + 32u] - (x0 * s + x1 * c)) < 2e-3f);
            }
        }

        // Test shifted 1D post-image mode: cfg=(0, rope0=7, kv0=14, 0) for B=1
        int32_t cfg_post[4] = { 0, 7, 14, 0 };
        cb = [q commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bQ  offset:0 atIndex:0];
        [enc setBuffer:bK  offset:0 atIndex:1];
        [enc setBuffer:bV  offset:0 atIndex:2];
        [enc setBuffer:bWq offset:0 atIndex:3];
        [enc setBuffer:bWk offset:0 atIndex:4];
        [enc setBuffer:bQo offset:0 atIndex:5];
        [enc setBuffer:bGo offset:0 atIndex:6];
        [enc setBuffer:bKc offset:0 atIndex:7];
        [enc setBuffer:bVc offset:0 atIndex:8];
        [enc setBuffer:bMp offset:0 atIndex:9];
        [enc setBytes:cfg_post length:sizeof(cfg_post) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(5, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);
        const float *qh0 = qp;
        float ss0 = 0.0f;
        for (uint32_t i = 0; i < 256u; ++i) ss0 += qh0[i] * qh0[i];
        float inv0 = 1.0f / sqrtf(ss0 / 256.0f + 1e-6f);
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            float th = 7.0f * powf(10000000.0f, -((float)(2u * lane)) / 64.0f);
            float c = cosf(th), s = sinf(th);
            float x0 = qh0[lane] * inv0 * wqp[lane];
            float x1 = qh0[lane + 32u] * inv0 * wqp[lane + 32u];
            assert(fabsf(qout[lane] - (x0 * c - x1 * s)) < 1e-5f);
            assert(fabsf(qout[lane + 32u] - (x0 * s + x1 * c)) < 1e-5f);
        }
    }

    // 3. Tensor-core vis_flash_attn (hd=72, BQ=32, BKV=32): exact FP32 parity + bit-exact determinism
    {
        id<MTLComputePipelineState> p_attn = make_pso(dev, lib, @"vis_flash_attn");
        assert(p_attn);
        const uint32_t N = 96u; // 3 full tiles of 32
        id<MTLBuffer> b_qkv = alloc_shared(dev, N * 3456u * sizeof(__fp16));
        id<MTLBuffer> b_out0 = alloc_shared(dev, N * 1152u * sizeof(__fp16));
        id<MTLBuffer> b_out1 = alloc_shared(dev, N * 1152u * sizeof(__fp16));
        __fp16 *qp = b_qkv.contents;
        srand(1337);
        for (uint32_t i = 0; i < N * 3456u; ++i) qp[i] = (__fp16)(4.0f * rand() / (float)RAND_MAX - 2.0f);

        for (int r = 0; r < 2; ++r) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_attn];
            [enc setBuffer:b_qkv offset:0 atIndex:0];
            [enc setBuffer:(r == 0 ? b_out0 : b_out1) offset:0 atIndex:1];
            [enc setBytes:&N length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(16, (N + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            finish(cb, enc);
        }
        // Must be 100% bit-identical across runs (guards against missing threadgroup_barrier around simdgroup_store!)
        assert(memcmp(b_out0.contents, b_out1.contents, N * 1152u * sizeof(__fp16)) == 0);

        // Verify against CPU FP32 reference for queries across different SGs & heads
        const __fp16 *op = b_out0.contents;
        const float scale = 1.0f / sqrtf(72.0f);
        const uint32_t check_q[] = { 0u, 1u, 15u, 31u, 65u, 95u };
        for (size_t ci = 0; ci < sizeof(check_q) / sizeof(check_q[0]); ++ci) {
            uint32_t qi = check_q[ci];
            uint32_t h  = (uint32_t)(ci * 3u) % 16u;
            float sc[96], mx = -1e30f;
            for (uint32_t j = 0; j < N; ++j) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < 72u; ++d) {
                    dot += (float)qp[qi * 3456u + h * 72u + d] * (float)qp[j * 3456u + 1152u + h * 72u + d];
                }
                sc[j] = dot * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            float ls = 0.0f, ref[72] = {0};
            for (uint32_t j = 0; j < N; ++j) {
                float w = expf(sc[j] - mx);
                ls += w;
                for (uint32_t d = 0; d < 72u; ++d) ref[d] += w * (float)qp[j * 3456u + 2304u + h * 72u + d];
            }
            for (uint32_t d = 0; d < 72u; ++d) {
                float got = (float)op[qi * 1152u + h * 72u + d];
                assert(fabsf(got - ref[d] / ls) < 2e-3f);
            }
        }
    }
}

// ============================================================================
// Sprint S Regression Tests: 64K/128K Top-512, GQA-8 MMA Prefill,
// Shared-KV & Q8_0 Tree Verify, and NVMe Prefix Disk Cache Round-Trip
// ============================================================================

static void cpu_ref_topk512_row(
    const float *scores, uint32_t pos, uint32_t *out_pos, uint32_t *out_len
) {
    uint32_t n_vis = (pos + 1u) >> 2;
    uint32_t out_n = 0u;
    if (n_vis <= MALM_QSA_TOP_BLOCKS) {
        for (uint32_t p = 0u; p <= pos; ++p) out_pos[out_n++] = p;
    } else {
        ScoreIdx heap[MALM_QSA_TOP_BLOCKS];
        for (uint32_t k = 0u; k < MALM_QSA_TOP_BLOCKS; ++k) {
            heap[k].score = scores[k];
            heap[k].blk   = k;
        }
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
        for (uint32_t b = MALM_QSA_TOP_BLOCKS; b < n_vis; ++b) {
            ScoreIdx v = { scores[b], b };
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
        uint32_t blks[MALM_QSA_TOP_BLOCKS];
        for (uint32_t k = 0u; k < MALM_QSA_TOP_BLOCKS; ++k) blks[k] = heap[k].blk;
        // Sort ascending
        for (uint32_t i = 1u; i < MALM_QSA_TOP_BLOCKS; ++i) {
            uint32_t x = blks[i];
            int32_t j = (int32_t)i - 1;
            while (j >= 0 && blks[j] > x) { blks[j + 1] = blks[j]; j--; }
            blks[j + 1] = x;
        }
        for (uint32_t k = 0u; k < MALM_QSA_TOP_BLOCKS; ++k) {
            uint32_t base = blks[k] << 2;
            out_pos[out_n++] = base + 0u;
            out_pos[out_n++] = base + 1u;
            out_pos[out_n++] = base + 2u;
            out_pos[out_n++] = base + 3u;
        }
        for (uint32_t p = (n_vis << 2); p <= pos; ++p) out_pos[out_n++] = p;
    }
    *out_len = out_n;
}

static void test_sprint_s_topk64k(MalmQwen4Engine *e) {
    // Verify 64K (16384 blocks) and 128K (32768 blocks) GPU Top-512 bit-exact parity including cutoff ties!
    const uint32_t max_b_cases[2] = { 16384u, 32768u };
    const uint32_t B = 4u;
    id<MTLBuffer> sc_buf  = alloc_shared(e->device, (size_t)B * 32768ULL * sizeof(float));
    id<MTLBuffer> pos_buf = alloc_shared(e->device, (size_t)B * MALM_QSA_MAX_SEL * sizeof(uint32_t));
    id<MTLBuffer> len_buf = alloc_shared(e->device, (size_t)B * sizeof(uint32_t));
    assert(sc_buf && pos_buf && len_buf);

    uint32_t *cpu_pos = (uint32_t *)malloc(MALM_QSA_MAX_SEL * sizeof(uint32_t));
    assert(cpu_pos);

    for (int ci = 0; ci < 2; ++ci) {
        uint32_t max_b = max_b_cases[ci];
        uint32_t pos0  = max_b * 4u - 5u; // tests unaligned tail + boundary blocks up to 128K!
        float *sc = (float *)sc_buf.contents;
        for (uint32_t bi = 0u; bi < B; ++bi) {
            float *row = sc + (size_t)bi * max_b;
            for (uint32_t b = 0u; b < max_b; ++b) {
                if (bi == 0u) {
                    // Realistic pseudo-random scores
                    uint32_t h = (b * 2654435761u) ^ (ci * 0x9E3779B9u);
                    row[b] = -5.0f + (float)(h & 0xFFFFu) * (10.0f / 65535.0f);
                } else if (bi == 1u) {
                    // Cutoff ties straddling multiple 8192-block chunks!
                    row[b] = (b % 37u == 0u) ? 4.25f : ((b % 13u == 0u) ? 1.5f : -2.0f);
                } else if (bi == 2u) {
                    // All identical -> must pick lowest 512 blocks [0..511]
                    row[b] = 0.0f;
                } else {
                    // Strictly ascending -> last 512 visible blocks win
                    row[b] = (float)b * 0.001f;
                }
            }
        }
        uint32_t params[4] = { pos0, max_b, B, 0u };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:e->p_qsa_idx_topk512];
        [enc setBuffer:sc_buf  offset:0 atIndex:0];
        [enc setBuffer:pos_buf offset:0 atIndex:1];
        [enc setBuffer:len_buf offset:0 atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);

        const uint32_t *gpos = (const uint32_t *)pos_buf.contents;
        const uint32_t *glen = (const uint32_t *)len_buf.contents;
        for (uint32_t bi = 0u; bi < B; ++bi) {
            uint32_t cpu_len = 0u;
            cpu_ref_topk512_row(sc + (size_t)bi * max_b, pos0 + bi, cpu_pos, &cpu_len);
            assert(glen[bi] == cpu_len);
            if (memcmp(gpos + (size_t)bi * MALM_QSA_MAX_SEL, cpu_pos, (size_t)cpu_len * sizeof(uint32_t)) != 0) {
                fprintf(stderr, "Sprint S Top-512 mismatch max_b=%u bi=%u\n", max_b, bi);
                exit(1);
            }
        }
    }
    free(cpu_pos);
}

static void test_sprint_s_mma_prefill(
    MalmQwen4Engine *e,
    id<MTLBuffer> k_q8, id<MTLBuffer> v_q8,
    id<MTLBuffer> k_sc, id<MTLBuffer> v_sc
) {
    const uint32_t test_batches[3] = { 16u, 64u, 512u };
    for (int bi = 0; bi < 3; ++bi) {
        uint32_t B = test_batches[bi];
        uint32_t seq = (B == 512u) ? 8192u : 4096u;
        uint32_t pos0 = seq - B;
        size_t bytes = (size_t)B * 4096u * sizeof(float);
        float *ref = (float *)malloc(bytes);
        assert(ref);

        for (int q8 = 0; q8 <= 1; ++q8) {
            e->kv_q8 = (uint32_t)q8;
            id<MTLBuffer> K = q8 ? k_q8 : e->b_K_cache;
            id<MTLBuffer> V = q8 ? v_q8 : e->b_V_cache;
            id<MTLBuffer> Ks = q8 ? k_sc : nil;
            id<MTLBuffer> Vs = q8 ? v_sc : nil;

            // Populate sel_pos / sel_len via GPU topk512_v2 first
            id<MTLComputePipelineState> saved_mma = q8 ? e->p_qsa_attn_sparse_gqa8_mma_q8 : e->p_qsa_attn_sparse_gqa8_mma;
            id<MTLComputePipelineState> saved_topk = e->p_qsa_idx_topk512;

            // Reference: disable GPU fast path to run CPU selection + per-head scalar reference
            e->p_qsa_idx_topk512 = nil;
            memset(e->b_attn_o.contents, 0xff, bytes);
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            run_qsa_sparse_attention_sync_ex(e, &cb, &enc, NULL, 0, K, V, Ks, Vs, 0, 0, pos0, B);
            finish(cb, enc);
            memcpy(ref, e->b_attn_o.contents, bytes);

            // Fast path: GPU topk512_v2 + qsa_attn_sparse_gqa8_mma[_q8]
            e->p_qsa_idx_topk512 = saved_topk;
            if (q8) e->p_qsa_attn_sparse_gqa8_mma_q8 = saved_mma;
            else    e->p_qsa_attn_sparse_gqa8_mma    = saved_mma;
            memset(e->b_attn_o.contents, 0xff, bytes);
            cb = [e->queue commandBuffer];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            run_qsa_sparse_attention_sync_ex(e, &cb, &enc, NULL, 0, K, V, Ks, Vs, 0, 0, pos0, B);
            finish(cb, enc);

            const float *got = (const float *)e->b_attn_o.contents;
            float max_diff = 0.0f;
            for (size_t i = 0; i < (size_t)B * 4096u; ++i) {
                float d = fabsf(got[i] - ref[i]);
                if (!isfinite(d) || d > max_diff) max_diff = d;
            }
            if (!isfinite(max_diff) || max_diff > 5e-4f) {
                fprintf(stderr, "Sprint S MMA prefill fail q8=%d B=%u max_diff=%g\n", q8, B, max_diff);
                exit(1);
            }
        }
        e->kv_q8 = 0u;
        free(ref);
    }
}

static void test_sprint_s_verify_and_tree_q8(
    MalmQwen4Engine *e,
    id<MTLBuffer> k_q8, id<MTLBuffer> v_q8,
    id<MTLBuffer> k_sc, id<MTLBuffer> v_sc
) {
    // 1. Test tree_sparse_gqa8_sk[_q8] and verify_shared_sk[_q8] (exact union + anchor) on a branched 6-node tree
    const uint32_t B = 6u;
    const uint32_t pos0 = 4096u;
    MalmTreeMeta tm;
    memset(&tm, 0, sizeof(tm));
    tm.B = B;
    tm.pos0 = pos0;
    // Tree: 0 (root), 1->0, 2->1, 3->1, 4->0, 5->4
    const int32_t  par[6]  = { -1, 0, 1, 1, 0, 4 };
    const uint32_t dep[6]  = {  0, 1, 2, 2, 1, 2 };
    const uint32_t mask[6] = { 0x01u, 0x03u, 0x07u, 0x0Bu, 0x11u, 0x31u };
    for (uint32_t i = 0u; i < B; ++i) {
        tm.parent[i]   = par[i];
        tm.depth[i]    = dep[i];
        tm.anc_mask[i] = mask[i];
    }
    e->spec_tree_meta = tm;

    // Build distinct per-row Top-512 selection lists in b_idx_sel_pos / b_idx_sel_len
    uint32_t *sel_pos = (uint32_t *)e->b_idx_sel_pos.contents;
    uint32_t *sel_len = (uint32_t *)e->b_idx_sel_len.contents;
    for (uint32_t bi = 0u; bi < B; ++bi) {
        uint32_t *dst = sel_pos + bi * MALM_QSA_MAX_SEL;
        uint32_t n = 0u;
        for (uint32_t k = 0u; k < 512u; ++k) {
            uint32_t blk = (k < 480u) ? (k * 2u) : (960u + (k - 480u) + bi);
            dst[n++] = blk * 4u + 0u;
            dst[n++] = blk * 4u + 1u;
            dst[n++] = blk * 4u + 2u;
            dst[n++] = blk * 4u + 3u;
        }
        sel_len[bi] = n;
    }

    size_t bytes = (size_t)B * 4096u * sizeof(float);
    float *ref_fp16 = (float *)malloc(bytes);
    float *got_tree = (float *)malloc(bytes);
    float *got_sh   = (float *)malloc(bytes);
    assert(ref_fp16 && got_tree && got_sh);

    // FP16 legacy reference: qsa_attn_tree_sparse
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:e->p_qsa_attn_tree_sparse];
        [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn      offset:0 atIndex:1];
        [enc setBuffer:e->b_K_cache     offset:0 atIndex:2];
        [enc setBuffer:e->b_V_cache     offset:0 atIndex:3];
        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:4];
        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:5];
        [enc setBuffer:e->b_attn_o      offset:0 atIndex:6];
        [enc setBytes:&tm length:sizeof(tm) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);
        memcpy(ref_fp16, e->b_attn_o.contents, bytes);
    }

    // Compare tree_sparse_gqa8_sk + verify_shared_sk (Exact Union flags=3) for BOTH FP16 and Q8_0
    for (int q8 = 0; q8 <= 1; ++q8) {
        id<MTLBuffer> K = q8 ? k_q8 : e->b_K_cache;
        id<MTLBuffer> V = q8 ? v_q8 : e->b_V_cache;
        uint32_t n_splits = 8u;
        // A. tree_sparse_gqa8_sk[_q8]
        {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(q8 ? e->p_qsa_attn_tree_sparse_gqa8_sk_q8 : e->p_qsa_attn_tree_sparse_gqa8_sk)];
            [enc setBuffer:e->b_Q_rot offset:0 atIndex:0];
            [enc setBuffer:K          offset:0 atIndex:1];
            [enc setBuffer:V          offset:0 atIndex:2];
            if (q8) {
                [enc setBuffer:k_sc             offset:0 atIndex:3];
                [enc setBuffer:v_sc             offset:0 atIndex:4];
                [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:5];
                [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:6];
                [enc setBuffer:e->b_attn_part_o offset:0 atIndex:7];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:8];
                [enc setBytes:&tm length:sizeof(tm) atIndex:9];
                [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:10];
            } else {
                [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:3];
                [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:4];
                [enc setBuffer:e->b_attn_part_o offset:0 atIndex:5];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:6];
                [enc setBytes:&tm length:sizeof(tm) atIndex:7];
                [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:8];
            }
            [enc dispatchThreadgroups:MTLSizeMake(2, B, n_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
            [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
            [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
            [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            finish(cb, enc);
            memcpy(got_tree, e->b_attn_o.contents, bytes);
        }
        // B. union + verify_shared_sk[_q8] (flags=3, n_splits=16)
        {
            const uint64_t u_pos_off  = 8ULL  * MALM_QSA_MAX_SEL * sizeof(uint32_t);
            const uint64_t u_mask_off = 16ULL * MALM_QSA_MAX_SEL * sizeof(uint32_t);
            const uint64_t u_len_off  = 20ULL * MALM_QSA_MAX_SEL * sizeof(uint32_t);
            uint32_t uparams[4] = { B, pos0, 0u, 0u };
            uint32_t ns16 = 16u;
            MalmSharedVerifyParams svp;
            memset(&svp, 0, sizeof(svp));
            svp.B = B; svp.pos0 = pos0; svp.n_splits = ns16; svp.flags = 3u;
            memcpy(svp.tail_mask, tm.anc_mask, sizeof(svp.tail_mask));

            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:e->p_qsa_idx_union_verify];
            [enc setBuffer:e->b_idx_sel_pos offset:0          atIndex:0];
            [enc setBuffer:e->b_idx_sel_len offset:0          atIndex:1];
            [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:2];
            [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:3];
            [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:4];
            [enc setBytes:uparams length:sizeof(uparams) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:(q8 ? e->p_qsa_attn_sparse_verify_sh_sk_q8 : e->p_qsa_attn_sparse_verify_sh_sk)];
            [enc setBuffer:e->b_Q_rot offset:0 atIndex:0];
            [enc setBuffer:K          offset:0 atIndex:1];
            [enc setBuffer:V          offset:0 atIndex:2];
            if (q8) {
                [enc setBuffer:k_sc             offset:0 atIndex:3];
                [enc setBuffer:v_sc             offset:0 atIndex:4];
                [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:5];
                [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:6];
                [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:7];
                [enc setBuffer:e->b_attn_part_o offset:0 atIndex:8];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:9];
                [enc setBytes:&svp length:sizeof(svp) atIndex:10];
            } else {
                [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:3];
                [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:4];
                [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:5];
                [enc setBuffer:e->b_attn_part_o offset:0 atIndex:6];
                [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:7];
                [enc setBytes:&svp length:sizeof(svp) atIndex:8];
            }
            [enc dispatchThreadgroups:MTLSizeMake(2, 1, ns16) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            [enc setComputePipelineState:e->p_qsa_attn_splitk_red];
            [enc setBuffer:e->b_attn_part_o  offset:0 atIndex:0];
            [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:1];
            [enc setBuffer:e->b_G_attn       offset:0 atIndex:2];
            [enc setBuffer:e->b_attn_o       offset:0 atIndex:3];
            [enc setBytes:&ns16 length:sizeof(ns16) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            finish(cb, enc);
            memcpy(got_sh, e->b_attn_o.contents, bytes);
        }

        float max_ts = 0.0f, max_vs = 0.0f;
        for (size_t i = 0; i < (size_t)B * 4096u; ++i) {
            float d_vs = fabsf(got_sh[i] - got_tree[i]);
            if (!isfinite(d_vs) || d_vs > max_vs) max_vs = d_vs;
            if (!q8) {
                float d_ts = fabsf(got_tree[i] - ref_fp16[i]);
                if (!isfinite(d_ts) || d_ts > max_ts) max_ts = d_ts;
            }
        }
        if ((!q8 && max_ts > 1e-4f) || max_vs > 2e-4f) {
            fprintf(stderr, "Sprint S tree/verify_shared fail q8=%d max_ts=%g max_vs=%g\n", q8, max_ts, max_vs);
            exit(1);
        }
    }

    // 2. Test Q8_0 tree causal attention vs FP16 tree causal attention (dense pos0=128)
    tm.pos0 = 128u;
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:e->p_qsa_attn_tree_causal];
        [enc setBuffer:e->b_Q_rot   offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn  offset:0 atIndex:1];
        [enc setBuffer:e->b_K_cache offset:0 atIndex:2];
        [enc setBuffer:e->b_V_cache offset:0 atIndex:3];
        [enc setBuffer:e->b_attn_o  offset:0 atIndex:4];
        [enc setBytes:&tm length:sizeof(tm) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);
        memcpy(ref_fp16, e->b_attn_o.contents, bytes);

        cb = [e->queue commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:e->p_qsa_attn_tree_causal_q8];
        [enc setBuffer:e->b_Q_rot  offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn offset:0 atIndex:1];
        [enc setBuffer:k_q8        offset:0 atIndex:2];
        [enc setBuffer:v_q8        offset:0 atIndex:3];
        [enc setBuffer:k_sc        offset:0 atIndex:4];
        [enc setBuffer:v_sc        offset:0 atIndex:5];
        [enc setBuffer:e->b_attn_o offset:0 atIndex:6];
        [enc setBytes:&tm length:sizeof(tm) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);
        const float *got_q8c = (const float *)e->b_attn_o.contents;
        for (size_t i = 0; i < (size_t)B * 4096u; ++i) {
            float d = fabsf(got_q8c[i] - ref_fp16[i]);
            if (!isfinite(d) || d > 1e-2f) {
                fprintf(stderr, "Sprint S tree_causal_q8 fail i=%zu diff=%g\n", i, d);
                exit(1);
            }
        }
    }

    // 3. Test spec_compact_tree_state_q8 (including 2048-slot idx_k_raw ring stride & wrap!)
    {
        const uint32_t c_ctx = 64u;
        const uint32_t c_pos0 = 10u;
        id<MTLBuffer> ck_q  = alloc_shared(e->device, 10ULL * c_ctx * 512ULL);
        id<MTLBuffer> cv_q  = alloc_shared(e->device, 10ULL * c_ctx * 512ULL);
        id<MTLBuffer> ck_sc = alloc_shared(e->device, 10ULL * c_ctx * 16ULL * sizeof(__fp16));
        id<MTLBuffer> cv_sc = alloc_shared(e->device, 10ULL * c_ctx * 16ULL * sizeof(__fp16));
        id<MTLBuffer> cik   = alloc_shared(e->device, 10ULL * MALM_IDX_RAW_RING * 128ULL * sizeof(float));
        id<MTLBuffer> cpc   = alloc_shared(e->device, 30ULL * 8ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> cpba  = alloc_shared(e->device, 30ULL * 8ULL * 64ULL * sizeof(float));
        id<MTLBuffer> cdf   = alloc_shared(e->device, 8ULL * 10240ULL * sizeof(float));
        assert(ck_q && cv_q && ck_sc && cv_sc && cik && cpc && cpba && cdf);

        // Stamp node 4 (winning node at index 1) and node 5 (winning node at index 2)
        int8_t *kq = (int8_t *)ck_q.contents, *vq = (int8_t *)cv_q.contents;
        __fp16 *ks = (__fp16 *)ck_sc.contents, *vs = (__fp16 *)cv_sc.contents;
        memset(kq, 0, ck_q.length); memset(vq, 0, cv_q.length);
        memset(ks, 0, ck_sc.length); memset(vs, 0, cv_sc.length);
        for (uint32_t l = 0u; l < 10u; ++l) {
            kq[((size_t)l * c_ctx + c_pos0 + 4u) * 512u + 7u] = (int8_t)(20 + l);
            vq[((size_t)l * c_ctx + c_pos0 + 5u) * 512u + 9u] = (int8_t)(-30 - (int)l);
            ks[((size_t)l * c_ctx + c_pos0 + 4u) * 16u + 3u]  = (__fp16)(1.5f + 0.25f * (float)l);
            vs[((size_t)l * c_ctx + c_pos0 + 5u) * 16u + 5u]  = (__fp16)(2.5f + 0.25f * (float)l);
        }
        MalmTreePath tp;
        memset(&tp, 0, sizeof(tp));
        tp.n_emitted = 3u; tp.pos0 = c_pos0; tp.max_ctx = c_ctx;
        tp.win_nodes[0] = 0u; tp.win_nodes[1] = 4u; tp.win_nodes[2] = 5u;

        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:e->p_spec_compact_tree_q8];
        [enc setBuffer:ck_q  offset:0 atIndex:0];
        [enc setBuffer:cv_q  offset:0 atIndex:1];
        [enc setBuffer:ck_sc offset:0 atIndex:2];
        [enc setBuffer:cv_sc offset:0 atIndex:3];
        [enc setBuffer:cik   offset:0 atIndex:4];
        [enc setBuffer:cpc   offset:0 atIndex:5];
        [enc setBuffer:cpba  offset:0 atIndex:6];
        [enc setBuffer:cdf   offset:0 atIndex:7];
        [enc setBytes:&tp length:sizeof(tp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(50, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);

        for (uint32_t l = 0u; l < 10u; ++l) {
            assert(kq[((size_t)l * c_ctx + c_pos0 + 1u) * 512u + 7u] == (int8_t)(20 + l));
            assert(vq[((size_t)l * c_ctx + c_pos0 + 2u) * 512u + 9u] == (int8_t)(-30 - (int)l));
            assert((float)ks[((size_t)l * c_ctx + c_pos0 + 1u) * 16u + 3u] == (float)(__fp16)(1.5f + 0.25f * (float)l));
            assert((float)vs[((size_t)l * c_ctx + c_pos0 + 2u) * 16u + 5u] == (float)(__fp16)(2.5f + 0.25f * (float)l));
        }
    }

    free(ref_fp16);
    free(got_tree);
    free(got_sh);
}

static void test_sprint_s_prefix_disk_cache(void) {
    char tmpdir[256];
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/malm_qsa_test_dc_%d", (int)getpid());

    MalmDiskCacheCompat compat;
    memset(&compat, 0, sizeof(compat));
    compat.model_fingerprint = 0x123456789ABCDEF0ULL;
    compat.kv_q8       = 1u;
    compat.gdn_bf16    = 1u;
    compat.has_indexer = 1u;
    compat.has_mtp     = 1u;
    compat.ctx_cap     = 4096u;

    MalmDiskCacheInitOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.dir_path      = tmpdir;
    opts.has_max_bytes = 1u;
    opts.max_bytes     = 512ULL * 1024ULL * 1024ULL;
    opts.read_threads  = 4u;

    MalmDiskCache *dc = NULL;
    assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);
    assert(dc != NULL);

    // Build synthetic 259-token (odd len % 4 == 3) Q8_0 + BF16 GDN + Indexer + DFlash2 snapshot
    const uint32_t len = 259u, cap = 512u;
    MalmPrefixSnapshot s;
    memset(&s, 0, sizeof(s));
    s.len = len; s.cap = cap; s.mtp_ready = 1u; s.is_sys_anchor = 1u;
    s.engram[0] = 42; s.engram[1] = 99;
    s.tokens        = (uint32_t *)malloc(cap * sizeof(uint32_t));
    s.gdn_S         = malloc(30ULL * 32ULL * 128ULL * 128ULL * sizeof(uint16_t));
    s.gdn_cstate    = malloc(30ULL * 3ULL * 8192ULL * sizeof(float));
    s.ple_hist      = malloc(MALM_DC_PLE_HIST_BYTES);
    s.mtp_h_pending = malloc(MALM_DC_MTP_HPEND_BYTES);
    s.idx_k_raw     = calloc(1u, MALM_DC_IDX_RAW_TOTAL_BYTES);
    size_t kv_cap   = (size_t)cap * 512ULL;
    size_t sc_cap   = (size_t)cap * 32ULL;
    size_t pl_cap   = (size_t)(cap >> 2) * 256ULL;
    for (uint32_t l = 0u; l < 10u; ++l) {
        s.K_cache[l]  = malloc(kv_cap); memset(s.K_cache[l],  (int)(0x10 + l), kv_cap);
        s.V_cache[l]  = malloc(kv_cap); memset(s.V_cache[l],  (int)(0x30 + l), kv_cap);
        s.K_scales[l] = malloc(sc_cap); memset(s.K_scales[l], (int)(0x50 + l), sc_cap);
        s.V_scales[l] = malloc(sc_cap); memset(s.V_scales[l], (int)(0x70 + l), sc_cap);
    }
    s.mtp_K_cache  = malloc(kv_cap); memset(s.mtp_K_cache,  0x21, kv_cap);
    s.mtp_V_cache  = malloc(kv_cap); memset(s.mtp_V_cache,  0x22, kv_cap);
    s.mtp_K_scales = malloc(sc_cap); memset(s.mtp_K_scales, 0x23, sc_cap);
    s.mtp_V_scales = malloc(sc_cap); memset(s.mtp_V_scales, 0x24, sc_cap);
    for (uint32_t l = 0u; l < 11u; ++l) {
        s.idx_k_pool[l] = malloc(pl_cap); memset(s.idx_k_pool[l], (int)(0x90 + l), pl_cap);
    }
    for (uint32_t i = 0u; i < len; ++i) s.tokens[i] = 1000u + i * 7u;
    memset(s.gdn_S, 0xA5, 30ULL * 32ULL * 128ULL * 128ULL * sizeof(uint16_t));
    memset(s.gdn_cstate, 0x5A, 30ULL * 3ULL * 8192ULL * sizeof(float));
    memset(s.ple_hist, 0x3C, MALM_DC_PLE_HIST_BYTES);
    memset(s.mtp_h_pending, 0xC3, MALM_DC_MTP_HPEND_BYTES);
    memset(s.idx_k_raw, 0x77, MALM_DC_IDX_RAW_TOTAL_BYTES);
    s.df_valid = 1u; s.df_ring_len = 259u;
    s.df_K_ring = malloc(MALM_DC_DF_RING_BYTES); memset(s.df_K_ring, 0x41, MALM_DC_DF_RING_BYTES);
    s.df_V_ring = malloc(MALM_DC_DF_RING_BYTES); memset(s.df_V_ring, 0x42, MALM_DC_DF_RING_BYTES);

    assert(malm_disk_cache_save_async(dc, &s) == MALM_DISK_CACHE_OK);
    malm_disk_cache_flush(dc);
    malm_disk_cache_free(dc);
    dc = NULL;

    // Cold restart: re-open directory and verify bit-exact prefix load
    assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);
    uint32_t query[280];
    for (uint32_t i = 0u; i < len; ++i) query[i] = s.tokens[i];
    for (uint32_t i = len; i < 280u; ++i) query[i] = 99999u + i;

    MalmDiskCacheMatch m;
    assert(malm_disk_cache_find_best_ex(dc, query, 280u, 279u, 0ULL, 1u, 0u, &m) == 1);
    assert(m.n_tokens == len && m.is_sys_anchor == 1u && m.df_valid == 1u);

    MalmPrefixSnapshot loaded;
    memset(&loaded, 0, sizeof(loaded));
    assert(malm_disk_cache_find_and_load_ex(dc, query, 280u, 279u, 0ULL, 1u, 0u, &loaded) == MALM_DISK_CACHE_OK);
    assert(loaded.len == len && loaded.df_valid == 1u && loaded.df_ring_len == 259u);
    assert(loaded.engram[0] == 42 && loaded.engram[1] == 99);
    assert(memcmp(loaded.tokens, s.tokens, len * sizeof(uint32_t)) == 0);
    assert(memcmp(loaded.gdn_S, s.gdn_S, 30ULL * 32ULL * 128ULL * 128ULL * sizeof(uint16_t)) == 0);
    assert(memcmp(loaded.K_cache[5], s.K_cache[5], (size_t)len * 512ULL) == 0);
    assert(memcmp(loaded.V_scales[9], s.V_scales[9], (size_t)len * 32ULL) == 0);
    assert(memcmp(loaded.idx_k_pool[10], s.idx_k_pool[10], (size_t)(len >> 2) * 256ULL) == 0);
    assert(memcmp(loaded.df_K_ring, s.df_K_ring, MALM_DC_DF_RING_BYTES) == 0);
    malm_prefix_snapshot_free(&loaded);
    malm_disk_cache_free(dc);

    // Compat mismatch check (FP16 engine must reject Q8_0 disk cache entry!)
    compat.kv_q8 = 0u;
    assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);
    assert(malm_disk_cache_find_best_ex(dc, query, 280u, 279u, 0ULL, 1u, 0u, &m) == 0);
    malm_disk_cache_free(dc);
    malm_prefix_snapshot_free(&s);

    // Clean up temporary directory
    DIR *dp = opendir(tmpdir);
    if (dp) {
        struct dirent *de;
        char fpath[512];
        while ((de = readdir(dp)) != NULL) {
            if (de->d_name[0] == '.' && (de->d_name[1] == '\0' || (de->d_name[1] == '.' && de->d_name[2] == '\0'))) continue;
            snprintf(fpath, sizeof(fpath), "%s/%s", tmpdir, de->d_name);
            unlink(fpath);
        }
        closedir(dp);
    }
    rmdir(tmpdir);
}

static uint32_t st_rng(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static float st_randf(uint32_t *s, float lo, float hi) {
    return lo + (hi - lo) * ((float)(st_rng(s) & 0xFFFFFFu) / (float)0x1000000u);
}

static void test_sprint_t_dense_decode(MalmQwen4Engine *e) {
    id<MTLComputePipelineState> p_q8_ref   = make_pso(e->device, e->lib, @"gemm_q8_0_batch");
    id<MTLComputePipelineState> p_q8_fast  = make_pso(e->device, e->lib, @"gemm_q8_0_b8_fast");
    id<MTLComputePipelineState> p_bf_ref   = make_pso(e->device, e->lib, @"gemm_bf16_batch");
    id<MTLComputePipelineState> p_bf_fast  = make_pso(e->device, e->lib, @"gemm_bf16_b8_fast");
    id<MTLComputePipelineState> p_q5_ref   = make_pso(e->device, e->lib, @"gemm_q5_k_batch");
    id<MTLComputePipelineState> p_q5_fast  = make_pso(e->device, e->lib, @"gemm_q5_k_b8_fast");
    id<MTLComputePipelineState> p_q4_ref   = make_pso(e->device, e->lib, @"gemm_q4_k_batch");
    id<MTLComputePipelineState> p_q4_fast  = make_pso(e->device, e->lib, @"gemm_q4_k_b8_fast");
    id<MTLComputePipelineState> p_hcd_ref  = make_pso(e->device, e->lib, @"hc_down_inject_silu_q8_0_batch");
    id<MTLComputePipelineState> p_hcd_fast = make_pso(e->device, e->lib, @"hc_down_silu_q8_0_b8_fast");
    id<MTLComputePipelineState> p_hcu_ref  = make_pso(e->device, e->lib, @"hc_up_collapse_q6_k_batch");
    id<MTLComputePipelineState> p_hcu_fast = make_pso(e->device, e->lib, @"hc_up_collapse_q6_k_b8_fast");
    id<MTLComputePipelineState> p_sh_ref   = make_pso(e->device, e->lib, @"shexp_fused_gate_up_swiglu_q8_0_batch");
    id<MTLComputePipelineState> p_sh_fast  = make_pso(e->device, e->lib, @"shexp_fused_gate_up_swiglu_q8_0_b8_fast");
    id<MTLComputePipelineState> p_rt_ref   = make_pso(e->device, e->lib, @"moe_router_gemv_topk8_batch");
    id<MTLComputePipelineState> p_rt_fast  = make_pso(e->device, e->lib, @"moe_router_gemv_topk8_b8_fast");
    id<MTLComputePipelineState> p_lm_ref   = make_pso(e->device, e->lib, @"gemm_q4_0_soa_sg8");
    id<MTLComputePipelineState> p_lm_fast  = make_pso(e->device, e->lib, @"lm_head_q4_0_b8_fast");
    id<MTLComputePipelineState> p_df_ref   = make_pso(e->device, e->lib, @"df2_lm_head_narrow_q4_0_sg8");
    id<MTLComputePipelineState> p_df_fast  = make_pso(e->device, e->lib, @"df2_lm_head_narrow_q4_0_b8_fast");
    assert(p_q8_ref && p_q8_fast && p_bf_ref && p_bf_fast && p_q5_ref && p_q5_fast && p_q4_ref && p_q4_fast);
    assert(p_hcd_ref && p_hcd_fast && p_hcu_ref && p_hcu_fast && p_sh_ref && p_sh_fast);
    assert(p_rt_ref && p_rt_fast && p_lm_ref && p_lm_fast && p_df_ref && p_df_fast);

    uint32_t seed = 0x51A7BEEFu;
    const uint32_t B = 7u, K = 2048u, M = 259u;
    id<MTLBuffer> b_X = alloc_shared(e->device, 8ULL * 8192ULL * sizeof(float));
    id<MTLBuffer> b_Yref = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    id<MTLBuffer> b_Ynew = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    for (size_t i = 0; i < 8ULL * 8192ULL; ++i) ((float *)b_X.contents)[i] = st_randf(&seed, -0.5f, 0.5f);

    // 1. Q8_0 (34 B/blk), BF16, Q5_K (176 B/blk), Q4_K (144 B/blk)
    {
        id<MTLBuffer> wq8 = alloc_shared(e->device, (size_t)M * (K / 32u) * 34ULL);
        uint8_t *p = wq8.contents;
        for (size_t i = 0; i < (size_t)M * (K / 32u); ++i) {
            uint8_t *blk = p + i * 34ULL;
            __fp16 d = (__fp16)st_randf(&seed, 0.0002f, 0.0008f);
            memcpy(blk, &d, 2);
            for (int j = 0; j < 32; ++j) ((int8_t *)(blk + 2))[j] = (int8_t)((int)(st_rng(&seed) % 121u) - 60);
        }
        uint32_t dims[4] = { K, M, B, 0u };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_q8_ref];
        [enc setBuffer:wq8 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Yref offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, (B + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:p_q8_fast];
        [enc setBuffer:wq8 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Ynew offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        const float *yr = b_Yref.contents, *yn = b_Ynew.contents;
        for (size_t i = 0; i < (size_t)B * M; ++i) {
            if (!isfinite(yn[i]) || fabsf(yr[i] - yn[i]) > 1e-3f * fmaxf(1.0f, fabsf(yr[i]))) {
                fprintf(stderr, "Q8_0 mismatch i=%zu yr=%g yn=%g diff=%g\n", i, yr[i], yn[i], fabsf(yr[i] - yn[i]));
                assert(0);
            }
        }
    }
    {
        id<MTLBuffer> wbf = alloc_shared(e->device, (size_t)M * K * sizeof(uint16_t));
        uint16_t *p = wbf.contents;
        for (size_t i = 0; i < (size_t)M * K; ++i) {
            float v = st_randf(&seed, -0.05f, 0.05f);
            uint32_t u; memcpy(&u, &v, 4); p[i] = (uint16_t)(u >> 16);
        }
        uint32_t dims[4] = { K, M, B, 0u };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_bf_ref];
        [enc setBuffer:wbf offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Yref offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, (B + 6u) / 7u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_bf_fast];
        [enc setBuffer:wbf offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Ynew offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        const float *yr = b_Yref.contents, *yn = b_Ynew.contents;
        for (size_t i = 0; i < (size_t)B * M; ++i) {
            if (!isfinite(yn[i]) || fabsf(yr[i] - yn[i]) > 1e-3f * fmaxf(1.0f, fabsf(yr[i]))) {
                fprintf(stderr, "BF16 mismatch i=%zu yr=%g yn=%g diff=%g\n", i, yr[i], yn[i], fabsf(yr[i] - yn[i]));
                assert(0);
            }
        }
    }
    {
        id<MTLBuffer> wq5 = alloc_shared(e->device, (size_t)M * (K / 256u) * 176ULL);
        id<MTLBuffer> wq4 = alloc_shared(e->device, (size_t)M * (K / 256u) * 144ULL);
        uint8_t *p5 = wq5.contents, *p4 = wq4.contents;
        for (size_t i = 0; i < (size_t)M * (K / 256u); ++i) {
            uint8_t *b5 = p5 + i * 176ULL;
            __fp16 d5 = (__fp16)0.00012f, dm5 = (__fp16)0.0018f;
            memcpy(b5, &d5, 2); memcpy(b5 + 2, &dm5, 2);
            for (int j = 4; j < 16; ++j) b5[j] = (uint8_t)(st_rng(&seed) & 0x3Fu);
            for (int j = 16; j < 176; ++j) b5[j] = (uint8_t)(st_rng(&seed) & 0xFFu);
            uint8_t *b4 = p4 + i * 144ULL;
            __fp16 d4 = (__fp16)0.00025f, dm4 = (__fp16)0.0018f;
            memcpy(b4, &d4, 2); memcpy(b4 + 2, &dm4, 2);
            for (int j = 4; j < 16; ++j) b4[j] = (uint8_t)(st_rng(&seed) & 0x3Fu);
            for (int j = 16; j < 144; ++j) b4[j] = (uint8_t)(st_rng(&seed) & 0xFFu);
        }
        uint32_t dims[4] = { K, M, B, 0u };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_q5_ref];
        [enc setBuffer:wq5 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Yref offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, (B + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:p_q5_fast];
        [enc setBuffer:wq5 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Ynew offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        const float *yr = b_Yref.contents, *yn = b_Ynew.contents;
        for (size_t i = 0; i < (size_t)B * M; ++i) {
            if (!isfinite(yn[i]) || fabsf(yr[i] - yn[i]) > 1e-3f * fmaxf(1.0f, fabsf(yr[i]))) {
                fprintf(stderr, "Q5_K mismatch i=%zu yr=%g yn=%g diff=%g\n", i, yr[i], yn[i], fabsf(yr[i] - yn[i]));
                assert(0);
            }
        }

        cb = [e->queue commandBuffer]; enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_q4_ref];
        [enc setBuffer:wq4 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Yref offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, (B + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:p_q4_fast];
        [enc setBuffer:wq4 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Ynew offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * M; ++i)
            assert(isfinite(yn[i]) && fabsf(yr[i] - yn[i]) <= 1e-3f * fmaxf(1.0f, fabsf(yr[i])));
    }

    // 2. HC down+silu, HC up+collapse, shexp fused, router fused, LM head Q4_0 SoA
    {
        id<MTLBuffer> w_hcd = alloc_shared(e->device, 260ULL * 256ULL * 34ULL);
        uint8_t *p = w_hcd.contents;
        for (size_t i = 0; i < 260ULL * 256ULL; ++i) {
            uint8_t *blk = p + i * 34ULL;
            __fp16 d = (__fp16)0.0005f; memcpy(blk, &d, 2);
            for (int j = 0; j < 32; ++j) ((int8_t *)(blk + 2))[j] = (int8_t)((int)(st_rng(&seed) % 61u) - 30);
        }
        id<MTLBuffer> lo_r = alloc_shared(e->device, 8ULL * 256ULL * 4ULL);
        id<MTLBuffer> lo_n = alloc_shared(e->device, 8ULL * 256ULL * 4ULL);
        id<MTLBuffer> ij_r = alloc_shared(e->device, 8ULL * 4ULL * 4ULL);
        id<MTLBuffer> ij_n = alloc_shared(e->device, 8ULL * 4ULL * 4ULL);
        uint32_t hp[2] = { 260u, B };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_hcd_ref];
        [enc setBuffer:w_hcd offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:lo_r offset:0 atIndex:2]; [enc setBuffer:ij_r offset:0 atIndex:3];
        [enc setBytes:hp length:sizeof(hp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:p_hcd_fast];
        [enc setBuffer:w_hcd offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:lo_n offset:0 atIndex:2]; [enc setBuffer:ij_n offset:0 atIndex:3];
        [enc setBytes:hp length:sizeof(hp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((260u + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * 256u; ++i)
            assert(fabsf(((float *)lo_r.contents)[i] - ((float *)lo_n.contents)[i]) < 5e-4f);
        for (size_t i = 0; i < (size_t)B * 4u; ++i)
            assert(fabsf(((float *)ij_r.contents)[i] - ((float *)ij_n.contents)[i]) < 5e-4f);

        // HC up+collapse Q6_K (210 B/blk, 8192 rows x 1 blk)
        id<MTLBuffer> w_hcu = alloc_shared(e->device, 8192ULL * 210ULL);
        uint8_t *pu = w_hcu.contents;
        for (size_t i = 0; i < 8192ULL; ++i) {
            uint8_t *blk = pu + i * 210ULL;
            for (int j = 0; j < 208; ++j) blk[j] = (uint8_t)(st_rng(&seed) & 0x1Fu);
            __fp16 d = (__fp16)0.005f; memcpy(blk + 208, &d, 2);
        }
        cb = [e->queue commandBuffer]; enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_hcu_ref];
        [enc setBuffer:w_hcu offset:0 atIndex:0]; [enc setBuffer:lo_r offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:b_Yref offset:0 atIndex:3];
        [enc setBytes:&B length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_hcu_fast];
        [enc setBuffer:w_hcu offset:0 atIndex:0]; [enc setBuffer:lo_r offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:b_Ynew offset:0 atIndex:3];
        [enc setBytes:&B length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * 2048u; ++i)
            assert(fabsf(((float *)b_Yref.contents)[i] - ((float *)b_Ynew.contents)[i]) < 5e-4f);

        // Shared expert fused gate+up+SwiGLU Q8_0 (512 rows x 64 blocks)
        id<MTLBuffer> w_sg = alloc_shared(e->device, 512ULL * 64ULL * 34ULL);
        id<MTLBuffer> w_su = alloc_shared(e->device, 512ULL * 64ULL * 34ULL);
        uint8_t *psg = w_sg.contents, *psu = w_su.contents;
        for (size_t i = 0; i < 512ULL * 64ULL; ++i) {
            uint8_t *bg = psg + i * 34ULL, *bu = psu + i * 34ULL;
            __fp16 d = (__fp16)0.0005f; memcpy(bg, &d, 2); memcpy(bu, &d, 2);
            for (int j = 0; j < 32; ++j) {
                ((int8_t *)(bg + 2))[j] = (int8_t)((int)(st_rng(&seed) % 81u) - 40);
                ((int8_t *)(bu + 2))[j] = (int8_t)((int)(st_rng(&seed) % 81u) - 40);
            }
        }
        cb = [e->queue commandBuffer]; enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_sh_ref];
        [enc setBuffer:w_sg offset:0 atIndex:0]; [enc setBuffer:w_su offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:b_Yref offset:0 atIndex:3];
        [enc setBytes:&B length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(512u / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_sh_fast];
        [enc setBuffer:w_sg offset:0 atIndex:0]; [enc setBuffer:w_su offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:b_Ynew offset:0 atIndex:3];
        [enc setBytes:&B length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * 512u; ++i)
            assert(isfinite(((float *)b_Ynew.contents)[i]) && fabsf(((float *)b_Yref.contents)[i] - ((float *)b_Ynew.contents)[i]) < 5e-4f);
    }

    // 3. Fused router F32 + shexp Q8_0 + LM head Q4_0 SoA
    {
        id<MTLBuffer> w_rt = alloc_shared(e->device, 256ULL * 2048ULL * 4ULL);
        for (size_t i = 0; i < 256ULL * 2048ULL; ++i) ((float *)w_rt.contents)[i] = st_randf(&seed, -0.2f, 0.2f);
        id<MTLBuffer> scr = alloc_shared(e->device, (8ULL * 256ULL + 16ULL) * 4ULL);
        memset(scr.contents, 0, scr.length);
        id<MTLBuffer> id_r = alloc_shared(e->device, 8ULL * 8ULL * 4ULL);
        id<MTLBuffer> id_n = alloc_shared(e->device, 8ULL * 8ULL * 4ULL);
        id<MTLBuffer> tw_r = alloc_shared(e->device, 8ULL * 8ULL * 4ULL);
        id<MTLBuffer> tw_n = alloc_shared(e->device, 8ULL * 8ULL * 4ULL);
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_rt_ref];
        [enc setBuffer:w_rt offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:scr offset:0 atIndex:2]; [enc setBuffer:id_r offset:0 atIndex:3];
        [enc setBuffer:tw_r offset:0 atIndex:4]; [enc setBytes:&B length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_rt_fast];
        [enc setBuffer:w_rt offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:scr offset:0 atIndex:2]; [enc setBuffer:id_n offset:0 atIndex:3];
        [enc setBuffer:tw_n offset:0 atIndex:4]; [enc setBytes:&B length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * 8u; ++i) {
            assert(((uint32_t *)id_r.contents)[i] == ((uint32_t *)id_n.contents)[i]);
            assert(fabsf(((float *)tw_r.contents)[i] - ((float *)tw_n.contents)[i]) < 5e-4f);
        }

        const uint32_t V = 515u;
        id<MTLBuffer> lmq = alloc_shared(e->device, (size_t)V * 64ULL * 16ULL);
        id<MTLBuffer> lms = alloc_shared(e->device, (size_t)V * 64ULL * 2ULL);
        for (size_t i = 0; i < (size_t)V * 64ULL * 4ULL; ++i) ((uint32_t *)lmq.contents)[i] = st_rng(&seed);
        for (size_t i = 0; i < (size_t)V * 64ULL; ++i) ((__fp16 *)lms.contents)[i] = (__fp16)st_randf(&seed, 0.001f, 0.005f);
        id<MTLBuffer> lr = alloc_shared(e->device, (size_t)B * V * 4ULL);
        id<MTLBuffer> ln = alloc_shared(e->device, (size_t)B * V * 4ULL);
        uint32_t ld[4] = { 2048u, V, B, 0u };
        cb = [e->queue commandBuffer]; enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_lm_ref];
        [enc setBuffer:lmq offset:0 atIndex:0]; [enc setBuffer:lms offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:lr offset:0 atIndex:3];
        [enc setBytes:ld length:sizeof(ld) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_lm_fast];
        [enc setBuffer:lmq offset:0 atIndex:0]; [enc setBuffer:lms offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:ln offset:0 atIndex:3];
        [enc setBytes:ld length:sizeof(ld) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * V; ++i)
            assert(fabsf(((float *)lr.contents)[i] - ((float *)ln.contents)[i]) < 5e-4f);
    }
}

static void test_sprint_t_moe_prefill(MalmQwen4Engine *e) {
    id<MTLComputePipelineState> p_gref  = make_pso(e->device, e->lib, @"moe_group_b256");
    id<MTLComputePipelineState> p_hist  = make_pso(e->device, e->lib, @"moe_group_hist_par");
    id<MTLComputePipelineState> p_scan  = make_pso(e->device, e->lib, @"moe_group_scan_worklist");
    id<MTLComputePipelineState> p_scat  = make_pso(e->device, e->lib, @"moe_group_scatter_par");
    id<MTLComputePipelineState> p_gu_r  = make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_sg8_grouped");
    id<MTLComputePipelineState> p_gu[4] = {
        make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_wl_bm16_bn64"),
        make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_wl_bn32"),
        make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_wl_bn16"),
        make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_wl_bn8")
    };
    id<MTLComputePipelineState> p_dn_r  = make_pso(e->device, e->lib, @"moe_down_q4_k_bm64_grouped");
    id<MTLComputePipelineState> p_dn[4] = {
        make_pso(e->device, e->lib, @"moe_down_q4_k_wl_bm32_bn64"),
        make_pso(e->device, e->lib, @"moe_down_q4_k_wl_bm64_bn32"),
        make_pso(e->device, e->lib, @"moe_down_q4_k_wl_bm64_bn16"),
        make_pso(e->device, e->lib, @"moe_down_q4_k_wl_bm64_bn8")
    };
    assert(p_gref && p_hist && p_scan && p_scat && p_gu_r && p_dn_r);
    for (int k = 0; k < 4; ++k) assert(p_gu[k] && p_dn[k]);

    uint32_t seed = 0x13579BDFu;
    const uint32_t B = 128u, E = 32u, PSTRIDE = MALM_MAX_BATCH;
    id<MTLBuffer> b_ids   = alloc_shared(e->device, (size_t)B * 8ULL * 4ULL);
    id<MTLBuffer> ep_ref  = alloc_shared(e->device, 256ULL * PSTRIDE * 4ULL);
    id<MTLBuffer> ec_ref  = alloc_shared(e->device, 256ULL * 4ULL);
    id<MTLBuffer> ae_ref  = alloc_shared(e->device, 256ULL * 4ULL);
    id<MTLBuffer> ac_ref  = alloc_shared(e->device, 16ULL);
    id<MTLBuffer> ep_new  = alloc_shared(e->device, 256ULL * PSTRIDE * 4ULL);
    id<MTLBuffer> ec_new  = alloc_shared(e->device, 256ULL * 4ULL);
    id<MTLBuffer> ae_new  = alloc_shared(e->device, 256ULL * 4ULL);
    id<MTLBuffer> ac_new  = alloc_shared(e->device, 16ULL);
    id<MTLBuffer> hist    = alloc_shared(e->device, 64ULL * 256ULL * 2ULL);
    id<MTLBuffer> wpool   = alloc_shared(e->device, 3072ULL * 8ULL);
    id<MTLBuffer> ind     = alloc_shared(e->device, 8ULL * 16ULL);

    // Skewed expert IDs so all 4 worklist buckets (BN=64, 32, 16, 8) execute!
    uint32_t *ids = b_ids.contents;
    for (uint32_t t = 0; t < B; ++t) {
        for (uint32_t k = 0; k < 8u; ++k) {
            uint32_t r = st_rng(&seed) % 100u;
            uint32_t ex = (r < 45u) ? (k % 4u) : ((r < 75u) ? (4u + (st_rng(&seed) % 8u)) : (12u + (st_rng(&seed) % (E - 12u))));
            ids[t * 8u + k] = ex;
        }
    }

    uint32_t grp_old[2] = { B * 8u, PSTRIDE };
    MalmMoeGroupCfg gcfg = {
        .n_pairs = B * 8u, .p_stride = PSTRIDE, .n_parts = (B * 8u + 255u) / 256u,
        .swap_mask = (1u << 0) | (1u << 4),
        .gu_b = {64, 32, 16, 8}, .gu_m = {32, 16, 16, 16},
        .dn_b = {64, 32, 16, 8}, .dn_m = {64, 32, 32, 32},
        .gu_t0_min = 41u, .dn_t0_min = 49u
    };
    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [enc setComputePipelineState:p_gref];
    [enc setBuffer:b_ids offset:0 atIndex:0]; [enc setBuffer:ep_ref offset:0 atIndex:1];
    [enc setBuffer:ec_ref offset:0 atIndex:2]; [enc setBuffer:ae_ref offset:0 atIndex:3];
    [enc setBuffer:ac_ref offset:0 atIndex:4]; [enc setBytes:grp_old length:sizeof(grp_old) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:p_hist];
    [enc setBuffer:b_ids offset:0 atIndex:0]; [enc setBuffer:hist offset:0 atIndex:1];
    [enc setBytes:&gcfg length:sizeof(gcfg) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(gcfg.n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
    [enc setComputePipelineState:p_scan];
    [enc setBuffer:hist offset:0 atIndex:0]; [enc setBuffer:ec_new offset:0 atIndex:1];
    [enc setBuffer:ae_new offset:0 atIndex:2]; [enc setBuffer:ac_new offset:0 atIndex:3];
    [enc setBuffer:wpool offset:0 atIndex:4]; [enc setBuffer:ind offset:0 atIndex:5];
    [enc setBytes:&gcfg length:sizeof(gcfg) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_barrier(enc);
    [enc setComputePipelineState:p_scat];
    [enc setBuffer:b_ids offset:0 atIndex:0]; [enc setBuffer:hist offset:0 atIndex:1];
    [enc setBuffer:ep_new offset:0 atIndex:2]; [enc setBytes:&gcfg length:sizeof(gcfg) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gcfg.n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish(cb, enc);

    // Bit-exact grouping verification
    assert(*(uint32_t *)ac_ref.contents == *(uint32_t *)ac_new.contents);
    for (uint32_t ex = 0; ex < 256u; ++ex) {
        uint32_t cr = ((uint32_t *)ec_ref.contents)[ex];
        assert(cr == ((uint32_t *)ec_new.contents)[ex]);
        for (uint32_t k = 0; k < cr; ++k) {
            assert(((uint32_t *)ep_ref.contents)[ex * PSTRIDE + k] ==
                   ((uint32_t *)ep_new.contents)[ex * PSTRIDE + k]);
        }
    }

    // 4-bucket IQ4_XS Gate+Up & Q4_K Down parity
    id<MTLBuffer> b_X   = alloc_shared(e->device, (size_t)B * 2048ULL * 4ULL);
    id<MTLBuffer> b_Wgu = alloc_shared(e->device, (size_t)(E + 4u) * 512ULL * 8ULL * 136ULL);
    id<MTLBuffer> b_Wdn = alloc_shared(e->device, (size_t)E * 2048ULL * 2ULL * 144ULL);
    id<MTLBuffer> b_hr  = alloc_shared(e->device, (size_t)B * 8ULL * 512ULL * 4ULL);
    id<MTLBuffer> b_hn  = alloc_shared(e->device, (size_t)B * 8ULL * 512ULL * 4ULL);
    id<MTLBuffer> b_dr  = alloc_shared(e->device, (size_t)B * 8ULL * 2048ULL * 4ULL);
    id<MTLBuffer> b_dn  = alloc_shared(e->device, (size_t)B * 8ULL * 2048ULL * 4ULL);
    for (size_t i = 0; i < (size_t)B * 2048ULL; ++i) ((float *)b_X.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
    uint8_t *pgu = b_Wgu.contents;
    for (size_t i = 0; i < (size_t)(E + 4u) * 512ULL * 8ULL; ++i) {
        uint8_t *blk = pgu + i * 136ULL;
        __fp16 d = (__fp16)0.0001f; memcpy(blk, &d, 2);
        uint16_t sh = (uint16_t)(st_rng(&seed) & 0xFFFFu); memcpy(blk + 2, &sh, 2);
        for (int j = 4; j < 8; ++j) blk[j] = (uint8_t)(st_rng(&seed) & 0x33u);
        for (int j = 8; j < 136; ++j) blk[j] = (uint8_t)(st_rng(&seed) & 0xFFu);
    }
    uint8_t *pdn = b_Wdn.contents;
    for (size_t i = 0; i < (size_t)E * 2048ULL * 2ULL; ++i) {
        uint8_t *blk = pdn + i * 144ULL;
        __fp16 d = (__fp16)0.0002f, dm = (__fp16)0.0015f;
        memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
        for (int j = 4; j < 16; ++j) blk[j] = (uint8_t)(st_rng(&seed) & 0x3Fu);
        for (int j = 16; j < 144; ++j) blk[j] = (uint8_t)(st_rng(&seed) & 0xFFu);
    }

    uint64_t up_off = 4ULL * 512ULL * 8ULL * 136ULL;
    uint32_t pstr = PSTRIDE;
    cb = [e->queue commandBuffer];
    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [enc setComputePipelineState:p_gu_r];
    [enc setBuffer:b_Wgu offset:0 atIndex:0]; [enc setBuffer:b_Wgu offset:up_off atIndex:1];
    [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:ep_ref offset:0 atIndex:3];
    [enc setBuffer:ec_ref offset:0 atIndex:4]; [enc setBuffer:ae_ref offset:0 atIndex:5];
    [enc setBuffer:ac_ref offset:0 atIndex:6]; [enc setBuffer:b_hr offset:0 atIndex:7];
    [enc setBytes:&pstr length:4 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(16, 256, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    const uint64_t gu_wo[4] = { 0ULL, 512ULL * 8ULL, 1024ULL * 8ULL, 1280ULL * 8ULL };
    for (uint32_t k = 0; k < 4u; ++k) {
        uint32_t kc[2] = { pstr, (k == 0u) ? 1u : 0u };
        [enc setComputePipelineState:p_gu[k]];
        [enc setBuffer:b_Wgu offset:0 atIndex:0]; [enc setBuffer:b_Wgu offset:up_off atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:ep_new offset:0 atIndex:3];
        [enc setBuffer:wpool offset:gu_wo[k] atIndex:4]; [enc setBuffer:ind offset:(uint64_t)k * 16ULL atIndex:5];
        [enc setBuffer:b_hn offset:0 atIndex:6]; [enc setBytes:kc length:sizeof(kc) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:(uint64_t)k * 16ULL threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    enc_barrier(enc);
    [enc setComputePipelineState:p_dn_r];
    [enc setBuffer:b_Wdn offset:0 atIndex:0]; [enc setBuffer:b_hr offset:0 atIndex:1];
    [enc setBuffer:ep_ref offset:0 atIndex:2]; [enc setBuffer:ec_ref offset:0 atIndex:3];
    [enc setBuffer:ae_ref offset:0 atIndex:4]; [enc setBuffer:ac_ref offset:0 atIndex:5];
    [enc setBuffer:b_dr offset:0 atIndex:6]; [enc setBytes:&pstr length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(32, 256, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    const uint64_t dn_wo[4] = { 1536ULL * 8ULL, 2048ULL * 8ULL, 2560ULL * 8ULL, 2816ULL * 8ULL };
    for (uint32_t k = 0; k < 4u; ++k) {
        uint32_t kc[2] = { pstr, (k == 0u) ? 1u : 0u };
        [enc setComputePipelineState:p_dn[k]];
        [enc setBuffer:b_Wdn offset:0 atIndex:0]; [enc setBuffer:b_hr offset:0 atIndex:1];
        [enc setBuffer:ep_new offset:0 atIndex:2]; [enc setBuffer:wpool offset:dn_wo[k] atIndex:3];
        [enc setBuffer:ind offset:(uint64_t)(4u + k) * 16ULL atIndex:4]; [enc setBuffer:b_dn offset:0 atIndex:5];
        [enc setBytes:kc length:sizeof(kc) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:(uint64_t)(4u + k) * 16ULL threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    finish(cb, enc);
    for (size_t i = 0; i < (size_t)B * 8ULL * 512ULL; ++i)
        assert(isfinite(((float *)b_hn.contents)[i]) && fabsf(((float *)b_hr.contents)[i] - ((float *)b_hn.contents)[i]) < 1e-4f);
    for (size_t i = 0; i < (size_t)B * 8ULL * 2048ULL; ++i)
        assert(isfinite(((float *)b_dn.contents)[i]) && fabsf(((float *)b_dr.contents)[i] - ((float *)b_dn.contents)[i]) < 1e-4f);
}

static void test_sprint_t_gdn_hc_prefill(MalmQwen4Engine *e) {
    id<MTLComputePipelineState> p_gdn_ref  = make_pso(e->device, e->lib, @"gdn_recurrence_batch_bf16");
    id<MTLComputePipelineState> p_wy_prep  = make_pso(e->device, e->lib, @"gdn_wy32_prep_hk");
    id<MTLComputePipelineState> p_wy_rec   = make_pso(e->device, e->lib, @"gdn_recurrence_chunk_wy_bf16");
    id<MTLComputePipelineState> p_q6_sp    = make_pso(e->device, e->lib, @"gemm_q6_k_splash_bm32");
    id<MTLComputePipelineState> p_hc_col   = make_pso(e->device, e->lib, @"hc_gate_collapse_batch");
    id<MTLComputePipelineState> p_hc_fuse  = make_pso(e->device, e->lib, @"hc_up_collapse_q6_k_prefill_bm32");
    id<MTLComputePipelineState> p_q8_ref   = make_pso(e->device, e->lib, @"gemm_q8_0_batch");
    id<MTLComputePipelineState> p_q8_sm    = make_pso(e->device, e->lib, @"gemm_q8_0_bm32_bn64_smallm");
    assert(p_gdn_ref && p_wy_prep && p_wy_rec && p_q6_sp && p_hc_col && p_hc_fuse && p_q8_ref && p_q8_sm);

    uint32_t seed = 0xCAFE1234u;
    // 1. GDN WY-32 chunk recurrence vs gdn_recurrence_batch_bf16 (non-multiple B=77)
    {
        const uint32_t B = 77u, Nc = (B + 31u) / 32u;
        id<MTLBuffer> qkv = alloc_shared(e->device, (size_t)B * 8192ULL * 4ULL);
        id<MTLBuffer> ba  = alloc_shared(e->device, (size_t)B * 64ULL * 4ULL);
        id<MTLBuffer> sa  = alloc_shared(e->device, 32ULL * 4ULL);
        id<MTLBuffer> dt  = alloc_shared(e->device, 32ULL * 4ULL);
        id<MTLBuffer> Sr  = alloc_shared(e->device, 32ULL * 128ULL * 128ULL * 2ULL);
        id<MTLBuffer> Sn  = alloc_shared(e->device, 32ULL * 128ULL * 128ULL * 2ULL);
        id<MTLBuffer> Or  = alloc_shared(e->device, (size_t)B * 4096ULL * 4ULL);
        id<MTLBuffer> On  = alloc_shared(e->device, (size_t)B * 4096ULL * 4ULL);
        id<MTLBuffer> wy  = alloc_shared(e->device, (size_t)Nc * 266240ULL * 2ULL);
        id<MTLBuffer> dum = alloc_shared(e->device, 256ULL);
        for (size_t i = 0; i < (size_t)B * 8192ULL; ++i) ((float *)qkv.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
        for (size_t i = 0; i < (size_t)B * 64ULL; ++i) ((float *)ba.contents)[i] = st_randf(&seed, -1.0f, 1.0f);
        for (uint32_t i = 0; i < 32u; ++i) { ((float *)sa.contents)[i] = -0.3f; ((float *)dt.contents)[i] = -0.5f; }
        memset(Sr.contents, 0, Sr.length);
        memset(Sn.contents, 0, Sn.length);
        uint32_t rp[4] = { B, 0u, 0u, 0u };
        uint32_t wp[4] = { B, Nc, 0u, 0u };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_gdn_ref];
        [enc setBuffer:qkv offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
        [enc setBuffer:sa offset:0 atIndex:2]; [enc setBuffer:dt offset:0 atIndex:3];
        [enc setBuffer:Sr offset:0 atIndex:4]; [enc setBuffer:Or offset:0 atIndex:5];
        [enc setBytes:rp length:sizeof(rp) atIndex:6];
        [enc setBuffer:dum offset:0 atIndex:7]; [enc setBuffer:dum offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_wy_prep];
        [enc setBuffer:qkv offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
        [enc setBuffer:sa offset:0 atIndex:2]; [enc setBuffer:dt offset:0 atIndex:3];
        [enc setBuffer:wy offset:0 atIndex:4]; [enc setBytes:wp length:sizeof(wp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Nc, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
        [enc setComputePipelineState:p_wy_rec];
        [enc setBuffer:qkv offset:0 atIndex:0]; [enc setBuffer:wy offset:0 atIndex:1];
        [enc setBuffer:Sn offset:0 atIndex:2]; [enc setBuffer:On offset:0 atIndex:3];
        [enc setBytes:wp length:sizeof(wp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * 4096ULL; ++i)
            assert(isfinite(((float *)On.contents)[i]) && fabsf(((float *)Or.contents)[i] - ((float *)On.contents)[i]) < 5e-4f);
        const uint16_t *sr_u = Sr.contents, *sn_u = Sn.contents;
        for (size_t i = 0; i < 32ULL * 128ULL * 128ULL; ++i) {
            uint32_t br = ((uint32_t)sr_u[i]) << 16, bn = ((uint32_t)sn_u[i]) << 16;
            float fr = 0.0f, fn = 0.0f;
            memcpy(&fr, &br, 4); memcpy(&fn, &bn, 4);
            // BF16 has 7 mantissa bits (1 ULP = 1/128 * |fr|): allow <= 1.5 BF16 ULPs
            assert(isfinite(fn) && fabsf(fr - fn) <= 0.012f * fmaxf(0.25f, fabsf(fr)));
        }
    }

    // 2. Fused HC Up+Collapse Q6_K prefill (B=77) + Small-M Q8_0 (M=64, B=77)
    {
        const uint32_t B = 77u;
        id<MTLBuffer> w_up = alloc_shared(e->device, 8192ULL * 210ULL);
        uint8_t *pu = w_up.contents;
        for (size_t i = 0; i < 8192ULL; ++i) {
            uint8_t *blk = pu + i * 210ULL;
            for (int j = 0; j < 208; ++j) blk[j] = (uint8_t)(st_rng(&seed) & 0x1Fu);
            __fp16 d = (__fp16)0.005f; memcpy(blk + 208, &d, 2);
        }
        id<MTLBuffer> lo = alloc_shared(e->device, (size_t)B * 256ULL * 4ULL);
        id<MTLBuffer> xh = alloc_shared(e->device, (size_t)B * 8192ULL * 4ULL);
        id<MTLBuffer> hg = alloc_shared(e->device, (size_t)B * 8192ULL * 4ULL);
        id<MTLBuffer> mr = alloc_shared(e->device, (size_t)B * 2048ULL * 4ULL);
        id<MTLBuffer> mn = alloc_shared(e->device, (size_t)B * 2048ULL * 4ULL);
        for (size_t i = 0; i < (size_t)B * 256ULL; ++i) ((float *)lo.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
        for (size_t i = 0; i < (size_t)B * 8192ULL; ++i) ((float *)xh.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
        uint32_t d6[4] = { 256u, 8192u, B, 0u };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_q6_sp];
        [enc setBuffer:w_up offset:0 atIndex:0]; [enc setBuffer:lo offset:0 atIndex:1];
        [enc setBuffer:hg offset:0 atIndex:2]; [enc setBytes:d6 length:sizeof(d6) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8192u / 32u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        enc_barrier(enc);
        [enc setComputePipelineState:p_hc_col];
        [enc setBuffer:xh offset:0 atIndex:0]; [enc setBuffer:hg offset:0 atIndex:1]; [enc setBuffer:mr offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:p_hc_fuse];
        [enc setBuffer:w_up offset:0 atIndex:0]; [enc setBuffer:lo offset:0 atIndex:1];
        [enc setBuffer:xh offset:0 atIndex:2]; [enc setBuffer:mn offset:0 atIndex:3];
        [enc setBytes:&B length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 32u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * 2048ULL; ++i)
            assert(fabsf(((float *)mr.contents)[i] - ((float *)mn.contents)[i]) < 1e-5f);

        // Small-M Q8_0 (M=64, K=2048, B=77)
        const uint32_t M = 64u, K = 2048u;
        id<MTLBuffer> wq8 = alloc_shared(e->device, (size_t)M * (K / 32u) * 34ULL);
        uint8_t *p = wq8.contents;
        for (size_t i = 0; i < (size_t)M * (K / 32u); ++i) {
            uint8_t *blk = p + i * 34ULL;
            __fp16 d = (__fp16)0.0005f; memcpy(blk, &d, 2);
            for (int j = 0; j < 32; ++j) ((int8_t *)(blk + 2))[j] = (int8_t)((int)(st_rng(&seed) % 101u) - 50);
        }
        id<MTLBuffer> yr = alloc_shared(e->device, (size_t)B * M * 4ULL);
        id<MTLBuffer> yn = alloc_shared(e->device, (size_t)B * M * 4ULL);
        uint32_t d8[4] = { K, M, B, 0u };
        cb = [e->queue commandBuffer]; enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_q8_ref];
        [enc setBuffer:wq8 offset:0 atIndex:0]; [enc setBuffer:xh offset:0 atIndex:1];
        [enc setBuffer:yr offset:0 atIndex:2]; [enc setBytes:d8 length:sizeof(d8) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M / 4u, (B + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:p_q8_sm];
        [enc setBuffer:wq8 offset:0 atIndex:0]; [enc setBuffer:xh offset:0 atIndex:1];
        [enc setBuffer:yn offset:0 atIndex:2]; [enc setBytes:d8 length:sizeof(d8) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, (B + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < (size_t)B * M; ++i)
            assert(isfinite(((float *)yn.contents)[i]) && fabsf(((float *)yr.contents)[i] - ((float *)yn.contents)[i]) < 5e-4f);
    }
}

static void test_sprint_t_spec_and_hybrid(MalmQwen4Engine *e) {
    // 1. DFlash2 Split-K MMA attention (cache_len = 256 & 2048) vs df2_gqa_attn_b8
    id<MTLComputePipelineState> p_df_ref = make_pso(e->device, e->lib, @"df2_gqa_attn_b8");
    id<MTLComputePipelineState> p_df_sk  = make_pso(e->device, e->lib, @"df2_gqa_attn_b8_v2_sk");
    id<MTLComputePipelineState> p_df_red = make_pso(e->device, e->lib, @"df2_gqa_attn_b8_v2_sk_red");
    assert(p_df_ref && p_df_sk && p_df_red);

    uint32_t seed = 0x2468ACE0u;
    id<MTLBuffer> Q  = alloc_shared(e->device, 8ULL * 2048ULL * 4ULL);
    id<MTLBuffer> Kr = alloc_shared(e->device, 2048ULL * 256ULL * 2ULL);
    id<MTLBuffer> Vr = alloc_shared(e->device, 2048ULL * 256ULL * 2ULL);
    id<MTLBuffer> Kb = alloc_shared(e->device, 8ULL * 256ULL * 2ULL);
    id<MTLBuffer> Vb = alloc_shared(e->device, 8ULL * 256ULL * 4ULL);
    id<MTLBuffer> Or = alloc_shared(e->device, 8ULL * 2048ULL * 4ULL);
    id<MTLBuffer> On = alloc_shared(e->device, 8ULL * 2048ULL * 4ULL);
    id<MTLBuffer> lg = alloc_shared(e->device, 7ULL * (size_t)MALM_DF2_NARROW_VOCAB * 4ULL);
    for (size_t i = 0; i < 8ULL * 2048ULL; ++i) ((float *)Q.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
    for (size_t i = 0; i < 2048ULL * 256ULL; ++i) {
        ((__fp16 *)Kr.contents)[i] = (__fp16)st_randf(&seed, -0.5f, 0.5f);
        ((__fp16 *)Vr.contents)[i] = (__fp16)st_randf(&seed, -0.5f, 0.5f);
    }
    for (size_t i = 0; i < 8ULL * 256ULL; ++i) {
        ((__fp16 *)Kb.contents)[i] = (__fp16)st_randf(&seed, -0.5f, 0.5f);
        ((float *)Vb.contents)[i]  = st_randf(&seed, -0.5f, 0.5f);
    }
    const uint32_t clens[2] = { 256u, 2048u };
    for (int ci = 0; ci < 2; ++ci) {
        uint32_t cl = clens[ci];
        uint32_t ns = (cl >= 1536u) ? 32u : 16u;
        uint64_t ml_off = (uint64_t)ns * 65536ULL;
        uint32_t skp[2] = { cl, ns };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_df_ref];
        [enc setBuffer:Q offset:0 atIndex:0]; [enc setBuffer:Kr offset:0 atIndex:1];
        [enc setBuffer:Vr offset:0 atIndex:2]; [enc setBuffer:Kb offset:0 atIndex:3];
        [enc setBuffer:Vb offset:0 atIndex:4]; [enc setBuffer:Or offset:0 atIndex:5];
        [enc setBytes:&cl length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_df_sk];
        [enc setBuffer:Q offset:0 atIndex:0]; [enc setBuffer:Kr offset:0 atIndex:1];
        [enc setBuffer:Vr offset:0 atIndex:2]; [enc setBuffer:Kb offset:0 atIndex:3];
        [enc setBuffer:Vb offset:0 atIndex:4]; [enc setBuffer:lg offset:0 atIndex:5];
        [enc setBuffer:lg offset:ml_off atIndex:6]; [enc setBytes:skp length:sizeof(skp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(2, ns, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
        [enc setComputePipelineState:p_df_red];
        [enc setBuffer:lg offset:0 atIndex:0]; [enc setBuffer:lg offset:ml_off atIndex:1];
        [enc setBuffer:On offset:0 atIndex:2]; [enc setBytes:&ns length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        finish(cb, enc);
        for (size_t i = 0; i < 8ULL * 2048ULL; ++i)
            assert(isfinite(((float *)On.contents)[i]) && fabsf(((float *)Or.contents)[i] - ((float *)On.contents)[i]) < 1e-4f);
    }

    // 2. 1-CB Chained MTP argmax + shortlist remap + embed PSO availability & bit-exact check
    id<MTLComputePipelineState> p_a1_ref = make_pso(e->device, e->lib, @"argmax_vocab_stage1");
    id<MTLComputePipelineState> p_a2_ref = make_pso(e->device, e->lib, @"argmax_vocab_stage2");
    id<MTLComputePipelineState> p_a1_ch  = make_pso(e->device, e->lib, @"mtp_chain_argmax_stage1");
    id<MTLComputePipelineState> p_a2_ch  = make_pso(e->device, e->lib, @"mtp_chain_argmax_margin");
    assert(p_a1_ref && p_a2_ref && p_a1_ch && p_a2_ch);
    assert(make_pso(e->device, e->lib, @"mtp_chain_embed_hnorm_concat") != nil);
    assert(make_pso(e->device, e->lib, @"mtp_chain_qknorm_rope_kvstore_q8") != nil);
    assert(make_pso(e->device, e->lib, @"mtp_chain_qsa_dense_q8") != nil);
    assert(make_pso(e->device, e->lib, @"mtp_chain_gemv_q4_0_soa") != nil);
    {
        const uint32_t vocab = 4096u;
        id<MTLBuffer> logits = alloc_shared(e->device, vocab * 4ULL);
        id<MTLBuffer> pv = alloc_shared(e->device, 512ULL * 4ULL);
        id<MTLBuffer> pi = alloc_shared(e->device, 256ULL * 4ULL);
        id<MTLBuffer> ot = alloc_shared(e->device, 16ULL);
        id<MTLBuffer> st = alloc_shared(e->device, 256ULL);
        for (uint32_t i = 0; i < vocab; ++i) ((float *)logits.contents)[i] = st_randf(&seed, -5.0f, 5.0f);
        ((float *)logits.contents)[3973] = 12.5f;
        ((float *)logits.contents)[100]  = 9.0f;
        memset(st.contents, 0, st.length);
        uint32_t a1c[2] = { vocab, 0u };
        MalmMtpChainArgmaxCfg acfg = {
            .step = 0u, .k_max = 4u, .vocab = vocab, .shortlist_base = 3968u, .spec_base = 2048u,
            .slots_per_step = 0u, .margin_thresh = 0.0f, .margin_slope = 0.30f, .flags = 0u, .pad = {0,0,0}
        };
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_a1_ref];
        [enc setBuffer:logits offset:0 atIndex:0]; [enc setBuffer:pv offset:0 atIndex:1];
        [enc setBuffer:pi offset:0 atIndex:2]; [enc setBytes:&vocab length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
        [enc setComputePipelineState:p_a2_ref];
        [enc setBuffer:pv offset:0 atIndex:0]; [enc setBuffer:pi offset:0 atIndex:1]; [enc setBuffer:ot offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
        [enc setComputePipelineState:p_a1_ch];
        [enc setBuffer:logits offset:0 atIndex:0]; [enc setBuffer:pv offset:0 atIndex:1];
        [enc setBuffer:pi offset:0 atIndex:2]; [enc setBuffer:st offset:0 atIndex:3];
        [enc setBytes:a1c length:sizeof(a1c) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        enc_barrier(enc);
        [enc setComputePipelineState:p_a2_ch];
        [enc setBuffer:pv offset:0 atIndex:0]; [enc setBuffer:pi offset:0 atIndex:1];
        [enc setBuffer:st offset:0 atIndex:2]; [enc setBuffer:st offset:0 atIndex:3];
        [enc setBytes:&acfg length:sizeof(acfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        const MalmMtpChainState *cst = st.contents;
        assert(((uint32_t *)ot.contents)[0] == 3973u);
        assert(cst->drafted_k == 1u);
        assert(cst->toks[1] == 2048u + (3973u - 3968u)); // shortlist remap verified!
        assert(fabsf(cst->margins[0] - 3.5f) < 1e-5f);
    }

    // 3. Hybrid Spec Scheduler (hybrid_spec.h) state-machine invariants
    {
        MalmHybridSpecState hs;
        malm_hybrid_spec_init_ex(&hs, 1u, 1u, 1u);
        assert(malm_hybrid_spec_need_mtp_state(&hs) == 1u);
        // Short context stays on DFlash2 even under low acc
        for (int r = 0; r < 10; ++r) {
            assert(malm_hybrid_spec_choose(&hs, 1024u, 1u, 1u) == MALM_HYBRID_DRAFT_DFLASH2);
            malm_hybrid_spec_observe(&hs, MALM_HYBRID_DRAFT_DFLASH2, 1024u, 7u, 2u, 3u, 30.0f);
        }
        assert(hs.switches_to_mtp == 0u);
        // Long context (18K) low acc demotes DF2 -> MTP after min_df2_rounds=4
        for (int r = 0; r < 4; ++r) {
            assert(malm_hybrid_spec_choose(&hs, 18000u, 1u, 1u) == MALM_HYBRID_DRAFT_DFLASH2);
            malm_hybrid_spec_observe(&hs, MALM_HYBRID_DRAFT_DFLASH2, 18000u, 7u, 3u, 4u, 45.0f);
        }
        assert(hs.switches_to_mtp == 1u);
        assert(malm_hybrid_spec_choose(&hs, 18000u, 1u, 1u) == MALM_HYBRID_DRAFT_MTP);
        // After 24 MTP rounds, re-probe triggers; failed probe backs off 24 -> 48
        for (uint32_t r = 0; r < 24u; ++r) {
            malm_hybrid_spec_observe(&hs, MALM_HYBRID_DRAFT_MTP, 18000u, 5u, 4u, 5u, 42.0f);
        }
        assert(hs.mode == (uint32_t)MALM_HYBRID_MODE_PROBE_DF2);
        for (uint32_t r = 0; r < 3u; ++r) {
            malm_hybrid_spec_observe(&hs, MALM_HYBRID_DRAFT_DFLASH2, 18000u, 7u, 3u, 4u, 45.0f);
        }
        assert(hs.mode == (uint32_t)MALM_HYBRID_MODE_MTP && hs.cur_probe_interval == 48u && hs.probes_failed == 1u);
        // Reset restores DFlash2 mode cleanly
        malm_hybrid_spec_reset(&hs);
        assert(hs.mode == (uint32_t)MALM_HYBRID_MODE_DFLASH2 && hs.cur_probe_interval == 24u);
    }
}

int main(void) {
    @autoreleasepool {
        MalmQwen4Engine *e = [MalmQwen4Engine new];
        e->device = MTLCreateSystemDefaultDevice();
        e->queue = [e->device newCommandQueue];
        uint64_t lib_hash = 0ULL;
        e->lib = load_kernels_library_ex(e->device, &lib_hash);
        assert(e->queue && e->lib);
        e->has_indexer = 1;
        e->max_ctx = 8192;
#define PIPE(field, name) e->field = make_pso(e->device, e->lib, @#name); assert(e->field)
        PIPE(p_gemv_bf16, gemv_bf16);
        PIPE(p_gemm_bf16_b, gemm_bf16_batch);
        PIPE(p_qsa_idx_qk_b, qsa_indexer_qk_pool_batch);
        PIPE(p_qsa_idx_pool, qsa_indexer_pool_blocks);
        PIPE(p_qsa_idx_score, qsa_indexer_score_blocks);
        PIPE(p_qsa_idx_score_mma, qsa_indexer_score_blocks_mma);
        PIPE(p_qsa_idx_topk512, qsa_indexer_topk512_v2);
        PIPE(p_qsa_qknorm_rope, qsa_qknorm_rope_kvstore);
        PIPE(p_qsa_qknorm_rope_b, qsa_qknorm_rope_kvstore_batch);
        PIPE(p_qsa_attn_dense, qsa_attn_decode_dense);
        PIPE(p_qsa_attn_causal_b, qsa_attn_batch_causal);
        PIPE(p_qsa_attn_sparse_b, qsa_attn_sparse_batch);
        PIPE(p_qsa_attn_causal_gqa8_b, qsa_attn_causal_gqa8_batch);
        PIPE(p_qsa_attn_causal_gqa8_sk, qsa_attn_causal_gqa8_splitk);
        PIPE(p_qsa_attn_sparse_gqa8_b, qsa_attn_sparse_gqa8_batch);
        PIPE(p_qsa_attn_sparse_gqa8_sk, qsa_attn_sparse_gqa8_splitk);
        PIPE(p_qsa_attn_splitk_red, qsa_attn_splitk_reduce);
        PIPE(p_qsa_qknorm_rope_q8, qsa_qknorm_rope_kvstore_q8);
        PIPE(p_qsa_qknorm_rope_b_q8, qsa_qknorm_rope_kvstore_batch_q8);
        PIPE(p_qsa_attn_dense_q8, qsa_attn_decode_dense_q8);
        PIPE(p_qsa_attn_causal_b_q8, qsa_attn_batch_causal_q8);
        PIPE(p_qsa_attn_sparse_b_q8, qsa_attn_sparse_batch_q8);
        PIPE(p_qsa_attn_causal_gqa8_b_q8, qsa_attn_causal_gqa8_batch_q8_v2);
        PIPE(p_qsa_attn_causal_gqa8_sk_q8, qsa_attn_causal_gqa8_splitk_q8_v2);
        PIPE(p_qsa_attn_sparse_gqa8_b_q8, qsa_attn_sparse_gqa8_batch_q8_v2);
        PIPE(p_qsa_attn_sparse_gqa8_sk_q8, qsa_attn_sparse_gqa8_splitk_q8_v2);
        PIPE(p_qsa_qknorm_rope_tree, qsa_qknorm_rope_kvstore_tree);
        PIPE(p_qsa_qknorm_rope_tree_q8, qsa_qknorm_rope_kvstore_tree_q8);
        PIPE(p_qsa_attn_tree_causal, qsa_attn_tree_causal);
        PIPE(p_qsa_attn_tree_causal_q8, qsa_attn_tree_causal_q8);
        PIPE(p_qsa_attn_tree_sparse, qsa_attn_tree_sparse);
        PIPE(p_spec_compact_tree, spec_compact_tree_state);
        PIPE(p_spec_compact_tree_q8, spec_compact_tree_state_q8);
        PIPE(p_qsa_attn_tree_sparse_gqa8, qsa_attn_tree_sparse_gqa8);
        PIPE(p_qsa_attn_tree_sparse_gqa8_sk, qsa_attn_tree_sparse_gqa8_sk);
        PIPE(p_qsa_attn_tree_sparse_gqa8_q8, qsa_attn_tree_sparse_gqa8_q8);
        PIPE(p_qsa_attn_tree_sparse_gqa8_sk_q8, qsa_attn_tree_sparse_gqa8_sk_q8);
        PIPE(p_qsa_attn_sparse_verify_sh, qsa_attn_sparse_gqa8_verify_shared);
        PIPE(p_qsa_attn_sparse_verify_sh_sk, qsa_attn_sparse_gqa8_verify_shared_sk);
        PIPE(p_qsa_attn_sparse_verify_sh_q8, qsa_attn_sparse_gqa8_verify_shared_q8);
        PIPE(p_qsa_attn_sparse_verify_sh_sk_q8, qsa_attn_sparse_gqa8_verify_shared_sk_q8);
        PIPE(p_qsa_idx_union_verify, qsa_indexer_union_topk512_verify);
        PIPE(p_qsa_attn_sparse_gqa8_mma, qsa_attn_sparse_gqa8_mma);
        PIPE(p_qsa_attn_sparse_gqa8_mma_q8, qsa_attn_sparse_gqa8_mma_q8);
        PIPE(p_gdn_conv1d, gdn_conv1d_silu);
        PIPE(p_gdn_recur, gdn_recurrence_decode);
        PIPE(p_gdn_gate_norm, gdn_rmsnorm_sigmoid_gate);
        PIPE(p_gdn_conv1d_b, gdn_conv1d_silu_batch);
        PIPE(p_gdn_conv1d_par_b, gdn_conv1d_silu_par_batch);
        PIPE(p_gdn_recur_b, gdn_recurrence_batch);
        PIPE(p_gdn_gate_norm_b, gdn_rmsnorm_sigmoid_gate_batch);
#undef PIPE
        const size_t rows = MALM_MAX_BATCH, blocks = e->max_ctx / 4;
#define BUF(field, floats) e->field = alloc_shared(e->device, (floats) * sizeof(float)); assert(e->field)
        BUF(b_cur, rows * 2048);
        BUF(b_idx_q_raw, rows * 512);
        BUF(b_idx_q_rot, rows * 512);
        BUF(b_idx_k_raw_tmp, rows * 128);
        BUF(b_idx_k_raw_cache, 2 * MALM_IDX_RAW_RING * 128);
        e->b_idx_k_pool_cache = alloc_shared(e->device, 2 * blocks * 128 * sizeof(__fp16));
        assert(e->b_idx_k_pool_cache);
        BUF(b_idx_scores, rows * blocks);
        BUF(b_idx_sel_pos, rows * MALM_QSA_MAX_SEL);
        BUF(b_idx_sel_len, rows);
        BUF(b_Q_rot, rows * 4096);
        BUF(b_G_attn, rows * 4096);
        BUF(b_attn_o, rows * 4096);
        BUF(b_attn_part_o, MALM_QSA_PARTIAL_SLOTS * 16 * 256);
        BUF(b_attn_part_ml, MALM_QSA_PARTIAL_SLOTS * 16 * 2);
#undef BUF
        e->b_K_cache = alloc_shared(e->device, e->max_ctx * 512 * sizeof(__fp16));
        e->b_V_cache = alloc_shared(e->device, e->max_ctx * 512 * sizeof(__fp16));
        id<MTLBuffer> k_q8 = alloc_shared(e->device, e->max_ctx * 512 * sizeof(int8_t));
        id<MTLBuffer> v_q8 = alloc_shared(e->device, e->max_ctx * 512 * sizeof(int8_t));
        id<MTLBuffer> k_sc = alloc_shared(e->device, e->max_ctx * 16 * sizeof(__fp16));
        id<MTLBuffer> v_sc = alloc_shared(e->device, e->max_ctx * 16 * sizeof(__fp16));

        test_mtp_pending_row(e);
        test_ring(e);
        test_fp16_indexer_and_prefix(e);
        test_kvstore_q8(e);
        test_prefix_cache_q8(e->device);
        test_pso_binary_archive(e->device, e->lib, lib_hash);
        test_gdn_replay_and_fusions(e);
        test_tool_jump_drafter();
        test_certified_lm_head(e);
        test_dspine2_taps_and_prefix(e);
        test_dspine2_kernels(e);
        test_vision_mrope_and_override(e);

        srand(42);
        for (size_t i = 0; i < rows * 4096; i++) {
            ((float *)e->b_Q_rot.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
            ((float *)e->b_G_attn.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
        }
        for (size_t i = 0; i < e->max_ctx * 512; i++) {
            ((__fp16 *)e->b_K_cache.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
            ((__fp16 *)e->b_V_cache.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
        }
        quantize_fp16_to_q8(e->b_K_cache.contents, k_q8.contents, k_sc.contents, (size_t)e->max_ctx * 2);
        quantize_fp16_to_q8(e->b_V_cache.contents, v_q8.contents, v_sc.contents, (size_t)e->max_ctx * 2);

        // At 513 visible blocks exactly one of two equal minima must be dropped.
        for (size_t i = 0; i < rows * 512; i++) ((float *)e->b_idx_q_rot.contents)[i] = 1.f;
        for (size_t i = 0; i < blocks * 128; i++) ((__fp16 *)e->b_idx_k_pool_cache.contents)[i] = i < 256 ? (__fp16)0.f : (__fp16)1.f;
        for (uint32_t b = 1; b <= rows; b++) {
            uint32_t count = qsa_gqa8_splitk_count(b, 8192);
            assert(b * count <= MALM_QSA_PARTIAL_SLOTS);
            assert(count != 1 && count <= 16);
            assert(!qsa_gqa8_splitk_count(b, 255));
        }
        const uint32_t batches[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14, 17, 23, 24,
            32, 33, 35, 40, 41, 56, 57, 70, 71, 128, 129, 256};
        for (size_t i = 0; i < sizeof(batches)/sizeof(batches[0]); i++) {
            test_attention(e, k_q8, v_q8, k_sc, v_sc, 2047, batches[i]);
            test_attention(e, k_q8, v_q8, k_sc, v_sc, 8192, batches[i]);
        }
        test_attention(e, k_q8, v_q8, k_sc, v_sc, 255, 40);
        test_attention(e, k_q8, v_q8, k_sc, v_sc, 255, 33);
        test_attention(e, k_q8, v_q8, k_sc, v_sc, 256, 2);
        test_attention(e, k_q8, v_q8, k_sc, v_sc, 511, 7);
        test_attention(e, k_q8, v_q8, k_sc, v_sc, 768, 5);
        test_attention(e, k_q8, v_q8, k_sc, v_sc, 256, 40);
        test_attention(e, k_q8, v_q8, k_sc, v_sc, 2055, 7);

        test_sprint_s_topk64k(e);
        test_sprint_s_mma_prefill(e, k_q8, v_q8, k_sc, v_sc);
        test_sprint_s_verify_and_tree_q8(e, k_q8, v_q8, k_sc, v_sc);
        test_sprint_s_prefix_disk_cache();

        test_sprint_t_dense_decode(e);
        test_sprint_t_moe_prefill(e);
        test_sprint_t_gdn_hc_prefill(e);
        test_sprint_t_spec_and_hybrid(e);

        puts("MTP pending row, QSA FP16+Q8_0 (kvstore, prefix cache, ring, selection, attention), Sprint S (128K topk, MMA prefill, shared-KV/Q8 tree verify, NVMe prefix cache), Sprint T (dense-decode, worklist MoE, WY-32 GDN+HC, DF2 Split-K, 1-CB MTP, hybrid spec) and MTLBinaryArchive checks passed");
    }
    return 0;
}
