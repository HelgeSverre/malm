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
        // Check the output of the downstream pool, including a wrap at slot 511.
        const float *pool = e->b_idx_k_pool_cache.contents;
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
            assert(fabsf(pool[(e->max_ctx / 4 + block) * 128 + 127] - expected) < 1e-5f);
        }
        if (cases[c][2]) assert(((const float *)e->b_idx_q_rot.contents)[127] > 0.f);
    }
}

static void test_attention(MalmQwen4Engine *e, uint32_t seq, uint32_t B) {
    const bool sparse = seq > 2051;
    const size_t bytes = B * 4096 * sizeof(float);
    float *reference = malloc(bytes);
    uint32_t *positions = malloc(B * MALM_QSA_MAX_SEL * sizeof(uint32_t));
    assert(reference && positions);
    id topk = e->p_qsa_idx_topk512;
    id batch = e->p_qsa_attn_causal_gqa8_b;
    id split = e->p_qsa_attn_causal_gqa8_sk;
    for (int fast = 0; fast <= 1; fast++) {
        // Reference uses the original per-head kernels and CPU top-512 heap.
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
        if (!isfinite(d) || d > 1e-5f) {
            fprintf(stderr, "QSA seq=%u batch=%u index=%zu diff=%g\n", seq, B, i, d);
            exit(1);
        }
    }
    free(reference);
    free(positions);
}

int main(void) {
    @autoreleasepool {
        MalmQwen4Engine *e = [MalmQwen4Engine new];
        e->device = MTLCreateSystemDefaultDevice();
        e->queue = [e->device newCommandQueue];
        e->lib = load_kernels_library(e->device);
        assert(e->queue && e->lib);
        e->has_indexer = 1;
        e->max_ctx = 8192;
#define PIPE(field, name) e->field = make_pso(e->device, e->lib, @#name); assert(e->field)
        PIPE(p_gemv_bf16, gemv_bf16);
        PIPE(p_gemm_bf16_b, gemm_bf16_batch);
        PIPE(p_qsa_idx_qk_b, qsa_indexer_qk_pool_batch);
        PIPE(p_qsa_idx_pool, qsa_indexer_pool_blocks);
        PIPE(p_qsa_idx_score, qsa_indexer_score_blocks);
        PIPE(p_qsa_idx_topk512, qsa_indexer_topk512_select);
        PIPE(p_qsa_attn_dense, qsa_attn_decode_dense);
        PIPE(p_qsa_attn_causal_b, qsa_attn_batch_causal);
        PIPE(p_qsa_attn_sparse_b, qsa_attn_sparse_batch);
        PIPE(p_qsa_attn_causal_gqa8_b, qsa_attn_causal_gqa8_batch);
        PIPE(p_qsa_attn_causal_gqa8_sk, qsa_attn_causal_gqa8_splitk);
        PIPE(p_qsa_attn_sparse_gqa8_b, qsa_attn_sparse_gqa8_batch);
        PIPE(p_qsa_attn_sparse_gqa8_sk, qsa_attn_sparse_gqa8_splitk);
        PIPE(p_qsa_attn_splitk_red, qsa_attn_splitk_reduce);
#undef PIPE
        const size_t rows = MALM_MAX_BATCH, blocks = e->max_ctx / 4;
#define BUF(field, floats) e->field = alloc_shared(e->device, (floats) * sizeof(float)); assert(e->field)
        BUF(b_cur, rows * 2048);
        BUF(b_idx_q_raw, rows * 512);
        BUF(b_idx_q_rot, rows * 512);
        BUF(b_idx_k_raw_tmp, rows * 128);
        BUF(b_idx_k_raw_cache, 2 * MALM_IDX_RAW_RING * 128);
        BUF(b_idx_k_pool_cache, 2 * blocks * 128);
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
        test_mtp_pending_row(e);
        test_ring(e);

        srand(42);
        for (size_t i = 0; i < rows * 4096; i++) {
            ((float *)e->b_Q_rot.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
            ((float *)e->b_G_attn.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
        }
        for (size_t i = 0; i < e->max_ctx * 512; i++) {
            ((__fp16 *)e->b_K_cache.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
            ((__fp16 *)e->b_V_cache.contents)[i] = 2.f * rand() / (float)RAND_MAX - 1.f;
        }
        // At 513 visible blocks exactly one of two equal minima must be dropped.
        for (size_t i = 0; i < rows * 512; i++) ((float *)e->b_idx_q_rot.contents)[i] = 1.f;
        for (size_t i = 0; i < blocks * 128; i++) ((float *)e->b_idx_k_pool_cache.contents)[i] = i < 256 ? 0.f : 1.f;
        for (uint32_t b = 1; b <= rows; b++) {
            uint32_t count = qsa_gqa8_splitk_count(b, 8192);
            assert(b * count <= MALM_QSA_PARTIAL_SLOTS);
            assert(count != 1 && count <= 16);
            assert(!qsa_gqa8_splitk_count(b, 255));
        }
        const uint32_t batches[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14, 17, 23, 24,
            32, 33, 35, 40, 41, 56, 57, 70, 71, 128, 129, 256};
        for (size_t i = 0; i < sizeof(batches)/sizeof(batches[0]); i++) {
            test_attention(e, 2047, batches[i]);
            test_attention(e, 8192, batches[i]);
        }
        test_attention(e, 255, 40);
        test_attention(e, 255, 33);
        test_attention(e, 256, 2);
        test_attention(e, 511, 7);
        test_attention(e, 768, 5);
        test_attention(e, 256, 40);
        test_attention(e, 2055, 7);
        puts("MTP pending row and QSA ring, selection, scratch bounds and attention checks passed");
    }
    return 0;
}
