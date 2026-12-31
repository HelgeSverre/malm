// White-box Metal test. Use the actual encoders, including barriers and the CPU
// selection fallback, without loading model weights or exporting a test ABI.
#import "../metal/qwen4_engine.m"
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <assert.h>
#include "prefix_admission_test.h"

static void finish(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc) {
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
}

typedef struct { float score; uint32_t blk; } TestScoreIdx;

static inline int score_idx_worse(TestScoreIdx a, TestScoreIdx b) {
    return (a.score < b.score) || (a.score == b.score && a.blk > b.blk);
}

static int cmp_u32_asc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32_cpu(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void cpu_qsa_attn_row_q8(
    const float *Q_rot, const float *G_attn,
    const int8_t *K_q, const int8_t *V_q,
    const __fp16 *K_sc, const __fp16 *V_sc,
    const uint32_t *pos_list, uint32_t n_pos,
    float *out_4096
) {
    const float scale = 0.0625f; // 1/sqrt(256)
    float *scores = malloc((size_t)(n_pos ? n_pos : 1u) * sizeof(float));
    assert(scores);
    for (uint32_t h = 0; h < 16u; ++h) {
        uint32_t hk = h >> 3;
        const float *qh = Q_rot + h * 256u;
        const float *gh = G_attn + h * 256u;
        float mx = -INFINITY;
        for (uint32_t i = 0; i < n_pos; ++i) {
            uint32_t p = pos_list[i];
            const int8_t *kp = K_q + (size_t)(p * 2u + hk) * 256u;
            const __fp16 *ks = K_sc + (size_t)(p * 2u + hk) * 8u;
            float dot = 0.0f;
            for (uint32_t d = 0; d < 256u; ++d) dot += qh[d] * ((float)kp[d] * (float)ks[d >> 5]);
            scores[i] = dot * scale;
            if (scores[i] > mx) mx = scores[i];
        }
        float acc[256] = {0};
        float lsum = 0.0f;
        for (uint32_t i = 0; i < n_pos; ++i) {
            float w = expf(scores[i] - mx);
            lsum += w;
            uint32_t p = pos_list[i];
            const int8_t *vp = V_q + (size_t)(p * 2u + hk) * 256u;
            const __fp16 *vs = V_sc + (size_t)(p * 2u + hk) * 8u;
            for (uint32_t d = 0; d < 256u; ++d) acc[d] += w * ((float)vp[d] * (float)vs[d >> 5]);
        }
        float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        for (uint32_t d = 0; d < 256u; ++d) {
            float sig = 1.0f / (1.0f + expf(-gh[d]));
            out_4096[h * 256u + d] = acc[d] * inv * sig;
        }
    }
    free(scores);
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

    id<MTLBuffer> k_q8 = alloc_shared(e->device, 256 * 512 * sizeof(int8_t));
    id<MTLBuffer> v_q8 = alloc_shared(e->device, 256 * 512 * sizeof(int8_t));
    id<MTLBuffer> k_sc = alloc_shared(e->device, 256 * 16 * sizeof(__fp16));
    id<MTLBuffer> v_sc = alloc_shared(e->device, 256 * 16 * sizeof(__fp16));

    const uint32_t cases[][3] = { {0, 1, 0}, {17, 1, 0}, {100, 7, 1} };
    for (size_t c = 0; c < sizeof(cases)/sizeof(cases[0]); c++) {
        uint32_t pos0 = cases[c][0], B = cases[c][1], is_batch = cases[c][2];
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_qsa_qknorm_rope_kvstore(e, enc, layer, k_q8, v_q8, k_sc, v_sc, 0, 0, pos0, B, is_batch);
        finish(cb, enc);

        const float *qf = e->b_Q_full.contents;
        const float *kr = e->b_K_raw.contents, *vr = e->b_V_raw.contents;
        const float *qo = e->b_Q_rot.contents, *go = e->b_G_attn.contents;
        const int8_t *kq = k_q8.contents, *vq = v_q8.contents;
        const __fp16 *ks = k_sc.contents, *vs = v_sc.contents;
        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t p = pos0 + bi;
            for (uint32_t h = 0; h < 16u; h++) {
                const float *qh = qf + bi * 8192u + h * 512u;
                const float *gh = qh + 256u;
                float ss = 0.f;
                for (uint32_t d = 0; d < 256u; d++) {
                    ss += qh[d] * qh[d];
                    assert(fabsf(go[bi * 4096u + h * 256u + d] - gh[d]) < 1e-6f);
                }
                float inv = 1.0f / sqrtf(ss / 256.0f + 1e-6f);
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    float th = (float)p * powf(10000000.0f, -((float)(2u * lane)) / 64.0f);
                    float cs = cosf(th), sn = sinf(th);
                    float x0 = qh[lane] * inv * w[lane];
                    float x1 = qh[lane + 32u] * inv * w[lane + 32u];
                    assert(fabsf(qo[bi * 4096u + h * 256u + lane] - (x0 * cs - x1 * sn)) < 1e-4f);
                    assert(fabsf(qo[bi * 4096u + h * 256u + lane + 32u] - (x0 * sn + x1 * cs)) < 1e-4f);
                }
                for (uint32_t d = 64u; d < 256u; d++) {
                    assert(fabsf(qo[bi * 4096u + h * 256u + d] - qh[d] * inv * w[d]) < 1e-4f);
                }
            }
            for (uint32_t hk = 0; hk < 2u; hk++) {
                const float *kh = kr + bi * 512u + hk * 256u;
                const float *vh = vr + bi * 512u + hk * 256u;
                float kexp[256];
                float ss = 0.f;
                for (uint32_t d = 0; d < 256u; d++) ss += kh[d] * kh[d];
                float inv = 1.0f / sqrtf(ss / 256.0f + 1e-6f);
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    float th = (float)p * powf(10000000.0f, -((float)(2u * lane)) / 64.0f);
                    float cs = cosf(th), sn = sinf(th);
                    float x0 = kh[lane] * inv * w[256u + lane];
                    float x1 = kh[lane + 32u] * inv * w[256u + lane + 32u];
                    kexp[lane]       = x0 * cs - x1 * sn;
                    kexp[lane + 32u] = x0 * sn + x1 * cs;
                }
                for (uint32_t d = 64u; d < 256u; d++) kexp[d] = kh[d] * inv * w[256u + d];
                for (uint32_t d = 0; d < 256u; d++) {
                    size_t idx = (p * 2u + hk) * 256u + d;
                    size_t sidx = (p * 2u + hk) * 8u + (d >> 5);
                    float kd = (float)kq[idx] * (float)ks[sidx];
                    float vd = (float)vq[idx] * (float)vs[sidx];
                    float ke = fabsf(kd - kexp[d]);
                    float ve = fabsf(vd - vh[d]);
                    assert(isfinite(ke) && ke < 1.5e-2f);
                    assert(isfinite(ve) && ve < 1.5e-2f);
                }
            }
        }
    }
}

static void test_attention(MalmQwen4Engine *e, id<MTLBuffer> k_q8, id<MTLBuffer> v_q8,
                           id<MTLBuffer> k_sc, id<MTLBuffer> v_sc, uint32_t seq, uint32_t B) {
    const bool sparse = seq > 2051;
    const size_t bytes = B * 4096 * sizeof(float);
    float *q8_ref = malloc(bytes);
    assert(q8_ref);

    if (!sparse) {
        // Dense causal Q8_0_v2: compare GQA-8 v2 fast path vs scalar Q8 reference kernel
        id batch_q8 = e->p_qsa_attn_causal_gqa8_b_q8;
        id split_q8 = e->p_qsa_attn_causal_gqa8_sk_q8;
        for (int fast = 0; fast <= 1; fast++) {
            e->p_qsa_attn_causal_gqa8_b_q8 = fast ? batch_q8 : nil;
            e->p_qsa_attn_causal_gqa8_sk_q8 = fast ? split_q8 : nil;
            memset(e->b_attn_o.contents, 0xff, bytes);
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_qsa_dense_attn_ex(e, enc, k_q8, v_q8, k_sc, v_sc, 0, 0, seq - B, B);
            finish(cb, enc);
            if (!fast) memcpy(q8_ref, e->b_attn_o.contents, bytes);
        }
        e->p_qsa_attn_causal_gqa8_b_q8 = batch_q8;
        e->p_qsa_attn_causal_gqa8_sk_q8 = split_q8;
        const float *q8_actual = e->b_attn_o.contents;
        for (size_t i = 0; i < bytes / sizeof(float); i++) {
            float d = fabsf(q8_actual[i] - q8_ref[i]);
            if (!isfinite(d) || d > 5e-4f) {
                fprintf(stderr, "QSA Q8_0 dense seq=%u batch=%u index=%zu diff=%g\n", seq, B, i, d);
                exit(1);
            }
        }
    } else {
        // Sparse Q8_0_v2: run full live sparse path (topk512_v2 + GQA-8 v2 / MMA) and check rows vs CPU ref
        memset(e->b_attn_o.contents, 0xff, bytes);
        memset(e->b_idx_sel_pos.contents, 0xff, e->b_idx_sel_pos.length);
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        run_qsa_sparse_attention_sync_ex(e, &cb, &enc, NULL, 0, k_q8, v_q8, k_sc, v_sc, 0, 0, seq - B, B);
        finish(cb, enc);

        const float *got = (const float *)e->b_attn_o.contents;
        const uint32_t *sel_pos = (const uint32_t *)e->b_idx_sel_pos.contents;
        const uint32_t *sel_len = (const uint32_t *)e->b_idx_sel_len.contents;
        // Check first and last row against exact CPU Q8_0 sparse attention
        uint32_t check_rows[2] = { 0u, B - 1u };
        uint32_t n_check = (B > 1u) ? 2u : 1u;
        float cpu_row[4096];
        for (uint32_t ci = 0; ci < n_check; ++ci) {
            uint32_t bi = check_rows[ci];
            cpu_qsa_attn_row_q8(
                (const float *)e->b_Q_rot.contents + bi * 4096u,
                (const float *)e->b_G_attn.contents + bi * 4096u,
                (const int8_t *)k_q8.contents, (const int8_t *)v_q8.contents,
                (const __fp16 *)k_sc.contents, (const __fp16 *)v_sc.contents,
                sel_pos + bi * MALM_QSA_MAX_SEL, sel_len[bi], cpu_row);
            for (uint32_t d = 0; d < 4096u; ++d) {
                float diff = fabsf(got[bi * 4096u + d] - cpu_row[d]);
                if (!isfinite(diff) || diff > 1e-3f) {
                    fprintf(stderr, "QSA Q8_0 sparse seq=%u batch=%u bi=%u d=%u diff=%g\n", seq, B, bi, d, diff);
                    exit(1);
                }
            }
        }
    }
    free(q8_ref);
}

static void test_prefix_cache_q8(id<MTLDevice> dev) {
    MalmQwen4Engine *p = [MalmQwen4Engine new];
    p->device = dev;
    p->max_ctx = 128;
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
        @"qsa_attn_decode_dense_q8", @"qsa_attn_batch_causal_q8", @"qsa_attn_sparse_gqa8_mma_q8",
        @"qsa_attn_sparse_gqa8_batch_q8_v2", @"qsa_attn_sparse_gqa8_splitk_q8_v2",
        @"qsa_attn_causal_gqa8_batch_q8_v2", @"qsa_attn_causal_gqa8_splitk_q8_v2",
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
    id<MTLBuffer> b_S    = alloc_shared(e->device, 32 * 128 * 128 * sizeof(uint16_t));
    id<MTLBuffer> b_cs   = alloc_shared(e->device, 3 * 8192 * sizeof(float));
    id<MTLBuffer> b_wc   = alloc_shared(e->device, 4 * 8192 * sizeof(float));
    id<MTLBuffer> b_a    = alloc_shared(e->device, 32 * sizeof(float));
    id<MTLBuffer> b_dt   = alloc_shared(e->device, 32 * sizeof(float));
    id<MTLBuffer> b_norm = alloc_shared(e->device, 128 * sizeof(float));
    id<MTLBuffer> b_dum  = alloc_shared(e->device, 256);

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

    const size_t nS = 32ULL * 128ULL * 128ULL;
    uint16_t *S_init_bf16 = malloc(nS * sizeof(uint16_t));
    float *S_init_f32 = malloc(nS * sizeof(float));
    float *cs_init = malloc(b_cs.length);
    float *ref_S = malloc(nS * sizeof(float));
    float *got_S = malloc(nS * sizeof(float));
    float *ref_cs = malloc(b_cs.length);
    float *ref_y = malloc(maxB * 4096 * sizeof(float));
    assert(S_init_bf16 && S_init_f32 && cs_init && ref_S && got_S && ref_cs && ref_y);
    for (size_t i = 0; i < nS; ++i) {
        S_init_bf16[i] = f32_to_bf16_rne(0.05f * (2.f * rand() / (float)RAND_MAX - 1.f));
        S_init_f32[i]  = bf16_to_f32_cpu(S_init_bf16[i]);
    }
    for (size_t i = 0; i < b_cs.length / 4; ++i) cs_init[i] = 0.25f * (2.f * rand() / (float)RAND_MAX - 1.f);

    // 1. Test B=1, B=7 (sequential conv+l2), B=24 (parallel conv+l2 + concurrent cstate tail) vs CPU ref
    const uint32_t test_Bs[] = { 1, 7, 24 };
    for (size_t bi = 0; bi < 3; ++bi) {
        uint32_t B = test_Bs[bi];
        memcpy(ref_S, S_init_f32, nS * sizeof(float));
        memcpy(ref_cs, cs_init, b_cs.length);
        for (uint32_t t = 0; t < B; ++t) {
            gdn_cpu_step((const float *)b_qkvz.contents + t * 12288,
                         (const float *)b_ba.contents + t * 64,
                         (const float *)b_wc.contents, (const float *)b_a.contents,
                         (const float *)b_dt.contents, (const float *)b_norm.contents,
                         ref_cs, ref_S, ref_y + t * 4096);
        }

        memcpy(b_S.contents, S_init_bf16, nS * sizeof(uint16_t));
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
            [enc setComputePipelineState:e->p_gdn_recur_bf16];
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
            uint32_t rp[4] = { B, 0u, 0u, 0u };
            [enc setComputePipelineState:e->p_gdn_recur_b_bf16];
            [enc setBuffer:b_conv offset:0 atIndex:0]; [enc setBuffer:b_ba offset:0 atIndex:1];
            [enc setBuffer:b_a offset:0 atIndex:2];    [enc setBuffer:b_dt offset:0 atIndex:3];
            [enc setBuffer:b_S offset:0 atIndex:4];    [enc setBuffer:b_o offset:0 atIndex:5];
            [enc setBytes:rp length:sizeof(rp) atIndex:6];
            [enc setBuffer:b_dum offset:0 atIndex:7];  [enc setBuffer:b_dum offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4,32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            enc_barrier(enc);
            [enc setComputePipelineState:e->p_gdn_gate_norm_b];
            [enc setBuffer:b_o offset:0 atIndex:0];    [enc setBuffer:b_qkvz offset:0 atIndex:1];
            [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_y offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(8,B,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        finish(cb, enc);
        for (size_t i = 0; i < nS; ++i) got_S[i] = bf16_to_f32_cpu(((const uint16_t *)b_S.contents)[i]);
        assert_close("y_out", ref_y, (const float *)b_y.contents, (size_t)B * 4096, 1e-4f);
        assert_close("S",     ref_S, got_S, nS, 1.5e-2f);
        assert_close("cstate",ref_cs,(const float *)b_cs.contents, 3 * 8192, 0.0f);
    }

    // 2. Test ReplaySSM non-mutating verify (M=7, mode=2) + commit (mode=1) for EVERY m=0..6!
    const uint32_t K = 6, M = K + 1;
    for (uint32_t m = 0; m <= K; ++m) {
        uint32_t n_emit = m + 1u;
        memcpy(b_S.contents, S_init_bf16, nS * sizeof(uint16_t));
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
        uint32_t rp_ro[4] = { M, 2u, 0u, 0u };
        [enc setComputePipelineState:e->p_gdn_recur_b_bf16];
        [enc setBuffer:b_conv offset:0 atIndex:0]; [enc setBuffer:b_ba offset:0 atIndex:1];
        [enc setBuffer:b_a offset:0 atIndex:2];    [enc setBuffer:b_dt offset:0 atIndex:3];
        [enc setBuffer:b_S offset:0 atIndex:4];    [enc setBuffer:b_o offset:0 atIndex:5];
        [enc setBytes:rp_ro length:sizeof(rp_ro) atIndex:6];
        [enc setBuffer:b_dum offset:0 atIndex:7];  [enc setBuffer:b_dum offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(4,32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        enc_barrier(enc);
        [enc setComputePipelineState:e->p_gdn_gate_norm_b];
        [enc setBuffer:b_o offset:0 atIndex:0];    [enc setBuffer:b_qkvz offset:0 atIndex:1];
        [enc setBuffer:b_norm offset:0 atIndex:2]; [enc setBuffer:b_y offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8,M,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        finish(cb, enc);

        // S MUST remain BIT-IDENTICAL to S_init_bf16!
        assert(memcmp(b_S.contents, S_init_bf16, nS * sizeof(uint16_t)) == 0);

        // Post-verify commit (concurrent cstate rollback if m < K + unconditional in-place S commit!)
        uint32_t need_rollback = (m < K) ? 1u : 0u;
        if (need_rollback) memcpy(b_cs.contents, cs_init, b_cs.length);
        cb = [e->queue commandBuffer];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        uint32_t rp_cm[4] = { n_emit, 1u, 0u, 0u };
        if (need_rollback) {
            [enc setComputePipelineState:e->p_gdn_conv1d_b];
            [enc setBuffer:b_qkvz offset:0 atIndex:0]; [enc setBuffer:b_cs offset:0 atIndex:1];
            [enc setBuffer:b_wc offset:0 atIndex:2];   [enc setBuffer:b_conv offset:0 atIndex:3];
            [enc setBytes:rp_cm length:2 * sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        [enc setComputePipelineState:e->p_gdn_recur_b_bf16];
        [enc setBuffer:b_conv offset:0 atIndex:0]; [enc setBuffer:b_ba offset:0 atIndex:1];
        [enc setBuffer:b_a offset:0 atIndex:2];    [enc setBuffer:b_dt offset:0 atIndex:3];
        [enc setBuffer:b_S offset:0 atIndex:4];    [enc setBuffer:b_o offset:0 atIndex:5];
        [enc setBytes:rp_cm length:sizeof(rp_cm) atIndex:6];
        [enc setBuffer:b_dum offset:0 atIndex:7];  [enc setBuffer:b_dum offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(4,32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        finish(cb, enc);

        memcpy(ref_S, S_init_f32, nS * sizeof(float));
        memcpy(ref_cs, cs_init, b_cs.length);
        for (uint32_t t = 0; t < n_emit; ++t) {
            gdn_cpu_step((const float *)b_qkvz.contents + t * 12288,
                         (const float *)b_ba.contents + t * 64,
                         (const float *)b_wc.contents, (const float *)b_a.contents,
                         (const float *)b_dt.contents, (const float *)b_norm.contents,
                         ref_cs, ref_S, ref_y + t * 4096);
        }
        for (size_t i = 0; i < nS; ++i) got_S[i] = bf16_to_f32_cpu(((const uint16_t *)b_S.contents)[i]);
        assert_close("replay_y", ref_y, (const float *)b_y.contents, (size_t)n_emit * 4096, 1e-4f);
        assert_close("replay_S", ref_S, got_S, nS, 1.5e-2f);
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
        [enc setComputePipelineState:e->p_gdn_recur_bf16];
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
        assert_close("followup_y", ref_y, (const float *)b_y.contents, 4096, 5e-3f);
    }

    free(S_init_bf16); free(S_init_f32); free(cs_init); free(ref_S); free(got_S); free(ref_cs); free(ref_y);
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
        PIPE(p_lm_head_q4_0_b8_fast, lm_head_q4_0_b8_fast);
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
    TestScoreIdx heap[MALM_QSA_TOP_BLOCKS];
    for (uint32_t k = 0; k < MALM_QSA_TOP_BLOCKS; ++k) {
        heap[k].score = sb[k];
        heap[k].blk = k;
    }
    for (int32_t start = (int32_t)(MALM_QSA_TOP_BLOCKS / 2u) - 1; start >= 0; --start) {
        uint32_t idx = (uint32_t)start;
        TestScoreIdx v = heap[idx];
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
        TestScoreIdx v = { sb[b], b };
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

    // 2. qsa_qknorm_rope_kvstore_mrope_batch_q8: exact [11, 11, 10] IMROPE + shifted post-image RoPE
    {
        id<MTLComputePipelineState> pso = make_pso(dev, lib, @"qsa_qknorm_rope_kvstore_mrope_batch_q8");
        assert(pso);
        const uint32_t B = 4u;
        const uint32_t max_ctx = 64u;
        id<MTLBuffer> bQ   = alloc_shared(dev, B * 8192u * sizeof(float));
        id<MTLBuffer> bK   = alloc_shared(dev, B * 512u  * sizeof(float));
        id<MTLBuffer> bV   = alloc_shared(dev, B * 512u  * sizeof(float));
        id<MTLBuffer> bWq  = alloc_shared(dev, 256u * sizeof(float));
        id<MTLBuffer> bWk  = alloc_shared(dev, 256u * sizeof(float));
        id<MTLBuffer> bQo  = alloc_shared(dev, B * 4096u * sizeof(float));
        id<MTLBuffer> bGo  = alloc_shared(dev, B * 4096u * sizeof(float));
        id<MTLBuffer> bKq  = alloc_shared(dev, max_ctx * 512u * sizeof(int8_t));
        id<MTLBuffer> bVq  = alloc_shared(dev, max_ctx * 512u * sizeof(int8_t));
        id<MTLBuffer> bKsc = alloc_shared(dev, max_ctx * 16u * sizeof(__fp16));
        id<MTLBuffer> bVsc = alloc_shared(dev, max_ctx * 16u * sizeof(__fp16));
        id<MTLBuffer> bMp  = alloc_shared(dev, B * 4u * sizeof(int32_t));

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
        [enc setBuffer:bQ   offset:0 atIndex:0];
        [enc setBuffer:bK   offset:0 atIndex:1];
        [enc setBuffer:bV   offset:0 atIndex:2];
        [enc setBuffer:bWq  offset:0 atIndex:3];
        [enc setBuffer:bWk  offset:0 atIndex:4];
        [enc setBuffer:bQo  offset:0 atIndex:5];
        [enc setBuffer:bGo  offset:0 atIndex:6];
        [enc setBuffer:bKq  offset:0 atIndex:7];
        [enc setBuffer:bVq  offset:0 atIndex:8];
        [enc setBuffer:bKsc offset:0 atIndex:9];
        [enc setBuffer:bVsc offset:0 atIndex:10];
        [enc setBuffer:bMp  offset:0 atIndex:11];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(5, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        finish(cb, enc);

        const float *qout = bQo.contents;
        const int8_t *kq = bKq.contents;
        const __fp16 *ks = bKsc.contents;
        for (uint32_t bi = 0; bi < B; ++bi) {
            int32_t pt = coords[bi * 4 + 0], ph = coords[bi * 4 + 1], pw = coords[bi * 4 + 2], kv = coords[bi * 4 + 3];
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
                float k0 = (float)kq[kv * 512u + lane] * (float)ks[kv * 16u + (lane >> 5)];
                float k1 = (float)kq[kv * 512u + lane + 32u] * (float)ks[kv * 16u + ((lane + 32u) >> 5)];
                assert(fabsf(k0 - (x0 * c - x1 * s)) < 2e-2f);
                assert(fabsf(k1 - (x0 * s + x1 * c)) < 2e-2f);
            }
        }

        // Test shifted 1D post-image mode: cfg=(0, rope0=7, kv0=14, 0) for B=1
        int32_t cfg_post[4] = { 0, 7, 14, 0 };
        cb = [q commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bQ   offset:0 atIndex:0];
        [enc setBuffer:bK   offset:0 atIndex:1];
        [enc setBuffer:bV   offset:0 atIndex:2];
        [enc setBuffer:bWq  offset:0 atIndex:3];
        [enc setBuffer:bWk  offset:0 atIndex:4];
        [enc setBuffer:bQo  offset:0 atIndex:5];
        [enc setBuffer:bGo  offset:0 atIndex:6];
        [enc setBuffer:bKq  offset:0 atIndex:7];
        [enc setBuffer:bVq  offset:0 atIndex:8];
        [enc setBuffer:bKsc offset:0 atIndex:9];
        [enc setBuffer:bVsc offset:0 atIndex:10];
        [enc setBuffer:bMp  offset:0 atIndex:11];
        [enc setBytes:cfg_post length:sizeof(cfg_post) atIndex:12];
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
        TestScoreIdx heap[MALM_QSA_TOP_BLOCKS];
        for (uint32_t k = 0u; k < MALM_QSA_TOP_BLOCKS; ++k) {
            heap[k].score = scores[k];
            heap[k].blk   = k;
        }
        for (int32_t start = (int32_t)(MALM_QSA_TOP_BLOCKS / 2u) - 1; start >= 0; --start) {
            uint32_t idx = (uint32_t)start;
            TestScoreIdx v = heap[idx];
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
            TestScoreIdx v = { scores[b], b };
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

        id<MTLComputePipelineState> saved_mma = e->p_qsa_attn_sparse_gqa8_mma_q8;

        // Reference: GQA-8 Q8_0_v2 without MMA
        e->p_qsa_attn_sparse_gqa8_mma_q8 = nil;
        memset(e->b_attn_o.contents, 0xff, bytes);
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        run_qsa_sparse_attention_sync_ex(e, &cb, &enc, NULL, 0, k_q8, v_q8, k_sc, v_sc, 0, 0, pos0, B);
        finish(cb, enc);
        memcpy(ref, e->b_attn_o.contents, bytes);

        // Fast path: GPU topk512_v2 + qsa_attn_sparse_gqa8_mma_q8
        e->p_qsa_attn_sparse_gqa8_mma_q8 = saved_mma;
        memset(e->b_attn_o.contents, 0xff, bytes);
        cb = [e->queue commandBuffer];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        run_qsa_sparse_attention_sync_ex(e, &cb, &enc, NULL, 0, k_q8, v_q8, k_sc, v_sc, 0, 0, pos0, B);
        finish(cb, enc);

        const float *got = (const float *)e->b_attn_o.contents;
        float max_diff = 0.0f;
        for (size_t i = 0; i < (size_t)B * 4096u; ++i) {
            float d = fabsf(got[i] - ref[i]);
            if (!isfinite(d) || d > max_diff) max_diff = d;
        }
        if (!isfinite(max_diff) || max_diff > 5e-4f) {
            fprintf(stderr, "QSA MMA Q8 prefill fail B=%u max_diff=%g\n", B, max_diff);
            exit(1);
        }
        free(ref);
    }
}

static void test_sprint_s_verify_and_tree_q8(
    MalmQwen4Engine *e,
    id<MTLBuffer> k_q8, id<MTLBuffer> v_q8,
    id<MTLBuffer> k_sc, id<MTLBuffer> v_sc
) {
    // 1. Test tree_sparse_gqa8_q8, tree_sparse_gqa8_sk_q8, and verify_shared_sk_q8 on a branched 6-node tree
    const uint32_t B = 6u;
    const uint32_t pos0 = 4096u;
    MalmTreeMeta tm;
    memset(&tm, 0, sizeof(tm));
    tm.B = B;
    tm.pos0 = pos0;
    const int32_t  par[6]  = { -1, 0, 1, 1, 0, 4 };
    const uint32_t dep[6]  = {  0, 1, 2, 2, 1, 2 };
    const uint32_t mask[6] = { 0x01u, 0x03u, 0x07u, 0x0Bu, 0x11u, 0x31u };
    for (uint32_t i = 0u; i < B; ++i) {
        tm.parent[i]   = par[i];
        tm.depth[i]    = dep[i];
        tm.anc_mask[i] = mask[i];
    }
    e->spec_tree_meta = tm;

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
    float *got_sp   = (float *)malloc(bytes);
    float *got_tree = (float *)malloc(bytes);
    float *got_sh   = (float *)malloc(bytes);
    assert(got_sp && got_tree && got_sh);

    // A0. Single-pass Q8_0 tree_sparse_gqa8_q8
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:e->p_qsa_attn_tree_sparse_gqa8_q8];
        [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
        [enc setBuffer:e->b_G_attn      offset:0 atIndex:1];
        [enc setBuffer:k_q8             offset:0 atIndex:2];
        [enc setBuffer:v_q8             offset:0 atIndex:3];
        [enc setBuffer:k_sc             offset:0 atIndex:4];
        [enc setBuffer:v_sc             offset:0 atIndex:5];
        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6];
        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
        [enc setBuffer:e->b_attn_o      offset:0 atIndex:8];
        [enc setBytes:&tm length:sizeof(tm) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        memcpy(got_sp, e->b_attn_o.contents, bytes);
    }

    // A1. Split-K Q8_0 tree_sparse_gqa8_sk_q8
    {
        uint32_t n_splits = 8u;
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:e->p_qsa_attn_tree_sparse_gqa8_sk_q8];
        [enc setBuffer:e->b_Q_rot       offset:0 atIndex:0];
        [enc setBuffer:k_q8             offset:0 atIndex:1];
        [enc setBuffer:v_q8             offset:0 atIndex:2];
        [enc setBuffer:k_sc             offset:0 atIndex:3];
        [enc setBuffer:v_sc             offset:0 atIndex:4];
        [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:5];
        [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:6];
        [enc setBuffer:e->b_attn_part_o offset:0 atIndex:7];
        [enc setBuffer:e->b_attn_part_ml offset:0 atIndex:8];
        [enc setBytes:&tm length:sizeof(tm) atIndex:9];
        [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:10];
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

    // B. union + verify_shared_sk_q8 (flags=3, n_splits=16)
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

        [enc setComputePipelineState:e->p_qsa_attn_sparse_verify_sh_sk_q8];
        [enc setBuffer:e->b_Q_rot       offset:0          atIndex:0];
        [enc setBuffer:k_q8             offset:0          atIndex:1];
        [enc setBuffer:v_q8             offset:0          atIndex:2];
        [enc setBuffer:k_sc             offset:0          atIndex:3];
        [enc setBuffer:v_sc             offset:0          atIndex:4];
        [enc setBuffer:e->b_idx_sel_pos offset:u_pos_off  atIndex:5];
        [enc setBuffer:e->b_idx_sel_pos offset:u_len_off  atIndex:6];
        [enc setBuffer:e->b_idx_sel_pos offset:u_mask_off atIndex:7];
        [enc setBuffer:e->b_attn_part_o offset:0          atIndex:8];
        [enc setBuffer:e->b_attn_part_ml offset:0         atIndex:9];
        [enc setBytes:&svp length:sizeof(svp) atIndex:10];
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
        float d_ts = fabsf(got_tree[i] - got_sp[i]);
        float d_vs = fabsf(got_sh[i] - got_tree[i]);
        if (!isfinite(d_ts) || d_ts > max_ts) max_ts = d_ts;
        if (!isfinite(d_vs) || d_vs > max_vs) max_vs = d_vs;
    }
    if (max_ts > 1e-4f || max_vs > 2e-4f) {
        fprintf(stderr, "Tree/verify_shared Q8 fail max_ts=%g max_vs=%g\n", max_ts, max_vs);
        exit(1);
    }

    // Also verify row 5 against exact CPU Q8_0 tree sparse attention
    {
        uint32_t plist[MALM_QSA_MAX_SEL + 8u];
        uint32_t pn = 0u;
        for (uint32_t k = 0; k < sel_len[5]; ++k) {
            uint32_t p = sel_pos[5u * MALM_QSA_MAX_SEL + k];
            if (p < pos0) plist[pn++] = p;
        }
        for (uint32_t j = 0; j < B; ++j) if ((tm.anc_mask[5] >> j) & 1u) plist[pn++] = pos0 + j;
        float cpu_row[4096];
        cpu_qsa_attn_row_q8(
            (const float *)e->b_Q_rot.contents + 5u * 4096u,
            (const float *)e->b_G_attn.contents + 5u * 4096u,
            (const int8_t *)k_q8.contents, (const int8_t *)v_q8.contents,
            (const __fp16 *)k_sc.contents, (const __fp16 *)v_sc.contents,
            plist, pn, cpu_row);
        for (uint32_t d = 0; d < 4096u; ++d) {
            assert(fabsf(got_sh[5u * 4096u + d] - cpu_row[d]) < 1e-3f);
        }
    }

    // 2. Test Q8_0 tree causal attention vs exact CPU reference (dense pos0=128)
    tm.pos0 = 128u;
    {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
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
        for (uint32_t bi = 0; bi < B; ++bi) {
            uint32_t plist[128 + 8];
            uint32_t pn = 0;
            for (uint32_t p = 0; p < 128u; ++p) plist[pn++] = p;
            for (uint32_t j = 0; j < B; ++j) if ((tm.anc_mask[bi] >> j) & 1u) plist[pn++] = 128u + j;
            float cpu_row[4096];
            cpu_qsa_attn_row_q8(
                (const float *)e->b_Q_rot.contents + bi * 4096u,
                (const float *)e->b_G_attn.contents + bi * 4096u,
                (const int8_t *)k_q8.contents, (const int8_t *)v_q8.contents,
                (const __fp16 *)k_sc.contents, (const __fp16 *)v_sc.contents,
                plist, pn, cpu_row);
            for (uint32_t d = 0; d < 4096u; ++d) {
                float diff = fabsf(got_q8c[bi * 4096u + d] - cpu_row[d]);
                if (!isfinite(diff) || diff > 1e-3f) {
                    fprintf(stderr, "tree_causal_q8 fail bi=%u d=%u diff=%g\n", bi, d, diff);
                    exit(1);
                }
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

    free(got_sp);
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
    malm_disk_cache_set_dflash2_fingerprint(dc, 0xDF200001ULL);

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

    // Cold restart: re-open directory and verify bit-exact prefix load with matching DFlash2 fingerprint
    assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);
    malm_disk_cache_set_dflash2_fingerprint(dc, 0xDF200001ULL);
    uint32_t query[280];
    for (uint32_t i = 0u; i < len; ++i) query[i] = s.tokens[i];
    for (uint32_t i = len; i < 280u; ++i) query[i] = 99999u + i;

    MalmDiskCacheMatch m;
    assert(malm_disk_cache_find_best_ex(dc, query, 280u, 279u, 0ULL, 1u, &m) == 1);
    assert(m.n_tokens == len && m.is_sys_anchor == 1u && m.df_valid == 1u);

    MalmPrefixSnapshot loaded;
    memset(&loaded, 0, sizeof(loaded));
    assert(malm_disk_cache_find_and_load_ex(dc, query, 280u, 279u, 0ULL, 1u, &loaded) == MALM_DISK_CACHE_OK);
    assert(loaded.len == len && loaded.df_valid == 1u && loaded.df_ring_len == 259u);
    assert(loaded.engram[0] == 42 && loaded.engram[1] == 99);
    assert(memcmp(loaded.tokens, s.tokens, len * sizeof(uint32_t)) == 0);
    assert(memcmp(loaded.gdn_S, s.gdn_S, 30ULL * 32ULL * 128ULL * 128ULL * sizeof(uint16_t)) == 0);
    assert(memcmp(loaded.K_cache[5], s.K_cache[5], (size_t)len * 512ULL) == 0);
    assert(memcmp(loaded.V_scales[9], s.V_scales[9], (size_t)len * 32ULL) == 0);
    assert(memcmp(loaded.idx_k_pool[10], s.idx_k_pool[10], (size_t)(len >> 2) * 256ULL) == 0);
    assert(memcmp(loaded.df_K_ring, s.df_K_ring, MALM_DC_DF_RING_BYTES) == 0);
    malm_prefix_snapshot_free(&loaded);

    // Swapping DFlash2 drafter weights MUST drop stale df_K_ring/df_V_ring while keeping trunk KV!
    malm_disk_cache_set_dflash2_fingerprint(dc, 0xDF200002ULL);
    memset(&loaded, 0, sizeof(loaded));
    assert(malm_disk_cache_find_and_load_ex(dc, query, 280u, 279u, 0ULL, 1u, &loaded) == MALM_DISK_CACHE_OK);
    assert(loaded.len == len && loaded.df_valid == 0u && loaded.df_ring_len == 0u);
    assert(loaded.df_K_ring == NULL && loaded.df_V_ring == NULL);
    malm_prefix_snapshot_free(&loaded);

    // Ghost index eviction + fallback: save a shorter 128-token prefix, delete the 259-token file
    // externally, and verify find_and_load_ex evicts the ghost entry and loads the 128-token entry!
    s.len = 128u;
    s.df_valid = 0u;
    s.df_ring_len = 0u;
    assert(malm_disk_cache_save(dc, &s) == MALM_DISK_CACHE_OK);
    char del_path[512];
    snprintf(del_path, sizeof(del_path), "%s/%s", tmpdir, m.filename);
    assert(unlink(del_path) == 0);
    memset(&loaded, 0, sizeof(loaded));
    assert(malm_disk_cache_find_and_load_ex(dc, query, 280u, 279u, 0ULL, 1u, &loaded) == MALM_DISK_CACHE_OK);
    assert(loaded.len == 128u);
    malm_prefix_snapshot_free(&loaded);
    s.len = len;

    // Unsigned underflow check: sd->disk_size > total_file_size MUST fail validation as CORRUPT!
    {
        uint8_t bad_hdr_blk[MALM_DISK_CACHE_PAGE_SIZE];
        memset(bad_hdr_blk, 0, sizeof(bad_hdr_blk));
        MalmDiskCacheHeader bh;
        memset(&bh, 0, sizeof(bh));
        bh.magic             = MALM_DISK_CACHE_MAGIC;
        bh.version           = MALM_DISK_CACHE_VERSION;
        bh.header_size       = (uint32_t)sizeof(MalmDiskCacheHeader);
        bh.model_fingerprint = compat.model_fingerprint;
        bh.compat_hash       = dc->compat_hash;
        bh.kv_q8             = compat.kv_q8;
        bh.gdn_bf16          = compat.gdn_bf16;
        bh.has_indexer       = compat.has_indexer;
        bh.has_mtp           = compat.has_mtp;
        bh.ctx_cap           = compat.ctx_cap;
        bh.n_qsa_layers      = MALM_DISK_CACHE_MAX_QSA_LAYERS;
        bh.n_gdn_layers      = MALM_DISK_CACHE_MAX_GDN_LAYERS;
        bh.n_tokens          = 4u;
        bh.cap               = 256u;
        bh.n_sections        = 1u;
        bh.tokens_offset     = (uint64_t)sizeof(MalmDiskCacheHeader);
        bh.payload_offset    = MALM_DISK_CACHE_PAGE_SIZE;
        bh.total_file_size   = MALM_DISK_CACHE_PAGE_SIZE * 2ULL;
        bh.sections[0].section_id  = MALM_DC_SEC_GDN_S;
        bh.sections[0].file_offset = MALM_DISK_CACHE_PAGE_SIZE;
        bh.sections[0].raw_size    = 0xFFFFFFFFFFFFF000ULL;
        bh.sections[0].disk_size   = 0xFFFFFFFFFFFFF000ULL;
        uint32_t dummy_toks[4] = { 1u, 2u, 3u, 4u };
        bh.token_hash = malm_xxh64(dummy_toks, sizeof(dummy_toks), 0x4D414C4D544F4B31ULL);
        memcpy(bad_hdr_blk, &bh, sizeof(bh));
        memcpy(bad_hdr_blk + bh.tokens_offset, dummy_toks, sizeof(dummy_toks));
        uint64_t hck = malm_xxh64(bad_hdr_blk, MALM_DISK_CACHE_PAGE_SIZE, 0x4D414C4D48445231ULL);
        memcpy(bad_hdr_blk + offsetof(MalmDiskCacheHeader, header_checksum), &hck, sizeof(hck));
        assert(malm_dc_validate_header_block(
            bad_hdr_blk, MALM_DISK_CACHE_PAGE_SIZE, bh.total_file_size, &dc->compat, dc->compat_hash
        ) == MALM_DISK_CACHE_ERR_CORRUPT);
    }
    malm_disk_cache_free(dc);

    // Compat mismatch check (FP16 / different model must reject Q8_0 v2 disk cache entry!)
    compat.kv_q8 = 0u;
    assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);
    assert(malm_disk_cache_find_best_ex(dc, query, 280u, 279u, 0ULL, 1u, &m) == 0);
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
    id<MTLComputePipelineState> p_hcu_ref  = make_pso(e->device, e->lib, @"hc_up_collapse_q6_k_prefill_bm32");
    id<MTLComputePipelineState> p_hcu_fast = make_pso(e->device, e->lib, @"hc_up_collapse_q6_k_b8_fast");
    id<MTLComputePipelineState> p_sh_ref   = make_pso(e->device, e->lib, @"shexp_fused_gate_up_swiglu_q8_0_batch");
    id<MTLComputePipelineState> p_sh_fast  = make_pso(e->device, e->lib, @"shexp_fused_gate_up_swiglu_q8_0_b8_fast");
    id<MTLComputePipelineState> p_rt_ref   = make_pso(e->device, e->lib, @"moe_router_gemv_topk8_batch");
    id<MTLComputePipelineState> p_rt_fast  = make_pso(e->device, e->lib, @"moe_router_gemv_topk8_b8_fast");
    id<MTLComputePipelineState> p_lm_fast  = make_pso(e->device, e->lib, @"lm_head_q4_0_b8_fast");
    id<MTLComputePipelineState> p_df_fast  = make_pso(e->device, e->lib, @"df2_lm_head_narrow_q4_0_b8_fast");
    assert(p_q8_ref && p_q8_fast && p_bf_ref && p_bf_fast && p_q5_ref && p_q5_fast && p_q4_ref && p_q4_fast);
    assert(p_hcd_ref && p_hcd_fast && p_hcu_ref && p_hcu_fast && p_sh_ref && p_sh_fast);
    assert(p_rt_ref && p_rt_fast && p_lm_fast && p_df_fast);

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
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 32u, (B + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
        id<MTLBuffer> ln = alloc_shared(e->device, (size_t)B * V * 4ULL);
        uint32_t ld[4] = { 2048u, V, B, 0u };
        cb = [e->queue commandBuffer]; enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_lm_fast];
        [enc setBuffer:lmq offset:0 atIndex:0]; [enc setBuffer:lms offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:ln offset:0 atIndex:3];
        [enc setBytes:ld length:sizeof(ld) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        const uint8_t *qbytes = (const uint8_t *)lmq.contents;
        const __fp16 *qsc = (const __fp16 *)lms.contents;
        const float *xptr = (const float *)b_X.contents;
        const float *lptr = (const float *)ln.contents;
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t r = 0; r < V; r += 37u) {
                float acc = 0.0f;
                for (uint32_t ib = 0; ib < 64u; ++ib) {
                    const uint8_t *qb = qbytes + ((size_t)r * 64u + ib) * 16u;
                    float sc = (float)qsc[(size_t)r * 64u + ib];
                    const float *xb = xptr + (size_t)t * 2048u + ib * 32u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        acc += ((float)(qb[j] & 0xFu) - 7.5f) * sc * xb[j];
                        acc += ((float)(qb[j] >> 4)   - 7.5f) * sc * xb[16u + j];
                    }
                }
                assert(fabsf(acc - lptr[(size_t)t * V + r]) < 5e-3f);
            }
        }
        // Also verify df2_lm_head_narrow_q4_0_b8_fast when all rows < n_base
        uint32_t nd[4] = { 2048u, V, B, V };
        memset(ln.contents, 0, ln.length);
        cb = [e->queue commandBuffer]; enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_df_fast];
        [enc setBuffer:lmq offset:0 atIndex:0]; [enc setBuffer:lms offset:0 atIndex:1];
        [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:ln offset:0 atIndex:3];
        [enc setBytes:nd length:sizeof(nd) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((V + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        for (uint32_t t = 0; t < B; ++t) {
            float acc = 0.0f;
            uint32_t r = 17u;
            for (uint32_t ib = 0; ib < 64u; ++ib) {
                const uint8_t *qb = qbytes + ((size_t)r * 64u + ib) * 16u;
                float sc = (float)qsc[(size_t)r * 64u + ib];
                const float *xb = xptr + (size_t)t * 2048u + ib * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    acc += ((float)(qb[j] & 0xFu) - 7.5f) * sc * xb[j];
                    acc += ((float)(qb[j] >> 4)   - 7.5f) * sc * xb[16u + j];
                }
            }
            assert(fabsf(acc - lptr[(size_t)t * V + r]) < 5e-3f);
        }
    }
}

static void test_sprint_t_moe_prefill(MalmQwen4Engine *e) {
    id<MTLComputePipelineState> p_hist  = make_pso(e->device, e->lib, @"moe_group_hist_par");
    id<MTLComputePipelineState> p_scan  = make_pso(e->device, e->lib, @"moe_group_scan_worklist");
    id<MTLComputePipelineState> p_scat  = make_pso(e->device, e->lib, @"moe_group_scatter_par");
    id<MTLComputePipelineState> p_gu_r  = make_pso(e->device, e->lib, @"moe_fused_gate_up_swiglu_iq4_xs_batch");
    id<MTLComputePipelineState> p_gu[4] = {
        make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_wl_bm16_bn64"),
        make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_wl_bn32"),
        make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_wl_bn16"),
        make_pso(e->device, e->lib, @"moe_gate_up_iq4_xs_wl_bn8")
    };
    id<MTLComputePipelineState> p_dn_r  = make_pso(e->device, e->lib, @"moe_down_sum_q4_k_batch");
    id<MTLComputePipelineState> p_red   = make_pso(e->device, e->lib, @"moe_reduce_top8_batch");
    id<MTLComputePipelineState> p_dn[4] = {
        make_pso(e->device, e->lib, @"moe_down_q4_k_wl_bm32_bn64"),
        make_pso(e->device, e->lib, @"moe_down_q4_k_wl_bm64_bn32"),
        make_pso(e->device, e->lib, @"moe_down_q4_k_wl_bm64_bn16"),
        make_pso(e->device, e->lib, @"moe_down_q4_k_wl_bm64_bn8")
    };
    assert(p_hist && p_scan && p_scat && p_gu_r && p_dn_r && p_red);
    for (int k = 0; k < 4; ++k) assert(p_gu[k] && p_dn[k]);

    uint32_t seed = 0x13579BDFu;
    const uint32_t B = 128u, E = 32u, PSTRIDE = MALM_MAX_BATCH;
    id<MTLBuffer> b_ids   = alloc_shared(e->device, (size_t)B * 8ULL * 4ULL);
    id<MTLBuffer> b_tw    = alloc_shared(e->device, (size_t)B * 8ULL * 4ULL);
    id<MTLBuffer> ep_new  = alloc_shared(e->device, 256ULL * PSTRIDE * 4ULL);
    id<MTLBuffer> ec_new  = alloc_shared(e->device, 256ULL * 4ULL);
    id<MTLBuffer> ae_new  = alloc_shared(e->device, 256ULL * 4ULL);
    id<MTLBuffer> ac_new  = alloc_shared(e->device, 16ULL);
    id<MTLBuffer> hist    = alloc_shared(e->device, 64ULL * 256ULL * 2ULL);
    id<MTLBuffer> wpool   = alloc_shared(e->device, 3072ULL * 8ULL);
    id<MTLBuffer> ind     = alloc_shared(e->device, 8ULL * 16ULL);

    // Skewed expert IDs so all 4 worklist buckets (BN=64, 32, 16, 8) execute!
    uint32_t *ids = b_ids.contents;
    float *tw = b_tw.contents;
    uint32_t ec_ref[256] = {0};
    uint32_t *ep_ref = calloc(256ULL * PSTRIDE, sizeof(uint32_t));
    assert(ep_ref);
    for (uint32_t t = 0; t < B; ++t) {
        for (uint32_t k = 0; k < 8u; ++k) {
            uint32_t r = st_rng(&seed) % 100u;
            uint32_t ex = (r < 45u) ? (k % 4u) : ((r < 75u) ? (4u + (st_rng(&seed) % 8u)) : (12u + (st_rng(&seed) % (E - 12u))));
            uint32_t p = t * 8u + k;
            ids[p] = ex;
            tw[p]  = 0.125f + 0.01f * (float)k;
            ep_ref[ex * PSTRIDE + ec_ref[ex]++] = p;
        }
    }
    uint32_t ac_ref = 0u;
    for (uint32_t ex = 0; ex < 256u; ++ex) if (ec_ref[ex] > 0u) ac_ref++;

    MalmMoeGroupCfg gcfg = {
        .n_pairs = B * 8u, .p_stride = PSTRIDE, .n_parts = (B * 8u + 255u) / 256u,
        .swap_mask = (1u << 0) | (1u << 4),
        .gu_b = {64, 32, 16, 8}, .gu_m = {32, 16, 16, 16},
        .dn_b = {64, 32, 16, 8}, .dn_m = {64, 32, 32, 32},
        .gu_t0_min = 41u, .dn_t0_min = 49u
    };
    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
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

    // Bit-exact grouping verification vs CPU reference
    assert(ac_ref == *(uint32_t *)ac_new.contents);
    for (uint32_t ex = 0; ex < 256u; ++ex) {
        assert(ec_ref[ex] == ((uint32_t *)ec_new.contents)[ex]);
        for (uint32_t k = 0; k < ec_ref[ex]; ++k) {
            assert(ep_ref[ex * PSTRIDE + k] == ((uint32_t *)ep_new.contents)[ex * PSTRIDE + k]);
        }
    }
    free(ep_ref);

    // 4-bucket IQ4_XS Gate+Up & Q4_K Down + Reduce parity vs batch reference kernels
    id<MTLBuffer> b_X   = alloc_shared(e->device, (size_t)B * 2048ULL * 4ULL);
    id<MTLBuffer> b_Wgu = alloc_shared(e->device, (size_t)(E + 4u) * 512ULL * 8ULL * 136ULL);
    id<MTLBuffer> b_Wdn = alloc_shared(e->device, (size_t)E * 2048ULL * 2ULL * 144ULL);
    id<MTLBuffer> b_hr  = alloc_shared(e->device, (size_t)B * 8ULL * 512ULL * 4ULL);
    id<MTLBuffer> b_hn  = alloc_shared(e->device, (size_t)B * 8ULL * 512ULL * 4ULL);
    id<MTLBuffer> b_dn  = alloc_shared(e->device, (size_t)B * 8ULL * 2048ULL * 4ULL);
    id<MTLBuffer> b_yr  = alloc_shared(e->device, (size_t)B * 2048ULL * 4ULL);
    id<MTLBuffer> b_yn  = alloc_shared(e->device, (size_t)B * 2048ULL * 4ULL);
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
    [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:b_ids offset:0 atIndex:3];
    [enc setBuffer:b_hr offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(128, 8, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
    [enc setBuffer:b_ids offset:0 atIndex:2]; [enc setBuffer:b_tw offset:0 atIndex:3];
    [enc setBuffer:b_yr offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
    enc_barrier(enc);
    [enc setComputePipelineState:p_red];
    [enc setBuffer:b_dn offset:0 atIndex:0]; [enc setBuffer:b_tw offset:0 atIndex:1];
    [enc setBuffer:b_yn offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish(cb, enc);
    double gu_dot = 0.0, gu_nr = 0.0, gu_nn = 0.0;
    for (size_t i = 0; i < (size_t)B * 8ULL * 512ULL; ++i) {
        float r = ((float *)b_hr.contents)[i], n = ((float *)b_hn.contents)[i];
        gu_dot += (double)r * n; gu_nr += (double)r * r; gu_nn += (double)n * n;
        if (!isfinite(n) || fabsf(r - n) > 2e-2f * fmaxf(1.0f, fabsf(r))) {
            fprintf(stderr, "MoE GU mismatch i=%zu ref=%g new=%g diff=%g\n", i, r, n, fabsf(r - n));
            exit(1);
        }
    }
    assert(gu_dot / sqrt(gu_nr * gu_nn) > 0.9999);
    double dn_dot = 0.0, dn_nr = 0.0, dn_nn = 0.0;
    for (size_t i = 0; i < (size_t)B * 2048ULL; ++i) {
        float r = ((float *)b_yr.contents)[i], n = ((float *)b_yn.contents)[i];
        dn_dot += (double)r * n; dn_nr += (double)r * r; dn_nn += (double)n * n;
        if (!isfinite(n) || fabsf(r - n) > 2e-2f * fmaxf(1.0f, fabsf(r))) {
            fprintf(stderr, "MoE DN mismatch i=%zu ref=%g new=%g diff=%g\n", i, r, n, fabsf(r - n));
            exit(1);
        }
    }
    assert(dn_dot / sqrt(dn_nr * dn_nn) > 0.9999);
}

static void test_sprint_u_moe_dedup_b8(MalmQwen4Engine *e) {
    typedef struct {
        uint16_t expert;
        uint8_t  tok_mask;
        uint8_t  cnt;
        uint8_t  pairs[8];
        uint32_t pad;
    } MoeDedupB8Entry;

    id<MTLComputePipelineState> p_dedup  = make_pso(e->device, e->lib, @"moe_dedup_b8");
    id<MTLComputePipelineState> p_gu_c12 = make_pso(e->device, e->lib, @"moe_gate_up_swiglu_iq4_xs_b8_c12");
    id<MTLComputePipelineState> p_gu_sgm = make_pso(e->device, e->lib, @"moe_gate_up_swiglu_iq4_xs_b8_sgmat");
    id<MTLComputePipelineState> p_dn_c12 = make_pso(e->device, e->lib, @"moe_down_q4_k_b8_c12");
    id<MTLComputePipelineState> p_dn_sgm = make_pso(e->device, e->lib, @"moe_down_q4_k_b8_sgmat");
    id<MTLComputePipelineState> p_gu_ref = make_pso(e->device, e->lib, @"moe_fused_gate_up_swiglu_iq4_xs_batch");
    id<MTLComputePipelineState> p_dn_ref = make_pso(e->device, e->lib, @"moe_down_sum_q4_k_batch");
    id<MTLComputePipelineState> p_red    = make_pso(e->device, e->lib, @"moe_reduce_top8_batch");
    assert(p_dedup && p_gu_c12 && p_gu_sgm && p_dn_c12 && p_dn_sgm && p_gu_ref && p_dn_ref && p_red);
    assert(p_dedup.maxTotalThreadsPerThreadgroup >= 1024u);
    assert(p_gu_sgm.maxTotalThreadsPerThreadgroup >= 1024u);
    assert(p_dn_sgm.maxTotalThreadsPerThreadgroup >= 832u);

    uint32_t seed = 0x2468ACE1u;
    const uint32_t E = 64u; // synthetic 64 experts (enough for 0% overlap at B=8 -> 64 unique)
    id<MTLBuffer> b_X     = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    id<MTLBuffer> b_Wg    = alloc_shared(e->device, (size_t)E * 512ULL * 8ULL * 136ULL);
    id<MTLBuffer> b_Wu    = alloc_shared(e->device, (size_t)E * 512ULL * 8ULL * 136ULL);
    id<MTLBuffer> b_Wd    = alloc_shared(e->device, (size_t)E * 2048ULL * 2ULL * 144ULL);
    id<MTLBuffer> b_ids   = alloc_shared(e->device, 64ULL * sizeof(uint32_t));
    id<MTLBuffer> b_tw    = alloc_shared(e->device, 64ULL * sizeof(float));
    id<MTLBuffer> b_pool  = alloc_shared(e->device, 3072ULL * 8ULL); // matches b_moe_work_pool (24 KiB)
    id<MTLBuffer> b_cnts  = alloc_shared(e->device, 8ULL * 16ULL);   // matches b_moe_indirect (128 B)
    id<MTLBuffer> b_hr    = alloc_shared(e->device, 64ULL * 512ULL * sizeof(float));
    id<MTLBuffer> b_hn    = alloc_shared(e->device, 64ULL * 512ULL * sizeof(float));
    id<MTLBuffer> b_hd    = alloc_shared(e->device, 64ULL * 2048ULL * sizeof(float));
    id<MTLBuffer> b_yr    = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));
    id<MTLBuffer> b_yn    = alloc_shared(e->device, 8ULL * 2048ULL * sizeof(float));

    for (size_t i = 0; i < 8ULL * 2048ULL; ++i) ((float *)b_X.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
    uint8_t *pg = b_Wg.contents, *pu = b_Wu.contents;
    for (size_t i = 0; i < (size_t)E * 512ULL * 8ULL; ++i) {
        uint8_t *bg = pg + i * 136ULL, *bu = pu + i * 136ULL;
        __fp16 dg = (__fp16)0.0001f, du = (__fp16)0.0001f;
        memcpy(bg, &dg, 2); memcpy(bu, &du, 2);
        uint16_t shg = (uint16_t)(st_rng(&seed) & 0xFFFFu), shu = (uint16_t)(st_rng(&seed) & 0xFFFFu);
        memcpy(bg + 2, &shg, 2); memcpy(bu + 2, &shu, 2);
        for (int j = 4; j < 8; ++j) { bg[j] = (uint8_t)(st_rng(&seed) & 0x33u); bu[j] = (uint8_t)(st_rng(&seed) & 0x33u); }
        for (int j = 8; j < 136; ++j) { bg[j] = (uint8_t)(st_rng(&seed) & 0xFFu); bu[j] = (uint8_t)(st_rng(&seed) & 0xFFu); }
    }
    uint8_t *pd = b_Wd.contents;
    for (size_t i = 0; i < (size_t)E * 2048ULL * 2ULL; ++i) {
        uint8_t *bd = pd + i * 144ULL;
        __fp16 d = (__fp16)0.0002f, dm = (__fp16)0.0015f;
        memcpy(bd, &d, 2); memcpy(bd + 2, &dm, 2);
        for (int j = 4; j < 16; ++j) bd[j] = (uint8_t)(st_rng(&seed) & 0x3Fu);
        for (int j = 16; j < 144; ++j) bd[j] = (uint8_t)(st_rng(&seed) & 0xFFu);
    }

    const uint32_t Bs[] = { 2u, 3u, 4u, 5u, 6u, 7u, 8u };
    double worst_gu_err = 0.0, worst_y_err = 0.0, min_gu_cos = 1.0, min_y_cos = 1.0;

    for (size_t bi = 0; bi < sizeof(Bs) / sizeof(Bs[0]); ++bi) {
        uint32_t B = Bs[bi];
        // Test 3 regimes: 0=0% overlap (all cnt=1), 1=mixed (~50% overlap), 2=max overlap (all cnt=B)
        for (int regime = 0; regime < 3; ++regime) {
            uint32_t *ids = (uint32_t *)b_ids.contents;
            float *tw = (float *)b_tw.contents;
            if (regime == 0) {
                for (uint32_t p = 0; p < B * 8u; ++p) ids[p] = p;
            } else if (regime == 2) {
                for (uint32_t t = 0; t < B; ++t) {
                    for (uint32_t s = 0; s < 8u; ++s) ids[t * 8u + s] = (s * 7u + 3u) % E;
                }
            } else {
                uint32_t target_U = (B * 8u) / 2u;
                if (target_U < 8u) target_U = 8u;
                uint8_t used[8][64]; memset(used, 0, sizeof(used));
                uint32_t filled[8] = {0};
                for (uint32_t s = 0; s < 8u; ++s) { ids[s] = s; used[0][s] = 1; filled[0]++; }
                uint32_t cur_tok = 1u;
                for (uint32_t p = 8u; p < target_U; ++p) {
                    while (filled[cur_tok] >= 8u) cur_tok = 1u + (cur_tok % (B - 1u));
                    ids[cur_tok * 8u + filled[cur_tok]] = p; used[cur_tok][p] = 1; filled[cur_tok]++;
                    cur_tok = 1u + (cur_tok % (B - 1u));
                }
                for (uint32_t t = 1u; t < B; ++t) {
                    while (filled[t] < 8u) {
                        uint32_t idx = (st_rng(&seed) % 100u < 65u) ? (st_rng(&seed) % 8u) : (st_rng(&seed) % target_U);
                        while (used[t][idx]) idx = (idx + 1u) % target_U;
                        ids[t * 8u + filled[t]] = idx; used[t][idx] = 1; filled[t]++;
                    }
                }
            }
            for (uint32_t t = 0; t < B; ++t) {
                float sum = 0.0f;
                for (uint32_t s = 0; s < 8u; ++s) { tw[t * 8u + s] = 0.05f + st_randf(&seed, 0.0f, 0.3f); sum += tw[t * 8u + s]; }
                for (uint32_t s = 0; s < 8u; ++s) tw[t * 8u + s] /= sum;
            }

            // CPU reference dedup
            MoeDedupB8Entry ref_12[64], ref_3p[24];
            uint32_t ref_u12 = 0u, ref_u3p = 0u;
            for (uint32_t ex = 0; ex < 256u; ++ex) {
                uint8_t mask = 0u, cnt = 0u, pairs[8] = {0};
                for (uint32_t t = 0; t < B; ++t) {
                    for (uint32_t s = 0; s < 8u; ++s) {
                        if (ids[t * 8u + s] == ex) {
                            mask |= (uint8_t)(1u << t);
                            pairs[cnt++] = (uint8_t)(t * 8u + s);
                        }
                    }
                }
                if (cnt == 0u) continue;
                for (uint32_t k = cnt; k < 8u; ++k) pairs[k] = pairs[cnt - 1u];
                MoeDedupB8Entry ent = { .expert = (uint16_t)ex, .tok_mask = mask, .cnt = cnt, .pad = 0u };
                memcpy(ent.pairs, pairs, 8);
                if (cnt <= 2u) ref_12[ref_u12++] = ent;
                else           ref_3p[ref_u3p++] = ent;
            }

            memset(b_pool.contents, 0xCC, 88ULL * sizeof(MoeDedupB8Entry));
            memset(b_cnts.contents, 0xCC, 16ULL);
            memset(b_hr.contents, 0, (size_t)B * 8ULL * 512ULL * sizeof(float));
            memset(b_hn.contents, 0, (size_t)B * 8ULL * 512ULL * sizeof(float));
            memset(b_hd.contents, 0, (size_t)B * 8ULL * 2048ULL * sizeof(float));
            memset(b_yr.contents, 0, (size_t)B * 2048ULL * sizeof(float));
            memset(b_yn.contents, 0, (size_t)B * 2048ULL * sizeof(float));

            const uint32_t max_u12 = B * 8u, max_u3p = max_u12 / 3u;
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // Reference baseline path
            [enc setComputePipelineState:p_gu_ref];
            [enc setBuffer:b_Wg offset:0 atIndex:0]; [enc setBuffer:b_Wu offset:0 atIndex:1];
            [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:b_ids offset:0 atIndex:3];
            [enc setBuffer:b_hr offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(128, 8, B) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            // New B=2..8 dedup path (direct dispatch, zero indirect buffers)
            [enc setComputePipelineState:p_dedup];
            [enc setBuffer:b_ids offset:0 atIndex:0]; [enc setBuffer:b_pool offset:0 atIndex:1];
            [enc setBuffer:b_cnts offset:0 atIndex:2]; [enc setBytes:&B length:sizeof(B) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_barrier(enc);

            [enc setComputePipelineState:p_gu_c12];
            [enc setBuffer:b_Wg offset:0 atIndex:0]; [enc setBuffer:b_Wu offset:0 atIndex:1];
            [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:b_pool offset:0 atIndex:3];
            [enc setBuffer:b_cnts offset:0 atIndex:4]; [enc setBuffer:b_hn offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(64u, max_u12, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (B >= 3u) {
                [enc setComputePipelineState:p_gu_sgm];
                [enc setBuffer:b_Wg offset:0 atIndex:0]; [enc setBuffer:b_Wu offset:0 atIndex:1];
                [enc setBuffer:b_X offset:0 atIndex:2]; [enc setBuffer:b_pool offset:64ULL * 16ULL atIndex:3];
                [enc setBuffer:b_cnts offset:4ULL atIndex:4]; [enc setBuffer:b_hn offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(64u, max_u3p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);

            [enc setComputePipelineState:p_dn_ref];
            [enc setBuffer:b_Wd offset:0 atIndex:0]; [enc setBuffer:b_hr offset:0 atIndex:1];
            [enc setBuffer:b_ids offset:0 atIndex:2]; [enc setBuffer:b_tw offset:0 atIndex:3];
            [enc setBuffer:b_yr offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(256, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:p_dn_c12];
            [enc setBuffer:b_Wd offset:0 atIndex:0]; [enc setBuffer:b_hn offset:0 atIndex:1];
            [enc setBuffer:b_pool offset:0 atIndex:2]; [enc setBuffer:b_cnts offset:0 atIndex:3];
            [enc setBuffer:b_hd offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64u, max_u12, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (B >= 3u) {
                [enc setComputePipelineState:p_dn_sgm];
                [enc setBuffer:b_Wd offset:0 atIndex:0]; [enc setBuffer:b_hn offset:0 atIndex:1];
                [enc setBuffer:b_pool offset:64ULL * 16ULL atIndex:2]; [enc setBuffer:b_cnts offset:4ULL atIndex:3];
                [enc setBuffer:b_hd offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32u, max_u3p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_barrier(enc);

            [enc setComputePipelineState:p_red];
            [enc setBuffer:b_hd offset:0 atIndex:0]; [enc setBuffer:b_tw offset:0 atIndex:1];
            [enc setBuffer:b_yn offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            finish(cb, enc);

            // 1. Bit-exact dedup check
            const uint32_t *got_cnts = (const uint32_t *)b_cnts.contents;
            const MoeDedupB8Entry *got_ent = (const MoeDedupB8Entry *)b_pool.contents;
            assert(got_cnts[0] == ref_u12);
            assert(got_cnts[1] == ref_u3p);
            for (uint32_t u = 0; u < ref_u12; ++u) {
                assert(memcmp(&got_ent[u], &ref_12[u], sizeof(MoeDedupB8Entry)) == 0);
            }
            for (uint32_t u = 0; u < ref_u3p; ++u) {
                assert(memcmp(&got_ent[64u + u], &ref_3p[u], sizeof(MoeDedupB8Entry)) == 0);
            }

            // 2. End-to-end Gate+Up+SwiGLU parity
            double dot = 0.0, nr = 0.0, nn = 0.0, max_e = 0.0;
            const float *hr = (const float *)b_hr.contents, *hn = (const float *)b_hn.contents;
            for (size_t i = 0; i < (size_t)B * 8ULL * 512ULL; ++i) {
                float r = hr[i], n = hn[i];
                double d = fabs((double)r - (double)n);
                if (d > max_e) max_e = d;
                dot += (double)r * n; nr += (double)r * r; nn += (double)n * n;
                if (!isfinite(n) || fabsf(r - n) > 2e-2f * fmaxf(1.0f, fabsf(r))) {
                    fprintf(stderr, "MoE B=%u regime=%d GU mismatch i=%zu ref=%g new=%g diff=%g\n", B, regime, i, r, n, fabsf(r - n));
                    exit(1);
                }
            }
            double gu_cos = dot / sqrt(nr * nn);
            assert(gu_cos > 0.99999);
            if (max_e > worst_gu_err) worst_gu_err = max_e;
            if (gu_cos < min_gu_cos) min_gu_cos = gu_cos;

            // 3. End-to-end Down+Reduce parity
            dot = 0.0; nr = 0.0; nn = 0.0; max_e = 0.0;
            const float *yr = (const float *)b_yr.contents, *yn = (const float *)b_yn.contents;
            for (size_t i = 0; i < (size_t)B * 2048ULL; ++i) {
                float r = yr[i], n = yn[i];
                double d = fabs((double)r - (double)n);
                if (d > max_e) max_e = d;
                dot += (double)r * n; nr += (double)r * r; nn += (double)n * n;
                if (!isfinite(n) || fabsf(r - n) > 2e-2f * fmaxf(1.0f, fabsf(r))) {
                    fprintf(stderr, "MoE B=%u regime=%d DN mismatch i=%zu ref=%g new=%g diff=%g\n", B, regime, i, r, n, fabsf(r - n));
                    exit(1);
                }
            }
            double y_cos = dot / sqrt(nr * nn);
            assert(y_cos > 0.99999);
            if (max_e > worst_y_err) worst_y_err = max_e;
            if (y_cos < min_y_cos) min_y_cos = y_cos;
        }
    }
    printf("MoE B=2..8 dedup parity PASS (21 configs): GU max_abs=%.3e min_cos=%.9f | Y max_abs=%.3e min_cos=%.9f\n",
           worst_gu_err, min_gu_cos, worst_y_err, min_y_cos);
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

    // 2. Hybrid Spec Scheduler (hybrid_spec.h) state-machine invariants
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

static void test_telemetry_and_prefix_cache_clear(id<MTLDevice> dev) {
    // 1. POSIX peer disconnect check (malm_eng_peer_closed)
    int sp[2] = {-1, -1};
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
    assert(malm_eng_peer_closed(sp[0]) == 0);
    close(sp[1]);
    assert(malm_eng_peer_closed(sp[0]) == 1);
    close(sp[0]);
    assert(malm_eng_peer_closed(-1) == 0);

    // 2. Disk cache stats + clear + engine telemetry snapshot + clear_prefix_cache
    char tmpl[] = "/tmp/malm_tel_test_XXXXXX";
    char *dir = mkdtemp(tmpl);
    assert(dir != NULL);

    MalmDiskCacheCompat compat;
    memset(&compat, 0, sizeof(compat));
    compat.model_fingerprint = 0xCAFEBABE12345678ULL;
    compat.kv_q8 = 1u;
    compat.gdn_bf16 = 1u;
    compat.has_indexer = 0u;
    compat.has_mtp = 1u;
    compat.ctx_cap = 2048u;
    compat.n_qsa_layers = 10u;
    compat.n_gdn_layers = 30u;

    MalmDiskCacheInitOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.dir_path = dir;
    opts.has_max_bytes = 1u;
    opts.max_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.read_threads = 2u;

    MalmDiskCache *dc = NULL;
    assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);
    assert(dc != NULL);
    malm_disk_cache_set_dflash2_fingerprint(dc, 0xDF200001ULL);

    // Build synthetic snapshot and save to disk cache
    uint32_t len = 128u;
    uint32_t cap = malm_dc_round_cap(len);
    MalmPrefixSnapshot snap;
    memset(&snap, 0, sizeof(snap));
    snap.len = len;
    snap.cap = cap;
    snap.mtp_ready = 1u;
    snap.is_sys_anchor = 1u;
    snap.tokens = (uint32_t *)calloc(cap, sizeof(uint32_t));
    for (uint32_t i = 0; i < len; ++i) snap.tokens[i] = 100u + i;
    snap.gdn_S = calloc(1, malm_dc_gdn_s_bytes(&compat));
    snap.gdn_cstate = calloc(1, malm_dc_gdn_cstate_bytes(&compat));
    snap.ple_hist = calloc(1, MALM_DC_PLE_HIST_BYTES);
    snap.mtp_h_pending = calloc(1, MALM_DC_MTP_HPEND_BYTES);
    size_t kv_b = (size_t)cap * 512ULL;
    size_t sc_b = (size_t)cap * 32ULL;
    for (uint32_t l = 0; l < 10u; ++l) {
        snap.K_cache[l] = calloc(1, kv_b);
        snap.V_cache[l] = calloc(1, kv_b);
        snap.K_scales[l] = calloc(1, sc_b);
        snap.V_scales[l] = calloc(1, sc_b);
    }
    snap.mtp_K_cache = calloc(1, kv_b);
    snap.mtp_V_cache = calloc(1, kv_b);
    snap.mtp_K_scales = calloc(1, sc_b);
    snap.mtp_V_scales = calloc(1, sc_b);
    snap.bytes_used = malm_prefix_snapshot_bytes_for_cap(&compat, cap, 1u, 0u);

    assert(malm_disk_cache_save(dc, &snap) == MALM_DISK_CACHE_OK);

    uint64_t db = 0, dmax = 0, dent = 0, dhits = 0;
    malm_disk_cache_stats(dc, &db, &dmax, &dent, &dhits);
    assert(dent == 1u && db > 0u && dmax == opts.max_bytes && dhits == 0u);

    // Load once to verify hit counter increments
    MalmPrefixSnapshot loaded;
    assert(malm_disk_cache_find_and_load(dc, snap.tokens, len, &loaded) == MALM_DISK_CACHE_OK);
    assert(loaded.len == len);
    malm_disk_cache_stats(dc, &db, &dmax, &dent, &dhits);
    assert(dhits == 1u);

    // Wire into a lightweight MalmQwen4Engine to test telemetry_snapshot, prefill_progress & clear_prefix_cache
    MalmQwen4Engine *te = [MalmQwen4Engine new];
    te->device = dev;
    te->max_ctx = 2048u;
    te->prefix_max_bytes = MALM_PREFIX_MAX_BYTES;
    te->cancel_fd = -1;
    pthread_mutex_init(&te->progress_mu, NULL);
    te->progress_mu_init = 1u;
    te->disk_cache = dc;
    te->prefix_slots[0] = loaded;
    te->prefix_cache_bytes = loaded.bytes_used;
    te->prefix_tokens_saved = 512u;
    te->sam_hits = 7u;
    te->tool_jump_accepted = 19u;
    te->df2_rounds = 11u;
    te->mtp_rounds = 3u;
    te->mtp_drafted = 80u;
    te->mtp_accepted = 60u;
    sync_prefix_ram_stats(te);
    sync_decode_telemetry_stats(te);
    set_prefill_progress(te, 2u, 1u, 1024u, 768u, 12.5);

    uint64_t te_h = (uint64_t)(uintptr_t)(__bridge void *)te;
    MalmTelemetrySnapshot ts;
    malm_qwen4_telemetry_snapshot(te_h, &ts);
    assert(ts.prefix_ram_slots == 1u);
    assert(ts.prefix_ram_max_slots == MALM_PREFIX_SLOTS);
    assert(ts.prefix_ram_bytes == loaded.bytes_used);
    assert(ts.prefix_disk_entries == 1u);
    assert(ts.prefix_disk_hits == 1u);
    assert(ts.prefix_tokens_saved == 512u);
    assert(ts.sam_hits == 7u);
    assert(ts.tool_jump_accepted == 19u);
    assert(ts.df2_rounds == 11u);
    assert(ts.mtp_rounds == 3u);

    MalmPrefillProgress pp;
    malm_qwen4_prefill_progress(te_h, &pp);
    assert(pp.stage == 2u && pp.cache_source == 1u && pp.prompt_tokens == 1024u && pp.cached_tokens == 768u);
    assert(fabs(pp.vision_ms - 12.5) < 1e-6);

    // Clear RAM + NVMe disk cache
    MalmCacheClearResult cr;
    malm_qwen4_clear_prefix_cache(te_h, 1u, &cr);
    assert(cr.cleared == 1u && cr.ram_cleared == 1u && cr.disk_cleared == 1u);
    assert(cr.ram_slots_freed == 1u && cr.ram_bytes_freed == loaded.bytes_used);
    assert(cr.disk_entries_freed == 1u && cr.disk_bytes_freed > 0u);

    malm_qwen4_telemetry_snapshot(te_h, &ts);
    assert(ts.prefix_ram_slots == 0u && ts.prefix_ram_bytes == 0u);
    assert(ts.prefix_disk_entries == 0u && ts.prefix_disk_bytes == 0u);

    malm_prefix_snapshot_free(&snap);
    te = nil; // triggers dealloc -> frees disk_cache & destroys progress_mu
    (void)rmdir(dir);
}

static int ptr_ranges_disjoint(id<MTLBuffer> a, id<MTLBuffer> b) {
    assert(a != nil && b != nil);
    uintptr_t a0 = (uintptr_t)a.contents, a1 = a0 + (uintptr_t)a.length;
    uintptr_t b0 = (uintptr_t)b.contents, b1 = b0 + (uintptr_t)b.length;
    return (a1 <= b0) || (b1 <= a0);
}

static void assert_all_pairwise_disjoint(id<MTLBuffer> __strong const *bufs, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            assert(ptr_ranges_disjoint(bufs[i], bufs[j]));
        }
    }
}

static void test_scratch_heap_aliasing(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    MalmQwen4Engine *se = [MalmQwen4Engine new];
    se->device = dev;
    se->queue = queue;
    se->max_ctx = 65536u;
    se->kv_alloc_cap = malm_initial_kv_cap(se->max_ctx);
    assert(se->kv_alloc_cap == 4096u);

    uint64_t alloc_before = (uint64_t)dev.currentAllocatedSize;
    assert(malm_init_scratch_heap(se) == 1);
    assert(se->scratch_heap != nil);
    assert(se->scratch_heap.size == MALM_SCRATCH_HEAP_BYTES);
    uint64_t alloc_after = (uint64_t)dev.currentAllocatedSize;
    // Heap + all 37 aliased sub-buffers must add ~113 MiB total (NOT 470+ MiB!)
    assert(alloc_after >= alloc_before);
    assert((alloc_after - alloc_before) <= (MALM_SCRATCH_HEAP_BYTES + 8ULL * 1024ULL * 1024ULL));

    se->b_ple_Ghat_spec = alloc_shared(dev, (size_t)MALM_MAX_SPEC_M * 8192ULL * sizeof(float));
    assert(ptr_ranges_disjoint(se->b_ple_Ghat_spec, se->b_ple_Ghat));
    assert(ptr_ranges_disjoint(se->b_ple_Ghat_spec, se->b_moe_h_down));

    // Phase 1 (PLE): K, V, G, Ghat simultaneously live
    id<MTLBuffer> p1[] = { se->b_ple_K, se->b_ple_V, se->b_ple_G, se->b_ple_Ghat };
    assert_all_pairwise_disjoint(p1, sizeof(p1) / sizeof(p1[0]));

    // Phase 2 (HC Mix): xhat, hc_g, hc_u, hc_lo simultaneously live
    id<MTLBuffer> p2[] = { se->b_xhat, se->b_hc_g, se->b_hc_u, se->b_hc_lo };
    assert_all_pairwise_disjoint(p2, sizeof(p2) / sizeof(p2[0]));

    // Phase 3 (GDN): qkvz, qkv_conv, gdn_o, gdn_wy_scratch, beta_alpha simultaneously live;
    // then gdn_gate_norm reads qkvz + gdn_o -> writes gdn_y; then ssm_out reads gdn_y -> writes sub_out!
    id<MTLBuffer> p3a[] = { se->b_qkvz, se->b_qkv_conv, se->b_gdn_o, se->b_gdn_wy_scratch, se->b_beta_alpha };
    assert_all_pairwise_disjoint(p3a, sizeof(p3a) / sizeof(p3a[0]));
    id<MTLBuffer> p3b[] = { se->b_qkvz, se->b_gdn_o, se->b_gdn_y };
    assert_all_pairwise_disjoint(p3b, sizeof(p3b) / sizeof(p3b[0]));
    id<MTLBuffer> p3c[] = { se->b_gdn_y, se->b_sub_out, se->b_xhat };
    assert_all_pairwise_disjoint(p3c, sizeof(p3c) / sizeof(p3c[0]));

    // Phase 4 (QSA): Step 1 projections + Step 2 qknorm + Step 3a idx_score + Step 3b topk + Step 3c attn
    id<MTLBuffer> p4a[] = { se->b_Q_full, se->b_K_raw, se->b_V_raw, se->b_idx_q_raw, se->b_idx_k_raw_tmp,
                            se->b_Q_rot, se->b_G_attn, se->b_idx_q_rot };
    assert_all_pairwise_disjoint(p4a, sizeof(p4a) / sizeof(p4a[0]));
    id<MTLBuffer> p4b[] = { se->b_idx_scores, se->b_Q_rot, se->b_G_attn, se->b_idx_q_rot };
    assert_all_pairwise_disjoint(p4b, sizeof(p4b) / sizeof(p4b[0]));
    id<MTLBuffer> p4c[] = { se->b_idx_scores, se->b_Q_rot, se->b_G_attn, se->b_idx_sel_pos, se->b_idx_sel_len };
    assert_all_pairwise_disjoint(p4c, sizeof(p4c) / sizeof(p4c[0]));
    id<MTLBuffer> p4d[] = { se->b_attn_o, se->b_attn_part_o, se->b_attn_part_ml,
                            se->b_Q_rot, se->b_G_attn, se->b_idx_sel_pos, se->b_idx_sel_len, se->b_sub_out };
    assert_all_pairwise_disjoint(p4d, sizeof(p4d) / sizeof(p4d[0]));

    // Phase 5 (MoE + Shared Expert): ALL live buffers + sub_out, AND ffn_shexp_comb_norm (shexp_y + sub_out -> xhat!)
    id<MTLBuffer> p5a[] = { se->b_moe_h_down, se->b_moe_h, se->b_shexp_y, se->b_shexp_g, se->b_shexp_u,
                            se->b_shexp_h, se->b_router_logits, se->b_moe_exp_pairs, se->b_top_ids, se->b_top_w, se->b_sub_out };
    assert_all_pairwise_disjoint(p5a, sizeof(p5a) / sizeof(p5a[0]));
    id<MTLBuffer> p5b[] = { se->b_xhat, se->b_shexp_y, se->b_sub_out };
    assert_all_pairwise_disjoint(p5b, sizeof(p5b) / sizeof(p5b[0]));

    // Phase 8 (Spec-verify B<=8 only): b_spec_qkvz sits in [20.5 MiB .. 31.75 MiB), strictly disjoint from
    // all B<=8 active sub-ranges (offset-0 bufs <= 1 MiB, b_attn_part_o [16..20), b_attn_part_ml [20..20.06),
    // and every >= 32 MiB buffer)!
    {
        uintptr_t sq0 = (uintptr_t)se->b_spec_qkvz.contents;
        uintptr_t sq1 = sq0 + (uintptr_t)se->b_spec_qkvz.length;
        uintptr_t pm1 = (uintptr_t)se->b_attn_part_ml.contents + (uintptr_t)se->b_attn_part_ml.length;
        uintptr_t h32 = (uintptr_t)se->b_K_raw.contents;
        uintptr_t hd_b8_end = (uintptr_t)se->b_moe_h_down.contents + (8ULL * 8ULL * 2048ULL * sizeof(float));
        assert(hd_b8_end <= sq0 && sq0 >= pm1 && sq1 <= h32);
    }

    // Real GPU compute parity through aliased heap buffers (SwiGLU on b_shexp_g/u -> b_shexp_h!)
    id<MTLComputePipelineState> p_swiglu = make_pso(dev, lib, @"swiglu_vec");
    assert(p_swiglu != nil);
    float *g_ptr = (float *)se->b_shexp_g.contents;
    float *u_ptr = (float *)se->b_shexp_u.contents;
    float *h_ptr = (float *)se->b_shexp_h.contents;
    const uint32_t n = 4096u;
    for (uint32_t i = 0; i < n; ++i) {
        g_ptr[i] = ((float)(i % 19) - 9.0f) * 0.25f;
        u_ptr[i] = ((float)(i % 13) - 6.0f) * 0.25f;
        h_ptr[i] = -999.0f;
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [enc setComputePipelineState:p_swiglu];
    [enc setBuffer:se->b_shexp_g offset:0 atIndex:0];
    [enc setBuffer:se->b_shexp_u offset:0 atIndex:1];
    [enc setBuffer:se->b_shexp_h offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish(cb, enc);
    for (uint32_t i = 0; i < n; ++i) {
        float g = g_ptr[i], u = u_ptr[i];
        float exp_v = (g / (1.0f + expf(-g))) * u;
        assert(fabsf(h_ptr[i] - exp_v) < 1e-4f);
    }
}

typedef struct {
    uint32_t shed_calls;
    uint32_t unshed_calls;
    uint32_t is_shed;
    void    *last_buf;
} MockBufShed;

static void mock_buf_shed_cb(void *ctx, void *buf_ptr, uint32_t shed) {
    MockBufShed *m = (MockBufShed *)ctx;
    m->last_buf = buf_ptr;
    if (shed) { m->shed_calls++; m->is_shed = 1u; }
    else      { m->unshed_calls++; m->is_shed = 0u; }
}

static void test_lazy_kv_growth(id<MTLDevice> dev, id<MTLCommandQueue> queue) {
    MalmQwen4Engine *ke = [MalmQwen4Engine new];
    ke->device = dev;
    ke->queue = queue;
    ke->max_ctx = 65536u;
    ke->has_indexer = 1u;
    ke->has_mtp = 1u;
    ke->has_dflash2 = 1u;
    ke->is_resident = 1u;
    ke->kv_alloc_cap = malm_initial_kv_cap(ke->max_ctx);
    assert(ke->kv_alloc_cap == 4096u);

    MockBufShed mock_shed = { 0u, 0u, 0u, NULL };
    ke->metal_ctx_raw = &mock_shed;
    ke->set_slab_buf_shed_fn = mock_buf_shed_cb;
    ke->dflash_slab = alloc_shared(dev, 4096ULL);
    ke->b_df_tap    = alloc_shared(dev, (size_t)MALM_DF2_TAP_MIN_ROWS * 10240ULL * sizeof(float));
    ke->df_tap_cap  = MALM_DF2_TAP_MIN_ROWS;
    ke->b_df_K_ring = alloc_shared(dev, dflash2_ring_bytes());
    ke->b_df_V_ring = alloc_shared(dev, dflash2_ring_bytes());
    ke->b_df_logits = alloc_shared(dev, 7ULL * (size_t)MALM_DF2_NARROW_VOCAB * sizeof(float));

    // Mock CertLM sketch to verify shedding > 24K and deferred restore <= 24K
    ke->cert_lm_capable = 1u;
    ke->use_certified_lm = 1u;
    ke->use_draft_shortlist = 1u;
    ke->b_draft_lm_qs = alloc_shared(dev, 4096ULL);
    ke->b_draft_lm_sc = alloc_shared(dev, 4096ULL);
    ke->b_lm_sketch_err = alloc_shared(dev, 4096ULL);

    uint32_t cap0 = ke->kv_alloc_cap;
    size_t kv_1l = (size_t)cap0 * 512ULL;
    size_t sc_1l = (size_t)cap0 * 32ULL;
    size_t pl_1l = (size_t)(cap0 >> 2) * 256ULL;
    ke->b_K_cache          = alloc_shared(dev, 10ULL * kv_1l);
    ke->b_V_cache          = alloc_shared(dev, 10ULL * kv_1l);
    ke->b_K_scales         = alloc_shared(dev, 10ULL * sc_1l);
    ke->b_V_scales         = alloc_shared(dev, 10ULL * sc_1l);
    ke->b_mtp_K_cache      = alloc_shared(dev, kv_1l);
    ke->b_mtp_V_cache      = alloc_shared(dev, kv_1l);
    ke->b_mtp_K_scales     = alloc_shared(dev, sc_1l);
    ke->b_mtp_V_scales     = alloc_shared(dev, sc_1l);
    ke->b_idx_k_pool_cache = alloc_shared(dev, 11ULL * pl_1l);

    BOOL isParavirt = [dev.name localizedCaseInsensitiveContainsString:@"Paravirtual"];
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 32;
        NSError *err = nil;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rd error:&err];
        if (!isParavirt) assert(rset != nil);
        if (rset) {
            id<MTLBuffer> init_b[] = {
                ke->b_K_cache, ke->b_V_cache, ke->b_K_scales, ke->b_V_scales,
                ke->b_mtp_K_cache, ke->b_mtp_V_cache, ke->b_mtp_K_scales, ke->b_mtp_V_scales,
                ke->b_idx_k_pool_cache,
                ke->b_df_tap, ke->b_df_K_ring, ke->b_df_V_ring, ke->b_df_logits,
                ke->b_draft_lm_qs, ke->b_draft_lm_sc, ke->b_lm_sketch_err
            };
            for (size_t i = 0; i < sizeof(init_b) / sizeof(init_b[0]); ++i) [rset addAllocation:init_b[i]];
            [rset commit];
            [rset requestResidency];
            [queue addResidencySet:rset];
            ke->engine_rset = rset;
        }
    }

    // Verify lazy b_df_tap 256 -> 1024 -> 256 resize
    assert(dflash2_ensure_tap_cap(ke, 200u) == 1 && ke->df_tap_cap == 256u);
    assert(dflash2_ensure_tap_cap(ke, 512u) == 1 && ke->df_tap_cap == 1024u);
    assert(dflash2_set_tap_rows(ke, MALM_DF2_TAP_MIN_ROWS) == 1 && ke->df_tap_cap == 256u);

    // Seed sentinel values across [0..4095] in all 10 trunk layers, MTP layer, and 11 indexer pool layers
    const uint32_t sample_pos[] = { 0u, 1u, 17u, 2051u, 4094u, 4095u };
    for (uint32_t l = 0; l < 10u; ++l) {
        uint8_t *kl = (uint8_t *)ke->b_K_cache.contents + (size_t)l * kv_1l;
        uint8_t *vl = (uint8_t *)ke->b_V_cache.contents + (size_t)l * kv_1l;
        uint16_t *ksl = (uint16_t *)((uint8_t *)ke->b_K_scales.contents + (size_t)l * sc_1l);
        uint16_t *vsl = (uint16_t *)((uint8_t *)ke->b_V_scales.contents + (size_t)l * sc_1l);
        for (size_t si = 0; si < sizeof(sample_pos) / sizeof(sample_pos[0]); ++si) {
            uint32_t p = sample_pos[si];
            kl[(size_t)p * 512ULL + 0]   = (uint8_t)((l * 31u + p) & 0xFFu);
            kl[(size_t)p * 512ULL + 511] = (uint8_t)((l * 17u + p + 3u) & 0xFFu);
            vl[(size_t)p * 512ULL + 0]   = (uint8_t)((l * 13u + p + 9u) & 0xFFu);
            ksl[(size_t)p * 16ULL + 7]   = (uint16_t)((l << 8) | (p & 0xFFu));
            vsl[(size_t)p * 16ULL + 15]  = (uint16_t)(((l + 1u) << 8) | ((p + 5u) & 0xFFu));
        }
    }
    for (size_t si = 0; si < sizeof(sample_pos) / sizeof(sample_pos[0]); ++si) {
        uint32_t p = sample_pos[si];
        ((uint8_t *)ke->b_mtp_K_cache.contents)[(size_t)p * 512ULL + 42] = (uint8_t)((p * 7u + 11u) & 0xFFu);
        ((uint8_t *)ke->b_mtp_V_cache.contents)[(size_t)p * 512ULL + 99] = (uint8_t)((p * 5u + 23u) & 0xFFu);
        ((uint16_t *)ke->b_mtp_K_scales.contents)[(size_t)p * 16ULL + 3] = (uint16_t)(0x3C00u ^ (p & 0xFFu));
        ((uint16_t *)ke->b_mtp_V_scales.contents)[(size_t)p * 16ULL + 4] = (uint16_t)(0x3800u ^ (p & 0xFFu));
    }
    for (uint32_t l = 0; l < 11u; ++l) {
        uint16_t *pl = (uint16_t *)((uint8_t *)ke->b_idx_k_pool_cache.contents + (size_t)l * pl_1l);
        pl[0] = (uint16_t)(0x1000u + l);
        pl[(size_t)(1023u) * 128ULL + 127] = (uint16_t)(0x2000u + l);
    }

    // 1. Grow 4K -> 8K (DF2 stays active, CertLM stays active)
    assert(malm_qwen4_ensure_kv_cap(ke, 6000u, 4096u) == 1);
    assert(ke->kv_alloc_cap == 8192u);
    assert(ke->df2_shed == 0u && mock_shed.is_shed == 0u && ke->cert_lm_shed == 0u);

    // 2. Grow 8K -> 24K (20,000 tokens): DF2 sheds (-224 MiB), CertLM stays active!
    assert(malm_qwen4_ensure_kv_cap(ke, 20000u, 4096u) == 1);
    assert(ke->kv_alloc_cap == 24576u);
    assert(ke->df2_shed == 1u && mock_shed.is_shed == 1u && mock_shed.shed_calls == 1u);
    assert(ke->b_df_tap == nil && ke->b_df_K_ring == nil && ke->b_df_V_ring == nil && ke->b_df_logits == nil);
    assert(ke->cert_lm_shed == 0u && ke->use_certified_lm == 1u);

    size_t kv_1l_24 = 24576ULL * 512ULL;
    size_t sc_1l_24 = 24576ULL * 32ULL;
    size_t pl_1l_24 = (24576ULL >> 2) * 256ULL;
    assert(ke->b_K_cache.length == 10ULL * kv_1l_24);
    assert(ke->b_idx_k_pool_cache.length == 11ULL * pl_1l_24);

    for (uint32_t l = 0; l < 10u; ++l) {
        const uint8_t *kl = (const uint8_t *)ke->b_K_cache.contents + (size_t)l * kv_1l_24;
        const uint8_t *vl = (const uint8_t *)ke->b_V_cache.contents + (size_t)l * kv_1l_24;
        const uint16_t *ksl = (const uint16_t *)((const uint8_t *)ke->b_K_scales.contents + (size_t)l * sc_1l_24);
        const uint16_t *vsl = (const uint16_t *)((const uint8_t *)ke->b_V_scales.contents + (size_t)l * sc_1l_24);
        for (size_t si = 0; si < sizeof(sample_pos) / sizeof(sample_pos[0]); ++si) {
            uint32_t p = sample_pos[si];
            assert(kl[(size_t)p * 512ULL + 0]   == (uint8_t)((l * 31u + p) & 0xFFu));
            assert(kl[(size_t)p * 512ULL + 511] == (uint8_t)((l * 17u + p + 3u) & 0xFFu));
            assert(vl[(size_t)p * 512ULL + 0]   == (uint8_t)((l * 13u + p + 9u) & 0xFFu));
            assert(ksl[(size_t)p * 16ULL + 7]   == (uint16_t)((l << 8) | (p & 0xFFu)));
            assert(vsl[(size_t)p * 16ULL + 15]  == (uint16_t)(((l + 1u) << 8) | ((p + 5u) & 0xFFu)));
        }
    }
    for (size_t si = 0; si < sizeof(sample_pos) / sizeof(sample_pos[0]); ++si) {
        uint32_t p = sample_pos[si];
        assert(((const uint8_t *)ke->b_mtp_K_cache.contents)[(size_t)p * 512ULL + 42] == (uint8_t)((p * 7u + 11u) & 0xFFu));
        assert(((const uint8_t *)ke->b_mtp_V_cache.contents)[(size_t)p * 512ULL + 99] == (uint8_t)((p * 5u + 23u) & 0xFFu));
        assert(((const uint16_t *)ke->b_mtp_K_scales.contents)[(size_t)p * 16ULL + 3] == (uint16_t)(0x3C00u ^ (p & 0xFFu)));
        assert(((const uint16_t *)ke->b_mtp_V_scales.contents)[(size_t)p * 16ULL + 4] == (uint16_t)(0x3800u ^ (p & 0xFFu)));
    }
    for (uint32_t l = 0; l < 11u; ++l) {
        const uint16_t *pl = (const uint16_t *)((const uint8_t *)ke->b_idx_k_pool_cache.contents + (size_t)l * pl_1l_24);
        assert(pl[0] == (uint16_t)(0x1000u + l));
        assert(pl[(size_t)(1023u) * 128ULL + 127] == (uint16_t)(0x2000u + l));
    }

    // 3. Grow 24K -> 40K (35,378 tokens) & 40K -> 64K (58,000 tokens): CertLM sheds on <=24 GiB Macs!
    ((uint8_t *)ke->b_K_cache.contents)[(size_t)9u * kv_1l_24 + 24575ULL * 512ULL + 12] = 0xABu;
    ((uint16_t *)((uint8_t *)ke->b_idx_k_pool_cache.contents + (size_t)10u * pl_1l_24))[6143ULL * 128ULL + 63] = 0xBEEFu;

    assert(malm_qwen4_ensure_kv_cap(ke, 35378u, 24576u) == 1);
    assert(ke->kv_alloc_cap == 40960u);
    if (malm_qwen4_is_tight_gpu_budget(ke)) {
        assert(ke->cert_lm_shed == 1u && ke->use_certified_lm == 0u && ke->b_draft_lm_qs == nil);
    }

    assert(malm_qwen4_ensure_kv_cap(ke, 58000u, 24576u) == 1);
    assert(ke->kv_alloc_cap == 65536u);
    size_t kv_1l_64 = 65536ULL * 512ULL;
    size_t pl_1l_64 = (65536ULL >> 2) * 256ULL;
    assert(((const uint8_t *)ke->b_K_cache.contents)[(size_t)9u * kv_1l_64 + 24575ULL * 512ULL + 12] == 0xABu);
    assert(((const uint8_t *)ke->b_K_cache.contents)[(size_t)0u * kv_1l_64 + 4095ULL * 512ULL + 0] == (uint8_t)(4095u & 0xFFu));
    assert(((const uint16_t *)((const uint8_t *)ke->b_idx_k_pool_cache.contents + (size_t)10u * pl_1l_64))[6143ULL * 128ULL + 63] == 0xBEEFu);
    assert(((const uint16_t *)((const uint8_t *)ke->b_idx_k_pool_cache.contents + (size_t)0u * pl_1l_64))[1023ULL * 128ULL + 127] == 0x2000u);

    // Out-of-bounds beyond max_ctx must fail cleanly without corrupting kv_alloc_cap
    assert(malm_qwen4_ensure_kv_cap(ke, 65537u, 65536u) == 0);
    assert(ke->kv_alloc_cap == 65536u);

    // 4. Shrink back 64K -> 4K (deferred CertLM rebuild): DF2 buffers & slab residency restore cleanly!
    assert(malm_qwen4_fit_kv_cap_reset(ke, 128u, 1u) == 1);
    assert(ke->kv_alloc_cap == 4096u);
    assert(ke->b_K_cache.length == 10ULL * 4096ULL * 512ULL);
    assert(ke->df2_shed == 0u && mock_shed.is_shed == 0u && mock_shed.unshed_calls == 1u);
    assert(ke->b_df_tap != nil && ke->df_tap_cap == MALM_DF2_TAP_MIN_ROWS);
    assert(ke->b_df_K_ring != nil && ke->b_df_V_ring != nil && ke->b_df_logits != nil);
    if (malm_qwen4_is_tight_gpu_budget(ke)) {
        assert(ke->cert_lm_shed == 0u && ke->cert_lm_needs_rebuild == 1u);
    }

    // 5. Verify restore_prefix_slot auto-grows 4K -> 24K on a 20K snapshot, and shrinks 24K -> 4K on a 1K snapshot!
    MalmQwen4Engine *re = [MalmQwen4Engine new];
    re->device = dev;
    re->queue = queue;
    re->max_ctx = 65536u;
    re->has_indexer = 1u;
    re->has_mtp = 1u;
    re->is_resident = 1u;
    re->kv_alloc_cap = malm_initial_kv_cap(re->max_ctx);
    assert(re->kv_alloc_cap == 4096u);
    re->b_gdn_S = alloc_shared(dev, 64);
    re->b_gdn_cstate = alloc_shared(dev, 64);
    re->b_ple_hist = alloc_shared(dev, 64);
    re->b_mtp_h_pending = alloc_shared(dev, 64);
    re->b_idx_k_raw_cache = alloc_shared(dev, 11ULL * MALM_IDX_RAW_RING * 128ULL * sizeof(float));
    re->b_K_cache = alloc_shared(dev, 10ULL * kv_1l);
    re->b_V_cache = alloc_shared(dev, 10ULL * kv_1l);
    re->b_K_scales = alloc_shared(dev, 10ULL * sc_1l);
    re->b_V_scales = alloc_shared(dev, 10ULL * sc_1l);
    re->b_mtp_K_cache = alloc_shared(dev, kv_1l);
    re->b_mtp_V_cache = alloc_shared(dev, kv_1l);
    re->b_mtp_K_scales = alloc_shared(dev, sc_1l);
    re->b_mtp_V_scales = alloc_shared(dev, sc_1l);
    re->b_idx_k_pool_cache = alloc_shared(dev, 11ULL * pl_1l);
    re->live_tokens = (uint32_t *)calloc(re->max_ctx, sizeof(uint32_t));
    malm_sam_init(&re->sam, re->max_ctx);
    malm_recycle_init(&re->recycle);

    uint32_t slen = 20000u;
    MalmPrefixSlot *slot = &re->prefix_slots[0];
    slot->len = slen;
    slot->cap = slen;
    slot->mtp_ready = 1u;
    slot->tokens = (uint32_t *)calloc(slen, sizeof(uint32_t));
    slot->tokens[19999] = 4242u;
    slot->gdn_S = calloc(1, 64);
    slot->gdn_cstate = calloc(1, 64);
    slot->ple_hist = calloc(1, 64);
    slot->mtp_h_pending = calloc(1, 64);
    for (uint32_t l = 0; l < 10u; ++l) {
        slot->K_cache[l] = calloc(slen, 512ULL);
        slot->V_cache[l] = calloc(slen, 512ULL);
        slot->K_scales[l] = calloc(slen, 32ULL);
        slot->V_scales[l] = calloc(slen, 32ULL);
        ((uint8_t *)slot->K_cache[l])[19999ULL * 512ULL + 7] = (uint8_t)(0x70u + l);
    }
    slot->mtp_K_cache = calloc(slen, 512ULL);
    slot->mtp_V_cache = calloc(slen, 512ULL);
    slot->mtp_K_scales = calloc(slen, 32ULL);
    slot->mtp_V_scales = calloc(slen, 32ULL);
    ((uint8_t *)slot->mtp_K_cache)[19999ULL * 512ULL + 3] = 0x5Au;
    for (uint32_t l = 0; l < 11u; ++l) {
        slot->idx_k_pool[l] = calloc(slen >> 2, 256ULL);
        ((uint16_t *)slot->idx_k_pool[l])[4999ULL * 128ULL + 11] = (uint16_t)(0x4000u + l);
    }
    assert(restore_prefix_slot(re, 0u) == 1);
    assert(re->kv_alloc_cap == 24576u);
    assert(re->live_len == slen);
    assert(re->live_tokens[19999] == 4242u);
    assert(((const uint8_t *)re->b_K_cache.contents)[(size_t)9u * kv_1l_24 + 19999ULL * 512ULL + 7] == 0x79u);
    assert(((const uint8_t *)re->b_mtp_K_cache.contents)[19999ULL * 512ULL + 3] == 0x5Au);
    assert(((const uint16_t *)((const uint8_t *)re->b_idx_k_pool_cache.contents + (size_t)10u * pl_1l_24))[4999ULL * 128ULL + 11] == 0x400Au);

    // Small 1K slot restore shrinks 24K -> 4K immediately!
    uint32_t s1_len = 1024u;
    MalmPrefixSlot *slot1 = &re->prefix_slots[1];
    slot1->len = s1_len;
    slot1->cap = s1_len;
    slot1->mtp_ready = 1u;
    slot1->tokens = (uint32_t *)calloc(s1_len, sizeof(uint32_t));
    slot1->tokens[1023] = 777u;
    slot1->gdn_S = calloc(1, 64);
    slot1->gdn_cstate = calloc(1, 64);
    slot1->ple_hist = calloc(1, 64);
    slot1->mtp_h_pending = calloc(1, 64);
    for (uint32_t l = 0; l < 10u; ++l) {
        slot1->K_cache[l] = calloc(s1_len, 512ULL);
        slot1->V_cache[l] = calloc(s1_len, 512ULL);
        slot1->K_scales[l] = calloc(s1_len, 32ULL);
        slot1->V_scales[l] = calloc(s1_len, 32ULL);
        ((uint8_t *)slot1->K_cache[l])[1023ULL * 512ULL + 5] = (uint8_t)(0x20u + l);
    }
    slot1->mtp_K_cache = calloc(s1_len, 512ULL);
    slot1->mtp_V_cache = calloc(s1_len, 512ULL);
    slot1->mtp_K_scales = calloc(s1_len, 32ULL);
    slot1->mtp_V_scales = calloc(s1_len, 32ULL);
    for (uint32_t l = 0; l < 11u; ++l) {
        slot1->idx_k_pool[l] = calloc(s1_len >> 2, 256ULL);
    }
    assert(restore_prefix_slot_for_target(re, 1u, 1500u) == 1);
    assert(re->kv_alloc_cap == 4096u);
    assert(re->live_len == s1_len && re->live_tokens[1023] == 777u);
    assert(((const uint8_t *)re->b_K_cache.contents)[(size_t)9u * kv_1l + 1023ULL * 512ULL + 5] == 0x29u);
}

typedef struct {
    uint32_t calls_unpin;
    uint32_t calls_repin;
    uint32_t state;
} MockSlabResidency;

static void *mock_slab_residency_cb(void *ctx, uint32_t resident) {
    MockSlabResidency *m = (MockSlabResidency *)ctx;
    if (resident) { m->calls_repin++; m->state = 1u; }
    else          { m->calls_unpin++; m->state = 0u; }
    return NULL;
}

static void test_residency_toggle(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    MalmQwen4Engine *re = [MalmQwen4Engine new];
    re->device = dev;
    re->queue = queue;
    re->is_resident = 1u;
    MockSlabResidency mock = { 0u, 0u, 1u };
    re->metal_ctx_raw = &mock;
    re->set_slab_residency_fn = mock_slab_residency_cb;

    BOOL isParavirt = [dev.name localizedCaseInsensitiveContainsString:@"Paravirtual"];
    id<MTLBuffer> ba = alloc_shared(dev, 4096 * sizeof(float));
    id<MTLBuffer> bb = alloc_shared(dev, 4096 * sizeof(float));
    id<MTLBuffer> bc = alloc_shared(dev, 4096 * sizeof(float));
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 4;
        NSError *err = nil;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rd error:&err];
        if (!isParavirt) assert(rset != nil);
        if (rset) {
            [rset addAllocation:ba];
            [rset addAllocation:bb];
            [rset addAllocation:bc];
            [rset commit];
            [rset requestResidency];
            [queue addResidencySet:rset];
            re->engine_rset = rset;
        }
    }

    uint64_t h = (uint64_t)(uintptr_t)(__bridge void *)re;
    assert(malm_qwen4_is_resident(h) == 1u);
    assert(malm_qwen4_metal_allocated_bytes(h) > 0ULL);

    // Unpin (1 -> 0) and verify idempotency on duplicate call (also releases queue cleanly!)
    malm_qwen4_set_resident(h, 0u);
    assert(malm_qwen4_is_resident(h) == 0u);
    assert(re->queue == nil);
    assert(mock.state == 0u && mock.calls_unpin == 1u && mock.calls_repin == 0u);
    malm_qwen4_set_resident(h, 0u);
    assert(mock.calls_unpin == 1u);

    // Re-pin (0 -> 1) and verify idempotency on duplicate call (recreates fresh queue!)
    malm_qwen4_set_resident(h, 1u);
    assert(malm_qwen4_is_resident(h) == 1u);
    assert(re->queue != nil);
    assert(mock.state == 1u && mock.calls_unpin == 1u && mock.calls_repin == 1u);
    malm_qwen4_set_resident(h, 1u);
    assert(mock.calls_repin == 1u);

    // Execute real Metal kernel on buffers via recreated queue after 1 -> 0 -> 1 round-trip
    id<MTLComputePipelineState> p_swiglu = make_pso(dev, lib, @"swiglu_vec");
    assert(p_swiglu != nil);
    const uint32_t n = 1024u;
    for (uint32_t i = 0; i < n; ++i) {
        ((float *)ba.contents)[i] = 1.5f;
        ((float *)bb.contents)[i] = 2.0f;
        ((float *)bc.contents)[i] = 0.0f;
    }
    id<MTLCommandBuffer> cb = [re->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [enc setComputePipelineState:p_swiglu];
    [enc setBuffer:ba offset:0 atIndex:0];
    [enc setBuffer:bb offset:0 atIndex:1];
    [enc setBuffer:bc offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    finish(cb, enc);
    float expected = (1.5f / (1.0f + expf(-1.5f))) * 2.0f;
    for (uint32_t i = 0; i < n; ++i) {
        assert(fabsf(((const float *)bc.contents)[i] - expected) < 1e-4f);
    }

    // Verify idle unpin shrinks a grown 24K KV cache back to 4K cleanly (saving live session first),
    // marks dead scratch Empty / CertLM Volatile, and restores NonVolatile + GPU compute cleanly on wake!
    re->max_ctx = 65536u;
    re->kv_alloc_cap = 24576u;
    re->has_indexer = 1u;
    re->has_mtp = 1u;
    assert(malm_init_scratch_heap(re) == 1);
    re->b_R = alloc_shared(dev, 64ULL * 1024ULL);
    re->b_gdn_S = alloc_shared(dev, 64);
    re->b_gdn_cstate = alloc_shared(dev, 64);
    re->b_ple_hist = alloc_shared(dev, 64);
    re->b_mtp_h_pending = alloc_shared(dev, 64);
    re->b_idx_k_raw_cache = alloc_shared(dev, 11ULL * MALM_IDX_RAW_RING * 128ULL * sizeof(float));
    re->b_K_cache = alloc_shared(dev, 10ULL * 24576ULL * 512ULL);
    re->b_V_cache = alloc_shared(dev, 10ULL * 24576ULL * 512ULL);
    re->b_K_scales = alloc_shared(dev, 10ULL * 24576ULL * 32ULL);
    re->b_V_scales = alloc_shared(dev, 10ULL * 24576ULL * 32ULL);
    re->b_mtp_K_cache = alloc_shared(dev, 24576ULL * 512ULL);
    re->b_mtp_V_cache = alloc_shared(dev, 24576ULL * 512ULL);
    re->b_mtp_K_scales = alloc_shared(dev, 24576ULL * 32ULL);
    re->b_mtp_V_scales = alloc_shared(dev, 24576ULL * 32ULL);
    re->b_idx_k_pool_cache = alloc_shared(dev, 11ULL * (24576ULL >> 2) * 256ULL);
    re->live_tokens = (uint32_t *)calloc(re->max_ctx, sizeof(uint32_t));
    malm_sam_init(&re->sam, re->max_ctx);
    malm_recycle_init(&re->recycle);
    re->live_len = 5000u;
    for (uint32_t i = 0; i < re->live_len; ++i) re->live_tokens[i] = 100u + i;
    malm_qwen4_set_resident(h, 0u);
    assert(malm_qwen4_is_resident(h) == 0u);
    assert(re->kv_alloc_cap == 4096u);
    assert(re->live_len == 0u);
    assert(re->prefix_slots[0].len == 5000u);
    if (!isParavirt) {
        assert([re->scratch_heap setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
        assert([re->b_R setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    }

    // Wake back up and verify scratch_heap + b_R restore to NonVolatile and run a real Metal kernel!
    malm_qwen4_set_resident(h, 1u);
    assert(malm_qwen4_is_resident(h) == 1u);
    if (!isParavirt) {
        assert([re->scratch_heap setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile);
        assert([re->b_R setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile);
    }
    {
        float *gp = (float *)re->b_shexp_g.contents;
        float *up = (float *)re->b_shexp_u.contents;
        float *hp = (float *)re->b_shexp_h.contents;
        for (uint32_t i = 0; i < n; ++i) { gp[i] = 1.5f; up[i] = 2.0f; hp[i] = 0.0f; }
        id<MTLCommandBuffer> cb2 = [re->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc2 setComputePipelineState:p_swiglu];
        [enc2 setBuffer:re->b_shexp_g offset:0 atIndex:0];
        [enc2 setBuffer:re->b_shexp_u offset:0 atIndex:1];
        [enc2 setBuffer:re->b_shexp_h offset:0 atIndex:2];
        [enc2 setBytes:&n length:sizeof(n) atIndex:3];
        [enc2 dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb2, enc2);
        for (uint32_t i = 0; i < n; ++i) {
            assert(fabsf(hp[i] - expected) < 1e-4f);
        }
    }
}

static void sprint_u_check_parity(
    const char *tag,
    const float *ref,
    const float *got,
    size_t n,
    double max_rel_limit,
    double min_cos)
{
    double max_abs = 0.0, max_rel = 0.0, dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float a = ref[i], b = got[i];
        assert(isfinite(a) && isfinite(b));
        double d = fabs((double)a - (double)b);
        if (d > max_abs) max_abs = d;
        dot += (double)a * (double)b;
        n0  += (double)a * (double)a;
        n1  += (double)b * (double)b;
    }
    double rms = sqrt(n0 / (double)(n ? n : 1u));
    double floor_d = fmax(rms * 0.05, 1e-3);
    for (size_t i = 0; i < n; ++i) {
        double a = (double)ref[i], b = (double)got[i];
        double rel = fabs(a - b) / fmax(fabs(a), floor_d);
        if (rel > max_rel) max_rel = rel;
    }
    double cos_sim = (n0 > 0.0 && n1 > 0.0) ? dot / sqrt(n0 * n1) : 1.0;
    if (!(max_rel < max_rel_limit && cos_sim >= min_cos)) {
        fprintf(stderr, "sprint_u_check_parity FAIL [%s]: max_abs=%.3e max_rel=%.3e (lim %.3e) cos=%.7f (min %.7f)\n",
                tag, max_abs, max_rel, max_rel_limit, cos_sim, min_cos);
        assert(0);
    }
}

static void test_sprint_u_prefill_outlier_parity(MalmQwen4Engine *e) {
    @autoreleasepool {
        id<MTLComputePipelineState> p_q5_sp  = make_pso(e->device, e->lib, @"gemm_q5_k_splash_bm32");
        id<MTLComputePipelineState> p_q8_sp  = make_pso(e->device, e->lib, @"gemm_q8_0_splash_bm32");
        id<MTLComputePipelineState> p_q6_sp  = make_pso(e->device, e->lib, @"gemm_q6_k_splash_bm32");
        id<MTLComputePipelineState> p_bf_sp  = make_pso(e->device, e->lib, @"gemm_bf16_splash_bm32");
        id<MTLComputePipelineState> p_f32_sp = make_pso(e->device, e->lib, @"gemm_f32_splash_bm32");

        id<MTLComputePipelineState> p_q5_sg64 = make_pso(e->device, e->lib, @"gemm_q5_k_sg64");
        id<MTLComputePipelineState> p_q8_sg64 = make_pso(e->device, e->lib, @"gemm_q8_0_sg64");
        id<MTLComputePipelineState> p_q6_sg64 = make_pso(e->device, e->lib, @"gemm_q6_k_sg64");
        id<MTLComputePipelineState> p_f32_sg32 = make_pso(e->device, e->lib, @"gemm_f32_sg32");

        id<MTLComputePipelineState> p_q5_ref  = make_pso(e->device, e->lib, @"gemm_q5_k_batch");
        id<MTLComputePipelineState> p_q8_ref  = make_pso(e->device, e->lib, @"gemm_q8_0_batch");
        id<MTLComputePipelineState> p_q6_ref  = make_pso(e->device, e->lib, @"gemm_q6_k_batch");
        id<MTLComputePipelineState> p_bf_ref  = make_pso(e->device, e->lib, @"gemm_bf16_batch");
        id<MTLComputePipelineState> p_f32_ref = make_pso(e->device, e->lib, @"gemm_f32_batch");
        assert(p_q5_sp && p_q8_sp && p_q6_sp && p_bf_sp && p_f32_sp);
        assert(p_q5_sg64 && p_q8_sg64 && p_q6_sg64 && p_f32_sg32);
        assert(p_q5_ref && p_q8_ref && p_q6_ref && p_bf_ref && p_f32_ref);

        // Occupancy guard: Q8_0 / Q6_K / BF16 / F32 must keep >= 768 maxTG (6 TGs/core); Q5_K >= 640 (5 TGs/core)
        assert(p_q5_sp.maxTotalThreadsPerThreadgroup  >= 640u);
        assert(p_q8_sp.maxTotalThreadsPerThreadgroup  >= 768u);
        assert(p_q6_sp.maxTotalThreadsPerThreadgroup  >= 768u);
        assert(p_bf_sp.maxTotalThreadsPerThreadgroup  >= 768u);
        assert(p_f32_sp.maxTotalThreadsPerThreadgroup >= 768u);

        uint32_t seed = 0x5017A001u;
        const uint32_t K = 2048u;
        // Test BOTH 4-aligned non-32-multiple (M=260, B=130 -> hc_down fast_f4 + tail)
        // AND non-4-aligned odd shape (M=129, B=77 -> scalar alignment-safe path!)
        const uint32_t test_M[2] = { 260u, 129u };
        const uint32_t test_B[2] = { 130u,  77u };

        id<MTLBuffer> b_X   = alloc_shared(e->device, 130ULL * K * sizeof(float));
        id<MTLBuffer> b_W   = alloc_shared(e->device, 260ULL * K * sizeof(float));
        id<MTLBuffer> b_Ref = alloc_shared(e->device, 130ULL * 260ULL * sizeof(float));
        id<MTLBuffer> b_Sg  = alloc_shared(e->device, 130ULL * 260ULL * sizeof(float));
        id<MTLBuffer> b_Sp0 = alloc_shared(e->device, 130ULL * 260ULL * sizeof(float));
        id<MTLBuffer> b_Sp2 = alloc_shared(e->device, 130ULL * 260ULL * sizeof(float));
        assert(b_X && b_W && b_Ref && b_Sg && b_Sp0 && b_Sp2);

        // Heavy-tailed Qwen4 outlier activations: realistic outlier channels in +/-30..100
        // (paired opposing signs to stress cancellation, where FP16 acc fails with max_rel > 0.1!)
        float *xp = (float *)b_X.contents;
        for (uint32_t t = 0u; t < 130u; ++t) {
            for (uint32_t k = 0u; k < K; ++k) {
                float v;
                if ((k & 511u) == 0u)      v =  st_randf(&seed, 30.0f, 100.0f);
                else if ((k & 511u) == 1u) v = -st_randf(&seed, 30.0f, 100.0f);
                else                       v =  st_randf(&seed, -1.5f, 1.5f);
                xp[(size_t)t * K + k] = (float)(__fp16)v;
            }
        }

        void (^run_splash)(id<MTLComputePipelineState>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputePipelineState> pso, id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y,
          uint32_t k_, uint32_t m_, uint32_t b_, uint32_t flags) {
            uint32_t dims[4] = { k_, m_, b_, flags };
            MTLSize g = (flags & 2u)
                ? MTLSizeMake((b_ + 63u) / 64u, (m_ + 31u) / 32u, 1)
                : MTLSizeMake((m_ + 31u) / 32u, (b_ + 63u) / 64u, 1);
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:g threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            finish(cb, enc);
        };

        void (^run_sg64)(id<MTLComputePipelineState>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputePipelineState> pso, id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y,
          uint32_t k_, uint32_t m_, uint32_t b_) {
            uint32_t dims[4] = { k_, m_, b_, 0u };
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((m_ + 63u) / 64u, (b_ + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            finish(cb, enc);
        };

        void (^run_sg32)(id<MTLComputePipelineState>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputePipelineState> pso, id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y,
          uint32_t k_, uint32_t m_, uint32_t b_) {
            uint32_t dims[4] = { k_, m_, b_, 0u };
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((m_ + 31u) / 32u, (b_ + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            finish(cb, enc);
        };

        void (^run_ref)(id<MTLComputePipelineState>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputePipelineState> pso, id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y,
          uint32_t k_, uint32_t m_, uint32_t b_, uint32_t rptg, uint32_t tptg, uint32_t btile) {
            uint32_t dims[4] = { k_, m_, b_, 0u };
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((m_ + rptg - 1u) / rptg, (b_ + btile - 1u) / btile, 1)
                threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
            finish(cb, enc);
        };

        for (int s = 0; s < 2; ++s) {
            uint32_t M = test_M[s], B = test_B[s];
            size_t ne = (size_t)M * B;

            // 1. Q5_K (zero-mean realistic d/dmin + strict parity vs BOTH sg64 half-MMA and scalar FP32 batch!)
            {
                uint8_t *wp = (uint8_t *)b_W.contents;
                for (size_t i = 0; i < (size_t)M * (K / 256u); ++i) {
                    __fp16 dh = (__fp16)0.00048828125f; // 2^-11 (exact in half -> isolates acc & unpack precision)
                    __fp16 dm = (__fp16)0.0078125f;     // 2^-7 (~16*dh -> zero-mean weights like trained Qwen4!)
                    memcpy(wp + i * 176u + 0u, &dh, 2);
                    memcpy(wp + i * 176u + 2u, &dm, 2);
                    for (uint32_t j = 4u; j < 176u; ++j) wp[i * 176u + j] = (uint8_t)(st_rng(&seed) & 0xFFu);
                }
                run_ref(p_q5_ref, b_W, b_X, b_Ref, K, M, B, 4u, 64u, 4u);
                run_sg64(p_q5_sg64, b_W, b_X, b_Sg, K, M, B);
                run_splash(p_q5_sp, b_W, b_X, b_Sp0, K, M, B, 0u);
                run_splash(p_q5_sp, b_W, b_X, b_Sp2, K, M, B, 2u);
                sprint_u_check_parity("q5k_splash_vs_sg64", (const float *)b_Sg.contents,  (const float *)b_Sp0.contents, ne, 1e-4, 0.999999);
                sprint_u_check_parity("q5k_splash_vs_f32",  (const float *)b_Ref.contents, (const float *)b_Sp0.contents, ne, 1e-3, 0.99995);
                assert(memcmp(b_Sp0.contents, b_Sp2.contents, ne * sizeof(float)) == 0);
            }

            // 2. Q8_0
            {
                uint8_t *wp = (uint8_t *)b_W.contents;
                for (size_t i = 0; i < (size_t)M * (K / 32u); ++i) {
                    __fp16 dh = (__fp16)0.00048828125f;
                    memcpy(wp + i * 34u, &dh, 2);
                    for (uint32_t j = 2u; j < 34u; ++j) wp[i * 34u + j] = (uint8_t)(st_rng(&seed) & 0xFFu);
                }
                run_ref(p_q8_ref, b_W, b_X, b_Ref, K, M, B, 4u, 64u, 4u);
                run_sg64(p_q8_sg64, b_W, b_X, b_Sg, K, M, B);
                run_splash(p_q8_sp, b_W, b_X, b_Sp0, K, M, B, 0u);
                run_splash(p_q8_sp, b_W, b_X, b_Sp2, K, M, B, 2u);
                sprint_u_check_parity("q8_0_splash_vs_sg64", (const float *)b_Sg.contents,  (const float *)b_Sp0.contents, ne, 1e-4, 0.999999);
                sprint_u_check_parity("q8_0_splash_vs_f32",  (const float *)b_Ref.contents, (const float *)b_Sp0.contents, ne, 1e-3, 0.99995);
                assert(memcmp(b_Sp0.contents, b_Sp2.contents, ne * sizeof(float)) == 0);
            }

            // 3. Q6_K (exact match vs sg64 half-MMA + strict <1e-3 parity vs FP32 scalar batch!)
            {
                TestBlockQ6K *wp = (TestBlockQ6K *)b_W.contents;
                for (uint32_t r = 0u; r < M; ++r) {
                    fill_q6k_row(wp + (size_t)r * 8u, st_rng(&seed));
                    __fp16 dh = (__fp16)0.000244140625f; // 2^-12
                    for (uint32_t ib = 0u; ib < 8u; ++ib) {
                        memcpy(&wp[(size_t)r * 8u + ib].d, &dh, 2);
                        for (uint32_t j = 0u; j < 16u; ++j)
                            wp[(size_t)r * 8u + ib].scales[j] = (int8_t)((int)(st_rng(&seed) & 31u) - 16);
                    }
                }
                run_ref(p_q6_ref, b_W, b_X, b_Ref, K, M, B, 8u, 128u, 4u);
                run_sg64(p_q6_sg64, b_W, b_X, b_Sg, K, M, B);
                run_splash(p_q6_sp, b_W, b_X, b_Sp0, K, M, B, 0u);
                run_splash(p_q6_sp, b_W, b_X, b_Sp2, K, M, B, 2u);
                sprint_u_check_parity("q6k_splash_vs_sg64", (const float *)b_Sg.contents,  (const float *)b_Sp0.contents, ne, 1e-4, 0.999999);
                sprint_u_check_parity("q6k_splash_vs_f32",  (const float *)b_Ref.contents, (const float *)b_Sp0.contents, ne, 1e-3, 0.99995);
                assert(memcmp(b_Sp0.contents, b_Sp2.contents, ne * sizeof(float)) == 0);
            }

            // 4. BF16
            {
                uint16_t *wp = (uint16_t *)b_W.contents;
                for (size_t i = 0; i < (size_t)M * K; ++i) {
                    float v = (float)(__fp16)st_randf(&seed, -0.25f, 0.25f);
                    uint32_t bits; memcpy(&bits, &v, 4);
                    wp[i] = (uint16_t)(bits >> 16);
                }
                run_ref(p_bf_ref, b_W, b_X, b_Ref, K, M, B, 4u, 128u, 7u);
                run_splash(p_bf_sp, b_W, b_X, b_Sp0, K, M, B, 0u);
                run_splash(p_bf_sp, b_W, b_X, b_Sp2, K, M, B, 2u);
                sprint_u_check_parity("bf16_splash_outliers", (const float *)b_Ref.contents, (const float *)b_Sp0.contents, ne, 1e-3, 0.99995);
                assert(memcmp(b_Sp0.contents, b_Sp2.contents, ne * sizeof(float)) == 0);
            }

            // 5. F32
            {
                float *wp = (float *)b_W.contents;
                for (size_t i = 0; i < (size_t)M * K; ++i) wp[i] = (float)(__fp16)st_randf(&seed, -0.25f, 0.25f);
                run_ref(p_f32_ref, b_W, b_X, b_Ref, K, M, B, 2u, 64u, 7u);
                run_sg32(p_f32_sg32, b_W, b_X, b_Sg, K, M, B);
                run_splash(p_f32_sp, b_W, b_X, b_Sp0, K, M, B, 0u);
                run_splash(p_f32_sp, b_W, b_X, b_Sp2, K, M, B, 2u);
                sprint_u_check_parity("f32_splash_vs_sg32", (const float *)b_Sg.contents,  (const float *)b_Sp0.contents, ne, 1e-4, 0.999999);
                sprint_u_check_parity("f32_splash_vs_f32",  (const float *)b_Ref.contents, (const float *)b_Sp0.contents, ne, 1e-3, 0.99995);
                assert(memcmp(b_Sp0.contents, b_Sp2.contents, ne * sizeof(float)) == 0);
            }
        }

        // 6. Q8_0 qsa_q_only=1 (flags=1 and flags=3 = qsa_q_only | swap_xy) on M=4096, B=77, K=256!
        {
            const uint32_t Kq = 256u, Mq = 4096u, Bq = 77u;
            id<MTLBuffer> b_Wq   = alloc_shared(e->device, 8192ULL * (Kq / 32u) * 34u);
            id<MTLBuffer> b_Xq   = alloc_shared(e->device, (size_t)Bq * Kq * sizeof(float));
            id<MTLBuffer> b_Yref = alloc_shared(e->device, (size_t)Bq * 8192ULL * sizeof(float));
            id<MTLBuffer> b_Y1   = alloc_shared(e->device, (size_t)Bq * 8192ULL * sizeof(float));
            id<MTLBuffer> b_Y3   = alloc_shared(e->device, (size_t)Bq * 8192ULL * sizeof(float));
            assert(b_Wq && b_Xq && b_Yref && b_Y1 && b_Y3);
            uint8_t *wp = (uint8_t *)b_Wq.contents;
            for (size_t i = 0; i < 8192ULL * (Kq / 32u); ++i) {
                __fp16 dh = (__fp16)0.00048828125f;
                memcpy(wp + i * 34u, &dh, 2);
                for (uint32_t j = 2u; j < 34u; ++j) wp[i * 34u + j] = (uint8_t)(st_rng(&seed) & 0xFFu);
            }
            for (size_t i = 0; i < (size_t)Bq * Kq; ++i) {
                float v = ((i & 127u) == 0u) ? st_randf(&seed, 30.0f, 80.0f)
                        : ((i & 127u) == 1u) ? -st_randf(&seed, 30.0f, 80.0f)
                        : st_randf(&seed, -1.5f, 1.5f);
                ((float *)b_Xq.contents)[i] = (float)(__fp16)v;
            }
            memset(b_Y1.contents, 0, b_Y1.length);
            memset(b_Y3.contents, 0, b_Y3.length);
            run_ref(p_q8_ref, b_Wq, b_Xq, b_Yref, Kq, 8192u, Bq, 4u, 64u, 4u);
            run_splash(p_q8_sp, b_Wq, b_Xq, b_Y1, Kq, Mq, Bq, 1u);
            run_splash(p_q8_sp, b_Wq, b_Xq, b_Y3, Kq, Mq, Bq, 3u);
            assert(memcmp(b_Y1.contents, b_Y3.contents, b_Y1.length) == 0);
            // Verify interleaved Q halves match full reference and gate halves stay untouched (0.0f)
            const float *yr = (const float *)b_Yref.contents;
            const float *y1 = (const float *)b_Y1.contents;
            float *q_ref = (float *)malloc((size_t)Bq * Mq * sizeof(float));
            float *q_got = (float *)malloc((size_t)Bq * Mq * sizeof(float));
            assert(q_ref && q_got);
            for (uint32_t t = 0u; t < Bq; ++t) {
                for (uint32_t h = 0u; h < 16u; ++h) {
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        size_t full_q = (size_t)t * 8192u + h * 512u + d;
                        size_t full_g = full_q + 256u;
                        assert(y1[full_g] == 0.0f);
                        q_ref[(size_t)t * Mq + h * 256u + d] = yr[full_q];
                        q_got[(size_t)t * Mq + h * 256u + d] = y1[full_q];
                    }
                }
            }
            sprint_u_check_parity("q8_0_qsa_q_only_outliers", q_ref, q_got, (size_t)Bq * Mq, 1e-3, 0.99995);
            free(q_ref);
            free(q_got);
        }
    }
}

static void test_sprint_u_agx_micro_opts(MalmQwen4Engine *e) {
    id<MTLDevice> dev = e->device;
    id<MTLCommandQueue> q = e->queue;
    id<MTLLibrary> lib = e->lib;
    uint32_t seed = 0x50117001u;

    // 1. vis_rope_2d exact parity vs FP64 pow(10000.0, -2*k/36) (verifies 0 runtime pow() regression!)
    {
        id<MTLComputePipelineState> p_vis_rope = make_pso(dev, lib, @"vis_rope_2d");
        assert(p_vis_rope != nil);
        const uint32_t grid_w = 16u, grid_h = 16u, n_patches = grid_w * grid_h;
        const size_t n_elems = (size_t)n_patches * 3456ULL;
        id<MTLBuffer> b_qkv = alloc_shared(dev, n_elems * sizeof(__fp16));
        __fp16 *qkv_ref = (__fp16 *)malloc(n_elems * sizeof(__fp16));
        assert(b_qkv && qkv_ref);
        __fp16 *qkv = (__fp16 *)b_qkv.contents;
        for (size_t i = 0; i < n_elems; ++i) {
            __fp16 v = (__fp16)st_randf(&seed, -2.0f, 2.0f);
            qkv[i] = v;
            qkv_ref[i] = v;
        }
        uint32_t cfg[4] = { grid_w, grid_h, 0u, 0u };
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_vis_rope];
        [enc setBuffer:b_qkv offset:0 atIndex:0];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(16u, n_patches, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        finish(cb, enc);

        float max_err = 0.0f;
        uint32_t pw = grid_w >> 1;
        for (uint32_t p = 0u; p < n_patches; ++p) {
            uint32_t blk = p >> 2, sub = p & 3u;
            uint32_t py = (blk / pw) * 2u + (sub >> 1);
            uint32_t px = (blk % pw) * 2u + (sub & 1u);
            for (uint32_t h = 0u; h < 16u; ++h) {
                size_t bq = (size_t)p * 3456ULL + (size_t)h * 72ULL;
                size_t bk = bq + 1152ULL;
                for (uint32_t tid = 0u; tid < 36u; ++tid) {
                    uint32_t k = (tid < 18u) ? tid : (tid - 18u);
                    double pos = (tid < 18u) ? (double)py : (double)px;
                    double th = pos * pow(10000.0, -2.0 * (double)k / 36.0);
                    double cs = cos(th), sn = sin(th);
                    double q0 = (double)qkv_ref[bq + tid], q1 = (double)qkv_ref[bq + tid + 36u];
                    float eq0 = (float)(__fp16)(q0 * cs - q1 * sn);
                    float eq1 = (float)(__fp16)(q0 * sn + q1 * cs);
                    float dq0 = fabsf((float)qkv[bq + tid] - eq0);
                    float dq1 = fabsf((float)qkv[bq + tid + 36u] - eq1);
                    if (dq0 > max_err) max_err = dq0;
                    if (dq1 > max_err) max_err = dq1;
                    double k0 = (double)qkv_ref[bk + tid], k1 = (double)qkv_ref[bk + tid + 36u];
                    float ek0 = (float)(__fp16)(k0 * cs - k1 * sn);
                    float ek1 = (float)(__fp16)(k0 * sn + k1 * cs);
                    float dk0 = fabsf((float)qkv[bk + tid] - ek0);
                    float dk1 = fabsf((float)qkv[bk + tid + 36u] - ek1);
                    if (dk0 > max_err) max_err = dk0;
                    if (dk1 > max_err) max_err = dk1;
                }
            }
        }
        free(qkv_ref);
        assert(max_err <= 2.0e-3f);
    }

    // 2. PSO occupancy floors & exact parity for Sprint U kernels (gemm_q6_k_b5, gemv_q5_k, magic-bias LM/Q5_K/Q4_K)
    {
        id<MTLComputePipelineState> p_lm_fast  = make_pso(dev, lib, @"lm_head_q4_0_b8_fast");
        id<MTLComputePipelineState> p_df_fast  = make_pso(dev, lib, @"df2_lm_head_narrow_q4_0_b8_fast");
        id<MTLComputePipelineState> p_q5_fast  = make_pso(dev, lib, @"gemm_q5_k_b8_fast");
        id<MTLComputePipelineState> p_q4_b     = make_pso(dev, lib, @"gemm_q4_k_batch");
        id<MTLComputePipelineState> p_q5_b     = make_pso(dev, lib, @"gemm_q5_k_batch");
        id<MTLComputePipelineState> p_q5_v     = make_pso(dev, lib, @"gemv_q5_k");
        id<MTLComputePipelineState> p_q6_b     = make_pso(dev, lib, @"gemm_q6_k_batch");
        id<MTLComputePipelineState> p_q6_b5    = make_pso(dev, lib, @"gemm_q6_k_b5");
        assert(p_lm_fast && p_df_fast && p_q5_fast && p_q4_b && p_q5_b && p_q5_v && p_q6_b && p_q6_b5);
        assert(p_lm_fast.maxTotalThreadsPerThreadgroup >= 768u);
        assert(p_df_fast.maxTotalThreadsPerThreadgroup >= 768u);
        assert(p_q6_b5.maxTotalThreadsPerThreadgroup   >= 768u);
        assert(p_q5_fast.maxTotalThreadsPerThreadgroup >= 512u);
        assert(p_q5_v.maxTotalThreadsPerThreadgroup    >= 512u);
        assert(p_q4_b.maxTotalThreadsPerThreadgroup    >= 512u);

        const uint32_t K = 2048u, M = 259u, nb = K / 256u;
        id<MTLBuffer> b_X  = alloc_shared(dev, 5ULL * K * sizeof(float));
        id<MTLBuffer> b_Y0 = alloc_shared(dev, 5ULL * M * sizeof(float));
        id<MTLBuffer> b_Y1 = alloc_shared(dev, 5ULL * M * sizeof(float));
        for (size_t i = 0; i < 5ULL * K; ++i) ((float *)b_X.contents)[i] = st_randf(&seed, -0.5f, 0.5f);

        // gemm_q6_k_b5 vs gemm_q6_k_batch for B in {2, 3, 5}
        id<MTLBuffer> wq6 = alloc_shared(dev, (size_t)M * nb * 210ULL);
        uint8_t *p6 = (uint8_t *)wq6.contents;
        for (size_t i = 0; i < (size_t)M * nb; ++i) {
            uint8_t *blk = p6 + i * 210ULL;
            for (int j = 0; j < 192; ++j) blk[j] = (uint8_t)(st_rng(&seed) & 0xFFu);
            for (int j = 0; j < 16; ++j) ((int8_t *)(blk + 192))[j] = (int8_t)((int)(st_rng(&seed) % 61u) - 30);
            __fp16 d = (__fp16)0.0005f;
            memcpy(blk + 208, &d, 2);
        }
        const uint32_t bs[3] = { 2u, 3u, 5u };
        for (int bi = 0; bi < 3; ++bi) {
            uint32_t B = bs[bi];
            uint32_t dims[4] = { K, M, B, 0u };
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [enc setComputePipelineState:p_q6_b];
            [enc setBuffer:wq6 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
            [enc setBuffer:b_Y0 offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, (B + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p_q6_b5];
            [enc setBuffer:wq6 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
            [enc setBuffer:b_Y1 offset:0 atIndex:2]; [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, (B + 4u) / 5u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            finish(cb, enc);
            const float *y0 = (const float *)b_Y0.contents, *y1 = (const float *)b_Y1.contents;
            for (size_t i = 0; i < (size_t)B * M; ++i) {
                assert(isfinite(y1[i]) && fabsf(y0[i] - y1[i]) <= 1e-4f * fmaxf(1.0f, fabsf(y0[i])));
            }
        }

        // gemv_q5_k vs gemm_q5_k_batch(B=1) bit-exact check
        id<MTLBuffer> wq5 = alloc_shared(dev, (size_t)M * nb * 176ULL);
        uint8_t *p5 = (uint8_t *)wq5.contents;
        for (size_t i = 0; i < (size_t)M * nb; ++i) {
            uint8_t *b5 = p5 + i * 176ULL;
            __fp16 d5 = (__fp16)0.0002f, dm5 = (__fp16)0.0015f;
            memcpy(b5, &d5, 2); memcpy(b5 + 2, &dm5, 2);
            for (int j = 4; j < 16; ++j) b5[j] = (uint8_t)(st_rng(&seed) & 0x3Fu);
            for (int j = 16; j < 176; ++j) b5[j] = (uint8_t)(st_rng(&seed) & 0xFFu);
        }
        uint32_t d2[2] = { K, M }, d4[4] = { K, M, 1u, 0u };
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_q5_v];
        [enc setBuffer:wq5 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Y0 offset:0 atIndex:2]; [enc setBytes:d2 length:sizeof(d2) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:p_q5_b];
        [enc setBuffer:wq5 offset:0 atIndex:0]; [enc setBuffer:b_X offset:0 atIndex:1];
        [enc setBuffer:b_Y1 offset:0 atIndex:2]; [enc setBytes:d4 length:sizeof(d4) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        finish(cb, enc);
        const float *yv = (const float *)b_Y0.contents, *yb = (const float *)b_Y1.contents;
        for (size_t i = 0; i < M; ++i) {
            assert(isfinite(yv[i]) && fabsf(yv[i] - yb[i]) == 0.0f);
        }
    }

    // 3. Zero-copy mode=2 read-only linear verify + 2-dispatch advance bit-exact parity (PLE + 30L GDN)
    {
        id<MTLComputePipelineState> p_ple_b   = make_pso(dev, lib, @"ple_dilated_conv_inject_batch");
        id<MTLComputePipelineState> p_ple_adv = make_pso(dev, lib, @"ple_hist_advance_path");
        id<MTLComputePipelineState> p_gdn_b   = make_pso(dev, lib, @"gdn_conv1d_silu_batch");
        id<MTLComputePipelineState> p_gdn_adv = make_pso(dev, lib, @"gdn_conv1d_advance_path_all30");
        assert(p_ple_b && p_ple_adv && p_gdn_b && p_gdn_adv);

        const uint32_t B = 8u, n_emitted = 5u;
        // 3a. PLE mode=2 leaves hist untouched & produces bit-exact R; ple_hist_advance_path matches mode=0(B=5)!
        id<MTLBuffer> R0 = alloc_shared(dev, B * 8192ULL * sizeof(float));
        id<MTLBuffer> R2 = alloc_shared(dev, B * 8192ULL * sizeof(float));
        id<MTLBuffer> G  = alloc_shared(dev, B * 8192ULL * sizeof(float));
        id<MTLBuffer> Gh = alloc_shared(dev, B * 8192ULL * sizeof(float));
        id<MTLBuffer> h0 = alloc_shared(dev, 9ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> h2 = alloc_shared(dev, 9ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> h_orig = alloc_shared(dev, 9ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> wc = alloc_shared(dev, 4ULL * 8192ULL * sizeof(__fp16));
        for (size_t i = 0; i < B * 8192ULL; ++i) {
            float r = st_randf(&seed, -1.0f, 1.0f);
            ((float *)R0.contents)[i] = r; ((float *)R2.contents)[i] = r;
            ((float *)G.contents)[i]  = st_randf(&seed, -1.0f, 1.0f);
            ((float *)Gh.contents)[i] = st_randf(&seed, -1.0f, 1.0f);
        }
        for (size_t i = 0; i < 9ULL * 8192ULL; ++i) {
            float v = st_randf(&seed, -1.0f, 1.0f);
            ((float *)h0.contents)[i] = v; ((float *)h2.contents)[i] = v; ((float *)h_orig.contents)[i] = v;
        }
        for (size_t i = 0; i < 4ULL * 8192ULL; ++i) ((__fp16 *)wc.contents)[i] = (__fp16)st_randf(&seed, -0.5f, 0.5f);

        uint32_t p_m0[2] = { B, 0u }, p_m2[2] = { B, 2u };
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_ple_b];
        [enc setBuffer:R0 offset:0 atIndex:0]; [enc setBuffer:G offset:0 atIndex:1];
        [enc setBuffer:Gh offset:0 atIndex:2]; [enc setBuffer:h0 offset:0 atIndex:3];
        [enc setBuffer:wc offset:0 atIndex:4]; [enc setBytes:p_m0 length:sizeof(p_m0) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setBuffer:R2 offset:0 atIndex:0]; [enc setBuffer:h2 offset:0 atIndex:3];
        [enc setBytes:p_m2 length:sizeof(p_m2) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        assert(memcmp(R0.contents, R2.contents, B * 8192ULL * sizeof(float)) == 0);
        assert(memcmp(h2.contents, h_orig.contents, 9ULL * 8192ULL * sizeof(float)) == 0);

        // Now advance h0 via mode=1(n_emitted) from h_orig vs h2 via ple_hist_advance_path(win_nodes=0..4)
        memcpy(h0.contents, h_orig.contents, 9ULL * 8192ULL * sizeof(float));
        uint32_t p_rep[2] = { n_emitted, 1u };
        MalmTreePath tp; memset(&tp, 0, sizeof(tp));
        tp.n_emitted = n_emitted;
        for (uint32_t k = 0u; k < n_emitted; ++k) tp.win_nodes[k] = k;
        cb = [q commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_ple_b];
        [enc setBuffer:R0 offset:0 atIndex:0]; [enc setBuffer:G offset:0 atIndex:1];
        [enc setBuffer:Gh offset:0 atIndex:2]; [enc setBuffer:h0 offset:0 atIndex:3];
        [enc setBuffer:wc offset:0 atIndex:4]; [enc setBytes:p_rep length:sizeof(p_rep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:p_ple_adv];
        [enc setBuffer:Gh offset:0 atIndex:0]; [enc setBuffer:h2 offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        finish(cb, enc);
        assert(memcmp(h0.contents, h2.contents, 9ULL * 8192ULL * sizeof(float)) == 0);

        // 3b. GDN mode=2 leaves cstate untouched & produces bit-exact qkv_out; gdn_conv1d_advance_path_all30 matches mode=1!
        const size_t qkvz_layer = 8ULL * 12288ULL, cs_layer = 3ULL * 8192ULL;
        id<MTLBuffer> spec_qkvz = alloc_shared(dev, 30ULL * qkvz_layer * sizeof(float));
        id<MTLBuffer> cs0       = alloc_shared(dev, 30ULL * cs_layer * sizeof(float));
        id<MTLBuffer> cs2       = alloc_shared(dev, 30ULL * cs_layer * sizeof(float));
        id<MTLBuffer> cs_orig   = alloc_shared(dev, 30ULL * cs_layer * sizeof(float));
        id<MTLBuffer> w_gdn     = alloc_shared(dev, 8192ULL * 4ULL * sizeof(float));
        id<MTLBuffer> out0      = alloc_shared(dev, B * 8192ULL * sizeof(float));
        id<MTLBuffer> out2      = alloc_shared(dev, B * 8192ULL * sizeof(float));
        for (size_t i = 0; i < 30ULL * qkvz_layer; ++i) ((float *)spec_qkvz.contents)[i] = st_randf(&seed, -1.0f, 1.0f);
        for (size_t i = 0; i < 30ULL * cs_layer; ++i) {
            float v = st_randf(&seed, -1.0f, 1.0f);
            ((float *)cs0.contents)[i] = v; ((float *)cs2.contents)[i] = v; ((float *)cs_orig.contents)[i] = v;
        }
        for (size_t i = 0; i < 8192ULL * 4ULL; ++i) ((float *)w_gdn.contents)[i] = st_randf(&seed, -0.5f, 0.5f);

        cb = [q commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p_gdn_b];
        [enc setBuffer:spec_qkvz offset:0 atIndex:0]; [enc setBuffer:cs0 offset:0 atIndex:1];
        [enc setBuffer:w_gdn offset:0 atIndex:2]; [enc setBuffer:out0 offset:0 atIndex:3];
        [enc setBytes:p_m0 length:sizeof(p_m0) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setBuffer:cs2 offset:0 atIndex:1]; [enc setBuffer:out2 offset:0 atIndex:3];
        [enc setBytes:p_m2 length:sizeof(p_m2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        finish(cb, enc);
        assert(memcmp(out0.contents, out2.contents, B * 8192ULL * sizeof(float)) == 0);
        assert(memcmp(cs2.contents, cs_orig.contents, cs_layer * sizeof(float)) == 0);

        memcpy(cs0.contents, cs_orig.contents, 30ULL * cs_layer * sizeof(float));
        cb = [q commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (uint32_t g = 0u; g < 30u; ++g) {
            [enc setComputePipelineState:p_gdn_b];
            [enc setBuffer:spec_qkvz offset:(uint64_t)g * qkvz_layer * sizeof(float) atIndex:0];
            [enc setBuffer:cs0       offset:(uint64_t)g * cs_layer   * sizeof(float) atIndex:1];
            [enc setBuffer:w_gdn     offset:0 atIndex:2];
            [enc setBuffer:out0      offset:0 atIndex:3];
            [enc setBytes:p_rep length:sizeof(p_rep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc setComputePipelineState:p_gdn_adv];
        [enc setBuffer:spec_qkvz offset:0 atIndex:0];
        [enc setBuffer:cs2       offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(64, 30, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        finish(cb, enc);
        assert(memcmp(cs0.contents, cs2.contents, 30ULL * cs_layer * sizeof(float)) == 0);
    }

    // 4. DVFS async warm-up kick regression: ZERO wake when unpinned; clean async MMA + swiglu kick when resident!
    {
        MalmQwen4Engine *we = [MalmQwen4Engine new];
        we->device = dev;
        we->lib = lib;
        we->queue = nil;
        __atomic_store_n(&we->is_resident, 0u, __ATOMIC_RELEASE);
        we->p_swiglu = make_pso(dev, lib, @"swiglu_vec");
        we->p_shexp_gate_up_q8_b8_fast = make_pso(dev, lib, @"shexp_fused_gate_up_swiglu_q8_0_b8_fast");
        we->b_cur     = alloc_shared(dev, 8ULL * 2048ULL * sizeof(float));
        we->b_shexp_g = alloc_shared(dev, 8ULL * 512ULL * sizeof(float));
        we->b_shexp_u = alloc_shared(dev, 8ULL * 512ULL * sizeof(float));
        we->b_shexp_h = alloc_shared(dev, 8ULL * 512ULL * sizeof(float));
        uint64_t wh = (uint64_t)(uintptr_t)(__bridge void *)we;

        // Unpinned: MUST return 0, NEVER pin GPU or create queue!
        assert(malm_qwen4_dvfs_warmup_async(wh, 4096u) == 0u);
        assert(malm_qwen4_is_resident(wh) == 0u);
        assert(we->queue == nil && we->pending_warmup_cb == nil);

        // Resident without Q8_0 slab -> swiglu fallback path
        we->queue = q;
        __atomic_store_n(&we->is_resident, 1u, __ATOMIC_RELEASE);
        assert(malm_qwen4_dvfs_warmup_async(wh, 256u) == 1u);
        assert(we->pending_warmup_cb != nil);
        id<MTLCommandBuffer> wcb1 = we->pending_warmup_cb;
        flush_pending_warmup_cb(we);
        assert(wcb1.error == nil && we->pending_warmup_cb == nil);

        // Resident WITH Q8_0 Layer-0 shared-expert slab -> MMA kick path (both small & large hints!)
        const size_t q8_row = (2048ULL / 32ULL) * 34ULL;
        id<MTLBuffer> mock_slab = alloc_shared(dev, 2ULL * 512ULL * q8_row);
        we->slabs[0] = mock_slab;
        we->n_slabs = 1u;
        we->refs[MALM_GLOBAL_SLOTS + 11u] = (MalmTensorRef){ 0u, 8u, 0ULL };
        we->refs[MALM_GLOBAL_SLOTS + 12u] = (MalmTensorRef){ 0u, 8u, 512ULL * q8_row };
        assert(malm_qwen4_dvfs_warmup_async(wh, 128u) == 1u);
        assert(malm_qwen4_dvfs_warmup_async(wh, 8192u) == 1u);
        id<MTLCommandBuffer> wcb2 = we->pending_warmup_cb;
        assert(wcb2 != nil);
        // Unpin must drain pending_warmup_cb cleanly and leave unpinned!
        malm_qwen4_set_resident(wh, 0u);
        assert(wcb2.status == MTLCommandBufferStatusCompleted && wcb2.error == nil);
        assert(we->pending_warmup_cb == nil && malm_qwen4_is_resident(wh) == 0u);
        assert(malm_qwen4_dvfs_warmup_async(wh, 8192u) == 0u);
    }
}

// ============================================================================
// Sprint U: Branching blk.40 MTP Tree Tests
//   1. Tree topology construction (high-conf linear vs low-conf branching,
//      mid-chain branching, 3-way root, diffuse stop, EOS stop, env toggle,
//      exact parent array, depth <= 6, B <= 8, causal anc_mask, 3-slot GDN)
//   2. Batched blk.40 GPU kernel parity (B=2..3 Q5_K MoE, Q4_0 narrow LM head,
//      kv_off > 0 tree QK-norm/RoPE/KV-store + dense/sparse tree attn @ pos0%4!=0)
//   3. Exact tree compaction & GDN / QSA / PLE state rollback across EVERY
//      branch path (root only, primary deep leaf, branch A side, branch B shallow,
//      branch B deep leaf — with both compact_tgs=40 (df2 shed) & 50)
//   4. Lossless greedy & stochastic (temp > 0) tree rejection sampling
//      equivalence (1,000 greedy trees + 400K-trial single-step & multi-step
//      joint distribution Monte Carlo chi-squared / L1 tests!)
// ============================================================================

static void assert_valid_mtp_tree(const MalmMtpTreeFinal *tr, uint32_t max_nodes, uint32_t max_depth) {
    assert(tr->N >= 1u && tr->N <= max_nodes && tr->N <= MALM_MTP_TREE_MAX_NODES);
    assert(tr->parent[0] == -1);
    assert(tr->depth[0] == 0u);
    assert(tr->anc_mask[0] == 1u);
    assert(tr->max_depth_reached <= max_depth && tr->max_depth_reached <= MALM_MTP_TREE_MAX_DEPTH);
    assert(tr->n_branch_pts <= MALM_MTP_TREE_MAX_BRANCHES);

    uint32_t calc_branched = 0u;
    uint32_t calc_max_d = 0u;
    for (uint32_t i = 1u; i < tr->N; ++i) {
        int32_t p = tr->parent[i];
        assert(p >= 0 && p < (int32_t)i);
        assert(tr->depth[i] == tr->depth[p] + 1u);
        assert(tr->depth[i] <= max_depth && tr->depth[i] <= MALM_MTP_TREE_MAX_DEPTH);
        if (tr->depth[i] > calc_max_d) calc_max_d = tr->depth[i];
        assert(tr->anc_mask[i] == (tr->anc_mask[p] | (1u << i)));
        // Exact causal mask check: popcount(anc_mask[i]) == depth[i] + 1 (no siblings visible!)
        assert((uint32_t)__builtin_popcount(tr->anc_mask[i]) == tr->depth[i] + 1u);
        // Siblings must have distinct tokens
        for (uint32_t j = 1u; j < i; ++j) {
            if (tr->parent[j] == p) assert(tr->tokens[j] != tr->tokens[i]);
        }
        if (p != (int32_t)(i - 1u)) calc_branched = 1u;
    }
    assert(tr->max_depth_reached == calc_max_d);
    assert(tr->is_branched == calc_branched);

    // Simulate 3-slot GDN TG-SRAM branch restore/save across the DFS walk!
    if (tr->is_branched) {
        int32_t snap_owner[3] = { -1, -1, -1 };
        int32_t cur_state = -1; // before root
        for (uint32_t i = 0u; i < tr->N; ++i) {
            uint32_t rs = tr->gdn_restore[i];
            if (rs < 3u) {
                cur_state = snap_owner[rs];
            } else {
                assert(rs == 0xFFu);
            }
            assert(cur_state == tr->parent[i]);
            cur_state = (int32_t)i;
            uint32_t ss = tr->gdn_save[i];
            if (ss < 3u) {
                snap_owner[ss] = (int32_t)i;
            } else {
                assert(ss == 0xFFu);
            }
        }
    }
}

static MalmMtpNodeCands make_test_cands(
    uint32_t n, uint32_t t0, float p0, uint32_t t1, float p1, uint32_t t2, float p2, float margin12, float ent
) {
    MalmMtpNodeCands c;
    memset(&c, 0, sizeof(c));
    c.n_cands  = n;
    c.tok[0]   = t0; c.tok[1]  = t1; c.tok[2]  = t2;
    c.prob[0]  = p0; c.prob[1] = p1; c.prob[2] = p2;
    c.dist_p1  = p0; c.dist_p2 = p1; c.dist_p3 = p2;
    c.margin12 = margin12;
    c.entropy  = ent;
    return c;
}

static void test_sprint_u_mtp_tree(
    MalmQwen4Engine *e,
    id<MTLBuffer> k_q8, id<MTLBuffer> v_q8,
    id<MTLBuffer> k_sc, id<MTLBuffer> v_sc
) {
    // ------------------------------------------------------------------------
    // 1. Tree Topology Construction & Env Gating Tests
    // ------------------------------------------------------------------------
    {
        assert(malm_mtp_tree_env_enabled(NULL) == 1u);
        assert(malm_mtp_tree_env_enabled("") == 1u);
        assert(malm_mtp_tree_env_enabled("1") == 1u);
        assert(malm_mtp_tree_env_enabled("0") == 0u);

        // 1a. High-confidence linear (p1 = 0.94) -> linear chain K=6, N=7, depth=6, 0 branches!
        {
            MalmMtpTreeBuilder b;
            malm_mtp_tree_init(&b, 100u, 8u, 6u, NULL);
            uint32_t tok_gen = 200u;
            while (b.cur_wave.count > 0u) {
                assert(b.cur_wave.count == 1u);
                uint32_t tb = tok_gen++;
                MalmMtpNodeCands c = make_test_cands(3u, tb, 0.94f, tb + 100u, 0.03f, tb + 200u, 0.01f, 3.4f, 0.25f);
                malm_mtp_tree_step_wave(&b, &c, 0u);
            }
            MalmMtpTreeFinal tr;
            malm_mtp_tree_finalize(&b, &tr);
            assert_valid_mtp_tree(&tr, 8u, 6u);
            assert(tr.is_branched == 0u);
            assert(tr.N == 7u);
            assert(tr.max_depth_reached == 6u);
            assert(b.n_waves == 6u);
        }

        // 1b. Uncertain root (p1=0.52, p2=0.36) + high-conf continuations -> batched B=2 waves, N=8!
        {
            MalmMtpTreeBuilder b;
            malm_mtp_tree_init(&b, 100u, 8u, 6u, NULL);
            uint32_t saw_b2_wave = 0u;
            uint32_t tok_gen = 300u;
            while (b.cur_wave.count > 0u) {
                uint32_t wc = b.cur_wave.count;
                if (wc == 2u) {
                    saw_b2_wave++;
                    // Verify contiguous kv_slots & disjoint sibling ancestor masks!
                    assert(b.cur_wave.total_kv_slots == b.cur_wave.wave_kv_base + 2u);
                    assert(b.cur_wave.depth[0] == b.cur_wave.depth[1]);
                    uint32_t bit0 = 1u << b.cur_wave.wave_kv_base;
                    uint32_t bit1 = 1u << (b.cur_wave.wave_kv_base + 1u);
                    assert((b.cur_wave.eval_anc_mask[0] & bit0) != 0u && (b.cur_wave.eval_anc_mask[0] & bit1) == 0u);
                    assert((b.cur_wave.eval_anc_mask[1] & bit1) != 0u && (b.cur_wave.eval_anc_mask[1] & bit0) == 0u);
                }
                MalmMtpNodeCands c[3];
                for (uint32_t w = 0u; w < wc; ++w) {
                    if (b.cur_wave.depth[w] == 0u) {
                        c[w] = make_test_cands(3u, 301u, 0.52f, 302u, 0.36f, 303u, 0.05f, 0.37f, 0.95f);
                    } else {
                        uint32_t tb = tok_gen++;
                        c[w] = make_test_cands(3u, tb, 0.90f, tb + 50u, 0.05f, tb + 100u, 0.02f, 2.89f, 0.35f);
                    }
                }
                malm_mtp_tree_step_wave(&b, c, 0u);
            }
            MalmMtpTreeFinal tr;
            malm_mtp_tree_finalize(&b, &tr);
            assert_valid_mtp_tree(&tr, 8u, 6u);
            assert(tr.is_branched == 1u);
            assert(tr.N == 8u);
            assert(saw_b2_wave >= 2u);
            assert(b.n_waves <= 4u); // 8 nodes drafted in <= 4 waves via B=2 batching!
        }

        // 1c. Mid-chain branching (d=0 high conf, d=1 uncertain 0.50/0.38, d=2+ confident)
        {
            MalmMtpTreeBuilder b;
            malm_mtp_tree_init(&b, 100u, 8u, 6u, NULL);
            uint32_t tok_gen = 500u;
            while (b.cur_wave.count > 0u) {
                uint32_t wc = b.cur_wave.count;
                MalmMtpNodeCands c[3];
                for (uint32_t w = 0u; w < wc; ++w) {
                    if (b.cur_wave.depth[w] == 1u) {
                        c[w] = make_test_cands(3u, 510u, 0.50f, 511u, 0.38f, 512u, 0.05f, 0.27f, 0.98f);
                    } else {
                        uint32_t tb = tok_gen++;
                        c[w] = make_test_cands(3u, tb, 0.92f, tb + 50u, 0.04f, tb + 100u, 0.01f, 3.1f, 0.30f);
                    }
                }
                malm_mtp_tree_step_wave(&b, c, 0u);
            }
            MalmMtpTreeFinal tr;
            malm_mtp_tree_finalize(&b, &tr);
            assert_valid_mtp_tree(&tr, 8u, 6u);
            assert(tr.is_branched == 1u);
            assert(tr.parent[1] == 0 && tr.parent[2] == 1);
            assert(tr.N >= 6u && tr.N <= 8u);
        }

        // 1d. 3-way high-entropy root tie (0.36 / 0.32 / 0.24, H=1.32) -> 3 depth-1 children!
        {
            MalmMtpTreeBuilder b;
            malm_mtp_tree_init(&b, 100u, 8u, 6u, NULL);
            uint32_t tok_gen = 700u;
            uint32_t saw_b3_wave = 0u;
            while (b.cur_wave.count > 0u) {
                uint32_t wc = b.cur_wave.count;
                if (wc == 3u) saw_b3_wave++;
                MalmMtpNodeCands c[3];
                for (uint32_t w = 0u; w < wc; ++w) {
                    if (b.cur_wave.depth[w] == 0u) {
                        c[w] = make_test_cands(3u, 701u, 0.36f, 702u, 0.32f, 703u, 0.24f, 0.12f, 1.32f);
                    } else {
                        uint32_t tb = tok_gen++;
                        c[w] = make_test_cands(3u, tb, 0.88f, tb + 50u, 0.06f, tb + 100u, 0.02f, 2.7f, 0.40f);
                    }
                }
                malm_mtp_tree_step_wave(&b, c, 0u);
            }
            MalmMtpTreeFinal tr;
            malm_mtp_tree_finalize(&b, &tr);
            assert_valid_mtp_tree(&tr, 8u, 6u);
            assert(tr.is_branched == 1u);
            assert(saw_b3_wave >= 1u);
            uint32_t root_kids = 0u;
            for (uint32_t i = 1u; i < tr.N; ++i) if (tr.parent[i] == 0) root_kids++;
            assert(root_kids == 3u);
        }

        // 1e. Diffuse high-entropy noise (0.16 / 0.14 / 0.12) -> cost-optimal early stop (1 wave)!
        {
            MalmMtpTreeBuilder b;
            malm_mtp_tree_init(&b, 100u, 8u, 6u, NULL);
            while (b.cur_wave.count > 0u) {
                MalmMtpNodeCands c[3];
                for (uint32_t w = 0u; w < b.cur_wave.count; ++w) {
                    c[w] = make_test_cands(3u, 801u + w, 0.16f, 811u + w, 0.14f, 821u + w, 0.12f, 0.13f, 2.80f);
                }
                malm_mtp_tree_step_wave(&b, c, 0u);
            }
            MalmMtpTreeFinal tr;
            malm_mtp_tree_finalize(&b, &tr);
            assert_valid_mtp_tree(&tr, 8u, 6u);
            assert(b.n_waves == 1u && tr.N <= 3u);
        }

        // 1f. EOS stop token at depth 1 is never expanded!
        {
            MalmMtpTreeBuilder b;
            malm_mtp_tree_init(&b, 100u, 8u, 6u, NULL);
            MalmMtpNodeCands c0 = make_test_cands(2u, MALM_MTP_TREE_TOK_EOS, 0.95f, 99u, 0.03f, 0u, 0.0f, 3.4f, 0.2f);
            uint32_t nw = malm_mtp_tree_step_wave(&b, &c0, 0u);
            assert(nw == 0u);
            MalmMtpTreeFinal tr;
            malm_mtp_tree_finalize(&b, &tr);
            assert_valid_mtp_tree(&tr, 8u, 6u);
            assert(tr.N == 2u && tr.tokens[1] == MALM_MTP_TREE_TOK_EOS);
        }

        // 1g. Greedy NEON top-32 extraction with narrow-vocab special token remap
        {
            const uint32_t V = MALM_MTP_TREE_NARROW_VOCAB;
            float *logits = (float *)malloc((size_t)V * sizeof(float));
            assert(logits);
            for (uint32_t i = 0u; i < V; ++i) logits[i] = -10.0f + 0.00001f * (float)(i & 255u);
            logits[42u]    = 8.50f; // rank 1 (regular)
            logits[81966u] = 8.10f; // rank 2 (maps to 248000 + 46 = 248046 EOS!)
            logits[12345u] = 7.20f; // rank 3 (regular)
            MalmMtpNodeCands gc;
            malm_mtp_tree_extract_greedy_cands(logits, V, MALM_MTP_TREE_NARROW_BASE, MALM_MTP_TREE_NARROW_SPEC, &gc);
            assert(gc.n_cands == 3u);
            assert(gc.tok[0] == 42u);
            assert(gc.tok[1] == MALM_MTP_TREE_TOK_EOS);
            assert(gc.tok[2] == 12345u);
            assert(fabsf(gc.margin12 - 0.40f) < 1e-4f);
            float e0 = 1.0f, e1 = expf(-0.40f), e2 = expf(-1.30f);
            float es = e0 + e1 + e2;
            assert(fabsf(gc.prob[0] - e0 / es) < 1e-3f);
            assert(fabsf(gc.prob[1] - e1 / es) < 1e-3f);
            assert(gc.entropy > 0.7f && gc.entropy < 1.2f);
            free(logits);
        }
    }

    // ------------------------------------------------------------------------
    // 2. Batched blk.40 GPU Kernel Parity (B=2..3 vs B=1 reference)
    // ------------------------------------------------------------------------
    {
        __block uint32_t seed = 0x7051A311u;

        // 2a. Batched Q5_K MoE (moe_fused_gate_up_swiglu_q5_k + moe_down_sum_q5_k) B=2, 3 vs B=1
        {
            id<MTLComputePipelineState> p_gu = make_pso(e->device, e->lib, @"moe_fused_gate_up_swiglu_q5_k");
            id<MTLComputePipelineState> p_dn = make_pso(e->device, e->lib, @"moe_down_sum_q5_k");
            assert(p_gu && p_dn);

            const uint32_t n_exp = 16u;
            const size_t blk_sz = 176ULL; // sizeof(block_q5_K)
            const size_t exp_gu_bytes = (size_t)n_exp * 512ULL * 8ULL * blk_sz;   // 11.5 MiB
            const size_t exp_dn_bytes = (size_t)n_exp * 2048ULL * 2ULL * blk_sz;  // 11.5 MiB
            id<MTLBuffer> Wg = alloc_shared(e->device, exp_gu_bytes);
            id<MTLBuffer> Wu = alloc_shared(e->device, exp_gu_bytes);
            id<MTLBuffer> Wd = alloc_shared(e->device, exp_dn_bytes);
            id<MTLBuffer> X  = alloc_shared(e->device, 3ULL * 2048ULL * sizeof(float));
            id<MTLBuffer> tids = alloc_shared(e->device, 3ULL * 8ULL * sizeof(uint32_t));
            id<MTLBuffer> tw   = alloc_shared(e->device, 3ULL * 8ULL * sizeof(float));
            id<MTLBuffer> h_ref = alloc_shared(e->device, 3ULL * 8ULL * 512ULL * sizeof(float));
            id<MTLBuffer> h_bat = alloc_shared(e->device, 3ULL * 8ULL * 512ULL * sizeof(float));
            id<MTLBuffer> y_ref = alloc_shared(e->device, 3ULL * 2048ULL * sizeof(float));
            id<MTLBuffer> y_bat = alloc_shared(e->device, 3ULL * 2048ULL * sizeof(float));
            assert(Wg && Wu && Wd && X && tids && tw && h_ref && h_bat && y_ref && y_bat);

            void (^fill_q5k)(id<MTLBuffer>, size_t) = ^(id<MTLBuffer> buf, size_t n_blks) {
                uint8_t *p = (uint8_t *)buf.contents;
                for (size_t ib = 0; ib < n_blks; ++ib) {
                    uint8_t *blk = p + ib * blk_sz;
                    __fp16 d = (__fp16)st_randf(&seed, 0.0005f, 0.002f);
                    __fp16 dm = (__fp16)st_randf(&seed, 0.0002f, 0.001f);
                    memcpy(blk + 0, &d, 2);
                    memcpy(blk + 2, &dm, 2);
                    for (int k = 4; k < 176; ++k) blk[k] = (uint8_t)(st_rng(&seed) & 0xFFu);
                }
            };
            fill_q5k(Wg, exp_gu_bytes / blk_sz);
            fill_q5k(Wu, exp_gu_bytes / blk_sz);
            fill_q5k(Wd, exp_dn_bytes / blk_sz);
            for (size_t i = 0; i < 3ULL * 2048ULL; ++i) ((float *)X.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
            for (uint32_t bi = 0u; bi < 3u; ++bi) {
                float wsum = 0.0f;
                for (uint32_t s = 0u; s < 8u; ++s) {
                    // Intentionally overlap half the experts across siblings!
                    ((uint32_t *)tids.contents)[bi * 8u + s] = (s < 4u) ? (s * 2u) : ((bi * 3u + s) % n_exp);
                    float w = st_randf(&seed, 0.05f, 0.25f);
                    ((float *)tw.contents)[bi * 8u + s] = w;
                    wsum += w;
                }
                for (uint32_t s = 0u; s < 8u; ++s) ((float *)tw.contents)[bi * 8u + s] /= wsum;
            }

            // Reference: B=1 per row
            for (uint32_t bi = 0u; bi < 3u; ++bi) {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_gu];
                [enc setBuffer:Wg   offset:0 atIndex:0];
                [enc setBuffer:Wu   offset:0 atIndex:1];
                [enc setBuffer:X    offset:(uint64_t)bi * 2048ULL * 4ULL atIndex:2];
                [enc setBuffer:tids offset:(uint64_t)bi * 8ULL * 4ULL atIndex:3];
                [enc setBuffer:h_ref offset:(uint64_t)bi * 8ULL * 512ULL * 4ULL atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                [enc setComputePipelineState:p_dn];
                [enc setBuffer:Wd   offset:0 atIndex:0];
                [enc setBuffer:h_ref offset:(uint64_t)bi * 8ULL * 512ULL * 4ULL atIndex:1];
                [enc setBuffer:tids offset:(uint64_t)bi * 8ULL * 4ULL atIndex:2];
                [enc setBuffer:tw   offset:(uint64_t)bi * 8ULL * 4ULL atIndex:3];
                [enc setBuffer:y_ref offset:(uint64_t)bi * 2048ULL * 4ULL atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                finish(cb, enc);
            }

            // Batched B=2 and B=3
            for (uint32_t B = 2u; B <= 3u; ++B) {
                memset(h_bat.contents, 0, h_bat.length);
                memset(y_bat.contents, 0, y_bat.length);
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_gu];
                [enc setBuffer:Wg offset:0 atIndex:0]; [enc setBuffer:Wu offset:0 atIndex:1];
                [enc setBuffer:X  offset:0 atIndex:2]; [enc setBuffer:tids offset:0 atIndex:3];
                [enc setBuffer:h_bat offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256u, 8u, B) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                [enc setComputePipelineState:p_dn];
                [enc setBuffer:Wd offset:0 atIndex:0]; [enc setBuffer:h_bat offset:0 atIndex:1];
                [enc setBuffer:tids offset:0 atIndex:2]; [enc setBuffer:tw offset:0 atIndex:3];
                [enc setBuffer:y_bat offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256u, B, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                finish(cb, enc);
                assert_close("moe_q5k_h", (const float *)h_ref.contents, (const float *)h_bat.contents, (size_t)B * 8u * 512u, 1e-5f);
                assert_close("moe_q5k_y", (const float *)y_ref.contents, (const float *)y_bat.contents, (size_t)B * 2048u, 1e-5f);
            }
        }

        // 2b. Batched Q4_0 narrow LM head (M=82240, n_base=81920 -> spec_base=248000) B=2..3 vs gemv_q4_0_soa B=1
        {
            id<MTLComputePipelineState> p_q4_v1 = make_pso(e->device, e->lib, @"gemv_q4_0_soa");
            id<MTLComputePipelineState> p_q4_bn = make_pso(e->device, e->lib, @"df2_lm_head_narrow_q4_0_b8_fast");
            assert(p_q4_v1 && p_q4_bn);

            const uint32_t M = MALM_MTP_TREE_NARROW_VOCAB;
            const uint32_t n_base = MALM_MTP_TREE_NARROW_BASE;
            const uint32_t spec_base = MALM_MTP_TREE_NARROW_SPEC;
            id<MTLBuffer> Wqs = alloc_shared(e->device, (size_t)MALM_FULL_VOCAB * 64ULL * 16ULL);
            id<MTLBuffer> Wsc = alloc_shared(e->device, (size_t)MALM_FULL_VOCAB * 64ULL * sizeof(__fp16));
            id<MTLBuffer> X   = alloc_shared(e->device, 3ULL * 2048ULL * sizeof(float));
            id<MTLBuffer> Yr  = alloc_shared(e->device, 3ULL * (size_t)M * sizeof(float));
            id<MTLBuffer> Yb  = alloc_shared(e->device, 3ULL * (size_t)M * sizeof(float));
            assert(Wqs && Wsc && X && Yr && Yb);

            for (size_t i = 0; i < 3ULL * 2048ULL; ++i) ((float *)X.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
            uint32_t *qp = (uint32_t *)Wqs.contents;
            __fp16   *sp = (__fp16 *)Wsc.contents;
            // Populate sample rows across regular range [0..81919] and special range [248000..248319]
            for (uint32_t r = 0u; r < 512u; ++r) {
                uint32_t rr = (r < 256u) ? (r * 319u) : (spec_base + (r - 256u));
                for (uint32_t b = 0u; b < 64u; ++b) {
                    sp[(size_t)rr * 64u + b] = (__fp16)st_randf(&seed, 0.001f, 0.01f);
                    for (uint32_t w = 0u; w < 4u; ++w) qp[((size_t)rr * 64u + b) * 4u + w] = st_rng(&seed);
                }
            }
            for (uint32_t bi = 0u; bi < 3u; ++bi) {
                uint32_t dims[4] = { 2048u, M, n_base, spec_base };
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_q4_v1];
                [enc setBuffer:Wqs offset:0 atIndex:0]; [enc setBuffer:Wsc offset:0 atIndex:1];
                [enc setBuffer:X   offset:(uint64_t)bi * 2048ULL * 4ULL atIndex:2];
                [enc setBuffer:Yr  offset:(uint64_t)bi * (size_t)M * 4ULL atIndex:3];
                [enc setBytes:dims length:sizeof(dims) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                finish(cb, enc);
            }
            for (uint32_t B = 2u; B <= 3u; ++B) {
                uint32_t dims[4] = { 2048u, M, B, n_base };
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_q4_bn];
                [enc setBuffer:Wqs offset:0 atIndex:0]; [enc setBuffer:Wsc offset:0 atIndex:1];
                [enc setBuffer:X   offset:0 atIndex:2]; [enc setBuffer:Yb  offset:0 atIndex:3];
                [enc setBytes:dims length:sizeof(dims) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((M + 31u) / 32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                finish(cb, enc);
                assert_close("q4_narrow_lm", (const float *)Yr.contents, (const float *)Yb.contents, (size_t)B * M, 3e-3f);
            }
        }

        // 2c. Wavefront kv_off > 0 tree QK-norm/RoPE/KV-store + tree causal & sparse (pos0%4 != 0!)
        {
            const uint32_t pos0_dense  = 130u;
            const uint32_t pos0_sparse = 4094u; // NOT divisible by 4! Exercises params.w=1 tree-prefix mode!
            id<MTLBuffer> bQf = alloc_shared(e->device, 4ULL * 8192ULL * sizeof(float));
            id<MTLBuffer> bKr = alloc_shared(e->device, 4ULL * 512ULL * sizeof(float));
            id<MTLBuffer> bVr = alloc_shared(e->device, 4ULL * 512ULL * sizeof(float));
            id<MTLBuffer> bWq = alloc_shared(e->device, 256ULL * sizeof(float));
            id<MTLBuffer> bWk = alloc_shared(e->device, 256ULL * sizeof(float));
            id<MTLBuffer> bQ_w = alloc_shared(e->device, 4ULL * 4096ULL * sizeof(float));
            id<MTLBuffer> bG_w = alloc_shared(e->device, 4ULL * 4096ULL * sizeof(float));
            id<MTLBuffer> bO_w = alloc_shared(e->device, 4ULL * 4096ULL * sizeof(float));
            for (size_t i = 0; i < 4ULL * 8192ULL; ++i) ((float *)bQf.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
            for (size_t i = 0; i < 4ULL * 512ULL; ++i) {
                ((float *)bKr.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
                ((float *)bVr.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
            }
            for (uint32_t i = 0u; i < 256u; ++i) {
                ((float *)bWq.contents)[i] = st_randf(&seed, 0.8f, 1.2f);
                ((float *)bWk.contents)[i] = st_randf(&seed, 0.8f, 1.2f);
            }

            // Copy k_q8/v_q8 into private scratch so we don't mutate shared test buffers
            id<MTLBuffer> tk_q = alloc_shared(e->device, k_q8.length);
            id<MTLBuffer> tv_q = alloc_shared(e->device, v_q8.length);
            id<MTLBuffer> tk_s = alloc_shared(e->device, k_sc.length);
            id<MTLBuffer> tv_s = alloc_shared(e->device, v_sc.length);
            memcpy(tk_q.contents, k_q8.contents, k_q8.length);
            memcpy(tv_q.contents, v_q8.contents, v_q8.length);
            memcpy(tk_s.contents, k_sc.contents, k_sc.length);
            memcpy(tv_s.contents, v_sc.contents, v_sc.length);

            // Simulate Wave 0 (kv_off=0, B=1, depth=0), Wave 1 (kv_off=1, B=2, depth={1,1}), Wave 2 (kv_off=3, B=2, depth={2,2})
            const uint32_t test_pos0s[2] = { pos0_dense, pos0_sparse };
            for (int pi = 0; pi < 2; ++pi) {
                uint32_t p0 = test_pos0s[pi];
                // Wave 0 at p0 + 0 (depth 0)
                MalmTreeMeta tm0; memset(&tm0, 0, sizeof(tm0));
                tm0.B = 1u; tm0.pos0 = p0; tm0.kv_off = 0u; tm0.depth[0] = 0u;
                // Wave 1 at kv_off=1 (slots p0+1, p0+2; BOTH depth 1 -> RoPE p0+1!)
                MalmTreeMeta tm1; memset(&tm1, 0, sizeof(tm1));
                tm1.B = 2u; tm1.pos0 = p0; tm1.kv_off = 1u; tm1.depth[0] = 1u; tm1.depth[1] = 1u;
                // Wave 2 at kv_off=3 (slots p0+3, p0+4; BOTH depth 2 -> RoPE p0+2!)
                MalmTreeMeta tm2; memset(&tm2, 0, sizeof(tm2));
                tm2.B = 2u; tm2.pos0 = p0; tm2.kv_off = 3u; tm2.depth[0] = 2u; tm2.depth[1] = 2u;

                // Attention meta for Wave 2: total_kv_slots = 5, node 3 has parent 1 (mask 0x0B), node 4 has parent 2 (mask 0x15)
                MalmTreeMeta tm2_attn; memset(&tm2_attn, 0, sizeof(tm2_attn));
                tm2_attn.B = 5u; tm2_attn.pos0 = p0;
                tm2_attn.anc_mask[0] = (1u << 0) | (1u << 1) | (1u << 3);
                tm2_attn.anc_mask[1] = (1u << 0) | (1u << 2) | (1u << 4);

                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:e->p_qsa_qknorm_rope_tree_q8];
                [enc setBuffer:bQf offset:0 atIndex:0]; [enc setBuffer:bKr offset:0 atIndex:1]; [enc setBuffer:bVr offset:0 atIndex:2];
                [enc setBuffer:bWq offset:0 atIndex:3]; [enc setBuffer:bWk offset:0 atIndex:4];
                [enc setBuffer:bQ_w offset:0 atIndex:5]; [enc setBuffer:bG_w offset:0 atIndex:6];
                [enc setBuffer:tk_q offset:0 atIndex:7]; [enc setBuffer:tv_q offset:0 atIndex:8];
                [enc setBuffer:tk_s offset:0 atIndex:9]; [enc setBuffer:tv_s offset:0 atIndex:10];
                [enc setBytes:&tm0 length:sizeof(tm0) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(5u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc setBytes:&tm1 length:sizeof(tm1) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(5u, 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc setBytes:&tm2 length:sizeof(tm2) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(5u, 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                if (pi == 0) {
                    [enc setComputePipelineState:e->p_qsa_attn_tree_causal_q8];
                    [enc setBuffer:bQ_w offset:0 atIndex:0]; [enc setBuffer:bG_w offset:0 atIndex:1];
                    [enc setBuffer:tk_q offset:0 atIndex:2]; [enc setBuffer:tv_q offset:0 atIndex:3];
                    [enc setBuffer:tk_s offset:0 atIndex:4]; [enc setBuffer:tv_s offset:0 atIndex:5];
                    [enc setBuffer:bO_w offset:0 atIndex:6]; [enc setBytes:&tm2_attn length:sizeof(tm2_attn) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(16u, 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                } else {
                    // Sparse tree-prefix indexer (params.w=1) at pos0=4094 (NOT divisible by 4!)
                    uint32_t max_b = e->max_ctx >> 2;
                    uint32_t n_vis_max = p0 >> 2;
                    uint32_t iparams[4] = { p0 - 1u, max_b, 2u, 1u };
                    [enc setComputePipelineState:e->p_qsa_idx_score];
                    [enc setBuffer:e->b_idx_q_rot offset:0 atIndex:0];
                    [enc setBuffer:e->b_idx_k_pool_cache offset:0 atIndex:1];
                    [enc setBuffer:e->b_idx_scores offset:0 atIndex:2];
                    [enc setBytes:iparams length:sizeof(iparams) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n_vis_max + 7u) / 8u, 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                    [enc setComputePipelineState:e->p_qsa_idx_topk512];
                    [enc setBuffer:e->b_idx_scores offset:0 atIndex:0];
                    [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:1];
                    [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:2];
                    [enc setBytes:iparams length:sizeof(iparams) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(2u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                    [enc setComputePipelineState:e->p_qsa_attn_tree_sparse_gqa8_q8];
                    [enc setBuffer:bQ_w offset:0 atIndex:0]; [enc setBuffer:bG_w offset:0 atIndex:1];
                    [enc setBuffer:tk_q offset:0 atIndex:2]; [enc setBuffer:tv_q offset:0 atIndex:3];
                    [enc setBuffer:tk_s offset:0 atIndex:4]; [enc setBuffer:tv_s offset:0 atIndex:5];
                    [enc setBuffer:e->b_idx_sel_pos offset:0 atIndex:6]; [enc setBuffer:e->b_idx_sel_len offset:0 atIndex:7];
                    [enc setBuffer:bO_w offset:0 atIndex:8]; [enc setBytes:&tm2_attn length:sizeof(tm2_attn) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(2u, 2u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
                finish(cb, enc);

                // Verify BOTH wave-2 rows against exact CPU Q8_0 reference!
                for (uint32_t bi = 0u; bi < 2u; ++bi) {
                    uint32_t plist[MALM_QSA_MAX_SEL + 8u];
                    uint32_t pn = 0u;
                    if (pi == 0) {
                        for (uint32_t t = 0u; t < p0; ++t) plist[pn++] = t;
                    } else {
                        const uint32_t *sp = (const uint32_t *)e->b_idx_sel_pos.contents + bi * MALM_QSA_MAX_SEL;
                        uint32_t sl = ((const uint32_t *)e->b_idx_sel_len.contents)[bi];
                        // Every selected prefix position MUST be strictly < pos0 (no unpooled block 1023!)
                        for (uint32_t k = 0u; k < sl; ++k) {
                            assert(sp[k] < p0);
                            plist[pn++] = sp[k];
                        }
                        // Unpooled prefix tail {4092, 4093} MUST be present!
                        assert(sl == 2050u && sp[2048] == 4092u && sp[2049] == 4093u);
                    }
                    for (uint32_t j = 0u; j < tm2_attn.B; ++j) {
                        if ((tm2_attn.anc_mask[bi] >> j) & 1u) plist[pn++] = p0 + j;
                    }
                    float cpu_row[4096];
                    cpu_qsa_attn_row_q8(
                        (const float *)bQ_w.contents + bi * 4096u,
                        (const float *)bG_w.contents + bi * 4096u,
                        (const int8_t *)tk_q.contents, (const int8_t *)tv_q.contents,
                        (const __fp16 *)tk_s.contents, (const __fp16 *)tv_s.contents,
                        plist, pn, cpu_row);
                    assert_close("mtp_wave_qsa", cpu_row, (const float *)bO_w.contents + bi * 4096u, 4096u, 1e-3f);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. Exact Tree Compaction & GDN / QSA / PLE State Rollback Across EVERY Branch Path!
    // ------------------------------------------------------------------------
    {
        id<MTLComputePipelineState> p_ple_tree = make_pso(e->device, e->lib, @"ple_dilated_conv_inject_tree");
        id<MTLComputePipelineState> p_ple_adv  = make_pso(e->device, e->lib, @"ple_hist_advance_path");
        id<MTLComputePipelineState> p_gdn_ct   = make_pso(e->device, e->lib, @"gdn_conv1d_silu_tree");
        id<MTLComputePipelineState> p_gdn_adv  = make_pso(e->device, e->lib, @"gdn_conv1d_advance_path_all30");
        id<MTLComputePipelineState> p_gdn_rt   = make_pso(e->device, e->lib, @"gdn_recurrence_tree_bf16");
        assert(p_ple_tree && p_ple_adv && p_gdn_ct && p_gdn_adv && p_gdn_rt);

        // 8-node branched tree:
        //   0 -> 1 -> 2 -> 3  (primary spine)
        //        1 -> 4       (branch A side leaf at depth 2)
        //   0 -> 5 -> 6 -> 7  (branch B deep path)
        MalmMtpTreeBuilder rb;
        malm_mtp_tree_init(&rb, 10u, 8u, 6u, NULL);
        // Manually build exact 8-node tree through builder + finalize so gdn_save/restore are exact
        rb.n_nodes = 8u;
        const int32_t  r_par[8] = { -1, 0, 1, 2, 1, 0, 5, 6 };
        const uint32_t r_dep[8] = {  0, 1, 2, 3, 2, 1, 2, 3 };
        const uint32_t r_rnk[8] = {  0, 0, 0, 0, 1, 1, 0, 0 };
        for (uint32_t i = 0u; i < 8u; ++i) {
            rb.nodes[i].tok = 10u + i;
            rb.nodes[i].parent = r_par[i];
            rb.nodes[i].depth = r_dep[i];
            rb.nodes[i].branch_rank = r_rnk[i];
        }
        MalmMtpTreeFinal tr;
        malm_mtp_tree_finalize(&rb, &tr);
        assert_valid_mtp_tree(&tr, 8u, 6u);
        assert(tr.N == 8u && tr.is_branched == 1u && tr.n_branch_pts == 2u);

        const uint32_t c_ctx = 64u, c_pos0 = 12u;
        uint32_t seed = 0x51C0FFEEu;

        // Allocate synthetic tree-verify buffers (10 QSA layers, 30 GDN layers for cstate/tape, 1 GDN S layer)
        id<MTLBuffer> b_qkvz_all = alloc_shared(e->device, 30ULL * 8ULL * 12288ULL * sizeof(float));
        id<MTLBuffer> b_conv_all = alloc_shared(e->device, 30ULL * 8ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> b_ba_all   = alloc_shared(e->device, 30ULL * 8ULL * 64ULL * sizeof(float));
        id<MTLBuffer> b_cs_all   = alloc_shared(e->device, 30ULL * 3ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> b_wc       = alloc_shared(e->device, 4ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> b_a        = alloc_shared(e->device, 32ULL * sizeof(float));
        id<MTLBuffer> b_dt       = alloc_shared(e->device, 32ULL * sizeof(float));
        id<MTLBuffer> b_S        = alloc_shared(e->device, 32ULL * 128ULL * 128ULL * sizeof(uint16_t));
        id<MTLBuffer> b_o        = alloc_shared(e->device, 8ULL * 4096ULL * sizeof(float));
        id<MTLBuffer> b_ple_R    = alloc_shared(e->device, 8ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> b_ple_G    = alloc_shared(e->device, 8ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> b_ple_Gh   = alloc_shared(e->device, 8ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> b_ple_h    = alloc_shared(e->device, 9ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> b_ple_wc   = alloc_shared(e->device, 4ULL * 8192ULL * sizeof(__fp16));
        id<MTLBuffer> b_K_all    = alloc_shared(e->device, 10ULL * c_ctx * 512ULL);
        id<MTLBuffer> b_V_all    = alloc_shared(e->device, 10ULL * c_ctx * 512ULL);
        id<MTLBuffer> b_Ks_all   = alloc_shared(e->device, 10ULL * c_ctx * 16ULL * sizeof(__fp16));
        id<MTLBuffer> b_Vs_all   = alloc_shared(e->device, 10ULL * c_ctx * 16ULL * sizeof(__fp16));
        id<MTLBuffer> b_ik_all   = alloc_shared(e->device, 10ULL * MALM_IDX_RAW_RING * 128ULL * sizeof(float));
        id<MTLBuffer> b_df_tap   = alloc_shared(e->device, 8ULL * 10240ULL * sizeof(float));
        id<MTLBuffer> b_Qf       = alloc_shared(e->device, 8ULL * 8192ULL * sizeof(float));
        id<MTLBuffer> b_Kr       = alloc_shared(e->device, 8ULL * 512ULL * sizeof(float));
        id<MTLBuffer> b_Vr       = alloc_shared(e->device, 8ULL * 512ULL * sizeof(float));
        id<MTLBuffer> b_Wq       = alloc_shared(e->device, 256ULL * sizeof(float));
        id<MTLBuffer> b_Wk       = alloc_shared(e->device, 256ULL * sizeof(float));
        id<MTLBuffer> b_Qo       = alloc_shared(e->device, 8ULL * 4096ULL * sizeof(float));
        id<MTLBuffer> b_Go       = alloc_shared(e->device, 8ULL * 4096ULL * sizeof(float));
        id<MTLBuffer> b_dum      = alloc_shared(e->device, 256ULL);
        // Follow-up token buffers (1 step after rollback!)
        id<MTLBuffer> b_next_qkvz = alloc_shared(e->device, 12288ULL * sizeof(float));
        id<MTLBuffer> b_next_conv = alloc_shared(e->device, 8192ULL * sizeof(float));
        id<MTLBuffer> b_next_ba   = alloc_shared(e->device, 64ULL * sizeof(float));
        id<MTLBuffer> b_next_o    = alloc_shared(e->device, 4096ULL * sizeof(float));

        for (size_t i = 0; i < 8ULL * 12288ULL; ++i) ((float *)b_qkvz_all.contents)[i] = st_randf(&seed, -0.4f, 0.4f);
        for (size_t i = 0; i < 8ULL * 64ULL; ++i)    ((float *)b_ba_all.contents)[i]   = st_randf(&seed, -0.4f, 0.4f);
        for (size_t i = 0; i < 4ULL * 8192ULL; ++i)  ((float *)b_wc.contents)[i]       = st_randf(&seed, -0.3f, 0.3f);
        for (uint32_t i = 0u; i < 32u; ++i) {
            ((float *)b_a.contents)[i]  = -expf(st_randf(&seed, -1.5f, -0.5f));
            ((float *)b_dt.contents)[i] = st_randf(&seed, -0.2f, 0.2f);
        }
        for (size_t i = 0; i < 8ULL * 8192ULL; ++i) {
            ((float *)b_ple_G.contents)[i]  = st_randf(&seed, -0.3f, 0.3f);
            ((float *)b_ple_Gh.contents)[i] = st_randf(&seed, -0.3f, 0.3f);
        }
        for (size_t i = 0; i < 4ULL * 8192ULL; ++i) ((__fp16 *)b_ple_wc.contents)[i] = (__fp16)st_randf(&seed, -0.2f, 0.2f);
        for (size_t i = 0; i < 8ULL * 8192ULL; ++i) ((float *)b_Qf.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
        for (size_t i = 0; i < 8ULL * 512ULL; ++i) {
            ((float *)b_Kr.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
            ((float *)b_Vr.contents)[i] = st_randf(&seed, -0.5f, 0.5f);
        }
        for (uint32_t i = 0u; i < 256u; ++i) {
            ((float *)b_Wq.contents)[i] = st_randf(&seed, 0.8f, 1.2f);
            ((float *)b_Wk.contents)[i] = st_randf(&seed, 0.8f, 1.2f);
        }
        for (size_t i = 0; i < 12288ULL; ++i) ((float *)b_next_qkvz.contents)[i] = st_randf(&seed, -0.4f, 0.4f);
        for (size_t i = 0; i < 64ULL; ++i)    ((float *)b_next_ba.contents)[i]   = st_randf(&seed, -0.4f, 0.4f);

        const size_t nS = 32ULL * 128ULL * 128ULL;
        uint16_t *S_init = (uint16_t *)malloc(nS * sizeof(uint16_t));
        float *cs_init   = (float *)malloc(3ULL * 8192ULL * sizeof(float));
        float *ple_init  = (float *)malloc(9ULL * 8192ULL * sizeof(float));
        assert(S_init && cs_init && ple_init);
        for (size_t i = 0; i < nS; ++i) S_init[i] = f32_to_bf16_rne(st_randf(&seed, -0.05f, 0.05f));
        for (size_t i = 0; i < 3ULL * 8192ULL; ++i) cs_init[i] = st_randf(&seed, -0.25f, 0.25f);
        for (size_t i = 0; i < 9ULL * 8192ULL; ++i) ple_init[i] = st_randf(&seed, -0.25f, 0.25f);

        // 5 winning paths covering EVERY topology class:
        //   0: root only [0]
        //   1: primary spine deep leaf [0, 1, 2, 3]
        //   2: branch A side leaf [0, 1, 4] (need_compact=1)
        //   3: branch B shallow [0, 5] (need_compact=1)
        //   4: branch B deep leaf [0, 5, 6, 7] (need_compact=1, also tests df2-shed compact_tgs=40!)
        const uint32_t paths[5][4] = {
            { 0u, 0u, 0u, 0u },
            { 0u, 1u, 2u, 3u },
            { 0u, 1u, 4u, 0u },
            { 0u, 5u, 0u, 0u },
            { 0u, 5u, 6u, 7u }
        };
        const uint32_t path_lens[5] = { 1u, 4u, 3u, 2u, 4u };

        MalmTreeMeta tm;
        memset(&tm, 0, sizeof(tm));
        tm.B = 8u; tm.pos0 = c_pos0; tm.pend_B = 0u; tm.kv_off = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            tm.parent[i]      = tr.parent[i];
            tm.depth[i]       = tr.depth[i];
            tm.anc_mask[i]    = tr.anc_mask[i];
            tm.gdn_restore[i] = tr.gdn_restore[i];
            tm.gdn_save[i]    = tr.gdn_save[i];
        }

        for (int pi = 0; pi < 5; ++pi) {
            uint32_t n_emit = path_lens[pi];
            // Reset initial states
            memcpy(b_S.contents, S_init, nS * sizeof(uint16_t));
            memset(b_cs_all.contents, 0, b_cs_all.length);
            memcpy(b_cs_all.contents, cs_init, 3ULL * 8192ULL * sizeof(float));
            memcpy(b_ple_h.contents, ple_init, 9ULL * 8192ULL * sizeof(float));
            memset(b_ple_R.contents, 0, b_ple_R.length);
            memset(b_K_all.contents, 0, b_K_all.length);
            memset(b_V_all.contents, 0, b_V_all.length);
            memset(b_Ks_all.contents, 0, b_Ks_all.length);
            memset(b_Vs_all.contents, 0, b_Vs_all.length);
            memset(b_ik_all.contents, 0, b_ik_all.length);
            memset(b_df_tap.contents, 0, b_df_tap.length);
            for (uint32_t node = 0u; node < 8u; ++node) {
                ((float *)b_df_tap.contents)[node * 10240u + 7u] = (float)(100u + node);
                ((float *)b_ik_all.contents)[((c_pos0 + node) & 2047u) * 128u + 3u] = (float)(200u + node);
            }

            // A. Run full 8-node tree verify (non-mutating on S, cstate, ple_hist!)
            {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setComputePipelineState:p_ple_tree];
                [enc setBuffer:b_ple_R offset:0 atIndex:0]; [enc setBuffer:b_ple_G offset:0 atIndex:1];
                [enc setBuffer:b_ple_Gh offset:0 atIndex:2]; [enc setBuffer:b_ple_h offset:0 atIndex:3];
                [enc setBuffer:b_ple_wc offset:0 atIndex:4]; [enc setBytes:&tm length:sizeof(tm) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(8192u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                [enc setComputePipelineState:p_gdn_ct];
                [enc setBuffer:b_qkvz_all offset:0 atIndex:0]; [enc setBuffer:b_cs_all offset:0 atIndex:1];
                [enc setBuffer:b_wc offset:0 atIndex:2]; [enc setBuffer:b_conv_all offset:0 atIndex:3];
                [enc setBytes:&tm length:sizeof(tm) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                enc_barrier(enc);

                [enc setComputePipelineState:p_gdn_rt];
                [enc setBuffer:b_conv_all offset:0 atIndex:0]; [enc setBuffer:b_ba_all offset:0 atIndex:1];
                [enc setBuffer:b_a offset:0 atIndex:2]; [enc setBuffer:b_dt offset:0 atIndex:3];
                [enc setBuffer:b_S offset:0 atIndex:4]; [enc setBuffer:b_o offset:0 atIndex:5];
                [enc setBytes:&tm length:sizeof(tm) atIndex:6];
                [enc setBuffer:b_dum offset:0 atIndex:7]; [enc setBuffer:b_dum offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(4u, 32u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                [enc setComputePipelineState:e->p_qsa_qknorm_rope_tree_q8];
                [enc setBuffer:b_Qf offset:0 atIndex:0]; [enc setBuffer:b_Kr offset:0 atIndex:1]; [enc setBuffer:b_Vr offset:0 atIndex:2];
                [enc setBuffer:b_Wq offset:0 atIndex:3]; [enc setBuffer:b_Wk offset:0 atIndex:4];
                [enc setBuffer:b_Qo offset:0 atIndex:5]; [enc setBuffer:b_Go offset:0 atIndex:6];
                [enc setBuffer:b_K_all offset:0 atIndex:7]; [enc setBuffer:b_V_all offset:0 atIndex:8];
                [enc setBuffer:b_Ks_all offset:0 atIndex:9]; [enc setBuffer:b_Vs_all offset:0 atIndex:10];
                [enc setBytes:&tm length:sizeof(tm) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(5u, 8u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                finish(cb, enc);
            }
            // Verify S, cstate, ple_hist were strictly UNMUTATED during tree verify!
            assert(memcmp(b_S.contents, S_init, nS * sizeof(uint16_t)) == 0);
            assert(memcmp(b_cs_all.contents, cs_init, 3ULL * 8192ULL * sizeof(float)) == 0);
            assert(memcmp(b_ple_h.contents, ple_init, 9ULL * 8192ULL * sizeof(float)) == 0);

            // B. Post-verify path advance + compaction along paths[pi]
            MalmTreePath tp;
            memset(&tp, 0, sizeof(tp));
            tp.n_emitted = n_emit; tp.pos0 = c_pos0; tp.max_ctx = c_ctx;
            uint32_t need_compact = 0u;
            for (uint32_t k = 0u; k < n_emit; ++k) {
                tp.win_nodes[k] = paths[pi][k];
                if (tp.win_nodes[k] != k) need_compact = 1u;
            }
            // On path 4 (branch B deep leaf), test compact_tgs=40 (df2 shed / b_df_tap == nil) too!
            uint32_t compact_tgs = (pi == 4) ? 40u : 50u;
            {
                id<MTLCommandBuffer> pcb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [penc setComputePipelineState:p_ple_adv];
                [penc setBuffer:b_ple_Gh offset:0 atIndex:0]; [penc setBuffer:b_ple_h offset:0 atIndex:1];
                [penc setBytes:&tp length:sizeof(tp) atIndex:2];
                [penc dispatchThreads:MTLSizeMake(8192u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                [penc setComputePipelineState:p_gdn_adv];
                [penc setBuffer:b_qkvz_all offset:0 atIndex:0]; [penc setBuffer:b_cs_all offset:0 atIndex:1];
                [penc setBytes:&tp length:sizeof(tp) atIndex:2];
                [penc dispatchThreadgroups:MTLSizeMake(64u, 30u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

                if (need_compact) {
                    [penc setComputePipelineState:e->p_spec_compact_tree_q8];
                    [penc setBuffer:b_K_all offset:0 atIndex:0]; [penc setBuffer:b_V_all offset:0 atIndex:1];
                    [penc setBuffer:b_Ks_all offset:0 atIndex:2]; [penc setBuffer:b_Vs_all offset:0 atIndex:3];
                    [penc setBuffer:b_ik_all offset:0 atIndex:4]; [penc setBuffer:b_conv_all offset:0 atIndex:5];
                    [penc setBuffer:b_ba_all offset:0 atIndex:6]; [penc setBuffer:(compact_tgs == 50u ? b_df_tap : b_dum) offset:0 atIndex:7];
                    [penc setBytes:&tp length:sizeof(tp) atIndex:8];
                    [penc dispatchThreadgroups:MTLSizeMake(compact_tgs, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
                finish(pcb, penc);
            }

            // C. Run 1 follow-up token folding lazy GDN tape (pend_B = n_emit) into b_S!
            {
                MalmTreeMeta tm_next;
                memset(&tm_next, 0, sizeof(tm_next));
                tm_next.B = 1u; tm_next.pos0 = c_pos0 + n_emit; tm_next.pend_B = n_emit;
                tm_next.parent[0] = -1; tm_next.depth[0] = 0u; tm_next.anc_mask[0] = 1u;
                tm_next.gdn_restore[0] = 0xFFu; tm_next.gdn_save[0] = 0xFFu;

                id<MTLCommandBuffer> fcb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> fenc = [fcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [fenc setComputePipelineState:p_gdn_ct];
                [fenc setBuffer:b_next_qkvz offset:0 atIndex:0]; [fenc setBuffer:b_cs_all offset:0 atIndex:1];
                [fenc setBuffer:b_wc offset:0 atIndex:2]; [fenc setBuffer:b_next_conv offset:0 atIndex:3];
                [fenc setBytes:&tm_next length:sizeof(tm_next) atIndex:4];
                [fenc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                enc_barrier(fenc);

                [fenc setComputePipelineState:p_gdn_rt];
                [fenc setBuffer:b_next_conv offset:0 atIndex:0]; [fenc setBuffer:b_next_ba offset:0 atIndex:1];
                [fenc setBuffer:b_a offset:0 atIndex:2]; [fenc setBuffer:b_dt offset:0 atIndex:3];
                [fenc setBuffer:b_S offset:0 atIndex:4]; [fenc setBuffer:b_next_o offset:0 atIndex:5];
                [fenc setBytes:&tm_next length:sizeof(tm_next) atIndex:6];
                [fenc setBuffer:b_conv_all offset:0 atIndex:7]; [fenc setBuffer:b_ba_all offset:0 atIndex:8];
                [fenc dispatchThreadgroups:MTLSizeMake(4u, 32u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                finish(fcb, fenc);
            }

            // D. Build exact sequential ground truth for winning path paths[pi] + follow-up token!
            id<MTLBuffer> ref_S    = alloc_shared(e->device, nS * sizeof(uint16_t));
            id<MTLBuffer> ref_cs   = alloc_shared(e->device, 3ULL * 8192ULL * sizeof(float));
            id<MTLBuffer> ref_conv = alloc_shared(e->device, 8192ULL * sizeof(float));
            id<MTLBuffer> ref_o    = alloc_shared(e->device, 4096ULL * sizeof(float));
            id<MTLBuffer> ref_K    = alloc_shared(e->device, c_ctx * 512ULL);
            id<MTLBuffer> ref_V    = alloc_shared(e->device, c_ctx * 512ULL);
            id<MTLBuffer> ref_Ks   = alloc_shared(e->device, c_ctx * 16ULL * sizeof(__fp16));
            id<MTLBuffer> ref_Vs   = alloc_shared(e->device, c_ctx * 16ULL * sizeof(__fp16));
            memcpy(ref_S.contents, S_init, nS * sizeof(uint16_t));
            memcpy(ref_cs.contents, cs_init, 3ULL * 8192ULL * sizeof(float));
            memset(ref_K.contents, 0, ref_K.length); memset(ref_V.contents, 0, ref_V.length);
            memset(ref_Ks.contents, 0, ref_Ks.length); memset(ref_Vs.contents, 0, ref_Vs.length);

            float ref_ple_h[9 * 8192];
            memcpy(ref_ple_h, ple_init, sizeof(ref_ple_h));
            for (uint32_t k = 0u; k < n_emit; ++k) {
                uint32_t node = paths[pi][k];
                memmove(ref_ple_h, ref_ple_h + 8192, 8ULL * 8192ULL * sizeof(float));
                memcpy(ref_ple_h + 8 * 8192, (const float *)b_ple_Gh.contents + node * 8192u, 8192ULL * sizeof(float));

                uint32_t step_pos = c_pos0 + k;
                id<MTLCommandBuffer> scb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> senc = [scb computeCommandEncoder];
                [senc setComputePipelineState:e->p_gdn_conv1d];
                [senc setBuffer:b_qkvz_all offset:(uint64_t)node * 12288ULL * 4ULL atIndex:0];
                [senc setBuffer:ref_cs offset:0 atIndex:1];
                [senc setBuffer:b_wc offset:0 atIndex:2];
                [senc setBuffer:ref_conv offset:0 atIndex:3];
                [senc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

                [senc setComputePipelineState:e->p_gdn_recur_bf16];
                [senc setBuffer:ref_conv offset:0 atIndex:0];
                [senc setBuffer:b_ba_all offset:(uint64_t)node * 64ULL * 4ULL atIndex:1];
                [senc setBuffer:b_a offset:0 atIndex:2]; [senc setBuffer:b_dt offset:0 atIndex:3];
                [senc setBuffer:ref_S offset:0 atIndex:4]; [senc setBuffer:ref_o offset:0 atIndex:5];
                [senc dispatchThreadgroups:MTLSizeMake(32u, 32u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

                [senc setComputePipelineState:e->p_qsa_qknorm_rope_q8];
                [senc setBuffer:b_Qf offset:(uint64_t)node * 8192ULL * 4ULL atIndex:0];
                [senc setBuffer:b_Kr offset:(uint64_t)node * 512ULL * 4ULL atIndex:1];
                [senc setBuffer:b_Vr offset:(uint64_t)node * 512ULL * 4ULL atIndex:2];
                [senc setBuffer:b_Wq offset:0 atIndex:3]; [senc setBuffer:b_Wk offset:0 atIndex:4];
                [senc setBuffer:b_Qo offset:0 atIndex:5]; [senc setBuffer:b_Go offset:0 atIndex:6];
                [senc setBuffer:ref_K offset:0 atIndex:7]; [senc setBuffer:ref_V offset:0 atIndex:8];
                [senc setBuffer:ref_Ks offset:0 atIndex:9]; [senc setBuffer:ref_Vs offset:0 atIndex:10];
                [senc setBytes:&step_pos length:sizeof(step_pos) atIndex:11];
                [senc dispatchThreadgroups:MTLSizeMake(5u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                finish(scb, senc);
            }
            // Verify rolled-back cstate BEFORE follow-up token mutates ref_cs!
            assert_close("tree_rb_gdn_cs", (const float *)ref_cs.contents, (const float *)b_cs_all.contents, 3u * 8192u, 0.0f);

            // Sequential follow-up token
            {
                id<MTLCommandBuffer> scb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> senc = [scb computeCommandEncoder];
                [senc setComputePipelineState:e->p_gdn_conv1d];
                [senc setBuffer:b_next_qkvz offset:0 atIndex:0]; [senc setBuffer:ref_cs offset:0 atIndex:1];
                [senc setBuffer:b_wc offset:0 atIndex:2]; [senc setBuffer:ref_conv offset:0 atIndex:3];
                [senc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                [senc setComputePipelineState:e->p_gdn_recur_bf16];
                [senc setBuffer:ref_conv offset:0 atIndex:0]; [senc setBuffer:b_next_ba offset:0 atIndex:1];
                [senc setBuffer:b_a offset:0 atIndex:2]; [senc setBuffer:b_dt offset:0 atIndex:3];
                [senc setBuffer:ref_S offset:0 atIndex:4]; [senc setBuffer:ref_o offset:0 atIndex:5];
                [senc dispatchThreadgroups:MTLSizeMake(32u, 32u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                finish(scb, senc);
            }

            // Compare EVERY rolled-back / compacted state!
            assert_close("tree_rb_ple_hist", ref_ple_h, (const float *)b_ple_h.contents, 9u * 8192u, 0.0f);
            assert_close("tree_rb_gdn_next", (const float *)ref_o.contents, (const float *)b_next_o.contents, 4096u, 2e-2f);
            for (uint32_t k = 0u; k < n_emit; ++k) {
                uint32_t p = c_pos0 + k;
                // Bit-exact Q8_0 KV & scales match across winning path!
                assert(memcmp((const int8_t *)b_K_all.contents + p * 512u, (const int8_t *)ref_K.contents + p * 512u, 512u) == 0);
                assert(memcmp((const int8_t *)b_V_all.contents + p * 512u, (const int8_t *)ref_V.contents + p * 512u, 512u) == 0);
                assert(memcmp((const __fp16 *)b_Ks_all.contents + p * 16u, (const __fp16 *)ref_Ks.contents + p * 16u, 16u * sizeof(__fp16)) == 0);
                assert(memcmp((const __fp16 *)b_Vs_all.contents + p * 16u, (const __fp16 *)ref_Vs.contents + p * 16u, 16u * sizeof(__fp16)) == 0);
                if (compact_tgs == 50u && need_compact) {
                    assert(((const float *)b_df_tap.contents)[k * 10240u + 7u] == (float)(100u + paths[pi][k]));
                }
            }
        }
        free(S_init); free(cs_init); free(ple_init);
    }

    // ------------------------------------------------------------------------
    // 4. Lossless Greedy & Stochastic (temp > 0) Tree Rejection Sampling Equivalence!
    // ------------------------------------------------------------------------
    {
        uint64_t rng = 0xDEADBEEF12345678ULL;

        // 4a. 1,000 random trees greedy equivalence vs autoregressive step-by-step reference
        for (uint32_t trial = 0u; trial < 1000u; ++trial) {
            MalmMtpTreeFinal tr;
            memset(&tr, 0, sizeof(tr));
            uint32_t N = 2u + (uint32_t)(malm_mtp_xorshift64(&rng) % 7u); // 2..8
            tr.N = N;
            tr.parent[0] = -1; tr.depth[0] = 0u; tr.anc_mask[0] = 1u;
            tr.tokens[0] = 1000u + (uint32_t)(malm_mtp_xorshift64(&rng) % 10u);
            for (uint32_t i = 1u; i < N; ++i) {
                uint32_t p = (uint32_t)(malm_mtp_xorshift64(&rng) % i);
                while (tr.depth[p] >= 6u) p = (uint32_t)tr.parent[p];
                tr.parent[i]   = (int32_t)p;
                tr.depth[i]    = tr.depth[p] + 1u;
                tr.anc_mask[i] = tr.anc_mask[p] | (1u << i);
                uint32_t tok;
                for (;;) {
                    tok = (malm_mtp_xorshift64(&rng) % 25u == 0u)
                        ? MALM_MTP_TREE_TOK_EOS
                        : (1000u + (uint32_t)(malm_mtp_xorshift64(&rng) % 10u));
                    int dup = 0;
                    for (uint32_t j = 1u; j < i; ++j) {
                        if (tr.parent[j] == (int32_t)p && tr.tokens[j] == tok) { dup = 1; break; }
                    }
                    if (!dup) break;
                }
                tr.tokens[i] = tok;
            }
            uint32_t preds[8];
            for (uint32_t i = 0u; i < N; ++i) {
                preds[i] = (malm_mtp_xorshift64(&rng) % 20u == 0u)
                    ? MALM_MTP_TREE_TOK_EOS
                    : (1000u + (uint32_t)(malm_mtp_xorshift64(&rng) % 10u));
            }
            MalmMtpTreeVerifyOut vout;
            malm_mtp_tree_verify_greedy(&tr, preds, &vout);
            assert(vout.n_emitted >= 1u && vout.n_emitted <= N);
            assert(vout.win_nodes[0] == 0u && vout.win_in_toks[0] == tr.tokens[0]);
            for (uint32_t k = 0u; k < vout.n_emitted; ++k) {
                assert(vout.out_tokens[k] == preds[vout.win_nodes[k]]);
                if (k > 0u) {
                    assert(vout.win_nodes[k] > vout.win_nodes[k - 1u]);
                    assert(tr.parent[vout.win_nodes[k]] == (int32_t)vout.win_nodes[k - 1u]);
                    assert(tr.tokens[vout.win_nodes[k]] == vout.out_tokens[k - 1u]);
                }
            }
        }

        // 4b. Single-step branched stochastic rejection sampling exact distribution equivalence (400K trials x 4 regimes)
        const uint32_t N_TRIALS = 400000u;
        const struct {
            const char *name;
            uint32_t n_kids;
            uint32_t V;
            float p[6];
            float q[6]; // q[v] = 0 tests disjoint support (e.g. 82K shortlist missing rare target token!)
        } regimes[4] = {
            { "matched_2way",    2u, 5u, { 0.42f, 0.30f, 0.15f, 0.08f, 0.05f, 0.0f }, { 0.40f, 0.32f, 0.16f, 0.07f, 0.05f, 0.0f } },
            { "inverted_2way",   2u, 5u, { 0.08f, 0.52f, 0.25f, 0.10f, 0.05f, 0.0f }, { 0.60f, 0.15f, 0.15f, 0.08f, 0.02f, 0.0f } },
            { "disjoint_3way",   3u, 6u, { 0.25f, 0.20f, 0.18f, 0.10f, 0.05f, 0.22f }, { 0.34f, 0.30f, 0.22f, 0.10f, 0.04f, 0.00f } },
            { "adaptive_branch", 2u, 5u, { 0.30f, 0.28f, 0.22f, 0.12f, 0.08f, 0.0f }, { 0.35f, 0.30f, 0.20f, 0.10f, 0.05f, 0.0f } }
        };

        for (int ri = 0; ri < 4; ++ri) {
            MalmMtpStochDist target_p[MALM_MTP_TREE_MAX_NODES];
            MalmMtpStochDist draft_q[MALM_MTP_TREE_MAX_NODES];
            memset(target_p, 0, sizeof(target_p));
            memset(draft_q, 0, sizeof(draft_q));

            target_p[0].keep = regimes[ri].V;
            for (uint32_t v = 0u; v < regimes[ri].V; ++v) {
                target_p[0].ids[v]   = 100u + v;
                target_p[0].probs[v] = regimes[ri].p[v];
            }
            for (uint32_t v = 0u; v < regimes[ri].V; ++v) {
                if (regimes[ri].q[v] > 0.0f) {
                    uint32_t idx = draft_q[0].keep++;
                    draft_q[0].ids[idx]   = 100u + v;
                    draft_q[0].probs[idx] = regimes[ri].q[v];
                }
            }
            // Leaf target distributions (for bonus token if a depth-1 child is accepted)
            for (uint32_t k = 1u; k <= 3u; ++k) target_p[k] = target_p[0];

            uint64_t counts[6] = { 0 };
            for (uint32_t t = 0u; t < N_TRIALS; ++t) {
                MalmMtpNodeCands sc;
                malm_mtp_tree_sample_stoch_cands(&draft_q[0], &rng, &sc);
                uint32_t nk = regimes[ri].n_kids;
                if (ri == 3 && (t & 1u)) nk = 1u; // Adaptive mix of 1-child and 2-child trees!
                if (nk > sc.n_cands) nk = sc.n_cands;

                MalmMtpTreeFinal tr;
                memset(&tr, 0, sizeof(tr));
                tr.N = 1u + nk;
                tr.is_branched = (nk >= 2u) ? 1u : 0u;
                tr.tokens[0] = 50u; tr.parent[0] = -1; tr.depth[0] = 0u; tr.anc_mask[0] = 1u;
                for (uint32_t k = 0u; k < nk; ++k) {
                    tr.tokens[1u + k]   = sc.tok[k];
                    tr.parent[1u + k]   = 0;
                    tr.depth[1u + k]    = 1u;
                    tr.anc_mask[1u + k] = 1u | (1u << (1u + k));
                }
                MalmMtpTreeVerifyOut vout;
                malm_mtp_tree_verify_stochastic(&tr, target_p, draft_q, &rng, &vout);
                uint32_t y0 = vout.out_tokens[0];
                assert(y0 >= 100u && y0 < 100u + regimes[ri].V);
                counts[y0 - 100u]++;
            }

            double chi2 = 0.0;
            double max_err = 0.0;
            for (uint32_t v = 0u; v < regimes[ri].V; ++v) {
                double obs = (double)counts[v];
                double exp_c = (double)N_TRIALS * (double)regimes[ri].p[v];
                double err = fabs(obs / (double)N_TRIALS - (double)regimes[ri].p[v]);
                if (err > max_err) max_err = err;
                chi2 += (obs - exp_c) * (obs - exp_c) / exp_c;
            }
            if (max_err > 0.0025 || chi2 > 35.0) {
                fprintf(stderr, "Stochastic tree regime %s FAILED: max_err=%.6f chi2=%.2f\n",
                        regimes[ri].name, max_err, chi2);
                exit(1);
            }
        }

        // 4c. Multi-step depth-2 branched tree joint distribution test (4x4 = 16 joint cells, 400K rounds!)
        {
            const float p0[4] = { 0.40f, 0.30f, 0.20f, 0.10f };
            const float p1[4][4] = {
                { 0.10f, 0.50f, 0.25f, 0.15f },
                { 0.35f, 0.15f, 0.40f, 0.10f },
                { 0.20f, 0.30f, 0.10f, 0.40f },
                { 0.45f, 0.25f, 0.20f, 0.10f }
            };
            // Deliberately noisy draft distribution q != p!
            const float q0[4] = { 0.50f, 0.22f, 0.20f, 0.08f };
            const float q1[4][4] = {
                { 0.25f, 0.35f, 0.30f, 0.10f },
                { 0.20f, 0.30f, 0.35f, 0.15f },
                { 0.30f, 0.25f, 0.25f, 0.20f },
                { 0.30f, 0.30f, 0.25f, 0.15f }
            };

            MalmMtpStochDist d_p0, d_q0, d_p1[4], d_q1[4];
            memset(&d_p0, 0, sizeof(d_p0)); memset(&d_q0, 0, sizeof(d_q0));
            d_p0.keep = 4u; d_q0.keep = 4u;
            for (uint32_t v = 0u; v < 4u; ++v) {
                d_p0.ids[v] = v; d_p0.probs[v] = p0[v];
                d_q0.ids[v] = v; d_q0.probs[v] = q0[v];
                memset(&d_p1[v], 0, sizeof(d_p1[v])); memset(&d_q1[v], 0, sizeof(d_q1[v]));
                d_p1[v].keep = 4u; d_q1[v].keep = 4u;
                for (uint32_t w = 0u; w < 4u; ++w) {
                    d_p1[v].ids[w] = w; d_p1[v].probs[w] = p1[v][w];
                    d_q1[v].ids[w] = w; d_q1[v].probs[w] = q1[v][w];
                }
            }

            uint64_t joint_cnt[4][4];
            memset(joint_cnt, 0, sizeof(joint_cnt));
            for (uint32_t t = 0u; t < N_TRIALS; ++t) {
                // Build a 7-node depth-2 branched tree in DFS order:
                //   0 (root) -> 1 (c0) -> 2 (c00), 3 (c01)
                //            -> 4 (c1) -> 5 (c10), 6 (c11)
                MalmMtpNodeCands sc0, sc1a, sc1b;
                malm_mtp_tree_sample_stoch_cands(&d_q0, &rng, &sc0);
                uint32_t c0 = sc0.tok[0], c1 = sc0.tok[1];
                malm_mtp_tree_sample_stoch_cands(&d_q1[c0], &rng, &sc1a);
                malm_mtp_tree_sample_stoch_cands(&d_q1[c1], &rng, &sc1b);

                MalmMtpTreeFinal tr;
                memset(&tr, 0, sizeof(tr));
                tr.N = 7u; tr.is_branched = 1u;
                const uint32_t toks[7] = { 99u, c0, sc1a.tok[0], sc1a.tok[1], c1, sc1b.tok[0], sc1b.tok[1] };
                const int32_t  pars[7] = { -1, 0, 1, 1, 0, 4, 4 };
                const uint32_t deps[7] = {  0, 1, 2, 2, 1, 2, 2 };
                for (uint32_t i = 0u; i < 7u; ++i) {
                    tr.tokens[i] = toks[i]; tr.parent[i] = pars[i]; tr.depth[i] = deps[i];
                    tr.anc_mask[i] = (pars[i] < 0) ? 1u : (tr.anc_mask[pars[i]] | (1u << i));
                }

                MalmMtpStochDist tp[MALM_MTP_TREE_MAX_NODES], dq[MALM_MTP_TREE_MAX_NODES];
                memset(tp, 0, sizeof(tp)); memset(dq, 0, sizeof(dq));
                tp[0] = d_p0;      dq[0] = d_q0;
                tp[1] = d_p1[c0];  dq[1] = d_q1[c0];
                tp[4] = d_p1[c1];  dq[4] = d_q1[c1];
                // Depth-2 leaves emit bonus tokens from p0 (not scored in (Y1, Y2), only Y1 and Y2!)
                tp[2] = d_p0; tp[3] = d_p0; tp[5] = d_p0; tp[6] = d_p0;

                MalmMtpTreeVerifyOut vout;
                malm_mtp_tree_verify_stochastic(&tr, tp, dq, &rng, &vout);
                uint32_t y1 = vout.out_tokens[0];
                uint32_t y2 = (vout.n_emitted >= 2u)
                    ? vout.out_tokens[1]
                    : malm_mtp_dist_draw(&rng, d_p1[y1].ids, d_p1[y1].probs, d_p1[y1].keep, NULL);
                assert(y1 < 4u && y2 < 4u);
                joint_cnt[y1][y2]++;
            }

            double chi2 = 0.0, max_err = 0.0;
            for (uint32_t a = 0u; a < 4u; ++a) {
                for (uint32_t b = 0u; b < 4u; ++b) {
                    double exact_p = (double)p0[a] * (double)p1[a][b];
                    double obs = (double)joint_cnt[a][b];
                    double exp_c = (double)N_TRIALS * exact_p;
                    double err = fabs(obs / (double)N_TRIALS - exact_p);
                    if (err > max_err) max_err = err;
                    chi2 += (obs - exp_c) * (obs - exp_c) / exp_c;
                }
            }
            if (max_err > 0.0025 || chi2 > 50.0) {
                fprintf(stderr, "Stochastic multi-step joint tree FAILED: max_err=%.6f chi2=%.2f\n", max_err, chi2);
                exit(1);
            }
        }

        // 4d. Stochastic EOS handling: accepting EOS emits it and stops immediately without ingesting EOS!
        {
            MalmMtpTreeFinal tr;
            memset(&tr, 0, sizeof(tr));
            tr.N = 3u; tr.is_branched = 0u;
            tr.tokens[0] = 42u; tr.parent[0] = -1; tr.depth[0] = 0u; tr.anc_mask[0] = 1u;
            tr.tokens[1] = MALM_MTP_TREE_TOK_EOS; tr.parent[1] = 0; tr.depth[1] = 1u; tr.anc_mask[1] = 3u;
            tr.tokens[2] = 99u; tr.parent[2] = 1; tr.depth[2] = 2u; tr.anc_mask[2] = 7u;
            MalmMtpStochDist tp[MALM_MTP_TREE_MAX_NODES], dq[MALM_MTP_TREE_MAX_NODES];
            memset(tp, 0, sizeof(tp)); memset(dq, 0, sizeof(dq));
            tp[0].keep = 1u; tp[0].ids[0] = MALM_MTP_TREE_TOK_EOS; tp[0].probs[0] = 1.0f;
            dq[0].keep = 1u; dq[0].ids[0] = MALM_MTP_TREE_TOK_EOS; dq[0].probs[0] = 1.0f;
            tp[1].keep = 1u; tp[1].ids[0] = 99u; tp[1].probs[0] = 1.0f;
            dq[1].keep = 1u; dq[1].ids[0] = 99u; dq[1].probs[0] = 1.0f;
            tp[2] = tp[1];
            MalmMtpTreeVerifyOut vout;
            malm_mtp_tree_verify_stochastic(&tr, tp, dq, &rng, &vout);
            assert(vout.n_emitted == 1u && vout.accepted == 0u);
            assert(vout.out_tokens[0] == MALM_MTP_TREE_TOK_EOS && vout.win_nodes[0] == 0u);
        }
    }
}

static void engram_test_done_cb(void *ctx) {
    int *flag = (int *)ctx;
    __atomic_fetch_add(flag, 1, __ATOMIC_RELEASE);
}

static void test_vision_content_hash(void) {
    char tmpl[] = "/tmp/malm-vis-hash-XXXXXX";
    int fd = mkstemp(tmpl);
    assert(fd >= 0);
    const char *payload_a = "PNG_FAKE_IMAGE_CONTENT_A_0001";
    assert(write(fd, payload_a, strlen(payload_a)) == (ssize_t)strlen(payload_a));
    close(fd);

    // By default, arbitrary local file paths are blocked to prevent local image exfiltration.
    unsetenv("MALM_VISION_ALLOW_LOCAL_FILES");
    assert(malm_vision_content_hash_url(tmpl, strlen(tmpl), 1003520u) == 0ULL);

    // With explicit MALM_VISION_ALLOW_LOCAL_FILES=1 opt-in, local files hash by content.
    setenv("MALM_VISION_ALLOW_LOCAL_FILES", "1", 1);
    uint64_t h_a1 = malm_vision_content_hash_url(tmpl, strlen(tmpl), 1003520u);
    uint64_t h_a2 = malm_vision_content_hash_url(tmpl, strlen(tmpl), 1003520u);
    uint64_t h_mp = malm_vision_content_hash_url(tmpl, strlen(tmpl), 262144u);
    assert(h_a1 != 0ULL && h_a1 == h_a2);
    assert(h_mp != 0ULL && h_mp != h_a1);

    // Overwrite the EXACT same file path with different bytes -> hash MUST change!
    FILE *f = fopen(tmpl, "wb");
    assert(f != NULL);
    const char *payload_b = "PNG_FAKE_IMAGE_CONTENT_B_9999";
    assert(fwrite(payload_b, 1, strlen(payload_b), f) == strlen(payload_b));
    fclose(f);

    uint64_t h_b = malm_vision_content_hash_url(tmpl, strlen(tmpl), 1003520u);
    assert(h_b != 0ULL && h_b != h_a1);

    unsetenv("MALM_VISION_ALLOW_LOCAL_FILES");
    unlink(tmpl);
}

static void test_engram_thread_and_inline_fallback(void) {
    char tmpl[] = "/tmp/malm-engram-test-XXXXXX";
    int fd = mkstemp(tmpl);
    assert(fd >= 0);

    // Compute exact 16 Engram row IDs for initial token 10u (prev = [-1, -1] -> EOS cut)
    static const uint64_t kMul[3] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL };
    static const uint64_t kVoc[16] = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
        10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
    };
    static const uint64_t kOff[16] = {
        0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
        40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
        80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
    };
    uint64_t m2 = (10ULL * kMul[0]) ^ (248044ULL * kMul[1]);
    uint64_t m3 = m2 ^ (248044ULL * kMul[2]);
    // Build a 72-byte IQ4_NL row with d = 1.0h (0x3C00) and all nibbles = 15 (+113) -> every float = +113.0f!
    uint8_t row72[72];
    for (int blk = 0; blk < 4; ++blk) {
        row72[blk * 18 + 0] = 0x00u;
        row72[blk * 18 + 1] = 0x3Cu;
        memset(row72 + blk * 18 + 2, 0xFF, 16);
    }
    // Sparse file write at the exact 16 row offsets for token 10u (only ~64 KiB physical disk on APFS!)
    for (int g = 0; g < 8; ++g) {
        uint64_t r0 = (m2 % kVoc[g]) + kOff[g];
        uint64_t r1 = (m3 % kVoc[8 + g]) + kOff[8 + g];
        assert(pwrite(fd, row72, 72, (off_t)(r0 * 72ULL)) == 72);
        assert(pwrite(fd, row72, 72, (off_t)(r1 * 72ULL)) == 72);
    }
    close(fd);

    const char *modes[] = { "0", "2", "8" };
    float out[2048 * 2];
    const uint32_t toks[2] = { 10u, 20u };
    const int32_t parents[2] = { -1, 0 };

    for (size_t mi = 0; mi < sizeof(modes) / sizeof(modes[0]); ++mi) {
        setenv("MALM_ENGRAM_THREADS", modes[mi], 1);
        MalmEngramPager *p = malm_engram_create(tmpl, 0ULL, 1024ULL * 1024ULL);
        assert(p != NULL);
        int done = 0;
        memset(out, 0, sizeof(out));
        malm_engram_fetch_batch_async(p, toks, 1u, out, engram_test_done_cb, &done);
        malm_engram_wait(p);
        assert(__atomic_load_n(&done, __ATOMIC_ACQUIRE) == 1);
        // Every element of token 0's 16x128=2048 embedding MUST equal +113.0f (never zero-substituted!)
        assert(malm_engram_io_errors(p) == 0ULL);
        for (int j = 0; j < 2048; ++j) {
            assert(fabsf(out[j] - 113.0f) < 1e-3f);
        }

        malm_engram_reset(p);
        malm_engram_fetch_tree_async(p, toks, parents, 2u, out, engram_test_done_cb, &done);
        malm_engram_wait(p);
        assert(__atomic_load_n(&done, __ATOMIC_ACQUIRE) == 2);
        for (int j = 0; j < 2048; ++j) {
            assert(fabsf(out[j] - 113.0f) < 1e-3f);
        }

        uint64_t hits = 0, misses = 0;
        malm_engram_stats(p, &hits, &misses);
        assert(hits >= 16ULL && misses >= 16ULL);
        malm_engram_destroy(p);
    }
    unsetenv("MALM_ENGRAM_THREADS");
    unlink(tmpl);

    // Truncated shard2 MUST record atomic io_errors and MUST NOT insert failed rows into cache!
    {
        char bad_tmpl[] = "/tmp/malm-engram-trunc-XXXXXX";
        int bfd = mkstemp(bad_tmpl);
        assert(bfd >= 0);
        close(bfd);
        MalmEngramPager *bp = malm_engram_create(bad_tmpl, 0ULL, 1024ULL * 1024ULL);
        assert(bp != NULL);
        assert(malm_engram_io_errors(bp) == 0ULL);
        malm_engram_fetch_batch_async(bp, toks, 1u, out, NULL, NULL);
        malm_engram_wait(bp);
        uint64_t err1 = malm_engram_io_errors(bp);
        assert(err1 >= 16ULL);
        // Re-fetching the exact same token MUST miss again (failed rows were never cached!)
        malm_engram_reset(bp);
        malm_engram_fetch_batch_async(bp, toks, 1u, out, NULL, NULL);
        malm_engram_wait(bp);
        assert(malm_engram_io_errors(bp) >= err1 + 16ULL);
        uint64_t bh = 0, bm = 0;
        malm_engram_stats(bp, &bh, &bm);
        assert(bh == 0ULL && bm >= 32ULL);
        malm_engram_destroy(bp);
        unlink(bad_tmpl);
    }
}

static void test_model_content_fingerprint_cpu(void) {
    uint64_t slab_sizes[2] = { 65536ULL, 65536ULL };
    MalmTensorRef refs[4];
    memset(refs, 0, sizeof(refs));
    refs[0].slab_idx = 0u; refs[0].elem_type = 13u; refs[0].offset = 256ULL;
    refs[1].slab_idx = 1u; refs[1].elem_type = 23u; refs[1].offset = 1024ULL;

    uint64_t fp1 = malm_disk_cache_compute_model_fingerprint_ex(
        slab_sizes, 2u, refs, sizeof(refs), 4096ULL, 131072ULL, 0x1111222233334444ULL
    );
    uint64_t fp2 = malm_disk_cache_compute_model_fingerprint_ex(
        slab_sizes, 2u, refs, sizeof(refs), 4096ULL, 131072ULL, 0x1111222233334445ULL
    );
    assert(fp1 != fp2);
}

static void test_kv_alloc_failure_recovery_and_odd_stride(id<MTLDevice> dev, id<MTLCommandQueue> queue) {
    // 1. Issue 8: Non-multiple-of-4 max_ctx (5001) must use identical engine_idx_pool_blocks stride
    //    across resize, allocation, and runtime reads (no layer shift corruption!).
    {
        MalmQwen4Engine *oe = [MalmQwen4Engine new];
        oe->device = dev;
        oe->queue = queue;
        oe->max_ctx = 5001u;
        oe->has_indexer = 1u;
        oe->has_mtp = 1u;
        oe->is_resident = 1u;
        oe->kv_alloc_cap = malm_initial_kv_cap(oe->max_ctx);
        assert(oe->kv_alloc_cap == 4096u);

        size_t kv0 = (size_t)oe->kv_alloc_cap * 512ULL;
        size_t sc0 = (size_t)oe->kv_alloc_cap * 32ULL;
        uint32_t blk0 = engine_idx_pool_blocks(oe->kv_alloc_cap);
        assert(blk0 == 1024u);
        size_t pl0 = (size_t)blk0 * 256ULL;
        oe->b_K_cache          = alloc_shared(dev, 10ULL * kv0);
        oe->b_V_cache          = alloc_shared(dev, 10ULL * kv0);
        oe->b_K_scales         = alloc_shared(dev, 10ULL * sc0);
        oe->b_V_scales         = alloc_shared(dev, 10ULL * sc0);
        oe->b_mtp_K_cache      = alloc_shared(dev, kv0);
        oe->b_mtp_V_cache      = alloc_shared(dev, kv0);
        oe->b_mtp_K_scales     = alloc_shared(dev, sc0);
        oe->b_mtp_V_scales     = alloc_shared(dev, sc0);
        oe->b_idx_k_pool_cache = alloc_shared(dev, 11ULL * pl0);

        for (uint32_t l = 0u; l < 11u; ++l) {
            uint16_t *pl = (uint16_t *)((uint8_t *)oe->b_idx_k_pool_cache.contents + (size_t)l * pl0);
            pl[0] = (uint16_t)(0x3100u + l);
            pl[(size_t)(blk0 - 1u) * 128ULL + 127u] = (uint16_t)(0x6200u + l);
        }

        assert(malm_qwen4_ensure_kv_cap(oe, 5001u, 4096u) == 1);
        assert(oe->kv_alloc_cap == 5001u);
        uint32_t blk1 = engine_idx_pool_blocks(engine_kv_cap(oe));
        assert(blk1 == 1250u);
        size_t pl1 = (size_t)blk1 * 256ULL;
        assert(oe->b_idx_k_pool_cache.length == 11ULL * pl1);
        for (uint32_t l = 0u; l < 11u; ++l) {
            const uint16_t *pl = (const uint16_t *)((const uint8_t *)oe->b_idx_k_pool_cache.contents + (size_t)l * pl1);
            assert(pl[0] == (uint16_t)(0x3100u + l));
            assert(pl[(size_t)(blk0 - 1u) * 128ULL + 127u] == (uint16_t)(0x6200u + l));
        }

        // Issues 1 & 4: step and spec_step reject pos >= max_ctx cleanly instead of clamping!
        uint64_t oe_h = (uint64_t)(uintptr_t)(__bridge void *)oe;
        assert(malm_qwen4_step(oe_h, 42u, 5001u, 1u) == 0xFFFFFFFFu);
        assert(malm_qwen4_last_error(oe_h) == MALM_ERR_CTX_EXHAUSTED);
        uint32_t dummy_out[8] = {0};
        assert(malm_qwen4_spec_step(oe_h, 42u, 5001u, 4u, dummy_out, 8u) == 0u);
        assert(malm_qwen4_last_error(oe_h) == MALM_ERR_CTX_EXHAUSTED);
    }

    // 2. Issue 3: Cold KV resize failure must invalidate stale cap and recover cleanly to init_cap
    {
        MalmQwen4Engine *fe = [MalmQwen4Engine new];
        fe->device = dev;
        fe->queue = queue;
        fe->max_ctx = 65536u;
        fe->has_indexer = 1u;
        fe->has_mtp = 1u;
        fe->is_resident = 1u;
        fe->kv_alloc_cap = 4096u;
        size_t kv0 = 4096ULL * 512ULL, sc0 = 4096ULL * 32ULL, pl0 = 1024ULL * 256ULL;
        fe->b_K_cache          = alloc_shared(dev, 10ULL * kv0);
        fe->b_V_cache          = alloc_shared(dev, 10ULL * kv0);
        fe->b_K_scales         = alloc_shared(dev, 10ULL * sc0);
        fe->b_V_scales         = alloc_shared(dev, 10ULL * sc0);
        fe->b_mtp_K_cache      = alloc_shared(dev, kv0);
        fe->b_mtp_V_cache      = alloc_shared(dev, kv0);
        fe->b_mtp_K_scales     = alloc_shared(dev, sc0);
        fe->b_mtp_V_scales     = alloc_shared(dev, sc0);
        fe->b_idx_k_pool_cache = alloc_shared(dev, 11ULL * pl0);

        // 2a. Fail 32K cold resize while 4K recovery succeeds -> returns 0, engine stays usable at 4K!
        fe->test_fail_kv_alloc_cap = 32768u;
        assert(malm_qwen4_fit_kv_cap_reset(fe, 30000u, 0u) == 0);
        assert(fe->last_error_code == MALM_ERR_KV_ALLOC);
        assert(fe->kv_alloc_invalid == 0u);
        assert(engine_kv_cap(fe) == 4096u);
        assert(malm_qwen4_kv_buffers_present(fe) == 1);

        // 2b. Fail ALL allocations (including 4K recovery) -> kv_alloc_invalid=1, engine_kv_cap=0,
        //     subsequent capacity checks MUST NOT pass while buffers are nil!
        fe->test_fail_kv_alloc_cap = 1u;
        assert(malm_qwen4_fit_kv_cap_reset(fe, 30000u, 0u) == 0);
        assert(fe->last_error_code == MALM_ERR_KV_ALLOC);
        assert(fe->kv_alloc_invalid == 1u);
        assert(engine_kv_cap(fe) == 0u);
        assert(malm_qwen4_kv_buffers_present(fe) == 0);
        assert(malm_qwen4_ensure_kv_cap(fe, 100u, 0u) == 0);

        // 2c. Once pressure lifts, engine recovers cleanly to 4K on the next request
        fe->test_fail_kv_alloc_cap = 0u;
        assert(malm_qwen4_ensure_kv_cap(fe, 100u, 0u) == 1);
        assert(fe->kv_alloc_invalid == 0u);
        assert(engine_kv_cap(fe) == 4096u);
        assert(malm_qwen4_kv_buffers_present(fe) == 1);
    }

    // 3. Issue 9: Identical-size Metal weight slabs with a single interior tensor byte flipped
    //    (at an offset NOT hit by slab stride sampling) or different shard1_identity yield different digests!
    {
        size_t slen = 512ULL * 1024ULL;
        id<MTLBuffer> s0 = alloc_shared(dev, slen);
        id<MTLBuffer> s1 = alloc_shared(dev, slen);
        memset(s0.contents, 0x11, slen);
        memset(s1.contents, 0x22, slen);
        id<MTLBuffer> slabs[2] = { s0, s1 };
        MalmTensorRef refs[4];
        memset(refs, 0, sizeof(refs));
        refs[0].slab_idx = 0u; refs[0].elem_type = 13u; refs[0].offset = 7777ULL; // off-grid interior tensor!
        refs[1].slab_idx = 1u; refs[1].elem_type = 23u; refs[1].offset = 12345ULL;

        uint64_t d1 = malm_compute_weight_content_digest(slabs, 2u, refs, 4u, 0xAAAULL, NULL, 0ULL, 0ULL);
        ((uint8_t *)s0.contents)[7777ULL + 17ULL] ^= 0x01u;
        uint64_t d2 = malm_compute_weight_content_digest(slabs, 2u, refs, 4u, 0xAAAULL, NULL, 0ULL, 0ULL);
        assert(d1 != d2);
        uint64_t d3 = malm_compute_weight_content_digest(slabs, 2u, refs, 4u, 0xAABULL, NULL, 0ULL, 0ULL);
        assert(d2 != d3);
    }

    // 4. Async pending_post_cb GPU error MUST NEVER be cleared or swallowed in step / spec_step!
    {
        MalmQwen4Engine *ae = [MalmQwen4Engine new];
        ae->device = dev;
        ae->queue = queue;
        ae->max_ctx = 4096u;
        ae->kv_alloc_cap = 4096u;
        ae->has_indexer = 0u;
        ae->has_mtp = 0u;
        ae->is_resident = 1u;
        size_t kv0 = 4096ULL * 512ULL, sc0 = 4096ULL * 32ULL;
        ae->b_K_cache = alloc_shared(dev, 10ULL * kv0);
        ae->b_V_cache = alloc_shared(dev, 10ULL * kv0);
        ae->b_K_scales = alloc_shared(dev, 10ULL * sc0);
        ae->b_V_scales = alloc_shared(dev, 10ULL * sc0);
        ae->b_mtp_K_cache = alloc_shared(dev, kv0);
        ae->b_mtp_V_cache = alloc_shared(dev, kv0);
        ae->b_mtp_K_scales = alloc_shared(dev, sc0);
        ae->b_mtp_V_scales = alloc_shared(dev, sc0);
        ae->b_tokens_in = alloc_shared(dev, 64);
        ae->live_tokens = (uint32_t *)calloc(ae->max_ctx, sizeof(uint32_t));
        ae->live_len = 16u;
        uint64_t ah = (uint64_t)(uintptr_t)(__bridge void *)ae;

        // 4a. Injected post_cb error during single-step path -> returns 0xFFFFFFFFu + MALM_ERR_GPU_CB
        ae->test_force_post_cb_err = 1u;
        assert(malm_qwen4_step(ah, 42u, 16u, 1u) == 0xFFFFFFFFu);
        assert(malm_qwen4_last_error(ah) == MALM_ERR_GPU_CB);
        assert(ae->live_len == 0u);

        // 4b. Injected post_cb error during spec_step (SAM fast-draft -> run_trunk_batch_internal verify path!)
        //     Verify env_mtp_k_override == -1 and assert sam_hits == 1 so we PROVE spec_step genuinely ran
        //     the SAM speculative draft + verify path instead of falling back to malm_qwen4_step!
        assert(ae->env_mtp_k_override == -1);
        ae->has_mtp = 1u;
        ae->mtp_ready = 1u;
        ae->live_len = 24u;
        ae->sam_hits = 0u;
        for (uint32_t i = 0u; i < 24u; ++i) ae->live_tokens[i] = 100u + (i % 10u);
        malm_sam_init(&ae->sam, ae->max_ctx);
        for (uint32_t i = 0u; i < 24u; ++i) malm_sam_extend(&ae->sam, ae->live_tokens[i], i);
        ae->test_force_post_cb_err = 1u;
        uint32_t out_toks[8] = {0};
        assert(malm_qwen4_spec_step(ah, 100u + (24u % 10u), 24u, 4u, out_toks, 8u) == 0u);
        assert(ae->sam_hits == 1u);
        assert(ae->test_force_post_cb_err == 0u);
        assert(malm_qwen4_last_error(ah) == MALM_ERR_GPU_CB);
        assert(ae->live_len == 0u);

        // 4c. DFlash2 KV commit CB failure MUST set last_cb_error, MALM_ERR_GPU_CB, and clear df_ring_len!
        ae->has_dflash2 = 1u;
        ae->df2_shed = 0u;
        ae->df_tap_cap = 16u;
        ae->df_ring_len = 24u;
        ae->df_pend_count = 3u;
        ae->df_pend_pos0 = 24u;
        ae->b_df_tap = alloc_shared(dev, 64);
        ae->b_df_K_ring = alloc_shared(dev, 64);
        ae->b_df_V_ring = alloc_shared(dev, 64);
        ae->last_cb_error = 0u;
        ae->last_error_code = MALM_ERR_NONE;
        ae->test_force_df2_commit_err = 1u;
        dflash2_commit_ctx_sync(ae, 0u, 3u, 24u);
        assert(ae->last_cb_error == 1u);
        assert(ae->last_error_code == MALM_ERR_GPU_CB);
        assert(ae->df_ring_len == 0u);
        assert(ae->df_pend_count == 0u);

        // 4d. Engram disk read failure inside malm_qwen4_spec_step linear verify MUST propagate
        //     MALM_ERR_INVALID_STATE AND invalidate live_len + gdn_tape_pending + mtp_ready so
        //     no subsequent request can reuse inconsistent GDN/KV state!
        char ebad[] = "/tmp/malm-engram-eng-err-XXXXXX";
        int efd = mkstemp(ebad);
        assert(efd >= 0);
        close(efd);
        setenv("MALM_ENGRAM_THREADS", "0", 1); // synchronous inline so pread error fires immediately
        ae->engram = malm_engram_create(ebad, 0ULL, 1024ULL * 1024ULL);
        unsetenv("MALM_ENGRAM_THREADS");
        assert(ae->engram != NULL);
        ae->b_emb_ple = alloc_shared(dev, 8ULL * 2048ULL * sizeof(float));
        ae->has_dflash2 = 0u;
        ae->has_mtp = 1u;
        ae->mtp_ready = 1u;
        ae->gdn_tape_pending = 2u;
        ae->live_len = 24u;
        ae->sam_hits = 0u;
        for (uint32_t i = 0u; i < 24u; ++i) ae->live_tokens[i] = 100u + (i % 10u);
        malm_sam_rebuild(&ae->sam, ae->live_tokens, 24u);
        ae->last_cb_error = 0u;
        ae->last_error_code = MALM_ERR_NONE;
        uint32_t e_out[8] = {0};
        assert(malm_qwen4_spec_step(ah, 100u + (24u % 10u), 24u, 4u, e_out, 8u) == 0u);
        assert(ae->sam_hits == 1u); // proves SAM drafted and entered linear verify path
        assert(malm_qwen4_last_error(ah) == MALM_ERR_INVALID_STATE);
        assert(ae->gdn_tape_pending == 0u);
        assert(ae->live_len == 0u);  // MUST NOT retain live_len after discarding gdn_tape_pending!
        assert(ae->mtp_ready == 0u);
        malm_engram_destroy(ae->engram);
        ae->engram = NULL;
        unlink(ebad);
    }
}

static void write_u32_le(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void write_u64_le(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void write_gguf_tensor_entry_ex(FILE *f, const char *name, uint32_t ttype, uint64_t nelem) {
    uint64_t nlen = (uint64_t)strlen(name);
    write_u64_le(f, nlen);
    fwrite(name, 1, (size_t)nlen, f);
    write_u32_le(f, 1u);    // ndims = 1
    write_u64_le(f, nelem); // exact expected nelem
    write_u32_le(f, ttype); // 0=F32, 1=F16
    write_u64_le(f, 0ULL);  // offset = 0
}
static uint64_t test_vis_expected_nelem(int is_global, int idx) {
    if (is_global) {
        static const uint64_t g[10] = {
            884736ULL, 884736ULL, 1152ULL, 2654208ULL, 1152ULL,
            1152ULL, 21233664ULL, 4608ULL, 9437184ULL, 2048ULL
        };
        return g[idx];
    }
    static const uint64_t l[12] = {
        1152ULL, 1152ULL, 3981312ULL, 3456ULL, 1327104ULL, 1152ULL,
        1152ULL, 1152ULL, 4958208ULL, 4304ULL, 4958208ULL, 1152ULL
    };
    return l[idx];
}
static off_t write_synthetic_mmproj_file(int fd, int bad_ttype_g0, uint32_t bad_ttype, int bad_nelem_g0) {
    FILE *f = fdopen(fd, "wb");
    assert(f != NULL);
    write_u32_le(f, 0x46554747u); // "GGUF"
    write_u32_le(f, 3u);          // v3
    write_u64_le(f, 334ULL);      // 10 global + 27 * 12 per-layer
    write_u64_le(f, 0ULL);        // 0 KV pairs
    static const char *globals[10] = {
        "v.patch_embd.weight", "v.patch_embd.weight.1", "v.patch_embd.bias",
        "v.position_embd.weight", "v.post_ln.weight", "v.post_ln.bias",
        "mm.0.weight", "mm.0.bias", "mm.2.weight", "mm.2.bias"
    };
    static const char *lsuf[12] = {
        "ln1.weight", "ln1.bias", "attn_qkv.weight", "attn_qkv.bias",
        "attn_out.weight", "attn_out.bias", "ln2.weight", "ln2.bias",
        "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias"
    };
    for (int i = 0; i < 10; ++i) {
        uint32_t tt = (i == 0 || i == 1 || i == 6 || i == 8) ? 1u : 0u;
        uint64_t ne = test_vis_expected_nelem(1, i);
        if (i == 0 && bad_ttype_g0) tt = bad_ttype;
        if (i == 0 && bad_nelem_g0) ne = 64ULL;
        write_gguf_tensor_entry_ex(f, globals[i], tt, ne);
    }
    for (int li = 0; li < 27; ++li) {
        for (int s = 0; s < 12; ++s) {
            char nm[64];
            snprintf(nm, sizeof(nm), "v.blk.%d.%s", li, lsuf[s]);
            uint32_t tt = (s == 2 || s == 4 || s == 8 || s == 10) ? 1u : 0u;
            write_gguf_tensor_entry_ex(f, nm, tt, test_vis_expected_nelem(0, s));
        }
    }
    fflush(f);
    long hdr_end = ftell(f);
    assert(hdr_end > 0);
    off_t tensor_data_off = ((off_t)hdr_end + 31) & ~(off_t)31;
    // Sparse 42 MiB payload covers max tensor mm.0.weight (21233664 * 2 B = 42467328 B) with 0 disk blocks
    assert(ftruncate(fileno(f), tensor_data_off + (off_t)42467328) == 0);
    fclose(f);
    return tensor_data_off;
}

static void test_vision_errors_and_multimodal_anchor_failure(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    // Build a valid minimal 334-tensor sparse synthetic mmproj GGUF in /tmp
    char tmpl[] = "/tmp/malm-mmproj-test-XXXXXX";
    int fd = mkstemp(tmpl);
    assert(fd >= 0);
    off_t tensor_data_off = write_synthetic_mmproj_file(fd, 0, 0u, 0);
    uint8_t pad[4096];
    memset(pad, 0, sizeof(pad));

    uint64_t dev_h = (uint64_t)(uintptr_t)(__bridge void *)dev;
    uint64_t vh = malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, tmpl);
    assert(vh != 0ULL);

    const char *valid_png_uri =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    // 0. Direct multimodal system-prefix anchor prefill failure test:
    //    Seed a matching 12-token live prefix + valid 4K KV buffers so step 4 takes a LIVE PREFIX HIT
    //    (leaving b_ple_hist[0] == 0xAB intact!), then inject a ONE-SHOT failure inside the anchor
    //    prefill call (test_force_prefill_batch_err_once = 1). If anchor failure fell through into
    //    step 5, kv_alloc_cap is already valid (4096) and b_ple_hist[0] would remain 0xAB before crashing
    //    on nil trunk PSOs. With the fix, anchor failure MUST call reset_live_state (zeroing b_ple_hist[0]
    //    and live_len), preserve MALM_ERR_GPU_CB, skip step 5, and return 0xFFFFFFFFu + out_kv = 0!
    {
        MalmQwen4Engine *ae = [MalmQwen4Engine new];
        ae->device = dev;
        ae->queue = queue;
        ae->max_ctx = 4096u;
        ae->kv_alloc_cap = 4096u;
        ae->has_indexer = 0u;
        ae->has_mtp = 0u;
        ae->is_resident = 1u;
        ae->vision_handle = vh;
        size_t kv0 = 4096ULL * 512ULL, sc0 = 4096ULL * 32ULL;
        ae->b_K_cache      = alloc_shared(dev, 10ULL * kv0);
        ae->b_V_cache      = alloc_shared(dev, 10ULL * kv0);
        ae->b_K_scales     = alloc_shared(dev, 10ULL * sc0);
        ae->b_V_scales     = alloc_shared(dev, 10ULL * sc0);
        ae->b_mtp_K_cache  = alloc_shared(dev, kv0);
        ae->b_mtp_V_cache  = alloc_shared(dev, kv0);
        ae->b_mtp_K_scales = alloc_shared(dev, sc0);
        ae->b_mtp_V_scales = alloc_shared(dev, sc0);
        ae->live_tokens = (uint32_t *)calloc(ae->max_ctx, sizeof(uint32_t));
        uint32_t mtoks[600];
        for (uint32_t i = 0u; i < 600u; ++i) mtoks[i] = 10u + (i % 17u);
        mtoks[550] = 248056u; // <|image_pad|> strictly after sys_prefix_len=520
        memcpy(ae->live_tokens, mtoks, 12u * sizeof(uint32_t));
        ae->live_len = 12u;
        ae->b_ple_hist = alloc_shared(dev, 64);
        ae->b_gdn_S = alloc_shared(dev, 64);
        ae->b_gdn_cstate = alloc_shared(dev, 64);
        ae->b_mtp_h_pending = alloc_shared(dev, 64);
        memset(ae->b_ple_hist.contents, 0xAB, 64);
        ae->test_force_prefill_batch_err_once = 1u;

        uint32_t ulen = (uint32_t)strlen(valid_png_uri);
        uint32_t out_kv = 777u;
        uint64_t aeh = (uint64_t)(uintptr_t)(__bridge void *)ae;

        assert(malm_qwen4_prefill_multimodal(
            aeh, mtoks, 600u, 520u,
            (const uint8_t *)valid_png_uri, ulen, &ulen, 1u, 1u, &out_kv
        ) == 0xFFFFFFFFu);
        assert(ae->prefix_hits == 1u); // proves step 4 took live prefix hit & did NOT pre-reset!
        assert(ae->test_force_prefill_batch_err_once == 0u); // proves anchor prefill ran and failed!
        assert(out_kv == 0u);
        assert(ae->live_len == 0u);
        assert(((uint8_t *)ae->b_ple_hist.contents)[0] == 0u); // proves anchor error reset live state!
        assert(malm_qwen4_last_error(aeh) == MALM_ERR_GPU_CB);
        free(ae->live_tokens);
        ae->live_tokens = NULL;
        ae->vision_handle = 0ULL;
    }

    // 0b. Replacing actual declared tensor payload bytes in mmproj (identical file size + layout)
    //     MUST hot-reload the live MalmVisionEncoder (flushing stale LRU cache & updating out_hash)
    //     AND match a freshly initialized encoder so stale multimodal prefixes are never reused!
    {
        float *e1 = NULL, *e_live = NULL, *e2 = NULL;
        uint32_t nt1 = 0, ph1 = 0, pw1 = 0, nt_l = 0, ph_l = 0, pw_l = 0, nt2 = 0, ph2 = 0, pw2 = 0;
        uint64_t h1 = 0ULL, h_live = 0ULL, h2 = 0ULL;
        uint64_t fp1 = malm_vision_fingerprint(vh);
        assert(fp1 != 0ULL);
        assert(malm_vision_encode_url(vh, valid_png_uri, strlen(valid_png_uri), &e1, &nt1, &ph1, &pw1, &h1) == 1);
        free(e1);

        // Flip 1 byte strictly inside the declared 256-byte tensor payload [tensor_data_off .. +256)
        int wfd = open(tmpl, O_RDWR);
        assert(wfd >= 0);
        off_t flip_off = tensor_data_off + 16;
        uint8_t b = 0;
        assert(pread(wfd, &b, 1, flip_off) == 1);
        b ^= 0x5Au;
        assert(pwrite(wfd, &b, 1, flip_off) == 1);
        close(wfd);

        // Live hot-reload on the EXISTING vh handle (even though valid_png_uri was in LRU cache!)
        assert(malm_vision_encode_url(vh, valid_png_uri, strlen(valid_png_uri), &e_live, &nt_l, &ph_l, &pw_l, &h_live) == 1);
        free(e_live);
        uint64_t fp_live = malm_vision_fingerprint(vh);
        assert(fp_live != 0ULL && fp_live != fp1);
        assert(h_live != h1);

        // Fresh handle MUST compute the exact same updated fingerprint and out_hash
        uint64_t vh2 = malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, tmpl);
        assert(vh2 != 0ULL);
        uint64_t fp2 = malm_vision_fingerprint(vh2);
        assert(fp2 == fp_live);
        assert(malm_vision_encode_url(vh2, valid_png_uri, strlen(valid_png_uri), &e2, &nt2, &ph2, &pw2, &h2) == 1);
        free(e2);
        assert(h2 == h_live);
        malm_vision_destroy(vh2);
    }

    // Re-create vision handle with unlinked mmproj so LRU cache is empty and valid PNG hits MALM_VIS_ERR_IO
    malm_vision_destroy(vh);
    vh = malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, tmpl);
    assert(vh != 0ULL);
    unlink(tmpl);

    float *embd = NULL;
    uint32_t ntok = 0, ph = 0, pw = 0;
    uint64_t vhash = 0;

    // 1. Invalid image path -> MALM_VIS_ERR_INVALID_INPUT (maps to HTTP 400)
    const char *bad_url = "/tmp/malm-nonexistent-image-999999.png";
    assert(malm_vision_encode_url(vh, bad_url, strlen(bad_url), &embd, &ntok, &ph, &pw, &vhash) == 0);
    assert(malm_vision_last_error(vh) == MALM_VIS_ERR_INVALID_INPUT);

    // 2. Valid 1x1 PNG data URI with missing mmproj file -> MALM_VIS_ERR_IO (maps to HTTP 500, NOT 400!)
    assert(malm_vision_encode_url(vh, valid_png_uri, strlen(valid_png_uri), &embd, &ntok, &ph, &pw, &vhash) == 0);
    assert(malm_vision_last_error(vh) == MALM_VIS_ERR_IO);

    // 3. Verify malm_qwen4_prefill_multimodal maps MALM_VIS_ERR_IO -> MALM_ERR_INVALID_STATE (500)
    //    and MALM_VIS_ERR_INVALID_INPUT -> MALM_ERR_NONE (400)!
    MalmQwen4Engine *me = [MalmQwen4Engine new];
    me->device = dev;
    me->queue = queue;
    me->max_ctx = 4096u;
    me->kv_alloc_cap = 4096u;
    me->is_resident = 1u;
    me->vision_handle = vh;
    uint64_t mh = (uint64_t)(uintptr_t)(__bridge void *)me;
    uint32_t toks[4] = { 1u, 248056u, 2u, 3u };
    uint32_t out_kv = 99u;

    uint32_t ulen_bad = (uint32_t)strlen(bad_url);
    assert(malm_qwen4_prefill_multimodal(
        mh, toks, 4u, 0u, (const uint8_t *)bad_url, ulen_bad, &ulen_bad, 1u, 1u, &out_kv
    ) == 0xFFFFFFFFu);
    assert(out_kv == 0u);
    assert(malm_qwen4_last_error(mh) == MALM_ERR_INVALID_INPUT);

    uint32_t ulen_io = (uint32_t)strlen(valid_png_uri);
    assert(malm_qwen4_prefill_multimodal(
        mh, toks, 4u, 0u, (const uint8_t *)valid_png_uri, ulen_io, &ulen_io, 1u, 1u, &out_kv
    ) == 0xFFFFFFFFu);
    assert(out_kv == 0u);
    assert(malm_qwen4_last_error(mh) == MALM_ERR_INVALID_STATE);

    // 4. Corrupt mmproj with duplicate tensor names MUST be rejected by malm_vision_create
    {
        char dup_tmpl[] = "/tmp/malm-mmproj-dup-XXXXXX";
        int dfd = mkstemp(dup_tmpl);
        assert(dfd >= 0);
        FILE *df = fdopen(dfd, "wb");
        assert(df != NULL);
        write_u32_le(df, 0x46554747u);
        write_u32_le(df, 3u);
        write_u64_le(df, 334ULL);
        write_u64_le(df, 0ULL);
        for (int i = 0; i < 334; ++i) write_gguf_tensor_entry_ex(df, "v.patch_embd.weight", 1u, 884736ULL);
        fwrite(pad, 1, sizeof(pad), df);
        fclose(df);
        assert(malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, dup_tmpl) == 0ULL);
        unlink(dup_tmpl);
    }

    malm_vision_destroy(vh);
    me->vision_handle = 0ULL;
}

static void test_paged_kv_pool_cow_and_invariants(void) {
    MalmPagedKVPool pool;
    malm_pkv_init(&pool, 16u);
    assert(pool.total_pages == 16u && pool.free_count == 16u);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    // 1. Adopt identity pages for Slot 0 (600 tokens = 2 full pages + 88-tok partial tail)
    assert(malm_pkv_slot_adopt_identity(&pool, 0u, 600u) == 1);
    assert(pool.slot_active[0] == 1u && pool.slot_num_pages[0] == 3u && pool.slot_len[0] == 600u);
    assert(pool.slot_pages[0][0] == 0u && pool.slot_pages[0][1] == 1u && pool.slot_pages[0][2] == 2u);
    assert(pool.refcnt[0] == 1u && pool.refcnt[1] == 1u && pool.refcnt[2] == 1u);
    assert(pool.free_count == 13u);
    assert(malm_pkv_phys_tok(&pool, 0u, 599u) == 599u);
    assert(malm_pkv_phys_blk(&pool, 0u, 149u) == 149u);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    // 2. Acquire Slot 1 and zero-copy share exact 512-tok prefix (2 full pages, 0 free pages consumed!)
    uint32_t s1 = 99u;
    assert(malm_pkv_slot_acquire(&pool, &s1) == 1 && s1 == 1u);
    MalmPageCopyOp op;
    uint32_t has_copy = 99u;
    assert(malm_pkv_slot_share_prefix(&pool, s1, 0u, 512u, &op, &has_copy) == 1);
    assert(has_copy == 0u);
    assert(pool.slot_num_pages[s1] == 2u && pool.slot_len[s1] == 512u);
    assert(pool.slot_pages[s1][0] == 0u && pool.slot_pages[s1][1] == 1u);
    assert(pool.refcnt[0] == 2u && pool.refcnt[1] == 2u && pool.free_count == 13u);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    // Release Slot 1 -> refcnt drops back to 1 with zero leaks
    malm_pkv_slot_release(&pool, s1);
    assert(pool.slot_active[s1] == 0u && pool.refcnt[0] == 1u && pool.refcnt[1] == 1u && pool.free_count == 13u);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    // 3. Re-acquire Slot 1 and share 600-tok prefix (2 shared full pages + 88-tok private CoW tail!)
    assert(malm_pkv_slot_acquire(&pool, &s1) == 1 && s1 == 1u);
    assert(malm_pkv_slot_share_prefix(&pool, s1, 0u, 600u, &op, &has_copy) == 1);
    assert(has_copy == 1u && op.src_phys_page == 2u && op.dst_phys_page != 2u && op.n_toks == 88u);
    assert(pool.slot_num_pages[s1] == 3u && pool.slot_len[s1] == 600u);
    assert(pool.slot_pages[s1][0] == 0u && pool.slot_pages[s1][1] == 1u && pool.slot_pages[s1][2] == op.dst_phys_page);
    assert(pool.refcnt[0] == 2u && pool.refcnt[1] == 2u && pool.refcnt[2] == 1u && pool.refcnt[op.dst_phys_page] == 1u);
    assert(pool.free_count == 12u);
    assert(malm_pkv_phys_tok(&pool, s1, 599u) == (op.dst_phys_page << MALM_MS_PAGE_SHIFT) + 87u);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    // 4. Acquire Slot 2 (share 512) and Slot 3 (share 256 -> break CoW at start_pos=100, end_pos=300!)
    uint32_t s2 = 99u, s3 = 99u;
    assert(malm_pkv_slot_acquire(&pool, &s2) == 1 && s2 == 2u);
    assert(malm_pkv_slot_share_prefix(&pool, s2, 0u, 512u, &op, &has_copy) == 1 && has_copy == 0u);
    assert(pool.refcnt[0] == 3u && pool.refcnt[1] == 3u);
    // Extending Slot 2 past 512 leaves shared pages 0,1 untouched and allocates private page 2
    assert(malm_pkv_slot_ensure_writable(&pool, s2, 512u, 768u, &op, &has_copy) == 1);
    assert(has_copy == 0u && pool.slot_num_pages[s2] == 3u && pool.refcnt[0] == 3u && pool.refcnt[1] == 3u);
    assert(pool.refcnt[pool.slot_pages[s2][2]] == 1u && pool.free_count == 11u);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    assert(malm_pkv_slot_acquire(&pool, &s3) == 1 && s3 == 3u);
    // 5th acquire MUST fail cleanly when all 4 slots are active
    uint32_t s4 = 99u;
    assert(malm_pkv_slot_acquire(&pool, &s4) == 0);
    assert(malm_pkv_slot_share_prefix(&pool, s3, 0u, 256u, &op, &has_copy) == 1 && has_copy == 0u);
    assert(pool.refcnt[0] == 4u);
    // Overwriting starting inside shared page 0 (start_pos=100, end_pos=300) MUST CoW-break page 0 + alloc page 1!
    assert(malm_pkv_slot_ensure_writable(&pool, s3, 100u, 300u, &op, &has_copy) == 1);
    assert(has_copy == 1u && op.src_phys_page == 0u && op.dst_phys_page != 0u && op.n_toks == 100u);
    assert(pool.refcnt[0] == 3u && pool.slot_pages[s3][0] == op.dst_phys_page && pool.refcnt[op.dst_phys_page] == 1u);
    assert(pool.slot_num_pages[s3] == 2u && pool.refcnt[pool.slot_pages[s3][1]] == 1u && pool.free_count == 9u);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    // 5. Atomic OOM check: requesting 12 more pages when only 9 are free MUST fail with ZERO leaks!
    uint32_t prev_np = pool.slot_num_pages[s3];
    uint32_t prev_free = pool.free_count;
    assert(malm_pkv_slot_ensure_writable(&pool, s3, 512u, 512u + 12u * 256u, &op, &has_copy) == 0);
    assert(pool.slot_num_pages[s3] == prev_np && pool.free_count == prev_free);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    // 6. Pool resize: grow 16 -> 32, shrink 32 -> 16 (clean), grow 16 -> 32, use high pages -> shrink rejected!
    assert(malm_pkv_resize_pool(&pool, 32u) == 1);
    assert(pool.total_pages == 32u && pool.free_count == prev_free + 16u);
    assert(malm_pkv_verify_invariants(&pool) == 1);
    assert(malm_pkv_resize_pool(&pool, 16u) == 1);
    assert(pool.total_pages == 16u && pool.free_count == prev_free);
    assert(malm_pkv_verify_invariants(&pool) == 1);

    assert(malm_pkv_resize_pool(&pool, 32u) == 1);
    // Allocate 20 more pages on Slot 3 so high pages (>=16) are definitely referenced
    assert(malm_pkv_slot_ensure_writable(&pool, s3, 512u, 512u + 20u * 256u, &op, &has_copy) == 1);
    assert(malm_pkv_verify_invariants(&pool) == 1);
    assert(malm_pkv_resize_pool(&pool, 16u) == 0); // MUST refuse shrink while high pages referenced!
    assert(pool.total_pages == 32u && malm_pkv_verify_invariants(&pool) == 1);

    // 7. Page-table GPU sync sanity check + full release returns every single page cleanly
    uint32_t pt_buf[MALM_MS_MAX_SLOTS * MALM_MS_MAX_PAGES_SLOT];
    malm_pkv_sync_table(&pool, pt_buf);
    assert(pt_buf[0] == 0u && pt_buf[1] == 1u && pt_buf[2] == 2u);
    assert(pt_buf[s1 * MALM_MS_MAX_PAGES_SLOT + 0u] == 0u);
    assert(pt_buf[s1 * MALM_MS_MAX_PAGES_SLOT + 2u] == pool.slot_pages[s1][2]);

    malm_pkv_slot_release(&pool, 0u);
    malm_pkv_slot_release(&pool, s1);
    malm_pkv_slot_release(&pool, s2);
    malm_pkv_slot_release(&pool, s3);
    assert(pool.free_count == pool.total_pages);
    for (uint32_t p = 0u; p < pool.total_pages; ++p) assert(pool.refcnt[p] == 0u);
    assert(malm_pkv_verify_invariants(&pool) == 1);
}

static void test_multislot_lifecycle_and_memory_budget(id<MTLDevice> dev, id<MTLCommandQueue> queue) {
    MalmQwen4Engine *me = [MalmQwen4Engine new];
    me->device = dev;
    me->queue = queue;
    me->max_ctx = 65536u;
    me->has_indexer = 1u;
    me->has_mtp = 1u;
    me->has_dflash2 = 1u;
    me->is_resident = 1u;
    me->kv_alloc_cap = malm_initial_kv_cap(me->max_ctx);
    assert(me->kv_alloc_cap == 4096u);

    MockBufShed mock_shed = { 0u, 0u, 0u, NULL };
    me->metal_ctx_raw = &mock_shed;
    me->set_slab_buf_shed_fn = mock_buf_shed_cb;
    me->dflash_slab = alloc_shared(dev, 4096ULL);
    me->b_df_tap    = alloc_shared(dev, (size_t)MALM_DF2_TAP_MIN_ROWS * 10240ULL * sizeof(float));
    me->df_tap_cap  = MALM_DF2_TAP_MIN_ROWS;
    me->b_df_K_ring = alloc_shared(dev, dflash2_ring_bytes());
    me->b_df_V_ring = alloc_shared(dev, dflash2_ring_bytes());
    me->b_df_logits = alloc_shared(dev, 7ULL * (size_t)MALM_DF2_NARROW_VOCAB * sizeof(float));

    me->cert_lm_capable = 1u;
    me->use_certified_lm = 1u;
    me->use_draft_shortlist = 1u;
    me->b_draft_lm_qs = alloc_shared(dev, 4096ULL);
    me->b_draft_lm_sc = alloc_shared(dev, 4096ULL);
    me->b_lm_sketch_err = alloc_shared(dev, 4096ULL);

    uint32_t cap0 = me->kv_alloc_cap;
    size_t kv0 = (size_t)cap0 * 512ULL;
    size_t sc0 = (size_t)cap0 * 32ULL;
    size_t pl0 = (size_t)engine_idx_pool_blocks(cap0) * 256ULL;
    me->b_K_cache          = alloc_shared(dev, 10ULL * kv0);
    me->b_V_cache          = alloc_shared(dev, 10ULL * kv0);
    me->b_K_scales         = alloc_shared(dev, 10ULL * sc0);
    me->b_V_scales         = alloc_shared(dev, 10ULL * sc0);
    me->b_mtp_K_cache      = alloc_shared(dev, kv0);
    me->b_mtp_V_cache      = alloc_shared(dev, kv0);
    me->b_mtp_K_scales     = alloc_shared(dev, sc0);
    me->b_mtp_V_scales     = alloc_shared(dev, sc0);
    me->b_idx_k_pool_cache = alloc_shared(dev, 11ULL * pl0);

    BOOL isParavirt = [dev.name localizedCaseInsensitiveContainsString:@"Paravirtual"];
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 48;
        NSError *err = nil;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rd error:&err];
        if (!isParavirt) assert(rset != nil);
        if (rset) {
            id<MTLBuffer> init_b[] = {
                me->b_K_cache, me->b_V_cache, me->b_K_scales, me->b_V_scales,
                me->b_mtp_K_cache, me->b_mtp_V_cache, me->b_mtp_K_scales, me->b_mtp_V_scales,
                me->b_idx_k_pool_cache,
                me->b_df_tap, me->b_df_K_ring, me->b_df_V_ring, me->b_df_logits,
                me->b_draft_lm_qs, me->b_draft_lm_sc, me->b_lm_sketch_err
            };
            for (size_t i = 0; i < sizeof(init_b) / sizeof(init_b[0]); ++i) [rset addAllocation:init_b[i]];
            [rset commit];
            [rset requestResidency];
            [queue addResidencySet:rset];
            me->engine_rset = rset;
        }
    }

    uint64_t mh = (uint64_t)(uintptr_t)(__bridge void *)me;

    // 1. Solo S=1 zero-overhead invariant: NO multislot GPU buffers allocated before ensure_ready!
    assert(malm_qwen4_max_slots(mh) == 4u);
    assert(me->ms_active == 0u);
    assert(me->b_ms_page_table == nil && me->b_ms_ple_hist == nil && me->b_ms_gdn_cstate == nil &&
           me->b_ms_gdn_S == nil && me->b_ms_idx_k_raw == nil && me->b_ms_mtp_h_pending == nil &&
           me->b_ms_pool_items == nil);
    uint64_t alloc_solo = malm_qwen4_metal_allocated_bytes(mh);

    // 2. Enter Mode C1 default 32K unified pool -> sheds DFlash2, retains CertLM, allocates 7 b_ms_* buffers!
    assert(malm_qwen4_multislot_ensure_ready(mh, 0u) == 1u);
    assert(me->ms_active == 1u);
    assert(me->kv_alloc_cap == 32768u);
    assert(me->ms_pool.total_pages == 128u && me->ms_pool.free_count == 128u);
    assert(malm_pkv_verify_invariants(&me->ms_pool) == 1);
    assert(me->df2_shed == 1u && mock_shed.is_shed == 1u);
    assert(me->b_df_tap == nil && me->b_df_K_ring == nil && me->b_df_V_ring == nil && me->b_df_logits == nil);
    // CertLM MUST stay live at 32K unified pool (sheds only >32K on tight-budget Macs!)
    assert(me->cert_lm_shed == 0u && me->use_certified_lm == 1u && me->b_draft_lm_qs != nil);
    assert(me->b_ms_page_table.length    == 4ULL * 256ULL * sizeof(uint32_t));
    assert(me->b_ms_ple_hist.length      == 4ULL * ms_ple_hist_slot_bytes());
    assert(me->b_ms_gdn_cstate.length    == 4ULL * ms_gdn_cstate_slot_bytes());
    assert(me->b_ms_gdn_S.length         == 4ULL * ms_gdn_s_slot_bytes());
    assert(me->b_ms_idx_k_raw.length     == 4ULL * ms_idx_k_raw_slot_bytes());
    assert(me->b_ms_mtp_h_pending.length == 4ULL * ms_mtp_h_slot_bytes());
    assert(me->b_ms_pool_items.length    == 260ULL * sizeof(MalmIdxPoolItem));

    uint64_t alloc_ms = malm_qwen4_metal_allocated_bytes(mh);
    assert(alloc_ms > alloc_solo);
    // Expected delta: +346.5 MiB KV (4K->32K) + 132.85 MiB ms buffers - ~25 MiB DF2 scratch = ~454 MiB
    uint64_t delta_mb = (alloc_ms - alloc_solo) / (1024ULL * 1024ULL);
    assert(delta_mb >= 400ULL && delta_mb <= 540ULL);

    // 3. Acquire all 4 slots, verify 5th rejected, verify exit_to_solo refuses while slots are active
    uint32_t sids[4] = { 99u, 99u, 99u, 99u };
    for (uint32_t i = 0u; i < 4u; ++i) {
        assert(malm_qwen4_slot_acquire(mh, &sids[i]) == 1u && sids[i] == i);
    }
    uint32_t extra_sid = 99u;
    assert(malm_qwen4_slot_acquire(mh, &extra_sid) == 0u);
    malm_qwen4_multislot_exit_to_solo(mh); // MUST be no-op while slots active!
    assert(me->ms_active == 1u && me->b_ms_gdn_S != nil);

    // 4. Release all 4 slots and exit cleanly back to solo 4K + DFlash2 unshed!
    for (uint32_t i = 0u; i < 4u; ++i) malm_qwen4_slot_release(mh, sids[i], 0u);
    assert(me->ms_pool.free_count == 128u && malm_pkv_verify_invariants(&me->ms_pool) == 1);

    malm_qwen4_multislot_exit_to_solo(mh);
    assert(me->ms_active == 0u);
    assert(me->b_ms_page_table == nil && me->b_ms_ple_hist == nil && me->b_ms_gdn_cstate == nil &&
           me->b_ms_gdn_S == nil && me->b_ms_idx_k_raw == nil && me->b_ms_mtp_h_pending == nil &&
           me->b_ms_pool_items == nil);
    assert(me->kv_alloc_cap == 4096u);
    assert(me->df2_shed == 0u && mock_shed.is_shed == 0u && me->b_df_tap != nil && me->b_df_K_ring != nil);
    assert(me->cert_lm_shed == 0u && me->use_certified_lm == 1u);

    uint64_t alloc_after_exit = malm_qwen4_metal_allocated_bytes(mh);
    int64_t drift = (int64_t)alloc_after_exit - (int64_t)alloc_solo;
    assert(drift >= -(16LL * 1024LL * 1024LL) && drift <= (16LL * 1024LL * 1024LL));

    // 5. Verify ms_max_slots cap (2) + idle set_resident(0) releases multislot buffers cleanly
    me->ms_max_slots = 2u;
    assert(malm_qwen4_max_slots(mh) == 2u);
    uint32_t a0 = 99u, a1 = 99u, a2 = 99u;
    assert(malm_qwen4_slot_acquire(mh, &a0) == 1u && a0 == 0u);
    assert(malm_qwen4_slot_acquire(mh, &a1) == 1u && a1 == 1u);
    assert(malm_qwen4_slot_acquire(mh, &a2) == 0u);
    malm_qwen4_slot_release(mh, a0, 0u);
    malm_qwen4_slot_release(mh, a1, 0u);
    assert(me->ms_active == 1u && me->b_ms_gdn_S != nil);

    malm_qwen4_set_resident(mh, 0u);
    assert(me->ms_active == 0u && me->b_ms_gdn_S == nil && me->b_ms_page_table == nil);
    malm_qwen4_set_resident(mh, 1u);
    assert(me->ms_active == 0u && me->b_ms_gdn_S == nil);
}

static void test_multislot_promote_live_cow_and_paged_qsa(
    MalmQwen4Engine *base_e,
    id<MTLBuffer> k_q8,
    id<MTLBuffer> v_q8,
    id<MTLBuffer> k_sc,
    id<MTLBuffer> v_sc
) {
    id<MTLDevice> dev = base_e->device;
    id<MTLCommandQueue> queue = base_e->queue;
    id<MTLLibrary> lib = base_e->lib;

    // ------------------------------------------------------------------------
    // Part A: malm_qwen4_slot_promote_live + Cases 1a, 1b, 2, 3 of prepare_prefix
    // ------------------------------------------------------------------------
    {
        MalmQwen4Engine *pe = [MalmQwen4Engine new];
        pe->device = dev;
        pe->queue = queue;
        pe->max_ctx = 65536u;
        pe->has_indexer = 1u;
        pe->has_mtp = 1u;
        pe->is_resident = 1u;
        pe->prefix_max_bytes = MALM_PREFIX_MAX_BYTES;
        pe->kv_alloc_cap = malm_initial_kv_cap(pe->max_ctx);
        assert(pe->kv_alloc_cap == 4096u);

        size_t kv0 = (size_t)pe->kv_alloc_cap * 512ULL;
        size_t sc0 = (size_t)pe->kv_alloc_cap * 32ULL;
        size_t pl0 = (size_t)engine_idx_pool_blocks(pe->kv_alloc_cap) * 256ULL;
        pe->b_K_cache          = alloc_shared(dev, 10ULL * kv0);
        pe->b_V_cache          = alloc_shared(dev, 10ULL * kv0);
        pe->b_K_scales         = alloc_shared(dev, 10ULL * sc0);
        pe->b_V_scales         = alloc_shared(dev, 10ULL * sc0);
        pe->b_mtp_K_cache      = alloc_shared(dev, kv0);
        pe->b_mtp_V_cache      = alloc_shared(dev, kv0);
        pe->b_mtp_K_scales     = alloc_shared(dev, sc0);
        pe->b_mtp_V_scales     = alloc_shared(dev, sc0);
        pe->b_idx_k_pool_cache = alloc_shared(dev, 11ULL * pl0);
        pe->b_idx_k_raw_cache  = alloc_shared(dev, 11ULL * (size_t)MALM_IDX_RAW_RING * 128ULL * sizeof(float));
        pe->b_gdn_S            = alloc_shared(dev, ms_gdn_s_slot_bytes());
        pe->b_gdn_cstate       = alloc_shared(dev, ms_gdn_cstate_slot_bytes());
        pe->b_ple_hist         = alloc_shared(dev, ms_ple_hist_slot_bytes());
        pe->b_mtp_h_pending    = alloc_shared(dev, ms_mtp_h_slot_bytes());
        pe->live_tokens        = (uint32_t *)calloc(pe->max_ctx, sizeof(uint32_t));
        malm_sam_init(&pe->sam, pe->max_ctx);
        malm_recycle_init(&pe->recycle);

        // Seed solo live session at live_len = 600 (2 full 256-tok pages + 88-tok partial tail!)
        const uint32_t L = 600u;
        pe->live_len    = L;
        pe->mtp_ready   = 1u;
        pe->temperature = 0.7f;
        pe->top_p       = 0.9f;
        pe->top_k       = 32u;
        pe->rng_state   = 0x123456789ABCDEF0ULL;
        for (uint32_t i = 0u; i < L; ++i) pe->live_tokens[i] = 500u + i * 3u;

        // Unique sentinels across KV, scales, MTP KV, indexer pool, indexer raw ring, and GDN/PLE/MTP state
        const uint32_t check_pos[] = { 0u, 255u, 256u, 511u, 512u, 599u };
        for (uint32_t l = 0u; l < 10u; ++l) {
            uint8_t *kl = (uint8_t *)pe->b_K_cache.contents + (size_t)l * kv0;
            uint8_t *vl = (uint8_t *)pe->b_V_cache.contents + (size_t)l * kv0;
            uint16_t *ksl = (uint16_t *)((uint8_t *)pe->b_K_scales.contents + (size_t)l * sc0);
            uint16_t *vsl = (uint16_t *)((uint8_t *)pe->b_V_scales.contents + (size_t)l * sc0);
            for (size_t ci = 0; ci < sizeof(check_pos) / sizeof(check_pos[0]); ++ci) {
                uint32_t p = check_pos[ci];
                kl[(size_t)p * 512ULL + 13] = (uint8_t)((l * 19u + p) & 0xFFu);
                vl[(size_t)p * 512ULL + 29] = (uint8_t)((l * 23u + p + 7u) & 0xFFu);
                ksl[(size_t)p * 16ULL + 5]  = (uint16_t)((l << 8) | (p & 0xFFu));
                vsl[(size_t)p * 16ULL + 11] = (uint16_t)(((l + 3u) << 8) | ((p + 9u) & 0xFFu));
            }
        }
        for (size_t ci = 0; ci < sizeof(check_pos) / sizeof(check_pos[0]); ++ci) {
            uint32_t p = check_pos[ci];
            ((uint8_t *)pe->b_mtp_K_cache.contents)[(size_t)p * 512ULL + 77] = (uint8_t)((p * 11u + 5u) & 0xFFu);
            ((uint8_t *)pe->b_mtp_V_cache.contents)[(size_t)p * 512ULL + 88] = (uint8_t)((p * 13u + 9u) & 0xFFu);
            ((uint16_t *)pe->b_mtp_K_scales.contents)[(size_t)p * 16ULL + 2] = (uint16_t)(0x3C00u ^ (p & 0xFFu));
            ((uint16_t *)pe->b_mtp_V_scales.contents)[(size_t)p * 16ULL + 9] = (uint16_t)(0x3900u ^ (p & 0xFFu));
        }
        for (uint32_t l = 0u; l < 11u; ++l) {
            uint16_t *pl = (uint16_t *)((uint8_t *)pe->b_idx_k_pool_cache.contents + (size_t)l * pl0);
            pl[0]                         = (uint16_t)(0xA000u + l);
            pl[(size_t)149u * 128ULL + 5] = (uint16_t)(0xB000u + l); // block 149 is inside partial page 2!
            float *rl = (float *)pe->b_idx_k_raw_cache.contents + (size_t)l * MALM_IDX_RAW_RING * 128ULL;
            for (uint32_t p = L - 16u; p < L; ++p) {
                rl[(size_t)(p & (MALM_IDX_RAW_RING - 1u)) * 128ULL + 3u] = (float)(l * 1000u + p);
            }
        }
        memset(pe->b_gdn_S.contents,         0xA1, ms_gdn_s_slot_bytes());
        memset(pe->b_gdn_cstate.contents,    0xB2, ms_gdn_cstate_slot_bytes());
        memset(pe->b_ple_hist.contents,      0xC3, ms_ple_hist_slot_bytes());
        memset(pe->b_mtp_h_pending.contents, 0xD4, ms_mtp_h_slot_bytes());

        uint64_t ph = (uint64_t)(uintptr_t)(__bridge void *)pe;

        // 1. Promote solo live state -> Slot 0 (identity pages {0, 1, 2}, KV grown 4K->32K preserving all 600 toks!)
        uint32_t sid0 = 99u;
        assert(malm_qwen4_slot_promote_live(ph, &sid0) == 1u && sid0 == 0u);
        assert(pe->ms_active == 1u && pe->live_len == 0u && pe->kv_alloc_cap == 32768u);
        assert(pe->ms_pool.slot_num_pages[0] == 3u && pe->ms_pool.slot_len[0] == L);
        assert(pe->ms_pool.slot_pages[0][0] == 0u && pe->ms_pool.slot_pages[0][1] == 1u && pe->ms_pool.slot_pages[0][2] == 2u);
        assert(malm_pkv_verify_invariants(&pe->ms_pool) == 1);
        assert(pe->ms_slots[0].len == L && pe->ms_slots[0].mtp_ready == 1u);
        assert(fabsf(pe->ms_slots[0].temperature - 0.7f) < 1e-6f && pe->ms_slots[0].top_k == 32u);
        assert(pe->ms_slots[0].rng_state == 0x123456789ABCDEF0ULL);
        assert(pe->ms_slots[0].tokens[0] == 500u && pe->ms_slots[0].tokens[L - 1u] == 500u + (L - 1u) * 3u);
        assert(((const uint8_t *)pe->b_ms_gdn_S.contents)[0] == 0xA1u);
        assert(((const uint8_t *)pe->b_ms_gdn_S.contents)[ms_gdn_s_slot_bytes() - 1u] == 0xA1u);
        assert(((const uint8_t *)pe->b_ms_gdn_cstate.contents)[0] == 0xB2u);
        assert(((const uint8_t *)pe->b_ms_ple_hist.contents)[0] == 0xC3u);
        assert(((const uint8_t *)pe->b_ms_mtp_h_pending.contents)[0] == 0xD4u);
        for (uint32_t l = 0u; l < 11u; ++l) {
            const float *ms_rl = (const float *)pe->b_ms_idx_k_raw.contents + (size_t)l * MALM_MS_IDX_RAW_SLOTS * 128ULL;
            for (uint32_t p = L - 16u; p < L; ++p) {
                assert(ms_rl[(size_t)(p & MALM_MS_IDX_RAW_MASK) * 128ULL + 3u] == (float)(l * 1000u + p));
            }
        }

        // Verify KV + indexer pool preserved across 4K -> 32K growth
        size_t kv32 = 32768ULL * 512ULL;
        size_t sc32 = 32768ULL * 32ULL;
        size_t pl32 = (size_t)engine_idx_pool_blocks(32768u) * 256ULL;
        assert(((const uint8_t *)pe->b_K_cache.contents)[9ULL * kv32 + 599ULL * 512ULL + 13] == (uint8_t)((9u * 19u + 599u) & 0xFFu));
        assert(((const uint8_t *)pe->b_mtp_K_cache.contents)[599ULL * 512ULL + 77] == (uint8_t)((599u * 11u + 5u) & 0xFFu));
        assert(((const uint16_t *)((const uint8_t *)pe->b_idx_k_pool_cache.contents + 10ULL * pl32))[149ULL * 128ULL + 5] == (uint16_t)(0xB000u + 10u));

        // Build query prompt sharing first 600 tokens + 100 new tokens
        uint32_t qtoks[700];
        for (uint32_t i = 0u; i < L; ++i) qtoks[i] = 500u + i * 3u;
        for (uint32_t i = L; i < 700u; ++i) qtoks[i] = 80000u + i;

        // 2. Case 1a: Live sibling exact-length match -> pages 0,1 zero-copy CoW shared + partial page 2 copied!
        uint32_t sid1 = 99u, matched = 0u, src = 0u;
        assert(malm_qwen4_slot_acquire(ph, &sid1) == 1u && sid1 == 1u);
        assert(malm_qwen4_slot_prepare_prefix(ph, sid1, qtoks, 700u, 0u, &matched, &src) == 1u);
        assert(matched == L && src == 1u);
        assert(pe->ms_pool.slot_pages[sid1][0] == 0u && pe->ms_pool.slot_pages[sid1][1] == 1u);
        uint32_t s1_p2 = pe->ms_pool.slot_pages[sid1][2];
        assert(s1_p2 != 2u && pe->ms_pool.refcnt[0] == 2u && pe->ms_pool.refcnt[1] == 2u);
        assert(pe->ms_pool.refcnt[2] == 1u && pe->ms_pool.refcnt[s1_p2] == 1u);
        assert(malm_pkv_verify_invariants(&pe->ms_pool) == 1);
        // Verify partial tail token 599 (offset 87 inside s1_p2) and block 149 (offset 21 inside s1_p2) copied bit-exact!
        uint32_t phys_599_s1 = (s1_p2 << MALM_MS_PAGE_SHIFT) + 87u;
        uint32_t phys_blk149_s1 = (s1_p2 << MALM_MS_PAGE_BLK_SHIFT) + 21u;
        assert(((const uint8_t *)pe->b_K_cache.contents)[9ULL * kv32 + (size_t)phys_599_s1 * 512ULL + 13] == (uint8_t)((9u * 19u + 599u) & 0xFFu));
        assert(((const uint8_t *)pe->b_V_cache.contents)[4ULL * kv32 + (size_t)phys_599_s1 * 512ULL + 29] == (uint8_t)((4u * 23u + 599u + 7u) & 0xFFu));
        assert(((const uint16_t *)((const uint8_t *)pe->b_K_scales.contents + 7ULL * sc32))[(size_t)phys_599_s1 * 16ULL + 5] == (uint16_t)((7u << 8) | (599u & 0xFFu)));
        assert(((const uint8_t *)pe->b_mtp_K_cache.contents)[(size_t)phys_599_s1 * 512ULL + 77] == (uint8_t)((599u * 11u + 5u) & 0xFFu));
        assert(((const uint16_t *)((const uint8_t *)pe->b_idx_k_pool_cache.contents + 10ULL * pl32))[(size_t)phys_blk149_s1 * 128ULL + 5] == (uint16_t)(0xB000u + 10u));
        assert(((const uint8_t *)pe->b_ms_gdn_S.contents)[(size_t)sid1 * ms_gdn_s_slot_bytes()] == 0xA1u);
        assert(((const uint8_t *)pe->b_ms_ple_hist.contents)[(size_t)sid1 * ms_ple_hist_slot_bytes()] == 0xC3u);

        // Save 600-tok snapshot to RAM prefix cache on release of Slot 1
        malm_qwen4_slot_release(ph, sid1, 1u);
        assert(pe->ms_pool.refcnt[0] == 1u && pe->ms_pool.refcnt[1] == 1u && pe->prefix_slots[0].len == L);

        // 3. Case 1b: Slot 0 advances past 600 (mutated GDN state 0xDD!), Slot 2 enters ->
        //    MUST zero-copy CoW share pages 0,1 with Slot 0 while taking GDN state 0xA1 from RAM snapshot!
        pe->ms_slots[0].len = 650u;
        pe->ms_pool.slot_len[0] = 650u;
        memset(pe->b_ms_gdn_S.contents, 0xDD, 64);

        uint32_t sid2 = 99u;
        assert(malm_qwen4_slot_acquire(ph, &sid2) == 1u);
        assert(malm_qwen4_slot_prepare_prefix(ph, sid2, qtoks, 700u, 0u, &matched, &src) == 1u);
        assert(matched == L && src == 1u);
        assert(pe->ms_pool.slot_pages[sid2][0] == 0u && pe->ms_pool.slot_pages[sid2][1] == 1u);
        assert(pe->ms_pool.refcnt[0] == 2u && pe->ms_pool.refcnt[1] == 2u);
        assert(((const uint8_t *)pe->b_ms_gdn_S.contents)[(size_t)sid2 * ms_gdn_s_slot_bytes()] == 0xA1u); // NOT 0xDD!
        assert(malm_pkv_verify_invariants(&pe->ms_pool) == 1);

        // 4. Case 2: Release all live siblings -> Slot 3 scatter-copies from RAM snapshot into fresh private pages!
        malm_qwen4_slot_release(ph, sid0, 0u);
        malm_qwen4_slot_release(ph, sid2, 0u);
        assert(pe->ms_pool.free_count == pe->ms_pool.total_pages);

        uint32_t sid3 = 99u;
        assert(malm_qwen4_slot_acquire(ph, &sid3) == 1u);
        assert(malm_qwen4_slot_prepare_prefix(ph, sid3, qtoks, 700u, 0u, &matched, &src) == 1u);
        assert(matched == L && src == 1u);
        assert(pe->ms_pool.slot_num_pages[sid3] == 3u);
        uint32_t p0_s3 = pe->ms_pool.slot_pages[sid3][0];
        uint32_t p2_s3 = pe->ms_pool.slot_pages[sid3][2];
        assert(pe->ms_pool.refcnt[p0_s3] == 1u && pe->ms_pool.refcnt[p2_s3] == 1u);
        uint32_t phys_599_s3 = (p2_s3 << MALM_MS_PAGE_SHIFT) + 87u;
        assert(((const uint8_t *)pe->b_K_cache.contents)[9ULL * kv32 + (size_t)phys_599_s3 * 512ULL + 13] == (uint8_t)((9u * 19u + 599u) & 0xFFu));
        assert(((const uint8_t *)pe->b_mtp_K_cache.contents)[(size_t)phys_599_s3 * 512ULL + 77] == (uint8_t)((599u * 11u + 5u) & 0xFFu));
        assert(((const uint8_t *)pe->b_ms_gdn_S.contents)[(size_t)sid3 * ms_gdn_s_slot_bytes()] == 0xA1u);

        // 5. Case 3: Cold start with non-matching tokens -> matched=0, cache_source=0, zeroed GPU state!
        qtoks[0] = 999999u;
        uint32_t sid_cold = 99u;
        assert(malm_qwen4_slot_acquire(ph, &sid_cold) == 1u);
        memset((uint8_t *)pe->b_ms_gdn_S.contents + (size_t)sid_cold * ms_gdn_s_slot_bytes(), 0xEE, 64);
        assert(malm_qwen4_slot_prepare_prefix(ph, sid_cold, qtoks, 700u, 0u, &matched, &src) == 1u);
        assert(matched == 0u && src == 0u && pe->ms_slots[sid_cold].len == 0u && pe->ms_slots[sid_cold].mtp_ready == 0u);
        assert(((const uint8_t *)pe->b_ms_gdn_S.contents)[(size_t)sid_cold * ms_gdn_s_slot_bytes()] == 0x00u);

        malm_qwen4_slot_release(ph, sid3, 0u);
        malm_qwen4_slot_release(ph, sid_cold, 0u);
        malm_qwen4_multislot_exit_to_solo(ph);
        assert(pe->ms_active == 0u && pe->kv_alloc_cap == 4096u);
    }

    // ------------------------------------------------------------------------
    // Part B: Verify all 10 multislot PSOs compile/load + ms_encode_qsa_attention
    //         mixed dense (pos=600,601) + sparse (pos=2100,2101) with scrambled pages!
    // ------------------------------------------------------------------------
    {
        base_e->p_ple_conv_inject_ms            = make_pso(dev, lib, @"ple_dilated_conv_inject_multislot");
        base_e->p_gdn_conv1d_ms                 = make_pso(dev, lib, @"gdn_conv1d_silu_multislot");
        base_e->p_gdn_recur_ms_bf16             = make_pso(dev, lib, @"gdn_recurrence_multislot_bf16");
        base_e->p_qsa_qknorm_rope_kvstore_ms_q8 = make_pso(dev, lib, @"qsa_qknorm_rope_kvstore_multislot_q8");
        base_e->p_qsa_idx_qk_store_ms           = make_pso(dev, lib, @"qsa_indexer_qk_store_multislot");
        base_e->p_qsa_idx_pool_ms               = make_pso(dev, lib, @"qsa_indexer_pool_blocks_multislot");
        base_e->p_qsa_idx_score_ms              = make_pso(dev, lib, @"qsa_indexer_score_blocks_multislot");
        base_e->p_qsa_idx_topk512_ms            = make_pso(dev, lib, @"qsa_indexer_topk512_multislot");
        base_e->p_qsa_idx_union_ms              = make_pso(dev, lib, @"qsa_indexer_union_topk512_multislot");
        base_e->p_ple_hist_adv_ms               = make_pso(dev, lib, @"ple_hist_advance_multislot");
        base_e->p_gdn_conv1d_adv_all30_ms       = make_pso(dev, lib, @"gdn_conv1d_adv_all30_multislot");
        assert(base_e->p_ple_conv_inject_ms && base_e->p_gdn_conv1d_ms && base_e->p_gdn_recur_ms_bf16 &&
               base_e->p_qsa_qknorm_rope_kvstore_ms_q8 && base_e->p_qsa_idx_qk_store_ms &&
               base_e->p_qsa_idx_pool_ms && base_e->p_qsa_idx_score_ms && base_e->p_qsa_idx_topk512_ms &&
               base_e->p_qsa_idx_union_ms && base_e->p_ple_hist_adv_ms && base_e->p_gdn_conv1d_adv_all30_ms);

        // Set up scrambled physical page table across 32 pages (8192 tokens)
        id<MTLBuffer> b_pt = alloc_shared(dev, (size_t)MALM_MS_MAX_SLOTS * MALM_MS_MAX_PAGES_SLOT * sizeof(uint32_t));
        uint32_t *pt = (uint32_t *)b_pt.contents;
        memset(pt, 0, b_pt.length);
        // Slot 0 (dense, len=602): logical pages 0..2 -> physical pages {5, 2, 7}
        const uint32_t s0_pgs[3] = { 5u, 2u, 7u };
        for (uint32_t i = 0u; i < 3u; ++i) pt[0u * MALM_MS_MAX_PAGES_SLOT + i] = s0_pgs[i];
        // Slot 1 (sparse > 2051, len=2102): logical pages 0..8 -> physical pages {1, 8, 3, 6, 4, 9, 10, 11, 12}
        const uint32_t s1_pgs[9] = { 1u, 8u, 3u, 6u, 4u, 9u, 10u, 11u, 12u };
        for (uint32_t i = 0u; i < 9u; ++i) pt[1u * MALM_MS_MAX_PAGES_SLOT + i] = s1_pgs[i];
        base_e->b_ms_page_table = b_pt;

        // Deterministic indexer Q & K_pool so top-512 block selection is unambiguous for Slot 1
        uint32_t seed = 0x55AA1234u;
        float *iq = (float *)base_e->b_idx_q_rot.contents;
        for (uint32_t i = 0u; i < 4u * 512u; ++i) iq[i] = st_randf(&seed, -0.5f, 0.5f);
        __fp16 *kp = (__fp16 *)base_e->b_idx_k_pool_cache.contents;
        for (uint32_t i = 0u; i < 2048u * 128u; ++i) kp[i] = (__fp16)st_randf(&seed, -0.5f, 0.5f);

        MalmBatchMeta meta;
        memset(&meta, 0, sizeof(meta));
        meta.B = 4u;
        meta.n_slots = 2u;
        meta.chunk_mode = 0u;
        meta.mode = 0u;
        meta.max_pages_per_slot = MALM_MS_MAX_PAGES_SLOT;
        meta.max_ctx_pages = 32u;
        meta.kv_stride_toks = base_e->max_ctx;
        meta.idx_pool_stride_blks = base_e->max_ctx >> 2;
        meta.raw_ring_stride = MALM_MS_IDX_RAW_SLOTS;
        meta.raw_ring_mask = MALM_MS_IDX_RAW_MASK;
        meta.max_b_scores = (525u + 7u) & ~7u;
        const uint32_t row_sids[4] = { 0u, 0u, 1u, 1u };
        const uint32_t row_pos[4]  = { 600u, 601u, 2100u, 2101u };
        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            meta.slot_id[bi] = row_sids[bi];
            meta.pos[bi]     = row_pos[bi];
        }

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ms_encode_qsa_attention(
            base_e, enc, 0u,
            k_q8, v_q8, k_sc, v_sc,
            0ULL, 0ULL,
            &meta, 1u, 525u, 2102u, 0u
        );
        finish(cb, enc);

        // Verify dense rows (bi=0,1) selected exact physical tokens [0..pos] via scrambled page table,
        // sparse rows (bi=2,3) selected <= 2051 unique physical tokens in Slot 1's pages,
        // AND every row's GPU output matches CPU FP32 reference!
        const uint32_t *sel_pos = (const uint32_t *)base_e->b_idx_sel_pos.contents;
        const uint32_t *sel_len = (const uint32_t *)base_e->b_idx_sel_len.contents;
        const float *gpu_o      = (const float *)base_e->b_attn_o.contents;
        float ref_o[4096];

        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            uint32_t n_sel = sel_len[bi];
            const uint32_t *row_sel = sel_pos + (size_t)bi * MALM_QSA_MAX_SEL;
            if (bi < 2u) {
                // Dense row: exact count = pos + 1 and exact physical token order!
                assert(n_sel == row_pos[bi] + 1u);
                for (uint32_t lt = 0u; lt < n_sel; ++lt) {
                    uint32_t exp_phys = (s0_pgs[lt >> 8] << 8) | (lt & 255u);
                    assert(row_sel[lt] == exp_phys);
                }
            } else {
                // Sparse row (>2051): 512 blocks * 4 + tail = 2048 + (pos + 1 - (n_vis * 4))
                uint32_t n_vis = (row_pos[bi] + 1u) >> 2;
                uint32_t tail  = (row_pos[bi] + 1u) - (n_vis << 2);
                assert(n_sel == 512u * 4u + tail);
            }
            cpu_qsa_attn_row_q8(
                (const float *)base_e->b_Q_rot.contents  + (size_t)bi * 4096ULL,
                (const float *)base_e->b_G_attn.contents + (size_t)bi * 4096ULL,
                (const int8_t *)k_q8.contents,
                (const int8_t *)v_q8.contents,
                (const __fp16 *)k_sc.contents,
                (const __fp16 *)v_sc.contents,
                row_sel, n_sel, ref_o
            );
            assert_close("ms_encode_qsa_attention_paged", gpu_o + (size_t)bi * 4096ULL, ref_o, 4096u, 5e-3f);
        }

        // Verify B=8 Shared-KV MMA union across CoW-shared pages + exact 4-tok block tail boundary (pos % 4 = 0,1,2,3)!
        // Slot 0 and Slot 1 CoW-share physical pages {1, 8} (logical pages 0..1) and diverge on later pages.
        const uint32_t cow_s0[3] = { 1u, 8u, 7u };
        const uint32_t cow_s1[9] = { 1u, 8u, 3u, 6u, 4u, 9u, 10u, 11u, 12u };
        for (uint32_t i = 0u; i < 3u; ++i) pt[0u * MALM_MS_MAX_PAGES_SLOT + i] = cow_s0[i];
        for (uint32_t i = 0u; i < 9u; ++i) pt[1u * MALM_MS_MAX_PAGES_SLOT + i] = cow_s1[i];
        for (uint32_t i = 0u; i < 8u * 512u; ++i) iq[i] = st_randf(&seed, -0.5f, 0.5f);

        meta.B = 8u;
        meta.n_slots = 2u;
        const uint32_t row8_sids[8] = { 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u };
        const uint32_t row8_pos[8]  = { 600u, 601u, 602u, 603u, 2100u, 2101u, 2102u, 2103u };
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            meta.slot_id[bi] = row8_sids[bi];
            meta.pos[bi]     = row8_pos[bi];
        }
        meta.max_b_scores = (526u + 7u) & ~7u;

        id<MTLCommandBuffer> cb8 = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc8 = [cb8 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ms_encode_qsa_attention(
            base_e, enc8, 0u,
            k_q8, v_q8, k_sc, v_sc,
            0ULL, 0ULL,
            &meta, 1u, 526u, 2104u, 0u
        );
        finish(cb8, enc8);

        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            uint32_t n_sel = sel_len[bi];
            const uint32_t *row_sel = sel_pos + (size_t)bi * MALM_QSA_MAX_SEL;
            cpu_qsa_attn_row_q8(
                (const float *)base_e->b_Q_rot.contents  + (size_t)bi * 4096ULL,
                (const float *)base_e->b_G_attn.contents + (size_t)bi * 4096ULL,
                (const int8_t *)k_q8.contents,
                (const int8_t *)v_q8.contents,
                (const __fp16 *)k_sc.contents,
                (const __fp16 *)v_sc.contents,
                row_sel, n_sel, ref_o
            );
            assert_close("ms_encode_qsa_shared_mma_cow_b8", gpu_o + (size_t)bi * 4096ULL, ref_o, 4096u, 5e-3f);
        }
        base_e->b_ms_page_table = nil;
    }
}

typedef struct {
    uint32_t slot0_calls;
    uint32_t slot1_calls;
    uint32_t saw_invalid;
} ScriptedEosCtx;

static ScriptedEosCtx g_eos_test_ctx;

static int scripted_eos_wave_fn(
    MalmQwen4Engine *e,
    const uint32_t *w_sids,
    const uint32_t *w_pos,
    uint32_t B_w,
    uint32_t *out_vocab,
    uint32_t *out_n_base,
    uint32_t *out_spec_base
) {
    *out_vocab = 248320u;
    *out_n_base = 248320u;
    *out_spec_base = 248320u;
    const uint32_t *in_toks = (const uint32_t *)e->b_tokens_in.contents;
    float *logits = (float *)e->b_logits.contents;
    for (uint32_t bi = 0u; bi < B_w; ++bi) {
        if (w_sids[bi] == 0u) g_eos_test_ctx.slot0_calls++;
        if (w_sids[bi] == 1u) g_eos_test_ctx.slot1_calls++;
        if (in_toks[bi] >= 248320u) g_eos_test_ctx.saw_invalid++;
        memset(logits + (size_t)bi * 248320ULL, 0, 248320ULL * sizeof(float));
        // Slot 0 drafts EOS (248046) on wave 0 (pos == 128); Slot 1 always drafts token 33
        uint32_t pred = (w_sids[bi] == 0u && w_pos[bi] == 128u) ? 248046u : 33u;
        logits[(size_t)bi * 248320ULL + pred] = 1.0f;
    }
    return 1;
}

static void test_multislot_codex_regressions(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> dummy_pso) {
    // 1. EOS slot permanently stops drafting across remaining MTP waves (never reads uninit draft_toks[s][2])
    {
        MalmQwen4Engine *we = [MalmQwen4Engine new];
        we->device = dev;
        we->b_R = alloc_shared(dev, 32ULL * 8192ULL * sizeof(float));
        we->b_logits = alloc_shared(dev, 2ULL * 248320ULL * sizeof(float));
        we->b_tokens_in = alloc_shared(dev, 8ULL * sizeof(uint32_t));
        we->b_ms_mtp_h_pending = alloc_shared(dev, 2ULL * 8192ULL * sizeof(float));
        assert(we->b_R && we->b_logits && we->b_tokens_in && we->b_ms_mtp_h_pending);

        uint32_t slot_ids[2] = { 0u, 1u };
        uint32_t pos0[MALM_MS_MAX_SLOTS] = { 128u, 128u, 0u, 0u };
        uint32_t K_slot[MALM_MS_MAX_SLOTS] = { 3u, 3u, 0u, 0u };
        uint32_t tj_used[MALM_MS_MAX_SLOTS] = { 0u, 0u, 0u, 0u };
        uint32_t draft_toks[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH];
        uint32_t draft_q_ids[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH][256];
        float    draft_q_probs[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH][256];
        uint32_t draft_q_keep[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH];
        float    draft_q_chosen_p[MALM_MS_MAX_SLOTS][MALM_MS_MAX_BATCH];
        uint32_t actual_K[MALM_MS_MAX_SLOTS] = { 0u, 0u, 0u, 0u };
        uint32_t ran_wave0[MALM_MS_MAX_SLOTS] = { 0u, 0u, 0u, 0u };

        // Poison draft_toks with 0xAAAAAAAA to prove uninitialized entries are never read!
        memset(draft_toks, 0xAA, sizeof(draft_toks));
        draft_toks[0][0] = 10u;
        draft_toks[1][0] = 11u;
        memset(&g_eos_test_ctx, 0, sizeof(g_eos_test_ctx));

        ms_draft_mtp_waves(
            we, scripted_eos_wave_fn, slot_ids, 2u, pos0, K_slot, 3u, tj_used,
            draft_toks, draft_q_ids, draft_q_probs, draft_q_keep, draft_q_chosen_p,
            actual_K, ran_wave0
        );
        assert(g_eos_test_ctx.saw_invalid == 0u);
        assert(g_eos_test_ctx.slot0_calls == 1u); // ran wave 0 only, stopped permanently after EOS!
        assert(g_eos_test_ctx.slot1_calls == 3u); // sibling completed all 3 waves
        assert(actual_K[0] == 1u && draft_toks[0][1] == 248046u);
        assert(actual_K[1] == 3u && draft_toks[1][1] == 33u && draft_toks[1][2] == 33u && draft_toks[1][3] == 33u);

        // Also test slot starting with EOS as last_tok -> 0 waves!
        memset(draft_toks, 0xAA, sizeof(draft_toks));
        draft_toks[0][0] = 248044u;
        draft_toks[1][0] = 11u;
        memset(actual_K, 0, sizeof(actual_K));
        memset(ran_wave0, 0, sizeof(ran_wave0));
        memset(&g_eos_test_ctx, 0, sizeof(g_eos_test_ctx));
        ms_draft_mtp_waves(
            we, scripted_eos_wave_fn, slot_ids, 2u, pos0, K_slot, 3u, tj_used,
            draft_toks, draft_q_ids, draft_q_probs, draft_q_keep, draft_q_chosen_p,
            actual_K, ran_wave0
        );
        assert(g_eos_test_ctx.saw_invalid == 0u && g_eos_test_ctx.slot0_calls == 0u && g_eos_test_ctx.slot1_calls == 3u);
        assert(actual_K[0] == 0u && actual_K[1] == 3u);
    }

    // 2. Direct 4K batch entry & exit unconditionally invalidates stale solo cache/spec state
    {
        MalmQwen4Engine *se = [MalmQwen4Engine new];
        se->device = dev;
        se->queue = queue;
        se->max_ctx = 4096u;
        se->is_resident = 1u;
        se->has_indexer = 1u;
        se->has_mtp = 1u;
        uint64_t sh = (uint64_t)(uintptr_t)(__bridge void *)se;
        assert(malm_qwen4_fit_kv_cap_reset(se, 4096u, 0u));
        se->live_tokens = (uint32_t *)calloc(4096u, sizeof(uint32_t));
        se->live_len = 128u;
        se->mtp_ready = 1u;
        se->gdn_tape_pending = 1u;
        se->df_ring_len = 64u;
        memset(se->b_K_cache.contents, 11, 128u * 512u);

        assert(malm_qwen4_multislot_ensure_ready(sh, 4096u) == 1u);
        // Must already be invalidated on direct entry (not slot_promote_live)!
        assert(se->live_len == 0u && se->mtp_ready == 0u && se->gdn_tape_pending == 0u && se->df_ring_len == 0u);

        uint32_t sid0 = 99u, sid1 = 99u, matched = 0u, csrc = 0u;
        uint32_t p_a[2048], p_b[2048];
        for (uint32_t i = 0u; i < 2048u; ++i) { p_a[i] = 100u + i; p_b[i] = 5000u + i; }

        // 3. Admission budget reservation + zero-side-effect can_admit pre-check:
        //    disjoint 1865 + 352 = 2217 (9 pages each) CANNOT coexist in 16 pages!
        assert(malm_qwen4_slot_acquire(sh, &sid0) == 1u);
        assert(malm_qwen4_slot_prepare_prefix(sh, sid0, p_a, 1865u, 0u, &matched, &csrc) == 1u && matched == 0u);
        assert(malm_qwen4_slot_commit_budget(sh, sid0, 1865u + 352u) == 1u);

        uint64_t hits_pre_can = se->prefix_hits;
        uint32_t free_pre_can = se->ms_pool.free_count;
        assert(malm_qwen4_multislot_can_admit(sh, p_b, 1865u, 1865u + 352u) == 0u);
        assert(se->prefix_hits == hits_pre_can && se->ms_pool.free_count == free_pre_can);

        assert(malm_qwen4_slot_acquire(sh, &sid1) == 1u);
        assert(malm_qwen4_slot_prepare_prefix(sh, sid1, p_b, 1865u, 0u, &matched, &csrc) == 1u && matched == 0u);
        // 9 + 9 = 18 > 16 physical pages -> MUST refuse admission cleanly!
        assert(malm_qwen4_slot_commit_budget(sh, sid1, 1865u + 352u) == 0u);
        malm_qwen4_slot_release(sh, sid1, 0u);

        // Now populate Slot 0's 1865 tokens (8 pages: 7 full shared + 1 partial tail) and verify CoW sibling CAN coexist!
        MalmPageCopyOp cop;
        uint32_t has_cop = 0u;
        assert(malm_pkv_slot_ensure_writable(&se->ms_pool, sid0, 0u, 1865u, &cop, &has_cop) == 1);
        memcpy(se->ms_slots[sid0].tokens, p_a, 1865u * sizeof(uint32_t));
        se->ms_slots[sid0].len = se->ms_pool.slot_len[sid0] = 1865u;
        se->ms_slots[sid0].mtp_ready = 1u;
        memset((uint8_t *)se->b_K_cache.contents + (size_t)malm_pkv_phys_tok(&se->ms_pool, sid0, 0u) * 512ULL, 42, 256u * 512u);

        // 3b. slot_prefill_chunk MUST reject start_pos != slot->len with MALM_ERR_INVALID_STATE
        {
            uint32_t bad_pos = 0u, bad_tok = 0u;
            se->p_ple_conv_inject_ms = dummy_pso;
            se->p_gdn_conv1d_ms = dummy_pso;
            se->p_gdn_recur_ms_bf16 = dummy_pso;
            se->p_qsa_qknorm_rope_kvstore_ms_q8 = dummy_pso;
            se->p_qsa_idx_topk512_ms = dummy_pso;
            assert(malm_qwen4_slot_prefill_chunk(sh, sid0, p_a, 1900u, 100u, 64u, &bad_pos, &bad_tok) == -1);
            assert(malm_qwen4_last_error(sh) == MALM_ERR_INVALID_STATE);
            se->p_ple_conv_inject_ms = nil;
            se->p_gdn_conv1d_ms = nil;
            se->p_gdn_recur_ms_bf16 = nil;
            se->p_qsa_qknorm_rope_kvstore_ms_q8 = nil;
            se->p_qsa_idx_topk512_ms = nil;
        }

        // Build sibling sharing exact first 1865 tokens + 32 new tokens -> CoW-shares 7 full pages!
        uint32_t p_cow[2048];
        memcpy(p_cow, p_a, 1865u * sizeof(uint32_t));
        for (uint32_t i = 1865u; i < 1897u; ++i) p_cow[i] = 90000u + i;
        hits_pre_can = se->prefix_hits;
        free_pre_can = se->ms_pool.free_count;
        assert(malm_qwen4_multislot_can_admit(sh, p_cow, 1897u, 1897u + 320u) == 1u);
        assert(se->prefix_hits == hits_pre_can && se->ms_pool.free_count == free_pre_can);

        assert(malm_qwen4_slot_acquire(sh, &sid1) == 1u);
        assert(malm_qwen4_slot_prepare_prefix(sh, sid1, p_cow, 1897u, 0u, &matched, &csrc) == 1u && matched == 1865u);
        // 7 shared + 2 private tails = 9 used + 1 future(s0) + 1 future(s1) = 11 <= 16 -> ADMITTED!
        assert(malm_qwen4_slot_commit_budget(sh, sid1, 1897u + 320u) == 1u);
        // Both slots can now write all the way through their full reserved budgets without running out of pages!
        assert(malm_pkv_slot_ensure_writable(&se->ms_pool, sid0, 1865u, 1865u + 352u, &cop, &has_cop) == 1);
        assert(malm_pkv_slot_ensure_writable(&se->ms_pool, sid1, 1865u, 1897u + 320u, &cop, &has_cop) == 1);
        assert(malm_pkv_verify_invariants(&se->ms_pool) == 1);

        malm_qwen4_slot_release(sh, sid0, 0u);
        malm_qwen4_slot_release(sh, sid1, 0u);

        // Re-inject stale solo fields before 4K->4K exit_to_solo to verify exit unconditionally clears them too
        se->live_len = 128u;
        se->live_img_sig = 0x123456ULL;
        se->rope_pos_delta = -42;
        se->mrope_active = 1u;
        se->mtp_ready = 1u;
        se->gdn_tape_pending = 1u;
        se->df_ring_len = 32u;
        malm_qwen4_multislot_exit_to_solo(sh);
        assert(se->ms_active == 0u && se->kv_alloc_cap == 4096u);
        assert(se->live_len == 0u && se->live_img_sig == 0ULL && se->rope_pos_delta == 0 && se->mrope_active == 0u);
        assert(se->mtp_ready == 0u && se->gdn_tape_pending == 0u && se->df_ring_len == 0u);

        // 4. slot_promote_live MUST reject solo multimodal/M-RoPE state cleanly
        {
            uint32_t psid = 99u;
            se->live_len = 64u;
            se->rope_pos_delta = -12;
            assert(malm_qwen4_slot_promote_live(sh, &psid) == 0u);
            assert(malm_qwen4_last_error(sh) == MALM_ERR_INVALID_STATE && se->ms_active == 0u);
            se->rope_pos_delta = 0;
            se->live_img_sig = 0xBEEFULL;
            assert(malm_qwen4_slot_promote_live(sh, &psid) == 0u);
            assert(malm_qwen4_last_error(sh) == MALM_ERR_INVALID_STATE && se->ms_active == 0u);
            se->live_img_sig = 0ULL;
            se->live_len = 0u;
        }

        // Follow-up matching old solo tokens must NOT get a stale live prefix hit!
        uint64_t hits_before = se->prefix_hits;
        uint64_t saved_before = se->prefix_tokens_saved;
        uint32_t p_old[132];
        memset(p_old, 0, sizeof(p_old));
        se->test_force_prefill_batch_err_once = 1u;
        (void)malm_qwen4_prefill_cached_ex(sh, p_old, 132u, 0u, 1u);
        assert(se->prefix_hits == hits_before && se->prefix_tokens_saved == saved_before);

        // 5. Defensive solo-prefill guard: calling solo prefill while ms_active==1 MUST tear down
        //    multislot buffers and invalidate ms_pool so kv_alloc_cap can never desync from ms_pool!
        assert(malm_qwen4_multislot_ensure_ready(sh, 4096u) == 1u);
        assert(se->ms_active == 1u && se->b_ms_page_table != nil);
        se->test_force_prefill_batch_err_once = 1u;
        (void)malm_qwen4_prefill_cached_ex(sh, p_old, 132u, 0u, 1u);
        assert(se->ms_active == 0u && se->b_ms_page_table == nil && se->b_ms_gdn_S == nil);
    }
}

static void test_dflash2_attachment_fingerprint(id<MTLDevice> dev) {
    MalmQwen4Engine *e = [MalmQwen4Engine new];
    e->device = dev;
    e->cert_lm_capable = 1u;
    e->n_slabs = 5u; // Drafter references become engine-global indices on attachment.
    uint64_t h = (uint64_t)(uintptr_t)(__bridge void *)e;
    id<MTLBuffer> slab = alloc_shared(dev, 2ULL * 1024ULL * 1024ULL);
    assert(slab);
    memset(slab.contents, 0, slab.length);
    MalmTensorRef refs[MALM_DFLASH2_TOTAL_SLOTS] = {0};
    refs[0].elem_type = 12u;
    refs[0].offset = 8192u; // Outside the 32 strided slab samples.

    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/malm_df_fingerprint_%d", (int)getpid());
    MalmDiskCacheCompat compat = {0};
    compat.model_fingerprint = 0xDF200001ULL;
    compat.ctx_cap = 4096u;
    MalmDiskCacheInitOpts opts = {0};
    opts.dir_path = dir;
    opts.has_max_bytes = 1u;
    opts.max_bytes = 1024u * 1024u;
    assert(malm_disk_cache_init(&e->disk_cache, &compat, &opts) == MALM_DISK_CACHE_OK);
    uint64_t slab_h = (uint64_t)(uintptr_t)(__bridge void *)slab;
    assert(malm_qwen4_attach_dflash2(h, slab_h, refs, MALM_DFLASH2_TOTAL_SLOTS));
    assert(e->dflash_refs[0].slab_idx == 5u);
    uint64_t before = e->disk_cache->df_fingerprint;
    assert(malm_qwen4_attach_dflash2(h, slab_h, refs, MALM_DFLASH2_TOTAL_SLOTS));
    assert(e->disk_cache->df_fingerprint == before);
    ((uint8_t *)slab.contents)[8192u] = 42u;
    assert(malm_qwen4_attach_dflash2(h, slab_h, refs, MALM_DFLASH2_TOTAL_SLOTS));
    assert(e->disk_cache->df_fingerprint != before);
    assert(e->dflash_refs[0].slab_idx == 5u); // GPU references retain their global index.
    malm_disk_cache_free(e->disk_cache);
    e->disk_cache = NULL;
    assert(rmdir(dir) == 0);
    printf("DFlash2 attachment fingerprints off-grid tensors at nonzero slab indices: ok\n");
}

static void test_multislot_post_error_survives_lifecycle(void) {
    // Each lifecycle operation can be the first observer of a failed shared CB.
    // The surviving slot must keep reporting GPU_CB until the batch is torn down.
    for (uint32_t observer = 0u; observer < 3u; ++observer) {
        MalmQwen4Engine *e = [MalmQwen4Engine new];
        e->ms_active = 1u;
        e->is_resident = 1u;
        e->max_ctx = 4096u;
        malm_pkv_init(&e->ms_pool, 16u);
        uint64_t h = (uint64_t)(uintptr_t)(__bridge void *)e;
        for (uint32_t i = 0u; i < 2u; ++i) {
            uint32_t sid = 99u;
            assert(malm_pkv_slot_acquire(&e->ms_pool, &sid));
            e->ms_slots[sid].active = 1u;
            e->ms_slots[sid].gdn_pend_cnt = 2u;
        }
        uint32_t sid = 1u, tok = 42u, limit = 1u;
        uint32_t output[8], count = 0u, pos = 0u, matched = 0u, source = 0u;
        e->test_force_post_cb_err = 1u;
        if (observer == 0u) {
            malm_qwen4_slot_release(h, 0u, 1u);
        } else if (observer == 1u) {
            uint32_t newcomer = 99u;
            assert(malm_qwen4_slot_acquire(h, &newcomer) == 0u);
        } else {
            assert(malm_qwen4_slot_prepare_prefix(h, 0u, &tok, 1u, 0u, &matched, &source) == 0u);
        }
        assert(malm_qwen4_last_error(h) == MALM_ERR_GPU_CB);
        assert(malm_qwen4_slot_prefill_chunk(h, sid, &tok, 1u, 0u, 1u, &pos, &output[0]) == -1);
        assert(malm_qwen4_last_error(h) == MALM_ERR_GPU_CB);
        assert(malm_qwen4_step_batch(h, &sid, 1u, &tok, 1u, &limit, 1u,
                                    output, 8u, &count, 1u, &pos, 1u) == 0u);
        assert(malm_qwen4_last_error(h) == MALM_ERR_GPU_CB);
        malm_qwen4_slot_release(h, 0u, 1u);
        malm_qwen4_slot_release(h, 1u, 1u);
        ms_force_reset_all(e);
        assert(!e->ms_active && !flush_pending_post_cb(e));
    }
    printf("multislot shared post-CB error survives release, admission and prefill: ok\n");
}

static void test_wave1_regressions(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    // 1. malm_ref_present must treat F32 (elem_type == 0) with size_bytes > 0 as present
    {
        MalmTensorRef empty_ref;
        memset(&empty_ref, 0, sizeof(empty_ref));
        assert(malm_ref_present(empty_ref) == 0);
        MalmTensorRef f32_ref;
        memset(&f32_ref, 0, sizeof(f32_ref));
        f32_ref.elem_type = 0u; // F32
        f32_ref.offset = 4096ULL;
        assert(malm_ref_present(f32_ref) == 1);
    }

    // 2. malm_mtp_tree_sample_stoch_cands handles duplicate IDs, NaN, and zero-sum without infinite loop
    {
        MalmMtpStochDist q;
        memset(&q, 0, sizeof(q));
        q.keep = 4u;
        q.ids[0] = 42u; q.probs[0] = 0.5f;
        q.ids[1] = 42u; q.probs[1] = 0.5f; // duplicate token ID
        q.ids[2] = 7u;  q.probs[2] = NAN;
        q.ids[3] = 9u;  q.probs[3] = 0.0f;
        uint64_t rng = 0x123456789ABCDEFULL;
        MalmMtpNodeCands cands;
        malm_mtp_tree_sample_stoch_cands(&q, &rng, &cands);
        assert(cands.n_cands >= 1u && cands.n_cands <= 3u);
        assert(cands.tok[0] == 42u);

        MalmMtpStochDist q_zero;
        memset(&q_zero, 0, sizeof(q_zero));
        q_zero.keep = 2u;
        q_zero.ids[0] = 1u; q_zero.probs[0] = NAN;
        q_zero.ids[1] = 2u; q_zero.probs[1] = 0.0f;
        malm_mtp_tree_sample_stoch_cands(&q_zero, &rng, &cands);
        assert(cands.n_cands == 0u);
    }

    // 3. malm_engram_fetch_tree_async rejects invalid parent indices cleanly and increments io_errors
    {
        char tmpl[] = "/tmp/malm-wave1-eng-XXXXXX";
        int fd = mkstemp(tmpl);
        assert(fd >= 0);
        uint8_t zbuf[4096];
        memset(zbuf, 0, sizeof(zbuf));
        assert(write(fd, zbuf, sizeof(zbuf)) == (ssize_t)sizeof(zbuf));
        close(fd);
        MalmEngramPager *p = malm_engram_create(tmpl, 0ULL, 1024ULL * 1024ULL);
        assert(p != NULL);
        uint32_t toks[2] = { 10u, 20u };
        int32_t bad_parent[2] = { -1, 1 }; // self-cycle violates parent[i] < i
        float out_f32[2 * 2048];
        memset(out_f32, 0x5A, sizeof(out_f32));
        uint64_t err0 = malm_engram_io_errors(p);
        malm_engram_fetch_tree_async(p, toks, bad_parent, 2u, out_f32, NULL, NULL);
        malm_engram_wait(p);
        assert(malm_engram_io_errors(p) > err0);
        malm_engram_destroy(p);
        unlink(tmpl);
    }

    // 4. Vision rejects non-F16/F32 (BF16 ttype=30), undersized tensors, and local file:// URIs
    {
        uint64_t dev_h = (uint64_t)(uintptr_t)(__bridge void *)dev;
        char bf16_tmpl[] = "/tmp/malm-wave1-bf16-XXXXXX";
        int fd = mkstemp(bf16_tmpl);
        assert(fd >= 0);
        (void)write_synthetic_mmproj_file(fd, 1, 30u, 0);
        assert(malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, bf16_tmpl) == 0ULL);
        unlink(bf16_tmpl);

        // Undersized tensor (nelem=64 instead of 884736) MUST be rejected
        char small_tmpl[] = "/tmp/malm-wave2-small-XXXXXX";
        int sfd = mkstemp(small_tmpl);
        assert(sfd >= 0);
        (void)write_synthetic_mmproj_file(sfd, 0, 0u, 1);
        assert(malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, small_tmpl) == 0ULL);
        unlink(small_tmpl);

        // Valid sparse mmproj: file:///dev/zero rejected by default AND rejected even with MALM_VISION_ALLOW_LOCAL_FILES=1
        char ok_tmpl[] = "/tmp/malm-wave1-vis-XXXXXX";
        int ofd = mkstemp(ok_tmpl);
        assert(ofd >= 0);
        (void)write_synthetic_mmproj_file(ofd, 0, 0u, 0);
        uint64_t vh = malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, ok_tmpl);
        assert(vh != 0ULL);
        const char *dev_zero = "file:///dev/zero";
        float *emb = NULL;
        uint32_t nt = 0u, ph = 0u, pw = 0u;
        uint64_t h = 0ULL;
        unsetenv("MALM_VISION_ALLOW_LOCAL_FILES");
        assert(malm_vision_encode_url(vh, dev_zero, (uint32_t)strlen(dev_zero), &emb, &nt, &ph, &pw, &h) == 0);
        assert(malm_vision_last_error(vh) == MALM_VIS_ERR_INVALID_INPUT);
        assert(emb == NULL);
        setenv("MALM_VISION_ALLOW_LOCAL_FILES", "1", 1);
        assert(malm_vision_encode_url(vh, dev_zero, (uint32_t)strlen(dev_zero), &emb, &nt, &ph, &pw, &h) == 0);
        assert(malm_vision_last_error(vh) == MALM_VIS_ERR_INVALID_INPUT);
        assert(emb == NULL);
        unsetenv("MALM_VISION_ALLOW_LOCAL_FILES");
        malm_vision_destroy(vh);
        unlink(ok_tmpl);
    }

    // 5. Prefix disk cache: max_match_len==0 normalizes to n_tokens AND corrupt files are unlinked
    {
        char dir_tmpl[] = "/tmp/malm-wave1-dc-XXXXXX";
        assert(mkdtemp(dir_tmpl) != NULL);
        MalmDiskCacheCompat compat;
        memset(&compat, 0, sizeof(compat));
        compat.model_fingerprint = 0x1122334455667788ULL;
        compat.kv_q8 = 1u;
        compat.gdn_bf16 = 1u;
        compat.ctx_cap = 2048u;
        compat.n_gdn_layers = 30u;
        compat.n_qsa_layers = 10u;
        compat.has_indexer = 0u;
        compat.has_mtp = 1u;

        MalmDiskCacheInitOpts opts;
        memset(&opts, 0, sizeof(opts));
        opts.dir_path = dir_tmpl;
        opts.has_max_bytes = 1u;
        opts.max_bytes = 256ULL * 1024ULL * 1024ULL;
        opts.read_threads = 2u;

        MalmDiskCache *dc = NULL;
        assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);

        uint32_t len = 128u;
        uint32_t cap = malm_dc_round_cap(len);
        MalmPrefixSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        snap.len = len;
        snap.cap = cap;
        snap.mtp_ready = 1u;
        snap.tokens = (uint32_t *)calloc(cap, sizeof(uint32_t));
        for (uint32_t i = 0; i < len; ++i) snap.tokens[i] = 500u + i;
        snap.gdn_S = calloc(1, malm_dc_gdn_s_bytes(&compat));
        snap.gdn_cstate = calloc(1, malm_dc_gdn_cstate_bytes(&compat));
        snap.ple_hist = calloc(1, MALM_DC_PLE_HIST_BYTES);
        snap.mtp_h_pending = calloc(1, MALM_DC_MTP_HPEND_BYTES);
        size_t kv_b = (size_t)cap * 512ULL;
        size_t sc_b = (size_t)cap * 32ULL;
        for (uint32_t l = 0; l < 10u; ++l) {
            snap.K_cache[l] = calloc(1, kv_b);
            snap.V_cache[l] = calloc(1, kv_b);
            snap.K_scales[l] = calloc(1, sc_b);
            snap.V_scales[l] = calloc(1, sc_b);
        }
        snap.mtp_K_cache = calloc(1, kv_b);
        snap.mtp_V_cache = calloc(1, kv_b);
        snap.mtp_K_scales = calloc(1, sc_b);
        snap.mtp_V_scales = calloc(1, sc_b);
        snap.bytes_used = malm_prefix_snapshot_bytes_for_cap(&compat, cap, 1u, 0u);
        assert(malm_disk_cache_save(dc, &snap) == MALM_DISK_CACHE_OK);

        // max_match_len == 0 MUST normalize to n_tokens and match cleanly
        MalmPrefixSnapshot loaded;
        assert(malm_disk_cache_find_and_load_ex(dc, snap.tokens, len, 0u, 0ULL, 1u, &loaded) == MALM_DISK_CACHE_OK);
        assert(loaded.len == len);
        malm_prefix_snapshot_free(&loaded);

        // Corrupt the saved .mpfx file on disk -> load must reject & unlink it
        assert(dc->n_entries == 1u);
        char saved_path[PATH_MAX];
        snprintf(saved_path, sizeof(saved_path), "%s/%s", dir_tmpl, dc->entries[0].filename);
        FILE *cf = fopen(saved_path, "r+b");
        assert(cf != NULL);
        assert(fseek(cf, 256, SEEK_SET) == 0);
        uint8_t junk[32];
        memset(junk, 0xFF, sizeof(junk));
        assert(fwrite(junk, 1, sizeof(junk), cf) == sizeof(junk));
        fclose(cf);

        int rc = malm_disk_cache_find_and_load_ex(dc, snap.tokens, len, 0u, 0ULL, 1u, &loaded);
        assert(rc == MALM_DISK_CACHE_ERR_CORRUPT);
        struct stat st;
        assert(stat(saved_path, &st) != 0 && errno == ENOENT);
        assert(malm_disk_cache_find_and_load_ex(dc, snap.tokens, len, 0u, 0ULL, 1u, &loaded) == MALM_DISK_CACHE_ERR_NOT_FOUND);

        malm_disk_cache_free(dc);
        malm_prefix_snapshot_free(&snap);
        rmdir(dir_tmpl);
    }

    // 6. ms_ensure_ready_internal with preserve_solo_live == 1 keeps live_len intact
    {
        MalmQwen4Engine *me = [MalmQwen4Engine new];
        me->device = dev;
        me->queue = queue;
        me->max_ctx = 4096u;
        me->kv_alloc_cap = 4096u;
        me->is_resident = 1u;
        me->has_indexer = 0u;
        size_t kv0 = 4096ULL * 512ULL, sc0 = 4096ULL * 32ULL;
        me->b_K_cache      = alloc_shared(dev, 10ULL * kv0);
        me->b_V_cache      = alloc_shared(dev, 10ULL * kv0);
        me->b_K_scales     = alloc_shared(dev, 10ULL * sc0);
        me->b_V_scales     = alloc_shared(dev, 10ULL * sc0);
        me->b_mtp_K_cache  = alloc_shared(dev, kv0);
        me->b_mtp_V_cache  = alloc_shared(dev, kv0);
        me->b_mtp_K_scales = alloc_shared(dev, sc0);
        me->b_mtp_V_scales = alloc_shared(dev, sc0);
        me->b_gdn_S        = alloc_shared(dev, 30ULL * 32ULL * 128ULL * 128ULL * sizeof(uint16_t));
        me->b_gdn_cstate   = alloc_shared(dev, 30ULL * 3ULL * 8192ULL * sizeof(float));
        me->b_ple_hist     = alloc_shared(dev, 16ULL * 2048ULL * sizeof(float));
        me->b_mtp_h_pending = alloc_shared(dev, 2048ULL * sizeof(float));
        me->live_tokens    = (uint32_t *)calloc(me->max_ctx, sizeof(uint32_t));
        for (uint32_t i = 0; i < 64u; ++i) me->live_tokens[i] = 100u + i;
        me->live_len = 64u;

        uint64_t meh = (uint64_t)(uintptr_t)(__bridge void *)me;
        // Without QSA indexer, ms_max_logical_ctx caps at 2048 so 4096 must be rejected
        assert(ms_ensure_ready_internal(meh, me, 4096u, 1u) == 0);
        assert(me->last_error_code == MALM_ERR_CTX_EXHAUSTED);
        // Within cap (2048), preserve_solo_live == 1 keeps live_len intact
        assert(ms_ensure_ready_internal(meh, me, 2048u, 1u) == 1);
        assert(me->ms_active == 1u);
        assert(me->live_len == 64u);
        ms_teardown_buffers(me);
        free(me->live_tokens);
        me->live_tokens = NULL;
    }

    puts("Wave 1 regressions (F32 ref, MTP stoch dup/NaN, Engram tree parent, Vision BF16+/dev/zero, DiskCache max_match_len=0+corrupt-unlink, ms_ensure_ready preserve_solo_live): ok");
}

static void test_wave2_regressions(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    // 1. Sampling setters sanitize NaN/Inf/negative temperature & top_p (R7-2)
    {
        MalmQwen4Engine *se = [MalmQwen4Engine new];
        uint64_t seh = (uint64_t)(uintptr_t)(__bridge void *)se;
        malm_qwen4_set_sampling(seh, NAN, NAN, 40u, 123u);
        assert(se->temperature == 0.0f && se->top_p == 1.0f);
        malm_qwen4_set_sampling(seh, -2.5f, -0.5f, 40u, 0u);
        assert(se->temperature == 0.0f && se->top_p == 0.0f);
        malm_qwen4_set_sampling(seh, INFINITY, 5.0f, 40u, 0u);
        assert(se->temperature == 0.0f && se->top_p == 1.0f);

        malm_qwen4_slot_set_sampling(seh, 0u, NAN, NAN, 40u, 99u);
        assert(se->ms_slots[0].temperature == 0.0f && se->ms_slots[0].top_p == 1.0f);
        malm_qwen4_slot_set_sampling(seh, 0u, -1.0f, 2.5f, 40u, 0u);
        assert(se->ms_slots[0].temperature == 0.0f && se->ms_slots[0].top_p == 1.0f);

        // Per-slot telemetry getter (R5-6)
        se->ms_slots[1].mtp_drafted = 15u;
        se->ms_slots[1].mtp_accepted = 11u;
        se->ms_slots[1].mtp_rounds = 4u;
        uint64_t dr = 0, ac = 0, rd = 0;
        malm_qwen4_slot_telemetry(seh, 1u, &dr, &ac, &rd);
        assert(dr == 15u && ac == 11u && rd == 4u);

        // Prefill invalid args return 0xFFFFFFFFu + MALM_ERR_INVALID_STATE instead of token 0 (R5-4)
        uint32_t dummy_tok = 42u;
        uint32_t out_kv = 99u;
        assert(malm_qwen4_prefill_batch(seh, &dummy_tok, 0u, 0u, 1u) == 0xFFFFFFFFu);
        assert(malm_qwen4_last_error(seh) == MALM_ERR_INVALID_STATE);
        assert(malm_qwen4_prefill_cached_ex(seh, NULL, 4u, 0u, 1u) == 0xFFFFFFFFu);
        assert(malm_qwen4_last_error(seh) == MALM_ERR_INVALID_STATE);
        assert(malm_qwen4_prefill_multimodal(seh, NULL, 0u, 0u, NULL, 0u, NULL, 0u, 1u, &out_kv) == 0xFFFFFFFFu);
        assert(out_kv == 0u && malm_qwen4_last_error(seh) == MALM_ERR_INVALID_STATE);
    }

    // 2. malm_qwen4_attach_dflash2 rejects out-of-bounds tensor offsets (R6-18)
    {
        MalmQwen4Engine *de = [MalmQwen4Engine new];
        de->device = dev;
        de->queue = queue;
        de->lib = lib;
        id<MTLBuffer> tiny_slab = alloc_shared(dev, 4096u);
        MalmTensorRef bad_refs[MALM_DFLASH2_TOTAL_SLOTS];
        memset(bad_refs, 0, sizeof(bad_refs));
        bad_refs[0].elem_type = 12u;
        bad_refs[0].offset = 8192ULL; // > 4096 slab length!
        uint64_t deh = (uint64_t)(uintptr_t)(__bridge void *)de;
        uint64_t sh = (uint64_t)(uintptr_t)(__bridge void *)tiny_slab;
        assert(malm_qwen4_attach_dflash2(deh, sh, bad_refs, MALM_DFLASH2_TOTAL_SLOTS) == 0u);
        assert(de->has_dflash2 == 0u);
    }

    // 3. Vision GGUF parser rejects uint64 klen wraparound & nested array depth > 16 safely (R6-2)
    {
        uint64_t dev_h = (uint64_t)(uintptr_t)(__bridge void *)dev;
        char wrap_tmpl[] = "/tmp/malm-wave2-wrap-XXXXXX";
        int wfd = mkstemp(wrap_tmpl);
        assert(wfd >= 0);
        FILE *wf = fdopen(wfd, "wb");
        assert(wf != NULL);
        write_u32_le(wf, 0x46554747u);
        write_u32_le(wf, 3u);
        write_u64_le(wf, 0ULL);
        write_u64_le(wf, 1ULL);
        write_u64_le(wf, UINT64_MAX - 1ULL); // klen + 4 would wrap!
        uint8_t zpad[1024];
        memset(zpad, 0, sizeof(zpad));
        fwrite(zpad, 1, sizeof(zpad), wf);
        fclose(wf);
        assert(malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, wrap_tmpl) == 0ULL);
        unlink(wrap_tmpl);

        char nest_tmpl[] = "/tmp/malm-wave2-nest-XXXXXX";
        int nfd = mkstemp(nest_tmpl);
        assert(nfd >= 0);
        FILE *nf = fdopen(nfd, "wb");
        assert(nf != NULL);
        write_u32_le(nf, 0x46554747u);
        write_u32_le(nf, 3u);
        write_u64_le(nf, 0ULL);
        write_u64_le(nf, 1ULL);
        write_u64_le(nf, 1ULL);
        fwrite("k", 1, 1, nf);
        write_u32_le(nf, 9u); // array
        for (int d = 0; d < 40; ++d) {
            write_u32_le(nf, 9u); // nested array
            write_u64_le(nf, 1ULL);
        }
        fwrite(zpad, 1, sizeof(zpad), nf);
        fclose(nf);
        assert(malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, nest_tmpl) == 0ULL);
        unlink(nest_tmpl);
    }

    // 4. Multislot can_admit skips corrupt sibling slots (R7-1)
    {
        MalmQwen4Engine *ce = [MalmQwen4Engine new];
        ce->device = dev;
        ce->queue = queue;
        ce->max_ctx = 1024u;
        ce->has_indexer = 1u;
        ce->ms_active = 1u;
        malm_pkv_init(&ce->ms_pool, 4u); // 1024 tokens total (= max_pool_pages 4)
        assert(malm_pkv_slot_adopt_identity(&ce->ms_pool, 0u, 768u) == 1); // uses 3 of 4 pages
        ce->ms_slots[0].active = 1u;
        ce->ms_slots[0].corrupt = 1u; // corrupt sibling must NOT be CoW-shared!
        ce->ms_slots[0].len = 768u;
        ce->ms_slots[0].reserved_end = 768u;
        ce->ms_slots[0].tokens = (uint32_t *)calloc(1024u, sizeof(uint32_t));
        uint32_t req_toks[800];
        for (uint32_t i = 0; i < 800u; ++i) {
            req_toks[i] = 100u + i;
            if (i < 768u) ce->ms_slots[0].tokens[i] = 100u + i;
        }
        uint64_t ceh = (uint64_t)(uintptr_t)(__bridge void *)ce;
        // 3 pages used + 4 pages needed > 4 pool pages; only fits if CoW-sharing slot 0, which is corrupt -> MUST reject!
        assert(malm_qwen4_multislot_can_admit(ceh, req_toks, 800u, 800u) == 0u);
        // Once non-corrupt, same slot 0 IS shareable (saves 3 CoW pages -> 3 + 4 - 3 = 4 <= 4) -> admits!
        ce->ms_slots[0].corrupt = 0u;
        assert(malm_qwen4_multislot_can_admit(ceh, req_toks, 800u, 800u) == 1u);
        free(ce->ms_slots[0].tokens);
        ce->ms_slots[0].tokens = NULL;
    }

    puts("Wave 2 regressions (NaN/Inf sampling, slot telemetry, prefill 0xFFFFFFFFu, DF2 OOB ref, Vision GGUF wrap+nesting, corrupt sibling CoW skip): ok");
}

static void test_wave3_regressions(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    // 1. DFlash2 NVMe snapshot with len = 2500 (> 2048!) must save, load, and NOT be falsely unlinked (R8-1),
    //    AND mid-section truncation must return MALM_DISK_CACHE_ERR_CORRUPT and unlink the file (R9-5).
    {
        char dir_tmpl[] = "/tmp/malm-wave3-dc-XXXXXX";
        assert(mkdtemp(dir_tmpl) != NULL);
        MalmDiskCacheCompat compat;
        memset(&compat, 0, sizeof(compat));
        compat.model_fingerprint = 0xCAFEBABE3333ULL;
        compat.kv_q8 = 1u;
        compat.gdn_bf16 = 1u;
        compat.has_indexer = 1u;
        compat.has_mtp = 1u;
        compat.ctx_cap = 8192u;
        compat.n_qsa_layers = 10u;
        compat.n_gdn_layers = 30u;

        MalmDiskCacheInitOpts opts;
        memset(&opts, 0, sizeof(opts));
        opts.dir_path = dir_tmpl;
        opts.max_bytes = 256ULL * 1024ULL * 1024ULL;
        opts.has_max_bytes = 1u;
        opts.read_threads = 2u;

        MalmDiskCache *dc = NULL;
        assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);
        malm_disk_cache_set_dflash2_fingerprint(dc, 0xDF2002500ULL);

        uint32_t len = 2500u; // > 2048 physical ring window, <= 8192 logical ceiling!
        uint32_t cap = malm_dc_round_cap(len);
        MalmPrefixSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        snap.len = len;
        snap.cap = cap;
        snap.mtp_ready = 1u;
        snap.tokens = (uint32_t *)calloc(cap, sizeof(uint32_t));
        for (uint32_t i = 0; i < len; ++i) snap.tokens[i] = 1000u + i;
        snap.gdn_S = calloc(1, malm_dc_gdn_s_bytes(&compat));
        snap.gdn_cstate = calloc(1, malm_dc_gdn_cstate_bytes(&compat));
        snap.ple_hist = calloc(1, MALM_DC_PLE_HIST_BYTES);
        snap.mtp_h_pending = calloc(1, MALM_DC_MTP_HPEND_BYTES);
        size_t kv_b = (size_t)cap * 512ULL;
        size_t sc_b = (size_t)cap * 32ULL;
        size_t pl_b = (size_t)(cap >> 2) * 256ULL;
        for (uint32_t l = 0; l < 10u; ++l) {
            snap.K_cache[l] = calloc(1, kv_b);
            snap.V_cache[l] = calloc(1, kv_b);
            snap.K_scales[l] = calloc(1, sc_b);
            snap.V_scales[l] = calloc(1, sc_b);
        }
        snap.mtp_K_cache = calloc(1, kv_b);
        snap.mtp_V_cache = calloc(1, kv_b);
        snap.mtp_K_scales = calloc(1, sc_b);
        snap.mtp_V_scales = calloc(1, sc_b);
        snap.idx_k_raw = calloc(1, MALM_DC_IDX_RAW_TOTAL_BYTES);
        for (uint32_t l = 0; l < 11u; ++l) snap.idx_k_pool[l] = calloc(1, pl_b);
        snap.df_valid = 1u;
        snap.df_ring_len = len;
        snap.df_K_ring = calloc(1, MALM_DC_DF_RING_BYTES);
        snap.df_V_ring = calloc(1, MALM_DC_DF_RING_BYTES);
        ((uint8_t *)snap.df_K_ring)[77] = 0x5Au;
        ((uint8_t *)snap.df_V_ring)[99] = 0xA5u;
        snap.bytes_used = malm_prefix_snapshot_bytes_for_cap(&compat, cap, 1u, 1u);

        assert(malm_disk_cache_save(dc, &snap) == MALM_DISK_CACHE_OK);
        assert(dc->n_entries == 1u);
        char saved_path[PATH_MAX];
        snprintf(saved_path, sizeof(saved_path), "%s/%s", dir_tmpl, dc->entries[0].filename);

        MalmPrefixSnapshot loaded;
        assert(malm_disk_cache_find_and_load_ex(dc, snap.tokens, len, 0u, 0ULL, 1u, &loaded) == MALM_DISK_CACHE_OK);
        assert(loaded.len == len && loaded.df_valid == 1u && loaded.df_ring_len == len);
        assert(loaded.df_K_ring != NULL && ((const uint8_t *)loaded.df_K_ring)[77] == 0x5Au);
        assert(loaded.df_V_ring != NULL && ((const uint8_t *)loaded.df_V_ring)[99] == 0xA5u);
        malm_prefix_snapshot_free(&loaded);
        struct stat st;
        assert(stat(saved_path, &st) == 0 && st.st_size > 8192);

        // R9-5: Truncate saved .mpfx file mid-section -> MUST return CORRUPT and unlink!
        assert(truncate(saved_path, st.st_size / 2) == 0);
        int trc = malm_disk_cache_find_and_load_ex(dc, snap.tokens, len, 0u, 0ULL, 1u, &loaded);
        assert(trc == MALM_DISK_CACHE_ERR_CORRUPT);
        assert(stat(saved_path, &st) != 0 && errno == ENOENT);

        malm_disk_cache_free(dc);
        malm_prefix_snapshot_free(&snap);
        rmdir(dir_tmpl);
    }

    // 2. top_p == 0.0f with temperature > 0.0f returns top-1 nucleus (keep == 1, prob == 1.0) in both solo & multislot (R8-5)
    {
        MalmQwen4Engine *te = [MalmQwen4Engine new];
        te->temperature = 0.7f;
        te->top_p = 0.0f;
        te->top_k = 40u;
        te->ms_slots[0].temperature = 0.7f;
        te->ms_slots[0].top_p = 0.0f;
        te->ms_slots[0].top_k = 40u;
        float logits[16];
        for (uint32_t i = 0; i < 16u; ++i) logits[i] = 1.0f;
        logits[9] = 5.0f;
        uint32_t ids[16];
        float probs[16];
        uint32_t k_solo = build_truncated_dist(te, logits, 16u, 0u, ids, probs);
        assert(k_solo == 1u && ids[0] == 9u && fabsf(probs[0] - 1.0f) < 1e-6f);
        uint32_t k_ms = ms_build_truncated_dist_slot(&te->ms_slots[0], logits, 16u, 16u, 16u, ids, probs);
        assert(k_ms == 1u && ids[0] == 9u && fabsf(probs[0] - 1.0f) < 1e-6f);
    }

    // 3 & 4. EXIF orientation 6 (90 deg CW) landscape JPEG (320x160 raw) must encode to portrait (ph=10, pw=5) (R8-3),
    //        AND Vision mmproj reload invalidates cached stat metadata on error so restoring the exact same file reloads cleanly (R9-3).
    {
        char mp_tmpl[] = "/tmp/malm-wave3-mmproj-XXXXXX";
        int mfd = mkstemp(mp_tmpl);
        assert(mfd >= 0);
        assert(write_synthetic_mmproj_file(mfd, 0, 0u, 0) > 0);
        close(mfd);

        uint64_t dev_h = (uint64_t)(uintptr_t)(__bridge void *)dev;
        uint64_t vh = malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, mp_tmpl);
        assert(vh != 0ULL);
        uint64_t orig_fp = malm_vision_fingerprint(vh);
        assert(orig_fp != 0ULL);

        // Build synthetic 320x160 JPEG tagged with EXIF orientation 6 (90 deg CW -> displayed 160x320 portrait)
        const size_t rawW = 320u, rawH = 160u;
        uint8_t *px = (uint8_t *)calloc(rawW * rawH * 4u, 1u);
        assert(px != NULL);
        for (size_t i = 0; i < rawW * rawH; ++i) {
            px[i * 4u + 0u] = 200u;
            px[i * 4u + 1u] = 100u;
            px[i * 4u + 2u] = 50u;
            px[i * 4u + 3u] = 255u;
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef cg = CGBitmapContextCreate(px, rawW, rawH, 8, rawW * 4u, cs,
                                                kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGImageRef img = CGBitmapContextCreateImage(cg);
        NSMutableData *jpg = [NSMutableData data];
        CGImageDestinationRef dest = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)jpg, CFSTR("public.jpeg"), 1, NULL);
        assert(dest != NULL && img != NULL);
        NSDictionary *props = @{ (__bridge NSString *)kCGImagePropertyOrientation: @(6) };
        CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)props);
        assert(CGImageDestinationFinalize(dest));
        CFRelease(dest);
        CGImageRelease(img);
        CGContextRelease(cg);
        CGColorSpaceRelease(cs);
        free(px);

        NSString *b64 = [jpg base64EncodedStringWithOptions:0];
        NSString *dataUrl = [@"data:image/jpeg;base64," stringByAppendingString:b64];
        const char *urlUtf8 = dataUrl.UTF8String;
        float *emb = NULL;
        uint32_t nt = 0, ph = 0, pw = 0;
        uint64_t h = 0;
        assert(malm_vision_encode_url(vh, urlUtf8, strlen(urlUtf8), &emb, &nt, &ph, &pw, &h) == 1);
        assert(emb != NULL && ph == 10u && pw == 5u && nt == 50u);
        free(emb);
        emb = NULL;

        // Move mmproj aside (preserving exact inode + mtime!) -> encode fails and invalidates cached stat/fp
        char mp_bak[PATH_MAX];
        snprintf(mp_bak, sizeof(mp_bak), "%s.bak", mp_tmpl);
        assert(rename(mp_tmpl, mp_bak) == 0);
        const char *dummy_b64 = "data:image/png;base64,AAAA";
        assert(malm_vision_encode_url(vh, dummy_b64, strlen(dummy_b64), &emb, &nt, &ph, &pw, &h) == 0);
        assert(malm_vision_last_error(vh) == MALM_VIS_ERR_IO);
        assert(malm_vision_fingerprint(vh) == 0ULL);

        // Move exact same file (same inode/size/mtime) back -> next call MUST reload & restore orig_fp!
        assert(rename(mp_bak, mp_tmpl) == 0);
        assert(malm_vision_encode_url(vh, dummy_b64, strlen(dummy_b64), &emb, &nt, &ph, &pw, &h) == 0);
        assert(malm_vision_last_error(vh) == MALM_VIS_ERR_INVALID_INPUT);
        assert(malm_vision_fingerprint(vh) == orig_fp);

        malm_vision_destroy(vh);
        unlink(mp_tmpl);
    }

    puts("Wave 3 regressions (DF2 >2048 NVMe roundtrip + truncation unlink, top_p==0 nucleus, EXIF orientation 6 portrait, Vision mmproj invalidation/reload): ok");
}

static void test_carbon_r1_regressions(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    // 1. C-1 + M-4: Restoring & delta-saving a !has_mtp snapshot with NULL mtp_* pointers
    //    must NOT SIGSEGV, must still copy all 10 QSA K_scales/V_scales, and must reconcile bytes_used cleanly!
    {
        MalmQwen4Engine *ce = [MalmQwen4Engine new];
        ce->device = dev;
        ce->queue = queue;
        ce->max_ctx = 4096u;
        ce->has_mtp = 0u;
        ce->has_indexer = 0u;
        ce->has_dflash2 = 0u;
        ce->is_resident = 1u;
        assert(malm_qwen4_resize_kv_cap(ce, 4096u, 0u, 0u) == 1);
        ce->b_gdn_S         = alloc_shared(dev, ms_gdn_s_slot_bytes());
        ce->b_gdn_cstate    = alloc_shared(dev, ms_gdn_cstate_slot_bytes());
        ce->b_ple_hist      = alloc_shared(dev, ms_ple_hist_slot_bytes());
        ce->b_mtp_h_pending = alloc_shared(dev, ms_mtp_h_slot_bytes());
        ce->live_tokens     = (uint32_t *)calloc(4096u, sizeof(uint32_t));
        memset(ce->b_mtp_h_pending.contents, 0xCC, ce->b_mtp_h_pending.length);

        uint32_t len = 128u, cap = 256u;
        MalmPrefixSlot *ps = &ce->prefix_slots[0];
        memset(ps, 0, sizeof(*ps));
        ps->len = len;
        ps->cap = cap;
        ps->tokens = (uint32_t *)calloc(cap, sizeof(uint32_t));
        for (uint32_t i = 0; i < len; ++i) ps->tokens[i] = 200u + i;
        ps->gdn_S = calloc(1, ce->b_gdn_S.length);
        ps->gdn_cstate = calloc(1, ce->b_gdn_cstate.length);
        ps->ple_hist = calloc(1, ce->b_ple_hist.length);
        // Deliberately NULL optional MTP fields (valid !has_mtp NVMe snapshot!)
        ps->mtp_h_pending = NULL;
        ps->mtp_K_cache = NULL; ps->mtp_V_cache = NULL;
        ps->mtp_K_scales = NULL; ps->mtp_V_scales = NULL;
        for (uint32_t l = 0; l < 10u; ++l) {
            ps->K_cache[l] = calloc(cap, 512u);
            ps->V_cache[l] = calloc(cap, 512u);
            ps->K_scales[l] = calloc(cap, 32u);
            ps->V_scales[l] = calloc(cap, 32u);
            ((uint16_t *)ps->K_scales[l])[0] = (uint16_t)(0x4100u + l);
            ((uint16_t *)ps->V_scales[l])[0] = (uint16_t)(0x4200u + l);
        }
        prefix_slot_reconcile_bytes(ce, ps);
        assert(ce->prefix_cache_bytes == ps->bytes_used && ps->bytes_used > 0ULL);

        assert(restore_prefix_slot_for_target(ce, 0u, 160u) == 1);
        // b_mtp_h_pending must be zeroed (not 0xCC) and all 10 QSA K_scales/V_scales copied!
        assert(((const uint8_t *)ce->b_mtp_h_pending.contents)[0] == 0u);
        size_t sc_stride = 4096ULL * 32ULL;
        for (uint32_t l = 0; l < 10u; ++l) {
            const uint16_t *ks = (const uint16_t *)((const uint8_t *)ce->b_K_scales.contents + (size_t)l * sc_stride);
            const uint16_t *vs = (const uint16_t *)((const uint8_t *)ce->b_V_scales.contents + (size_t)l * sc_stride);
            assert(ks[0] == (uint16_t)(0x4100u + l));
            assert(vs[0] == (uint16_t)(0x4200u + l));
        }

        // Extend live session within cap=256 (128 -> 160) -> Step 3A in-place delta save must NOT crash on NULL mtp_*!
        for (uint32_t i = 0; i < 160u; ++i) ce->live_tokens[i] = 200u + i;
        ce->live_len = 160u;
        save_live_to_prefix_cache(ce, 0u, -1);
        assert(ps->len == 160u && ce->prefix_cache_bytes == prefix_slot_actual_bytes(ce, ps));

        // M-4: Simulating df_K_ring/df_V_ring attached on same cap -> reconcile updates prefix_cache_bytes by +2*ring!
        size_t before_b = ce->prefix_cache_bytes;
        ps->df_K_ring = calloc(1, dflash2_ring_bytes());
        ps->df_V_ring = calloc(1, dflash2_ring_bytes());
        prefix_slot_reconcile_bytes(ce, ps);
        assert(ce->prefix_cache_bytes == before_b + 2ULL * dflash2_ring_bytes());
    }

    // 2. H-3: MalmDiskIndexEntry tracks df_fingerprint so find_best_ex reports df_valid=0 on mismatch
    //    and allows immediate fallback to a shorter mtp_ready=1 anchor without wasted NVMe reads.
    {
        char dir_tmpl[] = "/tmp/malm-cr1-dc-XXXXXX";
        assert(mkdtemp(dir_tmpl) != NULL);
        MalmDiskCacheCompat compat;
        memset(&compat, 0, sizeof(compat));
        compat.model_fingerprint = 0x1122334455ULL;
        compat.kv_q8 = 1u; compat.gdn_bf16 = 1u;
        compat.has_indexer = 0u; compat.has_mtp = 1u;
        compat.ctx_cap = 4096u; compat.n_qsa_layers = 10u; compat.n_gdn_layers = 30u;

        MalmDiskCacheInitOpts opts;
        memset(&opts, 0, sizeof(opts));
        opts.dir_path = dir_tmpl;
        opts.max_bytes = 256ULL * 1024ULL * 1024ULL;
        opts.has_max_bytes = 1u; opts.read_threads = 2u;

        MalmDiskCache *dc = NULL;
        assert(malm_disk_cache_init(&dc, &compat, &opts) == MALM_DISK_CACHE_OK);
        malm_disk_cache_set_dflash2_fingerprint(dc, 0xDF1111ULL);

        // Save shorter anchor (len=128, mtp_ready=1) and longer DF2-only snapshot (len=256, mtp_ready=0, df_valid=1)
        uint32_t toks[300];
        for (uint32_t i = 0; i < 300u; ++i) toks[i] = 700u + i;
        for (int pass = 0; pass < 2; ++pass) {
            uint32_t len = (pass == 0) ? 128u : 256u;
            uint32_t cap = malm_dc_round_cap(len);
            MalmPrefixSnapshot snap;
            memset(&snap, 0, sizeof(snap));
            snap.len = len; snap.cap = cap;
            snap.is_sys_anchor = (pass == 0) ? 1u : 0u;
            snap.mtp_ready = (pass == 0) ? 1u : 0u;
            snap.tokens = (uint32_t *)calloc(cap, sizeof(uint32_t));
            memcpy(snap.tokens, toks, len * sizeof(uint32_t));
            snap.gdn_S = calloc(1, malm_dc_gdn_s_bytes(&compat));
            snap.gdn_cstate = calloc(1, malm_dc_gdn_cstate_bytes(&compat));
            snap.ple_hist = calloc(1, MALM_DC_PLE_HIST_BYTES);
            snap.mtp_h_pending = calloc(1, MALM_DC_MTP_HPEND_BYTES);
            size_t kv_b = (size_t)cap * 512ULL, sc_b = (size_t)cap * 32ULL;
            for (uint32_t l = 0; l < 10u; ++l) {
                snap.K_cache[l] = calloc(1, kv_b); snap.V_cache[l] = calloc(1, kv_b);
                snap.K_scales[l] = calloc(1, sc_b); snap.V_scales[l] = calloc(1, sc_b);
            }
            snap.mtp_K_cache = calloc(1, kv_b); snap.mtp_V_cache = calloc(1, kv_b);
            snap.mtp_K_scales = calloc(1, sc_b); snap.mtp_V_scales = calloc(1, sc_b);
            if (pass == 1) {
                snap.df_valid = 1u; snap.df_ring_len = len;
                snap.df_K_ring = calloc(1, MALM_DC_DF_RING_BYTES);
                snap.df_V_ring = calloc(1, MALM_DC_DF_RING_BYTES);
            }
            snap.bytes_used = malm_prefix_snapshot_bytes_for_cap(&compat, cap, 1u, snap.df_valid);
            assert(malm_disk_cache_save(dc, &snap) == MALM_DISK_CACHE_OK);
            malm_prefix_snapshot_free(&snap);
        }

        MalmDiskCacheMatch dm;
        // Same df_fingerprint -> df_valid == 1
        assert(malm_disk_cache_find_best_ex(dc, toks, 300u, 299u, 0ULL, 0u, &dm) == 1);
        assert(dm.n_tokens == 256u && dm.df_valid == 1u && dm.df_fingerprint == 0xDF1111ULL);

        // Swap df_fingerprint -> find_best_ex immediately reports df_valid == 0 (no wasted load!)
        malm_disk_cache_set_dflash2_fingerprint(dc, 0xDF2222ULL);
        assert(malm_disk_cache_find_best_ex(dc, toks, 300u, 299u, 0ULL, 0u, &dm) == 1);
        assert(dm.n_tokens == 256u && dm.df_valid == 0u && dm.df_fingerprint == 0xDF1111ULL);
        // Fallback query with req_mtp == 1 hits the valid 128-token anchor!
        assert(malm_disk_cache_find_best_ex(dc, toks, 300u, 299u, 0ULL, 1u, &dm) == 1);
        assert(dm.n_tokens == 128u && dm.mtp_ready == 1u);

        malm_disk_cache_clear(dc, NULL, NULL);
        malm_disk_cache_free(dc);
        rmdir(dir_tmpl);
    }

    // 3. L-2: malm_vision_set_resident(vh, 0) releases v->queue and subsequent encode lazily recreates it cleanly
    {
        char mp_tmpl[] = "/tmp/malm-cr1-vis-XXXXXX";
        int mfd = mkstemp(mp_tmpl);
        assert(mfd >= 0);
        assert(write_synthetic_mmproj_file(mfd, 0, 0u, 0) > 0);
        close(mfd);

        uint64_t dev_h = (uint64_t)(uintptr_t)(__bridge void *)dev;
        uint64_t vh = malm_vision_create(dev_h, (__bridge void *)lib, (__bridge void *)queue, mp_tmpl);
        assert(vh != 0ULL);
        malm_vision_set_resident(vh, 0u);

        // Encode a 64x64 JPEG after unpin -> must lazily recreate queue and succeed!
        uint8_t *px = (uint8_t *)calloc(64u * 64u * 4u, 1u);
        assert(px != NULL);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef cg = CGBitmapContextCreate(px, 64, 64, 8, 64 * 4, cs,
                                                kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGImageRef img = CGBitmapContextCreateImage(cg);
        NSMutableData *jpg = [NSMutableData data];
        CGImageDestinationRef dest = CGImageDestinationCreateWithData((__bridge CFMutableDataRef)jpg, CFSTR("public.jpeg"), 1, NULL);
        CGImageDestinationAddImage(dest, img, NULL);
        assert(CGImageDestinationFinalize(dest));
        CFRelease(dest); CGImageRelease(img); CGContextRelease(cg); CGColorSpaceRelease(cs); free(px);

        NSString *dataUrl = [@"data:image/jpeg;base64," stringByAppendingString:[jpg base64EncodedStringWithOptions:0]];
        float *emb = NULL; uint32_t nt = 0, ph = 0, pw = 0; uint64_t h = 0;
        assert(malm_vision_encode_url(vh, dataUrl.UTF8String, strlen(dataUrl.UTF8String), &emb, &nt, &ph, &pw, &h) == 1);
        assert(emb != NULL && ph == 2u && pw == 2u && nt == 4u);
        free(emb);
        malm_vision_destroy(vh);
        unlink(mp_tmpl);
    }

    // 4. Mythos #1: Verify all 8 EXIF orientation fallback transforms (especially 5=Transpose vs 7=Transverse) pixel-by-pixel!
    {
        // 4x2 asymmetric source: TL=Red(0), TR=Green(1), BL=Blue(2), BR=Yellow(3)
        static const uint8_t colors[4][4] = {
            {255, 0, 0, 255},     // 0: Red    (TL)
            {0, 255, 0, 255},     // 1: Green  (TR)
            {0, 0, 255, 255},     // 2: Blue   (BL)
            {255, 255, 0, 255},   // 3: Yellow (BR)
        };
        uint8_t src_px[4 * 2 * 4];
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 4; ++x) {
                int cid = (y == 0 ? 0 : 2) + (x < 2 ? 0 : 1);
                memcpy(&src_px[(y * 4 + x) * 4], colors[cid], 4);
            }
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef srcCtx = CGBitmapContextCreate(src_px, 4, 2, 8, 4 * 4, cs,
                                                    kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGImageRef srcImg = CGBitmapContextCreateImage(srcCtx);
        assert(srcImg != NULL);

        // Expected corner color indices [TL, TR, BL, BR] for EXIF 1..8
        static const int expected[9][4] = {
            {0, 0, 0, 0},
            {0, 1, 2, 3}, // 1: Normal
            {1, 0, 3, 2}, // 2: Flip H
            {3, 2, 1, 0}, // 3: Rotate 180
            {2, 3, 0, 1}, // 4: Flip V
            {0, 2, 1, 3}, // 5: Transpose (mirror TL-BR diagonal)
            {2, 0, 3, 1}, // 6: Rotate 90 CW
            {3, 1, 2, 0}, // 7: Transverse (mirror BL-TR diagonal)
            {1, 3, 0, 2}, // 8: Rotate 90 CCW
        };
        for (int orient = 1; orient <= 8; ++orient) {
            size_t tw = (orient >= 5) ? 2u : 4u;
            size_t th = (orient >= 5) ? 4u : 2u;
            uint8_t dst_px[4 * 2 * 4];
            memset(dst_px, 0, sizeof(dst_px));
            CGContextRef dstCtx = CGBitmapContextCreate(dst_px, tw, th, 8, tw * 4, cs,
                                                        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
            CGContextSetInterpolationQuality(dstCtx, kCGInterpolationNone);
            double dw = (double)tw, dh = (double)th;
            malm_vision_apply_exif_transform(dstCtx, orient, (double)tw, (double)th, &dw, &dh);
            CGContextDrawImage(dstCtx, CGRectMake(0, 0, (CGFloat)dw, (CGFloat)dh), srcImg);
            CGContextRelease(dstCtx);

            size_t cx[4] = {0, tw - 1, 0, tw - 1};
            size_t cy[4] = {0, 0, th - 1, th - 1};
            for (int c = 0; c < 4; ++c) {
                const uint8_t *got = &dst_px[(cy[c] * tw + cx[c]) * 4];
                const uint8_t *exp = colors[expected[orient][c]];
                assert(got[0] == exp[0] && got[1] == exp[1] && got[2] == exp[2]);
            }
        }
        CGImageRelease(srcImg);
        CGContextRelease(srcCtx);
        CGColorSpaceRelease(cs);
    }

    puts("Carbon R1 regressions (!has_mtp NULL restore/delta-save, prefix bytes reconcile, DiskCache df_fingerprint index, Vision idle queue recreate, EXIF 1..8): ok");
}

int main(int argc, const char **argv) {
    int cpu_only = 0, gpu_only = 0, require_gpu = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--cpu-only") == 0) cpu_only = 1;
        else if (strcmp(argv[i], "--gpu-only") == 0) gpu_only = 1;
        else if (strcmp(argv[i], "--require-gpu") == 0) require_gpu = 1;
        else {
            fprintf(stderr, "Usage: %s [--cpu-only | --gpu-only] [--require-gpu]\n", argv[0]);
            return 2;
        }
    }
    if (cpu_only && (gpu_only || require_gpu)) {
        fputs("--cpu-only cannot be combined with GPU options\n", stderr);
        return 2;
    }
    @autoreleasepool {
        // Run CPU-only white-box tests first so headless CI runners without a Metal GPU still verify them!
        if (!gpu_only) {
            test_prefix_admission();
            test_multislot_post_error_survives_lifecycle();
            test_tool_jump_drafter();
            test_sprint_s_prefix_disk_cache();
            test_vision_content_hash();
            test_engram_thread_and_inline_fallback();
            test_model_content_fingerprint_cpu();
            test_paged_kv_pool_cow_and_invariants();
            puts("PASS: Native CPU suite (8 test groups)");
        }
        if (cpu_only) return 0;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            puts("SKIP: Metal GPU suite (no Metal GPU device in this environment)");
            return require_gpu ? 1 : (gpu_only ? 77 : 0);
        }

        MalmQwen4Engine *e = [MalmQwen4Engine new];
        e->device = dev;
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
        PIPE(p_qsa_attn_splitk_red, qsa_attn_splitk_reduce);
        PIPE(p_qsa_qknorm_rope_q8, qsa_qknorm_rope_kvstore_q8);
        PIPE(p_qsa_qknorm_rope_b_q8, qsa_qknorm_rope_kvstore_batch_q8);
        PIPE(p_qsa_attn_dense_q8, qsa_attn_decode_dense_q8);
        PIPE(p_qsa_attn_causal_b_q8, qsa_attn_batch_causal_q8);
        PIPE(p_qsa_attn_causal_gqa8_b_q8, qsa_attn_causal_gqa8_batch_q8_v2);
        PIPE(p_qsa_attn_causal_gqa8_sk_q8, qsa_attn_causal_gqa8_splitk_q8_v2);
        PIPE(p_qsa_attn_sparse_gqa8_b_q8, qsa_attn_sparse_gqa8_batch_q8_v2);
        PIPE(p_qsa_attn_sparse_gqa8_sk_q8, qsa_attn_sparse_gqa8_splitk_q8_v2);
        PIPE(p_qsa_qknorm_rope_tree_q8, qsa_qknorm_rope_kvstore_tree_q8);
        PIPE(p_qsa_attn_tree_causal_q8, qsa_attn_tree_causal_q8);
        PIPE(p_spec_compact_tree_q8, spec_compact_tree_state_q8);
        PIPE(p_qsa_attn_tree_sparse_gqa8_q8, qsa_attn_tree_sparse_gqa8_q8);
        PIPE(p_qsa_attn_tree_sparse_gqa8_sk_q8, qsa_attn_tree_sparse_gqa8_sk_q8);
        PIPE(p_qsa_attn_sparse_verify_sh_sk_q8, qsa_attn_sparse_gqa8_verify_shared_sk_q8);
        PIPE(p_qsa_idx_union_verify, qsa_indexer_union_topk512_verify);
        PIPE(p_qsa_attn_sparse_gqa8_mma_q8, qsa_attn_sparse_gqa8_mma_q8);
        PIPE(p_gdn_conv1d, gdn_conv1d_silu);
        PIPE(p_gdn_recur_bf16, gdn_recurrence_decode_bf16);
        PIPE(p_gdn_gate_norm, gdn_rmsnorm_sigmoid_gate);
        PIPE(p_gdn_conv1d_b, gdn_conv1d_silu_batch);
        PIPE(p_gdn_conv1d_par_b, gdn_conv1d_silu_par_batch);
        PIPE(p_gdn_recur_b_bf16, gdn_recurrence_batch_bf16);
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
        test_certified_lm_head(e);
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

        test_sprint_t_dense_decode(e);
        test_sprint_t_moe_prefill(e);
        test_sprint_u_moe_dedup_b8(e);
        test_sprint_t_gdn_hc_prefill(e);
        test_sprint_t_spec_and_hybrid(e);
        test_telemetry_and_prefix_cache_clear(e->device);
        test_scratch_heap_aliasing(e->device, e->queue, e->lib);
        test_lazy_kv_growth(e->device, e->queue);
        test_kv_alloc_failure_recovery_and_odd_stride(e->device, e->queue);
        test_vision_errors_and_multimodal_anchor_failure(e->device, e->queue, e->lib);
        test_residency_toggle(e->device, e->queue, e->lib);
        test_sprint_u_prefill_outlier_parity(e);
        test_sprint_u_agx_micro_opts(e);
        test_sprint_u_mtp_tree(e, k_q8, v_q8, k_sc, v_sc);
        test_multislot_lifecycle_and_memory_budget(e->device, e->queue);
        test_multislot_promote_live_cow_and_paged_qsa(e, k_q8, v_q8, k_sc, v_sc);
        test_multislot_codex_regressions(e->device, e->queue, e->p_gemv_bf16);
        test_dflash2_attachment_fingerprint(e->device);
        test_wave1_regressions(e->device, e->queue, e->lib);
        test_wave2_regressions(e->device, e->queue, e->lib);
        test_wave3_regressions(e->device, e->queue, e->lib);
        test_carbon_r1_regressions(e->device, e->queue, e->lib);

        // Verify moe_down_q4_k_b8_c12 stays off the <512 occupancy cliff & DFlash2 EWMA alpha converges/clamps
        {
            id<MTLComputePipelineState> p_c12 = make_pso(e->device, e->lib, @"moe_down_q4_k_b8_c12");
            assert(p_c12 != nil);
            assert(p_c12.maxTotalThreadsPerThreadgroup >= 640u);

            MalmQwen4Engine *de = [MalmQwen4Engine new];
            de->has_dflash2 = 1u;
            dflash2_reset_alpha(de);
            assert(fabsf(de->df_alpha_ema - 0.88f) < 1e-5f);
            // Repeated low acceptance vs high prediction -> converges down and clamps >= 0.45
            for (int r = 0; r < 64; ++r) {
                de->df_last_pred_accept = 4.0f;
                dflash2_observe_round(de, 0u);
            }
            assert(de->df_alpha_ema >= 0.45f - 1e-5f && de->df_alpha_ema <= 0.50f);
            // Repeated high acceptance vs low prediction -> recovers up and clamps <= 0.96
            for (int r = 0; r < 128; ++r) {
                de->df_last_pred_accept = 1.0f;
                dflash2_observe_round(de, 6u);
            }
            assert(de->df_alpha_ema <= 0.96f + 1e-5f && de->df_alpha_ema >= 0.90f);
        }

        puts("PASS: Metal GPU suite: MTP pending row, Q8_0_v2 QSA (kvstore, prefix cache, ring, 128K topk, MMA prefill, shared-KV/tree verify), BF16 GDN + WY-32 + HC, worklist MoE, dense-decode, Sprint U (splash prefill outlier parity + moe-dedup-b8 + AGX micro-opts/DVFS warmup + MTP branching tree), Mode C1 multislot (PagedKV CoW + lifecycle/memory budget + promote_live + paged dense/sparse QSA), certified LM head, vision IMROPE, DF2 Split-K, hybrid spec, NVMe prefix cache, telemetry/cache-clear, scratch heap aliasing, lazy KV growth+shrink+shed (4K<->64K), residency toggle, and MTLBinaryArchive checks passed");
    }
    return 0;
}
