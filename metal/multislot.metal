// multislot.metal — Mode C1 Continuous Batching & Unified Paged KV Compute Kernels
// Designed to be #include'd at the bottom of metal/kernels.metal (after qsa_attention.metal).
//
// 11 Kernels:
//   1. ple_dilated_conv_inject_multislot    — Multi-slot PLE dilated conv1d + residual inject (mode 0/1/2)
//   2. gdn_conv1d_silu_multislot            — Multi-slot GDN conv1d + SiLU + L2-norm(Q,K) (mode 0/1/2)
//   3. gdn_recurrence_multislot_bf16        — Multi-slot GDN BF16 recurrence with lazy tape fold (mode 0/1/2)
//   4. qsa_qknorm_rope_kvstore_multislot_q8 — Multi-slot & paged-chunk QK-norm + IMRoPE + Q8_0_v2 paged KV store
//   5. qsa_indexer_qk_store_multislot       — Multi-slot & paged-chunk indexer Q-RoPE + raw K ring store
//   6. qsa_indexer_pool_blocks_multislot    — Multi-slot & paged-chunk 4-tok block mean + RMSNorm + IMRoPE -> FP16
//   7. qsa_indexer_score_blocks_multislot   — Multi-slot & paged-chunk paged K_pool causal block scoring
//   8. qsa_indexer_topk512_multislot        — Multi-slot & paged-chunk exact Top-512 -> physical token translation
//   9. ple_hist_advance_multislot           — Post-verify multi-slot PLE history advance
//  10. gdn_conv1d_adv_all30_multislot       — Post-verify 30-layer x n_slots GDN conv1d cstate advance
//  11. qsa_indexer_union_topk512_multislot  — Union Top-512 across B<=8 decode rows -> Shared-KV MMA (flags=5)

#include "multislot_meta.h"

// Resolve (slot_id, logical_pos) for batch row bi in either chunk_mode == 0 (decode/verify)
// or chunk_mode == 1 (single-slot paged chunked prefill).
inline void malm_ms_resolve_row(
    constant MalmBatchMeta &meta,
    uint bi,
    thread uint &sid_out,
    thread uint &pos_out)
{
    if (meta.chunk_mode != 0u) {
        sid_out = meta.slot_ids[0];
        pos_out = meta.slot_pos0[0] + bi;
    } else {
        sid_out = meta.slot_id[bi];
        pos_out = meta.pos[bi];
    }
}

// Logical token position -> physical KV token index via [4, max_pages_per_slot] page_table.
inline uint malm_ms_phys_tok(
    device const uint *page_table,
    uint max_pages_per_slot,
    uint sid,
    uint pos)
{
    uint lpage = pos >> MALM_MS_PAGE_SHIFT;
    uint ppage = page_table[sid * max_pages_per_slot + lpage];
    return (ppage << MALM_MS_PAGE_SHIFT) | (pos & MALM_MS_PAGE_MASK);
}

// Logical 4-token indexer block -> physical indexer block index via page_table.
inline uint malm_ms_phys_blk(
    device const uint *page_table,
    uint max_pages_per_slot,
    uint sid,
    uint lb)
{
    uint lpage = lb >> MALM_MS_PAGE_BLK_SHIFT;
    uint ppage = page_table[sid * max_pages_per_slot + lpage];
    return (ppage << MALM_MS_PAGE_BLK_SHIFT) | (lb & MALM_MS_PAGE_BLK_MASK);
}


// ============================================================================
// 1. Multi-Slot PLE Dilated Conv (dilation=3) + Residual Injection
//    Per-slot ple_hist layout: [4, 9, 8192] FP32 (stride = 9 * 8192 per slot).
//    meta.mode: 0 = compute+inject+update ple_hist, 1 = advance ple_hist only,
//               2 = compute+inject read-only on ple_hist (G_hat bound to b_ple_Ghat_spec).
//    Launch: gridTG = (32, n_slots, 1), tg = (256, 1, 1)
// ============================================================================
kernel void ple_dilated_conv_inject_multislot(
    device float           *R        [[buffer(0)]], // [B, 8192]
    device const float     *G        [[buffer(1)]], // [B, 8192]
    device const float     *G_hat    [[buffer(2)]], // [B, 8192] (b_ple_Ghat or b_ple_Ghat_spec)
    device float           *ple_hist [[buffer(3)]], // [4, 9, 8192]
    device const half      *w_conv   [[buffer(4)]], // [8192, 4]
    constant MalmBatchMeta &meta     [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint s = gid.y;
    if (j >= 8192u || s >= meta.n_slots) return;

    uint cnt = meta.slot_cnt[s];
    if (cnt == 0u) return;

    uint sid  = meta.slot_ids[s];
    uint row0 = meta.slot_row0[s];
    uint mode = meta.mode;

    device const half *wc = w_conv + j * 4u;
    float w0 = float(wc[0]), w1 = float(wc[1]), w2 = float(wc[2]), w3 = float(wc[3]);
    device float *hist = ple_hist + ulong(sid) * 9ULL * 8192ULL;

    float h[9];
    #pragma unroll
    for (uint k = 0u; k < 9u; ++k) h[k] = hist[k * 8192u + j];

    for (uint r = 0u; r < cnt; ++r) {
        ulong row_off = ulong(row0 + r) * 8192ULL + j;
        float cur = G_hat[row_off];
        if (mode != 1u) {
            float conv_v = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
            R[row_off] += G[row_off] + silu_f(conv_v);
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) h[k] = h[k + 1u];
        h[8] = cur;
    }

    if (mode != 2u) {
        #pragma unroll
        for (uint k = 0u; k < 9u; ++k) hist[k * 8192u + j] = h[k];
    }
}


// ============================================================================
// 2. Multi-Slot GDN Fused Conv1D + SiLU + L2-Norm(Q, K)
//    Per-slot cstate_all layout: [4, 30, 3, 8192] FP32 (gdn_idx = meta.layer_idx).
//    qkvz / qkv_out are bound at this layer's offset (b_qkvz/b_qkv_conv in mode 0,
//    or b_spec_qkvz[gdn_idx]/b_spec_qkv_conv[gdn_idx] in mode 2).
//    meta.mode: 0 = compute+update cstate, 1 = O(1) cstate tail advance only,
//               2 = compute read-only on cstate.
//    Launch: gridTG = (64, n_slots, 1), tg = (32, 1, 1)
//            OR gridTG = (16, n_slots, 1), tg = (128, 1, 1)
// ============================================================================
kernel void gdn_conv1d_silu_multislot(
    device const float     *qkvz       [[buffer(0)]], // [B, 12288] (layer-offset)
    device float           *cstate_all [[buffer(1)]], // [4, 30, 3, 8192]
    device const float     *w_conv     [[buffer(2)]], // [8192, 4]
    device float           *qkv_out    [[buffer(3)]], // [B, 8192] (layer-offset)
    constant MalmBatchMeta &meta       [[buffer(4)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint simd_gid                      [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x * sgs_per_tg + simd_gid;
    uint s = tg_id.y;
    if (h >= 64u || s >= meta.n_slots) return;

    uint cnt = meta.slot_cnt[s];
    if (cnt == 0u) return;

    uint sid  = meta.slot_ids[s];
    uint row0 = meta.slot_row0[s];
    uint mode = meta.mode;
    uint base = h * 128u;

    device float *cstate = cstate_all + (ulong(sid) * 30ULL + ulong(meta.layer_idx)) * 3ULL * 8192ULL;
    float4 s0 = ((device const float4 *)(cstate + 0u * 8192u + base))[lane];
    float4 s1 = ((device const float4 *)(cstate + 1u * 8192u + base))[lane];
    float4 s2 = ((device const float4 *)(cstate + 2u * 8192u + base))[lane];

    if (mode == 1u) {
        if (cnt >= 3u) {
            s0 = ((device const float4 *)(qkvz + ulong(row0 + cnt - 3u) * 12288ULL + base))[lane];
            s1 = ((device const float4 *)(qkvz + ulong(row0 + cnt - 2u) * 12288ULL + base))[lane];
            s2 = ((device const float4 *)(qkvz + ulong(row0 + cnt - 1u) * 12288ULL + base))[lane];
        } else if (cnt == 2u) {
            s0 = s2;
            s1 = ((device const float4 *)(qkvz + ulong(row0 + 0u) * 12288ULL + base))[lane];
            s2 = ((device const float4 *)(qkvz + ulong(row0 + 1u) * 12288ULL + base))[lane];
        } else {
            s0 = s1;
            s1 = s2;
            s2 = ((device const float4 *)(qkvz + ulong(row0 + 0u) * 12288ULL + base))[lane];
        }
        ((device float4 *)(cstate + 0u * 8192u + base))[lane] = s0;
        ((device float4 *)(cstate + 1u * 8192u + base))[lane] = s1;
        ((device float4 *)(cstate + 2u * 8192u + base))[lane] = s2;
        return;
    }

    device const float4 *wc = (device const float4 *)(w_conv + (base + lane * 4u) * 4u);
    float4 c0 = wc[0], c1 = wc[1], c2 = wc[2], c3 = wc[3];
    float4 w0 = float4(c0.x, c1.x, c2.x, c3.x);
    float4 w1 = float4(c0.y, c1.y, c2.y, c3.y);
    float4 w2 = float4(c0.z, c1.z, c2.z, c3.z);
    float4 w3 = float4(c0.w, c1.w, c2.w, c3.w);

    for (uint r = 0u; r < cnt; ++r) {
        uint row = row0 + r;
        float4 cur = ((device const float4 *)(qkvz + ulong(row) * 12288ULL + base))[lane];
        float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        y = float4(silu_f(y.x), silu_f(y.y), silu_f(y.z), silu_f(y.w));
        if (h < 32u) {
            float inv = rsqrt(simd_sum(dot(y, y)) + 1e-6f);
            y *= inv;
        }
        ((device float4 *)(qkv_out + ulong(row) * 8192ULL + base))[lane] = y;
        s0 = s1; s1 = s2; s2 = cur;
    }

    if (mode == 0u) {
        ((device float4 *)(cstate + 0u * 8192u + base))[lane] = s0;
        ((device float4 *)(cstate + 1u * 8192u + base))[lane] = s1;
        ((device float4 *)(cstate + 2u * 8192u + base))[lane] = s2;
    }
}


// ============================================================================
// 3. Multi-Slot GDN BF16 Recurrence with Lazy Deferred Tape Folding
//    Per-slot S_all layout: [4, 30, 32, 128, 128] BF16 stored as ushort (gdn_idx = meta.layer_idx).
//    prev_row0[s] gives the starting row in prev_qkv_conv / prev_beta_alpha for active slot s (0..3)
//    when meta.slot_pend[s] > 0u.
//    meta.mode: 0 = fold pend + run cnt + commit S,
//               1 = fold pend + replay cnt into S (no o_out),
//               2 = fold pend + commit S, then run cnt read-only on S (spec verify).
//    Launch: gridTG = (4, 32, n_slots), tg = (128, 1, 1)
// ============================================================================
template <uint MODE>
inline void gdn_recurrence_multislot_bf16_impl(
    device const float     *qkv,
    device const float     *beta_alpha,
    device const float     *ssm_a,
    device const float     *dt_bias,
    device ushort          *S_all,
    device float           *o_out,
    constant MalmBatchMeta &meta,
    device const float     *pend_qkv,
    device const float     *pend_ba,
    uint4                   prev_row0,
    threadgroup float2     *tg_bd,
    uint3                   tg_id,
    uint                    simd_gid,
    uint                    sgs_per_tg,
    uint                    lane)
{
    uint hv = tg_id.y;
    uint s  = tg_id.z;
    if (hv >= 32u || s >= meta.n_slots) return;

    uint cnt    = meta.slot_cnt[s];
    uint pend_B = meta.slot_pend[s];
    if (cnt == 0u && pend_B == 0u) return;

    uint sid    = meta.slot_ids[s];
    uint row0   = meta.slot_row0[s];
    uint p_row0 = (s == 0u) ? prev_row0.x
                : ((s == 1u) ? prev_row0.y
                : ((s == 2u) ? prev_row0.z : prev_row0.w));

    uint tid     = simd_gid * 32u + lane;
    uint tg_size = sgs_per_tg * 32u;
    uint dv0     = (tg_id.x * sgs_per_tg + simd_gid) * 8u;
    uint hk      = hv & 15u;
    float a_val  = ssm_a[hv];
    float dt_b   = dt_bias[hv];
    const float inv_sqrt_d = rsqrt(128.0f);

    device ushort *S = S_all + (ulong(sid) * 30ULL + ulong(meta.layer_idx)) * 32ULL * 128ULL * 128ULL;

    float4 sv[8];
    if (dv0 < 128u) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            sv[r] = bf16x4_to_f32(((device const ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane]);
        }
    }

    // 1. Optional lazy fold of previous step's accepted tape for this slot
    if (pend_B > 0u) {
        for (uint ti = tid; ti < pend_B; ti += tg_size) {
            device const float *bat = pend_ba + ulong(p_row0 + ti) * 64ULL;
            tg_bd[ti] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (dv0 < 128u) {
            for (uint ti = 0u; ti < pend_B; ++ti) {
                device const float *qkvt = pend_qkv + ulong(p_row0 + ti) * 8192ULL;
                float2 bd   = tg_bd[ti];
                float beta  = bd.x;
                float decay = bd.y;
                float4 kv   = ((device const float4 *)(qkvt + 2048u + hk * 128u))[lane];
                float4 v4a  = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[0];
                float4 v4b  = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[1];
                float vv[8] = { v4a.x, v4a.y, v4a.z, v4a.w, v4b.x, v4b.y, v4b.z, v4b.w };
                float pm[8];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) { sv[r] *= decay; pm[r] = dot(sv[r], kv); }
                float m[8];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) { m[r] = simd_sum(pm[r]); }
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) { sv[r] = fma(beta * (vv[r] - m[r]), kv, sv[r]); }
            }
            if (MODE == 2u) {
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    ((device ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane] = f32x4_to_bf16_rne(sv[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Run this slot's contiguous batch rows [row0 .. row0 + cnt - 1]
    for (uint t0 = 0u; t0 < cnt; t0 += 256u) {
        uint chunk = min(256u, cnt - t0);
        for (uint ti = tid; ti < chunk; ti += tg_size) {
            device const float *bat = beta_alpha + ulong(row0 + t0 + ti) * 64ULL;
            tg_bd[ti] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (dv0 < 128u) {
            for (uint ti = 0u; ti < chunk; ++ti) {
                uint row = row0 + t0 + ti;
                device const float *qkvt = qkv + ulong(row) * 8192ULL;
                float2 bd   = tg_bd[ti];
                float beta  = bd.x;
                float decay = bd.y;
                float4 kv   = ((device const float4 *)(qkvt + 2048u + hk * 128u))[lane];
                float4 v4a  = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[0];
                float4 v4b  = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[1];
                float vv[8] = { v4a.x, v4a.y, v4a.z, v4a.w, v4b.x, v4b.y, v4b.z, v4b.w };
                float pm[8];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) { sv[r] *= decay; pm[r] = dot(sv[r], kv); }
                float m[8];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) { m[r] = simd_sum(pm[r]); }
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) { sv[r] = fma(beta * (vv[r] - m[r]), kv, sv[r]); }

                if (MODE != 1u) {
                    float4 qv = ((device const float4 *)(qkvt + hk * 128u))[lane];
                    float po[8];
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) { po[r] = dot(sv[r], qv); }
                    float o[8];
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) { o[r] = simd_sum(po[r]) * inv_sqrt_d; }
                    if (lane == 0u) {
                        device float4 *op = (device float4 *)(o_out + ulong(row) * 4096ULL + hv * 128u + dv0);
                        op[0] = float4(o[0], o[1], o[2], o[3]);
                        op[1] = float4(o[4], o[5], o[6], o[7]);
                    }
                }
            }
        }
        if (t0 + 256u < cnt) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (MODE != 2u && dv0 < 128u) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            ((device ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane] = f32x4_to_bf16_rne(sv[r]);
        }
    }
}

kernel void gdn_recurrence_multislot_bf16(
    device const float     *qkv        [[buffer(0)]], // [B, 8192] (layer-offset)
    device const float     *beta_alpha [[buffer(1)]], // [B, 64] (layer-offset)
    device const float     *ssm_a      [[buffer(2)]], // [32]
    device const float     *dt_bias    [[buffer(3)]], // [32]
    device ushort          *S_all      [[buffer(4)]], // [4, 30, 32, 128, 128] BF16
    device float           *o_out      [[buffer(5)]], // [B, 4096]
    constant MalmBatchMeta &meta       [[buffer(6)]],
    device const float     *pend_qkv   [[buffer(7)]], // [8, 8192] (layer-offset)
    device const float     *pend_ba    [[buffer(8)]], // [8, 64] (layer-offset)
    constant uint4         &prev_row0  [[buffer(9)]], // per active index s=0..3 starting row in pend_*
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint simd_gid                      [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float2 tg_bd[256];
    uint mode = meta.mode;
    if (mode == 0u) {
        gdn_recurrence_multislot_bf16_impl<0u>(
            qkv, beta_alpha, ssm_a, dt_bias, S_all, o_out, meta, pend_qkv, pend_ba, prev_row0,
            tg_bd, tg_id, simd_gid, sgs_per_tg, lane);
    } else if (mode == 1u) {
        gdn_recurrence_multislot_bf16_impl<1u>(
            qkv, beta_alpha, ssm_a, dt_bias, S_all, o_out, meta, pend_qkv, pend_ba, prev_row0,
            tg_bd, tg_id, simd_gid, sgs_per_tg, lane);
    } else {
        gdn_recurrence_multislot_bf16_impl<2u>(
            qkv, beta_alpha, ssm_a, dt_bias, S_all, o_out, meta, pend_qkv, pend_ba, prev_row0,
            tg_bd, tg_id, simd_gid, sgs_per_tg, lane);
    }
}


// ============================================================================
// 4. Multi-Slot & Paged-Chunk QSA QK-Norm + IMRoPE(64) + Q8_0_v2 Paged KV Store
//    K_q/V_q/K_sc/V_sc are layer-offset pointers into the unified paged KV pool.
//    Launch: gridTG = (5, B, 1), tg = (128, 1, 1)
// ============================================================================
kernel void qsa_qknorm_rope_kvstore_multislot_q8(
    device const float     *Q_full     [[buffer(0)]],  // [B, 8192]
    device const float     *K_raw      [[buffer(1)]],  // [B, 512]
    device const float     *V_raw      [[buffer(2)]],  // [B, 512]
    device const float     *w_qnorm    [[buffer(3)]],  // [256]
    device const float     *w_knorm    [[buffer(4)]],  // [256]
    device float           *Q_out      [[buffer(5)]],  // [B, 4096]
    device float           *G_out      [[buffer(6)]],  // [B, 4096]
    device char            *K_q        [[buffer(7)]],  // [kv_stride_toks, 2, 256] (layer-offset)
    device char            *V_q        [[buffer(8)]],  // [kv_stride_toks, 2, 256] (layer-offset)
    device half            *K_sc       [[buffer(9)]],  // [kv_stride_toks, 2, 8] (layer-offset)
    device half            *V_sc       [[buffer(10)]], // [kv_stride_toks, 2, 8] (layer-offset)
    device const uint      *page_table [[buffer(11)]], // [4, max_pages_per_slot]
    constant MalmBatchMeta &meta       [[buffer(12)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint simd_gid                      [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 18u || bi >= meta.B) return;

    uint sid, pos;
    malm_ms_resolve_row(meta, bi, sid, pos);

    if (idx < 16u) {
        device const float *qh = Q_full + ulong(bi) * 8192ULL + ulong(idx) * 512ULL;
        device const float *gh = qh + 256u;
        device float       *qo = Q_out + ulong(bi) * 4096ULL + ulong(idx) * 256ULL;
        device float       *go = G_out + ulong(bi) * 4096ULL + ulong(idx) * 256ULL;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) { float v = qh[i]; ss += v * v; go[i] = gh[i]; }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = qh[lane] * inv * w_qnorm[lane];
        float x1 = qh[lane + 32u] * inv * w_qnorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;
        for (uint i = 64u + lane; i < 256u; i += 32u) qo[i] = qh[i] * inv * w_qnorm[i];
    } else {
        uint kh_i = idx - 16u;
        uint phys_t = malm_ms_phys_tok(page_table, meta.max_pages_per_slot, sid, pos);
        ulong kv_head = ulong(phys_t) * 2ULL + ulong(kh_i);

        device const float *kh = K_raw + ulong(bi) * 512ULL + ulong(kh_i) * 256ULL;
        device const float *vh = V_raw + ulong(bi) * 512ULL + ulong(kh_i) * 256ULL;
        device char *kq  = K_q  + kv_head * 256ULL;
        device half *ksc = K_sc + kv_head * 8ULL;
        device char *vq  = V_q  + kv_head * 256ULL;
        device half *vsc = V_sc + kv_head * 8ULL;

        float ss = 0.0f;
        for (uint blk = 0u; blk < 8u; ++blk) {
            uint i = blk * 32u + lane;
            float kv = kh[i];
            ss += kv * kv;
            qsa_quant_store_q8_blk32(vh[i], vq, vsc, blk, lane);
        }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = kh[lane] * inv * w_knorm[lane];
        float x1 = kh[lane + 32u] * inv * w_knorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        qsa_quant_store_q8_blk32(x0 * c - x1 * s, kq, ksc, 0u, lane);
        qsa_quant_store_q8_blk32(x0 * s + x1 * c, kq, ksc, 1u, lane);
        for (uint blk = 2u; blk < 8u; ++blk) {
            uint i = blk * 32u + lane;
            qsa_quant_store_q8_blk32(kh[i] * inv * w_knorm[i], kq, ksc, blk, lane);
        }
    }
}


// ============================================================================
// 5. Multi-Slot & Paged-Chunk QSA Indexer Q-RoPE + Raw K Ring Store
//    k_raw_all layout:
//      - chunk_mode == 0: [4, 11, raw_ring_stride, 128] FP32 (qsa_idx = meta.layer_idx, stride=16, mask=15)
//      - chunk_mode == 1: [raw_ring_stride, 128] FP32 shared ring for this layer (stride=2048, mask=2047)
//    op_flags: bit 0 = rotate Q (1), bit 1 = store K (2), both = 3.
//    Launch:
//      - op_flags == 3 (Q+K): gridTG = (2, B, 1), tg = (128, 1, 1)  OR  gridTG = (1, B, 1), tg = (160, 1, 1)
//      - op_flags == 1 (Q):   gridTG = (1, B, 1), tg = (128, 1, 1)
//      - op_flags == 2 (K):   gridTG = (1, B, 1), tg = (32, 1, 1)
// ============================================================================
kernel void qsa_indexer_qk_store_multislot(
    device const float     *Q_idx_raw [[buffer(0)]], // [B, 512] (4 heads x 128)
    device const float     *K_idx_raw [[buffer(1)]], // [B, 128]
    device const float     *w_qnorm   [[buffer(2)]], // [128]
    device float           *Q_idx_rot [[buffer(3)]], // [B, 512]
    device float           *k_raw_all [[buffer(4)]], // [4, 11, 16, 128] or [2048, 128]
    constant MalmBatchMeta &meta      [[buffer(5)]],
    constant uint          &op_flags  [[buffer(6)]], // 1=Q, 2=K, 3=Q+K
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_gid                     [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg                   [[simdgroups_per_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * sgs_per_tg + simd_gid;
    uint bi  = tg_id.y;
    if (bi >= meta.B) return;

    uint sid, pos;
    malm_ms_resolve_row(meta, bi, sid, pos);

    if (op_flags == 2u) {
        if (idx != 0u) return;
        device const float *kr = K_idx_raw + ulong(bi) * 128ULL;
        device float *k_raw_slot = (meta.chunk_mode != 0u)
            ? k_raw_all
            : (k_raw_all + (ulong(sid) * 11ULL + ulong(meta.layer_idx)) * ulong(meta.raw_ring_stride) * 128ULL);
        device float *kd = k_raw_slot + ulong(pos & meta.raw_ring_mask) * 128ULL;
        for (uint i = lane; i < 128u; i += 32u) kd[i] = kr[i];
        return;
    }

    if (idx < 4u) {
        if ((op_flags & 1u) == 0u) return;
        device const float *qh = Q_idx_raw + ulong(bi) * 512ULL + ulong(idx) * 128ULL;
        device float       *qo = Q_idx_rot + ulong(bi) * 512ULL + ulong(idx) * 128ULL;
        float ss = 0.0f;
        for (uint i = lane; i < 128u; i += 32u) { float v = qh[i]; ss += v * v; }
        float inv = rsqrt(simd_sum(ss) / 128.0f + 1e-6f);
        float x0 = qh[lane] * inv * w_qnorm[lane];
        float x1 = qh[lane + 32u] * inv * w_qnorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;
        qo[lane + 64u] = qh[lane + 64u] * inv * w_qnorm[lane + 64u];
        qo[lane + 96u] = qh[lane + 96u] * inv * w_qnorm[lane + 96u];
    } else if (idx == 4u) {
        if ((op_flags & 2u) == 0u) return;
        device const float *kr = K_idx_raw + ulong(bi) * 128ULL;
        device float *k_raw_slot = (meta.chunk_mode != 0u)
            ? k_raw_all
            : (k_raw_all + (ulong(sid) * 11ULL + ulong(meta.layer_idx)) * ulong(meta.raw_ring_stride) * 128ULL);
        device float *kd = k_raw_slot + ulong(pos & meta.raw_ring_mask) * 128ULL;
        for (uint i = lane; i < 128u; i += 32u) kd[i] = kr[i];
    }
}


// ============================================================================
// 6. Multi-Slot & Paged-Chunk QSA Indexer 4-Token Block Pooling -> Paged FP16 K_pool
//    Mean(4 tokens from raw ring) -> RMSNorm(w_knorm) -> IMRoPE(4 * logical_blk) -> FP16 at phys_blk.
//    Launch: gridTG = (n_items, 1, 1), tg = (32, 1, 1)
// ============================================================================
kernel void qsa_indexer_pool_blocks_multislot(
    device const float           *k_raw_all    [[buffer(0)]], // [4, 11, 16, 128] or [2048, 128]
    device const float           *w_knorm      [[buffer(1)]], // [128]
    device half                  *k_pool_cache [[buffer(2)]], // [idx_pool_stride_blks, 128] (layer-offset)
    device const MalmIdxPoolItem *items        [[buffer(3)]], // [n_items]
    constant uint                &n_items      [[buffer(4)]],
    constant MalmBatchMeta       &meta         [[buffer(5)]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint lane                                  [[thread_index_in_simdgroup]])
{
    if (tg_id >= n_items) return;
    MalmIdxPoolItem it = items[tg_id];

    device const float *k_raw_slot = (meta.chunk_mode != 0u)
        ? k_raw_all
        : (k_raw_all + (ulong(it.slot_id) * 11ULL + ulong(meta.layer_idx)) * ulong(meta.raw_ring_stride) * 128ULL);

    uint p    = it.logical_blk * 4u;
    uint mask = meta.raw_ring_mask;
    uint r0   = (p + 0u) & mask;
    uint r1   = (p + 1u) & mask;
    uint r2   = (p + 2u) & mask;
    uint r3   = (p + 3u) & mask;

    float m0 = 0.25f * (k_raw_slot[r0 * 128u + lane]       + k_raw_slot[r1 * 128u + lane]       + k_raw_slot[r2 * 128u + lane]       + k_raw_slot[r3 * 128u + lane]);
    float m1 = 0.25f * (k_raw_slot[r0 * 128u + lane + 32u] + k_raw_slot[r1 * 128u + lane + 32u] + k_raw_slot[r2 * 128u + lane + 32u] + k_raw_slot[r3 * 128u + lane + 32u]);
    float m2 = 0.25f * (k_raw_slot[r0 * 128u + lane + 64u] + k_raw_slot[r1 * 128u + lane + 64u] + k_raw_slot[r2 * 128u + lane + 64u] + k_raw_slot[r3 * 128u + lane + 64u]);
    float m3 = 0.25f * (k_raw_slot[r0 * 128u + lane + 96u] + k_raw_slot[r1 * 128u + lane + 96u] + k_raw_slot[r2 * 128u + lane + 96u] + k_raw_slot[r3 * 128u + lane + 96u]);

    float inv = rsqrt(simd_sum(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3) / 128.0f + 1e-6f);
    float x0 = m0 * inv * w_knorm[lane];
    float x1 = m1 * inv * w_knorm[lane + 32u];
    float freq = fast::exp2(-0.72667177f * float(lane));
    float theta = float(p) * freq;
    float c = cos(theta), s = sin(theta);

    device half *kp = k_pool_cache + ulong(it.phys_blk) * 128ULL;
    kp[lane]       = half(x0 * c - x1 * s);
    kp[lane + 32u] = half(x0 * s + x1 * c);
    kp[lane + 64u] = half(m2 * inv * w_knorm[lane + 64u]);
    kp[lane + 96u] = half(m3 * inv * w_knorm[lane + 96u]);
}


// ============================================================================
// 7. Multi-Slot & Paged-Chunk QSA Indexer Paged Block Scoring
//    Scores visible logical blocks lb < (pos + 1) >> 2 via page_table -> k_pool_cache[phys_blk].
//    Each SIMDgroup caches all 4 Q heads in float4 registers once and scores 2 blocks in the same page.
//    Launch: gridTG = ((max_n_vis + 7) / 8, B, 1), tg = (128, 1, 1)
// ============================================================================
kernel void qsa_indexer_score_blocks_multislot(
    device const float     *Q_idx_rot    [[buffer(0)]], // [B, 512]
    device const half      *k_pool_cache [[buffer(1)]], // [idx_pool_stride_blks, 128] FP16 (layer-offset)
    device float           *scores       [[buffer(2)]], // [B, meta.max_b_scores]
    device const uint      *page_table   [[buffer(3)]], // [4, meta.max_pages_per_slot]
    constant MalmBatchMeta &meta         [[buffer(4)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint simd_gid                        [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    uint b0    = tg_id.x * 8u + simd_gid * 2u;
    uint bi    = tg_id.y;
    uint max_b = meta.max_b_scores;
    if (b0 >= max_b || bi >= meta.B) return;

    uint sid, pos;
    malm_ms_resolve_row(meta, bi, sid, pos);
    uint n_vis = (pos + 1u) >> 2;
    device float *sb = scores + ulong(bi) * ulong(max_b);

    // Early return before touching page_table when both blocks are beyond this row's causal horizon
    if (b0 >= n_vis) {
        if (lane == 0u) {
            sb[b0] = -INFINITY;
            if (b0 + 1u < max_b) sb[b0 + 1u] = -INFINITY;
        }
        return;
    }

    // b0 is even and MALM_MS_PAGE_BLOCKS == 64 is even, so b0 and b0+1 always share one physical page!
    uint phys_blk0 = malm_ms_phys_blk(page_table, meta.max_pages_per_slot, sid, b0);

    device const float *qb = Q_idx_rot + ulong(bi) * 512ULL;
    float4 q0 = ((device const float4 *)(qb +   0u))[lane];
    float4 q1 = ((device const float4 *)(qb + 128u))[lane];
    float4 q2 = ((device const float4 *)(qb + 256u))[lane];
    float4 q3 = ((device const float4 *)(qb + 384u))[lane];
    const float kScale = rsqrt(128.0f);

    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        uint lb = b0 + j;
        if (lb >= max_b) break;
        if (lb >= n_vis) {
            if (lane == 0u) sb[lb] = -INFINITY;
            continue;
        }
        uint phys_blk = phys_blk0 + j;
        float4 kv = float4(((device const half4 *)(k_pool_cache + ulong(phys_blk) * 128ULL))[lane]);
        float total = max(0.0f, simd_sum(dot(q0, kv)))
                    + max(0.0f, simd_sum(dot(q1, kv)))
                    + max(0.0f, simd_sum(dot(q2, kv)))
                    + max(0.0f, simd_sum(dot(q3, kv)));
        if (lane == 0u) sb[lb] = total * kScale;
    }
}


// ============================================================================
// 8. Multi-Slot & Paged-Chunk Exact Top-512 Selector with Physical Token Translation
//    Reuses s_topk512_radix_float_stream & s_topk512_tg_prefix_sum from qsa_attention.metal.
//    Translates all emitted token indices into physical KV indices so unmodified
//    qsa_attn_sparse_gqa8_{batch,splitk,mma}_q8* kernels run directly on sel_pos / sel_len!
//    Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void qsa_indexer_topk512_multislot(
    device const float     *scores     [[buffer(0)]], // [B, meta.max_b_scores]
    device uint            *sel_pos    [[buffer(1)]], // [B, 2056] physical token indices
    device uint            *sel_len    [[buffer(2)]], // [B]
    device const uint      *page_table [[buffer(3)]], // [4, meta.max_pages_per_slot]
    constant MalmBatchMeta &meta       [[buffer(4)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]])
{
    uint bi = tg_id;
    if (bi >= meta.B) return;

    uint sid, pos;
    malm_ms_resolve_row(meta, bi, sid, pos);
    uint max_b     = meta.max_b_scores;
    uint max_pages = meta.max_pages_per_slot;
    uint n_vis     = (pos + 1u) >> 2;
    device uint *dst = sel_pos + ulong(bi) * 2056ULL;

    if (n_vis <= 512u) {
        for (uint p = tid; p <= pos; p += 256u) {
            dst[p] = malm_ms_phys_tok(page_table, max_pages, sid, p);
        }
        if (tid == 0u) sel_len[bi] = pos + 1u;
        return;
    }

    ulong row_off = ulong(bi) * ulong(max_b);
    device const float *sb = scores + row_off;
    bool aligned4 = ((row_off & 3ULL) == 0ULL);

    threadgroup atomic_uint hist[2048];
    threadgroup uint sg_tot_eq[9];
    threadgroup uint sg_tot_f[9];
    threadgroup uint sh_prefix_val;
    threadgroup uint sh_remaining;
    threadgroup uint sh_exact_boundary;

    s_topk512_radix_float_stream<2048u>(sb, n_vis, aligned4, hist, sg_tot_eq,
                                        sh_prefix_val, sh_remaining, sh_exact_boundary, tid, lane, sg);

    uint k512        = sh_prefix_val;
    bool exact_b     = (sh_exact_boundary != 0u);
    uint tie_quota   = sh_remaining;
    uint eq_consumed = 0u;
    uint out_base    = 0u;

    for (uint chunk_b0 = 0u; chunk_b0 < n_vis && out_base < 512u; chunk_b0 += 8192u) {
        uint chunk_end = min(chunk_b0 + 8192u, n_vis);
        uint b0 = chunk_b0 + (tid << 5);
        uint mask_gt = 0u, mask_eq = 0u;

        if (b0 < chunk_end) {
            uint n_loc = min(32u, chunk_end - b0);
            if (exact_b) {
                if (n_loc == 32u && aligned4) {
                    device const float4 *s4 = (device const float4 *)(sb + b0);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        float4 v = s4[j];
                        if (float_to_ordered_u32(v.x) >= k512) mask_gt |= (1u << (j * 4u + 0u));
                        if (float_to_ordered_u32(v.y) >= k512) mask_gt |= (1u << (j * 4u + 1u));
                        if (float_to_ordered_u32(v.z) >= k512) mask_gt |= (1u << (j * 4u + 2u));
                        if (float_to_ordered_u32(v.w) >= k512) mask_gt |= (1u << (j * 4u + 3u));
                    }
                } else {
                    for (uint j = 0u; j < n_loc; ++j) {
                        if (float_to_ordered_u32(sb[b0 + j]) >= k512) mask_gt |= (1u << j);
                    }
                }
            } else {
                if (n_loc == 32u && aligned4) {
                    device const float4 *s4 = (device const float4 *)(sb + b0);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        float4 v = s4[j];
                        uint k0 = float_to_ordered_u32(v.x);
                        uint k1 = float_to_ordered_u32(v.y);
                        uint k2 = float_to_ordered_u32(v.z);
                        uint k3 = float_to_ordered_u32(v.w);
                        if (k0 > k512) mask_gt |= (1u << (j * 4u + 0u)); else if (k0 == k512) mask_eq |= (1u << (j * 4u + 0u));
                        if (k1 > k512) mask_gt |= (1u << (j * 4u + 1u)); else if (k1 == k512) mask_eq |= (1u << (j * 4u + 1u));
                        if (k2 > k512) mask_gt |= (1u << (j * 4u + 2u)); else if (k2 == k512) mask_eq |= (1u << (j * 4u + 2u));
                        if (k3 > k512) mask_gt |= (1u << (j * 4u + 3u)); else if (k3 == k512) mask_eq |= (1u << (j * 4u + 3u));
                    }
                } else {
                    for (uint j = 0u; j < n_loc; ++j) {
                        uint k = float_to_ordered_u32(sb[b0 + j]);
                        if (k > k512) mask_gt |= (1u << j);
                        else if (k == k512) mask_eq |= (1u << j);
                    }
                }
            }
        }

        uint kept_eq = 0u;
        if (!exact_b && eq_consumed < tie_quota) {
            uint eq_cnt = popcount(mask_eq);
            uint chunk_eq_tot = 0u;
            uint eq_exc = s_topk512_tg_prefix_sum(eq_cnt, sg_tot_eq, lane, sg, chunk_eq_tot);
            uint eq_before = eq_consumed + eq_exc;
            if (eq_before < tie_quota && mask_eq != 0u) {
                uint want = min(eq_cnt, tie_quota - eq_before);
                uint m = mask_eq;
                for (uint i = 0u; i < want; ++i) {
                    uint lsb = m & (~m + 1u);
                    kept_eq |= lsb;
                    m ^= lsb;
                }
            }
            eq_consumed += chunk_eq_tot;
        }

        uint final_mask = mask_gt | kept_eq;
        uint f_cnt = popcount(final_mask);
        uint chunk_f_tot = 0u;
        uint f_exc = s_topk512_tg_prefix_sum(f_cnt, sg_tot_f, lane, sg, chunk_f_tot);
        uint out_b = out_base + f_exc;
        out_base += chunk_f_tot;

        uint m = final_mask;
        while (m != 0u) {
            uint bit = ctz(m);
            m &= m - 1u;
            uint lb = b0 + bit;
            uint phys_p0 = malm_ms_phys_blk(page_table, max_pages, sid, lb) * 4u;
            ((device uint4 *)(dst + out_b * 4u))[0] = uint4(phys_p0, phys_p0 + 1u, phys_p0 + 2u, phys_p0 + 3u);
            out_b++;
        }
        if (chunk_end < n_vis && out_base < 512u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint tail_start = n_vis * 4u;
    uint tail_len   = (pos + 1u) - tail_start;
    if (tid < tail_len) {
        dst[2048u + tid] = malm_ms_phys_tok(page_table, max_pages, sid, tail_start + tid);
    }
    if (tid == 0u) sel_len[bi] = 2048u + tail_len;
}


// ============================================================================
// 9. Post-Verify Multi-Slot PLE History Advance
//    Advances each active slot sid = meta.slot_ids[s] by meta.slot_emit[s] contiguous rows
//    starting at meta.slot_row0[s] from Ghat_spec.
//    Launch: gridTG = (32, n_slots, 1), tg = (256, 1, 1)
// ============================================================================
kernel void ple_hist_advance_multislot(
    device const float     *Ghat_spec [[buffer(0)]], // [8, 8192]
    device float           *ple_hist  [[buffer(1)]], // [4, 9, 8192]
    constant MalmBatchMeta &meta      [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint s = gid.y;
    if (j >= 8192u || s >= meta.n_slots) return;

    uint n_emit = meta.slot_emit[s];
    if (n_emit == 0u) return;

    uint sid  = meta.slot_ids[s];
    uint row0 = meta.slot_row0[s];
    device float *hist = ple_hist + ulong(sid) * 9ULL * 8192ULL;

    float h[9];
    #pragma unroll
    for (uint k = 0u; k < 9u; ++k) h[k] = hist[k * 8192u + j];

    for (uint i = 0u; i < n_emit; ++i) {
        float cur = Ghat_spec[ulong(row0 + i) * 8192ULL + j];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) h[k] = h[k + 1u];
        h[8] = cur;
    }

    #pragma unroll
    for (uint k = 0u; k < 9u; ++k) hist[k * 8192u + j] = h[k];
}


// ============================================================================
// 10. Post-Verify Multi-Slot GDN Conv1D CState Advance (All 30 Layers x n_slots in 1 Dispatch!)
//     Advances each active slot sid = meta.slot_ids[s] across all 30 GDN layers by
//     meta.slot_emit[s] contiguous rows starting at meta.slot_row0[s] from spec_qkvz.
//     Launch: gridTG = (64, 30, n_slots), tg = (32, 1, 1)
// ============================================================================
kernel void gdn_conv1d_adv_all30_multislot(
    device const float     *spec_qkvz  [[buffer(0)]], // [30, 8, 12288]
    device float           *cstate_all [[buffer(1)]], // [4, 30, 3, 8192]
    constant MalmBatchMeta &meta       [[buffer(2)]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x, gdn_idx = tg_id.y, s = tg_id.z;
    if (h >= 64u || gdn_idx >= 30u || s >= meta.n_slots) return;

    uint n_emit = meta.slot_emit[s];
    if (n_emit == 0u) return;

    uint sid  = meta.slot_ids[s];
    uint row0 = meta.slot_row0[s];
    uint base = h * 128u;

    device const float *qkvz = spec_qkvz + ulong(gdn_idx) * 8ULL * 12288ULL;
    device float       *cs   = cstate_all + (ulong(sid) * 30ULL + ulong(gdn_idx)) * 3ULL * 8192ULL;

    float4 s0, s1, s2;
    if (n_emit >= 3u) {
        s0 = ((device const float4 *)(qkvz + ulong(row0 + n_emit - 3u) * 12288ULL + base))[lane];
        s1 = ((device const float4 *)(qkvz + ulong(row0 + n_emit - 2u) * 12288ULL + base))[lane];
        s2 = ((device const float4 *)(qkvz + ulong(row0 + n_emit - 1u) * 12288ULL + base))[lane];
    } else if (n_emit == 2u) {
        s0 = ((device const float4 *)(cs + 2u * 8192u + base))[lane];
        s1 = ((device const float4 *)(qkvz + ulong(row0 + 0u) * 12288ULL + base))[lane];
        s2 = ((device const float4 *)(qkvz + ulong(row0 + 1u) * 12288ULL + base))[lane];
    } else {
        s0 = ((device const float4 *)(cs + 1u * 8192u + base))[lane];
        s1 = ((device const float4 *)(cs + 2u * 8192u + base))[lane];
        s2 = ((device const float4 *)(qkvz + ulong(row0 + 0u) * 12288ULL + base))[lane];
    }

    ((device float4 *)(cs + 0u * 8192u + base))[lane] = s0;
    ((device float4 *)(cs + 1u * 8192u + base))[lane] = s1;
    ((device float4 *)(cs + 2u * 8192u + base))[lane] = s2;
}


// ============================================================================
// 11. Multi-Slot GPU Union Builder for Lossless Shared-KV MMA Verify (<= 64K pool)
//     Merges B <= 8 rows' physical sel_pos[bi, 0..sel_len[bi]-1] (across 1..4 slots,
//     scrambled pages, and CoW-shared prefix pages) into deduplicated physical
//     union_pos[] + 8-bit row bitmask union_mask[] for qsa_attn_sparse_gqa8_verify_shared_sk_q8
//     with flags = 5 (use_union_mask | tail_in_shared). Zero extra Metal RAM!
//     Invariant: for every row bi, full 4-tok blocks [0 .. (sel_len[bi] & ~3)) are
//     4-token aligned in physical KV, and trailing <= 3 tokens are deduplicated in
//     tail_pos[32] with disjoint row masks (zero double-counting, zero causal leaks).
//     Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void qsa_indexer_union_topk512_multislot(
    device const uint  *sel_pos    [[buffer(0)]], // [B, 2056] physical token indices
    device const uint  *sel_len    [[buffer(1)]], // [B]
    device uint        *union_pos  [[buffer(2)]], // [<= B * 2056]
    device uchar       *union_mask [[buffer(3)]], // [<= B * 2056]
    device uint        *union_len  [[buffer(4)]], // [1]
    constant uint4     &params     [[buffer(5)]], // (B, max_phys_blks, 0, 0)
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint blk_mask[4096]; // 16 KiB: 16,384 physical 4-tok blocks = 65,536 tokens
    threadgroup uint tail_pos[32];          // <= 8 rows * 3 unpooled tail tokens = <= 24
    threadgroup uint tail_mask[32];
    threadgroup uint sh_n_tail;
    threadgroup uint sg_tot[8];
    threadgroup uint sh_total_blks;

    uint B           = min(params.x, 8u);
    uint n_phys_blks = min(params.y, 16384u);
    uint n_words     = (n_phys_blks + 3u) >> 2;

    for (uint w = tid; w < n_words; w += 256u) {
        atomic_store_explicit(&blk_mask[w], 0u, memory_order_relaxed);
    }
    if (tid == 0u) sh_n_tail = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bi = 0u; bi < B; ++bi) {
        uint n_sel   = min(sel_len[bi], 2056u);
        uint n_blk   = n_sel >> 2;
        uint row_bit = 1u << bi;
        device const uint *sp = sel_pos + bi * 2056u;
        for (uint b = tid; b < n_blk; b += 256u) {
            uint phys_blk = sp[b * 4u] >> 2;
            if (phys_blk < n_phys_blks) {
                atomic_fetch_or_explicit(
                    &blk_mask[phys_blk >> 2],
                    row_bit << ((phys_blk & 3u) * 8u),
                    memory_order_relaxed
                );
            }
        }
    }

    if (tid == 0u) {
        uint n_tail = 0u;
        for (uint bi = 0u; bi < B; ++bi) {
            uint n_sel      = min(sel_len[bi], 2056u);
            uint tail_start = n_sel & ~3u;
            uint row_bit    = 1u << bi;
            device const uint *sp = sel_pos + bi * 2056u;
            for (uint idx = tail_start; idx < n_sel; ++idx) {
                uint t = sp[idx];
                bool found = false;
                for (uint k = 0u; k < n_tail; ++k) {
                    if (tail_pos[k] == t) {
                        tail_mask[k] |= row_bit;
                        found = true;
                        break;
                    }
                }
                if (!found && n_tail < 32u) {
                    tail_pos[n_tail]  = t;
                    tail_mask[n_tail] = row_bit;
                    n_tail++;
                }
            }
        }
        sh_n_tail = n_tail;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_blk_base = 0u;
    for (uint w0 = 0u; w0 < n_words; w0 += 256u) {
        uint w_idx = w0 + tid;
        uint w = (w_idx < n_words) ? atomic_load_explicit(&blk_mask[w_idx], memory_order_relaxed) : 0u;
        uint b0 = (w >>  0) & 0xFFu;
        uint b1 = (w >>  8) & 0xFFu;
        uint b2 = (w >> 16) & 0xFFu;
        uint b3 = (w >> 24) & 0xFFu;
        uint cnt = uint(b0 != 0u) + uint(b1 != 0u) + uint(b2 != 0u) + uint(b3 != 0u);

        uint sg_inc = simd_prefix_inclusive_sum(cnt);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            uint v = sg_tot[lane];
            sg_tot[lane] = simd_prefix_exclusive_sum(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint my_off = out_blk_base + (sg_inc - cnt) + sg_tot[sg];
        if (tid == 255u) sh_total_blks = out_blk_base + sg_inc + sg_tot[7];

        if (w != 0u) {
            uint blk_base = w_idx << 2;
            if (b0 != 0u) {
                uint p0 = (blk_base + 0u) << 2;
                ((device uint4 *)(union_pos + my_off * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
                ((device uint  *)(union_mask + my_off * 4u))[0] = b0 * 0x01010101u;
                my_off++;
            }
            if (b1 != 0u) {
                uint p0 = (blk_base + 1u) << 2;
                ((device uint4 *)(union_pos + my_off * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
                ((device uint  *)(union_mask + my_off * 4u))[0] = b1 * 0x01010101u;
                my_off++;
            }
            if (b2 != 0u) {
                uint p0 = (blk_base + 2u) << 2;
                ((device uint4 *)(union_pos + my_off * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
                ((device uint  *)(union_mask + my_off * 4u))[0] = b2 * 0x01010101u;
                my_off++;
            }
            if (b3 != 0u) {
                uint p0 = (blk_base + 3u) << 2;
                ((device uint4 *)(union_pos + my_off * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
                ((device uint  *)(union_mask + my_off * 4u))[0] = b3 * 0x01010101u;
                my_off++;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_blk_base = sh_total_blks;
    }

    if (tid == 0u) {
        uint out_tok = out_blk_base * 4u;
        uint n_tail  = sh_n_tail;
        for (uint k = 0u; k < n_tail; ++k) {
            union_pos[out_tok]  = tail_pos[k];
            union_mask[out_tok] = uchar(tail_mask[k]);
            out_tok++;
        }
        union_len[0] = out_tok;
    }
}
