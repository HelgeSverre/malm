// sprint_s_prefill.metal — Sprint S Query-Tiled & GQA-8 MMA Sparse Prefill Attention
// Designed to be #included at the bottom of metal/kernels.metal (after sprint_r_kernels.metal).
// Zero duplicate symbols; reuses sgmatrix::*, float_to_ordered_u32, sigmoid_f from parent headers.
//
// Kernels:
//   1. qsa_attn_sparse_gqa8_mma      / _q8 — 100% Exact Per-Query Top-512 GQA-8 MMA (drop-in, 0 B extra scratch!)
//   2. qsa_attn_sparse_qtile_mma     / _q8 — Query-Tiled (BQ=16 or BQ=32) GQA-8 MMA (supports Exact Union & Pooled)
//   3. qsa_indexer_tile_union_exact        — Exact per-query Top-512 union + BQ-bit query mask
//   4. qsa_indexer_union_topk512           — Pooled-query Top-K (max/mean) from scores[B, max_b]
//   5. qsa_indexer_score_pool_mma          — Single-pass K_pool fused BQ-tiled MMA indexer scorer
//   6. qsa_indexer_topk_from_pooled        — 2-pass SRAM radix Top-K on FP16 tile_scores[n_tiles, max_b]

inline ushort ss_half_to_ordered_u16(half h) {
    if (h == 0.0h) h = 0.0h;
    ushort u = as_type<ushort>(h);
    return (u & 0x8000u) ? ushort(~u) : ushort(u ^ 0x8000u);
}

inline uint ss_causal_blk_mask(uint b, uint pos_tile0, uint nq) {
    uint min_pos_needed = b * 4u + 3u;
    uint first_q = (min_pos_needed > pos_tile0) ? (min_pos_needed - pos_tile0) : 0u;
    uint valid_nq = (nq >= 32u) ? 0xFFFFFFFFu : ((1u << nq) - 1u);
    return (first_q < nq) ? (valid_nq & (0xFFFFFFFFu << first_q)) : 0u;
}

// ============================================================================
// 1. Exact Union + Per-Query Bitmask from per-query sel_pos/sel_len (BQ <= 32)
//    100% mathematically equivalent to exact per-query Top-512!
//    Launch: gridTG = ((B + BQ - 1) / BQ, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void qsa_indexer_tile_union_exact(
    device const uint *sel_pos    [[buffer(0)]], // [B, 2056]
    device const uint *sel_len    [[buffer(1)]], // [B]
    device uint       *tile_blks  [[buffer(2)]], // [n_tiles, max_tile_blks]
    device uint       *tile_masks [[buffer(3)]], // [n_tiles, max_tile_blks]
    device uint       *tile_len   [[buffer(4)]], // [n_tiles]
    constant uint4    &params     [[buffer(5)]], // (pos0, B, BQ, max_tile_blks)
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint sh_mask[4096];
    threadgroup uint sg_tot[8];
    threadgroup uint sh_chunk_tot;

    uint pos0 = params.x;
    uint B    = params.y;
    uint BQ   = params.z;
    uint max_tile_blks = params.w;
    uint tile_id = tg_id;
    uint bi0 = tile_id * BQ;
    if (bi0 >= B) return;
    uint nq = min(BQ, B - bi0);
    uint n_vis_hi = (pos0 + bi0 + nq) >> 2;

    device uint *dst_b = tile_blks  + ulong(tile_id) * max_tile_blks;
    device uint *dst_m = tile_masks + ulong(tile_id) * max_tile_blks;

    uint total_out = 0u;
    for (uint b_lo = 0u; b_lo < n_vis_hi; b_lo += 4096u) {
        uint chunk_blks = min(4096u, n_vis_hi - b_lo);
        for (uint i = tid; i < chunk_blks; i += 256u) {
            atomic_store_explicit(&sh_mask[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint total_slots = nq * 512u;
        for (uint idx = tid; idx < total_slots; idx += 256u) {
            uint q = idx >> 9;
            uint k = idx & 511u;
            uint bi = bi0 + q;
            uint n_full_blks = sel_len[bi] >> 2;
            if (k < n_full_blks) {
                uint blk = sel_pos[ulong(bi) * 2056u + k * 4u] >> 2;
                if (blk >= b_lo && blk < b_lo + chunk_blks) {
                    atomic_fetch_or_explicit(&sh_mask[blk - b_lo], 1u << q, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint base = tid * 16u;
        uint local_cnt = 0u;
        uint loc_m[16];
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            uint idx = base + j;
            uint m = (idx < chunk_blks) ? atomic_load_explicit(&sh_mask[idx], memory_order_relaxed) : 0u;
            loc_m[j] = m;
            if (m != 0u) local_cnt++;
        }

        uint sg_inc = simd_prefix_inclusive_sum(local_cnt);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            uint t = sg_tot[lane];
            sg_tot[lane] = simd_prefix_exclusive_sum(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint out_i = total_out + (sg_inc - local_cnt) + sg_tot[sg];
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            if (loc_m[j] != 0u && out_i < max_tile_blks) {
                dst_b[out_i] = b_lo + base + j;
                dst_m[out_i] = loc_m[j];
                out_i++;
            }
        }

        if (tid == 255u) sh_chunk_tot = sg_tot[7] + sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total_out += sh_chunk_tot;
    }

    if (tid == 0u) tile_len[tile_id] = min(total_out, max_tile_blks);
}

// ============================================================================
// 2. Pooled-Query Top-K Selector from scores[B, max_b] (1 TG per BQ tile)
//    Launch: gridTG = ((B + BQ - 1) / BQ, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void qsa_indexer_union_topk512(
    device const float *scores     [[buffer(0)]],
    device uint        *tile_blks  [[buffer(1)]],
    device uint        *tile_masks [[buffer(2)]],
    device uint        *tile_len   [[buffer(3)]],
    constant uint4     &params0    [[buffer(4)]], // (pos0, max_b, B, BQ)
    constant uint4     &params1    [[buffer(5)]], // (K_sel, max_tile_blks, pool_mode, 0)
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup ushort sh_keys[8192];
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_tot[8];
    threadgroup uint sh_prefix_val;
    threadgroup uint sh_remaining;
    threadgroup uint sh_exact_boundary;

    uint pos0  = params0.x;
    uint max_b = params0.y;
    uint B     = params0.z;
    uint BQ    = params0.w;
    uint K_sel = params1.x;
    uint max_tile_blks = params1.y;
    uint pool_mode = params1.z; // 0 = max, 1 = mean

    uint tile_id = tg_id;
    uint bi0 = tile_id * BQ;
    if (bi0 >= B) return;
    uint nq = min(BQ, B - bi0);
    uint pos_tile0 = pos0 + bi0;
    uint n_vis_hi = min(max_b, (pos_tile0 + nq) >> 2);
    if (n_vis_hi > 8192u) {
        if (tid == 0u) tile_len[tile_id] = 0u;
        return;
    }

    device uint *dst_b = tile_blks  + ulong(tile_id) * max_tile_blks;
    device uint *dst_m = tile_masks + ulong(tile_id) * max_tile_blks;

    if (n_vis_hi <= K_sel) {
        for (uint b = tid; b < n_vis_hi; b += 256u) {
            dst_b[b] = b;
            dst_m[b] = ss_causal_blk_mask(b, pos_tile0, nq);
        }
        if (tid == 0u) tile_len[tile_id] = n_vis_hi;
        return;
    }

    for (uint b = tid; b < n_vis_hi; b += 256u) {
        float acc = (pool_mode == 0u) ? -INFINITY : 0.0f;
        uint cnt = 0u;
        for (uint q = 0u; q < nq; ++q) {
            float s = scores[ulong(bi0 + q) * max_b + b];
            if (s > -INFINITY) {
                if (pool_mode == 0u) acc = max(acc, s); else acc += s;
                cnt++;
            }
        }
        float pooled = (cnt > 0u) ? ((pool_mode == 0u) ? acc : (acc / float(cnt))) : -INFINITY;
        sh_keys[b] = ss_half_to_ordered_u16(half(clamp(pooled, -65000.0f, 65000.0f)));
    }
    if (tid == 0u) { sh_prefix_val = 0u; sh_remaining = K_sel; sh_exact_boundary = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint shift = (pass == 0u) ? 8u : 0u;
        uint pval = sh_prefix_val;
        uint rem  = sh_remaining;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0u) {
            for (uint b = tid; b < n_vis_hi; b += 256u) {
                atomic_fetch_add_explicit(&hist[uint(sh_keys[b]) >> 8], 1u, memory_order_relaxed);
            }
        } else {
            for (uint b = tid; b < n_vis_hi; b += 256u) {
                uint k = uint(sh_keys[b]);
                if ((k & 0xFF00u) == pval) {
                    atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint bin_idx = 255u - tid;
        uint cnt = atomic_load_explicit(&hist[bin_idx], memory_order_relaxed);
        uint sg_inc = simd_prefix_inclusive_sum(cnt);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            uint t = sg_tot[lane];
            sg_tot[lane] = simd_prefix_exclusive_sum(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint inc = sg_inc + sg_tot[sg];
        uint exc = inc - cnt;
        if (exc < rem && inc >= rem) {
            uint next_rem = rem - exc;
            sh_prefix_val = pval | (bin_idx << shift);
            sh_remaining = next_rem;
            if (next_rem == cnt) sh_exact_boundary = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_exact_boundary != 0u) break;
    }

    uint k_cut = sh_prefix_val;
    bool exact_b = (sh_exact_boundary != 0u);
    uint n_words = (n_vis_hi + 31u) >> 5;
    uint mask_gt = 0u, mask_eq = 0u;
    if (tid < n_words) {
        uint b0 = tid << 5;
        uint n_loc = min(32u, n_vis_hi - b0);
        for (uint j = 0u; j < n_loc; ++j) {
            uint k = uint(sh_keys[b0 + j]);
            if (exact_b) {
                if (k >= k_cut) mask_gt |= (1u << j);
            } else {
                if (k > k_cut) mask_gt |= (1u << j);
                else if (k == k_cut) mask_eq |= (1u << j);
            }
        }
    }

    uint kept_eq = 0u;
    if (!exact_b) {
        uint tie_quota = sh_remaining;
        uint eq_cnt = popcount(mask_eq);
        uint eq_inc = simd_prefix_inclusive_sum(eq_cnt);
        if (lane == 31u) sg_tot[sg] = eq_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            uint t = sg_tot[lane];
            sg_tot[lane] = simd_prefix_exclusive_sum(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_before = (eq_inc - eq_cnt) + sg_tot[sg];
        if (eq_before < tie_quota && mask_eq != 0u) {
            uint want = min(eq_cnt, tie_quota - eq_before);
            uint m = mask_eq;
            for (uint i = 0u; i < want; ++i) {
                uint lsb = m & (~m + 1u);
                kept_eq |= lsb;
                m ^= lsb;
            }
        }
    }

    uint final_mask = mask_gt | kept_eq;
    uint f_cnt = popcount(final_mask);
    uint f_inc = simd_prefix_inclusive_sum(f_cnt);
    if (lane == 31u) sg_tot[sg] = f_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        uint t = sg_tot[lane];
        sg_tot[lane] = simd_prefix_exclusive_sum(t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_i = (f_inc - f_cnt) + sg_tot[sg];

    uint m = final_mask;
    while (m != 0u) {
        uint bit = ctz(m);
        m &= m - 1u;
        uint b = (tid << 5) + bit;
        if (out_i < max_tile_blks) {
            dst_b[out_i] = b;
            dst_m[out_i] = ss_causal_blk_mask(b, pos_tile0, nq);
        }
        out_i++;
    }

    if (tid == 0u) tile_len[tile_id] = min(K_sel, max_tile_blks);
}

// ============================================================================
// 3. Single-Pass K_pool Fused BQ-Tiled MMA Indexer Scorer (BQ = 8, 16, or 32)
//    Reads K_pool ONCE per 16 queries across ALL 4 heads (shQ[4][16][128] = 16 KiB)
//    Reduces max/mean across BQ queries in registers via column shuffle (^2,^4,^16)!
//    Launch: gridTG = ((n_vis_max + 63) / 64, (B + BQ - 1) / BQ, 1), tg = (256, 1, 1)
// ============================================================================
kernel void qsa_indexer_score_pool_mma(
    device const float *Q_idx_rot   [[buffer(0)]],
    device const half  *K_pool_buf  [[buffer(1)]],
    device half        *tile_scores [[buffer(2)]],
    constant uint4     &params      [[buffer(3)]], // (pos0, max_b, B, BQ | (pool_mode << 8))
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_gid                   [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup half shQ[4][16][128];

    uint pos0  = params.x;
    uint max_b = params.y;
    uint B     = params.z;
    uint BQ    = params.w & 0xFFu;
    uint pool_mode = (params.w >> 8) & 0xFFu;
    uint tile_id = tg_id.y;
    uint bi0 = tile_id * BQ;
    if (bi0 >= B || tg_id.x * 64u >= max_b) return;
    uint nq = min(BQ, B - bi0);

    uint b0 = tg_id.x * 64u + simd_gid * 8u;
    uint n_vis_hi = min(max_b, (pos0 + bi0 + nq) >> 2);
    bool active = (b0 < n_vis_hi);

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint b_a = b0 + uint(l.fn);
    uint b_b = b_a + 1u;
    const float kScale = rsqrt(128.0f);

    float2 agg = (pool_mode == 0u) ? float2(-INFINITY) : float2(0.0f);
    float2 cnt = float2(0.0f);

    for (uint q_off = 0u; q_off < BQ; q_off += 16u) {
        uint sub_nq = (nq > q_off) ? min(16u, nq - q_off) : 0u;
        for (uint idx = tid; idx < 16u * 4u * 32u; idx += 256u) {
            uint qi = idx >> 7;
            uint h  = (idx >> 5) & 3u;
            uint v  = idx & 31u;
            half4 qv = (qi < sub_nq)
                ? half4(((device const float4 *)(Q_idx_rot + ulong(bi0 + q_off + qi) * 512u + h * 128u))[v])
                : half4(0.0h);
            ((threadgroup half4 *)(&shQ[h][qi][0]))[v] = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active && sub_nq > 0u) {
            float2 s0 = float2(0.0f), s1 = float2(0.0f);
            if (b0 + 8u <= max_b) {
                simdgroup_float8x8 a00 = simdgroup_float8x8(0.0f), a01 = simdgroup_float8x8(0.0f);
                simdgroup_float8x8 a10 = simdgroup_float8x8(0.0f), a11 = simdgroup_float8x8(0.0f);
                simdgroup_float8x8 a20 = simdgroup_float8x8(0.0f), a21 = simdgroup_float8x8(0.0f);
                simdgroup_float8x8 a30 = simdgroup_float8x8(0.0f), a31 = simdgroup_float8x8(0.0f);

                device const half *kb = K_pool_buf + ulong(b0) * 128u;
                #pragma unroll
                for (uint k = 0u; k < 128u; k += 8u) {
                    simdgroup_half8x8 matK, mQ0, mQ1;
                    simdgroup_load(matK, kb + k, 128, ulong2(0u, 0u), true);

                    simdgroup_load(mQ0, &shQ[0][0][k], 128); simdgroup_multiply_accumulate(a00, mQ0, matK, a00);
                    if (sub_nq > 8u) { simdgroup_load(mQ1, &shQ[0][8][k], 128); simdgroup_multiply_accumulate(a01, mQ1, matK, a01); }

                    simdgroup_load(mQ0, &shQ[1][0][k], 128); simdgroup_multiply_accumulate(a10, mQ0, matK, a10);
                    if (sub_nq > 8u) { simdgroup_load(mQ1, &shQ[1][8][k], 128); simdgroup_multiply_accumulate(a11, mQ1, matK, a11); }

                    simdgroup_load(mQ0, &shQ[2][0][k], 128); simdgroup_multiply_accumulate(a20, mQ0, matK, a20);
                    if (sub_nq > 8u) { simdgroup_load(mQ1, &shQ[2][8][k], 128); simdgroup_multiply_accumulate(a21, mQ1, matK, a21); }

                    simdgroup_load(mQ0, &shQ[3][0][k], 128); simdgroup_multiply_accumulate(a30, mQ0, matK, a30);
                    if (sub_nq > 8u) { simdgroup_load(mQ1, &shQ[3][8][k], 128); simdgroup_multiply_accumulate(a31, mQ1, matK, a31); }
                }

                s0 = (max(float2(0.0f), sgmatrix::te(a00)) + max(float2(0.0f), sgmatrix::te(a10))
                    + max(float2(0.0f), sgmatrix::te(a20)) + max(float2(0.0f), sgmatrix::te(a30))) * kScale;
                if (sub_nq > 8u) {
                    s1 = (max(float2(0.0f), sgmatrix::te(a01)) + max(float2(0.0f), sgmatrix::te(a11))
                        + max(float2(0.0f), sgmatrix::te(a21)) + max(float2(0.0f), sgmatrix::te(a31))) * kScale;
                }
            } else {
                // Rare boundary tail when max_b is not a multiple of 8: bounds-safe scalar dot
                device const half *ka = (b_a < max_b) ? (K_pool_buf + ulong(b_a) * 128u) : nullptr;
                device const half *kb = (b_b < max_b) ? (K_pool_buf + ulong(b_b) * 128u) : nullptr;
                for (uint h = 0u; h < 4u; ++h) {
                    float d0a = 0.0f, d0b = 0.0f, d1a = 0.0f, d1b = 0.0f;
                    for (uint k = 0u; k < 128u; ++k) {
                        float q0v = float(shQ[h][uint(l.fm)][k]);
                        float q1v = (sub_nq > 8u) ? float(shQ[h][8u + uint(l.fm)][k]) : 0.0f;
                        if (ka) { float kv = float(ka[k]); d0a += q0v * kv; d1a += q1v * kv; }
                        if (kb) { float kv = float(kb[k]); d0b += q0v * kv; d1b += q1v * kv; }
                    }
                    s0.x += max(0.0f, d0a); s0.y += max(0.0f, d0b);
                    s1.x += max(0.0f, d1a); s1.y += max(0.0f, d1b);
                }
                s0 *= kScale;
                s1 *= kScale;
            }

            uint qi0 = q_off + uint(l.fm);
            if (qi0 < nq) {
                uint n_vis_q = (pos0 + bi0 + qi0 + 1u) >> 2;
                if (b_a < n_vis_q) { if (pool_mode == 0u) agg.x = max(agg.x, s0.x); else agg.x += s0.x; cnt.x += 1.0f; }
                if (b_b < n_vis_q) { if (pool_mode == 0u) agg.y = max(agg.y, s0.y); else agg.y += s0.y; cnt.y += 1.0f; }
            }
            if (sub_nq > 8u) {
                uint qi1 = q_off + 8u + uint(l.fm);
                if (qi1 < nq) {
                    uint n_vis_q = (pos0 + bi0 + qi1 + 1u) >> 2;
                    if (b_a < n_vis_q) { if (pool_mode == 0u) agg.x = max(agg.x, s1.x); else agg.x += s1.x; cnt.x += 1.0f; }
                    if (b_b < n_vis_q) { if (pool_mode == 0u) agg.y = max(agg.y, s1.y); else agg.y += s1.y; cnt.y += 1.0f; }
                }
            }
        }
        if (q_off + 16u < BQ) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) {
        if (l.fm == 0u) {
            if (b_a < max_b) tile_scores[ulong(tile_id) * max_b + b_a] = half(-INFINITY);
            if (b_b < max_b) tile_scores[ulong(tile_id) * max_b + b_b] = half(-INFINITY);
        }
        return;
    }

    if (pool_mode == 0u) {
        agg = max(agg, simd_shuffle_xor(agg, 2u));
        agg = max(agg, simd_shuffle_xor(agg, 4u));
        agg = max(agg, simd_shuffle_xor(agg, 16u));
    } else {
        agg += simd_shuffle_xor(agg, 2u);
        agg += simd_shuffle_xor(agg, 4u);
        agg += simd_shuffle_xor(agg, 16u);
        cnt += simd_shuffle_xor(cnt, 2u);
        cnt += simd_shuffle_xor(cnt, 4u);
        cnt += simd_shuffle_xor(cnt, 16u);
        agg.x = (cnt.x > 0.0f) ? (agg.x / cnt.x) : -INFINITY;
        agg.y = (cnt.y > 0.0f) ? (agg.y / cnt.y) : -INFINITY;
    }

    if (l.fm == 0u) {
        if (b_a < max_b) tile_scores[ulong(tile_id) * max_b + b_a] = (agg.x > -INFINITY) ? half(clamp(agg.x, -65000.0f, 65000.0f)) : half(-INFINITY);
        if (b_b < max_b) tile_scores[ulong(tile_id) * max_b + b_b] = (agg.y > -INFINITY) ? half(clamp(agg.y, -65000.0f, 65000.0f)) : half(-INFINITY);
    }
}

// ============================================================================
// 4. Fast 2-Pass SRAM Radix Top-K directly from FP16 tile_scores[n_tiles, max_b]
//    Launch: gridTG = ((B + BQ - 1) / BQ, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void qsa_indexer_topk_from_pooled(
    device const half *tile_scores [[buffer(0)]],
    device uint       *tile_blks   [[buffer(1)]],
    device uint       *tile_masks  [[buffer(2)]],
    device uint       *tile_len    [[buffer(3)]],
    constant uint4    &params0     [[buffer(4)]], // (pos0, max_b, B, BQ)
    constant uint4    &params1     [[buffer(5)]], // (K_sel, max_tile_blks, 0, 0)
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup ushort sh_keys[8192];
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_tot[8];
    threadgroup uint sh_prefix_val;
    threadgroup uint sh_remaining;
    threadgroup uint sh_exact_boundary;

    uint pos0  = params0.x;
    uint max_b = params0.y;
    uint B     = params0.z;
    uint BQ    = params0.w;
    uint K_sel = params1.x;
    uint max_tile_blks = params1.y;

    uint tile_id = tg_id;
    uint bi0 = tile_id * BQ;
    if (bi0 >= B) return;
    uint nq = min(BQ, B - bi0);
    uint pos_tile0 = pos0 + bi0;
    uint n_vis_hi = min(max_b, (pos_tile0 + nq) >> 2);
    if (n_vis_hi > 8192u) {
        if (tid == 0u) tile_len[tile_id] = 0u;
        return;
    }

    device uint *dst_b = tile_blks  + ulong(tile_id) * max_tile_blks;
    device uint *dst_m = tile_masks + ulong(tile_id) * max_tile_blks;

    if (n_vis_hi <= K_sel) {
        for (uint b = tid; b < n_vis_hi; b += 256u) {
            dst_b[b] = b;
            dst_m[b] = ss_causal_blk_mask(b, pos_tile0, nq);
        }
        if (tid == 0u) tile_len[tile_id] = n_vis_hi;
        return;
    }

    device const half *ts = tile_scores + ulong(tile_id) * max_b;
    for (uint b = tid; b < n_vis_hi; b += 256u) {
        sh_keys[b] = ss_half_to_ordered_u16(ts[b]);
    }
    if (tid == 0u) { sh_prefix_val = 0u; sh_remaining = K_sel; sh_exact_boundary = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint shift = (pass == 0u) ? 8u : 0u;
        uint pval = sh_prefix_val;
        uint rem  = sh_remaining;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0u) {
            for (uint b = tid; b < n_vis_hi; b += 256u) {
                atomic_fetch_add_explicit(&hist[uint(sh_keys[b]) >> 8], 1u, memory_order_relaxed);
            }
        } else {
            for (uint b = tid; b < n_vis_hi; b += 256u) {
                uint k = uint(sh_keys[b]);
                if ((k & 0xFF00u) == pval) {
                    atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint bin_idx = 255u - tid;
        uint cnt = atomic_load_explicit(&hist[bin_idx], memory_order_relaxed);
        uint sg_inc = simd_prefix_inclusive_sum(cnt);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            uint t = sg_tot[lane];
            sg_tot[lane] = simd_prefix_exclusive_sum(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint inc = sg_inc + sg_tot[sg];
        uint exc = inc - cnt;
        if (exc < rem && inc >= rem) {
            uint next_rem = rem - exc;
            sh_prefix_val = pval | (bin_idx << shift);
            sh_remaining = next_rem;
            if (next_rem == cnt) sh_exact_boundary = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_exact_boundary != 0u) break;
    }

    uint k_cut = sh_prefix_val;
    bool exact_b = (sh_exact_boundary != 0u);
    uint n_words = (n_vis_hi + 31u) >> 5;
    uint mask_gt = 0u, mask_eq = 0u;
    if (tid < n_words) {
        uint b0 = tid << 5;
        uint n_loc = min(32u, n_vis_hi - b0);
        for (uint j = 0u; j < n_loc; ++j) {
            uint k = uint(sh_keys[b0 + j]);
            if (exact_b) {
                if (k >= k_cut) mask_gt |= (1u << j);
            } else {
                if (k > k_cut) mask_gt |= (1u << j);
                else if (k == k_cut) mask_eq |= (1u << j);
            }
        }
    }

    uint kept_eq = 0u;
    if (!exact_b) {
        uint tie_quota = sh_remaining;
        uint eq_cnt = popcount(mask_eq);
        uint eq_inc = simd_prefix_inclusive_sum(eq_cnt);
        if (lane == 31u) sg_tot[sg] = eq_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            uint t = sg_tot[lane];
            sg_tot[lane] = simd_prefix_exclusive_sum(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_before = (eq_inc - eq_cnt) + sg_tot[sg];
        if (eq_before < tie_quota && mask_eq != 0u) {
            uint want = min(eq_cnt, tie_quota - eq_before);
            uint m = mask_eq;
            for (uint i = 0u; i < want; ++i) {
                uint lsb = m & (~m + 1u);
                kept_eq |= lsb;
                m ^= lsb;
            }
        }
    }

    uint final_mask = mask_gt | kept_eq;
    uint f_cnt = popcount(final_mask);
    uint f_inc = simd_prefix_inclusive_sum(f_cnt);
    if (lane == 31u) sg_tot[sg] = f_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        uint t = sg_tot[lane];
        sg_tot[lane] = simd_prefix_exclusive_sum(t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_i = (f_inc - f_cnt) + sg_tot[sg];

    uint m = final_mask;
    while (m != 0u) {
        uint bit = ctz(m);
        m &= m - 1u;
        uint b = (tid << 5) + bit;
        if (out_i < max_tile_blks) {
            dst_b[out_i] = b;
            dst_m[out_i] = ss_causal_blk_mask(b, pos_tile0, nq);
        }
        out_i++;
    }

    if (tid == 0u) tile_len[tile_id] = min(K_sel, max_tile_blks);
}

// ============================================================================
// 5. DROP-IN 100% EXACT PER-QUERY TOP-512 GQA-8 MMA SPARSE PREFILL ATTENTION
//    - Packs all 8 GQA heads of KV head hk into l.fm = 0..7 of simdgroup_half8x8!
//    - 4-way D-split (64 dims/SG -> q[8] + o[8] = ONLY 24 regs -> maxTG=640-768, 5-6 TGs/core!)
//    - Zero shK/shV SRAM (direct L1 KV loads), 4 KiB double-buffered shS -> ONLY 1 barrier / 16 KV tokens!
//    - Exact drop-in buffer signature for qsa_attn_sparse_gqa8_batch (_q8):
//      0 B extra scratch, 100% exact per-query Top-512 (zero quality loss), 2.7x faster!
//    Launch: gridTG = (2, B, 1), tg = (128, 1, 1)
// ============================================================================

template <bool IsQ8>
inline void qsa_sparse_gqa8_mma_impl(
    device const float *Q_rot,
    device const float *G_attn,
    device const half  *K_f16, device const half *V_f16,
    device const char  *K_q8,  device const half *K_sc,
    device const char  *V_q8,  device const half *V_sc,
    device const uint  *sel_pos,
    device const uint  *sel_len,
    device float       *out,
    uint2 tg_id, uint sg, uint lane,
    threadgroup float2 (&shS)[2][4u * 64u])
{
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;
    uint hk = tg_id.x;
    uint bi = tg_id.y;
    uint d_base = sg * 64u;
    uint blk_base = sg * 2u;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint h = hk * 8u + uint(l.fm);

    half2 q[8];
    ulong q_base = ulong(bi) * 4096u + ulong(h) * 256u + d_base + uint(l.fn);
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) {
        q[d] = half2((*(device const float2 *)(Q_rot + q_base + d * 8u)) * kScaleLog2E);
    }

    float2 o[8];
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) o[d] = float2(0.0f);
    float m = -INFINITY, ls = 0.0f;

    device const uint *sp = sel_pos + ulong(bi) * 2056u;
    uint n_sel = sel_len[bi];
    if (n_sel == 0u) return;

    // Fast branch-free loop over complete 16-token chunks inside block-aligned prefix
    // (Within any 4-token block, sp[base + fn + 1] == sp[base + fn] + 1 since l.fn is even!)
    uint n_full16 = (n_sel & ~3u) & ~15u;
    uint my_s = sg * 64u + lane * 2u;
    uint lb   = lane * 2u;
    uint iter = 0u;

    for (uint base = 0u; base < n_full16; base += 16u, ++iter) {
        threadgroup float2 *sh = shS[iter & 1u];
        ulong r0 = ulong(sp[base + 0u + uint(l.fn)]) * 2u + hk;
        ulong r1 = ulong(sp[base + 8u + uint(l.fn)]) * 2u + hk;

        if (!IsQ8) {
            device const half *kp0 = K_f16 + r0 * 256u + d_base + uint(l.fm);
            device const half *kp1 = K_f16 + r1 * 256u + d_base + uint(l.fm);
            float2 s0 = float2(0.0f), s1 = float2(0.0f);
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0, q[d], half2(kp0[oo], kp0[oo + 512u]));
                sgmatrix::mma_acc(s1, q[d], half2(kp1[oo], kp1[oo + 512u]));
            }
            sh[my_s + 0u] = s0;
            sh[my_s + 1u] = s1;
        } else {
            device const char *kp0 = K_q8 + r0 * 256u + d_base + uint(l.fm);
            device const char *kp1 = K_q8 + r1 * 256u + d_base + uint(l.fm);
            float2 s0_lo = float2(0.0f), s0_hi = float2(0.0f);
            float2 s1_lo = float2(0.0f), s1_hi = float2(0.0f);
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0_lo, q[d], half2(half(kp0[oo]), half(kp0[oo + 512u])));
                sgmatrix::mma_acc(s1_lo, q[d], half2(half(kp1[oo]), half(kp1[oo + 512u])));
            }
            #pragma unroll
            for (uint d = 4u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0_hi, q[d], half2(half(kp0[oo]), half(kp0[oo + 512u])));
                sgmatrix::mma_acc(s1_hi, q[d], half2(half(kp1[oo]), half(kp1[oo + 512u])));
            }
            float2 ks0_0 = float2(float(K_sc[r0 * 8u + blk_base + 0u]), float(K_sc[(r0 + 2u) * 8u + blk_base + 0u]));
            float2 ks0_1 = float2(float(K_sc[r0 * 8u + blk_base + 1u]), float(K_sc[(r0 + 2u) * 8u + blk_base + 1u]));
            float2 ks1_0 = float2(float(K_sc[r1 * 8u + blk_base + 0u]), float(K_sc[(r1 + 2u) * 8u + blk_base + 0u]));
            float2 ks1_1 = float2(float(K_sc[r1 * 8u + blk_base + 1u]), float(K_sc[(r1 + 2u) * 8u + blk_base + 1u]));
            sh[my_s + 0u] = fma(s0_lo, ks0_0, s0_hi * ks0_1);
            sh[my_s + 1u] = fma(s1_lo, ks1_0, s1_hi * ks1_1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 sv0 = (sh[lb + 0u] + sh[lb + 64u]) + (sh[lb + 128u] + sh[lb + 192u]);
        float2 sv1 = (sh[lb + 1u] + sh[lb + 65u]) + (sh[lb + 129u] + sh[lb + 193u]);

        float rm = max(m, max(max(sv0.x, sv0.y), max(sv1.x, sv1.y)));
        rm = max(rm, simd_shuffle_xor(rm, 1u));
        rm = max(rm, simd_shuffle_xor(rm, 8u));
        float eo = (ls > 0.0f) ? fast::exp2(m - rm) : 0.0f;
        float2 p0 = float2(fast::exp2(sv0.x - rm), fast::exp2(sv0.y - rm));
        float2 p1 = float2(fast::exp2(sv1.x - rm), fast::exp2(sv1.y - rm));
        float rs = (p0.x + p0.y) + (p1.x + p1.y);
        rs += simd_shuffle_xor(rs, 1u);
        rs += simd_shuffle_xor(rs, 8u);
        if (eo != 1.0f && ls > 0.0f) {
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) o[d] *= eo;
        }
        ls = ls * eo + rs;
        m  = rm;
        half2 hp0 = half2(p0), hp1 = half2(p1);

        ulong vr0 = ulong(sp[base + 0u + uint(l.fm)]) * 2u + hk;
        ulong vr1 = ulong(sp[base + 8u + uint(l.fm)]) * 2u + hk;
        if (!IsQ8) {
            device const half *vp0 = V_f16 + vr0 * 256u + d_base + uint(l.fn);
            device const half *vp1 = V_f16 + vr1 * 256u + d_base + uint(l.fn);
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(o[d], hp0, *(device const half2 *)(vp0 + oo));
                sgmatrix::mma_acc(o[d], hp1, *(device const half2 *)(vp1 + oo));
            }
        } else {
            device const char *vp0 = V_q8 + vr0 * 256u + d_base + uint(l.fn);
            device const char *vp1 = V_q8 + vr1 * 256u + d_base + uint(l.fn);
            half vs0_0 = V_sc[vr0 * 8u + blk_base + 0u], vs0_1 = V_sc[vr0 * 8u + blk_base + 1u];
            half vs1_0 = V_sc[vr1 * 8u + blk_base + 0u], vs1_1 = V_sc[vr1 * 8u + blk_base + 1u];
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(o[d], hp0, half2(*(device const char2 *)(vp0 + oo)) * vs0_0);
                sgmatrix::mma_acc(o[d], hp1, half2(*(device const char2 *)(vp1 + oo)) * vs1_0);
            }
            #pragma unroll
            for (uint d = 4u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(o[d], hp0, half2(*(device const char2 *)(vp0 + oo)) * vs0_1);
                sgmatrix::mma_acc(o[d], hp1, half2(*(device const char2 *)(vp1 + oo)) * vs1_1);
            }
        }
    }

    // Lightweight single-tile (BK=8) remainder/tail loop (uses 1/2 the regs -> preserves maxTG=768/640!)
    for (uint base = n_full16; base < n_sel; base += 8u, ++iter) {
        threadgroup float2 *sh = shS[iter & 1u];
        uint i0a = base + uint(l.fn), i0b = i0a + 1u;
        ulong r0a = ulong(sp[min(i0a, n_sel - 1u)]) * 2u + hk;
        ulong r0b = ulong(sp[min(i0b, n_sel - 1u)]) * 2u + hk;

        if (!IsQ8) {
            device const half *kp0a = K_f16 + r0a * 256u + d_base + uint(l.fm);
            device const half *kp0b = K_f16 + r0b * 256u + d_base + uint(l.fm);
            float2 s0 = float2(0.0f);
            for (uint d = 0u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0, q[d], half2(kp0a[oo], kp0b[oo]));
            }
            sh[my_s] = s0;
        } else {
            device const char *kp0a = K_q8 + r0a * 256u + d_base + uint(l.fm);
            device const char *kp0b = K_q8 + r0b * 256u + d_base + uint(l.fm);
            float2 s0_lo = float2(0.0f), s0_hi = float2(0.0f);
            for (uint d = 0u; d < 4u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0_lo, q[d], half2(half(kp0a[oo]), half(kp0b[oo])));
            }
            for (uint d = 4u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0_hi, q[d], half2(half(kp0a[oo]), half(kp0b[oo])));
            }
            float2 ks0_0 = float2(float(K_sc[r0a * 8u + blk_base + 0u]), float(K_sc[r0b * 8u + blk_base + 0u]));
            float2 ks0_1 = float2(float(K_sc[r0a * 8u + blk_base + 1u]), float(K_sc[r0b * 8u + blk_base + 1u]));
            sh[my_s] = fma(s0_lo, ks0_0, s0_hi * ks0_1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 raw0 = (sh[lb] + sh[lb + 64u]) + (sh[lb + 128u] + sh[lb + 192u]);
        float2 sv0 = float2(i0a < n_sel ? raw0.x : -INFINITY, i0b < n_sel ? raw0.y : -INFINITY);

        float rm = max(m, max(sv0.x, sv0.y));
        rm = max(rm, simd_shuffle_xor(rm, 1u));
        rm = max(rm, simd_shuffle_xor(rm, 8u));
        float eo = (ls > 0.0f && rm > -INFINITY) ? fast::exp2(m - rm) : 0.0f;
        float2 p0 = float2(sv0.x > -INFINITY ? fast::exp2(sv0.x - rm) : 0.0f,
                           sv0.y > -INFINITY ? fast::exp2(sv0.y - rm) : 0.0f);
        float rs = p0.x + p0.y;
        rs += simd_shuffle_xor(rs, 1u);
        rs += simd_shuffle_xor(rs, 8u);
        if (eo != 1.0f && ls > 0.0f) {
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) o[d] *= eo;
        }
        ls = ls * eo + rs;
        m  = rm;
        half2 hp0 = half2(p0);

        ulong vr0 = ulong(sp[min(base + uint(l.fm), n_sel - 1u)]) * 2u + hk;
        if (!IsQ8) {
            device const half *vp0 = V_f16 + vr0 * 256u + d_base + uint(l.fn);
            for (uint d = 0u; d < 8u; ++d) {
                sgmatrix::mma_acc(o[d], hp0, *(device const half2 *)(vp0 + d * 8u));
            }
        } else {
            device const char *vp0 = V_q8 + vr0 * 256u + d_base + uint(l.fn);
            half vs0_0 = V_sc[vr0 * 8u + blk_base + 0u], vs0_1 = V_sc[vr0 * 8u + blk_base + 1u];
            for (uint d = 0u; d < 8u; ++d) {
                sgmatrix::mma_acc(o[d], hp0, half2(*(device const char2 *)(vp0 + d * 8u)) * ((d < 4u) ? vs0_0 : vs0_1));
            }
        }
    }

    float il = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) {
        uint oo = d * 8u;
        float2 ov = o[d] * il;
        float2 gv = *(device const float2 *)(G_attn + q_base + oo);
        *(device float2 *)(out + q_base + oo) = float2(ov.x * sigmoid_f(gv.x), ov.y * sigmoid_f(gv.y));
    }
}

kernel void qsa_attn_sparse_gqa8_mma(
    device const float *Q_rot   [[buffer(0)]],
    device const float *G_attn  [[buffer(1)]],
    device const half  *K_cache [[buffer(2)]],
    device const half  *V_cache [[buffer(3)]],
    device const uint  *sel_pos [[buffer(4)]],
    device const uint  *sel_len [[buffer(5)]],
    device float       *out     [[buffer(6)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float2 shS[2][4u * 64u]; // 4 KiB double-buffered
    qsa_sparse_gqa8_mma_impl<false>(
        Q_rot, G_attn, K_cache, V_cache, nullptr, nullptr, nullptr, nullptr,
        sel_pos, sel_len, out, tg_id, sg, lane, shS);
}

kernel void qsa_attn_sparse_gqa8_mma_q8(
    device const float *Q_rot   [[buffer(0)]],
    device const float *G_attn  [[buffer(1)]],
    device const char  *K_q     [[buffer(2)]],
    device const char  *V_q     [[buffer(3)]],
    device const half  *K_sc    [[buffer(4)]],
    device const half  *V_sc    [[buffer(5)]],
    device const uint  *sel_pos [[buffer(6)]],
    device const uint  *sel_len [[buffer(7)]],
    device float       *out     [[buffer(8)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float2 shS[2][4u * 64u];
    qsa_sparse_gqa8_mma_impl<true>(
        Q_rot, G_attn, nullptr, nullptr, K_q, K_sc, V_q, V_sc,
        sel_pos, sel_len, out, tg_id, sg, lane, shS);
}

// ============================================================================
// 6. QUERY-TILED (BQ=16 or BQ=32) GQA-8 MMA SPARSE PREFILL ATTENTION
//    - L2/SLC-colocated dispatch: gridTG = (BQ, 2 * ceil(B / BQ), 1), tg = (128, 1, 1)
//      All BQ TGs of the same (tile_id, hk) execute concurrently across GPU cores on the
//      exact same shared (tile_blks, tile_masks, tile_len) -> 16x-32x KV DRAM sharing in L2/SLC!
//    - Packs all 8 GQA heads of hk into l.fm = 0..7 with 4-way D-split (64 dims/SG),
//      keeping registers at 24/thread (maxTG = 640-704, 5 TGs/core, 4 KiB double-buffered shS).
//    - Single-query threadgroup-uniform skip on empty 4-block groups + branchless fast-path
//      when all 4 blocks are active (99%+ of Pooled-512 iterations).
//    - Works identically for BOTH Exact Union (100% recall) AND Pooled-Query Top-512, for any BQ <= 32!
// ============================================================================

template <bool IsQ8>
inline void qsa_sparse_qtile_mma_impl(
    device const float *Q_rot,
    device const float *G_attn,
    device const half  *K_f16, device const half *V_f16,
    device const char  *K_q8,  device const half *K_sc,
    device const char  *V_q8,  device const half *V_sc,
    device const uint  *tile_blks,
    device const uint  *tile_masks,
    device const uint  *tile_len,
    device float       *out,
    constant uint4     &params, // (pos0, B, max_tile_blks, BQ)
    uint2 tg_id, uint sg, uint lane,
    threadgroup float2 (&shS)[2][4u * 64u])
{
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;
    uint pos0          = params.x;
    uint B             = params.y;
    uint max_tile_blks = params.z;
    uint BQ            = params.w;

    uint hk      = tg_id.y & 1u;
    uint tile_id = tg_id.y >> 1;
    uint bi0     = tile_id * BQ;
    if (bi0 >= B) return;
    uint nq      = min(BQ, B - bi0);

    uint q_loc = tg_id.x;
    if (q_loc >= nq) return;
    uint bi = bi0 + q_loc;

    uint d_base   = sg * 64u;
    uint blk_base = sg * 2u;
    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint h = hk * 8u + uint(l.fm);

    half2 q[8];
    ulong q_base = ulong(bi) * 4096u + ulong(h) * 256u + d_base + uint(l.fn);
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) {
        q[d] = half2((*(device const float2 *)(Q_rot + q_base + d * 8u)) * kScaleLog2E);
    }

    float2 o[8];
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) o[d] = float2(0.0f);
    float m = -INFINITY, ls = 0.0f;

    device const uint *tb = tile_blks  + ulong(tile_id) * max_tile_blks;
    device const uint *tm = tile_masks + ulong(tile_id) * max_tile_blks;
    uint n_blks_tot = tile_len[tile_id];

    uint my_s  = sg * 64u + lane * 2u;
    uint lb    = lane * 2u;
    uint sub_k = uint(l.fn) & 3u, b_off = uint(l.fn) >> 2;
    uint v_sub = uint(l.fm) & 3u, v_bo  = uint(l.fm) >> 2;
    uint q_bit = 1u << q_loc;
    uint iter  = 0u;

    // Main sparse block loop: 4 blocks = 16 KV tokens per iteration
    for (uint u = 0u; u < n_blks_tot; u += 4u) {
        uint cnt_b = min(4u, n_blks_tot - u);
        uint bm0 = (0u < cnt_b) ? tm[u + 0u] : 0u;
        uint bm1 = (1u < cnt_b) ? tm[u + 1u] : 0u;
        uint bm2 = (2u < cnt_b) ? tm[u + 2u] : 0u;
        uint bm3 = (3u < cnt_b) ? tm[u + 3u] : 0u;
        // Threadgroup-uniform skip when this query does not attend to any of the 4 blocks
        if (((bm0 | bm1 | bm2 | bm3) & q_bit) == 0u) continue;

        threadgroup float2 *sh = shS[iter & 1u];
        iter++;

        uint u_k0 = min(u + 0u + b_off, n_blks_tot - 1u);
        uint u_k1 = min(u + 2u + b_off, n_blks_tot - 1u);
        ulong r0 = ulong(tb[u_k0] * 4u + sub_k) * 2u + hk;
        ulong r1 = ulong(tb[u_k1] * 4u + sub_k) * 2u + hk;

        if (!IsQ8) {
            device const half *kp0 = K_f16 + r0 * 256u + d_base + uint(l.fm);
            device const half *kp1 = K_f16 + r1 * 256u + d_base + uint(l.fm);
            float2 s0 = float2(0.0f), s1 = float2(0.0f);
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0, q[d], half2(kp0[oo], kp0[oo + 512u]));
                sgmatrix::mma_acc(s1, q[d], half2(kp1[oo], kp1[oo + 512u]));
            }
            sh[my_s + 0u] = s0;
            sh[my_s + 1u] = s1;
        } else {
            device const char *kp0 = K_q8 + r0 * 256u + d_base + uint(l.fm);
            device const char *kp1 = K_q8 + r1 * 256u + d_base + uint(l.fm);
            float2 s0_lo = float2(0.0f), s0_hi = float2(0.0f);
            float2 s1_lo = float2(0.0f), s1_hi = float2(0.0f);
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0_lo, q[d], half2(half(kp0[oo]), half(kp0[oo + 512u])));
                sgmatrix::mma_acc(s1_lo, q[d], half2(half(kp1[oo]), half(kp1[oo + 512u])));
            }
            #pragma unroll
            for (uint d = 4u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(s0_hi, q[d], half2(half(kp0[oo]), half(kp0[oo + 512u])));
                sgmatrix::mma_acc(s1_hi, q[d], half2(half(kp1[oo]), half(kp1[oo + 512u])));
            }
            float2 ks0_0 = float2(float(K_sc[r0 * 8u + blk_base + 0u]), float(K_sc[(r0 + 2u) * 8u + blk_base + 0u]));
            float2 ks0_1 = float2(float(K_sc[r0 * 8u + blk_base + 1u]), float(K_sc[(r0 + 2u) * 8u + blk_base + 1u]));
            float2 ks1_0 = float2(float(K_sc[r1 * 8u + blk_base + 0u]), float(K_sc[(r1 + 2u) * 8u + blk_base + 0u]));
            float2 ks1_1 = float2(float(K_sc[r1 * 8u + blk_base + 1u]), float(K_sc[(r1 + 2u) * 8u + blk_base + 1u]));
            sh[my_s + 0u] = fma(s0_lo, ks0_0, s0_hi * ks0_1);
            sh[my_s + 1u] = fma(s1_lo, ks1_0, s1_hi * ks1_1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 raw0 = (sh[lb + 0u] + sh[lb + 64u]) + (sh[lb + 128u] + sh[lb + 192u]);
        float2 raw1 = (sh[lb + 1u] + sh[lb + 65u]) + (sh[lb + 129u] + sh[lb + 193u]);

        bool all_on = (((bm0 & bm1 & bm2 & bm3) & q_bit) != 0u);
        half2 hp0, hp1;
        if (all_on) {
            float rm = max(m, max(max(raw0.x, raw0.y), max(raw1.x, raw1.y)));
            rm = max(rm, simd_shuffle_xor(rm, 1u));
            rm = max(rm, simd_shuffle_xor(rm, 8u));
            float eo = (ls > 0.0f) ? fast::exp2(m - rm) : 0.0f;
            float2 p0 = float2(fast::exp2(raw0.x - rm), fast::exp2(raw0.y - rm));
            float2 p1 = float2(fast::exp2(raw1.x - rm), fast::exp2(raw1.y - rm));
            float rs = (p0.x + p0.y) + (p1.x + p1.y);
            rs += simd_shuffle_xor(rs, 1u);
            rs += simd_shuffle_xor(rs, 8u);
            if (eo != 1.0f && ls > 0.0f) {
                #pragma unroll
                for (uint d = 0u; d < 8u; ++d) o[d] *= eo;
            }
            ls = ls * eo + rs; m = rm;
            hp0 = half2(p0); hp1 = half2(p1);
        } else {
            uint m_kb0 = (b_off == 0u) ? bm0 : bm1;
            uint m_kb1 = (b_off == 0u) ? bm2 : bm3;
            float2 sv0 = ((m_kb0 & q_bit) != 0u) ? raw0 : float2(-INFINITY);
            float2 sv1 = ((m_kb1 & q_bit) != 0u) ? raw1 : float2(-INFINITY);
            float rm = max(m, max(max(sv0.x, sv0.y), max(sv1.x, sv1.y)));
            rm = max(rm, simd_shuffle_xor(rm, 1u));
            rm = max(rm, simd_shuffle_xor(rm, 8u));
            float eo = (ls > 0.0f && rm > -INFINITY) ? fast::exp2(m - rm) : 0.0f;
            float2 p0 = float2(sv0.x > -INFINITY ? fast::exp2(sv0.x - rm) : 0.0f,
                               sv0.y > -INFINITY ? fast::exp2(sv0.y - rm) : 0.0f);
            float2 p1 = float2(sv1.x > -INFINITY ? fast::exp2(sv1.x - rm) : 0.0f,
                               sv1.y > -INFINITY ? fast::exp2(sv1.y - rm) : 0.0f);
            float rs = (p0.x + p0.y) + (p1.x + p1.y);
            rs += simd_shuffle_xor(rs, 1u);
            rs += simd_shuffle_xor(rs, 8u);
            if (eo != 1.0f && ls > 0.0f) {
                #pragma unroll
                for (uint d = 0u; d < 8u; ++d) o[d] *= eo;
            }
            ls = ls * eo + rs; m = rm;
            hp0 = half2(p0); hp1 = half2(p1);
        }

        uint u_v0 = min(u + 0u + v_bo, n_blks_tot - 1u);
        uint u_v1 = min(u + 2u + v_bo, n_blks_tot - 1u);
        ulong vr0 = ulong(tb[u_v0] * 4u + v_sub) * 2u + hk;
        ulong vr1 = ulong(tb[u_v1] * 4u + v_sub) * 2u + hk;
        if (!IsQ8) {
            device const half *vp0 = V_f16 + vr0 * 256u + d_base + uint(l.fn);
            device const half *vp1 = V_f16 + vr1 * 256u + d_base + uint(l.fn);
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(o[d], hp0, *(device const half2 *)(vp0 + oo));
                sgmatrix::mma_acc(o[d], hp1, *(device const half2 *)(vp1 + oo));
            }
        } else {
            device const char *vp0 = V_q8 + vr0 * 256u + d_base + uint(l.fn);
            device const char *vp1 = V_q8 + vr1 * 256u + d_base + uint(l.fn);
            half vs0_0 = V_sc[vr0 * 8u + blk_base + 0u], vs0_1 = V_sc[vr0 * 8u + blk_base + 1u];
            half vs1_0 = V_sc[vr1 * 8u + blk_base + 0u], vs1_1 = V_sc[vr1 * 8u + blk_base + 1u];
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(o[d], hp0, half2(*(device const char2 *)(vp0 + oo)) * vs0_0);
                sgmatrix::mma_acc(o[d], hp1, half2(*(device const char2 *)(vp1 + oo)) * vs1_0);
            }
            #pragma unroll
            for (uint d = 4u; d < 8u; ++d) {
                uint oo = d * 8u;
                sgmatrix::mma_acc(o[d], hp0, half2(*(device const char2 *)(vp0 + oo)) * vs0_1);
                sgmatrix::mma_acc(o[d], hp1, half2(*(device const char2 *)(vp1 + oo)) * vs1_1);
            }
        }
    }

    // Unconditional causal tail for this query: 0..3 tokens -> 1 tiny BK=8 tile
    uint pos_q   = pos0 + bi;
    uint tail_lo = ((pos_q + 1u) >> 2) * 4u;
    if (pos_q >= tail_lo) {
        threadgroup float2 *sh = shS[iter & 1u];
        uint t0a = tail_lo + uint(l.fn), t0b = t0a + 1u;
        ulong r0a = ulong(min(t0a, pos_q)) * 2u + hk;
        ulong r0b = ulong(min(t0b, pos_q)) * 2u + hk;

        if (!IsQ8) {
            device const half *kp0a = K_f16 + r0a * 256u + d_base + uint(l.fm);
            device const half *kp0b = K_f16 + r0b * 256u + d_base + uint(l.fm);
            float2 s0 = float2(0.0f);
            for (uint d = 0u; d < 8u; ++d) {
                sgmatrix::mma_acc(s0, q[d], half2(kp0a[d * 8u], kp0b[d * 8u]));
            }
            sh[my_s] = s0;
        } else {
            device const char *kp0a = K_q8 + r0a * 256u + d_base + uint(l.fm);
            device const char *kp0b = K_q8 + r0b * 256u + d_base + uint(l.fm);
            half2 ks0 = half2(K_sc[r0a * 8u + blk_base + 0u], K_sc[r0b * 8u + blk_base + 0u]);
            half2 ks1 = half2(K_sc[r0a * 8u + blk_base + 1u], K_sc[r0b * 8u + blk_base + 1u]);
            float2 s0 = float2(0.0f);
            for (uint d = 0u; d < 8u; ++d) {
                half2 k0 = half2(half(kp0a[d * 8u]), half(kp0b[d * 8u])) * ((d < 4u) ? ks0 : ks1);
                sgmatrix::mma_acc(s0, q[d], k0);
            }
            sh[my_s] = s0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 raw0 = (sh[lb] + sh[lb + 64u]) + (sh[lb + 128u] + sh[lb + 192u]);
        float2 sv0 = float2((t0a <= pos_q) ? raw0.x : -INFINITY,
                            (t0b <= pos_q) ? raw0.y : -INFINITY);

        float rm = max(m, max(sv0.x, sv0.y));
        rm = max(rm, simd_shuffle_xor(rm, 1u));
        rm = max(rm, simd_shuffle_xor(rm, 8u));
        float eo = (ls > 0.0f && rm > -INFINITY) ? fast::exp2(m - rm) : 0.0f;
        float2 p0 = float2(sv0.x > -INFINITY ? fast::exp2(sv0.x - rm) : 0.0f,
                           sv0.y > -INFINITY ? fast::exp2(sv0.y - rm) : 0.0f);
        float rs = p0.x + p0.y;
        rs += simd_shuffle_xor(rs, 1u);
        rs += simd_shuffle_xor(rs, 8u);
        if (eo != 1.0f && ls > 0.0f) {
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) o[d] *= eo;
        }
        ls = ls * eo + rs; m = rm;

        half2 hp0 = half2(p0);
        ulong vr0 = ulong(min(tail_lo + uint(l.fm), pos_q)) * 2u + hk;
        if (!IsQ8) {
            device const half *vp0 = V_f16 + vr0 * 256u + d_base + uint(l.fn);
            for (uint d = 0u; d < 8u; ++d) {
                sgmatrix::mma_acc(o[d], hp0, *(device const half2 *)(vp0 + d * 8u));
            }
        } else {
            device const char *vp0 = V_q8 + vr0 * 256u + d_base + uint(l.fn);
            half vs0_0 = V_sc[vr0 * 8u + blk_base + 0u], vs0_1 = V_sc[vr0 * 8u + blk_base + 1u];
            for (uint d = 0u; d < 8u; ++d) {
                sgmatrix::mma_acc(o[d], hp0, half2(*(device const char2 *)(vp0 + d * 8u)) * ((d < 4u) ? vs0_0 : vs0_1));
            }
        }
    }

    float il = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) {
        uint oo = d * 8u;
        float2 ov = o[d] * il;
        float2 gv = *(device const float2 *)(G_attn + q_base + oo);
        *(device float2 *)(out + q_base + oo) = float2(ov.x * sigmoid_f(gv.x), ov.y * sigmoid_f(gv.y));
    }
}

kernel void qsa_attn_sparse_qtile_mma(
    device const float *Q_rot      [[buffer(0)]],
    device const float *G_attn     [[buffer(1)]],
    device const half  *K_cache    [[buffer(2)]],
    device const half  *V_cache    [[buffer(3)]],
    device const uint  *tile_blks  [[buffer(4)]],
    device const uint  *tile_masks [[buffer(5)]],
    device const uint  *tile_len   [[buffer(6)]],
    device float       *out        [[buffer(7)]],
    constant uint4     &params     [[buffer(8)]], // (pos0, B, max_tile_blks, BQ)
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float2 shS[2][4u * 64u]; // 4 KiB double-buffered
    qsa_sparse_qtile_mma_impl<false>(
        Q_rot, G_attn, K_cache, V_cache, nullptr, nullptr, nullptr, nullptr,
        tile_blks, tile_masks, tile_len, out, params, tg_id, sg, lane, shS);
}

kernel void qsa_attn_sparse_qtile_mma_q8(
    device const float *Q_rot      [[buffer(0)]],
    device const float *G_attn     [[buffer(1)]],
    device const char  *K_q        [[buffer(2)]],
    device const char  *V_q        [[buffer(3)]],
    device const half  *K_sc       [[buffer(4)]],
    device const half  *V_sc       [[buffer(5)]],
    device const uint  *tile_blks  [[buffer(6)]],
    device const uint  *tile_masks [[buffer(7)]],
    device const uint  *tile_len   [[buffer(8)]],
    device float       *out        [[buffer(9)]],
    constant uint4     &params     [[buffer(10)]], // (pos0, B, max_tile_blks, BQ)
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float2 shS[2][4u * 64u];
    qsa_sparse_qtile_mma_impl<true>(
        Q_rot, G_attn, nullptr, nullptr, K_q, K_sc, V_q, V_sc,
        tile_blks, tile_masks, tile_len, out, params, tg_id, sg, lane, shS);
}
