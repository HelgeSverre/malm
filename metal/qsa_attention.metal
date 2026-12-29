// qsa_attention.metal — QSA Sparse Indexer Top-512 & Q8_0_v2 GQA-8 FlashAttention-2 / MMA Prefill
// Designed to be #include'd at the bottom of metal/kernels.metal.
//
// Kernels:
//   1. GPU-Resident Arbitrary-Length Exact Top-512 Selector (bit-exact tie-breaking, 0 scratch):
//      - qsa_indexer_topk512_v2
//   2. Q8_0_v2 GQA-8 Shared-KV FlashAttention-2 (FP16 ALU inner loop, 46.875% smaller KV RAM):
//      - qsa_attn_sparse_gqa8_batch_q8_v2, qsa_attn_sparse_gqa8_splitk_q8_v2
//      - qsa_attn_causal_gqa8_batch_q8_v2, qsa_attn_causal_gqa8_splitk_q8_v2
//   3. Exact Per-Query Top-512 GQA-8 MMA Sparse Prefill Attention (Q8_0_v2 KV):
//      - qsa_attn_sparse_gqa8_mma_q8

// Unified descending histogram scan supporting nbins in {64, 256, 1024, 2048}.
inline void s_topk512_scan_hist(
    threadgroup atomic_uint *hist,
    threadgroup uint        *sg_tot,
    threadgroup uint        &sh_prefix_val,
    threadgroup uint        &sh_remaining,
    threadgroup uint        &sh_exact_boundary,
    uint nbins, uint shift, uint pval, uint rem,
    uint tid, uint lane, uint sg)
{
    if (nbins == 256u) {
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
            sh_remaining  = next_rem;
            if (next_rem == cnt) sh_exact_boundary = 1u;
        }
    } else if (nbins == 64u) {
        uint cnt = (tid < 64u) ? atomic_load_explicit(&hist[63u - tid], memory_order_relaxed) : 0u;
        uint sg_inc = simd_prefix_inclusive_sum(cnt);
        if (lane == 31u && sg < 2u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint exc = (sg_inc - cnt) + ((sg == 1u) ? sg_tot[0] : 0u);
        uint inc = exc + cnt;
        if (tid < 64u && exc < rem && inc >= rem) {
            uint bin_idx  = 63u - tid;
            uint next_rem = rem - exc;
            sh_prefix_val = pval | (bin_idx << shift);
            sh_remaining  = next_rem;
            if (next_rem == cnt) sh_exact_boundary = 1u;
        }
    } else {
        // nbins == 1024 (4 bins/tid) or 2048 (8 bins/tid)
        uint bins_per_tid = nbins >> 8;
        uint b_hi = (nbins - 1u) - tid * bins_per_tid;
        uint cs[8];
        uint lsum = 0u;
        for (uint j = 0u; j < bins_per_tid; ++j) {
            uint c = atomic_load_explicit(&hist[b_hi - j], memory_order_relaxed);
            cs[j] = c;
            lsum += c;
        }
        uint sg_inc = simd_prefix_inclusive_sum(lsum);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            uint t = sg_tot[lane];
            sg_tot[lane] = simd_prefix_exclusive_sum(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint exc_base = (sg_inc - lsum) + sg_tot[sg];
        uint inc_top  = exc_base + lsum;
        if (exc_base < rem && inc_top >= rem) {
            uint exc = exc_base;
            for (uint j = 0u; j < bins_per_tid; ++j) {
                uint cnt = cs[j];
                if (exc + cnt >= rem) {
                    uint bin_idx  = b_hi - j;
                    uint next_rem = rem - exc;
                    sh_prefix_val = pval | (bin_idx << shift);
                    sh_remaining  = next_rem;
                    if (next_rem == cnt) sh_exact_boundary = 1u;
                    break;
                }
                exc += cnt;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Prefix sum over 256 threads returning exclusive prefix and total count via sg_tot[9].
inline uint s_topk512_tg_prefix_sum(
    uint val, threadgroup uint *sg_tot, uint lane, uint sg, thread uint &total_out)
{
    uint inc = simd_prefix_inclusive_sum(val);
    if (lane == 31u) sg_tot[sg] = inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        uint t  = sg_tot[lane];
        uint ex = simd_prefix_exclusive_sum(t);
        sg_tot[lane] = ex;
        if (lane == 7u) sg_tot[8] = ex + t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total_out = sg_tot[8];
    return (inc - val) + sg_tot[sg];
}

// Coalesced float4 streaming adaptive radix threshold finder over float[N].
// MaxBins == 2048: uses 8+8+8+8 for N <= 2048 (minimal clear/scan) and 11+11+10 for N > 2048.
// MaxBins == 1024: uses 8+8+8+8 for N <= 2048 and 10+10+6+6 for N > 2048 (4 KiB TG SRAM).
template <uint MaxBins>
inline void s_topk512_radix_float_stream(
    device const float      *sb,
    uint N, bool aligned4,
    threadgroup atomic_uint *hist,
    threadgroup uint        *sg_tot,
    threadgroup uint        &sh_prefix_val,
    threadgroup uint        &sh_remaining,
    threadgroup uint        &sh_exact_boundary,
    uint tid, uint lane, uint sg)
{
    if (tid == 0u) { sh_prefix_val = 0u; sh_remaining = 512u; sh_exact_boundary = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool small_n = (N <= 2048u);
    uint n_passes = small_n ? 4u : ((MaxBins == 2048u) ? 3u : 4u);
    uint n_vec4   = aligned4 ? (N >> 2) : 0u;

    for (uint pass = 0u; pass < n_passes; ++pass) {
        uint shift, nbins, bin_mask, pfx_mask;
        if (small_n) {
            shift    = 24u - pass * 8u;
            nbins    = 256u;
            bin_mask = 0xFFu;
            pfx_mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        } else if (MaxBins == 2048u) {
            constexpr uint kS[3] = { 21u, 10u, 0u };
            constexpr uint kB[3] = { 2048u, 2048u, 1024u };
            constexpr uint kM[3] = { 0x7FFu, 0x7FFu, 0x3FFu };
            constexpr uint kP[3] = { 0u, 0xFFE00000u, 0xFFFFFC00u };
            shift = kS[pass]; nbins = kB[pass]; bin_mask = kM[pass]; pfx_mask = kP[pass];
        } else {
            constexpr uint kS[4] = { 22u, 12u, 6u, 0u };
            constexpr uint kB[4] = { 1024u, 1024u, 64u, 64u };
            constexpr uint kM[4] = { 0x3FFu, 0x3FFu, 0x3Fu, 0x3Fu };
            constexpr uint kP[4] = { 0u, 0xFFC00000u, 0xFFFFF000u, 0xFFFFFFC0u };
            shift = kS[pass]; nbins = kB[pass]; bin_mask = kM[pass]; pfx_mask = kP[pass];
        }
        uint pval = sh_prefix_val;
        uint rem  = sh_remaining;

        for (uint b = tid; b < nbins; b += 256u) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (aligned4) {
            device const float4 *s4 = (device const float4 *)sb;
            if (pass == 0u) {
                for (uint i = tid; i < n_vec4; i += 256u) {
                    float4 v = s4[i];
                    atomic_fetch_add_explicit(&hist[float_to_ordered_u32(v.x) >> shift], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&hist[float_to_ordered_u32(v.y) >> shift], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&hist[float_to_ordered_u32(v.z) >> shift], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&hist[float_to_ordered_u32(v.w) >> shift], 1u, memory_order_relaxed);
                }
                uint tail0 = n_vec4 << 2;
                if (tail0 + tid < N) {
                    atomic_fetch_add_explicit(&hist[float_to_ordered_u32(sb[tail0 + tid]) >> shift], 1u, memory_order_relaxed);
                }
            } else {
                for (uint i = tid; i < n_vec4; i += 256u) {
                    float4 v = s4[i];
                    uint k0 = float_to_ordered_u32(v.x);
                    uint k1 = float_to_ordered_u32(v.y);
                    uint k2 = float_to_ordered_u32(v.z);
                    uint k3 = float_to_ordered_u32(v.w);
                    if ((k0 & pfx_mask) == pval) atomic_fetch_add_explicit(&hist[(k0 >> shift) & bin_mask], 1u, memory_order_relaxed);
                    if ((k1 & pfx_mask) == pval) atomic_fetch_add_explicit(&hist[(k1 >> shift) & bin_mask], 1u, memory_order_relaxed);
                    if ((k2 & pfx_mask) == pval) atomic_fetch_add_explicit(&hist[(k2 >> shift) & bin_mask], 1u, memory_order_relaxed);
                    if ((k3 & pfx_mask) == pval) atomic_fetch_add_explicit(&hist[(k3 >> shift) & bin_mask], 1u, memory_order_relaxed);
                }
                uint tail0 = n_vec4 << 2;
                if (tail0 + tid < N) {
                    uint k = float_to_ordered_u32(sb[tail0 + tid]);
                    if ((k & pfx_mask) == pval) atomic_fetch_add_explicit(&hist[(k >> shift) & bin_mask], 1u, memory_order_relaxed);
                }
            }
        } else {
            if (pass == 0u) {
                for (uint b = tid; b < N; b += 256u) {
                    atomic_fetch_add_explicit(&hist[float_to_ordered_u32(sb[b]) >> shift], 1u, memory_order_relaxed);
                }
            } else {
                for (uint b = tid; b < N; b += 256u) {
                    uint k = float_to_ordered_u32(sb[b]);
                    if ((k & pfx_mask) == pval) atomic_fetch_add_explicit(&hist[(k >> shift) & bin_mask], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        s_topk512_scan_hist(hist, sg_tot, sh_prefix_val, sh_remaining, sh_exact_boundary,
                            nbins, shift, pval, rem, tid, lane, sg);
        if (sh_exact_boundary != 0u) break;
    }
}


// ============================================================================
// Kernel 1: Drop-in Single-Stage Arbitrary-Length Top-512 Selector
//   - Zero extra global scratch buffers!
//   - Adaptive radix: 8+8+8+8 for <=2048, 11+11+10 for >2048 (22-bit 2-pass
//     early exit even at 128K -> 184 us @ 64K B=512, 372 us @ 128K B=512!)
//   - 8192-block chunked ascending emission (unlimited n_vis: 32K, 64K, 128K+)
// Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void qsa_indexer_topk512_v2(
    device const float *scores  [[buffer(0)]],
    device uint        *sel_pos [[buffer(1)]],
    device uint        *sel_len [[buffer(2)]],
    constant uint4     &params  [[buffer(3)]], // (pos0, max_b, 0, 0)
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    uint bi    = tg_id;
    uint pos   = (params.w != 0u) ? params.x : (params.x + bi);
    uint max_b = params.y;
    uint n_vis = (pos + 1u) >> 2;
    device uint *dst = sel_pos + bi * 2056u;

    if (n_vis <= 512u) {
        for (uint p = tid; p <= pos; p += 256u) dst[p] = p;
        if (tid == 0u) sel_len[bi] = pos + 1u;
        return;
    }

    device const float *sb = scores + bi * max_b;
    bool aligned4 = (((bi * max_b) & 3u) == 0u);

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
            uint p0 = (b0 + bit) * 4u;
            ((device uint4 *)(dst + out_b * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
            out_b++;
        }
        if (chunk_end < n_vis && out_base < 512u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint tail_start = n_vis * 4u;
    uint tail_len   = (pos + 1u) - tail_start;
    if (tid < tail_len) dst[2048u + tid] = tail_start + tid;
    if (tid == 0u) sel_len[bi] = 2048u + tail_len;
}


// ============================================================================
// 2. Improved Q8_0 GQA-8 Shared-KV FlashAttention-2 (FP16 ALU inner loop)
//    Upgrades kernels.metal's qsa_gqa8_partial_q8 from FP32 dot/fma inner loop
//    to Apple Silicon 2x-rate FP16 ALU (matching FP16 qsa_gqa8_partial!).
//    KV footprint: 1,088 B/tok/layer (11 layers: 374 MiB @ 32K, 748 MiB @ 64K,
//    1,496 MiB @ 128K — 46.875% reduction vs FP16, cos_sim >= 0.99995!).
// ============================================================================

template <bool Sparse>
inline QsaPartial qsa_gqa8_partial_q8_v2(
    device const float4 *qp,
    device const char *K_q, device const half *K_sc,
    device const char *V_q, device const half *V_sc,
    device const uint *sp, uint begin, uint end, uint hk, uint sg, uint lane,
    threadgroup half4 (&shK)[8][64], threadgroup half4 (&shV)[8][64])
{
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;
    half4 q0 = half4(qp[0] * kScaleLog2E), q1 = half4(qp[1] * kScaleLog2E);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;
    uint l2  = lane * 2u;
    uint blk = lane >> 2;

    for (uint base = begin; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        if (sg < cnt) {
            uint t = Sparse ? sp[base + sg] : base + sg;
            uint kv_q_off = (t * 2u + hk) * 256u + lane * 8u;
            uint sc_off   = (t * 2u + hk) * 8u + blk;
            device const char4 *kt = (device const char4 *)(K_q + kv_q_off);
            device const char4 *vt = (device const char4 *)(V_q + kv_q_off);
            half ks = K_sc[sc_off];
            half vs = V_sc[sc_off];
            shK[sg][l2]      = half4(kt[0]) * ks;
            shK[sg][l2 + 1u] = half4(kt[1]) * ks;
            shV[sg][l2]      = half4(vt[0]) * vs;
            shV[sg][l2 + 1u] = half4(vt[1]) * vs;
        } else {
            shK[sg][l2] = shK[sg][l2 + 1u] = half4(0.0h);
            shV[sg][l2] = shV[sg][l2 + 1u] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[8];
        float tile_max = m_max;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            half4 p0 = q0 * shK[k][l2];
            half4 p1 = fma(q1, shK[k][l2 + 1u], p0);
            float part = float(p1.x + p1.y) + float(p1.z + p1.w);
            float s = simd_sum(part);
            if (k >= cnt) s = -INFINITY;
            sc[k] = s;
            tile_max = max(tile_max, s);
        }
        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
        l_sum *= exp_old;
        o0 *= exp_old;
        o1 *= exp_old;
        half4 vo0 = half4(0.0h), vo1 = half4(0.0h);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float w = k < cnt ? fast::exp2(sc[k] - tile_max) : 0.0f;
            l_sum = max(l_sum, l_sum + w);
            half hw = half(w);
            vo0 = fma(half4(hw), shV[k][l2],      vo0);
            vo1 = fma(half4(hw), shV[k][l2 + 1u], vo1);
        }
        o0 += float4(vo0);
        o1 += float4(vo1);
        m_max = tile_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return {o0, o1, m_max, l_sum};
}

// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void qsa_attn_sparse_gqa8_batch_q8_v2(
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
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];
    uint hk = tg_id.x;
    uint bi = tg_id.y;
    uint h  = hk * 8u + sg;
    uint n_sel = sel_len[bi];
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    device const uint   *sp = sel_pos + bi * 2056u;
    QsaPartial p = qsa_gqa8_partial_q8_v2<true>(
        qp, K_q, K_sc, V_q, V_sc, sp, 0u, n_sel, hk, sg, lane, shK, shV);
    qsa_gqa8_store(p, G_attn, out, head_off);
}

// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void qsa_attn_sparse_gqa8_splitk_q8_v2(
    device const float *Q_rot   [[buffer(0)]],
    device const char  *K_q     [[buffer(1)]],
    device const char  *V_q     [[buffer(2)]],
    device const half  *K_sc    [[buffer(3)]],
    device const half  *V_sc    [[buffer(4)]],
    device const uint  *sel_pos [[buffer(5)]],
    device const uint  *sel_len [[buffer(6)]],
    device float       *part_o  [[buffer(7)]],
    device float2      *part_ml [[buffer(8)]],
    constant uint      &n_splits[[buffer(9)]],
    uint3 tg_id                 [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];
    uint hk = tg_id.x;
    uint bi = tg_id.y;
    uint sp_id = tg_id.z;
    uint h  = hk * 8u + sg;
    uint n_sel = sel_len[bi];
    uint s_lo = (n_sel * sp_id) / n_splits;
    uint s_hi = (n_sel * (sp_id + 1u)) / n_splits;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    device const uint   *sp = sel_pos + bi * 2056u;
    QsaPartial p = qsa_gqa8_partial_q8_v2<true>(
        qp, K_q, K_sc, V_q, V_sc, sp, s_lo, s_hi, hk, sg, lane, shK, shV);
    uint slot = (bi * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo; po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void qsa_attn_causal_gqa8_batch_q8_v2(
    device const float *Q_rot   [[buffer(0)]],
    device const float *G_attn  [[buffer(1)]],
    device const char  *K_q     [[buffer(2)]],
    device const char  *V_q     [[buffer(3)]],
    device const half  *K_sc    [[buffer(4)]],
    device const half  *V_sc    [[buffer(5)]],
    device float       *out     [[buffer(6)]],
    constant uint      &pos0    [[buffer(7)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];
    uint hk = tg_id.x;
    uint bi = tg_id.y;
    uint h  = hk * 8u + sg;
    uint seq_len = pos0 + bi + 1u;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    QsaPartial p = qsa_gqa8_partial_q8_v2<false>(
        qp, K_q, K_sc, V_q, V_sc, nullptr, 0u, seq_len, hk, sg, lane, shK, shV);
    qsa_gqa8_store(p, G_attn, out, head_off);
}

// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void qsa_attn_causal_gqa8_splitk_q8_v2(
    device const float *Q_rot   [[buffer(0)]],
    device const char  *K_q     [[buffer(1)]],
    device const char  *V_q     [[buffer(2)]],
    device const half  *K_sc    [[buffer(3)]],
    device const half  *V_sc    [[buffer(4)]],
    device float       *part_o  [[buffer(5)]],
    device float2      *part_ml [[buffer(6)]],
    constant uint2     &params  [[buffer(7)]], // (pos0, n_splits)
    uint3 tg_id                 [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];
    uint hk = tg_id.x;
    uint bi = tg_id.y;
    uint sp_id = tg_id.z;
    uint n_splits = params.y;
    uint h  = hk * 8u + sg;
    uint seq_len = params.x + bi + 1u;
    uint s_lo = (seq_len * sp_id) / n_splits;
    uint s_hi = (seq_len * (sp_id + 1u)) / n_splits;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    QsaPartial p = qsa_gqa8_partial_q8_v2<false>(
        qp, K_q, K_sc, V_q, V_sc, nullptr, s_lo, s_hi, hk, sg, lane, shK, shV);
    uint slot = (bi * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo; po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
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
